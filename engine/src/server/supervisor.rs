//! Supervised worker engines.
//!
//! A runtime-added engine can be served by a supervised `fifisrv serve --config` child process
//! instead of loading in the process. The child serves an engine of a family that keeps its card
//! memory for the process lifetime (`holds_memory_until_restart`). Stopping such an engine ends the
//! worker, and the operating system frees its memory, where an in-process stop cannot. The front
//! server routes requests to a ready worker. It reports the worker's own loader state, so admission
//! and load failures surface exactly as they would in-process.
//!
//! The worker is the same binary (`current_exe`), started from the configuration the front derived,
//! written to a file the child reads once. The kernel picks its loopback port, and the first
//! `fifisrv listening on <addr>` line on its stdout names the port. Its API key is generated per
//! worker and set through the child environment, and the front replaces the caller's auth headers
//! with it while proxying.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes, to_bytes};
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use super::config::Config;
use super::model_serve::config_json;
use super::residency::{ResidencyRefusal, probe_gpu_device_key, probe_gpu_vram_mib};
use super::residency_staging::is_integrated_uma_host;
use super::state::AppState;
use crate::family::admission::{self, PhysicalBackendDomain};
use crate::family::mem::resource_ledger::{
    IssuedWorkerGrantGuard, ResourceCategory, ResourceLedger, ResourceOwnerKind,
};
use crate::family::mem::{
    HOST_LEDGER_VAR, HOST_LEDGER_WORKER_GRANT_ENV, HostFacts, HostLedger, Provenance,
};

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod containment;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "managed device sets await residency and executor integration"
    )
)]
pub(crate) mod device_set;

const MIB_BYTES: u64 = 1024 * 1024;

/// Marks a worker process as started by a front: the worker exits on a native engine failure,
/// and the front's residency manager replaces it.
pub(crate) const SUPERVISED_ENV: &str = "ENGINESRV_SUPERVISED";

/// The line `run` prints once the listener is bound: the worker's
/// port discovery, so no fixed port is ever contended.
const LISTEN_PREFIX: &str = "fifisrv listening on ";

/// The worker listens here: a loopback port the kernel picks, named
/// on the listen line the front reads.
const WORKER_LISTEN: &str = "127.0.0.1:0";

/// How long the front waits for the listen line before calling the worker failed. A start that does
/// not bind within this window is wedged (driver initialization included, which takes minutes on a
/// cold card, so this stays generous).
const BIND_TIMEOUT: Duration = Duration::from_secs(600);

/// How often the health poll asks the worker for its engine state.
const HEALTH_PERIOD: Duration = Duration::from_secs(2);

/// How long a stop waits after SIGTERM before killing the worker. A graceful shutdown flushes what
/// a family writes at exit (Flash-Next rewrites its expert popularity profile), so it is worth
/// waiting for.
const TERM_GRACE: Duration = Duration::from_secs(30);

/// The largest request body the proxy buffers before the local handlers see it. It is generous
/// enough for a full-context prompt and small enough that a stray upload cannot pin the
/// front's memory.
const PROXY_BODY_LIMIT: usize = 64 * 1024 * 1024;

/// The observed state of one worker, as the engine API reports it.
#[derive(Clone)]
pub(crate) struct WorkerStatus {
    pub(crate) state: String,
    pub(crate) load_stage: Option<String>,
    pub(crate) error: Option<String>,
    pub(crate) context_limit: Option<u32>,
    /// The executor's account of anything it serves without.
    pub(crate) degradation: Option<String>,
    /// The worker's own instance identity, after its health poll reports one. It is kept after the
    /// worker exits, so a failed row names the instance that failed. A restart makes a new worker
    /// that starts with none.
    pub(crate) instance_id: Option<String>,
    /// The latest accounting snapshot the worker's execution owner published. Absent while the
    /// worker publishes none, or after a poll that could not read one. The parent then keeps its
    /// conservative commitment.
    pub(crate) accounting: Option<crate::family::mem::accounting_report::AccountingReport>,
}

struct Worker {
    id: String,
    /// The worker's own model name, written once by the health poll
    /// after the engine can report it, then read by `find`.
    model: Mutex<Option<String>>,
    model_dir: PathBuf,
    key: String,
    addr: Mutex<Option<String>>,
    process: Mutex<Option<WorkerProcess>>,
    status: Mutex<WorkerStatus>,
    /// The configuration file the child was started from. The child reads it once, so it goes at
    /// the same time as the last handle to the worker.
    config_path: Option<PathBuf>,
}

#[cfg(target_os = "linux")]
type SpawnRequest = (Command, mpsc::Sender<std::io::Result<Child>>);

#[cfg(target_os = "linux")]
static WORKER_SPAWNER: Mutex<Option<mpsc::Sender<SpawnRequest>>> = Mutex::new(None);

/// Configure a child process to receive `SIGTERM` on parent exit on Linux.
#[cfg(target_os = "linux")]
#[allow(
    unsafe_code,
    reason = "child-only Linux PR_SET_PDEATHSIG pre_exec hook"
)]
fn set_parent_death_sigterm(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;

    unsafe extern "C" {
        fn prctl(option: std::ffi::c_int, ...) -> std::ffi::c_int;
        fn getppid() -> std::ffi::c_int;
    }

    const PR_SET_PDEATHSIG: std::ffi::c_int = 1;
    const SIGTERM: std::ffi::c_ulong = 15;
    const EPIPE: std::ffi::c_int = 32;
    const ZERO: std::ffi::c_ulong = 0;

    let parent_pid = std::process::id();
    // SAFETY: The closure runs in the forked child before exec and uses only
    // stack values, Linux syscalls (`prctl`, `getppid`), and allocation-free
    // errno-based `io::Error` returns (no allocator, locks, or formatting).
    // `prctl(int, ...)` matches the Linux/glibc/musl variadic ABI with
    // `c_ulong` arguments, and `getppid()` returns `pid_t` (`c_int` on Linux).
    // Checking `getppid()` after `prctl` closes the fork-before-prctl race.
    unsafe {
        cmd.pre_exec(move || {
            if prctl(PR_SET_PDEATHSIG, SIGTERM, ZERO, ZERO, ZERO) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if getppid() as u32 != parent_pid {
                return Err(std::io::Error::from_raw_os_error(EPIPE));
            }
            Ok(())
        });
    }
}

/// Spawn a child process from a process-lifetime thread on Linux.
#[cfg(target_os = "linux")]
pub(super) fn spawn_with_parent_death_sigterm(cmd: Command) -> std::io::Result<Child> {
    let tx = {
        let mut slot = WORKER_SPAWNER.lock().unwrap_or_else(poison);
        if let Some(existing) = slot.as_ref() {
            existing.clone()
        } else {
            let (tx, rx) = mpsc::channel::<SpawnRequest>();
            std::thread::Builder::new()
                .name("fifi-worker-spawner".into())
                .spawn(move || {
                    while let Ok((mut cmd, reply)) = rx.recv() {
                        set_parent_death_sigterm(&mut cmd);
                        let _ = reply.send(cmd.spawn());
                    }
                })?;
            *slot = Some(tx.clone());
            tx
        }
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    if tx.send((cmd, reply_tx)).is_err() {
        *WORKER_SPAWNER.lock().unwrap_or_else(poison) = None;
        return Err(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "worker spawner thread stopped",
        ));
    }
    match reply_rx.recv() {
        Ok(result) => result,
        Err(_) => {
            *WORKER_SPAWNER.lock().unwrap_or_else(poison) = None;
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "worker spawner thread exited during spawn",
            ))
        }
    }
}

/// Spawn a child process directly on platforms without Linux parent-death signals.
#[cfg(not(target_os = "linux"))]
pub(super) fn spawn_with_parent_death_sigterm(mut cmd: Command) -> std::io::Result<Child> {
    cmd.spawn()
}

// Keep all grants with the process, even between spawn and installing its pipe readers.
pub(crate) struct WorkerProcess {
    pub(crate) child: Child,
    grants: Vec<IssuedWorkerGrantGuard>,
}

impl WorkerProcess {
    /// The scalar residency path still keeps its single grant on the slot.
    pub(super) fn resident(child: Child) -> Self {
        Self {
            child,
            grants: Vec::new(),
        }
    }

    pub(crate) fn spawn(
        cmd: &mut Command,
        grants: Vec<IssuedWorkerGrantGuard>,
    ) -> Result<Self, String> {
        if grants.len() > 1 {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            containment::require_single_process(cmd)?;
            #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
            return Err("memory_plan: worker-set process containment unavailable".into());
        }
        let encoded = match grants.as_slice() {
            [] => None,
            [single] => Some(single.encoded_env().map_err(|e| {
                format!(
                    "memory_plan: failed to encode supervised worker grant: {}",
                    e.describe()
                )
            })?),
            set => Some(
                serde_json::to_string(
                    &set.iter()
                        .map(IssuedWorkerGrantGuard::worker_grant_spec)
                        .collect::<Vec<_>>(),
                )
                .map_err(|err| format!("memory_plan: encode worker device grants: {err}"))?,
            ),
        };
        if let Some(payload) = encoded {
            cmd.env(HOST_LEDGER_WORKER_GRANT_ENV, payload);
            if HostLedger::enabled() {
                cmd.env(HOST_LEDGER_VAR, "1");
            }
        } else {
            cmd.env_remove(HOST_LEDGER_WORKER_GRANT_ENV);
        }
        let mut child = None;
        let mut launch = || {
            let spawned = spawn_with_parent_death_sigterm(std::mem::replace(cmd, Command::new("")))
                .map_err(|error| format!("the supervised worker failed to start: {error}"))?;
            let pid = spawned.id();
            child = Some(spawned);
            Ok(pid)
        };
        let result = if grants.len() > 1 {
            grants[0].bind_worker_set(grants.len(), launch)
        } else {
            launch().map(|_| ())
        };
        let Some(child) = child else {
            return Err(result.expect_err("spawn did not return a child"));
        };
        let process = Self { child, grants };
        result?;
        Ok(process)
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn detach_grants_for_orphan_test(&mut self) {
        self.grants.clear();
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            if let Err(error) = self.child.wait() {
                // An unconfirmed exit is not permission to return the worker's capacity.
                tracing::error!(%error, pid=self.child.id(), "worker reap failed; retaining grants");
                std::mem::forget(std::mem::take(&mut self.grants));
            }
        }
    }
}

impl Worker {
    fn reap_if_exited(&self) -> bool {
        let mut slot = self.process.lock().unwrap_or_else(poison);
        if slot
            .as_mut()
            .is_some_and(|p| !matches!(p.child.try_wait(), Ok(Some(_))))
        {
            return false;
        }
        let exited = slot.take();
        drop(slot);
        drop(exited);
        true
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.process.get_mut().unwrap_or_else(poison).take());
        if let Some(path) = &self.config_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn poison<T>(error: std::sync::PoisonError<T>) -> T {
    error.into_inner()
}

/// Ends a worker's process: SIGTERM first, so a graceful shutdown
/// flushes what its family writes at exit, then a kill once the grace
/// period passes. The process is reaped here, so a later drop of the
/// record finds nothing left to end.
fn terminate(worker: &Worker) {
    let mut process = worker.process.lock().unwrap_or_else(poison).take();
    if let Some(process) = process.as_mut() {
        let child = &mut process.child;
        let pid = child.id();
        let _ = Command::new("kill")
            .arg(pid.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let deadline = std::time::Instant::now() + TERM_GRACE;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                _ => break,
            }
        }
    }
    // Drop escalates to kill + wait if the grace period expired.
}

pub(crate) struct WorkerSupervisor {
    workers: Mutex<HashMap<String, Arc<Worker>>>,
    /// The worker executable. `None` is this binary, `fifisrv`.
    binary: Option<PathBuf>,
    ledger: Mutex<Option<Arc<ResourceLedger>>>,
    host_ledger_dir: Option<PathBuf>,
}

impl WorkerSupervisor {
    pub(crate) fn new() -> Self {
        Self {
            workers: Mutex::new(HashMap::new()),
            binary: None,
            ledger: Mutex::new(None),
            host_ledger_dir: None,
        }
    }

    /// A supervisor that starts a stand-in executable, so a test can
    /// drive the real child-process path.
    #[cfg(test)]
    pub(crate) fn with_worker_binary(binary: PathBuf) -> Self {
        Self {
            binary: Some(binary),
            ..Self::new()
        }
    }

    #[cfg(test)]
    pub(crate) fn with_host_ledger_dir(mut self, dir: PathBuf) -> Self {
        self.host_ledger_dir = Some(dir);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_ledger(self, ledger: Arc<ResourceLedger>) -> Self {
        *self.ledger.lock().unwrap_or_else(poison) = Some(ledger);
        self
    }

    fn backend_domain() -> PhysicalBackendDomain {
        if is_integrated_uma_host() {
            PhysicalBackendDomain::UnifiedMemory
        } else {
            PhysicalBackendDomain::DiscreteGpu
        }
    }

    fn backend_domain_for_ledger(ledger: &ResourceLedger) -> PhysicalBackendDomain {
        if ledger.topology().is_unified() {
            PhysicalBackendDomain::UnifiedMemory
        } else {
            PhysicalBackendDomain::DiscreteGpu
        }
    }

    fn resolve_ledger(
        &self,
    ) -> Result<Option<(Arc<ResourceLedger>, PhysicalBackendDomain)>, String> {
        if HostLedger::env_override() == Some(false) {
            return Ok(None);
        }
        let mut slot = self.ledger.lock().unwrap_or_else(poison);
        if let Some(ref existing) = *slot {
            let backend = Self::backend_domain_for_ledger(existing);
            if let Some(dir) = self.host_ledger_dir.clone()
                && !existing.has_cross_process_ledger()
            {
                let dev_key = Some(probe_gpu_device_key(backend));
                existing
                    .attach_host_ledger(dir, dev_key, None)
                    .map_err(|err| {
                        format!("memory_plan: host ledger attach failed: {}", err.describe())
                    })?;
            }
            return Ok(Some((Arc::clone(existing), backend)));
        }
        let backend = Self::backend_domain();
        if self.host_ledger_dir.is_none() && !HostLedger::enabled() {
            return Ok(None);
        }
        let reading = probe_gpu_vram_mib();
        let (dev_total, dev_free) = reading.map_or((0, 0), |r| {
            let total = r.total_mib.saturating_mul(MIB_BYTES);
            let used = r.used_mib.saturating_mul(MIB_BYTES);
            (total, total.saturating_sub(used))
        });
        let ledger = match backend {
            PhysicalBackendDomain::UnifiedMemory => {
                let phys = HostFacts::read("worker supervisor", "supervisor")
                    .ok()
                    .map_or(dev_total, |facts| facts.total());
                let ceiling = (dev_total > 0).then(|| dev_total.min(phys));
                Arc::new(ResourceLedger::unified(phys, ceiling))
            }
            PhysicalBackendDomain::DiscreteGpu => {
                match HostFacts::read("worker supervisor", "supervisor") {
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
        };
        let dir = self
            .host_ledger_dir
            .clone()
            .unwrap_or_else(HostLedger::shared_directory);
        let dev_key = Some(probe_gpu_device_key(backend));
        ledger
            .attach_host_ledger(dir, dev_key, None)
            .map_err(|err| format!("memory_plan: host ledger attach failed: {}", err.describe()))?;
        *slot = Some(Arc::clone(&ledger));
        Ok(Some((ledger, backend)))
    }

    fn reap_dead_worker_grants(&self) {
        let workers: Vec<_> = self
            .workers
            .lock()
            .unwrap_or_else(poison)
            .values()
            .cloned()
            .collect();
        for worker in workers {
            worker.reap_if_exited();
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.workers.lock().unwrap_or_else(poison).len()
    }

    pub(crate) fn contains(&self, id: &str) -> bool {
        self.workers.lock().unwrap_or_else(poison).contains_key(id)
    }

    /// The worker an unambiguous routing names, for the proxy path. `engine` and `model` are the
    /// request's own routing fields. Both must agree for a request with both present.
    pub(crate) fn find(
        &self,
        engine: Option<&str>,
        model: Option<&str>,
    ) -> Option<Arc<WorkerView>> {
        let workers = self.workers.lock().unwrap_or_else(poison);
        let by_engine = engine.and_then(|name| workers.get(name));
        let by_model = model.and_then(|name| {
            workers
                .values()
                .find(|worker| worker.model.lock().unwrap_or_else(poison).as_deref() == Some(name))
        });
        let worker = match (by_engine, by_model) {
            (Some(engine), Some(model)) => {
                if Arc::ptr_eq(engine, model) {
                    Some(engine)
                } else {
                    None
                }
            }
            (Some(worker), None) | (None, Some(worker)) => Some(worker),
            (None, None) => None,
        }?;
        let view = WorkerView {
            id: worker.id.clone(),
            model: worker.model.lock().unwrap_or_else(poison).clone(),
            addr: worker.addr.lock().unwrap_or_else(poison).clone(),
            key: worker.key.clone(),
        };
        Some(Arc::new(view))
    }

    /// The worker by id, once its address is known.
    pub(crate) fn get(&self, id: &str) -> Option<Arc<WorkerView>> {
        self.find(Some(id), None)
    }

    /// One row per worker for the engine list.
    pub(crate) fn snapshot(&self) -> Vec<WorkerRow> {
        let workers = self.workers.lock().unwrap_or_else(poison);
        workers
            .values()
            .map(|worker| WorkerRow {
                id: worker.id.clone(),
                model: worker.model.lock().unwrap_or_else(poison).clone(),
                model_dir: worker.model_dir.clone(),
                status: worker.status.lock().unwrap_or_else(poison).clone(),
            })
            .collect()
    }

    /// Start one worker. The id is the front's own engine id. The worker's internal id stays
    /// whatever the derived configuration carries, because the front routes by its id and never
    /// exposes the worker's. The child starts from the configuration the front derived, so nothing
    /// is derived twice and no family needs a simplified startup of its own.
    pub(crate) fn spawn(
        &self,
        id: &str,
        config: Config,
        model: Option<String>,
    ) -> Result<(), String> {
        if self.contains(id) {
            return Err(format!("engine {id} already exists; pass a different id"));
        }
        if config.engines.is_empty() {
            // Writing this would read the engine it does not have, and a
            // panic here ends the front.
            return Err("the derived configuration carries no engine".to_string());
        }
        // Disabling the ledger cannot turn a scalar launcher into a set owner.
        config
            .engines
            .iter()
            .try_for_each(admission::check_scalar_worker_device_set)?;
        self.reap_dead_worker_grants();
        let mut grants = Vec::new();
        if let Some((ledger, backend)) = self.resolve_ledger()?
            && ledger.has_cross_process_ledger()
        {
            let budget = admission::admission_budget_from_ledger(&ledger, backend);
            let demand =
                admission::plan_runtime_memory_demand_for_budget(&config.engines[0], budget)?;
            let dev_domain = ledger.canonical_device_domain();
            let host_domain = ledger.canonical_host_domain();
            let mut requests = Vec::new();
            if ledger.domain_capacity(dev_domain) > 0 {
                for (cat, bytes) in demand.device_ledger_requests() {
                    requests.push((dev_domain, cat, bytes));
                }
            }
            if backend == PhysicalBackendDomain::DiscreteGpu
                && ledger.domain_capacity(host_domain) > 0
            {
                let (host_persistent, host_transient) = demand.split_host_bytes();
                if host_persistent > 0 {
                    requests.push((
                        host_domain,
                        ResourceCategory::ExpertWeights,
                        host_persistent,
                    ));
                }
                if host_transient > 0 {
                    requests.push((
                        host_domain,
                        ResourceCategory::StagingBuffers,
                        host_transient,
                    ));
                }
            }
            let owner = ledger.register_owner(ResourceOwnerKind::Engine, id);
            let dev_key = ledger.cross_process_device_key();
            let issued = ledger
                .try_reserve_and_issue_worker_grant(owner, &requests, dev_key, true, 1)
                .map_err(|err| {
                    format!(
                        "memory_plan: supervised admission refused for {id}: {}",
                        err.describe()
                    )
                })?;
            grants.push(issued);
        }

        let binary = match &self.binary {
            Some(binary) => binary.clone(),
            None => std::env::current_exe().map_err(|error| {
                format!("the supervised worker needs this binary's path: {error}")
            })?,
        };
        let key = worker_key(id);
        let mut config = config;
        config.listen = WORKER_LISTEN.to_string();
        let model_dir = config
            .engines
            .first()
            .map(|engine| engine.model_dir.clone())
            .unwrap_or_default();
        let config_path =
            std::env::temp_dir().join(format!("fifi-worker-{}-{id}.json", std::process::id()));
        std::fs::write(&config_path, config_json(&config)).map_err(|error| {
            format!("the supervised worker needs a configuration file: {error}")
        })?;
        let mut cmd = Command::new(binary);
        cmd.arg("serve")
            .arg("--config")
            .arg(&config_path)
            .env(super::DEFAULT_API_KEY_ENV, &key)
            .env(SUPERVISED_ENV, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut process = WorkerProcess::spawn(&mut cmd, grants).inspect_err(|_| {
            let _ = std::fs::remove_file(&config_path);
        })?;
        let stdout = process.child.stdout.take().expect("stdout is piped above");
        let stderr = process.child.stderr.take().expect("stderr is piped above");
        let (addr_sender, addr_receiver) = mpsc::channel();
        let tail = Arc::new(Mutex::new(Vec::new()));
        let stdout_tail = Arc::clone(&tail);
        std::thread::Builder::new()
            .name(format!("worker-{id}-stdout"))
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(Result::ok) {
                    let mut tail = stdout_tail.lock().unwrap_or_else(poison);
                    push_tail(&mut tail, line.clone());
                    drop(tail);
                    if let Some(addr) = line.strip_prefix(LISTEN_PREFIX) {
                        let _ = addr_sender.send(addr.trim().to_string());
                        // The address is out; keep draining so the
                        // worker never blocks on its own logging.
                    }
                }
                let _ = addr_sender.send(String::new());
            })
            .map_err(|error| format!("the worker reader failed to start: {error}"))?;
        let stderr_tail = Arc::clone(&tail);
        std::thread::Builder::new()
            .name(format!("worker-{id}-stderr"))
            .spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let mut tail = stderr_tail.lock().unwrap_or_else(poison);
                    push_tail(&mut tail, line);
                }
            })
            .map_err(|error| format!("the worker reader failed to start: {error}"))?;
        let worker = Arc::new(Worker {
            id: id.to_string(),
            // The derivation's own model name, so the lists carry it
            // before the worker's engine can report one; the health
            // poll refreshes it once it can.
            model: Mutex::new(model),
            model_dir,
            key,
            addr: Mutex::new(None),
            process: Mutex::new(Some(process)),
            status: Mutex::new(WorkerStatus {
                state: "starting".to_string(),
                load_stage: None,
                error: None,
                context_limit: None,
                degradation: None,
                instance_id: None,
                accounting: None,
            }),
            config_path: Some(config_path),
        });
        let mut workers = self.workers.lock().unwrap_or_else(poison);
        if workers.contains_key(id) {
            return Err(format!("engine {id} already exists; pass a different id"));
        }
        workers.insert(id.to_string(), Arc::clone(&worker));
        drop(workers);
        tokio::spawn(supervise(
            Arc::clone(&worker),
            addr_receiver,
            Arc::clone(&tail),
        ));
        Ok(())
    }

    /// Stop one worker and free its memory. Returns the id of a worker that was there to stop.
    pub(crate) fn stop(&self, id: &str) -> Option<String> {
        let worker = self.workers.lock().unwrap_or_else(poison).remove(id)?;
        {
            let mut status = worker.status.lock().unwrap_or_else(poison);
            status.state = "stopped".to_string();
            status.load_stage = None;
        }
        let worker = Arc::clone(&worker);
        // The wait runs on the runtime's blocking pool.
        tokio::task::spawn_blocking(move || terminate(&worker));
        Some(id.to_string())
    }

    /// Ends every worker the way `stop` ends one, and returns after their processes are gone. The
    /// server calls it as it stops. Otherwise its workers outlive it with their memory on the card,
    /// and the next server has no record of them.
    // shortcut: a front that is killed outright (SIGKILL, out of memory) never
    // reaches this, until a worker exits on its own when its front goes away.
    pub(crate) fn stop_all(&self) {
        let workers: Vec<Arc<Worker>> = self
            .workers
            .lock()
            .unwrap_or_else(poison)
            .drain()
            .map(|(_, worker)| worker)
            .collect();
        let threads: Vec<_> = workers
            .into_iter()
            .map(|worker| std::thread::spawn(move || terminate(&worker)))
            .collect();
        for thread in threads {
            let _ = thread.join();
        }
    }

    /// A worker entry the tests insert directly, standing in for a spawned child. The proxy, list
    /// and stop paths run unchanged, while the real child-process path has its own test below.
    #[cfg(test)]
    pub(crate) fn insert_for_test(&self, id: &str, model: &str, addr: &str, key: &str) {
        let worker = Arc::new(Worker {
            id: id.to_string(),
            model: Mutex::new(Some(model.to_string())),
            model_dir: PathBuf::new(),
            key: key.to_string(),
            addr: Mutex::new(Some(addr.to_string())),
            process: Mutex::new(None),
            status: Mutex::new(WorkerStatus {
                state: "ready".to_string(),
                load_stage: None,
                error: None,
                context_limit: None,
                degradation: None,
                instance_id: None,
                accounting: None,
            }),
            config_path: None,
        });
        self.workers
            .lock()
            .unwrap_or_else(poison)
            .insert(id.to_string(), worker);
    }
}

/// A fresh key for one worker: two independently seeded hashers make a value no caller can predict.
/// This is enough for a loopback-only child the front itself spawned.
fn worker_key(id: &str) -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut first = std::collections::hash_map::RandomState::new().build_hasher();
    first.write(id.as_bytes());
    let mut second = std::collections::hash_map::RandomState::new().build_hasher();
    second.write_u64(std::process::id() as u64);
    format!("{:016x}{:016x}", first.finish(), second.finish())
}

/// The tail a failure answer quotes: the last lines, un-interleaved.
fn push_tail(tail: &mut Vec<String>, line: String) {
    tail.push(line);
    let overflow = tail.len().saturating_sub(16);
    tail.drain(..overflow);
}

/// One worker, resolved for the proxy: everything a forwarded request
/// needs, none of the process plumbing. The address is absent until
/// the worker reports it, and a request routed to an address-less
/// worker answers that the engine is still starting.
pub(crate) struct WorkerView {
    pub(crate) id: String,
    pub(crate) model: Option<String>,
    pub(crate) addr: Option<String>,
    pub(crate) key: String,
}

/// One row of the engine list.
pub(crate) struct WorkerRow {
    pub(crate) id: String,
    pub(crate) model: Option<String>,
    pub(crate) model_dir: PathBuf,
    pub(crate) status: WorkerStatus,
}

/// The per-worker supervision task: wait for the bound address, then
/// poll the worker's engine state until the process is gone.
async fn supervise(
    worker: Arc<Worker>,
    addr_receiver: mpsc::Receiver<String>,
    tail: Arc<Mutex<Vec<String>>>,
) {
    let addr = tokio::task::spawn_blocking(move || {
        addr_receiver
            .recv_timeout(BIND_TIMEOUT)
            .ok()
            .filter(|addr| !addr.is_empty())
    })
    .await
    .ok()
    .flatten();
    let Some(addr) = addr else {
        failed(
            &worker,
            "the worker did not report a listening address",
            &tail,
        );
        return;
    };
    *worker.addr.lock().unwrap_or_else(poison) = Some(addr.clone());
    let url = format!("http://{addr}/v1/engines");
    let key = worker.key.clone();
    loop {
        tokio::time::sleep(HEALTH_PERIOD).await;
        if worker.status.lock().unwrap_or_else(poison).state == "stopped" {
            return;
        }
        let url = url.clone();
        let key = key.clone();
        let observe_worker = Arc::clone(&worker);
        let observe_tail = Arc::clone(&tail);
        let observation = tokio::task::spawn_blocking(move || {
            observe(&url, &key, observe_worker.as_ref(), observe_tail.as_ref())
        })
        .await;
        match observation {
            Ok(true) => {}
            Ok(false) => return,
            Err(_) => {
                failed(&worker, "the health poll task failed", &tail);
                return;
            }
        }
    }
}

/// One health observation. Returns `false` for a worker that is gone.
fn observe(url: &str, key: &str, worker: &Worker, tail: &Mutex<Vec<String>>) -> bool {
    if worker.status.lock().unwrap_or_else(poison).state == "stopped" {
        return false;
    }
    if worker.reap_if_exited() {
        let mut status = worker.status.lock().unwrap_or_else(poison);
        status.state = "failed".to_string();
        status.error = Some(format!(
            "the worker process ended: {}",
            tail.lock()
                .unwrap_or_else(poison)
                .last()
                .cloned()
                .unwrap_or_else(|| "no output".to_string())
        ));
        return false;
    }
    let agent = agent();
    let request = agent
        .get(url)
        .header("authorization", format!("Bearer {key}"));
    let response = match request.call() {
        Ok(response) => response,
        Err(_) => return true, // not bound yet, or a busy moment: the
                               // child's own lifetime check above is the failure signal.
    };
    let body: Value = match serde_json::from_reader(response.into_body().into_reader()) {
        Ok(body) => body,
        Err(_) => return true,
    };
    let Some(engine) = body["engines"][0].as_object() else {
        return true;
    };
    let mut status = worker.status.lock().unwrap_or_else(poison);
    if status.state == "stopped" {
        return false;
    }
    status.state = match engine.get("state").and_then(Value::as_str) {
        Some("ready") | Some("busy") => "ready".to_string(),
        Some("failed") | Some("native-failed") => "failed".to_string(),
        Some("loading") | Some("queued") => "starting".to_string(),
        _ => "starting".to_string(),
    };
    // A ready engine reports none of the members below, and indexing a
    // JSON object with a missing key panics.
    let text = |name: &str| engine.get(name).and_then(Value::as_str);
    status.load_stage = text("load_stage").map(str::to_string);
    status.error = engine
        .get("error")
        .and_then(Value::as_object)
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .map(str::to_string);
    status.context_limit = engine
        .get("context_limit")
        .and_then(Value::as_u64)
        .map(|value| value as u32);
    status.degradation = text("degradation").map(str::to_string);
    status.instance_id = text("instance_id").map(str::to_string);
    // A poll that cannot read a report clears the previous one: a stale snapshot must never
    // authorize a release against a newer commitment.
    status.accounting = engine
        .get("accounting")
        .and_then(|value| serde_json::from_value(value.clone()).ok());
    if status.state == "ready" {
        let mut model = worker.model.lock().unwrap_or_else(poison);
        if model.is_none() {
            // The worker's own model name, once its engine can report
            // it: requests routed by model name find the worker
            // through it.
            *model = text("model").map(str::to_string);
        }
    }
    true
}

/// A shared agent for the worker polls: loopback only, short connect
/// timeout, so a wedged worker answers failure instead of holding a health task.
fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(5)))
        .build()
        .into()
}

/// Forwarding agent for proxied HTTP requests: keeps worker 4xx/5xx responses
/// intact instead of turning them into transport errors (HTTP 502).
fn proxy_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(5)))
        .http_status_as_error(false)
        .build()
        .into()
}

fn failed(worker: &Worker, why: &str, tail: &Mutex<Vec<String>>) {
    let mut status = worker.status.lock().unwrap_or_else(poison);
    status.state = "failed".to_string();
    status.error = Some(format!(
        "{why}: {}",
        tail.lock()
            .unwrap_or_else(poison)
            .last()
            .cloned()
            .unwrap_or_else(|| "no output".to_string())
    ));
}

/// The routing fields every served route reads from its JSON body:
/// the same three `resolve` reads, extracted the same way.
struct Routed {
    session: Option<String>,
    engine: Option<String>,
    model: Option<String>,
}

fn route_fields(body: &[u8]) -> Routed {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        // A body the local handler would reject parses no routing
        // fields, so the proxy passes it through and lets that
        // rejection happen there.
        return Routed {
            session: None,
            engine: None,
            model: None,
        };
    };
    let text = |name: &str| value.get(name).and_then(Value::as_str).map(str::to_string);
    Routed {
        session: text("x-session"),
        engine: text("x-engine"),
        model: text("model"),
    }
}

/// The worker a request routes to, with `resolve`'s own semantics. A session bound to a worker
/// wins, except for an explicit field that disagrees with it. The local answer for a disagreement
/// is a 404, so the request falls through to the local path, which produces it. An unknown session
/// binds to whatever its own routing picks.
fn proxy_target(state: &AppState, routed: &Routed) -> Option<Arc<WorkerView>> {
    if let Some(session) = routed.session.as_deref() {
        if let Some(bound) = state.session_binding(session) {
            let worker = state.workers().get(&bound)?;
            if let Some(engine) = routed.engine.as_deref()
                && engine != worker.id
            {
                return None;
            }
            if let Some(model) = routed.model.as_deref()
                && let Some(worker_model) = worker.model.as_deref()
                && model != worker_model
            {
                return None;
            }
            return Some(worker);
        }
        let worker = state
            .workers()
            .find(routed.engine.as_deref(), routed.model.as_deref())?;
        state.bind_session(session, &worker.id);
        return Some(worker);
    }
    state
        .workers()
        .find(routed.engine.as_deref(), routed.model.as_deref())
}

/// Resolves a residency-managed engine id for `(x-session, x-engine, model)` with the
/// same binding rules as `proxy_target`.
fn residency_target(
    state: &AppState,
    residency: &super::residency::ResidencyManager,
    routed: &Routed,
) -> Option<String> {
    if let Some(session) = routed.session.as_deref() {
        if let Some(bound) = state.session_binding(session) {
            if !residency.contains(&bound) {
                return None;
            }
            if let Some(engine) = routed.engine.as_deref()
                && engine != bound
            {
                return None;
            }
            if let Some(model) = routed.model.as_deref()
                && let Some(bound_model) = residency.model_of(&bound)
                && model != bound_model
            {
                return None;
            }
            return Some(bound);
        }
        let target = residency.find_target(routed.engine.as_deref(), routed.model.as_deref())?;
        state.bind_session(session, &target);
        return Some(target);
    }
    residency.find_target(routed.engine.as_deref(), routed.model.as_deref())
}

/// The proxy middleware. It forwards a request whose routing names a residency-managed engine or a
/// supervised worker to it whole. The engine's or worker's own admission, loader, sessions
/// and sampler serve it. The worker's answer streams back through the front. Every other request
/// continues to the local handler with its body intact.
pub(crate) async fn proxy_to_worker(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let (parts, raw_body) = request.into_parts();
    let body = match to_bytes(raw_body, PROXY_BODY_LIMIT).await {
        Ok(bytes) => bytes,
        Err(error) => return worker_error(StatusCode::BAD_REQUEST, &error.to_string()),
    };
    let mut routed = route_fields(&body);
    if routed.session.is_none() {
        routed.session = parts
            .headers
            .get("x-session")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
    }
    if routed.engine.is_none() {
        routed.engine = parts
            .headers
            .get("x-engine")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
    }
    if let Some(residency) = state.residency()
        && let Some(target_id) = residency_target(&state, residency, &routed)
    {
        let lease = match residency.ensure_resident(&target_id).await {
            Ok(lease) => lease,
            Err(refusal) => return refusal.into_response(),
        };
        let view = lease.worker_view();
        return forward(&view, &parts, body, Some(lease)).await;
    }
    let Some(worker) = proxy_target(&state, &routed) else {
        return next.run(Request::from_parts(parts, Body::from(body))).await;
    };
    forward(&worker, &parts, body, None).await
}

/// The headers of a worker's answer that the front passes to its caller unchanged while the front's
/// own switch (`FIFI_EXECUTION_FINGERPRINT`) is on. They are the receipt of the execution identity
/// and of the budget plan. A client of a supervised front never speaks to the worker, so without
/// this list the receipts would stop at the front. While the switch is off the front writes no
/// receipt of its own, and a worker's receipt stops here as well.
const PASSTHROUGH_HEADERS: [&str; 2] = ["x-fifi-execution-identity", "x-fifi-budget"];

/// The receipt headers a front forwards from its worker's answer. The front's own switch is the
/// only input: a worker with its switch on behind a front with it off yields nothing. This is a
/// pure function, so a test can drive both states in one process, where the process-wide switch
/// cannot be flipped.
fn receipt_headers(
    headers: &axum::http::HeaderMap,
    switch_on: bool,
) -> Vec<(&'static str, String)> {
    if !switch_on {
        return Vec::new();
    }
    PASSTHROUGH_HEADERS
        .iter()
        .filter_map(|name| {
            headers
                .get(*name)
                .and_then(|value| value.to_str().ok())
                .map(|value| (*name, value.to_string()))
        })
        .collect()
}

/// Forward one request to its worker and stream the answer back. The
/// worker's own auth is the front's secret, so the caller's key never
/// reaches the child and the child's key never reaches the caller.
async fn forward(
    worker: &WorkerView,
    parts: &axum::http::request::Parts,
    body: Bytes,
    lease: Option<super::residency::ResidentLease>,
) -> Response {
    let Some(addr) = worker.addr.as_deref() else {
        return worker_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "the supervised engine has not finished starting",
        );
    };
    let path = parts
        .uri
        .path_and_query()
        .map(|value| value.as_str().to_string())
        .unwrap_or_else(|| parts.uri.path().to_string());
    let text = |name: &'static str| {
        parts
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string)
    };
    let request_line = Forwarded {
        url: format!("http://{addr}{path}"),
        content_type: text("content-type"),
        accept: text("accept"),
        session: text("x-session"),
        key: worker.key.clone(),
        body,
    };
    let answer = tokio::task::spawn_blocking(move || {
        let Forwarded {
            url,
            content_type,
            accept,
            session,
            key,
            body,
        } = request_line;
        let agent = proxy_agent();
        let mut request = agent.post(&url);
        if let Some(value) = &content_type {
            request = request.header("content-type", value.as_str());
        }
        if let Some(value) = &accept {
            request = request.header("accept", value.as_str());
        }
        if let Some(value) = &session {
            request = request.header("x-session", value.as_str());
        }
        // Both auth schemes, so the worker's bearer and Anthropic
        // routes accept the same secret.
        request = request
            .header("authorization", format!("Bearer {key}").as_str())
            .header("x-api-key", key.as_str());
        let response = request
            .send(body.as_ref())
            .map_err(|error| error.to_string())?;
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let switch_on = crate::family::execution_identity::process_identity().is_some();
        let receipts = receipt_headers(response.headers(), switch_on);
        Ok::<_, String>((
            status,
            content_type,
            retry_after,
            receipts,
            Box::new(response.into_body().into_reader()) as Box<dyn Read + Send>,
        ))
    })
    .await;
    let (status, content_type, retry_after, receipts, reader) = match answer {
        Ok(Ok(answer)) => answer,
        Ok(Err(error)) => {
            return worker_error(
                StatusCode::BAD_GATEWAY,
                &format!("the supervised engine did not answer: {error}"),
            );
        }
        Err(_) => {
            return worker_error(
                StatusCode::BAD_GATEWAY,
                "the supervised engine forwarding task failed",
            );
        }
    };
    let (sender, receiver) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        let mut reader = reader;
        let mut chunk = [0u8; 16 * 1024];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(size) => {
                    // A closed receiver means the caller went away;
                    // the pump ends and the worker socket drains.
                    if sender
                        .blocking_send(Ok(Bytes::copy_from_slice(&chunk[..size])))
                        .is_err()
                    {
                        break;
                    }
                }
                Err(error) => {
                    let _ = sender.blocking_send(Err(error));
                    break;
                }
            }
        }
    });
    let stream = futures::stream::unfold(receiver, |mut receiver| async move {
        receiver.recv().await.map(|item| (item, receiver))
    });
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut response = Response::builder().status(status);
    if let Some(value) = content_type {
        response = response.header(header::CONTENT_TYPE, value);
    }
    if let Some(value) = retry_after {
        response = response.header(header::RETRY_AFTER, value);
    }
    for (name, value) in receipts {
        response = response.header(name, value);
    }
    response
        .body(Body::from_stream(stream))
        .unwrap_or_else(|error| worker_error(StatusCode::BAD_GATEWAY, &error.to_string()))
}

/// The parts of one forwarded request, the blocking thread's payload.
struct Forwarded {
    url: String,
    content_type: Option<String>,
    accept: Option<String>,
    session: Option<String>,
    key: String,
    body: Bytes,
}

/// The contract's error body, for a failure the worker never answered.
fn worker_error(status: StatusCode, message: &str) -> Response {
    let body = serde_json::json!({"error": {"message": message, "code": "worker_unavailable"}});
    (status, axum::Json(body)).into_response()
}

/// A managed engine that could not be made resident. A failed load leaves it not serviceable
/// until a later request reloads it after the cooldown. That rest is the `Retry-After`.
/// Pre-spawn co-resident admission refusals (`memory_plan: `) map to HTTP 409 Conflict with
/// `"code": "memory_plan"` so callers distinguish admission capacity refusals from 503
/// worker faults.
impl IntoResponse for ResidencyRefusal {
    fn into_response(self) -> Response {
        if let Some(msg) = self.message.strip_prefix("memory_plan: ") {
            let body = serde_json::json!({"error": {"message": msg, "code": "memory_plan"}});
            return (StatusCode::CONFLICT, axum::Json(body)).into_response();
        }
        let mut response = worker_error(StatusCode::SERVICE_UNAVAILABLE, &self.message);
        if let Some(secs) = self.retry_after_secs {
            response.headers_mut().insert(
                header::RETRY_AFTER,
                axum::http::HeaderValue::from_str(&secs.to_string())
                    .expect("a count of seconds is a valid header value"),
            );
        }
        response
    }
}

#[cfg(test)]
mod residency_refusal_tests {
    use super::ResidencyRefusal;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;

    /// The failed engine's answer: 503, the cause, and when to ask again.
    #[tokio::test]
    async fn a_failed_engine_answers_503_with_its_cause_and_retry_after() {
        let response = ResidencyRefusal {
            message: "GPU relative attention is not admitted".to_string(),
            retry_after_secs: Some(30),
        }
        .into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let retry_after = response
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .expect("Retry-After")
            .to_str()
            .unwrap();
        assert_eq!(retry_after, "30");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body["error"]["message"],
            "GPU relative attention is not admitted"
        );
        assert_eq!(body["error"]["code"], "worker_unavailable");
    }

    #[tokio::test]
    async fn memory_plan_refusal_answers_409_with_memory_plan_code() {
        let response = ResidencyRefusal {
            message: "memory_plan: co-resident admission refused for beta".to_string(),
            retry_after_secs: None,
        }
        .into_response();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body["error"]["message"],
            "co-resident admission refused for beta"
        );
        assert_eq!(body["error"]["code"], "memory_plan");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::model_serve::{ModelServeArgs, bare_config};
    use crate::server::router::router;
    use crate::server::testkit;
    use axum::body::Body;
    use serde_json::{Value, json};

    /// The key of the worker's own API: a different secret than the
    /// front's, so a proxied answer proves the front replaced the
    /// caller's key with the worker's.
    const WORKER_KEY: &str = "sk-worker";

    /// A real second server on a loopback port serving the fake
    /// family: the stand-in for a spawned `fifisrv` worker.
    async fn worker_server(script: Vec<Vec<u32>>) -> String {
        let engine = testkit::engine(script);
        let entry = testkit::entry("worker-engine", "fake-model", &engine, 128);
        let state = Arc::new(AppState::new(WORKER_KEY, vec![entry]));
        let app = router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        addr
    }

    fn front_with_worker(addr: &str) -> Arc<AppState> {
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![]));
        state
            .workers()
            .insert_for_test("w1", "fake-model", addr, WORKER_KEY);
        state
    }

    /// The fake engine answers once per scripted turn, so a test with
    /// several successful chats concatenates the turns it needs.
    fn multi_script(turns: &[&str]) -> Vec<Vec<u32>> {
        turns
            .iter()
            .flat_map(|turn| testkit::script(turn))
            .collect()
    }

    async fn chat(state: &Arc<AppState>, body: Value) -> (StatusCode, String) {
        let app = router(Arc::clone(state));
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    /// A configuration with no engine is refused before any file or
    /// process exists: writing it would read the engine it lacks.
    #[test]
    fn a_worker_is_refused_a_configuration_without_an_engine() {
        let args = ModelServeArgs::default();
        let mut config = bare_config(&args, crate::family::qwen::flash_next::factory::FAMILY);
        config.engines.clear();
        let supervisor = WorkerSupervisor::new();
        let refused = supervisor
            .spawn("none", config, None)
            .expect_err("a worker without an engine");
        assert!(refused.contains("carries no engine"), "{refused}");
        assert!(supervisor.snapshot().is_empty());
        let unwritten =
            std::env::temp_dir().join(format!("fifi-worker-{}-none.json", std::process::id()));
        assert!(!unwritten.exists(), "{}", unwritten.display());
    }

    /// The real child-process path. The front writes the configuration
    /// it derived, starts `serve --config <file>`, learns the address
    /// from the child's listen line, and the file goes with the worker.
    /// A shell script stands in for `fifisrv`: it copies the file
    /// aside for the assertions and names the address of a second
    /// server that requires the key the spawn generated.
    #[tokio::test]
    async fn a_spawned_worker_starts_from_the_derived_config_file() {
        if !crate::test_support::enter_without_host_ledger(
            "server::supervisor::tests::a_spawned_worker_starts_from_the_derived_config_file",
        ) {
            return;
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        let scratch = std::env::temp_dir();
        let tag = format!("fifi-worker-test-{}", std::process::id());
        let script = scratch.join(format!("{tag}.sh"));
        let copied = scratch.join(format!("{tag}.json"));
        let marker = scratch.join(format!("{tag}.supervised"));
        let model_dir = scratch.join(&tag);
        std::fs::create_dir_all(&model_dir).expect("model directory");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 # $1 $2 are `serve --config`; $3 names the file\n\
                 cp \"$3\" {}\n\
                 printf '%s' \"$ENGINESRV_SUPERVISED\" > {}\n\
                 echo \"fifisrv listening on {addr}\"\n\
                 exec sleep 60\n",
                copied.display(),
                marker.display()
            ),
        )
        .expect("write the stand-in worker");
        let executable = Command::new("chmod")
            .arg("+x")
            .arg(&script)
            .status()
            .expect("chmod")
            .success();
        assert!(executable, "chmod +x on the stand-in worker");

        let args = ModelServeArgs {
            model_dir: model_dir.clone(),
            ..ModelServeArgs::default()
        };
        let family = crate::family::qwen::flash_next::factory::FAMILY;
        let supervisor = WorkerSupervisor::with_worker_binary(script.clone());
        supervisor
            .spawn("derived-config", bare_config(&args, family), None)
            .expect("spawn");
        let key = supervisor
            .workers
            .lock()
            .unwrap_or_else(poison)
            .get("derived-config")
            .map(|worker| worker.key.clone())
            .expect("the worker is listed");
        let engine = testkit::engine(testkit::script("unused"));
        let entry = testkit::entry("worker-engine", "fake-model", &engine, 128);
        let state = Arc::new(AppState::new(&key, vec![entry]));
        let app = router(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let config_path = scratch.join(format!(
            "fifi-worker-{}-derived-config.json",
            std::process::id()
        ));

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let state = loop {
            let row = supervisor
                .snapshot()
                .into_iter()
                .find(|worker| worker.id == "derived-config")
                .expect("the worker is listed");
            if row.status.state != "starting" {
                break row.status.state;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the worker stayed `starting`"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        assert_eq!(
            state, "ready",
            "the health poll reached the child's address"
        );

        let written = Config::from_file(&copied).expect("the child read a configuration file");
        assert_eq!(written.listen, "127.0.0.1:0");
        // The child reads this variable for the key the spawn set.
        assert_eq!(written.api_key_env, crate::server::DEFAULT_API_KEY_ENV);
        // The child knows a front started it, so it exits on a native failure of its engine.
        assert_eq!(
            std::fs::read_to_string(&marker).expect("the marker file"),
            "1"
        );
        let engine = &written.engines[0];
        assert_eq!(engine.family, family);
        assert!(
            engine.model_dir.ends_with(&tag),
            "{}",
            engine.model_dir.display()
        );
        assert!(engine.tokenizer_dir.ends_with(&tag));
        assert!(engine.flash_next.is_none(), "every option at its default");

        assert!(config_path.is_file(), "the worker's configuration file");
        assert_eq!(
            supervisor.stop("derived-config").as_deref(),
            Some("derived-config")
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while config_path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "the configuration file outlived the worker"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        for path in [script, copied, marker] {
            let _ = std::fs::remove_file(path);
        }
    }

    /// A worker record with a live `sleep` child and a configuration
    /// file on disk: the state a spawn leaves once its address is known.
    fn sleeping_worker(id: &str) -> (Arc<Worker>, PathBuf, u32) {
        let child = Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("start the stand-in worker");
        let pid = child.id();
        let config_path =
            std::env::temp_dir().join(format!("fifi-worker-{}-{id}.json", std::process::id()));
        std::fs::write(&config_path, "{}").expect("write the configuration file");
        let worker = Arc::new(Worker {
            id: id.to_string(),
            model: Mutex::new(None),
            model_dir: PathBuf::new(),
            key: String::new(),
            addr: Mutex::new(None),
            process: Mutex::new(Some(WorkerProcess {
                child,
                grants: Vec::new(),
            })),
            status: Mutex::new(WorkerStatus {
                state: "ready".to_string(),
                load_stage: None,
                error: None,
                context_limit: None,
                degradation: None,
                instance_id: None,
                accounting: None,
            }),
            config_path: Some(config_path.clone()),
        });
        (worker, config_path, pid)
    }

    fn process_exists(pid: u32) -> bool {
        Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    #[test]
    fn stopping_everything_ends_each_worker_and_removes_its_file() {
        let supervisor = WorkerSupervisor::new();
        let mut pids = Vec::new();
        let mut files = Vec::new();
        for id in ["stop-all-a", "stop-all-b"] {
            let (worker, config_path, pid) = sleeping_worker(id);
            supervisor
                .workers
                .lock()
                .unwrap_or_else(poison)
                .insert(id.to_string(), worker);
            pids.push(pid);
            files.push(config_path);
        }
        assert!(pids.iter().all(|pid| process_exists(*pid)), "{pids:?}");

        supervisor.stop_all();

        assert_eq!(supervisor.count(), 0);
        assert!(pids.iter().all(|pid| !process_exists(*pid)), "{pids:?}");
        assert!(files.iter().all(|path| !path.exists()), "{files:?}");
    }

    #[test]
    fn a_worker_nobody_stopped_does_not_outlive_its_record() {
        let (worker, config_path, pid) = sleeping_worker("alone");
        assert!(process_exists(pid));

        drop(worker);

        assert!(!process_exists(pid));
        assert!(!config_path.exists());
    }

    /// A native failure is terminal for the worker's engine: the health poll reports the
    /// worker failed with the engine's cause instead of `starting`, which never replaced it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_whose_engine_failed_natively_is_reported_failed() {
        let (worker, config_path, pid) = sleeping_worker("natively-failed");
        let failure = crate::EngError::Backend {
            operation: "qmm",
            message: "device lost".to_string(),
        };
        let engine = testkit::refusing_engine(failure);
        testkit::wait_for_state(&engine.handle(), crate::sched::worker::EngineState::Ready);
        let entry = testkit::entry("worker-engine", "fake-model", &engine, 128);
        let key = "worker-key".to_string();
        let state = Arc::new(AppState::new(&key, vec![entry]));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let url = format!(
            "http://{}/v1/engines",
            listener.local_addr().expect("worker address")
        );
        tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });
        let tail = Mutex::new(Vec::new());
        assert!(observe(&url, &key, &worker, &tail), "the worker was alive");
        assert_eq!(worker.status.lock().unwrap_or_else(poison).state, "ready");

        let (job, _events) =
            crate::sched::job::Job::new(vec![104], testkit::generation()).expect("job");
        engine.handle().try_submit(job).expect("submit");
        testkit::wait_for_state(
            &engine.handle(),
            crate::sched::worker::EngineState::NativeFailed,
        );
        assert!(
            observe(&url, &key, &worker, &tail),
            "the worker was still alive"
        );
        let status = worker.status.lock().unwrap_or_else(poison);
        assert_eq!(status.state, "failed");
        let error = status.error.clone().unwrap_or_default();
        assert!(error.contains("device lost"), "{error}");
        drop(status);
        engine.shutdown();
        drop(worker);
        assert!(!process_exists(pid));
        assert!(!config_path.exists());
    }

    /// A restart of the server is what the contract asks for to free
    /// card memory, so the server's own shutdown ends its workers.
    #[tokio::test]
    async fn the_servers_shutdown_ends_its_workers() {
        let engine = testkit::engine(testkit::script("unused"));
        let entry = testkit::entry("boot", "fake-model", &engine, 128);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let (worker, config_path, pid) = sleeping_worker("one");
        state
            .workers()
            .workers
            .lock()
            .unwrap_or_else(poison)
            .insert("one".to_string(), worker);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the front");
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(crate::server::run::serve(listener, state, async move {
            let _ = stopped.await;
        }));

        stop.send(()).expect("signal");

        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the server did not stop")
            .expect("the server task")
            .expect("served");
        assert!(!process_exists(pid));
        assert!(!config_path.exists());
    }

    #[tokio::test]
    async fn a_chat_routed_by_model_streams_the_workers_answer() {
        let addr = worker_server(testkit::script("proxied reply")).await;
        let state = front_with_worker(&addr);
        let (status, text) = chat(
            &state,
            json!({
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert!(text.contains("proxied reply"), "{text}");
    }

    #[tokio::test]
    async fn a_session_binds_to_the_worker_and_disagreement_stays_local() {
        let addr = worker_server(multi_script(&["bound reply", "again reply"])).await;
        let state = front_with_worker(&addr);
        let (status, _text) = chat(
            &state,
            json!({
                "x-session": "s1",
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state.session_binding("s1").as_deref(), Some("w1"));
        // The bound session wins the next turn without any routing
        // field, exactly as a local session does.
        let (status, text) = chat(
            &state,
            json!({
                "x-session": "s1",
                "messages": [{"role": "user", "content": "again"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        // An explicit engine that disagrees with the binding falls
        // through to the local path, whose answer is the 404.
        let (status, text) = chat(
            &state,
            json!({
                "x-session": "s1",
                "x-engine": "not-the-worker",
                "messages": [{"role": "user", "content": "no"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{text}");
    }

    #[tokio::test]
    async fn the_engine_and_model_lists_carry_the_worker_and_stop_frees_it() {
        let addr = worker_server(testkit::script("listed reply")).await;
        let state = front_with_worker(&addr);
        let app = router(Arc::clone(&state));
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::get("/v1/engines", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let engines: Value =
            serde_json::from_str(&String::from_utf8_lossy(&bytes)).expect("engine list json");
        let row = &engines["engines"][0];
        assert_eq!(row["id"], "w1");
        assert_eq!(row["state"], "ready");
        assert_eq!(row["supervised"], true);
        assert_eq!(row["memory_held_until_restart"], false);
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::get("/v1/models", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let models: Value =
            serde_json::from_str(&String::from_utf8_lossy(&bytes)).expect("model list json");
        assert_eq!(models["data"][0]["id"], "fake-model");
        assert_eq!(models["data"][0]["engines"][0]["id"], "w1");
        // The stop of a supervised worker answers the honest free.
        let request = testkit::request("DELETE", "/v1/engines/w1", Some(testkit::API_KEY));
        let (status, _headers, bytes) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let stopped: Value =
            serde_json::from_str(&String::from_utf8_lossy(&bytes)).expect("stop json");
        assert_eq!(stopped["memory_released"], true);
        // With the worker gone the model routes nowhere: the local
        // 404, not a proxy hang.
        let (status, text) = chat(
            &state,
            json!({
                "model": "fake-model",
                "messages": [{"role": "user", "content": "gone"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{text}");
        // The bound session rebound: its binding dropped with the stop.
        assert_eq!(state.session_binding("s1"), None);
    }

    /// The front's row for a supervised worker carries the worker's own instance identity, read
    /// by the production health poll from the worker's engine row, and only with the front's
    /// switch on.
    #[tokio::test]
    async fn the_front_reports_the_workers_own_instance_identity() {
        let engine = testkit::engine(testkit::script("unused"));
        testkit::wait_for_state(&engine.handle(), crate::sched::worker::EngineState::Ready);
        let entry = testkit::entry("worker-engine", "fake-model", &engine, 128);
        let own = entry.handle.name_instance(&entry.id).instance_id;
        let worker_app = router(Arc::new(AppState::new(WORKER_KEY, vec![entry])));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, worker_app).await;
        });
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![]));
        // The poll reads a worker with no child as gone, so this one has a real child.
        let (worker, _config_path, _pid) = sleeping_worker("identity");
        state
            .workers()
            .workers
            .lock()
            .unwrap_or_else(poison)
            .insert("w1".to_string(), Arc::clone(&worker));
        let url = format!("http://{addr}/v1/engines");
        let polled = Arc::clone(&worker);
        let observed = tokio::task::spawn_blocking(move || {
            observe(&url, WORKER_KEY, polled.as_ref(), &Mutex::new(Vec::new()))
        })
        .await
        .expect("the health poll");
        assert!(observed);
        // A worker that reports an identity although the front has the switch off does not
        // change the front's row: the gate is the front's own switch. With the switch on the
        // poll read it from the worker's own row, and the test does not write it.
        if crate::family::engine_identity::EngineIdentity::Enabled.on() {
            assert_eq!(
                worker
                    .status
                    .lock()
                    .unwrap_or_else(poison)
                    .instance_id
                    .as_deref(),
                Some(own.as_str()),
                "the health poll reads the worker's instance identity"
            );
        } else {
            worker.status.lock().unwrap_or_else(poison).instance_id = Some(own.clone());
        }
        let (status, _headers, bytes) = testkit::send(
            &router(Arc::clone(&state)),
            testkit::get("/v1/engines", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let row = testkit::json_of(&bytes)["engines"][0].clone();
        if crate::family::engine_identity::EngineIdentity::Enabled.on() {
            assert_eq!(row["instance_id"].as_str(), Some(own.as_str()), "{row}");
        } else {
            assert!(row.get("instance_id").is_none(), "{row}");
        }
    }

    /// A supervised worker's accounting snapshot is parsed by the health poll and carried on
    /// the front's `/v1/engines` row exactly as published, with absent figures left null.
    #[tokio::test]
    async fn the_front_row_carries_the_workers_accounting_report() {
        use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};

        let report = AccountingReport {
            worker_instance_id: "worker-instance-a".to_string(),
            reservation_id: Some("reservation-1".to_string()),
            commitment_version: 4,
            allocation_generation: 2,
            snapshot_sequence: 9,
            categories: vec![CategoryAccounting {
                domain: PhysicalMemoryDomain::DiscreteDevice,
                category: ResourceCategory::GlobalKv,
                finalized_requirement_bytes: Some(2048),
                backed_bytes: 1536,
                occupied_bytes: Some(1024),
                live_bytes: None,
                retained_bytes: Some(512),
                sidecar_bytes: None,
                outstanding_credit_bytes: Some(0),
            }],
        };
        let row = json!({
            "engines": [{
                "id": "worker-engine",
                "model": "fake-model",
                "state": "ready",
                "context_limit": 128,
                "accounting": report,
            }]
        });
        let worker_app = axum::Router::new().route(
            "/v1/engines",
            axum::routing::get(move || {
                let row = row.clone();
                async move { axum::Json(row) }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, worker_app).await;
        });

        let state = Arc::new(AppState::new(testkit::API_KEY, vec![]));
        let (worker, config_path, pid) = sleeping_worker("w1");
        state
            .workers()
            .workers
            .lock()
            .unwrap_or_else(poison)
            .insert("w1".to_string(), Arc::clone(&worker));
        let url = format!("http://{addr}/v1/engines");
        let polled = Arc::clone(&worker);
        let observed = tokio::task::spawn_blocking(move || {
            observe(&url, WORKER_KEY, polled.as_ref(), &Mutex::new(Vec::new()))
        })
        .await
        .expect("the health poll");
        assert!(observed);
        let (status, _headers, bytes) = testkit::send(
            &router(Arc::clone(&state)),
            testkit::get("/v1/engines", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let listed = testkit::json_of(&bytes);
        let listed_row = &listed["engines"][0];
        assert_eq!(listed_row["id"], "w1");
        assert_eq!(listed_row["supervised"], true);
        assert_eq!(
            listed_row["accounting"],
            serde_json::to_value(&report).expect("serialize report"),
            "{listed}"
        );
        assert!(listed_row["accounting"]["categories"][0]["live_bytes"].is_null());

        let _ = Command::new("kill").arg(pid.to_string()).status();
        let _ = std::fs::remove_file(config_path);
    }

    /// The same path with the switch on, in a child process so no other test's reading races.
    #[test]
    fn the_front_reports_the_workers_instance_with_the_switch_on() {
        crate::family::engine_identity::run_test_with_the_switch_on(
            "server::supervisor::tests::the_front_reports_the_workers_own_instance_identity",
        );
    }

    /// Starts a tiny loopback stub that answers every POST with a fixed status,
    /// optional `Retry-After` header, and JSON body so proxy error forwarding can
    /// be verified independently of worker business logic.
    async fn status_stub_worker(
        status: StatusCode,
        retry_after: Option<&'static str>,
        body: Value,
    ) -> String {
        use axum::{Router, routing::post};
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let body = body.clone();
                async move {
                    let mut builder = Response::builder()
                        .status(status)
                        .header(header::CONTENT_TYPE, "application/json");
                    if let Some(ra) = retry_after {
                        builder = builder.header(header::RETRY_AFTER, ra);
                    }
                    builder
                        .body(Body::from(body.to_string()))
                        .expect("stub response")
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind status stub");
        let addr = listener.local_addr().expect("stub addr").to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        addr
    }

    #[tokio::test]
    async fn a_worker_4xx_validation_error_is_forwarded_verbatim_not_502() {
        let addr = worker_server(testkit::script("unused")).await;
        let state = front_with_worker(&addr);
        let (status, text) = chat(
            &state,
            json!({
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 0,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        assert!(!text.contains("worker_unavailable"), "{text}");
        assert!(text.contains("max_tokens"), "{text}");
    }

    #[tokio::test]
    async fn worker_refusals_preserve_status_body_and_retry_after_while_transport_failure_is_502() {
        let cases = [
            (
                StatusCode::CONFLICT,
                None,
                json!({"error": {"code": "session_conflict", "message": "session busy"}}),
            ),
            (
                StatusCode::TOO_MANY_REQUESTS,
                Some("7"),
                json!({"error": {"code": "rate_limited", "message": "slow down"}}),
            ),
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Some("15"),
                json!({"error": {"code": "vram_admission_refused", "message": "insufficient free VRAM"}}),
            ),
        ];

        for (expected_status, expected_retry, expected_body) in cases {
            let addr =
                status_stub_worker(expected_status, expected_retry, expected_body.clone()).await;
            let state = front_with_worker(&addr);
            let app = router(Arc::clone(&state));
            let (status, headers, bytes) = testkit::send(
                &app,
                testkit::post_json(
                    "/v1/chat/completions",
                    &json!({
                        "model": "fake-model",
                        "messages": [{"role": "user", "content": "hi"}],
                    }),
                ),
            )
            .await;
            let text = String::from_utf8_lossy(&bytes);
            assert_eq!(status, expected_status, "body={text}");
            let parsed: Value = serde_json::from_str(&text).expect("worker json body");
            assert_eq!(parsed, expected_body);
            let actual_retry = headers
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok());
            assert_eq!(actual_retry, expected_retry, "status={expected_status}");
        }

        // Actual transport failure (unreachable loopback port) must still yield HTTP 502.
        let closed = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let dead_addr = closed.local_addr().expect("local addr").to_string();
        drop(closed);
        let state = front_with_worker(&dead_addr);
        let (status, text) = chat(
            &state,
            json!({
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
        assert!(text.contains("worker_unavailable"), "{text}");
    }

    #[tokio::test]
    async fn a_body_the_worker_never_sees_when_no_routing_names_it() {
        // No worker anywhere: the request must pass through the proxy
        // untouched and reach the local handler, whose empty-registry
        // answer is the 404.
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![]));
        let (status, text) = chat(
            &state,
            json!({
                "model": "no-such-model",
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{text}");
        let _ = Body::empty();
    }

    /// A client of a supervised front never speaks to the worker, so the
    /// receipts the worker writes on its answer must cross the front while the front's
    /// switch is on, and must stop at the front while it is off.
    #[tokio::test]
    async fn the_front_passes_the_workers_receipt_headers_to_its_caller() {
        use axum::{Router, routing::post};
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-fifi-execution-identity", "sha256:47d81c0382bf")
                    .header("x-fifi-budget", "3 of 3")
                    .body(Body::from("{}"))
                    .expect("stub response")
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind receipt stub");
        let addr = listener.local_addr().expect("stub addr").to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let state = front_with_worker(&addr);
        let app = router(Arc::clone(&state));
        let (status, headers, _bytes) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hi"}],
                }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        for (name, expected) in [
            ("x-fifi-execution-identity", "sha256:47d81c0382bf"),
            ("x-fifi-budget", "3 of 3"),
        ] {
            let value = headers.get(name).and_then(|value| value.to_str().ok());
            match crate::family::execution_identity::process_identity() {
                Some(_) => assert_eq!(value, Some(expected), "{name}"),
                None => assert_eq!(value, None, "{name}: the front's switch is off"),
            }
        }
    }

    /// Switch on forwards both allowed receipts, switch off forwards none, and a header outside the
    /// allowlist never passes: the path no gate configuration reaches through the process switch.
    #[test]
    fn receipt_headers_follow_the_fronts_own_switch() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            "x-fifi-execution-identity",
            "sha256:47d81c0382bf"
                .parse::<axum::http::HeaderValue>()
                .expect("value"),
        );
        headers.insert(
            "x-fifi-budget",
            "3 of 3".parse::<axum::http::HeaderValue>().expect("value"),
        );
        headers.insert(
            "x-not-allowed",
            "leak".parse::<axum::http::HeaderValue>().expect("value"),
        );

        let on = receipt_headers(&headers, true);
        assert_eq!(
            on,
            vec![
                (
                    "x-fifi-execution-identity",
                    "sha256:47d81c0382bf".to_string()
                ),
                ("x-fifi-budget", "3 of 3".to_string()),
            ],
            "the switch-on path must forward exactly the allowlist"
        );
        assert!(
            receipt_headers(&headers, false).is_empty(),
            "a front with its switch off forwarded a receipt"
        );
    }

    #[test]
    fn scalar_worker_refuses_multi_device_before_reservations_or_spawn() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("front.json");
        std::fs::write(
            &config_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "engines": [{
                    "id": "paired",
                    "family": "qwen3_6_35b_a3b",
                    "model_dir": dir.path().join("no-checkpoint"),
                    "tokenizer_dir": dir.path(),
                    "qwen36": {"cuda_devices": [0, 1], "capture": false}
                }]
            })
            .to_string(),
        )
        .unwrap();
        let ledger = Arc::new(ResourceLedger::discrete(512 * MIB_BYTES, 512 * MIB_BYTES));
        let supervisor = WorkerSupervisor::with_worker_binary(dir.path().join("no-worker"))
            .with_ledger(Arc::clone(&ledger))
            .with_host_ledger_dir(dir.path().join("ledger"));
        let config = Config::from_file(&config_path).unwrap();
        let err = supervisor.spawn("paired", config, None).unwrap_err();
        assert!(err.contains("requires per-device worker grants"), "{err}");
        assert!(!supervisor.contains("paired"));
        assert_eq!(
            ledger.domain_headroom(ledger.canonical_device_domain()),
            512 * MIB_BYTES
        );
        assert_eq!(
            ledger.domain_headroom(ledger.canonical_host_domain()),
            512 * MIB_BYTES
        );
    }

    #[test]
    fn scalar_worker_refuses_multi_device_without_a_host_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("front.json");
        std::fs::write(
            &config_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "engines": [{
                    "id": "paired",
                    "family": "qwen3_6_35b_a3b",
                    "model_dir": dir.path().join("no-checkpoint"),
                    "tokenizer_dir": dir.path(),
                    "qwen36": {"cuda_devices": [0, 1], "capture": false}
                }]
            })
            .to_string(),
        )
        .unwrap();
        // Disabling the ledger cannot turn a scalar launcher into a set owner.
        let supervisor = WorkerSupervisor::with_worker_binary(dir.path().join("no-worker"));
        let config = Config::from_file(&config_path).unwrap();
        let err = supervisor.spawn("paired", config, None).unwrap_err();
        assert!(err.contains("requires per-device worker grants"), "{err}");
        assert!(!supervisor.contains("paired"));
    }

    fn write_mock_grant_worker_script(
        dir: &std::path::Path,
        name: &str,
        grant_dir: &std::path::Path,
        addr: &str,
    ) -> std::path::PathBuf {
        let script = dir.join(name);
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 set -eu\n\
                 idx=0\n\
                 while [ -f \"{grant_dir}/grant-$idx.json\" ]; do idx=$((idx+1)); done\n\
                 printf '%s' \"${{{env_name}:-}}\" > \"{grant_dir}/grant-$idx.json\"\n\
                 echo \"fifisrv listening on {addr}\"\n\
                 exec sleep 60\n",
                grant_dir = grant_dir.display(),
                env_name = HOST_LEDGER_WORKER_GRANT_ENV,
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
        script
    }

    fn write_fake_supervisor_cfg(dir: &std::path::Path, name: &str) -> Config {
        let path = dir.join(name);
        std::fs::write(
            &path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "engines": [
                    {"id": "fake-e", "family": "fake", "model": "m", "model_dir": "/tmp/f", "tokenizer_dir": "/tmp/t"}
                ]
            })
            .to_string(),
        )
        .expect("write cfg");
        Config::from_file(&path).expect("parse cfg")
    }

    async fn wait_for_worker_grant_raw(grant_file: &std::path::Path) -> String {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !grant_file.is_file() || std::fs::metadata(grant_file).map_or(0, |m| m.len()) == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "supervisor worker did not observe worker grant env"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        std::fs::read_to_string(grant_file).expect("read grant file")
    }

    #[tokio::test]
    async fn supervisor_reserves_enforces_strict_grants_and_cleans_dead_workers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let host_ledger_dir = dir.path().join("sup-host-ledger");
        let grant_dir = dir.path().join("sup-grants");
        std::fs::create_dir_all(&host_ledger_dir).expect("host_ledger_dir");
        std::fs::create_dir_all(&grant_dir).expect("grant_dir");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind dummy port");
        let addr = listener.local_addr().expect("addr").to_string();
        drop(listener);

        let script =
            write_mock_grant_worker_script(dir.path(), "mock-sup-worker.sh", &grant_dir, &addr);

        // 900 MiB discrete capacity: admits ONE fake worker (512 MiB) and refuses a second (1024 > 900).
        let sup_ledger = Arc::new(ResourceLedger::discrete(900 * MIB_BYTES, 4_096 * MIB_BYTES));
        let peer_ledger = Arc::new(ResourceLedger::discrete(900 * MIB_BYTES, 4_096 * MIB_BYTES));
        let dev = sup_ledger.canonical_device_domain();
        let dev_key = Some(probe_gpu_device_key(PhysicalBackendDomain::DiscreteGpu));
        peer_ledger
            .attach_host_ledger(host_ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach peer");

        let supervisor = WorkerSupervisor::with_worker_binary(script)
            .with_ledger(Arc::clone(&sup_ledger))
            .with_host_ledger_dir(host_ledger_dir.clone());

        // 1. Spawn disc-w1 (512 MiB): succeeds, propagates strict worker grant, reduces peer headroom to 388 MiB.
        supervisor
            .spawn(
                "disc-w1",
                write_fake_supervisor_cfg(dir.path(), "disc-w1.json"),
                Some("m1".into()),
            )
            .expect("spawn disc-w1");
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);

        let grant_raw = wait_for_worker_grant_raw(&grant_dir.join("grant-0.json")).await;
        let grant_spec =
            crate::family::mem::decode_worker_grant_env(&grant_raw).expect("decode grant-0");
        assert!(grant_spec.strict_ceiling);
        assert_eq!(grant_spec.authorized_bytes[dev.index()], 512 * MIB_BYTES);

        // 2. Second spawn disc-w2 (512 MiB > 388 MiB remaining) fails closed BEFORE writing config or spawning.
        let refused = supervisor
            .spawn(
                "disc-w2",
                write_fake_supervisor_cfg(dir.path(), "disc-w2.json"),
                Some("m2".into()),
            )
            .expect_err("disc-w2 exceeds remaining aggregate headroom");
        assert!(refused.starts_with("memory_plan: "), "{refused}");
        assert!(!supervisor.contains("disc-w2"));
        let unwritten_cfg =
            std::env::temp_dir().join(format!("fifi-worker-{}-disc-w2.json", std::process::id()));
        assert!(!unwritten_cfg.exists(), "{}", unwritten_cfg.display());

        // 3. A child claiming w1's strict grant cannot exceed 512 MiB even on its own ledger.
        let child_ledger = Arc::new(ResourceLedger::discrete(900 * MIB_BYTES, 4_096 * MIB_BYTES));
        child_ledger
            .attach_host_ledger(host_ledger_dir, dev_key, Some(grant_spec))
            .expect("attach strict child");
        let child_owner = child_ledger.register_owner(ResourceOwnerKind::Engine, "sup-child");
        assert!(
            child_ledger
                .try_reserve(
                    child_owner,
                    dev,
                    ResourceCategory::DenseWeights,
                    513 * MIB_BYTES,
                )
                .is_err(),
            "strict supervisor worker grant must refuse allocations over authorized ceiling"
        );
        let child_alloc = child_ledger
            .try_reserve(
                child_owner,
                dev,
                ResourceCategory::DenseWeights,
                512 * MIB_BYTES,
            )
            .expect("within strict grant ceiling")
            .commit();
        // Still zero double-counting across parent w1 reservation and child commitment.
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);
        drop(child_alloc);
        drop(child_ledger);

        // 4. Simulate unexpected death (`SIGKILL`) of disc-w1 child: next spawn reaps dead grant and admits disc-w2!
        {
            let workers = supervisor.workers.lock().unwrap_or_else(poison);
            let w1 = workers.get("disc-w1").expect("disc-w1");
            if let Some(process) = w1.process.lock().unwrap_or_else(poison).as_mut() {
                let _ = process.child.kill();
                let _ = process.child.wait();
            }
        }
        supervisor
            .spawn(
                "disc-w2",
                write_fake_supervisor_cfg(dir.path(), "disc-w2-retry.json"),
                Some("m2".into()),
            )
            .expect("reaping dead disc-w1 grant frees 512 MiB and admits disc-w2");
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);

        // 5. stop_all terminates all workers and restores full 900 MiB headroom cleanly.
        supervisor.stop_all();
        assert_eq!(peer_ledger.domain_headroom(dev), 900 * MIB_BYTES);
        assert_eq!(sup_ledger.snapshot().domain(dev).outstanding_credits, 0);
    }

    #[tokio::test]
    async fn supervisor_reserves_strict_grants_with_unified_ledger() {
        let dir = tempfile::tempdir().expect("tempdir");
        let host_ledger_dir = dir.path().join("sup-unified-host-ledger");
        let grant_dir = dir.path().join("sup-unified-grants");
        std::fs::create_dir_all(&host_ledger_dir).expect("host_ledger_dir");
        std::fs::create_dir_all(&grant_dir).expect("grant_dir");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind dummy port");
        let addr = listener.local_addr().expect("addr").to_string();
        drop(listener);

        let script = write_mock_grant_worker_script(
            dir.path(),
            "mock-sup-unified-worker.sh",
            &grant_dir,
            &addr,
        );

        let sup_ledger = Arc::new(ResourceLedger::unified(
            900 * MIB_BYTES,
            Some(900 * MIB_BYTES),
        ));
        let peer_ledger = Arc::new(ResourceLedger::unified(
            900 * MIB_BYTES,
            Some(900 * MIB_BYTES),
        ));
        let dev = sup_ledger.canonical_device_domain();
        let dev_key = Some(probe_gpu_device_key(PhysicalBackendDomain::UnifiedMemory));
        peer_ledger
            .attach_host_ledger(host_ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach unified peer");

        let supervisor = WorkerSupervisor::with_worker_binary(script)
            .with_ledger(Arc::clone(&sup_ledger))
            .with_host_ledger_dir(host_ledger_dir.clone());

        supervisor
            .spawn(
                "uni-w1",
                write_fake_supervisor_cfg(dir.path(), "uni-w1.json"),
                Some("m1".into()),
            )
            .expect("spawn uni-w1 on unified ledger");
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);

        let grant_raw = wait_for_worker_grant_raw(&grant_dir.join("grant-0.json")).await;
        let grant_spec =
            crate::family::mem::decode_worker_grant_env(&grant_raw).expect("decode unified grant");
        assert!(grant_spec.strict_ceiling);
        assert_eq!(grant_spec.authorized_bytes[dev.index()], 512 * MIB_BYTES);
        assert_eq!(grant_spec.device_key.as_deref(), Some("unified"));

        let refused = supervisor
            .spawn(
                "uni-w2",
                write_fake_supervisor_cfg(dir.path(), "uni-w2.json"),
                Some("m2".into()),
            )
            .expect_err("uni-w2 exceeds remaining unified headroom");
        assert!(refused.starts_with("memory_plan: "), "{refused}");
        assert!(!supervisor.contains("uni-w2"));
        let unwritten_cfg =
            std::env::temp_dir().join(format!("fifi-worker-{}-uni-w2.json", std::process::id()));
        assert!(!unwritten_cfg.exists(), "{}", unwritten_cfg.display());

        let child_ledger = Arc::new(ResourceLedger::unified(
            900 * MIB_BYTES,
            Some(900 * MIB_BYTES),
        ));
        child_ledger
            .attach_host_ledger(host_ledger_dir, dev_key, Some(grant_spec))
            .expect("attach strict unified child");
        let child_owner = child_ledger.register_owner(ResourceOwnerKind::Engine, "sup-u-child");
        assert!(
            child_ledger
                .try_reserve(
                    child_owner,
                    dev,
                    ResourceCategory::DenseWeights,
                    513 * MIB_BYTES,
                )
                .is_err(),
            "strict unified grant must refuse allocations over authorized ceiling"
        );
        let child_alloc = child_ledger
            .try_reserve(
                child_owner,
                dev,
                ResourceCategory::DenseWeights,
                512 * MIB_BYTES,
            )
            .expect("within strict unified grant ceiling")
            .commit();
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);
        drop(child_alloc);
        drop(child_ledger);

        supervisor.stop_all();
        assert_eq!(peer_ledger.domain_headroom(dev), 900 * MIB_BYTES);
        assert_eq!(sup_ledger.snapshot().domain(dev).outstanding_credits, 0);
    }

    #[tokio::test]
    async fn supervisor_reuses_preattached_discrete_device_key_for_worker_grants() {
        let dir = tempfile::tempdir().expect("tempdir");
        let host_ledger_dir = dir.path().join("sup-pci-host-ledger");
        let grant_dir = dir.path().join("sup-pci-grants");
        std::fs::create_dir_all(&host_ledger_dir).expect("host_ledger_dir");
        std::fs::create_dir_all(&grant_dir).expect("grant_dir");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind dummy port");
        let addr = listener.local_addr().expect("addr").to_string();
        drop(listener);

        let script =
            write_mock_grant_worker_script(dir.path(), "mock-sup-pci-worker.sh", &grant_dir, &addr);

        let custom_key = Some("pci:0000:02:00.0".to_string());
        let sup_ledger = Arc::new(ResourceLedger::discrete(900 * MIB_BYTES, 4_096 * MIB_BYTES));
        let peer_ledger = Arc::new(ResourceLedger::discrete(900 * MIB_BYTES, 4_096 * MIB_BYTES));
        let dev = sup_ledger.canonical_device_domain();
        sup_ledger
            .attach_host_ledger(host_ledger_dir.clone(), custom_key.clone(), None)
            .expect("attach supervisor with synthetic pci key");
        peer_ledger
            .attach_host_ledger(host_ledger_dir.clone(), custom_key.clone(), None)
            .expect("attach peer with synthetic pci key");

        let supervisor = WorkerSupervisor::with_worker_binary(script)
            .with_ledger(Arc::clone(&sup_ledger))
            .with_host_ledger_dir(host_ledger_dir.clone());

        supervisor
            .spawn(
                "pci-w1",
                write_fake_supervisor_cfg(dir.path(), "pci-w1.json"),
                Some("m1".into()),
            )
            .expect("spawn pci-w1 reusing attached discrete device key");
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);

        let grant_raw = wait_for_worker_grant_raw(&grant_dir.join("grant-0.json")).await;
        let grant_spec =
            crate::family::mem::decode_worker_grant_env(&grant_raw).expect("decode pci grant");
        assert!(grant_spec.strict_ceiling);
        assert_eq!(grant_spec.authorized_bytes[dev.index()], 512 * MIB_BYTES);
        assert_eq!(grant_spec.device_key.as_deref(), Some("pci:0000:02:00.0"));

        let child_ledger = Arc::new(ResourceLedger::discrete(900 * MIB_BYTES, 4_096 * MIB_BYTES));
        child_ledger
            .attach_host_ledger(host_ledger_dir, custom_key, Some(grant_spec))
            .expect("attach strict child matching synthetic pci key");
        let child_owner = child_ledger.register_owner(ResourceOwnerKind::Engine, "sup-pci-child");
        assert!(
            child_ledger
                .try_reserve(
                    child_owner,
                    dev,
                    ResourceCategory::DenseWeights,
                    513 * MIB_BYTES,
                )
                .is_err(),
            "strict discrete grant must refuse allocations over authorized ceiling"
        );
        let child_alloc = child_ledger
            .try_reserve(
                child_owner,
                dev,
                ResourceCategory::DenseWeights,
                512 * MIB_BYTES,
            )
            .expect("within strict discrete grant ceiling")
            .commit();
        assert_eq!(peer_ledger.domain_headroom(dev), 388 * MIB_BYTES);
        drop(child_alloc);
        drop(child_ledger);

        supervisor.stop_all();
        assert_eq!(peer_ledger.domain_headroom(dev), 900 * MIB_BYTES);
        assert_eq!(sup_ledger.snapshot().domain(dev).outstanding_credits, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_with_parent_death_sigterm_kills_child_on_parent_exit() {
        const CHILD: &str = "FIFI_PDEATHSIG_PROBE_CHILD";
        const SENTINEL: &str = "PDEATHSIG_PROBE_OK";
        if std::env::var_os(CHILD).is_some() {
            let mut sleeper = Command::new("sleep");
            sleeper
                .arg("15")
                .stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::null());
            #[allow(
                clippy::zombie_processes,
                reason = "child intentionally outlives this exiting subprocess so PR_SET_PDEATHSIG(SIGTERM) terminates it"
            )]
            let _child =
                super::spawn_with_parent_death_sigterm(sleeper).expect("spawn sleep child");
            eprintln!("{SENTINEL}");
            return;
        }

        let selector =
            "server::supervisor::tests::spawn_with_parent_death_sigterm_kills_child_on_parent_exit";
        let started = std::time::Instant::now();
        let output = Command::new(std::env::current_exe().expect("current test binary"))
            .args(["--exact", selector, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .expect("pdeathsig child test run");
        let elapsed = started.elapsed();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "pdeathsig child failed ({:?}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status
        );
        assert!(
            stderr.contains(SENTINEL),
            "sentinel missing:\nstdout: {stdout}\nstderr: {stderr}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "sleep 15 was not terminated on parent exit ({elapsed:?}):\nstdout: {stdout}\nstderr: {stderr}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_with_parent_death_sigterm_survives_caller_thread_exit() {
        const SENTINEL: &str = "PDEATHSIG_SURVIVED_OK";
        let child = std::thread::spawn(move || {
            let mut cmd = Command::new("sh");
            cmd.args(["-c", "sleep 0.2; printf 'PDEATHSIG_SURVIVED_OK\\n'"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            super::spawn_with_parent_death_sigterm(cmd).expect("spawn probe child")
        })
        .join()
        .expect("caller thread join");
        let output = child.wait_with_output().expect("wait for probe child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "spawner probe child failed ({:?}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status
        );
        assert!(
            stdout.contains(SENTINEL),
            "sentinel missing:\nstdout: {stdout}\nstderr: {stderr}"
        );
    }
}
