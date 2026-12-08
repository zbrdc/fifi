//! The host ledger: the host memory promises of the enginesrv processes that are inside their
//! load window, read by every host admission of the same user's enginesrv processes on the
//! machine.
//!
//! A family's load plan admits its host need against [`super::HostFacts`] once and allocates it
//! over the seconds of its load. Two processes that admit inside that window (a front loading one
//! engine while a residency or supervised worker loads another, or two fronts) each read the host
//! before the other's allocation shows in `MemAvailable`, and both pass. The ledger closes that
//! window without a second memory authority: it keeps no figure of the host. It keeps, per
//! process, the largest host figure that process admitted inside its load window, and
//! [`super::HostFacts::spare`] and [`super::HostFacts::payload_spare`] subtract the promises of
//! the other live processes. Bytes of the need that an allocation materializes inside the
//! window are reported by that allocation (`HostLedger::materialized`) and credited back to
//! the owner's later checks, so each byte is counted once. No family reports any today
//! (Inkling's text state grows after its window closes), so the report and the credit are
//! compiled into test builds only until the first production allocation reports inside a
//! window; a production promise carries the need in full. Every
//! admission caller (each family's load plan, the host store,
//! the KV disk parking, the tier plans, progressive residency) is coordinated through that one
//! subtraction and through nothing else; a refusal inside another process's window names the
//! promised bytes. The window covers the synchronous load up to the starter's return; an
//! admission that allocates right after it needs no window.
//!
//! One file per pid under one directory shared by every enginesrv process of the same user on
//! the machine: `$XDG_RUNTIME_DIR/enginesrv-host-ledger`, else the temp directory. A lane sets
//! its own `TMPDIR`, so the runtime directory is preferred; a worker inherits its front's
//! environment and resolves the same directory by the same rule. Creating and removing a file
//! are atomic, so no reader parses a half-written promise. The admission itself (inspect the
//! other promises, decide, publish this one) runs under one advisory lock per shared directory
//! ([`HostLedger::try_admission`]), so two processes that admit against room for one pass one of
//! them however close together they admit. A dead pid's file is ignored and removed by the
//! next reader, so a crashed or exited process leaves no stale promise. The window's largest
//! admitted figure stands for the plan because the plan's parts are admitted again inside it.
//! The window opens before the starter runs and closes when the load ends on whichever thread
//! runs it: a planned engine spawns its load on the engine thread and its starter returns at
//! once, so the engine thread takes the window over
//! ([`HostLedger::engine_thread_takes_window`]) and closes it
//! ([`HostLedger::engine_thread_ends`]); a synchronous starter's return closes it
//! ([`HostLedger::end_load`]).
//!
//! `FIFI_HOST_LEDGER` is the tri-state switch, `env_override.unwrap_or(qualified_default)` with
//! `qualified_default = false` until the two-load race is qualified on a device host: `1` on,
//! `0` off, unset or any other value the default. The effect is Linux-only, where the host
//! facts are read; the Mac reader keeps the unified-memory pool. The ledger does not see the
//! host load of processes that are not enginesrv; the OS floor stays the guard against them.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// The environment name of the switch.
pub(crate) const HOST_LEDGER_VAR: &str = "FIFI_HOST_LEDGER";

/// Optional environment variable naming the predictive/residency stage key transferred
/// atomically into this worker's load promise under the ledger lock.
pub(crate) const HOST_LEDGER_STAGE_KEY_ENV: &str = "FIFI_HOST_LEDGER_STAGE_KEY";

/// The lock file of the shared directory: not a pid, so no reader counts it as a promise.
const LOCK_FILE: &str = ".lock";

/// The ledger of one process: the directory every enginesrv process of the user shares, and
/// this process's pid, which names its own file.
#[derive(Debug, Clone)]
pub(crate) struct HostLedger {
    directory: PathBuf,
    pid: u32,
}

static LEDGER: OnceLock<Option<Arc<HostLedger>>> = OnceLock::new();
static WINDOW_OPEN: AtomicBool = AtomicBool::new(false);
/// Whether the open window is the engine thread's to close: set when a starter spawns the
/// load on the engine thread, cleared when that thread's load ends.
static WINDOW_ON_ENGINE_THREAD: AtomicBool = AtomicBool::new(false);
/// The open window's promise file, withdrawn when the window closes.
static WINDOW_FILE: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);
/// The open window's need: the largest figure its host admissions asked for.
static WINDOW_NEED: AtomicU64 = AtomicU64::new(0);
/// The open window's device figure: the largest plan a unified-memory device admitted. There
/// the pool is one, so the plan's bytes are a commitment of the same process.
static WINDOW_DEVICE: AtomicU64 = AtomicU64::new(0);
/// The bytes the owner has reported materialized of the window's need by the allocation that
/// materialized them ([`HostLedger::materialized`]): the largest figure reported inside the
/// window. Test builds only: no production allocation reports inside a load window yet, so a
/// production promise carries the need in full.
#[cfg(test)]
static WINDOW_MATERIALIZED: AtomicU64 = AtomicU64::new(0);
/// The ledger of the open window, which its allocations' reports publish through.
static WINDOW_LEDGER: std::sync::Mutex<Option<HostLedger>> = std::sync::Mutex::new(None);
static TEMPORARY: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

impl HostLedger {
    fn new(directory: PathBuf, pid: u32) -> Self {
        Self { directory, pid }
    }

    /// `FIFI_HOST_LEDGER` as the operator set it: `None` when unset or unrecognized.
    pub(crate) fn env_override() -> Option<bool> {
        crate::env_switch::parse_bool_word_yes_no(&std::env::var(HOST_LEDGER_VAR).ok()?)
    }

    /// Off until the two-load race is qualified on a device host.
    pub(crate) fn qualified_default() -> bool {
        false
    }

    /// Whether the ledger is on for this process.
    pub(crate) fn enabled() -> bool {
        Self::env_override().unwrap_or_else(Self::qualified_default)
    }

    /// The directory every enginesrv process of the user shares.
    pub(crate) fn shared_directory() -> PathBuf {
        std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|directory| directory.is_absolute())
            .unwrap_or_else(std::env::temp_dir)
            .join("enginesrv-host-ledger")
    }

    /// This process's ledger when the switch is on, resolved once per process.
    pub(crate) fn here() -> Option<Arc<HostLedger>> {
        LEDGER
            .get_or_init(|| {
                Self::enabled().then(|| {
                    Arc::new(HostLedger::new(
                        Self::shared_directory(),
                        std::process::id(),
                    ))
                })
            })
            .clone()
    }

    /// Whether the process-wide host ledger is enabled.
    pub(crate) fn is_active() -> bool {
        Self::here().is_some()
    }

    /// Whether the load window is open in this process.
    pub(crate) fn window_open() -> bool {
        WINDOW_OPEN.load(Ordering::SeqCst)
    }

    /// The bytes the other live processes have promised: the figures of every file but this
    /// process's whose pid is alive, plus live staged reservations not yet transferred into a load
    /// promise. A dead pid's file is removed. Fails closed on ledger I/O errors (other than a
    /// missing ledger directory before first publication).
    #[cfg_attr(
        not(any(test, target_os = "linux")),
        allow(dead_code, reason = "the Linux host facts read the ledger")
    )]
    pub(crate) fn try_others_promised_bytes() -> Result<u64, crate::EngError> {
        let current_stage = std::env::var(HOST_LEDGER_STAGE_KEY_ENV).ok();
        match Self::here() {
            Some(ledger) => ledger.try_others_promised_excluding(current_stage.as_deref()),
            None => Ok(0),
        }
    }

    /// Best-effort wrapper around [`Self::try_others_promised_bytes`] for infallible diagnostics.
    pub(crate) fn others_promised_bytes() -> u64 {
        Self::try_others_promised_bytes().unwrap_or(0)
    }

    /// Publishes a staged memory promise for `key` owned by this process until withdrawn via
    /// [`HostLedger::unstage`] or atomically superseded by a matching load promise.
    ///
    /// Returns `true` only when the lock and atomic file write succeed.
    pub(crate) fn try_stage(key: &str, bytes: u64) -> bool {
        if bytes == 0 {
            return false;
        }
        match Self::here() {
            Some(ledger) => ledger.try_record_stage(key, bytes),
            None => false,
        }
    }

    /// Withdraws a previously published staged reservation for `key` held by this process.
    pub(crate) fn unstage(key: &str) {
        if let Some(ledger) = Self::here() {
            ledger.clear_stage(key);
        }
    }

    /// Opens the load window of this process: from here to [`HostLedger::end_load`], an
    /// admission that passes promises its figure to the other processes.
    pub(crate) fn begin_load() {
        if let Some(ledger) = Self::here() {
            ledger.open_window();
        }
    }

    /// Closes the load window and withdraws this process's promise: its allocation is complete
    /// and the host figures carry it from now on. A load that runs on the engine thread keeps
    /// the window open here ([`HostLedger::engine_thread_takes_window`]); that thread closes it.
    pub(crate) fn end_load() {
        if WINDOW_ON_ENGINE_THREAD.load(Ordering::SeqCst) {
            return;
        }
        Self::close_process_window("the starter's load call returned");
    }

    /// Hands the open window to the engine thread that runs the load: the planned engines spawn
    /// the load on their thread and the starter returns before it ends, so the starter's return
    /// must not close the window. Nothing changes when no window is open.
    pub(crate) fn engine_thread_takes_window() {
        if Self::window_open() {
            WINDOW_ON_ENGINE_THREAD.store(true, Ordering::SeqCst);
        }
    }

    /// The engine thread's load ended, ready or failed: the window closes and the promise is
    /// withdrawn.
    pub(crate) fn engine_thread_ends() {
        if WINDOW_ON_ENGINE_THREAD.swap(false, Ordering::SeqCst) {
            Self::close_process_window("the engine thread's load ended, on return or on unwind");
        }
    }

    /// Closes this process's window and withdraws its promise, leaving one line that names the
    /// release as the owner's own; a reader's removal of a dead process's file
    /// ([`HostLedger::others_promised`]) names itself differently, so a run shows which
    /// mechanism released a commitment.
    fn close_process_window(reason: &str) {
        WINDOW_OPEN.store(false, Ordering::SeqCst);
        *WINDOW_LEDGER
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = None;
        let file = WINDOW_FILE
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let Some(file) = file else {
            return;
        };
        let need = WINDOW_NEED.load(Ordering::SeqCst);
        let device = WINDOW_DEVICE.load(Ordering::SeqCst);
        let released = if need == 0 && device == 0 {
            "closed its load window with no promise".to_string()
        } else {
            #[cfg(test)]
            let materialized = Self::materialized_of_window();
            #[cfg(not(test))]
            let materialized = 0;
            format!(
                "withdrew its promise of {need} bytes ({materialized} materialized, {device} on the device)"
            )
        };
        if std::fs::remove_file(&file).is_ok() {
            eprintln!(
                "host ledger: pid {} {released} ({reason})",
                std::process::id()
            );
        }
    }

    /// Records an admission that passed: only inside the window, and the window's largest
    /// figure stands as its need.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "production callers hand stage keys via promise_for"
        )
    )]
    fn promise(&self, required: u64, what: &str) {
        self.promise_for(None, required, what);
    }

    /// Records a load promise under the caller's admission lock and atomically removes any matching
    /// staged reservation for `stage_key` so staged-to-load transfers count each byte once.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tests exercise promise transfer directly on HostLedger instances"
        )
    )]
    fn promise_for(&self, stage_key: Option<&str>, required: u64, what: &str) {
        let _ = self.try_promise_for(stage_key, required, what);
    }

    /// Fail-closed variant of [`Self::promise_for`]: publishes the updated window figure to disk
    /// before advancing `WINDOW_NEED`, returning `EngError::MemoryPlan` on write or rename failure.
    fn try_promise_for(
        &self,
        stage_key: Option<&str>,
        required: u64,
        what: &str,
    ) -> Result<(), crate::EngError> {
        if !Self::window_open() {
            return Ok(());
        }
        let next_need = WINDOW_NEED.load(Ordering::SeqCst).max(required);
        let device = WINDOW_DEVICE.load(Ordering::SeqCst);
        self.try_publish_values(next_need, device, what)?;
        WINDOW_NEED.fetch_max(required, Ordering::SeqCst);
        if let Some(key) = stage_key {
            self.clear_stage_digest_in_dir(&stage_key_digest(key));
        }
        Ok(())
    }

    /// Joins a device plan admitted on a unified-memory device to this process's promise.
    #[cfg(test)]
    fn device(&self, required: u64, what: &str) {
        let _ = self.try_device(required, what);
    }

    /// Fail-closed variant of [`Self::device`]: publishes the updated window figure to disk before
    /// advancing `WINDOW_DEVICE`.
    fn try_device(&self, required: u64, what: &str) -> Result<(), crate::EngError> {
        let need = WINDOW_NEED.load(Ordering::SeqCst);
        let next_device = WINDOW_DEVICE.load(Ordering::SeqCst).max(required);
        self.try_publish_values(need, next_device, what)?;
        WINDOW_DEVICE.fetch_max(required, Ordering::SeqCst);
        Ok(())
    }

    /// The bytes the owner has materialized of the window's need: what its allocations
    /// reported, capped at the need; 0 outside a window. A later check of the same need counts
    /// these bytes as taken already. Test builds only.
    #[cfg(test)]
    pub(crate) fn own_materialized_bytes() -> u64 {
        if !Self::window_open() {
            return 0;
        }
        Self::materialized_of_window()
    }

    #[cfg(test)]
    fn materialized_of_window() -> u64 {
        WINDOW_MATERIALIZED
            .load(Ordering::SeqCst)
            .min(WINDOW_NEED.load(Ordering::SeqCst))
    }

    /// Reports the bytes an allocation of the open window's need has materialized: the owner's
    /// later checks of that need count them as taken, and its promise file carries the smaller
    /// outstanding figure. The report must follow the allocation: a report before it credits the
    /// need's first admission with bytes still free (measured 2026-12-04: two Inkling loads
    /// admitted where one fits). The resident set cannot stand in for this figure: it also
    /// grows by the owner's reads of bytes that are not the need, and crediting those would
    /// under-reserve the need's own allocation. Nothing changes outside a window. Test builds
    /// only: the credit waits for its first production caller, an allocation that reports
    /// after it has taken the bytes (the withdrawn hook of 2026-12-04 reported before the
    /// state's admission and admitted two loads where one fits).
    #[cfg(test)]
    pub(crate) fn materialized(bytes: u64, what: &'static str) {
        if !Self::window_open() {
            return;
        }
        WINDOW_MATERIALIZED.fetch_max(bytes, Ordering::SeqCst);
        let ledger = WINDOW_LEDGER
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        if let Some(ledger) = ledger {
            let _ = ledger.try_admission_with(|| {
                ledger.publish(what);
                Ok(())
            });
        }
    }

    /// Joins a device plan's bytes to the open window's promise: on a unified-memory device the
    /// pool is one, so the next host admission of another process subtracts them. Fails closed
    /// when the promise file cannot be published while a ledger and open window are active.
    pub(crate) fn try_record_device(required: u64, what: &str) -> Result<(), crate::EngError> {
        if let Some(ledger) = Self::here()
            && Self::window_open()
        {
            ledger.try_device(required, what)?;
        }
        Ok(())
    }

    /// Writes the window's outstanding reservation: its need and device figure less what the
    /// owner has materialized of the need. Readers count each byte once, since the materialized
    /// bytes have already left `MemAvailable` (test builds; a production promise is the need
    /// in full).
    #[cfg(test)]
    fn publish(&self, what: &str) {
        let _ = self.try_publish_values(
            WINDOW_NEED.load(Ordering::SeqCst),
            WINDOW_DEVICE.load(Ordering::SeqCst),
            what,
        );
    }

    fn try_publish_values(
        &self,
        need: u64,
        device: u64,
        what: &str,
    ) -> Result<(), crate::EngError> {
        let outstanding = need.saturating_add(device);
        #[cfg(test)]
        let outstanding = outstanding.saturating_sub(Self::materialized_of_window().min(need));
        std::fs::create_dir_all(&self.directory).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to create promise directory {}: {err}",
                self.directory.display()
            ))
        })?;
        let temporary = self.directory.join(format!(
            "{}.{}.tmp",
            self.pid,
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let written = std::fs::write(&temporary, format!("{outstanding} {what}\n"))
            .and_then(|()| std::fs::rename(&temporary, self.file_of(self.pid)));
        if let Err(err) = written {
            let _ = std::fs::remove_file(&temporary);
            return Err(crate::EngError::MemoryPlan(format!(
                "host ledger: failed to publish promise in {}: {err}",
                self.directory.display()
            )));
        }
        Ok(())
    }

    /// Records an admission that passed: only inside the window, and the window's largest
    /// figure stands as its need. Removes any staged entry for `FIFI_HOST_LEDGER_STAGE_KEY`
    /// under the enclosing admission lock. Fails closed if promise publication fails.
    pub(crate) fn try_record(required: u64, what: &str) -> Result<(), crate::EngError> {
        let stage_key = std::env::var(HOST_LEDGER_STAGE_KEY_ENV).ok();
        if let Some(ledger) = Self::here() {
            ledger.try_promise_for(stage_key.as_deref(), required, what)?;
        }
        Ok(())
    }

    fn file_of(&self, pid: u32) -> PathBuf {
        self.directory.join(pid.to_string())
    }

    fn stage_file_of(&self, pid: u32, digest: &str) -> PathBuf {
        self.directory.join(format!("{pid}.stage.{digest}"))
    }

    fn try_record_stage(&self, key: &str, bytes: u64) -> bool {
        let Some(_lock) = self.lock() else {
            return false;
        };
        let digest = stage_key_digest(key);
        if std::fs::create_dir_all(&self.directory).is_err() {
            return false;
        }
        let temporary = self.directory.join(format!(
            "{}.{}.tmp",
            self.pid,
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let written = std::fs::write(&temporary, format!("{bytes} staged\n"))
            .and_then(|()| std::fs::rename(&temporary, self.stage_file_of(self.pid, &digest)));
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
            return false;
        }
        true
    }

    #[cfg(test)]
    fn record_stage(&self, key: &str, bytes: u64) {
        let _ = self.try_record_stage(key, bytes);
    }

    fn clear_stage(&self, key: &str) {
        let Some(_lock) = self.lock() else {
            return;
        };
        let _ = std::fs::remove_file(self.stage_file_of(self.pid, &stage_key_digest(key)));
    }

    fn clear_stage_digest_in_dir(&self, digest: &str) {
        let suffix = format!(".stage.{digest}");
        let Ok(entries) = std::fs::read_dir(&self.directory) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.ends_with(&suffix))
            {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// Runs one admission with the ledger lock held: the inspection of the other processes'
    /// promises, the decision and the publication of this process's promise are one step
    /// across every enginesrv process of the host. The lock is an advisory `flock` on the
    /// shared directory's lock file; the kernel releases it when the process exits, so a killed
    /// process leaves no lock behind. When the ledger switch is off, runs without a lock; when
    /// active and lock acquisition fails, fails closed with `EngError::MemoryPlan`.
    pub(crate) fn try_admission<T>(
        admit: impl FnOnce() -> Result<T, crate::EngError>,
    ) -> Result<T, crate::EngError> {
        let Some(ledger) = Self::here() else {
            return admit();
        };
        ledger.try_admission_with(admit)
    }

    fn try_admission_with<T>(
        &self,
        admit: impl FnOnce() -> Result<T, crate::EngError>,
    ) -> Result<T, crate::EngError> {
        let _lock = self.try_lock()?;
        admit()
    }

    /// The exclusive ledger lock, blocking until it is free; fails closed on filesystem or lock
    /// errors.
    fn try_lock(&self) -> Result<std::fs::File, crate::EngError> {
        std::fs::create_dir_all(&self.directory).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to create lock directory {}: {err}",
                self.directory.display()
            ))
        })?;
        let lock_path = self.directory.join(LOCK_FILE);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|err| {
                crate::EngError::MemoryPlan(format!(
                    "host ledger: failed to open lock file {}: {err}",
                    lock_path.display()
                ))
            })?;
        loop {
            match rustix::fs::flock(&file, rustix::fs::FlockOperation::LockExclusive) {
                Ok(()) => return Ok(file),
                Err(rustix::io::Errno::INTR) => continue,
                Err(err) => {
                    return Err(crate::EngError::MemoryPlan(format!(
                        "host ledger: failed to acquire lock {}: {err}",
                        lock_path.display()
                    )));
                }
            }
        }
    }

    /// Best-effort lock helper for advisory pre-staging markers.
    fn lock(&self) -> Option<std::fs::File> {
        self.try_lock().ok()
    }

    fn open_window(&self) {
        let _ = std::fs::remove_file(self.file_of(self.pid));
        *WINDOW_FILE
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(self.file_of(self.pid));
        WINDOW_NEED.store(0, Ordering::SeqCst);
        WINDOW_DEVICE.store(0, Ordering::SeqCst);
        #[cfg(test)]
        WINDOW_MATERIALIZED.store(0, Ordering::SeqCst);
        *WINDOW_LEDGER
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(self.clone());
        WINDOW_OPEN.store(true, Ordering::SeqCst);
    }

    fn close_window(&self) {
        Self::close_process_window("the ledger's window was closed by its holder");
    }

    #[cfg(test)]
    fn others_promised(&self) -> u64 {
        self.others_promised_excluding(None)
    }

    #[cfg(test)]
    fn others_promised_excluding(&self, excluding_stage_key: Option<&str>) -> u64 {
        self.try_others_promised_excluding(excluding_stage_key)
            .unwrap_or(0)
    }

    fn try_others_promised_excluding(
        &self,
        excluding_stage_key: Option<&str>,
    ) -> Result<u64, crate::EngError> {
        let entries = match std::fs::read_dir(&self.directory) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(err) => {
                return Err(crate::EngError::MemoryPlan(format!(
                    "host ledger: failed to read promise directory {}: {err}",
                    self.directory.display()
                )));
            }
        };
        let exclude_digest = excluding_stage_key.map(stage_key_digest);
        let mut sum = 0u64;
        for entry_res in entries {
            let entry = entry_res.map_err(|err| {
                crate::EngError::MemoryPlan(format!(
                    "host ledger: failed to iterate promise directory {}: {err}",
                    self.directory.display()
                ))
            })?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".tmp") {
                continue;
            }
            if let Some((pid_str, digest)) = name.split_once(".stage.") {
                let Ok(pid) = pid_str.parse::<u32>() else {
                    continue;
                };
                if !process_alive(pid) {
                    let stale = promised_bytes(&path).unwrap_or(0);
                    if std::fs::remove_file(&path).is_ok() {
                        eprintln!(
                            "host ledger: pid {} reclaimed the stale staged reservation of \
                             pid {pid} ({stale} bytes): the pid is gone",
                            self.pid
                        );
                    }
                    continue;
                }
                if exclude_digest.as_deref() == Some(digest) {
                    continue;
                }
                sum = sum.saturating_add(read_promised_bytes_checked(&path)?);
                continue;
            }
            let Ok(pid) = name.parse::<u32>() else {
                continue;
            };
            if pid == self.pid {
                continue;
            }
            if !process_alive(pid) {
                let stale = promised_bytes(&path).unwrap_or(0);
                if std::fs::remove_file(&path).is_ok() {
                    eprintln!(
                        "host ledger: pid {} reclaimed the stale promise of pid {pid} \
                         ({stale} bytes): the pid is gone",
                        self.pid
                    );
                }
                continue;
            }
            sum = sum.saturating_add(read_promised_bytes_checked(&path)?);
        }
        Ok(sum)
    }
}

fn read_promised_bytes_checked(path: &Path) -> Result<u64, crate::EngError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
            .unwrap_or(0)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(crate::EngError::MemoryPlan(format!(
            "host ledger: failed to read promise file {}: {err}",
            path.display()
        ))),
    }
}

fn stage_key_digest(key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"fifi-host-ledger-stage-key:");
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// The promised bytes of one ledger file: its first field.
fn promised_bytes(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Whether a process exists: `kill(pid, 0)` succeeds, or is refused for permission, which
/// also means the process exists. Zero and out-of-range pids name no process.
fn process_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    let Some(pid) = rustix::process::Pid::from_raw(pid as i32) else {
        return false;
    };
    match rustix::process::test_kill_process(pid) {
        Ok(()) | Err(rustix::io::Errno::PERM) => true,
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "fifi-host-ledger-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    /// A process that is always alive and not this one: `init`. A permission error counts as
    /// alive by the rule under test, so a non-root host exercises that branch.
    const OTHER_ALIVE: u32 = 1;

    #[test]
    fn switch_words() {
        use crate::env_switch::parse_bool_word_yes_no as switch_word;
        assert_eq!(switch_word("1"), Some(true));
        assert_eq!(switch_word(" true\n"), Some(true));
        assert_eq!(switch_word("ON"), Some(true));
        assert_eq!(switch_word("0"), Some(false));
        assert_eq!(switch_word(" off"), Some(false));
        assert_eq!(switch_word("no"), Some(false));
        assert_eq!(switch_word(""), None);
        assert_eq!(switch_word("2"), None);
        assert_eq!(switch_word("yes please"), None);
        assert!(!HostLedger::qualified_default());
    }

    #[test]
    fn other_promises_are_summed_and_a_dead_process_leaves_none() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("others");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        let dead = i32::MAX as u32;
        std::fs::write(ledger.file_of(OTHER_ALIVE), "3000 a loading engine\n").unwrap();
        std::fs::write(ledger.file_of(dead), "9000 a crashed engine\n").unwrap();
        std::fs::write(ledger.file_of(ledger.pid), "700 this process\n").unwrap();
        std::fs::write(directory.join("notes.txt"), "5000 not a pid\n").unwrap();
        assert_eq!(ledger.others_promised(), 3000);
        assert!(
            !ledger.file_of(dead).exists(),
            "a dead pid's file is removed"
        );
        assert!(
            ledger.file_of(OTHER_ALIVE).exists() && ledger.file_of(ledger.pid).exists(),
            "live and own files stay"
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn the_window_keeps_its_largest_figure_and_withdraws_it_when_it_closes() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("window");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        ledger.promise(100, "a plan");
        assert!(
            !ledger.file_of(ledger.pid).exists(),
            "no promise outside the window"
        );
        ledger.open_window();
        assert!(HostLedger::window_open());
        ledger.promise(100, "the plan");
        ledger.promise(50, "a part of the plan");
        assert_eq!(promised_bytes(&ledger.file_of(ledger.pid)), Some(100));
        ledger.promise(200, "a larger plan");
        assert_eq!(promised_bytes(&ledger.file_of(ledger.pid)), Some(200));
        ledger.close_window();
        assert!(!HostLedger::window_open());
        assert!(
            !ledger.file_of(ledger.pid).exists(),
            "the promise is withdrawn"
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_promise_carries_the_outstanding_reservation() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("outstanding");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        // Outside a window the report changes nothing.
        HostLedger::materialized(64 << 20, "the state");
        assert!(!ledger.file_of(ledger.pid).exists());
        ledger.open_window();
        ledger.promise(128 << 20, "the state");
        assert_eq!(promised_bytes(&ledger.file_of(ledger.pid)), Some(128 << 20));
        // The allocation of the state materializes 64 MiB of the need.
        HostLedger::materialized(64 << 20, "the state");
        let after_state = promised_bytes(&ledger.file_of(ledger.pid));
        let own = HostLedger::own_materialized_bytes();
        ledger.device(32 << 20, "the plan on unified memory");
        let after_plan = promised_bytes(&ledger.file_of(ledger.pid));
        ledger.close_window();
        assert_eq!(after_state, Some(64 << 20));
        assert_eq!(own, 64 << 20);
        assert_eq!(after_plan, Some(96 << 20));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_materialized_credit_is_capped_by_the_need() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("capped");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        ledger.open_window();
        ledger.promise(32 << 20, "a small need");
        // More has materialized than the need: the credit stops at the need.
        HostLedger::materialized(64 << 20, "a small need");
        let own = HostLedger::own_materialized_bytes();
        let outstanding = promised_bytes(&ledger.file_of(ledger.pid));
        ledger.close_window();
        assert_eq!(own, 32 << 20);
        assert_eq!(outstanding, Some(0));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn an_unreadable_or_half_written_file_promises_nothing() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("unreadable");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        std::fs::write(ledger.file_of(OTHER_ALIVE), "not a figure\n").unwrap();
        std::fs::write(
            directory.join(format!("{}.tmp", OTHER_ALIVE)),
            "1 half written\n",
        )
        .unwrap();
        assert_eq!(ledger.others_promised(), 0);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn zero_and_out_of_range_pids_name_no_process() {
        assert!(!process_alive(0));
        assert!(!process_alive(u32::MAX));
        assert!(process_alive(OTHER_ALIVE));
        assert!(process_alive(std::process::id()));
    }

    #[test]
    fn the_engine_thread_keeps_the_window_open_until_its_load_ends() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("engine-thread-window");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        ledger.open_window();
        HostLedger::engine_thread_takes_window();
        HostLedger::end_load();
        assert!(
            HostLedger::window_open(),
            "the starter returned; the load still runs on the engine thread"
        );
        HostLedger::engine_thread_ends();
        assert!(
            !HostLedger::window_open(),
            "the load ended: the window closed"
        );
        HostLedger::engine_thread_ends();
        assert!(!HostLedger::window_open(), "a second end changes nothing");
        // A synchronous starter: no engine thread took the window, so its return closes it.
        ledger.open_window();
        HostLedger::end_load();
        assert!(!HostLedger::window_open());
        // No window open at the hand-over: the next starter's return stays in charge.
        HostLedger::engine_thread_takes_window();
        ledger.open_window();
        HostLedger::end_load();
        assert!(!HostLedger::window_open());
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// An executor for a load that needs no device: every operation succeeds with nothing.
    struct NothingExec;

    impl crate::family::executor::ExecutorOps for NothingExec {
        type Session = ();

        fn history<'s>(&self, _session: &'s ()) -> &'s [u32] {
            &[]
        }

        fn reset(&mut self, _session: &mut ()) -> Result<(), crate::EngError> {
            Ok(())
        }

        fn prefill(&mut self, _session: &mut (), _tokens: &[u32]) -> Result<(), crate::EngError> {
            Ok(())
        }

        fn decode(
            &mut self,
            _session: &mut (),
            _generation: &mut crate::family::executor::GenerationState,
        ) -> Result<crate::tokenizer::DecodeBatch, crate::EngError> {
            Ok(crate::tokenizer::DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: None,
            })
        }

        fn boundary(&mut self, _session: &mut ()) {}
    }

    #[test]
    fn a_spawned_load_keeps_its_promise_until_the_engine_thread_ends_the_load() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("engine-thread-load");
        let ledger = Arc::new(HostLedger::new(directory.clone(), std::process::id()));
        ledger.open_window();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (ended, ended_rx) = std::sync::mpsc::channel::<()>();
        let publisher = Arc::clone(&ledger);
        let engine = crate::sched::worker::spawn_engine_noted::<NothingExec, _>(
            1,
            Some(Box::new(move |_| {
                let _ = ended.send(());
            })),
            move |_stages| {
                publisher.promise(1 << 30, "the plan");
                released.recv().expect("the test's release");
                Ok((NothingExec, ()))
            },
        )
        .expect("spawn");
        let file = ledger.file_of(ledger.pid);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !file.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // The starter's return (`start_one`): the engine thread holds the window.
        HostLedger::end_load();
        assert!(HostLedger::window_open(), "the load still runs");
        assert_eq!(promised_bytes(&file), Some(1 << 30));
        release.send(()).expect("release the load");
        ended_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the load ended");
        assert!(
            !HostLedger::window_open(),
            "the load ended: the window closed"
        );
        assert!(
            !file.exists(),
            "the promise is withdrawn, got {:?}",
            promised_bytes(&file)
        );
        drop(engine);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn staged_promise_transfers_atomically_to_load_promise_under_lock() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("stage-transfer");
        let staker_pid = 900_001u32;
        let loader_pid = std::process::id();
        let observer_pid = 900_002u32;
        let staker = HostLedger::new(directory.clone(), staker_pid);
        let loader = HostLedger::new(directory.clone(), loader_pid);
        let observer = HostLedger::new(directory.clone(), observer_pid);

        // Wait: `staker_pid` won't be `process_alive`, so use live `loader_pid` as staker and a
        // separate key vs `loader_pid` promise, then also test dead-staker cleanup!
        let _ = std::fs::remove_file(staker.file_of(staker_pid));
        staker.record_stage("model-a", 4 << 30);
        // Unrelated dead staker file must be reclaimed when observed.
        assert_eq!(observer.others_promised_excluding(None), 0);
        assert!(
            !staker
                .stage_file_of(staker_pid, &stage_key_digest("model-a"))
                .exists()
        );

        // Use own live pid as the staker so liveness holds during transfer into observer window.
        loader.record_stage("model-a", 4 << 30);
        loader.record_stage("model-b", 1 << 30);
        assert_eq!(observer.others_promised_excluding(None), 5 << 30);
        // Matching-key exclusion hides `model-a` staged bytes during `model-a`'s own check while
        // preserving unrelated `model-b`.
        assert_eq!(observer.others_promised_excluding(Some("model-a")), 1 << 30);

        // Inside `loader`'s window, committing `promise_for("model-a", ...)` replaces the staged
        // file with the window promise so external viewers never double-count 4 GiB.
        loader.open_window();
        loader.promise_for(Some("model-a"), 4 << 30, "model-a-load");
        assert!(
            !loader
                .stage_file_of(loader_pid, &stage_key_digest("model-a"))
                .exists()
        );
        assert_eq!(observer.others_promised_excluding(None), 5 << 30);

        loader.clear_stage("model-b");
        assert_eq!(observer.others_promised_excluding(None), 4 << 30);
        loader.close_window();
        assert_eq!(observer.others_promised_excluding(None), 0);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn host_ledger_fails_closed_when_directory_is_unusable() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = scratch("fail-closed");
        let file_as_dir = root.join("not-a-dir");
        std::fs::write(&file_as_dir, "occupied\n").unwrap();
        let ledger = HostLedger::new(file_as_dir.clone(), std::process::id());

        let mut ran = false;
        let lock_err = ledger
            .try_admission_with(|| {
                ran = true;
                Ok(())
            })
            .expect_err("unusable ledger lock directory must fail closed");
        assert!(
            matches!(lock_err, crate::EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {lock_err:?}"
        );
        assert!(!ran, "admission closure must not run when lock fails");
        assert!(
            !ledger.try_record_stage("fail-stage", 2 << 30),
            "unusable ledger directory must fail try_record_stage closed"
        );

        let read_err = ledger
            .try_others_promised_excluding(None)
            .expect_err("unusable ledger read_dir must fail closed");
        assert!(
            matches!(read_err, crate::EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {read_err:?}"
        );

        ledger.open_window();
        let pub_err = ledger
            .try_promise_for(None, 2 << 30, "fail-closed")
            .expect_err("unusable ledger directory must fail closed on promise publish");
        assert!(
            matches!(pub_err, crate::EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {pub_err:?}"
        );
        assert_eq!(
            WINDOW_NEED.load(Ordering::SeqCst),
            0,
            "failed publish must not advance WINDOW_NEED"
        );
        ledger.close_window();

        let missing = root.join("not-created-yet");
        let fresh = HostLedger::new(missing, std::process::id());
        assert_eq!(
            fresh.try_others_promised_excluding(None).unwrap(),
            0,
            "missing ledger directory before first publication cleanly promises zero"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
