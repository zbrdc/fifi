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
//! ([`HostLedger::admission`]), so two processes that admit against room for one pass one of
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

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// The environment name of the switch.
pub(crate) const HOST_LEDGER_VAR: &str = "FIFI_HOST_LEDGER";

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
/// Persistent process-wide host reservations that outlive a synchronous load window (such as
/// long-lived peer host-staging buffers and their peak transfer scratch).
static PERSISTENT_RESERVED: AtomicU64 = AtomicU64::new(0);
/// Serializes in-process mutations and file publications between load windows and persistent
/// reservations (strictly nested inside `HostLedger::with_ledger_lock` when both are taken).
static PUBLISH_LOCK: Mutex<()> = Mutex::new(());
/// Guards concurrent unit tests that inspect persistent host reservations, open load windows, or mock host facts.
#[cfg(test)]
pub(crate) static RESERVATION_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Lifetime reservation of host memory registered with [`HostLedger`] / [`HostFacts::payload_spare`].
/// Dropping the guard releases the reserved bytes atomically.
#[derive(Debug)]
pub(crate) struct HostReservation {
    total_bytes: u64,
    pending_bytes: u64,
    what: &'static str,
    #[cfg(test)]
    ledger: Option<HostLedger>,
}

impl HostReservation {
    pub(crate) fn acquire(bytes: u64, what: &'static str) -> Result<Self, crate::EngError> {
        Self::acquire_with(
            bytes,
            what,
            HostLedger::here().map(|ledger| (*ledger).clone()),
        )
    }

    #[cfg(test)]
    pub(crate) fn acquire_on(
        bytes: u64,
        what: &'static str,
        ledger: &HostLedger,
    ) -> Result<Self, crate::EngError> {
        Self::acquire_with(bytes, what, Some(ledger.clone()))
    }

    fn acquire_with(
        bytes: u64,
        what: &'static str,
        ledger: Option<HostLedger>,
    ) -> Result<Self, crate::EngError> {
        if bytes == 0 {
            return Ok(Self {
                total_bytes: 0,
                pending_bytes: 0,
                what,
                #[cfg(test)]
                ledger,
            });
        }
        let lock_target = ledger.clone();
        HostLedger::with_ledger_lock(lock_target.as_ref(), || {
            let spare = if let Some(room) = crate::family::mem::entry_room_bytes(what) {
                room
            } else {
                crate::family::mem::HostFacts::read(what, what)?.payload_spare()
            };
            #[cfg(test)]
            let spare = if HostLedger::here().is_none() {
                spare.saturating_sub(ledger.as_ref().map_or(0, HostLedger::others_promised))
            } else {
                spare
            };
            if bytes > spare {
                return Err(crate::EngError::MemoryPlan(format!(
                    "{what} needs {bytes} bytes, only {spare} spare host bytes remain"
                )));
            }
            let _published = PUBLISH_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            PERSISTENT_RESERVED.fetch_add(bytes, Ordering::SeqCst);
            if let Some(ref active) = ledger {
                active.publish_locked(what);
            }
            Ok(Self {
                total_bytes: bytes,
                pending_bytes: bytes,
                what,
                #[cfg(test)]
                ledger,
            })
        })
    }

    fn active_ledger(&self) -> Option<HostLedger> {
        #[cfg(test)]
        if let Some(ref ledger) = self.ledger {
            return Some(ledger.clone());
        }
        HostLedger::here().map(|ledger| (*ledger).clone())
    }

    /// Releases `bytes` of pending reservation back to the host ledger, publishing the remaining
    /// commitment or removing the pid file once both window and persistent commitments are zero.
    fn release_pending(&mut self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let what = self.what;
        let ledger = self.active_ledger();
        let lock_target = ledger.clone();
        HostLedger::with_ledger_lock(lock_target.as_ref(), || {
            let _published = PUBLISH_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let previous = PERSISTENT_RESERVED.fetch_sub(bytes, Ordering::SeqCst);
            debug_assert!(previous >= bytes, "host reservation underflow");
            self.pending_bytes -= bytes;
            if let Some(ref active) = ledger {
                if !HostLedger::window_open() && PERSISTENT_RESERVED.load(Ordering::SeqCst) == 0 {
                    let _ = std::fs::remove_file(active.file_of(active.pid));
                } else {
                    active.publish_locked(what);
                }
            }
        });
    }

    /// Settles `committed_bytes` that are now backed by committed pinned allocations (such as
    /// `cudaHostAlloc` accounted in `LIVE_PINNED` and reflected in `MemAvailable`), transferring
    /// them out of `PERSISTENT_RESERVED` so pending reservations, pinned memory, and
    /// cross-process ledger promises never double-count physical RAM.
    pub(crate) fn settle_materialized(&mut self, committed_bytes: u64) {
        let settled = committed_bytes.min(self.pending_bytes);
        self.release_pending(settled);
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[cfg(test)]
    pub(crate) fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }
}

impl Drop for HostReservation {
    fn drop(&mut self) {
        self.release_pending(self.pending_bytes);
    }
}
/// The bytes the owner has reported materialized of the window's need by the allocation that
/// materialized them ([`HostLedger::materialized`]): the largest figure reported inside the
/// window. Test builds only: no production allocation reports inside a load window yet, so a
/// production promise carries the need in full.
#[cfg(test)]
static WINDOW_MATERIALIZED: AtomicU64 = AtomicU64::new(0);
/// The ledger of the open window, which its allocations' reports publish through.
static WINDOW_LEDGER: std::sync::Mutex<Option<HostLedger>> = std::sync::Mutex::new(None);
static TEMPORARY: AtomicU64 = AtomicU64::new(0);

/// The switch word of the operator: `Some(on)` for an enable or disable word, `None` for
/// anything else.
fn switch_word(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

impl HostLedger {
    fn new(directory: PathBuf, pid: u32) -> Self {
        Self { directory, pid }
    }

    /// `FIFI_HOST_LEDGER` as the operator set it: `None` when unset or unrecognized.
    pub(crate) fn env_override() -> Option<bool> {
        switch_word(&std::env::var(HOST_LEDGER_VAR).ok()?)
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
    fn here() -> Option<Arc<HostLedger>> {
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

    /// Whether the load window is open in this process.
    pub(crate) fn window_open() -> bool {
        WINDOW_OPEN.load(Ordering::SeqCst)
    }

    /// Bytes currently held by active long-lived [`HostReservation`] guards in this process.
    pub(crate) fn persistent_reserved_bytes() -> u64 {
        PERSISTENT_RESERVED.load(Ordering::SeqCst)
    }

    /// The bytes the other live processes have promised: the figures of every file but this
    /// process's whose pid is alive. A dead pid's file is removed.
    #[cfg_attr(
        not(any(test, target_os = "linux")),
        allow(dead_code, reason = "the Linux host facts read the ledger")
    )]
    pub(crate) fn others_promised_bytes() -> u64 {
        Self::here().map_or(0, |ledger| ledger.others_promised())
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
        let target = Self::here().or_else(|| {
            WINDOW_LEDGER
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone()
                .map(Arc::new)
        });
        let log_line = Self::with_ledger_lock(target.as_deref(), || {
            let _published = PUBLISH_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            WINDOW_OPEN.store(false, Ordering::SeqCst);
            let window_ledger = WINDOW_LEDGER
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .take();
            let file = WINDOW_FILE
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .take()?;
            let need = WINDOW_NEED.swap(0, Ordering::SeqCst);
            let device = WINDOW_DEVICE.swap(0, Ordering::SeqCst);
            #[cfg(test)]
            let materialized = WINDOW_MATERIALIZED.swap(0, Ordering::SeqCst).min(need);
            #[cfg(not(test))]
            let materialized = 0;
            let persistent = PERSISTENT_RESERVED.load(Ordering::SeqCst);
            let released = if need == 0 && device == 0 {
                "closed its load window with no promise".to_string()
            } else {
                format!(
                    "withdrew its promise of {need} bytes ({materialized} materialized, {device} on the device)"
                )
            };
            let here = Self::here();
            let publisher = here.as_deref().or(window_ledger.as_ref());
            if persistent > 0 {
                if let Some(ledger) = publisher {
                    ledger.publish_locked("persistent host reservation");
                }
                Some(format!(
                    "host ledger: pid {} {released} ({reason}); {persistent} persistent bytes remain",
                    std::process::id()
                ))
            } else if std::fs::remove_file(&file).is_ok() {
                Some(format!(
                    "host ledger: pid {} {released} ({reason})",
                    std::process::id()
                ))
            } else {
                None
            }
        });
        if let Some(line) = log_line {
            eprintln!("{line}");
        }
    }

    /// Records an admission that passed: only inside the window, and the window's largest
    /// figure stands as its need.
    fn promise(&self, required: u64, what: &str) {
        let _published = PUBLISH_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !Self::window_open() {
            return;
        }
        WINDOW_NEED.fetch_max(required, Ordering::SeqCst);
        self.publish_locked(what);
    }

    /// Joins a device plan admitted on a unified-memory device to this process's promise.
    fn device(&self, required: u64, what: &str) {
        let _published = PUBLISH_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !Self::window_open() {
            return;
        }
        WINDOW_DEVICE.fetch_max(required, Ordering::SeqCst);
        self.publish_locked(what);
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
        let ledger = WINDOW_LEDGER
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        Self::with_ledger_lock(ledger.as_ref(), || {
            let _published = PUBLISH_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if !Self::window_open() {
                return;
            }
            WINDOW_MATERIALIZED.fetch_max(bytes, Ordering::SeqCst);
            if let Some(ref ledger) = ledger {
                ledger.publish_locked(what);
            }
        });
    }

    /// Joins a device plan's bytes to the open window's promise: on a unified-memory device the
    /// pool is one, so the next host admission of another process subtracts them. Nothing
    /// changes outside a window.
    pub(crate) fn record_device(required: u64, what: &str) {
        if let Some(ledger) = Self::here() {
            Self::with_ledger_lock(Some(&ledger), || ledger.device(required, what));
        }
    }

    /// Writes the window's outstanding reservation while `PUBLISH_LOCK` is held: its need,
    /// device figure, and active persistent reservations less what the owner has materialized
    /// of the window's need. Readers count each byte once, since materialized bytes have already
    /// left `MemAvailable`.
    fn publish_locked(&self, what: &str) {
        let outstanding = WINDOW_NEED
            .load(Ordering::SeqCst)
            .saturating_add(WINDOW_DEVICE.load(Ordering::SeqCst))
            .saturating_add(PERSISTENT_RESERVED.load(Ordering::SeqCst));
        #[cfg(test)]
        let outstanding = outstanding.saturating_sub(Self::materialized_of_window());
        let _ = std::fs::create_dir_all(&self.directory);
        let temporary = self.directory.join(format!(
            "{}.{}.tmp",
            self.pid,
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let written = std::fs::write(&temporary, format!("{outstanding} {what}\n"))
            .and_then(|()| std::fs::rename(&temporary, self.file_of(self.pid)));
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
    }

    /// Records an admission that passed: only inside the window, and the window's largest
    /// figure stands as its need.
    pub(crate) fn record(required: u64, what: &str) {
        if let Some(ledger) = Self::here() {
            ledger.promise(required, what);
        }
    }

    fn file_of(&self, pid: u32) -> PathBuf {
        self.directory.join(pid.to_string())
    }

    /// Runs one admission with the ledger lock held: the inspection of the other processes'
    /// promises, the decision and the publication of this process's promise are one step
    /// across every enginesrv process of the host. The lock is an advisory `flock` on the
    /// shared directory's lock file; the kernel releases it when the process exits, so a killed
    /// process leaves no lock behind. Without a ledger (the switch off), or when the lock cannot
    /// be taken, the admission runs as it would without a ledger: the ledger holds no authority,
    /// and the OS floor stays the guard.
    pub(crate) fn admission<T>(admit: impl FnOnce() -> T) -> T {
        Self::with_ledger_lock(Self::here().as_deref(), admit)
    }

    fn with_ledger_lock<T>(ledger: Option<&HostLedger>, f: impl FnOnce() -> T) -> T {
        let Some(ledger) = ledger else {
            return f();
        };
        let Some(_lock) = ledger.lock() else {
            return f();
        };
        f()
    }

    /// The exclusive ledger lock, blocking until it is free; `None` when it cannot be taken.
    fn lock(&self) -> Option<std::fs::File> {
        std::fs::create_dir_all(&self.directory).ok()?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.directory.join(LOCK_FILE))
            .ok()?;
        loop {
            match rustix::fs::flock(&file, rustix::fs::FlockOperation::LockExclusive) {
                Ok(()) => return Some(file),
                Err(rustix::io::Errno::INTR) => continue,
                Err(_) => return None,
            }
        }
    }

    fn open_window(&self) {
        Self::with_ledger_lock(Some(self), || {
            let _published = PUBLISH_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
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
            if PERSISTENT_RESERVED.load(Ordering::SeqCst) > 0 {
                self.publish_locked("persistent host reservation");
            } else {
                let _ = std::fs::remove_file(self.file_of(self.pid));
            }
        });
    }

    fn close_window(&self) {
        Self::close_process_window("the ledger's window was closed by its holder");
    }

    fn others_promised(&self) -> u64 {
        let Ok(entries) = std::fs::read_dir(&self.directory) else {
            return 0;
        };
        entries
            .flatten()
            .map(|entry| entry.path())
            .filter_map(|path| {
                let pid = path.file_name()?.to_str()?.parse::<u32>().ok()?;
                if pid == self.pid {
                    return None;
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
                    return None;
                }
                promised_bytes(&path)
            })
            .sum()
    }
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
        let _serialized = RESERVATION_TEST_LOCK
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
        let _serialized = RESERVATION_TEST_LOCK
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
        let _serialized = RESERVATION_TEST_LOCK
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
        let _serialized = RESERVATION_TEST_LOCK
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
        let _serialized = RESERVATION_TEST_LOCK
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
        let _serialized = RESERVATION_TEST_LOCK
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
        let _serialized = RESERVATION_TEST_LOCK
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
    fn persistent_reservation_settles_materialized_without_double_counting() {
        let _serialized = RESERVATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let host = crate::family::mem::HostFacts::from_meminfo(
            "test",
            "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n",
            None,
        )
        .expect("host meminfo");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(host));
        let spare0 = crate::family::mem::entry_room_bytes("test").expect("spare0");
        let mut guard =
            HostReservation::acquire(12 << 20, "test staging").expect("initial 12 MiB reservation");
        assert_eq!(HostLedger::persistent_reserved_bytes(), 12 << 20);
        assert_eq!(guard.total_bytes(), 12 << 20);
        assert_eq!(guard.pending_bytes(), 12 << 20);
        assert_eq!(
            crate::family::mem::entry_room_bytes("test").expect("spare pending"),
            spare0 - (12 << 20)
        );
        // Settle 8 MiB of committed pinned buffers: pending reservation drops to 4 MiB
        // so MemAvailable (which reflects committed pinned RAM) is not double-counted.
        guard.settle_materialized(8 << 20);
        assert_eq!(HostLedger::persistent_reserved_bytes(), 4 << 20);
        assert_eq!(guard.pending_bytes(), 4 << 20);
        assert_eq!(guard.total_bytes(), 12 << 20);
        assert_eq!(
            crate::family::mem::entry_room_bytes("test").expect("spare after settle"),
            spare0 - (4 << 20)
        );
        drop(guard);
        assert_eq!(HostLedger::persistent_reserved_bytes(), 0);
        assert_eq!(
            crate::family::mem::entry_room_bytes("test").expect("spare after drop"),
            spare0
        );
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = None);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn persistent_reservation_survives_window_close_reopen_and_cross_ledger_settlement() {
        let _serialized = RESERVATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("persistent-window-cross");
        let ledger_a = HostLedger::new(directory.clone(), std::process::id());
        let ledger_b = HostLedger::new(directory.clone(), OTHER_ALIVE);
        let host = crate::family::mem::HostFacts::from_meminfo(
            "test",
            "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n",
            None,
        )
        .expect("host meminfo");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(host));

        // 1. Open load window with a 256 MiB promise and acquire a 64 MiB persistent lease reservation.
        ledger_a.open_window();
        ledger_a.promise(256 << 20, "model weights load");
        assert_eq!(ledger_b.others_promised(), 256 << 20);
        let mut lease_res =
            HostReservation::acquire_on(64 << 20, "cuda adapter staging", &ledger_a)
                .expect("64 MiB reservation");
        assert_eq!(ledger_b.others_promised(), (256 + 64) << 20);

        // 2. Materializing 128 MiB of the load window + settling 24 MiB of pinned staging must
        //    decrement published commitments without double-counting either bucket.
        HostLedger::materialized(128 << 20, "weights resident");
        assert_eq!(ledger_b.others_promised(), (128 + 64) << 20);
        lease_res.settle_materialized(24 << 20);
        assert_eq!(HostLedger::persistent_reserved_bytes(), 40 << 20);
        assert_eq!(ledger_b.others_promised(), (128 + 40) << 20);

        // 3. Closing the load window must clear WINDOW_NEED/WINDOW_DEVICE/WINDOW_MATERIALIZED so
        //    ONLY the unsettled 40 MiB persistent commitment stays published to ledger_b.
        ledger_a.close_window();
        assert_eq!(ledger_b.others_promised(), 40 << 20);

        // 4. Opening a subsequent load window while lease_res is still active must NOT drop the
        //    existing 40 MiB persistent reservation before the next promise arrives.
        ledger_a.open_window();
        assert_eq!(ledger_b.others_promised(), 40 << 20);
        ledger_a.close_window();
        assert_eq!(ledger_b.others_promised(), 40 << 20);

        // 5. Over-budget contention from another process (simulated on ledger_a while ledger_b
        //    holds an external promise) is refused against the unsettled commitment.
        let tight = crate::family::mem::HostFacts::from_meminfo(
            "tight",
            "MemTotal: 16777216 kB\nMemAvailable: 4292608 kB\n",
            None,
        )
        .expect("tight meminfo");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(tight));
        std::fs::write(
            ledger_a.file_of(OTHER_ALIVE),
            format!("{} peer process\n", 80 << 20),
        )
        .expect("peer promise");
        assert!(
            matches!(
                HostReservation::acquire_on(64 << 20, "contending staging", &ledger_a),
                Err(crate::EngError::MemoryPlan(_))
            ),
            "peer promise + existing persistent reservation must block over-budget contention"
        );
        let _ = std::fs::remove_file(ledger_a.file_of(OTHER_ALIVE));

        // 6. Settling the remaining 40 MiB while window is closed removes the process ledger file.
        lease_res.settle_materialized(40 << 20);
        assert_eq!(HostLedger::persistent_reserved_bytes(), 0);
        assert!(!ledger_a.file_of(ledger_a.pid).exists());
        assert_eq!(ledger_b.others_promised(), 0);

        // 7. Re-acquire a fresh reservation and drop without settling: rollback removes the file.
        let roomy = crate::family::mem::HostFacts::from_meminfo(
            "roomy",
            "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n",
            None,
        )
        .expect("roomy meminfo");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(roomy));
        let drop_res = HostReservation::acquire_on(32 << 20, "ephemeral staging", &ledger_a)
            .expect("32 MiB reservation");
        assert_eq!(ledger_b.others_promised(), 32 << 20);
        drop(drop_res);
        assert!(!ledger_a.file_of(ledger_a.pid).exists());
        assert_eq!(ledger_b.others_promised(), 0);

        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = None);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn two_process_ledger_child_entry() {
        let Ok(role) = std::env::var("FIFI_TEST_LEDGER_ROLE") else {
            return;
        };
        let sync_dir = PathBuf::from(
            std::env::var("FIFI_TEST_LEDGER_SYNC").expect("FIFI_TEST_LEDGER_SYNC set"),
        );
        assert!(
            HostLedger::enabled(),
            "FIFI_HOST_LEDGER=1 required in child"
        );
        let wait_flag = |name: &str| {
            let path = sync_dir.join(name);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !path.exists() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for {name}"
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        match role.as_str() {
            "holder" => {
                HostLedger::begin_load();
                let facts = crate::family::mem::HostFacts::from_meminfo(
                    "holder",
                    "MemTotal: 33554432 kB\nMemAvailable: 16777216 kB\n",
                    None,
                )
                .expect("holder meminfo");
                facts
                    .admit_process_bytes(256 << 20, "holder load")
                    .expect("holder load admitted");
                let mut res =
                    HostReservation::acquire(64 << 20, "holder staging").expect("holder res");
                std::fs::write(sync_dir.join("phase1.ready"), b"ok").expect("phase1 ready");
                wait_flag("phase2.go");
                res.settle_materialized(24 << 20);
                HostLedger::end_load();
                std::fs::write(sync_dir.join("phase2.ready"), b"ok").expect("phase2 ready");
                wait_flag("phase3.go");
                drop(res);
                std::fs::write(sync_dir.join("phase3.ready"), b"ok").expect("phase3 ready");
            }
            "contender" => {
                wait_flag("phase1.ready");
                assert_eq!(
                    HostLedger::others_promised_bytes(),
                    (256 + 64) << 20,
                    "holder load window + unsettled staging must both be visible"
                );
                let host = crate::family::mem::HostFacts::from_meminfo(
                    "contender",
                    "MemTotal: 16777216 kB\nMemAvailable: 4554752 kB\n",
                    None,
                )
                .expect("contender meminfo");
                crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(host));
                assert!(
                    matches!(
                        HostReservation::acquire(64 << 20, "contender staging"),
                        Err(crate::EngError::MemoryPlan(_))
                    ),
                    "holder's 320 MiB promise must reject contender's 64 MiB acquisition"
                );
                std::fs::write(sync_dir.join("phase2.go"), b"go").expect("phase2 go");
                wait_flag("phase2.ready");
                assert_eq!(
                    HostLedger::others_promised_bytes(),
                    40 << 20,
                    "closing holder load window leaves ONLY unsettled 40 MiB persistent reservation"
                );
                let contender_res = HostReservation::acquire(64 << 20, "contender staging")
                    .expect("contender fits once holder load window closes and 24 MiB settles");
                std::fs::write(sync_dir.join("phase3.go"), b"go").expect("phase3 go");
                wait_flag("phase3.ready");
                assert_eq!(
                    HostLedger::others_promised_bytes(),
                    0,
                    "holder drop clears holder's ledger file completely"
                );
                drop(contender_res);
                crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = None);
            }
            other => panic!("unknown FIFI_TEST_LEDGER_ROLE: {other}"),
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn two_processes_coordinate_persistent_staging_reservations_via_host_ledger() {
        let _serialized = RESERVATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("two-proc-ledger");
        let sync_dir = directory.join("sync");
        std::fs::create_dir_all(&sync_dir).expect("sync dir");
        let exe = std::env::current_exe().expect("test binary path");
        let cmd = |role: &str| {
            let mut c = std::process::Command::new(&exe);
            c.arg("--exact")
                .arg("family::mem::host_ledger::tests::two_process_ledger_child_entry")
                .env("FIFI_HOST_LEDGER", "1")
                .env("XDG_RUNTIME_DIR", &directory)
                .env("FIFI_TEST_LEDGER_ROLE", role)
                .env("FIFI_TEST_LEDGER_SYNC", &sync_dir)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            c
        };
        let holder = cmd("holder").spawn().expect("spawn holder");
        let contender = cmd("contender").output().expect("run contender");
        let holder_out = holder.wait_with_output().expect("wait holder");
        assert!(
            holder_out.status.success(),
            "holder failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&holder_out.stdout),
            String::from_utf8_lossy(&holder_out.stderr)
        );
        assert!(
            contender.status.success(),
            "contender failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&contender.stdout),
            String::from_utf8_lossy(&contender.stderr)
        );
        // Dead pid reclamation: leftover ledger entry for a non-existent pid is cleaned up.
        let shared = directory.join("enginesrv-host-ledger");
        let dead = i32::MAX as u32;
        std::fs::write(
            shared.join(dead.to_string()),
            format!("{} persistent host reservation\n", 128 << 20),
        )
        .expect("dead pid entry");
        let observer = HostLedger::new(shared.clone(), OTHER_ALIVE);
        assert_eq!(observer.others_promised(), 0);
        assert!(!shared.join(dead.to_string()).exists());
        let _ = std::fs::remove_dir_all(&directory);
    }
}
