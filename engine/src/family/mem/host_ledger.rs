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
//! the other live processes. Every admission caller (each family's load plan, the host store,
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
//!
//! `FIFI_HOST_LEDGER` is the tri-state switch, `env_override.unwrap_or(qualified_default)` with
//! `qualified_default = false` until the two-load race is qualified on a device host: `1` on,
//! `0` off, unset or any other value the default. The effect is Linux-only, where the host
//! facts are read; the Mac reader keeps the unified-memory pool. The ledger does not see the
//! host load of processes that are not enginesrv; the OS floor stays the guard against them.

use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// The environment name of the switch.
pub(crate) const HOST_LEDGER_VAR: &str = "FIFI_HOST_LEDGER";

/// The lock file of the shared directory: not a pid, so no reader counts it as a promise.
const LOCK_FILE: &str = ".lock";

/// The ledger of one process: the directory every enginesrv process of the user shares, and
/// this process's pid, which names its own file.
#[derive(Debug)]
pub(crate) struct HostLedger {
    directory: PathBuf,
    pid: u32,
}

static LEDGER: OnceLock<Option<Arc<HostLedger>>> = OnceLock::new();
static WINDOW_OPEN: AtomicBool = AtomicBool::new(false);
static TEMPORARY: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_LOCK: Mutex<()> = Mutex::new(());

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
    /// and the host figures carry it from now on.
    pub(crate) fn end_load() {
        WINDOW_OPEN.store(false, Ordering::SeqCst);
        if let Some(ledger) = Self::here() {
            let _ = std::fs::remove_file(ledger.file_of(ledger.pid));
        }
    }

    /// Records an admission that passed: only inside the window, and the window's largest
    /// figure stands.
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
        let Some(ledger) = Self::here() else {
            return admit();
        };
        let Some(_lock) = ledger.lock() else {
            return admit();
        };
        admit()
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
        let _ = std::fs::remove_file(self.file_of(self.pid));
        WINDOW_OPEN.store(true, Ordering::SeqCst);
    }

    fn close_window(&self) {
        WINDOW_OPEN.store(false, Ordering::SeqCst);
        let _ = std::fs::remove_file(self.file_of(self.pid));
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
                    let _ = std::fs::remove_file(&path);
                    return None;
                }
                promised_bytes(&path)
            })
            .sum()
    }

    fn promise(&self, required: u64, what: &str) {
        if !Self::window_open() || required <= promised_bytes(&self.file_of(self.pid)).unwrap_or(0)
        {
            return;
        }
        let _ = std::fs::create_dir_all(&self.directory);
        let temporary = self.directory.join(format!(
            "{}.{}.tmp",
            self.pid,
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let written = std::fs::write(&temporary, format!("{required} {what}\n"))
            .and_then(|()| std::fs::rename(&temporary, self.file_of(self.pid)));
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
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
}
