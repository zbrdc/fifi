//! Cross-process reservation ledger for [`super::SharedDiskBudget`].
//!
//! One ledger directory per backing filesystem. Each live owner publishes
//! `<pid>.disk.<instance>.json` under the same exclusive flock used by the host
//! ledger. Admission scans peers, reaps dead owners, and charges only
//! unmaterialized reservations against physical headroom: committed blocks are
//! already reflected in the filesystem's free-space counter, so subtracting them
//! again would double-charge physical backing.
//!
//! A record is bound to the filesystem identity (`st_dev` and `statvfs.f_fsid`).
//! A remount or a replaced path changes that identity and fails closed instead
//! of admitting against a different filesystem's free space.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};

use crate::EngError;
use crate::family::mem::host_ledger::{
    lock_shared_dir, shared_dir_mutex, shared_process_alive, write_shared_record,
};

use super::{SharedDiskTier, free_bytes};

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

fn next_instance_id() -> u64 {
    NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

fn tier_code(tier: SharedDiskTier) -> u8 {
    match tier {
        SharedDiskTier::KvDisk => 0,
        SharedDiskTier::Honeycomb => 1,
    }
}

/// Logical scope key for one canonical backing directory (`0` means unscoped
/// legacy/test record that counts toward every scope's quota).
pub(crate) fn scope_key_for_path(path: &Path) -> u64 {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let digest = crate::digest::sha256_bytes(resolved.to_string_lossy().as_bytes());
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(head).max(1)
}

/// One owner's durable accounting record. `reserved_bytes` is unmaterialized
/// credit; `committed_bytes` is backing already reflected in filesystem usage;
/// `retained_bytes` is committed backing pinned by active readers; and
/// `failed_deletion_bytes` is backing whose unlink failed and still needs retry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiskLedgerRecord {
    pub pid: u32,
    pub instance_id: u64,
    pub device: u64,
    pub fsid: u64,
    #[serde(default)]
    pub scope_key: u64,
    pub tier: u8,
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
    pub retained_bytes: u64,
    pub failed_deletion_bytes: u64,
    /// Process start time (Linux `/proc/<pid>/stat` field 22). A reused PID or a
    /// stale record from an earlier process with the same PID has a different
    /// start time and is treated as dead.
    pub start_time: u64,
    pub generation: u64,
    #[serde(default)]
    pub dropped: bool,
    #[serde(default)]
    pub degraded: bool,
}

/// Aggregated view of this owner plus every live or orphaned peer record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DiskLedgerSnapshot {
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
    pub retained_bytes: u64,
    pub failed_deletion_bytes: u64,
    /// Backing owned by a dead PID. Its bytes still occupy the filesystem; the
    /// record is retained until an explicit reconciliation reclaims them.
    pub orphaned_bytes: u64,
    /// Unmaterialized credit that belonged to a dead PID. It is released, never
    /// charged against a live reservation.
    pub orphaned_reserved_bytes: u64,
    /// Live committed bytes matching this ledger's logical backing scope.
    pub scoped_committed_bytes: u64,
    /// Live failed-deletion backing matching this ledger's logical backing scope.
    pub scoped_failed_deletion_bytes: u64,
    /// Orphaned committed/retained/failed backing matching this ledger's logical backing scope.
    pub scoped_orphaned_bytes: u64,
    pub live_peers: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DiskLedgerErr {
    IdentityChanged,
    InsufficientPhysicalHeadroom {
        requested_bytes: u64,
        available_bytes: u64,
    },
    Backend(String),
}

impl From<EngError> for DiskLedgerErr {
    fn from(error: EngError) -> Self {
        Self::Backend(format!("{error:?}"))
    }
}

/// Exclusive lock guard: intra-process mutex first, then the OS `flock` on the
/// ledger's `.lock` file. Drop order releases `flock` before the mutex.
pub(crate) struct DiskLedgerLock<'a> {
    _flock: File,
    _dir_guard: MutexGuard<'a, ()>,
}

/// The cross-process ledger attached to one [`super::SharedDiskBudget`].
#[derive(Debug)]
pub(crate) struct DiskLedger {
    directory: PathBuf,
    backing_directory: PathBuf,
    scope_key: u64,
    pid: u32,
    instance_id: u64,
    device: u64,
    fsid: u64,
    start_time: u64,
    dir_mutex: Arc<Mutex<()>>,
    local: Mutex<DiskLedgerRecord>,
    degraded: AtomicBool,
    #[cfg(test)]
    inject_publish_failure: AtomicBool,
}

fn ledger_record_path(directory: &Path, pid: u32, instance_id: u64) -> PathBuf {
    directory.join(format!("{pid}.disk.{instance_id:016x}.json"))
}

/// Serializes and atomically publishes one owner record. This is deliberately a
/// free function taking only the fields it needs: settlement paths hold the
/// local record mutex, and a `&self` method would conflict with that borrow.
fn publish_record(directory: &Path, pid: u32, record: &DiskLedgerRecord) -> Result<(), EngError> {
    let bytes = serde_json::to_vec(record).map_err(|err| {
        EngError::MemoryPlan(format!("disk ledger: failed to serialize record: {err}"))
    })?;
    write_shared_record(
        directory,
        &ledger_record_path(directory, pid, record.instance_id),
        pid,
        &bytes,
    )
}

fn read_peer_record_checked(path: &Path) -> Result<Option<Vec<u8>>, EngError> {
    #[cfg(unix)]
    {
        use rustix::fs::{Mode, OFlags, open};
        use std::os::unix::fs::MetadataExt;
        let fd = match open(
            path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => fd,
            Err(rustix::io::Errno::NOENT) => return Ok(None),
            Err(rustix::io::Errno::LOOP) => {
                return Err(EngError::MemoryPlan(format!(
                    "disk ledger: refusing symlink peer record {}",
                    path.display()
                )));
            }
            Err(err) => {
                return Err(EngError::MemoryPlan(format!(
                    "disk ledger: failed to read peer record {}: {err}",
                    path.display()
                )));
            }
        };
        let mut file = File::from(fd);
        let meta = file.metadata().map_err(|err| {
            EngError::MemoryPlan(format!(
                "disk ledger: failed to inspect peer record {}: {err}",
                path.display()
            ))
        })?;
        if !meta.is_file() {
            return Err(EngError::MemoryPlan(format!(
                "disk ledger: refusing non-regular peer record {}",
                path.display()
            )));
        }
        let euid = rustix::process::geteuid().as_raw();
        if euid != 0 && meta.uid() != euid {
            return Err(EngError::MemoryPlan(format!(
                "disk ledger: refusing foreign-owner peer record {} (uid {})",
                path.display(),
                meta.uid()
            )));
        }
        let mut raw = Vec::with_capacity(meta.len().min(64 * 1024) as usize);
        file.read_to_end(&mut raw).map_err(|err| {
            EngError::MemoryPlan(format!(
                "disk ledger: failed to read peer record {}: {err}",
                path.display()
            ))
        })?;
        Ok(Some(raw))
    }
    #[cfg(not(unix))]
    {
        match std::fs::read(path) {
            Ok(raw) => Ok(Some(raw)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(EngError::MemoryPlan(format!(
                "disk ledger: failed to read peer record {}: {err}",
                path.display()
            ))),
        }
    }
}

fn is_dead_owner(record: &DiskLedgerRecord, self_pid: u32, self_start_time: u64) -> bool {
    let same_process_stale = record.pid == self_pid && record.start_time != self_start_time;
    let cross_process_dead = record.pid != self_pid
        && (!shared_process_alive(record.pid)
            || (record.start_time != 0 && process_start_time(record.pid) != record.start_time));
    same_process_stale || cross_process_dead
}

impl DiskLedger {
    /// Creates the ledger directory, binds it to the filesystem identity, and
    /// publishes this owner's zero record under the exclusive lock.
    pub(crate) fn attach(
        directory: PathBuf,
        pid: u32,
        device: u64,
        fsid: u64,
    ) -> Result<Self, EngError> {
        Self::attach_for_backing(directory.clone(), directory, pid, device, fsid)
    }

    /// Attaches a ledger whose metadata lives in `directory` while binding
    /// filesystem identity and free-space checks to `backing_directory`.
    pub(crate) fn attach_for_backing(
        directory: PathBuf,
        backing_directory: PathBuf,
        pid: u32,
        device: u64,
        fsid: u64,
    ) -> Result<Self, EngError> {
        std::fs::create_dir_all(&directory).map_err(|err| {
            EngError::MemoryPlan(format!(
                "disk ledger: failed to create directory {}: {err}",
                directory.display()
            ))
        })?;
        let instance_id = next_instance_id();
        let start_time = process_start_time(pid);
        let scope_key = scope_key_for_path(&backing_directory);
        let dir_mutex = shared_dir_mutex(&directory);
        let ledger = Self {
            directory,
            backing_directory,
            scope_key,
            pid,
            instance_id,
            device,
            fsid,
            start_time,
            dir_mutex,
            local: Mutex::new(DiskLedgerRecord {
                pid,
                instance_id,
                device,
                fsid,
                scope_key,
                tier: 0,
                reserved_bytes: 0,
                committed_bytes: 0,
                retained_bytes: 0,
                failed_deletion_bytes: 0,
                start_time,
                generation: 0,
                dropped: false,
                degraded: false,
            }),
            degraded: AtomicBool::new(false),
            #[cfg(test)]
            inject_publish_failure: AtomicBool::new(false),
        };
        let lock = ledger.lock_exclusive()?;
        ledger.verify_identity_locked()?;
        let record = ledger
            .local
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        publish_record(&ledger.directory, ledger.pid, &record)?;
        drop(lock);
        Ok(ledger)
    }

    #[allow(dead_code)]
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    fn record_path(&self) -> PathBuf {
        ledger_record_path(&self.directory, self.pid, self.instance_id)
    }

    pub(crate) fn lock_exclusive(&self) -> Result<DiskLedgerLock<'_>, EngError> {
        let dir_guard = self.dir_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let flock = lock_shared_dir(&self.directory, self.pid)?;
        Ok(DiskLedgerLock {
            _flock: flock,
            _dir_guard: dir_guard,
        })
    }

    fn verify_identity_locked(&self) -> Result<(), EngError> {
        let (device, fsid) = filesystem_identity(&self.backing_directory)?;
        if device != self.device || fsid != self.fsid {
            return Err(EngError::MemoryPlan(format!(
                "disk ledger: filesystem identity changed for {} (device {device:#x}, fsid {fsid:#x}); refusing admission against a different filesystem",
                self.backing_directory.display()
            )));
        }
        Ok(())
    }

    fn same_scope(&self, record_scope_key: u64) -> bool {
        self.scope_key == 0 || record_scope_key == 0 || self.scope_key == record_scope_key
    }

    pub(crate) fn is_degraded(&self) -> bool {
        self.degraded.load(Ordering::Acquire)
    }

    pub(crate) fn mark_degraded(&self) {
        self.degraded.store(true, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_inject_publish_failure(&self, fail: bool) {
        self.inject_publish_failure.store(fail, Ordering::Release);
    }

    fn verify_not_degraded(&self) -> Result<(), EngError> {
        if self.is_degraded() {
            return Err(EngError::MemoryPlan(
                "disk ledger: degraded after failed durable publish; refusing operation fail-closed"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Publishes `next` durably BEFORE advancing in-memory state; on write failure, leaves
    /// `*guard` unchanged and latches `degraded` so subsequent scans and admissions fail closed.
    fn publish_next_record(
        &self,
        _lock: &DiskLedgerLock<'_>,
        guard: &mut MutexGuard<'_, DiskLedgerRecord>,
        next: DiskLedgerRecord,
    ) -> Result<(), EngError> {
        self.verify_not_degraded()?;
        #[cfg(test)]
        if self.inject_publish_failure.load(Ordering::Acquire) {
            self.mark_degraded();
            return Err(EngError::MemoryPlan(
                "disk ledger: injected durable publish failure".to_string(),
            ));
        }
        if let Err(err) = publish_record(&self.directory, self.pid, &next) {
            self.mark_degraded();
            return Err(err);
        }
        **guard = next;
        Ok(())
    }

    fn cleanup_stale_tmp_file(&self, name: &str, path: &Path) {
        if let Some((pid_str, _)) = name.split_once('.')
            && let Ok(tmp_pid) = pid_str.parse::<u32>()
            && tmp_pid != self.pid
            && !shared_process_alive(tmp_pid)
        {
            let _ = std::fs::remove_file(path);
        }
    }

    fn read_validated_peer_record(
        &self,
        path: &Path,
    ) -> Result<Option<DiskLedgerRecord>, EngError> {
        let Some(raw) = read_peer_record_checked(path)? else {
            return Ok(None);
        };
        let record: DiskLedgerRecord = serde_json::from_slice(&raw).map_err(|err| {
            EngError::MemoryPlan(format!(
                "disk ledger: corrupted peer record {}: {err}",
                path.display()
            ))
        })?;
        if record.device != self.device || record.fsid != self.fsid {
            return Err(EngError::MemoryPlan(format!(
                "disk ledger: peer record {} belongs to a different filesystem (device {:#x}, fsid {:#x})",
                path.display(),
                record.device,
                record.fsid
            )));
        }
        if record.pid == self.pid && record.instance_id == self.instance_id {
            return Ok(None);
        }
        Ok(Some(record))
    }

    fn accumulate_orphan_peer(
        &self,
        snap: &mut DiskLedgerSnapshot,
        record: &DiskLedgerRecord,
        path: &Path,
        reconcile_orphans: bool,
    ) {
        // `retained_bytes` and `failed_deletion_bytes` are subsets of `committed_bytes`,
        // so take their maximum rather than summing overlapping slices.
        let record_orphaned = record
            .committed_bytes
            .max(record.retained_bytes)
            .max(record.failed_deletion_bytes);
        if record_orphaned == 0 && record.reserved_bytes == 0 && !record.degraded {
            let _ = std::fs::remove_file(path);
            return;
        }
        snap.orphaned_bytes = snap.orphaned_bytes.saturating_add(record_orphaned);
        snap.orphaned_reserved_bytes = snap
            .orphaned_reserved_bytes
            .saturating_add(record.reserved_bytes);
        if self.same_scope(record.scope_key) {
            snap.scoped_orphaned_bytes = snap.scoped_orphaned_bytes.saturating_add(record_orphaned);
            if reconcile_orphans {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    fn accumulate_live_peer(&self, snap: &mut DiskLedgerSnapshot, record: &DiskLedgerRecord) {
        snap.reserved_bytes = snap.reserved_bytes.saturating_add(record.reserved_bytes);
        snap.committed_bytes = snap.committed_bytes.saturating_add(record.committed_bytes);
        snap.retained_bytes = snap.retained_bytes.saturating_add(record.retained_bytes);
        snap.failed_deletion_bytes = snap
            .failed_deletion_bytes
            .saturating_add(record.failed_deletion_bytes);
        if self.same_scope(record.scope_key) {
            snap.scoped_committed_bytes = snap
                .scoped_committed_bytes
                .saturating_add(record.committed_bytes);
            snap.scoped_failed_deletion_bytes = snap
                .scoped_failed_deletion_bytes
                .saturating_add(record.failed_deletion_bytes);
        }
        snap.live_peers = snap.live_peers.saturating_add(1);
    }

    fn scan_or_reconcile_locked(
        &self,
        _lock: &DiskLedgerLock<'_>,
        reconcile_orphans: bool,
    ) -> Result<DiskLedgerSnapshot, EngError> {
        self.verify_not_degraded()?;
        let entries = match std::fs::read_dir(&self.directory) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(DiskLedgerSnapshot::default());
            }
            Err(err) => {
                return Err(EngError::MemoryPlan(format!(
                    "disk ledger: failed to read directory {}: {err}",
                    self.directory.display()
                )));
            }
        };
        let self_name = self
            .record_path()
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_owned();
        let mut snap = DiskLedgerSnapshot::default();
        for entry in entries {
            let entry = entry.map_err(|err| {
                EngError::MemoryPlan(format!(
                    "disk ledger: failed to iterate directory {}: {err}",
                    self.directory.display()
                ))
            })?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".tmp") && !name.ends_with(".phys.tmp") {
                self.cleanup_stale_tmp_file(name, &path);
                continue;
            }
            if !name.ends_with(".json") || !name.contains(".disk.") || name == self_name {
                continue;
            }
            let Some(record) = self.read_validated_peer_record(&path)? else {
                continue;
            };
            if record.dropped || is_dead_owner(&record, self.pid, self.start_time) {
                self.accumulate_orphan_peer(&mut snap, &record, &path, reconcile_orphans);
            } else {
                self.accumulate_live_peer(&mut snap, &record);
            }
        }
        Ok(snap)
    }

    /// Reads every peer record under the exclusive lock. Dead PIDs with non-zero
    /// backing or reservations become orphaned evidence instead of silently
    /// disappearing: their committed backing still occupies the filesystem and
    /// must be reconciled explicitly.
    pub(crate) fn scan_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
    ) -> Result<DiskLedgerSnapshot, EngError> {
        self.scan_or_reconcile_locked(lock, false)
    }

    /// Explicitly reclaims dead-owner orphan records (and dead `.tmp` remnants)
    /// under the exclusive lock after backing reconciliation, returning the
    /// reclaimed orphaned bytes idempotently (`0` on repeat calls).
    pub(crate) fn reconcile_orphans_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
    ) -> Result<u64, EngError> {
        self.verify_identity_locked()?;
        let snap = self.scan_or_reconcile_locked(lock, true)?;
        Ok(snap.scoped_orphaned_bytes)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reconcile_orphans(&self) -> Result<u64, EngError> {
        let lock = self.lock_exclusive()?;
        self.reconcile_orphans_locked(&lock)
    }

    /// Atomically charges `bytes` of unmaterialized credit using an already-scanned
    /// peer snapshot under the same exclusive lock hold.
    pub(crate) fn admit_with_peers_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        peers: &DiskLedgerSnapshot,
        tier: SharedDiskTier,
        bytes: u64,
        reserve_bytes: u64,
    ) -> Result<(), DiskLedgerErr> {
        self.verify_not_degraded()?;
        self.verify_identity_locked()
            .map_err(|_| DiskLedgerErr::IdentityChanged)?;
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let outstanding = local.reserved_bytes.saturating_add(peers.reserved_bytes);
        let free = free_bytes(&self.backing_directory).unwrap_or(0);
        let available = free
            .saturating_sub(reserve_bytes)
            .saturating_sub(outstanding);
        if bytes > available {
            return Err(DiskLedgerErr::InsufficientPhysicalHeadroom {
                requested_bytes: bytes,
                available_bytes: available,
            });
        }
        let mut next = local.clone();
        next.tier = tier_code(tier);
        next.reserved_bytes = next.reserved_bytes.saturating_add(bytes);
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)?;
        Ok(())
    }

    /// Atomically charges `bytes` of unmaterialized credit after checking the
    /// filesystem's actual free space minus the host reserve and every live
    /// owner's outstanding reservations. Committed bytes are not subtracted:
    /// `free_bytes` already excludes the blocks they occupy.
    pub(crate) fn admit_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        tier: SharedDiskTier,
        bytes: u64,
        reserve_bytes: u64,
    ) -> Result<(), DiskLedgerErr> {
        self.verify_not_degraded()?;
        self.verify_identity_locked()
            .map_err(|_| DiskLedgerErr::IdentityChanged)?;
        let peers = self.scan_locked(lock)?;
        self.admit_with_peers_locked(lock, &peers, tier, bytes, reserve_bytes)
    }

    /// Settles one reservation exactly once: releases its credit and commits the
    /// actual durable bytes. The caller's `active` flag makes the in-process
    /// transition one-shot; the record generation makes the durable transition
    /// observable.
    pub(crate) fn settle_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        reserved: u64,
        committed: u64,
    ) -> Result<(), EngError> {
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = local.clone();
        next.reserved_bytes = next.reserved_bytes.saturating_sub(reserved);
        next.committed_bytes = next.committed_bytes.saturating_add(committed);
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    /// Atomically releases `reserved` unmaterialized credit and sets this
    /// owner's total durable committed bytes, clamping retained/failed fields.
    pub(crate) fn settle_to_committed_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        reserved: u64,
        total_committed: u64,
    ) -> Result<(), EngError> {
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = local.clone();
        next.reserved_bytes = next.reserved_bytes.saturating_sub(reserved);
        next.committed_bytes = total_committed;
        next.retained_bytes = next.retained_bytes.min(total_committed);
        next.failed_deletion_bytes = next.failed_deletion_bytes.min(total_committed);
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    pub(crate) fn cancel_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        reserved: u64,
    ) -> Result<(), EngError> {
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = local.clone();
        next.reserved_bytes = next.reserved_bytes.saturating_sub(reserved);
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    /// Synchronizes durable committed bytes bidirectionally (growing or shrinking)
    /// while clamping `retained_bytes` and `failed_deletion_bytes` to committed.
    pub(crate) fn sync_committed_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        total_committed: u64,
    ) -> Result<(), EngError> {
        self.sync_committed_and_clear_failed_deletion_locked(lock, total_committed, 0)
    }

    /// Synchronizes durable committed bytes while atomically clearing `cleared_failed_bytes` from
    /// `failed_deletion_bytes` and clamping `retained_bytes` and `failed_deletion_bytes` to committed.
    pub(crate) fn sync_committed_and_clear_failed_deletion_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        total_committed: u64,
        cleared_failed_bytes: u64,
    ) -> Result<(), EngError> {
        self.verify_not_degraded()?;
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let clamped_retained = local.retained_bytes.min(total_committed);
        let clamped_failed = local
            .failed_deletion_bytes
            .saturating_sub(cleared_failed_bytes)
            .min(total_committed);
        if local.committed_bytes == total_committed
            && local.retained_bytes == clamped_retained
            && local.failed_deletion_bytes == clamped_failed
        {
            return Ok(());
        }
        let mut next = local.clone();
        next.committed_bytes = total_committed;
        next.retained_bytes = clamped_retained;
        next.failed_deletion_bytes = clamped_failed;
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    pub(crate) fn record_failed_deletion_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        bytes: u64,
    ) -> Result<(), EngError> {
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let available = local
            .committed_bytes
            .saturating_sub(local.failed_deletion_bytes);
        let mut next = local.clone();
        next.failed_deletion_bytes = next
            .failed_deletion_bytes
            .saturating_add(bytes.min(available));
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    pub(crate) fn clear_failed_deletion_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        bytes: u64,
    ) -> Result<(), EngError> {
        self.verify_not_degraded()?;
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let next_failed = local.failed_deletion_bytes.saturating_sub(bytes);
        if next_failed == local.failed_deletion_bytes {
            return Ok(());
        }
        let mut next = local.clone();
        next.failed_deletion_bytes = next_failed;
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    pub(crate) fn retain_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        bytes: u64,
    ) -> Result<(), EngError> {
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let available = local.committed_bytes.saturating_sub(local.retained_bytes);
        let mut next = local.clone();
        next.retained_bytes = next.retained_bytes.saturating_add(bytes.min(available));
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    pub(crate) fn release_retained_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
        bytes: u64,
    ) -> Result<(), EngError> {
        let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = local.clone();
        next.retained_bytes = next.retained_bytes.saturating_sub(bytes);
        next.generation = next.generation.wrapping_add(1);
        self.publish_next_record(lock, &mut local, next)
    }

    pub(crate) fn snapshot_locked(
        &self,
        lock: &DiskLedgerLock<'_>,
    ) -> Result<DiskLedgerSnapshot, EngError> {
        let peers = self.scan_locked(lock)?;
        let local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        Ok(DiskLedgerSnapshot {
            reserved_bytes: local.reserved_bytes.saturating_add(peers.reserved_bytes),
            committed_bytes: local.committed_bytes.saturating_add(peers.committed_bytes),
            retained_bytes: local.retained_bytes.saturating_add(peers.retained_bytes),
            failed_deletion_bytes: local
                .failed_deletion_bytes
                .saturating_add(peers.failed_deletion_bytes),
            orphaned_bytes: peers.orphaned_bytes,
            orphaned_reserved_bytes: peers.orphaned_reserved_bytes,
            scoped_committed_bytes: local
                .committed_bytes
                .saturating_add(peers.scoped_committed_bytes),
            scoped_failed_deletion_bytes: local
                .failed_deletion_bytes
                .saturating_add(peers.scoped_failed_deletion_bytes),
            scoped_orphaned_bytes: peers.scoped_orphaned_bytes,
            live_peers: peers.live_peers,
        })
    }
}

impl Drop for DiskLedger {
    fn drop(&mut self) {
        // Never remove a record that still tracks durable backing or failed durable
        // settlement: mark it dropped and preserve it until explicit reconciliation.
        let degraded = self.is_degraded();
        let preserve_evidence = degraded || {
            let local = self.local.lock().unwrap_or_else(|e| e.into_inner());
            local.reserved_bytes > 0
                || local.committed_bytes > 0
                || local.retained_bytes > 0
                || local.failed_deletion_bytes > 0
        };
        let Ok(_lock) = self.lock_exclusive() else {
            return;
        };
        if preserve_evidence {
            let next = {
                let mut local = self.local.lock().unwrap_or_else(|e| e.into_inner());
                local.dropped = true;
                local.degraded = degraded;
                local.generation = local.generation.wrapping_add(1);
                local.clone()
            };
            let _ = publish_record(&self.directory, self.pid, &next);
        } else {
            let _ = std::fs::remove_file(self.record_path());
        }
    }
}

/// Process start time from Linux `/proc/<pid>/stat` field 22, or zero when the
/// platform or process cannot answer. Used to detect PID reuse.
pub(crate) fn process_start_time(pid: u32) -> u64 {
    #[cfg(target_os = "linux")]
    {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return 0;
        };
        let Some(after) = stat.rsplit(')').next() else {
            return 0;
        };
        let mut fields = after.split_whitespace();
        // Fields after `)` begin at field 3; starttime is field 22.
        for _ in 0..19 {
            if fields.next().is_none() {
                return 0;
            }
        }
        fields
            .next()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        0
    }
}

/// `(st_dev, statvfs.f_fsid)` of `dir`, the identity a ledger record is bound to.
pub(crate) fn filesystem_identity(dir: &Path) -> Result<(u64, u64), EngError> {
    let meta = std::fs::symlink_metadata(dir).map_err(|err| {
        EngError::MemoryPlan(format!(
            "disk ledger: reading the filesystem identity of {}: {err}",
            dir.display()
        ))
    })?;
    #[cfg(unix)]
    let device = {
        use std::os::unix::fs::MetadataExt;
        meta.dev()
    };
    #[cfg(not(unix))]
    let device = 0;
    let stat = rustix::fs::statvfs(dir).map_err(|err| {
        EngError::MemoryPlan(format!(
            "disk ledger: statvfs of {} failed: {err}",
            dir.display()
        ))
    })?;
    Ok((device, stat.f_fsid))
}

/// Physical bytes allocated to `path`: `st_blocks * 512`, so a sparse file is
/// charged for its blocks rather than its logical length. A hard-linked or
/// shared-extent file is charged its proportional share by link count; this is
/// conservative for reflinks whose link count is one, which are charged once.
pub(crate) fn allocated_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let blocks = meta.blocks().saturating_mul(512);
        let links = meta.nlink().max(1);
        blocks.div_ceil(links)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}
