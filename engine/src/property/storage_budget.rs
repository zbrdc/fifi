//! Generated production-path property campaign for the cross-process disk ledger.
//!
//! Every operation is applied to the production [`DiskLedger`] and to an
//! independent arithmetic model. After each operation the campaign compares the
//! ledger snapshot with the model. A lost reservation, a double settlement, a
//! premature release or a stale orphan count therefore fails immediately. The
//! campaign uses rotating seeds and emits a structured [`PropertyRun`] receipt.

use std::cell::Cell;
use std::collections::HashSet;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

use crate::family::kv_disk::SharedDiskTier;
use crate::family::kv_disk::disk_ledger::{
    DiskLedger, DiskLedgerErr, DiskLedgerRecord, filesystem_identity, process_start_time,
};

use super::model::{SequenceModel, run_sequence};
use super::report::{
    PropertyRun, bounded_cases, replay_hint, rotating_seed, rotating_seed_count, seed_for, started,
};
use super::shrink::ddmin;

const OP_COUNT: usize = 10;
const OP_NAMES: [&str; OP_COUNT] = [
    "reserve",
    "commit",
    "sync_committed",
    "cancel",
    "retain",
    "release_retained",
    "failed_deletion",
    "clear_failed_deletion",
    "crash_peer",
    "reconcile_orphans",
];

#[derive(Clone, Debug, PartialEq, Eq)]
enum StorageOp {
    Reserve {
        owner: u8,
        bytes: u64,
        exhaust_host_reserve: bool,
    },
    Commit {
        owner: u8,
        reserved: u64,
        actual: u64,
    },
    SyncCommitted {
        owner: u8,
        total_committed: u64,
    },
    Cancel {
        owner: u8,
        reserved: u64,
    },
    Retain {
        owner: u8,
        bytes: u64,
    },
    ReleaseRetained {
        owner: u8,
        bytes: u64,
    },
    FailedDeletion {
        owner: u8,
        bytes: u64,
    },
    ClearFailedDeletion {
        owner: u8,
        bytes: u64,
    },
    CrashPeer {
        reserved: u64,
        committed: u64,
        retained: u64,
        failed_deletion: u64,
        reused_pid: bool,
        with_tmp: bool,
    },
    ReconcileOrphans {
        owner: u8,
    },
}

impl StorageOp {
    fn index(&self) -> usize {
        match self {
            Self::Reserve { .. } => 0,
            Self::Commit { .. } => 1,
            Self::SyncCommitted { .. } => 2,
            Self::Cancel { .. } => 3,
            Self::Retain { .. } => 4,
            Self::ReleaseRetained { .. } => 5,
            Self::FailedDeletion { .. } => 6,
            Self::ClearFailedDeletion { .. } => 7,
            Self::CrashPeer { .. } => 8,
            Self::ReconcileOrphans { .. } => 9,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct OwnerModel {
    reserved: u64,
    committed: u64,
    retained: u64,
    failed_deletion: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct StorageModel {
    owners: [OwnerModel; 2],
    orphaned_bytes: u64,
    orphaned_reserved_bytes: u64,
    next_crash_instance: u64,
}

impl StorageModel {
    fn total_reserved(&self) -> u64 {
        self.owners[0]
            .reserved
            .saturating_add(self.owners[1].reserved)
    }

    fn total_committed(&self) -> u64 {
        self.owners[0]
            .committed
            .saturating_add(self.owners[1].committed)
    }

    fn total_retained(&self) -> u64 {
        self.owners[0]
            .retained
            .saturating_add(self.owners[1].retained)
    }

    fn total_failed_deletion(&self) -> u64 {
        self.owners[0]
            .failed_deletion
            .saturating_add(self.owners[1].failed_deletion)
    }
}

struct StorageWorld {
    // Drop order matters: both ledgers remove their records before `_dir` drops.
    ledgers: [DiskLedger; 2],
    device: u64,
    fsid: u64,
    _dir: tempfile::TempDir,
    model: StorageModel,
    coverage: [u64; OP_COUNT],
    exhaustion_rejections: u64,
    gc_passes: u64,
}

impl StorageWorld {
    fn new() -> Result<Self, String> {
        let dir = tempfile::tempdir().map_err(|err| format!("tempdir: {err:?}"))?;
        let (device, fsid) =
            filesystem_identity(dir.path()).map_err(|err| format!("identity: {err:?}"))?;
        let ledger_a =
            DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid)
                .map_err(|err| format!("attach a: {err:?}"))?;
        let ledger_b =
            DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid)
                .map_err(|err| format!("attach b: {err:?}"))?;
        Ok(Self {
            ledgers: [ledger_a, ledger_b],
            device,
            fsid,
            _dir: dir,
            model: StorageModel {
                next_crash_instance: (1u64 << 62),
                ..StorageModel::default()
            },
            coverage: [0; OP_COUNT],
            exhaustion_rejections: 0,
            gc_passes: 0,
        })
    }
}

impl SequenceModel for StorageWorld {
    type Op = StorageOp;

    fn apply(&mut self, op: &Self::Op) -> Result<(), String> {
        let mut counts = self.coverage;
        counts[op.index()] += 1;
        self.coverage = counts;
        match op {
            StorageOp::Reserve {
                owner,
                bytes,
                exhaust_host_reserve,
            } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let reserve_bytes = if *exhaust_host_reserve {
                    // Unconditionally exceed host free space so concurrent build scratch changes
                    // between reading free_bytes and DiskLedger::admit_locked cannot race past it.
                    u64::MAX
                } else {
                    0
                };
                match ledger.admit_locked(&lock, SharedDiskTier::KvDisk, *bytes, reserve_bytes) {
                    Ok(()) => {
                        if *exhaust_host_reserve && *bytes > 0 {
                            return Err(format!(
                                "admitted {bytes} bytes despite host exhaustion reserve"
                            ));
                        }
                        self.model.owners[idx].reserved =
                            self.model.owners[idx].reserved.saturating_add(*bytes);
                    }
                    Err(DiskLedgerErr::InsufficientPhysicalHeadroom { .. }) => {
                        self.exhaustion_rejections += 1;
                    }
                    Err(err) => return Err(format!("admit: {err:?}")),
                }
            }
            StorageOp::Commit {
                owner,
                reserved,
                actual,
            } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let reserved = (*reserved).min(self.model.owners[idx].reserved);
                ledger
                    .settle_locked(&lock, reserved, *actual)
                    .map_err(|err| format!("settle: {err:?}"))?;
                self.model.owners[idx].reserved -= reserved;
                self.model.owners[idx].committed =
                    self.model.owners[idx].committed.saturating_add(*actual);
            }
            StorageOp::SyncCommitted {
                owner,
                total_committed,
            } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                ledger
                    .sync_committed_locked(&lock, *total_committed)
                    .map_err(|err| format!("sync_committed: {err:?}"))?;
                let model_owner = &mut self.model.owners[idx];
                model_owner.committed = *total_committed;
                model_owner.retained = model_owner.retained.min(*total_committed);
                model_owner.failed_deletion = model_owner.failed_deletion.min(*total_committed);
            }
            StorageOp::Cancel { owner, reserved } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let reserved = (*reserved).min(self.model.owners[idx].reserved);
                ledger
                    .cancel_locked(&lock, reserved)
                    .map_err(|err| format!("cancel: {err:?}"))?;
                self.model.owners[idx].reserved -= reserved;
            }
            StorageOp::Retain { owner, bytes } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let available = self.model.owners[idx]
                    .committed
                    .saturating_sub(self.model.owners[idx].retained);
                let bytes = (*bytes).min(available);
                ledger
                    .retain_locked(&lock, bytes)
                    .map_err(|err| format!("retain: {err:?}"))?;
                self.model.owners[idx].retained =
                    self.model.owners[idx].retained.saturating_add(bytes);
            }
            StorageOp::ReleaseRetained { owner, bytes } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                ledger
                    .release_retained_locked(&lock, *bytes)
                    .map_err(|err| format!("release: {err:?}"))?;
                self.model.owners[idx].retained =
                    self.model.owners[idx].retained.saturating_sub(*bytes);
            }
            StorageOp::FailedDeletion { owner, bytes } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let available = self.model.owners[idx]
                    .committed
                    .saturating_sub(self.model.owners[idx].failed_deletion);
                let bytes = (*bytes).min(available);
                ledger
                    .record_failed_deletion_locked(&lock, bytes)
                    .map_err(|err| format!("failed deletion: {err:?}"))?;
                self.model.owners[idx].failed_deletion =
                    self.model.owners[idx].failed_deletion.saturating_add(bytes);
            }
            StorageOp::ClearFailedDeletion { owner, bytes } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                ledger
                    .clear_failed_deletion_locked(&lock, *bytes)
                    .map_err(|err| format!("clear failed deletion: {err:?}"))?;
                self.model.owners[idx].failed_deletion = self.model.owners[idx]
                    .failed_deletion
                    .saturating_sub(*bytes);
            }
            StorageOp::CrashPeer {
                reserved,
                committed,
                retained,
                failed_deletion,
                reused_pid,
                with_tmp,
            } => {
                let lock = self.ledgers[0]
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let instance = self.model.next_crash_instance;
                self.model.next_crash_instance += 1;
                let pid = if *reused_pid {
                    std::process::id()
                } else {
                    u32::MAX
                };
                let start_time = if *reused_pid {
                    process_start_time(pid).wrapping_add(1)
                } else {
                    0
                };
                // Retain/failed-deletion fields are bounded subsets of committed backing.
                let retained = (*retained).min(*committed);
                let failed_deletion = (*failed_deletion).min(*committed);
                let record = DiskLedgerRecord {
                    pid,
                    instance_id: instance,
                    device: self.device,
                    fsid: self.fsid,
                    scope_key: 0,
                    tier: 0,
                    reserved_bytes: *reserved,
                    committed_bytes: *committed,
                    retained_bytes: retained,
                    failed_deletion_bytes: failed_deletion,
                    start_time,
                    generation: 1,
                    dropped: false,
                    degraded: false,
                };
                let rec_path = self
                    ._dir
                    .path()
                    .join(format!("{pid}.disk.{instance:016x}.json"));
                std::fs::write(
                    &rec_path,
                    serde_json::to_vec(&record).map_err(|e| format!("serialize: {e:?}"))?,
                )
                .map_err(|e| format!("write crash peer: {e:?}"))?;
                if *with_tmp {
                    let tmp_path = self
                        ._dir
                        .path()
                        .join(format!("{}.{instance}.tmp", u32::MAX));
                    std::fs::write(&tmp_path, b"abandoned")
                        .map_err(|e| format!("write dead tmp: {e:?}"))?;
                }
                drop(lock);
                self.model.orphaned_bytes = self.model.orphaned_bytes.saturating_add(*committed);
                self.model.orphaned_reserved_bytes =
                    self.model.orphaned_reserved_bytes.saturating_add(*reserved);
            }
            StorageOp::ReconcileOrphans { owner } => {
                let idx = usize::from(*owner & 1);
                let ledger = &self.ledgers[idx];
                let lock = ledger
                    .lock_exclusive()
                    .map_err(|err| format!("lock: {err:?}"))?;
                let reclaimed = ledger
                    .reconcile_orphans_locked(&lock)
                    .map_err(|err| format!("reconcile orphans: {err:?}"))?;
                if reclaimed != self.model.orphaned_bytes {
                    return Err(format!(
                        "reclaim mismatch: reclaimed {reclaimed} != expected orphaned {}",
                        self.model.orphaned_bytes
                    ));
                }
                let second = ledger
                    .reconcile_orphans_locked(&lock)
                    .map_err(|err| format!("idempotent reconcile orphans: {err:?}"))?;
                if second != 0 {
                    return Err(format!(
                        "reconcile_orphans not idempotent: second pass returned {second}"
                    ));
                }
                self.model.orphaned_bytes = 0;
                self.model.orphaned_reserved_bytes = 0;
                self.gc_passes += 1;
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        for owner in &self.model.owners {
            if owner.retained > owner.committed {
                return Err(format!(
                    "model invariant violated: retained {} > committed {}",
                    owner.retained, owner.committed
                ));
            }
            if owner.failed_deletion > owner.committed {
                return Err(format!(
                    "model invariant violated: failed_deletion {} > committed {}",
                    owner.failed_deletion, owner.committed
                ));
            }
        }
        for (idx, ledger) in self.ledgers.iter().enumerate() {
            let lock = ledger
                .lock_exclusive()
                .map_err(|err| format!("lock {idx}: {err:?}"))?;
            let snap = ledger
                .snapshot_locked(&lock)
                .map_err(|err| format!("snapshot {idx}: {err:?}"))?;
            if snap.live_peers != 1 {
                return Err(format!("ledger {idx}: live_peers {} != 1", snap.live_peers));
            }
            if snap.reserved_bytes != self.model.total_reserved() {
                return Err(format!(
                    "ledger {idx} reserved bytes: {} != model {}",
                    snap.reserved_bytes,
                    self.model.total_reserved()
                ));
            }
            if snap.committed_bytes != self.model.total_committed() {
                return Err(format!(
                    "ledger {idx} committed bytes: {} != model {}",
                    snap.committed_bytes,
                    self.model.total_committed()
                ));
            }
            if snap.retained_bytes != self.model.total_retained() {
                return Err(format!(
                    "ledger {idx} retained bytes: {} != model {}",
                    snap.retained_bytes,
                    self.model.total_retained()
                ));
            }
            if snap.failed_deletion_bytes != self.model.total_failed_deletion() {
                return Err(format!(
                    "ledger {idx} failed_deletion bytes: {} != model {}",
                    snap.failed_deletion_bytes,
                    self.model.total_failed_deletion()
                ));
            }
            if snap.orphaned_bytes != self.model.orphaned_bytes
                || snap.orphaned_reserved_bytes != self.model.orphaned_reserved_bytes
            {
                return Err(format!(
                    "ledger {idx} orphan mismatch: ({}, {}) != model ({}, {})",
                    snap.orphaned_bytes,
                    snap.orphaned_reserved_bytes,
                    self.model.orphaned_bytes,
                    self.model.orphaned_reserved_bytes
                ));
            }
        }
        // Verify no dead-PID .tmp remnants remain after any scan.
        if let Ok(entries) = std::fs::read_dir(self._dir.path()) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && name.ends_with(".tmp")
                {
                    return Err(format!(
                        "unreaped dead tmp file remained after scan: {name}"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn op_strategy() -> impl Strategy<Value = StorageOp> {
    prop_oneof![
        (0u8..=1, 1u64..=64, prop::bool::weighted(0.15)).prop_map(
            |(owner, bytes, exhaust_host_reserve)| StorageOp::Reserve {
                owner,
                bytes,
                exhaust_host_reserve,
            }
        ),
        (0u8..=1, 0u64..=64, 0u64..=64).prop_map(|(owner, reserved, actual)| {
            StorageOp::Commit {
                owner,
                reserved,
                actual,
            }
        }),
        (0u8..=1, 0u64..=96).prop_map(|(owner, total_committed)| StorageOp::SyncCommitted {
            owner,
            total_committed
        }),
        (0u8..=1, 0u64..=64).prop_map(|(owner, reserved)| StorageOp::Cancel { owner, reserved }),
        (0u8..=1, 0u64..=64).prop_map(|(owner, bytes)| StorageOp::Retain { owner, bytes }),
        (0u8..=1, 0u64..=64).prop_map(|(owner, bytes)| StorageOp::ReleaseRetained { owner, bytes }),
        (0u8..=1, 0u64..=64).prop_map(|(owner, bytes)| StorageOp::FailedDeletion { owner, bytes }),
        (0u8..=1, 0u64..=64)
            .prop_map(|(owner, bytes)| StorageOp::ClearFailedDeletion { owner, bytes }),
        (
            0u64..=32,
            0u64..=64,
            0u64..=16,
            0u64..=16,
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(
                |(reserved, committed, retained, failed_deletion, reused_pid, with_tmp)| {
                    StorageOp::CrashPeer {
                        reserved,
                        committed,
                        retained,
                        failed_deletion,
                        reused_pid,
                        with_tmp,
                    }
                }
            ),
        (0u8..=1).prop_map(|owner| StorageOp::ReconcileOrphans { owner }),
    ]
}

fn run_campaign(name: &'static str, cases: u32, seed: u64) {
    let started = started();
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let coverage = Cell::new([0u64; OP_COUNT]);
    let rejections = Cell::new(0u64);
    let gc_passes = Cell::new(0u64);
    let result = runner.run(&prop::collection::vec(op_strategy(), 0..=40), |ops| {
        let mut world = match StorageWorld::new() {
            Ok(world) => world,
            Err(reason) => return Err(TestCaseError::fail(reason)),
        };
        let res = run_sequence(&mut world, &ops);
        let mut counts = coverage.get();
        for (dst, src) in counts.iter_mut().zip(world.coverage.iter()) {
            *dst += *src;
        }
        coverage.set(counts);
        rejections.set(rejections.get() + world.exhaustion_rejections);
        gc_passes.set(gc_passes.get() + world.gc_passes);
        match res {
            Ok(()) => Ok(()),
            Err(reason) => Err(TestCaseError::fail(reason)),
        }
    });
    let elapsed = started.elapsed();
    let counts = coverage.get();
    let mut seen_categories = HashSet::new();
    for (op_name, count) in OP_NAMES.iter().zip(counts.iter()) {
        if *count > 0 {
            seen_categories.insert(*op_name);
        }
    }
    let run = PropertyRun {
        name,
        seed,
        cases,
        elapsed,
        coverage: OP_NAMES
            .iter()
            .zip(counts.iter())
            .map(|(name, count)| (*name, *count))
            .collect(),
        transitions: Vec::new(),
        categories: seen_categories
            .into_iter()
            .map(|cat| (cat.to_owned(), 1))
            .collect(),
        rejections: vec![("exhaust_host_reserve", rejections.get())],
        sequence_digest: format!("gc_passes={}", gc_passes.get()),
        shrink: None,
        result: if result.is_ok() { "ok" } else { "fail" },
    };
    run.finish();
    match result {
        Ok(()) => {}
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => {
            let shrunk = ddmin(&minimal, |candidate| {
                let mut world = match StorageWorld::new() {
                    Ok(world) => world,
                    Err(_) => return false,
                };
                run_sequence(&mut world, candidate).is_err()
            });
            let still_fails = {
                let mut world = match StorageWorld::new() {
                    Ok(world) => world,
                    Err(_) => return,
                };
                run_sequence(&mut world, &shrunk.value).err()
            };
            panic!(
                "property {name} failed: {reason}\nproptest minimal: {minimal:#?}\n\
                 ddmin minimal ({} attempts): {:?}\nstill fails: {still_fails:?}\n{}",
                shrunk.attempts,
                shrunk.value,
                replay_hint(name, seed, &shrunk.value)
            );
        }
    }
}

#[test]
fn cross_process_disk_ledger_preserves_reservation_and_settlement_conservation() {
    let cases = bounded_cases();
    let seed = seed_for("storage_budget.cross_process");
    run_campaign("storage_budget.cross_process", cases, seed);
    for rotating in 0..rotating_seed_count() {
        run_campaign(
            "storage_budget.cross_process.rotating",
            cases,
            rotating_seed("storage_budget.cross_process.rotating", u64::from(rotating)),
        );
    }
}
