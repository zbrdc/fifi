use super::disk_ledger::{
    DiskLedger, DiskLedgerErr, DiskLedgerRecord, allocated_bytes, filesystem_identity,
};
use super::*;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::time::{Duration, Instant};

fn load(weights: &str) -> LoadIdentity {
    LoadIdentity::unscoped(
        weights,
        "tok",
        "tpl",
        "steps-fp16",
        "delta-2x-kv-3",
        FamilyContract {
            adapter: "test.adapter",
            backend: "test.backend",
            snapshot_schema: "test.state.v1",
            payload_abi: "test.payload.v1",
            position_policy: "absolute",
            render_mode: "chat",
        },
    )
}

/// Whether the direct-buffered reader passes its Linux declines for `dep`.
#[cfg(unix)]
fn direct_fast_path_here(root: &disk_store::DiskRoot, dep: &disk_store::Dependency) -> bool {
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    {
        let file = std::fs::File::open(root.object_path(&dep.id)).unwrap();
        disk_store::direct_fast_path_served(&file, dep.file_bytes)
    }
    #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
    {
        let _ = (root, dep);
        true
    }
}

#[test]
fn slab_capacity_defaults_to_a_bounded_share_of_free_space() {
    let free = 100u64 << 30;
    let expected = ((free - MIN_FREE_RESERVE) / QUOTA_FREE_DIVISOR).min(QUOTA_CAP_BYTES);
    assert_eq!(slab_capacity_from_free(None, free).unwrap(), expected);
    assert_eq!(slab_capacity_from_free(Some(1), free).unwrap(), 1);
    assert_eq!(
        slab_capacity_from_free(Some(u64::MAX), free).unwrap(),
        free - MIN_FREE_RESERVE
    );
    let error = slab_capacity_from_free(None, MIN_FREE_RESERVE / 2).unwrap_err();
    assert!(error.describe().contains("reserve"), "{error:?}");
    let error = slab_capacity_from_free(Some(0), free).unwrap_err();
    assert!(error.describe().contains("nonzero"), "{error:?}");
}

#[test]
fn a_filesystem_guard_refuses_a_write_that_would_cross_the_reserve() {
    let dir = tempfile::tempdir().unwrap();
    let budget = SharedDiskBudget::shared_for_test(1 << 30);
    budget
        .attach_filesystem_guard(dir.path(), u64::MAX)
        .unwrap();
    assert_eq!(budget.filesystem_headroom_bytes(), Some(0));
    assert!(matches!(
        budget.try_reserve_write(SharedDiskTier::KvDisk, 1),
        Err(DiskReservationErr::InsufficientHeadroom { .. })
    ));
}

#[test]
fn a_filesystem_guard_allows_a_write_within_headroom() {
    let dir = tempfile::tempdir().unwrap();
    let budget = SharedDiskBudget::shared_for_test(1 << 30);
    budget.attach_filesystem_guard(dir.path(), 0).unwrap();
    assert!(budget.filesystem_headroom_bytes().unwrap() > 0);
    let reservation = budget.try_reserve_write(SharedDiskTier::KvDisk, 1).unwrap();
    drop(reservation);
}

fn ledger_peer(
    dir: &std::path::Path,
    pid: u32,
    instance: u64,
    reserved: u64,
    committed: u64,
    device: u64,
    fsid: u64,
) {
    let record = DiskLedgerRecord {
        pid,
        instance_id: instance,
        device,
        fsid,
        scope_key: 0,
        tier: 0,
        reserved_bytes: reserved,
        committed_bytes: committed,
        retained_bytes: 0,
        failed_deletion_bytes: 0,
        start_time: if pid == u32::MAX {
            0
        } else {
            super::disk_ledger::process_start_time(pid)
        },
        generation: 1,
        dropped: false,
        degraded: false,
    };
    let path = dir.join(format!("{pid}.disk.{instance:016x}.json"));
    std::fs::write(path, serde_json::to_vec(&record).unwrap()).unwrap();
}

#[test]
fn a_ledger_refuses_a_filesystem_identity_that_does_not_match() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    let error = DiskLedger::attach(
        dir.path().to_path_buf(),
        std::process::id(),
        device,
        fsid.wrapping_add(1),
    )
    .unwrap_err();
    assert!(error.describe().contains("identity changed"), "{error:?}");
}

#[test]
fn a_dead_owner_becomes_orphaned_backing_not_a_live_reservation() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    ledger_peer(dir.path(), u32::MAX, 1, 100, 500, device, fsid);
    let ledger =
        DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();
    let lock = ledger.lock_exclusive().unwrap();
    let snap = ledger.scan_locked(&lock).unwrap();
    assert_eq!(snap.orphaned_bytes, 500);
    assert_eq!(snap.orphaned_reserved_bytes, 100);
    assert_eq!(snap.live_peers, 0);
    assert_eq!(snap.reserved_bytes, 0);
}

#[test]
fn a_peer_reservation_consumes_physical_headroom() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    // Exceed free space by 1 GiB so concurrent host scratch reclamation between statvfs and
    // admit_locked cannot raise free_bytes above this simulated peer reservation.
    let free = free_bytes(dir.path()).unwrap().saturating_add(1 << 30);
    ledger_peer(
        dir.path(),
        std::process::id(),
        (1u64 << 62) + 7,
        free,
        0,
        device,
        fsid,
    );
    let ledger =
        DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();
    let lock = ledger.lock_exclusive().unwrap();
    let error = ledger
        .admit_locked(&lock, SharedDiskTier::KvDisk, 1, 0)
        .unwrap_err();
    assert!(
        matches!(error, DiskLedgerErr::InsufficientPhysicalHeadroom { .. }),
        "{error:?}"
    );
}

#[test]
fn two_ledgers_conserve_their_combined_unmaterialized_reservations() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    let a = DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();
    let b = DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();
    let lock_a = a.lock_exclusive().unwrap();
    a.admit_locked(&lock_a, SharedDiskTier::KvDisk, 100, 0)
        .unwrap();
    drop(lock_a);
    let lock_b = b.lock_exclusive().unwrap();
    b.admit_locked(&lock_b, SharedDiskTier::Honeycomb, 150, 0)
        .unwrap();
    let snap = b.snapshot_locked(&lock_b).unwrap();
    assert_eq!(snap.reserved_bytes, 250);
}

#[test]
fn a_reservation_settles_exactly_once() {
    let dir = tempfile::tempdir().unwrap();
    let budget = SharedDiskBudget::shared_for_test(1 << 30);
    budget
        .attach_cross_process_ledger(dir.path().to_path_buf())
        .unwrap();
    let reservation = budget
        .try_reserve_write(SharedDiskTier::KvDisk, 100)
        .unwrap();
    let snap = budget.disk_ledger_snapshot().unwrap();
    assert_eq!(snap.reserved_bytes, 100);
    reservation.commit(80);
    let snap = budget.disk_ledger_snapshot().unwrap();
    assert_eq!(snap.reserved_bytes, 0);
    assert_eq!(snap.committed_bytes, 80);
}

#[test]
fn a_filesystem_guard_and_ledger_cannot_both_be_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let free_probe = free_bytes(dir.path()).unwrap();
    // Scale the headroom window (up to 256 MiB) above the 1 GiB-scale host tempdir jitter so
    // concurrent builds/tests writing or deleting megabytes cannot mask or trip the guard.
    let probe_slack = (free_probe / 8).clamp(1 << 20, 256 << 20);
    let budget = SharedDiskBudget::shared_for_test(probe_slack.saturating_mul(2));
    budget
        .attach_cross_process_ledger(dir.path().to_path_buf())
        .unwrap();
    // The ledger record occupies a filesystem block, so measure free space after it exists.
    let free = free_bytes(dir.path()).unwrap();
    let slack = (free / 8).clamp(1 << 20, 256 << 20);
    let req = ((slack * 2) / 3).max(1);
    budget
        .attach_filesystem_guard(dir.path(), free.saturating_sub(slack))
        .unwrap();
    let first = budget
        .try_reserve_write(SharedDiskTier::KvDisk, req)
        .unwrap();
    assert!(matches!(
        budget.try_reserve_write(SharedDiskTier::KvDisk, req),
        Err(DiskReservationErr::InsufficientHeadroom { .. })
    ));
    drop(first);
    assert!(budget.try_reserve_write(SharedDiskTier::KvDisk, 1).is_ok());
}

#[test]
fn allocated_bytes_charges_blocks_and_divides_hard_links() {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir().unwrap();
    let sparse = dir.path().join("sparse");
    let file = std::fs::File::create(&sparse).unwrap();
    file.set_len(1 << 20).unwrap();
    drop(file);
    assert!(allocated_bytes(&sparse) < (1 << 20));
    let shared = dir.path().join("shared");
    std::fs::write(&shared, vec![0u8; 65_536]).unwrap();
    let link = dir.path().join("link");
    std::fs::hard_link(&shared, &link).unwrap();
    let one = allocated_bytes(&shared);
    let two = allocated_bytes(&link);
    assert!(one > 0);
    assert_eq!(one, two);
    let meta = std::fs::metadata(&shared).unwrap();
    assert_eq!(one, meta.blocks().saturating_mul(512).div_ceil(2));
    // Odd link count uses ceiling division so shared small files never round below real blocks.
    let link2 = dir.path().join("link2");
    std::fs::hard_link(&shared, &link2).unwrap();
    let three = allocated_bytes(&shared);
    let meta3 = std::fs::metadata(&shared).unwrap();
    assert_eq!(three, meta3.blocks().saturating_mul(512).div_ceil(3));
    assert!(three > 0);
}

#[test]
fn a_peer_record_from_another_filesystem_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    ledger_peer(
        dir.path(),
        std::process::id(),
        (1u64 << 62) + 9,
        1,
        0,
        device,
        fsid.wrapping_add(1),
    );
    let ledger =
        DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();
    let lock = ledger.lock_exclusive().unwrap();
    let error = ledger.scan_locked(&lock).unwrap_err();
    assert!(
        error.describe().contains("different filesystem"),
        "{error:?}"
    );
}

#[test]
fn shared_budget_with_ledger_does_not_double_count_local_committed_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let budget = SharedDiskBudget::shared_for_test(1000);
    budget
        .attach_cross_process_ledger(dir.path().to_path_buf())
        .unwrap();

    let first = budget
        .try_reserve_write(SharedDiskTier::KvDisk, 600)
        .unwrap();
    first.commit(600);
    let snap_after_first = budget.disk_ledger_snapshot().unwrap();
    assert_eq!(snap_after_first.committed_bytes, 600);
    assert_eq!(snap_after_first.reserved_bytes, 0);

    // Remaining quota is 400 B (previously double-counting local committed failed at 1200 > 1000).
    assert!(matches!(
        budget.try_reserve_write(SharedDiskTier::KvDisk, 401),
        Err(DiskReservationErr::InsufficientHeadroom {
            requested_bytes: 401,
            available_bytes: 400,
        })
    ));
    let second = budget
        .try_reserve_write(SharedDiskTier::KvDisk, 400)
        .unwrap();
    second.commit(400);
    assert_eq!(budget.disk_ledger_snapshot().unwrap().committed_bytes, 1000);
}

#[test]
fn shared_budget_syncs_bidirectional_releases_fences_and_failed_deletions_to_ledger() {
    let dir = tempfile::tempdir().unwrap();
    let budget = SharedDiskBudget::shared_for_test(2000);
    budget
        .attach_cross_process_ledger(dir.path().to_path_buf())
        .unwrap();

    let res = budget.try_reserve_kv_write([0x11; 32], 800).unwrap();
    res.commit_reconciled(0, 800, 0, 0);
    assert_eq!(budget.disk_ledger_snapshot().unwrap().committed_bytes, 800);

    // Reader fences retain once on 0 -> 1 and release on 1 -> 0.
    let obj = SharedDiskResource::KvObject([0x11; 32]);
    let fence1 = budget.acquire_reader_fence_bytes(obj, 300);
    let fence2 = budget.acquire_reader_fence_bytes(obj, 300);
    assert_eq!(budget.disk_ledger_snapshot().unwrap().retained_bytes, 300);
    drop(fence1);
    assert_eq!(budget.disk_ledger_snapshot().unwrap().retained_bytes, 300);
    drop(fence2);
    assert_eq!(budget.disk_ledger_snapshot().unwrap().retained_bytes, 0);

    // Failed deletion marks backing until cleared or reclaimed.
    budget.record_failed_deletion(500);
    assert_eq!(
        budget.disk_ledger_snapshot().unwrap().failed_deletion_bytes,
        500
    );
    budget.clear_failed_deletion(200);
    assert_eq!(
        budget.disk_ledger_snapshot().unwrap().failed_deletion_bytes,
        300
    );

    // Shrink via commit_reconciled and release_committed propagates downward and clamps failed_deletion.
    let shrink = budget.try_reserve_kv_write([0x11; 32], 100).unwrap();
    shrink.commit_reconciled(800, 200, 0, 1);
    let snap_shrunk = budget.disk_ledger_snapshot().unwrap();
    assert_eq!(snap_shrunk.committed_bytes, 200);
    assert_eq!(snap_shrunk.failed_deletion_bytes, 200);

    budget.release_committed(SharedDiskTier::KvDisk, 200);
    let snap_empty = budget.disk_ledger_snapshot().unwrap();
    assert_eq!(snap_empty.committed_bytes, 0);
    assert_eq!(snap_empty.failed_deletion_bytes, 0);
}

#[test]
fn disk_ledger_rejects_symlink_and_corrupt_records_and_reconciles_orphans_idempotently() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    let ledger =
        DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();

    // Dead-PID stale tmp and zero-backing dead record are reaped automatically on scan.
    let dead_tmp = dir.path().join(format!("{}.99.tmp", u32::MAX));
    std::fs::write(&dead_tmp, b"partial").unwrap();
    ledger_peer(dir.path(), u32::MAX, 10, 0, 0, device, fsid);
    ledger_peer(dir.path(), u32::MAX, 11, 50, 400, device, fsid);
    // Reused PID check: same PID with different start_time counts as orphaned.
    let stale_instance = (1u64 << 62) + 12;
    let stale_reused = DiskLedgerRecord {
        pid: std::process::id(),
        instance_id: stale_instance,
        device,
        fsid,
        scope_key: 0,
        tier: 0,
        reserved_bytes: 25,
        committed_bytes: 125,
        retained_bytes: 0,
        failed_deletion_bytes: 0,
        start_time: super::disk_ledger::process_start_time(std::process::id()).wrapping_add(1),
        generation: 1,
        dropped: false,
        degraded: false,
    };
    std::fs::write(
        dir.path().join(format!(
            "{}.disk.{:016x}.json",
            std::process::id(),
            stale_instance
        )),
        serde_json::to_vec(&stale_reused).unwrap(),
    )
    .unwrap();

    let snap = {
        let lock = ledger.lock_exclusive().unwrap();
        ledger.scan_locked(&lock).unwrap()
    };
    assert!(!dead_tmp.exists(), "dead-PID .tmp must be reaped");
    assert_eq!(snap.orphaned_bytes, 525);
    assert_eq!(snap.orphaned_reserved_bytes, 75);

    // Explicit orphan reconciliation returns reclaimed bytes once, then 0 idempotently.
    assert_eq!(ledger.reconcile_orphans().unwrap(), 525);
    assert_eq!(ledger.reconcile_orphans().unwrap(), 0);

    // Corrupt peer JSON fails closed.
    let corrupt_path = dir
        .path()
        .join(format!("{}.disk.{:016x}.json", u32::MAX, 77u64));
    std::fs::write(&corrupt_path, b"{not-json").unwrap();
    {
        let lock = ledger.lock_exclusive().unwrap();
        assert!(ledger.scan_locked(&lock).is_err());
    }
    let _ = std::fs::remove_file(&corrupt_path);

    // Symlink peer record fails closed via O_NOFOLLOW.
    #[cfg(unix)]
    {
        let target = dir.path().join("target.json");
        std::fs::write(&target, b"{}").unwrap();
        let sym_path = dir
            .path()
            .join(format!("{}.disk.{:016x}.json", u32::MAX, 88u64));
        std::os::unix::fs::symlink(&target, &sym_path).unwrap();
        let lock = ledger.lock_exclusive().unwrap();
        let err = ledger.scan_locked(&lock).unwrap_err();
        assert!(err.describe().contains("symlink"), "{err:?}");
        let _ = std::fs::remove_file(&sym_path);
    }
}

#[test]
fn concurrent_shared_budget_reserve_commit_cancel_and_fence_keep_lock_order() {
    let dir = tempfile::tempdir().unwrap();
    let budget = SharedDiskBudget::shared_for_test(4096);
    budget
        .attach_cross_process_ledger(dir.path().to_path_buf())
        .unwrap();

    std::thread::scope(|scope| {
        for tid in 0..4u8 {
            let b = Arc::clone(&budget);
            scope.spawn(move || {
                for iter in 0..16u64 {
                    if let Ok(res) = b.try_reserve_write(SharedDiskTier::Honeycomb, 256) {
                        if (iter + u64::from(tid)) % 2 == 0 {
                            res.commit(128);
                            let fence = b.acquire_reader_fence_bytes(
                                SharedDiskResource::HoneycombChunk([tid; 32]),
                                64,
                            );
                            let _ = b.disk_ledger_snapshot();
                            drop(fence);
                            b.release_committed(SharedDiskTier::Honeycomb, 128);
                        } else {
                            drop(res);
                        }
                    }
                }
            });
        }
    });

    let final_budget = budget.snapshot();
    assert_eq!(final_budget.honeycomb_in_flight_bytes, 0);
    assert_eq!(final_budget.honeycomb_used_bytes, 0);
    assert_eq!(final_budget.honeycomb_active_readers, 0);
    let final_snap = budget.disk_ledger_snapshot().unwrap();
    assert_eq!(final_snap.reserved_bytes, 0);
    assert_eq!(final_snap.committed_bytes, 0);
    assert_eq!(final_snap.retained_bytes, 0);
}

#[test]
fn attach_local_storage_backing_scopes_distinct_dirs_and_shares_same_dir_and_physical_headroom() {
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let (dev_a, fsid_a) = filesystem_identity(dir_a.path()).unwrap();
    let (dev_b, fsid_b) = filesystem_identity(dir_b.path()).unwrap();
    assert_eq!(
        (dev_a, fsid_a),
        (dev_b, fsid_b),
        "test tempdirs must share one filesystem"
    );

    let budget_b = SharedDiskBudget::shared_for_test(1_000_000);
    budget_b
        .attach_local_storage_backing_if_unset(dir_b.path(), 0)
        .unwrap();

    // Two distinct owners bound via attach_local_storage_backing_if_unset to the SAME backing
    // dir share logical quota and physical headroom across independent SharedDiskBudgets.
    let same_dir_1 = SharedDiskBudget::shared_for_test(1_000_000);
    same_dir_1
        .attach_local_storage_backing_if_unset(dir_a.path(), 0)
        .unwrap();
    let same_dir_2 = SharedDiskBudget::shared_for_test(1_000_000);
    same_dir_2
        .attach_local_storage_backing_if_unset(dir_a.path(), 0)
        .unwrap();

    // Ledger records exist on disk now; leave substantial headroom above the physical reserve
    // (up to 256 MiB, at least 2 MiB) so background scratch activity cannot clip the 1 MB quota.
    let free_a = free_bytes(dir_a.path()).unwrap();
    let slack_a = (free_a / 8).clamp(2 << 20, 256 << 20);
    let reserve_guard = free_a.saturating_sub(slack_a);
    same_dir_1
        .attach_filesystem_guard(dir_a.path(), reserve_guard)
        .unwrap();

    // Reservation on same_dir_1 consumes both shared physical headroom and same-scope quota.
    let res1 = same_dir_1
        .try_reserve_write(SharedDiskTier::KvDisk, 600_000)
        .unwrap();
    assert!(matches!(
        same_dir_1.try_reserve_write(SharedDiskTier::KvDisk, 600_000),
        Err(DiskReservationErr::InsufficientHeadroom { .. })
    ));
    res1.commit(600_000);

    // same_dir_2 sees same_dir_1's 600_000 B committed bytes on the shared backing dir -> 400_000 B left.
    assert!(matches!(
        same_dir_2.try_reserve_write(SharedDiskTier::KvDisk, 400_001),
        Err(DiskReservationErr::InsufficientHeadroom {
            requested_bytes: 400_001,
            available_bytes: 400_000,
        })
    ));
    let res2 = same_dir_2
        .try_reserve_write(SharedDiskTier::KvDisk, 400_000)
        .unwrap();
    drop(res2);

    // Distinct backing dir_b keeps its full 1_000_000 B logical quota even while same_dir_1 holds
    // 600_000 B committed on dir_a!
    let res_b = budget_b
        .try_reserve_write(SharedDiskTier::KvDisk, 1_000_000)
        .unwrap();
    drop(res_b);
    same_dir_1.release_committed(SharedDiskTier::KvDisk, 600_000);
}

#[test]
fn dead_owner_with_retained_and_failed_deletion_does_not_double_count_orphaned_backing() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    let record = DiskLedgerRecord {
        pid: u32::MAX,
        instance_id: 42,
        device,
        fsid,
        scope_key: 0,
        tier: 0,
        reserved_bytes: 0,
        committed_bytes: 500,
        retained_bytes: 200,
        failed_deletion_bytes: 100,
        start_time: 0,
        generation: 1,
        dropped: false,
        degraded: false,
    };
    let path = dir
        .path()
        .join(format!("{}.disk.{:016x}.json", u32::MAX, 42u64));
    std::fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();

    let ledger =
        DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();
    let lock = ledger.lock_exclusive().unwrap();
    let snap = ledger.scan_locked(&lock).unwrap();
    assert_eq!(snap.orphaned_bytes, 500);
}

#[test]
fn durable_publish_failure_poisons_ledger_and_nonzero_drop_preserves_record() {
    let dir = tempfile::tempdir().unwrap();
    let (device, fsid) = filesystem_identity(dir.path()).unwrap();
    let ledger =
        DiskLedger::attach(dir.path().to_path_buf(), std::process::id(), device, fsid).unwrap();

    {
        let lock = ledger.lock_exclusive().unwrap();
        ledger
            .admit_locked(&lock, SharedDiskTier::KvDisk, 100, 0)
            .unwrap();
        ledger.settle_locked(&lock, 100, 100).unwrap();
    }

    // Dropping a ledger while committed_bytes > 0 must preserve its record file on disk.
    let pid = std::process::id();
    drop(ledger);
    let preserved_files: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(&format!("{pid}.disk.")) && n.ends_with(".json"))
        })
        .collect();
    assert_eq!(
        preserved_files.len(),
        1,
        "dropping non-zero DiskLedger must preserve durable backing evidence"
    );

    // Failed durable publish in commit() latches degraded mode so later operations fail closed.
    let dir2 = tempfile::tempdir().unwrap();
    let (dev2, fsid2) = filesystem_identity(dir2.path()).unwrap();
    let failing = Arc::new(
        DiskLedger::attach(dir2.path().to_path_buf(), std::process::id(), dev2, fsid2).unwrap(),
    );
    let budget = SharedDiskBudget::shared_for_test(1000);
    budget
        .attach_cross_process_ledger(dir2.path().to_path_buf())
        .unwrap();
    let res = budget
        .try_reserve_write(SharedDiskTier::KvDisk, 200)
        .unwrap();
    failing.set_inject_publish_failure(true);
    {
        let lock = failing.lock_exclusive().unwrap();
        assert!(failing.settle_locked(&lock, 0, 50).is_err());
        assert!(failing.is_degraded());
        assert!(failing.scan_locked(&lock).is_err());
        assert!(
            failing
                .admit_locked(&lock, SharedDiskTier::KvDisk, 1, 0)
                .is_err()
        );
    }
    drop(res);
}

#[test]
fn dropped_nonzero_ledger_preserves_scope_isolated_orphan_until_reconcile() {
    let dir = tempfile::tempdir().unwrap();
    let backing_a = dir.path().join("back-a");
    let backing_b = dir.path().join("back-b");
    std::fs::create_dir_all(&backing_a).unwrap();
    std::fs::create_dir_all(&backing_b).unwrap();
    let (device, fsid) = filesystem_identity(&backing_a).unwrap();
    let pid = std::process::id();

    let dropped_a = DiskLedger::attach_for_backing(
        dir.path().to_path_buf(),
        backing_a.clone(),
        pid,
        device,
        fsid,
    )
    .unwrap();
    {
        let lock = dropped_a.lock_exclusive().unwrap();
        dropped_a
            .admit_locked(&lock, SharedDiskTier::Honeycomb, 4096, 0)
            .unwrap();
        dropped_a.settle_locked(&lock, 4096, 4096).unwrap();
        dropped_a
            .record_failed_deletion_locked(&lock, 4096)
            .unwrap();
    }
    drop(dropped_a);

    // Same-PID peer on backing_a sees the dropped ledger as scoped orphaned backing (not live).
    let peer_a =
        DiskLedger::attach_for_backing(dir.path().to_path_buf(), backing_a, pid, device, fsid)
            .unwrap();
    let snap_a = {
        let lock = peer_a.lock_exclusive().unwrap();
        peer_a.scan_locked(&lock).unwrap()
    };
    assert_eq!(snap_a.live_peers, 0);
    assert_eq!(snap_a.orphaned_bytes, 4096);
    assert_eq!(snap_a.scoped_orphaned_bytes, 4096);

    // Peer on distinct backing_b sees 0 scoped_orphaned_bytes and must NOT reap backing_a.
    let peer_b =
        DiskLedger::attach_for_backing(dir.path().to_path_buf(), backing_b, pid, device, fsid)
            .unwrap();
    let snap_b = {
        let lock = peer_b.lock_exclusive().unwrap();
        assert_eq!(peer_b.reconcile_orphans_locked(&lock).unwrap(), 0);
        peer_b.scan_locked(&lock).unwrap()
    };
    assert_eq!(snap_b.scoped_orphaned_bytes, 0);
    assert_eq!(snap_b.orphaned_bytes, 4096);

    // Explicit reconciliation on backing_a clears backing_a's dropped orphan record idempotently.
    assert_eq!(peer_a.reconcile_orphans().unwrap(), 4096);
    assert_eq!(peer_a.reconcile_orphans().unwrap(), 0);
}

#[test]
fn the_numeric_recipe_version_and_every_digest_enter_the_namespace() {
    let base = load("w").record().namespace();
    assert_eq!(load("w").record().namespace(), base);
    assert_ne!(load("w2").record().namespace(), base);
    let mut other = load("w");
    other.numeric_path = "steps-int8".into();
    assert_ne!(other.record().namespace(), base);
    // A bump of the version (simulated by the text it adds to the numeric path) changes it too.
    let recipe = format!("recipe-v{NUMERIC_RECIPE_VERSION}; steps-fp16");
    let bumped = format!("recipe-v{}; steps-fp16", NUMERIC_RECIPE_VERSION + 1);
    let digest = |text: &str| H64::from_digest(sha256(&[b"numeric", text.as_bytes()]));
    assert_ne!(digest(&recipe), digest(&bumped));
    assert_eq!(load("w").record().numeric_recipe_digest, digest(&recipe));
}

#[test]
fn a_directory_that_serves_direct_io_opens_and_a_missing_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    match probe_direct_io(dir.path()) {
        Ok(rate) => assert!(rate >= WRITE_RATE_FLOOR && rate.is_finite(), "{rate}"),
        Err(reason) => {
            eprintln!("direct I/O refused on the test directory ({reason}); the probe test skips");
            return;
        }
    }
    assert!(
        std::fs::read_dir(dir.path()).unwrap().next().is_none(),
        "the probe leaves no file"
    );
    let error = probe_direct_io(&dir.path().join("absent")).unwrap_err();
    assert!(error.contains("does not support direct I/O"), "{error}");
}

#[test]
fn a_cancel_survives_a_full_command_queue() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 2 << 30, &load("w")).unwrap();
    let spec = WriteSpec {
        tokens: tokens(2_049, 1),
        capture: Capture::Tip,
        object_bytes: vec![1 << 20, 1 << 20],
        object_roles: roles_of(2),
        reused_objects: Vec::new(),
    };
    let job = cache.begin_write(spec).unwrap();
    // The queue is not what carries the cancel: the shared state records it.
    cache.abort(&job);
    assert!(cache.wait_idle(Duration::from_secs(120)));
    assert!(cache.shared.lock().aborted.is_empty());
    assert_eq!(cache.entry_count(), 0);
}

/// The roles of `count` objects: a fixed state, then attention pages.
fn roles_of(count: usize) -> Vec<ObjectRole> {
    let mut roles = vec![ObjectRole::FixedState { kind: "deltanet" }];
    roles.resize(count, ObjectRole::Pages);
    roles
}

fn tokens(len: usize, seed: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| i.wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn objects(seed: u8) -> Vec<Vec<u8>> {
    [10_000usize, 20_000, 30_000]
        .iter()
        .enumerate()
        .map(|(index, &len)| {
            (0..len)
                .map(|at| (at as u8).wrapping_mul(7).wrapping_add(seed + index as u8))
                .collect()
        })
        .collect()
}

fn store(
    cache: &mut KvDisk,
    key: &[u32],
    capture: Capture,
    parts: &[Vec<u8>],
) -> Result<(), WriteSkip> {
    let spec = WriteSpec {
        tokens: key.to_vec(),
        capture,
        object_bytes: parts.iter().map(|part| part.len() as u64).collect(),
        object_roles: roles_of(parts.len()),
        reused_objects: Vec::new(),
    };
    let job = cache.begin_write(spec)?;
    let flat: Vec<u8> = parts.concat();
    for chunk in flat.chunks(7_001) {
        let mut chunk = chunk.to_vec();
        loop {
            match cache.push(&job, chunk) {
                Push::Sent => break,
                Push::Full(back) => {
                    chunk = back;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Push::Dead => panic!("the writer stopped"),
            }
        }
    }
    assert!(
        cache.wait_idle(Duration::from_secs(120)),
        "the writer finished"
    );
    Ok(())
}

fn fetch(
    cache: &mut KvDisk,
    prompt: &[u32],
    shape: &[u64],
) -> Option<Result<Vec<Vec<u8>>, DiskMiss>> {
    let candidate = cache.lookup(prompt)?;
    let mut got: Vec<Vec<u8>> = shape.iter().map(|&len| vec![0; len as usize]).collect();
    let read = cache.read(&candidate, prompt, shape, &mut |object, offset, bytes| {
        got[object][offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    });
    Some(read.map(|_| got))
}

fn shape(parts: &[Vec<u8>]) -> Vec<u64> {
    parts.iter().map(|part| part.len() as u64).collect()
}

fn extended(key: &[u32], extra: usize) -> Vec<u32> {
    let mut prompt = key.to_vec();
    prompt.extend((0..extra as u32).map(|i| 9_000_000 + i));
    prompt
}

#[test]
fn an_entry_written_behind_survives_a_reopen_and_reads_back_exact() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("cache");
    let key = tokens(1_500, 5);
    let parts = objects(3);
    {
        let (mut cache, report) = KvDisk::open(&root, 1 << 30, &load("w1")).unwrap();
        assert_eq!(report.entries, 0);
        store(&mut cache, &key, Capture::Tip, &parts).unwrap();
        assert!(matches!(
            cache.poll().as_slice(),
            [WriteEvent::Done {
                positions: 1_499,
                ..
            }]
        ));
    }
    let (mut cache, report) = KvDisk::open(&root, 1 << 30, &load("w1")).unwrap();
    assert_eq!(
        (
            report.entries,
            report.foreign,
            report.dropped,
            report.orphans
        ),
        (1, 0, 0, 0)
    );
    assert!(report.used_bytes > 60_000);
    let prompt = extended(&key, 40);
    let candidate = cache.lookup(&prompt).expect("the stored key is a prefix");
    assert_eq!(candidate.key_len, key.len());
    assert_eq!(candidate.capture, Capture::Tip);
    let got = fetch(&mut cache, &prompt, &shape(&parts)).unwrap().unwrap();
    assert_eq!(got, parts);
    // The key must be a strict prefix: the same tokens alone, or a different tail, never match.
    assert!(cache.lookup(&key).is_none());
    let mut diverged = prompt.clone();
    diverged[10] ^= 1;
    assert!(cache.lookup(&diverged).is_none());
}

#[test]
fn a_truncated_object_is_a_miss_that_removes_the_entry() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w1")).unwrap();
    let key = tokens(1_500, 7);
    let parts = objects(1);
    store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    let object = cache.shared.lock().records[0].objects[1].0;
    let path = cache.shared.root.object_path(&object);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(19_999)
        .unwrap();
    let prompt = extended(&key, 5);
    let miss = fetch(&mut cache, &prompt, &shape(&parts))
        .unwrap()
        .unwrap_err();
    assert!(matches!(miss, DiskMiss::Corrupt(_)), "{miss}");
    assert!(
        cache.lookup(&prompt).is_none(),
        "a corrupt entry is dropped"
    );
    assert_eq!(cache.entry_count(), 0);
}

#[test]
fn a_flipped_byte_is_a_miss_that_removes_the_entry() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w1")).unwrap();
    let key = tokens(1_500, 9);
    let parts = objects(2);
    store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    let object = cache.shared.lock().records[0].objects[2].0;
    let path = cache.shared.root.object_path(&object);
    let file = std::fs::OpenOptions::new()
        .write(true)
        .read(true)
        .open(&path)
        .unwrap();
    let mut byte = [0u8];
    file.read_exact_at(&mut byte, 12_345).unwrap();
    file.write_all_at(&[byte[0] ^ 0x40], 12_345).unwrap();
    drop(file);
    let prompt = extended(&key, 5);
    let miss = fetch(&mut cache, &prompt, &shape(&parts))
        .unwrap()
        .unwrap_err();
    assert!(matches!(miss, DiskMiss::Corrupt(_)), "{miss}");
    assert!(cache.lookup(&prompt).is_none());
}

#[test]
fn an_entry_of_another_load_is_never_offered_and_is_kept() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    let key = tokens(1_500, 11);
    let parts = objects(4);
    {
        let (mut cache, _) = KvDisk::open(&root, 1 << 30, &load("weights-a")).unwrap();
        store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    }
    let prompt = extended(&key, 5);
    let (cache, report) = KvDisk::open(&root, 1 << 30, &load("weights-b")).unwrap();
    assert_eq!((report.entries, report.foreign), (0, 1));
    assert!(
        cache.lookup(&prompt).is_none(),
        "another load's entry is a miss"
    );
    drop(cache);
    for changed in [
        LoadIdentity {
            tokenizer: "tok2".into(),
            ..load("weights-a")
        },
        LoadIdentity {
            template: "tpl2".into(),
            ..load("weights-a")
        },
        LoadIdentity {
            numeric_path: "steps-q8".into(),
            ..load("weights-a")
        },
        LoadIdentity {
            layout: "other-geometry".into(),
            ..load("weights-a")
        },
    ] {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &changed).unwrap();
        assert!(cache.lookup(&prompt).is_none(), "{changed:?}");
    }
    let (cache, report) = KvDisk::open(&root, 1 << 30, &load("weights-a")).unwrap();
    assert_eq!(report.entries, 1);
    assert!(cache.lookup(&prompt).is_some());
}

#[test]
fn an_incomplete_identity_cannot_open_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    for broken in [
        LoadIdentity {
            weights: String::new(),
            ..load("w")
        },
        LoadIdentity {
            tokenizer: String::new(),
            ..load("w")
        },
        LoadIdentity {
            template: String::new(),
            ..load("w")
        },
    ] {
        assert!(KvDisk::open(&dir.path().join("c"), 1 << 30, &broken).is_err());
    }
}

#[test]
fn the_oldest_entry_goes_first_when_the_quota_is_reached() {
    let dir = tempfile::tempdir().unwrap();
    // One entry takes about 72 KB: the quota holds two.
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 170_000, &load("w")).unwrap();
    let (a, b, c) = (tokens(1_500, 1), tokens(1_500, 2), tokens(1_500, 3));
    let (parts_a, parts_b, parts_c) = (objects(10), objects(20), objects(30));
    store(&mut cache, &a, Capture::Periodic, &parts_a).unwrap();
    store(&mut cache, &b, Capture::Periodic, &parts_b).unwrap();
    assert_eq!(cache.entry_count(), 2);
    // Reading `a` makes `b` the least recently used.
    let prompt_a = extended(&a, 3);
    fetch(&mut cache, &prompt_a, &shape(&parts_a))
        .unwrap()
        .unwrap();
    store(&mut cache, &c, Capture::Periodic, &parts_c).unwrap();
    assert_eq!(cache.entry_count(), 2);
    assert!(cache.lookup(&prompt_a).is_some());
    assert!(
        cache.lookup(&extended(&b, 3)).is_none(),
        "the least recently used entry went"
    );
    assert!(cache.lookup(&extended(&c, 3)).is_some());
    assert!(cache.used_bytes() <= 170_000);
    assert_eq!(cache.evicted(), 1);
    let (objects_on_disk, _) = cache.shared.root.list_objects().unwrap();
    assert_eq!(
        objects_on_disk.len(),
        6,
        "the evicted entry's objects were removed"
    );
}

#[test]
fn an_entry_larger_than_the_quota_is_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 10_000, &load("w")).unwrap();
    let skip = store(&mut cache, &tokens(1_500, 1), Capture::Tip, &objects(0)).unwrap_err();
    assert!(matches!(skip, WriteSkip::OverQuota { .. }), "{skip}");
    let short = store(&mut cache, &tokens(500, 1), Capture::Tip, &objects(0)).unwrap_err();
    assert_eq!(short, WriteSkip::Short);
}

#[test]
fn the_same_key_is_stored_once_and_a_longer_tip_replaces_its_older_tip() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w")).unwrap();
    let parts = objects(5);
    let short = tokens(1_500, 4);
    store(&mut cache, &short, Capture::Tip, &parts).unwrap();
    assert_eq!(
        store(&mut cache, &short, Capture::Tip, &parts),
        Err(WriteSkip::Present)
    );
    let mut longer = short.clone();
    longer.extend(tokens(300, 99));
    store(&mut cache, &longer, Capture::Tip, &parts).unwrap();
    assert_eq!(
        cache.entry_count(),
        1,
        "the older tip of the conversation was replaced"
    );
    assert_eq!(
        cache.lookup(&extended(&longer, 2)).unwrap().key_len,
        longer.len()
    );
    // A periodic entry is never replaced this way.
    let mut longest = longer.clone();
    longest.extend(tokens(300, 98));
    store(&mut cache, &longer, Capture::Periodic, &parts).unwrap_err();
    store(&mut cache, &longest, Capture::Periodic, &parts).unwrap();
    assert_eq!(cache.entry_count(), 2);
}

#[test]
fn the_longest_stored_prefix_is_chosen() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w")).unwrap();
    let parts = objects(6);
    let short = tokens(1_500, 4);
    let mut long = short.clone();
    long.extend(tokens(500, 7));
    store(&mut cache, &short, Capture::Periodic, &parts).unwrap();
    store(&mut cache, &long, Capture::Periodic, &parts).unwrap();
    assert_eq!(
        cache.lookup(&extended(&long, 9)).unwrap().key_len,
        long.len()
    );
    assert_eq!(
        cache.lookup(&extended(&short, 9)).unwrap().key_len,
        short.len()
    );
    // The long key equals the prompt's head but not a strict prefix of a prompt of its own length.
    assert_eq!(cache.lookup(&long).unwrap().key_len, short.len());
}

#[test]
fn a_second_process_cannot_take_an_open_directory() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
    let error = KvDisk::open(&root, 1 << 30, &load("w"))
        .err()
        .expect("locked");
    assert!(error.contains("another process"), "{error}");
    assert!(purge(&root).is_err(), "a purge refuses an open directory");
    drop(cache);
    assert!(KvDisk::open(&root, 1 << 30, &load("w")).is_ok());
}

#[test]
fn a_purge_empties_the_directory_and_refuses_a_directory_that_is_not_a_cache() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (mut cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        store(&mut cache, &tokens(1_500, 1), Capture::Tip, &objects(0)).unwrap();
    }
    let report = purge(&root).unwrap();
    assert_eq!(report.entries, 1);
    assert!(report.bytes > 60_000);
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
    assert!(purge(&root).unwrap().bytes == 0);
    let foreign = dir.path().join("documents");
    std::fs::create_dir(&foreign).unwrap();
    std::fs::write(foreign.join("thesis.txt"), b"keep").unwrap();
    assert!(purge(&foreign).is_err());
    assert!(foreign.join("thesis.txt").exists());
    assert_eq!(
        purge(&dir.path().join("absent")).unwrap(),
        PurgeReport::default()
    );
}

#[test]
fn a_purge_removes_the_derived_honeycomb_park_and_reports_its_slabs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        drop(cache);
    }
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).unwrap();
    std::fs::write(park.join("fifi-session-park-1-0.slab"), b"abc").unwrap();
    std::fs::write(park.join("fifi-session-park-1-1.slab"), b"de").unwrap();
    let report = purge(&root).unwrap();
    assert_eq!(report.honeycomb_slabs, 2);
    assert_eq!(report.honeycomb_bytes, 5);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert!(
        park.is_dir(),
        "the derived directory remains the synchronization point"
    );
    assert!(
        park.join(SLAB_SWEEP_LOCK_FILE).is_file(),
        "the sweep-lock inode remains the authoritative lock"
    );
    assert!(!park.join("fifi-session-park-1-0.slab").exists());
    assert!(!park.join("fifi-session-park-1-1.slab").exists());
}

#[test]
fn a_purge_leaves_a_foreign_honeycomb_park_and_the_kv_entries_intact() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (mut cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        store(&mut cache, &tokens(1_500, 1), Capture::Tip, &objects(0)).unwrap();
    }
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).unwrap();
    std::fs::write(park.join("notes.txt"), b"keep").unwrap();
    let error = purge(&root).expect_err("a foreign Honeycomb entry refuses the purge");
    assert!(error.contains("not a Honeycomb slab"), "{error}");
    assert!(park.join("notes.txt").exists());
    assert!(
        root.join("entries").is_dir(),
        "the KV entries are left intact"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn an_open_and_a_purge_refuse_a_network_backed_cache_directory() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        drop(cache);
    }
    let open_error = crate::storage_guard::seam::with_nfs_at(&root, || {
        KvDisk::open(&root, 1 << 30, &load("w")).err()
    })
    .expect("an open refuses a network-backed cache directory");
    assert!(open_error.contains("local storage"), "{open_error}");
    let purge_error = crate::storage_guard::seam::with_nfs_at(&root, || purge(&root).err())
        .expect("a purge refuses a network-backed cache directory");
    assert!(purge_error.contains("local storage"), "{purge_error}");
}

#[cfg(unix)]
#[test]
fn a_purge_refuses_a_honeycomb_park_symlink_and_leaves_the_target_alone() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        drop(cache);
    }
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    std::fs::write(elsewhere.join("keep.slab"), b"keep").unwrap();
    std::os::unix::fs::symlink(&elsewhere, root.join(HONEYCOMB_PARK_SUBDIR)).unwrap();
    let error = purge(&root).expect_err("a symlinked Honeycomb park refuses the purge");
    assert!(error.contains("symlink"), "{error}");
    assert!(elsewhere.join("keep.slab").exists());
    assert!(
        root.join("entries").is_dir(),
        "the KV entries are left intact"
    );
}

#[cfg(unix)]
#[test]
fn a_purge_refuses_a_slab_held_by_an_independent_process() {
    if std::process::Command::new("flock")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("flock is unavailable; the independent-process test is skipped");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        drop(cache);
    }
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).unwrap();
    let slab = park.join("fifi-session-park-1-0.slab");
    std::fs::write(&slab, b"abc").unwrap();
    let mut child = std::process::Command::new("flock")
        .arg(&slab)
        .arg("sleep")
        .arg("30")
        .spawn()
        .expect("flock starts");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&slab)
            .unwrap();
        match rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => {
                drop(file);
                assert!(
                    Instant::now() < deadline,
                    "the independent process did not take the slab lock"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => break,
        }
    }
    let error = purge(&root).expect_err("a live slab owner refuses the purge");
    assert!(error.contains("held by a live process"), "{error}");
    assert!(
        slab.exists(),
        "a refused purge leaves the live slab in place"
    );
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(unix)]
#[cfg(unix)]
#[test]
fn a_purge_reports_partial_slab_removal_failure_and_keeps_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w-partial")).unwrap();
        let park = root.join(HONEYCOMB_PARK_SUBDIR);
        std::fs::create_dir_all(&park).unwrap();
        std::fs::write(park.join("fifi-session-park-a.slab"), [1u8; 4]).unwrap();
        std::fs::write(park.join("fifi-session-park-b.slab"), [2u8; 4]).unwrap();
        drop(cache);
    }
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    {
        let _lock =
            crate::family::step::dormant_stage::acquire_dir_sweep_lock(&park, "test").unwrap();
    }
    use std::os::unix::fs::PermissionsExt;
    let original = std::fs::metadata(&park).unwrap().permissions();
    let mut restricted = original.clone();
    restricted.set_mode(0o500);
    std::fs::set_permissions(&park, restricted).unwrap();
    let report = purge(&root).unwrap();
    let mut restored = std::fs::metadata(&park).unwrap().permissions();
    restored.set_mode(0o700);
    std::fs::set_permissions(&park, restored).unwrap();
    assert!(!report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.honeycomb_slabs, 0);
    assert!(park.join("fifi-session-park-a.slab").exists());
    assert!(park.join("fifi-session-park-b.slab").exists());
}

#[test]
fn a_purge_waits_for_a_concurrent_slab_opener() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    {
        let (cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        drop(cache);
    }
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).unwrap();
    std::fs::write(park.join("fifi-session-park-1-0.slab"), b"abc").unwrap();
    let sweep = crate::family::step::dormant_stage::acquire_dir_sweep_lock(
        &park,
        "the test Honeycomb cache directory",
    )
    .unwrap();
    let root_clone = root.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(purge(&root_clone));
    });
    std::thread::sleep(Duration::from_millis(200));
    assert!(
        rx.try_recv().is_err(),
        "the purge must wait for the authoritative sweep lock"
    );
    drop(sweep);
    let report = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the purge completes after the lock is released")
        .expect("the purge succeeds");
    assert_eq!(report.honeycomb_slabs, 1);
    handle.join().unwrap();
}

#[test]
fn a_manifest_that_lost_an_object_is_dropped_and_stray_objects_are_removed_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    let parts = objects(8);
    let (gone, stray) = {
        let (mut cache, _) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        store(&mut cache, &tokens(1_500, 1), Capture::Tip, &parts).unwrap();
        store(
            &mut cache,
            &tokens(1_500, 2),
            Capture::Periodic,
            &objects(9),
        )
        .unwrap();
        let state = cache.shared.lock();
        (state.records[0].objects[0].0, state.records[1].sha)
    };
    let root_dir = std::fs::canonicalize(&root).unwrap();
    std::fs::remove_file(root_dir.join("objects").join(format!("{gone}.bin"))).unwrap();
    // An object nobody names.
    std::fs::write(
        root_dir
            .join("objects")
            .join(format!("{}.bin", "ab".repeat(32))),
        b"x",
    )
    .unwrap();
    let _ = stray;
    let (cache, report) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
    assert_eq!(report.dropped, 1);
    assert!(report.orphans >= 1);
    assert_eq!(cache.entry_count(), 1);
}

#[test]
fn the_default_directory_and_quota_follow_the_host() {
    assert_eq!(
        default_dir(Some("/x/cache"), Some("/home/u")),
        Some(PathBuf::from("/x/cache/fifi/kv"))
    );
    assert_eq!(
        default_dir(None, Some("/home/u")),
        Some(PathBuf::from("/home/u/.cache/fifi/kv"))
    );
    assert_eq!(default_dir(Some("relative"), Some("also/relative")), None);
    assert_eq!(default_dir(Some(""), None), None);
    let gib = 1u64 << 30;
    assert_eq!(default_quota(80 * gib), Some(20 * gib));
    assert_eq!(default_quota(16 * gib), Some(4 * gib));
    assert_eq!(default_quota(16 * gib - 4), None);
    assert_eq!(default_quota(10_000 * gib), Some(64 * gib));
    let wanted = Wanted::default();
    let resolved = resolve(&wanted, None, Some("/home/u"), |_| Some(40 * gib), |_| 0).unwrap();
    assert_eq!(resolved.dir, PathBuf::from("/home/u/.cache/fifi/kv"));
    assert_eq!(resolved.quota_bytes, 10 * gib);
    assert!(resolve(&wanted, None, Some("/home/u"), |_| Some(8 * gib), |_| 0).is_err());
    assert!(resolve(&wanted, None, None, |_| Some(40 * gib), |_| 0).is_err());
    let exact = Wanted {
        dir: Some("/d".into()),
        quota_bytes: Some(3 * gib),
    };
    assert_eq!(
        resolve(&exact, None, None, |_| None, |_| 0).unwrap(),
        Resolved {
            dir: "/d".into(),
            quota_bytes: 3 * gib,
            host_bytes: None
        }
    );
}

#[test]
fn a_disk_that_filled_up_does_not_strand_the_bytes_the_cache_holds() {
    let gib = 1u64 << 30;
    let wanted = Wanted::default();
    // A 20 GiB cache on a disk that now has 12 GiB free: a quarter of the free space alone is
    // 3 GiB, under the floor, and would leave the 20 GiB stranded. Counted with the held bytes
    // the quota is a quarter of 32 GiB.
    let resolved = resolve(
        &wanted,
        None,
        Some("/home/u"),
        |_| Some(12 * gib),
        |_| 20 * gib,
    )
    .unwrap();
    assert_eq!(resolved.quota_bytes, 8 * gib);
    // With nothing held the same disk keeps the tier off, and says so without a purge hint.
    let off = resolve(&wanted, None, Some("/home/u"), |_| Some(12 * gib), |_| 0).unwrap_err();
    assert!(!off.contains("--purge-kv-cache"), "{off}");
    // Held bytes that still do not make the floor name the bytes and the way to empty them.
    let off = resolve(&wanted, None, Some("/home/u"), |_| Some(gib), |_| 2 * gib).unwrap_err();
    assert!(
        off.contains(&(2 * gib).to_string()) && off.contains("--purge-kv-cache"),
        "{off}"
    );
}

#[test]
fn held_bytes_counts_a_cache_directory_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(held_bytes(dir.path()), 0);
    std::fs::create_dir_all(dir.path().join("objects")).unwrap();
    std::fs::write(dir.path().join("objects").join("a"), vec![0u8; 1000]).unwrap();
    assert_eq!(
        held_bytes(dir.path()),
        0,
        "no marker: not a cache directory"
    );
    std::fs::write(dir.path().join(MARKER_FILE), b"{}").unwrap();
    std::fs::create_dir_all(dir.path().join("entries")).unwrap();
    std::fs::write(dir.path().join("entries").join("b"), vec![0u8; 24]).unwrap();
    assert_eq!(held_bytes(dir.path()), 1024);
}

#[test]
fn opening_under_a_lower_quota_evicts_down_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("c");
    let load = load("w");
    {
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &load).unwrap();
        for seed in 0..3u32 {
            store(
                &mut cache,
                &tokens(1_500, seed),
                Capture::Tip,
                &[vec![1u8; 4096], vec![seed as u8; 3 << 20]],
            )
            .unwrap();
            cache.poll();
        }
        assert_eq!(cache.entry_count(), 3);
    }
    // Room for about one entry: the two least recently used go at open, not at the next write.
    let (cache, report) = KvDisk::open(&cache_dir, 4 << 20, &load).unwrap();
    assert_eq!(report.evicted, 2, "{report:?}");
    assert_eq!(cache.entry_count(), 1);
    assert!(report.used_bytes <= 4 << 20, "{report:?}");
    assert!(held_bytes(&cache_dir) <= 4 << 20);
}

fn env(dir: Option<&str>, quota: Option<&str>, switch: Option<&str>) -> KvEnv {
    KvEnv {
        dir: dir.map(str::to_owned),
        quota: quota.map(str::to_owned),
        host_bytes: None,
        switch: switch.map(str::to_owned),
        xdg_cache_home: None,
        home: Some("/home/u".to_owned()),
        family_dir: "",
    }
}

#[test]
fn each_family_keeps_its_default_cache_in_its_own_directory() {
    let gib = 1u64 << 30;
    let free = |_: &Path| Some(100 * gib);
    for (family, expected) in [
        ("", "/home/u/.cache/fifi/kv"),
        ("qwen36", "/home/u/.cache/fifi/kv/qwen36"),
        ("gemma4", "/home/u/.cache/fifi/kv/gemma4"),
    ] {
        let Plan::On { resolved, .. } =
            plan(None, &env(None, None, None).for_family(family), true, free).unwrap()
        else {
            panic!("on")
        };
        assert_eq!(resolved.dir, PathBuf::from(expected), "{family}");
        assert_eq!(
            purge_dir(None, &env(None, None, None).for_family(family)).unwrap(),
            Some(PathBuf::from(expected))
        );
    }
    // A named directory is taken as given, whatever the family.
    let named = KvCacheSettings {
        dir: Some("/c".into()),
        ..KvCacheSettings::default()
    };
    let Plan::On { resolved, .. } = plan(
        Some(&named),
        &env(None, None, None).for_family("gemma4"),
        true,
        free,
    )
    .unwrap() else {
        panic!("on")
    };
    assert_eq!(resolved.dir, PathBuf::from("/c"));
}

#[test]
fn the_plan_follows_the_environment_then_the_config_then_the_build_default() {
    use crate::family::kv_disk::KvCacheSettings;
    let gib = 1u64 << 30;
    let free = |_: &Path| Some(100 * gib);
    let off = |plan: Result<Plan, String>| matches!(plan, Ok(Plan::Off(_)));
    // Nothing set: the build default decides.
    assert!(off(plan(None, &env(None, None, None), false, free)));
    let on = plan(None, &env(None, None, None), true, free).unwrap();
    assert!(matches!(
        on,
        Plan::On {
            origin: "default",
            ..
        }
    ));
    // A directory in the config or the environment turns it on.
    let named = KvCacheSettings {
        dir: Some("/c".into()),
        ..KvCacheSettings::default()
    };
    let Plan::On { resolved, origin } =
        plan(Some(&named), &env(None, None, None), false, free).unwrap()
    else {
        panic!("on")
    };
    assert_eq!(
        (resolved.dir, resolved.quota_bytes, origin),
        ("/c".into(), 25 * gib, "config")
    );
    let Plan::On { resolved, origin } = plan(
        Some(&named),
        &env(Some("/e"), Some("2147483648"), None),
        false,
        free,
    )
    .unwrap() else {
        panic!("on")
    };
    assert_eq!(
        (resolved.dir, resolved.quota_bytes, origin),
        ("/e".into(), 2 * gib, "environment")
    );
    // Off wins: the switch over everything, enabled=false over a config directory.
    assert!(off(plan(
        Some(&named),
        &env(Some("/e"), None, Some("off")),
        true,
        free
    )));
    let disabled = KvCacheSettings {
        enabled: Some(false),
        dir: Some("/c".into()),
        quota_bytes: None,
    };
    assert!(off(plan(
        Some(&disabled),
        &env(None, None, None),
        true,
        free
    )));
    // enabled=false is not undone by a directory in the environment; only the switch undoes it.
    assert!(off(plan(
        Some(&disabled),
        &env(Some("/e"), None, None),
        true,
        free
    )));
    let Plan::On { origin, .. } = plan(
        Some(&disabled),
        &env(Some("/e"), None, Some("1")),
        true,
        free,
    )
    .unwrap() else {
        panic!("on")
    };
    assert_eq!(origin, "environment");
    // enabled=true with no directory takes the default location.
    let enabled = KvCacheSettings {
        enabled: Some(true),
        ..KvCacheSettings::default()
    };
    let Plan::On { resolved, .. } =
        plan(Some(&enabled), &env(None, None, None), false, free).unwrap()
    else {
        panic!("on")
    };
    assert_eq!(resolved.dir, PathBuf::from("/home/u/.cache/fifi/kv"));
    // Too little free space keeps it off with the reason; a typo is an error.
    let tight = |_: &Path| Some(8 * gib);
    assert!(off(plan(
        Some(&enabled),
        &env(None, None, None),
        false,
        tight
    )));
    for bad in [
        env(Some("relative"), None, None),
        env(Some("/e"), Some("12"), None),
        env(Some("/e"), Some("lots"), None),
        env(None, None, Some("maybe")),
    ] {
        assert!(plan(None, &bad, false, free).is_err(), "{bad:?}");
    }
}

#[test]
fn a_blocked_start_plans_no_tier_before_it_reads_the_environment() {
    let free = |_: &Path| Some(100u64 << 30);
    let malformed = env(None, None, Some("yes"));
    // The family's blocker turns the tier off with its own reason, and the switch it never reads
    // stops nothing.
    let blocker = "a multi-GPU start opens no disk tier";
    assert_eq!(
        start_plan_with(None, Some(blocker), &malformed, true, free),
        Ok(Plan::Off(blocker.into()))
    );
    // Unblocked, the same switch stops the start as a bad request.
    assert_eq!(
        start_plan_with(None, None, &malformed, true, free),
        Err(crate::EngError::BadRequest(
            "engine config: FIFI_KV_CACHE must be 0, off, 1 or on, got \"yes\"".into()
        ))
    );
    let planned = start_plan_with(None, None, &env(None, None, None), true, free);
    assert!(
        matches!(
            planned,
            Ok(Plan::On {
                origin: "default",
                ..
            })
        ),
        "{planned:?}"
    );
}

/// Prints the cost of each stage of a verified read of a 256 MiB object. These stages are the
/// bare read, the checksum, the digest, and the whole read through the cache. Run on purpose
/// with --ignored.
#[test]
#[ignore = "a measurement, not a check"]
fn read_stage_costs_probe() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 8 << 30, &load("w")).unwrap();
    let size = 256usize << 20;
    let part: Vec<u8> = (0..size)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761) as u8)
        .collect();
    let parts = vec![vec![1u8; 4096], part];
    let key = tokens(1_500, 1);
    store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    let t = Instant::now();
    let crc = disk_store::crc32c(&parts[1]);
    eprintln!(
        "crc32c   {:.0} MB/s ({crc:08x})",
        size as f64 / 1e6 / t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let digest = crate::digest::sha256_bytes(&parts[1]);
    eprintln!(
        "sha256   {:.0} MB/s ({:02x})",
        size as f64 / 1e6 / t.elapsed().as_secs_f64(),
        digest[0]
    );
    // The bare O_DIRECT loop, then the verified read with a sink that drops the bytes.
    let (dep, big) = {
        let state = cache.shared.lock();
        let id = state.records[0].objects[1].0;
        (id, state.records[0].objects[1].1)
    };
    let manifest = {
        let sha = cache.shared.lock().records[0].sha;
        cache.shared.root.read_entry(&sha).unwrap()
    };
    let dependency = manifest
        .dependencies
        .iter()
        .find(|d| d.id == dep)
        .unwrap()
        .clone();
    let path = cache.shared.root.object_path(&dep);
    for round in 0..3 {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(direct_flag())
            .open(&path)
            .unwrap();
        #[cfg(target_vendor = "apple")]
        rustix::fs::fcntl_nocache(&file, true).unwrap();
        let slot = cache.rings[0].acquire().unwrap();
        let t = Instant::now();
        let mut at = 0u64;
        while at < big {
            let want = (big - at).min(CHUNK_BYTES as u64);
            cache.rings[0].stage_span(&file, at, want, slot, 0).unwrap();
            at += want;
        }
        eprintln!(
            "bare O_DIRECT {round}: {:.0} MB/s",
            big as f64 / 1e6 / t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        disk_store::read_object_verified(
            &cache.shared.root,
            &dependency,
            &mut cache.rings[0],
            slot,
            &mut |_, _| Ok(()),
        )
        .unwrap();
        eprintln!(
            "verified, no sink {round}: {:.0} MB/s",
            big as f64 / 1e6 / t.elapsed().as_secs_f64()
        );
        let _ = cache.rings[0].abandon(slot);
    }
    let prompt = extended(&key, 3);
    for round in 0..3 {
        let t = Instant::now();
        let stats = fetch(&mut cache, &prompt, &shape(&parts)).unwrap().unwrap();
        let _ = stats;
        eprintln!(
            "verified read {round}: {:.0} MB/s",
            (size + 4096) as f64 / 1e6 / t.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn the_drain_bound_follows_the_remaining_bytes_and_the_write_rate() {
    let secs = |bytes: u64, rate: Option<f64>| drain_bound(bytes, rate).as_secs_f64();
    // 1.46 GB at the assumed 20 MB/s: 73 s, three times over, and 10 s.
    assert!((secs(1_460_000_000, None) - 229.0).abs() < 0.1);
    // At a measured 400 MB/s the same bytes need 3.65 s: 20.95 s.
    assert!((secs(1_460_000_000, Some(400e6)) - 20.95).abs() < 0.01);
    // A small save still waits the 15 s floor.
    assert_eq!(secs(1_000_000, Some(400e6)), 15.0);
    // A slow disk is capped.
    assert_eq!(secs(10_000_000_000, Some(10e6)), 300.0);
    // An unusable rate falls back to the assumed one.
    assert_eq!(secs(1_460_000_000, Some(0.0)), secs(1_460_000_000, None));
    assert_eq!(
        secs(1_460_000_000, Some(f64::NAN)),
        secs(1_460_000_000, None)
    );
}

#[test]
fn the_write_rate_follows_the_recent_saves_and_the_slower_of_two_readings() {
    const MIB: u64 = 1 << 20;
    // Nothing to read without a timed save.
    assert_eq!(rate_of_recent_saves(&[]), None);
    assert_eq!(rate_of_recent_saves(&[(0, 100)]), None);
    // 100 MiB in one second.
    let fast = (100 * MIB, 1_000);
    let rate = rate_of_recent_saves(&[fast]).unwrap();
    assert!((rate - 104_857_600.0).abs() < 1.0, "{rate}");
    // A disk that slowed after fast saves: the newest save's rate rules, not the average.
    let slow = (10 * MIB, 10_000);
    let rate = rate_of_recent_saves(&[fast, fast, slow]).unwrap();
    assert!((rate - 1_048_576.0).abs() < 1.0, "{rate}");
    // A disk that sped up after slow saves: the average of the recent saves rules.
    let rate = rate_of_recent_saves(&[slow, slow, fast]).unwrap();
    let average = (120 * MIB) as f64 / 21.0;
    assert!((rate - average).abs() < 1.0, "{rate} {average}");
    // Never below the floor.
    let crawl = (20 * MIB, 100_000_000);
    assert_eq!(rate_of_recent_saves(&[crawl]), Some(WRITE_RATE_FLOOR));
    // The bound planned from a slow measured rate is the capped wait.
    assert_eq!(drain_bound(900_000_000, Some(1.1e6)).as_secs(), 300);
}

#[test]
fn the_rate_is_the_probes_until_16_mib_were_written_in_total_and_the_saves_after() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w")).unwrap();
    let (probe, source) = cache.write_rate();
    assert_eq!(source, RateSource::Probe);
    assert!(probe >= WRITE_RATE_FLOOR && probe.is_finite(), "{probe}");
    // Three saves of 5 MiB: 15 MiB in total, one short of the 16 MiB the saves need.
    for seed in 0..3u32 {
        store(
            &mut cache,
            &tokens(1_500, seed),
            Capture::Tip,
            &[vec![1u8; 4096], vec![seed as u8; 5 << 20]],
        )
        .unwrap();
        assert!(cache.wait_idle(Duration::from_secs(60)));
        cache.poll();
    }
    assert_eq!(cache.write_rate(), (probe, RateSource::Probe));
    // A fourth save passes 16 MiB in total: the rate now comes from the saves, though the last
    // four saves together are not the first to reach 16 MiB.
    store(
        &mut cache,
        &tokens(1_500, 9),
        Capture::Tip,
        &[vec![1u8; 4096], vec![9u8; 5 << 20]],
    )
    .unwrap();
    assert!(cache.wait_idle(Duration::from_secs(60)));
    cache.poll();
    let (rate, source) = cache.write_rate();
    assert_eq!(source, RateSource::Saves);
    assert!(rate >= WRITE_RATE_FLOOR && rate.is_finite(), "{rate}");
}

#[test]
fn a_write_leaves_the_filesystem_its_reserve() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w")).unwrap();
    cache.set_min_free(u64::MAX / 2);
    let error = store(
        &mut cache,
        &tokens(1_500, 1),
        Capture::Tip,
        &[vec![1u8; 4096], vec![2u8; 1 << 20]],
    )
    .unwrap_err();
    assert!(matches!(error, WriteSkip::DiskLow { .. }), "{error:?}");
    assert!(error.to_string().contains("reserve"), "{error}");
    assert_eq!(cache.entry_count(), 0);
    // With the reserve back at its default a small entry is written.
    cache.set_min_free(MIN_FREE_RESERVE);
    store(
        &mut cache,
        &tokens(1_500, 1),
        Capture::Tip,
        &[vec![1u8; 4096], vec![2u8; 1 << 20]],
    )
    .unwrap();
}

#[test]
fn the_disk_is_used_only_from_the_watermark_up() {
    // Eight retained entries: nothing below seven stored, then the oldest, then two.
    assert_eq!(watermark(8), 7);
    let spills: Vec<usize> = (0..=8).map(|n| spill_candidates(n, 8)).collect();
    assert_eq!(spills, [0, 0, 0, 0, 0, 0, 0, 1, 2]);
    // A pool of one spills its only entry; a pool of two waits until both slots are used.
    assert_eq!(watermark(1), 1);
    assert_eq!((spill_candidates(0, 1), spill_candidates(1, 1)), (0, 1));
    assert_eq!(watermark(2), 2);
    assert_eq!((spill_candidates(1, 2), spill_candidates(2, 2)), (0, 1));
    // Three retained: the watermark is two entries.
    assert_eq!((spill_candidates(1, 3), spill_candidates(2, 3)), (0, 1));
    assert_eq!(spill_candidates(3, 3), 2);
}

#[test]
fn an_exact_key_is_found_in_the_index_only_for_this_load() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w")).unwrap();
    let key = tokens(1_500, 3);
    assert!(!cache.has_exact(&key));
    store(&mut cache, &key, Capture::Tip, &objects(2)).unwrap();
    assert!(cache.has_exact(&key));
    assert!(!cache.has_exact(&key[..1_499]));
}

#[test]
fn an_object_a_save_in_flight_installed_survives_the_eviction_of_the_entry_that_shared_it() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &load("w")).unwrap();
    store(
        &mut cache,
        &tokens(1_500, 1),
        Capture::Tip,
        &[vec![1u8; 4096], vec![2u8; 1 << 20]],
    )
    .unwrap();
    assert!(cache.wait_idle(Duration::from_secs(60)));
    let (first, second) = {
        let state = cache.shared.lock();
        let objects = &state.records[0].objects;
        (objects[0].0, objects[1].0)
    };
    // A save in flight has installed the first object too (identical bytes are stored once).
    cache.shared.lock().pinned.insert(first.0, 1);
    {
        let mut state = cache.shared.lock();
        let quota = state.quota;
        // Leave room for the 4096-byte pinned object whose retained size remains accounted in
        // `state.used()` while still forcing eviction of the entry and its 1 MiB unpinned object.
        assert!(cache.shared.evict_for(&mut state, quota - 4096));
        assert_eq!(state.used(), 4096);
    }
    assert_eq!(cache.entry_count(), 0, "the entry is evicted");
    let (objects, _) = cache.shared.root.list_objects().unwrap();
    let held: Vec<[u8; 32]> = objects.iter().map(|(id, _, _)| id.0).collect();
    assert!(held.contains(&first.0), "the pinned object stays");
    assert!(!held.contains(&second.0), "an unpinned object goes");
}

#[test]
fn a_process_that_dies_midway_through_a_save_leaves_nothing_a_start_can_read() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("c");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "family::kv_disk::tests::die_midway_child",
            "--ignored",
            "--test-threads=1",
        ])
        .env("KV_DIE_DIR", &cache_dir)
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "the child aborts mid-save (stdout: {}; stderr: {})",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(cache_dir.join("staging").exists(), "the child began a save");
    let (cache, report) = KvDisk::open(&cache_dir, 1 << 30, &load("w")).unwrap();
    assert_eq!(cache.entry_count(), 0);
    assert_eq!((report.entries, report.foreign), (0, 0));
    let count = |sub: &str| std::fs::read_dir(cache_dir.join(sub)).unwrap().count();
    assert_eq!(count("staging"), 0, "the torn staging file is swept");
    assert_eq!(count("entries"), 0);
    // And the directory takes a save again.
    let mut cache = cache;
    store(
        &mut cache,
        &tokens(1_500, 1),
        Capture::Tip,
        &[vec![1u8; 4096], vec![2u8; 1 << 20]],
    )
    .unwrap();
    assert!(cache.wait_idle(Duration::from_secs(60)));
    assert_eq!(cache.entry_count(), 1);
}

/// The child of the test above begins a save of 8 MiB and feeds half of it. It waits until the
/// writer holds staged bytes, then aborts the process.
#[test]
#[ignore = "run by the test that kills it"]
fn die_midway_child() {
    let Some(dir) = std::env::var_os("KV_DIE_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let (mut cache, _) = KvDisk::open(&dir, 1 << 30, &load("w")).unwrap();
    let spec = WriteSpec {
        tokens: tokens(1_500, 1),
        capture: Capture::Tip,
        object_bytes: vec![4096, 8 << 20],
        object_roles: roles_of(2),
        reused_objects: Vec::new(),
    };
    let job = cache.begin_write(spec).unwrap();
    let mut first = vec![1u8; 4096];
    first.extend(vec![2u8; 4 << 20]);
    let mut chunk = first;
    loop {
        match cache.push(&job, chunk) {
            Push::Sent => break,
            Push::Full(back) => {
                chunk = back;
                std::thread::sleep(Duration::from_millis(1));
            }
            Push::Dead => panic!("the writer is down"),
        }
    }
    let began = Instant::now();
    while std::fs::read_dir(dir.join("staging")).unwrap().count() == 0 {
        assert!(began.elapsed() < Duration::from_secs(60), "nothing staged");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(300));
    std::process::abort();
}

#[test]
fn a_write_that_fails_midway_is_a_failed_save_that_leaves_no_entry_and_no_object() {
    // The file-size limit stands in for a full disk: the write fails partway through an object,
    // as ENOSPC does, and the cache must report the failure and keep nothing of the save. (A
    // real ENOSPC needs a small filesystem, which an unprivileged test cannot mount.)
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("c");
    let me = std::env::current_exe().unwrap();
    let output = std::process::Command::new("bash")
        .arg("-c")
        .arg(r#"trap '' XFSZ; ulimit -f 12288; exec "$0" --exact family::kv_disk::tests::limited_write_child --ignored --test-threads=1"#)
        .arg(&me)
        .env("KV_LIMIT_DIR", &cache_dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the child's own assertions held (stdout: {}; stderr: {})",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let (cache, report) = KvDisk::open(&cache_dir, 1 << 30, &load("w")).unwrap();
    assert_eq!(cache.entry_count(), 0);
    assert_eq!(report.orphans, 0, "no object was left behind");
}

/// The child of the test above, under a 12 MiB file-size limit (the startup probe writes 8).
#[test]
#[ignore = "run by the test that limits it"]
fn limited_write_child() {
    let Some(dir) = std::env::var_os("KV_LIMIT_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let (mut cache, _) = KvDisk::open(&dir, 1 << 30, &load("w")).unwrap();
    let outcome = store(
        &mut cache,
        &tokens(1_500, 1),
        Capture::Tip,
        &[vec![1u8; 4096], vec![2u8; 16 << 20]],
    );
    assert!(outcome.is_ok(), "the save starts: {outcome:?}");
    let began = Instant::now();
    let mut failed = false;
    while !failed {
        for event in cache.poll() {
            match event {
                WriteEvent::Failed { reason, .. } => {
                    eprintln!("failed as expected: {reason}");
                    failed = true;
                }
                WriteEvent::Done { .. } => panic!("a 16 MiB object cannot be written under 12 MiB"),
            }
        }
        assert!(began.elapsed() < Duration::from_secs(60), "no failure came");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(cache.wait_idle(Duration::from_secs(60)));
    assert_eq!(cache.entry_count(), 0);
    let staged = std::fs::read_dir(dir.join("staging")).unwrap().count();
    assert_eq!(staged, 0, "the failed save left a staged file");
}

/// The open flag for uncached reads where the platform has one. Apple platforms turn caching off on
/// the descriptor instead.
fn direct_flag() -> i32 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        rustix::fs::OFlags::DIRECT.bits() as i32
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        0
    }
}

#[test]
fn the_host_byte_bound_is_a_byte_count_or_the_start_is_refused() {
    let free = |_: &Path| Some(100 * (1u64 << 30));
    let with = |host: &str| {
        let mut env = env(Some("/c"), None, Some("1"));
        env.host_bytes = Some(host.to_owned());
        plan(None, &env, true, free)
    };
    match with(" 50000000 ").unwrap() {
        Plan::On { resolved, .. } => assert_eq!(resolved.host_bytes, Some(50_000_000)),
        other => panic!("{other:?}"),
    }
    let error = with("lots").unwrap_err();
    assert!(error.contains("FIFI_KV_CACHE_HOST_BYTES"), "{error}");
    match plan(None, &env(Some("/c"), None, Some("1")), true, free).unwrap() {
        Plan::On { resolved, .. } => assert_eq!(resolved.host_bytes, None),
        other => panic!("{other:?}"),
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[test]
fn direct_io_probe_cache_reuses_rate_and_invalidates_on_expiry_or_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("kv");
    std::fs::create_dir_all(&root).unwrap();

    fn fake_sector(_: &std::path::Path) -> Result<f64, String> {
        Ok(1.2)
    }
    fn fake_probe(_: &std::path::Path) -> Result<f64, String> {
        Ok(HEALTHY_TEST_PROBE_RATE_BPS)
    }

    with_test_probe_funcs(fake_sector, fake_probe, || {
        // Cold probe writes the cache file and reports a fresh measurement.
        // Disable latency thresholds so timing variations don't confound TTL/mismatch checks.
        let no_latency_warn = SectorContentionConfig {
            warn_ms: 0.0,
            rel_mult: 0.0,
            rel_floor_ms: 0.0,
        };
        let first = probe_direct_io_with(&root, 1_000, 900, 60, no_latency_warn).unwrap();
        assert!(!first.from_cache, "first probe must measure fresh");
        assert!(first.rate_bps >= WRITE_RATE_FLOOR);
        assert!(root.join(PROBE_CACHE_FILE).is_file());

        // Within TTL (and degraded cooldown): reuses cached rate.
        let second = probe_direct_io_with(&root, 1_030, 900, 60, no_latency_warn).unwrap();
        assert!(
            second.from_cache,
            "second probe inside window must hit cache"
        );
        assert_eq!(second.rate_bps, first.rate_bps);

        // TTL=0 disables cache reuse and forces a fresh probe.
        let zero_ttl = probe_direct_io_with(&root, 1_030, 0, 60, no_latency_warn).unwrap();
        assert!(!zero_ttl.from_cache, "ttl=0 must bypass probe cache");

        // Expired TTL re-probes and refreshes the cache timestamp.
        let expired = probe_direct_io_with(&root, 2_000, 900, 60, no_latency_warn).unwrap();
        assert!(!expired.from_cache, "expired cache entry must re-probe");

        // Backward clock jump (now < ts) invalidates the cache entry.
        let backwards = probe_direct_io_with(&root, 1_999, 900, 60, no_latency_warn).unwrap();
        assert!(
            !backwards.from_cache,
            "future cache timestamp must re-probe"
        );

        // Mismatched dev/ino invalidates the cache entry.
        let (dev, ino) = dir_dev_ino(&root).unwrap();
        let stale_ino = serde_json::to_vec(&DirectProbeCache {
            v: PROBE_CACHE_VERSION,
            dev,
            ino: ino.wrapping_add(1),
            rate_bps: 300.0 * 1024.0 * 1024.0,
            healthy: true,
            ts: 2_500,
            read_bps: None,
            read_dev_bps: None,
            read_p95_bps: None,
            read_samples: 0,
            read_ts: 0,
            read_max_bytes: 0,
            write_bps: None,
            write_dev_bps: None,
            write_samples: 0,
            write_ts: 0,
            degraded_streak: 0,
            degraded_ts: 0,
            sector_baseline_ms: None,
            sector_samples: 0,
        })
        .unwrap();
        std::fs::write(root.join(PROBE_CACHE_FILE), &stale_ino).unwrap();
        let wrong_ino = probe_direct_io_with(&root, 2_501, 900, 60, no_latency_warn).unwrap();
        assert!(
            !wrong_ino.from_cache,
            "mismatched inode must invalidate cache"
        );

        // Corrupt JSON or below-floor rate falls back cleanly to a fresh probe.
        std::fs::write(root.join(PROBE_CACHE_FILE), b"{corrupt").unwrap();
        let corrupt = probe_direct_io_with(&root, 2_600, 900, 60, no_latency_warn).unwrap();
        assert!(!corrupt.from_cache, "corrupt probe cache must re-probe");

        let low_rate = serde_json::to_vec(&DirectProbeCache {
            v: PROBE_CACHE_VERSION,
            dev,
            ino,
            rate_bps: WRITE_RATE_FLOOR * 0.5,
            healthy: true,
            ts: 2_700,
            read_bps: None,
            read_dev_bps: None,
            read_p95_bps: None,
            read_samples: 0,
            read_ts: 0,
            read_max_bytes: 0,
            write_bps: None,
            write_dev_bps: None,
            write_samples: 0,
            write_ts: 0,
            degraded_streak: 0,
            degraded_ts: 0,
            sector_baseline_ms: None,
            sector_samples: 0,
        })
        .unwrap();
        std::fs::write(root.join(PROBE_CACHE_FILE), &low_rate).unwrap();
        let low = probe_direct_io_with(&root, 2_701, 900, 60, no_latency_warn).unwrap();
        assert!(!low.from_cache, "below-floor cached rate must re-probe");

        // `KvDisk::open` + `purge` cleans up the probe cache file along with the rest of the dir.
        let cache_dir = dir.path().join("kv_open");
        let (cache, _) = KvDisk::open(&cache_dir, 1 << 30, &load("w")).unwrap();
        drop(cache);
        assert!(cache_dir.join(PROBE_CACHE_FILE).is_file());
        assert_eq!(
            held_bytes(&cache_dir),
            0,
            "probe cache must not count as held KV bytes"
        );
        purge(&cache_dir).unwrap();
        assert!(
            !cache_dir.join(PROBE_CACHE_FILE).exists(),
            "purge must remove the probe cache file"
        );
        assert_eq!(
            std::fs::read_dir(&cache_dir).unwrap().count(),
            0,
            "purge must leave the cache directory empty"
        );
    });
}

#[test]
fn test_probe_funcs_guard_resets_after_panic_and_shared_budget_sums_slabs() {
    fn fake_sector(_: &std::path::Path) -> Result<f64, String> {
        Ok(0.5)
    }
    fn fake_probe(_: &std::path::Path) -> Result<f64, String> {
        Ok(HEALTHY_TEST_PROBE_RATE_BPS)
    }
    assert!(TEST_PROBE_FUNCS.with(|cell| cell.get()).is_none());
    let res = std::panic::catch_unwind(|| {
        with_test_probe_funcs(fake_sector, fake_probe, || {
            assert!(TEST_PROBE_FUNCS.with(|cell| cell.get()).is_some());
            panic!("intentional unwind check");
        });
    });
    assert!(res.is_err());
    assert!(TEST_PROBE_FUNCS.with(|cell| cell.get()).is_none());

    let budget = SharedDiskBudget::shared_for_test(64 << 20);
    assert_eq!(budget.aggregated_honeycomb_slab_accounting(), None);
    let s1 = SharedDiskBudget::next_honeycomb_slab_source_id();
    let s2 = SharedDiskBudget::next_honeycomb_slab_source_id();
    assert_ne!(s1, s2);
    budget.set_honeycomb_slab_accounting(
        s1,
        crate::family::expert_bank::host_tier::SlabPhysicalAccounting {
            logical_payload_bytes: 1000,
            aligned_extent_bytes: 4096,
            padding_overhead_bytes: 3096,
            apparent_file_bytes: 8192,
            physical_allocated_bytes: 8192,
            in_flight_reservation_bytes: 4096,
            reclaimable_bytes: 4096,
        },
    );
    budget.set_honeycomb_slab_accounting(
        s2,
        crate::family::expert_bank::host_tier::SlabPhysicalAccounting {
            logical_payload_bytes: 2000,
            aligned_extent_bytes: 4096,
            padding_overhead_bytes: 2096,
            apparent_file_bytes: 4096,
            physical_allocated_bytes: 4096,
            in_flight_reservation_bytes: 0,
            reclaimable_bytes: 0,
        },
    );
    let sum = budget
        .aggregated_honeycomb_slab_accounting()
        .expect("aggregated slab accounting");
    assert_eq!(sum.logical_payload_bytes, 3000);
    assert_eq!(sum.aligned_extent_bytes, 8192);
    assert_eq!(sum.padding_overhead_bytes, 5192);
    assert_eq!(sum.apparent_file_bytes, 12288);
    assert_eq!(sum.physical_allocated_bytes, 12288);
    assert_eq!(sum.in_flight_reservation_bytes, 4096);
    assert_eq!(sum.reclaimable_bytes, 4096);
    budget.remove_honeycomb_slab_accounting(s1);
    budget.remove_honeycomb_slab_accounting(s2);
    assert_eq!(budget.aggregated_honeycomb_slab_accounting(), None);
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[test]
fn probe_cache_adaptive_invalidation_cooldown_and_recovery_policy() {
    use std::cell::Cell;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("kv_policy");
    std::fs::create_dir_all(&root).unwrap();

    let mib = 1024.0 * 1024.0;
    let probes = Cell::new(0usize);
    let current_rate = Cell::new(400.0 * mib);
    let sector_ms = Cell::new(1.5f64);
    let sector_fail = Cell::new(false);

    let run = |now: u64, cooldown: u64| {
        probe_direct_io_core(
            &root,
            now,
            900,
            cooldown,
            SectorContentionConfig {
                warn_ms: 50.0,
                rel_mult: 10.0,
                rel_floor_ms: 5.0,
            },
            |_| {
                if sector_fail.get() {
                    Err("simulated EIO".into())
                } else {
                    Ok(sector_ms.get())
                }
            },
            |_| {
                probes.set(probes.get() + 1);
                Ok(current_rate.get())
            },
        )
    };

    // 1. Fresh healthy probe caches a healthy startup seed.
    let o1 = run(1_000, 60).unwrap();
    assert!(!o1.from_cache && o1.healthy && !o1.slow_reprobe);
    assert_eq!(probes.get(), 1);
    let o2 = run(1_300, 60).unwrap();
    assert!(o2.from_cache && o2.healthy);
    assert_eq!(probes.get(), 1);

    // 2. Slow sector verification (>= 50 ms) on a healthy seed invalidates and re-probes live
    //    storage; when live storage is degraded (< 100 MiB/s), it is NOT persisted as healthy.
    sector_ms.set(75.0);
    current_rate.set(40.0 * mib);
    let o3 = run(1_310, 60).unwrap();
    assert!(!o3.from_cache && !o3.healthy && o3.slow_reprobe);
    assert_eq!(o3.rate_bps, 40.0 * mib);
    assert_eq!(probes.get(), 2);

    // 3. Rapid switches during sustained contention inside the 60s degraded cooldown do NOT
    //    trigger probe storms, even when sector latency stays high.
    for dt in [1_315, 1_325, 1_350] {
        let o = run(dt, 60).unwrap();
        assert!(o.from_cache && !o.healthy && !o.slow_reprobe);
        assert_eq!(o.rate_bps, 40.0 * mib);
    }
    assert_eq!(
        probes.get(),
        2,
        "must not probe-storm within degraded cooldown"
    );

    // 4. Once cooldown expires (age > 60s), the next open re-probes and observes storage recovery!
    sector_ms.set(1.2);
    current_rate.set(450.0 * mib);
    let o4 = run(1_371, 60).unwrap();
    assert!(!o4.from_cache && o4.healthy);
    assert_eq!(o4.rate_bps, 450.0 * mib);
    assert_eq!(probes.get(), 3);

    // 5. Failed sector verification unlinks the stale probe cache and returns an error.
    assert!(root.join(PROBE_CACHE_FILE).is_file());
    sector_fail.set(true);
    assert!(run(1_380, 60).is_err());
    assert!(
        !root.join(PROBE_CACHE_FILE).exists(),
        "failed sector verification must unlink stale cache"
    );

    // 6. With degraded_cooldown=0, a degraded fresh probe leaves no persisted cache file.
    sector_fail.set(false);
    current_rate.set(35.0 * mib);
    let o5 = run(1_400, 0).unwrap();
    assert!(!o5.from_cache && !o5.healthy);
    assert!(
        !root.join(PROBE_CACHE_FILE).exists(),
        "degraded probe with cooldown=0 must not persist a cache file"
    );
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[test]
fn runtime_degradation_updates_running_estimator_and_invalidates_probe_cache() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("kv_runtime");
    let resolved = Resolved {
        dir: cache_dir.clone(),
        quota_bytes: 1 << 30,
        host_bytes: None,
    };
    let mut disk = HostStoreDisk::open("f3", &resolved, "test", &load("w"), 4).unwrap();
    // Seed a healthy cache file on disk to verify runtime invalidation regardless of scratch load.
    let (dev, ino) = dir_dev_ino(&cache_dir).unwrap();
    let healthy_seed = serde_json::to_vec(&DirectProbeCache {
        v: PROBE_CACHE_VERSION,
        dev,
        ino,
        rate_bps: 400.0 * 1024.0 * 1024.0,
        healthy: true,
        ts: now_unix_secs(),
        read_bps: None,
        read_dev_bps: None,
        read_p95_bps: None,
        read_samples: 0,
        read_ts: 0,
        read_max_bytes: 0,
        write_bps: None,
        write_dev_bps: None,
        write_samples: 0,
        write_ts: 0,
        degraded_streak: 0,
        degraded_ts: 0,
        sector_baseline_ms: None,
        sector_samples: 0,
    })
    .unwrap();
    std::fs::write(cache_dir.join(PROBE_CACHE_FILE), &healthy_seed).unwrap();
    assert!(cache_dir.join(PROBE_CACHE_FILE).is_file());

    // Calibrate at healthy ~1,000 MB/s (100 MB in 100 ms).
    let sample_bytes = 100_000_000u64;
    disk.record_read_sample(sample_bytes, 100.0);
    let healthy_est = disk.estimate_read_ms(sample_bytes);
    assert!(healthy_est < 130.0, "expected ~112 ms, got {healthy_est}");
    assert!(!disk.tier.cache.is_runtime_degraded());
    assert!(
        read_probe_cache_raw(&cache_dir).is_some_and(|p| p.healthy && p.read_samples >= 1),
        "healthy calibrated read must persist while keeping healthy=true"
    );

    // 1. Single brief transient slow read (100 MB in 1,000 ms = 100 MB/s) nudges live EWMA
    //    without tripping runtime_degraded or marking the persisted healthy seed unhealthy.
    disk.record_read_sample(sample_bytes, 1_000.0);
    let blip_est = disk.estimate_read_ms(sample_bytes);
    assert!(
        blip_est > healthy_est,
        "live estimator must react to slow read"
    );
    assert!(
        !disk.tier.cache.is_runtime_degraded(),
        "single blip must not trip sustained degradation"
    );
    assert!(
        read_probe_cache_raw(&cache_dir).is_some_and(|p| p.healthy),
        "single blip must not invalidate healthy probe seed"
    );

    // 2. Second consecutive slow read = sustained degradation: faster EWMA drop,
    //    runtime_degraded=true (concurrency steps down to 1), and persisted healthy seed
    //    invalidated (healthy=false, ts=0) while preserving learned read_bps!
    TEST_PROFILE_PUBLICATIONS.set(0);
    disk.record_read_sample(sample_bytes, 1_000.0);
    assert_eq!(TEST_PROFILE_PUBLICATIONS.get(), 1);
    let degraded_est = disk.estimate_read_ms(sample_bytes);
    assert!(
        degraded_est > blip_est * 1.4,
        "sustained degradation must adapt EWMA downward quickly: blip={blip_est}, degraded={degraded_est}"
    );
    assert!(disk.tier.cache.is_runtime_degraded());
    assert_eq!(disk.tier.cache.max_concurrent_async_reads(), 1);
    assert!(!disk.is_healthy_for_default_enable());
    let after_deg = read_probe_cache_raw(&cache_dir).expect("calibrated profile preserved");
    assert!(
        !after_deg.healthy && after_deg.ts == 0 && after_deg.read_bps.is_some(),
        "sustained degradation must invalidate healthy seed while retaining calibrated read_bps: {after_deg:?}"
    );

    // 3. Two consecutive healthy reads clear runtime_degraded on the running engine.
    disk.record_read_sample(sample_bytes, 100.0);
    assert!(
        disk.tier.cache.is_runtime_degraded(),
        "one healthy sample should require hysteresis before clearing"
    );
    disk.record_read_sample(sample_bytes, 100.0);
    assert!(!disk.tier.cache.is_runtime_degraded());

    // 4. Runtime write failure invalidates an uncalibrated healthy probe cache completely.
    std::fs::write(cache_dir.join(PROBE_CACHE_FILE), &healthy_seed).unwrap();
    disk.tier.note_failure(Instant::now());
    assert!(disk.tier.cache.is_runtime_degraded());
    assert!(
        !cache_dir.join(PROBE_CACHE_FILE).exists(),
        "write failure on uncalibrated profile must remove persisted probe cache"
    );
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[test]
fn persisted_read_calibration_overrides_optimistic_write_probe_across_reopens() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("kv_slc_calib");
    let resolved = Resolved {
        dir: cache_dir.clone(),
        quota_bytes: 1 << 30,
        host_bytes: None,
    };

    // Opens with a probe record verify sector latency with an injected 0.5 ms check, under both
    // re-probe gates (50 ms absolute, 5 ms relative), and the injected probe returns the seed's rate.
    // On HDD scratch the real check is slow enough to re-probe the live rate in place of the seed
    // (#284). The cold first open runs the full injected probe. Production thresholds are unchanged.
    const SLC_RATE_BPS: f64 = 1_076.0 * 1024.0 * 1024.0;
    fn slc_sector_check(_: &std::path::Path) -> Result<f64, String> {
        Ok(0.5)
    }
    fn slc_probe(_: &std::path::Path) -> Result<f64, String> {
        Ok(SLC_RATE_BPS)
    }
    let open = |label: &'static str| {
        with_test_probe_funcs(slc_sector_check, slc_probe, || {
            HostStoreDisk::open(label, &resolved, "test", &load("w"), 4).unwrap()
        })
    };

    // Simulate a Kingston-like SLC-cached drive: fast synthetic write probe (1,076 MiB/s),
    // slow actual verified reads (174 MB/s for 110 MB -> 632 ms).
    let (dev, ino) = {
        let disk = open("f3b");
        drop(disk);
        dir_dev_ino(&cache_dir).unwrap()
    };
    let slc_seed = DirectProbeCache {
        v: PROBE_CACHE_VERSION,
        dev,
        ino,
        rate_bps: SLC_RATE_BPS,
        healthy: true,
        ts: now_unix_secs(),
        read_bps: None,
        read_dev_bps: None,
        read_p95_bps: None,
        read_samples: 0,
        read_ts: 0,
        read_max_bytes: 0,
        write_bps: None,
        write_dev_bps: None,
        write_samples: 0,
        write_ts: 0,
        degraded_streak: 0,
        // Inside the cooldown after a slow spell a slow sector check keeps this seed. Without it,
        // a scratch directory on a hard disk is measured again and the seed is lost.
        degraded_ts: now_unix_secs(),
        sector_baseline_ms: None,
        sector_samples: 0,
    };
    write_probe_cache_record(&cache_dir, &slc_seed);

    // Worker 1 opens uncalibrated -> provisional prediction is ~73 ms; observes 110 MB in 632 ms.
    let bytes = 110_000_000u64;
    {
        let mut disk1 = open("f3b");
        let provisional = disk1.estimate_read_ms(bytes);
        assert!(
            provisional < 100.0,
            "uncalibrated SLC probe predicts <100 ms, got {provisional}"
        );
        disk1.record_read_sample(bytes, 632.0);
        // Also record a sustained 16 MiB write save at 60 MB/s.
        disk1.tier.cache.record_save(16 << 20, 280);
    }

    // Worker 2 opens after model switch -> loads persisted calibrated read_bps (~174 MB/s)
    // and predicts ~644 ms instead of reverting to the 73 ms SLC-probe illusion!
    let disk2 = open("f3b");
    let calibrated = disk2.estimate_read_ms(bytes);
    assert!(
        (calibrated - 644.0).abs() < 25.0,
        "reopened worker must seed from persisted read calibration (~644 ms), got {calibrated}"
    );
    assert_eq!(
        disk2.tier.cache.max_concurrent_async_reads(),
        1,
        "calibrated slow read speed (<250 MiB/s) must clamp concurrent readers to 1 despite optimistic SLC write probe"
    );
    assert!(
        disk2.tier.cache.calibrated_write_bps().is_some(),
        "sustained write save must persist calibrated_write_bps"
    );
    drop(disk2);

    // Conversely, if write probe is degraded (e.g. NAND GC at 10 MiB/s) while read calibration
    // was healthy (400 MB/s), concurrent readers must still clamp to 1.
    let gc_seed = DirectProbeCache {
        rate_bps: 10.0 * 1024.0 * 1024.0,
        healthy: false,
        ts: now_unix_secs(),
        read_bps: Some(400_000_000.0),
        read_samples: 2,
        read_ts: now_unix_secs(),
        ..slc_seed
    };
    write_probe_cache_record(&cache_dir, &gc_seed);
    let disk3 = open("f3b");
    assert_eq!(
        disk3.tier.cache.max_concurrent_async_reads(),
        1,
        "degraded startup write probe must clamp concurrent readers to 1 even when prior read_bps was high"
    );
    let gc_profile = disk3.device_profile();
    assert!(
        gc_profile.gc_write_degraded(),
        "degraded write probe + healthy calibrated reads must classify as gc_write_degraded"
    );
    let gc_est = disk3.estimate_restore_cost(
        bytes,
        cost_model::StorageAccessPattern::Sequential,
        cost_model::RestorePipelineMode::Serialized,
        cost_model::StorageWorkloadLoad::default(),
        true,
    );
    assert!(
        gc_est.conservative_ms > gc_est.expected_ms,
        "conservative estimate must strictly exceed expected latency: {gc_est:?}"
    );
    drop(disk3);

    // Backwards-compatible v3 deserialization: an older F3b/F3c profile JSON omitting F3d.1
    // variance/tail/scale fields must deserialize cleanly and still seed calibrated read_bps.
    let legacy_v3 = serde_json::json!({
        "v": PROBE_CACHE_VERSION,
        "dev": dev,
        "ino": ino,
        "rate_bps": 500.0 * 1024.0 * 1024.0,
        "healthy": true,
        "ts": now_unix_secs(),
        "read_bps": 620_000_000.0,
        "read_samples": 3,
        "read_ts": now_unix_secs(),
        "write_bps": 300_000_000.0,
        "write_samples": 2,
        "write_ts": now_unix_secs(),
        "degraded_streak": 0,
        "degraded_ts": 0,
        "sector_baseline_ms": 0.25,
        "sector_samples": 4
    });
    std::fs::write(
        cache_dir.join(PROBE_CACHE_FILE),
        serde_json::to_vec(&legacy_v3).unwrap(),
    )
    .unwrap();
    let disk4 = open("f3d-compat");
    let p4 = disk4.device_profile();
    assert!((p4.seq_read_bps - 620_000_000.0).abs() < 1.0);
    assert_eq!(p4.seq_read_samples, 3);
    assert!(p4.seq_read_p95_bps.is_none());
    assert_eq!(p4.max_calibrated_read_bytes, 0);
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[test]
fn adaptive_relative_sector_contention_detects_spikes_without_false_positives_or_storms() {
    use std::cell::Cell;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("kv_rel_contention");
    std::fs::create_dir_all(&root).unwrap();

    let mib = 1024.0 * 1024.0;
    let probes = Cell::new(0usize);
    let current_rate = Cell::new(1_050.0 * mib);
    let sector_ms = Cell::new(0.14f64);
    let cfg = SectorContentionConfig {
        warn_ms: 50.0,
        rel_mult: 10.0,
        rel_floor_ms: 5.0,
    };

    let run = |now: u64| {
        probe_direct_io_core(
            &root,
            now,
            900,
            60,
            cfg,
            |_| Ok(sector_ms.get()),
            |_| {
                probes.set(probes.get() + 1);
                Ok(current_rate.get())
            },
        )
    };

    // 1. Cold probe + 2 idle opens establish baseline (~0.14 ms) with zero false positives.
    let o0 = run(1_000).unwrap();
    assert!(!o0.from_cache && o0.sector_baseline_ms.is_none());
    let o1 = run(1_010).unwrap();
    assert!(o1.from_cache && !o1.slow_reprobe);
    sector_ms.set(0.16);
    let o2 = run(1_020).unwrap();
    assert!(o2.from_cache && !o2.slow_reprobe);
    let baseline = o2.sector_baseline_ms.expect("baseline established");
    assert!(baseline > 0.10 && baseline < 0.25, "baseline={baseline}");
    assert_eq!(probes.get(), 1);

    // 2. Modest healthy jitter (1.53 ms, below 5.0 ms floor) must NOT trigger relative contention.
    sector_ms.set(1.53);
    let o3 = run(1_030).unwrap();
    assert!(o3.from_cache && !o3.slow_reprobe && o3.contention_reason.is_none());
    assert_eq!(probes.get(), 1);

    // 3. Sustained contention spike (7.03 ms >= max(5.0, baseline * 10), well below 50 ms)
    //    triggers relative contention re-probe EVEN when SLC write probe still bursts healthy!
    sector_ms.set(7.03);
    let o4 = run(1_040).unwrap();
    assert!(!o4.from_cache && o4.slow_reprobe);
    assert_eq!(o4.contention_reason, Some("relative"));
    assert_eq!(probes.get(), 2);

    // 4. Subsequent rapid opens inside the 60s cooldown must NOT probe-storm even though the
    //    SLC write probe stayed healthy and sector latency remains elevated at 6.8 ms.
    sector_ms.set(6.80);
    let o5 = run(1_050).unwrap();
    assert!(o5.from_cache && !o5.slow_reprobe);
    assert_eq!(o5.contention_reason, Some("cooldown_suppressed"));
    assert_eq!(
        probes.get(),
        2,
        "must suppress probe storms inside cooldown"
    );

    // 5. After cooldown expires (age >= 60s), recovered idle latency (0.14 ms) resumes normal
    //    cache hits while preserving the learned sector baseline.
    sector_ms.set(0.14);
    let o6 = run(1_110).unwrap();
    assert!(o6.from_cache && !o6.slow_reprobe && o6.contention_reason.is_none());
    assert!(o6.sector_baseline_ms.is_some());
    assert_eq!(probes.get(), 2);
}

#[test]
fn tenant_scope_isolates_disk_namespaces_in_shared_dir_and_shares_trusted_namespace() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("shared_kv");
    let key_a = tokens(1_500, 5);
    let parts_a = objects(3);
    let shape_a = shape(&parts_a);
    let key_shared = tokens(1_600, 9);
    let parts_shared = objects(11);
    let shape_shared = shape(&parts_shared);

    assert_ne!(
        credential_scope_for(Some("tenant:alpha")),
        credential_scope_for(Some("tenant:beta"))
    );
    assert_eq!(
        credential_scope_for(Some("shared:team")),
        credential_scope_for(Some("shared:team"))
    );

    let id_alpha = load("w").with_tenant_scope("tenant:alpha");
    let id_beta = load("w").with_tenant_scope("tenant:beta");
    let id_team = load("w").with_tenant_scope("shared:team");
    assert_ne!(id_alpha.record().namespace(), id_beta.record().namespace());
    assert_ne!(id_alpha.record().namespace(), id_team.record().namespace());

    // 1. Tenant Alpha writes into the shared directory under the same Linux effective_uid.
    {
        let (mut cache_a, _) = KvDisk::open(&root, 1 << 30, &id_alpha).unwrap();
        store(&mut cache_a, &key_a, Capture::Tip, &parts_a).unwrap();
        assert_eq!(
            fetch(&mut cache_a, &extended(&key_a, 8), &shape_a)
                .unwrap()
                .unwrap(),
            parts_a
        );
    }

    // 2. Tenant Beta opens the exact same cache directory and gets an isolated namespace miss.
    {
        let (mut cache_b, report_b) = KvDisk::open(&root, 1 << 30, &id_beta).unwrap();
        assert_eq!(report_b.entries, 0, "beta must not inherit alpha's entries");
        assert!(cache_b.lookup(&extended(&key_a, 8)).is_none());

        // 3. Switching to explicit shared trusted namespace "shared:team" isolates from Alpha/Beta,
        //    while another handle in the same trusted namespace hits intentionally.
        cache_b.set_tenant_scope(Some("shared:team"));
        assert!(cache_b.lookup(&extended(&key_a, 8)).is_none());
        store(&mut cache_b, &key_shared, Capture::Tip, &parts_shared).unwrap();

        cache_b.set_tenant_scope(Some("tenant:beta"));
        assert!(cache_b.lookup(&extended(&key_shared, 8)).is_none());

        cache_b.set_tenant_scope(Some("tenant:alpha"));
        assert_eq!(
            fetch(&mut cache_b, &extended(&key_a, 8), &shape_a)
                .unwrap()
                .unwrap(),
            parts_a
        );
    }

    let (mut cache_gamma, _) = KvDisk::open(&root, 1 << 30, &id_team).unwrap();
    assert_eq!(
        fetch(&mut cache_gamma, &extended(&key_shared, 8), &shape_shared)
            .unwrap()
            .unwrap(),
        parts_shared
    );
}

fn loop_load() -> LoadIdentity {
    LoadIdentity::unscoped(
        "w-loop",
        "tok",
        "tpl",
        "steps-fp16",
        "attn-loop-test",
        FamilyContract {
            adapter: "raon1.loop",
            backend: "test.backend",
            snapshot_schema: "test.state.v1",
            payload_abi: "test.payload.v1",
            position_policy: "absolute",
            render_mode: "chat",
        },
    )
}

#[test]
fn stock_recurrence_keeps_the_namespace_while_depth_or_adapter_changes_it() {
    let base = loop_load();
    let stock = RecurrenceDescriptor::stock();
    let mut stock_load = base.clone();
    stock_load.recurrence = stock;
    assert_eq!(stock_load.namespace(), base.namespace());
    let two_passes = RecurrenceDescriptor {
        passes: 2,
        core: (12, 22),
        adapter: String::new(),
    };
    let mut looped = base.clone();
    looped.recurrence = two_passes.clone();
    assert_ne!(looped.namespace(), base.namespace());
    assert_eq!(looped.weights, base.weights, "the base weights stay shared");
    assert_eq!(looped.recurrence, two_passes);
    let trained = RecurrenceDescriptor {
        adapter: "sha256:loop-adapter".into(),
        ..two_passes
    };
    let mut trained_load = base.clone();
    trained_load.recurrence = trained;
    assert_ne!(trained_load.namespace(), looped.namespace());
}

#[test]
fn shared_disk_budget_atomic_admission_committed_protection_and_raii_cancellation() {
    let budget = SharedDiskBudget::partition(10 * 1024, Some(4 * 1024), true);
    assert_eq!(budget.kv_disk_quota_bytes(), 6 * 1024);
    assert_eq!(budget.honeycomb_quota_bytes(), 4 * 1024);

    // Oversized single request fails immediately with ExceedsQuota.
    assert!(matches!(
        budget.try_reserve_write(SharedDiskTier::Honeycomb, 5 * 1024),
        Err(DiskReservationErr::ExceedsQuota {
            requested_bytes: 5120,
            quota_bytes: 4096
        })
    ));

    // Concurrent atomic admission across 8 threads vying for 4x 1024 B slots in Honeycomb:
    // exactly 4 succeed, 4 fail with InsufficientHeadroom, and in_flight never exceeds 4096 B.
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let held_guards: Vec<_> = std::thread::scope(|s| {
        (0..8)
            .map(|_| {
                let b = Arc::clone(&budget);
                let bar = Arc::clone(&barrier);
                s.spawn(move || {
                    bar.wait();
                    b.try_reserve_write(SharedDiskTier::Honeycomb, 1024)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    let mut granted = Vec::new();
    let mut denied = 0usize;
    for res in held_guards {
        match res {
            Ok(g) => granted.push(g),
            Err(DiskReservationErr::InsufficientHeadroom { .. }) => denied += 1,
            Err(other) => panic!("unexpected err: {other:?}"),
        }
    }
    assert_eq!(granted.len(), 4);
    assert_eq!(denied, 4);
    let snap = budget.snapshot();
    assert_eq!(snap.honeycomb_in_flight_bytes, 4096);
    assert_eq!(snap.honeycomb_used_bytes, 0);

    // Commit 2 reservations (2048 B) and cancel/drop the other 2 -> zero credit leak.
    granted.pop().unwrap().commit(1024);
    granted.pop().unwrap().commit(1024);
    granted.pop().unwrap().cancel();
    drop(granted.pop().unwrap());
    let snap = budget.snapshot();
    assert_eq!(snap.honeycomb_used_bytes, 2048);
    assert_eq!(snap.honeycomb_in_flight_bytes, 0);

    // Passive telemetry sync cannot prematurely reclaim active committed reservations.
    budget.set_honeycomb_state(0, 0);
    let snap = budget.snapshot();
    assert_eq!(snap.honeycomb_used_bytes, 2048);

    // Reserve again using recovered headroom; ensure rollback via drop restores headroom.
    let transient = budget
        .try_reserve_write(SharedDiskTier::Honeycomb, 2048)
        .expect("cancelled credits must be immediately reusable");
    assert_eq!(budget.snapshot().honeycomb_in_flight_bytes, 2048);
    drop(transient);
    assert_eq!(budget.snapshot().honeycomb_in_flight_bytes, 0);

    // Explicit release frees committed credits cleanly.
    budget.release_committed(SharedDiskTier::Honeycomb, 2048);
    let snap = budget.snapshot();
    assert_eq!(snap.honeycomb_used_bytes, 0);
    assert_eq!(snap.honeycomb_in_flight_bytes, 0);
}

#[test]
fn shared_disk_budget_fenced_reader_protects_kv_entry_from_eviction_and_aborts_release_credits() {
    let dir = tempfile::tempdir().unwrap();
    let probe = HEALTHY_TEST_PROBE_RATE_BPS;
    with_test_probe_rate(probe, || {
        // Quota holds 2 entries comfortably (each ~64 KiB with manifest), forces eviction on 3rd.
        let parts_a = objects(1);
        let parts_b = objects(2);
        let parts_c = objects(3);
        let quota_one_and_half = 155_000u64;
        let budget = SharedDiskBudget::shared_for_test(quota_one_and_half);

        let (mut cache, _) =
            KvDisk::open(&dir.path().join("kv"), quota_one_and_half, &load("w1")).unwrap();
        cache.attach_shared_budget(Arc::clone(&budget));

        let k_a = tokens(1_500, 1);
        let k_b = tokens(1_500, 2);
        let k_c = tokens(1_500, 3);

        // Aborted write must reserve in-flight credits and release them cleanly with zero leak.
        {
            let abort_spec = WriteSpec {
                tokens: tokens(1_500, 99),
                capture: Capture::Tip,
                object_bytes: parts_a.iter().map(|p| p.len() as u64).collect(),
                object_roles: roles_of(parts_a.len()),
                reused_objects: Vec::new(),
            };
            let abort_job = cache.begin_write(abort_spec).unwrap();
            assert!(
                budget.snapshot().kv_disk_in_flight_bytes > 0,
                "active KV disk write must reserve in-flight credits in SharedDiskBudget"
            );
            cache.abort(&abort_job);
            assert!(cache.wait_idle(Duration::from_secs(30)));
            let snap = budget.snapshot();
            assert_eq!(snap.kv_disk_in_flight_bytes, 0);
            assert_eq!(snap.kv_disk_used_bytes, 0);
        }

        // Write entry A then B (making A oldest LRU).
        store(&mut cache, &k_a, Capture::Tip, &parts_a).unwrap();
        let cand_a = cache.lookup(&extended(&k_a, 1)).unwrap();
        store(&mut cache, &k_b, Capture::Tip, &parts_b).unwrap();

        // Acquire two overlapping reader fences on oldest entry A; B is unfenced.
        let f1 = budget.acquire_reader_fence(SharedDiskResource::KvObject(cand_a.sha.0));
        let f2 = budget.acquire_reader_fence(SharedDiskResource::KvObject(cand_a.sha.0));
        assert_eq!(budget.snapshot().kv_disk_active_readers, 2);

        // Storing C forces eviction; LRU A is reader-fenced, so B must be evicted instead!
        store(&mut cache, &k_c, Capture::Tip, &parts_c).unwrap();
        assert!(
            cache.lookup(&extended(&k_a, 1)).is_some(),
            "active reader fence must protect oldest entry A from eviction"
        );
        assert!(
            cache.lookup(&extended(&k_b, 1)).is_none(),
            "unfenced entry B must be evicted instead of fenced entry A"
        );
        assert!(budget.snapshot().contention_events >= 1);

        // Dropping only f1 leaves A still fenced; dropping f2 releases A completely.
        drop(f1);
        assert_eq!(budget.snapshot().kv_disk_active_readers, 1);
        assert!(budget.is_reader_fenced(&SharedDiskResource::KvObject(cand_a.sha.0)));
        drop(f2);
        assert_eq!(budget.snapshot().kv_disk_active_readers, 0);
        assert!(!budget.is_reader_fenced(&SharedDiskResource::KvObject(cand_a.sha.0)));

        // Closing KvDisk must preserve persistent committed on-disk credits (blocking overcommit
        // from competing Honeycomb writes), and reopening the same root must be idempotent without
        // double-counting.
        let root_dir = dir.path().join("kv");
        let retained_used = budget.snapshot().kv_disk_used_bytes;
        assert!(retained_used > 0);
        drop(cache);
        let closed_snap = budget.snapshot();
        assert_eq!(closed_snap.kv_disk_used_bytes, retained_used);
        assert_eq!(closed_snap.kv_disk_in_flight_bytes, 0);
        let req = quota_one_and_half.saturating_sub(retained_used) + 1;
        assert!(matches!(
            budget.try_reserve_write(SharedDiskTier::Honeycomb, req),
            Err(DiskReservationErr::InsufficientHeadroom { .. })
        ));
        let (mut reopened, _) = KvDisk::open(&root_dir, quota_one_and_half, &load("w1")).unwrap();
        let root_key = reopened.shared.lock().root_key;
        reopened.attach_shared_budget(Arc::clone(&budget));
        assert_eq!(budget.snapshot().kv_disk_used_bytes, retained_used);
        drop(reopened);
        assert_eq!(budget.detach_persistent_kv_root(root_key), retained_used);
        assert_eq!(budget.snapshot().kv_disk_used_bytes, 0);
        assert!(
            budget
                .try_reserve_write(SharedDiskTier::Honeycomb, req)
                .is_ok()
        );
    });
}

#[test]
fn shared_disk_budget_cross_tenant_isolation_and_deferred_corrupt_purge() {
    let dir = tempfile::tempdir().unwrap();
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let quota = 200_000u64;
        let budget = SharedDiskBudget::partition(quota, Some(0), true);
        let root_dir = dir.path().join("kv-tenant");
        let (mut cache, _) = KvDisk::open(&root_dir, quota, &load("shared-model")).unwrap();
        cache.attach_shared_budget(Arc::clone(&budget));

        let parts_a = objects(1);
        let parts_b = objects(2);
        let shared_tokens = tokens(2_100, 7);

        let write_for = |cache: &mut KvDisk, tenant: &str, parts: &[Vec<u8>]| {
            let job = cache
                .begin_write_for_tenant(
                    WriteSpec {
                        tokens: shared_tokens.clone(),
                        capture: Capture::Tip,
                        object_bytes: shape(parts),
                        object_roles: roles_of(parts.len()),
                        reused_objects: Vec::new(),
                    },
                    Some(tenant),
                )
                .unwrap();
            let flat: Vec<u8> = parts.concat();
            for chunk in flat.chunks(7_001) {
                let mut chunk = chunk.to_vec();
                loop {
                    match cache.push(&job, chunk) {
                        Push::Sent => break,
                        Push::Full(back) => {
                            chunk = back;
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Push::Dead => panic!("the writer stopped"),
                    }
                }
            }
            assert!(cache.wait_idle(Duration::from_secs(30)));
        };

        // Tenant A stores key under scope "tenant:alpha".
        write_for(&mut cache, "tenant:alpha", &parts_a);

        // Tenant B cannot see tenant A's entry, even on identical tokens.
        assert!(
            cache
                .lookup_in_scope(&extended(&shared_tokens, 1), Some("tenant:beta"))
                .is_none(),
            "tenant:beta must be isolated from tenant:alpha entries"
        );
        let cand_a = cache
            .lookup_in_scope(&extended(&shared_tokens, 1), Some("tenant:alpha"))
            .expect("tenant:alpha must find its own entry");

        // Store distinct entry for tenant B on the SAME SharedDiskBudget.
        write_for(&mut cache, "tenant:beta", &parts_b);
        let used_both = budget.snapshot().kv_disk_used_bytes;
        assert!(used_both > 64 * 1024);

        // Concurrent reader fencing across corruption detection:
        // Hold a reader fence on tenant A while corrupting its object on disk.
        let fence_other = budget.acquire_reader_fence(SharedDiskResource::KvObject(cand_a.sha.0));
        let obj_id = cache
            .shared
            .lock()
            .records
            .iter()
            .find(|r| r.sha == cand_a.sha)
            .expect("cand_a record")
            .objects[0]
            .0;
        let obj_path = cache.shared.root.object_path(&obj_id);
        let mut data = std::fs::read(&obj_path).unwrap();
        data[0] ^= 0xFF;
        std::fs::write(&obj_path, data).unwrap();

        // Reader 1 detects corruption -> MUST NOT reclaim tenant A's budget prematurely while
        // `fence_other` is still active!
        let mut sink = |_obj: usize, _off: u64, _buf: &[u8]| Ok(());
        let miss = cache
            .read(
                &cand_a,
                &extended(&shared_tokens, 1),
                &shape(&parts_a),
                &mut sink,
            )
            .unwrap_err();
        assert!(matches!(miss, DiskMiss::Corrupt(_)));
        assert_eq!(
            budget.snapshot().kv_disk_used_bytes,
            used_both,
            "corrupt entry with active sibling reader fence must preserve committed budget until fence drops"
        );

        // Once sibling reader fence drops and budget sync drains deferred purges, corrupt entry +
        // object are purged cleanly and committed credits shrink.
        drop(fence_other);
        cache.sync_shared_budget();
        assert!(
            cache
                .lookup_in_scope(&extended(&shared_tokens, 1), Some("tenant:alpha"))
                .is_none()
        );
        assert!(
            budget.snapshot().kv_disk_used_bytes < used_both,
            "releasing last reader fence must drain deferred corrupt purge and release budget"
        );
        let post_purge_used = budget.snapshot().kv_disk_used_bytes;
        assert!(post_purge_used > 0);
        drop(cache);
        assert_eq!(budget.snapshot().kv_disk_used_bytes, post_purge_used);
        let (mut reopened, _) = KvDisk::open(&root_dir, quota, &load("shared-model")).unwrap();
        let root_key = reopened.shared.lock().root_key;
        reopened.attach_shared_budget(Arc::clone(&budget));
        assert_eq!(budget.snapshot().kv_disk_used_bytes, post_purge_used);
        drop(reopened);
        assert_eq!(budget.detach_persistent_kv_root(root_key), post_purge_used);
        assert_eq!(budget.snapshot().kv_disk_used_bytes, 0);
    });
}

#[test]
fn shared_disk_budget_failed_unlink_on_abort_and_eviction_retains_credit_until_healed() {
    let dir = tempfile::tempdir().unwrap();
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        // Quota admits one 2-object entry (~64 KiB + manifest), forcing eviction on the second.
        let parts_a = objects(1);
        let parts_b = objects(2);
        // Entry size is ~68 KiB (~64 KiB objects + manifest); 120 KiB fits 1 entry comfortably while
        // adding a 2nd entry (~136 KiB) must evict the 1st. Use `shared_for_test` so competing
        // Honeycomb requests within `quota` isolate `InsufficientHeadroom` vs per-tier quota.
        let quota = 120_000u64;
        let budget = SharedDiskBudget::shared_for_test(quota);

        // 1) Aborted mid-write after object 0 is installed with unlink failing MUST retain the
        // unreclaimed physical file's byte charge against competing reservations until unlink works.
        {
            let abort_budget = SharedDiskBudget::shared_for_test(quota);
            let root_abort = dir.path().join("kv-abort-unlink");
            let (mut cache, _) = KvDisk::open(&root_abort, quota, &load("w-abort")).unwrap();
            cache.attach_shared_budget(Arc::clone(&abort_budget));

            let abort_spec = WriteSpec {
                tokens: tokens(3_100, 1),
                capture: Capture::Tip,
                object_bytes: shape(&parts_a),
                object_roles: roles_of(parts_a.len()),
                reused_objects: Vec::new(),
            };
            let job = cache.begin_write(abort_spec).unwrap();
            assert!(matches!(cache.push(&job, parts_a[0].clone()), Push::Sent));
            // Give the writer thread a brief moment to install object 0 before injecting unlink failure.
            let installed_deadline = std::time::Instant::now() + Duration::from_secs(5);
            loop {
                if !cache.shared.lock().pinned.is_empty() {
                    break;
                }
                assert!(std::time::Instant::now() < installed_deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
            cache.shared.root.set_inject_unlink_failure(true);
            cache.abort(&job);
            assert!(cache.wait_idle(Duration::from_secs(30)));

            let snap = abort_budget.snapshot();
            assert_eq!(snap.kv_disk_in_flight_bytes, 0);
            assert!(
                snap.kv_disk_used_bytes >= parts_a[0].len() as u64,
                "failed unlink after abort must retain committed bytes in SharedDiskBudget: {snap:?}"
            );
            let req = quota.saturating_sub(snap.kv_disk_used_bytes) + 1;
            assert!(matches!(
                abort_budget.try_reserve_write(SharedDiskTier::Honeycomb, req),
                Err(DiskReservationErr::InsufficientHeadroom { .. })
            ));

            cache.shared.root.set_inject_unlink_failure(false);
            cache.sync_shared_budget();
            let healed = abort_budget.snapshot();
            assert_eq!(healed.kv_disk_used_bytes, 0);
            assert!(
                abort_budget
                    .try_reserve_write(SharedDiskTier::Honeycomb, req)
                    .is_ok()
            );
        }

        // 2) Eviction with failing unlink MUST keep the evicted file's bytes charged so the new write
        // fails closed instead of silently overcommitting disk quota.
        {
            let root_evict = dir.path().join("kv-evict-unlink");
            let (mut cache, _) = KvDisk::open(&root_evict, quota, &load("w-evict")).unwrap();
            cache.attach_shared_budget(Arc::clone(&budget));
            store(&mut cache, &tokens(3_200, 1), Capture::Tip, &parts_a).unwrap();
            let used_a = budget.snapshot().kv_disk_used_bytes;
            assert!(used_a > parts_a.iter().map(|p| p.len() as u64).sum::<u64>());

            cache.shared.root.set_inject_unlink_failure(true);
            let make_spec_b = || WriteSpec {
                tokens: tokens(3_200, 2),
                capture: Capture::Tip,
                object_bytes: shape(&parts_b),
                object_roles: roles_of(parts_b.len()),
                reused_objects: Vec::new(),
            };
            let err = cache
                .begin_write(make_spec_b())
                .expect_err("eviction unlink failure must refuse overcommit");
            assert!(matches!(err, WriteSkip::OverQuota { .. }));
            assert_eq!(budget.snapshot().kv_disk_used_bytes, used_a);

            // Clearing unlink failure + syncing budget frees the unreclaimed files and admits B.
            cache.shared.root.set_inject_unlink_failure(false);
            cache.sync_shared_budget();
            assert_eq!(budget.snapshot().kv_disk_used_bytes, 0);
            let job_b = cache.begin_write(make_spec_b()).unwrap();
            cache.abort(&job_b);
            assert!(cache.wait_idle(Duration::from_secs(30)));
        }
    });
}

#[test]
fn shared_disk_budget_staging_unlink_failure_retains_credit_across_abort_and_finish() {
    let dir = tempfile::tempdir().unwrap();
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let parts_a = objects(1);
        let quota = 200_000u64;
        let budget = SharedDiskBudget::shared_for_test(quota);
        let root_dir = dir.path().join("kv-staging-unlink");
        let (mut cache, _) = KvDisk::open(&root_dir, quota, &load("w-staging")).unwrap();
        cache.attach_shared_budget(Arc::clone(&budget));

        let sum_dir_files = |dir_path: &Path| -> u64 {
            std::fs::read_dir(dir_path)
                .map(|rd| {
                    rd.flatten()
                        .filter_map(|e| e.metadata().ok())
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0)
        };

        // 1) Push 8 KiB of a streaming object (`size > HASH_FIRST_DEDUP_MAX_BYTES`, bypassing RAM
        // hash-first buffering so `ObjectWriter` opens `staging/*.part`), inject unlink failure,
        // abort, and verify failed staging unlink retains credit.
        let abort_dir = dir.path().join("kv-staging-abort");
        let abort_quota = HASH_FIRST_DEDUP_MAX_BYTES + (4 << 20);
        let abort_budget = SharedDiskBudget::shared_for_test(abort_quota);
        let (mut abort_cache, _) =
            KvDisk::open(&abort_dir, abort_quota, &load("w-staging-abort")).unwrap();
        abort_cache.attach_shared_budget(Arc::clone(&abort_budget));
        let half = 8_192usize;
        let abort_spec = WriteSpec {
            tokens: tokens(3_300, 1),
            capture: Capture::Tip,
            object_bytes: vec![HASH_FIRST_DEDUP_MAX_BYTES + 1],
            object_roles: roles_of(1),
            reused_objects: Vec::new(),
        };
        let job = abort_cache.begin_write(abort_spec).unwrap();
        assert!(matches!(
            abort_cache.push(&job, vec![0xAB; half]),
            Push::Sent
        ));
        let staging_dir = abort_dir.join("staging");
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            if sum_dir_files(&staging_dir) >= half as u64 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for staged .part"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        abort_cache.shared.root.set_inject_unlink_failure(true);
        abort_cache.abort(&job);
        assert!(abort_cache.wait_idle(Duration::from_secs(30)));

        let snap = abort_budget.snapshot();
        assert_eq!(snap.kv_disk_in_flight_bytes, 0);
        assert!(
            snap.kv_disk_used_bytes >= half as u64,
            "failed staging unlink on abort must retain committed bytes: {snap:?}"
        );
        let req = abort_quota.saturating_sub(snap.kv_disk_used_bytes) + 1;
        assert!(matches!(
            abort_budget.try_reserve_write(SharedDiskTier::Honeycomb, req),
            Err(DiskReservationErr::InsufficientHeadroom { .. })
        ));
        abort_cache.shared.root.set_inject_unlink_failure(false);
        abort_cache.sync_shared_budget();
        assert_eq!(abort_budget.snapshot().kv_disk_used_bytes, 0);
        assert!(
            abort_budget
                .try_reserve_write(SharedDiskTier::Honeycomb, req)
                .is_ok()
        );

        // 2) Full object install with failed staging unlink after finish/publish ALSO retains credit
        // of the leftover staging file above the installed entry until cleanup succeeds.
        cache.shared.root.set_inject_unlink_failure(true);
        store(&mut cache, &tokens(3_400, 2), Capture::Tip, &parts_a).unwrap();
        let entry_only: u64 = parts_a.iter().map(|p| p.len() as u64).sum::<u64>();
        let snap2 = budget.snapshot();
        assert!(
            snap2.kv_disk_used_bytes >= entry_only + parts_a[0].len() as u64,
            "failed staging .part cleanup after ObjectWriter::finish must stay charged: {snap2:?}"
        );
        cache.shared.root.set_inject_unlink_failure(false);
        cache.sync_shared_budget();
        assert!(budget.snapshot().kv_disk_used_bytes < snap2.kv_disk_used_bytes);

        // 3) Partial write failure (`attempted_len` > `len`) combined with unlink failure must push a
        // full single chunk (`parts_a[0] = 10_000 B`), fail writing half (`5_000 B` on disk), and
        // emit `WriteEvent::Failed` while retaining the full `10_000 B` `attempted_len` credit
        // (`> 5_000 B` on disk!), AND also fall back to `SECTOR` when stat fails on empty staging.
        let partial_dir = dir.path().join("kv-partial-write");
        let p_quota = 200_000u64;
        let p_budget = SharedDiskBudget::shared_for_test(p_quota);
        let (mut p_cache, _) = KvDisk::open(&partial_dir, p_quota, &load("w-partial")).unwrap();
        p_cache.attach_shared_budget(Arc::clone(&p_budget));
        p_cache.shared.root.set_inject_partial_write_failure(true);
        p_cache.shared.root.set_inject_unlink_failure(true);
        let p_spec = WriteSpec {
            tokens: tokens(3_450, 1),
            capture: Capture::Tip,
            object_bytes: shape(&parts_a),
            object_roles: roles_of(parts_a.len()),
            reused_objects: Vec::new(),
        };
        let p_job = p_cache.begin_write(p_spec).unwrap();
        assert!(matches!(
            p_cache.push(&p_job, parts_a[0].clone()),
            Push::Sent
        ));
        assert!(p_cache.wait_idle(Duration::from_secs(30)));
        let events = p_cache.poll();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WriteEvent::Failed { id, .. } if *id == p_job.id)),
            "partial staging write failure must report WriteEvent::Failed: {events:?}"
        );
        let on_disk_partial = sum_dir_files(&partial_dir.join("staging"));
        assert_eq!(on_disk_partial, (parts_a[0].len() / 2) as u64);
        let snap_partial = p_budget.snapshot();
        assert_eq!(snap_partial.kv_disk_in_flight_bytes, 0);
        assert!(
            snap_partial.kv_disk_used_bytes >= parts_a[0].len() as u64
                && snap_partial.kv_disk_used_bytes > on_disk_partial,
            "partial write + failed unlink must retain conservative attempted_len (> on-disk partial): {snap_partial:?} vs on_disk={on_disk_partial}"
        );
        let p_req = p_quota.saturating_sub(snap_partial.kv_disk_used_bytes) + 1;
        assert!(matches!(
            p_budget.try_reserve_write(SharedDiskTier::Honeycomb, p_req),
            Err(DiskReservationErr::InsufficientHeadroom { .. })
        ));
        p_cache.shared.root.set_inject_unlink_failure(false);
        p_cache.sync_shared_budget();
        assert_eq!(p_budget.snapshot().kv_disk_used_bytes, 0);
        assert!(
            p_budget
                .try_reserve_write(SharedDiskTier::Honeycomb, p_req)
                .is_ok()
        );

        // Also cover `stat` error fallback on an empty staged file (`SECTOR` conservative floor).
        p_cache.shared.root.set_inject_stat_failure(true);
        p_cache.shared.root.set_inject_unlink_failure(true);
        let stat_path = partial_dir.join("staging").join("statfail.part");
        std::fs::write(&stat_path, b"").unwrap();
        assert!(!p_cache.shared.root.record_or_unlink_staging(&stat_path, 0));
        p_cache.sync_shared_budget();
        assert!(p_budget.snapshot().kv_disk_used_bytes >= SECTOR);
        p_cache.shared.root.set_inject_stat_failure(false);
        p_cache.shared.root.set_inject_unlink_failure(false);
        p_cache.sync_shared_budget();
        assert_eq!(p_budget.snapshot().kv_disk_used_bytes, 0);

        // 4) Post-rename directory sync failures (`target = 1` entries sync, `target = 2` staging
        // sync) roll back cleanly when unlink works, and retain exact object + staging + manifest
        // byte charges when rollback unlink also fails until healed.
        for target in [1u8, 2u8] {
            let f_dir = dir.path().join(format!("kv-fsync-target-{target}"));
            let f_budget = SharedDiskBudget::shared_for_test(p_quota);
            let (mut f_cache, _) = KvDisk::open(&f_dir, p_quota, &load("w-fsync")).unwrap();
            f_cache.attach_shared_budget(Arc::clone(&f_budget));
            let send_all = |cache: &mut KvDisk, tok: Vec<u32>| -> u64 {
                let spec = WriteSpec {
                    tokens: tok,
                    capture: Capture::Tip,
                    object_bytes: shape(&parts_a),
                    object_roles: roles_of(parts_a.len()),
                    reused_objects: Vec::new(),
                };
                let job = cache.begin_write(spec).unwrap();
                let flat: Vec<u8> = parts_a.concat();
                for chunk in flat.chunks(7_001) {
                    let mut buf = chunk.to_vec();
                    loop {
                        match cache.push(&job, buf) {
                            Push::Sent => break,
                            Push::Full(back) => {
                                buf = back;
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            Push::Dead => panic!("writer died"),
                        }
                    }
                }
                assert!(cache.wait_idle(Duration::from_secs(30)));
                job.id
            };

            // 4a: With unlink healthy, rollback deletes the renamed manifest + objects cleanly.
            f_cache.shared.root.set_inject_fsync_dir_target(target);
            let jid1 = send_all(&mut f_cache, tokens(3_460 + usize::from(target), 1));
            assert!(
                f_cache
                    .poll()
                    .iter()
                    .any(|e| matches!(e, WriteEvent::Failed { id, .. } if *id == jid1))
            );
            assert_eq!(sum_dir_files(&f_dir.join("entries")), 0);
            assert_eq!(sum_dir_files(&f_dir.join("objects")), 0);
            assert_eq!(f_budget.snapshot().kv_disk_used_bytes, 0);

            // 4b: With rollback unlink failing too (`target + 2` triggers unlink failure right when
            // dir sync fails, after objects install cleanly with `nlink == 1`), the post-rename
            // manifest remains in `entries/` and its exact bytes + objects + staging stay charged!
            f_cache.shared.root.set_inject_fsync_dir_target(target + 2);
            let jid2 = send_all(&mut f_cache, tokens(3_470 + usize::from(target), 2));
            assert!(
                f_cache
                    .poll()
                    .iter()
                    .any(|e| matches!(e, WriteEvent::Failed { id, .. } if *id == jid2))
            );
            let manifest_bytes = sum_dir_files(&f_dir.join("entries"));
            let object_bytes = sum_dir_files(&f_dir.join("objects"));
            let staging_bytes = sum_dir_files(&f_dir.join("staging"));
            assert!(
                manifest_bytes > 0,
                "post-rename manifest must still be on disk when rollback unlink fails"
            );
            let total_on_disk = manifest_bytes + object_bytes + staging_bytes;
            let snap_fsync = f_budget.snapshot();
            assert_eq!(snap_fsync.kv_disk_in_flight_bytes, 0);
            assert_eq!(
                snap_fsync.kv_disk_used_bytes, total_on_disk,
                "budget must match exact on-disk manifest+objects+staging after sync/unlink failure (target={target})"
            );
            let f_req = p_quota.saturating_sub(snap_fsync.kv_disk_used_bytes) + 1;
            assert!(matches!(
                f_budget.try_reserve_write(SharedDiskTier::Honeycomb, f_req),
                Err(DiskReservationErr::InsufficientHeadroom { .. })
            ));
            f_cache.shared.root.set_inject_fsync_dir_target(0);
            f_cache.shared.root.set_inject_unlink_failure(false);
            f_cache.sync_shared_budget();
            assert_eq!(f_budget.snapshot().kv_disk_used_bytes, 0);
            assert!(
                f_budget
                    .try_reserve_write(SharedDiskTier::Honeycomb, f_req)
                    .is_ok()
            );
        }
    });
}

#[test]
fn shared_disk_budget_reopen_retains_unreclaimed_and_incompatible_files_against_competing_tier() {
    let dir = tempfile::tempdir().unwrap();
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let parts_a = objects(1);
        let obj_sum: u64 = parts_a.iter().map(|p| p.len() as u64).sum();
        let quota = 160_000u64;

        // A) Corrupt entry + failed unlink during reopen retains full unreclaimed bytes on disk.
        {
            let budget = SharedDiskBudget::shared_for_test(quota);
            let root_corrupt = dir.path().join("kv-reopen-corrupt");
            let (mut cache, _) =
                KvDisk::open(&root_corrupt, quota, &load("w-reopen-corrupt")).unwrap();
            cache.attach_shared_budget(Arc::clone(&budget));
            store(&mut cache, &tokens(3_500, 1), Capture::Tip, &parts_a).unwrap();
            let before_used = budget.snapshot().kv_disk_used_bytes;
            assert!(before_used > obj_sum);
            let sha = cache
                .lookup(&extended(&tokens(3_500, 1), 1))
                .expect("stored entry")
                .sha;
            let entry_path = cache.shared.root.entry_path(&sha);
            drop(cache);

            std::fs::write(&entry_path, b"not-valid-manifest").unwrap();
            let (mut reopened, report) =
                crate::family::expert_bank::disk_store::with_test_unlink_failure(true, || {
                    KvDisk::open(&root_corrupt, quota, &load("w-reopen-corrupt"))
                })
                .unwrap();
            assert_eq!(report.dropped, 1);
            reopened.attach_shared_budget(Arc::clone(&budget));
            let after_used = budget.snapshot().kv_disk_used_bytes;
            assert!(
                after_used >= obj_sum,
                "failed unlink of dropped corrupt entry/orphans on reopen must preserve charge: {after_used}"
            );
            let req = quota.saturating_sub(after_used) + 1;
            assert!(matches!(
                budget.try_reserve_write(SharedDiskTier::Honeycomb, req),
                Err(DiskReservationErr::InsufficientHeadroom { .. })
            ));

            reopened.sync_shared_budget();
            assert_eq!(budget.snapshot().kv_disk_used_bytes, 0);
            assert!(
                budget
                    .try_reserve_write(SharedDiskTier::Honeycomb, req)
                    .is_ok()
            );
        }

        // B) Incompatible manifest (`format_version: 999`), non-hex stray file, validly-named
        // `<64hex>.bin` symlink, validly-named wrong-UID `<64hex>.bin` object, and populated stray
        // subdirectory remain on disk across close and MUST stay accounted for on reopen (and scan
        // failures deterministically refuse opening cleanly).
        {
            let budget = SharedDiskBudget::shared_for_test(quota);
            let root_incompat = dir.path().join("kv-reopen-incompat");
            let (mut cache, _) =
                KvDisk::open(&root_incompat, quota, &load("w-reopen-incompat")).unwrap();
            cache.attach_shared_budget(Arc::clone(&budget));
            store(&mut cache, &tokens(3_600, 1), Capture::Tip, &parts_a).unwrap();
            let sha = cache
                .lookup(&extended(&tokens(3_600, 1), 1))
                .expect("stored entry")
                .sha;
            let entry_path = cache.shared.root.entry_path(&sha);
            let before_used = budget.snapshot().kv_disk_used_bytes;
            drop(cache);

            let raw = std::fs::read_to_string(&entry_path).unwrap();
            let bumped = raw.replacen("\"format_version\":1", "\"format_version\":999", 1);
            assert_ne!(raw, bumped, "manifest JSON must contain format_version");
            std::fs::write(&entry_path, bumped).unwrap();
            let non_hex = root_incompat.join("entries").join("stray-nonhex.tmp");
            let non_hex_bytes = vec![0x55u8; 2048];
            std::fs::write(&non_hex, &non_hex_bytes).unwrap();
            let valid_sym_id = crate::family::expert_bank::disk_store::H64::from_digest([0xaa; 32]);
            let sym_path = root_incompat
                .join("objects")
                .join(format!("{valid_sym_id}.bin"));
            std::os::unix::fs::symlink(root_incompat.join("MARKER"), &sym_path).unwrap();
            let sym_len = std::fs::symlink_metadata(&sym_path).unwrap().len().max(1);
            let extra_sub = root_incompat.join("entries").join("stray-dir");
            std::fs::create_dir_all(&extra_sub).unwrap();
            let stray_payload = vec![0x77u8; 4096];
            std::fs::write(extra_sub.join("foreign.dat"), &stray_payload).unwrap();

            let (mut reopened, report) =
                KvDisk::open(&root_incompat, quota, &load("w-reopen-incompat")).unwrap();
            assert_eq!(report.foreign, 1);
            let extra_expected = non_hex_bytes.len() as u64 + sym_len + stray_payload.len() as u64;
            assert!(report.used_bytes >= before_used + extra_expected);
            reopened.attach_shared_budget(Arc::clone(&budget));
            let after_used = budget.snapshot().kv_disk_used_bytes;
            assert!(after_used >= before_used + extra_expected);
            let req = quota.saturating_sub(after_used) + 1;
            assert!(matches!(
                budget.try_reserve_write(SharedDiskTier::Honeycomb, req),
                Err(DiskReservationErr::InsufficientHeadroom { .. })
            ));
            // External cleanup of every retained foreign path is reconciled at the next lifecycle
            // budget sync: the stale charge must not survive.
            let retained: Vec<_> = reopened
                .shared
                .lock()
                .retained_foreign
                .iter()
                .map(|(path, _)| path.clone())
                .collect();
            assert!(
                !retained.is_empty(),
                "the incompatible backing must be recorded for reconciliation"
            );
            for path in retained {
                let _ = std::fs::remove_file(&path);
                let _ = std::fs::remove_dir_all(&path);
            }
            reopened.sync_shared_budget();
            let reconciled = budget.snapshot().kv_disk_used_bytes;
            assert!(
                reconciled < after_used,
                "external foreign-file cleanup must drop its charge: {reconciled} vs {after_used}"
            );
            assert_eq!(
                reopened.shared.lock().retained_foreign_bytes,
                0,
                "no retained foreign backing remains after reconciliation"
            );
            drop(reopened);

            // Deterministic directory scan failure causes `open` to fail closed rather than dropping usage.
            let err_open =
                crate::family::expert_bank::disk_store::with_test_scan_failure(true, || {
                    KvDisk::open(&root_incompat, quota, &load("w-reopen-incompat"))
                });
            assert!(
                err_open.is_err(),
                "directory scan failure must refuse opening rather than ignoring unknown bytes"
            );

            // Clean root (no incompatible manifest shielding orphans): a validly-named `<64hex>.bin`
            // object with non-matching `owner_uid` must classify as unknown (`orphans == 0`), remain
            // on disk, and charge its exact byte size against competing Honeycomb reservations.
            let root_wrong_uid = dir.path().join("kv-reopen-wrong-uid");
            let uid_budget = SharedDiskBudget::shared_for_test(quota);
            let (init_uid, _) = KvDisk::open(&root_wrong_uid, quota, &load("w-wrong-uid")).unwrap();
            drop(init_uid);
            let foreign_uid_id =
                crate::family::expert_bank::disk_store::H64::from_digest([0xbb; 32]);
            let uid_obj_bytes = vec![0x66u8; 3072];
            std::fs::write(
                root_wrong_uid
                    .join("objects")
                    .join(format!("{foreign_uid_id}.bin")),
                &uid_obj_bytes,
            )
            .unwrap();
            let (mut reopened_uid, uid_report) =
                crate::family::expert_bank::disk_store::with_test_wrong_uid_id(
                    Some(foreign_uid_id.0),
                    || KvDisk::open(&root_wrong_uid, quota, &load("w-wrong-uid")),
                )
                .unwrap();
            assert_eq!(uid_report.orphans, 0);
            assert_eq!(
                uid_report.used_bytes,
                uid_obj_bytes.len() as u64,
                "wrong-UID object must be retained and charged without orphan deletion"
            );
            reopened_uid.attach_shared_budget(Arc::clone(&uid_budget));
            let uid_used = uid_budget.snapshot().kv_disk_used_bytes;
            assert_eq!(uid_used, uid_obj_bytes.len() as u64);
            let uid_req = quota.saturating_sub(uid_used) + 1;
            assert!(matches!(
                uid_budget.try_reserve_write(SharedDiskTier::Honeycomb, uid_req),
                Err(DiskReservationErr::InsufficientHeadroom { .. })
            ));
            crate::family::expert_bank::disk_store::with_test_wrong_uid_id(
                Some(foreign_uid_id.0),
                || {
                    let listing = reopened_uid.shared.root.list_objects().unwrap();
                    assert_eq!(listing, (Vec::new(), 1));
                },
            );
        }

        // C) Shrinking quota on reopen evicts excess entries and reconciles `SharedDiskBudget`
        // down cleanly so competing Honeycomb reservations regain the freed headroom.
        {
            let parts_b = objects(2);
            // Leave room for entry 1 on disk plus entry 2's upfront payload + manifest reserve
            // (`60_000 + 4_096 + 12 * 3_700 = 108_496`) so both entries stay resident before reopen.
            let shrink_open_quota = 240_000u64;
            let budget = SharedDiskBudget::shared_for_test(shrink_open_quota);
            let root_shrink = dir.path().join("kv-reopen-shrink");
            let (mut cache, _) =
                KvDisk::open(&root_shrink, shrink_open_quota, &load("w-reopen-shrink")).unwrap();
            cache.attach_shared_budget(Arc::clone(&budget));
            store(&mut cache, &tokens(3_700, 1), Capture::Tip, &parts_a).unwrap();
            let one_used = budget.snapshot().kv_disk_used_bytes;
            store(&mut cache, &tokens(3_700, 2), Capture::Tip, &parts_b).unwrap();
            let two_used = budget.snapshot().kv_disk_used_bytes;
            assert!(
                two_used > 120_000 && two_used > one_used,
                "expected both entries resident: one_used={one_used} two_used={two_used}"
            );
            drop(cache);

            let shrunk_quota = one_used + 4_096;
            assert!(shrunk_quota < two_used);
            let (mut reopened, report) =
                KvDisk::open(&root_shrink, shrunk_quota, &load("w-reopen-shrink")).unwrap();
            assert_eq!(report.evicted, 1);
            reopened.attach_shared_budget(Arc::clone(&budget));
            let shrunk_used = budget.snapshot().kv_disk_used_bytes;
            assert!(shrunk_used < two_used && shrunk_used > 0);
            assert!(
                budget
                    .try_reserve_write(
                        SharedDiskTier::Honeycomb,
                        shrink_open_quota.saturating_sub(shrunk_used),
                    )
                    .is_ok()
            );
        }
    });
}

#[test]
fn retained_path_present_keeps_charge_on_permission_error() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let parent = dir.path().join("locked");
    std::fs::create_dir(&parent).expect("parent");
    let entry = parent.join("entry");
    std::fs::write(&entry, b"x").expect("entry");
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o000)).expect("lock parent");
    assert!(
        retained_path_present(&entry),
        "a permission error must keep the charge"
    );
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755))
        .expect("unlock parent");
    assert!(retained_path_present(&entry));
    std::fs::remove_file(&entry).expect("remove entry");
    assert!(
        !retained_path_present(&entry),
        "only NotFound releases the charge"
    );
}

#[cfg(unix)]
#[test]
fn purge_keeps_the_root_lock_when_slabs_survive() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("cache");
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).expect("park");
    std::fs::write(root.join(MARKER_FILE), b"{}").expect("marker");
    let sweep_lock = park.join(SLAB_SWEEP_LOCK_FILE);
    std::fs::write(&sweep_lock, b"").expect("sweep lock");
    std::fs::set_permissions(&sweep_lock, std::fs::Permissions::from_mode(0o600))
        .expect("sweep lock mode");
    let slab = park.join("fifi-session-park-test.slab");
    std::fs::write(&slab, vec![0u8; 16]).expect("slab");
    std::fs::set_permissions(&park, std::fs::Permissions::from_mode(0o500))
        .expect("read-only park");

    let report = purge(&root).expect("first purge reports");
    assert!(!report.errors.is_empty(), "the failed removal is reported");
    assert!(
        root.join(LOCK_FILE).exists(),
        "the root lock must survive a partial purge"
    );
    assert!(
        root.join(MARKER_FILE).exists(),
        "the cache marker must survive a partial purge"
    );

    std::fs::set_permissions(&park, std::fs::Permissions::from_mode(0o755)).expect("restore park");
    let report = purge(&root).expect("second purge");
    assert_eq!(report.honeycomb_slabs, 1);
    assert!(
        root.join(LOCK_FILE).exists(),
        "the park sweep lock survives, so the root lock stays"
    );
    assert!(
        root.join(MARKER_FILE).exists(),
        "the cache marker stays while the park exists"
    );
    let again = purge(&root).expect("repeated purge");
    assert_eq!(
        again,
        PurgeReport::default(),
        "a repeated purge is admitted and returns an empty report"
    );
}

#[cfg(unix)]
#[test]
fn purge_reports_a_ledgered_slab_whose_backing_differs_and_keeps_it() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("cache");
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).expect("park");
    std::fs::write(root.join(MARKER_FILE), b"{}").expect("marker");
    let sweep_lock = park.join(SLAB_SWEEP_LOCK_FILE);
    std::fs::write(&sweep_lock, b"").expect("sweep lock");
    std::fs::set_permissions(&sweep_lock, std::fs::Permissions::from_mode(0o600))
        .expect("sweep lock mode");
    let slab = park.join(format!("{HONEYCOMB_SLAB_PREFIX}kept.slab"));
    std::fs::write(&slab, [7u8; 64]).expect("slab");
    // `(0, 0)` is what `record_unlink_obligation` writes when the path had no backing identity;
    // it is not this slab's.
    crate::family::step::dormant_stage::record_unlink_obligation_with_identity(
        &park,
        &slab,
        64,
        (0, 0),
    )
    .expect("record");

    let report = purge(&root).expect("purge");

    assert_eq!(report.honeycomb_slabs, 0);
    assert_eq!(report.honeycomb_bytes, 0);
    assert_eq!(
        report.kept,
        vec![format!(
            "{} is ledgered with another identity; it is left alone",
            slab.display()
        )]
    );
    assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
    assert_eq!(std::fs::read(&slab).expect("the slab stays"), [7u8; 64]);
}

#[cfg(unix)]
#[test]
fn purge_leaves_a_replacement_vetoed_by_the_ledger() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("cache");
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).expect("park");
    std::fs::write(root.join(MARKER_FILE), b"{}").expect("marker");
    let sweep_lock = park.join(SLAB_SWEEP_LOCK_FILE);
    std::fs::write(&sweep_lock, b"").expect("sweep lock");
    std::fs::set_permissions(&sweep_lock, std::fs::Permissions::from_mode(0o600))
        .expect("sweep lock mode");
    let slab = park.join("fifi-session-park-test.slab");
    std::fs::write(&slab, vec![1u8; 16]).expect("original slab");
    crate::family::step::dormant_stage::record_unlink_obligation(&park, &slab, 16).expect("record");
    let original = root.join("original-backing");
    std::fs::rename(&slab, &original).expect("move original");
    std::fs::write(&slab, vec![2u8; 32]).expect("replacement");

    let report = purge(&root).expect("purge");
    assert_eq!(
        report.honeycomb_slabs, 0,
        "a ledger-vetoed replacement is not a purge candidate"
    );
    assert_eq!(
        report.kept,
        vec![format!(
            "{} is ledgered with another identity; it is left alone",
            slab.display()
        )]
    );
    assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
    assert!(slab.exists(), "the replacement survives purge preflight");
    assert!(original.exists(), "the original backing is untouched");
    assert!(
        root.join(LOCK_FILE).exists(),
        "the root lock stays while the park exists"
    );
}

#[cfg(unix)]
#[test]
fn purge_mismatch_publishes_the_preflight_identity() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("cache");
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).expect("park");
    let sweep_lock = park.join(SLAB_SWEEP_LOCK_FILE);
    std::fs::write(&sweep_lock, b"").expect("sweep lock");
    std::fs::set_permissions(&sweep_lock, std::fs::Permissions::from_mode(0o600))
        .expect("sweep lock mode");
    let slab = park.join("fifi-session-park-preflight.slab");
    std::fs::write(&slab, vec![1u8; 16]).expect("original");
    let meta = std::fs::symlink_metadata(&slab).expect("identity");
    let identity = (meta.dev(), meta.ino());
    std::fs::rename(&slab, root.join("original-backing")).expect("move original");
    std::fs::write(&slab, vec![2u8; 32]).expect("replacement");

    let result = remove_honeycomb_slab(&slab, identity, 16, &park);
    assert!(result.is_err(), "a replacement is not removed");
    assert!(slab.exists(), "the replacement survives");
    assert_eq!(
        crate::family::step::dormant_stage::unlink_obligation_identity(&park, &slab)
            .expect("ledger"),
        Some(identity),
        "the preflight identity vetoes the replacement on the next purge"
    );
}

#[cfg(unix)]
#[test]
fn purge_clears_matching_unlink_obligation_after_slab_removal() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("cache");
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).expect("park");
    std::fs::write(root.join(MARKER_FILE), b"{}").expect("marker");
    let sweep_lock = park.join(SLAB_SWEEP_LOCK_FILE);
    std::fs::write(&sweep_lock, b"").expect("sweep lock");
    std::fs::set_permissions(&sweep_lock, std::fs::Permissions::from_mode(0o600))
        .expect("sweep lock mode");
    let slab = park.join("fifi-session-park-retry-clear.slab");
    std::fs::write(&slab, vec![1u8; 32]).expect("original slab");
    let meta = std::fs::symlink_metadata(&slab).expect("meta");
    let old_id = (meta.dev(), meta.ino());
    crate::family::step::dormant_stage::record_unlink_obligation_with_identity(
        &park, &slab, 32, old_id,
    )
    .expect("record");

    let report = purge(&root).expect("purge removes recorded slab");
    assert_eq!(report.honeycomb_slabs, 1);
    assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
    assert!(report.kept.is_empty(), "kept: {:?}", report.kept);
    assert!(!slab.exists(), "original slab removed");
    assert_eq!(
        crate::family::step::dormant_stage::unlink_obligation_identity(&park, &slab)
            .expect("ledger"),
        None,
        "matching obligation must be cleared so a later slab at the same path is not vetoed"
    );

    std::fs::write(&slab, vec![2u8; 48]).expect("later slab at same path");
    let second = purge(&root).expect("second purge removes new slab");
    assert_eq!(second.honeycomb_slabs, 1);
    assert!(second.kept.is_empty(), "kept: {:?}", second.kept);
    assert!(!slab.exists());
}

#[cfg(unix)]
#[test]
fn purge_prunes_missing_slab_obligation_while_keeping_replacement_veto() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("cache");
    let park = root.join(HONEYCOMB_PARK_SUBDIR);
    std::fs::create_dir_all(&park).expect("park");
    std::fs::write(root.join(MARKER_FILE), b"{}").expect("marker");
    let sweep_lock = park.join(SLAB_SWEEP_LOCK_FILE);
    std::fs::write(&sweep_lock, b"").expect("sweep lock");
    std::fs::set_permissions(&sweep_lock, std::fs::Permissions::from_mode(0o600))
        .expect("sweep lock mode");

    let gone = park.join("fifi-session-park-gone.slab");
    std::fs::write(&gone, vec![1u8; 16]).expect("gone");
    let gone_meta = std::fs::symlink_metadata(&gone).expect("gone meta");
    crate::family::step::dormant_stage::record_unlink_obligation_with_identity(
        &park,
        &gone,
        16,
        (gone_meta.dev(), gone_meta.ino()),
    )
    .expect("record gone");
    std::fs::remove_file(&gone).expect("delete gone externally");

    let kept_path = park.join("fifi-session-park-replaced.slab");
    std::fs::write(&kept_path, vec![1u8; 16]).expect("orig");
    let kept_meta = std::fs::symlink_metadata(&kept_path).expect("orig meta");
    let orig_id = (kept_meta.dev(), kept_meta.ino());
    crate::family::step::dormant_stage::record_unlink_obligation_with_identity(
        &park, &kept_path, 16, orig_id,
    )
    .expect("record kept");
    std::fs::rename(&kept_path, root.join("original-moved")).expect("move orig");
    std::fs::write(&kept_path, vec![2u8; 32]).expect("replacement");

    let report = purge(&root).expect("purge");
    assert_eq!(report.honeycomb_slabs, 0);
    assert_eq!(
        report.kept,
        vec![format!(
            "{} is ledgered with another identity; it is left alone",
            kept_path.display()
        )]
    );
    assert!(kept_path.exists(), "replacement must stay vetoed");
    assert_eq!(
        crate::family::step::dormant_stage::unlink_obligation_identity(&park, &gone)
            .expect("gone ledger"),
        None,
        "deleted slab's stale obligation is pruned"
    );
    assert_eq!(
        crate::family::step::dormant_stage::unlink_obligation_identity(&park, &kept_path)
            .expect("kept ledger"),
        Some(orig_id),
        "replacement veto stays intact"
    );
}

#[test]
fn multi_object_parallel_finish_preserves_order_bytes_and_cleans_staging_on_abort() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("c");
    let (mut cache, _) = KvDisk::open(&root, 64 << 20, &load("w")).unwrap();
    let parts: Vec<Vec<u8>> = (0..14u8)
        .map(|i| vec![i.wrapping_mul(29).wrapping_add(7); 32 * 1024 + (i as usize) * 13])
        .collect();
    let key = tokens(1_500, 1);
    store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    let prompt = extended(&key, 3);
    let got = fetch(&mut cache, &prompt, &shape(&parts)).unwrap().unwrap();
    assert_eq!(got, parts);
    let manifest_sha = cache.shared.lock().records[0].sha;
    let manifest = cache.shared.root.read_entry(&manifest_sha).unwrap();
    assert_eq!(manifest.dependencies.len(), parts.len());
    for (dep, expected) in manifest.dependencies.iter().zip(&parts) {
        assert_eq!(dep.file_bytes, expected.len() as u64);
    }

    // Duplicate identical objects installed concurrently in one save must never trigger a
    // transient `nlink == 2` false-positive corruption error.
    let dup_parts: Vec<Vec<u8>> = vec![vec![0x5a; 32 * 1024]; 8];
    let dup_key = tokens(1_500, 7);
    store(&mut cache, &dup_key, Capture::Tip, &dup_parts).unwrap();
    assert_eq!(
        fetch(&mut cache, &extended(&dup_key, 3), &shape(&dup_parts))
            .unwrap()
            .unwrap(),
        dup_parts
    );

    // Abort mid-save after queuing more than `FINISH_WORKERS` objects: zero staging leftovers
    // and zero leaked pins in `state.pinned`.
    let abort_key = tokens(1_500, 99);
    let job = cache
        .begin_write(WriteSpec {
            tokens: abort_key,
            capture: Capture::Tip,
            object_bytes: parts.iter().map(|p| p.len() as u64).collect(),
            object_roles: roles_of(parts.len()),
            reused_objects: Vec::new(),
        })
        .unwrap();
    let mut joined = Vec::new();
    for p in &parts[..13] {
        joined.extend_from_slice(p);
    }
    assert!(matches!(cache.push(&job, joined), Push::Sent));
    cache.abort(&job);
    assert!(cache.wait_idle(Duration::from_secs(30)));
    assert!(root.join("staging").read_dir().unwrap().next().is_none());
    assert!(cache.shared.lock().pinned.is_empty());
}

#[test]
fn finish_worker_count_respects_platform_reuse_and_staging_cap() {
    let dep = |id: u8, bytes: u64| {
        Some(disk_store::Dependency {
            id: H64::from_digest([id; 32]),
            file_bytes: bytes,
            crc32c: disk_store::H8::from_digest([0; 4]),
            billing_engine: H64::from_digest([0; 32]),
        })
    };
    let none20 = vec![None; 20];
    assert_eq!(finish_worker_count(&[], &[]), 0);
    assert_eq!(finish_worker_count(&[4096], &[dep(1, 4096)]), 0);
    assert_eq!(finish_worker_count(&[4096], &[None]), 1);
    assert_eq!(finish_worker_count(&[0], &[None]), 1);
    assert_eq!(finish_worker_count(&[0; 20], &none20), FINISH_WORKERS);
    assert_eq!(
        finish_worker_count(&[560 * 1024; 20], &none20),
        FINISH_WORKERS
    );
    assert_eq!(finish_worker_count(&[8 << 20; 20], &none20), FINISH_WORKERS);
    assert_eq!(finish_worker_count(&[64 << 20; 20], &none20), 2);
    assert_eq!(finish_worker_count(&[1 << 30; 20], &none20), 1);

    let mut mixed_reused = vec![None; 10];
    mixed_reused.extend((0..10u8).map(|i| dep(i, 1 << 30)));
    let mut mixed_sizes = vec![64 * 1024; 10];
    mixed_sizes.extend(vec![1 << 30; 10]);
    assert_eq!(
        finish_worker_count(&mixed_sizes, &mixed_reused),
        FINISH_WORKERS.min(10)
    );
    assert_eq!(
        finish_worker_count(&[560 * 1024, 64 << 20], &[None, None]),
        2
    );
}

#[test]
fn finish_worker_limit_scales_btrfs_within_staging_cap() {
    assert_eq!(finish_worker_limit(false, 64), FINISH_WORKERS);
    assert_eq!(finish_worker_limit(true, 1), FINISH_WORKERS);
    assert_eq!(finish_worker_limit(true, 16), 16.max(FINISH_WORKERS));
    assert_eq!(finish_worker_limit(true, 24), BTRFS_FINISH_WORKERS);
    assert_eq!(finish_worker_limit(true, 64), BTRFS_FINISH_WORKERS);

    let none30 = vec![None; 30];
    assert_eq!(finish_worker_count_for(&[], &[], BTRFS_FINISH_WORKERS), 0);
    assert_eq!(
        finish_worker_count_for(&[560 * 1024; 30], &none30, BTRFS_FINISH_WORKERS),
        BTRFS_FINISH_WORKERS
    );
    assert_eq!(
        finish_worker_count_for(&[4 << 20; 30], &none30, BTRFS_FINISH_WORKERS),
        BTRFS_FINISH_WORKERS
    );
    assert_eq!(
        finish_worker_count_for(&[8 << 20; 30], &none30, BTRFS_FINISH_WORKERS),
        16
    );
    assert_eq!(
        finish_worker_count_for(&[64 << 20; 30], &none30, BTRFS_FINISH_WORKERS),
        2
    );
    assert_eq!(
        finish_worker_count_for(&[1 << 30; 30], &none30, BTRFS_FINISH_WORKERS),
        1
    );
    assert_eq!(finish_worker_count_for(&[560 * 1024], &[None], 0), 1);
}

#[test]
fn read_worker_target_respects_platform_override_size_and_contention() {
    assert_eq!(read_worker_limit(true, false, None), APPLE_MAX_READ_WORKERS);
    assert_eq!(
        read_worker_limit(false, true, None),
        FAST_NVME_MAX_READ_WORKERS
    );
    assert_eq!(
        read_worker_limit(false, false, Some(2_500_000_000.0)),
        FAST_NVME_MAX_READ_WORKERS
    );
    assert_eq!(
        read_worker_limit(false, false, Some(2_499_999_999.0)),
        READ_WORKERS
    );
    assert_eq!(
        read_worker_limit(false, false, Some(3_500_000_000.0)),
        FAST_NVME_MAX_READ_WORKERS
    );
    assert_eq!(
        read_worker_limit(false, false, Some(1_940_000_000.0)),
        READ_WORKERS
    );
    assert_eq!(
        read_worker_limit(false, false, Some(f64::INFINITY)),
        READ_WORKERS
    );
    assert_eq!(
        read_worker_limit(false, false, Some(f64::NAN)),
        READ_WORKERS
    );
    assert_eq!(read_worker_limit(false, false, None), READ_WORKERS);

    assert_eq!(
        read_worker_target(4, 0, 200 << 20, None, 14, APPLE_MAX_READ_WORKERS),
        0
    );
    // Default non-Apple slow/uncalibrated non-btrfs (`max_workers == READ_WORKERS`) stays bounded to base_rings.
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, None, 24, READ_WORKERS),
        4
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, Some(12), 24, READ_WORKERS),
        4
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, Some(2), 24, READ_WORKERS),
        2
    );
    // Linux btrfs or fast measured NVMe expands solo full-pool restores up to min(cores, 8); =4 rolls back.
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, None, 24, FAST_NVME_MAX_READ_WORKERS),
        FAST_NVME_MAX_READ_WORKERS
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, None, 6, FAST_NVME_MAX_READ_WORKERS),
        6
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, Some(4), 24, FAST_NVME_MAX_READ_WORKERS),
        READ_WORKERS
    );
    assert_eq!(
        read_worker_target(2, 49, 200 << 20, None, 24, FAST_NVME_MAX_READ_WORKERS),
        2
    );
    // Contended Apple reads (< READ_WORKERS rings) never allocate extra rings.
    assert_eq!(
        read_worker_target(2, 49, 200 << 20, None, 14, APPLE_MAX_READ_WORKERS),
        2
    );
    assert_eq!(
        read_worker_target(2, 49, 200 << 20, Some(12), 14, APPLE_MAX_READ_WORKERS),
        2
    );
    // Solo Apple full-pool restores expand up to min(cores, 12) when payload >= 8 MiB and deps > 4.
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, None, 14, APPLE_MAX_READ_WORKERS),
        APPLE_MAX_READ_WORKERS
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, None, 8, APPLE_MAX_READ_WORKERS),
        8
    );
    assert_eq!(
        read_worker_target(4, 3, 200 << 20, None, 14, APPLE_MAX_READ_WORKERS),
        3
    );
    assert_eq!(
        read_worker_target(4, 49, (8 << 20) - 1, None, 14, APPLE_MAX_READ_WORKERS),
        READ_WORKERS
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, Some(2), 14, APPLE_MAX_READ_WORKERS),
        2
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, Some(8), 14, APPLE_MAX_READ_WORKERS),
        8
    );
    assert_eq!(
        read_worker_target(4, 49, 200 << 20, Some(0), 14, APPLE_MAX_READ_WORKERS),
        1
    );
}

#[test]
fn read_into_slice_matches_read_into_across_deduped_and_striped_objects() {
    let dir = tempfile::tempdir().unwrap();
    let root_dir = dir.path().join("kv-direct");
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let (mut cache, _) = KvDisk::open(&root_dir, 128 << 20, &load("direct-scatter")).unwrap();
        let a: Vec<u8> = (0..1_200_000usize).map(|i| (i * 17 + 3) as u8).collect();
        let b: Vec<u8> = (0..250_000usize).map(|i| (i * 29 + 11) as u8).collect();
        // Map duplicate dependency `a` to two disjoint slab regions separated by gaps and `b`.
        let gap = 4096usize;
        let parts = vec![a.clone(), b.clone(), a.clone()];
        let layout = SlabLayout {
            objects: vec![
                vec![
                    slab::Run {
                        slab: 0,
                        bytes: 700_000,
                    },
                    slab::Run {
                        slab: 700_000 + gap,
                        bytes: 500_000,
                    },
                ],
                vec![slab::Run {
                    slab: 1_200_000 + 2 * gap,
                    bytes: b.len(),
                }],
                vec![slab::Run {
                    slab: 1_450_000 + 3 * gap,
                    bytes: a.len(),
                }],
            ],
            roles: roles_of(3),
        };
        let total = 1_450_000 + 3 * gap + a.len();
        let key = tokens(4_100, 1);
        store(&mut cache, &key, Capture::Tip, &parts).unwrap();
        let prompt = tokens(4_200, 1);
        let cand = cache.lookup(&prompt).expect("entry should be found");

        let mut via_sink = vec![0u8; total];
        cache
            .read(
                &cand,
                &prompt,
                &layout.object_bytes(),
                &mut |obj, off, bytes| {
                    layout
                        .scatter(obj, off, bytes, &mut |slab_off, part| {
                            host_store::place_in_vec(&mut via_sink, slab_off, part)
                        })
                        .map_err(|e| DiskMiss::Refused(format!("{e:?}")))
                },
            )
            .unwrap();
        let mut via_direct = vec![0u8; total];
        cache
            .read_into_slice(&cand, &prompt, &layout, &mut via_direct)
            .unwrap();
        assert_eq!(via_direct, via_sink);

        // Corrupt the deduplicated object and confirm direct read fails closed and removes entry.
        let obj_dir = root_dir.join("objects");
        let target_file = std::fs::read_dir(&obj_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.metadata().map(|m| m.len()).unwrap_or(0) == a.len() as u64)
            .unwrap();
        let mut raw = std::fs::read(&target_file).unwrap();
        raw[1024] ^= 0x55;
        std::fs::write(&target_file, &raw).unwrap();
        let mut bad_dst = vec![0u8; total];
        assert!(matches!(
            cache.read_into_slice(&cand, &prompt, &layout, &mut bad_dst),
            Err(DiskMiss::Corrupt(_))
        ));
        assert!(cache.lookup(&prompt).is_none());
    });
}

#[test]
fn read_into_targets_splits_across_runs_and_rejects_gaps_and_overlaps() {
    let dir = tempfile::tempdir().unwrap();
    let root_dir = dir.path().join("kv-direct-targets");
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let (mut cache, _) = KvDisk::open(&root_dir, 128 << 20, &load("direct-targets")).unwrap();
        let a: Vec<u8> = (0..1_000_000usize).map(|i| (i * 13 + 7) as u8).collect();
        let b: Vec<u8> = (0..400_000usize).map(|i| (i * 31 + 5) as u8).collect();
        let c: Vec<u8> = (0..600_000usize).map(|i| (i * 19 + 1) as u8).collect();
        let parts = vec![a.clone(), b.clone(), c.clone()];
        let total = a.len() + b.len() + c.len();
        let layout = SlabLayout {
            objects: vec![
                vec![slab::Run {
                    slab: 0,
                    bytes: a.len(),
                }],
                vec![slab::Run {
                    slab: a.len(),
                    bytes: b.len(),
                }],
                vec![slab::Run {
                    slab: a.len() + b.len(),
                    bytes: c.len(),
                }],
            ],
            roles: roles_of(3),
        };
        let key = tokens(4_300, 1);
        store(&mut cache, &key, Capture::Tip, &parts).unwrap();
        let prompt = extended(&key, 3);
        let cand = cache.lookup(&prompt).expect("entry should be found");

        let mut expected = vec![0u8; total];
        cache
            .read_into_slice(&cand, &prompt, &layout, &mut expected)
            .unwrap();

        // Target 0 spans all of `a` + first 100 KiB of `b`; Target 1 takes the rest of `b` + all
        // of `c` (passed out of order to verify sorting and cross-run splitting).
        let split = a.len() + 100_000;
        let mut p1 = vec![0u8; total - split];
        let mut p0 = vec![0u8; split];
        let mut empty = vec![0u8; 0];
        let mut targets: Vec<SlabTarget<'_>> = vec![
            (split, p1.as_mut_slice()),
            (0, empty.as_mut_slice()),
            (0, p0.as_mut_slice()),
        ];
        cache
            .read_into_targets(&cand, &prompt, &layout, &mut targets)
            .unwrap();
        assert_eq!(&p0[..], &expected[..split]);
        assert_eq!(&p1[..], &expected[split..]);

        // Gap in target coverage fails closed with Refused and preserves the cached entry.
        let mut g0 = vec![0u8; split - 1];
        let mut g1 = vec![0u8; total - split];
        let mut gap_targets: Vec<SlabTarget<'_>> =
            vec![(0, g0.as_mut_slice()), (split, g1.as_mut_slice())];
        assert!(matches!(
            cache.read_into_targets(&cand, &prompt, &layout, &mut gap_targets),
            Err(DiskMiss::Refused(_))
        ));
        assert!(cache.lookup(&prompt).is_some());

        // Overlapping targets fail closed with Refused and preserve the cached entry.
        let mut o0 = vec![0u8; split + 1];
        let mut o1 = vec![0u8; total - split];
        let mut overlap_targets: Vec<SlabTarget<'_>> =
            vec![(0, o0.as_mut_slice()), (split, o1.as_mut_slice())];
        assert!(matches!(
            cache.read_into_targets(&cand, &prompt, &layout, &mut overlap_targets),
            Err(DiskMiss::Refused(_))
        ));
        assert!(cache.lookup(&prompt).is_some());

        // Corrupt object fails closed with Corrupt and removes the entry.
        let obj_dir = root_dir.join("objects");
        let target_file = std::fs::read_dir(&obj_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.metadata().map(|m| m.len()).unwrap_or(0) == b.len() as u64)
            .unwrap();
        let mut raw = std::fs::read(&target_file).unwrap();
        raw[128] ^= 0xAA;
        std::fs::write(&target_file, &raw).unwrap();
        let mut b0 = vec![0u8; split];
        let mut b1 = vec![0u8; total - split];
        let mut bad_targets: Vec<SlabTarget<'_>> =
            vec![(0, b0.as_mut_slice()), (split, b1.as_mut_slice())];
        assert!(matches!(
            cache.read_into_targets(&cand, &prompt, &layout, &mut bad_targets),
            Err(DiskMiss::Corrupt(_))
        ));
        assert!(cache.lookup(&prompt).is_none());
    });
}

#[test]
fn group_commit_batches_four_entries_into_one_sync_pair_handles_tip_abort_and_rollback() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = dir.path().join("kv");
        let (mut cache, _) = KvDisk::open(&root_dir, 64 << 20, &load("77")).unwrap();
        let budget = SharedDiskBudget::shared_for_test(64 << 20);
        cache.attach_shared_budget(Arc::clone(&budget));
        let sum_dir_files = |p: &Path| -> u64 {
            std::fs::read_dir(p)
                .map(|rd| {
                    rd.flatten()
                        .filter_map(|e| e.metadata().ok())
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0)
        };

        let mk_parts =
            |tag: u8| -> Vec<Vec<u8>> { vec![vec![tag; 4_096], vec![tag.wrapping_add(17); 6_144]] };
        let enqueue_job = |cache: &mut KvDisk,
                           tx: &mpsc::SyncSender<Command>,
                           id: u64,
                           toks: Vec<u32>,
                           capture: Capture,
                           parts: &[Vec<u8>]| {
            let spec = WriteSpec {
                tokens: toks,
                capture,
                object_bytes: parts.iter().map(|p| p.len() as u64).collect(),
                object_roles: roles_of(parts.len()),
                reused_objects: Vec::new(),
            };
            let need = spec.new_payload_bytes() + 4_096 + 12 * spec.tokens.len() as u64;
            let (namespace, identity, reservation) = {
                let mut state = cache.shared.lock();
                let (ns, ident) = cache.shared.scope_pair(&state, None);
                let res = state
                    .shared_budget
                    .as_ref()
                    .map(|b| b.try_reserve_kv_write(state.root_key, need).unwrap());
                state.reserved += need;
                (ns, ident, res)
            };
            tx.send(Command::Begin {
                id,
                spec: Box::new(spec),
                need,
                namespace,
                identity: Box::new(identity),
                reused_pinned: Vec::new(),
                reservation,
            })
            .unwrap();
            let bytes = parts.concat();
            let len = bytes.len();
            tx.send(Command::Data {
                id,
                bytes,
                len,
                recycle_gen: 0,
            })
            .unwrap();
        };

        // 1. Four back-to-back saves commit with exactly 1 objects/ sync + 1 entries/ sync.
        let (tx, rx) = mpsc::sync_channel::<Command>(16);
        let (ev_tx, ev_rx) = mpsc::channel::<WriteEvent>();
        let entries: Vec<(u64, Vec<u32>, Vec<Vec<u8>>)> = (0..4u64)
            .map(|i| {
                (
                    i + 1,
                    tokens(5_000 + i as usize * 10, 1),
                    mk_parts(i as u8 + 1),
                )
            })
            .collect();
        for (id, toks, parts) in &entries {
            enqueue_job(&mut cache, &tx, *id, toks.clone(), Capture::Periodic, parts);
        }
        tx.send(Command::Stop).unwrap();
        let obj_before = cache.shared.root.objects_sync_count();
        let ent_before = cache.shared.root.entries_sync_count();
        writer_loop(&cache.shared, &rx, &ev_tx);
        assert_eq!(cache.shared.root.objects_sync_count() - obj_before, 1);
        assert_eq!(cache.shared.root.entries_sync_count() - ent_before, 1);
        let events: Vec<WriteEvent> = ev_rx.try_iter().collect();
        assert_eq!(events.len(), 4);
        assert!(events.iter().all(|e| matches!(e, WriteEvent::Done { .. })));
        assert!(cache.is_idle());
        for (_, toks, parts) in &entries {
            let mut prompt = toks.clone();
            prompt.push(999_999);
            let cand = cache.lookup(&prompt).expect("batched entry must exist");
            let mut got = vec![vec![0u8; parts[0].len()], vec![0u8; parts[1].len()]];
            let lens: Vec<u64> = parts.iter().map(|p| p.len() as u64).collect();
            cache
                .read(&cand, &prompt, &lens, &mut |obj, off, bytes| {
                    let s = off as usize;
                    got[obj][s..s + bytes.len()].copy_from_slice(bytes);
                    Ok(())
                })
                .unwrap();
            assert_eq!(&got, parts);
        }

        // 2. Tip superseding + mid-batch abort in one group-commit batch.
        let (tx, rx) = mpsc::sync_channel::<Command>(16);
        let (ev_tx, ev_rx) = mpsc::channel::<WriteEvent>();
        let t_short = tokens(6_000, 1);
        let mut t_long = t_short.clone();
        t_long.push(777);
        let t_abort = tokens(6_500, 1);
        enqueue_job(
            &mut cache,
            &tx,
            10,
            t_short.clone(),
            Capture::Tip,
            &mk_parts(21),
        );
        enqueue_job(
            &mut cache,
            &tx,
            11,
            t_long.clone(),
            Capture::Tip,
            &mk_parts(22),
        );
        enqueue_job(
            &mut cache,
            &tx,
            12,
            t_abort.clone(),
            Capture::Periodic,
            &mk_parts(23),
        );
        tx.send(Command::Abort { id: 12 }).unwrap();
        tx.send(Command::Stop).unwrap();
        let ent_before = cache.shared.root.entries_sync_count();
        writer_loop(&cache.shared, &rx, &ev_tx);
        assert_eq!(cache.shared.root.entries_sync_count() - ent_before, 1);
        let events: Vec<WriteEvent> = ev_rx.try_iter().collect();
        assert_eq!(events.len(), 2);
        assert!(cache.has_exact_in_scope(&t_long, None));
        assert!(!cache.has_exact_in_scope(&t_short, None));
        assert!(!cache.has_exact_in_scope(&t_abort, None));
        assert!(cache.is_idle());

        // 3. Batch dir-sync failure rolls back every entry in the batch cleanly.
        let used_before_fail = budget.snapshot().kv_disk_used_bytes;
        let obj_bytes_before = sum_dir_files(&root_dir.join("objects"));
        let ent_bytes_before = sum_dir_files(&root_dir.join("entries"));
        for target in [1u8, 2u8] {
            let (tx, rx) = mpsc::sync_channel::<Command>(16);
            let (ev_tx, ev_rx) = mpsc::channel::<WriteEvent>();
            cache.shared.root.set_inject_fsync_dir_target(target);
            enqueue_job(
                &mut cache,
                &tx,
                20 + u64::from(target) * 2,
                tokens(7_000 + usize::from(target) * 10, 1),
                Capture::Periodic,
                &mk_parts(40 + target),
            );
            enqueue_job(
                &mut cache,
                &tx,
                21 + u64::from(target) * 2,
                tokens(7_000 + usize::from(target) * 10 + 1, 1),
                Capture::Periodic,
                &mk_parts(50 + target),
            );
            tx.send(Command::Stop).unwrap();
            writer_loop(&cache.shared, &rx, &ev_tx);
            let events: Vec<WriteEvent> = ev_rx.try_iter().collect();
            assert_eq!(events.len(), 2);
            assert!(
                events
                    .iter()
                    .all(|e| matches!(e, WriteEvent::Failed { .. }))
            );
            assert_eq!(sum_dir_files(&root_dir.join("objects")), obj_bytes_before);
            assert_eq!(sum_dir_files(&root_dir.join("entries")), ent_bytes_before);
            assert_eq!(budget.snapshot().kv_disk_used_bytes, used_before_fail);
        }
        cache.shared.root.set_inject_fsync_dir_target(0);

        // 4. Batch sync + unlink failure keeps every renamed manifest and object charged.
        let (tx, rx) = mpsc::sync_channel::<Command>(16);
        let (ev_tx, ev_rx) = mpsc::channel::<WriteEvent>();
        cache.shared.root.set_inject_fsync_dir_target(3);
        enqueue_job(
            &mut cache,
            &tx,
            30,
            tokens(7_100, 1),
            Capture::Periodic,
            &mk_parts(61),
        );
        enqueue_job(
            &mut cache,
            &tx,
            31,
            tokens(7_110, 1),
            Capture::Periodic,
            &mk_parts(62),
        );
        tx.send(Command::Stop).unwrap();
        writer_loop(&cache.shared, &rx, &ev_tx);
        let events: Vec<WriteEvent> = ev_rx.try_iter().collect();
        assert_eq!(events.len(), 2);
        assert!(
            events
                .iter()
                .all(|e| matches!(e, WriteEvent::Failed { .. }))
        );
        let total_disk = sum_dir_files(&root_dir.join("entries"))
            + sum_dir_files(&root_dir.join("objects"))
            + sum_dir_files(&root_dir.join("staging"));
        assert!(sum_dir_files(&root_dir.join("entries")) > ent_bytes_before);
        assert_eq!(budget.snapshot().kv_disk_used_bytes, total_disk);
        cache.shared.root.set_inject_fsync_dir_target(0);
        cache.shared.root.set_inject_unlink_failure(false);
        cache.sync_shared_budget();
        assert_eq!(budget.snapshot().kv_disk_used_bytes, used_before_fail);
    });
}

#[test]
fn persistent_finish_pool_reuses_workers_across_mixed_object_counts() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("kv"), 128 << 20, &load("78")).unwrap();
        let small: Vec<Vec<u8>> = (0..4u8).map(|i| vec![i + 1; 4_096]).collect();
        let medium: Vec<Vec<u8>> = (0..2u8).map(|i| vec![i + 9; 8_192]).collect();
        let k1 = tokens(8_000, 1);
        let k2 = tokens(8_100, 1);
        store(&mut cache, &k1, Capture::Periodic, &small).unwrap();
        store(&mut cache, &k2, Capture::Periodic, &medium).unwrap();
        assert!(cache.is_idle());
        assert!(cache.has_exact_in_scope(&k1, None));
        assert!(cache.has_exact_in_scope(&k2, None));
        let state = cache.shared.lock();
        assert!(state.pinned.is_empty());
        assert_eq!(state.reserved, 0);
    });
}

#[test]
fn resolve_buffered_read_honors_tristate_apple_headroom_and_linux_default() {
    let entry = 256u64 << 20;
    let enough = entry * 2 + (2 << 30);
    // Explicit overrides win on both platforms.
    assert!(resolve_buffered_read(false, entry, None, Some(true)));
    assert!(!resolve_buffered_read(
        true,
        entry,
        Some(enough),
        Some(false)
    ));
    // Apple auto enables only when live spare RAM >= 2 * entry + 2 GiB.
    assert!(resolve_buffered_read(true, entry, Some(enough), None));
    assert!(!resolve_buffered_read(true, entry, Some(enough - 1), None));
    assert!(!resolve_buffered_read(true, entry, None, None));
    // Linux auto stays default-off pending btrfs + ext4 end-to-end qualification.
    assert!(!resolve_buffered_read(false, entry, Some(enough), None));
}

fn store_with_event(
    cache: &mut KvDisk,
    key: &[u32],
    capture: Capture,
    roles: Vec<ObjectRole>,
    parts: &[Vec<u8>],
    chunk_bytes: usize,
) -> (u64, u64) {
    let spec = WriteSpec {
        tokens: key.to_vec(),
        capture,
        object_bytes: parts.iter().map(|part| part.len() as u64).collect(),
        object_roles: roles,
        reused_objects: Vec::new(),
    };
    let job = cache.begin_write(spec).expect("begin_write must succeed");
    let flat: Vec<u8> = parts.concat();
    for chunk in flat.chunks(chunk_bytes) {
        let mut chunk = chunk.to_vec();
        loop {
            match cache.push(&job, chunk) {
                Push::Sent => break,
                Push::Full(back) => {
                    chunk = back;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Push::Dead => panic!("the writer stopped"),
            }
        }
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        for event in cache.poll() {
            match event {
                WriteEvent::Done {
                    id,
                    bytes,
                    written_bytes,
                    ..
                } if id == job.id() => return (bytes, written_bytes),
                WriteEvent::Failed { id, reason } if id == job.id() => {
                    panic!("save failed unexpectedly: {reason}")
                }
                _ => {}
            }
        }
        assert!(Instant::now() < deadline, "timed out waiting for save");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn read_parts_back(cache: &mut KvDisk, key: &[u32], lens: &[u64]) -> Vec<Vec<u8>> {
    let mut prompt = key.to_vec();
    prompt.push(999_999);
    let cand = cache.lookup(&prompt).expect("entry must exist");
    let mut got: Vec<Vec<u8>> = lens.iter().map(|&n| vec![0u8; n as usize]).collect();
    cache
        .read(&cand, &prompt, lens, &mut |obj, off, data| {
            got[obj][off as usize..off as usize + data.len()].copy_from_slice(data);
            Ok(())
        })
        .expect("read must succeed");
    got
}

#[test]
fn verified_live_dedup_skips_disk_write_sync_and_preserves_bytes() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = dir.path().join("kv");
        let (mut cache, _) = KvDisk::open(&root_dir, 128 << 20, &load("79")).unwrap();
        // Object 0 (> 1 MiB) exercises `WriteVerifyPool::hash_and_crc`; object 1 models a striped
        // `ObjectRole::Pages` payload that callers do not pass through `reused_objects`.
        let obj0: Vec<u8> = (0..1_200_000usize)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 9)) as u8)
            .collect();
        let obj1: Vec<u8> = (0..16_384usize)
            .map(|i| (i.wrapping_mul(17) ^ 0x5A) as u8)
            .collect();
        let parts = vec![obj0.clone(), obj1.clone()];
        let lens: Vec<u64> = parts.iter().map(|p| p.len() as u64).collect();
        let roles = vec![
            ObjectRole::FixedState { kind: "deltanet" },
            ObjectRole::Pages,
        ];
        let payload_total = (obj0.len() + obj1.len()) as u64;

        let k1 = tokens(9_000, 1);
        let (bytes1, written1) = store_with_event(
            &mut cache,
            &k1,
            Capture::Periodic,
            roles.clone(),
            &parts,
            payload_total as usize,
        );
        assert_eq!(written1, bytes1);

        // Single-chunk zero-copy save with different tokens and identical bytes: 0 B object write,
        // 0 objects/ sync barriers, and empty staging/.
        let obj_sync_before = cache.shared.root.objects_sync_count();
        let k2 = tokens(9_100, 1);
        let (bytes2, written2) = store_with_event(
            &mut cache,
            &k2,
            Capture::Periodic,
            roles.clone(),
            &parts,
            payload_total as usize,
        );
        let manifest2 = bytes2 - payload_total;
        assert_eq!(written2, manifest2);
        assert_eq!(cache.shared.root.objects_sync_count(), obj_sync_before);
        assert_eq!(
            std::fs::read_dir(root_dir.join("staging")).unwrap().count(),
            0
        );
        assert_eq!(read_parts_back(&mut cache, &k2, &lens), parts);

        // Multi-chunk straddling save (split inside both objects) also dedups with 0 B written.
        let obj_sync_before = cache.shared.root.objects_sync_count();
        let k3 = tokens(9_200, 1);
        let (bytes3, written3) = store_with_event(
            &mut cache,
            &k3,
            Capture::Periodic,
            roles.clone(),
            &parts,
            300_003,
        );
        let manifest3 = bytes3 - payload_total;
        assert_eq!(written3, manifest3);
        assert_eq!(cache.shared.root.objects_sync_count(), obj_sync_before);
        assert_eq!(read_parts_back(&mut cache, &k3, &lens), parts);

        // Mixed hit + miss: object 0 dedups while object 1 is new -> only object 1 hits SSD.
        let obj1_new = vec![0xC3u8; obj1.len()];
        let mixed = vec![obj0, obj1_new];
        let obj_sync_before = cache.shared.root.objects_sync_count();
        let k4 = tokens(9_300, 1);
        let (bytes4, written4) = store_with_event(
            &mut cache,
            &k4,
            Capture::Periodic,
            roles,
            &mixed,
            payload_total as usize,
        );
        let manifest4 = bytes4 - payload_total;
        assert_eq!(written4, obj1.len() as u64 + manifest4);
        assert_eq!(cache.shared.root.objects_sync_count() - obj_sync_before, 1);
        assert_eq!(read_parts_back(&mut cache, &k4, &lens), mixed);
    });
}

#[test]
fn verified_live_miss_after_external_delete_repairs_and_rebuilds() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = dir.path().join("kv");
        let (mut cache, _) = KvDisk::open(&root_dir, 64 << 20, &load("80")).unwrap();
        let parts = vec![vec![0x42u8; 8_192], vec![0x99u8; 4_096]];
        let lens: Vec<u64> = parts.iter().map(|p| p.len() as u64).collect();
        let k1 = tokens(9_400, 1);
        store_with_event(
            &mut cache,
            &k1,
            Capture::Periodic,
            roles_of(2),
            &parts,
            12_288,
        );

        // Delete object 0 externally while `KvDisk` remains open with `verified_live` populated.
        let obj0_id = cache.shared.lock().records[0].objects[0].0;
        std::fs::remove_file(cache.shared.root.object_path(&obj0_id)).unwrap();

        let obj_sync_before = cache.shared.root.objects_sync_count();
        let k2 = tokens(9_500, 1);
        let (bytes2, written2) = store_with_event(
            &mut cache,
            &k2,
            Capture::Periodic,
            roles_of(2),
            &parts,
            12_288,
        );
        let manifest2 = bytes2 - 12_288;
        assert_eq!(written2, 8_192 + manifest2);
        assert_eq!(cache.shared.root.objects_sync_count() - obj_sync_before, 1);
        assert_eq!(read_parts_back(&mut cache, &k2, &lens), parts);
    });
}

#[test]
fn touch_entry_cooldown_skips_repeated_inode_writes() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("kv"), 64 << 20, &load("81")).unwrap();
        let parts = vec![vec![0x11u8; 4_096]];
        let lens = vec![4_096u64];
        let k1 = tokens(9_600, 1);
        store_with_event(
            &mut cache,
            &k1,
            Capture::Periodic,
            roles_of(1),
            &parts,
            4_096,
        );

        let before = cache.shared.root.touch_entry_count();
        for _ in 0..3 {
            assert_eq!(read_parts_back(&mut cache, &k1, &lens), parts);
        }
        let dup_spec = WriteSpec {
            tokens: k1.clone(),
            capture: Capture::Periodic,
            object_bytes: lens.clone(),
            object_roles: roles_of(1),
            reused_objects: Vec::new(),
        };
        assert!(matches!(
            cache.begin_write(dup_spec),
            Err(WriteSkip::Present)
        ));
        assert_eq!(cache.shared.root.touch_entry_count(), before);

        // Once the cooldown expires, the next read refreshes mtime exactly once.
        {
            let mut state = cache.shared.lock();
            state.records[0].last_disk_touch =
                Instant::now() - TOUCH_COOLDOWN - Duration::from_secs(1);
        }
        assert_eq!(read_parts_back(&mut cache, &k1, &lens), parts);
        assert_eq!(cache.shared.root.touch_entry_count() - before, 1);
        assert_eq!(read_parts_back(&mut cache, &k1, &lens), parts);
        assert_eq!(cache.shared.root.touch_entry_count() - before, 1);
    });
}

#[test]
fn aborted_writer_with_sibling_dedup_still_syncs_objects() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("kv"), 64 << 20, &load("82")).unwrap();
        let parts = vec![vec![0x5Au8; 8_192]];
        let lens = vec![8_192u64];
        let enqueue =
            |cache: &mut KvDisk, tx: &mpsc::SyncSender<Command>, id: u64, toks: Vec<u32>| {
                let spec = WriteSpec {
                    tokens: toks,
                    capture: Capture::Periodic,
                    object_bytes: lens.clone(),
                    object_roles: roles_of(1),
                    reused_objects: Vec::new(),
                };
                let need = spec.new_payload_bytes() + 4_096 + 12 * spec.tokens.len() as u64;
                let (namespace, identity) = {
                    let mut state = cache.shared.lock();
                    state.reserved += need;
                    cache.shared.scope_pair(&state, None)
                };
                tx.send(Command::Begin {
                    id,
                    spec: Box::new(spec),
                    need,
                    namespace,
                    identity: Box::new(identity),
                    reused_pinned: Vec::new(),
                    reservation: None,
                })
                .unwrap();
                let bytes = parts[0].clone();
                let len = bytes.len();
                tx.send(Command::Data {
                    id,
                    bytes,
                    len,
                    recycle_gen: 0,
                })
                .unwrap();
            };

        let (tx, rx) = mpsc::sync_channel::<Command>(16);
        let (ev_tx, ev_rx) = mpsc::channel::<WriteEvent>();
        let k2 = tokens(9_800, 1);
        enqueue(&mut cache, &tx, 1, tokens(9_700, 1));
        enqueue(&mut cache, &tx, 2, k2.clone());
        tx.send(Command::Abort { id: 1 }).unwrap();
        tx.send(Command::Stop).unwrap();

        let obj_sync_before = cache.shared.root.objects_sync_count();
        writer_loop(&cache.shared, &rx, &ev_tx);
        assert_eq!(cache.shared.root.objects_sync_count() - obj_sync_before, 1);
        assert!(!cache.shared.lock().objects_dirty);
        let events: Vec<WriteEvent> = ev_rx.try_iter().collect();
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], WriteEvent::Done { id: 2, .. }));
        assert_eq!(read_parts_back(&mut cache, &k2, &lens), parts);

        // Once synced, a subsequent pure-dedup save skips `sync_objects()` cleanly.
        let obj_sync_after = cache.shared.root.objects_sync_count();
        let k3 = tokens(9_900, 1);
        let (bytes3, written3) = store_with_event(
            &mut cache,
            &k3,
            Capture::Periodic,
            roles_of(1),
            &parts,
            8_192,
        );
        assert_eq!(written3, bytes3 - 8_192);
        assert_eq!(cache.shared.root.objects_sync_count(), obj_sync_after);
    });
}

/// Measures end-to-end striped `32 x 8 MiB` (`256 MiB`) `KvDisk` cold write, Slice BV verified-live
/// dedup save, parallel `read_into_slice` (warm handle and reopened), sink `cache.read`, and
/// post-reopen dedup save. Run explicitly with `--release -- --ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "a measurement, not a check"]
fn striped_read_and_dedup_probe() {
    const STRIPES: usize = 32;
    let stripe = CHUNK_BYTES;
    let total = STRIPES * stripe;
    let dir = tempfile::tempdir().unwrap();
    let root_dir = dir.path().join("kv");
    let (mut cache, _) = KvDisk::open(&root_dir, 2 << 30, &load("striped-probe")).unwrap();
    let env_buf = std::env::var(KV_DISK_BUFFERED_READ_VAR).unwrap_or_else(|_| "<unset>".into());
    let allow_buf = resolve_buffered_read_for_entry(total as u64).unwrap();
    eprintln!(
        "config: stripes={STRIPES}x{}MiB total={}MiB finish_max={} read_max={} base_rings={} env_buf={env_buf} allow_buf={allow_buf}",
        stripe >> 20,
        total >> 20,
        cache.shared.finish_max_workers,
        cache.shared.read_max_workers.load(Ordering::Relaxed),
        cache.rings.len(),
    );

    let parts: Vec<Vec<u8>> = (0..STRIPES)
        .map(|s| {
            let mut v = vec![0u8; stripe];
            let seed = (s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
            for (i, w) in v.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let x = seed.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                *w = (x ^ (x >> 30)).to_le_bytes();
            }
            v
        })
        .collect();
    let lens: Vec<u64> = vec![stripe as u64; STRIPES];
    let roles = vec![ObjectRole::Pages; STRIPES];
    let layout = SlabLayout {
        objects: (0..STRIPES)
            .map(|s| {
                vec![slab::Run {
                    slab: s * stripe,
                    bytes: stripe,
                }]
            })
            .collect(),
        roles: roles.clone(),
    };

    let push_parts = |cache: &mut KvDisk, key: &[u32]| -> (u64, u64, u64, f64, f64) {
        let sync0 = cache.shared.root.objects_sync_count();
        let t = Instant::now();
        let spec = WriteSpec {
            tokens: key.to_vec(),
            capture: Capture::Periodic,
            object_bytes: lens.clone(),
            object_roles: roles.clone(),
            reused_objects: Vec::new(),
        };
        let job = cache.begin_write(spec).expect("begin_write must succeed");
        for part in &parts {
            let mut chunk = part.clone();
            loop {
                match cache.push(&job, chunk) {
                    Push::Sent => break,
                    Push::Full(back) => {
                        chunk = back;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Push::Dead => panic!("the writer stopped"),
                }
            }
        }
        let enqueue_ms = t.elapsed().as_secs_f64() * 1e3;
        let deadline = Instant::now() + Duration::from_secs(120);
        let (bytes, written) = loop {
            let mut found = None;
            for event in cache.poll() {
                match event {
                    WriteEvent::Done {
                        id,
                        bytes,
                        written_bytes,
                        ..
                    } if id == job.id() => {
                        found = Some((bytes, written_bytes));
                        break;
                    }
                    WriteEvent::Failed { id, reason } if id == job.id() => {
                        panic!("save failed: {reason}");
                    }
                    _ => {}
                }
            }
            if let Some(pair) = found {
                break pair;
            }
            assert!(Instant::now() < deadline, "timed out waiting for save");
            std::thread::sleep(Duration::from_millis(1));
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let sync_delta = cache.shared.root.objects_sync_count() - sync0;
        (bytes, written, sync_delta, enqueue_ms, ms)
    };

    let k1 = tokens(11_000, 1);
    let (b1, w1, s1, enq1, ms1) = push_parts(&mut cache, &k1);
    eprintln!(
        "cold_write: {ms1:.3} ms (enqueue={enq1:.3} ms, {:.2} MB/s) bytes={b1} written={w1} obj_sync={s1}",
        total as f64 / 1e3 / ms1
    );
    assert_eq!(w1, b1, "cold write must persist every stripe and manifest");
    assert_eq!(s1, 1, "cold write must sync objects dir exactly once");

    let k2 = tokens(11_100, 1);
    let (b2, w2, s2, enq2, ms2) = push_parts(&mut cache, &k2);
    let m2 = b2 - total as u64;
    eprintln!(
        "dup_write_live: {ms2:.3} ms (enqueue={enq2:.3} ms, {:.2} MB/s) bytes={b2} written={w2} manifest={m2} obj_sync={s2}",
        total as f64 / 1e3 / ms2
    );
    assert_eq!(w2, m2, "live duplicate save must write only manifest");
    assert_eq!(s2, 0, "live duplicate save must skip sync_objects");

    let prompt = extended(&k2, 3);
    let cand = cache.lookup(&prompt).expect("entry must exist");
    let mut dst = vec![0u8; total];
    for round in 0..4 {
        let t = Instant::now();
        let stats = cache
            .read_into_slice(&cand, &prompt, &layout, &mut dst)
            .expect("read_into_slice must succeed");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if round == 0 {
            for (s, part) in parts.iter().enumerate() {
                assert_eq!(&dst[s * stripe..(s + 1) * stripe], part.as_slice());
            }
        }
        eprintln!(
            "read_into_slice warm {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
            stats.bytes as f64 / 1e3 / ms,
            stats.ms,
            stats.rings_used
        );
    }

    for round in 0..3 {
        let t = Instant::now();
        let got = fetch(&mut cache, &prompt, &lens)
            .expect("entry must exist")
            .expect("fetch must succeed");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if round == 0 {
            assert_eq!(got.len(), STRIPES);
        }
        eprintln!(
            "fetch_sink warm {round}: {ms:.3} ms ({:.2} MB/s)",
            total as f64 / 1e3 / ms
        );
    }

    drop(cache);
    let (mut cache, _) = KvDisk::open(&root_dir, 2 << 30, &load("striped-probe")).unwrap();
    let allow_buf_reopen = resolve_buffered_read_for_entry(total as u64).unwrap();
    eprintln!(
        "reopen: finish_max={} read_max={} allow_buf={allow_buf_reopen}",
        cache.shared.finish_max_workers,
        cache.shared.read_max_workers.load(Ordering::Relaxed)
    );
    let cand = cache.lookup(&prompt).expect("reopened entry must exist");
    dst.fill(0);
    for round in 0..3 {
        let t = Instant::now();
        let stats = cache
            .read_into_slice(&cand, &prompt, &layout, &mut dst)
            .expect("reopened read_into_slice must succeed");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if round == 0 {
            for (s, part) in parts.iter().enumerate() {
                assert_eq!(&dst[s * stripe..(s + 1) * stripe], part.as_slice());
            }
        }
        eprintln!(
            "read_into_slice reopen {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
            stats.bytes as f64 / 1e3 / ms,
            stats.ms,
            stats.rings_used
        );
        if round == 2 {
            cache.record_observed_read_bps(
                stats.bytes as f64 / (ms / 1e3),
                None,
                None,
                stats.bytes,
                0,
                false,
            );
        }
    }
    let post_max = cache.shared.read_max_workers.load(Ordering::Relaxed);
    let post_eff = read_worker_cap_for_mode(
        cfg!(target_vendor = "apple"),
        cache.shared.is_btrfs,
        allow_buf_reopen,
        post_max,
    );
    eprintln!("post_calibration: read_max={post_max} effective_max={post_eff}");
    for round in 0..3 {
        let t = Instant::now();
        let stats = cache
            .read_into_slice(&cand, &prompt, &layout, &mut dst)
            .expect("post-calibration read_into_slice must succeed");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "read_into_slice post_cal {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
            stats.bytes as f64 / 1e3 / ms,
            stats.ms,
            stats.rings_used
        );
    }

    let k3 = tokens(11_200, 1);
    let (b3, w3, s3, enq3, ms3) = push_parts(&mut cache, &k3);
    let m3 = b3 - total as u64;
    eprintln!(
        "dup_write_post_reopen: {ms3:.3} ms (enqueue={enq3:.3} ms, {:.2} MB/s) bytes={b3} written={w3} manifest={m3} obj_sync={s3}",
        total as f64 / 1e3 / ms3
    );
    assert_eq!(
        w3, m3,
        "post-reopen verified read must populate verified_live for dedup"
    );
    assert_eq!(s3, 0, "post-reopen duplicate save must skip sync_objects");
    let p3 = extended(&k3, 3);
    let c3 = cache.lookup(&p3).expect("k3 entry must exist");
    dst.fill(0);
    cache
        .read_into_slice(&c3, &p3, &layout, &mut dst)
        .expect("k3 read_into_slice must succeed");
    for (s, part) in parts.iter().enumerate() {
        assert_eq!(&dst[s * stripe..(s + 1) * stripe], part.as_slice());
    }
}

/// Compares legacy chunked `read_into` scatter against direct parallel `read_into_targets` across
/// 32 separate 8 MiB plane buffers (256 MiB total).
#[test]
#[ignore = "a measurement, not a check"]
fn read_into_targets_vs_chunked_probe() {
    const STRIPES: usize = 32;
    let stripe = CHUNK_BYTES;
    let dir = tempfile::tempdir().unwrap();
    let root_dir = dir.path().join("kv-targets-probe");
    let (mut cache, _) = KvDisk::open(&root_dir, 2 << 30, &load("targets-probe")).unwrap();
    let parts: Vec<Vec<u8>> = (0..STRIPES)
        .map(|s| {
            let mut v = vec![0u8; stripe];
            let seed = (s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
            for (i, w) in v.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let x = seed.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                *w = (x ^ (x >> 30)).to_le_bytes();
            }
            v
        })
        .collect();
    let lens: Vec<u64> = vec![stripe as u64; STRIPES];
    let roles = vec![ObjectRole::Pages; STRIPES];
    let layout = SlabLayout {
        objects: (0..STRIPES)
            .map(|s| {
                vec![slab::Run {
                    slab: s * stripe,
                    bytes: stripe,
                }]
            })
            .collect(),
        roles: roles.clone(),
    };
    let key = tokens(12_000, 1);
    let job = cache
        .begin_write(WriteSpec {
            tokens: key.clone(),
            capture: Capture::Tip,
            object_bytes: lens.clone(),
            object_roles: roles,
            reused_objects: Vec::new(),
        })
        .unwrap();
    for part in &parts {
        let mut chunk = part.clone();
        loop {
            match cache.push(&job, chunk) {
                Push::Sent => break,
                Push::Full(back) => {
                    chunk = back;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Push::Dead => panic!("writer stopped"),
            }
        }
    }
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if cache
            .poll()
            .into_iter()
            .any(|ev| matches!(ev, WriteEvent::Done { id, .. } if id == job.id()))
        {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for save");
        std::thread::sleep(Duration::from_millis(1));
    }
    let prompt = extended(&key, 3);
    let cand = cache.lookup(&prompt).expect("entry must exist");
    let obj_bytes = layout.object_bytes();
    let mut planes: Vec<Vec<u8>> = (0..STRIPES).map(|_| vec![0u8; stripe]).collect();
    for round in 0..4 {
        let t = Instant::now();
        let stats = cache
            .read(&cand, &prompt, &obj_bytes, &mut |obj, off, bytes| {
                planes[obj][off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .expect("chunked read must succeed");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if round == 0 {
            for (s, part) in parts.iter().enumerate() {
                assert_eq!(&planes[s], part);
            }
        }
        eprintln!(
            "chunked read_into warm {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
            stats.bytes as f64 / 1e3 / ms,
            stats.ms,
            stats.rings_used
        );
    }
    for round in 0..4 {
        for p in &mut planes {
            p.fill(0);
        }
        let mut targets: Vec<SlabTarget<'_>> = planes
            .iter_mut()
            .enumerate()
            .map(|(s, p)| (s * stripe, p.as_mut_slice()))
            .collect();
        let t = Instant::now();
        let stats = cache
            .read_into_targets(&cand, &prompt, &layout, &mut targets)
            .expect("read_into_targets must succeed");
        drop(targets);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if round == 0 {
            for (s, part) in parts.iter().enumerate() {
                assert_eq!(&planes[s], part);
            }
        }
        eprintln!(
            "direct read_into_targets warm {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
            stats.bytes as f64 / 1e3 / ms,
            stats.ms,
            stats.rings_used
        );
    }
}

#[test]
fn parallel_finish_pool_hash_dedup_handles_intra_save_dups_mixed_and_repair() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = dir.path().join("kv");
        let (mut cache, _) = KvDisk::open(&root_dir, 128 << 20, &load("80")).unwrap();
        let mk = |tag: u8| -> Vec<u8> {
            (0..65_536usize)
                .map(|i| (i.wrapping_mul(37) ^ (i >> 7)) as u8 ^ tag)
                .collect()
        };
        let a = mk(0x11);
        let b = mk(0x22);
        let c = mk(0x33);
        let d = mk(0x44);
        let e = mk(0x55);
        let parts1 = vec![
            a.clone(),
            a.clone(),
            b.clone(),
            c.clone(),
            b.clone(),
            d.clone(),
        ];
        let lens: Vec<u64> = parts1.iter().map(|p| p.len() as u64).collect();
        let roles = vec![ObjectRole::Pages; parts1.len()];
        let unique1 = 4 * 65_536u64;
        let unique3 = 5 * 65_536u64;

        // 1. Six-object save with intra-save duplicates (`[A, A, B, C, B, D]`) dispatches through
        //    `FinishPool` `HashDedupOrWrite`, syncs `objects/` once, and reads back exact bytes.
        let sync0 = cache.shared.root.objects_sync_count();
        let k1 = tokens(12_000, 1);
        let (bytes1, written1) = store_with_event(
            &mut cache,
            &k1,
            Capture::Periodic,
            roles.clone(),
            &parts1,
            65_536,
        );
        assert!(bytes1 > unique1);
        assert_eq!(written1, bytes1);
        assert_eq!(cache.shared.root.objects_sync_count() - sync0, 1);
        assert_eq!(read_parts_back(&mut cache, &k1, &lens), parts1);

        // 2. Pure duplicate save with new tokens skips object writes and `sync_objects()`.
        let sync1 = cache.shared.root.objects_sync_count();
        let k2 = tokens(12_100, 1);
        let (bytes2, written2) = store_with_event(
            &mut cache,
            &k2,
            Capture::Periodic,
            roles.clone(),
            &parts1,
            65_536,
        );
        assert_eq!(written2, bytes2 - unique1);
        assert_eq!(cache.shared.root.objects_sync_count(), sync1);
        assert_eq!(read_parts_back(&mut cache, &k2, &lens), parts1);

        // 3. Mixed hit/miss writes only the new object `E`.
        let mixed = vec![
            a.clone(),
            e.clone(),
            b.clone(),
            c.clone(),
            b.clone(),
            d.clone(),
        ];
        let sync2 = cache.shared.root.objects_sync_count();
        let k3 = tokens(12_200, 1);
        let (bytes3, written3) = store_with_event(
            &mut cache,
            &k3,
            Capture::Periodic,
            roles.clone(),
            &mixed,
            65_536,
        );
        assert_eq!(written3, 65_536 + (bytes3 - unique3));
        assert_eq!(cache.shared.root.objects_sync_count() - sync2, 1);
        assert_eq!(read_parts_back(&mut cache, &k3, &lens), mixed);

        // 4. External removal of `E` triggers miss -> rewrite -> `objects_dirty` -> `sync_objects`.
        let sha_e = crate::digest::sha256_bytes(&e);
        std::fs::remove_file(cache.shared.root.object_path(&H64::from_digest(sha_e))).unwrap();
        let sync3 = cache.shared.root.objects_sync_count();
        let k4 = tokens(12_300, 1);
        let (bytes4, written4) =
            store_with_event(&mut cache, &k4, Capture::Periodic, roles, &mixed, 65_536);
        assert_eq!(written4, 65_536 + (bytes4 - unique3));
        assert_eq!(cache.shared.root.objects_sync_count() - sync3, 1);
        assert_eq!(read_parts_back(&mut cache, &k4, &lens), mixed);
    });
}

#[test]
fn dynamic_read_worker_limit_upgrades_and_degrades_with_observed_read_bps() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let (cache, _) = KvDisk::open(&dir.path().join("kv"), 128 << 20, &load("81")).unwrap();
        let expected_high = read_worker_limit(
            cfg!(target_vendor = "apple"),
            cache.shared.is_btrfs,
            Some(FAST_NVME_READ_FLOOR_BPS + 500_000_000.0),
        );
        let expected_low = read_worker_limit(
            cfg!(target_vendor = "apple"),
            cache.shared.is_btrfs,
            Some(FAST_NVME_READ_FLOOR_BPS - 500_000_000.0),
        );
        // Fast observed restore throughput unlocks the platform ceiling immediately without reopen.
        cache.record_observed_read_bps(
            FAST_NVME_READ_FLOOR_BPS + 500_000_000.0,
            None,
            None,
            256 << 20,
            0,
            false,
        );
        assert_eq!(
            cache.shared.read_max_workers.load(Ordering::Relaxed),
            expected_high
        );
        // Throughput below the floor pulls non-btrfs/non-Apple drives back to `READ_WORKERS`.
        cache.record_observed_read_bps(
            FAST_NVME_READ_FLOOR_BPS - 500_000_000.0,
            None,
            None,
            256 << 20,
            0,
            false,
        );
        assert_eq!(
            cache.shared.read_max_workers.load(Ordering::Relaxed),
            expected_low
        );
        // Runtime degradation forces `effective_bps = None` even when the caller passes a high rate.
        cache.record_observed_read_bps(
            FAST_NVME_READ_FLOOR_BPS + 1_000_000_000.0,
            None,
            None,
            256 << 20,
            0,
            false,
        );
        assert_eq!(
            cache.shared.read_max_workers.load(Ordering::Relaxed),
            expected_high
        );
        cache.set_runtime_degraded(true);
        cache.record_observed_read_bps(
            FAST_NVME_READ_FLOOR_BPS + 1_000_000_000.0,
            None,
            None,
            256 << 20,
            1,
            false,
        );
        assert_eq!(
            cache.shared.read_max_workers.load(Ordering::Relaxed),
            read_worker_limit(cfg!(target_vendor = "apple"), cache.shared.is_btrfs, None)
        );
        // Non-btrfs Linux O_DIRECT stays capped at READ_WORKERS; buffered RWF_NOWAIT, btrfs, and Apple expand.
        assert_eq!(
            read_worker_cap_for_mode(false, false, false, FAST_NVME_MAX_READ_WORKERS),
            READ_WORKERS
        );
        assert_eq!(
            read_worker_cap_for_mode(false, false, true, FAST_NVME_MAX_READ_WORKERS),
            FAST_NVME_MAX_READ_WORKERS
        );
        assert_eq!(
            read_worker_cap_for_mode(false, true, false, FAST_NVME_MAX_READ_WORKERS),
            FAST_NVME_MAX_READ_WORKERS
        );
        assert_eq!(
            read_worker_cap_for_mode(true, false, false, APPLE_MAX_READ_WORKERS),
            APPLE_MAX_READ_WORKERS
        );
    });
}

#[test]
fn direct_buffered_read_verifies_payload_and_rejects_corruption_and_cancel() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let root_dir = dir.path().join("kv");
        let (mut cache, _) = KvDisk::open(&root_dir, 128 << 20, &load("82")).unwrap();
        let len = (1 << 20) + 123_457usize;
        let payload: Vec<u8> = (0..len).map(|i| ((i * 31) ^ (i >> 7)) as u8).collect();
        let key = tokens(12_000, 1);
        store_with_event(
            &mut cache,
            &key,
            Capture::Periodic,
            vec![ObjectRole::Pages],
            std::slice::from_ref(&payload),
            len,
        );
        let cand = cache.lookup(&extended(&key, 3)).expect("entry must exist");
        let manifest = cache.shared.root.read_entry(&cand.sha).unwrap();
        let dep = manifest.dependencies[0].clone();

        let mut dst = vec![0u8; len];
        let hit = disk_store::read_object_verified_direct_buffered(
            &cache.shared.root,
            &dep,
            &mut dst,
            || false,
        )
        .expect("direct buffered read must succeed");
        #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
        assert!(hit, "non-Linux direct buffered read must always populate");
        if hit {
            assert_eq!(dst, payload);
        }

        let err = disk_store::read_object_verified_direct_buffered(
            &cache.shared.root,
            &dep,
            &mut dst,
            || true,
        )
        .expect_err("cancelled read must stop");
        assert!(matches!(err, DiskMiss::Refused(_)));

        let obj_path = cache.shared.root.object_path(&dep.id);
        let mut bytes = std::fs::read(&obj_path).unwrap();
        bytes[len / 2] ^= 0x55;
        std::fs::write(&obj_path, &bytes).unwrap();
        let corrupt_res = disk_store::read_object_verified_direct_buffered(
            &cache.shared.root,
            &dep,
            &mut dst,
            || false,
        );
        #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
        assert!(
            matches!(corrupt_res, Err(DiskMiss::Corrupt(_))),
            "corrupted object must fail verification: {corrupt_res:?}"
        );
        #[cfg(all(target_os = "linux", not(target_os = "android")))]
        assert!(
            matches!(corrupt_res, Err(DiskMiss::Corrupt(_)) | Ok(false)),
            "unexpected result on corrupted object: {corrupt_res:?}"
        );
    });
}

#[cfg(unix)]
#[test]
fn warm_crc_live_stamp_guards_fallback_and_catches_bit_flip() {
    with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("kv"), 8 << 30, &load("w")).unwrap();
        let len = (1 << 20) + 65_537usize;
        let payload: Vec<u8> = (0..len).map(|i| ((i * 29) ^ (i >> 6)) as u8).collect();
        let key = tokens(13_000, 1);
        store_with_event(
            &mut cache,
            &key,
            Capture::Periodic,
            vec![ObjectRole::Pages],
            std::slice::from_ref(&payload),
            len,
        );
        let cand = cache.lookup(&extended(&key, 3)).expect("entry must exist");
        let manifest = cache.shared.root.read_entry(&cand.sha).unwrap();
        let dep = manifest.dependencies[0].clone();
        let mut dst = vec![0u8; len];

        let first = disk_store::read_object_verified_direct_buffered_with_stamp(
            &cache.shared.root,
            &dep,
            &mut dst,
            None,
            || false,
        )
        .unwrap();
        let Some(first_res) = first else {
            return; // Linux cold miss fallback path.
        };
        assert!(!first_res.crc_only);
        assert_eq!(dst, payload);

        let second = disk_store::read_object_verified_direct_buffered_with_stamp(
            &cache.shared.root,
            &dep,
            &mut dst,
            Some(first_res.stamp),
            || false,
        )
        .unwrap()
        .expect("matching stamp must succeed");
        assert!(second.crc_only);
        assert_eq!(dst, payload);

        // Matching live stamp passes try_dedup_verified_live; same-size external replacement must
        // invalidate both verified_live and verified_live_stamps with zero extra syscalls.
        let crc = disk_store::crc32c(&payload);
        {
            let mut state = cache.shared.lock();
            state.verified_live.insert(dep.id.0);
            state.verified_live_stamps.insert(dep.id.0, first_res.stamp);
        }
        assert!(try_dedup_verified_live(&cache.shared, dep.id.0, crc, len as u64).is_some());
        {
            let mut state = cache.shared.lock();
            cache.shared.release_pinned_objects(&mut state, &[dep.id]);
        }

        // Replace object file (new inode, identical bytes): must fall back to full SHA-256 and
        // reject verified-live dedup until re-verified.
        let obj_path = cache.shared.root.object_path(&dep.id);
        let tmp_path = dir.path().join("swap.bin");
        std::fs::write(&tmp_path, &payload).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        std::fs::rename(&tmp_path, &obj_path).unwrap();
        assert!(try_dedup_verified_live(&cache.shared, dep.id.0, crc, len as u64).is_none());
        {
            let state = cache.shared.lock();
            assert!(!state.verified_live.contains(&dep.id.0));
            assert!(!state.verified_live_stamps.contains_key(&dep.id.0));
        }
        let replaced = disk_store::read_object_verified_direct_buffered_with_stamp(
            &cache.shared.root,
            &dep,
            &mut dst,
            Some(first_res.stamp),
            || false,
        )
        .unwrap();
        if let Some(rep_res) = replaced {
            assert!(!rep_res.crc_only, "inode change must re-run full SHA-256");
            assert_eq!(dst, payload);
            // Flip 1 byte in-place and pass the post-write stamp so crc_only=true is exercised.
            let mut flipped = payload.clone();
            flipped[len / 3] ^= 0x40;
            std::fs::write(&obj_path, &flipped).unwrap();
            let post_write_stamp = disk_store::file_stamp(&std::fs::metadata(&obj_path).unwrap());
            let err = disk_store::read_object_verified_direct_buffered_with_stamp(
                &cache.shared.root,
                &dep,
                &mut dst,
                Some(post_write_stamp),
                || false,
            );
            assert!(
                matches!(err, Err(DiskMiss::Corrupt(_)) | Ok(None)),
                "corrupted object must fail verification: {err:?}"
            );
        }
    });

    // Namespace-scoped write-chunk recycle pool: same-namespace pointer reuse, cap at
    // WRITE_RECYCLE_MAX_BUFS, and strict invalidation across namespace/tenant switches.
    let mut pool = WriteChunkRecyclePool::default();
    let g1 = pool.prepare_namespace([1u8; 32]);
    assert_ne!(g1, 0);
    let buf_a = alloc_zeroed_bytes("test write chunk a", CHUNK_BYTES).unwrap();
    let ptr_a = buf_a.as_ptr();
    pool.push(g1, buf_a);
    let popped = pool.pop(g1).expect("same namespace must reuse chunk");
    assert_eq!(popped.as_ptr(), ptr_a);
    pool.push(g1, popped);
    let g2 = pool.prepare_namespace([2u8; 32]);
    assert_ne!(g2, g1);
    assert!(pool.pop(g2).is_none(), "namespace change must clear pool");
    let stale = alloc_zeroed_bytes("test stale chunk", CHUNK_BYTES).unwrap();
    pool.push(g1, stale);
    assert!(pool.pop(g2).is_none(), "stale generation must be dropped");
    for _ in 0..=WRITE_RECYCLE_MAX_BUFS {
        let b = alloc_zeroed_bytes("test cap chunk", CHUNK_BYTES).unwrap();
        pool.push(g2, b);
    }
    assert_eq!(pool.free.len(), WRITE_RECYCLE_MAX_BUFS);
}

#[cfg(unix)]
#[test]
#[ignore = "release benchmark probe for KvDisk w=12 vs w=14 and full vs warm CRC32C-only"]
fn striped_crc_live_and_w14_probe() {
    let env_w = std::env::var("FIFI_KV_DISK_READ_WORKERS").unwrap_or_else(|_| "<unset>".into());
    let env_crc = std::env::var(KV_DISK_WARM_CRC_ONLY_VAR).unwrap_or_else(|_| "<unset>".into());
    for &stripes in &[32usize, 64usize] {
        let stripe = CHUNK_BYTES;
        let total = stripes * stripe;
        let total_mb = total as f64 / 1_000_000.0;
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("kv"), 8 << 30, &load("w")).unwrap();
        let parts: Vec<Vec<u8>> = (0..stripes)
            .map(|i| vec![(i as u8).wrapping_mul(37).wrapping_add(5); stripe])
            .collect();
        let roles = vec![ObjectRole::Pages; stripes];
        let key = tokens(1_500 + stripes, 1);
        store_with_event(&mut cache, &key, Capture::Periodic, roles, &parts, total);
        let cand = cache.lookup(&extended(&key, 3)).expect("entry");
        let shape = object_per_part(&parts.iter().map(Vec::len).collect::<Vec<_>>());
        let mut dst = vec![0u8; total];
        // Prime page cache and live stamp map on read 0.
        let r0 = cache
            .read_into_slice(&cand, &extended(&key, 3), &shape, &mut dst)
            .expect("prime");
        assert_eq!(dst[0], 5);
        let mut best_ms = f64::MAX;
        let mut rings = r0.rings_used;
        for _ in 0..5 {
            let t = Instant::now();
            let st = cache
                .read_into_slice(&cand, &extended(&key, 3), &shape, &mut dst)
                .expect("read");
            let ms = t.elapsed().as_secs_f64() * 1_000.0;
            if ms < best_ms {
                best_ms = ms;
                rings = st.rings_used;
            }
        }
        println!(
            "stripes={stripes:2} w={env_w} crc_only={env_crc}: best={best_ms:6.3} ms ({:8.2} MB/s) rings={rings}",
            total_mb / (best_ms / 1_000.0)
        );
    }
}

#[cfg(unix)]
#[test]
fn write_path_populates_verified_live_stamps_and_guards_first_restore() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let (cache, _) = KvDisk::open(&dir.path().join("kv"), 64 << 20, &load("ws")).unwrap();

    // Exercise both writer finish helpers directly (pool worker path and inline path).
    let payload_a: Vec<u8> = (0..(64 * 1024))
        .map(|i| ((i * 29 + 7) & 0xff) as u8)
        .collect();
    let mut wa = cache.shared.root.begin_object().unwrap();
    wa.write(&payload_a).unwrap();
    let (dep_a, wrote_a) = finish_and_record_writer(&cache.shared, wa).unwrap();
    assert!(wrote_a);

    let payload_b: Vec<u8> = (0..(64 * 1024))
        .map(|i| ((i * 37 + 13) & 0xff) as u8)
        .collect();
    let mut wb = cache.shared.root.begin_object().unwrap();
    wb.write(&payload_b).unwrap();
    let (dep_b, wrote_b, stamp_b) = wb
        .finish_batched_status_stamped(&cache.shared.root)
        .unwrap();
    assert!(wrote_b);
    assert!(stamp_b.is_some());
    let mut installed = [None];
    let mut newly_pinned = Vec::new();
    let mut written_bytes = 0u64;
    record_installed(
        &cache.shared,
        &mut installed,
        &mut newly_pinned,
        &mut written_bytes,
        0,
        (dep_b.clone(), wrote_b),
        stamp_b,
    );

    let (live_stamp_a, live_stamp_b) = {
        let state = cache.shared.lock();
        (
            state.verified_live_stamps.get(&dep_a.id.0).copied(),
            state.verified_live_stamps.get(&dep_b.id.0).copied(),
        )
    };
    let stamp_a = live_stamp_a.expect("finish_and_record_writer must record stamp");
    let _ = live_stamp_b.expect("record_installed must record stamp");

    // First warm read using the write-time stamp must take the crc_only fast path where the kernel
    // serves a resident `NOWAIT` read. tmpfs returns `EOPNOTSUPP`, and there the reader declines.
    let mut dst = vec![0xA5u8; payload_a.len()];
    let fast_path = direct_fast_path_here(&cache.shared.root, &dep_a);
    let first_read = disk_store::read_object_verified_direct_buffered_with_stamp(
        &cache.shared.root,
        &dep_a,
        &mut dst,
        Some(stamp_a),
        || false,
    )
    .unwrap();
    assert_eq!(
        first_read.is_some(),
        fast_path,
        "the reader declines only on a residency miss or a refused NOWAIT read"
    );
    if let Some(first_read) = first_read {
        assert!(first_read.crc_only);
        assert_eq!(dst, payload_a);
    } else {
        assert!(dst.iter().all(|&b| b == 0xA5));
    }

    // Same-size external replacement must fail try_dedup_verified_live and clear both maps.
    let obj_path = cache.shared.root.object_path(&dep_a.id);
    let tmp_path = dir.path().join("swap-write-stamp.bin");
    let mut bad = payload_a.clone();
    bad[17] ^= 0x55;
    std::fs::write(&tmp_path, &bad).unwrap();
    std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::fs::rename(&tmp_path, &obj_path).unwrap();
    let crc_a = disk_store::crc32c(&payload_a);
    assert!(
        try_dedup_verified_live(&cache.shared, dep_a.id.0, crc_a, payload_a.len() as u64).is_none()
    );
    {
        let mut state = cache.shared.lock();
        assert!(!state.verified_live.contains(&dep_a.id.0));
        assert!(!state.verified_live_stamps.contains_key(&dep_a.id.0));
        cache
            .shared
            .release_pinned_objects(&mut state, &[dep_a.id, dep_b.id]);
    }

    // Clearing stale stamp on wrote_new=true with stamp=None.
    {
        let mut state = cache.shared.lock();
        state
            .verified_live_stamps
            .insert(dep_b.id.0, stamp_b.unwrap());
        record_verified_object_state(&mut state, &dep_b, true, None);
        assert!(!state.verified_live_stamps.contains_key(&dep_b.id.0));
        cache.shared.release_pinned_objects(&mut state, &[dep_b.id]);
    }

    // Dedup hit (wrote_new=false) and corrupt-repair rename arm both return valid stamps.
    let payload_c: Vec<u8> = (0..(64 * 1024))
        .map(|i| ((i * 41 + 19) & 0xff) as u8)
        .collect();
    let mut wc1 = cache.shared.root.begin_object().unwrap();
    wc1.write(&payload_c).unwrap();
    let (dep_c, wrote_c1, stamp_c1) = wc1
        .finish_batched_status_stamped(&cache.shared.root)
        .unwrap();
    assert!(wrote_c1);
    let stamp_c1 = stamp_c1.expect("new install must return stamp");

    let mut wc2 = cache.shared.root.begin_object().unwrap();
    wc2.write(&payload_c).unwrap();
    let (dep_c2, wrote_c2, stamp_c2) = wc2
        .finish_batched_status_stamped(&cache.shared.root)
        .unwrap();
    assert!(!wrote_c2);
    assert_eq!(dep_c2.id, dep_c.id);
    assert_eq!(stamp_c2, Some(stamp_c1));
    {
        let mut state = cache.shared.lock();
        record_verified_object_state(&mut state, &dep_c2, false, stamp_c2);
        assert_eq!(
            state.verified_live_stamps.get(&dep_c.id.0).copied(),
            Some(stamp_c1)
        );
    }

    let obj_path_c = cache.shared.root.object_path(&dep_c.id);
    let repair_tmp = dir.path().join("corrupt-before-repair.bin");
    let mut corrupt_c = payload_c.clone();
    corrupt_c[31] ^= 0xaa;
    std::fs::write(&repair_tmp, &corrupt_c).unwrap();
    std::fs::set_permissions(&repair_tmp, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::fs::rename(&repair_tmp, &obj_path_c).unwrap();

    let mut wc3 = cache.shared.root.begin_object().unwrap();
    wc3.write(&payload_c).unwrap();
    let (dep_c3, wrote_c3, stamp_c3) = wc3
        .finish_batched_status_stamped(&cache.shared.root)
        .unwrap();
    assert!(wrote_c3);
    assert_eq!(dep_c3.id, dep_c.id);
    let stamp_c3 = stamp_c3.expect("corrupt repair must return refreshed stamp");
    let mut repaired = vec![0xA5u8; payload_c.len()];
    let repair_read = disk_store::read_object_verified_direct_buffered_with_stamp(
        &cache.shared.root,
        &dep_c3,
        &mut repaired,
        Some(stamp_c3),
        || false,
    )
    .unwrap();
    assert_eq!(
        repair_read.is_some(),
        direct_fast_path_here(&cache.shared.root, &dep_c3),
        "the reader declines only on a residency miss or a refused NOWAIT read"
    );
    if let Some(repair_read) = repair_read {
        assert!(repair_read.crc_only);
        assert_eq!(repaired, payload_c);
    } else {
        assert!(repaired.iter().all(|&b| b == 0xA5));
    }
    {
        let mut state = cache.shared.lock();
        record_verified_object_state(&mut state, &dep_c3, true, Some(stamp_c3));
        assert_eq!(
            state.verified_live_stamps.get(&dep_c.id.0).copied(),
            Some(stamp_c3)
        );
        cache
            .shared
            .release_pinned_objects(&mut state, &[dep_c.id, dep_c.id]);
    }
}

#[test]
fn tenant_scoped_entries_report_as_scoped_not_foreign_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("scoped_open_kv");
    let key = tokens(1_500, 17);
    let parts = objects(3);
    let part_shape = shape(&parts);
    let prompt = extended(&key, 8);

    // 1. Same load writes one tenant-scoped entry; a distinct load writes one foreign entry.
    {
        let (mut cache, _) = KvDisk::open(
            &root,
            1 << 30,
            &load("w").with_tenant_scope("tenant:default"),
        )
        .unwrap();
        store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    }
    {
        let (mut cache, _) = KvDisk::open(&root, 1 << 30, &load("other-model")).unwrap();
        store(&mut cache, &tokens(1_500, 29), Capture::Tip, &objects(5)).unwrap();
    }

    // 2. Unscoped reopen counts tenant-scoped entry under `scoped` while keeping lookup isolated.
    {
        let (mut cache, report) = KvDisk::open(&root, 1 << 30, &load("w")).unwrap();
        assert_eq!(
            (report.entries, report.scoped, report.legacy, report.foreign),
            (0, 1, 0, 1)
        );
        assert!(cache.lookup(&prompt).is_none());
        let candidate = cache
            .lookup_in_scope(&prompt, Some("tenant:default"))
            .expect("scoped lookup hits tenant:default entry");
        let mut got: Vec<Vec<u8>> = part_shape
            .iter()
            .map(|&len| vec![0; len as usize])
            .collect();
        cache
            .read(&candidate, &prompt, &part_shape, &mut |obj, off, bytes| {
                got[obj][off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(got, parts);
    }

    // 3. Cross-tenant reopen isolates lookup and still distinguishes same-load scope vs foreign.
    {
        let (cache, report) =
            KvDisk::open(&root, 1 << 30, &load("w").with_tenant_scope("tenant:beta")).unwrap();
        assert_eq!(
            (report.entries, report.scoped, report.legacy, report.foreign),
            (0, 1, 0, 1)
        );
        assert!(cache.lookup(&prompt).is_none());
    }

    // 4. Matching-tenant reopen counts its own entry under `entries`.
    {
        let (cache, report) = KvDisk::open(
            &root,
            1 << 30,
            &load("w").with_tenant_scope("tenant:default"),
        )
        .unwrap();
        assert_eq!(
            (report.entries, report.scoped, report.legacy, report.foreign),
            (1, 0, 0, 1)
        );
        assert!(cache.lookup(&prompt).is_some());
    }

    // 5. Compatible legacy tenant-scoped entry classifies as `scoped` only when legacy matches.
    let legacy_dir = dir.path().join("legacy_scoped_kv");
    let current = load("w-leg");
    let legacy = LoadIdentity {
        numeric_path: "steps-legacy-fp16".into(),
        ..current.clone()
    };
    {
        let (mut cache, _) = KvDisk::open(
            &legacy_dir,
            1 << 30,
            &legacy.with_tenant_scope("tenant:default"),
        )
        .unwrap();
        store(&mut cache, &key, Capture::Tip, &parts).unwrap();
    }
    let (_, without_legacy) = KvDisk::open(&legacy_dir, 1 << 30, &current).unwrap();
    assert_eq!(
        (
            without_legacy.entries,
            without_legacy.scoped,
            without_legacy.legacy,
            without_legacy.foreign
        ),
        (0, 0, 0, 1)
    );
    let (_, with_legacy) =
        KvDisk::open_with_legacy(&legacy_dir, 1 << 30, &current, Some(&legacy)).unwrap();
    assert_eq!(
        (
            with_legacy.entries,
            with_legacy.scoped,
            with_legacy.legacy,
            with_legacy.foreign
        ),
        (0, 1, 0, 0)
    );
}

#[test]
fn open_with_legacy_reports_same_scope_legacy_before_scoped() {
    let dir = tempfile::tempdir().unwrap();
    let key_same = tokens(1_500, 31);
    let key_other = tokens(1_500, 41);
    let key_foreign = tokens(1_500, 53);
    let parts = objects(3);
    let current = load("w-leg-prio");
    let legacy = LoadIdentity {
        numeric_path: "steps-legacy-fp16".into(),
        ..current.clone()
    };

    // Case 1: tenant-scoped legacy entry matches `legacy` before `scoped` classification.
    let scoped_root = dir.path().join("legacy_prio_scoped");
    {
        let (mut cache, _) = KvDisk::open(
            &scoped_root,
            1 << 30,
            &legacy.with_tenant_scope("tenant:default"),
        )
        .unwrap();
        store(&mut cache, &key_same, Capture::Tip, &parts).unwrap();
    }
    {
        let (mut cache, _) = KvDisk::open(
            &scoped_root,
            1 << 30,
            &legacy.with_tenant_scope("tenant:other"),
        )
        .unwrap();
        store(&mut cache, &key_other, Capture::Tip, &parts).unwrap();
    }
    {
        let (mut cache, _) = KvDisk::open(&scoped_root, 1 << 30, &load("foreign-model")).unwrap();
        store(&mut cache, &key_foreign, Capture::Tip, &parts).unwrap();
    }
    {
        let (cache, report) = KvDisk::open_with_legacy(
            &scoped_root,
            1 << 30,
            &current.with_tenant_scope("tenant:default"),
            Some(&legacy.with_tenant_scope("tenant:default")),
        )
        .unwrap();
        assert_eq!(
            (report.entries, report.legacy, report.scoped, report.foreign),
            (0, 1, 1, 1)
        );
        assert!(
            cache
                .lookup(&extended(&key_same, 8))
                .is_some_and(|candidate| candidate.legacy)
        );
        assert!(cache.lookup(&extended(&key_other, 8)).is_none());
    }

    // Case 2: unscoped legacy entry classifies as `legacy` with zero scoped or foreign entries.
    let unscoped_root = dir.path().join("legacy_prio_unscoped");
    {
        let (mut cache, _) = KvDisk::open(&unscoped_root, 1 << 30, &legacy).unwrap();
        store(&mut cache, &key_same, Capture::Tip, &parts).unwrap();
    }
    {
        let (cache, report) =
            KvDisk::open_with_legacy(&unscoped_root, 1 << 30, &current, Some(&legacy)).unwrap();
        assert_eq!(
            (report.entries, report.legacy, report.scoped, report.foreign),
            (0, 1, 0, 0)
        );
        assert!(
            cache
                .lookup(&extended(&key_same, 8))
                .is_some_and(|candidate| candidate.legacy)
        );
    }
}
