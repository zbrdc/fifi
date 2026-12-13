//! Qualification path only. One HostLedger directory lock covers every discrete device.
//! Each member is an ordinary strict worker grant. Host bytes belong to the lead only.
use super::*;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod physical;
use PhysicalMemoryDomain::{DiscreteDevice, HostRam};
use ResourceCategory::{ExecutionWorkspace, StagingBuffers};

struct StageDemand {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    key: String,
    bytes: u64,
}

fn refuse(reason: &str) -> EngError {
    EngError::MemoryPlan(format!("worker device set: {reason}"))
}

impl ResourceLedger {
    fn try_reserve_worker_set(
        stages: &[StageDemand],
        pageable: u64,
        pinned: u64,
        pin_limit: u64,
    ) -> Result<Vec<IssuedWorkerGrantGuard>, EngError> {
        let host = pageable
            .checked_add(pinned)
            .ok_or_else(|| refuse("host demand overflow"))?;
        if stages.len() < 2 {
            return Err(refuse("expected at least two devices"));
        }
        let mut bridges: Vec<Arc<HostPhysicalBridge>> = Vec::new();
        for stage in stages {
            let bridge = stage
                .ledger
                .cross_process
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .ok_or_else(|| refuse("detached ledger"))?;
            let pci = stage
                .key
                .strip_prefix("cuda:pci:")
                .and_then(crate::capability::probe::pci_sysfs_address);
            if stage.ledger.topology.is_unified()
                || stage.bytes == 0
                || pci.as_deref() != stage.key.strip_prefix("cuda:pci:")
                || pci.is_none()
                || bridge.device_key() != Some(&stage.key)
                || bridge.pid() != std::process::id()
                || bridges.iter().any(|b| {
                    b.directory() != bridge.directory() || b.device_key() == bridge.device_key()
                })
            {
                return Err(refuse(
                    "expected distinct canonical PCI devices in one directory",
                ));
            }
            bridges.push(bridge);
        }

        let lock = bridges[0].lock_exclusive()?;
        let mut books = Vec::new();
        for (stage, bridge) in stages.iter().zip(&bridges) {
            let book = stage.ledger.lock_book();
            if stage.ledger.cross_process_instance_id() != Some(bridge.instance_id())
                || book.claim_grant.is_some()
                || !book.owners.contains_key(&stage.owner)
                || book.next_grant_id == u64::MAX
            {
                return Err(refuse(
                    "changed bridge, invalid owner or nested worker grant",
                ));
            }
            books.push(book);
        }

        let lead = (bridges[0].instance_id(), books[0].next_grant_id);
        let mut records = Vec::new();
        for (i, stage) in stages.iter().enumerate() {
            let ledger = &stage.ledger;
            let bridge = &bridges[i];
            let book = &books[i];
            let cp = CrossProcessLock::Locked {
                bridge,
                guard: &lock,
            };
            let check = |domain, category, bytes| {
                ledger
                    .check_headroom_with_cp_locked(cp, book, stage.owner, domain, category, bytes)
                    .map_err(|e| refuse(&format!("{}: {e}", stage.key)))
            };
            check(DiscreteDevice, ExecutionWorkspace, stage.bytes)?;
            let mut state = ledger.local_physical_state_locked(book);
            if i == 0 {
                check(HostRam, StagingBuffers, host)?;
                let available = bridge.snapshot_peers_locked(&lock)?.headroom_for_self(
                    bridge.instance_id(),
                    bridge.device_key(),
                    &state,
                    None,
                    CrossProcessPool::PinnedHost,
                    pin_limit,
                    0,
                    0,
                );
                if pinned > available {
                    return Err(refuse("insufficient shared pin headroom"));
                }
                state.pinned_host_bytes += pinned;
            }
            let bytes = [stage.bytes, if i == 0 { host } else { 0 }, 0, 0];
            for (credit, amount) in state.outstanding_credits.iter_mut().zip(bytes) {
                *credit = credit
                    .checked_add(amount)
                    .ok_or_else(|| refuse("credit overflow"))?;
            }
            state.issued_grants.push(IssuedGrantSpec {
                grant_id: book.next_grant_id,
                device_key: Some(stage.key.clone()),
                strict_ceiling: true,
                authorized_bytes: bytes,
                parent_backed_bytes: bytes,
                device_set: Some((
                    lead.0,
                    lead.1,
                    stages.len(),
                    if i == 0 { pinned } else { 0 },
                )),
                ..Default::default()
            });
            records.push(state);
        }

        // No capacity refusal can reach a write. Readers take the same flock. On an I/O
        // error restore all earlier records from the still-unchanged books under that lock.
        for (i, bridge) in bridges.iter().enumerate() {
            if let Err(err) = bridge.publish_state_locked(&lock, &records[i]) {
                let mut failures = Vec::new();
                for j in 0..i {
                    let old = stages[j].ledger.local_physical_state_locked(&books[j]);
                    if let Err(e) = bridges[j].publish_state_locked(&lock, &old) {
                        failures.push(e.describe());
                    }
                }
                if !failures.is_empty() {
                    return Err(refuse(&format!("{err:?}; rollback failed: {failures:?}")));
                }
                return Err(err);
            }
        }

        let _publishing: Vec<_> = stages
            .iter()
            .zip(&books)
            .map(|(s, b)| s.ledger.publish_guard(b))
            .collect();
        let mut grants = Vec::new();
        for (i, stage) in stages.iter().enumerate() {
            let ledger = &stage.ledger;
            let book = &mut books[i];
            let spec = records[i].issued_grants.pop().unwrap();
            let mut backing = vec![ledger.reserve_credits_locked(
                book,
                stage.owner,
                DiscreteDevice,
                ExecutionWorkspace,
                stage.bytes,
            )];
            if i == 0 && host > 0 {
                backing.push(ledger.reserve_credits_locked(
                    book,
                    stage.owner,
                    HostRam,
                    StagingBuffers,
                    host,
                ));
            }
            book.next_grant_id += 1;
            grants.push(IssuedWorkerGrantGuard {
                ledger: Arc::clone(ledger),
                grant_id: spec.grant_id,
                parent_instance_id: bridges[i].instance_id(),
                directory: bridges[i].directory().into(),
                device_key: spec.device_key.clone(),
                strict_ceiling: true,
                commitment_version: 1,
                category_commitments: Mutex::new(
                    backing
                        .iter()
                        .map(|r| CategoryCommitment {
                            domain: r.domain(),
                            category: r.category(),
                            requirement_bytes: r.reserved_bytes(),
                            outstanding_credit_bytes: 0,
                        })
                        .collect(),
                ),
                settled_sequence: AtomicU64::new(0),
                settled_allocation_generation: AtomicU64::new(0),
                reservation_version: AtomicU64::new(0),
                authorized_bytes: Mutex::new(spec.authorized_bytes),
                unified_accel_authorized: AtomicU64::new(0),
                backed_reservations: Mutex::new(backing),
                active: AtomicBool::new(true),
            });
            book.issued_grants.insert(spec.grant_id, spec);
        }
        Ok(grants)
    }

    // Verify the entire set against one live snapshot, not two individually valid grants.
    fn check_worker_set(specs: &[WorkerGrantSpec], keys: &[String]) -> Result<u64, EngError> {
        if specs.len() < 2 || specs.len() != keys.len() {
            return Err(refuse("incomplete grant set"));
        }
        let lead = &specs[0];
        let reader = HostPhysicalBridge::new(
            lead.directory.clone(),
            std::process::id(),
            None,
            CrossProcessTopologyKind::Discrete,
        );
        let lock = reader.lock_exclusive()?;
        let snapshot = reader.snapshot_peers_locked(&lock)?;
        let mut pinned = 0;
        for (i, spec) in specs.iter().enumerate() {
            if spec.directory != lead.directory
                || spec.parent_pid != lead.parent_pid
                || spec.device_key.as_ref() != Some(&keys[i])
                || keys[..i].contains(&keys[i])
                || !spec.strict_ceiling
                || spec.unified_accel_authorized != 0
            {
                return Err(refuse("grant identity mismatch"));
            }
            let issued = snapshot
                .peers
                .iter()
                .find(|p| {
                    p.instance_id == spec.parent_instance_id
                        && p.pid == spec.parent_pid
                        && p.device_key == spec.device_key
                })
                .and_then(|p| {
                    p.state
                        .issued_grants
                        .iter()
                        .find(|g| g.grant_id == spec.grant_id)
                })
                .ok_or_else(|| refuse("missing parent"))?;
            let Some((parent, grant, count, pin)) = issued.device_set else {
                return Err(refuse("scalar grant"));
            };
            if (parent, grant, count) != (lead.parent_instance_id, lead.grant_id, specs.len())
                || !issued.strict_ceiling
                || issued.authorized_bytes != spec.authorized_bytes
                || issued.device_key != spec.device_key
                || issued.parent_backed_bytes != spec.authorized_bytes
                || pin > spec.authorized_bytes[1]
                || (i != 0 && spec.authorized_bytes[1] != 0)
            {
                return Err(refuse("grant set or amount mismatch"));
            }
            pinned += pin;
        }
        Ok(pinned)
    }
}

fn stage(dir: &std::path::Path, key: &str, capacity: u64, bytes: u64, host: u64) -> StageDemand {
    let ledger = Arc::new(ResourceLedger::discrete(capacity, host));
    ledger
        .attach_host_ledger(dir.into(), Some(key.into()), None)
        .unwrap();
    let owner = ledger.register_owner(ResourceOwnerKind::Engine, "grant parent");
    StageDemand {
        ledger,
        owner,
        key: key.into(),
        bytes,
    }
}

#[test]
fn device_set_admission_is_indivisible() {
    let dir = tempfile::tempdir().unwrap();
    let mut stages = [
        stage(dir.path(), "cuda:pci:0000:01:00.0", 100, 10, 32),
        stage(dir.path(), "cuda:pci:0000:02:00.0", 30, 31, 32),
    ];
    let keys = stages.each_ref().map(|s| s.key.clone());
    let before = || {
        let mut records = BTreeMap::new();
        for file in std::fs::read_dir(dir.path()).unwrap() {
            let file = file.unwrap();
            if file.file_name().to_string_lossy().contains(".phys.") {
                records.insert(file.file_name(), std::fs::read(file.path()).unwrap());
            }
        }
        records
    };
    let empty = before();
    for (a, b, page, pin) in [
        (10, 31, 1, 4),
        (101, 1, 1, 4),
        (10, 30, 29, 4),
        (10, 30, 1, 5),
        (10, 30, u64::MAX, 1),
    ] {
        stages[0].bytes = a;
        stages[1].bytes = b;
        assert!(ResourceLedger::try_reserve_worker_set(&stages, page, pin, 4).is_err());
        assert_eq!(before(), empty);
        for s in &stages {
            assert_eq!(s.ledger.lock_book().next_grant_id, 1);
            assert_eq!(s.ledger.domain_headroom(HostRam), 32);
        }
    }
    stages[1].bytes = 10;
    let issue = || ResourceLedger::try_reserve_worker_set(&stages, 3, 3, 5);
    let grants = issue().unwrap();
    let specs: Vec<_> = grants
        .iter()
        .map(IssuedWorkerGrantGuard::worker_grant_spec)
        .collect();
    assert_eq!(ResourceLedger::check_worker_set(&specs, &keys).unwrap(), 3);
    let mut bad = specs.clone();
    bad[1].authorized_bytes[0] += 1;
    assert!(ResourceLedger::check_worker_set(&bad, &keys).is_err());
    assert!(ResourceLedger::check_worker_set(&specs, &[keys[1].clone(), keys[0].clone()]).is_err());
    assert_eq!(stages[0].ledger.domain_headroom(DiscreteDevice), 90);
    assert_eq!(stages[1].ledger.domain_headroom(DiscreteDevice), 20);
    assert_eq!(stages[1].ledger.domain_headroom(HostRam), 26);
    assert!(issue().unwrap_err().describe().contains("pin headroom"));
    let other = ResourceLedger::try_reserve_worker_set(&stages, 3, 2, 5).unwrap();
    bad[1] = other[1].worker_grant_spec();
    assert!(ResourceLedger::check_worker_set(&bad, &keys).is_err());
    drop(other);
    drop(grants);
    assert_eq!(before(), empty);
    assert!(ResourceLedger::check_worker_set(&specs, &keys).is_err());
    drop(issue().unwrap());

    // Race a different manager taking the same physical pools in reverse order.
    let rival = [
        stage(dir.path(), &keys[1], 30, 21, 32),
        stage(dir.path(), &keys[0], 100, 10, 32),
    ];
    let start = std::sync::Barrier::new(2);
    let compete = |set: &[StageDemand]| {
        start.wait();
        ResourceLedger::try_reserve_worker_set(set, 1, 1, 5)
    };
    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| compete(&stages));
        let b = compete(&rival);
        (a.join().unwrap(), b)
    });
    assert_ne!(a.is_ok(), b.is_ok());
    assert_eq!(stages[0].ledger.domain_headroom(DiscreteDevice), 90);
    assert_eq!(
        rival[0].ledger.domain_headroom(DiscreteDevice),
        if a.is_ok() { 20 } else { 9 }
    );
    assert_eq!(rival[1].ledger.domain_headroom(HostRam), 30);
    drop((a, b));
    assert_eq!(rival[0].ledger.domain_headroom(DiscreteDevice), 30);
    assert_eq!(rival[1].ledger.domain_headroom(DiscreteDevice), 100);
    assert_eq!(rival[1].ledger.domain_headroom(HostRam), 32);
}
