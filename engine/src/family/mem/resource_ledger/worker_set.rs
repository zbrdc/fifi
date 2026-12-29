//! One HostLedger directory lock covers every discrete device.
//! Each member is an ordinary strict worker grant. Host bytes belong to the lead only.
use super::*;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod backing;

use PhysicalMemoryDomain::{DiscreteDevice, HostRam};
use ResourceCategory::{ExecutionWorkspace, StagingBuffers};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use backing::WorkerBacking;

/// Use only grant metadata, never guards or ledger Arcs: the observation must
/// not keep either parent publication alive beyond its worker.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) fn assert_pair_records(pair: &[WorkerGrantSpec], pid: u32, live: bool) {
    let [lead, other] = pair else {
        panic!("expected two grants")
    };
    assert_eq!(lead.directory, other.directory);
    assert_ne!(lead.device_key, other.device_key);
    assert_ne!(lead.parent_instance_id, other.parent_instance_id);
    let reader = HostPhysicalBridge::new(
        lead.directory.clone(),
        std::process::id(),
        None,
        CrossProcessTopologyKind::Discrete,
    );
    let lock = reader.lock_exclusive().unwrap();
    let snapshot = reader.snapshot_peers_locked(&lock).unwrap();
    for (index, spec) in pair.iter().enumerate() {
        let id = (spec.parent_instance_id, spec.grant_id);
        let mut issued = snapshot
            .peers
            .iter()
            .filter(|p| p.instance_id == id.0)
            .flat_map(|p| p.state.issued_grants.iter().map(move |g| (p, g)))
            .filter(|(_, g)| g.grant_id == id.1);
        let mut claims = snapshot
            .peers
            .iter()
            .filter(|p| p.state.claim_grant == Some(id));
        if live {
            let (parent, grant) = issued.next().expect("missing resident grant");
            let worker = claims.next().expect("missing resident claim");
            let member = grant.device_set.expect("missing device set");
            assert_eq!(parent.pid, spec.parent_pid);
            assert_eq!(worker.pid, pid);
            assert_eq!(parent.device_key, spec.device_key);
            assert_eq!(grant.device_key, spec.device_key);
            assert_eq!(worker.device_key, spec.device_key);
            assert_eq!(grant.authorized_bytes, spec.authorized_bytes);
            assert_eq!(
                (member.lead_instance, member.lead_grant),
                (lead.parent_instance_id, lead.grant_id)
            );
            assert_eq!((member.index, member.count), (index, pair.len()));
            assert_eq!(member.worker_pid, (index == 0).then_some(pid));
        }
        assert!(
            issued.next().is_none(),
            "duplicate or unreleased grant {id:?}"
        );
        assert!(
            claims.next().is_none(),
            "duplicate or unreleased claim {id:?}"
        );
    }
}

/// Fresh observation supplied by the supervisor under the publication lock.
/// `free` includes the cgroup clamp, before deducting floor and promises.
pub(crate) struct HostSample {
    pub(crate) total: u64,
    pub(crate) free: u64,
    pub(crate) reserve: u64,
}

#[cfg(test)]
impl HostSample {
    pub(crate) fn empty(total: u64) -> Self {
        Self {
            total,
            free: total,
            reserve: 0,
        }
    }
}

pub(crate) struct StageDemand {
    pub(crate) ledger: Arc<ResourceLedger>,
    pub(crate) owner: ResourceOwnerId,
    pub(crate) key: String,
    pub(crate) bytes: u64,
    pub(crate) free_floor: u64,
}

#[derive(Debug)]
pub(super) struct ClaimedMember {
    pub(super) free_floor: u64,
    #[cfg(feature = "native-cuda")]
    pub(super) payload: Arc<str>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    state_owner: ResourceOwnerId,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    staging_owner: ResourceOwnerId,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    position: (usize, usize),
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    load_owner: ResourceOwnerId,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    host_lead: Option<Arc<ResourceLedger>>,
}

/// A single parent observation, in planned stage order. Free is driver-reported,
/// never reconstructed from total minus used (driver reserves are not spendable).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DeviceSample {
    pub(crate) key: String,
    pub(crate) total: u64,
    pub(crate) free: u64,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct StartupBacking<'a> {
    pub(crate) key: &'a str,
    pub(crate) device: u64,
    pub(crate) floor: u64,
    pub(crate) pin: u64,
}

struct WorkerDevice {
    total: u64,
    free: u64,
}

fn refuse(reason: &str) -> EngError {
    EngError::MemoryPlan(format!("worker device set: {reason}"))
}

impl IssuedWorkerGrantGuard {
    /// Hold the directory lock through spawn: the child cannot claim until the
    /// lead record names its PID. Inherited payloads cannot authorize descendants.
    pub(crate) fn bind_worker_set(
        &self,
        count: usize,
        spawn: impl FnOnce() -> Result<u32, String>,
    ) -> Result<(), String> {
        self.ledger.with_cross_process_book_lock(|cp, book| {
            let CrossProcessLock::Locked { bridge, .. } = cp else {
                return Err("worker set requires a locked parent".into());
            };
            let member = book
                .issued_grants
                .get_mut(&self.grant_id)
                .and_then(|g| g.device_set.as_mut())
                .ok_or("missing lead grant")?;
            if bridge.instance_id() != self.parent_instance_id
                || member.index != 0
                || member.count != count
                || member.worker_pid.is_some()
            {
                return Err("invalid or already bound worker set".into());
            }
            member.worker_pid = Some(spawn()?);
            self.ledger
                .publish_cross_process_locked(cp, book)
                .map_err(|e| e.describe())
        })
    }
}

impl ResourceLedger {
    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_worker_set_arc(
        contexts: &[crate::kernels::cuda::CudaContext],
    ) -> Result<Option<Arc<Self>>, EngError> {
        if !HostLedger::worker_grant_raw()?.is_some_and(|s| s.trim_start().starts_with('[')) {
            // A removed or replaced environment must not downgrade a claimed device.
            if let Some(cache) = SHARED_DEVICE_LEDGERS.get() {
                for ctx in contexts {
                    let key = ctx.physical_device_key();
                    let existing = cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&key)
                        .and_then(Weak::upgrade);
                    if existing.is_some_and(|ledger| ledger.lock_book().worker_set.is_some()) {
                        return Err(refuse("missing or replaced worker set payload"));
                    }
                }
            }
            return Ok(None);
        }
        let [context] = contexts else {
            return Err(EngError::MemoryPlan(
                "worker set cannot use an aggregate CUDA ledger".into(),
            ));
        };
        let key = context.physical_device_key();
        let (ledger, _) = Self::shared_or_insert_for_device(&key, || {
            Err(EngError::MemoryPlan(
                "CUDA worker set must be claimed before loading".into(),
            ))
        })?;
        ledger.check_stepper_worker_grant(&key)?;
        Ok(Some(ledger))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn cuda_staging_member(
        ctx: &crate::kernels::cuda::CudaContext,
        index: usize,
        count: usize,
    ) -> Result<Option<(Arc<Self>, ResourceOwnerId)>, EngError> {
        let Some(ledger) = Self::cuda_worker_set_arc(std::slice::from_ref(ctx))? else {
            return Ok(None);
        };
        let owner = ledger
            .lock_book()
            .worker_set
            .as_ref()
            .filter(|member| member.position == (index, count))
            .ok_or_else(|| refuse("incomplete or misordered CUDA worker set"))?
            .staging_owner;
        Ok(Some((ledger, owner)))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn reserve_worker_state(
        self: &Arc<Self>,
        bytes: u64,
    ) -> Result<LedgerReservation, EngError> {
        let owner = self
            .lock_book()
            .worker_set
            .as_ref()
            .ok_or_else(|| refuse("missing state owner"))?
            .state_owner;
        self.try_reserve(owner, DiscreteDevice, ResourceCategory::GlobalKv, bytes)
            .map_err(|e| refuse(&format!("resident state: {e}")))
    }

    /// Attaches a synthetic worker-set load owner for CUDA unit tests.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn attach_worker_set_load_owner_for_test(self: &Arc<Self>) {
        let state_owner = self.register_owner(ResourceOwnerKind::PagedKv, "test state");
        let staging_owner = self.register_owner(ResourceOwnerKind::Staging, "test staging");
        let load_owner = self.register_owner(ResourceOwnerKind::Engine, "test CUDA load");
        let mut book = self.lock_book();
        assert!(book.worker_set.is_none(), "worker_set already attached");
        book.worker_set = Some(ClaimedMember {
            free_floor: 0,
            payload: Arc::from("[]"),
            state_owner,
            staging_owner,
            position: (0, 1),
            load_owner,
            host_lead: None,
        });
    }

    #[cfg(test)]
    pub(crate) fn try_reserve_worker_set(
        stages: &[StageDemand],
        pageable: u64,
        pinned: u64,
        pin_limit: u64,
    ) -> Result<Vec<IssuedWorkerGrantGuard>, EngError> {
        Self::reserve_sampled_worker_set(
            stages,
            pageable,
            pinned,
            pin_limit,
            || Ok(HostSample::empty(stages[0].ledger.domain_capacity(HostRam))),
            || {
                Ok(stages
                    .iter()
                    .map(|stage| {
                        let total = stage.ledger.domain_capacity(DiscreteDevice);
                        DeviceSample {
                            key: stage.key.clone(),
                            total,
                            free: total,
                        }
                    })
                    .collect())
            },
        )
    }

    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn reserve_sampled_worker_set(
        stages: &[StageDemand],
        pageable: u64,
        pinned: u64,
        pin_limit: u64,
        sample_host: impl FnOnce() -> Result<HostSample, EngError>,
        sample: impl FnOnce() -> Result<Vec<DeviceSample>, EngError>,
    ) -> Result<Vec<IssuedWorkerGrantGuard>, EngError> {
        let host = pageable
            .checked_add(pinned)
            .ok_or_else(|| refuse("host demand overflow"))?;
        let bridges = collect_worker_set_bridges(stages)?;

        let lock = bridges[0].lock_exclusive()?;
        // Sample all cards under the same lock as peer reconciliation. Otherwise a
        // credit becoming backed could conceal external usage in a stale reading.
        let devices = sample()?;
        validate_device_samples(stages, &devices)?;
        // Read RAM last, after the potentially slow device probe and before
        // taking any book lock. A peer cannot publish a credit-to-backing
        // transition between this observation and our peer reconciliation.
        let ram = sample_host()?;
        if ram.free > ram.total || ram.total != stages[0].ledger.domain_capacity(HostRam) {
            return Err(refuse("missing or changed host memory sample"));
        }
        let mut books = lock_worker_set_books(stages, &bridges)?;

        let ctx = SampledReserveCtx {
            devices: &devices,
            ram,
            host,
            pinned,
            pin_limit,
            lead: (bridges[0].instance_id(), books[0].next_grant_id),
        };
        let mut records = plan_worker_set_records(stages, &bridges, &books, &lock, &ctx)?;
        publish_worker_set_records(stages, &bridges, &books, &lock, &records)?;
        Ok(issue_worker_set_grants(
            stages,
            &bridges,
            &mut books,
            &mut records,
            host,
        ))
    }

    /// Read both sides under the same directory lock. Only for dedicated startup
    /// parents: exactly one grant per book, no unrelated parent allocations.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn verify_worker_startup(
        grants: &[IssuedWorkerGrantGuard],
        child: u32,
        stages: &[StartupBacking<'_>],
    ) -> Result<(), EngError> {
        if grants.len() < 2 || grants.len() != stages.len() || child == 0 {
            return Err(refuse("incomplete worker startup"));
        }
        let lead = &grants[0];
        let reader = HostPhysicalBridge::new(
            lead.directory.clone(),
            std::process::id(),
            None,
            CrossProcessTopologyKind::Discrete,
        );
        let lock = reader.lock_exclusive()?;
        let snapshot = reader.snapshot_peers_locked(&lock)?;
        let ctx = StartupCheckCtx {
            lead,
            snapshot: &snapshot,
            child,
            count: stages.len(),
        };
        for (index, (grant, stage)) in grants.iter().zip(stages).enumerate() {
            verify_single_startup_stage(&ctx, stages, index, grant, stage)?;
        }
        Ok(())
    }

    /// Resolve physical identities from the actual contexts, not logical ordinals.
    /// Install all keys together so later CUDA loads and steppers reuse the same books.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn claim_cuda_worker_set(
        contexts: &[crate::kernels::cuda::CudaContext],
        host_capacity: u64,
    ) -> Result<(Vec<Arc<Self>>, u64), EngError> {
        let raw =
            HostLedger::worker_grant_raw()?.ok_or_else(|| refuse("missing worker payload"))?;
        if HostLedger::env_override() == Some(false) {
            return Err(refuse("cross-process accounting disabled"));
        }
        let mut keys = Vec::with_capacity(contexts.len());
        for ctx in contexts {
            if ctx.is_integrated()? {
                return Err(refuse("expected discrete CUDA devices"));
            }
            keys.push(ctx.physical_device_key());
        }
        let dispatch = crate::kernels::cuda::CudaContext::worker_claim_dispatch()?;
        let (ledgers, pin) = Self::claim_worker_set(&raw, &keys, host_capacity, |i| {
            let info = contexts[i].memory_info()?;
            Ok(WorkerDevice {
                total: info.total as u64,
                free: info.free as u64,
            })
        })?;
        drop(dispatch);
        let mut cache = SHARED_DEVICE_LEDGERS
            .get_or_init(|| Mutex::new(BTreeMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if keys
            .iter()
            .any(|key| cache.get(key).is_some_and(|w| w.strong_count() > 0))
        {
            return Err(refuse("device already has a shared ledger"));
        }
        for (key, ledger) in keys.into_iter().zip(&ledgers) {
            cache.insert(key, Arc::downgrade(ledger));
        }
        Ok((ledgers, pin))
    }

    /// Claim all stages under the issuing directory lock. No caller-supplied shared
    /// ledger is mutated on error, and no stage escapes before the last write.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "serving still refuses unqualified multi-device plans"
        )
    )]
    fn claim_worker_set(
        raw: &str,
        keys: &[String],
        host_capacity: u64,
        sample: impl FnMut(usize) -> Result<WorkerDevice, EngError>,
    ) -> Result<(Vec<Arc<Self>>, u64), EngError> {
        let specs: Vec<WorkerGrantSpec> =
            serde_json::from_str(raw).map_err(|_| refuse("invalid grant array"))?;
        if specs.len() < 2 || specs.len() != keys.len() {
            return Err(refuse("incomplete grant set"));
        }
        let lead = &specs[0];
        if lead.directory.as_os_str().is_empty() || lead.parent_pid == 0 {
            return Err(refuse("missing grant authority"));
        }
        let bridges = build_claim_bridges(lead, keys);
        let lock = bridges[0].lock_exclusive()?;
        // A credit must not become published backing between sampling and reconciliation.
        let devices = (0..keys.len()).map(sample).collect::<Result<Vec<_>, _>>()?;
        let snapshot = bridges[0].snapshot_peers_locked(&lock)?;
        let (floors, pinned) =
            validate_claim_specs(&snapshot, lead, keys, host_capacity, &devices, &specs)?;
        let ledgers = build_claimed_ledgers(
            #[cfg(feature = "native-cuda")]
            raw,
            host_capacity,
            &bridges,
            &snapshot,
            &devices,
            specs,
            &floors,
        )?;
        publish_claimed_ledgers(&bridges, &lock, &ledgers)?;
        Ok((ledgers, pinned))
    }
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
struct SampledReserveCtx<'a> {
    devices: &'a [DeviceSample],
    ram: HostSample,
    host: u64,
    pinned: u64,
    pin_limit: u64,
    lead: (u64, u64),
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn collect_worker_set_bridges(
    stages: &[StageDemand],
) -> Result<Vec<Arc<HostPhysicalBridge>>, EngError> {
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
    Ok(bridges)
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn validate_device_samples(
    stages: &[StageDemand],
    devices: &[DeviceSample],
) -> Result<(), EngError> {
    if devices.len() != stages.len()
        || devices.iter().zip(stages).any(|(d, s)| {
            d.key != s.key
                || d.total == 0
                || d.free > d.total
                || d.total != s.ledger.domain_capacity(DiscreteDevice)
        })
    {
        return Err(refuse("missing or changed physical device sample"));
    }
    Ok(())
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn lock_worker_set_books<'a>(
    stages: &'a [StageDemand],
    bridges: &[Arc<HostPhysicalBridge>],
) -> Result<Vec<MutexGuard<'a, ReservationBook>>, EngError> {
    let mut books = Vec::new();
    for (stage, bridge) in stages.iter().zip(bridges) {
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
    Ok(books)
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
struct DomainHeadroomReq {
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
    requested_bytes: u64,
    free: u64,
    total: u64,
    reserve: u64,
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn check_stage_domain_headroom(
    stage: &StageDemand,
    bridge: &HostPhysicalBridge,
    book: &ReservationBook,
    peers: &super::super::host_ledger::CrossProcessSnapshot,
    state: &LocalPhysicalState,
    req: DomainHeadroomReq,
) -> Result<(), EngError> {
    let DomainHeadroomReq {
        domain,
        category,
        requested_bytes,
        free,
        total,
        reserve,
    } = req;
    let available_bytes =
        stage
            .ledger
            .separate_pool_headroom(bridge, book, peers, state, domain, stage.free_floor);
    // Only healthy peer backing can overlap observed usage. Protect
    // promises, quarantine and floors independently of the old book.
    let key = bridge.device_key();
    let pool = if domain == DiscreteDevice {
        CrossProcessPool::DiscreteDevice
    } else {
        CrossProcessPool::HostRam
    };
    let backed = peers
        .initial_backed_for_reconcile(key, pool)
        .saturating_sub(peers.quarantine_total_for_pool(key, pool));
    let live = free.saturating_add(backed).min(total);
    let available_bytes = available_bytes.min(peers.headroom_for_self(
        bridge.instance_id(),
        key,
        state,
        None,
        pool,
        live,
        reserve,
        0,
    ));
    if requested_bytes > available_bytes {
        let err = ResourceReserveError {
            owner: stage.owner,
            domain,
            category,
            requested_bytes,
            available_bytes,
            reason: "insufficient physical domain headroom",
        };
        return Err(refuse(&format!("{}: {err}", stage.key)));
    }
    Ok(())
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn plan_worker_set_records(
    stages: &[StageDemand],
    bridges: &[Arc<HostPhysicalBridge>],
    books: &[MutexGuard<'_, ReservationBook>],
    lock: &super::super::host_ledger::BridgeLockGuard<'_>,
    ctx: &SampledReserveCtx<'_>,
) -> Result<Vec<LocalPhysicalState>, EngError> {
    let mut records = Vec::new();
    for (i, stage) in stages.iter().enumerate() {
        let ledger = &stage.ledger;
        let bridge = &bridges[i];
        let book = &books[i];
        let mut state = ledger.local_physical_state_locked(book);
        let peers = bridge.snapshot_peers_locked(lock)?;
        let dev_reserve = stage
            .free_floor
            .max(peers.device_free_floor(bridge.device_key(), &state));
        check_stage_domain_headroom(
            stage,
            bridge,
            book,
            &peers,
            &state,
            DomainHeadroomReq {
                domain: DiscreteDevice,
                category: ExecutionWorkspace,
                requested_bytes: stage.bytes,
                free: ctx.devices[i].free,
                total: ctx.devices[i].total,
                reserve: dev_reserve,
            },
        )?;
        if i == 0 {
            check_stage_domain_headroom(
                stage,
                bridge,
                book,
                &peers,
                &state,
                DomainHeadroomReq {
                    domain: HostRam,
                    category: StagingBuffers,
                    requested_bytes: ctx.host,
                    free: ctx.ram.free,
                    total: ctx.ram.total,
                    reserve: ctx.ram.reserve,
                },
            )?;
            let available = peers.headroom_for_self(
                bridge.instance_id(),
                bridge.device_key(),
                &state,
                None,
                CrossProcessPool::PinnedHost,
                ctx.pin_limit,
                0,
                0,
            );
            if ctx.pinned > available {
                return Err(refuse("insufficient shared pin headroom"));
            }
            state.pinned_host_bytes += ctx.pinned;
        }
        let bytes = [stage.bytes, if i == 0 { ctx.host } else { 0 }, 0, 0];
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
            device_set: Some(super::super::host_ledger::DeviceSetMember {
                lead_instance: ctx.lead.0,
                lead_grant: ctx.lead.1,
                worker_pid: None,
                index: i,
                count: stages.len(),
                free_floor: stage.free_floor,
                pinned: if i == 0 { ctx.pinned } else { 0 },
            }),
            ..Default::default()
        });
        records.push(state);
    }
    Ok(records)
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn publish_worker_set_records(
    stages: &[StageDemand],
    bridges: &[Arc<HostPhysicalBridge>],
    books: &[MutexGuard<'_, ReservationBook>],
    lock: &super::super::host_ledger::BridgeLockGuard<'_>,
    records: &[LocalPhysicalState],
) -> Result<(), EngError> {
    // No capacity refusal can reach a write. Readers take the same flock. On an I/O
    // error restore all earlier records from the still-unchanged books under that lock.
    for (i, bridge) in bridges.iter().enumerate() {
        if let Err(err) = bridge.publish_state_locked(lock, &records[i]) {
            let mut failures = Vec::new();
            for j in 0..i {
                let old = stages[j].ledger.local_physical_state_locked(&books[j]);
                if let Err(e) = bridges[j].publish_state_locked(lock, &old) {
                    failures.push(e.describe());
                }
            }
            if !failures.is_empty() {
                return Err(refuse(&format!("{err:?}; rollback failed: {failures:?}")));
            }
            return Err(err);
        }
    }
    Ok(())
}

#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
fn issue_worker_set_grants(
    stages: &[StageDemand],
    bridges: &[Arc<HostPhysicalBridge>],
    books: &mut [MutexGuard<'_, ReservationBook>],
    records: &mut [LocalPhysicalState],
    host: u64,
) -> Vec<IssuedWorkerGrantGuard> {
    let _publishing: Vec<_> = stages
        .iter()
        .zip(books.iter())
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
    grants
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
struct StartupCheckCtx<'a> {
    lead: &'a IssuedWorkerGrantGuard,
    snapshot: &'a super::super::host_ledger::CrossProcessSnapshot,
    child: u32,
    count: usize,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn startup_parent_matches(
    ctx: &StartupCheckCtx<'_>,
    index: usize,
    grant: &IssuedWorkerGrantGuard,
    stage: &StartupBacking<'_>,
    parent: &super::super::host_ledger::PeerPhysicalRecord,
    issued: &IssuedGrantSpec,
    expected: &LocalPhysicalState,
) -> bool {
    let Ok(member) = issued.device_set.ok_or(()) else {
        return false;
    };
    parent.pid == std::process::id()
        && parent.topology == CrossProcessTopologyKind::Discrete
        && parent.device_key == grant.device_key
        && parent.state == *expected
        && issued.grant_id == grant.grant_id
        && (member.lead_instance, member.lead_grant)
            == (ctx.lead.parent_instance_id, ctx.lead.grant_id)
        && member.count == ctx.count
        && member.index == index
        && member.worker_pid == (index == 0).then_some(ctx.child)
        && member.free_floor == stage.floor
        && stage.pin <= member.pinned
        && stage.device <= issued.authorized_bytes[0]
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn startup_worker_matches(
    ctx: &StartupCheckCtx<'_>,
    id: (u64, u64),
    grant: &IssuedWorkerGrantGuard,
    stage: &StartupBacking<'_>,
    worker: &super::super::host_ledger::PeerPhysicalRecord,
) -> bool {
    worker.pid == ctx.child
        && worker.topology == CrossProcessTopologyKind::Discrete
        && worker.device_key == grant.device_key
        && ctx
            .snapshot
            .peers
            .iter()
            .filter(|p| p.instance_id == worker.instance_id)
            .count()
            == 1
        && !ctx
            .snapshot
            .quarantines
            .iter()
            .any(|q| q.instance_id == worker.instance_id)
        && worker.state
            == (LocalPhysicalState {
                claim_grant: Some(id),
                claim_free_floor: stage.floor,
                pinned_host_bytes: stage.pin,
                healthy_backed_bytes: [stage.device, stage.pin, 0, 0],
                ..Default::default()
            })
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn verify_single_startup_stage(
    ctx: &StartupCheckCtx<'_>,
    stages: &[StartupBacking<'_>],
    index: usize,
    grant: &IssuedWorkerGrantGuard,
    stage: &StartupBacking<'_>,
) -> Result<(), EngError> {
    if grant.directory != ctx.lead.directory
        || !grant.active.load(Ordering::Acquire)
        || grant.device_key.as_deref() != Some(stage.key)
        || stages[..index].iter().any(|s| s.key == stage.key)
    {
        return Err(refuse("changed worker startup grant"));
    }
    let id = (grant.parent_instance_id, grant.grant_id);
    let mut parents = ctx.snapshot.peers.iter().filter(|p| p.instance_id == id.0);
    let mut claims = ctx
        .snapshot
        .peers
        .iter()
        .filter(|p| p.state.claim_grant == Some(id));
    let (Some(parent), Some(worker)) = (parents.next(), claims.next()) else {
        return Err(refuse("missing startup parent or claim"));
    };
    let book = grant.ledger.lock_book();
    let expected = grant.ledger.local_physical_state_locked(&book);
    let [issued] = expected.issued_grants.as_slice() else {
        return Err(refuse("expected one startup grant per parent"));
    };
    if issued.device_set.is_none() {
        return Err(refuse("not a device set"));
    }
    if parents.next().is_some()
        || claims.next().is_some()
        || !startup_parent_matches(ctx, index, grant, stage, parent, issued, &expected)
        || !startup_worker_matches(ctx, id, grant, stage, worker)
    {
        return Err(refuse("startup grant or settled backing mismatch"));
    }
    Ok(())
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serving still refuses unqualified multi-device plans"
    )
)]
fn build_claim_bridges(lead: &WorkerGrantSpec, keys: &[String]) -> Vec<Arc<HostPhysicalBridge>> {
    keys.iter()
        .map(|key| {
            Arc::new(HostPhysicalBridge::new(
                lead.directory.clone(),
                std::process::id(),
                Some(key.clone()),
                CrossProcessTopologyKind::Discrete,
            ))
        })
        .collect()
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serving still refuses unqualified multi-device plans"
    )
)]
fn claim_spec_identity_ok(
    snapshot: &super::super::host_ledger::CrossProcessSnapshot,
    lead: &WorkerGrantSpec,
    keys: &[String],
    host_capacity: u64,
    device: &WorkerDevice,
    pair: (usize, &WorkerGrantSpec),
) -> bool {
    let (i, spec) = pair;
    spec.directory == lead.directory
        && spec.parent_pid == lead.parent_pid
        && spec.device_key.as_ref() == Some(&keys[i])
        && !keys[..i].contains(&keys[i])
        && spec.parent_instance_id != 0
        && spec.grant_id != 0
        && device.free <= device.total
        && spec.authorized_bytes[0] <= device.free
        && spec.authorized_bytes[1] <= host_capacity
        && !snapshot
            .peers
            .iter()
            .any(|p| p.state.claim_grant == Some((spec.parent_instance_id, spec.grant_id)))
        && spec.strict_ceiling
        && spec.unified_accel_authorized == 0
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serving still refuses unqualified multi-device plans"
    )
)]
fn claim_member_ok(
    lead: &WorkerGrantSpec,
    count: usize,
    i: usize,
    spec: &WorkerGrantSpec,
    issued: &IssuedGrantSpec,
    member: super::super::host_ledger::DeviceSetMember,
) -> bool {
    (
        member.lead_instance,
        member.lead_grant,
        member.count,
        member.index,
    ) == (lead.parent_instance_id, lead.grant_id, count, i)
        && (i != 0 || member.worker_pid == Some(std::process::id()))
        && issued.strict_ceiling
        && issued.authorized_bytes == spec.authorized_bytes
        && issued.device_key == spec.device_key
        && issued.parent_backed_bytes == spec.authorized_bytes
        && member.pinned <= spec.authorized_bytes[1]
        && (i == 0 || spec.authorized_bytes[1] == 0)
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serving still refuses unqualified multi-device plans"
    )
)]
fn validate_claim_specs(
    snapshot: &super::super::host_ledger::CrossProcessSnapshot,
    lead: &WorkerGrantSpec,
    keys: &[String],
    host_capacity: u64,
    devices: &[WorkerDevice],
    specs: &[WorkerGrantSpec],
) -> Result<(Vec<u64>, u64), EngError> {
    let mut floors = Vec::with_capacity(devices.len());
    let mut pinned = 0;
    for (i, spec) in specs.iter().enumerate() {
        if !claim_spec_identity_ok(snapshot, lead, keys, host_capacity, &devices[i], (i, spec)) {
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
        let Some(member) = issued.device_set else {
            return Err(refuse("scalar grant"));
        };
        if !claim_member_ok(lead, specs.len(), i, spec, issued, member) {
            return Err(refuse("grant set or amount mismatch"));
        }
        if devices[i].free - spec.authorized_bytes[0] < member.free_floor {
            return Err(refuse("insufficient free memory above the device floor"));
        }
        floors.push(member.free_floor);
        pinned += member.pinned;
    }
    Ok((floors, pinned))
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serving still refuses unqualified multi-device plans"
    )
)]
fn build_claimed_ledgers(
    #[cfg(feature = "native-cuda")] raw: &str,
    host_capacity: u64,
    bridges: &[Arc<HostPhysicalBridge>],
    snapshot: &super::super::host_ledger::CrossProcessSnapshot,
    devices: &[WorkerDevice],
    specs: Vec<WorkerGrantSpec>,
    floors: &[u64],
) -> Result<Vec<Arc<ResourceLedger>>, EngError> {
    #[cfg(feature = "native-cuda")]
    let payload: Arc<str> = Arc::from(raw);
    let mut ledgers = Vec::with_capacity(devices.len());
    for (i, (device, claim)) in devices.iter().zip(specs).enumerate() {
        let ledger = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            device.total,
            device.free,
            0,
            host_capacity,
        ));
        let bridge = &bridges[i];
        let required = claim.authorized_bytes[0];
        let member = ClaimedMember {
            free_floor: floors[i],
            #[cfg(feature = "native-cuda")]
            payload: Arc::clone(&payload),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            state_owner: ledger.register_owner(ResourceOwnerKind::PagedKv, "resident state"),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            staging_owner: ledger.register_owner(ResourceOwnerKind::Staging, "peer ring"),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            position: (i, devices.len()),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            load_owner: ledger.register_owner(ResourceOwnerKind::Engine, "CUDA load"),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            host_lead: ledgers.first().cloned(),
        };
        {
            let mut book = ledger.lock_book();
            book.claim_grant = Some(claim);
            book.worker_set = Some(member);
            ledger.reconcile_external_with_peers_locked(&mut book, snapshot, bridge.device_key());
            let available = ledger.separate_pool_headroom(
                bridge,
                &book,
                snapshot,
                &ledger.local_physical_state_locked(&book),
                DiscreteDevice,
                0,
            );
            if available < required {
                return Err(refuse("insufficient device headroom at claim"));
            }
        }
        ledgers.push(ledger);
    }
    Ok(ledgers)
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serving still refuses unqualified multi-device plans"
    )
)]
fn publish_claimed_ledgers(
    bridges: &[Arc<HostPhysicalBridge>],
    lock: &super::super::host_ledger::BridgeLockGuard<'_>,
    ledgers: &[Arc<ResourceLedger>],
) -> Result<(), EngError> {
    for (i, (ledger, bridge)) in ledgers.iter().zip(bridges).enumerate() {
        let state = ledger.local_physical_state_locked(&ledger.lock_book());
        if let Err(err) = bridge.publish_state_locked(lock, &state) {
            for previous in &bridges[..i] {
                previous
                    .remove_claim_locked(lock)
                    .map_err(|e| refuse(&format!("{err:?}; claim rollback: {e}")))?;
            }
            return Err(err);
        }
        *ledger
            .cross_process
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(bridge));
        ledger.cross_process_active.store(true, Ordering::Release);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn stage(
    dir: &std::path::Path,
    key: &str,
    capacity: u64,
    bytes: u64,
    host: u64,
) -> StageDemand {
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
        free_floor: 0,
    }
}

#[test]
fn worker_free_floors_are_shared_per_device_and_survive_orphaning() {
    let dir = tempfile::tempdir().unwrap();
    let a = "cuda:pci:0000:01:00.0";
    let b = "cuda:pci:0000:02:00.0";
    let mut stages = [
        stage(dir.path(), a, 100, 40, 32),
        stage(dir.path(), b, 30, 10, 32),
    ];
    stages[0].free_floor = 20;
    stages[1].free_floor = 5;
    let issue = |set: &[StageDemand]| ResourceLedger::try_reserve_worker_set(set, 0, 0, 0);
    let grants = issue(&stages).unwrap();
    let mut other = [
        stage(dir.path(), b, 30, 15, 32),
        stage(dir.path(), a, 100, 40, 32),
    ];
    let remaining = |set: &[StageDemand; 2]| {
        set.each_ref()
            .map(|s| s.ledger.domain_headroom(DiscreteDevice))
    };
    assert_eq!(remaining(&other), [15, 40]);
    other[0].free_floor = 6;
    assert!(issue(&other).is_err());
    other[0].free_floor = 5;
    other[1].free_floor = 20;
    let exact = issue(&other).unwrap();
    assert_eq!(stages[0].ledger.domain_headroom(DiscreteDevice), 0);
    assert_eq!(stages[1].ledger.domain_headroom(DiscreteDevice), 0);
    grants[0]
        .bind_worker_set(2, || Ok(std::process::id()))
        .unwrap();
    let specs = grants
        .iter()
        .map(IssuedWorkerGrantGuard::worker_grant_spec)
        .collect::<Vec<_>>();
    let raw = serde_json::to_string(&specs).unwrap();
    let keys = [a.to_owned(), b.to_owned()];
    let sample = |i, free| {
        if i == 0 {
            WorkerDevice {
                total: 100,
                free: 100,
            }
        } else {
            WorkerDevice { total: 30, free }
        }
    };
    let claim = |free| ResourceLedger::claim_worker_set(&raw, &keys, 32, |i| Ok(sample(i, free))); // Even when this grant alone fits, the other manager's outstanding promise matters.
    assert!(claim(29).is_err());
    drop(exact);
    // The last byte of pressure is external. A newer peer commit must not be
    // reconciled against a sample taken while that peer still had only credit.
    let peer = &other[0];
    let mut credit = Some(
        peer.ledger
            .try_reserve(peer.owner, DiscreteDevice, ExecutionWorkspace, 15)
            .unwrap(),
    );
    let mut backed = None;
    let raced = ResourceLedger::claim_worker_set(&raw, &keys, 32, |i| {
        let info = sample(i, 29);
        if i == 1 {
            let gate = std::fs::File::open(dir.path().join(".lock")).unwrap();
            match gate.try_lock() {
                Ok(()) => {
                    drop(gate);
                    backed = Some(credit.take().unwrap().commit());
                }
                Err(std::fs::TryLockError::WouldBlock) => {}
                Err(err) => panic!("directory lock: {err}"),
            }
        }
        Ok(info)
    });
    assert!(raced.is_err(), "new peer backing hid the external byte");
    assert!(backed.is_none());
    let backed = credit.take().unwrap().commit();
    assert!(claim(14).is_err());
    drop(claim(15).unwrap());
    drop(backed);
    assert!(claim(14).is_err());
    let (children, _) = claim(15).unwrap();
    for i in 0..2 {
        assert_eq!(children[i].domain_headroom(DiscreteDevice), stages[i].bytes);
    }
    drop(grants);
    assert_eq!(remaining(&other), [25, 80]);
    drop(children);
    assert_eq!(remaining(&other), [30, 100]);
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
    use super::super::host_ledger::FAIL_PUBLICATION;
    FAIL_PUBLICATION.set(2);
    assert!(
        issue()
            .unwrap_err()
            .describe()
            .contains("injected publication failure")
    );
    assert_eq!(before(), empty);
    for s in &stages {
        assert_eq!(s.ledger.lock_book().next_grant_id, 1);
    }
    let grants = issue().unwrap();
    let specs: Vec<_> = grants
        .iter()
        .map(IssuedWorkerGrantGuard::worker_grant_spec)
        .collect();
    for (i, grant) in grants.iter().enumerate() {
        assert_eq!(specs[i].commitment_version, 1);
        assert_eq!(grant.reservation_version(), 0);
        let mut expected = vec![CategoryCommitment {
            domain: DiscreteDevice,
            category: ExecutionWorkspace,
            requirement_bytes: stages[i].bytes,
            outstanding_credit_bytes: 0,
        }];
        if i == 0 {
            expected.push(CategoryCommitment {
                domain: HostRam,
                category: StagingBuffers,
                requirement_bytes: 6,
                outstanding_credit_bytes: 0,
            });
        }
        assert_eq!(grant.category_commitments(), expected);
    }
    let claim = |items: &[WorkerGrantSpec], keys: &[String]| {
        ResourceLedger::claim_worker_set(&serde_json::to_string(items).unwrap(), keys, 32, |_| {
            Ok(WorkerDevice {
                total: 100,
                free: 100,
            })
        })
    };
    assert!(claim(&specs, &keys).is_err());
    grants[0]
        .bind_worker_set(2, || Ok(std::process::id()))
        .unwrap();
    assert!(grants[0].bind_worker_set(2, || unreachable!()).is_err());
    assert!(grants[0].update_budgets([99; 4], [99; 4], 0, 0).is_err());
    let issued = before();
    let scalar = ResourceLedger::discrete(100, 32);
    assert!(
        scalar
            .attach_host_ledger(
                dir.path().into(),
                Some(keys[0].clone()),
                Some(specs[0].clone())
            )
            .is_err()
    );
    assert!(claim(&specs[..1], &keys[..1]).is_err());
    assert!(claim(&specs, &keys[..1]).is_err());
    assert_eq!(before(), issued);
    FAIL_PUBLICATION.set(2);
    assert!(
        claim(&specs, &keys)
            .err()
            .unwrap()
            .describe()
            .contains("injected publication failure")
    );
    assert_eq!(before(), issued);
    let (children, pinned) = claim(&specs, &keys).unwrap();
    assert_eq!(pinned, 3);
    for child in &children {
        assert_eq!(child.domain_headroom(DiscreteDevice), 10);
    }
    assert!(children[0].try_pin_staging(4).is_err());
    assert!(children[1].try_pin_staging(1).is_err());
    FAIL_PUBLICATION.set(1);
    assert!(children[0].try_pin_staging(3).is_err());
    let pin = children[0].try_pin_staging(3).unwrap();
    assert!(children[0].try_pin_staging(1).is_err());
    drop(pin);
    drop(children[0].try_pin_staging(3).unwrap());
    let claimed = before();
    assert!(claim(&specs, &keys).is_err());
    assert_eq!(before(), claimed);
    drop(children);
    assert_eq!(before(), issued);
    let mut bad = specs.clone();
    bad[1].authorized_bytes[0] += 1;
    assert!(claim(&bad, &keys).is_err());
    assert!(claim(&specs, &[keys[1].clone(), keys[0].clone()]).is_err());
    assert_eq!(before(), issued);
    assert_eq!(stages[0].ledger.domain_headroom(DiscreteDevice), 90);
    assert_eq!(stages[1].ledger.domain_headroom(DiscreteDevice), 20);
    assert_eq!(stages[1].ledger.domain_headroom(HostRam), 26);
    assert!(issue().unwrap_err().describe().contains("pin headroom"));
    let other = ResourceLedger::try_reserve_worker_set(&stages, 3, 2, 5).unwrap();
    other[0].bind_worker_set(2, || Ok(u32::MAX)).unwrap();
    let foreign: Vec<_> = other
        .iter()
        .map(IssuedWorkerGrantGuard::worker_grant_spec)
        .collect();
    assert!(claim(&foreign, &keys).is_err());
    bad[1] = other[1].worker_grant_spec();
    assert!(claim(&bad, &keys).is_err());
    drop(other);
    drop(grants);
    assert_eq!(before(), empty);
    assert!(claim(&specs, &keys).is_err());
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

#[test]
fn parent_sample_serializes_pressure_and_rejects_identity_drift_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let a = "cuda:pci:0000:01:00.0";
    let b = "cuda:pci:0000:02:00.0";
    let mut stages = [
        stage(dir.path(), a, 100, 20, 32),
        stage(dir.path(), b, 30, 10, 32),
    ];
    stages[1].free_floor = 5;
    let peer = stage(dir.path(), b, 30, 0, 32);
    let hold = peer
        .ledger
        .try_reserve(peer.owner, DiscreteDevice, ExecutionWorkspace, 8)
        .unwrap();
    let sample = |free| {
        vec![
            DeviceSample {
                key: a.into(),
                total: 100,
                free: 100,
            },
            DeviceSample {
                key: b.into(),
                total: 30,
                free,
            },
        ]
    };
    let issue = |rows| {
        ResourceLedger::reserve_sampled_worker_set(
            &stages,
            0,
            4,
            4,
            || Ok(HostSample::empty(32)),
            || {
                let file = std::fs::File::open(dir.path().join(".lock")).unwrap();
                assert!(matches!(
                    file.try_lock(),
                    Err(std::fs::TryLockError::WouldBlock)
                ));
                rows
            },
        )
    };
    assert!(issue(Err(refuse("sample unavailable"))).is_err());
    for i in 0..6 {
        let mut rows = sample(23);
        match i {
            0 => rows.reverse(),
            1 => rows.truncate(1),
            2 => rows[1].total += 1,
            3 => rows[1].free = 31,
            4 => rows[1].key = a.into(),
            _ => rows[1].free -= 1,
        }
        assert!(issue(Ok(rows)).is_err());
        for stage in &stages {
            let book = stage.ledger.lock_book();
            assert_eq!(book.next_grant_id, 1);
            assert!(book.issued_grants.is_empty());
        }
    }
    drop(issue(Ok(sample(23))).unwrap());
    let backing = hold.commit();
    assert!(issue(Ok(sample(14))).is_err());
    drop(issue(Ok(sample(15))).unwrap());
    drop(backing);
    assert!(issue(Ok(sample(14))).is_err());
    drop(issue(Ok(sample(15))).unwrap());
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn worker_publication_requires_unique_exact_settled_claims() {
    let dir = tempfile::tempdir().unwrap();
    let keys = ["cuda:pci:0000:01:00.0", "cuda:pci:0000:02:00.0"].map(str::to_owned);
    let stages = keys
        .each_ref()
        .map(|key| stage(dir.path(), key, 100, 30, 32));
    let grants = ResourceLedger::try_reserve_worker_set(&stages, 0, 0, 0).unwrap();
    let pid = std::process::id();
    grants[0].bind_worker_set(2, || Ok(pid)).unwrap();
    let raw = serde_json::to_string(
        &grants
            .iter()
            .map(IssuedWorkerGrantGuard::worker_grant_spec)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut expected = keys.each_ref().map(|key| StartupBacking {
        key,
        device: 10,
        floor: 0,
        pin: 0,
    });
    let verify =
        |items: &[StartupBacking<'_>]| ResourceLedger::verify_worker_startup(&grants, pid, items);
    assert!(verify(&expected).is_err());
    let (workers, _) = ResourceLedger::claim_worker_set(&raw, &keys, 32, |_| {
        Ok(WorkerDevice {
            total: 100,
            free: 100,
        })
    })
    .unwrap();
    let owners = workers
        .iter()
        .map(|worker| worker.register_owner(ResourceOwnerKind::Engine, "worker"))
        .collect::<Vec<_>>();
    let reserve = |i: usize| {
        workers[i]
            .try_reserve(owners[i], DiscreteDevice, ExecutionWorkspace, 10)
            .unwrap()
    };
    let _lead = reserve(0).commit();
    let credit = reserve(1);
    assert!(verify(&expected).is_err());
    let second = credit.commit();
    verify(&expected).unwrap();
    assert!(ResourceLedger::verify_worker_startup(&grants, u32::MAX, &expected).is_err());
    assert!(verify(&expected[..1]).is_err());
    expected.swap(0, 1);
    assert!(verify(&expected).is_err());
    expected.swap(0, 1);
    expected[1].floor = 1;
    assert!(verify(&expected).is_err());
    expected[1].floor = 0;
    let transient = reserve(0);
    assert!(verify(&expected).is_err());
    drop(transient);
    let duplicate = HostPhysicalBridge::new(
        dir.path().into(),
        pid,
        Some(keys[1].clone()),
        CrossProcessTopologyKind::Discrete,
    );
    duplicate
        .publish_state_locked(
            &duplicate.lock_exclusive().unwrap(),
            &LocalPhysicalState {
                claim_grant: Some((grants[1].parent_instance_id(), grants[1].grant_id())),
                healthy_backed_bytes: [10, 0, 0, 0],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(verify(&expected).is_err());
    drop(duplicate);
    verify(&expected).unwrap();
    drop(second);
    assert!(verify(&expected).is_err());
}

#[test]
fn parent_host_refresh_blocks_credit_becoming_backed_after_observation() {
    let dir = tempfile::tempdir().unwrap();
    let [a, b] = ["cuda:pci:0000:01:00.0", "cuda:pci:0000:02:00.0"];
    let peer = stage(dir.path(), b, 100, 1, 65536);
    let credit = peer
        .ledger
        .try_reserve(peer.owner, HostRam, ExecutionWorkspace, 4096)
        .unwrap();
    let observed =
        HostFacts::from_meminfo("before", "MemTotal: 64 kB\nMemAvailable: 24 kB\n", None).unwrap();
    let ledger = Arc::new(ResourceLedger::from_host_facts(&observed, 100, 100, 0));
    let owner = ledger.register_owner(ResourceOwnerKind::Engine, "grant parent");
    // Reproduce the precise interleaving: a peer backs its credit between the
    // original host observation and attaching the parent to the directory.
    let _backing = credit.commit();
    ledger
        .attach_host_ledger(dir.path().into(), Some(a.into()), None)
        .unwrap();
    assert_eq!(
        ledger.domain_headroom(HostRam),
        8192,
        "stale book by itself admits too much"
    );
    let stages = [
        StageDemand {
            ledger,
            owner,
            key: a.into(),
            bytes: 1,
            free_floor: 0,
        },
        stage(dir.path(), b, 100, 1, 0),
    ];
    let devices = || {
        Ok([a, b]
            .into_iter()
            .map(|k| DeviceSample {
                key: k.into(),
                total: 100,
                free: 100,
            })
            .collect())
    };
    let refreshed =
        HostFacts::from_meminfo("after", "MemTotal: 64 kB\nMemAvailable: 20 kB\n", None).unwrap();
    let issue = |amount, extra| {
        ResourceLedger::reserve_sampled_worker_set(
            &stages,
            0,
            amount,
            amount,
            || {
                let file = std::fs::File::open(dir.path().join(".lock")).unwrap();
                assert!(matches!(
                    file.try_lock(),
                    Err(std::fs::TryLockError::WouldBlock)
                ));
                Ok(HostSample {
                    total: refreshed.total(),
                    free: refreshed.budget(),
                    reserve: refreshed.os_floor() + extra,
                })
            },
            devices,
        )
    };
    for (request, promised) in [(4097, 0), (4096, 1)] {
        let err = issue(request, promised).unwrap_err();
        assert!(err.describe().contains(HostRam.as_str()), "{err:?}");
    }
    let fail = ResourceLedger::reserve_sampled_worker_set(
        &stages,
        0,
        1,
        1,
        || Err(refuse("host unavailable")),
        devices,
    )
    .unwrap_err();
    assert!(fail.describe().contains("host unavailable"));
    for stage in &stages {
        let book = stage.ledger.lock_book();
        assert_eq!(book.next_grant_id, 1);
        assert!(book.issued_grants.is_empty());
    }
    drop(issue(4096, 0).unwrap());
    drop(issue(4095, 1).unwrap());
}
