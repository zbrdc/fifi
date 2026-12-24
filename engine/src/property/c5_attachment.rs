//! Stateful property campaign for C5 cross-owner attachment.
//!
//! A parent [`ResourceLedger`] issues a worker grant into a shared [`HostLedger`] directory. A
//! child ledger claims that grant and reserves/commits physical bytes. The reference model is
//! independent of the production headroom arithmetic. It tracks the parent's own backing and
//! the grant's authorized and backed figures. It also tracks the child's reserved and committed
//! bytes and whether the child's claim still names a live grant. It derives both headrooms from
//! those figures. It checks conservation and ownership after every operation, including
//! orphaned workers and grant rollback.

use std::cell::RefCell;
use std::sync::Arc;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

use crate::family::mem::{
    CommittedAllocation, IssuedWorkerGrantGuard, LedgerReservation, PhysicalMemoryDomain,
    ResourceCategory, ResourceLedger, ResourceOwnerId, ResourceOwnerKind, WorkerGrantSpec,
};

use super::digest::SequenceDigest;
use super::model::run_sequence;
use super::report::{PropertyRun, bounded_cases, replay_hint, seed_for, started};
use super::shrink::{assert_one_minimal, ddmin};

const CAPACITY: u64 = 10 << 30;
const HOST_CAPACITY: u64 = 16 << 30;
const SLOTS: usize = 4;
const DEVICE_KEY: &str = "cuda:pci:0000:01:00.0";

const OP_NAMES: [&str; 9] = [
    "reserve",
    "commit",
    "cancel",
    "drop_alloc",
    "update_grant",
    "drop_grant",
    "issue",
    "replace_child",
    "drop_child",
];

#[derive(Clone, Debug)]
enum Op {
    Reserve { bytes: u64 },
    Commit { slot: usize },
    Cancel { slot: usize },
    DropAlloc { slot: usize },
    UpdateGrant { authorized: u64, backed: u64 },
    DropGrant,
    Issue { backed: u64 },
    ReplaceChild,
    DropChild,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Defect {
    None,
    /// Models a coordinator that loses an orphaned worker's committed bytes after the
    /// parent grant is dropped. The production ledger must keep counting them.
    ForgetOrphanChild,
}

#[derive(Default)]
struct Slot {
    reservation: Option<LedgerReservation>,
    allocation: Option<CommittedAllocation>,
    bytes: u64,
}

struct C5World {
    parent: Arc<ResourceLedger>,
    parent_owner: ResourceOwnerId,
    grant: Option<IssuedWorkerGrantGuard>,
    child: Option<Arc<ResourceLedger>>,
    child_owner: ResourceOwnerId,
    slots: [Slot; SLOTS],
    child_reserved: u64,
    child_committed: u64,
    parent_own: u64,
    authorized: u64,
    backed: u64,
    claim_authorized: u64,
    grant_live: bool,
    child_claim_live: bool,
    last_claim: Option<WorkerGrantSpec>,
    op_counts: [u64; 9],
    reserve_rejections: u64,
    issue_rejections: u64,
    defect: Defect,
    _dir: tempfile::TempDir,
}

impl C5World {
    fn new() -> Self {
        Self::new_with_defect(Defect::None)
    }

    fn new_with_defect(defect: Defect) -> Self {
        let dir = tempfile::tempdir().expect("c5 property tempdir");
        let parent = Arc::new(ResourceLedger::discrete(CAPACITY, HOST_CAPACITY));
        parent
            .attach_host_ledger(dir.path().to_path_buf(), Some(DEVICE_KEY.to_owned()), None)
            .expect("attach c5 parent");
        let parent_owner = parent.register_owner(ResourceOwnerKind::ResidencyModel, "c5-parent");
        let grant = parent
            .try_reserve_and_issue_worker_grant(
                parent_owner,
                &[(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    4 << 30,
                )],
                Some(DEVICE_KEY.to_owned()),
                true,
                1,
            )
            .expect("issue initial c5 grant");
        let last_claim = Some(grant.worker_grant_spec());
        let child = Arc::new(ResourceLedger::discrete(CAPACITY, HOST_CAPACITY));
        child
            .attach_host_ledger(
                dir.path().to_path_buf(),
                Some(DEVICE_KEY.to_owned()),
                last_claim.clone(),
            )
            .expect("attach c5 child");
        let child_owner = child.register_owner(ResourceOwnerKind::Engine, "c5-child");
        Self {
            parent,
            parent_owner,
            grant: Some(grant),
            child: Some(child),
            child_owner,
            slots: Default::default(),
            child_reserved: 0,
            child_committed: 0,
            parent_own: 4 << 30,
            authorized: 4 << 30,
            backed: 4 << 30,
            claim_authorized: 4 << 30,
            grant_live: true,
            child_claim_live: true,
            last_claim,
            op_counts: [0; 9],
            reserve_rejections: 0,
            issue_rejections: 0,
            defect,
            _dir: dir,
        }
    }

    fn child_total(&self) -> u64 {
        self.child_reserved.saturating_add(self.child_committed)
    }

    /// Aggregate physical commitment visible to the parent: its own backing plus the child's
    /// bytes beyond the grant figure. For an orphaned child, all of the child's bytes count
    /// instead.
    fn expected_parent_headroom(&self) -> u64 {
        if self.defect == Defect::ForgetOrphanChild && !self.grant_live {
            return CAPACITY;
        }
        let grant_backed = if self.grant_live {
            self.backed.min(self.parent_own)
        } else {
            0
        };
        let aggregate = if self.grant_live {
            if self.child_claim_live {
                self.parent_own
                    .saturating_add(self.child_total().saturating_sub(grant_backed))
            } else {
                self.parent_own.saturating_add(self.child_total())
            }
        } else {
            self.child_total()
        };
        CAPACITY.saturating_sub(aggregate)
    }

    /// Child headroom is bounded by both the physical pool and the grant's strict ceiling.
    fn expected_child_headroom(&self) -> u64 {
        let pool_ceiling = if self.grant_live && self.child_claim_live {
            CAPACITY.saturating_sub(
                self.parent_own
                    .saturating_sub(self.backed.min(self.parent_own)),
            )
        } else {
            CAPACITY
        };
        let authorized = if self.grant_live && self.child_claim_live {
            self.authorized
        } else {
            self.claim_authorized
        };
        pool_ceiling
            .min(authorized)
            .saturating_sub(self.child_total())
    }

    fn free_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.reservation.is_none() && slot.allocation.is_none())
    }

    fn take_child(&mut self) {
        self.slots = Default::default();
        self.child = None;
        self.child_reserved = 0;
        self.child_committed = 0;
        self.child_claim_live = false;
    }

    fn spawn_child(&mut self, spec: WorkerGrantSpec, claim_live: bool) {
        let child = Arc::new(ResourceLedger::discrete(CAPACITY, HOST_CAPACITY));
        let attached = child.attach_host_ledger(
            self._dir.path().to_path_buf(),
            Some(DEVICE_KEY.to_owned()),
            Some(spec.clone()),
        );
        if !claim_live {
            // The ledger refuses a new claim whose issuing grant is retired: an inherited
            // payload cannot authorize a replacement child, so the orphan leaves no child.
            assert!(
                attached.is_err(),
                "a retired grant's payload attached a replacement c5 child"
            );
            self.child = None;
            return;
        }
        attached.expect("attach replacement c5 child");
        self.child_owner = child.register_owner(ResourceOwnerKind::Engine, "c5-replacement");
        self.child = Some(child);
        self.claim_authorized = spec.authorized_bytes[0];
        self.child_claim_live = claim_live;
        self.child_reserved = 0;
        self.child_committed = 0;
    }

    fn apply(&mut self, op: &Op) -> Result<(), String> {
        match op {
            Op::Reserve { bytes } => {
                self.op_counts[0] += 1;
                if *bytes == 0 {
                    return Ok(());
                }
                let Some(slot) = self.free_slot() else {
                    return Ok(());
                };
                let Some(child) = self.child.clone() else {
                    return Ok(());
                };
                let expected = self.expected_child_headroom();
                match child.try_reserve(
                    self.child_owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    *bytes,
                ) {
                    Ok(reservation) => {
                        if *bytes > expected {
                            return Err(format!(
                                "reserve {bytes} succeeded beyond modeled headroom {expected}"
                            ));
                        }
                        self.slots[slot] = Slot {
                            reservation: Some(reservation),
                            allocation: None,
                            bytes: *bytes,
                        };
                        self.child_reserved = self.child_reserved.saturating_add(*bytes);
                    }
                    Err(err) => {
                        self.reserve_rejections += 1;
                        if *bytes <= expected {
                            return Err(format!(
                                "reserve {bytes} was refused inside modeled headroom {expected}: {err}"
                            ));
                        }
                        if err.available_bytes != expected {
                            return Err(format!(
                                "reserve refusal reports {} bytes, model expected {expected}",
                                err.available_bytes
                            ));
                        }
                    }
                }
            }
            Op::Commit { slot } => {
                self.op_counts[1] += 1;
                let Some(slot) = self.slots.get_mut(*slot) else {
                    return Ok(());
                };
                let Some(reservation) = slot.reservation.take() else {
                    return Ok(());
                };
                let bytes = slot.bytes;
                let allocation = reservation.commit();
                slot.allocation = Some(allocation);
                self.child_reserved = self.child_reserved.saturating_sub(bytes);
                self.child_committed = self.child_committed.saturating_add(bytes);
            }
            Op::Cancel { slot } => {
                self.op_counts[2] += 1;
                let Some(slot) = self.slots.get_mut(*slot) else {
                    return Ok(());
                };
                let Some(reservation) = slot.reservation.take() else {
                    return Ok(());
                };
                drop(reservation);
                self.child_reserved = self.child_reserved.saturating_sub(slot.bytes);
                slot.bytes = 0;
            }
            Op::DropAlloc { slot } => {
                self.op_counts[3] += 1;
                let Some(slot) = self.slots.get_mut(*slot) else {
                    return Ok(());
                };
                let Some(allocation) = slot.allocation.take() else {
                    return Ok(());
                };
                drop(allocation);
                self.child_committed = self.child_committed.saturating_sub(slot.bytes);
                slot.bytes = 0;
            }
            Op::UpdateGrant { authorized, backed } => {
                self.op_counts[4] += 1;
                let Some(grant) = &self.grant else {
                    return Ok(());
                };
                grant
                    .update_budgets([*authorized, 0, 0, 0], [*backed, 0, 0, 0], 0, 0)
                    .map_err(|err| format!("update grant: {}", err.describe()))?;
                self.authorized = *authorized;
                self.backed = *backed;
            }
            Op::DropGrant => {
                self.op_counts[5] += 1;
                if let Some(grant) = self.grant.take() {
                    drop(grant);
                }
                self.grant_live = false;
                self.parent_own = 0;
                self.child_claim_live = false;
            }
            Op::Issue { backed } => {
                self.op_counts[6] += 1;
                if self.grant.is_some() {
                    return Ok(());
                }
                let expected = self.expected_parent_headroom();
                if *backed > expected {
                    self.issue_rejections += 1;
                    if self
                        .parent
                        .try_reserve_and_issue_worker_grant(
                            self.parent_owner,
                            &[(
                                PhysicalMemoryDomain::DiscreteDevice,
                                ResourceCategory::DenseWeights,
                                *backed,
                            )],
                            Some(DEVICE_KEY.to_owned()),
                            true,
                            1,
                        )
                        .is_ok()
                    {
                        return Err(format!(
                            "issue {backed} succeeded beyond modeled headroom {expected}"
                        ));
                    }
                    return Ok(());
                }
                let grant = self
                    .parent
                    .try_reserve_and_issue_worker_grant(
                        self.parent_owner,
                        &[(
                            PhysicalMemoryDomain::DiscreteDevice,
                            ResourceCategory::DenseWeights,
                            *backed,
                        )],
                        Some(DEVICE_KEY.to_owned()),
                        true,
                        1,
                    )
                    .map_err(|err| format!("issue {backed}: {}", err.describe()))?;
                self.last_claim = Some(grant.worker_grant_spec());
                self.grant = Some(grant);
                self.grant_live = true;
                self.parent_own = self.parent_own.saturating_add(*backed);
                // `try_reserve_and_issue_worker_grant` sets the authorized figure to the
                // backing it reserves; the separate authorized input only matters on a
                // later `update_budgets`.
                self.authorized = *backed;
                self.backed = *backed;
                self.child_claim_live = false;
            }
            Op::ReplaceChild => {
                self.op_counts[7] += 1;
                let grant_spec = self.grant.as_ref().map(|grant| grant.worker_grant_spec());
                let orphan_spec = self.last_claim.clone();
                self.take_child();
                if let Some(spec) = grant_spec {
                    self.spawn_child(spec, true);
                } else if let Some(spec) = orphan_spec {
                    self.spawn_child(spec, false);
                }
            }
            Op::DropChild => {
                self.op_counts[8] += 1;
                self.take_child();
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        if self.child_total() != self.child_reserved.saturating_add(self.child_committed) {
            return Err(format!(
                "child total {} != reserved {} + committed {}",
                self.child_total(),
                self.child_reserved,
                self.child_committed
            ));
        }
        let parent_actual = self
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
        let parent_expected = self.expected_parent_headroom();
        if parent_actual != parent_expected {
            return Err(format!(
                "parent headroom actual={parent_actual} expected={parent_expected} \
                 (parent_own={} authorized={} backed={} child_total={} grant_live={} claim_live={})",
                self.parent_own,
                self.authorized,
                self.backed,
                self.child_total(),
                self.grant_live,
                self.child_claim_live
            ));
        }
        if let Some(child) = &self.child {
            let child_actual = child.domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
            let child_expected = self.expected_child_headroom();
            if child_actual != child_expected {
                return Err(format!(
                    "child headroom actual={child_actual} expected={child_expected} \
                     (child_total={} claim_authorized={} authorized={} grant_live={} claim_live={})",
                    self.child_total(),
                    self.claim_authorized,
                    self.authorized,
                    self.grant_live,
                    self.child_claim_live
                ));
            }
            if !child.has_cross_process_ledger() {
                return Err("child lost its cross-process ledger".to_owned());
            }
        }
        Ok(())
    }
}

impl super::model::SequenceModel for C5World {
    type Op = Op;

    fn apply(&mut self, op: &Self::Op) -> Result<(), String> {
        C5World::apply(self, op)
    }

    fn check(&self) -> Result<(), String> {
        C5World::check(self)
    }
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        (0..=8u64 << 30).prop_map(|bytes| Op::Reserve { bytes }),
        (0usize..SLOTS).prop_map(|slot| Op::Commit { slot }),
        (0usize..SLOTS).prop_map(|slot| Op::Cancel { slot }),
        (0usize..SLOTS).prop_map(|slot| Op::DropAlloc { slot }),
        (0..=8u64 << 30, 0..=8u64 << 30)
            .prop_map(|(authorized, backed)| Op::UpdateGrant { authorized, backed }),
        Just(Op::DropGrant),
        (0..=2u64 << 30).prop_map(|backed| Op::Issue { backed }),
        Just(Op::ReplaceChild),
        Just(Op::DropChild),
    ]
}

fn run_campaign(cases: u32) -> [u64; 9] {
    let name = "c5_attachment.discrete";
    let seed = seed_for(name);
    let started = started();
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let counts = std::cell::Cell::new([0u64; 9]);
    let reserve_rejections = std::cell::Cell::new(0u64);
    let issue_rejections = std::cell::Cell::new(0u64);
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(&prop::collection::vec(op_strategy(), 4..24), |ops| {
        digest.borrow_mut().add(&ops);
        let mut world = C5World::new();
        run_sequence(&mut world, &ops).map_err(TestCaseError::fail)?;
        let mut tally = counts.get();
        for (index, count) in world.op_counts.iter().enumerate() {
            if *count > 0 {
                tally[index] += 1;
            }
        }
        counts.set(tally);
        reserve_rejections.set(reserve_rejections.get() + world.reserve_rejections);
        issue_rejections.set(issue_rejections.get() + world.issue_rejections);
        Ok(())
    });
    let elapsed = started.elapsed();
    let tally = counts.get();
    let digest = digest.into_inner().finish();
    let mut run = PropertyRun::new(
        name,
        seed,
        cases,
        elapsed,
        OP_NAMES
            .iter()
            .zip(tally)
            .filter(|(_, count)| *count > 0)
            .map(|(name, count)| (*name, count))
            .collect(),
    );
    run.sequence_digest = digest;
    run.rejections = vec![
        ("reserve", reserve_rejections.get()),
        ("issue", issue_rejections.get()),
    ];
    run.result = if result.is_ok() { "ok" } else { "fail" };
    run.finish();
    match result {
        Ok(()) => tally,
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => panic!(
            "property {name} failed: {reason}\nminimal input: {minimal:#?}\n{}",
            replay_hint(name, seed, &minimal)
        ),
    }
}

#[test]
fn c5_attachment_sequences_preserve_cross_owner_invariants() {
    let counts = run_campaign(bounded_cases());
    for (index, name) in OP_NAMES.iter().enumerate() {
        assert!(counts[index] > 0, "operation {name} was never applied");
    }
}

#[test]
fn extended_c5_attachment_campaign_is_opt_in() {
    if std::env::var_os("FIFI_PROPERTY_EXTENDED").is_none() {
        return;
    }
    let _ = run_campaign(super::report::extended_cases());
}

#[test]
fn c5_duplicate_child_claims_share_one_grant_ceiling() {
    let mut world = C5World::new();
    world
        .apply(&Op::Reserve { bytes: 3 << 30 })
        .expect("first child reserves 3 GiB");
    world.apply(&Op::Commit { slot: 0 }).expect("commit 3 GiB");
    world.check().expect("single child invariant");

    let spec = world
        .grant
        .as_ref()
        .expect("live grant")
        .worker_grant_spec();
    let duplicate = Arc::new(ResourceLedger::discrete(CAPACITY, HOST_CAPACITY));
    duplicate
        .attach_host_ledger(
            world._dir.path().to_path_buf(),
            Some(DEVICE_KEY.to_owned()),
            Some(spec),
        )
        .expect("attach duplicate child");
    let duplicate_owner = duplicate.register_owner(ResourceOwnerKind::Engine, "c5-duplicate");

    // The second child sees the first child's 3 GiB against the same 4 GiB grant: 3 GiB more
    // would double the grant and must be refused with exactly 1 GiB of ceiling left.
    let refusal = duplicate
        .try_reserve(
            duplicate_owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            3 << 30,
        )
        .expect_err("a duplicate child must not double the grant");
    assert_eq!(refusal.available_bytes, 1 << 30);
    assert_eq!(
        world
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
        6 << 30,
        "aggregate is max(4 GiB backed, 3 GiB child), not 4 + 3"
    );

    // The last grant byte fits in the duplicate and still does not double the aggregate.
    let last = duplicate
        .try_reserve(
            duplicate_owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            1 << 30,
        )
        .expect("the last grant byte fits");
    assert_eq!(
        world
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
        6 << 30
    );
    drop(last);
    drop(duplicate);
    assert_eq!(
        world
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
        6 << 30,
        "dropping the duplicate leaves the first child's 3 GiB and the 4 GiB grant"
    );
}

#[test]
fn c5_quarantine_release_is_exact_and_once() {
    use crate::kernels::vmm_core::{VmmAccountingHooks, VmmPhysicalToken};

    let world = C5World::new();
    let child = world.child.clone().expect("child");
    let hooks = child.device_vmm_hooks(world.child_owner, ResourceCategory::GlobalKv);
    let credit = hooks
        .reserve_physical(1 << 30)
        .expect("reserve 1 GiB VMM credit");
    let token = hooks.commit_allocated(credit);
    hooks.mark_quarantined(&token, "property quarantine");
    assert_eq!(
        world
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
        5 << 30,
        "quarantine keeps 1 GiB committed against the 4 GiB grant"
    );

    let wrong = VmmPhysicalToken {
        id: token.id,
        bytes: token.bytes + 1,
    };
    assert!(
        child.confirm_quarantined_release(wrong).is_err(),
        "a size-mismatched release must fail closed"
    );
    assert_eq!(
        world
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
        5 << 30,
        "a refused release leaves the quarantine in place"
    );

    assert_eq!(
        child
            .confirm_quarantined_release(token)
            .expect("exact release"),
        1 << 30
    );
    assert_eq!(
        world
            .parent
            .domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
        6 << 30,
        "confirmed release restores the 1 GiB"
    );
    assert!(
        child.confirm_quarantined_release(token).is_err(),
        "double release must fail closed"
    );
}

#[test]
fn c5_negative_control_detects_and_shrinks_an_orphaned_child_leak() {
    let ops = vec![
        Op::Reserve { bytes: 3 << 30 },
        Op::Commit { slot: 0 },
        Op::DropGrant,
    ];
    let still_fails = |candidate: &[Op]| {
        let mut world = C5World::new_with_defect(Defect::ForgetOrphanChild);
        run_sequence(&mut world, candidate).is_err()
    };
    assert!(
        still_fails(&ops),
        "the injected orphan leak must be detected"
    );
    let shrunk = ddmin(&ops, |candidate| {
        let mut world = C5World::new_with_defect(Defect::ForgetOrphanChild);
        run_sequence(&mut world, candidate).is_err()
    });
    assert_eq!(
        shrunk.value.len(),
        2,
        "minimal leak is reserve + drop grant"
    );
    assert_one_minimal(&shrunk.value, |candidate| {
        let mut world = C5World::new_with_defect(Defect::ForgetOrphanChild);
        run_sequence(&mut world, candidate).is_err()
    });
}
