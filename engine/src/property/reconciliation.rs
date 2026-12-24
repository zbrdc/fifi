//! Generated sequences over the reconciliation authorities.
//!
//! The campaign drives the production handles a reclamation depends on. These are the ledger's
//! admission, the parent grant's category commitments and reservation version, the worker's
//! accounting slot, and the once-only settlement of an observation sequence. After every
//! operation the production state is compared with an independent reference model. The
//! per-category release bound itself stays covered by the residency production-caller
//! demonstration. This campaign covers who may state what, versioning, ownership, cancellation,
//! admission conservation and idempotence.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestRunner};

use crate::family::mem::accounting_report::{AccountingReport, AccountingSlot, CategoryAccounting};
use crate::family::mem::resource_ledger::{
    CategoryCommitment, CommittedAllocation, IssueWorkerGrantInput, IssuedWorkerGrantGuard,
    MemoryTopology, PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
};

use super::digest::SequenceDigest;
use super::model::{SequenceModel, run_sequence};
use super::report::{
    PropertyRun, bounded_cases, rotating_seed, rotating_seed_count, seed_for, started,
};

const DEVICE: PhysicalMemoryDomain = PhysicalMemoryDomain::DiscreteDevice;
const CATEGORY: ResourceCategory = ResourceCategory::GlobalKv;
const CAPACITY: u64 = 4096;
const RESERVED: u64 = 2048;
const WORKER: &str = "worker-1";
const OP_NAMES: [&str; 6] = [
    "finalize",
    "publish",
    "settle",
    "grow",
    "admit",
    "invalidate",
];

/// Deliberate weakenings used as negative controls: each must be detected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Defect {
    None,
    /// Accept an observation bound to an older commitment version.
    StaleEligible,
    /// Allow a sequence to settle more than once.
    DuplicateSettlement,
    /// Treat an unbound worker's report as authoritative.
    UnboundAuthorizes,
    /// Let admission exceed the device capacity.
    OverAdmit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Finalize {
        requirement: u64,
        outstanding: u64,
    },
    Publish {
        backed: u64,
        occupied: u64,
        live: u64,
        bound: bool,
    },
    Settle {
        sequence: u64,
    },
    Grow {
        requirement: u64,
    },
    Admit {
        bytes: u64,
    },
    Invalidate,
}

impl Op {
    fn index(self) -> usize {
        match self {
            Self::Finalize { .. } => 0,
            Self::Publish { .. } => 1,
            Self::Settle { .. } => 2,
            Self::Grow { .. } => 3,
            Self::Admit { .. } => 4,
            Self::Invalidate => 5,
        }
    }
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        (0u64..=RESERVED, 0u64..=512u64).prop_map(|(r, o)| Op::Finalize {
            requirement: r,
            outstanding: o,
        }),
        (
            0u64..=RESERVED,
            0u64..=RESERVED,
            0u64..=RESERVED,
            any::<bool>()
        )
            .prop_map(|(backed, occupied, live, bound)| Op::Publish {
                backed,
                occupied,
                live,
                bound,
            }),
        (0u64..=8u64).prop_map(|sequence| Op::Settle { sequence }),
        (0u64..=RESERVED).prop_map(|requirement| Op::Grow { requirement }),
        (0u64..=CAPACITY).prop_map(|bytes| Op::Admit { bytes }),
        Just(Op::Invalidate),
    ]
}

struct World {
    ledger: Arc<ResourceLedger>,
    grant: IssuedWorkerGrantGuard,
    slot: AccountingSlot,
    _allocation: CommittedAllocation,
    _seconds: Vec<CommittedAllocation>,
    _dir: tempfile::TempDir,
    defect: Defect,
    // Independent reference state.
    obligation: u64,
    version: u64,
    settled: u64,
    admitted: u64,
    requirement: u64,
    outstanding: u64,
    bound_reservation_version: Option<u64>,
    bound_identity: Option<(String, u64)>,
}

impl World {
    fn new(defect: Defect) -> Result<Self, String> {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let ledger = Arc::new(ResourceLedger::new(MemoryTopology::Discrete {
            device_capacity_bytes: CAPACITY,
            host_capacity_bytes: CAPACITY,
        }));
        ledger
            .attach_host_ledger(dir.path().join("host-ledger"), None, None)
            .map_err(|e| format!("attach host ledger: {e:?}"))?;
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "parent");
        let allocation = ledger
            .try_reserve(owner, DEVICE, CATEGORY, RESERVED)
            .map_err(|e| format!("reserve: {e}"))?
            .commit();
        let grant = ledger
            .issue_worker_grant(IssueWorkerGrantInput {
                device_key: None,
                strict_ceiling: false,
                authorized_bytes: [0; PhysicalMemoryDomain::COUNT],
                parent_backed_bytes: [0; PhysicalMemoryDomain::COUNT],
                unified_accel_authorized: 0,
                unified_accel_parent_backed: 0,
                commitment_version: 1,
                category_commitments: vec![CategoryCommitment {
                    domain: DEVICE,
                    category: CATEGORY,
                    requirement_bytes: RESERVED,
                    outstanding_credit_bytes: 0,
                }],
            })
            .map_err(|e| format!("issue grant: {e:?}"))?;
        let slot = AccountingSlot::new();
        slot.set_worker_instance(WORKER);
        Ok(Self {
            ledger,
            grant,
            slot,
            _allocation: allocation,
            _seconds: Vec::new(),
            _dir: dir,
            defect,
            obligation: RESERVED,
            version: 0,
            settled: 0,
            admitted: 0,
            requirement: RESERVED,
            outstanding: 0,
            bound_reservation_version: None,
            bound_identity: None,
        })
    }
}

impl SequenceModel for World {
    type Op = Op;

    fn apply(&mut self, op: &Op) -> Result<(), String> {
        match *op {
            Op::Finalize {
                requirement,
                outstanding,
            } => {
                let requirement = requirement.min(RESERVED);
                let outstanding = outstanding.min(RESERVED - requirement);
                self.grant
                    .set_category_commitment(CATEGORY, requirement, outstanding);
                if requirement != self.requirement || outstanding != self.outstanding {
                    self.version += 1;
                }
                self.requirement = requirement;
                self.outstanding = outstanding;
                self.obligation = requirement.saturating_add(outstanding);
            }
            Op::Grow { requirement } => {
                let requirement = requirement.min(RESERVED);
                self.grant.set_category_commitment(CATEGORY, requirement, 0);
                if requirement != self.requirement || self.outstanding != 0 {
                    self.version += 1;
                }
                self.requirement = requirement;
                self.outstanding = 0;
                self.obligation = requirement;
            }
            Op::Publish {
                backed,
                occupied,
                live,
                bound,
            } => {
                if bound {
                    let (id, commitment_version) = self.grant.commitment();
                    self.slot.set_reservation(&id, commitment_version);
                    self.bound_reservation_version = Some(self.version);
                    self.bound_identity = Some((id, commitment_version));
                }
                let report = AccountingReport {
                    worker_instance_id: WORKER.to_owned(),
                    reservation_id: None,
                    commitment_version: 0,
                    allocation_generation: 0,
                    snapshot_sequence: 0,
                    categories: vec![CategoryAccounting {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                        category: CATEGORY,
                        finalized_requirement_bytes: None,
                        backed_bytes: backed,
                        occupied_bytes: Some(occupied),
                        live_bytes: Some(live),
                        retained_bytes: None,
                        sidecar_bytes: None,
                        outstanding_credit_bytes: None,
                    }],
                };
                self.slot.publish_at(self.version, report);
            }
            Op::Settle { sequence } => {
                let claimed = self.grant.claim_sequence(sequence);
                let expect = if self.defect == Defect::DuplicateSettlement {
                    true
                } else {
                    sequence > self.settled
                };
                if claimed != expect {
                    return Err(format!(
                        "settlement: claim({sequence}) returned {claimed}, reference expected {expect}"
                    ));
                }
                self.settled = self.settled.max(sequence);
            }
            Op::Admit { bytes } => {
                let owner = self
                    .ledger
                    .register_owner(ResourceOwnerKind::Engine, "second");
                let room = CAPACITY.saturating_sub(RESERVED.saturating_add(self.admitted));
                let expect_ok = if self.defect == Defect::OverAdmit {
                    true
                } else {
                    bytes <= room
                };
                match self.ledger.try_reserve(owner, DEVICE, CATEGORY, bytes) {
                    Ok(reservation) => {
                        if !expect_ok {
                            return Err(format!(
                                "admission: {bytes} bytes admitted with only {room} bytes free"
                            ));
                        }
                        self._seconds.push(reservation.commit());
                        self.admitted = self.admitted.saturating_add(bytes);
                    }
                    Err(_) => {
                        if expect_ok {
                            return Err(format!(
                                "admission: {bytes} bytes refused with {room} bytes free"
                            ));
                        }
                    }
                }
            }
            Op::Invalidate => {
                self.slot.invalidate();
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        let version = self.grant.reservation_version();
        if version != self.version {
            return Err(format!(
                "reservation version {version} but reference has {}",
                self.version
            ));
        }
        let settled = self.grant.settled_sequence();
        if settled != self.settled {
            return Err(format!(
                "settled sequence {settled} but reference has {}",
                self.settled
            ));
        }
        let commitments = self.grant.category_commitments();
        let row = commitments
            .iter()
            .find(|c| c.category == CATEGORY)
            .ok_or_else(|| "the grant lost its category commitment".to_owned())?;
        let stated = row
            .requirement_bytes
            .saturating_add(row.outstanding_credit_bytes);
        if stated != self.obligation {
            return Err(format!(
                "stated obligation {stated} but reference has {}",
                self.obligation
            ));
        }
        if self.admitted.saturating_add(RESERVED) > CAPACITY {
            return Err("admission exceeded the device capacity".to_owned());
        }
        match self.slot.latest() {
            None => Ok(()),
            Some(report) => {
                if !report.binds_to(Some(WORKER)) {
                    return Err("a report bound to another worker instance".to_owned());
                }
                let bound = self.bound_identity.clone();
                let stamped = report.reservation_id.is_some();
                if stamped != bound.is_some() {
                    return Err(format!(
                        "binding: report stamped {stamped} but slot bound {bound:?}"
                    ));
                }
                if let Some((id, commitment_version)) = bound
                    && (report.reservation_id.as_deref() != Some(id.as_str())
                        || report.commitment_version != commitment_version)
                {
                    return Err(format!(
                        "binding: report carries {:?}@{} but was bound at {id}@{commitment_version}",
                        report.reservation_id, report.commitment_version
                    ));
                }
                if !stamped && report.commitment_version != 0 {
                    return Err("an unbound report carried a commitment version".to_owned());
                }
                let rows_ok = live_within(report.row(
                    crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                    CATEGORY,
                ));
                if report.invariant_holds() != rows_ok {
                    return Err(format!(
                        "invariant: report states {} but the figures say {rows_ok}",
                        report.invariant_holds()
                    ));
                }
                let eligible = report.authorizes(
                    crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                    CATEGORY,
                );
                // A weakened rule that lets an unbound report authorize must diverge from the
                // production authority, which refuses it.
                if self.defect == Defect::UnboundAuthorizes && !stamped && !eligible {
                    return Err(
                        "an unbound report was refused, so the weakened rule is unsound".to_owned(),
                    );
                }
                // A commitment change after the observation must be visible to the parent, which
                // is what lets it refuse the observation.
                let stale = self.bound_reservation_version != Some(version);
                if self.defect == Defect::StaleEligible && stale {
                    return Err("a commitment change did not invalidate the observation".to_owned());
                }
                Ok(())
            }
        }
    }
}

fn live_within(row: Option<&CategoryAccounting>) -> bool {
    row.is_some_and(|row| {
        let occupied = row.occupied_bytes.unwrap_or(0);
        let live = row.live_bytes.unwrap_or(0);
        live <= occupied && occupied <= row.backed_bytes
    })
}

fn run_campaign_with_seed(name: &'static str, cases: u32, seed: u64) -> bool {
    let started = started();
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let coverage = Cell::new([0u64; 6]);
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(&prop::collection::vec(op_strategy(), 0..=24), |ops| {
        for op in &ops {
            let mut counts = coverage.get();
            counts[op.index()] += 1;
            coverage.set(counts);
        }
        digest.borrow_mut().add(&ops);
        let mut world = World::new(Defect::None).map_err(TestCaseError::fail)?;
        run_sequence(&mut world, &ops).map_err(TestCaseError::fail)
    });
    let counts = coverage.get();
    let mut run = PropertyRun::new(
        name,
        seed,
        cases,
        started.elapsed(),
        OP_NAMES
            .iter()
            .zip(counts.iter())
            .map(|(name, count)| (*name, *count))
            .collect(),
    );
    run.sequence_digest = digest.into_inner().finish();
    run.result = if result.is_ok() { "ok" } else { "fail" };
    let ok = result.is_ok();
    if let Err(err) = result {
        eprintln!("reconciliation property failure: {err}");
    }
    run.finish();
    ok
}

#[test]
fn reconciliation_authorities_hold_over_generated_sequences() {
    let name = "reconciliation_authorities";
    assert!(
        run_campaign_with_seed(name, bounded_cases(), seed_for(name)),
        "the production reconciliation authorities diverged from the reference model"
    );
    for index in 0..rotating_seed_count() {
        assert!(
            run_campaign_with_seed(name, bounded_cases(), rotating_seed(name, index as u64)),
            "rotating seed {index} diverged"
        );
    }
}

#[test]
fn the_negative_controls_are_detected() {
    // A stale observation must not stay eligible once the commitment changes.
    let stale = [
        Op::Publish {
            backed: 1024,
            occupied: 512,
            live: 256,
            bound: true,
        },
        Op::Grow { requirement: 512 },
    ];
    let mut world = World::new(Defect::StaleEligible).expect("world");
    assert!(
        run_sequence(&mut world, &stale).is_err(),
        "stale acceptance went undetected"
    );

    let duplicate = [Op::Settle { sequence: 4 }, Op::Settle { sequence: 4 }];
    let mut world = World::new(Defect::DuplicateSettlement).expect("world");
    assert!(
        run_sequence(&mut world, &duplicate).is_err(),
        "duplicate settlement went undetected"
    );

    let unbound = [Op::Publish {
        backed: 1024,
        occupied: 512,
        live: 256,
        bound: false,
    }];
    let mut world = World::new(Defect::UnboundAuthorizes).expect("world");
    assert!(
        run_sequence(&mut world, &unbound).is_err(),
        "an unbound authorization went undetected"
    );

    let over = [Op::Admit { bytes: CAPACITY }];
    let mut world = World::new(Defect::OverAdmit).expect("world");
    assert!(
        run_sequence(&mut world, &over).is_err(),
        "over-admission went undetected"
    );
}
