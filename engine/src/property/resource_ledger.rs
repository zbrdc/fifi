//! Stateful property campaign for [`ResourceLedger`].
//!
//! The reference model is intentionally independent of the ledger's slot layout: it tracks
//! per-category physical metrics and per-owner domain arrays, then compares both views after
//! every operation. Failed admission and transfer operations must leave the entire snapshot
//! untouched, which is checked by comparing `ResourceLedgerSnapshot` values directly.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

use crate::family::mem::resource_ledger::{
    CommittedAllocation, LedgerReservation, MemoryTopology, PhysicalMemoryDomain, ResourceCategory,
    ResourceLedger, ResourceMetrics, ResourceOwnerId, ResourceOwnerKind,
};

use super::digest::SequenceDigest;
use super::model::{SequenceModel, run_sequence};
use super::report::{
    PropertyRun, bounded_cases, replay_hint, rotating_seed, rotating_seed_count, seed_for, started,
};
use super::shrink::ddmin;

const OWNERS: usize = 6;
const NVME_CAPACITY: u64 = 1024;
const OP_COUNT: usize = 10;
const OP_NAMES: [&str; OP_COUNT] = [
    "reserve",
    "commit",
    "commit_full",
    "split",
    "transfer_reservation",
    "transfer_allocation",
    "cancel_reservation",
    "drop_allocation",
    "update_occupancy",
    "remove_owner_overlay",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dom(pub u8);

impl Dom {
    fn prod(self) -> PhysicalMemoryDomain {
        PhysicalMemoryDomain::ALL[self.0 as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cat(pub u8);

impl Cat {
    fn prod(self) -> ResourceCategory {
        ResourceCategory::ALL[self.0 as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Topology {
    Discrete { device: u64, host: u64 },
    Unified { capacity: u64, accel: u64 },
}

impl Topology {
    fn memory(self) -> MemoryTopology {
        match self {
            Self::Discrete { device, host } => MemoryTopology::Discrete {
                device_capacity_bytes: device,
                host_capacity_bytes: host,
            },
            Self::Unified { capacity, accel } => MemoryTopology::Unified {
                unified_capacity_bytes: capacity,
                working_set_ceiling_bytes: (accel < capacity).then_some(accel),
            },
        }
    }

    fn is_unified(self) -> bool {
        matches!(self, Self::Unified { .. })
    }

    fn slot(self, dom: Dom) -> usize {
        match self {
            Self::Unified { .. } if dom.0 != 3 => 2,
            _ => dom.0 as usize,
        }
    }

    fn same_pool(self, a: Dom, b: Dom) -> bool {
        self.is_unified() && a.0 != 3 && b.0 != 3
    }

    fn capacity(self, dom: Dom) -> u64 {
        match self {
            Self::Discrete { device, host } => match dom.0 {
                0 => device,
                1 => host,
                2 => 0,
                _ => NVME_CAPACITY,
            },
            Self::Unified { capacity, accel } => match dom.0 {
                0 => accel.min(capacity),
                1 | 2 => capacity,
                _ => NVME_CAPACITY,
            },
        }
    }

    fn accel_cap(self) -> u64 {
        match self {
            Self::Discrete { device, .. } => device,
            Self::Unified { capacity, accel } => accel.min(capacity),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Defect {
    None,
    ForgetReservationOnCancel,
    ForgetAllocationOnDrop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Reserve {
        owner: u8,
        dom: Dom,
        cat: Cat,
        bytes: u16,
    },
    Commit {
        res: usize,
        backed: u16,
        occupied: u16,
        live: u16,
    },
    CommitFull {
        res: usize,
    },
    Split {
        res: usize,
        bytes: u16,
    },
    TransferReservation {
        res: usize,
        owner: u8,
        dom: Dom,
        cat: Cat,
    },
    TransferAllocation {
        alloc: usize,
        owner: u8,
        dom: Dom,
        cat: Cat,
    },
    CancelReservation {
        res: usize,
    },
    DropAllocation {
        alloc: usize,
    },
    UpdateOccupancy {
        alloc: usize,
        occupied: u16,
        live: u16,
    },
    RemoveOwnerOverlay {
        owner: u8,
    },
}

impl Op {
    fn index(&self) -> usize {
        match self {
            Self::Reserve { .. } => 0,
            Self::Commit { .. } => 1,
            Self::CommitFull { .. } => 2,
            Self::Split { .. } => 3,
            Self::TransferReservation { .. } => 4,
            Self::TransferAllocation { .. } => 5,
            Self::CancelReservation { .. } => 6,
            Self::DropAllocation { .. } => 7,
            Self::UpdateOccupancy { .. } => 8,
            Self::RemoveOwnerOverlay { .. } => 9,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Metric {
    backed: u64,
    occupied: u64,
    live: u64,
    credits: u64,
}

impl Metric {
    fn add(self, other: Self) -> Self {
        Self {
            backed: self.backed.saturating_add(other.backed),
            occupied: self.occupied.saturating_add(other.occupied),
            live: self.live.saturating_add(other.live),
            credits: self.credits.saturating_add(other.credits),
        }
    }

    fn max_component(self, other: Self) -> Self {
        Self {
            backed: self.backed.max(other.backed),
            occupied: self.occupied.max(other.occupied),
            live: self.live.max(other.live),
            credits: self.credits.max(other.credits),
        }
    }

    fn committed(self) -> u64 {
        self.backed.saturating_add(self.credits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResModel {
    owner: usize,
    dom: Dom,
    cat: Cat,
    bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocModel {
    owner: usize,
    dom: Dom,
    cat: Cat,
    backed: u64,
    occupied: u64,
    live: u64,
}

#[derive(Clone, Debug)]
struct OwnerModel {
    id: ResourceOwnerId,
    reserved: u64,
    backed: u64,
    occupied: u64,
    live: u64,
    domain_backed: [u64; 4],
    domain_reserved: [u64; 4],
}

#[derive(Clone, Debug)]
struct Model {
    topology: Topology,
    slots: [[Metric; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
    owners: Vec<OwnerModel>,
    reservations: Vec<Option<ResModel>>,
    allocations: Vec<Option<AllocModel>>,
    accel_reserved: u64,
    accel_backed: u64,
}

impl Model {
    fn new(topology: Topology, owners: Vec<OwnerModel>) -> Self {
        Self {
            topology,
            slots: [[Metric::default(); ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
            owners,
            reservations: Vec::new(),
            allocations: Vec::new(),
            accel_reserved: 0,
            accel_backed: 0,
        }
    }

    fn owner_index(&self, index: u8) -> Result<usize, String> {
        let index = usize::from(index);
        if index < self.owners.len() {
            Ok(index)
        } else {
            Err(format!(
                "owner index {index} is outside 0..{}",
                self.owners.len()
            ))
        }
    }

    fn is_accel(&self, dom: Dom) -> bool {
        self.topology.is_unified() && dom.0 == 0
    }

    fn reserve(&mut self, owner: usize, dom: Dom, cat: Cat, bytes: u64) {
        let slot = self.topology.slot(dom);
        self.slots[slot][usize::from(cat.0)].credits = self.slots[slot][usize::from(cat.0)]
            .credits
            .saturating_add(bytes);
        let owner_model = &mut self.owners[owner];
        owner_model.reserved = owner_model.reserved.saturating_add(bytes);
        owner_model.domain_reserved[usize::from(dom.0)] =
            owner_model.domain_reserved[usize::from(dom.0)].saturating_add(bytes);
        if self.is_accel(dom) {
            self.accel_reserved = self.accel_reserved.saturating_add(bytes);
        }
        self.reservations.push(Some(ResModel {
            owner,
            dom,
            cat,
            bytes,
        }));
    }

    fn release_reservation(&mut self, index: usize) {
        let Some(res) = self.reservations[index].take() else {
            return;
        };
        let slot = self.topology.slot(res.dom);
        self.slots[slot][usize::from(res.cat.0)].credits = self.slots[slot][usize::from(res.cat.0)]
            .credits
            .saturating_sub(res.bytes);
        let owner = &mut self.owners[res.owner];
        owner.reserved = owner.reserved.saturating_sub(res.bytes);
        owner.domain_reserved[usize::from(res.dom.0)] =
            owner.domain_reserved[usize::from(res.dom.0)].saturating_sub(res.bytes);
        if self.is_accel(res.dom) {
            self.accel_reserved = self.accel_reserved.saturating_sub(res.bytes);
        }
    }

    fn commit_reservation(&mut self, index: usize, backed: u64, occupied: u64, live: u64) {
        let Some(res) = self.reservations[index].take() else {
            return;
        };
        let slot = self.topology.slot(res.dom);
        self.slots[slot][usize::from(res.cat.0)].credits = self.slots[slot][usize::from(res.cat.0)]
            .credits
            .saturating_sub(res.bytes);
        let owner = &mut self.owners[res.owner];
        owner.reserved = owner.reserved.saturating_sub(res.bytes);
        owner.domain_reserved[usize::from(res.dom.0)] =
            owner.domain_reserved[usize::from(res.dom.0)].saturating_sub(res.bytes);
        if self.is_accel(res.dom) {
            self.accel_reserved = self.accel_reserved.saturating_sub(res.bytes);
            self.accel_backed = self.accel_backed.saturating_add(backed);
        }

        let occ = occupied.min(backed);
        let live = live.min(backed);
        let metric = &mut self.slots[slot][usize::from(res.cat.0)];
        metric.backed = metric.backed.saturating_add(backed);
        metric.occupied = metric.occupied.saturating_add(occ);
        metric.live = metric.live.saturating_add(live);
        let owner = &mut self.owners[res.owner];
        owner.backed = owner.backed.saturating_add(backed);
        owner.domain_backed[usize::from(res.dom.0)] =
            owner.domain_backed[usize::from(res.dom.0)].saturating_add(backed);
        owner.occupied = owner.occupied.saturating_add(occ);
        owner.live = owner.live.saturating_add(live);
        self.allocations.push(Some(AllocModel {
            owner: res.owner,
            dom: res.dom,
            cat: res.cat,
            backed,
            occupied: occ,
            live,
        }));
    }

    fn split_reservation(&mut self, index: usize, bytes: u64) {
        let Some(res) = self.reservations[index].as_mut() else {
            return;
        };
        res.bytes -= bytes;
        let child = ResModel {
            owner: res.owner,
            dom: res.dom,
            cat: res.cat,
            bytes,
        };
        self.reservations.push(Some(child));
    }

    fn transfer_reservation(&mut self, index: usize, owner: usize, dom: Dom, cat: Cat) {
        let Some(mut res) = self.reservations[index].take() else {
            return;
        };
        let from_slot = self.topology.slot(res.dom);
        self.slots[from_slot][usize::from(res.cat.0)].credits = self.slots[from_slot]
            [usize::from(res.cat.0)]
        .credits
        .saturating_sub(res.bytes);
        let from_owner = &mut self.owners[res.owner];
        from_owner.reserved = from_owner.reserved.saturating_sub(res.bytes);
        from_owner.domain_reserved[usize::from(res.dom.0)] =
            from_owner.domain_reserved[usize::from(res.dom.0)].saturating_sub(res.bytes);
        if self.is_accel(res.dom) {
            self.accel_reserved = self.accel_reserved.saturating_sub(res.bytes);
        }

        res.owner = owner;
        res.dom = dom;
        res.cat = cat;
        let to_slot = self.topology.slot(dom);
        self.slots[to_slot][usize::from(cat.0)].credits = self.slots[to_slot][usize::from(cat.0)]
            .credits
            .saturating_add(res.bytes);
        let to_owner = &mut self.owners[owner];
        to_owner.reserved = to_owner.reserved.saturating_add(res.bytes);
        to_owner.domain_reserved[usize::from(dom.0)] =
            to_owner.domain_reserved[usize::from(dom.0)].saturating_add(res.bytes);
        if self.is_accel(dom) {
            self.accel_reserved = self.accel_reserved.saturating_add(res.bytes);
        }
        self.reservations[index] = Some(res);
    }

    fn transfer_allocation(&mut self, index: usize, owner: usize, dom: Dom, cat: Cat) {
        let Some(mut alloc) = self.allocations[index].take() else {
            return;
        };
        let from_slot = self.topology.slot(alloc.dom);
        let from_metric = &mut self.slots[from_slot][usize::from(alloc.cat.0)];
        from_metric.backed = from_metric.backed.saturating_sub(alloc.backed);
        from_metric.occupied = from_metric.occupied.saturating_sub(alloc.occupied);
        from_metric.live = from_metric.live.saturating_sub(alloc.live);
        let from_owner = &mut self.owners[alloc.owner];
        from_owner.backed = from_owner.backed.saturating_sub(alloc.backed);
        from_owner.domain_backed[usize::from(alloc.dom.0)] =
            from_owner.domain_backed[usize::from(alloc.dom.0)].saturating_sub(alloc.backed);
        from_owner.occupied = from_owner.occupied.saturating_sub(alloc.occupied);
        from_owner.live = from_owner.live.saturating_sub(alloc.live);
        if self.is_accel(alloc.dom) {
            self.accel_backed = self.accel_backed.saturating_sub(alloc.backed);
        }

        alloc.owner = owner;
        alloc.dom = dom;
        alloc.cat = cat;
        let to_slot = self.topology.slot(dom);
        let to_metric = &mut self.slots[to_slot][usize::from(cat.0)];
        to_metric.backed = to_metric.backed.saturating_add(alloc.backed);
        to_metric.occupied = to_metric.occupied.saturating_add(alloc.occupied);
        to_metric.live = to_metric.live.saturating_add(alloc.live);
        let to_owner = &mut self.owners[owner];
        to_owner.backed = to_owner.backed.saturating_add(alloc.backed);
        to_owner.domain_backed[usize::from(dom.0)] =
            to_owner.domain_backed[usize::from(dom.0)].saturating_add(alloc.backed);
        to_owner.occupied = to_owner.occupied.saturating_add(alloc.occupied);
        to_owner.live = to_owner.live.saturating_add(alloc.live);
        if self.is_accel(dom) {
            self.accel_backed = self.accel_backed.saturating_add(alloc.backed);
        }
        self.allocations[index] = Some(alloc);
    }

    fn release_allocation(&mut self, index: usize) {
        let Some(alloc) = self.allocations[index].take() else {
            return;
        };
        let slot = self.topology.slot(alloc.dom);
        let metric = &mut self.slots[slot][usize::from(alloc.cat.0)];
        metric.backed = metric.backed.saturating_sub(alloc.backed);
        metric.occupied = metric.occupied.saturating_sub(alloc.occupied);
        metric.live = metric.live.saturating_sub(alloc.live);
        let owner = &mut self.owners[alloc.owner];
        owner.backed = owner.backed.saturating_sub(alloc.backed);
        owner.domain_backed[usize::from(alloc.dom.0)] =
            owner.domain_backed[usize::from(alloc.dom.0)].saturating_sub(alloc.backed);
        owner.occupied = owner.occupied.saturating_sub(alloc.occupied);
        owner.live = owner.live.saturating_sub(alloc.live);
        if self.is_accel(alloc.dom) {
            self.accel_backed = self.accel_backed.saturating_sub(alloc.backed);
        }
    }

    fn update_occupancy(&mut self, index: usize, occupied: u64, live: u64) {
        let Some(alloc) = self.allocations[index].as_mut() else {
            return;
        };
        let next_occ = occupied.min(alloc.backed);
        let next_live = live.min(alloc.backed);
        let slot = self.topology.slot(alloc.dom);
        let metric = &mut self.slots[slot][usize::from(alloc.cat.0)];
        metric.occupied = metric
            .occupied
            .saturating_sub(alloc.occupied)
            .saturating_add(next_occ);
        metric.live = metric
            .live
            .saturating_sub(alloc.live)
            .saturating_add(next_live);
        let owner = &mut self.owners[alloc.owner];
        owner.occupied = owner
            .occupied
            .saturating_sub(alloc.occupied)
            .saturating_add(next_occ);
        owner.live = owner
            .live
            .saturating_sub(alloc.live)
            .saturating_add(next_live);
        alloc.occupied = next_occ;
        alloc.live = next_live;
    }

    fn domain_metric(&self, domain: usize) -> Metric {
        let mut sum = Metric::default();
        for metric in &self.slots[domain] {
            sum = sum.add(*metric);
        }
        sum
    }

    fn effective_metric(&self) -> Metric {
        if !self.topology.is_unified() {
            let mut sum = Metric::default();
            for domain in 0..3 {
                sum = sum.add(self.domain_metric(domain));
            }
            return sum;
        }
        let mut sum = Metric::default();
        for cat in 0..ResourceCategory::COUNT {
            let mut component = Metric::default();
            for domain in 0..3 {
                component = component.max_component(self.slots[domain][cat]);
            }
            sum = sum.add(component);
        }
        sum
    }

    fn headroom(&self, dom: Dom) -> u64 {
        match self.topology {
            Topology::Discrete { .. } => self
                .topology
                .capacity(dom)
                .saturating_sub(self.domain_metric(usize::from(dom.0)).committed()),
            Topology::Unified { .. } => {
                if dom.0 == 3 {
                    self.topology
                        .capacity(dom)
                        .saturating_sub(self.domain_metric(3).committed())
                } else {
                    let pool = self
                        .topology
                        .capacity(Dom(2))
                        .saturating_sub(self.effective_metric().committed());
                    if dom.0 == 0 {
                        let accel_used = self
                            .domain_metric(0)
                            .committed()
                            .saturating_add(self.accel_reserved)
                            .saturating_add(self.accel_backed);
                        pool.min(self.topology.accel_cap().saturating_sub(accel_used))
                    } else {
                        pool
                    }
                }
            }
        }
    }
}

pub(super) struct LedgerWorld {
    ledger: Arc<ResourceLedger>,
    model: Model,
    reservations: Vec<Option<LedgerReservation>>,
    allocations: Vec<Option<CommittedAllocation>>,
    coverage: [u64; OP_COUNT],
    transitions: Vec<u64>,
    categories: Vec<u64>,
    rejections: [u64; 5],
    last_op: Option<usize>,
    defect: Defect,
}

impl LedgerWorld {
    pub(super) fn new(topology: Topology, defect: Defect) -> Self {
        let ledger = Arc::new(ResourceLedger::new(topology.memory()));
        ledger.set_local_nvme_capacity(Some(1024));
        let mut owners = Vec::with_capacity(OWNERS);
        for index in 0..OWNERS {
            let id = ledger.register_owner(ResourceOwnerKind::Engine, "property-p0");
            owners.push(OwnerModel {
                id,
                reserved: 0,
                backed: 0,
                occupied: 0,
                live: 0,
                domain_backed: [0; 4],
                domain_reserved: [0; 4],
            });
            let _ = index;
        }
        Self {
            model: Model::new(topology, owners),
            ledger,
            reservations: Vec::new(),
            allocations: Vec::new(),
            coverage: [0; OP_COUNT],
            transitions: vec![0; OP_COUNT * OP_COUNT],
            categories: vec![0; PhysicalMemoryDomain::COUNT * ResourceCategory::COUNT],
            rejections: [0; 5],
            last_op: None,
            defect,
        }
    }

    fn owner(&self, index: u8) -> Result<ResourceOwnerId, String> {
        let index = self.model.owner_index(index)?;
        Ok(self.model.owners[index].id)
    }

    fn owner_index_of(&self, id: ResourceOwnerId) -> Result<usize, String> {
        self.model
            .owners
            .iter()
            .position(|owner| owner.id == id)
            .ok_or_else(|| format!("owner {:?} is not registered", id))
    }

    fn reservation(&self, index: usize) -> Option<&LedgerReservation> {
        self.reservations.get(index).and_then(Option::as_ref)
    }

    fn check_metric(
        actual: &ResourceMetrics,
        expected: Metric,
        where_: &str,
        problems: &mut Vec<String>,
    ) {
        if actual.backed_bytes != expected.backed {
            problems.push(format!(
                "{where_}: backed actual={} expected={}",
                actual.backed_bytes, expected.backed
            ));
        }
        if actual.occupied_bytes != expected.occupied {
            problems.push(format!(
                "{where_}: occupied actual={} expected={}",
                actual.occupied_bytes, expected.occupied
            ));
        }
        if actual.live_bytes != expected.live {
            problems.push(format!(
                "{where_}: live actual={} expected={}",
                actual.live_bytes, expected.live
            ));
        }
        if actual.outstanding_credits != expected.credits {
            problems.push(format!(
                "{where_}: credits actual={} expected={}",
                actual.outstanding_credits, expected.credits
            ));
        }
        if actual.committed_physical_bytes() != expected.committed() {
            problems.push(format!(
                "{where_}: committed_physical actual={} expected={}",
                actual.committed_physical_bytes(),
                expected.committed()
            ));
        }
    }

    fn check(&self) -> Result<(), String> {
        let snap = self.ledger.snapshot();
        let mut problems = Vec::new();
        if snap.topology != self.model.topology.memory() {
            problems.push("topology mismatch".to_owned());
        }
        for domain in 0..PhysicalMemoryDomain::COUNT {
            for category in 0..ResourceCategory::COUNT {
                let actual = snap.category(
                    PhysicalMemoryDomain::ALL[domain],
                    ResourceCategory::ALL[category],
                );
                let expected = self.model.slots[domain][category];
                Self::check_metric(
                    &actual,
                    expected,
                    &format!("category[{domain}][{category}]"),
                    &mut problems,
                );
            }
        }
        for domain in 0..PhysicalMemoryDomain::COUNT {
            let actual = snap.domain(PhysicalMemoryDomain::ALL[domain]);
            let expected = self.model.domain_metric(domain);
            Self::check_metric(
                &actual,
                expected,
                &format!("domain[{domain}]"),
                &mut problems,
            );
        }
        Self::check_metric(
            &snap.effective_physical,
            self.model.effective_metric(),
            "effective_physical",
            &mut problems,
        );
        let expected_accel = self
            .model
            .accel_reserved
            .saturating_add(self.model.accel_backed);
        if snap.unified_accel_committed_bytes != expected_accel {
            problems.push(format!(
                "unified_accel_committed_bytes actual={} expected={expected_accel}",
                snap.unified_accel_committed_bytes
            ));
        }

        for owner in &self.model.owners {
            let Some(actual) = self.ledger.owner_snapshot(owner.id) else {
                problems.push(format!("owner {:?} missing from ledger", owner.id));
                continue;
            };
            if actual.reserved_credits_bytes != owner.reserved {
                problems.push(format!(
                    "owner {:?}: reserved actual={} expected={}",
                    owner.id, actual.reserved_credits_bytes, owner.reserved
                ));
            }
            if actual.backed_bytes != owner.backed {
                problems.push(format!(
                    "owner {:?}: backed actual={} expected={}",
                    owner.id, actual.backed_bytes, owner.backed
                ));
            }
            if actual.occupied_bytes != owner.occupied {
                problems.push(format!(
                    "owner {:?}: occupied actual={} expected={}",
                    owner.id, actual.occupied_bytes, owner.occupied
                ));
            }
            if actual.live_bytes != owner.live {
                problems.push(format!(
                    "owner {:?}: live actual={} expected={}",
                    owner.id, actual.live_bytes, owner.live
                ));
            }
            if actual.domain_backed != owner.domain_backed {
                problems.push(format!(
                    "owner {:?}: domain_backed actual={:?} expected={:?}",
                    owner.id, actual.domain_backed, owner.domain_backed
                ));
            }
            if actual.domain_reserved != owner.domain_reserved {
                problems.push(format!(
                    "owner {:?}: domain_reserved actual={:?} expected={:?}",
                    owner.id, actual.domain_reserved, owner.domain_reserved
                ));
            }
            if actual.backed_bytes != owner.domain_backed.iter().sum::<u64>() {
                problems.push(format!(
                    "owner {:?}: backed {} does not equal domain sum {}",
                    owner.id,
                    actual.backed_bytes,
                    owner.domain_backed.iter().sum::<u64>()
                ));
            }
            if actual.reserved_credits_bytes != owner.domain_reserved.iter().sum::<u64>() {
                problems.push(format!(
                    "owner {:?}: reserved {} does not equal domain sum {}",
                    owner.id,
                    actual.reserved_credits_bytes,
                    owner.domain_reserved.iter().sum::<u64>()
                ));
            }
            if actual.peak_live_bytes < actual.live_bytes {
                problems.push(format!(
                    "owner {:?}: peak_live {} is below live {}",
                    owner.id, actual.peak_live_bytes, actual.live_bytes
                ));
            }
        }

        for domain in 0..PhysicalMemoryDomain::COUNT {
            let dom = Dom(domain as u8);
            let prod = PhysicalMemoryDomain::ALL[domain];
            let actual_headroom = self.ledger.domain_headroom(prod);
            let expected_headroom = self.model.headroom(dom);
            if actual_headroom != expected_headroom {
                problems.push(format!(
                    "headroom[{domain}] actual={actual_headroom} expected={expected_headroom}"
                ));
            }
            let actual_capacity = self.ledger.domain_capacity(prod);
            let expected_capacity = self.model.topology.capacity(dom);
            if actual_capacity != expected_capacity {
                problems.push(format!(
                    "capacity[{domain}] actual={actual_capacity} expected={expected_capacity}"
                ));
            }
            let committed = self.model.domain_metric(domain).committed();
            if committed > expected_capacity {
                problems.push(format!(
                    "conservation[{domain}]: committed {committed} exceeds capacity {expected_capacity}"
                ));
            }
        }

        let effective = self.model.effective_metric();
        let owner_backed: u64 = self
            .model
            .owners
            .iter()
            .map(|owner| owner.domain_backed[0] + owner.domain_backed[1] + owner.domain_backed[2])
            .fold(0u64, u64::saturating_add);
        let owner_reserved: u64 = self
            .model
            .owners
            .iter()
            .map(|owner| {
                owner.domain_reserved[0] + owner.domain_reserved[1] + owner.domain_reserved[2]
            })
            .fold(0u64, u64::saturating_add);
        if effective.backed != owner_backed {
            problems.push(format!(
                "effective backed {} != owner sum {owner_backed}",
                effective.backed
            ));
        }
        if effective.credits != owner_reserved {
            problems.push(format!(
                "effective credits {} != owner sum {owner_reserved}",
                effective.credits
            ));
        }
        let pool_capacity = match self.model.topology {
            Topology::Discrete { device, host } => device.saturating_add(host),
            Topology::Unified { capacity, .. } => capacity,
        };
        if effective.committed() > pool_capacity {
            problems.push(format!(
                "effective committed {} exceeds physical pool {pool_capacity}",
                effective.committed()
            ));
        }
        if self.model.topology.is_unified()
            && self.model.accel_backed > self.model.topology.accel_cap()
        {
            problems.push(format!(
                "accelerator backing {} exceeds working-set ceiling {}",
                self.model.accel_backed,
                self.model.topology.accel_cap()
            ));
        }

        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("\n"))
        }
    }
}

impl SequenceModel for LedgerWorld {
    type Op = Op;

    fn apply(&mut self, op: &Op) -> Result<(), String> {
        self.coverage[op.index()] += 1;
        if let Some(previous) = self.last_op {
            self.transitions[previous * OP_COUNT + op.index()] += 1;
        }
        self.last_op = Some(op.index());
        match *op {
            Op::Reserve {
                owner,
                dom,
                cat,
                bytes,
            } => {
                let owner = self.owner(owner)?;
                self.categories
                    [usize::from(cat.0) * PhysicalMemoryDomain::COUNT + usize::from(dom.0)] += 1;
                let bytes = u64::from(bytes);
                let headroom = self.model.headroom(dom);
                let predicted = bytes <= headroom;
                let before = self.ledger.snapshot();
                match self
                    .ledger
                    .try_reserve(owner, dom.prod(), cat.prod(), bytes)
                {
                    Ok(reservation) => {
                        if !predicted {
                            return Err(format!(
                                "reserve admitted {bytes} bytes with model headroom {headroom}"
                            ));
                        }
                        let owner_index = self.owner_index_of(owner)?;
                        self.model.reserve(owner_index, dom, cat, bytes);
                        self.reservations.push(Some(reservation));
                    }
                    Err(error) => {
                        self.rejections[0] += 1;
                        if predicted {
                            return Err(format!(
                                "reserve refused {bytes} bytes with model headroom {headroom}: {error}"
                            ));
                        }
                        if error.available_bytes != headroom {
                            return Err(format!(
                                "reserve refusal reports available={} but model headroom={headroom}",
                                error.available_bytes
                            ));
                        }
                        let after = self.ledger.snapshot();
                        if before != after {
                            return Err("failed reserve mutated the ledger snapshot".to_owned());
                        }
                    }
                }
            }
            Op::Commit {
                res,
                backed,
                occupied,
                live,
            } => {
                let Some(model_res) = self.model.reservations.get(res).and_then(Option::as_ref)
                else {
                    if self.reservation(res).is_some() {
                        return Err(format!(
                            "reservation {res} exists in production but not in model"
                        ));
                    }
                    return Ok(());
                };
                let model_res = *model_res;
                let backed = u64::from(backed);
                let occupied = u64::from(occupied);
                let live = u64::from(live);
                let extra = backed.saturating_sub(model_res.bytes);
                let predicted = extra <= self.model.headroom(model_res.dom);
                let before = self.ledger.snapshot();
                let Some(handle) = self.reservations.get_mut(res).and_then(Option::take) else {
                    return Err(format!(
                        "reservation {res} exists in model but not in production"
                    ));
                };
                match handle.commit_bytes(backed, occupied, live) {
                    Ok(allocation) => {
                        if !predicted {
                            return Err(format!(
                                "commit admitted {backed} bytes (extra {extra}) with headroom {}",
                                self.model.headroom(model_res.dom)
                            ));
                        }
                        self.model.commit_reservation(res, backed, occupied, live);
                        self.allocations.push(Some(allocation));
                    }
                    Err((handle, error)) => {
                        self.rejections[1] += 1;
                        if predicted {
                            return Err(format!(
                                "commit refused {backed} bytes (extra {extra}) with headroom {}: {error}",
                                self.model.headroom(model_res.dom)
                            ));
                        }
                        self.reservations[res] = Some(handle);
                        let after = self.ledger.snapshot();
                        if before != after {
                            return Err("failed commit mutated the ledger snapshot".to_owned());
                        }
                    }
                }
            }
            Op::CommitFull { res } => {
                let Some(model_res) = self.model.reservations.get(res).and_then(Option::as_ref)
                else {
                    return Ok(());
                };
                let model_res = *model_res;
                let bytes = model_res.bytes;
                let Some(handle) = self.reservations.get_mut(res).and_then(Option::take) else {
                    return Err(format!(
                        "reservation {res} exists in model but not in production"
                    ));
                };
                let allocation = handle.commit();
                self.model.commit_reservation(res, bytes, bytes, bytes);
                self.allocations.push(Some(allocation));
            }
            Op::Split { res, bytes } => {
                let Some(model_res) = self.model.reservations.get(res).and_then(Option::as_ref)
                else {
                    return Ok(());
                };
                let model_res = *model_res;
                let bytes = u64::from(bytes);
                let predicted = bytes <= model_res.bytes;
                let before = self.ledger.snapshot();
                let Some(mut handle) = self.reservations.get_mut(res).and_then(Option::take) else {
                    return Err(format!(
                        "reservation {res} exists in model but not in production"
                    ));
                };
                match handle.split(bytes) {
                    Ok(child) => {
                        if !predicted {
                            return Err(format!(
                                "split admitted {bytes} bytes from reservation of {}",
                                model_res.bytes
                            ));
                        }
                        self.reservations[res] = Some(handle);
                        if bytes == 0 {
                            // Production returns an inactive child and dropping it is a
                            // no-op; the reference model must not gain a handle either.
                            drop(child);
                        } else {
                            self.model.split_reservation(res, bytes);
                            self.reservations.push(Some(child));
                        }
                    }
                    Err(error) => {
                        self.rejections[2] += 1;
                        if predicted {
                            return Err(format!(
                                "split refused {bytes} bytes from reservation of {}: {error}",
                                model_res.bytes
                            ));
                        }
                        self.reservations[res] = Some(handle);
                        let after = self.ledger.snapshot();
                        if before != after {
                            return Err("failed split mutated the ledger snapshot".to_owned());
                        }
                    }
                }
            }
            Op::TransferReservation {
                res,
                owner,
                dom,
                cat,
            } => {
                let Some(model_res) = self.model.reservations.get(res).and_then(Option::as_ref)
                else {
                    return Ok(());
                };
                let model_res = *model_res;
                let owner = self.owner(owner)?;
                let owner_index = self.owner_index_of(owner)?;
                let same =
                    model_res.owner == owner_index && model_res.dom == dom && model_res.cat == cat;
                let predicted = same
                    || model_res.dom == dom
                    || (self.model.topology.same_pool(model_res.dom, dom)
                        && (dom.0 != 0 || model_res.bytes <= self.model.headroom(dom)))
                    || model_res.bytes <= self.model.headroom(dom);
                let before = self.ledger.snapshot();
                let Some(mut handle) = self.reservations.get_mut(res).and_then(Option::take) else {
                    return Err(format!(
                        "reservation {res} exists in model but not in production"
                    ));
                };
                match handle.try_transfer(owner, dom.prod(), cat.prod()) {
                    Ok(()) => {
                        if !predicted {
                            return Err(format!(
                                "reservation transfer admitted {} bytes to {:?} with headroom {}",
                                model_res.bytes,
                                dom,
                                self.model.headroom(dom)
                            ));
                        }
                        self.model.transfer_reservation(res, owner_index, dom, cat);
                        self.reservations[res] = Some(handle);
                    }
                    Err(error) => {
                        self.rejections[3] += 1;
                        if predicted {
                            return Err(format!(
                                "reservation transfer refused {} bytes to {:?}: {error}",
                                model_res.bytes, dom
                            ));
                        }
                        self.reservations[res] = Some(handle);
                        let after = self.ledger.snapshot();
                        if before != after {
                            return Err("failed reservation transfer mutated the ledger snapshot"
                                .to_owned());
                        }
                    }
                }
            }
            Op::TransferAllocation {
                alloc,
                owner,
                dom,
                cat,
            } => {
                let Some(model_alloc) = self.model.allocations.get(alloc).and_then(Option::as_ref)
                else {
                    return Ok(());
                };
                let model_alloc = *model_alloc;
                let owner = self.owner(owner)?;
                let owner_index = self.owner_index_of(owner)?;
                let same = model_alloc.owner == owner_index
                    && model_alloc.dom == dom
                    && model_alloc.cat == cat;
                let predicted = same
                    || model_alloc.dom == dom
                    || (self.model.topology.same_pool(model_alloc.dom, dom)
                        && (dom.0 != 0 || model_alloc.backed <= self.model.headroom(dom)))
                    || model_alloc.backed <= self.model.headroom(dom);
                let before = self.ledger.snapshot();
                let Some(mut handle) = self.allocations.get_mut(alloc).and_then(Option::take)
                else {
                    return Err(format!(
                        "allocation {alloc} exists in model but not in production"
                    ));
                };
                match handle.try_transfer(owner, dom.prod(), cat.prod()) {
                    Ok(()) => {
                        if !predicted {
                            return Err(format!(
                                "allocation transfer admitted {} bytes to {:?} with headroom {}",
                                model_alloc.backed,
                                dom,
                                self.model.headroom(dom)
                            ));
                        }
                        self.model.transfer_allocation(alloc, owner_index, dom, cat);
                        self.allocations[alloc] = Some(handle);
                    }
                    Err(error) => {
                        self.rejections[4] += 1;
                        if predicted {
                            return Err(format!(
                                "allocation transfer refused {} bytes to {:?}: {error}",
                                model_alloc.backed, dom
                            ));
                        }
                        self.allocations[alloc] = Some(handle);
                        let after = self.ledger.snapshot();
                        if before != after {
                            return Err(
                                "failed allocation transfer mutated the ledger snapshot".to_owned()
                            );
                        }
                    }
                }
            }
            Op::CancelReservation { res } => {
                if let Some(handle) = self.reservations.get_mut(res).and_then(Option::take) {
                    if self.defect == Defect::ForgetReservationOnCancel {
                        std::mem::forget(handle);
                    } else {
                        handle.cancel();
                    }
                    self.model.release_reservation(res);
                }
            }
            Op::DropAllocation { alloc } => {
                if let Some(allocation) = self.allocations.get_mut(alloc).and_then(Option::take) {
                    if self.defect == Defect::ForgetAllocationOnDrop {
                        std::mem::forget(allocation);
                    } else {
                        drop(allocation);
                    }
                    self.model.release_allocation(alloc);
                }
            }
            Op::UpdateOccupancy {
                alloc,
                occupied,
                live,
            } => {
                if let Some(handle) = self.allocations.get_mut(alloc).and_then(Option::as_mut) {
                    let occupied = u64::from(occupied);
                    let live = u64::from(live);
                    handle.update_occupancy(occupied, live);
                    self.model.update_occupancy(alloc, occupied, live);
                }
            }
            Op::RemoveOwnerOverlay { owner } => {
                let owner = self.owner(owner)?;
                let before = self.ledger.snapshot();
                self.ledger.remove_owner_overlay(owner);
                let after = self.ledger.snapshot();
                if before != after {
                    return Err("remove_owner_overlay mutated a ledger without overlays".to_owned());
                }
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        self.check()
    }
}

fn dom_strategy() -> impl Strategy<Value = Dom> {
    (0u8..4).prop_map(Dom)
}

fn cat_strategy() -> impl Strategy<Value = Cat> {
    (0u8..10).prop_map(Cat)
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        10 => (0u8..OWNERS as u8, dom_strategy(), cat_strategy(), 1u16..=512).prop_map(
            |(owner, dom, cat, bytes)| Op::Reserve { owner, dom, cat, bytes }
        ),
        8 => (0usize..24, 1u16..=512, 0u16..=512, 0u16..=512).prop_map(
            |(res, backed, occupied, live)| Op::Commit { res, backed, occupied, live }
        ),
        4 => (0usize..24).prop_map(|res| Op::CommitFull { res }),
        4 => (0usize..24, 0u16..=512).prop_map(|(res, bytes)| Op::Split { res, bytes }),
        5 => (0usize..24, 0u8..OWNERS as u8, dom_strategy(), cat_strategy()).prop_map(
            |(res, owner, dom, cat)| Op::TransferReservation { res, owner, dom, cat }
        ),
        5 => (0usize..24, 0u8..OWNERS as u8, dom_strategy(), cat_strategy()).prop_map(
            |(alloc, owner, dom, cat)| Op::TransferAllocation { alloc, owner, dom, cat }
        ),
        6 => (0usize..24).prop_map(|res| Op::CancelReservation { res }),
        6 => (0usize..24).prop_map(|alloc| Op::DropAllocation { alloc }),
        4 => (0usize..24, 0u16..=512, 0u16..=512).prop_map(
            |(alloc, occupied, live)| Op::UpdateOccupancy { alloc, occupied, live }
        ),
        1 => (0u8..OWNERS as u8).prop_map(|owner| Op::RemoveOwnerOverlay { owner }),
    ]
}

const REJECTION_NAMES: [&str; 5] = [
    "reserve",
    "commit",
    "split",
    "transfer_reservation",
    "transfer_allocation",
];

#[derive(Clone)]
struct LedgerCoverage {
    transitions: Vec<u64>,
    categories: Vec<u64>,
    rejections: [u64; 5],
}

impl LedgerCoverage {
    fn new() -> Self {
        Self {
            transitions: vec![0; OP_COUNT * OP_COUNT],
            categories: vec![0; PhysicalMemoryDomain::COUNT * ResourceCategory::COUNT],
            rejections: [0; 5],
        }
    }

    fn merge(&mut self, world: &LedgerWorld) {
        for (destination, source) in self.transitions.iter_mut().zip(&world.transitions) {
            *destination = destination.saturating_add(*source);
        }
        for (destination, source) in self.categories.iter_mut().zip(&world.categories) {
            *destination = destination.saturating_add(*source);
        }
        for (destination, source) in self.rejections.iter_mut().zip(&world.rejections) {
            *destination = destination.saturating_add(*source);
        }
    }

    fn transition_report(&self) -> Vec<(String, u64)> {
        let mut report = Vec::new();
        for (index, count) in self.transitions.iter().enumerate() {
            if *count > 0 {
                report.push((
                    format!(
                        "{}>{}",
                        OP_NAMES[index / OP_COUNT],
                        OP_NAMES[index % OP_COUNT]
                    ),
                    *count,
                ));
            }
        }
        report
    }

    fn category_report(&self) -> Vec<(String, u64)> {
        let mut report = Vec::new();
        for (index, count) in self.categories.iter().enumerate() {
            if *count > 0 {
                report.push((format!("cat{}dom{}", index / 4, index % 4), *count));
            }
        }
        report
    }

    fn rejection_report(&self) -> Vec<(&'static str, u64)> {
        REJECTION_NAMES
            .iter()
            .zip(self.rejections)
            .filter(|(_, count)| *count > 0)
            .map(|(name, count)| (*name, count))
            .collect()
    }
}

struct CampaignOutcome {
    coverage: [u64; OP_COUNT],
    digest: String,
}

fn run_campaign(name: &'static str, topology: Topology, cases: u32) -> CampaignOutcome {
    run_campaign_with_seed(name, topology, cases, seed_for(name))
}

fn run_campaign_with_seed(
    name: &'static str,
    topology: Topology,
    cases: u32,
    seed: u64,
) -> CampaignOutcome {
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
    let extra = RefCell::new(LedgerCoverage::new());
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(&prop::collection::vec(op_strategy(), 0..=40), |ops| {
        for op in &ops {
            let mut counts = coverage.get();
            counts[op.index()] += 1;
            coverage.set(counts);
        }
        digest.borrow_mut().add(&ops);
        let mut world = LedgerWorld::new(topology, Defect::None);
        let outcome = run_sequence(&mut world, &ops);
        extra.borrow_mut().merge(&world);
        match outcome {
            Ok(()) => Ok(()),
            Err(reason) => Err(TestCaseError::fail(reason)),
        }
    });
    let elapsed = started.elapsed();
    let counts = coverage.get();
    let digest = digest.into_inner().finish();
    let extra = extra.into_inner();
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
        transitions: extra.transition_report(),
        categories: extra.category_report(),
        rejections: extra.rejection_report(),
        sequence_digest: digest.clone(),
        shrink: None,
        result: if result.is_ok() { "ok" } else { "fail" },
    };
    run.finish();
    match result {
        Ok(()) => CampaignOutcome {
            coverage: counts,
            digest,
        },
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => {
            let shrunk = ddmin(&minimal, |candidate| {
                let mut world = LedgerWorld::new(topology, Defect::None);
                run_sequence(&mut world, candidate).is_err()
            });
            let still_fails = {
                let mut world = LedgerWorld::new(topology, Defect::None);
                run_sequence(&mut world, &shrunk.value).err()
            };
            panic!(
                "property {name} failed: {reason}\nproptest minimal: {minimal:#?}\n\
                 ddmin minimal ({} attempts): {:?}\nstill fails: {still_fails:?}\n\
                 digest: {digest}\n{}",
                shrunk.attempts,
                shrunk.value,
                replay_hint(name, seed, &shrunk.value)
            );
        }
    }
}

#[test]
fn discrete_ledger_sequences_preserve_conservation_ownership_and_atomicity() {
    let outcome = run_campaign(
        "resource_ledger.discrete",
        Topology::Discrete {
            device: 1024,
            host: 2048,
        },
        bounded_cases(),
    );
    for (index, name) in OP_NAMES.iter().enumerate() {
        assert!(
            outcome.coverage[index] > 0,
            "operation {name} was never generated"
        );
    }
}

#[test]
fn unified_ledger_sequences_preserve_pool_and_accelerator_ceilings() {
    let outcome = run_campaign(
        "resource_ledger.unified",
        Topology::Unified {
            capacity: 4096,
            accel: 2048,
        },
        bounded_cases(),
    );
    for (index, name) in OP_NAMES.iter().enumerate() {
        assert!(
            outcome.coverage[index] > 0,
            "operation {name} was never generated"
        );
    }
}

#[test]
fn extended_ledger_campaign_is_opt_in() {
    if std::env::var_os("FIFI_PROPERTY_EXTENDED").is_none() {
        return;
    }
    let outcome = run_campaign(
        "resource_ledger.extended",
        Topology::Discrete {
            device: 2048,
            host: 4096,
        },
        super::report::extended_cases(),
    );
    for (index, name) in OP_NAMES.iter().enumerate() {
        assert!(
            outcome.coverage[index] > 0,
            "operation {name} was never generated"
        );
    }
}

#[test]
fn fixed_seed_replay_reproduces_operation_digest() {
    let outcome = run_campaign_with_seed(
        "resource_ledger.discrete",
        Topology::Discrete {
            device: 1024,
            host: 2048,
        },
        // Replay identity is a function of the seed and the case count. Pin the qualified
        // 256-case budget so an extended surface cannot change the digest under this test.
        256,
        17655755745650239764,
    );
    assert_eq!(
        outcome.digest, "ab61d349d2d34fee87e7b8e37a479155ec2afc121d79c95dcdfa26a205d671b9",
        "a fixed seed must reproduce the exact generated operation-sequence digest"
    );
}

#[test]
fn rotating_seed_exploration_is_opt_in() {
    let seeds = rotating_seed_count();
    if seeds == 0 {
        return;
    }
    for index in 0..seeds {
        let outcome = run_campaign_with_seed(
            "resource_ledger.rotating",
            Topology::Discrete {
                device: 1024,
                host: 2048,
            },
            bounded_cases(),
            rotating_seed("resource_ledger.rotating", u64::from(index)),
        );
        for (index, name) in OP_NAMES.iter().enumerate() {
            assert!(
                outcome.coverage[index] > 0,
                "rotating seed generated no {name} operations"
            );
        }
    }
}

fn directed_world(topology: Topology) -> LedgerWorld {
    LedgerWorld::new(topology, Defect::None)
}

fn directed_apply(world: &mut LedgerWorld, op: Op) {
    world
        .apply(&op)
        .unwrap_or_else(|reason| panic!("directed {op:?} failed: {reason}"));
    world
        .check()
        .unwrap_or_else(|reason| panic!("directed {op:?} broke an invariant: {reason}"));
}

#[test]
fn directed_ledger_arithmetic_boundaries_are_covered() {
    // Exact capacity, capacity + 1, and the one-byte commit boundary.
    let mut world = directed_world(Topology::Discrete {
        device: 1024,
        host: 2048,
    });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 1024,
        },
    );
    directed_apply(&mut world, Op::CommitFull { res: 0 });
    directed_apply(&mut world, Op::DropAllocation { alloc: 0 });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 1,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 1025,
        },
    );
    assert_eq!(world.rejections[0], 1, "capacity + 1 must be refused");

    // Commit exactly the remaining headroom, then one byte past it.
    let mut world = directed_world(Topology::Discrete {
        device: 1024,
        host: 2048,
    });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 512,
        },
    );
    directed_apply(
        &mut world,
        Op::Commit {
            res: 0,
            backed: 1024,
            occupied: 0,
            live: 0,
        },
    );
    directed_apply(&mut world, Op::DropAllocation { alloc: 0 });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 512,
        },
    );
    directed_apply(
        &mut world,
        Op::Commit {
            res: 1,
            backed: 1025,
            occupied: 0,
            live: 0,
        },
    );
    assert_eq!(
        world.rejections[1], 1,
        "headroom + 1 commit must be refused"
    );
    directed_apply(&mut world, Op::CancelReservation { res: 1 });

    // Split zero, full, and one byte past the reservation.
    let mut world = directed_world(Topology::Discrete {
        device: 1024,
        host: 2048,
    });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 512,
        },
    );
    directed_apply(&mut world, Op::Split { res: 0, bytes: 0 });
    directed_apply(&mut world, Op::Split { res: 0, bytes: 512 });
    directed_apply(&mut world, Op::Split { res: 0, bytes: 513 });
    assert_eq!(
        world.rejections[2], 1,
        "split past the reservation must be refused"
    );
    directed_apply(&mut world, Op::CancelReservation { res: 0 });
    directed_apply(&mut world, Op::CancelReservation { res: 1 });

    // Transfer into a full destination pool is refused.
    let mut world = directed_world(Topology::Discrete {
        device: 1024,
        host: 2048,
    });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 1024,
        },
    );
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 1,
            dom: Dom(1),
            cat: Cat(0),
            bytes: 1024,
        },
    );
    directed_apply(
        &mut world,
        Op::TransferReservation {
            res: 1,
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
        },
    );
    assert_eq!(
        world.rejections[3], 1,
        "transfer into a full device pool must be refused"
    );

    // Unified: the accelerator working-set ceiling is independent of the pool.
    let mut world = directed_world(Topology::Unified {
        capacity: 4096,
        accel: 2048,
    });
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
            bytes: 2048,
        },
    );
    directed_apply(
        &mut world,
        Op::Reserve {
            owner: 1,
            dom: Dom(1),
            cat: Cat(0),
            bytes: 2048,
        },
    );
    directed_apply(
        &mut world,
        Op::TransferReservation {
            res: 1,
            owner: 0,
            dom: Dom(0),
            cat: Cat(0),
        },
    );
    assert_eq!(
        world.rejections[3], 1,
        "transfer into a full accelerator ceiling must be refused"
    );
    directed_apply(
        &mut world,
        Op::TransferReservation {
            res: 1,
            owner: 0,
            dom: Dom(2),
            cat: Cat(0),
        },
    );
}
