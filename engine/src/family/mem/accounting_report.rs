//! The worker-to-parent accounting report: one immutable snapshot of what an execution owner
//! committed, published at a lifecycle boundary and validated by the parent against the
//! reservation it holds.
//!
//! This is a contract, not a ledger. Every figure here is owned by an existing owner — the
//! backing allocator for backed bytes, the state allocation owner for occupancy, the reference
//! and retention owners for live and retained bytes, the planning contract for the finalized
//! requirement and `ResourceLedger` for outstanding credits. A figure no owner tracks is
//! reported as absent, and an absent figure is never read as zero: the parent keeps its
//! conservative commitment for that category.
//!
//! A report never releases anything by itself. Reclamation requires confirmed backing
//! reclamation or an explicitly relinquished admission commitment, decided by the existing
//! resource owner.

use serde::{Deserialize, Serialize};

use crate::family::mem::resource_ledger::ResourceCategory;

/// One resource category inside a report.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct CategoryAccounting {
    /// The physical domain this row describes, so a row is never applied to another domain's
    /// allocation once residency is hierarchical.
    pub(crate) domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    /// The category this row describes, so a report is never applied to another reservation.
    pub(crate) category: ResourceCategory,
    /// The resolved requirement for the admitted configuration, when the planning contract
    /// states one for this category.
    pub(crate) finalized_requirement_bytes: Option<u64>,
    /// Physical memory currently committed to the resource.
    pub(crate) backed_bytes: u64,
    /// Physical backing containing materialized, valid state.
    pub(crate) occupied_bytes: Option<u64>,
    /// Occupied backing protected by active execution, readers, writers, pins or outstanding
    /// device operations. Absent when no owner tracks reference lifecycle for this category.
    pub(crate) live_bytes: Option<u64>,
    /// Occupied backing under a preservation obligation. Overlaps `live_bytes`; the two are
    /// never added together.
    pub(crate) retained_bytes: Option<u64>,
    /// Separately attributable metadata and auxiliary backing.
    pub(crate) sidecar_bytes: Option<u64>,
    /// Committed future allocation obligations not yet settled.
    pub(crate) outstanding_credit_bytes: Option<u64>,
}

impl CategoryAccounting {
    /// The lifecycle invariant, checked only over the figures this report carries:
    /// `0 <= live <= occupied <= backed`. An absent figure is not a violation; it withholds the
    /// authority the parent would otherwise have.
    pub(crate) fn invariant_holds(&self) -> bool {
        if let Some(occupied) = self.occupied_bytes
            && occupied > self.backed_bytes
        {
            return false;
        }
        if let (Some(live), Some(occupied)) = (self.live_bytes, self.occupied_bytes)
            && live > occupied
        {
            return false;
        }
        true
    }

    /// Whether this row carries everything the parent needs to reason about reclamation.
    /// A row that does not is retained conservatively rather than refused.
    pub(crate) fn is_complete(&self) -> bool {
        self.occupied_bytes.is_some() && self.live_bytes.is_some()
    }
}

/// One immutable snapshot, published by the execution owner at a lifecycle boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AccountingReport {
    /// The worker instance that produced it, distinct across restarts.
    pub(crate) worker_instance_id: String,
    /// The parent admission commitment this allocation belongs to, when the worker was told it.
    pub(crate) reservation_id: Option<String>,
    /// The parent's commitment version this report was produced against. A report whose version
    /// no longer matches the parent's current commitment is stale and authorizes nothing.
    pub(crate) commitment_version: u64,
    /// The physical backing generation this snapshot describes.
    pub(crate) allocation_generation: u64,
    /// Orders occupancy, reference and lifecycle changes that leave the backing unchanged.
    pub(crate) snapshot_sequence: u64,
    pub(crate) categories: Vec<CategoryAccounting>,
}

impl AccountingReport {
    /// Every category row must satisfy the invariant. The report as a whole is refused when one
    /// does not; the parent keeps its commitments and diagnoses.
    pub(crate) fn invariant_holds(&self) -> bool {
        self.categories
            .iter()
            .all(CategoryAccounting::invariant_holds)
    }

    /// Whether this report was produced by the worker instance the parent currently holds. A
    /// report from a superseded instance is never applied, so a restart cannot settle the
    /// commitments of the worker it replaced.
    pub(crate) fn binds_to(&self, worker_instance_id: Option<&str>) -> bool {
        match worker_instance_id {
            Some(expected) => self.worker_instance_id == expected,
            None => false,
        }
    }

    /// Whether this report may authorize reconciliation at all.
    ///
    /// A report never releases by itself: reclamation follows confirmed backing reclamation or an
    /// explicitly relinquished admission commitment, decided by the resource owner. Beyond that,
    /// the parent cannot bind a report that names no reservation, and cannot reason about a
    /// category whose occupancy and liveness no owner reported. Either gap keeps the commitment.
    /// Whether this report can authorize reconciliation for one category: the reservation is
    /// bound, the lifecycle invariant holds, and this category's row is present and complete.
    ///
    /// Authorization is per category on purpose. A category this report cannot account for keeps
    /// its commitment, and one it can account for does not wait on the others.
    pub(crate) fn authorizes(
        &self,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> bool {
        self.reservation_id.is_some()
            && self.invariant_holds()
            && self
                .row(domain, category)
                .is_some_and(CategoryAccounting::is_complete)
    }

    /// The row for one domain and category, when the report carries it.
    pub(crate) fn row(
        &self,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> Option<&CategoryAccounting> {
        self.categories
            .iter()
            .find(|row| row.domain == domain && row.category == category)
    }
}

/// An owner that states accounting at its lifecycle boundary. Most owners own no publication
/// point and keep the defaults.
pub(crate) trait AccountingOwner {
    /// This owner's accounting publication point, when it owns one.
    fn accounting_slot(&self) -> Option<AccountingSlot> {
        None
    }

    /// Publish at an owner-thread lifecycle boundary. The default publishes nothing.
    fn publish_accounting(&self) -> bool {
        false
    }
}

/// Forward [`AccountingOwner`] to a single field, a generic wrapper's field, or the active
/// variant of a two-variant driver enum. Keeping the forwarding rule here leaves the model tree
/// with one line per wrapper rather than a copy of the two methods each.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
macro_rules! forward_accounting_owner {
    ([$($generics:tt)*] $ty:ty, $($field:ident).+) => {
        impl<$($generics)*> $crate::family::mem::accounting_report::AccountingOwner for $ty {
            fn accounting_slot(
                &self,
            ) -> Option<$crate::family::mem::accounting_report::AccountingSlot> {
                $crate::family::mem::accounting_report::AccountingOwner::accounting_slot(
                    &self.$($field).+,
                )
            }

            fn publish_accounting(&self) -> bool {
                $crate::family::mem::accounting_report::AccountingOwner::publish_accounting(
                    &self.$($field).+,
                )
            }
        }
    };
    ($ty:ty, $($field:ident).+) => {
        impl $crate::family::mem::accounting_report::AccountingOwner for $ty {
            fn accounting_slot(
                &self,
            ) -> Option<$crate::family::mem::accounting_report::AccountingSlot> {
                $crate::family::mem::accounting_report::AccountingOwner::accounting_slot(
                    &self.$($field).+,
                )
            }

            fn publish_accounting(&self) -> bool {
                $crate::family::mem::accounting_report::AccountingOwner::publish_accounting(
                    &self.$($field).+,
                )
            }
        }
    };
    (enum $ty:ty, $($variant:ident),+ $(,)?) => {
        impl $crate::family::mem::accounting_report::AccountingOwner for $ty {
            fn accounting_slot(
                &self,
            ) -> Option<$crate::family::mem::accounting_report::AccountingSlot> {
                match self {
                    $(
                        Self::$variant(owner) => {
                            $crate::family::mem::accounting_report::AccountingOwner::accounting_slot(owner)
                        }
                    )+
                }
            }

            fn publish_accounting(&self) -> bool {
                match self {
                    $(
                        Self::$variant(owner) => {
                            $crate::family::mem::accounting_report::AccountingOwner::publish_accounting(owner)
                        }
                    )+
                }
            }
        }
    };
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) use forward_accounting_owner;

/// The execution owner's publication point. The owner assembles a snapshot on its own thread at
/// a lifecycle boundary and publishes it here; the router reads the latest published snapshot and
/// never traverses mutable execution state.
///
/// A snapshot in flight is not published, and an invalidated slot reports nothing, so a reader
/// never sees a half-assembled report.
#[derive(Clone, Default)]
pub(crate) struct AccountingSlot {
    inner: std::sync::Arc<std::sync::Mutex<SlotInner>>,
    /// Set by an owner at a committed lifecycle transition. The boundary reads it without
    /// locking, so a steady decode never takes the publication lock.
    dirty: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The owner generation last published, biased by one so zero means none. Read without a
    /// lock: an ordinary decode must not take the publication lock to decide it has nothing to
    /// publish.
    published_generation: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The last state and scratch arena bytes published through [`Self::publish_arena_backing`].
    /// Kept here so every card owner shares one publication rule and an unchanged device pays
    /// only two atomic loads at a lifecycle boundary.
    arena_state: std::sync::Arc<std::sync::atomic::AtomicU64>,
    arena_scratch: std::sync::Arc<std::sync::atomic::AtomicU64>,
    arena_generation: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

#[derive(Default)]
struct SlotInner {
    next_sequence: u64,
    worker_instance_id: Option<String>,
    /// The parent commitment this worker was admitted under, and its version.
    reservation: Option<(String, u64)>,
    report: Option<AccountingReport>,
}

/// Bind a snapshot to the commitment the slot holds. The owner thread cannot invent it, and a
/// snapshot published before the parent bound a reservation carries none.
fn stamp(inner: &SlotInner, report: &mut AccountingReport) {
    match &inner.reservation {
        Some((reservation_id, version)) => {
            report.reservation_id = Some(reservation_id.clone());
            report.commitment_version = *version;
        }
        None => {
            report.reservation_id = None;
            report.commitment_version = 0;
        }
    }
}

impl AccountingSlot {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Name the worker instance this slot publishes for. Until it is named, nothing is published:
    /// a report without a worker identity cannot be bound to a reservation, so the parent keeps
    /// its conservative commitment instead of reading an anonymous report.
    pub(crate) fn set_worker_instance(&self, id: &str) {
        lock(&self.inner).worker_instance_id = Some(id.to_owned());
        self.mark_dirty();
    }

    /// Publish a snapshot the owner has finished assembling. The slot stamps the identity and the
    /// sequence, so a report never carries an order or an identity its producer did not choose.
    /// Returns whether it was published.
    pub(crate) fn publish(&self, mut report: AccountingReport) -> bool {
        let mut inner = lock(&self.inner);
        let Some(worker_instance_id) = inner.worker_instance_id.clone() else {
            return false;
        };
        inner.next_sequence = inner.next_sequence.saturating_add(1);
        report.worker_instance_id = worker_instance_id;
        report.snapshot_sequence = inner.next_sequence;
        stamp(&inner, &mut report);
        inner.report = Some(report);
        true
    }

    /// Record that a committed lifecycle transition changed what the owner would report. Owners
    /// call this; no boundary polls for it.
    pub(crate) fn mark_dirty(&self) {
        self.dirty.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether an owner marked the slot since the last publication, and clears the mark. The read
    /// is a single atomic load, so an ordinary decode pays for nothing else.
    pub(crate) fn take_dirty(&self) -> bool {
        self.dirty.swap(false, std::sync::atomic::Ordering::AcqRel)
    }

    /// The owner's generation key as last published, so a boundary can observe an existing owner
    /// generation without keeping a lifecycle controller of its own.
    pub(crate) fn published_generation(&self) -> Option<u64> {
        match self
            .published_generation
            .load(std::sync::atomic::Ordering::Acquire)
        {
            0 => None,
            biased => Some(biased - 1),
        }
    }

    /// Name the parent commitment this worker's allocation belongs to. The parent stays the
    /// reservation owner; the worker only carries the identity it was admitted under.
    pub(crate) fn set_reservation(&self, reservation_id: &str, commitment_version: u64) {
        lock(&self.inner).reservation = Some((reservation_id.to_owned(), commitment_version));
        // A report published before this identity was known must not outlive it.
        self.mark_dirty();
    }

    /// Publish a snapshot and record the owner generation it describes.
    pub(crate) fn publish_at(&self, generation: u64, mut report: AccountingReport) -> bool {
        let mut inner = lock(&self.inner);
        let Some(worker_instance_id) = inner.worker_instance_id.clone() else {
            return false;
        };
        inner.next_sequence = inner.next_sequence.saturating_add(1);
        report.worker_instance_id = worker_instance_id;
        report.snapshot_sequence = inner.next_sequence;
        stamp(&inner, &mut report);
        inner.report = Some(report);
        self.published_generation.store(
            generation.saturating_add(1),
            std::sync::atomic::Ordering::Release,
        );
        true
    }

    /// Withdraw the snapshot: an allocation transition is underway, or the lifecycle ended. The
    /// next boundary republishes even if the facts look unchanged.
    pub(crate) fn invalidate(&self) {
        let mut inner = lock(&self.inner);
        inner.report = None;
        self.published_generation
            .store(0, std::sync::atomic::Ordering::Release);
        self.dirty.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Publish the backed rows an owner states at `generation`, unless the owner marked no
    /// committed transition and the generation was already published. Rows carry only physical
    /// backing; occupancy, liveness, retention and credit stay absent so nothing reads them as
    /// zero.
    pub(crate) fn publish_backing_rows(
        &self,
        generation: u64,
        rows: &[(ResourceCategory, u64)],
    ) -> bool {
        if !self.take_dirty() && self.published_generation() == Some(generation) {
            return false;
        }
        let categories = rows
            .iter()
            .map(|&(category, backed_bytes)| CategoryAccounting {
                domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                category,
                finalized_requirement_bytes: None,
                backed_bytes,
                occupied_bytes: None,
                live_bytes: None,
                retained_bytes: None,
                sidecar_bytes: None,
                outstanding_credit_bytes: None,
            })
            .collect();
        self.publish_at(
            generation,
            AccountingReport {
                worker_instance_id: String::new(),
                reservation_id: None,
                commitment_version: 0,
                allocation_generation: generation,
                snapshot_sequence: 0,
                categories,
            },
        )
    }

    /// Publish the two arena rows a card step owns: its KV/recurrent state arena and its
    /// per-step scratch arena. The backing generation advances only when the bytes change, so an
    /// unchanged device publishes once and an ordinary decode takes no publication lock.
    pub(crate) fn publish_arena_backing(&self, state_bytes: u64, scratch_bytes: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let previous = (
            self.arena_state.load(Relaxed),
            self.arena_scratch.load(Relaxed),
        );
        let generation = if previous != (state_bytes, scratch_bytes) {
            self.arena_state.store(state_bytes, Relaxed);
            self.arena_scratch.store(scratch_bytes, Relaxed);
            self.mark_dirty();
            self.arena_generation
                .fetch_add(1, Relaxed)
                .saturating_add(1)
        } else {
            self.arena_generation.load(Relaxed)
        };
        self.publish_backing_rows(
            generation,
            &[
                (ResourceCategory::GlobalKv, state_bytes),
                (ResourceCategory::ExecutionWorkspace, scratch_bytes),
            ],
        )
    }

    /// The latest published snapshot, or nothing while a transition is underway.
    pub(crate) fn latest(&self) -> Option<AccountingReport> {
        lock(&self.inner).report.clone()
    }
}

fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What an owner holds right now, stated from the allocations it currently owns.
///
/// A statement is taken at one moment: an owner builds a fresh tally from its live allocations
/// each time it publishes, so destruction, replacement, an allocation that failed and rolled
/// back, an ownership transfer and a progressive unmap all appear as a smaller statement rather
/// than as a stale accumulation. A view is not an allocation and is never recorded. Bytes an
/// owner only shares with another owner are recorded apart from the bytes it owns, so a shared
/// buffer is never claimed as this owner's backing.
///
/// The tally is an observation. It feeds the existing ledger and accounting contracts and is not
/// a second resource authority: it states bytes, and it never grants, reserves or releases them.
#[derive(Clone, Default)]
pub struct BackingTally {
    inner: std::rc::Rc<std::cell::RefCell<BackingRows>>,
}

#[derive(Default)]
struct BackingRows {
    owned: Vec<BackingRow>,
    shared_bytes: u64,
}

/// One domain and category an owner states, with the sizes kept apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackingRow {
    pub domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    pub category: ResourceCategory,
    /// Bytes physically backed right now: mapped physical memory for a progressively mapped
    /// allocation, and aligned storage consumption for local NVMe.
    pub physical_bytes: u64,
    /// Logical capacity the owner holds, which may exceed what is physically backed.
    pub logical_bytes: u64,
    /// Bytes actually moved across a tier boundary, when the owner observed the movement.
    pub transferred_bytes: Option<u64>,
}

impl BackingTally {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one allocation this owner owns, with its physical backing and its logical capacity.
    pub fn record_owned(
        &self,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        category: ResourceCategory,
        physical_bytes: u64,
        logical_bytes: u64,
    ) {
        let mut rows = self.inner.borrow_mut();
        match rows
            .owned
            .iter_mut()
            .find(|row| row.domain == domain && row.category == category)
        {
            Some(row) => {
                row.physical_bytes = row.physical_bytes.saturating_add(physical_bytes);
                row.logical_bytes = row.logical_bytes.saturating_add(logical_bytes);
            }
            None => rows.owned.push(BackingRow {
                domain,
                category,
                physical_bytes,
                logical_bytes,
                transferred_bytes: None,
            }),
        }
    }

    /// Record bytes this owner only shares with another owner. They are never claimed as owned.
    pub fn record_shared(&self, bytes: u64) {
        let mut rows = self.inner.borrow_mut();
        rows.shared_bytes = rows.shared_bytes.saturating_add(bytes);
    }

    /// Record bytes actually moved across a tier boundary, apart from the backing itself.
    pub fn record_transfer(
        &self,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) {
        let mut rows = self.inner.borrow_mut();
        if let Some(row) = rows
            .owned
            .iter_mut()
            .find(|row| row.domain == domain && row.category == category)
        {
            row.transferred_bytes = Some(row.transferred_bytes.unwrap_or(0).saturating_add(bytes));
        }
    }

    /// The owned rows, in the order they were first recorded.
    pub fn owned_rows(&self) -> Vec<BackingRow> {
        self.inner.borrow().owned.clone()
    }

    /// Bytes this owner shares with another owner and does not claim.
    pub fn shared_bytes(&self) -> u64 {
        self.inner.borrow().shared_bytes
    }
}

/// The publication point of a card step whose two arenas are fixed for the owner's lifetime.
/// The owner stores this by value; dropping it withdraws the published report.
pub(crate) struct ArenaAccounting {
    slot: AccountingSlot,
    state_bytes: u64,
    scratch_bytes: u64,
}

impl ArenaAccounting {
    pub(crate) fn new(state_bytes: usize, scratch_bytes: usize) -> Self {
        Self {
            slot: AccountingSlot::new(),
            state_bytes: u64::try_from(state_bytes).unwrap_or(u64::MAX),
            scratch_bytes: u64::try_from(scratch_bytes).unwrap_or(u64::MAX),
        }
    }
}

impl Drop for ArenaAccounting {
    fn drop(&mut self) {
        // A cancelled or terminated device must not leave an actionable report behind.
        self.slot.invalidate();
    }
}

impl AccountingOwner for ArenaAccounting {
    fn accounting_slot(&self) -> Option<AccountingSlot> {
        Some(self.slot.clone())
    }

    fn publish_accounting(&self) -> bool {
        self.slot
            .publish_arena_backing(self.state_bytes, self.scratch_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(backed: u64, occupied: Option<u64>, live: Option<u64>) -> CategoryAccounting {
        CategoryAccounting {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
            category: ResourceCategory::GlobalKv,
            finalized_requirement_bytes: None,
            backed_bytes: backed,
            occupied_bytes: occupied,
            live_bytes: live,
            retained_bytes: None,
            sidecar_bytes: None,
            outstanding_credit_bytes: None,
        }
    }

    #[test]
    fn the_invariant_holds_across_the_ordered_range() {
        assert!(row(100, Some(60), Some(40)).invariant_holds());
        assert!(row(100, Some(100), Some(100)).invariant_holds());
        assert!(row(0, Some(0), Some(0)).invariant_holds());
    }

    #[test]
    fn occupied_above_backed_and_live_above_occupied_are_refused() {
        assert!(!row(100, Some(101), Some(40)).invariant_holds());
        assert!(!row(100, Some(60), Some(61)).invariant_holds());
    }

    #[test]
    fn an_absent_figure_is_never_read_as_zero() {
        // Absent occupancy cannot make an over-large live figure look ordered.
        let absent = row(100, None, Some(500));
        assert!(
            absent.invariant_holds(),
            "the pair is not comparable, so it is withheld"
        );
        assert!(!absent.is_complete());
        // Absent liveness never becomes a release credit.
        assert!(!row(100, Some(60), None).is_complete());
    }

    #[test]
    fn a_report_is_refused_when_any_category_breaks_the_invariant() {
        let mut report = AccountingReport {
            worker_instance_id: "w1".to_owned(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 3,
            snapshot_sequence: 7,
            categories: vec![row(100, Some(60), Some(40))],
        };
        assert!(report.invariant_holds());
        report.categories.push(row(10, Some(20), Some(1)));
        assert!(!report.invariant_holds());
    }

    #[test]
    fn a_published_snapshot_is_stamped_in_order_and_withdrawn_on_invalidate() {
        let slot = AccountingSlot::new();
        assert!(
            slot.latest().is_none(),
            "an unnamed worker publishes nothing"
        );
        slot.set_worker_instance("w1");
        // Naming the worker invalidates whatever was published before, so the first boundary
        // publishes and consumes that mark.
        assert!(
            slot.take_dirty(),
            "an identity change invalidates the snapshot"
        );
        let report = AccountingReport {
            worker_instance_id: "w1".to_owned(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 1,
            snapshot_sequence: 0,
            categories: vec![row(100, Some(60), Some(40))],
        };
        assert!(slot.publish(report.clone()));
        let first = slot.latest().expect("published");
        assert_eq!(
            first.worker_instance_id, "w1",
            "the slot stamps the identity"
        );
        assert_eq!(first.snapshot_sequence, 1, "the slot stamps the order");
        assert!(slot.publish(report));
        assert_eq!(slot.latest().expect("published").snapshot_sequence, 2);
        slot.invalidate();
        assert!(
            slot.latest().is_none(),
            "a transition in flight reports nothing"
        );
    }

    #[test]
    fn a_report_binds_only_to_the_instance_that_produced_it() {
        let report = AccountingReport {
            worker_instance_id: "w1".to_owned(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 1,
            snapshot_sequence: 1,
            categories: vec![row(100, Some(60), Some(40))],
        };
        assert!(report.binds_to(Some("w1")));
        assert!(
            !report.binds_to(Some("w2")),
            "a superseded instance never settles"
        );
        assert!(!report.binds_to(None), "an unnamed worker cannot be bound");
    }

    #[test]
    fn a_report_authorizes_only_the_categories_it_can_account_for() {
        use crate::family::mem::resource_ledger::ResourceCategory;
        let mut recurrent = row(50, None, None);
        recurrent.category = ResourceCategory::RecurrentState;
        let mut report = AccountingReport {
            worker_instance_id: "w1".to_owned(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 1,
            snapshot_sequence: 1,
            categories: vec![row(100, Some(60), Some(40)), recurrent.clone()],
        };
        assert!(
            !report.authorizes(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            ),
            "no reservation to bind"
        );
        report.reservation_id = Some("r1".to_owned());
        assert!(report.authorizes(
            crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv
        ));
        assert!(
            !report.authorizes(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::RecurrentState
            ),
            "a category this report cannot account for stays reserved"
        );
        report.categories = vec![row(100, None, None), recurrent];
        assert!(
            !report.authorizes(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            ),
            "an unreported figure withholds"
        );
        report.categories = vec![row(100, Some(200), Some(40))];
        assert!(
            !report.authorizes(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            ),
            "a broken invariant refuses"
        );
    }

    #[test]
    fn an_ordinary_decode_publishes_nothing_and_takes_no_lock() {
        let slot = AccountingSlot::new();
        slot.set_worker_instance("w1");
        // Naming the worker invalidates whatever was published before, so the first boundary
        // publishes and consumes that mark; a steady decode after it publishes nothing.
        assert!(
            slot.take_dirty(),
            "an identity change invalidates the snapshot"
        );
        let report = AccountingReport {
            worker_instance_id: String::new(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 7,
            snapshot_sequence: 0,
            categories: vec![row(100, None, None)],
        };
        // The first boundary publishes, because nothing was published for this generation.
        assert!(slot.published_generation().is_none());
        assert!(slot.publish_at(7, report.clone()));

        // A decode loop: cache rows grow every token, the backing generation does not. The old
        // key would have published on every token; the boundary now reads two atomics.
        let started = std::time::Instant::now();
        let mut published = 0u32;
        for rows in 1..200_000u64 {
            let generation = 7u64;
            if slot.take_dirty() || slot.published_generation() != Some(generation) {
                published += 1;
                slot.publish_at(generation, report.clone());
            }
            let _ = rows;
        }
        let elapsed = started.elapsed();
        assert_eq!(published, 0, "a steady decode publishes nothing");
        println!(
            "boundary check: {:.1} ns per token over 199999 tokens",
            elapsed.as_nanos() as f64 / 199_999.0
        );

        // What the previous key would have cost: cache rows in the key publish on every token.
        let started = std::time::Instant::now();
        let mut old_published = 0u32;
        let mut last_key: Option<(u64, u64)> = None;
        for rows in 1..20_000u64 {
            let key = (7u64, rows);
            if last_key != Some(key) {
                old_published += 1;
                last_key = Some(key);
                slot.publish_at(7, report.clone());
            }
        }
        let old_elapsed = started.elapsed();
        assert_eq!(
            old_published, 19_999,
            "the old key published on every token"
        );
        println!(
            "previous key: {} publications, {:.1} ns per token",
            old_published,
            old_elapsed.as_nanos() as f64 / 19_999.0
        );

        // An owner that marks a committed transition does get published at the next boundary.
        slot.mark_dirty();
        assert!(slot.take_dirty(), "a committed transition is observed");
    }

    #[test]
    fn a_category_row_is_found_by_its_own_name() {
        let report = AccountingReport {
            worker_instance_id: "w1".to_owned(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 1,
            snapshot_sequence: 1,
            categories: vec![row(100, Some(60), Some(40))],
        };
        assert!(
            report
                .row(
                    crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .is_some()
        );
        assert!(
            report
                .row(
                    crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .is_none()
        );
    }
}

#[cfg(test)]
mod backing_tally_tests {
    use super::*;
    use crate::family::mem::resource_ledger::PhysicalMemoryDomain as Domain;

    #[test]
    fn an_owner_states_physical_backing_apart_from_logical_capacity() {
        let tally = BackingTally::new();
        // A progressively mapped allocation: the virtual capacity is far above what is mapped.
        tally.record_owned(
            Domain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            4096,
            32768,
        );
        let rows = tally.owned_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].physical_bytes, 4096);
        assert_eq!(rows[0].logical_bytes, 32768);
        assert_eq!(rows[0].transferred_bytes, None);
    }

    #[test]
    fn shared_bytes_are_never_claimed_as_owned() {
        let tally = BackingTally::new();
        tally.record_owned(
            Domain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            64,
            64,
        );
        tally.record_shared(8192);
        assert_eq!(tally.owned_rows().len(), 1);
        assert_eq!(tally.owned_rows()[0].physical_bytes, 64);
        assert_eq!(tally.shared_bytes(), 8192);
    }

    #[test]
    fn a_statement_reflects_the_allocations_that_are_live_when_it_is_taken() {
        let first = BackingTally::new();
        first.record_owned(
            Domain::DiscreteDevice,
            ResourceCategory::ExecutionWorkspace,
            512,
            512,
        );
        // The owner destroys the allocation and states again: the second statement is taken from
        // what is live, so the destroyed bytes are not still claimed.
        let second = BackingTally::new();
        assert_eq!(first.owned_rows()[0].physical_bytes, 512);
        assert!(second.owned_rows().is_empty());
    }

    #[test]
    fn bytes_moved_across_a_tier_are_recorded_apart_from_backing() {
        let tally = BackingTally::new();
        tally.record_owned(Domain::HostRam, ResourceCategory::GlobalKv, 1024, 1024);
        tally.record_transfer(Domain::HostRam, ResourceCategory::GlobalKv, 256);
        let row = tally.owned_rows()[0];
        assert_eq!(row.physical_bytes, 1024);
        assert_eq!(row.transferred_bytes, Some(256));
    }

    #[test]
    fn every_owner_that_holds_the_tally_records_into_one_statement() {
        let owner = BackingTally::new();
        let sub_owner = owner.clone();
        sub_owner.record_owned(
            Domain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            64,
            64,
        );
        assert_eq!(owner.owned_rows().len(), 1);
        assert_eq!(owner.owned_rows()[0].physical_bytes, 64);
    }

    /// The rows an owner states carry the arenas' own bytes and nothing it cannot prove: an
    /// absent occupancy is not a zero. (Relocated from retired EXL3 `flash_next/cuda/device.rs`.)
    #[test]
    fn the_rows_state_only_what_the_arenas_back() {
        use crate::family::mem::accounting_report::AccountingSlot;
        use crate::family::mem::resource_ledger::ResourceCategory;

        let slot = AccountingSlot::new();
        slot.set_worker_instance("w1");
        assert!(slot.publish_arena_backing(4096, 2048));
        let report = slot.latest().expect("a published snapshot");
        assert_eq!(report.worker_instance_id, "w1");
        assert_eq!(report.allocation_generation, 1);
        let kv = report
            .row(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
            )
            .expect("the state arena row");
        assert_eq!(kv.backed_bytes, 4096);
        assert!(kv.occupied_bytes.is_none() && kv.live_bytes.is_none());
        let workspace = report
            .row(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExecutionWorkspace,
            )
            .expect("the scratch arena row");
        assert_eq!(workspace.backed_bytes, 2048);
        assert!(
            !report.authorizes(
                crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            ),
            "a row that cannot account for its occupancy authorizes nothing"
        );
        // An unchanged device publishes once.
        assert!(!slot.publish_arena_backing(4096, 2048));
    }
}
