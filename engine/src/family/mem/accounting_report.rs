//! The worker-to-parent accounting report is one immutable snapshot of what an execution owner
//! committed. The owner publishes it at a lifecycle boundary, and the parent checks it against the
//! reservation it holds.
//!
//! This is a contract, not a ledger. The backing allocator owns backed bytes, and the state
//! allocation owner owns occupancy. The reference and retention owners own live and retained bytes.
//! The planning contract owns the finalized requirement, and `ResourceLedger` owns outstanding
//! credits. A figure that no owner tracks is absent, and an absent figure is never read as zero.
//! The parent keeps its conservative commitment for that category.
//!
//! A report never releases anything by itself. Reclamation requires confirmation of backing
//! reclamation or an explicitly relinquished admission commitment. The existing resource
//! owner decides.

use serde::{Deserialize, Serialize};

use crate::family::mem::resource_ledger::{
    CategoryCommitment, PhysicalMemoryDomain, ResourceCategory,
};

/// One resource category inside a report.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct CategoryAccounting {
    /// The physical domain this row describes. Thus a row is never applied to another domain's
    /// allocation after residency becomes hierarchical.
    pub(crate) domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    /// The category this row describes, so a report is never applied to another reservation.
    pub(crate) category: ResourceCategory,
    /// The resolved requirement for the admitted configuration, present for categories where the
    /// planning contract states one.
    pub(crate) finalized_requirement_bytes: Option<u64>,
    /// Physical memory currently committed to the resource.
    pub(crate) backed_bytes: u64,
    /// Physical backing containing materialized, valid state.
    pub(crate) occupied_bytes: Option<u64>,
    /// Occupied backing protected by active execution, readers, writers, pins or outstanding device
    /// operations. Absent for categories where no owner tracks reference lifecycle.
    pub(crate) live_bytes: Option<u64>,
    /// Occupied backing under a preservation obligation. Overlaps `live_bytes`. The two are never
    /// added together.
    pub(crate) retained_bytes: Option<u64>,
    /// Separately attributable metadata and auxiliary backing.
    pub(crate) sidecar_bytes: Option<u64>,
    /// Committed future allocation obligations not yet settled.
    pub(crate) outstanding_credit_bytes: Option<u64>,
}

impl CategoryAccounting {
    /// The lifecycle invariant, checked only over the figures this report carries:
    /// `0 <= live <= occupied <= backed`. An absent figure is not a violation. It withholds the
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
        if let (Some(retained), Some(occupied)) = (self.retained_bytes, self.occupied_bytes)
            && retained > occupied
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

/// Builds report rows for the non-device physical domains from the worker's authoritative
/// [`crate::family::mem::resource_ledger::ResourceLedger`]. Publishes host RAM and local NVMe only
/// for a domain/category where the ledger actually records backing. A domain or category with no
/// owner-stated backing stays absent and keeps the parent's conservative commitment. The step's
/// KV/expert owners keep ownership of device rows, and this function does not duplicate them.
///
/// A category stated out of this report's commit order (`occupied` above `backed`, or `live` above
/// `occupied`) is also not published. [`AccountingReport::invariant_holds`] gates the whole
/// snapshot, so one such row would refuse the step's own device rows. The ledger states some
/// categories in another sense: the local-NVMe owner reports occupancy as committed bytes against
/// physically used backing. That sense is not a contradiction about physical memory. The category
/// stays absent, which withholds that category's release and nothing else.
pub(crate) fn ledger_non_device_rows(
    ledger: &crate::family::mem::resource_ledger::ResourceLedger,
) -> Vec<CategoryAccounting> {
    use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
    let snapshot = ledger.snapshot();
    let mut rows = Vec::new();
    for domain in [
        PhysicalMemoryDomain::HostRam,
        PhysicalMemoryDomain::UnifiedMemory,
        PhysicalMemoryDomain::LocalNvme,
    ] {
        for category in ResourceCategory::ALL {
            let metrics = snapshot.category(domain, category);
            if metrics.backed_bytes == 0 && metrics.occupied_bytes == 0 && metrics.live_bytes == 0 {
                continue;
            }
            let row = CategoryAccounting {
                domain,
                category,
                finalized_requirement_bytes: None,
                backed_bytes: metrics.backed_bytes,
                occupied_bytes: Some(metrics.occupied_bytes),
                live_bytes: Some(metrics.live_bytes),
                retained_bytes: None,
                sidecar_bytes: Some(metrics.sidecar_bytes),
                outstanding_credit_bytes: Some(metrics.outstanding_credits),
            };
            if !row.invariant_holds() {
                continue;
            }
            rows.push(row);
        }
    }
    rows
}

/// Verified excess from an authoritative accounting report, bound to one physical
/// allocation. This token is produced only by [`AccountingReport::verified_excess`] and is the
/// only authorization [`crate::family::mem::resource_ledger::CommittedAllocation::release_backed`]
/// accepts, so publication alone releases nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedExcess {
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
    allocation_generation: u64,
    parent_backed_bytes: u64,
    bytes: u64,
}

impl VerifiedExcess {
    #[inline]
    pub(crate) const fn domain(self) -> PhysicalMemoryDomain {
        self.domain
    }

    #[inline]
    pub(crate) const fn category(self) -> ResourceCategory {
        self.category
    }

    #[inline]
    pub(crate) const fn allocation_generation(self) -> u64 {
        self.allocation_generation
    }

    #[inline]
    pub(crate) const fn parent_backed_bytes(self) -> u64 {
        self.parent_backed_bytes
    }

    #[inline]
    pub(crate) const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// One immutable snapshot, published by the execution owner at a lifecycle boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AccountingReport {
    /// The worker instance that produced it, distinct across restarts.
    pub(crate) worker_instance_id: String,
    /// The parent admission commitment this allocation belongs to (absent for workers that were not
    /// told it).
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
    /// Builds an unbound worker report whose device rows are the step's own facts. Appends
    /// owner-stated non-device ledger backing without replacing or duplicating device rows.
    pub(crate) fn from_worker_categories(
        generation: u64,
        categories: Vec<CategoryAccounting>,
        ledger: Option<&crate::family::mem::resource_ledger::ResourceLedger>,
    ) -> Self {
        let mut report = Self {
            worker_instance_id: String::new(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: generation,
            snapshot_sequence: 0,
            categories,
        };
        if let Some(ledger) = ledger {
            report.categories.extend(ledger_non_device_rows(ledger));
        }
        report
    }

    /// Every category row must satisfy the invariant. A single failing row makes the parent refuse
    /// the whole report. The parent then keeps its commitments and diagnoses.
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
    /// A report never releases by itself. Reclamation follows confirmation of backing reclamation
    /// or an explicitly relinquished admission commitment, decided by the resource owner. Beyond
    /// that, the parent cannot bind a report that names no reservation. It also cannot reason about
    /// a category whose occupancy and liveness no owner reported. Either gap keeps the commitment.
    /// Whether this report can authorize reconciliation for one category: the reservation is bound,
    /// the lifecycle invariant holds, and this category's row is present and complete.
    ///
    /// Authorization is per category on purpose. A category this report cannot account for keeps
    /// its commitment, and one it can account for does not wait on the others.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "category authorization summary used by the reconciliation model; production releases only through verified_excess"
        )
    )]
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

    /// The row for one domain and category, for reports that carry it.
    pub(crate) fn row(
        &self,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> Option<&CategoryAccounting> {
        self.categories
            .iter()
            .find(|row| row.domain == domain && row.category == category)
    }

    /// Verifies this report against the parent's own binding and returns the excess it proves
    /// reclaimable from `parent_backed_bytes` for one domain and category.
    ///
    /// The check is fail-closed and withholds the token while keeping the conservative commitment
    /// on any failure. Failure causes are: missing worker identity, missing reservation identity,
    /// stale or absent commitment version, or absent or stale allocation generation. Other failure
    /// causes are: a broken lifecycle invariant, a missing or incomplete row, or a disagreement
    /// with the parent's requirement or outstanding credit. Physical backing and the parent's
    /// logical reservation remain distinct. Only the excess above both the parent's obligation
    /// and the worker's reported backing is authorized.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verified_excess(
        &self,
        worker_instance_id: Option<&str>,
        reservation_id: &str,
        commitment_version: u64,
        minimum_allocation_generation: u64,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        commitment: &CategoryCommitment,
        parent_backed_bytes: u64,
    ) -> Result<VerifiedExcess, &'static str> {
        if !self.binds_to(worker_instance_id) {
            return Err("worker identity");
        }
        if self.reservation_id.as_deref() != Some(reservation_id) {
            return Err("reservation identity");
        }
        if self.commitment_version != commitment_version {
            return Err("stale commitment");
        }
        if self.allocation_generation == 0 {
            return Err("allocation generation absent");
        }
        if self.allocation_generation < minimum_allocation_generation {
            return Err("stale allocation generation");
        }
        if !self.invariant_holds() {
            return Err("invariant");
        }
        let Some(row) = self.row(domain, category) else {
            return Err("category absent");
        };
        if !row.is_complete() {
            return Err("occupancy or liveness absent");
        }
        let (Some(occupied), Some(live)) = (row.occupied_bytes, row.live_bytes) else {
            return Err("occupancy or liveness absent");
        };
        if occupied > row.backed_bytes || live > occupied {
            return Err("commit order");
        }
        if let Some(reported) = row.finalized_requirement_bytes
            && reported != commitment.requirement_bytes
        {
            return Err("finalized requirement disagrees");
        }
        if let Some(reported) = row.outstanding_credit_bytes
            && reported != commitment.outstanding_credit_bytes
        {
            return Err("outstanding credit disagrees");
        }
        let required = commitment
            .requirement_bytes
            .saturating_add(commitment.outstanding_credit_bytes);
        let keep = required.max(row.backed_bytes);
        let bytes = parent_backed_bytes.saturating_sub(keep);
        Ok(VerifiedExcess {
            domain,
            category,
            allocation_generation: self.allocation_generation,
            parent_backed_bytes,
            bytes,
        })
    }
}

/// An owner that states accounting at its lifecycle boundary. Most owners own no publication
/// point and keep the defaults.
pub(crate) trait AccountingOwner {
    /// This owner's accounting publication point, present for owners that own one.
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

/// The execution owner's publication point. The owner assembles a snapshot on its own thread at a
/// lifecycle boundary and publishes it here. The router reads the latest published snapshot
/// and never traverses mutable execution state.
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
    /// Monotonic backing generation stamped into every published snapshot. It advances on changes
    /// to the owner's own generation key. Thus a stale snapshot can never authorize a newer
    /// allocation, and a steady decode pays no extra work.
    allocation_generation: u64,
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

    /// Name the worker instance this slot publishes for. Until then, this slot publishes nothing. A
    /// report without a worker identity cannot be bound to a reservation. Thus the parent keeps its
    /// conservative commitment instead of reading an anonymous report.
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
        if report.allocation_generation == 0 {
            inner.allocation_generation = inner.allocation_generation.saturating_add(1).max(1);
        } else if report.allocation_generation > inner.allocation_generation {
            inner.allocation_generation = report.allocation_generation;
        }
        report.allocation_generation = inner.allocation_generation;
        inner.report = Some(report);
        true
    }

    /// Record that a committed lifecycle transition changed what the owner would report. Owners
    /// call this. No boundary polls for it.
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
    /// reservation owner. The worker only carries the identity it was admitted under.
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
        let previous = self
            .published_generation
            .load(std::sync::atomic::Ordering::Acquire);
        if previous != generation.saturating_add(1) {
            inner.allocation_generation = inner.allocation_generation.saturating_add(1).max(1);
        } else if inner.allocation_generation == 0 {
            inner.allocation_generation = 1;
        }
        report.allocation_generation = inner.allocation_generation;
        inner.report = Some(report);
        self.published_generation.store(
            generation.saturating_add(1),
            std::sync::atomic::Ordering::Release,
        );
        true
    }

    /// Withdraw the snapshot because an allocation transition is underway or the lifecycle ended.
    /// The next boundary republishes even for facts that look unchanged.
    pub(crate) fn invalidate(&self) {
        let mut inner = lock(&self.inner);
        inner.report = None;
        self.published_generation
            .store(0, std::sync::atomic::Ordering::Release);
        self.dirty.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Publish the backed rows an owner states at `generation`. Skip publication for an
    /// already-published generation with no marked committed transition. Rows carry only physical
    /// backing. Occupancy, liveness, retention and credit stay absent so nothing reads them
    /// as zero.
    pub(crate) fn publish_backing_rows(
        &self,
        generation: u64,
        rows: &[(ResourceCategory, u64)],
    ) -> bool {
        self.publish_backing_rows_with_ledger(generation, rows, None)
    }

    /// Like [`Self::publish_backing_rows`], but also publishes any owner-stated non-device
    /// [`ResourceLedger`] backing via the shared report constructor.
    pub(crate) fn publish_backing_rows_with_ledger(
        &self,
        generation: u64,
        rows: &[(ResourceCategory, u64)],
        ledger: Option<&crate::family::mem::resource_ledger::ResourceLedger>,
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
            AccountingReport::from_worker_categories(generation, categories, ledger),
        )
    }

    /// Publish the two arena rows a card step owns: its KV/recurrent state arena and its per-step
    /// scratch arena. The backing generation advances only on byte changes. Thus an unchanged
    /// device publishes once, and an ordinary decode takes no publication lock.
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
/// A statement is taken at one moment. An owner builds a fresh tally from its live allocations on
/// each publication. Thus destruction, replacement, a failed allocation that rolled back, an
/// ownership transfer, and a progressive unmap all appear as a smaller statement. They do not leave
/// a stale accumulation. A view is not an allocation and is never recorded. Bytes an owner only
/// shares with another owner are recorded apart from owned bytes. Thus a shared buffer is never
/// claimed as this owner's backing.
///
/// The tally is an observation. It feeds the existing ledger and accounting contracts and is not a
/// second resource authority. It states bytes, and it never grants, reserves or releases them.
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
    /// Bytes actually moved across a tier boundary, for movements the owner observed.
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

/// The publication point of a card step whose two arenas are fixed for the owner's lifetime. The
/// owner stores this by value. Dropping it withdraws the published report.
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

    fn bound_report(
        worker: &str,
        reservation: &str,
        version: u64,
        generation: u64,
        category_row: CategoryAccounting,
    ) -> AccountingReport {
        AccountingReport {
            worker_instance_id: worker.to_owned(),
            reservation_id: Some(reservation.to_owned()),
            commitment_version: version,
            allocation_generation: generation,
            snapshot_sequence: 1,
            categories: vec![category_row],
        }
    }

    #[test]
    fn verified_excess_requires_every_binding_and_respects_the_obligation_and_backing() {
        use crate::family::mem::resource_ledger::CategoryCommitment;

        const GIB: u64 = 1 << 30;
        let commitment = CategoryCommitment {
            domain: PhysicalMemoryDomain::DiscreteDevice,
            category: ResourceCategory::GlobalKv,
            requirement_bytes: 2 * GIB,
            outstanding_credit_bytes: GIB / 16,
        };
        let report = bound_report("w1", "r1", 3, 2, row(2 * GIB, Some(2 * GIB), Some(GIB)));
        let verified = report
            .verified_excess(
                Some("w1"),
                "r1",
                3,
                2,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                &commitment,
                8 * GIB,
            )
            .expect("a complete, bound report authorizes the excess");
        assert_eq!(verified.bytes(), 8 * GIB - 2 * GIB - GIB / 16);
        assert_eq!(verified.parent_backed_bytes(), 8 * GIB);
        assert_eq!(verified.allocation_generation(), 2);
        assert_eq!(verified.domain(), PhysicalMemoryDomain::DiscreteDevice);
        assert_eq!(verified.category(), ResourceCategory::GlobalKv);

        let cases = [
            (
                bound_report("w2", "r1", 3, 2, row(2 * GIB, Some(GIB), Some(GIB))),
                Some("w1"),
                3,
                2,
                "worker identity",
            ),
            (
                bound_report("w1", "r1", 3, 2, row(2 * GIB, Some(GIB), Some(GIB))),
                None,
                3,
                2,
                "worker identity",
            ),
            (
                bound_report("w1", "other", 3, 2, row(2 * GIB, Some(GIB), Some(GIB))),
                Some("w1"),
                3,
                2,
                "reservation identity",
            ),
            (
                bound_report("w1", "r1", 2, 2, row(2 * GIB, Some(GIB), Some(GIB))),
                Some("w1"),
                3,
                2,
                "stale commitment",
            ),
            (
                bound_report("w1", "r1", 3, 0, row(2 * GIB, Some(GIB), Some(GIB))),
                Some("w1"),
                3,
                0,
                "allocation generation absent",
            ),
            (
                bound_report("w1", "r1", 3, 1, row(2 * GIB, Some(GIB), Some(GIB))),
                Some("w1"),
                3,
                2,
                "stale allocation generation",
            ),
            (
                bound_report("w1", "r1", 3, 2, row(2 * GIB, Some(3 * GIB), Some(GIB))),
                Some("w1"),
                3,
                2,
                "invariant",
            ),
            (
                bound_report("w1", "r1", 3, 2, row(2 * GIB, None, Some(GIB))),
                Some("w1"),
                3,
                2,
                "occupancy or liveness absent",
            ),
            (
                bound_report("w1", "r1", 3, 2, {
                    let mut row = row(2 * GIB, Some(GIB), Some(GIB));
                    row.finalized_requirement_bytes = Some(3 * GIB);
                    row
                }),
                Some("w1"),
                3,
                2,
                "finalized requirement disagrees",
            ),
            (
                bound_report("w1", "r1", 3, 2, {
                    let mut row = row(2 * GIB, Some(GIB), Some(GIB));
                    row.outstanding_credit_bytes = Some(GIB);
                    row
                }),
                Some("w1"),
                3,
                2,
                "outstanding credit disagrees",
            ),
        ];
        for (report, worker, version, min_generation, reason) in cases {
            assert_eq!(
                report
                    .verified_excess(
                        worker,
                        "r1",
                        version,
                        min_generation,
                        PhysicalMemoryDomain::DiscreteDevice,
                        ResourceCategory::GlobalKv,
                        &commitment,
                        8 * GIB,
                    )
                    .unwrap_err(),
                reason,
                "{reason}"
            );
        }

        // A row whose retained bytes exceed its occupied backing is contradictory.
        let mut retained = row(2 * GIB, Some(GIB), Some(GIB));
        retained.retained_bytes = Some(2 * GIB);
        let report = bound_report("w1", "r1", 3, 2, retained);
        assert_eq!(
            report
                .verified_excess(
                    Some("w1"),
                    "r1",
                    3,
                    2,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    &commitment,
                    8 * GIB,
                )
                .unwrap_err(),
            "invariant"
        );

        // A row for another domain cannot authorize this domain's release.
        let mut other_domain = row(2 * GIB, Some(GIB), Some(GIB));
        other_domain.domain = PhysicalMemoryDomain::HostRam;
        let report = bound_report("w1", "r1", 3, 2, other_domain);
        assert_eq!(
            report
                .verified_excess(
                    Some("w1"),
                    "r1",
                    3,
                    2,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    &commitment,
                    8 * GIB,
                )
                .unwrap_err(),
            "category absent"
        );
    }

    #[test]
    fn publish_at_stamps_a_monotonic_allocation_generation() {
        let slot = AccountingSlot::new();
        slot.set_worker_instance("w1");
        let make = || AccountingReport {
            worker_instance_id: String::new(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 0,
            snapshot_sequence: 0,
            categories: vec![row(100, Some(60), Some(40))],
        };
        assert!(slot.publish_at(7, make()));
        assert_eq!(slot.latest().expect("published").allocation_generation, 1);
        assert!(slot.publish_at(7, make()));
        assert_eq!(
            slot.latest().expect("published").allocation_generation,
            1,
            "occupancy changes on the same backing keep the generation"
        );
        assert!(slot.publish_at(8, make()));
        assert_eq!(slot.latest().expect("published").allocation_generation, 2);
        assert!(slot.publish_at(1, make()));
        assert_eq!(slot.latest().expect("published").allocation_generation, 3);
        assert!(slot.publish_at(1, make()));
        assert_eq!(
            slot.latest().expect("published").allocation_generation,
            3,
            "an unchanged owner generation keeps the allocation generation"
        );
        assert!(slot.publish_at(u64::MAX, make()));
        assert_eq!(slot.latest().expect("published").allocation_generation, 4);
        assert!(slot.publish_at(u64::MAX, make()));
        assert_eq!(
            slot.latest().expect("published").allocation_generation,
            4,
            "saturating generations stay stable once stamped"
        );
        // A non-zero incoming generation from a stale owner is clamped to the slot's own
        // monotonic counter rather than rewinding the snapshot.
        let mut stale = make();
        stale.allocation_generation = 1;
        assert!(slot.publish(stale));
        assert_eq!(slot.latest().expect("published").allocation_generation, 4);
    }

    #[test]
    fn verified_excess_releases_backing_in_every_domain_and_keeps_logical_reservation() {
        use crate::family::mem::resource_ledger::{
            CategoryCommitment, MemoryTopology, ResourceLedger, ResourceOwnerKind,
        };
        use std::sync::Arc;

        const GIB: u64 = 1 << 30;
        for domain in [
            PhysicalMemoryDomain::DiscreteDevice,
            PhysicalMemoryDomain::HostRam,
            PhysicalMemoryDomain::LocalNvme,
        ] {
            let ledger = Arc::new(ResourceLedger::new(MemoryTopology::Discrete {
                device_capacity_bytes: 16 * GIB,
                host_capacity_bytes: 16 * GIB,
            }));
            ledger.set_local_nvme_capacity(Some(16 * GIB));
            let owner = ledger.register_owner(ResourceOwnerKind::Engine, "parent");
            let mut allocation = ledger
                .try_reserve(owner, domain, ResourceCategory::GlobalKv, 8 * GIB)
                .expect("the reservation fits")
                .commit();
            let commitment = CategoryCommitment {
                domain,
                category: ResourceCategory::GlobalKv,
                requirement_bytes: 2 * GIB,
                outstanding_credit_bytes: 0,
            };
            let mut category_row = row(2 * GIB, Some(2 * GIB), Some(GIB));
            category_row.domain = domain;
            let report = bound_report("w1", "r1", 3, 1, category_row);
            let verified = report
                .verified_excess(
                    Some("w1"),
                    "r1",
                    3,
                    1,
                    domain,
                    ResourceCategory::GlobalKv,
                    &commitment,
                    allocation.backed_bytes(),
                )
                .expect("the report verifies");
            assert_eq!(allocation.release_backed(verified), 6 * GIB);
            let snapshot = ledger.snapshot();
            assert_eq!(snapshot.domain(domain).backed_bytes, 2 * GIB);
            assert_eq!(
                allocation.release_backed(verified),
                0,
                "a spent token cannot authorize a second release"
            );
        }
    }

    #[test]
    fn ledger_non_device_rows_publish_only_owner_stated_backing() {
        use crate::family::mem::resource_ledger::{
            MemoryTopology, PhysicalMemoryDomain, ResourceLedger, ResourceOwnerKind,
        };
        use std::sync::Arc;

        const GIB: u64 = 1 << 30;
        let ledger = Arc::new(ResourceLedger::new(MemoryTopology::Discrete {
            device_capacity_bytes: 16 * GIB,
            host_capacity_bytes: 16 * GIB,
        }));
        ledger.set_local_nvme_capacity(Some(16 * GIB));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "worker");
        let _host = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
                3 * GIB,
            )
            .expect("host reserve fits")
            .commit();
        let _nvme = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::LocalNvme,
                ResourceCategory::GlobalKv,
                2 * GIB,
            )
            .expect("nvme reserve fits")
            .commit();
        let rows = ledger_non_device_rows(&ledger);
        let host = rows
            .iter()
            .find(|row| {
                row.domain == PhysicalMemoryDomain::HostRam
                    && row.category == ResourceCategory::ExpertWeights
            })
            .expect("host backing row");
        assert_eq!(host.backed_bytes, 3 * GIB);
        assert_eq!(host.occupied_bytes, Some(3 * GIB));
        assert_eq!(host.live_bytes, Some(3 * GIB));
        let nvme = rows
            .iter()
            .find(|row| {
                row.domain == PhysicalMemoryDomain::LocalNvme
                    && row.category == ResourceCategory::GlobalKv
            })
            .expect("local nvme backing row");
        assert_eq!(nvme.backed_bytes, 2 * GIB);
        assert_eq!(nvme.occupied_bytes, Some(2 * GIB));
        assert_eq!(nvme.live_bytes, Some(2 * GIB));
        assert!(
            !rows
                .iter()
                .any(|row| row.domain == PhysicalMemoryDomain::UnifiedMemory),
            "a domain with no owner-stated backing stays absent"
        );
        assert!(
            !rows
                .iter()
                .any(|row| row.domain == PhysicalMemoryDomain::DiscreteDevice),
            "device rows are owned by the step and are not duplicated"
        );
        let slot = AccountingSlot::new();
        slot.set_worker_instance("w1");
        assert!(slot.publish_backing_rows_with_ledger(
            7,
            &[(ResourceCategory::GlobalKv, 4 * GIB)],
            Some(&ledger),
        ));
        let published = slot.latest().expect("published report");
        assert_eq!(
            published
                .row(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::ExpertWeights
                )
                .map(|row| row.backed_bytes),
            Some(3 * GIB)
        );
        assert!(!slot.publish_backing_rows_with_ledger(
            7,
            &[(ResourceCategory::GlobalKv, 4 * GIB)],
            Some(&ledger),
        ));
        slot.mark_dirty();
        assert!(slot.publish_backing_rows_with_ledger(
            7,
            &[(ResourceCategory::GlobalKv, 4 * GIB)],
            Some(&ledger),
        ));
    }

    #[test]
    fn an_out_of_commit_order_ledger_row_never_refuses_the_device_rows() {
        use crate::family::mem::resource_ledger::{
            LocalNvmeBudgetInput, MemoryTopology, PhysicalMemoryDomain, ResourceLedger,
        };
        use std::sync::Arc;

        const GIB: u64 = 1 << 30;
        let ledger = Arc::new(ResourceLedger::new(MemoryTopology::Discrete {
            device_capacity_bytes: 16 * GIB,
            host_capacity_bytes: 16 * GIB,
        }));
        ledger.set_local_nvme_capacity(Some(16 * GIB));
        // The disk owner states occupancy as committed bytes, which may exceed the physically
        // used bytes it states as backing.
        ledger.record_local_nvme_budget(LocalNvmeBudgetInput {
            total_quota_bytes: 16 * GIB,
            kv_disk_quota_bytes: 8 * GIB,
            kv_disk_used_bytes: 2 * GIB,
            kv_disk_committed_bytes: 6 * GIB,
            ..Default::default()
        });
        let report = AccountingReport::from_worker_categories(
            1,
            vec![row(4 * GIB, Some(GIB), Some(GIB))],
            Some(&ledger),
        );
        assert!(
            report
                .row(PhysicalMemoryDomain::LocalNvme, ResourceCategory::GlobalKv)
                .is_none(),
            "a non-device category the ledger states out of commit order is not published"
        );
        assert!(
            report.invariant_holds(),
            "an owner-stated non-device row must never refuse the step's own device rows"
        );
        assert!(
            report
                .row(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .is_some(),
            "the step's device row is still published"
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
