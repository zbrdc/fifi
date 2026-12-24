use super::*;
use crate::kernels::cuda::CudaContext;

/// Declare before constructing backing, then store after it in field drop order.
/// Failed publication must retain its credit through the same free as a live charge.
pub(crate) struct WorkerBacking {
    pending: Option<LedgerReservation>,
    live: Option<CommittedAllocation>,
    pin: Option<StagingPin>,
}

impl WorkerBacking {
    pub(crate) fn device(
        ledger: &Arc<ResourceLedger>,
        category: ResourceCategory,
        bytes: u64,
    ) -> Result<Self, EngError> {
        let owner = ledger
            .lock_book()
            .worker_set
            .as_ref()
            .ok_or_else(|| refuse("missing CUDA load owner"))?
            .load_owner;
        Self::reserve(ledger, owner, category, bytes)
    }

    /// Fixed allocations use ordinary additive reservations. Reuse one owner per
    /// device ledger: opening a sizing probe or retrying must not grow the owner map.
    pub(crate) fn step(
        admission: &VmmAdmission,
        category: ResourceCategory,
        bytes: u64,
    ) -> Result<Self, EngError> {
        let ledger = &admission.ledger;
        let owner = ledger
            .step_owner
            .get_or_init(|| ledger.register_owner(ResourceOwnerKind::Engine, "CUDA step backing"));
        Self::reserve(ledger, *owner, category, bytes)
    }

    /// Group-funded worker loads retain their existing binding. A dense reservation
    /// predates expert loading, so it never covers pre-existing experts.
    pub(crate) fn step_admission(&self) -> Option<VmmAdmission> {
        let allocation = self.live.as_ref()?;
        let ledger = &allocation.ledger;
        (ledger.step_owner.get() == Some(&allocation.owner)).then(|| VmmAdmission {
            ledger: Arc::clone(ledger),
            snapshot_covers_experts: false,
        })
    }

    fn reserve(
        ledger: &Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        category: ResourceCategory,
        bytes: u64,
    ) -> Result<Self, EngError> {
        let credit = ledger
            .try_reserve(owner, DiscreteDevice, category, bytes)
            .map_err(|e| refuse(&format!("CUDA load: {e}")))?;
        Ok(Self {
            pending: Some(credit),
            live: None,
            pin: None,
        })
    }

    pub(crate) fn upload_slot_bytes(slot: usize) -> Result<u64, EngError> {
        (slot as u64)
            .checked_mul(2)
            .ok_or_else(|| EngError::MemoryPlan("upload slots overflow".into()))
    }

    pub(crate) fn upload_slots(
        ledger: &Arc<ResourceLedger>,
        slot: usize,
    ) -> Result<Self, EngError> {
        let bytes = Self::upload_slot_bytes(slot)?;
        let lead = ledger
            .lock_book()
            .worker_set
            .as_ref()
            .ok_or_else(|| refuse("missing CUDA load owner"))?
            .host_lead
            .clone();
        let lead = lead.as_ref().unwrap_or(ledger);
        let owner = lead
            .lock_book()
            .worker_set
            .as_ref()
            .ok_or_else(|| refuse("missing upload staging owner"))?
            .staging_owner;
        let credit = lead
            .try_reserve(owner, HostRam, StagingBuffers, bytes)
            .map_err(|e| refuse(&format!("upload staging: {e}")))?;
        let pin = lead.try_pin_staging(bytes)?;
        Ok(Self {
            pending: Some(credit),
            pin: Some(pin),
            live: None,
        })
    }

    /// Only after the previous ring has drained and freed successfully. Keep the
    /// pin allowance and turn backing back into credit without a headroom gap.
    pub(crate) fn recycle_upload_slots(&mut self) -> Result<(), EngError> {
        let mut charge = self
            .live
            .take()
            .filter(|_| self.pin.is_some())
            .ok_or_else(|| refuse("missing committed upload slots"))?;
        let ledger = Arc::clone(&charge.ledger);
        ledger.with_cross_process_book_lock(|cp, book| {
            let _pub = ledger.publish_guard(book);
            let bytes = charge.backed_bytes;
            ledger.undo_commit_allocation_locked(
                book,
                charge.owner,
                charge.domain,
                charge.category,
                bytes,
                bytes,
                charge.occupied_bytes,
                charge.live_bytes,
            );
            charge.active = false;
            self.pending = Some(LedgerReservation {
                ledger: Arc::clone(&ledger),
                owner: charge.owner,
                domain: charge.domain,
                category: charge.category,
                reserved_bytes: bytes,
                active: true,
            });
            // On publication failure the caller aborts and drops the restored credit.
            ledger.publish_cross_process_locked(cp, book)
        })
    }

    pub(crate) fn commit(&mut self, bytes: u64) -> Result<(), EngError> {
        let credit = self
            .pending
            .as_ref()
            .ok_or_else(|| refuse("missing load reservation"))?;
        if bytes != credit.reserved_bytes() {
            return Err(refuse("CUDA load backing mismatch"));
        }
        match self
            .pending
            .take()
            .unwrap()
            .commit_bytes(bytes, bytes, bytes)
        {
            Ok(charge) => self.live = Some(charge),
            Err((credit, err)) => {
                self.pending = Some(credit);
                return Err(refuse(&format!("CUDA load commit: {err}")));
            }
        }
        Ok(())
    }
}

impl Drop for WorkerBacking {
    fn drop(&mut self) {
        CudaContext::retire_after_device_frees((
            self.pending.take(),
            self.live.take(),
            self.pin.take(),
        ));
    }
}
