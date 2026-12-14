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
        let credit = ledger
            .try_reserve(owner, DiscreteDevice, category, bytes)
            .map_err(|e| refuse(&format!("CUDA load: {e}")))?;
        Ok(Self {
            pending: Some(credit),
            live: None,
            pin: None,
        })
    }

    pub(crate) fn upload_slots(ledger: &Arc<ResourceLedger>, bytes: u64) -> Result<Self, EngError> {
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
