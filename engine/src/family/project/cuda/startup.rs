//! Initial physical backing through the last serial upload, not a runtime
//! growth allowance or a replacement for placement and free-memory floors.
use super::*;
use crate::family::decode_step::state_layout::StateLayout;
use crate::family::mem::resource_ledger::{
    IssuedWorkerGrantGuard, ResourceOwnerId, worker_set::StageDemand,
};
use crate::kernels::cuda::{
    ArenaPlan, CardShard,
    peer_ring::{LinkTransport, MailboxLayout},
};
use std::sync::Arc;

pub(crate) struct StartupCard<'a> {
    pub(crate) key: &'a str,
    pub(crate) arena: &'a ArenaPlan,
    pub(crate) state: StateLayout,
    pub(crate) upload: &'a CardUploadPlan,
}

#[derive(Debug)]
pub(crate) struct StartupDemand {
    devices: Vec<(String, u64)>,
    pinned: u64,
}

impl StartupDemand {
    pub(crate) fn plan(
        admission: &Admission,
        ring_payload: usize,
        routes: &[Vec<LinkTransport>],
        weights: &GgufWeights,
        cards: &[StartupCard<'_>],
    ) -> Result<Self, EngError> {
        let layout = MailboxLayout::new(cards.len(), ring_payload)?;
        let ring = layout.staging_budget(routes)?;
        let transport = ring.worker_device_bytes(layout)?;
        let workspace = admission.workspace_bytes()?;
        let overflow = || EngError::MemoryPlan("CUDA startup backing overflow".into());
        let mut devices = Vec::with_capacity(cards.len());
        let mut slot = 0;
        for card in cards {
            if card.key.is_empty() || devices.iter().any(|(key, _)| key == card.key) {
                return Err(EngError::MemoryPlan(
                    "missing or duplicate CUDA startup key".into(),
                ));
            }
            let (names, slices) = card.upload.refs();
            let plan = plan_load(
                false,
                weights,
                &names,
                &[],
                &[],
                LoadOptions {
                    layout: WeightLayout::Native,
                    ..LoadOptions::default()
                },
                &slices,
                card.upload.host_expert_bytes,
                true,
            )?;
            let ([dense, expert], capacity) = worker_geometry(&plan, CHUNK_LIMIT)?;
            let bytes = [
                workspace,
                transport,
                CardShard::backing_bytes(card.arena)?,
                card.state.bytes()? as u64,
                dense,
                expert,
            ]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(overflow)?;
            devices.push((card.key.to_owned(), bytes));
            slot = slot.max(capacity);
        }
        let pinned = ring
            .pinned_bytes
            .checked_add(upload_slot_bytes(slot)?)
            .ok_or_else(overflow)?;
        Ok(Self { devices, pinned })
    }

    pub(crate) fn devices(&self) -> &[(String, u64)] {
        &self.devices
    }

    pub(crate) fn pinned_bytes(&self) -> u64 {
        self.pinned
    }

    /// The ledger checks each plan key against the corresponding live bridge
    /// under the same transaction that admits all devices and the lead host.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "managed serving remains gated on runtime accounting"
        )
    )]
    pub(crate) fn reserve(
        &self,
        books: &[(Arc<ResourceLedger>, ResourceOwnerId)],
        pin_limit: u64,
    ) -> Result<Vec<IssuedWorkerGrantGuard>, EngError> {
        if books.len() != self.devices().len() {
            return Err(EngError::MemoryPlan(
                "incomplete CUDA startup ledgers".into(),
            ));
        }
        let stages = self
            .devices()
            .iter()
            .zip(books)
            .map(|((key, bytes), (ledger, owner))| StageDemand {
                ledger: Arc::clone(ledger),
                owner: *owner,
                key: key.clone(),
                bytes: *bytes,
            })
            .collect::<Vec<_>>();
        ResourceLedger::try_reserve_worker_set(&stages, 0, self.pinned_bytes(), pin_limit)
    }
}
