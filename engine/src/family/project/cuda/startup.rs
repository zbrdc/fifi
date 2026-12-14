//! Eager backing through serial upload plus one explicit state and workspace
//! replacement per device. Not a budget for arbitrary subsequent growth.
use super::*;
use crate::family::decode_step::state_layout::StateLayout;
use crate::family::mem::resource_ledger::{
    IssuedWorkerGrantGuard, ResourceOwnerId,
    worker_set::{DeviceSample, HostSample, StageDemand},
};
use crate::family::yarn_policy::YarnPolicy;
use crate::kernels::cuda::{
    ArenaPlan, CardShard,
    peer_ring::{LinkTransport, MailboxLayout},
};
use std::sync::Arc;

fn rotary_bytes(policy: &YarnPolicy) -> Result<usize, EngError> {
    policy
        .pair_count()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| EngError::MemoryPlan("CUDA rotary table overflow".into()))
}

/// One immutable table per card. Drop buffers before retiring their charges.
pub(crate) struct RotaryTables {
    policy: Option<YarnPolicy>,
    buffers: Vec<DeviceBuffer>,
    funding: Vec<WorkerBacking>,
}

impl RotaryTables {
    pub(crate) fn policy(&self) -> Option<&YarnPolicy> {
        self.policy.as_ref()
    }

    pub(crate) fn buffer(&self, card: usize) -> Option<&DeviceBuffer> {
        self.policy.as_ref().map(|_| &self.buffers[card])
    }

    pub(crate) fn upload(
        contexts: &[CudaContext],
        policy: Option<YarnPolicy>,
    ) -> Result<Self, EngError> {
        if contexts.is_empty() {
            return Err(EngError::BadRequest("empty CUDA rotary group".into()));
        }
        let mut tables = Self {
            policy,
            buffers: Vec::new(),
            funding: Vec::new(),
        };
        let Some(yarn) = &tables.policy else {
            return Ok(tables);
        };
        let bytes = rotary_bytes(yarn)?;
        let ledgers = card_upload_ledgers(contexts)?;
        let Some(lead) = ledgers.first() else {
            for ctx in contexts {
                let table = crate::family::yarn_policy::upload_opt_inv_freq(ctx, Some(yarn))?;
                tables.buffers.push(table.expect("requested rotary table"));
            }
            return Ok(tables);
        };
        for ctx in contexts {
            ctx.check_worker_upload()?;
        }
        for ledger in &ledgers {
            tables.funding.push(WorkerBacking::device(
                ledger,
                ResourceCategory::DenseWeights,
                bytes as u64,
            )?);
        }
        let mut slots = WorkerBacking::upload_slots(lead, upload_slot_bytes(bytes)?)?;
        for (ctx, charge) in contexts.iter().zip(&mut tables.funding) {
            if !tables.buffers.is_empty() {
                slots.recycle_upload_slots()?;
            }
            let (buffer, retired) = ctx.with_worker_upload(slots, bytes, || {
                ctx.upload_worker_raw(bytes, bytes, &mut |at, dst| {
                    if at != 0 || dst.len() != bytes {
                        return Err(EngError::MemoryPlan(
                            "expected one whole rotary table".into(),
                        ));
                    }
                    for (part, freq) in dst
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(yarn.inv_freq_iter())
                    {
                        *part = (freq as f32).to_le_bytes();
                    }
                    Ok(())
                })
            })?;
            slots = retired;
            charge.commit(buffer.physical_device_bytes() as u64)?;
            tables.buffers.push(buffer);
        }
        Ok(tables)
    }
}

pub(crate) struct StartupCard<'a> {
    pub(crate) key: &'a str,
    pub(crate) arena: &'a ArenaPlan,
    pub(crate) state: StateLayout,
    pub(crate) next_state: Option<StateLayout>,
    pub(crate) workspace_call: Option<WorkspaceShape>,
    pub(crate) free_floor: u64,
    pub(crate) upload: &'a CardUploadPlan,
}

#[derive(Debug)]
pub(crate) struct DeviceDemand {
    pub(crate) key: String,
    pub(crate) startup: u64,
    pub(crate) peak: u64,
    pub(crate) free_floor: u64,
}

#[derive(Debug)]
pub(crate) struct StartupDemand {
    devices: Vec<DeviceDemand>,
    pinned: u64,
    /// Persistent ring backing after temporary upload slots retire.
    pub(crate) settled_pin: u64,
}

impl StartupDemand {
    pub(crate) fn plan(
        admission: &Admission,
        ring_payload: usize,
        routes: &[Vec<LinkTransport>],
        weights: &GgufWeights,
        cards: &[StartupCard<'_>],
        yarn: Option<&YarnPolicy>,
    ) -> Result<Self, EngError> {
        let layout = MailboxLayout::new(cards.len(), ring_payload)?;
        let ring = layout.staging_budget(routes)?;
        let transport = ring.worker_device_bytes(layout)?;
        let workspace = admission.workspace_bytes()?;
        let overflow = || EngError::MemoryPlan("CUDA startup backing overflow".into());
        let mut devices: Vec<DeviceDemand> = Vec::with_capacity(cards.len());
        let rotary = yarn.map_or(Ok(0), rotary_bytes)?;
        // Rotary tables and weights use the same lead pin budget in disjoint phases.
        let mut slot = rotary;
        for card in cards {
            if card.key.is_empty() || devices.iter().any(|d| d.key == card.key) {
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
                rotary as u64,
                dense,
                expert,
            ]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(overflow)?;
            let next = match card.next_state {
                None => 0,
                Some(next)
                    if next.same_form(&card.state)
                        && next.kv.capacity >= card.state.kv.capacity =>
                {
                    next.bytes()? as u64
                }
                Some(_) => {
                    return Err(EngError::MemoryPlan(
                        "incompatible CUDA state growth".into(),
                    ));
                }
            };
            let grow = card
                .workspace_call
                .map_or(Ok(0), |call| admission.replacement_bytes(call))?;
            let peak = bytes
                .checked_add(next)
                .and_then(|v| v.checked_add(grow))
                .ok_or_else(overflow)?;
            peak.checked_add(card.free_floor).ok_or_else(overflow)?;
            devices.push(DeviceDemand {
                key: card.key.to_owned(),
                startup: bytes,
                peak,
                free_floor: card.free_floor,
            });
            slot = slot.max(capacity);
        }
        let pinned = ring
            .pinned_bytes
            .checked_add(upload_slot_bytes(slot)?)
            .ok_or_else(overflow)?;
        Ok(Self {
            devices,
            pinned,
            settled_pin: ring.pinned_bytes,
        })
    }

    pub(crate) fn devices(&self) -> &[DeviceDemand] {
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
        sample_host: impl FnOnce() -> Result<HostSample, EngError>,
        sample: impl FnOnce() -> Result<Vec<DeviceSample>, EngError>,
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
            .map(|(device, (ledger, owner))| StageDemand {
                ledger: Arc::clone(ledger),
                owner: *owner,
                key: device.key.clone(),
                bytes: device.peak,
                free_floor: device.free_floor,
            })
            .collect::<Vec<_>>();
        ResourceLedger::reserve_sampled_worker_set(
            &stages,
            0,
            self.pinned_bytes(),
            pin_limit,
            sample_host,
            sample,
        )
    }
}
