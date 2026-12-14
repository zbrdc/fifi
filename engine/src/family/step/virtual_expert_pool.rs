//! CUDA shared raw-byte double-buffered cold-staging pool and unified staged-projection dispatch
//! for [`super::CompactedExpertStore`].
//!
//! When `FIFI_EXPERT_RAW_STAGE_POOL` resolves to `true`, [`RawStagePool`] allocates one pair of
//! raw-byte ping-pong device banks (`[RawStageBank; 2]`, `staging_reserve_bytes / 2` per bank) and
//! one shared pinned host DMA ring (admitted against [`HostFacts`] / `HostLedger` before pinning)
//! sized across all layer triples. Each layer dynamically carves 256-byte-aligned `[gate, up, down]`
//! sub-ranges matching its `[GgufType; 3]` `slice_bytes`, eliminating the `1 / n_triples` capacity
//! split of per-triple banks while preserving GPU-only `ready` (RAW) and `consumed` (WAR)
//! [`DeviceEvent`] synchronization and reporting exact VRAM + pinned host bytes to `ResourceLedger`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::EngError;
use crate::expert_tier::cpu_pool::MappedRegion;
use crate::expert_tier::{RawStageBankLayout, RawStagePoolPlan};
use crate::family::mem::HostFacts;
use crate::family::mem::resource_cost::{SharedResourceCost, TransferChannel};
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::step::moe::{ExpertInput, ExpertStep};
use crate::family::step::rows::StepIo;
use crate::kernels::cuda::prefill::gemm_q::{GemmQIds, GemmQType};
use crate::kernels::cuda::prefill::grouped::{
    GroupedWeight, RoutedGroupedCall, RoutedX, routed_gemm_grouped,
};
use crate::kernels::cuda::resident::matvec_expert::ExpertMatvecCall;
use crate::kernels::cuda::resident::matvec_gguf_f32::ExpertF32Call;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, ExpertBank, PinnedBuf,
};
use crate::kernels::vmm_core::VmmSwitchConfig;
use crate::weights::{GgufType, GgufWeights};

use super::{
    CalibTiming, ColdStageBank, LayerEntry, RING_BATCH, RING_DEPTH, RingSlot, StagedBatch,
};

/// Options controlling [`super::CompactedExpertStore`] cold-staging and VMM backing behavior.
#[derive(Clone, Debug)]
pub(crate) struct CompactedStoreOptions {
    pub(crate) raw_stage_pool: bool,
    /// Resolved `FIFI_CUDA_VMM` switch policy (strictly default-off experimental until promoted).
    pub(crate) vmm: VmmSwitchConfig,
    /// Optional pre-existing shared [`ResourceLedger`] so VMM expert stacks share one authoritative
    /// ledger with KV pools and `PooledSessions` without splitting accounting.
    pub(crate) vmm_ledger: Option<Arc<ResourceLedger>>,
}

impl Default for CompactedStoreOptions {
    fn default() -> Self {
        Self {
            raw_stage_pool: false,
            vmm: VmmSwitchConfig::disabled(),
            vmm_ledger: None,
        }
    }
}

/// One dynamically carved or bank-owned expert stack projection (`gate`, `up`, or `down`).
#[derive(Clone, Copy)]
pub(super) struct StagedProjection<'a> {
    pub(super) range: DeviceRange<'a>,
    pub(super) quant: QuantType,
    pub(super) k: usize,
    pub(super) rows_per_expert: usize,
    pub(super) experts: usize,
    pub(super) stride_bytes: usize,
}

/// Three `[gate, up, down]` views over one active cold-staging bank.
#[derive(Clone, Copy)]
pub(super) struct StagedBank<'a> {
    pub(super) gate: StagedProjection<'a>,
    pub(super) up: StagedProjection<'a>,
    pub(super) down: StagedProjection<'a>,
}

impl<'a> StagedBank<'a> {
    pub(super) fn from_expert_bank(bank: &'a ExpertBank) -> Result<Self, EngError> {
        let slots = bank.slots_of();
        let [s0, s1, s2] = bank.slice_bytes()?;
        let proj = |w: &'a crate::kernels::cuda::NativeWeight, stride: usize| {
            Ok::<StagedProjection<'a>, EngError>(StagedProjection {
                range: w.buffer().range(0, slots * stride)?,
                quant: w.quant(),
                k: w.k(),
                rows_per_expert: w.n_rows() / slots.max(1),
                experts: slots,
                stride_bytes: stride,
            })
        };
        Ok(Self {
            gate: proj(bank.gate(), s0)?,
            up: proj(bank.up(), s1)?,
            down: proj(bank.down(), s2)?,
        })
    }
}

/// One raw-byte ping-pong staging bank holding dynamically carved 256-byte-aligned sub-ranges.
pub(super) struct RawStageBank {
    buf: DeviceBuffer,
    active: Option<RawStageBankLayout>,
}

impl RawStageBank {
    fn new(ctx: &CudaContext, stream: &DeviceStream, bytes: usize) -> Result<Self, EngError> {
        let buf = ctx.allocate(bytes)?;
        buf.zero_at(stream, 0, bytes)?;
        Ok(Self { buf, active: None })
    }

    fn vram_bytes(&self) -> u64 {
        self.buf.bytes() as u64
    }

    fn staged_bank(&self, layer: &LayerEntry) -> Result<StagedBank<'_>, EngError> {
        let layout = self.active.ok_or_else(|| EngError::Backend {
            operation: "moe_evict_raw_stage",
            message: "raw stage bank read before staging layout was armed".into(),
        })?;
        let quant_of = |which: usize| -> Result<QuantType, EngError> {
            let g = layer.geometry.quant[which];
            QuantType::from_gguf(g).ok_or_else(|| {
                EngError::BadRequest(format!("raw stage bank: unsupported quant {}", g.name()))
            })
        };
        let (hidden, inter) = (layer.geometry.hidden, layer.geometry.inter);
        Ok(StagedBank {
            gate: StagedProjection {
                range: self.buf.range(layout.offsets[0], layout.lengths[0])?,
                quant: quant_of(0)?,
                k: hidden,
                rows_per_expert: inter,
                experts: layout.slots,
                stride_bytes: layout.slice_bytes[0],
            },
            up: StagedProjection {
                range: self.buf.range(layout.offsets[1], layout.lengths[1])?,
                quant: quant_of(1)?,
                k: hidden,
                rows_per_expert: inter,
                experts: layout.slots,
                stride_bytes: layout.slice_bytes[1],
            },
            down: StagedProjection {
                range: self.buf.range(layout.offsets[2], layout.lengths[2])?,
                quant: quant_of(2)?,
                k: inter,
                rows_per_expert: hidden,
                experts: layout.slots,
                stride_bytes: layout.slice_bytes[2],
            },
        })
    }
}

/// Shared double-buffered raw-byte cold-staging arena (`[RawStageBank; 2]`) plus one shared pinned
/// DMA ring serving all `[GgufType; 3]` layer triples.
pub(super) struct RawStagePool {
    plan: RawStagePoolPlan,
    banks: [RawStageBank; 2],
    ready: [DeviceEvent; 2],
    consumed: [DeviceEvent; 2],
    pub(super) bank_live: [bool; 2],
    bank_cursor: usize,
    ring: Vec<RingSlot>,
    ring_cursor: usize,
    calib: [CalibTiming; 2],
}

impl RawStagePool {
    pub(super) fn new(
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        plan: RawStagePoolPlan,
    ) -> Result<Self, EngError> {
        if let Ok(facts) = HostFacts::read("raw stage pool", "RawStagePool") {
            facts.admit_payload(plan.pinned_ring_total_bytes, "raw stage pinned ring")?;
        }
        let bank0 = RawStageBank::new(ctx, copy_stream, plan.bank_bytes)?;
        let bank1 = RawStageBank::new(ctx, copy_stream, plan.bank_bytes)?;
        copy_stream.synchronize()?;
        let mut ring = Vec::with_capacity(RING_DEPTH);
        for _ in 0..RING_DEPTH {
            ring.push(RingSlot {
                buf: ctx.pinned_buf(plan.pinned_ring_slot_bytes)?,
                event: ctx.host_sync_event()?,
                pending: false,
                pcie_flight: None,
            });
        }
        Ok(Self {
            plan,
            banks: [bank0, bank1],
            ready: [ctx.event()?, ctx.event()?],
            consumed: [ctx.event()?, ctx.event()?],
            bank_live: [false, false],
            bank_cursor: 0,
            ring,
            ring_cursor: 0,
            calib: [CalibTiming::new(ctx)?, CalibTiming::new(ctx)?],
        })
    }

    pub(super) fn vram_bytes(&self) -> u64 {
        self.banks[0].vram_bytes() + self.banks[1].vram_bytes()
    }

    pub(super) fn pinned_host_bytes(&self) -> u64 {
        self.ring
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.buf.len() as u64))
    }

    pub(super) fn layout_for_layer(
        &self,
        layer: &LayerEntry,
    ) -> Result<RawStageBankLayout, EngError> {
        let max_slots = layer.n_experts.max(layer.geometry.top_k);
        RawStageBankLayout::plan(
            self.plan.bank_bytes,
            layer.geometry.top_k,
            max_slots,
            layer.slice_bytes,
        )
    }

    pub(super) fn harvest_completed_timings(&mut self) -> Result<Vec<(u64, u64)>, EngError> {
        for slot in &mut self.ring {
            let _ = slot.retire_if_complete()?;
        }
        let mut out = Vec::new();
        for c in &mut self.calib {
            if let Some(sample) = c.try_harvest()? {
                out.push(sample);
            }
        }
        Ok(out)
    }

    pub(super) fn drain(&mut self, copy_stream: &DeviceStream) -> Vec<(u64, u64)> {
        let sync_ok = copy_stream.synchronize().is_ok();
        for slot in &mut self.ring {
            slot.drain_complete(copy_stream);
        }
        let mut harvested = Vec::new();
        for c in &mut self.calib {
            if sync_ok && let Ok(Some(sample)) = c.try_harvest() {
                harvested.push(sample);
            }
            c.active = false;
        }
        harvested
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_stack_batches(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        bank_idx: usize,
        layout: RawStageBankLayout,
        layer: &LayerEntry,
        experts: &[u16],
        which: usize,
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
        record_calib: bool,
        started_timing: &mut bool,
        scratch_read: &mut Vec<u8>,
    ) -> Result<(u64, u64), EngError> {
        let slice_bytes = layer.slice_bytes[which];
        let base_off = layout.offsets[which];
        let mut stack_bytes = 0u64;
        let mut host_read_dur = Duration::ZERO;
        for (batch_idx, batch) in experts.chunks(RING_BATCH).enumerate() {
            let first_channel = batch_idx * RING_BATCH;
            let slot_idx = self.ring_cursor % self.ring.len();
            self.ring_cursor = self.ring_cursor.wrapping_add(1);
            let slot = &mut self.ring[slot_idx];
            slot.wait_and_retire()?;
            let read_started = Instant::now();
            {
                let _nvme_guard = shared_cost.map(|s| s.begin_transfer(TransferChannel::NvmeRead));
                fill_ring_slot_batch(
                    &mut slot.buf,
                    layer,
                    which,
                    slice_bytes,
                    batch,
                    gguf,
                    region,
                    scratch_read,
                )?;
            }
            host_read_dur = host_read_dur.saturating_add(read_started.elapsed());
            let batch_bytes = batch.len() * slice_bytes;
            let dst_off = base_off + first_channel * slice_bytes;
            let dst = self.banks[bank_idx].buf.range(dst_off, batch_bytes)?;
            if record_calib && !*started_timing {
                copy_stream.record_timing(&self.calib[bank_idx].t_start)?;
                *started_timing = true;
            }
            // Keep the H2D flight guard owned inside the ring slot until hardware DMA completion.
            slot.arm_pcie_flight(shared_cost);
            if let Err(err) = ctx.copy_from_pinned(copy_stream, &mut slot.buf, 0, dst) {
                slot.pcie_flight = None;
                return Err(err);
            }
            slot.pending = true;
            copy_stream.record(&slot.event)?;
            stack_bytes = stack_bytes.saturating_add(batch_bytes as u64);
        }
        let host_read_us = host_read_dur.as_micros().min(u128::from(u64::MAX)) as u64;
        Ok((stack_bytes, host_read_us))
    }

    pub(super) fn ring_slot_bytes(&self) -> usize {
        self.ring.first().map_or(0, |s| s.buf.len())
    }

    pub(super) fn enqueue_from_host_slice(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        dst: DeviceRange<'_>,
        src_bytes: &[u8],
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> Result<(), EngError> {
        super::ring_enqueue_from_host_slice(
            &mut self.ring,
            &mut self.ring_cursor,
            ctx,
            copy_stream,
            dst,
            src_bytes,
            shared_cost,
        )
        .map_err(|(_, err)| err)
    }

    pub(super) fn enqueue_packed_expert(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        dsts: [DeviceRange<'_>; 3],
        slices: [&[u8]; 3],
        trailing_slot_row: Option<(DeviceRange<'_>, &[u8])>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> Result<bool, (usize, EngError)> {
        super::ring_enqueue_packed_expert(
            &mut self.ring,
            &mut self.ring_cursor,
            ctx,
            copy_stream,
            dsts,
            slices,
            trailing_slot_row,
            shared_cost,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_stage_stacks(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        bank_idx: usize,
        layout: RawStageBankLayout,
        layer: &LayerEntry,
        experts: &[u16],
        stacks: &[usize],
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
        sync_drain: bool,
    ) -> Result<(u64, u64), EngError> {
        if self.bank_live[bank_idx] {
            copy_stream.wait(&self.consumed[bank_idx])?;
        }
        self.banks[bank_idx].active = Some(layout);
        let record_calib = !self.calib[bank_idx].active;
        let mut total_bytes = 0u64;
        let mut host_read_us = 0u64;
        let mut started_timing = false;
        let mut scratch_read = Vec::new();
        for &which in stacks {
            if which >= 3 {
                return Err(EngError::BadRequest(format!(
                    "raw stage pool: invalid stack index {which}"
                )));
            }
            let (added, read_us) = self.stage_stack_batches(
                ctx,
                copy_stream,
                bank_idx,
                layout,
                layer,
                experts,
                which,
                gguf,
                region,
                shared_cost,
                record_calib,
                &mut started_timing,
                &mut scratch_read,
            )?;
            total_bytes = total_bytes.saturating_add(added);
            host_read_us = host_read_us.saturating_add(read_us);
        }
        if started_timing {
            copy_stream.record_timing(&self.calib[bank_idx].t_end)?;
            copy_stream.record(&self.calib[bank_idx].done)?;
            self.calib[bank_idx].bytes = total_bytes;
            self.calib[bank_idx].active = true;
        }
        if sync_drain {
            for slot in &mut self.ring {
                slot.wait_and_retire()?;
            }
            if started_timing {
                self.calib[bank_idx].done.synchronize()?;
            }
        } else {
            copy_stream.record(&self.ready[bank_idx])?;
        }
        Ok((total_bytes, host_read_us))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_into(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        bank_idx: usize,
        layer: &LayerEntry,
        experts: &[u16],
        stacks: &[usize],
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
        sync_drain: bool,
    ) -> Result<StagedBatch, EngError> {
        if experts.is_empty() || stacks.is_empty() || bank_idx >= self.banks.len() {
            return Err(EngError::BadRequest(
                "raw stage pool: invalid stage_into arguments".into(),
            ));
        }
        let layout = self.layout_for_layer(layer)?;
        if experts.len() > layout.slots {
            return Err(EngError::BadRequest(format!(
                "raw stage pool: {} cold experts exceed bank capacity {}",
                experts.len(),
                layout.slots
            )));
        }
        let harvested = self.harvest_completed_timings()?;
        match self.enqueue_stage_stacks(
            ctx,
            copy_stream,
            bank_idx,
            layout,
            layer,
            experts,
            stacks,
            gguf,
            region,
            shared_cost,
            sync_drain,
        ) {
            Ok((bytes, host_read_us)) => {
                let mut harvested = harvested;
                if sync_drain {
                    harvested.extend(self.harvest_completed_timings()?);
                }
                Ok(StagedBatch {
                    bytes,
                    host_read_us,
                    harvested,
                })
            }
            Err(err) => {
                let _ = self.drain(copy_stream);
                Err(err)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_ring_slot_batch(
    pinned: &mut PinnedBuf,
    layer: &LayerEntry,
    which: usize,
    slice_bytes: usize,
    batch: &[u16],
    gguf: &GgufWeights,
    region: Option<&Arc<dyn MappedRegion>>,
    scratch_read: &mut Vec<u8>,
) -> Result<(), EngError> {
    let read_threads = crate::family::project::cuda::load_read_threads();
    for (step, &expert) in batch.iter().enumerate() {
        let offset = (u64::from(expert))
            .checked_mul(slice_bytes as u64)
            .ok_or_else(|| EngError::BadRequest("expert_store: slice offset overflows".into()))?;
        if let Some(slice) = layer.mapped_slice(gguf, region, which, offset, slice_bytes)? {
            pinned.write(step * slice_bytes, slice)?;
        } else {
            if scratch_read.len() != slice_bytes {
                scratch_read.resize(slice_bytes, 0);
            }
            gguf.read_range_parallel(&layer.names[which], offset, scratch_read, read_threads)?;
            pinned.write(step * slice_bytes, scratch_read)?;
        }
    }
    Ok(())
}

/// Active cold-staging session abstracting either a per-triple [`ColdStageBank`] or the shared
/// variable-stride [`RawStagePool`].
pub(super) enum StageBackend<'a> {
    Split(&'a mut ColdStageBank),
    Raw(&'a mut RawStagePool),
}

impl<'a> StageBackend<'a> {
    pub(super) fn select(
        stages: &'a mut [ColdStageBank],
        raw_pool: Option<&'a mut RawStagePool>,
        quant: [GgufType; 3],
    ) -> Result<Self, EngError> {
        if let Some(pool) = raw_pool {
            return Ok(Self::Raw(pool));
        }
        let stage = stages
            .iter_mut()
            .find(|s| s.quant == quant)
            .ok_or_else(|| EngError::Backend {
                operation: "moe_evict",
                message: "expert_store: missing cold stage bank for layer quant".into(),
            })?;
        Ok(Self::Split(stage))
    }

    pub(super) fn is_raw(&self) -> bool {
        matches!(self, Self::Raw(_))
    }

    pub(super) fn cap_for_layer(&self, layer: &LayerEntry) -> Result<usize, EngError> {
        match self {
            Self::Split(stage) => Ok(stage.cap),
            Self::Raw(pool) => Ok(pool.layout_for_layer(layer)?.slots),
        }
    }

    pub(super) fn base_bank(&self) -> usize {
        match self {
            Self::Split(_) => 0,
            Self::Raw(pool) => pool.bank_cursor & 1,
        }
    }

    pub(super) fn advance_cursor(&mut self, batches_used: usize) {
        if let Self::Raw(pool) = self {
            pool.bank_cursor = (pool.bank_cursor + batches_used) & 1;
        }
    }

    pub(super) fn ring_slot_bytes(&self) -> usize {
        match self {
            Self::Split(stage) => stage.ring_slot_bytes(),
            Self::Raw(pool) => pool.ring_slot_bytes(),
        }
    }

    pub(super) fn enqueue_from_host_slice(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        dst: DeviceRange<'_>,
        src_bytes: &[u8],
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> Result<(), EngError> {
        match self {
            Self::Split(stage) => {
                stage.enqueue_from_host_slice(ctx, copy_stream, dst, src_bytes, shared_cost)
            }
            Self::Raw(pool) => {
                pool.enqueue_from_host_slice(ctx, copy_stream, dst, src_bytes, shared_cost)
            }
        }
    }

    pub(super) fn enqueue_packed_expert(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        dsts: [DeviceRange<'_>; 3],
        slices: [&[u8]; 3],
        trailing_slot_row: Option<(DeviceRange<'_>, &[u8])>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> Result<bool, (usize, EngError)> {
        match self {
            Self::Split(stage) => stage.enqueue_packed_expert(
                ctx,
                copy_stream,
                dsts,
                slices,
                trailing_slot_row,
                shared_cost,
            ),
            Self::Raw(pool) => pool.enqueue_packed_expert(
                ctx,
                copy_stream,
                dsts,
                slices,
                trailing_slot_row,
                shared_cost,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_into(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        bank_idx: usize,
        layer: &LayerEntry,
        experts: &[u16],
        stacks: &[usize],
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
        sync_drain: bool,
    ) -> Result<StagedBatch, EngError> {
        match self {
            Self::Split(stage) => stage.stage_into(
                ctx,
                copy_stream,
                bank_idx,
                layer,
                experts,
                stacks,
                gguf,
                region,
                shared_cost,
                sync_drain,
            ),
            Self::Raw(pool) => pool.stage_into(
                ctx,
                copy_stream,
                bank_idx,
                layer,
                experts,
                stacks,
                gguf,
                region,
                shared_cost,
                sync_drain,
            ),
        }
    }

    pub(super) fn wait_ready(
        &self,
        stream: &DeviceStream,
        bank_idx: usize,
    ) -> Result<(), EngError> {
        match self {
            Self::Split(stage) => stream.wait(&stage.ready[bank_idx]),
            Self::Raw(pool) => stream.wait(&pool.ready[bank_idx]),
        }
    }

    pub(super) fn mark_consumed(
        &mut self,
        stream: &DeviceStream,
        bank_idx: usize,
    ) -> Result<(), EngError> {
        match self {
            Self::Split(stage) => {
                stream.record(&stage.consumed[bank_idx])?;
                stage.bank_live[bank_idx] = true;
            }
            Self::Raw(pool) => {
                stream.record(&pool.consumed[bank_idx])?;
                pool.bank_live[bank_idx] = true;
            }
        }
        Ok(())
    }

    pub(super) fn staged_bank(
        &self,
        layer: &LayerEntry,
        bank_idx: usize,
    ) -> Result<StagedBank<'_>, EngError> {
        match self {
            Self::Split(stage) => StagedBank::from_expert_bank(&stage.banks[bank_idx]),
            Self::Raw(pool) => pool.banks[bank_idx].staged_bank(layer),
        }
    }

    pub(super) fn abort_and_drain(&mut self, copy_stream: &DeviceStream, io_stream: &DeviceStream) {
        match self {
            Self::Split(stage) => {
                let _ = stage.drain(copy_stream);
                if io_stream.synchronize().is_ok() {
                    stage.bank_live = [false, false];
                }
            }
            Self::Raw(pool) => {
                let _ = pool.drain(copy_stream);
                if io_stream.synchronize().is_ok() {
                    pool.bank_live = [false, false];
                }
            }
        }
    }
}

/// Whether `gate` and `up` staged projections satisfy the structural fused-SwiGLU requirements.
fn fused_swiglu_staged_match(gate: StagedProjection<'_>, up: StagedProjection<'_>) -> bool {
    gate.quant == up.quant
        && gate.k == up.k
        && gate.rows_per_expert == up.rows_per_expert
        && gate.experts > 0
        && gate.experts == up.experts
        && gate.stride_bytes == up.stride_bytes
        && up.quant.weight_bytes(up.rows_per_expert, up.k) == Some(up.stride_bytes)
        && gate.range.bytes() == up.range.bytes()
}

/// Whether fused gate+up+SwiGLU serves `gate` and `up` staged projections (`InHouse` and `Window`).
pub(super) fn fused_swiglu_serves_staged(
    gate: StagedProjection<'_>,
    up: StagedProjection<'_>,
) -> bool {
    crate::family::step::moe::fused_moe_swiglu_enabled() && fused_swiglu_staged_match(gate, up)
}

/// Launches fused `gate + up + SwiGLU` over `StagedProjection` sub-ranges.
pub(super) fn matvec_staged_swiglu(
    io: &StepIo<'_>,
    gate: StagedProjection<'_>,
    up: StagedProjection<'_>,
    x_q8: DeviceRange<'_>,
    ids: DeviceRange<'_>,
    act: DeviceRange<'_>,
    step: ExpertStep,
) -> Result<(), EngError> {
    io.ctx.matvec_expert_chunks(
        io.stream,
        ExpertMatvecCall {
            ty: up.quant,
            w_stack: up.range,
            ids,
            x_q8,
            x_per_slot: step.x_per_slot,
            y: act,
            y_slot_stride: step.y_slot_stride,
            k: step.k,
            rows: step.rows,
            n_expert: step.n_expert,
            n_used: step.n_used,
            glu_gate: Some(gate.range),
        },
    )
}

/// Launches single-projection expert matvec (`F32` exact or `Q8_1`) over a `StagedProjection`.
pub(super) fn matvec_staged(
    io: &StepIo<'_>,
    weight: StagedProjection<'_>,
    x: ExpertInput<'_>,
    ids: DeviceRange<'_>,
    y: DeviceRange<'_>,
    step: ExpertStep,
) -> Result<(), EngError> {
    match x {
        ExpertInput::F32(x_f32) => io.ctx.matvec_gguf_f32_expert(
            io.stream,
            ExpertF32Call {
                ty: weight.quant,
                w_stack: weight.range,
                ids,
                x: x_f32,
                x_per_slot: step.x_per_slot,
                y,
                y_slot_stride: step.y_slot_stride,
                k: step.k,
                rows: step.rows,
                n_expert: step.n_expert,
                n_used: step.n_used,
                glu_gate: None,
            },
        ),
        ExpertInput::Q8(x_q8) => io.ctx.matvec_expert(
            io.stream,
            ExpertMatvecCall {
                ty: weight.quant,
                w_stack: weight.range,
                ids,
                x_q8,
                x_per_slot: step.x_per_slot,
                y,
                y_slot_stride: step.y_slot_stride,
                k: step.k,
                rows: step.rows,
                n_expert: step.n_expert,
                n_used: step.n_used,
                glu_gate: None,
            },
        ),
    }
}

/// Launches grouped routed GEMM (`gemm_q_mmid` on Ampere+ when eligible, `gemm_dq_mmid` fallback)
/// over a dynamically carved `StagedProjection` sub-range by delegating to shared
/// [`routed_gemm_grouped`].
pub(super) fn routed_gemm_staged(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weight: StagedProjection<'_>,
    ids: &GemmQIds<'_>,
    x: &RoutedX<'_, '_>,
    ld: usize,
    dst: DeviceRange<'_>,
) -> Result<(), EngError> {
    let routed = GroupedWeight {
        base: weight.range,
        ty: weight.quant,
        k: weight.k,
        n: weight.rows_per_expert,
        stride_bytes: weight.stride_bytes,
    };
    let tc_weight = (weight.experts > 0
        && weight.rows_per_expert > 0
        && weight.stride_bytes.is_multiple_of(16))
    .then(|| GemmQType::of_prefill(weight.quant))
    .flatten()
    .map(|ty| GroupedWeight {
        base: routed.base,
        ty,
        k: routed.k,
        n: routed.n,
        stride_bytes: routed.stride_bytes,
    });
    routed_gemm_grouped(
        ctx,
        stream,
        RoutedGroupedCall {
            tc_weight,
            dq_weight: Some(routed),
            ids,
            q8: Some(x.q8),
            rows: x.rows,
            row_stride: x.row_stride,
            per_slot: x.per_slot,
            quant: &x.quant,
            ld,
            dst,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_tier::RAW_STAGE_ALIGNMENT;
    use crate::kernels::cuda::ExpertBankGeometry;

    #[test]
    fn real_gguf_mixed_quant_triples_preserve_256b_alignment_and_exact_kernel_strides() {
        let q4 = GgufType::Q4K;
        let q5 = GgufType::Q5K;
        let q6 = GgufType::Q6K;
        let geom_a = ExpertBankGeometry {
            hidden: 2048,
            inter: 512,
            top_k: 8,
            quant: [q4, q4, q6],
        };
        let geom_b = ExpertBankGeometry {
            hidden: 2048,
            inter: 512,
            top_k: 8,
            quant: [q4, q5, q6],
        };
        let slices_a = geom_a.slice_bytes().expect("slices A");
        let slices_b = geom_b.slice_bytes().expect("slices B");
        let reserve = 64u64 << 20;

        let plan = RawStagePoolPlan::new(reserve, 8, RING_BATCH, RING_DEPTH, &[slices_a, slices_b])
            .expect("pool plan");
        assert_eq!(plan.bank_bytes, 32 << 20);
        assert_eq!(plan.total_device_bytes, 64 << 20);

        let layout_a = RawStageBankLayout::plan(plan.bank_bytes, 8, 256, slices_a).expect("A");
        let layout_b = RawStageBankLayout::plan(plan.bank_bytes, 8, 256, slices_b).expect("B");
        for (layout, slices) in [(layout_a, slices_a), (layout_b, slices_b)] {
            for (idx, &stride) in slices.iter().enumerate() {
                assert_eq!(layout.offsets[idx] % RAW_STAGE_ALIGNMENT, 0);
                assert_eq!(layout.lengths[idx], layout.slots * stride);
                assert_eq!(stride % 16, 0, "Ampere gemm_q_mmid 16B stride check");
            }
        }
        let widest_bytes = slices_b.iter().sum::<usize>() as u64;
        let (split_a, shared_a) =
            RawStagePoolPlan::split_vs_shared_slots(reserve, 2, 8, 256, slices_a, widest_bytes)
                .expect("split vs shared");
        assert_eq!(shared_a, 2 * split_a);
    }

    #[test]
    fn fused_swiglu_serves_staged_covers_window_and_inhouse_with_shape_guards() {
        if !crate::kernels::cuda::device_present(
            "fused_swiglu_serves_staged_covers_window_and_inhouse_with_shape_guards",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        for ty in [
            QuantType::Q4K,
            QuantType::Q5K,
            QuantType::Q3K,
            QuantType::Q40,
            QuantType::Q2K,
            QuantType::Iq3Xxs,
            QuantType::Iq3S,
            QuantType::Iq4Xs,
            QuantType::Iq1M,
            QuantType::Iq2S,
        ] {
            let stride = ty.weight_bytes(32, 256).expect("stride");
            let bytes = stride * 4;
            let buf_g = ctx.allocate(bytes).expect("gate buf");
            let buf_u = ctx.allocate(bytes).expect("up buf");
            fn mk(
                b: &DeviceBuffer,
                quant: QuantType,
                k: usize,
                rows: usize,
                experts: usize,
                stride_bytes: usize,
                len: usize,
            ) -> StagedProjection<'_> {
                StagedProjection {
                    quant,
                    k,
                    rows_per_expert: rows,
                    experts,
                    stride_bytes,
                    range: b.range(0, len).expect("range"),
                }
            }
            let g = mk(&buf_g, ty, 256, 32, 4, stride, bytes);
            let u = mk(&buf_u, ty, 256, 32, 4, stride, bytes);
            assert!(
                fused_swiglu_staged_match(g, u),
                "{ty:?} matching staged projections must satisfy fused SwiGLU match"
            );
            assert_eq!(
                fused_swiglu_serves_staged(g, u),
                crate::family::step::moe::fused_moe_swiglu_enabled(),
                "{ty:?} serves_staged must track fused_moe_swiglu_enabled()"
            );
            let bad_rows = mk(&buf_u, ty, 256, 64, 4, stride, bytes);
            assert!(!fused_swiglu_staged_match(g, bad_rows));
            let bad_k = mk(&buf_u, ty, 512, 32, 4, stride, bytes);
            assert!(!fused_swiglu_staged_match(g, bad_k));
            let other_q = if ty == QuantType::Q40 {
                QuantType::Q4K
            } else {
                QuantType::Q40
            };
            let bad_quant = mk(&buf_u, other_q, 256, 32, 4, stride, bytes);
            assert!(!fused_swiglu_staged_match(g, bad_quant));
            let bad_experts = mk(&buf_u, ty, 256, 32, 2, stride, bytes);
            assert!(!fused_swiglu_staged_match(g, bad_experts));
            let zero_experts = mk(&buf_g, ty, 256, 32, 0, stride, bytes);
            assert!(!fused_swiglu_staged_match(zero_experts, u));
            let bad_stride = mk(&buf_u, ty, 256, 32, 4, stride - 4, bytes);
            assert!(!fused_swiglu_staged_match(g, bad_stride));
            let bad_bytes = mk(&buf_u, ty, 256, 32, 4, stride, bytes - 4);
            assert!(!fused_swiglu_staged_match(g, bad_bytes));
        }
        crate::kernels::cuda::record_device_test_passed(
            "fused_swiglu_serves_staged_covers_window_and_inhouse_with_shape_guards",
        );
    }
}
