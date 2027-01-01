//! Shared physical compacted-expert store for CUDA routed-MoE models (`family::step`).
//!
//! Owns the per-layer routed expert stacks (`gate`, `up`, `down`) for any family using the shared
//! `family::step` trunk (Qwen3.6 in Slice 5b, Raon-1 in Slice 5c). With no evicted experts, every
//! layer stays in [`LayerResidency::Full`]. It then executes the exact same CUDA kernels as the
//! un-evicted resident step. This takes zero staging VRAM and zero host synchronization.
//!
//! Under KV/VRAM pressure, [`MoeEvictController`] plans a cost-bounded eviction.
//! [`CompactedExpertStore::apply_plan_with_protected`] then replaces the affected layers' full
//! stacks with smaller [`ExpertBank`] allocations, freeing real VRAM via `cuMemFree`. It serves
//! rare cold misses via two paths:
//! - **Captured single-token decode (`n == 1`)**: uses lock-free
//!   `tiered_classify_lru_to_mailbox` + `tiered_wait_add` backed by a lazily spawned
//!   [`LayerServer`] + [`CpuPool`] (`ExpertKernel::Q8g`). This preserves CUDA Graph replay with
//!   zero host sync on cache hits.
//! - **Prefill and batched window decode (`n >= 2` or non-graphed)**: uses reusable bounded
//!   [`ColdStageBank`]s (`<= staging_reserve_bytes`) to stage unique cold experts over pinned
//!   PCIe DMA. It runs the exact GPU `routed_gemm` / `matvec_expert` kernels (bit-exact with
//!   full resident execution). It also feeds real PCIe reload latency into the controller's
//!   EWMA calibrator.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::EngError;
use crate::expert_tier::cpu_pool::{CpuPool, ExpertKernel, MappedRegion};
use crate::expert_tier::locator::ExpertLocator;
use crate::expert_tier::server::{LayerServer, RequestPort, ServerRequest};
use crate::expert_tier::{
    BlockGranularity, InPlaceIdentityStep, LayerBlockTable, LayerOccupancySnapshot,
    LogicalBlockKind, RawStagePoolPlan, RouteCoalescer, StagePoolTelemetry,
    copy_coalesced_d2d_buffers, plan_coalesced_slot_copies, plan_in_place_identity_cycles,
    plan_in_place_tail_evacuation, raw_stage_pool_from_env,
};
use crate::family::expert_bank::HeterogeneousBankGeometry;
use crate::family::expert_bank::pinned_region::{PinnedHostExpertCache, pinned_host_cache_enabled};
use crate::family::mapped_file::MappedFile;
use crate::family::mem::HostFacts;
use crate::family::mem::moe_evict::{
    DemandFeasibilityContext, EvictPlan, LayerMigrationCandidate, LayerMigrationMode,
    MemoryPressureDemand, MigrationInfeasibility, MoeEvictConfig, MoeEvictController,
    MoeEvictPolicy, MoeEvictReport, PlanFeasibilityInput, PlanFeasibilityReport,
    PlanStagingGeometry, RebalanceContext, RebalancePlan, ReclaimDisposition,
    VmmInPlaceLayerGeometry, assess_migration_plan_feasibility, decide_layer_migration_mode,
    plan_and_assess_eviction_demand,
};
use crate::family::mem::moe_heat::{MoeHeatEpochTracker, MoeHeatGeometry};
use crate::family::mem::residency_transition::{ExpertGrowthLimit, WholeLayerPromotionOutcome};
use crate::family::mem::resource_cost::{
    OwnedTransferFlightGuard, SharedResourceCost, TransferChannel,
};
#[cfg(test)]
use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
use crate::family::mem::resource_ledger::{
    ExpertResidencyLedgerInput, ResourceCategory, ResourceLedger, ResourceLedgerVmmHooks,
    ResourceOwnerId, ResourceOwnerKind, VmmAdmission,
};
use crate::family::step::cassette::CassetteEntry;
use crate::family::step::ffn;
use crate::family::step::moe::{
    self, CombineDims, ExpertInput, ExpertResidency, ExpertStep, MoeDispatchQuery, Names,
    RoutingSpread, Scratch, cuda_stack_profile, grouped_policy, product_q8_bytes, run_router_cuda,
    run_shared_cuda, run_stacks_cuda, run_stacks_cuda_observed, run_stacks_down_cuda_with_decision,
    run_stacks_down_cuda_with_decision_out_slots,
};
use crate::family::step::moe_heat_gpu::StepMoeHeat;
use crate::family::step::recipe::{Forward, Layer};
use crate::family::step::rows::{Cuda as CudaDev, Device, Out, Rows, StepIo, q8};
use crate::kernels::cuda::prefill::gemm_q::{GemmQIds, GemmQIdsOut, GemmQIdsShape, HostIds};
use crate::kernels::cuda::prefill::grouped::{Q8Cursor, RoutedQuant, RoutedX, routed_gemm};
use crate::kernels::cuda::prefill::swiglu_rows::{SwigluRowsCall, SwigluRowsShape};
use crate::kernels::cuda::resident::tiered_classify::{
    BASE_PICKS, CTRL_BYTES, ClassifyCall, ClassifyShape, LOG_BYTES_PER_PICK, MAX_TOP_K,
    REQUEST_BYTES,
};
use crate::kernels::cuda::resident::tiered_wait_add::WaitAddCall;
use crate::kernels::cuda::{
    BufferBacking, CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream,
    DeviceVmmBuffer, ExpertBank, ExpertBankGeometry, Mailbox, MailboxPort, NativeWeight, PinnedBuf,
    PinnedUploader, QuantTensor, TimingEvent,
};
use crate::kernels::expert_cpu::{ExpertActivation, ExpertShape};
use crate::kernels::expert_cpu_q8k::DotBackend;
use crate::kernels::vmm_core::{VmmBackingLease, VmmChunkState, VmmSwitchConfig};
use crate::weights::{ExpertTensorNames, GgufType, GgufWeights};

#[path = "virtual_expert_pool.rs"]
mod virtual_expert_pool;
pub(crate) use virtual_expert_pool::CompactedStoreOptions;
use virtual_expert_pool::{
    RawStagePool, StageBackend, fused_swiglu_serves_staged, matvec_staged, matvec_staged_routed,
    matvec_staged_swiglu_routed, routed_gemm_staged,
};

/// Opt-in switch for GPU bank-hit scatter and early batch-0 H2D overlap.
pub(crate) const ENV_COMPACTED_OVERLAP: &str = "FIFI_STEP_COMPACTED_OVERLAP";

type CassetteOverrideKey = (usize, usize, usize);
pub(super) type CassetteOverrideMap = BTreeMap<CassetteOverrideKey, Vec<u8>>;

fn overlay_expert_slice(
    overrides: &CassetteOverrideMap,
    routed_idx: usize,
    which: usize,
    expert: u16,
    dst: &mut [u8],
) {
    if overrides.is_empty() {
        return;
    }
    if let Some(patch) = overrides.get(&(routed_idx, which, usize::from(expert))) {
        let len = dst.len().min(patch.len());
        dst[..len].copy_from_slice(&patch[..len]);
    }
}

fn overlay_stack_range(
    overrides: &CassetteOverrideMap,
    routed_idx: usize,
    which: usize,
    slice_bytes: usize,
    offset: u64,
    out: &mut [u8],
) {
    if overrides.is_empty() || out.is_empty() || slice_bytes == 0 {
        return;
    }
    let slice_u64 = slice_bytes as u64;
    let Some(end) = offset.checked_add(out.len() as u64) else {
        return;
    };
    let first_exp = (offset / slice_u64) as usize;
    let last_exp = ((end - 1) / slice_u64) as usize;
    for (&(_, _, exp), patch) in
        overrides.range((routed_idx, which, first_exp)..=(routed_idx, which, last_exp))
    {
        let exp_start = (exp as u64).saturating_mul(slice_u64);
        let exp_end = exp_start.saturating_add(patch.len() as u64);
        let ov_start = offset.max(exp_start);
        let ov_end = end.min(exp_end);
        if ov_start < ov_end {
            let dst_off = (ov_start - offset) as usize;
            let src_off = (ov_start - exp_start) as usize;
            let len = (ov_end - ov_start) as usize;
            out[dst_off..dst_off + len].copy_from_slice(&patch[src_off..src_off + len]);
        }
    }
}

fn bank_stack_buffer(bank: &ExpertBank, which: usize) -> Result<&DeviceBuffer, EngError> {
    match which {
        0 => Ok(bank.gate().buffer()),
        1 => Ok(bank.up().buffer()),
        2 => Ok(bank.down().buffer()),
        _ => Err(EngError::BadRequest(format!(
            "expert_store: invalid stack index {which}"
        ))),
    }
}

/// Resolves whether [`ENV_COMPACTED_OVERLAP`] is enabled (defaults to `false` for unset
/// or invalid values).
pub(crate) fn compacted_overlap_enabled() -> bool {
    let raw = std::env::var_os(ENV_COMPACTED_OVERLAP);
    crate::env_switch::eval_scoped_switch(ENV_COMPACTED_OVERLAP, raw.as_deref(), false)
}

/// Maximum slots in a single reusable cold staging bank.
const MAX_COLD_STAGE_SLOTS: usize = 32;
/// Pinned ring depth for cold-staging and restore H2D DMA (8 slots hide multi-batch staging stalls).
const RING_DEPTH: usize = 8;
/// Experts packed per pinned ring DMA transfer for PCIe throughput.
const RING_BATCH: usize = 4;
/// Mailbox server CPU pool timeout per cold decode miss.
pub(crate) const MAILBOX_POOL_TIMEOUT: Duration = Duration::from_secs(10);
/// Device `tiered_wait_add` poll timeout (must exceed [`MAILBOX_POOL_TIMEOUT`]).
pub(crate) const MAILBOX_WAIT_TIMEOUT_NS: u64 = 15_000_000_000;
/// Pinned bytes reserved for coalesced `finish_decode_after_sync` D2H readback:
/// `ctrl[2..4]` (16 B at offset `0`) + `word` (4 B at offset `16`), padded to 8-byte alignment.
pub(crate) const MAILBOX_STATUS_PINNED_BYTES: usize = 24;

/// Summary of one physical migration applied by [`CompactedExpertStore::apply_plan_with_protected`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AppliedMigration {
    pub(crate) layers_changed: usize,
    pub(crate) evicted_delta: usize,
    pub(crate) restored_delta: usize,
    pub(crate) net_reclaimed_before: u64,
    pub(crate) net_reclaimed_after: u64,
    pub(crate) unlocked_cells_before: usize,
    pub(crate) unlocked_cells_after: usize,
}

/// Point-in-time telemetry snapshot of elastic stock-driver CUDA VMM expert backing inside
/// [`CompactedExpertStore`] (`Group C C4`).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExpertVmmTelemetry {
    pub(crate) vmm_backed: bool,
    pub(crate) vmm_backed_layers: usize,
    pub(crate) granule_bytes: u64,
    pub(crate) reserved_va_bytes: u64,
    pub(crate) mapped_physical_bytes: u64,
    pub(crate) occupied_logical_bytes: u64,
    pub(crate) stranded_granule_bytes: u64,
    pub(crate) quarantined_bytes: u64,
    pub(crate) in_place_compacts: u64,
    pub(crate) in_place_restores: u64,
    pub(crate) physical_bytes_reclaimed: u64,
    pub(crate) physical_bytes_remapped: u64,
    pub(crate) peak_temporary_vram_bytes: u64,
    pub(crate) va_bases_stable_preserved: u64,
}

/// Bridges [`MailboxPort`] to [`LayerServer`]'s [`RequestPort`].
pub(crate) struct MailboxAdapter(pub(crate) MailboxPort);

impl RequestPort for MailboxAdapter {
    fn hidden(&self) -> usize {
        self.0.hidden()
    }

    fn poll(&self, after: u64) -> Option<ServerRequest> {
        use crate::expert_tier::server::MAX_PICKS;
        const _: () =
            assert!(MAX_PICKS == crate::kernels::cuda::resident::tiered_classify::MAX_TOP_K);
        let req = self.0.poll(after)?;
        let ids = std::array::from_fn(|i| {
            if i < BASE_PICKS {
                req.ids[i]
            } else {
                req.tail_ids[i - BASE_PICKS]
            }
        });
        let weights = std::array::from_fn(|i| {
            if i < BASE_PICKS {
                req.weights[i]
            } else {
                req.tail_weights[i - BASE_PICKS]
            }
        });
        Some(ServerRequest {
            seq: req.seq,
            layer: req.layer,
            count: req.count,
            ids,
            weights,
        })
    }

    fn read_row(&self, out: &mut [f32]) -> bool {
        self.0.read_row(out)
    }

    fn answer(&self, seq: u64, result: Result<&[f32], u32>) -> bool {
        self.0.answer(seq, result)
    }
}

struct RingSlot {
    buf: PinnedBuf,
    event: DeviceEvent,
    pending: bool,
    pcie_flight: Option<OwnedTransferFlightGuard>,
}

impl RingSlot {
    fn wait_and_retire(&mut self) -> Result<(), EngError> {
        if self.pending {
            self.buf.wait(&self.event)?;
            self.pending = false;
        }
        self.pcie_flight = None;
        Ok(())
    }

    fn retire_if_complete(&mut self) -> Result<bool, EngError> {
        if self.pending && self.event.query()? {
            self.buf.wait(&self.event)?;
            self.pending = false;
            self.pcie_flight = None;
            return Ok(true);
        }
        if !self.pending && self.pcie_flight.is_some() {
            self.pcie_flight = None;
        }
        Ok(false)
    }

    fn drain_complete(&mut self, copy_stream: &DeviceStream) {
        if self.pending && self.buf.complete(copy_stream).is_ok() {
            self.pending = false;
        }
        self.pcie_flight = None;
    }

    fn arm_pcie_flight(&mut self, shared_cost: Option<&Arc<SharedResourceCost>>) {
        self.pcie_flight =
            shared_cost.map(|s| s.begin_transfer_owned(TransferChannel::HostToDevicePcie));
    }
}

/// Deferred GPU-timed H2D sample polled non-blockingly via `done.query()` so `elapsed_ms_since` is
/// never invoked on an incomplete [`TimingEvent`]. Reusing a bank before its prior sample completes
/// skips calibration for that transfer. Thus `physical_reload_us_total` accumulates sampled
/// transfers only, keeping `observed_pcie_gb_s` unbiased.
struct CalibTiming {
    t_start: TimingEvent,
    t_end: TimingEvent,
    done: DeviceEvent,
    bytes: u64,
    active: bool,
}

impl CalibTiming {
    fn new(ctx: &CudaContext) -> Result<Self, EngError> {
        Ok(Self {
            t_start: ctx.event_timing()?,
            t_end: ctx.event_timing()?,
            done: ctx.event()?,
            bytes: 0,
            active: false,
        })
    }

    fn try_harvest(&mut self) -> Result<Option<(u64, u64)>, EngError> {
        if !self.active || !self.done.query()? {
            return Ok(None);
        }
        self.active = false;
        let ms = self.t_start.elapsed_ms_since(&self.t_end)?;
        let elapsed_us = ((f64::from(ms.max(0.0)) * 1000.0).round() as u64).max(1);
        Ok(Some((self.bytes, elapsed_us)))
    }
}

struct StagedBatch {
    bytes: u64,
    host_read_us: u64,
    harvested: Vec<(u64, u64)>,
}

/// Reuses a pinned DMA `ring` to enqueue an asynchronous H2D copy of `src_bytes` into `dst` on
/// `copy_stream`. It allocates no new VRAM or pinned buffer and does not synchronize the
/// compute stream.
fn ring_enqueue_from_host_slice(
    ring: &mut [RingSlot],
    ring_cursor: &mut usize,
    ctx: &CudaContext,
    copy_stream: &DeviceStream,
    dst: DeviceRange<'_>,
    src_bytes: &[u8],
    shared_cost: Option<&Arc<SharedResourceCost>>,
) -> Result<(), (bool, EngError)> {
    let slot_idx = *ring_cursor % ring.len();
    *ring_cursor = ring_cursor.wrapping_add(1);
    let slot = &mut ring[slot_idx];
    slot.wait_and_retire().map_err(|e| (false, e))?;
    slot.buf.write(0, src_bytes).map_err(|e| (false, e))?;
    slot.arm_pcie_flight(shared_cost);
    if let Err(err) = ctx.copy_from_pinned(copy_stream, &mut slot.buf, 0, dst) {
        slot.pcie_flight = None;
        return Err((false, err));
    }
    slot.pending = true;
    copy_stream.record(&slot.event).map_err(|e| (true, e))?;
    Ok(())
}

#[cfg(test)]
thread_local! {
    // (packed experts to skip, slices to enqueue before refusing; 3 = queued row).
    static PACKED_SWAP_FAULT: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static FAIL_SWAP_VICTIM_READ: Cell<bool> = const { Cell::new(false) };
}

/// Packs all 3 slices `[gate, up, down]` of one expert at disjoint offsets into ONE `RingSlot`.
/// It also appends optional trailing `slot_row_dev` bytes that fit whole inside the
/// `RING_BATCH * max_slice` pinned slot. It then issues the async H2D copies on `copy_stream`
/// and records a single completion event. Returns `Ok(slot_row_included)` on success,
/// or `Err((slices_started, err))` on failure.
#[allow(clippy::too_many_arguments)]
fn ring_enqueue_packed_expert(
    ring: &mut [RingSlot],
    ring_cursor: &mut usize,
    ctx: &CudaContext,
    copy_stream: &DeviceStream,
    dsts: [DeviceRange<'_>; 3],
    slices: [&[u8]; 3],
    trailing_slot_row: Option<(DeviceRange<'_>, &[u8])>,
    shared_cost: Option<&Arc<SharedResourceCost>>,
) -> Result<bool, (usize, EngError)> {
    let expert_total = slices[0].len() + slices[1].len() + slices[2].len();
    let slot_cap = ring.first().map_or(0, |s| s.buf.len());
    if expert_total <= slot_cap {
        let slot_idx = *ring_cursor % ring.len();
        *ring_cursor = ring_cursor.wrapping_add(1);
        let slot = &mut ring[slot_idx];
        if let Err(err) = slot.wait_and_retire() {
            return Err((0, err));
        }
        let off0 = 0usize;
        let off1 = slices[0].len();
        let off2 = off1 + slices[1].len();
        let offs = [off0, off1, off2];
        for (&off, &bytes) in offs.iter().zip(slices.iter()) {
            if let Err(err) = slot.buf.write(off, bytes) {
                return Err((0, err));
            }
        }
        let pack_row = trailing_slot_row
            .as_ref()
            .is_some_and(|(_, rb)| expert_total.saturating_add(rb.len()) <= slot_cap);
        if pack_row
            && let Some((_, rb)) = trailing_slot_row.as_ref()
            && let Err(err) = slot.buf.write(expert_total, rb)
        {
            return Err((0, err));
        }
        #[cfg(test)]
        let fail_after = PACKED_SWAP_FAULT.with(|v| match v.get() {
            Some((0, point)) => {
                v.set(None);
                Some(point)
            }
            Some((skip, point)) => {
                v.set(Some((skip - 1, point)));
                None
            }
            None => None,
        });
        let [d0, d1, d2] = dsts;
        let mut started = 0usize;
        slot.arm_pcie_flight(shared_cost);
        for (dst, off) in [(d0, off0), (d1, off1), (d2, off2)] {
            #[cfg(test)]
            if fail_after == Some(started) {
                if started != 0 {
                    slot.pending = true;
                    copy_stream
                        .record(&slot.event)
                        .map_err(|err| (started, err))?;
                } else {
                    slot.pcie_flight = None;
                }
                return Err((
                    started,
                    EngError::BadRequest(format!("injected packed swap before slice {started}")),
                ));
            }
            if let Err(err) = ctx.copy_from_pinned(copy_stream, &mut slot.buf, off, dst) {
                if started > 0 {
                    slot.pending = true;
                    let _ = copy_stream.record(&slot.event);
                } else {
                    slot.pcie_flight = None;
                }
                return Err((started, err));
            }
            started += 1;
        }
        if pack_row
            && let Some((row_dst, _)) = trailing_slot_row
            && let Err(err) =
                ctx.copy_from_pinned(copy_stream, &mut slot.buf, expert_total, row_dst)
        {
            slot.pending = true;
            let _ = copy_stream.record(&slot.event);
            return Err((started, err));
        }
        slot.pending = true;
        #[cfg(test)]
        if fail_after == Some(3) {
            assert!(pack_row, "publication fault requires a queued trailing row");
            // Leave the old event marker in place, as if event recording had failed.
            return Err((
                started,
                EngError::BadRequest("injected packed swap publication fence".into()),
            ));
        }
        if let Err(err) = copy_stream.record(&slot.event) {
            return Err((started, err));
        }
        return Ok(pack_row);
    }
    let [d0, d1, d2] = dsts;
    for (started, (dst, bytes)) in [(d0, slices[0]), (d1, slices[1]), (d2, slices[2])]
        .into_iter()
        .enumerate()
    {
        if let Err((enqueued, err)) = ring_enqueue_from_host_slice(
            ring,
            ring_cursor,
            ctx,
            copy_stream,
            dst,
            bytes,
            shared_cost,
        ) {
            return Err((started + usize::from(enqueued), err));
        }
    }
    Ok(false)
}

/// Double-buffered cold-staging [`ExpertBank`] pair plus pinned DMA ring for a distinct
/// `[GgufType; 3]` layer quant triple. Lazily allocated only while at least one layer is compacted.
///
/// Transfers run asynchronously on `CompactedExpertStore::copy_stream` and synchronize with
/// `io.stream` exclusively via GPU-side [`DeviceEvent`] fences (`ready` RAW, `consumed` WAR).
struct ColdStageBank {
    quant: [GgufType; 3],
    banks: [ExpertBank; 2],
    /// Recorded on `copy_stream` after staging into `banks[i]`. Awaited by `io.stream` (RAW).
    ready: [DeviceEvent; 2],
    /// Recorded on `io.stream` after compute finishes reading `banks[i]`. Awaited by
    /// `copy_stream` (WAR).
    consumed: [DeviceEvent; 2],
    /// True after `consumed[i]` is recorded (prevents waiting on an unrecorded event).
    bank_live: [bool; 2],
    cap: usize,
    ring: Vec<RingSlot>,
    ring_cursor: usize,
    calib: [CalibTiming; 2],
    bank_flights: [Option<OwnedTransferFlightGuard>; 2],
}

impl ColdStageBank {
    /// Single authoritative byte-sizing helper for one double-buffered `ColdStageBank`
    /// (`(device_vram_bytes, pinned_ring_slot_bytes, pinned_ring_total_bytes)`).
    fn planned_bytes(
        geometry: ExpertBankGeometry,
        cap: usize,
    ) -> Result<(u64, usize, u64), EngError> {
        let [s0, s1, s2] = geometry.slice_bytes()?;
        let expert_bytes = (s0 as u64)
            .checked_add(s1 as u64)
            .and_then(|v| v.checked_add(s2 as u64))
            .ok_or_else(|| EngError::BadRequest("cold stage expert byte size overflows".into()))?;
        let vram_bytes = expert_bytes
            .checked_mul(cap as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| EngError::BadRequest("cold stage VRAM byte size overflows".into()))?;
        let max_slice = s0.max(s1).max(s2);
        let slot_bytes = max_slice
            .checked_mul(RING_BATCH)
            .ok_or_else(|| EngError::BadRequest("cold stage pinned ring size overflows".into()))?;
        let ring_total = (slot_bytes as u64)
            .checked_mul(RING_DEPTH as u64)
            .ok_or_else(|| EngError::BadRequest("cold stage pinned ring total overflows".into()))?;
        Ok((vram_bytes, slot_bytes, ring_total))
    }

    fn new(ctx: &CudaContext, geometry: ExpertBankGeometry, cap: usize) -> Result<Self, EngError> {
        let (_, slot_bytes, ring_total) = Self::planned_bytes(geometry, cap)?;
        if let Ok(facts) = HostFacts::read("cold stage bank", "ColdStageBank") {
            facts.admit_payload(ring_total, "cold stage pinned ring")?;
        }
        let bank0 = ExpertBank::new(ctx, geometry, cap)?;
        let bank1 = ExpertBank::new(ctx, geometry, cap)?;
        let mut ring = Vec::with_capacity(RING_DEPTH);
        for _ in 0..RING_DEPTH {
            ring.push(RingSlot {
                buf: ctx.pinned_buf(slot_bytes)?,
                event: ctx.host_sync_event()?,
                pending: false,
                pcie_flight: None,
            });
        }
        Ok(Self {
            quant: geometry.quant,
            banks: [bank0, bank1],
            ready: [ctx.event()?, ctx.event()?],
            consumed: [ctx.event()?, ctx.event()?],
            bank_live: [false, false],
            cap,
            ring,
            ring_cursor: 0,
            calib: [CalibTiming::new(ctx)?, CalibTiming::new(ctx)?],
            bank_flights: [None, None],
        })
    }

    fn vram_bytes(&self) -> u64 {
        self.banks
            .iter()
            .map(|b| (b.gate().bytes() + b.up().bytes() + b.down().bytes()) as u64)
            .sum()
    }

    /// Non-blockingly harvests any completed deferred PCIe timing samples on both banks and
    /// retires completed DMA ring-slot flight guards.
    fn harvest_completed_timings(&mut self) -> Result<Vec<(u64, u64)>, EngError> {
        for slot in &mut self.ring {
            let _ = slot.retire_if_complete()?;
        }
        for i in 0..2 {
            if self.bank_flights[i].is_some() && self.ready[i].query()? {
                self.bank_flights[i] = None;
            }
        }
        let mut out = Vec::new();
        for c in &mut self.calib {
            if let Some(sample) = c.try_harvest()? {
                out.push(sample);
            }
        }
        Ok(out)
    }

    /// Synchronizes `copy_stream`, clears all in-flight [`PinnedBuf`] ring slots, and harvests
    /// any completed timing samples. Safe to call on error paths, teardown, and `Drop`.
    fn drain(&mut self, copy_stream: &DeviceStream) -> Vec<(u64, u64)> {
        let sync_ok = copy_stream.synchronize().is_ok();
        for slot in &mut self.ring {
            slot.drain_complete(copy_stream);
        }
        self.bank_flights = [None, None];
        let mut harvested = Vec::new();
        for c in &mut self.calib {
            if sync_ok && let Ok(Some(sample)) = c.try_harvest() {
                harvested.push(sample);
            }
            c.active = false;
        }
        harvested
    }

    fn ring_slot_bytes(&self) -> usize {
        self.ring.first().map_or(0, |s| s.buf.len())
    }

    fn enqueue_from_host_slice(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        dst: DeviceRange<'_>,
        src_bytes: &[u8],
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> Result<(), EngError> {
        ring_enqueue_from_host_slice(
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

    fn enqueue_packed_expert(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        dsts: [DeviceRange<'_>; 3],
        slices: [&[u8]; 3],
        trailing_slot_row: Option<(DeviceRange<'_>, &[u8])>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> Result<bool, (usize, EngError)> {
        ring_enqueue_packed_expert(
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

    /// Asynchronously stages `experts` (at most `self.cap`) into `self.banks[bank_idx]`.
    /// Consults optional shared [`PinnedHostExpertCache`] slabs before ring streaming.
    #[allow(clippy::too_many_arguments)]
    fn stage_into(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        bank_idx: usize,
        routed_idx: usize,
        layer: &LayerEntry,
        experts: &[u16],
        stacks: &[usize],
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
        host_cache: Option<&mut PinnedHostExpertCache>,
        overrides: &CassetteOverrideMap,
        sync_drain: bool,
    ) -> Result<StagedBatch, EngError> {
        if experts.is_empty() || stacks.is_empty() {
            return Err(EngError::BadRequest(
                "expert_store: stage_into requires non-empty experts and stacks".into(),
            ));
        }
        if bank_idx >= self.banks.len() {
            return Err(EngError::BadRequest(format!(
                "expert_store: invalid cold stage bank index {bank_idx}"
            )));
        }
        if experts.len() > self.cap {
            return Err(EngError::BadRequest(format!(
                "expert_store: staging {} cold experts exceeds bank cap {}",
                experts.len(),
                self.cap
            )));
        }
        let harvested = self.harvest_completed_timings()?;
        let dsts = [
            (self.banks[bank_idx].gate().buffer(), 0usize),
            (self.banks[bank_idx].up().buffer(), 0usize),
            (self.banks[bank_idx].down().buffer(), 0usize),
        ];
        match stage_stacks_common(
            ctx,
            copy_stream,
            &self.ready[bank_idx],
            &self.consumed[bank_idx],
            self.bank_live[bank_idx],
            &mut self.calib[bank_idx],
            &mut self.bank_flights[bank_idx],
            &mut self.ring,
            &mut self.ring_cursor,
            dsts,
            routed_idx,
            layer,
            experts,
            stacks,
            gguf,
            region,
            shared_cost,
            host_cache,
            overrides,
            sync_drain,
        ) {
            Ok((total_bytes, host_read_us)) => {
                let mut harvested = harvested;
                if sync_drain {
                    harvested.extend(self.harvest_completed_timings()?);
                }
                Ok(StagedBatch {
                    bytes: total_bytes,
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

struct StageTimingState<'a> {
    calib: &'a mut CalibTiming,
    bank_flight: &'a mut Option<OwnedTransferFlightGuard>,
    record_calib: bool,
    started_timing: bool,
    used_host_cache_dma: bool,
    total_bytes: u64,
    host_read_dur: Duration,
}

#[allow(clippy::too_many_arguments)]
fn stage_from_host_cache(
    ctx: &CudaContext,
    copy_stream: &DeviceStream,
    cache: &mut PinnedHostExpertCache,
    dsts: [(&DeviceBuffer, usize); 3],
    routed_idx: usize,
    layer: &LayerEntry,
    experts: &[u16],
    stacks: &[usize],
    gguf: &GgufWeights,
    region: Option<&Arc<dyn MappedRegion>>,
    shared_cost: Option<&Arc<SharedResourceCost>>,
    overrides: &CassetteOverrideMap,
    st: &mut StageTimingState<'_>,
    fallback: &mut Vec<(usize, u16)>,
) -> Result<(), EngError> {
    let part_offs = [
        0usize,
        layer.slice_bytes[0],
        layer.slice_bytes[0] + layer.slice_bytes[1],
    ];
    for (chan, &expert) in experts.iter().enumerate() {
        let served = cache.fetch_or_load(
            ctx,
            copy_stream,
            routed_idx,
            u32::from(expert),
            |buf| {
                let _nvme_guard = shared_cost.map(|s| s.begin_transfer(TransferChannel::NvmeRead));
                let read_started = Instant::now();
                let res = layer.read_full_record_into(expert, gguf, region, buf);
                if res.is_ok() && !overrides.is_empty() {
                    let [s0, s1, s2] = layer.slice_bytes;
                    overlay_expert_slice(overrides, routed_idx, 0, expert, &mut buf[..s0]);
                    overlay_expert_slice(overrides, routed_idx, 1, expert, &mut buf[s0..s0 + s1]);
                    overlay_expert_slice(
                        overrides,
                        routed_idx,
                        2,
                        expert,
                        &mut buf[s0 + s1..s0 + s1 + s2],
                    );
                }
                st.host_read_dur = st.host_read_dur.saturating_add(read_started.elapsed());
                res
            },
            |slab, rec_off| {
                if st.record_calib && !st.started_timing {
                    copy_stream.record_timing(&st.calib.t_start)?;
                    st.started_timing = true;
                }
                if st.bank_flight.is_none() {
                    *st.bank_flight = shared_cost
                        .map(|s| s.begin_transfer_owned(TransferChannel::HostToDevicePcie));
                }
                for &which in stacks {
                    let slice_bytes = layer.slice_bytes[which];
                    let (dst_buf, dst_base) = dsts[which];
                    let dst = dst_buf.range(dst_base + chan * slice_bytes, slice_bytes)?;
                    ctx.copy_from_pinned(copy_stream, slab, rec_off + part_offs[which], dst)?;
                    st.total_bytes = st.total_bytes.saturating_add(slice_bytes as u64);
                }
                st.used_host_cache_dma = true;
                Ok(())
            },
        )?;
        if !served {
            fallback.push((chan, expert));
        }
    }
    Ok(())
}

fn fill_mapped_runs(
    slot: &mut RingSlot,
    layer: &LayerEntry,
    which: usize,
    slice_bytes: usize,
    ids: &[u16],
    gguf: &GgufWeights,
    region: Option<&Arc<dyn MappedRegion>>,
) -> Result<(), EngError> {
    let mut step = 0usize;
    while step < ids.len() {
        let start_id = usize::from(ids[step]);
        let mut run = 1usize;
        while step + run < ids.len() && usize::from(ids[step + run]) == start_id + run {
            run += 1;
        }
        let offset = (start_id as u64)
            .checked_mul(slice_bytes as u64)
            .ok_or_else(|| EngError::BadRequest("expert_store: slice offset overflows".into()))?;
        let run_bytes = run
            .checked_mul(slice_bytes)
            .ok_or_else(|| EngError::BadRequest("expert_store: run bytes overflow".into()))?;
        let slice = layer
            .mapped_slice(gguf, region, which, offset, run_bytes)?
            .ok_or_else(|| {
                EngError::Checkpoint("expert_store: mapped region vanished mid-batch".into())
            })?;
        slot.buf.write(step * slice_bytes, slice)?;
        step += run;
    }
    Ok(())
}

fn overlay_ring_batch(
    slot: &mut RingSlot,
    overrides: &CassetteOverrideMap,
    routed_idx: usize,
    which: usize,
    slice_bytes: usize,
    batch_ids: &[u16],
) -> Result<(), EngError> {
    if overrides.is_empty() {
        return Ok(());
    }
    for (i, &expert) in batch_ids.iter().enumerate() {
        if let Some(patch) = overrides.get(&(routed_idx, which, usize::from(expert))) {
            slot.buf.write(i * slice_bytes, patch)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stage_fallback_runs(
    ctx: &CudaContext,
    copy_stream: &DeviceStream,
    ring: &mut [RingSlot],
    ring_cursor: &mut usize,
    dsts: [(&DeviceBuffer, usize); 3],
    routed_idx: usize,
    layer: &LayerEntry,
    fallback: &[(usize, u16)],
    stacks: &[usize],
    gguf: &GgufWeights,
    region: Option<&Arc<dyn MappedRegion>>,
    shared_cost: Option<&Arc<SharedResourceCost>>,
    overrides: &CassetteOverrideMap,
    st: &mut StageTimingState<'_>,
) -> Result<(), EngError> {
    let mut run_start = 0usize;
    while run_start < fallback.len() {
        let mut run_end = run_start + 1;
        while run_end < fallback.len() && fallback[run_end].0 == fallback[run_end - 1].0 + 1 {
            run_end += 1;
        }
        let base_chan = fallback[run_start].0;
        for &which in stacks {
            let slice_bytes = layer.slice_bytes[which];
            let (dst_buf, dst_base) = dsts[which];
            let use_mapped = !gguf.has_host_backing()
                && region.is_some()
                && layer.file_abs_offsets[which].is_some();
            for (b_idx, chunk) in fallback[run_start..run_end].chunks(RING_BATCH).enumerate() {
                let first_chan = base_chan + b_idx * RING_BATCH;
                let slot_idx = *ring_cursor % ring.len();
                *ring_cursor = ring_cursor.wrapping_add(1);
                let slot = &mut ring[slot_idx];
                slot.wait_and_retire()?;
                let mut ids_stack = [0u16; RING_BATCH];
                for (i, &(_, expert)) in chunk.iter().enumerate() {
                    ids_stack[i] = expert;
                }
                let batch_ids = &ids_stack[..chunk.len()];
                let batch_bytes = chunk.len() * slice_bytes;
                let host_read_started = Instant::now();
                {
                    let _nvme_guard =
                        shared_cost.map(|s| s.begin_transfer(TransferChannel::NvmeRead));
                    if use_mapped {
                        fill_mapped_runs(slot, layer, which, slice_bytes, batch_ids, gguf, region)?;
                    } else {
                        slot.buf.fill_range(0, batch_bytes, |dst| {
                            gguf.read_tensor_runs(&layer.names[which], slice_bytes, batch_ids, dst)
                        })?;
                    }
                    overlay_ring_batch(slot, overrides, routed_idx, which, slice_bytes, batch_ids)?;
                }
                st.host_read_dur = st.host_read_dur.saturating_add(host_read_started.elapsed());
                let dst = dst_buf.range(dst_base + first_chan * slice_bytes, batch_bytes)?;
                if st.record_calib && !st.started_timing {
                    copy_stream.record_timing(&st.calib.t_start)?;
                    st.started_timing = true;
                }
                // Keep the H2D flight guard owned inside the ring slot until hardware DMA completion.
                slot.arm_pcie_flight(shared_cost);
                if let Err(err) = ctx.copy_from_pinned(copy_stream, &mut slot.buf, 0, dst) {
                    slot.pcie_flight = None;
                    return Err(err);
                }
                slot.pending = true;
                copy_stream.record(&slot.event)?;
                st.total_bytes = st.total_bytes.saturating_add(batch_bytes as u64);
            }
        }
        run_start = run_end;
    }
    Ok(())
}

/// Shared staging pipeline for [`ColdStageBank`] and [`RawStagePool`]. Uses admitted
/// [`PinnedHostExpertCache`] slabs and falls back to [`RingSlot`] streaming.
#[allow(clippy::too_many_arguments)]
fn stage_stacks_common(
    ctx: &CudaContext,
    copy_stream: &DeviceStream,
    ready: &DeviceEvent,
    consumed: &DeviceEvent,
    bank_live: bool,
    calib: &mut CalibTiming,
    bank_flight: &mut Option<OwnedTransferFlightGuard>,
    ring: &mut [RingSlot],
    ring_cursor: &mut usize,
    dsts: [(&DeviceBuffer, usize); 3],
    routed_idx: usize,
    layer: &LayerEntry,
    experts: &[u16],
    stacks: &[usize],
    gguf: &GgufWeights,
    region: Option<&Arc<dyn MappedRegion>>,
    shared_cost: Option<&Arc<SharedResourceCost>>,
    mut host_cache: Option<&mut PinnedHostExpertCache>,
    overrides: &CassetteOverrideMap,
    sync_drain: bool,
) -> Result<(u64, u64), EngError> {
    for &which in stacks {
        if which >= 3 {
            return Err(EngError::BadRequest(format!(
                "expert_store: invalid stack index {which}"
            )));
        }
    }
    // GPU-only WAR fence: ensure compute stream finished reading `banks[bank_idx]`.
    if bank_live {
        copy_stream.wait(consumed)?;
    }
    let record_calib = !calib.active;
    let mut st = StageTimingState {
        calib,
        bank_flight,
        record_calib,
        started_timing: false,
        used_host_cache_dma: false,
        total_bytes: 0,
        host_read_dur: Duration::ZERO,
    };
    let mut fallback: Vec<(usize, u16)> = Vec::new();
    if let Some(cache) = host_cache.as_deref_mut() {
        stage_from_host_cache(
            ctx,
            copy_stream,
            cache,
            dsts,
            routed_idx,
            layer,
            experts,
            stacks,
            gguf,
            region,
            shared_cost,
            overrides,
            &mut st,
            &mut fallback,
        )?;
    } else {
        fallback.extend(experts.iter().copied().enumerate());
    }
    if !fallback.is_empty() {
        stage_fallback_runs(
            ctx,
            copy_stream,
            ring,
            ring_cursor,
            dsts,
            routed_idx,
            layer,
            &fallback,
            stacks,
            gguf,
            region,
            shared_cost,
            overrides,
            &mut st,
        )?;
    }
    if st.started_timing {
        copy_stream.record_timing(&st.calib.t_end)?;
        copy_stream.record(&st.calib.done)?;
        st.calib.bytes = st.total_bytes;
        st.calib.active = true;
    }
    if sync_drain {
        for slot in ring.iter_mut() {
            slot.wait_and_retire()?;
        }
        if st.started_timing {
            st.calib.done.synchronize()?;
        } else if st.used_host_cache_dma {
            copy_stream.synchronize()?;
        }
        if let Some(cache) = host_cache {
            cache.complete_all(copy_stream)?;
        }
        *st.bank_flight = None;
    } else {
        copy_stream.record(ready)?;
    }
    let host_read_us = st.host_read_dur.as_micros().min(u128::from(u64::MAX)) as u64;
    Ok((st.total_bytes, host_read_us))
}

/// Maximum coalesced D2D/H2D transfer chunk size for migrating compacted expert banks.
const COALESCED_TRANSFER_CHUNK_BYTES: u64 = 16 << 20;
/// Re-seed `last_seen_dev` and `ctrl[3]` before `(visit_seq << 4) | pick` approaches `u64::MAX`.
pub(crate) const LRU_VISIT_WRAP_THRESHOLD: u64 = 1u64 << 59;

pub(crate) fn seed_last_seen_bytes(slots: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(slots * size_of::<u64>());
    for slot in 0..slots {
        bytes.extend_from_slice(&(slot as u64).to_le_bytes());
    }
    bytes
}

pub(crate) fn seed_last_seen(ctx: &CudaContext, slots: usize) -> Result<DeviceBuffer, EngError> {
    ctx.upload(&seed_last_seen_bytes(slots))
}

enum LayerResidency {
    /// All `n_experts` resident in original contiguous stacks (zero eviction overhead).
    Full([NativeWeight; 3]),
    /// Physically compacted [`ExpertBank`] holding `bank.slots_of() < n_experts` hot experts.
    Compacted {
        bank: ExpertBank,
        /// Device `i32[n_experts]`: bank slot index for resident experts, `-1` for evicted.
        slot_row_dev: DeviceBuffer,
        /// Device `u64[bank.slots_of()]`: in-VRAM `(visit_seq << 4) | pick` hit stamps.
        last_seen_dev: DeviceBuffer,
        /// Shared per-layer block residency table (boxed so `LayerResidency::Full` stays compact
        /// on the resident hot path) whose `block_to_slot()` slice mirrors `slot_row_dev`.
        block_table: Box<RefCell<LayerBlockTable>>,
    },
    /// Transient placeholder used ONLY while swapping/dropping in low-VRAM drop-then-reload mode.
    Empty,
}

struct LayerEntry {
    routed_idx: usize,
    names: [String; 3],
    /// Absolute byte offset of each stack tensor in shard 0 (for single-file mappings).
    file_abs_offsets: [Option<u64>; 3],
    geometry: ExpertBankGeometry,
    slice_bytes: [usize; 3],
    n_experts: usize,
    residency: LayerResidency,
}

impl LayerEntry {
    /// Returns the single-file `mmap` slice for `offset..offset + len` of stack `which` with no
    /// [`SharedHostWeightBacking`] attached. Thus a single-file `self.region` mmap cannot bypass an
    /// attached backing's telemetry, PTE reaper, pressure reclaim, or shard-length checks.
    pub(super) fn mapped_slice<'a>(
        &self,
        gguf: &GgufWeights,
        region: Option<&'a Arc<dyn MappedRegion>>,
        which: usize,
        offset: u64,
        len: usize,
    ) -> Result<Option<&'a [u8]>, EngError> {
        if gguf.has_host_backing() {
            return Ok(None);
        }
        let Some(mapped) = region else {
            return Ok(None);
        };
        let Some(abs_base) = self.file_abs_offsets[which] else {
            return Ok(None);
        };
        let start =
            usize::try_from(abs_base.checked_add(offset).ok_or_else(|| {
                EngError::Checkpoint("expert_store: offset overflows u64".into())
            })?)
            .map_err(|_| EngError::Checkpoint("expert_store: offset overflows usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| EngError::Checkpoint("expert_store: range overflows usize".into()))?;
        let slice = mapped.bytes().get(start..end).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "expert_store: mapped range {start}..{end} out of bounds"
            ))
        })?;
        Ok(Some(slice))
    }

    fn expert_bytes(&self) -> u64 {
        (self.slice_bytes[0] + self.slice_bytes[1] + self.slice_bytes[2]) as u64
    }

    fn stacks(&self) -> Option<[&NativeWeight; 3]> {
        match &self.residency {
            LayerResidency::Full([g, u, d]) => Some([g, u, d]),
            LayerResidency::Compacted { bank, .. } => Some([bank.gate(), bank.up(), bank.down()]),
            LayerResidency::Empty => None,
        }
    }

    fn is_vmm_backed(&self) -> bool {
        self.stacks()
            .is_some_and(|[g, u, d]| g.is_vmm() && u.is_vmm() && d.is_vmm())
    }

    fn vmm_geometry(&self) -> Option<VmmInPlaceLayerGeometry> {
        let [g, u, d] = self.stacks()?;
        let (vg, vu, vd) = (g.vmm()?, u.vmm()?, d.vmm()?);
        let granule = vg.chunk_bytes() as u64;
        if granule == 0 || vu.chunk_bytes() as u64 != granule || vd.chunk_bytes() as u64 != granule
        {
            return None;
        }
        let current_slots = match &self.residency {
            LayerResidency::Full(_) => self.n_experts,
            LayerResidency::Compacted { bank, .. } => bank.slots_of(),
            LayerResidency::Empty => return None,
        };
        let current_mapped_bank_bytes = vg
            .accounting()
            .published_physical_bytes
            .saturating_add(vu.accounting().published_physical_bytes)
            .saturating_add(vd.accounting().published_physical_bytes);
        Some(VmmInPlaceLayerGeometry {
            granule_bytes: granule,
            stack_slice_bytes: [
                self.slice_bytes[0] as u64,
                self.slice_bytes[1] as u64,
                self.slice_bytes[2] as u64,
            ],
            current_slots,
            current_mapped_bank_bytes,
        })
    }

    fn va_bases(&self) -> Option<[u64; 3]> {
        let [g, u, d] = self.stacks()?;
        Some([g.vmm()?.va_base(), u.vmm()?.va_base(), d.vmm()?.va_base()])
    }

    #[cfg(test)]
    fn vmm_backing_generations(&self) -> Option<[u64; 3]> {
        let [g, u, d] = self.stacks()?;
        Some([
            g.vmm()?.backing_generation(),
            u.vmm()?.backing_generation(),
            d.vmm()?.backing_generation(),
        ])
    }

    fn current_slot_to_expert(&self) -> Result<Vec<Option<u16>>, EngError> {
        match &self.residency {
            LayerResidency::Full(_) => (0..self.n_experts)
                .map(|e| {
                    u16::try_from(e)
                        .map(Some)
                        .map_err(|_| EngError::BadRequest("expert_store: expert id > u16".into()))
                })
                .collect(),
            LayerResidency::Compacted {
                bank, block_table, ..
            } => {
                let slots = bank.slots_of();
                let mut out = vec![None; slots];
                let table = block_table.borrow();
                let b2s = table.block_to_slot().ok_or_else(|| {
                    EngError::BadRequest("expert_store: compacted table missing slot map".into())
                })?;
                for (e, &slot) in b2s.iter().enumerate() {
                    if slot >= 0 {
                        let s = slot as usize;
                        if s >= slots {
                            return Err(EngError::BadRequest(format!(
                                "expert_store: slot {s} out of bounds for bank of {slots}"
                            )));
                        }
                        out[s] = Some(u16::try_from(e).map_err(|_| {
                            EngError::BadRequest("expert_store: expert id > u16".into())
                        })?);
                    }
                }
                Ok(out)
            }
            LayerResidency::Empty => Err(EngError::BadRequest(
                "expert_store: cannot read slot map from Empty layer".into(),
            )),
        }
    }

    fn read_slice_into(
        &self,
        which: usize,
        expert: u16,
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        dst: &mut [u8],
    ) -> Result<(), EngError> {
        let slice_bytes = self.slice_bytes[which];
        let offset = (u64::from(expert))
            .checked_mul(slice_bytes as u64)
            .ok_or_else(|| EngError::BadRequest("expert_store: slice offset overflows".into()))?;
        if dst.len() < slice_bytes {
            return Err(EngError::BadRequest(
                "expert_store: host slice buffer too short".into(),
            ));
        }
        if !gguf.has_host_backing() && region.is_some() && self.file_abs_offsets[which].is_some() {
            let slice = self
                .mapped_slice(gguf, region, which, offset, slice_bytes)?
                .ok_or_else(|| {
                    EngError::Checkpoint("expert_store: mapped region vanished mid-read".into())
                })?;
            dst[..slice_bytes].copy_from_slice(slice);
        } else {
            let read_threads = crate::family::project::cuda::load_read_threads();
            gguf.read_range_parallel(
                &self.names[which],
                offset,
                &mut dst[..slice_bytes],
                read_threads,
            )?;
        }
        Ok(())
    }

    fn read_full_record_into(
        &self,
        expert: u16,
        gguf: &GgufWeights,
        region: Option<&Arc<dyn MappedRegion>>,
        dst: &mut [u8],
    ) -> Result<(), EngError> {
        let [s0, s1, s2] = self.slice_bytes;
        let total = s0 + s1 + s2;
        if dst.len() < total {
            return Err(EngError::BadRequest(
                "expert_store: host record buffer too short".into(),
            ));
        }
        self.read_slice_into(0, expert, gguf, region, &mut dst[..s0])?;
        self.read_slice_into(1, expert, gguf, region, &mut dst[s0..s0 + s1])?;
        self.read_slice_into(2, expert, gguf, region, &mut dst[s0 + s1..total])
    }

    fn current_vram_bytes(&self) -> u64 {
        if let Some(vmm) = self.vmm_geometry() {
            return vmm.current_mapped_bank_bytes;
        }
        match &self.residency {
            LayerResidency::Full(_) => self.expert_bytes() * self.n_experts as u64,
            LayerResidency::Compacted { bank, .. } => self.expert_bytes() * bank.slots_of() as u64,
            LayerResidency::Empty => 0,
        }
    }

    fn is_compacted(&self) -> bool {
        matches!(self.residency, LayerResidency::Compacted { .. })
    }

    #[cfg(test)]
    fn resident_slots(&self) -> usize {
        match &self.residency {
            LayerResidency::Full(_) => self.n_experts,
            LayerResidency::Compacted { bank, .. } => bank.slots_of(),
            LayerResidency::Empty => 0,
        }
    }

    fn active_readers(&self) -> u32 {
        match &self.residency {
            LayerResidency::Compacted { block_table, .. } => {
                block_table.borrow().total_active_readers()
            }
            LayerResidency::Full(_) | LayerResidency::Empty => 0,
        }
    }
}

fn host_ram_admits(bytes: u64, purpose: &'static str) -> bool {
    match HostFacts::read(purpose, "CompactedExpertStore") {
        Ok(facts) => facts.admit_payload(bytes, purpose).is_ok(),
        Err(_) => true,
    }
}

fn unique_resident_slots(slot_ids: &[i32], bank_slots: usize) -> usize {
    if bank_slots == 0 || slot_ids.is_empty() {
        return 0;
    }
    let mut seen = vec![false; bank_slots];
    let mut unique = 0usize;
    for &slot in slot_ids {
        if slot >= 0 {
            let idx = slot as usize;
            if idx < bank_slots && !seen[idx] {
                seen[idx] = true;
                unique += 1;
                if unique == bank_slots {
                    break;
                }
            }
        }
    }
    unique
}

/// Reusable scratch buffers for compacted-layer classification, route readback, and small-batch
/// cold accumulation. Allocated once at store open (~few hundred KiB).
struct EvictScratch {
    slot_ids: DeviceBuffer,
    out_slots: DeviceBuffer,
    weights: DeviceBuffer,
    log_out: DeviceBuffer,
    ctrl: DeviceBuffer,
    word: DeviceBuffer,
    /// Dummy ranges for `tiered_classify_lru_to_mailbox` (replaced with real mailbox ranges before launch).
    dummy_mbox_req: DeviceBuffer,
    dummy_mbox_row: DeviceBuffer,
    /// Oversized `expert_bounds` buffer holding `slots + cold_unique + pad + 1` bounds for
    /// multi-batch `GemmQIds::from_host` / `wrap`.
    bounds: DeviceBuffer,
    /// Tiny per-token scratch for small-`n` (`n < GROUPED_FROM`) cold expert passes.
    cold_ids: DeviceBuffer,
    cold_out_slots: DeviceBuffer,
    cold_act: DeviceBuffer,
    cold_act_q8: DeviceBuffer,
    cold_down: DeviceBuffer,
    /// Pinned host staging for overlapped route `ids` D2H readback.
    ids_pinned: RefCell<PinnedBuf>,
    read_event: DeviceEvent,
    /// Reusable host scratch vectors to avoid per-layer heap churn in `forward_compacted_staged`.
    host_ids_bytes: RefCell<Vec<u8>>,
    host_ids_i32: RefCell<Vec<i32>>,
    host_weights_bytes: RefCell<Vec<u8>>,
    cold_t_ids_bytes: RefCell<Vec<u8>>,
    cold_t_orig_k: RefCell<Vec<usize>>,
}

impl EvictScratch {
    fn new(
        ctx: &CudaContext,
        dims: moe::Dims,
        max_rows: usize,
        cold_cap: usize,
    ) -> Result<Self, EngError> {
        let max_slots = max_rows * dims.used;
        let ids_bytes = max_slots * size_of::<i32>();
        let weights_bytes = max_slots * size_of::<f32>();
        let bounds_ints = dims.experts + cold_cap + dims.used + 2;
        let mut ctrl_init = [0u8; CTRL_BYTES];
        // Seed `ctrl[3]` >= max slots so initial `last_seen[slot] = slot` entries sort older than hits.
        ctrl_init[24..32].copy_from_slice(&(dims.experts as u64).to_le_bytes());
        let [
            slot_ids,
            out_slots,
            weights,
            log_out,
            word,
            dummy_mbox_req,
            dummy_mbox_row,
            bounds,
            cold_ids,
            cold_out_slots,
            cold_act,
            cold_act_q8,
            cold_down,
        ] = ctx.allocate_zeroed_array([
            ids_bytes,
            ids_bytes,
            weights_bytes,
            dims.used * LOG_BYTES_PER_PICK,
            4,
            REQUEST_BYTES,
            dims.hidden * size_of::<f32>(),
            bounds_ints * size_of::<i32>(),
            dims.used * size_of::<i32>(),
            dims.used * size_of::<i32>(),
            dims.used * dims.inner * size_of::<f32>(),
            q8(dims.inner, dims.used),
            dims.used * dims.hidden * size_of::<f32>(),
        ])?;
        Ok(Self {
            slot_ids,
            out_slots,
            weights,
            log_out,
            ctrl: ctx.upload(&ctrl_init)?,
            word,
            dummy_mbox_req,
            dummy_mbox_row,
            bounds,
            cold_ids,
            cold_out_slots,
            cold_act,
            cold_act_q8,
            cold_down,
            ids_pinned: RefCell::new(ctx.pinned_buf(ids_bytes.max(MAILBOX_STATUS_PINNED_BYTES))?),
            read_event: ctx.host_sync_event()?,
            host_ids_bytes: RefCell::new(vec![0u8; ids_bytes]),
            host_ids_i32: RefCell::new(vec![0i32; max_slots]),
            host_weights_bytes: RefCell::new(vec![0u8; weights_bytes]),
            cold_t_ids_bytes: RefCell::new(Vec::with_capacity(dims.used * size_of::<i32>())),
            cold_t_orig_k: RefCell::new(Vec::with_capacity(dims.used)),
        })
    }
}

/// Shared physical expert store supporting demand-driven, cost-bounded eviction and restoration.
///
/// Field drop order is safety-critical:
/// - `mailbox_server` stops and joins before `mailbox` drops so the host mapping is never freed
///   while a worker thread polls it.
/// - `cold_stages` drops before `copy_stream` (and `Drop` drains `copy_stream` first) to harvest
///   pending timings and clear `PinnedBuf::pending` before teardown.
pub(crate) struct CompactedExpertStore {
    mailbox_server: Option<LayerServer>,
    mailbox: Option<Mailbox>,
    cold_stages: RefCell<Vec<ColdStageBank>>,
    raw_pool: RefCell<Option<RawStagePool>>,
    copy_stream: RefCell<Option<DeviceStream>>,
    cold_cap: usize,
    layers: Vec<LayerEntry>,
    dims: moe::Dims,
    activation: ExpertActivation,
    max_rows: usize,
    scratch: EvictScratch,
    raw_stage_pool: bool,
    compacted_overlap: bool,
    pinned_host_cache: RefCell<Option<PinnedHostExpertCache>>,
    pinned_host_expert_bytes_cached: Cell<u64>,
    cassette_overrides: RefCell<CassetteOverrideMap>,
    coalescer: RefCell<RouteCoalescer>,
    stage_telemetry: Cell<StagePoolTelemetry>,
    controller: RefCell<MoeEvictController>,
    gguf: Arc<GgufWeights>,
    region: Option<Arc<dyn MappedRegion>>,
    /// Per-shard read-only mappings backing [`ExpertLocator::new_for_shards`]
    /// and [`LayerServer::spawn_shards`]. Shares `region` on single-file GGUFs. Stays empty on any
    /// open error or an omitted `gguf_path`.
    shard_regions: Vec<Arc<dyn MappedRegion>>,
    mailbox_armed: Cell<bool>,
    last_mailbox_seq: Cell<u64>,
    /// Set after any failed in-place `slot_row_dev` update following an `ExpertBank` mutation. This
    /// forces `disables_graph()` so CUDA-graphed Mailbox never routes against stale device slots.
    slot_row_sync_failed: Cell<bool>,
    // Recovery could not prove intact expert bytes. Only a rebuilt store may serve again.
    swap_backing_unusable: Cell<bool>,
    adaptive_policy: bool,
    /// True for enabled E2 double-buffered async `copy_stream` cold staging and async E1.2
    /// swaps. The switch is `FIFI_MOE_EVICT_ASYNC_STAGE=1` (default ON). `=0` forces same-binary
    /// sync mode.
    async_cold_staging: bool,
    /// Explicit qualification gate allowing `!fast_d2d` low-VRAM destructive layer shrink
    /// (`FIFI_MOE_EVICT_LOW_VRAM_SHRINK=1`, default OFF).
    low_vram_shrink: bool,
    compacted_layers: usize,
    /// Live active pooled session count updated from [`PooledSessions`].
    runtime_active_sessions: Cell<usize>,
    /// Most recent batched window sequence count observed by [`Self::note_window_sessions`].
    window_sessions: Cell<usize>,
    /// Live normalized KV-pool occupancy pressure in `[0.0, 1.0]`.
    runtime_kv_pressure: Cell<f64>,
    /// GPU-only WAR fence recorded on compute `stream` before async E1.2 swaps overwrite slots.
    swap_readers_done: RefCell<Option<DeviceEvent>>,
    /// GPU-only RAW fence recorded on `copy_stream` after async E1.2 swaps + `slot_row_dev` DMA.
    swap_ready: RefCell<Option<DeviceEvent>>,
    /// Deferred non-blocking GPU timing for async E1.2 swap batches on `copy_stream`.
    swap_calib: RefCell<Option<CalibTiming>>,
    /// Double-buffered async pinned uploader for layer compaction / restoration transfers.
    transfer_uploader: RefCell<Option<PinnedUploader>>,
    /// Temporary pinned and host scratch for synchronous fallback / pre-staged transfers.
    transfer_pinned: RefCell<Option<PinnedBuf>>,
    transfer_host_buf: RefCell<Vec<u8>>,
    /// High-water allocated capacity of `transfer_host_buf` maintained in a `Cell` so
    /// `sync_resource_ledger` never relies on `try_borrow()` and never drops pageable staging to 0.
    transfer_host_buf_capacity_bytes: Cell<u64>,
    /// Authoritative shared [`ResourceLedger`] receiving block-granular expert & pinned staging
    /// occupancy updates without introducing a parallel allocator or accounting authority.
    ledger: RefCell<Option<Arc<ResourceLedger>>>,
    /// Registered `ResourceOwnerKind::ExpertPool` owner ID for non-VMM residency + staging
    /// overlays so expert staging never overwrites concurrent KV/Honeycomb staging overlays.
    ledger_owner_id: Cell<Option<ResourceOwnerId>>,
    /// True for routed expert stacks allocated through stock-driver CUDA VMM (`FIFI_CUDA_VMM=1` on
    /// a capable discrete GPU) with authoritative [`ResourceLedgerVmmHooks`].
    vmm_backed: bool,
    /// Runtime-queried CUDA VMM allocation granularity (`0` for conventional allocations).
    vmm_granule_bytes: u64,
    vmm_in_place_compacts: Cell<u64>,
    vmm_in_place_restores: Cell<u64>,
    vmm_physical_bytes_reclaimed: Cell<u64>,
    vmm_physical_bytes_remapped: Cell<u64>,
    vmm_peak_temporary_vram_bytes: Cell<u64>,
    vmm_va_bases_stable_preserved: Cell<u64>,
    #[cfg(test)]
    test_host_facts: RefCell<Option<HostFacts>>,
}

impl Drop for CompactedExpertStore {
    fn drop(&mut self) {
        self.drain_cold_stages();
        if let Ok(mut slot) = self.transfer_uploader.try_borrow_mut()
            && let Some(uploader) = slot.as_mut()
        {
            let _ = uploader.finish();
        }
        if let Ok(slot) = self.ledger.try_borrow()
            && let (Some(ledger), Some(owner)) = (slot.as_ref(), self.ledger_owner_id.take())
        {
            ledger.remove_owner_overlay(owner);
        }
    }
}

struct StagedRebalanceSwap {
    swap: crate::family::mem::moe_evict::ExpertSwap,
    slot: i32,
    host_offsets: [usize; 3],
}

fn record_swap_failure(first: &mut Option<EngError>, phase: &'static str, err: EngError) {
    if first.is_some() {
        tracing::warn!(
            operation = "moe_evict_swap",
            stage = phase,
            error_code = err.code(),
            "swap cleanup also failed"
        );
    } else {
        *first = Some(err);
    }
}

/// Reconciles one layer's `migrate_layer` result into controller commit lists without splitting
/// controller state from committed device residency. Returns `true` to tell the caller to stop
/// remaining layers in the plan.
fn apply_layer_migrate_outcome(
    res: Result<Option<EngError>, EngError>,
    layer_idx: usize,
    plan: &EvictPlan,
    layers_changed: &mut usize,
    committed_evict: &mut Vec<crate::family::mem::moe_evict::ExpertMigration>,
    committed_restore: &mut Vec<crate::family::mem::moe_evict::ExpertMigration>,
    first_err: &mut Option<EngError>,
) -> bool {
    match res {
        Ok(post_err) => {
            *layers_changed += 1;
            for m in &plan.to_evict {
                if m.layer == layer_idx {
                    committed_evict.push(*m);
                }
            }
            for m in &plan.to_restore {
                if m.layer == layer_idx {
                    committed_restore.push(*m);
                }
            }
            if let Some(err) = post_err {
                *first_err = Some(err);
                return true;
            }
            false
        }
        Err(err) => {
            *first_err = Some(err);
            true
        }
    }
}

fn full_stack_quant_tensor<'a>(
    gguf: &GgufWeights,
    name: &'a str,
    n_rows_per_expert: usize,
    k: usize,
    n_experts: usize,
) -> Result<QuantTensor<'a>, EngError> {
    let tensor = gguf
        .header()
        .tensor(name)
        .ok_or_else(|| EngError::Checkpoint(format!("expert_store: missing tensor {name}")))?;
    let total_rows = n_rows_per_expert
        .checked_mul(n_experts)
        .ok_or_else(|| EngError::BadRequest(format!("expert_store: rows overflow for {name}")))?;
    let source_len = usize::try_from(tensor.byte_len())
        .map_err(|_| EngError::Checkpoint(format!("expert_store: byte_len overflow for {name}")))?;
    Ok(QuantTensor {
        name,
        ty: tensor.ggml_type(),
        n_rows: total_rows,
        k,
        source_len,
    })
}

fn validate_initial_slots(
    initial_slots: Option<&[usize]>,
    layer_count: usize,
    dims: moe::Dims,
    evict_enabled: bool,
) -> Result<Vec<usize>, EngError> {
    let Some(slots) = initial_slots else {
        return Ok(vec![dims.experts; layer_count]);
    };
    if slots.len() != layer_count {
        return Err(EngError::BadRequest(format!(
            "expert_store: initial_slots len {} != layer count {layer_count}",
            slots.len()
        )));
    }
    let mut compacts_any = false;
    for (layer, &count) in slots.iter().enumerate() {
        if count > dims.experts || (count < dims.experts && count <= dims.used) {
            return Err(EngError::BadRequest(format!(
                "expert_store: layer {layer} initial_slots {count} must equal {} or exceed top_k {}",
                dims.experts, dims.used
            )));
        }
        if count < dims.experts {
            compacts_any = true;
        }
    }
    if compacts_any && !evict_enabled {
        return Err(EngError::BadRequest(
            "expert_store: initial_slots compaction requires MoeEvictConfig::enabled == true"
                .into(),
        ));
    }
    Ok(slots.to_vec())
}

/// Full-stack VMM backing for a compacted initial residency. The virtual range spans the full
/// expert stack. The initial prefix consumes `ExpertWeights` hooks.
#[derive(Clone)]
struct VmmPrefixBacking {
    hooks: ResourceLedgerVmmHooks,
    full_stack_bytes: [usize; 3],
}

fn compacted_vmm_prefix_backing(
    hooks: Option<&ResourceLedgerVmmHooks>,
    slice_bytes: [usize; 3],
    n_experts: usize,
) -> Result<Option<VmmPrefixBacking>, EngError> {
    let Some(hooks) = hooks else {
        return Ok(None);
    };
    let mut full_stack_bytes = [0usize; 3];
    for (w, slot) in full_stack_bytes.iter_mut().enumerate() {
        *slot = slice_bytes[w].checked_mul(n_experts).ok_or_else(|| {
            EngError::MemoryPlan("expert_store: full VMM stack bytes overflow".into())
        })?;
    }
    Ok(Some(VmmPrefixBacking {
        hooks: hooks.clone(),
        full_stack_bytes,
    }))
}

struct PrefixUploadVmm<'a> {
    hooks: &'a ResourceLedgerVmmHooks,
    reserve_bytes: usize,
}

/// Selects conventional or VMM prefix upload, failing closed on a short reservation.
fn prefix_upload_vmm<'a>(
    vmm: Option<(&'a ResourceLedgerVmmHooks, usize)>,
    source_len: usize,
) -> Result<Option<PrefixUploadVmm<'a>>, EngError> {
    let Some((hooks, reserve_bytes)) = vmm else {
        return Ok(None);
    };
    if reserve_bytes < source_len {
        return Err(EngError::BadRequest(format!(
            "expert_store: VMM prefix reserve {reserve_bytes} bytes is smaller than {source_len} byte prefix"
        )));
    }
    Ok(Some(PrefixUploadVmm {
        hooks,
        reserve_bytes,
    }))
}

#[allow(clippy::too_many_arguments)]
fn upload_prefix_stack(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    name: &str,
    n_rows_per_expert: usize,
    k: usize,
    slots: usize,
    slice_bytes: usize,
    vmm: Option<(&ResourceLedgerVmmHooks, usize)>,
) -> Result<NativeWeight, EngError> {
    let tensor = gguf
        .header()
        .tensor(name)
        .ok_or_else(|| EngError::Checkpoint(format!("expert_store: missing tensor {name}")))?;
    let total_rows = n_rows_per_expert
        .checked_mul(slots)
        .ok_or_else(|| EngError::BadRequest(format!("expert_store: rows overflow for {name}")))?;
    let source_len = slice_bytes
        .checked_mul(slots)
        .ok_or_else(|| EngError::BadRequest(format!("expert_store: bytes overflow for {name}")))?;
    if source_len as u64 > tensor.byte_len() {
        return Err(EngError::Checkpoint(format!(
            "expert_store: prefix {source_len} bytes exceeds {name} length {}",
            tensor.byte_len()
        )));
    }
    let qt = QuantTensor {
        name,
        ty: tensor.ggml_type(),
        n_rows: total_rows,
        k,
        source_len,
    };
    let read_threads = crate::family::project::cuda::load_read_threads();
    let mut read = |offset: usize, out: &mut [u8]| {
        gguf.read_range_parallel(name, offset as u64, out, read_threads)
    };
    let weight = match prefix_upload_vmm(vmm, source_len)? {
        Some(vmm) => ctx.upload_native_vmm_prefix(
            qt,
            CHUNK_LIMIT,
            vmm.hooks.clone(),
            vmm.reserve_bytes,
            &mut read,
        )?,
        None => ctx.upload_native(qt, CHUNK_LIMIT, &mut read)?,
    };
    Ok(weight.with_experts(Some(slots)))
}

#[allow(clippy::too_many_arguments)]
fn upload_initial_compacted_residency(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    names: &[String; 3],
    geometry: ExpertBankGeometry,
    slice_bytes: [usize; 3],
    dims: moe::Dims,
    slots: usize,
    layer_idx: usize,
    vmm: Option<&VmmPrefixBacking>,
) -> Result<LayerResidency, EngError> {
    let vmm_stack = |which: usize| vmm.map(|b| (&b.hooks, b.full_stack_bytes[which]));
    let gate_w = upload_prefix_stack(
        ctx,
        gguf,
        &names[0],
        dims.inner,
        dims.hidden,
        slots,
        slice_bytes[0],
        vmm_stack(0),
    )?;
    let up_w = upload_prefix_stack(
        ctx,
        gguf,
        &names[1],
        dims.inner,
        dims.hidden,
        slots,
        slice_bytes[1],
        vmm_stack(1),
    )?;
    let down_w = upload_prefix_stack(
        ctx,
        gguf,
        &names[2],
        dims.hidden,
        dims.inner,
        slots,
        slice_bytes[2],
        vmm_stack(2),
    )?;
    let bank = ExpertBank::from_stacks([gate_w, up_w, down_w], slots, geometry)?;
    let expert_bytes = slice_bytes[0]
        .checked_add(slice_bytes[1])
        .and_then(|s| s.checked_add(slice_bytes[2]))
        .map(|s| s as u64)
        .ok_or_else(|| EngError::MemoryPlan("expert_store: expert byte size overflows".into()))?;
    let kept_u16: Vec<u16> = (0..slots)
        .map(u16::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            EngError::BadRequest("expert_store: initial expert index exceeds u16".into())
        })?;
    let (table, slot_row_bytes) = CompactedExpertStore::build_compacted_layer_table(
        layer_idx,
        dims.experts,
        expert_bytes,
        &kept_u16,
    )?;
    let slot_row_dev = ctx.upload(&slot_row_bytes)?;
    let last_seen_dev = seed_last_seen(ctx, slots)?;
    Ok(LayerResidency::Compacted {
        bank,
        slot_row_dev,
        last_seen_dev,
        block_table: Box::new(RefCell::new(table)),
    })
}

fn upload_full_stack(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    name: &str,
    n_rows_per_expert: usize,
    k: usize,
    n_experts: usize,
) -> Result<NativeWeight, EngError> {
    let qt = full_stack_quant_tensor(gguf, name, n_rows_per_expert, k, n_experts)?;
    let read_threads = crate::family::project::cuda::load_read_threads();
    let mut read = |offset: usize, out: &mut [u8]| {
        gguf.read_range_parallel(name, offset as u64, out, read_threads)
    };
    Ok(ctx
        .upload_native(qt, CHUNK_LIMIT, &mut read)?
        .with_experts(Some(n_experts)))
}

fn upload_full_stack_vmm(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    name: &str,
    n_rows_per_expert: usize,
    k: usize,
    n_experts: usize,
    hooks: ResourceLedgerVmmHooks,
) -> Result<NativeWeight, EngError> {
    let qt = full_stack_quant_tensor(gguf, name, n_rows_per_expert, k, n_experts)?;
    let read_threads = crate::family::project::cuda::load_read_threads();
    let mut read = |offset: usize, out: &mut [u8]| {
        gguf.read_range_parallel(name, offset as u64, out, read_threads)
    };
    Ok(ctx
        .upload_native_vmm(qt, CHUNK_LIMIT, hooks, &mut read)?
        .with_experts(Some(n_experts)))
}

fn vmm_published_prefix_chunks(vmm: &DeviceVmmBuffer) -> usize {
    let mut count = 0usize;
    while count < vmm.chunk_count() && vmm.chunk_state(count) == Some(VmmChunkState::Published) {
        count += 1;
    }
    count
}

fn vmm_chunks_for_bytes(bytes: usize, chunk_bytes: usize) -> usize {
    if bytes == 0 || chunk_bytes == 0 {
        return 0;
    }
    bytes.div_ceil(chunk_bytes)
}

fn acquire_buf_vmm_lease(
    buf: &DeviceBuffer,
    offset: usize,
    len: usize,
) -> Result<Option<VmmBackingLease>, EngError> {
    let Some(vmm) = buf.vmm() else {
        return Ok(None);
    };
    let end = offset
        .checked_add(len)
        .ok_or_else(|| EngError::BadRequest("expert_store: VMM lease offset overflow".into()))?;
    vmm.acquire_lease(offset..end, vmm.backing_generation())
        .map(Some)
}

fn finish_buf_vmm_lease(
    ctx: &CudaContext,
    stream: &DeviceStream,
    buf: &DeviceBuffer,
    lease: Option<VmmBackingLease>,
) -> Result<(), EngError> {
    let fence = match (buf.vmm(), lease.as_ref()) {
        (Some(vmm), Some(l)) => vmm.record_lease_fence_if_not_capturing(ctx, l, stream),
        _ => Ok(None),
    };
    if fence.is_err() && lease.is_some() {
        // A failed event registration did not transfer the lease's lifetime
        // to an async fence. Drain while the lease still protects the bytes.
        let _ = stream.synchronize();
    }
    drop(lease);
    fence.map(|_| ())
}

fn encode_i32s(ints: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(ints.len() * 4);
    for &v in ints {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
fn encode_f32s(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn encode_i32s_into(ints: &[i32], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(std::mem::size_of_val(ints));
    for &v in ints {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Encodes resident hits (`slot >= 0`) as `(slot, 1.0)` and missed/absent slots (`slot < 0`) as
/// `(0, 0.0)` into reusable LE byte buffers so steady-state decode allocates zero temporary `Vec`s.
fn encode_masked_slots_into(slot_ids: &[i32], ids_out: &mut Vec<u8>, weights_out: &mut Vec<u8>) {
    ids_out.clear();
    weights_out.clear();
    ids_out.reserve(std::mem::size_of_val(slot_ids));
    weights_out.reserve(slot_ids.len() * size_of::<f32>());
    let zero_i = 0i32.to_le_bytes();
    let zero_f = 0.0f32.to_le_bytes();
    let one_f = 1.0f32.to_le_bytes();
    for &slot in slot_ids {
        if slot >= 0 {
            ids_out.extend_from_slice(&slot.to_le_bytes());
            weights_out.extend_from_slice(&one_f);
        } else {
            ids_out.extend_from_slice(&zero_i);
            weights_out.extend_from_slice(&zero_f);
        }
    }
}

/// Maps resident hits (`slot >= 0`) to `(slot, 1.0)` and missed/absent slots (`slot < 0`) to
/// `(0, 0.0)`. Thus both loop `matvec_expert` and grouped `gemm_q_build_ids` execute cleanly. This
/// holds for `bank_slots < top_k` and for multiple misses colliding on dummy slot `0`.
#[cfg(test)]
fn mask_absent_slots_with_zero_weight(slot_ids: &[i32]) -> (Vec<i32>, Vec<f32>) {
    let mut masked_ids = Vec::with_capacity(slot_ids.len());
    let mut masked_weights = Vec::with_capacity(slot_ids.len());
    for &slot in slot_ids {
        if slot >= 0 {
            masked_ids.push(slot);
            masked_weights.push(1.0);
        } else {
            masked_ids.push(0);
            masked_weights.push(0.0);
        }
    }
    (masked_ids, masked_weights)
}

/// Routed visits grouped by expert-stack names. `visit_to_entry[v]` indexes `entries` for every
/// visit reading the same gate/up/down stacks, and is `None` for dense visits. The passes of a
/// looped layer share one entry. `entries` lists each distinct triple once, in first-visit order.
pub(crate) fn routed_visit_entries(layers: &[Layer]) -> (Vec<Option<usize>>, Vec<[String; 3]>) {
    let mut by_stacks = BTreeMap::new();
    let mut entries: Vec<[String; 3]> = Vec::new();
    let mut visit_to_entry = Vec::with_capacity(layers.len());
    for layer in layers {
        let Forward::Routed(names) = &layer.forward else {
            visit_to_entry.push(None);
            continue;
        };
        let index = match by_stacks.get(&names.stacks) {
            Some(&index) => index,
            None => {
                let index = entries.len();
                by_stacks.insert(names.stacks.clone(), index);
                entries.push(names.stacks.clone());
                index
            }
        };
        visit_to_entry.push(Some(index));
    }
    (visit_to_entry, entries)
}

/// Routed visits grouped by expert-stack names for both gated (`Forward::Routed`) and ungated
/// (`Forward::RoutedUngated`) layers. `visit_to_entry[v]` indexes `entries` for every visit
/// reading the same stack slice (looped passes share one entry) and is `None` for non-routed
/// visits. `entries` lists each distinct stack slice once in first-visit order.
pub(crate) fn routed_stack_entries(layers: &[Layer]) -> (Vec<Option<usize>>, Vec<Vec<String>>) {
    let mut by_stacks: BTreeMap<&[String], usize> = BTreeMap::new();
    let mut entries: Vec<Vec<String>> = Vec::new();
    let mut visit_to_entry = Vec::with_capacity(layers.len());
    for layer in layers {
        let stacks: &[String] = match &layer.forward {
            Forward::Routed(names) => &names.stacks,
            Forward::RoutedUngated { stacks, .. } => stacks,
            _ => {
                visit_to_entry.push(None);
                continue;
            }
        };
        let index = match by_stacks.get(stacks) {
            Some(&index) => index,
            None => {
                let index = entries.len();
                by_stacks.insert(stacks, index);
                entries.push(stacks.to_vec());
                index
            }
        };
        visit_to_entry.push(Some(index));
    }
    (visit_to_entry, entries)
}

pub(crate) use super::expert_placement::*;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn routed_stack_set(model_layers: &[Layer]) -> std::collections::HashSet<&str> {
    model_layers
        .iter()
        .filter_map(|layer| match &layer.forward {
            Forward::Routed(routed) => Some(routed.stacks.iter()),
            _ => None,
        })
        .flatten()
        .map(String::as_str)
        .collect()
}

/// Builds a [`RoutedWeightSummary`] using [`project::cuda::planned_native_sizes`] as the single
/// source of truth for tensor, slice, and dense Q8_0 device byte sizes.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn summarize_routed_weights(
    gguf: &GgufWeights,
    model_layers: Option<&[Layer]>,
    names: &[&str],
    dense: &[&str],
    slices: &[(&str, crate::family::project::cuda::SliceSpec)],
) -> Result<RoutedWeightSummary, EngError> {
    let routed_stacks = model_layers.map(routed_stack_set);
    let sized = crate::family::project::cuda::planned_native_sizes(gguf, names, dense, slices)?;
    RoutedWeightSummary::from_entries(sized.into_iter().map(|(tensor, bytes)| {
        let name = tensor.name();
        let is_routed = match &routed_stacks {
            Some(set) => set.contains(name),
            None => is_routed_expert_stack_name(name),
        };
        let role = if !is_routed {
            RoutedWeightRole::NonRouted
        } else if tensor.dims().len() == 3
            && is_routed_expert_stack_name(name)
            && tensor.ggml_type().is_host_mapped_expert_quant()
        {
            RoutedWeightRole::RoutedSpillable
        } else {
            RoutedWeightRole::RoutedNonSpillable
        };
        (role, bytes)
    }))
}

fn resolve_first_host_override(override_env_vars: &[&str]) -> Result<Option<u64>, EngError> {
    let (val, warning) =
        super::expert_placement::resolve_host_expert_bytes_override(override_env_vars, |name| {
            std::env::var_os(name)
        })?;
    if let Some(msg) = warning {
        eprintln!("{msg}");
    }
    Ok(val)
}

/// Plans host expert spillover for one CUDA context using real device free memory,
/// integrated/unified-memory topology, runtime reserves, upload DMA staging, and exact
/// planned tensor/slice sizes.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_device_routed_spill(
    label: &'static str,
    ctx: &CudaContext,
    gguf: &GgufWeights,
    model_layers: Option<&[Layer]>,
    names: &[&str],
    dense: &[&str],
    slices: &[(&str, crate::family::project::cuda::SliceSpec)],
    device_reserve_bytes: u64,
    override_env_vars: &[&str],
) -> Result<HostExpertSpillPlan, EngError> {
    let summary = summarize_routed_weights(gguf, model_layers, names, dense, slices)?;
    let free_device_bytes = u64::try_from(ctx.memory_info()?.free).unwrap_or(u64::MAX);
    let topology = if crate::kernels::cuda::device_is_integrated_on(ctx.device())? {
        PlacementTopology::Unified {
            working_set_ceiling_bytes: None,
        }
    } else {
        PlacementTopology::Discrete
    };
    let host_staging_bytes = 2u64.saturating_mul(
        summary
            .max_tensor_bytes
            .min(crate::kernels::cuda::CHUNK_LIMIT as u64),
    );
    let host = HostPlacementBudget::from_host_facts(label, 0, host_staging_bytes)?;
    let explicit_override = resolve_first_host_override(override_env_vars)?;
    plan_routed_host_spill(
        label,
        &summary,
        DevicePlacementBudget {
            free_device_bytes,
            device_reserve_bytes,
            outstanding_reservations_bytes: 0,
            temporary_staging_bytes: 0,
            topology,
        },
        host,
        explicit_override,
    )
}

/// Inputs for one card in [`plan_multi_device_routed_spill`].
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct DeviceSpillInput<'a> {
    pub(crate) label: String,
    pub(crate) ctx: &'a CudaContext,
    pub(crate) gguf: &'a GgufWeights,
    pub(crate) model_layers: Option<&'a [Layer]>,
    pub(crate) names: &'a [&'a str],
    pub(crate) dense: &'a [&'a str],
    pub(crate) slices: &'a [(&'a str, crate::family::project::cuda::SliceSpec)],
    pub(crate) device_reserve_bytes: u64,
    pub(crate) explicit_override: Option<u64>,
}

/// Plans cumulative host expert spillover across multiple (possibly heterogeneous) CUDA cards
/// sharing one [`HostPlacementBudget`].
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn plan_multi_device_routed_spill(
    host_label: &'static str,
    inputs: &[DeviceSpillInput<'_>],
) -> Result<HeterogeneousSpillPlan, EngError> {
    let mut summaries = Vec::with_capacity(inputs.len());
    let mut devices = Vec::with_capacity(inputs.len());
    for input in inputs {
        let summary = summarize_routed_weights(
            input.gguf,
            input.model_layers,
            input.names,
            input.dense,
            input.slices,
        )?;
        let free_device_bytes = u64::try_from(input.ctx.memory_info()?.free).unwrap_or(u64::MAX);
        let topology = if crate::kernels::cuda::device_is_integrated_on(input.ctx.device())? {
            PlacementTopology::Unified {
                working_set_ceiling_bytes: None,
            }
        } else {
            PlacementTopology::Discrete
        };
        summaries.push(summary);
        devices.push(DevicePlacementBudget {
            free_device_bytes,
            device_reserve_bytes: input.device_reserve_bytes,
            outstanding_reservations_bytes: 0,
            temporary_staging_bytes: 0,
            topology,
        });
    }
    let host_staging_bytes = summaries
        .iter()
        .map(|s| {
            2u64.saturating_mul(
                s.max_tensor_bytes
                    .min(crate::kernels::cuda::CHUNK_LIMIT as u64),
            )
        })
        .max()
        .unwrap_or(0);
    let host = HostPlacementBudget::from_host_facts(host_label, 0, host_staging_bytes)?;
    let requests: Vec<CardSpillRequest<'_>> = inputs
        .iter()
        .zip(summaries.iter())
        .zip(devices.iter())
        .map(|((input, summary), &device)| CardSpillRequest {
            label: input.label.clone(),
            summary,
            device,
            explicit_override: input.explicit_override,
        })
        .collect();
    plan_heterogeneous_routed_host_spill(&requests, host)
}

/// Filters routed stack names out of `names` for [`CompactedExpertStore`] eviction mode
/// and returns `(filtered_non_routed_names, routed_bytes)`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn partition_evict_names<'a>(
    gguf: &GgufWeights,
    model_layers: &[Layer],
    names: &[&'a str],
    dense: &[&str],
    slices: &[(&str, crate::family::project::cuda::SliceSpec)],
) -> Result<(Vec<&'a str>, u64), EngError> {
    let summary = summarize_routed_weights(gguf, Some(model_layers), names, dense, slices)?;
    let routed = routed_stack_set(model_layers);
    let keep = names
        .iter()
        .copied()
        .filter(|n| !routed.contains(*n))
        .collect();
    Ok((keep, summary.routed_bytes()?))
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
type CardUploadSpec<'a> = (
    &'a CudaContext,
    &'a [String],
    &'a [(String, crate::family::project::cuda::SliceSpec)],
    u64,
    Option<u64>,
);

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
type CardSliceRefs<'a> = (
    Vec<&'a str>,
    Vec<(&'a str, crate::family::project::cuda::SliceSpec)>,
);

/// Plans cumulative host spillover across cards given each card's context, owned tensor names,
/// optional slice specs, device reserve, and explicit override.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn plan_multi_card_uploads(
    host_label: &'static str,
    gguf: &GgufWeights,
    cards: &[CardUploadSpec<'_>],
) -> Result<HeterogeneousSpillPlan, EngError> {
    let refs: Vec<CardSliceRefs<'_>> = cards
        .iter()
        .map(|(_, names, slices, _, _)| {
            (
                names.iter().map(String::as_str).collect(),
                slices
                    .iter()
                    .map(|(n, s)| (n.as_str(), s.clone()))
                    .collect(),
            )
        })
        .collect();
    let inputs: Vec<DeviceSpillInput<'_>> = cards
        .iter()
        .enumerate()
        .map(|(card, (ctx, _, _, reserve, ovr))| DeviceSpillInput {
            label: format!("{host_label} card {card}"),
            ctx,
            gguf,
            model_layers: None,
            names: &refs[card].0,
            dense: &[],
            slices: &refs[card].1,
            device_reserve_bytes: *reserve,
            explicit_override: *ovr,
        })
        .collect();
    plan_multi_device_routed_spill(host_label, &inputs)
}

/// Prepares device-load names, `fixed` bytes (excluding KV cache), eviction `routed_bytes`,
/// and automatic host spillover. This supports [`CompactedExpertStore`] eviction (`evict_enabled`)
/// or automatic host spillover under constrained VRAM.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_or_filter_routed_load<'a>(
    label: &'static str,
    ctx: &CudaContext,
    gguf: &GgufWeights,
    model_layers: &[Layer],
    names: &[&'a str],
    dense: &[&str],
    slices: &[(&str, crate::family::project::cuda::SliceSpec)],
    evict_enabled: bool,
    base_bytes: u64,
    state_and_margin: u64,
    kv_per_cell: u64,
    target_cells: u64,
    override_env_vars: &[&str],
) -> Result<(Vec<&'a str>, u64, u64, u64), EngError> {
    if evict_enabled {
        let (keep, routed) = partition_evict_names(gguf, model_layers, names, dense, slices)?;
        let fixed = base_bytes
            .checked_add(state_and_margin)
            .ok_or_else(|| EngError::MemoryPlan(format!("{label}: fixed reserve overflows u64")))?;
        return Ok((keep, fixed, routed, 0));
    }
    let spill_reserve = kv_device_reserve(label, state_and_margin, kv_per_cell, target_cells)?;
    let spill = plan_device_routed_spill(
        label,
        ctx,
        gguf,
        Some(model_layers),
        names,
        dense,
        slices,
        spill_reserve,
        override_env_vars,
    )?;
    let fixed = spill
        .resident_device_bytes
        .checked_add(state_and_margin)
        .ok_or_else(|| EngError::MemoryPlan(format!("{label}: fixed reserve overflows u64")))?;
    Ok((names.to_vec(), fixed, 0, spill.planned_host_bytes))
}

/// Plans routed-MoE host spillover for one CUDA context and uploads native (or dense-Q8_0) weights
/// with the resulting whole-stack spillover budget.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_planned_native_dense(
    label: &'static str,
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &GgufWeights,
    model_layers: &[Layer],
    names: &[String],
    dense: &[String],
    fuses: &[crate::weights::query_gate::GateFuse],
    device_reserve_bytes: u64,
    override_env_vars: &[&str],
) -> Result<
    (
        crate::family::project::cuda::CudaWeights,
        HostExpertSpillPlan,
    ),
    EngError,
> {
    load_planned_native_dense_with(
        label,
        ctx,
        gguf,
        model_layers,
        names,
        dense,
        fuses,
        device_reserve_bytes,
        override_env_vars,
        None,
    )
}

/// Like [`load_planned_native_dense`], with `qk_head_dim` set for GGUFs storing attention query
/// and key rows in interleaved-RoPE order (`muse-glimmer`). The uploader reorders each head's rows
/// to the model's half-split layout.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_planned_native_dense_uninterleave_qk(
    label: &'static str,
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &GgufWeights,
    model_layers: &[Layer],
    names: &[String],
    dense: &[String],
    fuses: &[crate::weights::query_gate::GateFuse],
    device_reserve_bytes: u64,
    override_env_vars: &[&str],
    qk_head_dim: usize,
) -> Result<
    (
        crate::family::project::cuda::CudaWeights,
        HostExpertSpillPlan,
    ),
    EngError,
> {
    load_planned_native_dense_with(
        label,
        ctx,
        gguf,
        model_layers,
        names,
        dense,
        fuses,
        device_reserve_bytes,
        override_env_vars,
        Some(qk_head_dim),
    )
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn load_planned_native_dense_with(
    label: &'static str,
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &GgufWeights,
    model_layers: &[Layer],
    names: &[String],
    dense: &[String],
    fuses: &[crate::weights::query_gate::GateFuse],
    device_reserve_bytes: u64,
    override_env_vars: &[&str],
    uninterleave_qk: Option<usize>,
) -> Result<
    (
        crate::family::project::cuda::CudaWeights,
        HostExpertSpillPlan,
    ),
    EngError,
> {
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let dense_refs: Vec<&str> = dense.iter().map(String::as_str).collect();
    let plan = plan_device_routed_spill(
        label,
        ctx,
        gguf,
        Some(model_layers),
        &name_refs,
        &dense_refs,
        &[],
        device_reserve_bytes,
        override_env_vars,
    )?;
    let integrated = crate::kernels::cuda::device_is_integrated_on(ctx.device())?;
    let loaded = match uninterleave_qk {
        Some(head_dim) => {
            crate::family::project::cuda::BorrowedLoader::load_native_dense_with_host_experts_uninterleave_qk(
                ctx,
                gguf,
                names,
                dense,
                fuses,
                plan.planned_host_bytes,
                head_dim,
            )?
        }
        None => {
            crate::family::project::cuda::BorrowedLoader::load_native_dense_with_host_experts(
                ctx,
                gguf,
                names,
                dense,
                fuses,
                plan.planned_host_bytes,
            )?
        }
    };
    let backing = loaded.physical_metrics(label, integrated)?;
    if backing.host_mapped_bytes != plan.planned_host_bytes {
        return Err(EngError::MemoryPlan(format!(
            "{label}: uploaded host-mapped expert bytes ({}) diverged from planned spillover ({})",
            backing.host_mapped_bytes, plan.planned_host_bytes
        )));
    }
    if backing.host_mapped_bytes > 0 {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "{label}: uploaded weights device={:.2} GiB host-mapped={:.2} GiB logical={:.2} GiB (routed={:.2} GiB, non_routed={:.2} GiB, reserve={:.2} GiB)",
            backing.device_backed_bytes as f64 / GIB,
            backing.host_mapped_bytes as f64 / GIB,
            backing.logical_bytes() as f64 / GIB,
            plan.routed_bytes as f64 / GIB,
            plan.non_routed_bytes as f64 / GIB,
            device_reserve_bytes as f64 / GIB,
        );
    }
    Ok((loaded, plan))
}

/// Resolves or initializes the shared authoritative [`ResourceLedger`] for VMM-backed KV and expert
/// storage. It reuses any existing VMM ledger on `expert_store`. Thus KV and expert hooks never
/// split accounting across two ledgers.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn resolve_shared_vmm_ledger(
    ctx: &CudaContext,
    vmm_switch_cfg: VmmSwitchConfig,
    kv_vmm_eligible: bool,
    expert_store: Option<&CompactedExpertStore>,
) -> Result<Option<VmmAdmission>, EngError> {
    let existing = expert_store
        .filter(|s| s.is_vmm_backed())
        .and_then(CompactedExpertStore::resource_ledger);
    if existing.is_none() && !(vmm_switch_cfg.enabled && kv_vmm_eligible) {
        return Ok(None);
    }
    VmmAdmission::cuda(ctx, existing).map(Some)
}

/// Keeps `ledger` only for runs where KV or `expert_store` activated CUDA VMM backing.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn retain_active_vmm_ledger(
    ledger: Option<VmmAdmission>,
    kv_vmm_active: bool,
    expert_store: Option<&CompactedExpertStore>,
) -> Option<VmmAdmission> {
    ledger
        .filter(|_| kv_vmm_active || expert_store.is_some_and(CompactedExpertStore::is_vmm_backed))
}

/// Loads every tensor of `model_layers` that is not a routed expert stack, plus the output head.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn load_non_routed_weights(
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &Arc<GgufWeights>,
    model_layers: &[Layer],
    head_dim: usize,
) -> Result<crate::family::project::cuda::CudaWeights, EngError> {
    let dense = crate::family::step::recipe::dense_tensors(model_layers, Some("output.weight"));
    let routed_stacks = routed_stack_set(model_layers);
    let names: Vec<String> = crate::family::step::recipe::tensors(model_layers)
        .into_iter()
        .filter(|name| !routed_stacks.contains(name.as_str()))
        .collect();
    let fuses = crate::family::step::recipe::gate_fuses(model_layers, head_dim);
    let loaded = crate::family::project::cuda::BorrowedLoader::load_native_dense(
        ctx, gguf, &names, &dense, &fuses,
    )?;
    Ok(loaded)
}

/// Resolves the environment-driven [`CompactedStoreOptions`] for the default constructor and the
/// budgeted startup, so both read the same raw stage pool switch. The budgeted startup passes its
/// planned slots and then forces the overlap and the pinned host cache off.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn env_compacted_store_options(
    initial_slots: Option<Vec<usize>>,
) -> Result<CompactedStoreOptions, EngError> {
    Ok(CompactedStoreOptions {
        raw_stage_pool: raw_stage_pool_from_env()?,
        compacted_overlap: compacted_overlap_enabled(),
        pinned_host_cache: pinned_host_cache_enabled(),
        vmm: VmmSwitchConfig::from_env()?,
        vmm_ledger: None,
        initial_slots,
    })
}

/// Attempts [`open_evict_store_without_routed_budgeted`] may spend shrinking its slot plan before
/// it gives up on leaving the step reserve free.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
const BUDGETED_STARTUP_ATTEMPTS: usize = 4;

/// The budgeted startup's two device figures.
/// The first is the bytes that must stay free once the store has opened: the step floor plus the planning probe's footprint.
/// The second is the bytes its hot bank may use.
/// It is what is free after the dense weights, minus the first figure and the staging reserve.
/// Every step saturates, so an impossible reserve yields an empty budget instead of an underflow.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn budgeted_startup_budget(
    free_after_dense: u64,
    step_floor_reserve_bytes: u64,
    probe_footprint: u64,
    staging_reserve: u64,
) -> (u64, u64) {
    let keep_free = step_floor_reserve_bytes.saturating_add(probe_footprint);
    let step_reserve = keep_free.saturating_add(staging_reserve);
    (keep_free, free_after_dense.saturating_sub(step_reserve))
}

/// [`open_evict_store_without_routed_budgeted`] for the shared loader and the Swiglu join.
/// Such a family loads its non-routed weights through [`load_non_routed_weights`]. The Qwen,
/// Flint and MiniCPM5 card loads open their stores here.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_evict_store_without_routed_budgeted_swiglu<F>(
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &Arc<GgufWeights>,
    gguf_path: Option<&Path>,
    model_layers: &[Layer],
    head_dim: usize,
    dims: moe::Dims,
    piece_rows: usize,
    kv_bytes_per_cell: u64,
    evict_cfg: MoeEvictConfig,
    step_floor_reserve_bytes: u64,
    measure_probe_footprint: F,
) -> Result<
    (
        crate::family::project::cuda::CudaWeights,
        CompactedExpertStore,
    ),
    EngError,
>
where
    F: FnOnce(&crate::family::project::cuda::CudaWeights) -> Result<u64, EngError>,
{
    open_evict_store_without_routed_budgeted(
        ctx,
        gguf,
        gguf_path,
        model_layers,
        dims,
        ffn::Join::Swiglu,
        piece_rows,
        kv_bytes_per_cell,
        evict_cfg,
        step_floor_reserve_bytes,
        |load_ctx| load_non_routed_weights(load_ctx, gguf, model_layers, head_dim),
        measure_probe_footprint,
    )
}

/// Loads non-routed weights to CUDA with `load_non_routed` alongside a [`CompactedExpertStore`]
/// that owns every routed expert stack across `model_layers`. It sizes the store's initial
/// resident slots from the device budget left after those weights load.
///
/// `load_non_routed` lets a family keep its own non-routed load. The shared loader
/// ([`load_non_routed_weights`]) reads the recipe's tensor list. A family that uploads part of
/// its weights itself passes its own loader. `join` is the routed-expert gate/up activation the
/// store's stacks use. A family on the shared loader and Swiglu opens through
/// [`open_evict_store_without_routed_budgeted_swiglu`].
///
/// The default constructor resolves `initial_slots: None` to `dims.experts` resident slots per
/// layer. That cannot run with routed experts that exceed free VRAM. The planned slots keep the
/// hot bank inside the budget and stream the cold experts from the checkpoint mapping.
///
/// The store reads the raw stage pool switch from the environment, like the default constructor.
/// The switch's qualified default therefore applies, and an explicit off stays off.
/// The direct-compacted startup instead forces the pool on for never-uploaded stacks.
/// The compacted overlap and the pinned host cache are off. The eviction mailbox follows
/// `FIFI_MOE_EVICT_MAILBOX` (default off, `=0` rolls back to the GPU Q8_1 miss path).
/// VMM is off while the plan compacts the routed experts.
/// A full-fit plan keeps the environment value.
///
/// The budget keeps the step floor, the planning probe's device footprint and the staging
/// reserve free. The store allocates its staging itself, so acceptance tests the step floor plus
/// the probe footprint. Both must still be free after the store opens.
///
/// The step planner measures free VRAM while its planning probe is alive, so its device budget is
/// the raw free minus that probe's footprint. `measure_probe_footprint` opens and drops that probe
/// once, after the non-routed weights load, and returns the device bytes the probe held. Without
/// those bytes the planner refuses a store that left exactly the step floor free. A planner that
/// measures free VRAM with nothing else alive passes a closure that returns zero.
///
/// A checkpoint whose experts fit free VRAM but not this budget compacts here. The default
/// constructor would have loaded it fully. That is intended, because the step reserve wins.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_evict_store_without_routed_budgeted<L, F>(
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &Arc<GgufWeights>,
    gguf_path: Option<&Path>,
    model_layers: &[Layer],
    dims: moe::Dims,
    join: ffn::Join,
    piece_rows: usize,
    kv_bytes_per_cell: u64,
    evict_cfg: MoeEvictConfig,
    step_floor_reserve_bytes: u64,
    load_non_routed: L,
    measure_probe_footprint: F,
) -> Result<
    (
        crate::family::project::cuda::CudaWeights,
        CompactedExpertStore,
    ),
    EngError,
>
where
    L: FnOnce(
        &std::rc::Rc<CudaContext>,
    ) -> Result<crate::family::project::cuda::CudaWeights, EngError>,
    F: FnOnce(&crate::family::project::cuda::CudaWeights) -> Result<u64, EngError>,
{
    let loaded = load_non_routed(ctx)?;
    let (layer_expert_bytes, routed_total_bytes, _has_non_spillable) =
        routed_layer_expert_bytes(gguf, model_layers, dims)?;
    let free_after = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
    let probe_footprint = measure_probe_footprint(&loaded)?;
    let staging_reserve = evict_cfg.staging_reserve_bytes;
    let (keep_free, vram_budget) = budgeted_startup_budget(
        free_after,
        step_floor_reserve_bytes,
        probe_footprint,
        staging_reserve,
    );
    let planned = crate::family::mem::moe_evict::plan_initial_compacted_slots(
        &layer_expert_bytes,
        dims.experts,
        dims.used,
        dims.used + 1,
        vram_budget,
    )?;
    let layer_count = planned.len();
    let mut slots_per_layer = planned.first().copied().unwrap_or(0);
    let per_slot_total: u64 = layer_expert_bytes.iter().copied().sum();
    let mut evict_cfg = evict_cfg;
    if evict_cfg.use_mailbox {
        eprintln!(
            "expert_store: budgeted compacted startup enables FIFI_MOE_EVICT_MAILBOX=1 (host CPU cold tier)"
        );
    }
    evict_cfg.enabled = true;
    for attempt in 1..=BUDGETED_STARTUP_ATTEMPTS {
        let mut opts = env_compacted_store_options(Some(vec![slots_per_layer; layer_count]))?;
        opts.compacted_overlap = false;
        opts.pinned_host_cache = false;
        let raw_stage_pool = opts.raw_stage_pool;
        let store = CompactedExpertStore::from_gguf_with_options(
            ctx,
            Arc::clone(gguf),
            gguf_path,
            model_layers,
            dims,
            join,
            piece_rows,
            kv_bytes_per_cell,
            evict_cfg,
            opts,
        )?;
        let free_after_store = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
        eprintln!(
            "expert_store: budgeted compacted startup attempt {attempt} ({slots_per_layer}/{} slots/layer across {layer_count} layers, raw_stage_pool={raw_stage_pool}, routed_total={routed_total_bytes} B, free_after_dense={free_after} B, budget={vram_budget} B, free_after_store={free_after_store} B, step_floor={step_floor_reserve_bytes} B, probe_footprint={probe_footprint} B, keep_free={keep_free} B, staging_reserve={staging_reserve} B)",
            dims.experts
        );
        // The store allocated its staging itself, so only the step floor and the planning probe's
        // footprint must still be free.
        if free_after_store >= keep_free {
            return Ok((loaded, store));
        }
        // The store's staging and metadata bytes sit outside the slot plan, so shrink by the
        // measured shortfall and open again.
        let Some(next) = next_slot_count(
            slots_per_layer,
            keep_free - free_after_store,
            per_slot_total,
            dims.used,
        ) else {
            return Err(EngError::MemoryPlan(format!(
                "expert_store: budgeted compacted startup cannot keep {keep_free} B free for the step reserve and the planning probe at {slots_per_layer} slots/layer (top_k {})",
                dims.used
            )));
        };
        drop(store);
        slots_per_layer = next;
    }
    Err(EngError::MemoryPlan(format!(
        "expert_store: budgeted compacted startup did not leave {keep_free} B free after {BUDGETED_STARTUP_ATTEMPTS} attempts"
    )))
}

/// The slot count for the next budgeted-startup attempt.
/// `None` means that the shrink would leave no more slots than `top_k`.
/// The startup must then give up.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn next_slot_count(
    slots_per_layer: usize,
    shortfall: u64,
    per_slot_total: u64,
    top_k: usize,
) -> Option<usize> {
    let reduction = shortfall.div_ceil(per_slot_total.max(1)).max(1) as usize;
    let next = slots_per_layer.saturating_sub(reduction);
    (next > top_k).then_some(next)
}

/// The retry loop, the acceptance check and the probe measurement need a real store open or a
/// device, so device runs cover them. The pure arithmetic they rest on is covered here.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod budgeted_startup_tests {
    use super::{budgeted_startup_budget, next_slot_count};

    #[test]
    fn a_shortfall_shrinks_by_whole_slots_and_rounds_up() {
        // One slot per layer across every layer costs 300 B.
        // A 300 B shortfall costs exactly one slot.
        assert_eq!(next_slot_count(30, 300, 300, 2), Some(29));
        // A 301 B shortfall rounds up to two slots.
        assert_eq!(next_slot_count(30, 301, 300, 2), Some(28));
        // Any shortfall costs at least one slot, even a sub-slot one.
        assert_eq!(next_slot_count(30, 1, 300, 2), Some(29));
    }

    #[test]
    fn a_shrink_to_top_k_or_below_gives_up() {
        // 601 B costs three whole slots, so the count saturates at zero, which is not above
        // top_k 2.
        assert_eq!(next_slot_count(3, 601, 300, 2), None);
        // Two slots left, exactly top_k, also gives up: the pool must exceed top_k.
        assert_eq!(next_slot_count(3, 300, 300, 2), None);
        // A shortfall larger than the whole bank saturates at zero and gives up.
        assert_eq!(next_slot_count(30, 10_000, 300, 2), None);
    }

    #[test]
    fn the_budget_keeps_the_floor_the_probe_and_the_staging_reserve() {
        // 1000 B free after the dense weights; a 100 B step floor, a 30 B probe, 70 B of staging.
        let (keep_free, vram_budget) = budgeted_startup_budget(1000, 100, 30, 70);
        assert_eq!(keep_free, 130);
        assert_eq!(vram_budget, 800);
    }

    #[test]
    fn a_reserve_larger_than_free_memory_yields_an_empty_budget() {
        // The hot bank gets no bytes rather than an underflow.
        let (keep_free, vram_budget) = budgeted_startup_budget(150, 100, 30, 70);
        assert_eq!(keep_free, 130);
        assert_eq!(vram_budget, 0);
    }

    #[test]
    fn a_reserve_at_the_u64_ceiling_saturates_instead_of_wrapping() {
        let (keep_free, vram_budget) = budgeted_startup_budget(u64::MAX, u64::MAX - 10, 20, 30);
        assert_eq!(keep_free, u64::MAX);
        assert_eq!(vram_budget, 0);
    }
}

/// Inputs for [`load_planned_native_dense_or_compacted_store`].
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct DirectCompactedOpenSpec<'a> {
    pub(crate) label: &'static str,
    pub(crate) gguf_path: &'a Path,
    pub(crate) layers: &'a [Layer],
    pub(crate) loader_names: &'a [String],
    pub(crate) dense_list: &'a [String],
    pub(crate) fuses: &'a [crate::weights::query_gate::GateFuse],
    pub(crate) dims: moe::Dims,
    pub(crate) join: ffn::Join,
    pub(crate) piece_rows: usize,
    pub(crate) keep_free: u64,
    pub(crate) override_bytes: u64,
    pub(crate) step_floor_reserve_bytes: u64,
    pub(crate) kv_bytes_per_cell: u64,
    pub(crate) override_env_vars: &'a [&'a str],
}

/// Computes per-layer expert byte sizes, total routed bytes, and spillover eligibility for all
/// routed expert stacks.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn routed_layer_expert_bytes(
    gguf: &GgufWeights,
    layers: &[Layer],
    dims: moe::Dims,
) -> Result<(Vec<u64>, u64, bool), EngError> {
    let entries = routed_visit_entries(layers).1;
    let mut layer_expert_bytes = Vec::with_capacity(entries.len());
    let mut total_routed_bytes = 0u64;
    let mut has_non_spillable = false;
    for [gate_name, up_name, down_name] in entries {
        let gate_t = gguf
            .header()
            .tensor(&gate_name)
            .ok_or_else(|| EngError::Checkpoint(format!("expert_store: missing {gate_name}")))?;
        let up_t = gguf
            .header()
            .tensor(&up_name)
            .ok_or_else(|| EngError::Checkpoint(format!("expert_store: missing {up_name}")))?;
        let down_t = gguf
            .header()
            .tensor(&down_name)
            .ok_or_else(|| EngError::Checkpoint(format!("expert_store: missing {down_name}")))?;
        let quant = [gate_t.ggml_type(), up_t.ggml_type(), down_t.ggml_type()];
        if quant.iter().any(|ty| !ty.is_host_mapped_expert_quant()) {
            has_non_spillable = true;
        }
        let geom = ExpertBankGeometry {
            hidden: dims.hidden,
            inter: dims.inner,
            top_k: dims.used,
            quant,
        };
        let [s0, s1, s2] = geom.slice_bytes()?;
        let per_expert = (s0 as u64)
            .checked_add(s1 as u64)
            .and_then(|v| v.checked_add(s2 as u64))
            .ok_or_else(|| {
                EngError::MemoryPlan("expert_store: routed expert byte size overflows".into())
            })?;
        let layer_total = per_expert.checked_mul(dims.experts as u64).ok_or_else(|| {
            EngError::MemoryPlan("expert_store: routed layer byte total overflows".into())
        })?;
        total_routed_bytes = total_routed_bytes.checked_add(layer_total).ok_or_else(|| {
            EngError::MemoryPlan("expert_store: routed model byte total overflows".into())
        })?;
        layer_expert_bytes.push(per_expert);
    }
    Ok((layer_expert_bytes, total_routed_bytes, has_non_spillable))
}

/// Loads native weights on the dense path for VRAM-fitting or host-spillable routed stacks.
/// Opens a direct-to-compacted [`CompactedExpertStore`] with `RawStagePool` for overflowing
/// non-spillable routed stacks.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn load_planned_native_dense_or_compacted_store(
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &Arc<GgufWeights>,
    spec: &DirectCompactedOpenSpec<'_>,
    stage_and_merge_raw: impl FnOnce(
        &mut crate::family::project::cuda::CudaWeights,
    ) -> Result<(), EngError>,
) -> Result<
    (
        crate::family::project::cuda::CudaWeights,
        Option<CompactedExpertStore>,
    ),
    EngError,
> {
    let routed_stacks = routed_stack_set(spec.layers);
    let non_routed_names: Vec<String> = spec
        .loader_names
        .iter()
        .filter(|name| !routed_stacks.contains(name.as_str()))
        .cloned()
        .collect();
    let non_routed_dense: Vec<String> = spec
        .dense_list
        .iter()
        .filter(|name| !routed_stacks.contains(name.as_str()))
        .cloned()
        .collect();
    let name_refs: Vec<&str> = non_routed_names.iter().map(String::as_str).collect();
    let dense_refs: Vec<&str> = non_routed_dense.iter().map(String::as_str).collect();
    let non_routed_bytes =
        crate::family::project::cuda::planned_native_sizes(gguf, &name_refs, &dense_refs, &[])?
            .into_iter()
            .fold(0u64, |acc, (_, bytes)| acc.saturating_add(bytes));
    let (layer_expert_bytes, routed_total_bytes, has_non_spillable) =
        routed_layer_expert_bytes(gguf, spec.layers, spec.dims)?;
    let mut evict_cfg = MoeEvictConfig::from_env()?;
    let free_before = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
    let (reserve, routing_reserve) = direct_compacted_routing_reserves(
        spec.keep_free,
        spec.override_bytes,
        spec.step_floor_reserve_bytes,
        evict_cfg.staging_reserve_bytes,
    );
    let all_name_refs: Vec<&str> = spec.loader_names.iter().map(String::as_str).collect();
    let all_dense_refs: Vec<&str> = spec.dense_list.iter().map(String::as_str).collect();
    let spill_fits_host = match plan_device_routed_spill(
        spec.label,
        ctx,
        gguf,
        Some(spec.layers),
        &all_name_refs,
        &all_dense_refs,
        &[],
        routing_reserve,
        spec.override_env_vars,
    ) {
        Ok(_) => true,
        Err(EngError::MemoryPlan(_)) => false,
        Err(other) => return Err(other),
    };
    let use_compacted = should_use_direct_compacted_store(
        free_before,
        routing_reserve,
        non_routed_bytes,
        routed_total_bytes,
        has_non_spillable || !spill_fits_host,
        evict_cfg.enable_override == Some(true),
    );
    if !use_compacted {
        let (mut loaded, _spill_plan) = load_planned_native_dense(
            spec.label,
            ctx,
            gguf,
            spec.layers,
            spec.loader_names,
            spec.dense_list,
            spec.fuses,
            routing_reserve,
            spec.override_env_vars,
        )?;
        stage_and_merge_raw(&mut loaded)?;
        return Ok((loaded, None));
    }
    if evict_cfg.explicitly_disabled {
        return Err(EngError::MemoryPlan(format!(
            "{}: routed experts ({routed_total_bytes} B) exceed free VRAM ({free_before} B) and FIFI_MOE_EVICT=0 blocks direct compacted startup",
            spec.label
        )));
    }
    let (mut loaded, _spill_plan) = load_planned_native_dense(
        spec.label,
        ctx,
        gguf,
        spec.layers,
        &non_routed_names,
        &non_routed_dense,
        spec.fuses,
        reserve,
        spec.override_env_vars,
    )?;
    stage_and_merge_raw(&mut loaded)?;
    let free_after = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
    let step_reserve = spec
        .step_floor_reserve_bytes
        .saturating_add(evict_cfg.staging_reserve_bytes);
    let vram_budget = free_after.saturating_sub(step_reserve);
    let slots = crate::family::mem::moe_evict::plan_initial_compacted_slots(
        &layer_expert_bytes,
        spec.dims.experts,
        spec.dims.used,
        spec.dims.used + 1,
        vram_budget,
    )?;
    if evict_cfg.use_mailbox {
        eprintln!(
            "{}: direct-compacted startup enables FIFI_MOE_EVICT_MAILBOX=1 (host CPU cold tier)",
            spec.label
        );
    }
    evict_cfg.enabled = true;
    let first_slots = slots.first().copied().unwrap_or(0);
    let layer_count = slots.len();
    let store = CompactedExpertStore::from_gguf_with_options(
        ctx,
        Arc::clone(gguf),
        Some(spec.gguf_path),
        spec.layers,
        spec.dims,
        spec.join,
        spec.piece_rows,
        spec.kv_bytes_per_cell,
        evict_cfg,
        CompactedStoreOptions {
            raw_stage_pool: true,
            compacted_overlap: false,
            pinned_host_cache: false,
            vmm: VmmSwitchConfig::disabled(),
            vmm_ledger: None,
            initial_slots: Some(slots),
        },
    )?;
    let free_after_store = ctx
        .memory_info()
        .ok()
        .and_then(|i| u64::try_from(i.free).ok())
        .unwrap_or(0);
    eprintln!(
        "{}: direct-compacted expert store opened ({first_slots}/{} slots/layer across {layer_count} layers, raw_stage_pool=true, routed_total={routed_total_bytes} B, vram_budget={vram_budget} B, free_after_store={free_after_store} B)",
        spec.label, spec.dims.experts
    );
    Ok((loaded, Some(store)))
}

// Test probe: the execution-path tags this thread emitted, in call order (the
// `moe::take_dispatch_notes` pattern), so a device test can check each tag against the path
// the store's counters prove ran.
#[cfg(test)]
thread_local! {
    static PATH_NOTES: std::cell::RefCell<Vec<(moe::ExpertExecPath, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Takes the execution-path tags this thread recorded since the last take, in call order.
#[cfg(test)]
pub(crate) fn take_path_notes() -> Vec<(moe::ExpertExecPath, usize)> {
    PATH_NOTES.with_borrow_mut(std::mem::take)
}

pub(crate) struct ShardMappings {
    pub(crate) single: Option<Arc<dyn MappedRegion>>,
    pub(crate) shards: Vec<Arc<dyn MappedRegion>>,
}

/// Opens read-only file mappings for single-file and split multi-shard GGUF checkpoints for a
/// provided `gguf_path`. On a single-file GGUF, both returned handles share one [`MappedFile`]
/// allocation. On a split GGUF, `single` stays `None` (keeping `mapped_slice` on `pread`). `shards`
/// either maps every shard or stays empty on any error.
pub(crate) fn open_shard_regions(gguf: &GgufWeights, gguf_path: Option<&Path>) -> ShardMappings {
    let empty = ShardMappings {
        single: None,
        shards: Vec::new(),
    };
    let Some(primary_path) = gguf_path else {
        return empty;
    };
    if !gguf.is_split() {
        return match MappedFile::open(primary_path, gguf.header().file_len()) {
            Ok(mapped) => {
                let arc: Arc<dyn MappedRegion> = Arc::new(mapped);
                ShardMappings {
                    single: Some(Arc::clone(&arc)),
                    shards: vec![arc],
                }
            }
            Err(err) => {
                eprintln!("expert_store: read-only mmap unavailable ({err}); using pread fallback");
                empty
            }
        };
    }
    if gguf.has_host_backing() {
        return empty;
    }
    let paths = gguf.paths();
    let lens = gguf.shard_lens();
    if paths.is_empty() || paths.len() != lens.len() {
        eprintln!(
            "expert_store: split shard metadata mismatch (paths={}, lens={}); using pread fallback",
            paths.len(),
            lens.len()
        );
        return empty;
    }
    let mut regions = Vec::with_capacity(paths.len());
    for (shard, (path, &len)) in paths.iter().zip(lens).enumerate() {
        match MappedFile::open(path, len) {
            Ok(mapped) => regions.push(Arc::new(mapped) as Arc<dyn MappedRegion>),
            Err(err) => {
                eprintln!(
                    "expert_store: read-only mmap unavailable for shard {}/{}: {err}; using pread fallback",
                    shard + 1,
                    paths.len()
                );
                return empty;
            }
        }
    }
    ShardMappings {
        single: None,
        shards: regions,
    }
}

impl CompactedExpertStore {
    /// Uploads all routed expert stacks from `gguf` into [`LayerResidency::Full`] and arms the
    /// cost-bounded [`MoeEvictController`]. Allocates zero cold-staging banks and spawns zero
    /// background threads until an eviction actually commits.
    ///
    /// Startup sizes the store itself, so only the device tests open it through this constructor.
    /// Like [`Self::from_gguf_with_join`], it joins gate and up with Swiglu and reserves no step
    /// floor.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_gguf(
        ctx: &CudaContext,
        gguf: Arc<GgufWeights>,
        gguf_path: Option<&Path>,
        model_layers: &[Layer],
        dims: moe::Dims,
        max_rows: usize,
        kv_bytes_per_cell: u64,
        cfg: MoeEvictConfig,
    ) -> Result<Self, EngError> {
        Self::from_gguf_with_join(
            ctx,
            gguf,
            gguf_path,
            model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            kv_bytes_per_cell,
            cfg,
        )
    }

    /// Uploads the routed expert stacks, configuring the routed-expert gate/up activation join
    /// so CPU mailbox cold misses match GPU execution.
    ///
    /// It reserves no step floor and uploads every expert, so only the device tests open it.
    /// The budgeted card loads open their store through [`open_evict_store_without_routed_budgeted`]
    /// or through [`open_evict_store_without_routed_budgeted_swiglu`]. Raon-1 uses the first.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_gguf_with_join(
        ctx: &CudaContext,
        gguf: Arc<GgufWeights>,
        gguf_path: Option<&Path>,
        model_layers: &[Layer],
        dims: moe::Dims,
        join: ffn::Join,
        max_rows: usize,
        kv_bytes_per_cell: u64,
        cfg: MoeEvictConfig,
    ) -> Result<Self, EngError> {
        let opts = env_compacted_store_options(None)?;
        Self::from_gguf_with_options(
            ctx,
            gguf,
            gguf_path,
            model_layers,
            dims,
            join,
            max_rows,
            kv_bytes_per_cell,
            cfg,
            opts,
        )
    }

    /// Uploads the routed expert stacks with explicit [`CompactedStoreOptions`], without reading
    /// process environment variables. The startup openers and the tests open the store here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_gguf_with_options(
        ctx: &CudaContext,
        gguf: Arc<GgufWeights>,
        gguf_path: Option<&Path>,
        model_layers: &[Layer],
        dims: moe::Dims,
        join: ffn::Join,
        max_rows: usize,
        kv_bytes_per_cell: u64,
        cfg: MoeEvictConfig,
        opts: CompactedStoreOptions,
    ) -> Result<Self, EngError> {
        cfg.validate()?;
        if !(1..=MAX_COLD_STAGE_SLOTS).contains(&dims.used) || dims.used > dims.experts {
            return Err(EngError::BadRequest(format!(
                "expert_store: unsupported route width {} for {} experts (cold staging limit {MAX_COLD_STAGE_SLOTS})",
                dims.used, dims.experts
            )));
        }
        let activation = match join {
            ffn::Join::Swiglu => ExpertActivation::Swiglu,
            ffn::Join::Situ { beta, linear_beta } => ExpertActivation::Situ { beta, linear_beta },
            ffn::Join::ClampedRelu2 { clamp } => {
                if !clamp.is_finite() {
                    return Err(EngError::BadRequest(
                        "expert_store: ClampedRelu2 clamp must be finite".into(),
                    ));
                }
                ExpertActivation::ClampedRelu2 { clamp }
            }
            ffn::Join::GeluTanh => {
                return Err(EngError::BadRequest(
                    "the expert store has no GELU-tanh expert activation".to_owned(),
                ));
            }
        };
        let visit_entries = routed_visit_entries(model_layers).1;
        let resolved_slots = validate_initial_slots(
            opts.initial_slots.as_deref(),
            visit_entries.len(),
            dims,
            cfg.enabled,
        )?;
        let (vmm_backed, vmm_ledger_init, vmm_owner_id, vmm_granule_bytes) = if opts.vmm.enabled {
            let caps = ctx.probe_vmm();
            if caps.supported {
                let ledger = VmmAdmission::cuda(ctx, opts.vmm_ledger)?.ledger;
                let owner_id =
                    ledger.register_owner(ResourceOwnerKind::ExpertPool, "compacted_expert_store");
                tracing::info!(
                    operation = "expert_vmm_config",
                    switch = "FIFI_CUDA_VMM",
                    mode = "vmm_in_place",
                    bytes = caps.recommended_granularity,
                    outcome = "enabled",
                    "stock-driver CUDA VMM elastic expert backing enabled for CompactedExpertStore"
                );
                (
                    true,
                    Some(ledger),
                    Some(owner_id),
                    caps.recommended_granularity as u64,
                )
            } else {
                tracing::info!(
                    operation = "expert_vmm_config",
                    switch = "FIFI_CUDA_VMM",
                    mode = "conventional_fallback",
                    reason = caps.refusal.map_or("device_unsupported", |r| r.as_str()),
                    outcome = "fallback",
                    "CUDA VMM unavailable for CompactedExpertStore; retaining conventional expert backing"
                );
                (false, None, None, 0u64)
            }
        } else {
            (false, None, None, 0u64)
        };
        let vmm_hooks = vmm_ledger_init
            .as_ref()
            .zip(vmm_owner_id)
            .map(|(ledger, owner)| ledger.device_vmm_hooks(owner, ResourceCategory::ExpertWeights));
        let mut layers = Vec::new();
        let mut layer_expert_bytes = Vec::new();
        let mut widest_expert_bytes = 0u64;
        for (layer_idx, [gate_name, up_name, down_name]) in visit_entries.into_iter().enumerate() {
            let gate_t = gguf.header().tensor(&gate_name).ok_or_else(|| {
                EngError::Checkpoint(format!("expert_store: missing {gate_name}"))
            })?;
            let up_t = gguf
                .header()
                .tensor(&up_name)
                .ok_or_else(|| EngError::Checkpoint(format!("expert_store: missing {up_name}")))?;
            let down_t = gguf.header().tensor(&down_name).ok_or_else(|| {
                EngError::Checkpoint(format!("expert_store: missing {down_name}"))
            })?;
            let quant = [gate_t.ggml_type(), up_t.ggml_type(), down_t.ggml_type()];
            let geometry = ExpertBankGeometry {
                hidden: dims.hidden,
                inter: dims.inner,
                top_k: dims.used,
                quant,
            };
            let slice_bytes = geometry.slice_bytes()?;
            let names = [gate_name.clone(), up_name.clone(), down_name.clone()];
            let slots = resolved_slots[layer_idx];
            let vmm_prefix =
                compacted_vmm_prefix_backing(vmm_hooks.as_ref(), slice_bytes, dims.experts)?;
            let residency = if slots < dims.experts {
                upload_initial_compacted_residency(
                    ctx,
                    &gguf,
                    &names,
                    geometry,
                    slice_bytes,
                    dims,
                    slots,
                    layer_idx,
                    vmm_prefix.as_ref(),
                )?
            } else if let Some(hooks) = &vmm_hooks {
                LayerResidency::Full([
                    upload_full_stack_vmm(
                        ctx,
                        &gguf,
                        &gate_name,
                        dims.inner,
                        dims.hidden,
                        dims.experts,
                        hooks.clone(),
                    )?,
                    upload_full_stack_vmm(
                        ctx,
                        &gguf,
                        &up_name,
                        dims.inner,
                        dims.hidden,
                        dims.experts,
                        hooks.clone(),
                    )?,
                    upload_full_stack_vmm(
                        ctx,
                        &gguf,
                        &down_name,
                        dims.hidden,
                        dims.inner,
                        dims.experts,
                        hooks.clone(),
                    )?,
                ])
            } else {
                LayerResidency::Full([
                    upload_full_stack(
                        ctx,
                        &gguf,
                        &gate_name,
                        dims.inner,
                        dims.hidden,
                        dims.experts,
                    )?,
                    upload_full_stack(ctx, &gguf, &up_name, dims.inner, dims.hidden, dims.experts)?,
                    upload_full_stack(
                        ctx,
                        &gguf,
                        &down_name,
                        dims.hidden,
                        dims.inner,
                        dims.experts,
                    )?,
                ])
            };
            let single_file = gguf.files().len() == 1;
            let file_abs_offsets = if single_file {
                [
                    Some(gate_t.abs_offset()),
                    Some(up_t.abs_offset()),
                    Some(down_t.abs_offset()),
                ]
            } else {
                [None, None, None]
            };
            let entry = LayerEntry {
                routed_idx: layer_idx,
                names,
                file_abs_offsets,
                geometry,
                slice_bytes,
                n_experts: dims.experts,
                residency,
            };
            let e_bytes = entry.expert_bytes();
            widest_expert_bytes = widest_expert_bytes.max(e_bytes);
            layer_expert_bytes.push(e_bytes);
            layers.push(entry);
        }
        if layers.is_empty() {
            return Err(EngError::BadRequest(
                "expert_store: model has no routed MoE layers".into(),
            ));
        }

        let mean_expert_bytes =
            (layer_expert_bytes.iter().copied().sum::<u64>() / layers.len() as u64).max(1);
        let geom = MoeHeatGeometry::with_default_granule(
            layers.len(),
            dims.experts,
            dims.used,
            mean_expert_bytes,
            kv_bytes_per_cell.max(1),
        );
        let layer_record_bytes: Vec<usize> = layer_expert_bytes
            .iter()
            .map(|&b| usize::try_from(b).unwrap_or(0))
            .collect();
        let mut controller =
            MoeEvictController::with_cuda_context(ctx, geom, cfg, layer_expert_bytes)?;
        let compacted_layers = layers.iter().filter(|l| l.is_compacted()).count();
        if compacted_layers > 0 {
            controller.seed_initial_compacted(&resolved_slots)?;
        }
        let pinned_host_cache = if opts.pinned_host_cache {
            Some(PinnedHostExpertCache::from_host_facts(
                &layer_record_bytes,
                dims.experts,
            ))
        } else {
            None
        };

        // Size cold staging cap so staging banks stay inside `staging_reserve_bytes` while
        // staying >= top_k. `RawStagePool` shares one double-buffered bank pair across all
        // distinct quant triples; split staging allocates one pair per distinct triple.
        let mut distinct_quants: Vec<[GgufType; 3]> = Vec::new();
        for layer in &layers {
            if !distinct_quants.contains(&layer.geometry.quant) {
                distinct_quants.push(layer.geometry.quant);
            }
        }
        let cold_cap = cold_stage_cap(
            cfg.staging_reserve_bytes,
            distinct_quants.len(),
            widest_expert_bytes,
            dims.used,
            opts.raw_stage_pool,
        );
        let scratch = EvictScratch::new(ctx, dims, max_rows, cold_cap)?;

        // Open read-only file mappings for fast zero-syscall cold staging & Mailbox CPU serving
        // across single-file and split multi-shard GGUFs. Falls back cleanly to `read_range`.
        let ShardMappings {
            single: region,
            shards: shard_regions,
        } = open_shard_regions(&gguf, gguf_path);

        if opts.raw_stage_pool {
            tracing::info!(
                operation = "raw_stage_pool_config",
                switch = "FIFI_EXPERT_RAW_STAGE_POOL",
                mode = "raw_stage_pool",
                count = layers.len(),
                slots = cold_cap,
                outcome = "enabled",
                "RawStagePool variable-stride cold staging enabled over LayerBlockTable"
            );
        }

        let mut store = Self {
            mailbox_server: None,
            mailbox: None,
            cold_stages: RefCell::new(Vec::new()),
            raw_pool: RefCell::new(None),
            copy_stream: RefCell::new(None),
            cold_cap,
            layers,
            dims,
            activation,
            max_rows,
            scratch,
            raw_stage_pool: opts.raw_stage_pool,
            compacted_overlap: opts.compacted_overlap,
            pinned_host_cache: RefCell::new(pinned_host_cache),
            pinned_host_expert_bytes_cached: Cell::new(0),
            cassette_overrides: RefCell::new(BTreeMap::new()),
            coalescer: RefCell::new(RouteCoalescer::default()),
            stage_telemetry: Cell::new(StagePoolTelemetry::default()),
            controller: RefCell::new(controller),
            gguf,
            region,
            shard_regions,
            mailbox_armed: Cell::new(false),
            last_mailbox_seq: Cell::new(0),
            slot_row_sync_failed: Cell::new(false),
            swap_backing_unusable: Cell::new(false),
            adaptive_policy: cfg.policy != MoeEvictPolicy::Static,
            async_cold_staging: cfg.async_cold_staging,
            low_vram_shrink: cfg.low_vram_shrink,
            compacted_layers,
            runtime_active_sessions: Cell::new(1),
            window_sessions: Cell::new(1),
            runtime_kv_pressure: Cell::new(0.0),
            swap_readers_done: RefCell::new(None),
            swap_ready: RefCell::new(None),
            swap_calib: RefCell::new(None),
            transfer_uploader: RefCell::new(None),
            transfer_pinned: RefCell::new(None),
            transfer_host_buf: RefCell::new(Vec::new()),
            transfer_host_buf_capacity_bytes: Cell::new(0),
            ledger_owner_id: Cell::new(vmm_ledger_init.as_ref().map(|l| {
                l.register_owner(
                    ResourceOwnerKind::ExpertPool,
                    "compacted_expert_store_overlay",
                )
            })),
            ledger: RefCell::new(vmm_ledger_init),
            vmm_backed,
            vmm_granule_bytes,
            vmm_in_place_compacts: Cell::new(0),
            vmm_in_place_restores: Cell::new(0),
            vmm_physical_bytes_reclaimed: Cell::new(0),
            vmm_physical_bytes_remapped: Cell::new(0),
            vmm_peak_temporary_vram_bytes: Cell::new(0),
            vmm_va_bases_stable_preserved: Cell::new(0),
            #[cfg(test)]
            test_host_facts: RefCell::new(None),
        };
        if store.compacted_layers > 0 {
            let compacted_quants: Vec<[GgufType; 3]> = store
                .layers
                .iter()
                .filter(|l| l.is_compacted())
                .map(|l| l.geometry.quant)
                .collect();
            store.ensure_cold_runtime(ctx, &compacted_quants)?;
            // Callers needing non-VMM shared ResourceLedger occupancy call bind_resource_ledger.
        }
        Ok(store)
    }

    /// Reports whether routed expert stacks use elastic stock-driver CUDA VMM backing.
    pub(crate) fn is_vmm_backed(&self) -> bool {
        self.vmm_backed
    }

    /// Reports whether any runtime MoE cassette override is active inside this store.
    pub(crate) fn has_cassette_overrides(&self) -> bool {
        !self.cassette_overrides.borrow().is_empty()
    }

    fn resident_cassette_slice(
        layer: &LayerEntry,
        which: usize,
        expert: usize,
    ) -> Result<Option<(&DeviceBuffer, usize)>, EngError> {
        let slice_bytes = layer.slice_bytes[which];
        match &layer.residency {
            LayerResidency::Full(stacks) => {
                let offset = expert.checked_mul(slice_bytes).ok_or_else(|| {
                    EngError::BadRequest("cassette expert offset overflows usize".into())
                })?;
                Ok(Some((stacks[which].buffer(), offset)))
            }
            LayerResidency::Compacted {
                bank, block_table, ..
            } => {
                let table = block_table.borrow();
                let b2s = table.block_to_slot().ok_or_else(|| {
                    EngError::BadRequest("expert_store: compacted table missing slot map".into())
                })?;
                let slot = b2s.get(expert).copied().unwrap_or(-1);
                if slot < 0 {
                    return Ok(None);
                }
                let offset = (slot as usize).checked_mul(slice_bytes).ok_or_else(|| {
                    EngError::BadRequest("cassette compacted slot offset overflows usize".into())
                })?;
                Ok(Some((bank_stack_buffer(bank, which)?, offset)))
            }
            LayerResidency::Empty => Err(EngError::BadRequest(format!(
                "cassette tensor {} is unavailable while layer {} is empty",
                layer.names[which], layer.routed_idx
            ))),
        }
    }

    fn lookup_cassette_target(
        &self,
        entry: &CassetteEntry,
    ) -> Result<Option<(usize, usize, usize)>, EngError> {
        let mut found: Option<(usize, usize)> = None;
        for (routed_idx, layer) in self.layers.iter().enumerate() {
            if let Some(which) = layer.names.iter().position(|name| name == &entry.tensor) {
                found = Some((routed_idx, which));
                break;
            }
        }
        let Some((routed_idx, which)) = found else {
            return Ok(None);
        };
        if self.vmm_backed {
            return Err(EngError::BadRequest(format!(
                "cassette tensor {} uses CUDA VMM backing in CompactedExpertStore; VMM cassette IO is not supported yet",
                entry.tensor
            )));
        }
        let layer = &self.layers[routed_idx];
        if matches!(layer.residency, LayerResidency::Empty) {
            return Err(EngError::BadRequest(format!(
                "cassette tensor {} is unavailable while layer {routed_idx} is empty",
                entry.tensor
            )));
        }
        if entry.slot >= layer.n_experts {
            return Err(EngError::BadRequest(format!(
                "cassette slice {}[{}] exceeds expert_count {}",
                entry.tensor, entry.slot, layer.n_experts
            )));
        }
        let expected_len = layer.slice_bytes[which];
        if entry.byte_len == 0 || entry.byte_len != expected_len {
            return Err(EngError::BadRequest(format!(
                "cassette slice {} byte_len {} does not match expert slice length {expected_len}",
                entry.tensor, entry.byte_len
            )));
        }
        let weight_type = layer.geometry.quant[which].name();
        if !weight_type.eq_ignore_ascii_case(&entry.tensor_type) {
            return Err(EngError::BadRequest(format!(
                "cassette tensor {} dtype mismatch: manifest says {}, engine holds {weight_type}",
                entry.tensor, entry.tensor_type
            )));
        }
        if let Some((buf, offset)) = Self::resident_cassette_slice(layer, which, entry.slot)? {
            if !matches!(
                buf.backing(),
                BufferBacking::Device | BufferBacking::HostMapped
            ) {
                return Err(EngError::BadRequest(format!(
                    "cassette slice IO over {} buffers is not supported yet for {}",
                    buf.backing().label(),
                    entry.tensor
                )));
            }
            let end = offset.checked_add(entry.byte_len).ok_or_else(|| {
                EngError::BadRequest("cassette resident slice end overflows".into())
            })?;
            if end > buf.bytes() {
                return Err(EngError::BadRequest(format!(
                    "cassette slice {}[{}] ({offset}..{end}) exceeds resident buffer length {}",
                    entry.tensor,
                    entry.slot,
                    buf.bytes()
                )));
            }
        }
        Ok(Some((routed_idx, which, entry.slot)))
    }

    /// Reads one expert slice managed by this store (override -> resident VRAM -> base backing).
    /// Returns `Ok(false)` for tensors outside this store.
    pub(crate) fn read_cassette_slice(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        entry: &CassetteEntry,
        out: &mut [u8],
        stream_synced: &mut bool,
    ) -> Result<bool, EngError> {
        let Some((routed_idx, which, expert)) = self.lookup_cassette_target(entry)? else {
            return Ok(false);
        };
        if out.len() != entry.byte_len {
            return Err(EngError::BadRequest(format!(
                "cassette read buffer length {} != slice length {}",
                out.len(),
                entry.byte_len
            )));
        }
        if let Some(patch) = self
            .cassette_overrides
            .borrow()
            .get(&(routed_idx, which, expert))
        {
            out.copy_from_slice(patch);
            return Ok(true);
        }
        let layer = &self.layers[routed_idx];
        if let Some((buf, offset)) = Self::resident_cassette_slice(layer, which, expert)? {
            stream.synchronize()?;
            *stream_synced = true;
            self.drain_cold_stages();
            ctx.download_range(buf.range(offset, entry.byte_len)?, out)?;
            return Ok(true);
        }
        let expert_u16 = u16::try_from(expert)
            .map_err(|_| EngError::BadRequest("cassette expert index overflows u16".into()))?;
        layer.read_slice_into(which, expert_u16, &self.gguf, self.region.as_ref(), out)?;
        Ok(true)
    }

    /// Writes one expert slice managed by this store while preserving eviction/cold-reload parity.
    /// Returns `Ok(false)` for tensors outside this store.
    pub(crate) fn write_cassette_slice(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        entry: &CassetteEntry,
        data: &[u8],
    ) -> Result<bool, EngError> {
        let Some((routed_idx, which, expert)) = self.lookup_cassette_target(entry)? else {
            return Ok(false);
        };
        if data.len() != entry.byte_len {
            return Err(EngError::BadRequest(format!(
                "cassette write buffer length {} != slice length {}",
                data.len(),
                entry.byte_len
            )));
        }
        let expert_u16 = u16::try_from(expert)
            .map_err(|_| EngError::BadRequest("cassette expert index overflows u16".into()))?;
        let expert_u32 = u32::try_from(expert)
            .map_err(|_| EngError::BadRequest("cassette expert index overflows u32".into()))?;
        let layer = &self.layers[routed_idx];
        // Read base bytes before mutating VRAM, host cache, or overrides so I/O failures fail clean.
        let mut base_buf = vec![0u8; entry.byte_len];
        layer.read_slice_into(
            which,
            expert_u16,
            &self.gguf,
            self.region.as_ref(),
            &mut base_buf,
        )?;
        stream.synchronize()?;
        self.drain_cold_stages();
        if let Some(cache) = self.pinned_host_cache.borrow_mut().as_mut() {
            cache.invalidate_expert(routed_idx, expert_u32);
        }
        if let Some((buf, offset)) = Self::resident_cassette_slice(layer, which, expert)? {
            ctx.upload_at(buf, offset, data)?;
        }
        let mut overrides = self.cassette_overrides.borrow_mut();
        if base_buf.as_slice() == data {
            overrides.remove(&(routed_idx, which, expert));
        } else {
            overrides.insert((routed_idx, which, expert), data.to_vec());
        }
        Ok(true)
    }

    /// Point-in-time telemetry snapshot of VMM expert backing, physical granules, and in-place
    /// migration counters.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn vmm_telemetry(&self) -> ExpertVmmTelemetry {
        let mut t = ExpertVmmTelemetry {
            vmm_backed: self.vmm_backed,
            granule_bytes: self.vmm_granule_bytes,
            in_place_compacts: self.vmm_in_place_compacts.get(),
            in_place_restores: self.vmm_in_place_restores.get(),
            physical_bytes_reclaimed: self.vmm_physical_bytes_reclaimed.get(),
            physical_bytes_remapped: self.vmm_physical_bytes_remapped.get(),
            peak_temporary_vram_bytes: self.vmm_peak_temporary_vram_bytes.get(),
            va_bases_stable_preserved: self.vmm_va_bases_stable_preserved.get(),
            ..ExpertVmmTelemetry::default()
        };
        for layer in &self.layers {
            if let Some([g, u, d]) = layer.stacks()
                && let (Some(vg), Some(vu), Some(vd)) = (g.vmm(), u.vmm(), d.vmm())
            {
                t.vmm_backed_layers += 1;
                for v in [vg, vu, vd] {
                    let a = v.accounting();
                    t.reserved_va_bytes = t.reserved_va_bytes.saturating_add(a.reserved_va_bytes);
                    t.mapped_physical_bytes = t
                        .mapped_physical_bytes
                        .saturating_add(a.published_physical_bytes);
                    t.occupied_logical_bytes =
                        t.occupied_logical_bytes.saturating_add(a.occupied_bytes);
                    t.quarantined_bytes = t.quarantined_bytes.saturating_add(a.quarantined_bytes);
                }
            }
        }
        t.stranded_granule_bytes = t
            .mapped_physical_bytes
            .saturating_sub(t.occupied_logical_bytes);
        t
    }

    #[cfg(test)]
    pub(crate) fn layer_va_bases(&self, layer_idx: usize) -> Option<[u64; 3]> {
        self.layers.get(layer_idx).and_then(LayerEntry::va_bases)
    }

    #[cfg(test)]
    pub(crate) fn layer_vmm_backing_generations(&self, layer_idx: usize) -> Option<[u64; 3]> {
        self.layers
            .get(layer_idx)
            .and_then(LayerEntry::vmm_backing_generations)
    }

    #[cfg(test)]
    pub(crate) fn layer_vmm_pending_fences(&self, layer_idx: usize) -> Option<[usize; 3]> {
        let stacks = self.layers.get(layer_idx)?.stacks()?;
        Some([
            stacks[0].vmm()?.pending_fence_count(),
            stacks[1].vmm()?.pending_fence_count(),
            stacks[2].vmm()?.pending_fence_count(),
        ])
    }

    /// Records reusable per-stream VMM reader completion fences across every VMM-backed expert
    /// stack after a captured CUDA Graph launches or replays on `stream`. It is a no-op for
    /// conventional allocations.
    ///
    /// Prevents asynchronous `DeviceVmmBuffer` unmap or teardown from releasing physical backing
    /// while a captured graph is still executing on `stream`.
    pub(crate) fn record_vmm_graph_replay_fences(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        if !self.vmm_backed {
            return Ok(());
        }
        for layer in &self.layers {
            if let Some(stacks) = layer.stacks() {
                for w in stacks {
                    let lease = w.acquire_active_vmm_lease()?;
                    w.finish_vmm_lease(ctx, stream, lease)?;
                }
            }
        }
        Ok(())
    }

    /// Shared CUDA Graph replay VMM fence helper covering optional `StepCowPool`, optional
    /// `CompactedExpertStore`, and `State` global F16 planes on `stream`.
    pub(crate) fn fence_step_vmm(
        ctx: &CudaContext,
        stream: &DeviceStream,
        cow_pool: Option<&crate::family::step::cow_kv::StepCowPool>,
        expert_store: Option<&Self>,
        state: &crate::family::step::state::State,
    ) -> Result<(), EngError> {
        if let Some(pool) = cow_pool {
            pool.record_graph_replay_fences(ctx, stream)?;
        }
        if let Some(s) = expert_store {
            s.record_vmm_graph_replay_fences(ctx, stream)?;
        }
        state.record_vmm_f16_graph_replay_fences(ctx, stream)
    }

    pub(crate) fn routed_layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn set_runtime_context(&self, active_sessions: usize, kv_pressure_ratio: f64) {
        self.runtime_active_sessions.set(active_sessions.max(1));
        let p = if kv_pressure_ratio.is_finite() {
            kv_pressure_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.runtime_kv_pressure.set(p);
    }

    /// Attaches the device's shared [`SharedResourceCost`] handle to the inner
    /// [`MoeEvictController`] so expert PCIe/NVMe calibration and storage degradation
    /// coordinate with `HostStoreDisk` and `SessionParkStore`.
    pub(crate) fn attach_shared_cost(
        &self,
        shared: Arc<crate::family::mem::resource_cost::SharedResourceCost>,
    ) {
        self.controller.borrow_mut().attach_shared_cost(shared);
    }

    pub(crate) fn note_window_sessions(&self, batch_seqs: usize) {
        self.window_sessions.set(batch_seqs.max(1));
    }

    fn rebalance_context(&self, is_prefill: bool, ctrl: &MoeEvictController) -> RebalanceContext {
        let active_sessions = self
            .runtime_active_sessions
            .get()
            .max(self.window_sessions.get())
            .max(1);
        RebalanceContext::from_runtime(
            is_prefill,
            active_sessions,
            self.async_cold_staging,
            ctrl.observed_backing_is_nvme(),
            ctrl.is_storage_degraded(),
            self.runtime_kv_pressure.get(),
        )
    }

    pub(crate) fn mean_expert_bytes(&self) -> u64 {
        if self.layers.is_empty() {
            return 1;
        }
        let sum: u64 = self.layers.iter().map(LayerEntry::expert_bytes).sum();
        (sum / self.layers.len() as u64).max(1)
    }

    pub(crate) fn any_compacted(&self) -> bool {
        self.compacted_layers > 0
    }

    pub(crate) fn has_evicted(&self) -> bool {
        self.controller.borrow().has_evicted()
    }

    /// Physical VRAM currently held by reusable cold-staging banks (`0` with no compacted layers).
    /// Released automatically before a full-restoration migration so slack planning
    /// and `migrate_layer` can reclaim that VRAM without stranding evicted experts.
    pub(crate) fn staging_vram_bytes(&self) -> u64 {
        let split: u64 = self
            .cold_stages
            .borrow()
            .iter()
            .map(ColdStageBank::vram_bytes)
            .sum();
        let raw = self
            .raw_pool
            .borrow()
            .as_ref()
            .map_or(0, RawStagePool::vram_bytes);
        split.saturating_add(raw)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn stage_pool_telemetry(&self) -> StagePoolTelemetry {
        self.stage_telemetry.get()
    }

    fn harvest_stage_timings(&self) {
        let mut samples = Vec::new();
        if let Ok(mut stages) = self.cold_stages.try_borrow_mut() {
            for stage in stages.iter_mut() {
                if let Ok(done) = stage.harvest_completed_timings() {
                    samples.extend(done);
                }
            }
        }
        if let Ok(mut raw_opt) = self.raw_pool.try_borrow_mut()
            && let Some(pool) = raw_opt.as_mut()
            && let Ok(done) = pool.harvest_completed_timings()
        {
            samples.extend(done);
        }
        let swap_sample = self
            .swap_calib
            .try_borrow_mut()
            .ok()
            .and_then(|mut opt| opt.as_mut().and_then(|c| c.try_harvest().ok().flatten()));
        if (!samples.is_empty() || swap_sample.is_some())
            && let Ok(mut ctrl) = self.controller.try_borrow_mut()
        {
            for (bytes, elapsed_us) in samples {
                ctrl.record_pcie_timing_sample(bytes, elapsed_us);
            }
            if let Some((bytes, elapsed_us)) = swap_sample {
                ctrl.record_pcie_bandwidth_sample(bytes, elapsed_us);
            }
        }
    }

    fn drain_cold_stages(&self) {
        let Ok(copy_guard) = self.copy_stream.try_borrow() else {
            return;
        };
        let Some(copy_stream) = copy_guard.as_ref() else {
            return;
        };
        let mut samples = Vec::new();
        if let Ok(mut stages) = self.cold_stages.try_borrow_mut() {
            for stage in stages.iter_mut() {
                samples.extend(stage.drain(copy_stream));
                stage.bank_live = [false, false];
            }
        }
        if let Ok(mut raw_opt) = self.raw_pool.try_borrow_mut()
            && let Some(pool) = raw_opt.as_mut()
        {
            samples.extend(pool.drain(copy_stream));
            pool.bank_live = [false, false];
        }
        if let Ok(mut hc_opt) = self.pinned_host_cache.try_borrow_mut()
            && let Some(hc) = hc_opt.as_mut()
        {
            let _ = hc.complete_all(copy_stream);
        }
        let swap_sample = self.swap_calib.try_borrow_mut().ok().and_then(|mut opt| {
            opt.as_mut().and_then(|c| {
                let res = c.try_harvest().ok().flatten();
                c.active = false;
                res
            })
        });
        if (!samples.is_empty() || swap_sample.is_some())
            && let Ok(mut ctrl) = self.controller.try_borrow_mut()
        {
            for (bytes, elapsed_us) in samples {
                ctrl.record_pcie_timing_sample(bytes, elapsed_us);
            }
            if let Some((bytes, elapsed_us)) = swap_sample {
                ctrl.record_pcie_bandwidth_sample(bytes, elapsed_us);
            }
        }
    }

    pub(crate) fn kv_bytes_per_cell(&self) -> u64 {
        self.controller.borrow().kv_bytes_per_cell()
    }

    pub(crate) fn expert_reclaim_blocker(&self) -> Option<&'static str> {
        self.swap_backing_unusable
            .get()
            .then_some(MigrationInfeasibility::BackingQuarantined.reason_str())
    }

    pub(crate) fn potential_reclaimable(&self) -> (usize, u64) {
        if self.swap_backing_unusable.get() {
            return (0, 0);
        }
        let ctrl = self.controller.borrow();
        (
            ctrl.potential_extra_kv_cells(),
            ctrl.potential_reclaimable_bytes(),
        )
    }

    /// True with at least one compacted layer AND a configured adaptive replacement policy
    /// (`FIFI_MOE_EVICT_POLICY != static`). This is an O(1) gate for per-step heat hooks so default
    /// `Static` policy avoids extra epoch-tracker polling.
    pub(crate) fn adaptive_rebalance_enabled(&self) -> bool {
        self.compacted_layers > 0 && self.adaptive_policy
    }

    /// True where single-token CUDA Graph capture must be disabled. This occurs with any compacted
    /// layer and an inactive opt-in CPU `Mailbox` (`FIFI_MOE_EVICT_MAILBOX=1`), or after a device
    /// `slot_row_dev` sync error. The mailbox can be disabled by default for 0-ULP GPU-staged
    /// parity, or unavailable on sharded GGUF or unsupported devices.
    pub(crate) fn disables_graph(&self) -> bool {
        (self.any_compacted() && self.mailbox.is_none())
            || self.slot_row_sync_failed.get()
            || self.swap_backing_unusable.get()
            || self.has_cassette_overrides()
    }

    pub(crate) fn report(&self) -> MoeEvictReport {
        self.controller.borrow().report()
    }

    /// Authoritative live per-layer resident slots and physical expert byte costs of this shared
    /// compacted store (inherited by every `family::step` routed-MoE model).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "shared heterogeneous residency contract for P1")
    )]
    pub(crate) fn bank_geometry(&self) -> Result<HeterogeneousBankGeometry, EngError> {
        self.controller.borrow().bank_geometry()
    }

    /// Translates an authoritative [`HeterogeneousBankGeometry`] target into an [`EvictPlan`]
    /// executable by [`Self::apply_plan_with_protected`], reusing this store's existing physical compaction,
    /// `LayerBlockTable`, `RawStagePool`, CUDA VMM, and `ResourceLedger` ownership.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "shared heterogeneous residency contract for P1")
    )]
    pub(crate) fn plan_heterogeneous_target(
        &self,
        target: &HeterogeneousBankGeometry,
        heat_scores: Option<&[Vec<f64>]>,
        epoch: u64,
    ) -> Result<EvictPlan, EngError> {
        self.controller
            .borrow()
            .plan_heterogeneous_target(target, heat_scores, epoch)
    }

    /// Total physical VRAM currently occupied by routed experts (full + compacted + staging).
    pub(crate) fn total_vram_bytes(&self) -> u64 {
        let resident: u64 = self.layers.iter().map(LayerEntry::current_vram_bytes).sum();
        resident.saturating_add(self.staging_vram_bytes())
    }

    /// VRAM occupied by compacted adaptive expert banks and cold staging buffers.
    pub(crate) fn compacted_vram_bytes(&self) -> u64 {
        let banks: u64 = self
            .layers
            .iter()
            .filter(|l| l.is_compacted())
            .map(LayerEntry::current_vram_bytes)
            .sum();
        banks.saturating_add(self.staging_vram_bytes())
    }

    /// Number of routed layers currently holding full whole-layer expert residency on device.
    pub(crate) fn full_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.residency, LayerResidency::Full(_)))
            .count()
    }

    /// Pure read-only occupancy summary across all compacted (`Indexed`) routed layers for
    /// authoritative resource accounting without duplicating allocation control.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn indexed_occupancy_summary(&self) -> LayerOccupancySnapshot {
        self.layers
            .iter()
            .fold(
                LayerOccupancySnapshot::default(),
                |acc, layer| match &layer.residency {
                    LayerResidency::Compacted { block_table, .. } => {
                        acc.saturating_add(block_table.borrow().occupancy_snapshot())
                    }
                    LayerResidency::Full(_) | LayerResidency::Empty => acc,
                },
            )
    }

    /// Complete physical occupancy summary across EVERY routed layer (`FullDirect` + `Indexed`)
    /// plus active cold-staging device banks (`ResourceLedger` projection seam).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn total_occupancy_summary(&self) -> LayerOccupancySnapshot {
        let mut snap = self
            .layers
            .iter()
            .fold(
                LayerOccupancySnapshot::default(),
                |acc, layer| match &layer.residency {
                    LayerResidency::Full(_) => {
                        let bytes = layer.current_vram_bytes();
                        acc.saturating_add(LayerOccupancySnapshot {
                            resident_bytes: bytes,
                            resident_blocks: layer.n_experts,
                            reclaimable_bytes: bytes,
                            ..LayerOccupancySnapshot::default()
                        })
                    }
                    LayerResidency::Compacted { block_table, .. } => {
                        acc.saturating_add(block_table.borrow().occupancy_snapshot())
                    }
                    LayerResidency::Empty => acc,
                },
            );
        let stage_vram = self.staging_vram_bytes();
        snap.staging_bytes = snap.staging_bytes.saturating_add(stage_vram);
        snap.temporary_peak_bytes = snap.staging_bytes.saturating_add(snap.draining_bytes);
        snap
    }

    /// Total CUDA page-locked host RAM bytes held by route readback, cold-staging DMA rings,
    /// double-buffered async migration uploader, and fallback pinned bounce scratch.
    pub(crate) fn pinned_host_bytes(&self) -> u64 {
        let mut total = self.scratch.ids_pinned.borrow().len() as u64;
        for bank in self.cold_stages.borrow().iter() {
            for slot in &bank.ring {
                total = total.saturating_add(slot.buf.len() as u64);
            }
        }
        if let Some(pool) = self.raw_pool.borrow().as_ref() {
            total = total.saturating_add(pool.pinned_host_bytes());
        }
        if let Some(uploader) = self.transfer_uploader.borrow().as_ref() {
            total = total.saturating_add(uploader.pinned_bytes());
        }
        if let Some(buf) = self.transfer_pinned.borrow().as_ref() {
            total = total.saturating_add(buf.len() as u64);
        }
        total
    }

    /// Binds this store to the authoritative shared [`ResourceLedger`] and publishes current
    /// block-granular expert and pinned-staging occupancy. For VMM expert stacks already allocated
    /// against a VMM-bound ledger, it preserves that ledger even for a distinct passed instance.
    /// Thus VMM hook accounting and overlay sync never diverge across two ledgers.
    pub(crate) fn bind_resource_ledger(
        &self,
        ledger: &Arc<ResourceLedger>,
        adopt_preallocated: bool,
    ) {
        {
            let mut slot = self.ledger.borrow_mut();
            let preserve_vmm_ledger = self.vmm_backed
                && slot
                    .as_ref()
                    .is_some_and(|existing| !Arc::ptr_eq(existing, ledger));
            if !preserve_vmm_ledger {
                let same_ledger = slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, ledger));
                if !same_ledger {
                    if let (Some(prev), Some(prev_owner)) =
                        (slot.as_ref(), self.ledger_owner_id.take())
                    {
                        prev.remove_owner_overlay(prev_owner);
                    }
                    self.ledger_owner_id.set(Some(ledger.register_owner(
                        ResourceOwnerKind::ExpertPool,
                        "compacted_expert_store_overlay",
                    )));
                } else if self.ledger_owner_id.get().is_none() {
                    self.ledger_owner_id.set(Some(ledger.register_owner(
                        ResourceOwnerKind::ExpertPool,
                        "compacted_expert_store_overlay",
                    )));
                }
                *slot = Some(Arc::clone(ledger));
            }
        }
        self.sync_resource_ledger(adopt_preallocated && !self.vmm_backed);
    }

    pub(crate) fn resource_ledger(&self) -> Option<Arc<ResourceLedger>> {
        self.ledger.borrow().clone()
    }

    /// Pushes current non-VMM `LayerBlockTable` occupancy + CUDA-pinned staging bytes to
    /// `ResourceLedger`. VMM-backed layers are owned additively by [`ResourceLedgerVmmHooks`] and
    /// excluded from the snapshot overlay to preserve exact single-count physical conservation.
    pub(crate) fn residency_ledger_input(
        &self,
        adopt_preallocated: bool,
    ) -> ExpertResidencyLedgerInput {
        let mut logical_expert_bytes = 0u64;
        let mut snap = LayerOccupancySnapshot::default();
        for layer in &self.layers {
            if layer.is_vmm_backed() {
                continue;
            }
            logical_expert_bytes = logical_expert_bytes
                .saturating_add(layer.expert_bytes().saturating_mul(layer.n_experts as u64));
            match &layer.residency {
                LayerResidency::Full(_) => {
                    let bytes = layer.current_vram_bytes();
                    snap = snap.saturating_add(LayerOccupancySnapshot {
                        resident_bytes: bytes,
                        resident_blocks: layer.n_experts,
                        reclaimable_bytes: bytes,
                        ..LayerOccupancySnapshot::default()
                    });
                }
                LayerResidency::Compacted { block_table, .. } => {
                    snap = snap.saturating_add(block_table.borrow().occupancy_snapshot());
                }
                LayerResidency::Empty => {}
            }
        }
        let stage_vram = self.staging_vram_bytes();
        snap.staging_bytes = snap.staging_bytes.saturating_add(stage_vram);
        snap.temporary_peak_bytes = snap.staging_bytes.saturating_add(snap.draining_bytes);
        let host_pageable_staging_bytes = self.transfer_host_buf_capacity_bytes.get();
        ExpertResidencyLedgerInput {
            logical_expert_bytes,
            occupancy: snap,
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: self.pinned_host_expert_bytes_cached.get(),
            host_pinned_staging_bytes: self.pinned_host_bytes(),
            host_pageable_staging_bytes,
            transient_migration_bytes: 0,
            adopt_preallocated,
        }
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "host pinned expert byte telemetry")
    )]
    pub(crate) fn pinned_host_expert_bytes(&self) -> u64 {
        self.pinned_host_expert_bytes_cached.get()
    }

    fn sync_pinned_host_expert_bytes_to(&self, new_bytes: u64) {
        if self.pinned_host_expert_bytes_cached.get() != new_bytes {
            self.pinned_host_expert_bytes_cached.set(new_bytes);
            self.sync_resource_ledger(false);
        }
    }

    pub(crate) fn residency_ledger_owner(&self) -> Option<ResourceOwnerId> {
        self.ledger_owner_id.get()
    }

    pub(crate) fn sync_resource_ledger(&self, adopt_preallocated: bool) {
        let Some(ledger) = self.ledger.borrow().clone() else {
            return;
        };
        ledger.record_expert_residency_for_owner(
            self.ledger_owner_id.get(),
            self.residency_ledger_input(adopt_preallocated),
        );
    }

    /// Single shared transactional growth helper for `transfer_host_buf` across both async
    /// pre-staging (`pre_stage` in `maybe_rebalance_in_place`) and synchronous fallback
    /// (`fill_bank_slot_from_file` under `FIFI_MOE_EVICT_ASYNC_STAGE=0`).
    ///
    /// Reserves the full transient reallocation peak (`needed` bytes while the previous backing is
    /// still live) against `ResourceLedger` (for bound stores) and `HostFacts`/`HostLedger`. It
    /// allocates a fresh exact-capacity backing without mutating `host_tmp` on failure. It checks
    /// actual allocator capacity against headroom/ledger before swapping. It records retained
    /// capacity in `cap_cell` and settles transient reservations on drop.
    fn admit_and_resize_host_staging_buf(
        host_tmp: &mut Vec<u8>,
        cap_cell: &Cell<u64>,
        needed: usize,
        facts: &HostFacts,
        ledger_ctx: Option<(&Arc<ResourceLedger>, ResourceOwnerId)>,
        what: &'static str,
    ) -> Result<bool, EngError> {
        if needed <= host_tmp.capacity() {
            if host_tmp.len() < needed {
                host_tmp.resize(needed, 0);
            }
            return Ok(false);
        }
        let peak_bytes = needed as u64;
        let _ledger_peak_res = if let Some((ledger, owner)) = ledger_ctx {
            let domain = ledger.canonical_host_domain();
            Some(
                ledger
                    .try_reserve(owner, domain, ResourceCategory::StagingBuffers, peak_bytes)
                    .map_err(|err| {
                        EngError::MemoryPlan(format!(
                            "{what}: ResourceLedger refused {peak_bytes} B transient host staging peak: {err:?}"
                        ))
                    })?,
            )
        } else {
            None
        };
        let mut reserved_bytes = peak_bytes;
        let mut _extra_ledger_res = Vec::new();
        let grew = facts.admit_and_resize_exact_buf_with_hooks(
            host_tmp,
            needed,
            what,
            |cap| {
                let mut replacement = Vec::new();
                replacement.try_reserve_exact(cap).map_err(|err| {
                    EngError::MemoryPlan(format!(
                        "{what}: cannot reserve {cap} B exact host staging buffer: {err}"
                    ))
                })?;
                Ok(replacement)
            },
            |actual_cap| {
                if actual_cap > reserved_bytes
                    && let Some((ledger, owner)) = ledger_ctx
                {
                    let excess = actual_cap.saturating_sub(reserved_bytes);
                    let domain = ledger.canonical_host_domain();
                    let extra = ledger
                        .try_reserve(owner, domain, ResourceCategory::StagingBuffers, excess)
                        .map_err(|err| {
                            EngError::MemoryPlan(format!(
                                "{what}: ResourceLedger refused {excess} B allocator rounding above {reserved_bytes} B: {err:?}"
                            ))
                        })?;
                    _extra_ledger_res.push(extra);
                    reserved_bytes = actual_cap;
                }
                Ok(())
            },
        )?;
        cap_cell.set(host_tmp.capacity() as u64);
        Ok(grew)
    }

    fn admit_and_resize_transfer_host_buf_in_place(
        &self,
        host_tmp: &mut Vec<u8>,
        needed: usize,
        what: &'static str,
    ) -> Result<bool, EngError> {
        if needed <= host_tmp.capacity() {
            if host_tmp.len() < needed {
                host_tmp.resize(needed, 0);
            }
            return Ok(false);
        }
        let ledger_opt = self.ledger.borrow().clone();
        let ledger_ctx = ledger_opt.as_ref().zip(self.ledger_owner_id.get());
        #[cfg(test)]
        if let Some(facts) = self.test_host_facts.borrow().as_ref() {
            return Self::admit_and_resize_host_staging_buf(
                host_tmp,
                &self.transfer_host_buf_capacity_bytes,
                needed,
                facts,
                ledger_ctx,
                what,
            );
        }
        let facts = HostFacts::read(what, "CompactedExpertStore")?;
        Self::admit_and_resize_host_staging_buf(
            host_tmp,
            &self.transfer_host_buf_capacity_bytes,
            needed,
            &facts,
            ledger_ctx,
            what,
        )
    }

    /// Evicts lowest-benefit routed experts until at least `deficit_bytes` of headroom is reclaimed,
    /// invalidating caller graphs and synchronizing `stream` before mutating residency.
    pub(crate) fn evict_whole_layers_for_headroom(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &MoeHeatEpochTracker,
        deficit_bytes: u64,
        invalidate: impl FnOnce(),
    ) -> Result<Vec<u32>, EngError> {
        if deficit_bytes == 0 {
            return Ok(Vec::new());
        }
        let live_free = ctx.memory_info().ok().map(|m| m.free as u64);
        let ph = self
            .resource_ledger()
            .map(|l| l.pressure_headroom(live_free, 0, self.runtime_active_sessions.get().max(1)));
        let outstanding = ph.as_ref().map_or(0, |p| p.outstanding_commitment_bytes);
        let demand = MemoryPressureDemand {
            deficit_bytes,
            prefill_active: true,
            kv_growth_bytes: deficit_bytes,
            outstanding_commitment_bytes: outstanding,
            host_available_bytes: ph.as_ref().and_then(|p| p.host_available_bytes),
            host_pinned_bytes: ph.as_ref().map_or(0, |p| p.host_pinned_bytes),
            ..MemoryPressureDemand::default()
        };
        let (plan, disposition) =
            self.plan_and_assess_demand(Some(ctx), heat, demand, outstanding, true);
        let Some(plan) = plan else {
            return match disposition {
                ReclaimDisposition::InfeasibleReclaim(infeas) => Err(infeas.into_error()),
                _ => Ok(Vec::new()),
            };
        };
        invalidate();
        let before_full: Vec<bool> = self
            .layers
            .iter()
            .map(|l| matches!(l.residency, LayerResidency::Full(_)))
            .collect();
        let (_mig, partial_err) =
            self.apply_plan_with_protected(ctx, stream, heat, &plan, outstanding)?;
        let changed: Vec<u32> = before_full
            .into_iter()
            .zip(self.layers.iter())
            .enumerate()
            .filter_map(|(idx, (was_full, entry))| {
                (was_full && entry.is_compacted()).then_some(idx as u32)
            })
            .collect();
        if let Some(err) = partial_err
            && changed.is_empty()
        {
            return Err(err);
        }
        Ok(changed)
    }

    /// Promotes compacted routed layers to full residency within the shared growth limit.
    /// On partial failure, returns `(promoted_layers_to_roll_back, err)` matching
    /// [`ResidencyTransitionTarget::promote_whole_layers`].
    pub(crate) fn promote_whole_layers_for_headroom(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &MoeHeatEpochTracker,
        limit: ExpertGrowthLimit,
        invalidate: impl FnOnce(),
    ) -> Result<WholeLayerPromotionOutcome, (Vec<u32>, EngError)> {
        if !self.any_compacted() {
            return Ok(WholeLayerPromotionOutcome::default());
        }
        let free_now = ctx.memory_info().ok().map_or(0, |m| m.free as u64);
        let ph = self.resource_ledger().map(|l| {
            l.pressure_headroom(Some(free_now), 0, self.runtime_active_sessions.get().max(1))
        });
        let outstanding = ph.as_ref().map_or(0, |p| p.outstanding_commitment_bytes);
        let slack_bytes = limit.remaining(free_now.saturating_sub(outstanding), 0);
        if slack_bytes == 0 {
            return Ok(WholeLayerPromotionOutcome::default());
        }
        let demand = MemoryPressureDemand {
            slack_bytes,
            prefill_active: true,
            outstanding_commitment_bytes: outstanding,
            host_available_bytes: ph.as_ref().and_then(|p| p.host_available_bytes),
            host_pinned_bytes: ph.as_ref().map_or(0, |p| p.host_pinned_bytes),
            ..MemoryPressureDemand::default()
        };
        let plan = self.plan(heat, demand);
        if plan.is_noop()
            || plan.restore_bytes > slack_bytes
            || self
                .assess_plan_feasibility(ctx, &plan, outstanding, false)
                .is_err()
        {
            return Ok(WholeLayerPromotionOutcome::default());
        }
        invalidate();
        let before_vram: Vec<u64> = self
            .layers
            .iter()
            .map(LayerEntry::current_vram_bytes)
            .collect();
        let (mig, partial_err) = self
            .apply_plan_with_protected(ctx, stream, heat, &plan, outstanding)
            .map_err(|err| (Vec::new(), err))?;
        let mut promoted_layers = Vec::new();
        let mut bytes_migrated = 0u64;
        for (idx, (&old_b, entry)) in before_vram.iter().zip(self.layers.iter()).enumerate() {
            let new_b = entry.current_vram_bytes();
            if new_b > old_b {
                promoted_layers.push(idx as u32);
                bytes_migrated = bytes_migrated.saturating_add(new_b - old_b);
            }
        }
        if let Some(err) = partial_err {
            return Err((promoted_layers, err));
        }
        let min_free_bytes = ctx.memory_info().ok().map_or(0, |m| m.free as u64);
        Ok(WholeLayerPromotionOutcome {
            promoted_layers,
            bytes_migrated,
            min_free_bytes,
            pinned_dma: self.async_cold_staging && mig.restored_delta > 0,
        })
    }

    /// Demotes the specified promoted whole layers back toward compacted residency and returns
    /// freed device bytes.
    pub(crate) fn evict_specific_layers(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &MoeHeatEpochTracker,
        layers: &[u32],
        invalidate: impl FnOnce(),
    ) -> u64 {
        if layers.is_empty() {
            return 0;
        }
        let plan = self
            .controller
            .borrow()
            .plan_evict_layers(heat, layers, self.max_rows);
        if plan.is_noop() {
            return 0;
        }
        let free_now = ctx.memory_info().ok().map(|m| m.free as u64);
        let outstanding = self.ledger_outstanding_commitments(free_now);
        if self
            .assess_plan_feasibility(ctx, &plan, outstanding, false)
            .is_err()
        {
            return 0;
        }
        invalidate();
        let before = self.total_vram_bytes();
        let _ = self.apply_plan_with_protected(ctx, stream, heat, &plan, outstanding);
        before.saturating_sub(self.total_vram_bytes())
    }

    pub(crate) fn record_graph_invalidation(&self) {
        self.controller.borrow_mut().record_graph_invalidation();
    }

    pub(crate) fn plan(
        &self,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
    ) -> EvictPlan {
        self.controller.borrow().plan(heat, demand)
    }

    /// Plans and checks a pressure-eviction or slack-restoration demand via the single
    /// authoritative [`plan_and_assess_eviction_demand`] evaluator. It shares exact executor
    /// migration geometry, quantization staging sizing, metadata accounting, and credit checks.
    pub(crate) fn plan_and_assess_demand(
        &self,
        fit_ctx: Option<&CudaContext>,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
        protected_commitments: u64,
        require_positive_net_recovery: bool,
    ) -> (Option<EvictPlan>, ReclaimDisposition) {
        if let Some(reason) = self.expert_reclaim_blocker() {
            return (None, ReclaimDisposition::ResourceConstrained { reason });
        }
        let Some(ctx) = fit_ctx else {
            let plan = self.plan(heat, demand);
            if plan.is_noop() {
                return (
                    None,
                    ReclaimDisposition::PolicyDeferred {
                        reason: plan.reason,
                    },
                );
            }
            let report = PlanFeasibilityReport {
                executable_layers: self.ordered_plan_layers(&plan).len(),
                expected_net_vram_delta_bytes: plan.gross_evict_bytes as i64
                    - plan.restore_bytes as i64,
                estimated_migration_bytes: 0,
                additional_staging_vram_bytes: 0,
                released_staging_vram_bytes: 0,
                graph_invalidation_required: true,
            };
            return (Some(plan), ReclaimDisposition::Feasible(report));
        };
        let free_vram_bytes = ctx
            .memory_info()
            .ok()
            .and_then(|info| u64::try_from(info.free).ok())
            .unwrap_or(0);
        let min_useful = self
            .kv_bytes_per_cell()
            .min(self.mean_expert_bytes())
            .max(1);
        let feasibility_ctx = DemandFeasibilityContext {
            free_vram_bytes,
            protected_commitment_bytes: protected_commitments,
            low_vram_shrink: self.low_vram_shrink,
            require_positive_net_recovery,
            min_useful_net_recovery_bytes: min_useful,
        };
        let ctrl = self.controller.borrow();
        plan_and_assess_eviction_demand(
            &ctrl,
            heat,
            demand,
            feasibility_ctx,
            |plan| self.plan_staging_geometry(plan),
            |bytes| host_ram_admits(bytes, "expert migration pre-staging"),
            || false,
        )
    }

    /// Evaluates `demand` against `store` and `heat`. Returns an optional executable
    /// [`EvictPlan`] (for feasible demands) and a machine-readable [`ReclaimDisposition`]. The
    /// disposition distinguishes policy deferral, infeasible physical migration, and exhausted
    /// capacity before any disruptive state change.
    pub(crate) fn assess_demand(
        store: Option<&Self>,
        heat: Option<&StepMoeHeat>,
        fit_ctx: Option<&CudaContext>,
        demand: MemoryPressureDemand,
        protected_commitments: u64,
    ) -> (Option<EvictPlan>, ReclaimDisposition) {
        let (Some(store), Some(heat)) = (store, heat) else {
            return (
                None,
                ReclaimDisposition::ResourceConstrained {
                    reason: "no_expert_store",
                },
            );
        };
        let Some(res) = heat.with_epoch_tracker(|tracker| {
            store.plan_and_assess_demand(fit_ctx, tracker, demand, protected_commitments, true)
        }) else {
            return (
                None,
                ReclaimDisposition::ResourceConstrained {
                    reason: "heat_tracker_unavailable",
                },
            );
        };
        res
    }

    /// Commits a pre-checked eviction `plan` after caller-side graph invalidation.
    /// The method synchronizes `stream` itself before it changes residency, so a caller needs no
    /// sync of its own.
    /// Returns `((unlocked_kv_cells_delta, net_reclaimed_bytes_delta), partial_err)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_reclaim(
        store: Option<&mut Self>,
        heat: Option<&StepMoeHeat>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        plan: &EvictPlan,
        family: &str,
        pool_free_cells: usize,
        protected_commitments: u64,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        let (Some(store), Some(heat)) = (store, heat) else {
            return Ok(((0, 0), None));
        };
        store.record_graph_invalidation();
        let Some(applied) = heat.with_epoch_tracker(|tracker| {
            store.apply_plan_with_protected(ctx, stream, tracker, plan, protected_commitments)
        }) else {
            return Ok(((0, 0), None));
        };
        let (mig, partial_err) = applied?;
        let raw_cells_delta = mig
            .unlocked_cells_after
            .saturating_sub(mig.unlocked_cells_before);
        let net_delta = mig
            .net_reclaimed_after
            .saturating_sub(mig.net_reclaimed_before);
        // Clamp unlocked KV cells against actual free VRAM above the runtime reserve floor AND
        // unallocated cells already promised in `CellPool`, so `CellPool` never double-counts
        // free VRAM or promises cells that physical VRAM cannot allocate.
        let kv_per_cell = store.kv_bytes_per_cell().max(1);
        let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        let pool_free_bytes = (pool_free_cells as u64).saturating_mul(kv_per_cell);
        let vram_backed_cells = ctx
            .memory_info()
            .ok()
            .map(|info| {
                let avail = (info.free as u64)
                    .saturating_sub(floor)
                    .saturating_sub(pool_free_bytes);
                usize::try_from(avail / kv_per_cell).unwrap_or(usize::MAX)
            })
            .unwrap_or(raw_cells_delta);
        let unlocked_delta = raw_cells_delta.min(vram_backed_cells);
        if mig.evicted_delta > 0 {
            let rep = store.report();
            eprintln!(
                "{family} cuda: moe_evict evicted {} experts across {} layers (total {}/{}, net {:.1} MiB, +{unlocked_delta} KV cells, proj {:.3} ms/tok, bw {:.1} GB/s [{} n={}])",
                mig.evicted_delta,
                mig.layers_changed,
                rep.evicted_experts,
                rep.total_experts,
                rep.net_reclaimed_bytes as f64 / (1024.0 * 1024.0),
                rep.projected_decode_reload_us_per_tok / 1000.0,
                rep.observed_pcie_gb_s,
                rep.bandwidth_provenance.as_str(),
                rep.bandwidth_samples,
            );
        }
        Ok(((unlocked_delta, net_delta), partial_err))
    }

    /// Commits a pre-checked slack-restoration `plan` after caller-side graph invalidation.
    /// The method synchronizes `stream` itself before it changes residency, so a caller needs no
    /// sync of its own.
    /// Returns `((cells_to_shrink, restored_bytes), partial_err)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_restore(
        store: Option<&mut Self>,
        heat: Option<&StepMoeHeat>,
        ctx: &CudaContext,
        stream: &DeviceStream,
        plan: &EvictPlan,
        family: &str,
        protected_commitments: u64,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        let (Some(store), Some(heat)) = (store, heat) else {
            return Ok(((0, 0), None));
        };
        store.record_graph_invalidation();
        let Some(applied) = heat.with_epoch_tracker(|tracker| {
            store.apply_plan_with_protected(ctx, stream, tracker, plan, protected_commitments)
        }) else {
            return Ok(((0, 0), None));
        };
        let (mig, partial_err) = applied?;
        let shrink_cells = mig
            .unlocked_cells_before
            .saturating_sub(mig.unlocked_cells_after);
        let restored_bytes = mig
            .net_reclaimed_before
            .saturating_sub(mig.net_reclaimed_after);
        if mig.restored_delta > 0 {
            let rep = store.report();
            eprintln!(
                "{family} cuda: moe_evict restored {} experts across {} layers (remaining {}/{}, net {:.1} MiB, -{shrink_cells} KV cells)",
                mig.restored_delta,
                mig.layers_changed,
                rep.evicted_experts,
                rep.total_experts,
                rep.net_reclaimed_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        Ok(((shrink_cells, restored_bytes), partial_err))
    }

    /// Performs zero-net-VRAM in-place expert slot swaps inside already-compacted layers. This runs
    /// for an enabled non-static replacement policy (`FIFI_MOE_EVICT_POLICY != static`) with a
    /// newly ingested heat epoch.
    ///
    /// **E1.2 asynchronous path (`async_cold_staging == true` and CPU Mailbox not armed):**
    /// 1. Pre-stages all incoming `[gate, up, down]` weight slices into host memory BEFORE
    ///    touching GPU streams (zero file-I/O stalls on the GPU critical path, never torn slots).
    /// 2. Records a GPU-only WAR fence (`swap_readers_done`) on compute `stream` and awaits it on
    ///    E2's shared `copy_stream` — **zero host `stream.synchronize()` stalls**.
    /// 3. Reuses the layer's existing `ColdStageBank::ring` pinned DMA slots on `copy_stream` to
    ///    upload replacement weights and updated `slot_row_dev` (zero new permanent VRAM pool).
    /// 4. Records a GPU-only RAW fence (`swap_ready`) on `copy_stream` and awaits it on compute
    ///    `stream`, then publishes updated host `expert_to_slot` and commits to `controller`.
    pub(crate) fn maybe_rebalance_in_place(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        prefill_chunk_tokens: usize,
    ) -> Result<usize, EngError> {
        self.require_usable_swap_backing()?;
        if !self.adaptive_policy || !self.any_compacted() {
            return Ok(0);
        }
        let Some(plan) = ({
            let mut ctrl = self.controller.borrow_mut();
            if !ctrl.is_rebalance_epoch_due(heat) {
                return Ok(0);
            }
            let ctx_arg = self.rebalance_context(is_prefill, &ctrl);
            ctrl.plan_rebalance_if_due_with_host_link_and_context(heat, ctx_arg)
        }) else {
            return Ok(0);
        };

        let mut host_tmp = self.transfer_host_buf.borrow_mut();
        let (by_layer, pre_read_err, host_buf_grew, pre_read_bytes, pre_read_dur) =
            self.prestage_rebalance_swaps(&plan, &mut host_tmp);
        if pre_read_bytes > 0 {
            let pre_read_us = pre_read_dur.as_micros().min(u128::from(u64::MAX)) as u64;
            let mut ctrl = self.controller.borrow_mut();
            let contention = self.rebalance_context(is_prefill, &ctrl).contention;
            ctrl.record_host_backing_read(pre_read_bytes, pre_read_us, contention);
        }
        if host_buf_grew {
            self.sync_resource_ledger(false);
        }

        if by_layer.is_empty() {
            if let Some(err) = pre_read_err {
                return Err(err);
            }
            return Ok(0);
        }

        let can_async = self.async_cold_staging
            && !self.mailbox_armed.get()
            && self.copy_stream.borrow().is_some();
        let pre_read_ok = pre_read_err.is_none();
        let (committed, gpu_err) = if can_async {
            self.rebalance_swaps_async(ctx, stream, by_layer, &host_tmp, plan.epoch, pre_read_ok)?
        } else {
            self.rebalance_swaps_sync(ctx, stream, by_layer, &host_tmp, plan.epoch, pre_read_ok)?
        };
        drop(host_tmp);

        let swapped = committed.len();
        if !committed.is_empty() {
            let committed_plan = RebalancePlan {
                epoch: plan.epoch,
                total_swap_bytes: committed.iter().map(|s| s.bytes).sum(),
                swaps: committed,
            };
            self.controller.borrow_mut().commit_rebalance(
                &committed_plan,
                heat,
                prefill_chunk_tokens,
            );
        }
        if swapped > 0 || gpu_err.is_some() {
            self.sync_resource_ledger(false);
        }
        if let Some(err) = gpu_err.or(pre_read_err) {
            return Err(err);
        }
        Ok(swapped)
    }

    /// Phase 1: Filter valid swaps and pre-stage ALL 3 weight slices `[gate, up, down]` into host
    /// memory BEFORE touching GPU streams. Thus file/mmap reads never block GPU execution, and any
    /// read error leaves VRAM untouched.
    fn prestage_rebalance_swaps(
        &self,
        plan: &RebalancePlan,
        host_tmp: &mut Vec<u8>,
    ) -> (
        BTreeMap<usize, Vec<StagedRebalanceSwap>>,
        Option<EngError>,
        bool,
        u64,
        Duration,
    ) {
        let mut by_layer: BTreeMap<usize, Vec<StagedRebalanceSwap>> = BTreeMap::new();
        let mut pre_read_err: Option<EngError> = None;
        let mut host_buf_grew = false;
        let mut host_cursor = 0usize;
        let mut pre_read_bytes = 0u64;
        let mut pre_read_dur = Duration::ZERO;

        let mut seen_layer_pairs: BTreeMap<usize, Vec<crate::family::mem::moe_evict::ExpertSwap>> =
            BTreeMap::new();
        for &swap in &plan.swaps {
            if swap.layer < self.layers.len() {
                seen_layer_pairs.entry(swap.layer).or_default().push(swap);
            }
        }
        'prestage: for (layer_idx, layer_plan) in seen_layer_pairs {
            let layer = &self.layers[layer_idx];
            let LayerResidency::Compacted { block_table, .. } = &layer.residency else {
                continue;
            };
            let table = block_table.borrow();
            let slot_map = table.block_to_slot().unwrap_or(&[]);
            let mut claimed_evict = Vec::new();
            let mut claimed_promote = Vec::new();
            let [s0, s1, s2] = layer.slice_bytes;
            let expert_total = s0.saturating_add(s1).saturating_add(s2);
            for swap in layer_plan {
                if swap.evict_expert >= layer.n_experts
                    || swap.promote_expert >= layer.n_experts
                    || swap.evict_expert == swap.promote_expert
                    || claimed_evict.contains(&swap.evict_expert)
                    || claimed_promote.contains(&swap.promote_expert)
                {
                    continue;
                }
                let slot = slot_map[swap.evict_expert];
                if slot_map[swap.promote_expert] >= 0
                    || !usize::try_from(slot)
                        .ok()
                        .and_then(|slot| table.slot_descriptor(slot))
                        .is_some_and(|desc| desc.is_evictable())
                {
                    continue;
                }
                let needed = match host_cursor.checked_add(expert_total) {
                    Some(v) => v,
                    None => {
                        pre_read_err = Some(EngError::BadRequest(
                            "expert_store: pre-stage host buffer size overflow".into(),
                        ));
                        break 'prestage;
                    }
                };
                match self.admit_and_resize_transfer_host_buf_in_place(
                    host_tmp,
                    needed,
                    "expert_store pre-stage host buffer",
                ) {
                    Ok(grew) => {
                        host_buf_grew |= grew;
                    }
                    Err(err) => {
                        pre_read_err = Some(err);
                        break 'prestage;
                    }
                }
                let off0 = host_cursor;
                let off1 = off0 + s0;
                let off2 = off1 + s1;
                let offsets = [off0, off1, off2];
                let slice_read_started = Instant::now();
                let mut read_ok = true;
                for (which, &off) in offsets.iter().enumerate() {
                    let n = layer.slice_bytes[which];
                    if let Err(err) = self.read_expert_slice(
                        layer,
                        which,
                        swap.promote_expert,
                        &mut host_tmp[off..off + n],
                    ) {
                        pre_read_err = Some(err);
                        read_ok = false;
                        break;
                    }
                }
                if !read_ok {
                    break 'prestage;
                }
                pre_read_dur = pre_read_dur.saturating_add(slice_read_started.elapsed());
                pre_read_bytes = pre_read_bytes.saturating_add(expert_total as u64);
                host_cursor = needed;
                claimed_evict.push(swap.evict_expert);
                claimed_promote.push(swap.promote_expert);
                by_layer
                    .entry(layer_idx)
                    .or_default()
                    .push(StagedRebalanceSwap {
                        swap,
                        slot,
                        host_offsets: offsets,
                    });
            }
        }
        (
            by_layer,
            pre_read_err,
            host_buf_grew,
            pre_read_bytes,
            pre_read_dur,
        )
    }

    fn acquire_triple_vmm_leases(
        bank_bufs: [&DeviceBuffer; 3],
        dst_slot: usize,
        slice_bytes: [usize; 3],
    ) -> Result<[Option<VmmBackingLease>; 3], EngError> {
        let [s0, s1, s2] = slice_bytes;
        Ok([
            acquire_buf_vmm_lease(bank_bufs[0], dst_slot * s0, s0)?,
            acquire_buf_vmm_lease(bank_bufs[1], dst_slot * s1, s1)?,
            acquire_buf_vmm_lease(bank_bufs[2], dst_slot * s2, s2)?,
        ])
    }

    /// Phase 2 (Async E1.2): GPU-only WAR fence on compute `stream` -> async H2D via E2's
    /// shared `copy_stream` + `ColdStageBank::ring` -> GPU-only RAW fence back to `stream`.
    /// ZERO host `stream.synchronize()` and ZERO new permanent VRAM staging pool!
    fn rebalance_swaps_async(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        by_layer: BTreeMap<usize, Vec<StagedRebalanceSwap>>,
        host_tmp: &[u8],
        epoch: u64,
        pre_read_ok: bool,
    ) -> Result<
        (
            Vec<crate::family::mem::moe_evict::ExpertSwap>,
            Option<EngError>,
        ),
        EngError,
    > {
        let mut committed = Vec::new();
        let mut gpu_err: Option<EngError> = None;

        let copy_guard = self.copy_stream.borrow();
        let copy_stream = copy_guard.as_ref().expect("checked above");
        if self.swap_readers_done.borrow().is_none() {
            *self.swap_readers_done.borrow_mut() = Some(ctx.event()?);
        }
        if self.swap_ready.borrow().is_none() {
            *self.swap_ready.borrow_mut() = Some(ctx.event()?);
        }
        if self.swap_calib.borrow().is_none() {
            *self.swap_calib.borrow_mut() = Some(CalibTiming::new(ctx)?);
        }
        // Non-blockingly harvest prior swap batch timing before starting a new sample.
        if let Some(sample) = self
            .swap_calib
            .borrow_mut()
            .as_mut()
            .and_then(|c| c.try_harvest().ok().flatten())
        {
            self.controller
                .borrow_mut()
                .record_pcie_bandwidth_sample(sample.0, sample.1);
        }

        let readers_done_guard = self.swap_readers_done.borrow();
        let readers_done = readers_done_guard.as_ref().expect("created above");
        let ready_guard = self.swap_ready.borrow();
        let swap_ready = ready_guard.as_ref().expect("created above");

        // WAR fence: ensure all queued compute kernels on `stream` finish reading old slots.
        stream.record(readers_done)?;
        copy_stream.wait(readers_done)?;

        // Non-blockingly retire any completed prior async DMA flights before enqueuing new
        // swaps. Live PCIe H2D flight guards stay owned inside each `RingSlot` until hardware
        // completion (`wait_and_retire`, `retire_if_complete`, `drain`, or `Drop`) while
        // preserving the zero-host-sync contract on the happy path.
        self.harvest_stage_timings();
        let shared_cost = self.shared_cost_arc();

        let mut swap_calib_guard = self.swap_calib.borrow_mut();
        let swap_calib = swap_calib_guard.as_mut().expect("created above");
        let record_calib = !swap_calib.active;
        let mut started_timing = false;
        let mut total_enqueued_bytes = 0u64;
        let mut stages = self.cold_stages.borrow_mut();
        let mut raw_opt = self.raw_pool.borrow_mut();

        for (layer_idx, staged_list) in by_layer {
            let layer = &self.layers[layer_idx];
            let LayerResidency::Compacted {
                bank,
                slot_row_dev,
                block_table,
                ..
            } = &layer.residency
            else {
                continue;
            };
            let Ok(mut stage) =
                StageBackend::select(&mut stages, raw_opt.as_mut(), layer.geometry.quant)
            else {
                gpu_err = Some(EngError::Backend {
                    operation: "moe_evict_swap",
                    message: "expert_store: missing cold stage ring for async swap".into(),
                });
                break;
            };
            let mut table = block_table.borrow_mut();
            let (layer_swaps, layer_bytes, row_flushed, repair_row, item_err) = self
                .enqueue_async_layer_swaps(
                    ctx,
                    copy_stream,
                    layer,
                    bank,
                    slot_row_dev,
                    &mut table,
                    &mut stage,
                    staged_list,
                    host_tmp,
                    epoch,
                    if record_calib && !started_timing {
                        Some(&swap_calib.t_start)
                    } else {
                        None
                    },
                    &mut started_timing,
                    shared_cost.as_ref(),
                );
            total_enqueued_bytes = total_enqueued_bytes.saturating_add(layer_bytes);
            if let Some(err) = item_err {
                gpu_err = Some(err);
            }
            if (!layer_swaps.is_empty() || repair_row)
                && !self.flush_async_slot_row(
                    ctx,
                    copy_stream,
                    slot_row_dev,
                    &mut stage,
                    &table,
                    &mut gpu_err,
                    row_flushed,
                    repair_row,
                    &mut committed,
                    layer_swaps,
                    shared_cost.as_ref(),
                )
            {
                break;
            }
            if gpu_err.is_some() {
                break;
            }
        }

        let complete_timing = gpu_err.is_none()
            && pre_read_ok
            && started_timing
            && copy_stream.record_timing(&swap_calib.t_end).is_ok()
            && copy_stream.record(&swap_calib.done).is_ok();
        if total_enqueued_bytes > 0 {
            // RAW fence: future compute on `stream` waits on GPU for `copy_stream` swaps +
            // `slot_row_dev` update before reading the updated bank slots.
            if let Err(err) = copy_stream
                .record(swap_ready)
                .and_then(|()| stream.wait(swap_ready))
            {
                record_swap_failure(&mut gpu_err, "visibility_fence", err);
            }
        }
        if complete_timing && gpu_err.is_none() {
            swap_calib.bytes = total_enqueued_bytes;
            swap_calib.active = true;
        }
        // The first swap can have queued a copy without incrementing the
        // completed-swap byte counter. No error may return with that copy unfenced.
        if gpu_err.is_some()
            && let Err(err) = copy_stream.synchronize()
        {
            self.swap_backing_unusable.set(true);
            record_swap_failure(&mut gpu_err, "copy_stream_drain", err);
        }
        drop(raw_opt);
        drop(stages);
        drop(swap_calib_guard);
        drop(ready_guard);
        drop(readers_done_guard);
        drop(copy_guard);
        if gpu_err.is_some() {
            self.drain_cold_stages();
        }
        Ok((committed, gpu_err))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_async_layer_swaps(
        &self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        layer: &LayerEntry,
        bank: &ExpertBank,
        slot_row_dev: &DeviceBuffer,
        table: &mut LayerBlockTable,
        stage: &mut StageBackend<'_>,
        staged_list: Vec<StagedRebalanceSwap>,
        host_tmp: &[u8],
        epoch: u64,
        calib_start: Option<&TimingEvent>,
        started_timing: &mut bool,
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> (
        Vec<crate::family::mem::moe_evict::ExpertSwap>,
        u64,
        bool,
        bool,
        Option<EngError>,
    ) {
        let mut layer_swaps = Vec::new();
        let mut layer_bytes = 0u64;
        let mut row_flushed = false;
        let mut repair_row = false;
        let mut gpu_err: Option<EngError> = None;
        let [s0, s1, s2] = layer.slice_bytes;
        let expert_bytes = (s0 + s1 + s2) as u64;
        let max_slice = s0.max(s1).max(s2);
        let layer_count = staged_list.len();
        for (item_idx, item) in staged_list.into_iter().enumerate() {
            let dst_slot = item.slot as usize;
            // Pre-validate all 3 device ranges and ring capacity BEFORE issuing slice 0
            // so bounds/capacity failures never leave a torn mixed-expert slot.
            if max_slice > stage.ring_slot_bytes() {
                gpu_err = Some(EngError::BadRequest(
                    "expert_store: swap slice exceeds cold stage ring slot capacity".into(),
                ));
                break;
            }
            let bank_bufs = [
                bank.gate().buffer(),
                bank.up().buffer(),
                bank.down().buffer(),
            ];
            let vmm_leases =
                match Self::acquire_triple_vmm_leases(bank_bufs, dst_slot, layer.slice_bytes) {
                    Ok(l) => l,
                    Err(err) => {
                        gpu_err = Some(err);
                        break;
                    }
                };
            let dsts = match (|| -> Result<[DeviceRange<'_>; 3], EngError> {
                Ok([
                    bank_bufs[0].range_or_leased(vmm_leases[0].as_ref(), dst_slot * s0, s0)?,
                    bank_bufs[1].range_or_leased(vmm_leases[1].as_ref(), dst_slot * s1, s1)?,
                    bank_bufs[2].range_or_leased(vmm_leases[2].as_ref(), dst_slot * s2, s2)?,
                ])
            })() {
                Ok(r) => r,
                Err(err) => {
                    drop(vmm_leases);
                    gpu_err = Some(err);
                    break;
                }
            };
            if let Some(t_start) = calib_start
                && !*started_timing
            {
                if let Err(err) = copy_stream.record_timing(t_start) {
                    drop(vmm_leases);
                    gpu_err = Some(err);
                    break;
                }
                *started_timing = true;
            }
            let slices = [
                &host_tmp[item.host_offsets[0]..item.host_offsets[0] + s0],
                &host_tmp[item.host_offsets[1]..item.host_offsets[1] + s1],
                &host_tmp[item.host_offsets[2]..item.host_offsets[2] + s2],
            ];
            // On the final swap of this layer, opportunistically pack `slot_row_dev` into
            // the SAME `RingSlot` so a 4-swap layer uses only 4 ring slots total (zero wrap!).
            let next_row_bytes: Option<Vec<u8>> = if item_idx + 1 == layer_count {
                let mut preview = table.block_to_slot().unwrap_or(&[]).to_vec();
                preview[item.swap.evict_expert] = -1;
                preview[item.swap.promote_expert] = item.slot;
                Some(encode_i32s(&preview))
            } else {
                None
            };
            let trailing = next_row_bytes.as_deref().and_then(|rb| {
                slot_row_dev
                    .range(0, rb.len())
                    .ok()
                    .map(|r_dst| (r_dst, rb))
            });
            let enqueue_res =
                stage.enqueue_packed_expert(ctx, copy_stream, dsts, slices, trailing, shared_cost);
            let enqueue_res = Self::finish_triple_vmm_leases(
                ctx,
                copy_stream,
                bank_bufs,
                vmm_leases,
                enqueue_res,
            );
            match enqueue_res {
                Ok(packed_row) => {
                    layer_bytes = layer_bytes.saturating_add(expert_bytes);
                    if let Err(err) = table.migrate_block_in_place(
                        item.swap.evict_expert as u32,
                        item.swap.promote_expert as u32,
                        expert_bytes,
                        0,
                        epoch,
                    ) {
                        repair_row = true;
                        gpu_err = Some(self.recover_swap_victim(
                            copy_stream,
                            layer,
                            bank,
                            table,
                            item.swap.evict_expert,
                            dst_slot,
                            err,
                        ));
                        break;
                    }
                    layer_swaps.push(item.swap);
                    if packed_row {
                        row_flushed = true;
                    }
                }
                Err((started_slices, err)) => {
                    gpu_err = Some(if started_slices > 0 {
                        repair_row = true;
                        self.recover_swap_victim(
                            copy_stream,
                            layer,
                            bank,
                            table,
                            item.swap.evict_expert,
                            dst_slot,
                            err,
                        )
                    } else {
                        err
                    });
                    break;
                }
            }
        }
        (layer_swaps, layer_bytes, row_flushed, repair_row, gpu_err)
    }

    fn finish_triple_vmm_leases(
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        bank_bufs: [&DeviceBuffer; 3],
        vmm_leases: [Option<VmmBackingLease>; 3],
        enqueue_res: Result<bool, (usize, EngError)>,
    ) -> Result<bool, (usize, EngError)> {
        let mut fence_err: Option<EngError> = None;
        let [l0, l1, l2] = vmm_leases;
        let started_count = match &enqueue_res {
            Ok(_) => 3usize,
            Err((started, _)) => *started,
        };
        for (idx, (buf, lease)) in [(bank_bufs[0], l0), (bank_bufs[1], l1), (bank_bufs[2], l2)]
            .into_iter()
            .enumerate()
        {
            if idx < started_count {
                if let Err(err) = finish_buf_vmm_lease(ctx, copy_stream, buf, lease)
                    && fence_err.is_none()
                {
                    fence_err = Some(err);
                }
            } else {
                drop(lease);
            }
        }
        match (enqueue_res, fence_err) {
            (Err((started, cause)), Some(err)) => {
                tracing::warn!(
                    operation = "moe_evict_swap",
                    ?err,
                    "copy lease fence also failed"
                );
                Err((started, cause))
            }
            (Ok(_), Some(err)) => Err((started_count, err)),
            (res, None) => res,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_async_slot_row(
        &self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        slot_row_dev: &DeviceBuffer,
        stage: &mut StageBackend<'_>,
        table: &LayerBlockTable,
        gpu_err: &mut Option<EngError>,
        row_flushed: bool,
        repair_row: bool,
        committed: &mut Vec<crate::family::mem::moe_evict::ExpertSwap>,
        layer_swaps: Vec<crate::family::mem::moe_evict::ExpertSwap>,
        shared_cost: Option<&Arc<SharedResourceCost>>,
    ) -> bool {
        committed.extend(layer_swaps);
        if !row_flushed || repair_row {
            let row_bytes = encode_i32s(table.block_to_slot().unwrap_or(&[]));
            let row_res = if gpu_err.is_some() {
                // A trailing row may have reached the device even when its
                // completion marker failed. Publish only the committed prefix.
                slot_row_dev.write_at(copy_stream, 0, &row_bytes)
            } else if row_bytes.len() <= stage.ring_slot_bytes() {
                slot_row_dev.range(0, row_bytes.len()).and_then(|dst| {
                    stage.enqueue_from_host_slice(ctx, copy_stream, dst, &row_bytes, shared_cost)
                })
            } else {
                slot_row_dev.write_at(copy_stream, 0, &row_bytes)
            };
            if let Err(err) = row_res {
                self.slot_row_sync_failed.set(true);
                record_swap_failure(gpu_err, "slot_row", err);
                return false;
            }
        }
        true
    }

    /// Synchronous fallback (`FIFI_MOE_EVICT_ASYNC_STAGE=0` or CPU Mailbox armed).
    fn rebalance_swaps_sync(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        by_layer: BTreeMap<usize, Vec<StagedRebalanceSwap>>,
        host_tmp: &[u8],
        epoch: u64,
        pre_read_ok: bool,
    ) -> Result<
        (
            Vec<crate::family::mem::moe_evict::ExpertSwap>,
            Option<EngError>,
        ),
        EngError,
    > {
        let mut committed = Vec::new();
        let mut gpu_err: Option<EngError> = None;

        stream.synchronize()?;
        self.finish_decode_after_sync(ctx, stream)?;
        self.drain_cold_stages();

        // Pre-size pinned transfer buffer across ALL layers before mutating any layer so an
        // allocation failure cannot abort mid-batch after earlier layers committed GPU writes.
        let max_slice_all = by_layer
            .keys()
            .map(|&l| self.layers[l].slice_bytes.into_iter().max().unwrap_or(0))
            .max()
            .unwrap_or(0);
        let mut pinned_slot = self.transfer_pinned.borrow_mut();
        if pinned_slot.as_ref().is_none_or(|b| b.len() < max_slice_all) {
            *pinned_slot = Some(ctx.pinned_buf(max_slice_all)?);
        }
        let pinned = pinned_slot.as_mut().expect("allocated above");

        let mut total_h2d_bytes = 0u64;
        let mut total_h2d_us = 0u64;

        let shared_cost = self.shared_cost_arc();
        let pcie_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));

        for (layer_idx, staged_list) in by_layer {
            let layer = &self.layers[layer_idx];
            let LayerResidency::Compacted {
                bank,
                slot_row_dev,
                block_table,
                ..
            } = &layer.residency
            else {
                continue;
            };
            let [s0, s1, s2] = layer.slice_bytes;
            let expert_bytes = (s0 + s1 + s2) as u64;
            let mut table = block_table.borrow_mut();
            let mut layer_swaps = Vec::new();
            for item in staged_list {
                let dst_slot = item.slot as usize;
                // Pre-validate all 3 device ranges BEFORE issuing slice 0.
                let bank_bufs = [
                    bank.gate().buffer(),
                    bank.up().buffer(),
                    bank.down().buffer(),
                ];
                let [l0, l1, l2] =
                    match Self::acquire_triple_vmm_leases(bank_bufs, dst_slot, layer.slice_bytes) {
                        Ok(l) => l,
                        Err(err) => {
                            gpu_err = Some(err);
                            break;
                        }
                    };
                let started = Instant::now();
                let mut copied = 0u64;
                let mut swap_ok = true;
                for (which, buf, lease) in [
                    (0usize, bank_bufs[0], l0),
                    (1usize, bank_bufs[1], l1),
                    (2usize, bank_bufs[2], l2),
                ] {
                    let n = layer.slice_bytes[which];
                    let off = item.host_offsets[which];
                    let copy_res = (|| -> Result<(), EngError> {
                        let dst = buf.range_or_leased(lease.as_ref(), dst_slot * n, n)?;
                        pinned.write(0, &host_tmp[off..off + n])?;
                        let queued = ctx.copy_from_pinned(stream, pinned, 0, dst);
                        pinned.synchronize_after_enqueue(stream, queued)
                    })();
                    let fence_res = finish_buf_vmm_lease(ctx, stream, buf, lease);
                    if let Err(err) = copy_res.and(fence_res) {
                        // Even the first slice may have enqueued before a fence failed.
                        gpu_err = Some(self.recover_swap_victim(
                            stream,
                            layer,
                            bank,
                            &mut table,
                            item.swap.evict_expert,
                            dst_slot,
                            err,
                        ));
                        swap_ok = false;
                        break;
                    }
                    copied = copied.saturating_add(n as u64);
                }
                if !swap_ok {
                    break;
                }
                let us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                if let Err(err) = table.migrate_block_in_place(
                    item.swap.evict_expert as u32,
                    item.swap.promote_expert as u32,
                    expert_bytes,
                    0,
                    epoch,
                ) {
                    gpu_err = Some(self.recover_swap_victim(
                        stream,
                        layer,
                        bank,
                        &mut table,
                        item.swap.evict_expert,
                        dst_slot,
                        err,
                    ));
                    break;
                }
                total_h2d_bytes = total_h2d_bytes.saturating_add(copied);
                total_h2d_us = total_h2d_us.saturating_add(us.max(1));
                layer_swaps.push(item.swap);
            }
            if !layer_swaps.is_empty() {
                committed.extend(layer_swaps);
                let row_bytes = encode_i32s(table.block_to_slot().unwrap_or(&[]));
                if let Err(err) = slot_row_dev.write_at(stream, 0, &row_bytes) {
                    self.slot_row_sync_failed.set(true);
                    record_swap_failure(&mut gpu_err, "slot_row", err);
                    break;
                }
            }
            if gpu_err.is_some() {
                break;
            }
        }

        drop(pcie_guard);

        if total_h2d_bytes > 0 && gpu_err.is_none() && pre_read_ok {
            self.controller
                .borrow_mut()
                .record_pcie_bandwidth_sample(total_h2d_bytes, total_h2d_us);
        }
        Ok((committed, gpu_err))
    }

    fn require_usable_swap_backing(&self) -> Result<(), EngError> {
        if self.swap_backing_unusable.get() {
            return Err(EngError::Backend {
                operation: "moe_evict_swap",
                message: "expert swap backing is unverified; rebuild the store before reuse".into(),
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn recover_swap_victim(
        &self,
        stream: &DeviceStream,
        layer: &LayerEntry,
        bank: &ExpertBank,
        table: &mut LayerBlockTable,
        expert: usize,
        slot: usize,
        cause: EngError,
    ) -> EngError {
        let restored = (|| {
            stream.synchronize()?;
            #[cfg(test)]
            if FAIL_SWAP_VICTIM_READ.replace(false) {
                return Err(EngError::Checkpoint(
                    "injected victim checkpoint read failure".into(),
                ));
            }
            let mut bytes = Vec::new();
            for (which, weight) in [bank.gate(), bank.up(), bank.down()]
                .into_iter()
                .enumerate()
            {
                let n = layer.slice_bytes[which];
                bytes.resize(n, 0);
                self.read_expert_slice(layer, which, expert, &mut bytes)?;
                weight.buffer().write_at(stream, slot * n, &bytes)?;
            }
            Ok::<_, EngError>(())
        })();
        if let Err(err) = restored {
            // Do not return physical credits, even for an unmapped logical slot.
            self.swap_backing_unusable.set(true);
            let _ = table.poison_slot(slot);
            tracing::error!(
                operation = "moe_evict_swap",
                ?err,
                "expert backing recovery failed"
            );
        }
        cause
    }

    pub(crate) fn is_mailbox_armed(&self) -> bool {
        self.mailbox_armed.get()
    }

    /// Arms the background mailbox server before a single-token CUDA Graph decode step with at
    /// least one compacted layer. It is a no-op with all layers full.
    pub(crate) fn prepare_decode_step(&self) {
        if self.any_compacted()
            && !self.has_cassette_overrides()
            && !self.swap_backing_unusable.get()
            && !self.slot_row_sync_failed.get()
            && !self.mailbox_armed.get()
            && let Some(server) = &self.mailbox_server
        {
            server.arm();
            self.mailbox_armed.set(true);
        }
    }

    /// Disarms the mailbox server and checks device `ctrl[2..4]` and tiered `word` using one
    /// coalesced pinned D2H batch and a single event wait. This eliminates the two blocking
    /// `DeviceBuffer::read_at` stream synchronizations and heap staging allocations per armed
    /// decode step. It is safe to call without a prior `stream.synchronize()` because both pinned
    /// copies are stream-ordered behind earlier work on `stream`.
    pub(crate) fn finish_decode_after_sync(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        self.harvest_stage_timings();
        if !self.mailbox_armed.replace(false) {
            return Ok(());
        }
        // Enqueue `ctrl[2]` (sequence counter at +16), `ctrl[3]` (LRU visit sequence at +24), and
        // `word` (+0) into the reusable pinned buffer and wait on a single event so `server.collect`
        // waits for the exact count answered on this step without two extra `cuStreamSynchronize`
        // round-trips or pageable staging allocations.
        let status_res = {
            let mut pin = self.scratch.ids_pinned.borrow_mut();
            let enqueue_res = (|| {
                ctx.copy_to_pinned(stream, self.scratch.ctrl.range(16, 16)?, &mut pin, 0)?;
                ctx.copy_to_pinned(stream, self.scratch.word.range(0, 4)?, &mut pin, 16)?;
                stream.record(&self.scratch.read_event)
            })();
            if let Err(err) = enqueue_res {
                let _ = pin.synchronize(stream);
                Err(err)
            } else {
                PinnedBuf::wait_all(&mut [&mut pin], &self.scratch.read_event).and_then(|()| {
                    let mut status_bytes = [0u8; 20];
                    pin.read(0, &mut status_bytes)?;
                    let seq = u64::from_le_bytes(status_bytes[0..8].try_into().expect("8 bytes"));
                    let visit =
                        u64::from_le_bytes(status_bytes[8..16].try_into().expect("8 bytes"));
                    let word =
                        i32::from_le_bytes(status_bytes[16..20].try_into().expect("4 bytes"));
                    Ok((seq, visit, word))
                })
            }
        };
        let (expected, visit_seq, word) = match status_res {
            Ok((seq_now, visit, word)) => (
                seq_now.saturating_sub(self.last_mailbox_seq.replace(seq_now)),
                visit,
                word,
            ),
            Err(_) => (0, 0, 0),
        };
        let mut server_err = None;
        if let Some(server) = &self.mailbox_server {
            let served = server.collect(expected);
            if served.served > 0 {
                let busy_us = served.busy.as_micros().min(u128::from(u64::MAX)) as u64;
                self.controller
                    .borrow_mut()
                    .record_mailbox_decode_miss(served.served, busy_us);
            }
            if let Some(err) = served.first_error {
                server_err = Some(EngError::Backend {
                    operation: "moe_evict_mailbox",
                    message: format!("cold-expert mailbox server error: {err:?}"),
                });
            }
        }
        status_res?;
        if let Some(err) = server_err {
            return Err(err);
        }
        if visit_seq >= LRU_VISIT_WRAP_THRESHOLD {
            let seed_base = (self.dims.experts as u64).to_le_bytes();
            let mut reset_res = self.scratch.ctrl.write_at(stream, 24, &seed_base);
            if reset_res.is_ok() {
                for layer in &self.layers {
                    if let LayerResidency::Compacted {
                        bank,
                        last_seen_dev,
                        ..
                    } = &layer.residency
                    {
                        reset_res = last_seen_dev.write_at(
                            stream,
                            0,
                            &seed_last_seen_bytes(bank.slots_of()),
                        );
                        if reset_res.is_err() {
                            break;
                        }
                    }
                }
            }
            if let Err(err) = reset_res {
                self.slot_row_sync_failed.set(true);
                return Err(err);
            }
        }
        if word != 0 {
            let _ = self.scratch.word.zero_at(stream, 0, 4);
            return Err(EngError::Backend {
                operation: "moe_evict_mailbox",
                message: format!("device tiered classify/wait fault (word=0x{word:x})"),
            });
        }
        Ok(())
    }

    fn build_raw_stage_pool_plan(&self) -> Result<RawStagePoolPlan, EngError> {
        let reserve = self.controller.borrow().config().staging_reserve_bytes;
        let triples: Vec<[usize; 3]> = self.layers.iter().map(|l| l.slice_bytes).collect();
        RawStagePoolPlan::new(reserve, self.dims.used, RING_BATCH, RING_DEPTH, &triples)
    }

    fn missing_cold_quants(&self, target_quants: &[[GgufType; 3]]) -> Vec<[GgufType; 3]> {
        let stages = self.cold_stages.borrow();
        let mut missing = Vec::new();
        for &quant in target_quants {
            if !stages.iter().any(|s| s.quant == quant) && !missing.contains(&quant) {
                missing.push(quant);
            }
        }
        missing
    }

    /// Computes exact additional `(device_vram_bytes, host_pinned_bytes)` needed by
    /// [`Self::ensure_cold_runtime`] for `target_quants` using the same sizing helpers as
    /// runtime allocation (`RawStagePoolPlan::new` and `ColdStageBank::planned_bytes`).
    fn plan_additional_cold_staging(
        &self,
        target_quants: &[[GgufType; 3]],
    ) -> Result<(u64, u64), EngError> {
        if target_quants.is_empty() {
            return Ok((0, 0));
        }
        if self.raw_stage_pool {
            if self.raw_pool.borrow().is_some() {
                return Ok((0, 0));
            }
            let plan = self.build_raw_stage_pool_plan()?;
            return Ok((plan.total_device_bytes, plan.pinned_ring_total_bytes));
        }
        let mut vram = 0u64;
        let mut pinned = 0u64;
        for quant in self.missing_cold_quants(target_quants) {
            let geom = ExpertBankGeometry {
                hidden: self.dims.hidden,
                inter: self.dims.inner,
                top_k: self.dims.used,
                quant,
            };
            let (b_vram, _, b_pinned) = ColdStageBank::planned_bytes(geom, self.cold_cap)?;
            vram = vram.saturating_add(b_vram);
            pinned = pinned.saturating_add(b_pinned);
        }
        Ok((vram, pinned))
    }

    fn staging_cap_for_layer(&self, layer: &LayerEntry) -> usize {
        if let Some(pool) = self.raw_pool.borrow().as_ref() {
            return pool
                .layout_for_layer(layer)
                .map_or(self.cold_cap, |l| l.slots)
                .max(1);
        }
        self.cold_stages
            .borrow()
            .iter()
            .find(|s| s.quant == layer.geometry.quant)
            .map_or(self.cold_cap, |s| s.cap)
            .max(1)
    }

    fn ledger_outstanding_commitments(&self, free_vram: Option<u64>) -> u64 {
        self.resource_ledger().map_or(0, |l| {
            l.pressure_headroom(free_vram, 0, self.runtime_active_sessions.get().max(1))
                .outstanding_commitment_bytes
        })
    }

    /// Ensures cold-staging banks (one per distinct quant triple among compacted layers). With
    /// available single-file or split multi-shard mmap and routing geometry matching the mailbox
    /// protocol, it initializes `Mailbox` + `LayerServer`.
    fn ensure_cold_runtime(
        &mut self,
        ctx: &CudaContext,
        target_quants: &[[GgufType; 3]],
    ) -> Result<(), EngError> {
        {
            let mut copy_stream = self.copy_stream.borrow_mut();
            if copy_stream.is_none() {
                *copy_stream = Some(ctx.stream()?);
            }
        }
        if self.raw_stage_pool {
            let mut raw_opt = self.raw_pool.borrow_mut();
            if raw_opt.is_none() {
                let plan = self.build_raw_stage_pool_plan()?;
                let copy_guard = self.copy_stream.borrow();
                let cs = copy_guard.as_ref().expect("initialized above");
                *raw_opt = Some(RawStagePool::new(ctx, cs, plan)?);
            }
        } else {
            let missing = self.missing_cold_quants(target_quants);
            let mut new_banks = Vec::with_capacity(missing.len());
            for quant in missing {
                let geom = ExpertBankGeometry {
                    hidden: self.dims.hidden,
                    inter: self.dims.inner,
                    top_k: self.dims.used,
                    quant,
                };
                new_banks.push(ColdStageBank::new(ctx, geom, self.cold_cap)?);
            }
            self.cold_stages.borrow_mut().extend(new_banks);
        }
        let standard_block_indices: Option<Vec<usize>> = self
            .layers
            .iter()
            .map(|entry| {
                let idx = entry.names[0]
                    .strip_prefix("blk.")?
                    .strip_suffix(".ffn_gate_exps.weight")?
                    .parse::<usize>()
                    .ok()?;
                (entry.names[1] == format!("blk.{idx}.ffn_up_exps.weight")
                    && entry.names[2] == format!("blk.{idx}.ffn_down_exps.weight"))
                .then_some(idx)
            })
            .collect();
        let use_mailbox = self.controller.borrow().config().use_mailbox;
        if use_mailbox
            && self.mailbox.is_none()
            && self.dims.used <= MAX_TOP_K
            && let Some(block_indices) = standard_block_indices
            && !self.shard_regions.is_empty()
        {
            let shape = ExpertShape {
                hidden: self.dims.hidden,
                inter: self.dims.inner,
            };
            let locator = ExpertLocator::new_for_shards(
                self.gguf.header(),
                self.gguf.shard_lens(),
                &ExpertTensorNames::standard(),
                &block_indices,
                self.dims.experts,
                shape,
            );
            match (locator, ctx.mailbox(self.dims.hidden)) {
                (Ok(locator), Ok(mailbox)) => {
                    let threads =
                        std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
                    let pool = CpuPool::with_kernel_and_activation(
                        threads,
                        shape,
                        ExpertKernel::Q8g(
                            DotBackend::detect(),
                            crate::kernels::cuda::q8_quant_policy(),
                        ),
                        self.activation,
                    )
                    .map_err(|e| EngError::Backend {
                        operation: "moe_evict_pool",
                        message: format!("failed to spawn cold-expert CPU pool: {e:?}"),
                    })?;
                    let port = mailbox.port()?;
                    let server = LayerServer::spawn_shards(
                        MailboxAdapter(port),
                        locator,
                        self.shard_regions.clone(),
                        pool,
                        MAILBOX_POOL_TIMEOUT,
                    )
                    .map_err(|e| EngError::Backend {
                        operation: "moe_evict_server",
                        message: format!("failed to spawn mailbox server: {e:?}"),
                    })?;
                    self.mailbox = Some(mailbox);
                    self.mailbox_server = Some(server);
                }
                (Err(err), _) => {
                    eprintln!(
                        "expert_store: mailbox locator unavailable ({err:?}); compacted single-token decode will use GPU cold staging"
                    );
                }
                (_, Err(err)) => {
                    eprintln!(
                        "expert_store: device mailbox unavailable ({err:?}); compacted single-token decode will use GPU cold staging"
                    );
                }
            }
        }
        Ok(())
    }

    fn read_expert_slice(
        &self,
        layer: &LayerEntry,
        which: usize,
        expert: usize,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        let len = layer.slice_bytes[which];
        if out.len() != len {
            return Err(EngError::BadRequest(format!(
                "expert_store: slice len {} != expected {len}",
                out.len()
            )));
        }
        self.read_expert_slice_range(layer, which, expert, 0, out)
    }

    fn shared_cost_arc(&self) -> Option<Arc<SharedResourceCost>> {
        self.controller
            .try_borrow()
            .ok()
            .and_then(|ctrl| ctrl.shared_cost_arc())
    }

    fn read_stack_bytes_at(
        &self,
        layer: &LayerEntry,
        which: usize,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        let stack_total = (layer.n_experts as u64)
            .checked_mul(layer.slice_bytes[which] as u64)
            .ok_or_else(|| {
                EngError::BadRequest("expert_store: stack byte span overflows".into())
            })?;
        let end_off = offset
            .checked_add(out.len() as u64)
            .filter(|&end| end <= stack_total)
            .ok_or_else(|| {
                EngError::BadRequest("expert_store: coalesced range exceeds stack bytes".into())
            })?;
        let _ = end_off;
        let shared_cost = self.shared_cost_arc();
        let _nvme_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::NvmeRead));
        if let Some(src) =
            layer.mapped_slice(&self.gguf, self.region.as_ref(), which, offset, out.len())?
        {
            out.copy_from_slice(src);
        } else {
            self.gguf.read_range_parallel(
                &layer.names[which],
                offset,
                out,
                crate::family::project::cuda::load_read_threads(),
            )?;
        }
        overlay_stack_range(
            &self.cassette_overrides.borrow(),
            layer.routed_idx,
            which,
            layer.slice_bytes[which],
            offset,
            out,
        );
        Ok(())
    }

    fn read_expert_slice_range(
        &self,
        layer: &LayerEntry,
        which: usize,
        expert: usize,
        chunk_offset: usize,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        let slice_bytes = layer.slice_bytes[which];
        let chunk_end = chunk_offset
            .checked_add(out.len())
            .filter(|&end| end <= slice_bytes)
            .ok_or_else(|| {
                EngError::BadRequest("expert_store: chunk range exceeds slice bytes".into())
            })?;
        let _ = chunk_end;
        let offset = (expert as u64)
            .checked_mul(slice_bytes as u64)
            .and_then(|base| base.checked_add(chunk_offset as u64))
            .ok_or_else(|| EngError::BadRequest("expert_store: slice offset overflows".into()))?;
        self.read_stack_bytes_at(layer, which, offset, out)
    }

    fn ensure_transfer_uploader<'a>(
        uploader_cell: &'a RefCell<Option<PinnedUploader>>,
        ctx: &CudaContext,
        min_chunk_bytes: usize,
    ) -> Result<std::cell::RefMut<'a, PinnedUploader>, EngError> {
        let desired = min_chunk_bytes.clamp(4096, PinnedUploader::DEFAULT_CHUNK_BYTES);
        let mut slot = uploader_cell.borrow_mut();
        if slot.as_ref().is_none_or(|u| u.chunk_bytes() < desired) {
            if let Ok(facts) = HostFacts::read("expert transfer uploader", "CompactedExpertStore") {
                facts.admit_payload(
                    (desired as u64).saturating_mul(2),
                    "expert transfer pinned uploader",
                )?;
            }
            *slot = Some(PinnedUploader::new(ctx, desired)?);
        }
        Ok(std::cell::RefMut::map(slot, |opt| {
            opt.as_mut().expect("uploader allocated above")
        }))
    }

    /// Streams `(dst_slot, expert)` uploads for all 3 stacks (`gate`, `up`, `down`). With
    /// `self.async_cold_staging` active, it uses the shared double-buffered [`PinnedUploader`].
    /// That path coalesces contiguous `(expert, dst_slot)` runs up to
    /// `COALESCED_TRANSFER_CHUNK_BYTES` on file/mmap reads to avoid small-copy amplification. With
    /// `FIFI_MOE_EVICT_ASYNC_STAGE=0`, it uses the same-binary synchronous control.
    fn upload_bank_slots(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer: &LayerEntry,
        bank: &ExpertBank,
        uploads: &[(usize, usize)],
        staged_bytes: Option<&[u8]>,
    ) -> Result<(u64, u64), EngError> {
        if uploads.is_empty() {
            return Ok((0, 0));
        }
        let max_slice = layer.slice_bytes.into_iter().max().unwrap_or(0);
        let started = Instant::now();
        let mut copied = 0u64;
        if self.async_cold_staging {
            let mut uploader =
                Self::ensure_transfer_uploader(&self.transfer_uploader, ctx, max_slice)?;
            let shared_cost = self.shared_cost_arc();
            let pcie_guard = shared_cost
                .as_deref()
                .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
            let res = (|| -> Result<(), EngError> {
                let [s0, s1, s2] = layer.slice_bytes;
                let expert_bytes = s0 + s1 + s2;
                let offsets = [0usize, s0, s0 + s1];
                if let Some(staged) = staged_bytes {
                    for (slot_idx, &(dst_slot, _expert)) in uploads.iter().enumerate() {
                        for (which, dst_buf) in [
                            (0usize, bank.gate().buffer()),
                            (1usize, bank.up().buffer()),
                            (2usize, bank.down().buffer()),
                        ] {
                            let n = layer.slice_bytes[which];
                            let base = slot_idx * expert_bytes + offsets[which];
                            uploader.upload(ctx, dst_buf, dst_slot * n, &staged[base..base + n])?;
                            copied = copied.saturating_add(n as u64);
                        }
                    }
                } else {
                    let pairs: Vec<(usize, usize)> = uploads
                        .iter()
                        .map(|&(dst_slot, expert)| (expert, dst_slot))
                        .collect();
                    for (which, dst_buf) in [
                        (0usize, bank.gate().buffer()),
                        (1usize, bank.up().buffer()),
                        (2usize, bank.down().buffer()),
                    ] {
                        let (runs, _) = plan_coalesced_slot_copies(
                            &pairs,
                            layer.slice_bytes[which],
                            COALESCED_TRANSFER_CHUNK_BYTES,
                        )?;
                        for run in runs {
                            let byte_len = usize::try_from(run.byte_len).map_err(|_| {
                                EngError::BadRequest(
                                    "expert_store: coalesced upload length overflows usize".into(),
                                )
                            })?;
                            let dst_off = usize::try_from(run.dst_offset).map_err(|_| {
                                EngError::BadRequest(
                                    "expert_store: coalesced dst offset overflows usize".into(),
                                )
                            })?;
                            let src_off = run.src_offset;
                            uploader.upload_with(
                                ctx,
                                dst_buf,
                                dst_off,
                                byte_len,
                                |chunk_off, buf| {
                                    self.read_stack_bytes_at(
                                        layer,
                                        which,
                                        src_off.saturating_add(chunk_off as u64),
                                        buf,
                                    )
                                },
                            )?;
                            copied = copied.saturating_add(run.byte_len);
                        }
                    }
                }
                uploader.finish()
            })();
            if let Err(err) = res {
                let _ = uploader.finish();
                drop(pcie_guard);
                return Err(err);
            }
            drop(pcie_guard);
            let us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            return Ok((copied, us.max(1)));
        }

        for (slot_idx, &(dst_slot, expert)) in uploads.iter().enumerate() {
            let (b, _u) = if let Some(staged) = staged_bytes {
                self.fill_bank_slot_from_staged(
                    ctx, stream, layer, bank, dst_slot, slot_idx, staged,
                )?
            } else {
                self.fill_bank_slot_from_file(ctx, stream, layer, bank, dst_slot, expert)?
            };
            copied = copied.saturating_add(b);
        }
        let us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        Ok((copied, us.max(1)))
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_bank_slot_from_staged(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer: &LayerEntry,
        bank: &ExpertBank,
        dst_slot: usize,
        staged_idx: usize,
        staged: &[u8],
    ) -> Result<(u64, u64), EngError> {
        let [s0, s1, s2] = layer.slice_bytes;
        let max_slice = s0.max(s1).max(s2);
        let expert_bytes = s0 + s1 + s2;
        let mut pinned_slot = self.transfer_pinned.borrow_mut();
        if pinned_slot.as_ref().is_none_or(|b| b.len() < max_slice) {
            *pinned_slot = Some(ctx.pinned_buf(max_slice)?);
        }
        let pinned = pinned_slot.as_mut().expect("allocated above");
        let offsets = [0usize, s0, s0 + s1];
        let shared_cost = self.shared_cost_arc();
        let _pcie_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
        let started = Instant::now();
        let mut copied = 0u64;
        for (which, dst_buf) in [
            (0usize, bank.gate().buffer()),
            (1usize, bank.up().buffer()),
            (2usize, bank.down().buffer()),
        ] {
            let n = layer.slice_bytes[which];
            let off = staged_idx * expert_bytes + offsets[which];
            pinned.write(0, &staged[off..off + n])?;
            let lease = acquire_buf_vmm_lease(dst_buf, dst_slot * n, n)?;
            let copy_res = (|| -> Result<(), EngError> {
                let dst = dst_buf.range_or_leased(lease.as_ref(), dst_slot * n, n)?;
                let queued = ctx.copy_from_pinned(stream, pinned, 0, dst);
                pinned.synchronize_after_enqueue(stream, queued)
            })();
            let fence_res = finish_buf_vmm_lease(ctx, stream, dst_buf, lease);
            copy_res?;
            fence_res?;
            copied = copied.saturating_add(n as u64);
        }
        let us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        Ok((copied, us.max(1)))
    }

    fn fill_bank_slot_from_file(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer: &LayerEntry,
        bank: &ExpertBank,
        dst_slot: usize,
        expert: usize,
    ) -> Result<(u64, u64), EngError> {
        let [s0, s1, s2] = layer.slice_bytes;
        let max_slice = s0.max(s1).max(s2);
        let total_slice_bytes = s0
            .checked_add(s1)
            .and_then(|v| v.checked_add(s2))
            .ok_or_else(|| {
                EngError::BadRequest("expert_store: expert slice bytes overflow".into())
            })?;
        // Admit and grow `transfer_host_buf` before borrowing `transfer_pinned` so an immediate
        // `sync_resource_ledger` after growth never encounters an active RefCell borrow and
        // publishes the grown capacity even if a subsequent file read fails.
        let grew_host_buf = {
            let mut host_tmp = self.transfer_host_buf.borrow_mut();
            self.admit_and_resize_transfer_host_buf_in_place(
                &mut host_tmp,
                total_slice_bytes,
                "expert_store sync-fill host buffer",
            )?
        };
        if grew_host_buf {
            self.sync_resource_ledger(false);
        }
        let mut pinned_slot = self.transfer_pinned.borrow_mut();
        if pinned_slot.as_ref().is_none_or(|b| b.len() < max_slice) {
            *pinned_slot = Some(ctx.pinned_buf(max_slice)?);
        }
        let pinned = pinned_slot.as_mut().expect("allocated above");
        let mut host_tmp = self.transfer_host_buf.borrow_mut();
        // Pre-read all 3 slices (gate, up, down) into host memory BEFORE issuing any H2D copy
        // into `bank` so any file/mmap read failure never leaves a torn mixed-expert slot.
        // (`read_expert_slice` -> `read_stack_bytes_at` holds the `NvmeRead` transfer guard.)
        let offsets = [0usize, s0, s0 + s1];
        let read_started = Instant::now();
        for (which, &off) in offsets.iter().enumerate() {
            let n = layer.slice_bytes[which];
            self.read_expert_slice(layer, which, expert, &mut host_tmp[off..off + n])?;
        }
        let read_us = read_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if let Ok(mut ctrl) = self.controller.try_borrow_mut() {
            let contention = self.rebalance_context(false, &ctrl).contention;
            ctrl.record_host_backing_read(total_slice_bytes as u64, read_us, contention);
        }
        let shared_cost = self.shared_cost_arc();
        let _pcie_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
        let started = Instant::now();
        let mut copied = 0u64;
        for (which, dst_buf) in [
            (0usize, bank.gate().buffer()),
            (1usize, bank.up().buffer()),
            (2usize, bank.down().buffer()),
        ] {
            let n = layer.slice_bytes[which];
            let off = offsets[which];
            pinned.write(0, &host_tmp[off..off + n])?;
            let lease = acquire_buf_vmm_lease(dst_buf, dst_slot * n, n)?;
            let copy_res = (|| -> Result<(), EngError> {
                let dst = dst_buf.range_or_leased(lease.as_ref(), dst_slot * n, n)?;
                let queued = ctx.copy_from_pinned(stream, pinned, 0, dst);
                pinned.synchronize_after_enqueue(stream, queued)
            })();
            let fence_res = finish_buf_vmm_lease(ctx, stream, dst_buf, lease);
            copy_res?;
            fence_res?;
            copied = copied.saturating_add(n as u64);
        }
        let us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        Ok((copied, us.max(1)))
    }

    fn ordered_plan_layers(&self, plan: &EvictPlan) -> Vec<(usize, Vec<usize>, Vec<usize>)> {
        let mut by_layer: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
        for m in &plan.to_evict {
            if m.layer < self.layers.len() {
                by_layer.entry(m.layer).or_default().0.push(m.expert);
            }
        }
        for m in &plan.to_restore {
            if m.layer < self.layers.len() {
                by_layer.entry(m.layer).or_default().1.push(m.expert);
            }
        }
        // Migrate layers that free the most VRAM first so freed headroom expands `free_now`
        // immediately and enables zero-PCIe fast D2D compaction on all subsequent layers.
        let mut ordered_layers: Vec<(usize, Vec<usize>, Vec<usize>)> = by_layer
            .into_iter()
            .map(|(l, (ev, re))| (l, ev, re))
            .collect();
        ordered_layers.sort_by_key(|(l, ev, re)| {
            let net_bytes =
                (ev.len() as i128 - re.len() as i128) * i128::from(self.layers[*l].expert_bytes());
            (std::cmp::Reverse(net_bytes), *l)
        });
        ordered_layers
    }

    fn layer_migration_candidate(
        &self,
        layer_idx: usize,
        evicts: &[usize],
        restores: &[usize],
    ) -> (LayerMigrationCandidate, Vec<u16>) {
        let entry = &self.layers[layer_idx];
        let n_experts = entry.n_experts;
        let mut keep = self.controller.borrow().layer_keep_mask(layer_idx);
        for &e in evicts {
            if e < n_experts {
                keep[e] = false;
            }
        }
        for &e in restores {
            if e < n_experts {
                keep[e] = true;
            }
        }
        let target_kept: Vec<u16> = keep
            .iter()
            .enumerate()
            .filter_map(|(e, &k)| k.then_some(e as u16))
            .collect();
        let cand = LayerMigrationCandidate {
            layer: layer_idx,
            n_experts,
            top_k: self.dims.used,
            already_full: matches!(entry.residency, LayerResidency::Full(_)),
            target_slots: target_kept.len(),
            old_vram_bytes: entry.current_vram_bytes(),
            expert_bytes: entry.expert_bytes(),
            slot_row_bytes: (n_experts as u64).saturating_mul(std::mem::size_of::<i32>() as u64),
            active_readers: entry.active_readers(),
            vmm_in_place: entry.vmm_geometry(),
        };
        (cand, target_kept)
    }

    /// Test wrapper: reads the outstanding ledger commitments and calls
    /// `apply_plan_with_protected`, which holds the contract.
    #[cfg(test)]
    pub(crate) fn apply_plan(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &MoeHeatEpochTracker,
        plan: &EvictPlan,
    ) -> Result<(AppliedMigration, Option<EngError>), EngError> {
        let free_now = ctx.memory_info().ok().map(|m| m.free as u64);
        let protected = self.ledger_outstanding_commitments(free_now);
        self.apply_plan_with_protected(ctx, stream, heat, plan, protected)
    }

    /// Executes a planned physical migration on the device, protecting `protected_commitments`
    /// bytes of current `ResourceLedger` commitments.
    ///
    /// CONTRACT: caller MUST have invalidated every CUDA Graph referencing this store (active step
    /// AND every inactive `LoopPart`) before calling this method. `protected_commitments` MUST be
    /// the outstanding commitment in bytes that the migration must leave free. The method
    /// synchronizes `stream` itself before it changes residency, so a caller needs no sync of its
    /// own.
    ///
    /// Returns `Ok((migration, partial_err))` after layer iteration. `apply_reclaim` and
    /// `apply_restore` take the cell counts from `migration`, and `PooledSessions` reconciles
    /// `CellPool` with them after a partial failure too (`partial_err.is_some()`). The
    /// `evict_whole_layers_for_headroom`, `promote_whole_layers_for_headroom` and
    /// `evict_specific_layers` callers do not reconcile `CellPool`.
    pub(crate) fn apply_plan_with_protected(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &MoeHeatEpochTracker,
        plan: &EvictPlan,
        protected_commitments: u64,
    ) -> Result<(AppliedMigration, Option<EngError>), EngError> {
        self.require_usable_swap_backing()?;
        if plan.is_noop() {
            let rep = self.controller.borrow().report();
            return Ok((
                AppliedMigration {
                    layers_changed: 0,
                    evicted_delta: 0,
                    restored_delta: 0,
                    net_reclaimed_before: rep.net_reclaimed_bytes,
                    net_reclaimed_after: rep.net_reclaimed_bytes,
                    unlocked_cells_before: rep.net_extra_kv_cells as usize,
                    unlocked_cells_after: rep.net_extra_kv_cells as usize,
                },
                None,
            ));
        }
        stream.synchronize()?;
        self.finish_decode_after_sync(ctx, stream)?;
        // Drain any asynchronous cold-stage / E1.2 hot-swap work on `copy_stream` before
        // migrating or unmapping any layer so multi-stream VMM fences are strictly quiescent.
        self.drain_cold_stages();

        let before = self.controller.borrow().report();
        let ordered_layers = self.ordered_plan_layers(plan);

        // On a full-restoration plan (`restore_bytes >= gross_evicted_bytes`), release cold
        // staging BEFORE migrating layers so its VRAM is available to `migrate_layer`.
        // On compaction plans, compact layers FIRST (freeing `old - new` VRAM immediately before
        // allocating any newly needed cold staging banks) so the first eviction avoids an
        // unnecessary `staging_vram` temporary peak during `fast_d2d`.
        let full_restore_plan = plan.to_evict.is_empty()
            && !plan.to_restore.is_empty()
            && plan.restore_bytes >= before.gross_evicted_bytes;
        if full_restore_plan {
            self.drain_cold_stages();
            self.cold_stages.borrow_mut().clear();
            *self.raw_pool.borrow_mut() = None;
        }

        let mut committed_evict = Vec::new();
        let mut committed_restore = Vec::new();
        let mut layers_changed = 0usize;
        let mut first_err: Option<EngError> = None;

        for (layer_idx, evicts, restores) in &ordered_layers {
            let layer_idx = *layer_idx;
            let res = self.migrate_layer(
                ctx,
                stream,
                layer_idx,
                evicts,
                restores,
                protected_commitments,
            );
            if apply_layer_migrate_outcome(
                res,
                layer_idx,
                plan,
                &mut layers_changed,
                &mut committed_evict,
                &mut committed_restore,
                &mut first_err,
            ) {
                break;
            }
        }

        if !committed_evict.is_empty() || !committed_restore.is_empty() {
            let sub_plan = EvictPlan {
                reason: plan.reason,
                epoch: plan.epoch,
                gross_evict_bytes: committed_evict.iter().map(|m| m.bytes).sum(),
                restore_bytes: committed_restore.iter().map(|m| m.bytes).sum(),
                to_evict: committed_evict.clone(),
                to_restore: committed_restore.clone(),
                resulting_net_reclaimed_bytes: plan.resulting_net_reclaimed_bytes,
                projected_decode_reload_us_per_tok: plan.projected_decode_reload_us_per_tok,
                projected_prefill_bytes_per_k_tok: plan.projected_prefill_bytes_per_k_tok,
            };
            self.controller
                .borrow_mut()
                .commit_plan_with_heat(&sub_plan, heat, self.max_rows);
        }

        self.compacted_layers = self.layers.iter().filter(|l| l.is_compacted()).count();
        let compacted_quants: Vec<[GgufType; 3]> = self
            .layers
            .iter()
            .filter(|l| l.is_compacted())
            .map(|l| l.geometry.quant)
            .collect();
        let stage_missing = if self.raw_stage_pool {
            self.raw_pool.borrow().is_none()
        } else {
            !self.missing_cold_quants(&compacted_quants).is_empty()
        };
        if self.compacted_layers == 0 {
            // All layers back to Full: drain and physically release cold staging banks too.
            self.drain_cold_stages();
            self.slot_row_sync_failed.set(false);
            self.cold_stages.borrow_mut().clear();
            *self.raw_pool.borrow_mut() = None;
        } else if stage_missing {
            // Ensure cold staging covers every compacted layer's quant triple (first compaction,
            // new mixed-quant triple, or partial full-restore fallback).
            if let Err(err) = self.ensure_cold_runtime(ctx, &compacted_quants) {
                first_err = Some(EngError::Backend {
                    operation: "moe_evict_stage_restore",
                    message: format!(
                        "failed to allocate cold staging bank for compacted layers: {err:?}"
                    ),
                });
            }
        }

        let after = self.controller.borrow().report();
        self.sync_resource_ledger(false);
        Ok((
            AppliedMigration {
                layers_changed,
                evicted_delta: committed_evict.len(),
                restored_delta: committed_restore.len(),
                net_reclaimed_before: before.net_reclaimed_bytes,
                net_reclaimed_after: after.net_reclaimed_bytes,
                unlocked_cells_before: before.net_extra_kv_cells as usize,
                unlocked_cells_after: after.net_extra_kv_cells as usize,
            },
            first_err,
        ))
    }

    /// Derives exact per-layer migration candidates and additional/released cold-staging bytes
    /// for `plan` using the same sizing helpers consumed by [`Self::ensure_cold_runtime`] and
    /// [`Self::migrate_layer`].
    fn plan_staging_geometry(
        &self,
        plan: &EvictPlan,
    ) -> Result<PlanStagingGeometry, MigrationInfeasibility> {
        let before = self.controller.borrow().report();
        let ordered = self.ordered_plan_layers(plan);
        let full_restore_plan = plan.to_evict.is_empty()
            && !plan.to_restore.is_empty()
            && plan.restore_bytes >= before.gross_evicted_bytes;
        let released_staging_vram_bytes = if full_restore_plan {
            self.staging_vram_bytes()
        } else {
            0
        };
        let target_quants: Vec<[GgufType; 3]> = if !plan.to_evict.is_empty() {
            ordered
                .iter()
                .map(|(l, _, _)| self.layers[*l].geometry.quant)
                .collect()
        } else {
            Vec::new()
        };
        let (additional_staging_vram_bytes, additional_staging_host_pinned_bytes) =
            if !target_quants.is_empty() {
                self.plan_additional_cold_staging(&target_quants)
                    .map_err(|_| MigrationInfeasibility::InsufficientVramForStaging {
                        available_bytes: 0,
                        required_bytes: u64::MAX,
                    })?
            } else {
                (0, 0)
            };
        let candidates: Vec<LayerMigrationCandidate> = ordered
            .iter()
            .map(|(l, ev, re)| self.layer_migration_candidate(*l, ev, re).0)
            .collect();
        Ok(PlanStagingGeometry {
            candidates,
            additional_staging_vram_bytes,
            additional_staging_host_pinned_bytes,
            released_staging_vram_bytes,
        })
    }

    /// Single authoritative pre-disruption feasibility evaluator for eviction, mixed, and restore
    /// [`EvictPlan`]s. Shares [`Self::plan_staging_geometry`] and [`decide_layer_migration_mode`]
    /// with [`Self::apply_plan_with_protected`] / [`Self::migrate_layer`] so planner and executor
    /// never diverge.
    pub(crate) fn assess_plan_feasibility(
        &self,
        ctx: &CudaContext,
        plan: &EvictPlan,
        protected_commitments: u64,
        require_positive_net_recovery: bool,
    ) -> Result<PlanFeasibilityReport, MigrationInfeasibility> {
        if self.swap_backing_unusable.get() {
            return Err(MigrationInfeasibility::BackingQuarantined);
        }
        let free_vram_bytes = ctx
            .memory_info()
            .ok()
            .and_then(|info| u64::try_from(info.free).ok())
            .unwrap_or(0);
        let geom = self.plan_staging_geometry(plan)?;
        let min_useful = self
            .kv_bytes_per_cell()
            .min(self.mean_expert_bytes())
            .max(1);
        let input = PlanFeasibilityInput {
            free_vram_bytes,
            protected_commitment_bytes: protected_commitments,
            additional_staging_vram_bytes: geom.additional_staging_vram_bytes,
            additional_staging_host_pinned_bytes: geom.additional_staging_host_pinned_bytes,
            released_staging_vram_bytes: geom.released_staging_vram_bytes,
            is_eviction_plan: !plan.to_evict.is_empty(),
            low_vram_shrink: self.low_vram_shrink,
            require_positive_net_recovery,
            min_useful_net_recovery_bytes: min_useful,
        };
        assess_migration_plan_feasibility(&geom.candidates, input, |bytes| {
            host_ram_admits(bytes, "expert migration pre-staging")
        })
    }

    /// Migrates one layer according to `decide_layer_migration_mode`.
    ///
    /// Return semantics preserve strict controller/residency consistency:
    /// - `Ok(None)`: layer migrated and committed cleanly.
    /// - `Ok(Some(post_err))`: layer residency **committed**, then a non-fatal post-commit error
    ///   occurred (e.g., partial tail `unmap_chunks` failure or `slot_row_dev` upload failure).
    ///   Callers MUST commit `layer_idx` into the controller before reporting `post_err`.
    /// - `Err(err)`: layer did **not** commit (aborted pre-mutation or rolled back cleanly).
    fn migrate_layer(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        evicts: &[usize],
        restores: &[usize],
        protected_commitments: u64,
    ) -> Result<Option<EngError>, EngError> {
        let (cand, target_kept) = self.layer_migration_candidate(layer_idx, evicts, restores);
        let free_now = ctx.memory_info().ok().map_or(0, |m| m.free as u64);
        let avail_vram = free_now.saturating_sub(protected_commitments);
        let mode = decide_layer_migration_mode(cand, avail_vram, self.low_vram_shrink, |bytes| {
            host_ram_admits(bytes, "expert migration pre-staging")
        })
        .map_err(MigrationInfeasibility::into_error)?;

        match mode {
            LayerMigrationMode::Noop => Ok(None),
            LayerMigrationMode::HostStagedFullRestore => {
                self.migrate_layer_host_staged_full_restore(ctx, stream, layer_idx, cand)
            }
            LayerMigrationMode::FastD2dFull => {
                self.migrate_layer_fast_d2d_full(ctx, stream, layer_idx, cand)
            }
            LayerMigrationMode::FastD2dCompact => {
                let (new_table, slot_row_bytes) = Self::build_compacted_layer_table(
                    layer_idx,
                    cand.n_experts,
                    cand.expert_bytes,
                    &target_kept,
                )?;
                self.migrate_layer_fast_d2d_compact(
                    ctx,
                    stream,
                    layer_idx,
                    cand,
                    &target_kept,
                    new_table,
                    &slot_row_bytes,
                )
            }
            LayerMigrationMode::HostStagedLowVramShrink => {
                let (new_table, slot_row_bytes) = Self::build_compacted_layer_table(
                    layer_idx,
                    cand.n_experts,
                    cand.expert_bytes,
                    &target_kept,
                )?;
                self.migrate_layer_host_staged_shrink(
                    ctx,
                    stream,
                    layer_idx,
                    cand,
                    &target_kept,
                    new_table,
                    &slot_row_bytes,
                )
            }
            LayerMigrationMode::VmmInPlaceCompact => {
                self.migrate_layer_vmm_in_place_compact(ctx, stream, layer_idx, &target_kept)
            }
            LayerMigrationMode::VmmInPlaceFull => self
                .migrate_layer_vmm_in_place_full(ctx, stream, layer_idx)
                .map(|()| None),
        }
    }

    fn build_compacted_layer_table(
        layer_idx: usize,
        n_experts: usize,
        expert_bytes: u64,
        target_kept: &[u16],
    ) -> Result<(LayerBlockTable, Vec<u8>), EngError> {
        let kept_u32: Vec<u32> = target_kept.iter().map(|&e| u32::from(e)).collect();
        let granularity = BlockGranularity::new(
            expert_bytes,
            256,
            COALESCED_TRANSFER_CHUNK_BYTES.max(expert_bytes),
            256,
        )
        .ok();
        let new_table = LayerBlockTable::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            layer_idx as u32,
            n_experts,
            &kept_u32,
            expert_bytes,
            0,
            granularity,
        )?;
        let slot_row_bytes = encode_i32s(new_table.block_to_slot().unwrap_or(&[]));
        Ok((new_table, slot_row_bytes))
    }

    fn copy_residency_to_bank(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        dst_bank: &ExpertBank,
        d2d_pairs: &[(usize, usize)],
        slice_bytes: [usize; 3],
    ) -> Result<bool, EngError> {
        let dst_bufs = [
            dst_bank.gate().buffer(),
            dst_bank.up().buffer(),
            dst_bank.down().buffer(),
        ];
        match &self.layers[layer_idx].residency {
            LayerResidency::Compacted { bank: old_bank, .. } => copy_coalesced_d2d_buffers(
                ctx,
                stream,
                d2d_pairs,
                slice_bytes,
                [
                    old_bank.gate().buffer(),
                    old_bank.up().buffer(),
                    old_bank.down().buffer(),
                ],
                dst_bufs,
                COALESCED_TRANSFER_CHUNK_BYTES,
            ),
            LayerResidency::Full(old_stacks) => copy_coalesced_d2d_buffers(
                ctx,
                stream,
                d2d_pairs,
                slice_bytes,
                [
                    old_stacks[0].buffer(),
                    old_stacks[1].buffer(),
                    old_stacks[2].buffer(),
                ],
                dst_bufs,
                COALESCED_TRANSFER_CHUNK_BYTES,
            ),
            LayerResidency::Empty => Ok(false),
        }
    }

    fn prestage_expert_slices(
        &self,
        layer_idx: usize,
        slice_bytes: [usize; 3],
        experts: &[u16],
        overflow_msg: &str,
        alloc_label: &str,
    ) -> Result<Vec<u8>, EngError> {
        let [s0, s1, s2] = slice_bytes;
        let expert_bytes_usize = s0 + s1 + s2;
        let total = experts
            .len()
            .checked_mul(expert_bytes_usize)
            .ok_or_else(|| EngError::BadRequest(overflow_msg.into()))?;
        let mut staged = crate::alloc_zeroed_bytes(alloc_label, total)?;
        let offsets = [0usize, s0, s0 + s1];
        for (idx, &expert_u16) in experts.iter().enumerate() {
            let base = idx * expert_bytes_usize;
            for which in 0..3 {
                let n = slice_bytes[which];
                let off = base + offsets[which];
                self.read_expert_slice(
                    &self.layers[layer_idx],
                    which,
                    usize::from(expert_u16),
                    &mut staged[off..off + n],
                )?;
            }
        }
        Ok(staged)
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_staged_vmm_slots(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        stacks: &[NativeWeight; 3],
        slice_bytes: [usize; 3],
        dst_slots: &[usize],
        staged_uploads: &[u8],
        op_name: &'static str,
        err_context: &str,
    ) -> Result<(), EngError> {
        if dst_slots.is_empty() {
            return Ok(());
        }
        let [s0, s1, s2] = slice_bytes;
        let expert_bytes_usize = s0 + s1 + s2;
        let max_slice = s0.max(s1).max(s2);
        let offsets = [0usize, s0, s0 + s1];
        let started = Instant::now();
        let mut copied = 0u64;
        let shared_cost = self.shared_cost_arc();
        let pcie_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
        let upload_res = (|| -> Result<(), EngError> {
            if self.async_cold_staging {
                let mut uploader =
                    Self::ensure_transfer_uploader(&self.transfer_uploader, ctx, max_slice)?;
                let up = (|| -> Result<(), EngError> {
                    for (idx, &dst_slot) in dst_slots.iter().enumerate() {
                        let base = idx * expert_bytes_usize;
                        for w in 0..3 {
                            let n = slice_bytes[w];
                            let off = base + offsets[w];
                            uploader.upload(
                                ctx,
                                stacks[w].buffer(),
                                dst_slot * n,
                                &staged_uploads[off..off + n],
                            )?;
                            copied = copied.saturating_add(n as u64);
                        }
                    }
                    uploader.finish()
                })();
                if let Err(err) = up {
                    let _ = uploader.finish();
                    return Err(err);
                }
            } else {
                let mut pinned_slot = self.transfer_pinned.borrow_mut();
                if pinned_slot.as_ref().is_none_or(|b| b.len() < max_slice) {
                    *pinned_slot = Some(ctx.pinned_buf(max_slice)?);
                }
                let pinned = pinned_slot.as_mut().expect("allocated above");
                for (idx, &dst_slot) in dst_slots.iter().enumerate() {
                    let base = idx * expert_bytes_usize;
                    for w in 0..3 {
                        let n = slice_bytes[w];
                        let off = base + offsets[w];
                        pinned.write(0, &staged_uploads[off..off + n])?;
                        let buf = stacks[w].buffer();
                        let lease = acquire_buf_vmm_lease(buf, dst_slot * n, n)?;
                        let copy_res = (|| -> Result<(), EngError> {
                            let dst = buf.range_or_leased(lease.as_ref(), dst_slot * n, n)?;
                            let queued = ctx.copy_from_pinned(stream, pinned, 0, dst);
                            pinned.synchronize_after_enqueue(stream, queued)
                        })();
                        let fence_res = finish_buf_vmm_lease(ctx, stream, buf, lease);
                        copy_res?;
                        fence_res?;
                        copied = copied.saturating_add(n as u64);
                    }
                }
            }
            stream.synchronize()
        })();
        drop(pcie_guard);
        if let Err(err) = upload_res {
            let _ = stream.synchronize();
            return Err(EngError::Backend {
                operation: op_name,
                message: format!("{err_context}: {err:?}"),
            });
        }
        let h2d_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if copied > 0 {
            self.controller
                .borrow_mut()
                .record_physical_reload(copied, h2d_us.max(1));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_recover_compacted_from_host_full(
        &mut self,
        ctx: &CudaContext,
        layer_idx: usize,
        n_experts: usize,
        geometry: ExpertBankGeometry,
        slice_bytes: [usize; 3],
        expert_bytes: u64,
        stack_offs: [usize; 3],
        host_full: &[u8],
        old_map: &[i32],
    ) {
        let mut kept: Vec<(usize, usize)> = old_map
            .iter()
            .enumerate()
            .filter_map(|(e, &slot)| (slot >= 0).then_some((slot as usize, e)))
            .collect();
        kept.sort_unstable_by_key(|&(slot, _)| slot);
        if kept.is_empty() {
            return;
        }
        let max_slice = slice_bytes[0].max(slice_bytes[1]).max(slice_bytes[2]);
        let Ok(rec_bank) = ExpertBank::new(ctx, geometry, kept.len()) else {
            return;
        };
        let Ok(mut up) = Self::ensure_transfer_uploader(&self.transfer_uploader, ctx, max_slice)
        else {
            return;
        };
        let mut ok = true;
        'outer: for &(slot, e) in &kept {
            for (which, dst_buf) in [
                (0usize, rec_bank.gate().buffer()),
                (1usize, rec_bank.up().buffer()),
                (2usize, rec_bank.down().buffer()),
            ] {
                let sb = slice_bytes[which];
                let src_at = stack_offs[which] + e * sb;
                if up
                    .upload(ctx, dst_buf, slot * sb, &host_full[src_at..src_at + sb])
                    .is_err()
                {
                    ok = false;
                    break 'outer;
                }
            }
        }
        let finish_ok = up.finish().is_ok();
        let kept_u32: Vec<u32> = kept.iter().map(|&(_, e)| e as u32).collect();
        if ok
            && finish_ok
            && let Ok(row_dev) = ctx.upload(&encode_i32s(old_map))
            && let Ok(last_seen_dev) = seed_last_seen(ctx, kept.len())
            && let Ok(table) = LayerBlockTable::new_indexed_gpu_chunked(
                layer_idx as u32,
                n_experts,
                &kept_u32,
                expert_bytes,
                COALESCED_TRANSFER_CHUNK_BYTES,
            )
        {
            self.layers[layer_idx].residency = LayerResidency::Compacted {
                bank: rec_bank,
                slot_row_dev: row_dev,
                last_seen_dev,
                block_table: Box::new(RefCell::new(table)),
            };
        }
    }

    fn migrate_layer_host_staged_full_restore(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        cand: LayerMigrationCandidate,
    ) -> Result<Option<EngError>, EngError> {
        let n_experts = cand.n_experts;
        let geometry = self.layers[layer_idx].geometry;
        let slice_bytes = self.layers[layer_idx].slice_bytes;
        let expert_bytes = cand.expert_bytes;
        let full_bytes = expert_bytes * n_experts as u64;
        let delta_bytes = full_bytes.saturating_sub(cand.old_vram_bytes);
        let full_usize = usize::try_from(full_bytes).map_err(|_| {
            EngError::BadRequest("expert_store: full restore byte length overflows usize".into())
        })?;
        let [s0, s1, s2] = slice_bytes;
        let stack_lens = [s0 * n_experts, s1 * n_experts, s2 * n_experts];
        let stack_offs = [0usize, stack_lens[0], stack_lens[0] + stack_lens[1]];
        // Pre-read ALL 3 full stacks into host RAM AND ensure transfer uploader is ready
        // BEFORE dropping the live compacted bank, so any pre-drop I/O or HostFacts
        // failure leaves the existing compacted layer completely untouched.
        let mut host_full = vec![0u8; full_usize];
        for which in 0..3 {
            let off = stack_offs[which];
            let len = stack_lens[which];
            self.read_stack_bytes_at(
                &self.layers[layer_idx],
                which,
                0,
                &mut host_full[off..off + len],
            )?;
        }
        {
            let _pre_uploader =
                Self::ensure_transfer_uploader(&self.transfer_uploader, ctx, s0.max(s1).max(s2))?;
        }
        let prev_slot_map = match &self.layers[layer_idx].residency {
            LayerResidency::Compacted { block_table, .. } => {
                block_table.borrow().block_to_slot().map(|s| s.to_vec())
            }
            _ => None,
        };
        let ledger_opt = self.ledger.borrow().clone();
        let _transient_guard = ledger_opt
            .as_ref()
            .map(|l| l.scoped_expert_transient_peak(delta_bytes));
        self.layers[layer_idx].residency = LayerResidency::Empty;
        let started = Instant::now();
        let shared_cost = self.shared_cost_arc();
        let pcie_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
        let upload_full_res = (|| -> Result<[NativeWeight; 3], EngError> {
            let bank = ExpertBank::new(ctx, geometry, n_experts)?;
            let mut uploader =
                Self::ensure_transfer_uploader(&self.transfer_uploader, ctx, s0.max(s1).max(s2))?;
            let up_res = (|| -> Result<(), EngError> {
                for (which, dst_buf) in [
                    (0usize, bank.gate().buffer()),
                    (1usize, bank.up().buffer()),
                    (2usize, bank.down().buffer()),
                ] {
                    let off = stack_offs[which];
                    let len = stack_lens[which];
                    uploader.upload(ctx, dst_buf, 0, &host_full[off..off + len])?;
                }
                uploader.finish()
            })();
            if let Err(err) = up_res {
                let _ = uploader.finish();
                return Err(err);
            }
            stream.synchronize()?;
            bank_into_stacks(bank, ctx, stream, &self.layers[layer_idx], &self.gguf)
        })();
        drop(pcie_guard);
        match upload_full_res {
            Ok(new_full) => {
                let h2d_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                self.controller
                    .borrow_mut()
                    .record_physical_reload(full_bytes, h2d_us.max(1));
                self.layers[layer_idx].residency = LayerResidency::Full(new_full);
                Ok(None)
            }
            Err(restore_err) => {
                // Best-effort recovery of the smaller compacted bank directly from `host_full`.
                if let Some(old_map) = prev_slot_map {
                    self.try_recover_compacted_from_host_full(
                        ctx,
                        layer_idx,
                        n_experts,
                        geometry,
                        slice_bytes,
                        expert_bytes,
                        stack_offs,
                        &host_full,
                        &old_map,
                    );
                }
                if matches!(self.layers[layer_idx].residency, LayerResidency::Empty) {
                    return Err(EngError::Backend {
                        operation: "moe_evict_restore",
                        message: format!(
                            "layer {layer_idx} stranded in Empty residency after tight-VRAM full restore failure: {restore_err:?}"
                        ),
                    });
                }
                Err(restore_err)
            }
        }
    }

    fn migrate_layer_fast_d2d_full(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        cand: LayerMigrationCandidate,
    ) -> Result<Option<EngError>, EngError> {
        let n_experts = cand.n_experts;
        let geometry = self.layers[layer_idx].geometry;
        let slice_bytes = self.layers[layer_idx].slice_bytes;
        let full_bytes = cand.expert_bytes * n_experts as u64;
        let ledger_opt = self.ledger.borrow().clone();
        let _transient_guard = ledger_opt
            .as_ref()
            .map(|l| l.scoped_expert_transient_peak(full_bytes));
        let bank = ExpertBank::new(ctx, geometry, n_experts)?;
        let mut d2d_pairs = Vec::new();
        let mut missing_uploads = Vec::new();
        for e in 0..n_experts {
            let old_slot = match &self.layers[layer_idx].residency {
                LayerResidency::Compacted { block_table, .. } => {
                    block_table.borrow().block_to_slot().unwrap_or(&[])[e]
                }
                LayerResidency::Full(_) => e as i32,
                LayerResidency::Empty => -1,
            };
            if old_slot >= 0 {
                d2d_pairs.push((old_slot as usize, e));
            } else {
                missing_uploads.push((e, e));
            }
        }
        if self.copy_residency_to_bank(ctx, stream, layer_idx, &bank, &d2d_pairs, slice_bytes)? {
            stream.synchronize()?;
        }
        let (h2d_bytes, h2d_us) = self.upload_bank_slots(
            ctx,
            stream,
            &self.layers[layer_idx],
            &bank,
            &missing_uploads,
            None,
        )?;
        stream.synchronize()?;
        if h2d_bytes > 0 {
            self.controller
                .borrow_mut()
                .record_physical_reload(h2d_bytes, h2d_us);
        }
        let new_full = bank_into_stacks(bank, ctx, stream, &self.layers[layer_idx], &self.gguf)?;
        self.layers[layer_idx].residency = LayerResidency::Full(new_full);
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn migrate_layer_fast_d2d_compact(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        cand: LayerMigrationCandidate,
        target_kept: &[u16],
        new_table: LayerBlockTable,
        slot_row_bytes: &[u8],
    ) -> Result<Option<EngError>, EngError> {
        let geometry = self.layers[layer_idx].geometry;
        let slice_bytes = self.layers[layer_idx].slice_bytes;
        let new_slots = target_kept.len();
        let new_bytes = cand.expert_bytes * new_slots as u64;
        let ledger_opt = self.ledger.borrow().clone();
        let _transient_guard = ledger_opt
            .as_ref()
            .map(|l| l.scoped_expert_transient_peak(new_bytes));
        let slot_row_dev = ctx.upload(slot_row_bytes)?;
        let last_seen_dev = seed_last_seen(ctx, new_slots)?;
        let new_bank = ExpertBank::new(ctx, geometry, new_slots)?;
        let mut d2d_pairs = Vec::new();
        let mut missing_uploads = Vec::new();
        for (new_slot, &expert_u16) in target_kept.iter().enumerate() {
            let e = usize::from(expert_u16);
            let old_slot = match &self.layers[layer_idx].residency {
                LayerResidency::Full(_) => e as i32,
                LayerResidency::Compacted { block_table, .. } => {
                    block_table.borrow().block_to_slot().unwrap_or(&[])[e]
                }
                LayerResidency::Empty => -1,
            };
            if old_slot >= 0 {
                d2d_pairs.push((old_slot as usize, new_slot));
            } else {
                missing_uploads.push((new_slot, e));
            }
        }
        if self.copy_residency_to_bank(
            ctx,
            stream,
            layer_idx,
            &new_bank,
            &d2d_pairs,
            slice_bytes,
        )? {
            stream.synchronize()?;
        }
        let (h2d_bytes, h2d_us) = self.upload_bank_slots(
            ctx,
            stream,
            &self.layers[layer_idx],
            &new_bank,
            &missing_uploads,
            None,
        )?;
        stream.synchronize()?;
        if h2d_bytes > 0 {
            self.controller
                .borrow_mut()
                .record_physical_reload(h2d_bytes, h2d_us);
        }
        self.layers[layer_idx].residency = LayerResidency::Compacted {
            bank: new_bank,
            slot_row_dev,
            last_seen_dev,
            block_table: Box::new(RefCell::new(new_table)),
        };
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn migrate_layer_host_staged_shrink(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        cand: LayerMigrationCandidate,
        target_kept: &[u16],
        new_table: LayerBlockTable,
        slot_row_bytes: &[u8],
    ) -> Result<Option<EngError>, EngError> {
        // Capacity, explicit opt-in gate, and `HostFacts` admission were already verified by
        // `decide_layer_migration_mode`. Pre-allocate index table, pinned staging, and pre-read
        // EVERY kept expert from the checkpoint into host RAM BEFORE releasing existing device
        // backing so I/O or host errors cannot destroy live residency.
        let geometry = self.layers[layer_idx].geometry;
        let slice_bytes = self.layers[layer_idx].slice_bytes;
        let new_slots = target_kept.len();
        let slot_row_dev = ctx.upload(slot_row_bytes)?;
        let last_seen_dev = seed_last_seen(ctx, new_slots)?;
        let max_slice = slice_bytes.into_iter().max().unwrap_or(0);
        self.preallocate_transfer_staging(ctx, max_slice)?;
        let _ = usize::try_from(cand.expert_bytes)
            .map_err(|_| EngError::BadRequest("expert_store: expert bytes overflow".into()))?;
        let staged = self.prestage_expert_slices(
            layer_idx,
            slice_bytes,
            target_kept,
            "expert_store: low-vram staging overflows",
            "expert_store: safe low-VRAM pre-staging",
        )?;
        let uploads: Vec<(usize, usize)> = target_kept
            .iter()
            .enumerate()
            .map(|(new_slot, &expert_u16)| (new_slot, usize::from(expert_u16)))
            .collect();
        // Enforce reader fence right before dropping old backing cleanly.
        stream.synchronize()?;
        self.layers[layer_idx].residency = LayerResidency::Empty;
        let rebuild = (|| -> Result<(ExpertBank, u64, u64), EngError> {
            let new_bank = ExpertBank::new(ctx, geometry, new_slots)?;
            let (h2d_bytes, h2d_us) = self.upload_bank_slots(
                ctx,
                stream,
                &self.layers[layer_idx],
                &new_bank,
                &uploads,
                Some(&staged),
            )?;
            stream.synchronize()?;
            Ok((new_bank, h2d_bytes, h2d_us))
        })();
        match rebuild {
            Ok((new_bank, h2d_bytes, h2d_us)) => {
                if h2d_bytes > 0 {
                    self.controller
                        .borrow_mut()
                        .record_physical_reload(h2d_bytes, h2d_us);
                }
                self.layers[layer_idx].residency = LayerResidency::Compacted {
                    bank: new_bank,
                    slot_row_dev,
                    last_seen_dev,
                    block_table: Box::new(RefCell::new(new_table)),
                };
                Ok(None)
            }
            Err(err) => Err(EngError::Backend {
                operation: "moe_evict_migrate",
                message: format!(
                    "layer {layer_idx} low-VRAM reload failed after fenced drop (layer now empty): {err:?}"
                ),
            }),
        }
    }

    /// Pre-allocates the reusable host transfer staging (`transfer_uploader` or `transfer_pinned`)
    /// BEFORE any destructive or in-place VMM mutation so pinned-host allocation failures abort
    /// cleanly without stranding a layer in `LayerResidency::Empty`.
    fn preallocate_transfer_staging(
        &self,
        ctx: &CudaContext,
        max_slice: usize,
    ) -> Result<(), EngError> {
        if self.async_cold_staging {
            let _uploader =
                Self::ensure_transfer_uploader(&self.transfer_uploader, ctx, max_slice)?;
        } else {
            let mut pinned_slot = self.transfer_pinned.borrow_mut();
            if pinned_slot.as_ref().is_none_or(|b| b.len() < max_slice) {
                *pinned_slot = Some(ctx.pinned_buf(max_slice)?);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_layer_residency_after_rollback(
        &mut self,
        layer_idx: usize,
        stacks: [NativeWeight; 3],
        was_full: bool,
        old_slots: usize,
        geometry: ExpertBankGeometry,
        prev_slot_row_dev: Option<DeviceBuffer>,
        prev_last_seen_dev: Option<DeviceBuffer>,
        prev_block_table: Option<Box<RefCell<LayerBlockTable>>>,
    ) {
        if was_full {
            self.layers[layer_idx].residency = LayerResidency::Full(stacks);
        } else if let (Ok(bank), Some(slot_row_dev), Some(last_seen_dev), Some(block_table)) = (
            ExpertBank::from_stacks(stacks, old_slots, geometry),
            prev_slot_row_dev,
            prev_last_seen_dev,
            prev_block_table,
        ) {
            self.layers[layer_idx].residency = LayerResidency::Compacted {
                bank,
                slot_row_dev,
                last_seen_dev,
                block_table,
            };
        }
    }

    fn map_vmm_tail_chunks_or_rollback(
        stacks: &mut [NativeWeight; 3],
        cur_chunks: [usize; 3],
        target_chunks: [usize; 3],
    ) -> Result<u64, EngError> {
        let mut mapped_ranges: [Option<std::ops::Range<usize>>; 3] = [None, None, None];
        let mut remapped_bytes = 0u64;
        for w in 0..3 {
            if target_chunks[w] <= cur_chunks[w] {
                continue;
            }
            let range = cur_chunks[w]..target_chunks[w];
            let vmm = stacks[w].vmm_mut().expect("vmm");
            let mapped_before = vmm.accounting().published_physical_bytes;
            match vmm.map_chunks(range.clone(), 0, &|| false) {
                Ok(_gen) => {
                    remapped_bytes = remapped_bytes.saturating_add(
                        vmm.accounting()
                            .published_physical_bytes
                            .saturating_sub(mapped_before),
                    );
                    mapped_ranges[w] = Some(range);
                }
                Err(err) => {
                    for k in 0..w {
                        if let Some(r) = mapped_ranges[k].take() {
                            let _ = stacks[k].vmm_mut().expect("vmm").unmap_chunks(r, &|| false);
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(remapped_bytes)
    }

    fn unmap_vmm_tail_chunks(
        stacks: &mut [NativeWeight; 3],
        cur_chunks: [usize; 3],
        target_chunks: [usize; 3],
    ) -> (u64, Option<EngError>) {
        let mut reclaimed_bytes = 0u64;
        let mut unmap_err: Option<EngError> = None;
        for w in 0..3 {
            if target_chunks[w] >= cur_chunks[w] {
                continue;
            }
            let vmm = stacks[w].vmm_mut().expect("vmm");
            let mapped_before = vmm.accounting().published_physical_bytes;
            match vmm.unmap_chunks(target_chunks[w]..cur_chunks[w], &|| false) {
                Ok(_gen) => {
                    reclaimed_bytes = reclaimed_bytes.saturating_add(
                        mapped_before.saturating_sub(vmm.accounting().published_physical_bytes),
                    );
                }
                Err(err) => {
                    if unmap_err.is_none() {
                        unmap_err = Some(err);
                    }
                }
            }
        }
        (reclaimed_bytes, unmap_err)
    }

    fn migrate_layer_vmm_in_place_compact(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
        target_kept: &[u16],
    ) -> Result<Option<EngError>, EngError> {
        let entry = &self.layers[layer_idx];
        let n_experts = entry.n_experts;
        let geometry = entry.geometry;
        let slice_bytes = entry.slice_bytes;
        let expert_bytes = entry.expert_bytes();
        let va_before = entry.va_bases().ok_or_else(|| {
            EngError::BadRequest(format!(
                "expert_store: layer {layer_idx} is not VMM-backed for VmmInPlaceCompact"
            ))
        })?;
        let old_slot_to_expert = entry.current_slot_to_expert()?;
        let old_slots = old_slot_to_expert.len();
        let new_slots = target_kept.len();
        if new_slots == 0 {
            return Err(EngError::BadRequest(format!(
                "expert_store: layer {layer_idx} VmmInPlaceCompact requires >= 1 kept expert"
            )));
        }
        let evac_plan = plan_in_place_tail_evacuation(n_experts, &old_slot_to_expert, target_kept)?;
        let (new_table, _) = Self::build_compacted_layer_table(
            layer_idx,
            n_experts,
            expert_bytes,
            &evac_plan.new_slot_to_expert,
        )?;
        let slot_row_bytes = encode_i32s(&evac_plan.new_expert_to_slot);

        // Pre-read ALL missing host uploads BEFORE mutating any VMM mapping or GPU slot so I/O
        // errors abort cleanly with zero physical or residency state corruption.
        let [s0, s1, s2] = slice_bytes;
        let upload_experts: Vec<u16> = evac_plan.host_uploads.iter().map(|&(e, _)| e).collect();
        let upload_dst_slots: Vec<usize> = evac_plan.host_uploads.iter().map(|&(_, s)| s).collect();
        let staged_uploads = if upload_experts.is_empty() {
            Vec::new()
        } else {
            self.prestage_expert_slices(
                layer_idx,
                slice_bytes,
                &upload_experts,
                "expert_store: VMM upload staging overflows",
                "expert_store: VMM compact pre-staging",
            )?
        };

        // Pre-allocate `slot_row_dev` (when Full -> Compacted) and transfer staging (when host
        // uploads are needed) BEFORE taking residency or mutating any VMM stack.
        if !upload_dst_slots.is_empty() {
            self.preallocate_transfer_staging(ctx, s0.max(s1).max(s2))?;
        }
        let was_full = matches!(self.layers[layer_idx].residency, LayerResidency::Full(_));
        let mut new_slot_row_dev = if was_full {
            Some(ctx.upload(&slot_row_bytes)?)
        } else {
            None
        };
        let mut new_last_seen_dev = if was_full || old_slots != new_slots {
            Some(seed_last_seen(ctx, new_slots)?)
        } else {
            None
        };
        let temp_peak = new_slot_row_dev.as_ref().map_or(0, |b| b.bytes() as u64)
            + new_last_seen_dev.as_ref().map_or(0, |b| b.bytes() as u64);

        let prev = std::mem::replace(&mut self.layers[layer_idx].residency, LayerResidency::Empty);
        let (mut stacks, prev_slot_row_dev, prev_last_seen_dev, prev_block_table) = match prev {
            LayerResidency::Full(s) => (s, None, None, None),
            LayerResidency::Compacted {
                bank,
                slot_row_dev,
                last_seen_dev,
                block_table,
            } => (
                bank.into_stacks(),
                Some(slot_row_dev),
                Some(last_seen_dev),
                Some(block_table),
            ),
            LayerResidency::Empty => {
                return Err(EngError::BadRequest(format!(
                    "expert_store: layer {layer_idx} is Empty during VmmInPlaceCompact"
                )));
            }
        };

        let cur_chunks: [usize; 3] = [
            vmm_published_prefix_chunks(stacks[0].vmm().expect("vmm")),
            vmm_published_prefix_chunks(stacks[1].vmm().expect("vmm")),
            vmm_published_prefix_chunks(stacks[2].vmm().expect("vmm")),
        ];
        let target_chunks: [usize; 3] = std::array::from_fn(|w| {
            let chunk_bytes = stacks[w].vmm().expect("vmm").chunk_bytes();
            vmm_chunks_for_bytes(new_slots * slice_bytes[w], chunk_bytes)
        });

        // Step 1 (Grow case): transactionally map newly required chunks across all 3 stacks with
        // exact multi-stack rollback if any stack fails admission/mapping.
        let remapped_bytes =
            match Self::map_vmm_tail_chunks_or_rollback(&mut stacks, cur_chunks, target_chunks) {
                Ok(bytes) => bytes,
                Err(err) => {
                    self.restore_layer_residency_after_rollback(
                        layer_idx,
                        stacks,
                        was_full,
                        old_slots,
                        geometry,
                        prev_slot_row_dev,
                        prev_last_seen_dev,
                        prev_block_table,
                    );
                    return Err(err);
                }
            };

        // Step 2: Execute strictly non-overlapping coalesced in-bank D2D tail evacuation under
        // authoritative VMM backing leases covering `0..max_slots * slice_bytes[w]`.
        let max_slots = old_slots.max(new_slots);
        let d2d_res = (|| -> Result<(), EngError> {
            if evac_plan.d2d_copies.is_empty() {
                return Ok(());
            }
            for w in 0..3 {
                let buf = stacks[w].buffer();
                let span = max_slots * slice_bytes[w];
                let lease = acquire_buf_vmm_lease(buf, 0, span)?;
                let mut queued_any = false;
                let run_res = (|| -> Result<(), EngError> {
                    let (runs, _) = plan_coalesced_slot_copies(
                        &evac_plan.d2d_copies,
                        slice_bytes[w],
                        COALESCED_TRANSFER_CHUNK_BYTES,
                    )?;
                    for run in runs {
                        let src = buf.range_or_leased(
                            lease.as_ref(),
                            run.src_offset as usize,
                            run.byte_len as usize,
                        )?;
                        let dst = buf.range_or_leased(
                            lease.as_ref(),
                            run.dst_offset as usize,
                            run.byte_len as usize,
                        )?;
                        ctx.copy_device_nonoverlapping(stream, src, dst)?;
                        queued_any = true;
                    }
                    Ok(())
                })();
                let fence_res = if queued_any {
                    finish_buf_vmm_lease(ctx, stream, buf, lease)
                } else {
                    drop(lease);
                    Ok(())
                };
                run_res?;
                fence_res?;
            }
            stream.synchronize()
        })();
        if let Err(err) = d2d_res {
            let _ = stream.synchronize();
            return Err(EngError::Backend {
                operation: "moe_evict_vmm_compact_d2d",
                message: format!("layer {layer_idx} VMM in-place D2D evacuation failed: {err:?}"),
            });
        }

        // Step 3: Upload any missing experts from pre-staged host buffer into their destination slots.
        self.upload_staged_vmm_slots(
            ctx,
            stream,
            &stacks,
            slice_bytes,
            &upload_dst_slots,
            &staged_uploads,
            "moe_evict_vmm_compact_upload",
            &format!("layer {layer_idx} VMM in-place upload failed"),
        )?;

        // Step 4 (Shrink case): unmap now-unused tail physical chunks after stream quiescence.
        let (reclaimed_bytes, unmap_err) =
            Self::unmap_vmm_tail_chunks(&mut stacks, cur_chunks, target_chunks);

        // Step 5: Update active expert counts + per-chunk occupancy and publish the compacted bank
        // wrapping the EXACT SAME 3 VMM stacks over their stable virtual addresses.
        let rows_per_expert = [geometry.inter, geometry.inter, geometry.hidden];
        for w in 0..3 {
            stacks[w].set_active_experts(new_slots, rows_per_expert[w])?;
        }
        let va_after = [
            stacks[0].vmm().expect("vmm").va_base(),
            stacks[1].vmm().expect("vmm").va_base(),
            stacks[2].vmm().expect("vmm").va_base(),
        ];
        debug_assert_eq!(va_before, va_after);
        let bank = ExpertBank::from_stacks(stacks, new_slots, geometry)?;
        let mut post_commit_err = unmap_err;
        let slot_row_dev = match new_slot_row_dev.take() {
            Some(buf) => buf,
            None => {
                let buf = prev_slot_row_dev.expect("compacted layer has slot_row_dev");
                if let Err(err) = ctx.upload_at(&buf, 0, &slot_row_bytes) {
                    self.slot_row_sync_failed.set(true);
                    if post_commit_err.is_none() {
                        post_commit_err = Some(err);
                    }
                }
                buf
            }
        };
        let last_seen_dev = match new_last_seen_dev.take() {
            Some(buf) => buf,
            None => {
                let buf = prev_last_seen_dev.expect("compacted layer has last_seen_dev");
                if let Err(err) = ctx.upload_at(&buf, 0, &seed_last_seen_bytes(new_slots)) {
                    self.slot_row_sync_failed.set(true);
                    if post_commit_err.is_none() {
                        post_commit_err = Some(err);
                    }
                }
                buf
            }
        };
        self.layers[layer_idx].residency = LayerResidency::Compacted {
            bank,
            slot_row_dev,
            last_seen_dev,
            block_table: Box::new(RefCell::new(new_table)),
        };

        self.vmm_in_place_compacts
            .set(self.vmm_in_place_compacts.get().saturating_add(1));
        self.vmm_physical_bytes_reclaimed.set(
            self.vmm_physical_bytes_reclaimed
                .get()
                .saturating_add(reclaimed_bytes),
        );
        self.vmm_physical_bytes_remapped.set(
            self.vmm_physical_bytes_remapped
                .get()
                .saturating_add(remapped_bytes),
        );
        self.vmm_peak_temporary_vram_bytes
            .set(self.vmm_peak_temporary_vram_bytes.get().max(temp_peak));
        if va_after == va_before {
            self.vmm_va_bases_stable_preserved
                .set(self.vmm_va_bases_stable_preserved.get().saturating_add(1));
        }
        tracing::info!(
            operation = "expert_vmm_migrate",
            mode = "vmm_in_place_compact",
            count = layer_idx,
            slots = target_kept.len(),
            bytes = reclaimed_bytes,
            outcome = if post_commit_err.is_some() {
                "partial_post_commit_error"
            } else if va_after == va_before {
                "ok_stable_va"
            } else {
                "ok"
            },
            "in-place VMM expert compaction completed"
        );

        Ok(post_commit_err)
    }

    fn migrate_layer_vmm_in_place_full(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_idx: usize,
    ) -> Result<(), EngError> {
        let entry = &self.layers[layer_idx];
        let n_experts = entry.n_experts;
        let geometry = entry.geometry;
        let slice_bytes = entry.slice_bytes;
        let va_before = entry.va_bases().ok_or_else(|| {
            EngError::BadRequest(format!(
                "expert_store: layer {layer_idx} is not VMM-backed for VmmInPlaceFull"
            ))
        })?;
        let old_slot_to_expert = entry.current_slot_to_expert()?;
        let old_slots = old_slot_to_expert.len();
        let id_plan = plan_in_place_identity_cycles(n_experts, &old_slot_to_expert)?;

        // Pre-read ALL evicted experts from GGUF/mmap BEFORE mapping any VMM tail chunks or
        // permuting any GPU slot so disk/I/O failures leave existing residency completely intact.
        let [s0, s1, s2] = slice_bytes;
        let staged_uploads = if id_plan.host_uploads.is_empty() {
            Vec::new()
        } else {
            self.prestage_expert_slices(
                layer_idx,
                slice_bytes,
                &id_plan.host_uploads,
                "expert_store: VMM restore staging overflows",
                "expert_store: VMM full restore pre-staging",
            )?
        };
        let upload_dst_slots: Vec<usize> = id_plan
            .host_uploads
            .iter()
            .map(|&e| usize::from(e))
            .collect();

        // Pre-allocate transfer staging and optional external scratch BEFORE taking residency or
        // mutating any VMM stack.
        if !upload_dst_slots.is_empty() {
            self.preallocate_transfer_staging(ctx, s0.max(s1).max(s2))?;
        }
        let ext_scratch: Option<[DeviceBuffer; 3]> = if id_plan.needs_external_scratch {
            Some([ctx.allocate(s0)?, ctx.allocate(s1)?, ctx.allocate(s2)?])
        } else {
            None
        };
        let temp_peak = ext_scratch
            .as_ref()
            .map_or(0, |s| (s[0].bytes() + s[1].bytes() + s[2].bytes()) as u64);

        let was_full = matches!(self.layers[layer_idx].residency, LayerResidency::Full(_));
        let prev = std::mem::replace(&mut self.layers[layer_idx].residency, LayerResidency::Empty);
        let (mut stacks, prev_slot_row_dev, prev_last_seen_dev, prev_block_table) = match prev {
            LayerResidency::Full(s) => (s, None, None, None),
            LayerResidency::Compacted {
                bank,
                slot_row_dev,
                last_seen_dev,
                block_table,
            } => (
                bank.into_stacks(),
                Some(slot_row_dev),
                Some(last_seen_dev),
                Some(block_table),
            ),
            LayerResidency::Empty => {
                return Err(EngError::BadRequest(format!(
                    "expert_store: layer {layer_idx} is Empty during VmmInPlaceFull"
                )));
            }
        };

        let cur_chunks: [usize; 3] = [
            vmm_published_prefix_chunks(stacks[0].vmm().expect("vmm")),
            vmm_published_prefix_chunks(stacks[1].vmm().expect("vmm")),
            vmm_published_prefix_chunks(stacks[2].vmm().expect("vmm")),
        ];
        let full_chunks: [usize; 3] = [
            stacks[0].vmm().expect("vmm").chunk_count(),
            stacks[1].vmm().expect("vmm").chunk_count(),
            stacks[2].vmm().expect("vmm").chunk_count(),
        ];

        // Step 1: Transactionally map all tail chunks `[cur_chunks[w]..full_chunks[w]]` across all
        // 3 stacks with exact multi-stack rollback if any stack fails admission/mapping.
        let remapped_bytes =
            match Self::map_vmm_tail_chunks_or_rollback(&mut stacks, cur_chunks, full_chunks) {
                Ok(bytes) => bytes,
                Err(err) => {
                    self.restore_layer_residency_after_rollback(
                        layer_idx,
                        stacks,
                        was_full,
                        old_slots,
                        geometry,
                        prev_slot_row_dev,
                        prev_last_seen_dev,
                        prev_block_table,
                    );
                    return Err(err);
                }
            };

        // Step 2: Execute `id_plan.steps` in exact sequential order on `stream` under VMM leases
        // so chains and cycle breaks preserve strict intra-stream data dependencies.
        let perm_res = (|| -> Result<(), EngError> {
            if id_plan.steps.is_empty() {
                return Ok(());
            }
            for w in 0..3 {
                let buf = stacks[w].buffer();
                let sb = slice_bytes[w];
                let full_len = n_experts * sb;
                let lease = acquire_buf_vmm_lease(buf, 0, full_len)?;
                let mut queued_any = false;
                let run_res = (|| -> Result<(), EngError> {
                    for &step in &id_plan.steps {
                        match step {
                            InPlaceIdentityStep::SlotToSlot { src_slot, dst_slot } => {
                                let src = buf.range_or_leased(lease.as_ref(), src_slot * sb, sb)?;
                                let dst = buf.range_or_leased(lease.as_ref(), dst_slot * sb, sb)?;
                                ctx.copy_device_nonoverlapping(stream, src, dst)?;
                                queued_any = true;
                            }
                            InPlaceIdentityStep::SaveToScratch { src_slot } => {
                                let scratch_buf = &ext_scratch.as_ref().expect("scratch")[w];
                                let src = buf.range_or_leased(lease.as_ref(), src_slot * sb, sb)?;
                                let dst = scratch_buf.range(0, sb)?;
                                ctx.copy_device(stream, src, dst)?;
                                queued_any = true;
                            }
                            InPlaceIdentityStep::RestoreFromScratch { dst_slot } => {
                                let scratch_buf = &ext_scratch.as_ref().expect("scratch")[w];
                                let src = scratch_buf.range(0, sb)?;
                                let dst = buf.range_or_leased(lease.as_ref(), dst_slot * sb, sb)?;
                                ctx.copy_device(stream, src, dst)?;
                                queued_any = true;
                            }
                        }
                    }
                    Ok(())
                })();
                let fence_res = if queued_any {
                    finish_buf_vmm_lease(ctx, stream, buf, lease)
                } else {
                    drop(lease);
                    Ok(())
                };
                run_res?;
                fence_res?;
            }
            stream.synchronize()
        })();
        if let Err(err) = perm_res {
            let _ = stream.synchronize();
            return Err(EngError::Backend {
                operation: "moe_evict_vmm_restore_d2d",
                message: format!(
                    "layer {layer_idx} VMM in-place identity permutation failed: {err:?}"
                ),
            });
        }

        // Step 3: Upload evicted experts directly into their identity slots `(e, e)`.
        self.upload_staged_vmm_slots(
            ctx,
            stream,
            &stacks,
            slice_bytes,
            &upload_dst_slots,
            &staged_uploads,
            "moe_evict_vmm_restore_upload",
            &format!("layer {layer_idx} VMM in-place restore upload failed"),
        )?;

        // Step 4: Refresh active expert counts + occupancy and publish `LayerResidency::Full`.
        let rows_per_expert = [geometry.inter, geometry.inter, geometry.hidden];
        for w in 0..3 {
            stacks[w].set_active_experts(n_experts, rows_per_expert[w])?;
        }
        let va_after = [
            stacks[0].vmm().expect("vmm").va_base(),
            stacks[1].vmm().expect("vmm").va_base(),
            stacks[2].vmm().expect("vmm").va_base(),
        ];
        debug_assert_eq!(va_before, va_after);
        self.layers[layer_idx].residency = LayerResidency::Full(stacks);

        self.vmm_in_place_restores
            .set(self.vmm_in_place_restores.get().saturating_add(1));
        self.vmm_physical_bytes_remapped.set(
            self.vmm_physical_bytes_remapped
                .get()
                .saturating_add(remapped_bytes),
        );
        self.vmm_peak_temporary_vram_bytes
            .set(self.vmm_peak_temporary_vram_bytes.get().max(temp_peak));
        if va_after == va_before {
            self.vmm_va_bases_stable_preserved
                .set(self.vmm_va_bases_stable_preserved.get().saturating_add(1));
        }
        tracing::info!(
            operation = "expert_vmm_migrate",
            mode = "vmm_in_place_full",
            count = layer_idx,
            slots = n_experts,
            bytes = remapped_bytes,
            outcome = if va_after == va_before {
                "ok_stable_va"
            } else {
                "ok"
            },
            "in-place VMM expert full restoration completed"
        );
        Ok(())
    }

    /// Tracing: one bounded trace line naming the execution path this dispatch takes and the active
    /// quantization policy. It stays off without a subscriber installed by `FIFI_TRACE`. Off, it
    /// costs one atomic load per callsite. It evaluates field values only while enabled. It
    /// touches no buffer and reads no device state. Thus it cannot change numerical results,
    /// placement, scheduling, quantization, or routing. Enable with
    /// `FIFI_TRACE=1 FIFI_TRACE_LEVEL=trace FIFI_TRACE_TARGET=fifi::family::step::expert_store`.
    fn trace_expert_path(path: moe::ExpertExecPath, io: &StepIo<'_>, layer: usize, rows: usize) {
        #[cfg(test)]
        PATH_NOTES.with_borrow_mut(|notes| notes.push((path, layer)));
        tracing::trace!(
            operation = "moe_expert_path",
            resource = "moe_ffn",
            mode = path.as_str(),
            strategy = if io.exact {
                "exact_f32"
            } else {
                match crate::kernels::cuda::q8_quant_policy() {
                    crate::kernels::expert_cpu_q8g::Q8QuantPolicy::RoundedFp16Scale => "q8_rounded",
                    crate::kernels::expert_cpu_q8g::Q8QuantPolicy::LegacyFp32Scale => "q8_legacy",
                }
            },
            layer,
            rows,
            "routed expert execution path"
        );
    }

    /// Runs the full routed-MoE block for physical routed layer `routed_idx` over `n` rows.
    ///
    /// Leaves `sc.ids` unmodified (true expert IDs `0..n_experts`) so `StepMoeHeat` observes exact
    /// routing heat immediately after this call.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_routed(
        &self,
        io: &StepIo<'_>,
        routed_idx: usize,
        names: &Names,
        (d, join): (moe::Dims, ffn::Join),
        sc: &Scratch,
        shared: Option<ffn::Scratch<'_>>,
        x: Rows<'_>,
        n: usize,
        out: &DeviceBuffer,
        allow_mailbox_graph: bool,
    ) -> Result<(), EngError> {
        self.require_usable_swap_backing()?;
        let layer = self.layers.get(routed_idx).ok_or_else(|| {
            EngError::BadRequest(format!(
                "expert_store: routed layer {routed_idx} out of range 0..{}",
                self.layers.len()
            ))
        })?;
        let Some(x_f32) = x.f32 else {
            return Err(EngError::BadRequest(format!(
                "{}: the router needs f32 rows",
                io.family
            )));
        };

        // 1. Router writes true expert IDs into `sc.ids` and weights into `sc.weights`.
        let gated = run_router_cuda(io, names, d, sc, x_f32, n)?;

        match &layer.residency {
            LayerResidency::Full(stacks) => {
                Self::trace_expert_path(moe::ExpertExecPath::FullGpu, io, routed_idx, n);
                run_shared_cuda(io, names, join, sc, shared, x, n)?;
                run_stacks_cuda(
                    io,
                    [&stacks[0], &stacks[1], &stacks[2]],
                    layer.n_experts,
                    (d, join),
                    sc,
                    &sc.ids,
                    &sc.weights,
                    gated,
                    x,
                    n,
                    out,
                )
            }
            LayerResidency::Compacted {
                bank,
                slot_row_dev,
                last_seen_dev,
                block_table,
            } => {
                // The path tag and the dispatch branch share one decision, so the tag
                // always names the path actually taken. The mailbox fast path is single-token
                // decode (`n == 1`) gated on `mailbox_armed` so non-armed single-token calls
                // (e.g. 1-token prefill chunks) never deadlock on a disarmed `LayerServer`.
                // Bypass `MailboxCpuCold` while cassette overrides are active because `LayerServer`
                // reads raw `shard_regions` mmap directly without applying `cassette_overrides`.
                let path = moe::ExpertExecPath::compacted(
                    n,
                    allow_mailbox_graph,
                    io.exact,
                    self.slot_row_sync_failed.get(),
                    self.mailbox_armed.get(),
                    self.mailbox.is_some() && !self.has_cassette_overrides(),
                );
                Self::trace_expert_path(path, io, routed_idx, n);
                if path == moe::ExpertExecPath::MailboxCpuCold
                    && let Some(mailbox) = self.mailbox.as_ref()
                {
                    run_shared_cuda(io, names, join, sc, shared, x, n)?;
                    io.ctx.tiered_classify_lru_to_mailbox(
                        io.stream,
                        ClassifyCall {
                            shape: ClassifyShape {
                                n_expert: layer.n_experts,
                                slots: bank.slots_of(),
                                top_k: d.used,
                                hidden: d.hidden,
                                layer: routed_idx,
                            },
                            ids: sc.ids.range(0, d.used * 4)?,
                            weights: sc.weights.range(0, d.used * 4)?,
                            slot_row: slot_row_dev.range(0, layer.n_experts * 4)?,
                            norm_row: x_f32.range(0, d.hidden * 4)?,
                            slot_ids_out: self.scratch.slot_ids.range(0, d.used * 4)?,
                            weights_out: self.scratch.weights.range(0, d.used * 4)?,
                            log_out: self.scratch.log_out.range(0, d.used * LOG_BYTES_PER_PICK)?,
                            ctrl: self.scratch.ctrl.range(0, CTRL_BYTES)?,
                            word: self.scratch.word.range(0, 4)?,
                            mbox_req: self.scratch.dummy_mbox_req.range(0, REQUEST_BYTES)?,
                            mbox_row: self.scratch.dummy_mbox_row.range(0, d.hidden * 4)?,
                        },
                        last_seen_dev.range(0, bank.slots_of() * size_of::<u64>())?,
                        mailbox,
                    )?;
                    // Mailbox cold misses share fallback slot 0 with weight 0; grouped dispatch
                    // filters zero-weight dummy slots cleanly on device inside the captured graph.
                    run_stacks_cuda(
                        io,
                        [bank.gate(), bank.up(), bank.down()],
                        bank.slots_of(),
                        (d, join),
                        sc,
                        &self.scratch.slot_ids,
                        &self.scratch.weights,
                        gated,
                        x,
                        1,
                        out,
                    )?;
                    io.ctx.tiered_wait_add(
                        io.stream,
                        WaitAddCall {
                            hidden: d.hidden,
                            ctrl: self.scratch.ctrl.range(0, CTRL_BYTES)?,
                            word: self.scratch.word.range(0, 4)?,
                            resid: out.range(0, d.hidden * 4)?,
                            mailbox,
                            timeout_ns: MAILBOX_WAIT_TIMEOUT_NS,
                        },
                    )
                } else {
                    let table = block_table.borrow();
                    self.forward_compacted_staged(
                        io,
                        routed_idx,
                        layer,
                        bank,
                        slot_row_dev,
                        &table,
                        names,
                        (d, join),
                        sc,
                        shared,
                        gated,
                        x,
                        x_f32,
                        n,
                        out,
                    )
                }
            }
            LayerResidency::Empty => Err(EngError::Backend {
                operation: "moe_evict",
                message: format!("expert_store: layer {routed_idx} has empty residency"),
            }),
        }
    }

    fn plan_spec_decode_decision(
        &self,
        io: &StepIo<'_>,
        layer: &LayerEntry,
        bank: &ExpertBank,
        (d, join): (moe::Dims, ffn::Join),
        n: usize,
    ) -> Result<Option<crate::family::step::moe::MoeDispatchDecision>, EngError> {
        let bank_slots = bank.slots_of();
        if !(self.compacted_overlap
            && n == 1
            && !io.exact
            && bank_slots >= d.used
            && d.used <= MAX_COLD_STAGE_SLOTS)
        {
            return Ok(None);
        }
        let decision = grouped_policy()?.decide(&MoeDispatchQuery {
            exact: false,
            m: 1,
            hidden: d.hidden,
            inner: d.inner,
            n_experts: layer.n_experts,
            used: d.used,
            fused_swiglu_join: matches!(join, ffn::Join::Swiglu),
            gate: cuda_stack_profile(io.ctx, bank.gate()),
            up: cuda_stack_profile(io.ctx, bank.up()),
            down: cuda_stack_profile(io.ctx, bank.down()),
            spread: RoutingSpread::ExpectedUniform,
            residency: ExpertResidency::CompactedStaged {
                resident_slots: bank_slots,
                cold_unique: 0,
                cold_hits: 0,
                max_staged_per_batch: self.staging_cap_for_layer(layer),
            },
            workspace_preallocated: true,
        });
        Ok((!decision.gate_up && !decision.down).then_some(decision))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_and_wait_ids_with_spec(
        &self,
        io: &StepIo<'_>,
        layer: &LayerEntry,
        bank: &ExpertBank,
        slot_row_dev: &DeviceBuffer,
        names: &Names,
        (d, join): (moe::Dims, ffn::Join),
        sc: &Scratch,
        shared: Option<ffn::Scratch<'_>>,
        x: Rows<'_>,
        n: usize,
        pick_bytes: usize,
        total_picks: usize,
        spec_decision: Option<crate::family::step::moe::MoeDispatchDecision>,
    ) -> Result<(), EngError> {
        // Enqueue pinned D2H of `sc.ids`, overlap with shared expert and optional decode bank hits.
        {
            let mut ids_pin = self.scratch.ids_pinned.borrow_mut();
            if let Err(err) =
                io.ctx
                    .copy_to_pinned(io.stream, sc.ids.range(0, pick_bytes)?, &mut ids_pin, 0)
            {
                let _ = ids_pin.synchronize(io.stream);
                return Err(err);
            }
            if let Err(err) = io.stream.record(&self.scratch.read_event) {
                let _ = ids_pin.synchronize(io.stream);
                return Err(err);
            }
        }
        let bank_slots = bank.slots_of();
        let resolve_res = if spec_decision.is_some() {
            CudaDev::resolve_bank_hits(
                io,
                sc.ids.range(0, pick_bytes)?,
                slot_row_dev.range(0, layer.n_experts * 4)?,
                self.scratch.slot_ids.range(0, pick_bytes)?,
                self.scratch.out_slots.range(0, pick_bytes)?,
                layer.n_experts,
                d.used,
                bank_slots,
            )
        } else {
            Ok(())
        };
        let shared_res = if resolve_res.is_ok() {
            run_shared_cuda(io, names, join, sc, shared, x, n)
        } else {
            Ok(())
        };
        let resident_res =
            if let (Ok(()), Ok(()), Some(spec_dec)) = (&resolve_res, &shared_res, spec_decision) {
                run_stacks_down_cuda_with_decision_out_slots(
                    io,
                    [bank.gate(), bank.up(), bank.down()],
                    bank_slots,
                    (d, join),
                    sc,
                    &self.scratch.slot_ids,
                    None,
                    x,
                    n,
                    spec_dec,
                    Some((&self.scratch.out_slots, d.used)),
                )
            } else {
                Ok(())
            };
        let mut host_ids = self.scratch.host_ids_i32.borrow_mut();
        let mut ids_pin = self.scratch.ids_pinned.borrow_mut();
        let wait_res = PinnedBuf::wait_all(&mut [&mut ids_pin], &self.scratch.read_event);
        resolve_res?;
        shared_res?;
        resident_res?;
        wait_res?;
        let mut ib = self.scratch.host_ids_bytes.borrow_mut();
        // Restore len after prior `encode_*_into` calls that cleared `ib` (capacity stays >= pick_bytes).
        ib.resize(pick_bytes, 0);
        ids_pin.read(0, &mut ib[..pick_bytes])?;
        for (dst, chunk) in host_ids[..total_picks]
            .iter_mut()
            .zip(ib[..pick_bytes].as_chunks::<4>().0)
        {
            *dst = i32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    fn zero_fault_down_slots(
        &self,
        io: &StepIo<'_>,
        layer: &LayerEntry,
        sc: &Scratch,
        d: moe::Dims,
        total_picks: usize,
        fault_picks: usize,
    ) -> Result<(), EngError> {
        if fault_picks == 0 {
            return Ok(());
        }
        let host_ids = self.scratch.host_ids_i32.borrow();
        for (idx, &id) in host_ids[..total_picks].iter().enumerate() {
            if id < 0 || (id as usize) >= layer.n_experts {
                sc.down
                    .zero_at(io.stream, idx * d.hidden * 4, d.hidden * 4)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_resident_bank_staged(
        &self,
        io: &StepIo<'_>,
        bank: &ExpertBank,
        (d, join): (moe::Dims, ffn::Join),
        sc: &Scratch,
        x: Rows<'_>,
        n: usize,
        slot_ids: &[i32],
        has_any_hit: bool,
        fault_picks: usize,
        decision: crate::family::step::moe::MoeDispatchDecision,
    ) -> Result<(), EngError> {
        let bank_slots = bank.slots_of();
        if !((has_any_hit || fault_picks > 0) && bank_slots > 0) {
            return Ok(());
        }
        let use_out_slots = self.compacted_overlap
            && !io.exact
            && bank_slots >= d.used
            && d.used <= MAX_COLD_STAGE_SLOTS
            && fault_picks == 0
            && !decision.gate_up
            && !decision.down;
        if use_out_slots {
            let mut hit_slot_bytes = self.scratch.host_ids_bytes.borrow_mut();
            let mut hit_out_bytes = self.scratch.host_weights_bytes.borrow_mut();
            hit_slot_bytes.clear();
            hit_out_bytes.clear();
            for (idx, &slot) in slot_ids.iter().enumerate() {
                if slot >= 0 {
                    hit_slot_bytes.extend_from_slice(&slot.to_le_bytes());
                    hit_out_bytes.extend_from_slice(&((idx % d.used) as i32).to_le_bytes());
                } else {
                    hit_slot_bytes.extend_from_slice(&0i32.to_le_bytes());
                    hit_out_bytes.extend_from_slice(&(-1i32).to_le_bytes());
                }
            }
            self.scratch
                .slot_ids
                .write_at_enqueue(io.stream, 0, &hit_slot_bytes)?;
            self.scratch
                .out_slots
                .write_at_enqueue(io.stream, 0, &hit_out_bytes)?;
            drop(hit_slot_bytes);
            drop(hit_out_bytes);
            run_stacks_down_cuda_with_decision_out_slots(
                io,
                [bank.gate(), bank.up(), bank.down()],
                bank_slots,
                (d, join),
                sc,
                &self.scratch.slot_ids,
                None,
                x,
                n,
                decision,
                Some((&self.scratch.out_slots, d.used)),
            )
        } else {
            let mut hit_slot_bytes = self.scratch.host_ids_bytes.borrow_mut();
            let mut hit_weight_bytes = self.scratch.host_weights_bytes.borrow_mut();
            encode_masked_slots_into(slot_ids, &mut hit_slot_bytes, &mut hit_weight_bytes);
            self.scratch
                .slot_ids
                .write_at_enqueue(io.stream, 0, &hit_slot_bytes)?;
            self.scratch
                .weights
                .write_at_enqueue(io.stream, 0, &hit_weight_bytes)?;
            drop(hit_slot_bytes);
            drop(hit_weight_bytes);
            run_stacks_down_cuda_with_decision(
                io,
                [bank.gate(), bank.up(), bank.down()],
                bank_slots,
                (d, join),
                sc,
                &self.scratch.slot_ids,
                Some(&self.scratch.weights),
                x,
                n,
                decision,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cold_batch_token(
        &self,
        io: &StepIo<'_>,
        sb: virtual_expert_pool::StagedBank<'_>,
        (d, join): (moe::Dims, ffn::Join),
        sc: &Scratch,
        x: Rows<'_>,
        x_f32: &DeviceBuffer,
        t: usize,
        stage_cap: usize,
        b0: usize,
        b1: usize,
        cold_idx_of_pick: &[i32],
        fused: bool,
    ) -> Result<(), EngError> {
        let (hidden, inner, used) = (d.hidden, d.inner, d.used);
        let x_stride = q8(hidden, 1);
        let mut t_ids_bytes = self.scratch.cold_t_ids_bytes.borrow_mut();
        let mut t_orig_k = self.scratch.cold_t_orig_k.borrow_mut();
        t_ids_bytes.clear();
        t_orig_k.clear();
        for k in 0..used {
            let c = cold_idx_of_pick[t * used + k];
            if c >= 0 && (c as usize) >= b0 && (c as usize) < b1 {
                t_ids_bytes.extend_from_slice(&((c as usize - b0) as i32).to_le_bytes());
                t_orig_k.push(k);
            }
        }
        if t_orig_k.is_empty() {
            return Ok(());
        }
        let c_used = t_orig_k.len();
        self.scratch
            .cold_ids
            .write_at_enqueue(io.stream, 0, &t_ids_bytes)?;
        let c_ids_range = self.scratch.cold_ids.range(0, c_used * 4)?;
        let scatter_out = self.compacted_overlap && c_used > 1 && used <= MAX_COLD_STAGE_SLOTS;
        let out_slots_y_total = if scatter_out {
            let max_k = t_orig_k.iter().copied().max().expect("c_used > 1") + 1;
            t_ids_bytes.clear();
            for &k in t_orig_k.iter() {
                t_ids_bytes.extend_from_slice(&(k as i32).to_le_bytes());
            }
            self.scratch
                .cold_out_slots
                .write_at_enqueue(io.stream, 0, &t_ids_bytes)?;
            max_k
        } else {
            c_used
        };
        drop(t_ids_bytes);
        let make_c_out_slots = || -> Result<Option<DeviceRange<'_>>, EngError> {
            if scatter_out {
                Ok(Some(self.scratch.cold_out_slots.range(0, c_used * 4)?))
            } else {
                Ok(None)
            }
        };
        let c_act_bytes = out_slots_y_total * inner * 4;
        if fused {
            matvec_staged_swiglu_routed(
                io,
                sb.gate,
                sb.up,
                x.q8.range(t * x_stride, x_stride)?,
                c_ids_range,
                self.scratch.cold_act.range(0, c_act_bytes)?,
                ExpertStep {
                    x_per_slot: false,
                    y_slot_stride: inner,
                    rows: inner,
                    k: hidden,
                    n_expert: stage_cap,
                    n_used: c_used,
                },
                make_c_out_slots()?,
                if scatter_out { out_slots_y_total } else { 0 },
            )?;
            // Sparse gaps inside `0..out_slots_y_total` (when `scatter_out` is active with
            // `c_used < out_slots_y_total`) are safe: downstream `down` only reads slots in
            // `cold_out_slots` (`t_orig_k`).
            CudaDev::quantize_rows(
                io,
                self.scratch.cold_act.range(0, c_act_bytes)?,
                self.scratch
                    .cold_act_q8
                    .range(0, q8(inner, out_slots_y_total))?,
                inner,
                out_slots_y_total,
            )?;
        } else {
            let stride = 2 * inner;
            let gu_span = ((out_slots_y_total - 1) * stride + inner) * 4;
            let row = if io.exact {
                ExpertInput::F32(x_f32.range(t * hidden * 4, hidden * 4)?)
            } else {
                ExpertInput::Q8(x.q8.range(t * x_stride, x_stride)?)
            };
            for (w, offset) in [(sb.gate, 0), (sb.up, inner * 4)] {
                matvec_staged_routed(
                    io,
                    w,
                    row,
                    c_ids_range,
                    sc.gate_up.range(offset, gu_span)?,
                    ExpertStep {
                        x_per_slot: false,
                        y_slot_stride: stride,
                        rows: inner,
                        k: hidden,
                        n_expert: stage_cap,
                        n_used: c_used,
                    },
                    make_c_out_slots()?,
                    if scatter_out { out_slots_y_total } else { 0 },
                )?;
            }
            let gu = sc.gate_up.range(0, out_slots_y_total * stride * 4)?;
            let join_sc = ffn::Scratch {
                gate: Out {
                    dst: gu,
                    ld: stride,
                    col_off: 0,
                },
                up: Out {
                    dst: gu,
                    ld: stride,
                    col_off: inner,
                },
                act: Rows::both(&self.scratch.cold_act_q8, &self.scratch.cold_act),
            };
            // Sparse gaps in `0..out_slots_y_total` are ignored by `down` via `cold_out_slots`.
            ffn::joined(io, join, (out_slots_y_total, inner), join_sc, !io.exact)?;
        }
        let down_in = if io.exact {
            ExpertInput::F32(self.scratch.cold_act.range(0, c_act_bytes)?)
        } else {
            ExpertInput::Q8(
                self.scratch
                    .cold_act_q8
                    .range(0, q8(inner, out_slots_y_total))?,
            )
        };
        if c_used == 1 {
            let dst_off = (t * used + t_orig_k[0]) * hidden * 4;
            matvec_staged(
                io,
                sb.down,
                down_in,
                c_ids_range,
                sc.down.range(dst_off, hidden * 4)?,
                ExpertStep {
                    x_per_slot: true,
                    y_slot_stride: hidden,
                    rows: hidden,
                    k: inner,
                    n_expert: stage_cap,
                    n_used: 1,
                },
            )?;
        } else if scatter_out {
            matvec_staged_routed(
                io,
                sb.down,
                down_in,
                c_ids_range,
                sc.down
                    .range(t * used * hidden * 4, out_slots_y_total * hidden * 4)?,
                ExpertStep {
                    x_per_slot: true,
                    y_slot_stride: hidden,
                    rows: hidden,
                    k: inner,
                    n_expert: stage_cap,
                    n_used: c_used,
                },
                make_c_out_slots()?,
                out_slots_y_total,
            )?;
        } else {
            matvec_staged(
                io,
                sb.down,
                down_in,
                c_ids_range,
                self.scratch.cold_down.range(0, c_used * hidden * 4)?,
                ExpertStep {
                    x_per_slot: true,
                    y_slot_stride: hidden,
                    rows: hidden,
                    k: inner,
                    n_expert: stage_cap,
                    n_used: c_used,
                },
            )?;
            for (j, &orig_k) in t_orig_k.iter().enumerate() {
                let dst_off = (t * used + orig_k) * hidden * 4;
                io.ctx.copy_device(
                    io.stream,
                    self.scratch.cold_down.range(j * hidden * 4, hidden * 4)?,
                    sc.down.range(dst_off, hidden * 4)?,
                )?;
            }
        }
        Ok(())
    }

    /// Host-classified GPU-exact execution for a compacted layer on `n >= 1` rows (prefill,
    /// batched multi-user decode windows, or non-graphed single-token fallback).
    #[allow(clippy::too_many_arguments)]
    fn forward_compacted_staged(
        &self,
        io: &StepIo<'_>,
        routed_idx: usize,
        layer: &LayerEntry,
        bank: &ExpertBank,
        slot_row_dev: &DeviceBuffer,
        table: &LayerBlockTable,
        names: &Names,
        (d, join): (moe::Dims, ffn::Join),
        sc: &Scratch,
        shared: Option<ffn::Scratch<'_>>,
        gated: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        x: Rows<'_>,
        x_f32: &DeviceBuffer,
        n: usize,
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let total_picks = n * d.used;
        let pick_bytes = total_picks * size_of::<i32>();
        if pick_bytes > self.scratch.slot_ids.bytes() {
            return Err(EngError::BadRequest(format!(
                "expert_store: chunk picks ({pick_bytes} B) exceed scratch capacity ({} B)",
                self.scratch.slot_ids.bytes()
            )));
        }
        let spec_decision = self.plan_spec_decode_decision(io, layer, bank, (d, join), n)?;
        self.enqueue_and_wait_ids_with_spec(
            io,
            layer,
            bank,
            slot_row_dev,
            names,
            (d, join),
            sc,
            shared,
            x,
            n,
            pick_bytes,
            total_picks,
            spec_decision,
        )?;
        let mut coalescer = self.coalescer.borrow_mut();
        let host_backed = self.region.is_some() || self.gguf.has_host_backing();
        let stats = {
            let host_ids = self.scratch.host_ids_i32.borrow();
            coalescer.coalesce_from_table(
                n,
                d.used,
                table,
                &host_ids[..total_picks],
                host_backed,
            )?
        };
        if stats.unique_absent_experts > 0 {
            let mut tel = self.stage_telemetry.get();
            tel.record_coalesced_window(
                stats.unique_absent_experts,
                stats.coalesced_transfers_saved,
            );
            self.stage_telemetry.set(tel);
        }
        let bank_slots = bank.slots_of();
        let unique_resident = unique_resident_slots(&coalescer.slot_ids, bank_slots);
        let unique_experts = unique_resident + coalescer.cold_unique.len();

        // Fast path: zero cold misses in this chunk/window.
        if coalescer.cold_unique.is_empty() {
            if spec_decision.is_some() {
                drop(coalescer);
                self.zero_fault_down_slots(io, layer, sc, d, total_picks, stats.fault_picks)?;
                let shared_rows = sc.shared.range(0, n * d.hidden * 4)?;
                return CudaDev::moe_combine(
                    io,
                    CombineDims {
                        m: n,
                        n: d.hidden,
                        top_k: d.used,
                        ld_down: d.hidden,
                    },
                    match gated {
                        Some((_, zero)) => zero,
                        None => shared_rows,
                    },
                    sc.down.range(0, n * d.used * d.hidden * 4)?,
                    sc.weights.range(0, n * d.used * 4)?,
                    gated.map(|(gate, _)| (gate, shared_rows)),
                    out.range(0, n * d.hidden * 4)?,
                );
            }
            let mut slot_bytes = self.scratch.host_ids_bytes.borrow_mut();
            encode_i32s_into(&coalescer.slot_ids, &mut slot_bytes);
            drop(coalescer);
            self.scratch
                .slot_ids
                .write_at_enqueue(io.stream, 0, &slot_bytes)?;
            drop(slot_bytes);
            return run_stacks_cuda_observed(
                io,
                [bank.gate(), bank.up(), bank.down()],
                bank_slots,
                (d, join),
                sc,
                &self.scratch.slot_ids,
                &sc.weights,
                gated,
                x,
                n,
                out,
                RoutingSpread::Observed { unique_experts },
            );
        }

        let stage_cap = self.staging_cap_for_layer(layer);
        let decision = grouped_policy()?.decide(&MoeDispatchQuery {
            exact: io.exact,
            m: n,
            hidden: d.hidden,
            inner: d.inner,
            n_experts: layer.n_experts,
            used: d.used,
            fused_swiglu_join: matches!(join, ffn::Join::Swiglu),
            gate: cuda_stack_profile(io.ctx, bank.gate()),
            up: cuda_stack_profile(io.ctx, bank.up()),
            down: cuda_stack_profile(io.ctx, bank.down()),
            spread: RoutingSpread::Observed { unique_experts },
            residency: ExpertResidency::CompactedStaged {
                resident_slots: bank_slots,
                cold_unique: coalescer.cold_unique.len(),
                cold_hits: stats.absent_pick_refs,
                max_staged_per_batch: stage_cap,
            },
            workspace_preallocated: true,
        });
        // `spec_decision` already queued non-grouped resident work into `sc.down` via `out_slots`.
        if spec_decision.is_none() && bank_slots >= d.used && decision.all_grouped() {
            return self.forward_compacted_grouped(
                io,
                routed_idx,
                layer,
                bank,
                &mut coalescer,
                (d, join),
                sc,
                gated,
                x_f32,
                n,
                out,
            );
        }

        let (hidden, inner, used) = (d.hidden, d.inner, d.used);
        let copy_guard = self.copy_stream.borrow();
        let copy_stream = copy_guard.as_ref().ok_or_else(|| EngError::Backend {
            operation: "moe_evict",
            message: "expert_store: missing async copy stream for cold staging".into(),
        })?;
        let mut stages = self.cold_stages.borrow_mut();
        let mut raw_opt = self.raw_pool.borrow_mut();
        let mut stage = StageBackend::select(&mut stages, raw_opt.as_mut(), layer.geometry.quant)?;
        let mut host_cache_guard = self.pinned_host_cache.borrow_mut();
        let cassette_overrides = self.cassette_overrides.borrow();
        let is_raw = stage.is_raw();
        let stage_cap = stage.cap_for_layer(layer)?;
        let base_bank = stage.base_bank();
        let batches: Vec<&[u16]> = coalescer.cold_unique.chunks(stage_cap).collect();
        let record_reload = |staged: StagedBatch| {
            if is_raw {
                let mut tel = self.stage_telemetry.get();
                tel.record_raw_stage_batch();
                self.stage_telemetry.set(tel);
            }
            let mut ctrl = self.controller.borrow_mut();
            ctrl.record_physical_reload(staged.bytes, 0);
            if staged.host_read_us > 0 {
                let contention = self.rebalance_context(n > 1, &ctrl).contention;
                ctrl.record_host_backing_read(staged.bytes, staged.host_read_us, contention);
            }
            for (hb, hus) in staged.harvested {
                ctrl.record_pcie_timing_sample(hb, hus);
            }
        };
        let shared_cost = self.shared_cost_arc();
        let async_stage = self.async_cold_staging;
        let xfer_stream = if async_stage { copy_stream } else { io.stream };
        let run_resident = || -> Result<(), EngError> {
            if spec_decision.is_some() {
                self.zero_fault_down_slots(io, layer, sc, d, total_picks, stats.fault_picks)
            } else {
                self.run_resident_bank_staged(
                    io,
                    bank,
                    (d, join),
                    sc,
                    x,
                    n,
                    &coalescer.slot_ids,
                    stats.resident_hits > 0,
                    stats.fault_picks,
                    decision,
                )
            }
        };
        let staged_res = (|| -> Result<(), EngError> {
            if self.compacted_overlap && async_stage {
                let staged = stage.stage_into(
                    io.ctx,
                    xfer_stream,
                    base_bank,
                    routed_idx,
                    layer,
                    batches[0],
                    &[0, 1, 2],
                    &self.gguf,
                    self.region.as_ref(),
                    shared_cost.as_ref(),
                    host_cache_guard.as_mut(),
                    &cassette_overrides,
                    false,
                )?;
                record_reload(staged);
                run_resident()?;
            } else {
                run_resident()?;
                if async_stage {
                    let staged = stage.stage_into(
                        io.ctx,
                        xfer_stream,
                        base_bank,
                        routed_idx,
                        layer,
                        batches[0],
                        &[0, 1, 2],
                        &self.gguf,
                        self.region.as_ref(),
                        shared_cost.as_ref(),
                        host_cache_guard.as_mut(),
                        &cassette_overrides,
                        false,
                    )?;
                    record_reload(staged);
                }
            }
            for (batch_idx, batch) in batches.iter().enumerate() {
                let cur = if async_stage {
                    (base_bank + batch_idx) & 1
                } else {
                    0
                };
                let next = cur ^ 1;
                let b0 = batch_idx * stage_cap;
                let b1 = b0 + batch.len();
                if async_stage {
                    stage.wait_ready(io.stream, cur)?;
                } else {
                    let staged = stage.stage_into(
                        io.ctx,
                        xfer_stream,
                        0,
                        routed_idx,
                        layer,
                        batch,
                        &[0, 1, 2],
                        &self.gguf,
                        self.region.as_ref(),
                        shared_cost.as_ref(),
                        host_cache_guard.as_mut(),
                        &cassette_overrides,
                        true,
                    )?;
                    record_reload(staged);
                }
                let sb = stage.staged_bank(layer, cur)?;
                let fused = !io.exact
                    && matches!(join, ffn::Join::Swiglu)
                    && n * used <= 64
                    && inner >= 32
                    && inner.is_multiple_of(32)
                    && fused_swiglu_serves_staged(sb.gate, sb.up);
                for t in 0..n {
                    self.run_cold_batch_token(
                        io,
                        sb,
                        (d, join),
                        sc,
                        x,
                        x_f32,
                        t,
                        stage_cap,
                        b0,
                        b1,
                        &coalescer.cold_idx_of_pick,
                        fused,
                    )?;
                }
                if async_stage {
                    stage.mark_consumed(io.stream, cur)?;
                    if batch_idx + 1 < batches.len() {
                        let staged = stage.stage_into(
                            io.ctx,
                            xfer_stream,
                            next,
                            routed_idx,
                            layer,
                            batches[batch_idx + 1],
                            &[0, 1, 2],
                            &self.gguf,
                            self.region.as_ref(),
                            shared_cost.as_ref(),
                            host_cache_guard.as_mut(),
                            &cassette_overrides,
                            false,
                        )?;
                        record_reload(staged);
                    }
                }
            }
            if async_stage {
                stage.advance_cursor(batches.len());
            }
            Ok(())
        })();
        let new_host_expert_bytes = host_cache_guard
            .as_ref()
            .map_or(0, PinnedHostExpertCache::pinned_bytes);
        if let Err(err) = staged_res {
            stage.abort_and_drain(xfer_stream, io.stream);
            if let Some(hc) = host_cache_guard.as_mut() {
                let _ = hc.complete_all(xfer_stream);
            }
            drop(raw_opt);
            drop(stages);
            drop(host_cache_guard);
            drop(copy_guard);
            self.sync_pinned_host_expert_bytes_to(new_host_expert_bytes);
            return Err(err);
        }
        drop(raw_opt);
        drop(stages);
        drop(host_cache_guard);
        drop(copy_guard);
        self.sync_pinned_host_expert_bytes_to(new_host_expert_bytes);

        let shared_rows = sc.shared.range(0, n * hidden * 4)?;
        CudaDev::moe_combine(
            io,
            CombineDims {
                m: n,
                n: hidden,
                top_k: used,
                ld_down: hidden,
            },
            match gated {
                Some((_, zero)) => zero,
                None => shared_rows,
            },
            sc.down.range(0, n * used * hidden * 4)?,
            sc.weights.range(0, n * used * 4)?,
            gated.map(|(gate, _)| (gate, shared_rows)),
            out.range(0, n * hidden * 4)?,
        )
    }

    /// Grouped GPU-exact prefill/chunk path for compacted layers (`n >= GROUPED_FROM`).
    ///
    /// Builds one dense permutation `ids_dst` + `expert_bounds` covering `[bank | cold_unique]`
    /// padded cleanly for multi-batch `GemmQIds::wrap`, stages each cold expert's slices ONCE over
    /// PCIe, and runs `moe_combine` ONCE with unmodified `sc.weights`.
    #[allow(clippy::too_many_arguments)]
    fn forward_compacted_grouped(
        &self,
        io: &StepIo<'_>,
        routed_idx: usize,
        layer: &LayerEntry,
        bank: &ExpertBank,
        coalescer: &mut RouteCoalescer,
        (d, join): (moe::Dims, ffn::Join),
        sc: &Scratch,
        gated: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        x_f32: &DeviceBuffer,
        n: usize,
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let (hidden, inner, used) = (d.hidden, d.inner, d.used);
        let bank_slots = bank.slots_of();
        let total_cols = n * used;
        let stride = 2 * inner;
        let gu_bytes = n * used * stride * 4;

        let copy_guard = self.copy_stream.borrow();
        let copy_stream = copy_guard.as_ref().ok_or_else(|| EngError::Backend {
            operation: "moe_evict",
            message: "expert_store: missing async copy stream for cold staging".into(),
        })?;
        let mut stages = self.cold_stages.borrow_mut();
        let mut raw_opt = self.raw_pool.borrow_mut();
        let mut stage = StageBackend::select(&mut stages, raw_opt.as_mut(), layer.geometry.quant)?;
        let mut host_cache_guard = self.pinned_host_cache.borrow_mut();
        let cassette_overrides = self.cassette_overrides.borrow();
        let is_raw = stage.is_raw();
        let stage_cap = stage.cap_for_layer(layer)?;
        let base_bank = stage.base_bank();

        let bank_col_end = coalescer.build_grouped_tables(bank_slots, used, stage_cap);
        let ids_dst = &coalescer.ids_dst;
        let expert_bounds = &coalescer.expert_bounds;
        let cold_unique = &coalescer.cold_unique;

        let total_experts_in_table = expert_bounds.len() - 1;
        let dst_bytes = total_cols * 4;
        let combined = GemmQIds::from_host(
            io.stream,
            GemmQIdsShape {
                n_experts: total_experts_in_table,
                m: n,
                top_k: used,
            },
            HostIds {
                ids_dst,
                expert_bounds,
            },
            GemmQIdsOut {
                ids_src1: sc.ids_src1.range(0, dst_bytes)?,
                ids_dst: sc.ids_dst.range(0, dst_bytes)?,
                expert_bounds: self.scratch.bounds.range(0, expert_bounds.len() * 4)?,
            },
        )?;
        let bank_ids = GemmQIds::wrap(
            GemmQIdsShape {
                n_experts: bank_slots,
                m: n,
                top_k: used,
            },
            HostIds {
                ids_dst,
                expert_bounds: &expert_bounds[0..=bank_slots],
            },
            (0, bank_col_end),
            GemmQIdsOut {
                ids_src1: sc.ids_src1.range(0, dst_bytes)?,
                ids_dst: sc.ids_dst.range(0, dst_bytes)?,
                expert_bounds: self.scratch.bounds.range(0, (bank_slots + 1) * 4)?,
            },
        )?;

        let q8_in_bytes = product_q8_bytes(hidden, total_cols)?;
        let x_routed = RoutedX {
            q8: sc.routed_q8.range(0, q8_in_bytes)?,
            rows: x_f32.range(0, n * hidden * 4)?,
            row_stride: hidden,
            per_slot: false,
            quant: RoutedQuant {
                ids: &combined,
                cursor: Q8Cursor::default(),
            },
        };
        let gu_dst = sc.gate_up.range(0, gu_bytes)?;
        let up_dst = sc.gate_up.range(inner * 4, gu_bytes - inner * 4)?;

        // Bank gate + up (quantizes `x` once for all columns, both bank and cold!).
        routed_gemm(
            io.ctx,
            io.stream,
            bank.gate(),
            &bank_ids,
            &x_routed,
            stride,
            gu_dst,
        )?;
        routed_gemm(
            io.ctx,
            io.stream,
            bank.up(),
            &bank_ids,
            &x_routed,
            stride,
            up_dst,
        )?;

        let batches: Vec<&[u16]> = cold_unique.chunks(stage_cap).collect();
        let async_stage = self.async_cold_staging;
        let xfer_stream = if async_stage { copy_stream } else { io.stream };
        // When async double-buffering is active and all cold batches fit across the 2 banks
        // (`<= 2 * stage_cap`), stage `[gate, up, down]` once in Phase 1 so `down` stays
        // VRAM-resident for Phase 2 with zero Phase-2 H2D transfers. When `async_stage == false`
        // (`FIFI_MOE_EVICT_ASYNC_STAGE=0`), serialize single-bank `[gate, up]` then `[down]` on
        // `io.stream` with zero copy/compute overlap.
        let all_in_two_banks = async_stage && batches.len() <= 2;
        let phase1_stacks: &[usize] = if all_in_two_banks {
            &[0, 1, 2]
        } else {
            &[0, 1]
        };
        let record_reload = |staged: StagedBatch| {
            if is_raw {
                let mut tel = self.stage_telemetry.get();
                tel.record_raw_stage_batch();
                self.stage_telemetry.set(tel);
            }
            let mut ctrl = self.controller.borrow_mut();
            ctrl.record_physical_reload(staged.bytes, 0);
            if staged.host_read_us > 0 {
                let contention = self.rebalance_context(n > 1, &ctrl).contention;
                ctrl.record_host_backing_read(staged.bytes, staged.host_read_us, contention);
            }
            for (hb, hus) in staged.harvested {
                ctrl.record_pcie_timing_sample(hb, hus);
            }
        };
        let make_cold_ids = |batch_idx: usize,
                             batch_len: usize|
         -> Result<GemmQIds<'_>, EngError> {
            let b0 = batch_idx * stage_cap;
            let wrap_n = batch_len.max(used).min(stage_cap);
            let bounds_lo = bank_slots + b0;
            let bounds_hi = bounds_lo + wrap_n;
            let span = (
                expert_bounds[bounds_lo] as usize,
                expert_bounds[bounds_hi] as usize,
            );
            GemmQIds::wrap(
                GemmQIdsShape {
                    n_experts: wrap_n,
                    m: n,
                    top_k: used,
                },
                HostIds {
                    ids_dst,
                    expert_bounds: &expert_bounds[bounds_lo..=bounds_hi],
                },
                span,
                GemmQIdsOut {
                    ids_src1: sc.ids_src1.range(0, dst_bytes)?,
                    ids_dst: sc.ids_dst.range(0, dst_bytes)?,
                    expert_bounds: self.scratch.bounds.range(bounds_lo * 4, (wrap_n + 1) * 4)?,
                },
            )
        };

        let shared_cost = self.shared_cost_arc();
        let down_dst = sc.down.range(0, total_cols * hidden * 4)?;
        let grouped_res = (|| -> Result<(), EngError> {
            // Overlap batch 0 H2D on `copy_stream` with `run_shared_cuda` tail + `bank.gate/up`.
            if async_stage {
                let staged = stage.stage_into(
                    io.ctx,
                    xfer_stream,
                    base_bank,
                    routed_idx,
                    layer,
                    batches[0],
                    phase1_stacks,
                    &self.gguf,
                    self.region.as_ref(),
                    shared_cost.as_ref(),
                    host_cache_guard.as_mut(),
                    &cassette_overrides,
                    false,
                )?;
                record_reload(staged);
            }

            // Phase 1: cold gate + up (double-buffered ping-pong across `banks[0..2]` when async).
            for (batch_idx, batch) in batches.iter().enumerate() {
                let cur = if async_stage {
                    (base_bank + batch_idx) & 1
                } else {
                    0
                };
                let next = cur ^ 1;
                let cold_ids = make_cold_ids(batch_idx, batch.len())?;
                if async_stage {
                    stage.wait_ready(io.stream, cur)?;
                } else {
                    let staged = stage.stage_into(
                        io.ctx,
                        xfer_stream,
                        0,
                        routed_idx,
                        layer,
                        batch,
                        phase1_stacks,
                        &self.gguf,
                        self.region.as_ref(),
                        shared_cost.as_ref(),
                        host_cache_guard.as_mut(),
                        &cassette_overrides,
                        true,
                    )?;
                    record_reload(staged);
                }
                let sb = stage.staged_bank(layer, cur)?;
                routed_gemm_staged(
                    io.ctx, io.stream, sb.gate, &cold_ids, &x_routed, stride, gu_dst,
                )?;
                routed_gemm_staged(
                    io.ctx, io.stream, sb.up, &cold_ids, &x_routed, stride, up_dst,
                )?;
                if async_stage {
                    if !all_in_two_banks {
                        stage.mark_consumed(io.stream, cur)?;
                    }
                    if batch_idx + 1 < batches.len() {
                        let staged = stage.stage_into(
                            io.ctx,
                            xfer_stream,
                            next,
                            routed_idx,
                            layer,
                            batches[batch_idx + 1],
                            phase1_stacks,
                            &self.gguf,
                            self.region.as_ref(),
                            shared_cost.as_ref(),
                            host_cache_guard.as_mut(),
                            &cassette_overrides,
                            false,
                        )?;
                        record_reload(staged);
                    }
                }
            }

            // Activation join ONCE across all `total_cols` slots.
            if matches!(join, ffn::Join::Swiglu) {
                io.ctx.swiglu_rows(
                    io.stream,
                    SwigluRowsCall {
                        shape: SwigluRowsShape {
                            rows: total_cols,
                            n_ff: inner,
                            up_off: inner,
                            ld_in: stride,
                            ld_out: inner,
                        },
                        gu: gu_dst,
                        act: sc.act.range(0, total_cols * inner * 4)?,
                    },
                )?;
            } else {
                let join_sc = ffn::Scratch {
                    gate: Out {
                        dst: gu_dst,
                        ld: stride,
                        col_off: 0,
                    },
                    up: Out {
                        dst: gu_dst,
                        ld: stride,
                        col_off: inner,
                    },
                    act: Rows::both(&sc.act_q8, &sc.act),
                };
                ffn::joined(io, join, (total_cols, inner), join_sc, false)?;
            }

            // Down projection: bank + cold batches!
            let q8_act_bytes = product_q8_bytes(inner, total_cols)?;
            let act_routed = RoutedX {
                q8: sc.act_product_q8.range(0, q8_act_bytes)?,
                rows: sc.act.range(0, total_cols * inner * 4)?,
                row_stride: inner,
                per_slot: true,
                quant: RoutedQuant {
                    ids: &combined,
                    cursor: Q8Cursor::default(),
                },
            };
            routed_gemm(
                io.ctx,
                io.stream,
                bank.down(),
                &bank_ids,
                &act_routed,
                hidden,
                down_dst,
            )?;

            if all_in_two_banks {
                // `banks[(base_bank + 0..batches.len()) & 1].down` were staged and awaited in Phase 1.
                for (batch_idx, batch) in batches.iter().enumerate() {
                    let cur = (base_bank + batch_idx) & 1;
                    let cold_ids = make_cold_ids(batch_idx, batch.len())?;
                    let sb = stage.staged_bank(layer, cur)?;
                    routed_gemm_staged(
                        io.ctx,
                        io.stream,
                        sb.down,
                        &cold_ids,
                        &act_routed,
                        hidden,
                        down_dst,
                    )?;
                    stage.mark_consumed(io.stream, cur)?;
                }
                stage.advance_cursor(batches.len());
            } else {
                let p2_base = (base_bank + batches.len()) & 1;
                // Overlap batch 0 down H2D on `copy_stream` with `swiglu_rows` + `bank.down` when async.
                if async_stage {
                    let staged = stage.stage_into(
                        io.ctx,
                        xfer_stream,
                        p2_base,
                        routed_idx,
                        layer,
                        batches[0],
                        &[2],
                        &self.gguf,
                        self.region.as_ref(),
                        shared_cost.as_ref(),
                        host_cache_guard.as_mut(),
                        &cassette_overrides,
                        false,
                    )?;
                    record_reload(staged);
                }

                for (batch_idx, batch) in batches.iter().enumerate() {
                    let cur = if async_stage {
                        (p2_base + batch_idx) & 1
                    } else {
                        0
                    };
                    let next = cur ^ 1;
                    let cold_ids = make_cold_ids(batch_idx, batch.len())?;
                    if async_stage {
                        stage.wait_ready(io.stream, cur)?;
                    } else {
                        let staged = stage.stage_into(
                            io.ctx,
                            xfer_stream,
                            0,
                            routed_idx,
                            layer,
                            batch,
                            &[2],
                            &self.gguf,
                            self.region.as_ref(),
                            shared_cost.as_ref(),
                            host_cache_guard.as_mut(),
                            &cassette_overrides,
                            true,
                        )?;
                        record_reload(staged);
                    }
                    let sb = stage.staged_bank(layer, cur)?;
                    routed_gemm_staged(
                        io.ctx,
                        io.stream,
                        sb.down,
                        &cold_ids,
                        &act_routed,
                        hidden,
                        down_dst,
                    )?;
                    if async_stage {
                        stage.mark_consumed(io.stream, cur)?;
                        if batch_idx + 1 < batches.len() {
                            let staged = stage.stage_into(
                                io.ctx,
                                xfer_stream,
                                next,
                                routed_idx,
                                layer,
                                batches[batch_idx + 1],
                                &[2],
                                &self.gguf,
                                self.region.as_ref(),
                                shared_cost.as_ref(),
                                host_cache_guard.as_mut(),
                                &cassette_overrides,
                                false,
                            )?;
                            record_reload(staged);
                        }
                    }
                }
                if async_stage {
                    stage.advance_cursor(2 * batches.len());
                }
            }
            Ok(())
        })();
        let new_host_expert_bytes = host_cache_guard
            .as_ref()
            .map_or(0, PinnedHostExpertCache::pinned_bytes);
        if let Err(err) = grouped_res {
            stage.abort_and_drain(xfer_stream, io.stream);
            if let Some(hc) = host_cache_guard.as_mut() {
                let _ = hc.complete_all(xfer_stream);
            }
            drop(raw_opt);
            drop(stages);
            drop(host_cache_guard);
            drop(copy_guard);
            self.sync_pinned_host_expert_bytes_to(new_host_expert_bytes);
            return Err(err);
        }
        drop(raw_opt);
        drop(stages);
        drop(host_cache_guard);
        drop(copy_guard);
        self.sync_pinned_host_expert_bytes_to(new_host_expert_bytes);

        // Single combine with unmodified router weights -> bit-exact with full resident!
        let shared_rows = sc.shared.range(0, n * hidden * 4)?;
        CudaDev::moe_combine(
            io,
            CombineDims {
                m: n,
                n: hidden,
                top_k: used,
                ld_down: hidden,
            },
            match gated {
                Some((_, zero)) => zero,
                None => shared_rows,
            },
            down_dst,
            sc.weights.range(0, total_cols * 4)?,
            gated.map(|(gate, _)| (gate, shared_rows)),
            out.range(0, n * hidden * 4)?,
        )
    }
}

/// Extracts owned `[gate, up, down]` [`NativeWeight`]s from a full-depth [`ExpertBank`].
///
/// Since `ExpertBank` keeps its fields private, we reconstruct the full stacks via `into_stacks`
/// where available (added cleanly in `expert_bank.rs`).
fn bank_into_stacks(
    bank: ExpertBank,
    _ctx: &CudaContext,
    _stream: &DeviceStream,
    _layer: &LayerEntry,
    _gguf: &GgufWeights,
) -> Result<[NativeWeight; 3], EngError> {
    Ok(bank.into_stacks())
}

fn cold_stage_cap(
    staging_reserve_bytes: u64,
    distinct_quant_triples: usize,
    widest_expert_bytes: u64,
    used: usize,
    raw_stage_pool: bool,
) -> usize {
    let bank_pairs = if raw_stage_pool {
        1u64
    } else {
        distinct_quant_triples.max(1) as u64
    };
    let per_bank_budget = staging_reserve_bytes / (bank_pairs * 2);
    let budget_slots = per_bank_budget
        .checked_div(widest_expert_bytes)
        .map_or(used, |n| n as usize);
    budget_slots.clamp(used, MAX_COLD_STAGE_SLOTS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::moe_evict::EvictPlanReason;
    use crate::family::mem::moe_heat::{MoeHeatConfig, MoeHeatMode};
    use crate::family::step::replay::Replay;
    use crate::kernels::cuda::device_present;
    use crate::weights::GgufLimits;

    #[test]
    fn cold_stage_cap_uses_single_pair_for_raw_stage_pool_and_clamps_bounds() {
        const MIB: u64 = 1024 * 1024;
        // 15 distinct quant triples, 1 MiB widest expert, used = 8, MAX_COLD_STAGE_SLOTS = 32:
        // 120 MiB split -> floor(120 / 30) = 4 -> clamped up to used (8).
        // 120 MiB raw -> floor(120 / 2) = 60 -> clamped down to MAX_COLD_STAGE_SLOTS (32).
        assert_eq!(cold_stage_cap(120 * MIB, 15, MIB, 8, false), 8);
        assert_eq!(
            cold_stage_cap(120 * MIB, 15, MIB, 8, true),
            MAX_COLD_STAGE_SLOTS
        );
        // 60 MiB split -> floor(60 / 30) = 2 -> clamped up to used (4).
        // 60 MiB raw -> floor(60 / 2) = 30 -> fits within [4, 32].
        assert_eq!(cold_stage_cap(60 * MIB, 15, MIB, 4, false), 4);
        assert_eq!(cold_stage_cap(60 * MIB, 15, MIB, 4, true), 30);
    }

    #[test]
    fn routed_visits_reading_the_same_stacks_share_one_entry() {
        let routed = |block: usize| {
            let name = |suffix: &str| format!("blk.{block}.{suffix}");
            Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: name(""),
                        gate: None,
                        sinks: None,
                    },
                    slot: 0,
                },
                forward: Forward::Routed(Names {
                    router: name("ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: [
                        name("ffn_gate_exps.weight"),
                        name("ffn_up_exps.weight"),
                        name("ffn_down_exps.weight"),
                    ],
                    shared: [
                        name("ffn_gate_shexp.weight"),
                        name("ffn_up_shexp.weight"),
                        name("ffn_down_shexp.weight"),
                    ],
                }),
            }
        };
        let (map, entries) = routed_visit_entries(&[routed(0), routed(1), routed(0)]);
        assert_eq!(map, [Some(0), Some(1), Some(0)]);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0][0], "blk.0.ffn_gate_exps.weight");
        assert_eq!(entries[1][2], "blk.1.ffn_down_exps.weight");
    }

    #[test]
    fn routed_stack_entries_covers_gated_and_ungated_and_deduplicates_loops() {
        let gated = |blk: usize| {
            let name = |s: &str| format!("blk.{blk}.{s}");
            Layer {
                norms: [Some(name("attn_norm.weight")), None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::None,
                forward: Forward::Routed(moe::Names {
                    router: name("ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: [
                        name("ffn_gate_exps.weight"),
                        name("ffn_up_exps.weight"),
                        name("ffn_down_exps.weight"),
                    ],
                    shared: [
                        name("ffn_gate_shexp.weight"),
                        name("ffn_up_shexp.weight"),
                        name("ffn_down_shexp.weight"),
                    ],
                }),
            }
        };
        let ungated = |blk: usize| {
            let name = |s: &str| format!("blk.{blk}.{s}");
            Layer {
                norms: [None, Some(name("attn_norm.weight"))],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::None,
                forward: Forward::RoutedUngated {
                    router: name("ffn_gate_inp.weight"),
                    bias: Some(name("exp_probs_b.bias")),
                    stacks: [name("ffn_up_exps.weight"), name("ffn_down_exps.weight")],
                    shared: Some([name("ffn_up_shexp.weight"), name("ffn_down_shexp.weight")]),
                },
            }
        };
        let dense = Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::None,
            forward: Forward::None,
        };
        let (map, entries) = routed_stack_entries(&[dense, ungated(2), gated(5), ungated(2)]);
        assert_eq!(map, [None, Some(0), Some(1), Some(0)]);
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0],
            ["blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"]
        );
        assert_eq!(
            entries[1],
            [
                "blk.5.ffn_gate_exps.weight",
                "blk.5.ffn_up_exps.weight",
                "blk.5.ffn_down_exps.weight",
            ]
        );
    }

    fn random_q4k_weight(rows: usize, k: usize, seed: &mut u64) -> Vec<u8> {
        let blocks = (rows * k) / 256;
        let mut out = vec![0u8; blocks * 144];
        for blk in out.as_chunks_mut::<144>().0 {
            // Bounded f16 scales (0x2400 = 0.015625, 0x2000 = 0.0078125) keep SwiGLU intermediates
            // well inside `store_q8_1_block_rounded`'s f16 scale ceiling on positive test inputs.
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            for b in &mut blk[4..] {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (*seed >> 24) as u8;
            }
        }
        out
    }

    fn write_synthetic_moe_gguf(
        path: &Path,
        layers: usize,
        n_experts: usize,
        hidden: usize,
        inter: usize,
    ) {
        let mut seed = 0x5BE1_0001u64;
        let mut entries: Vec<(String, [u64; 3], Vec<u8>)> = Vec::new();
        for l in 0..layers {
            let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
            let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
            let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
            entries.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                [hidden as u64, inter as u64, n_experts as u64],
                g,
            ));
            entries.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                [hidden as u64, inter as u64, n_experts as u64],
                u,
            ));
            entries.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                [inter as u64, hidden as u64, n_experts as u64],
                d,
            ));
        }
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&3u32.to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(path, out).expect("write synthetic gguf");
    }

    #[test]
    #[ignore = "requires an admitted CUDA device; measures conventional constructor allocations"]
    fn expert_store_refuses_unsupported_route_width_before_upload() {
        use crate::kernels::cuda::{allocation_probe::AllocationProbe, live_device_bytes};

        let name = "expert_store_refuses_unsupported_route_width_before_upload";
        if !device_present(name) {
            return;
        }
        let probe = AllocationProbe::start();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("routed.gguf");
        write_synthetic_moe_gguf(&path, 1, 40, 256, 256);
        let gguf = Arc::new(
            GgufWeights::open_any_type(
                &path,
                GgufLimits {
                    max_header_bytes: 1 << 20,
                    max_tensor_bytes: 16 << 20,
                },
                None,
            )
            .unwrap(),
        );
        let ctx = CudaContext::new().unwrap();
        let layer = Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: false,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(Names {
                router: "blk.0.ffn_gate_inp.weight".into(),
                rule: moe::Router::SoftmaxOnly,
                stacks: ["gate", "up", "down"].map(|part| format!("blk.0.ffn_{part}_exps.weight")),
                shared: Default::default(),
            }),
        };
        let open = |experts, used| {
            CompactedExpertStore::from_gguf_with_options(
                &ctx,
                gguf.clone(),
                Some(&path),
                std::slice::from_ref(&layer),
                moe::Dims {
                    hidden: 256,
                    inner: 256,
                    experts,
                    used,
                    gated_shared: false,
                },
                ffn::Join::Swiglu,
                1,
                1,
                MoeEvictConfig::default(),
                CompactedStoreOptions {
                    raw_stage_pool: false,
                    compacted_overlap: false,
                    pinned_host_cache: false,
                    vmm: VmmSwitchConfig::explicit_disabled(),
                    vmm_ledger: None,
                    initial_slots: None,
                },
            )
        };
        let before = (live_device_bytes(), ctx.live_owners());
        for (experts, used) in [(40, 0), (40, 33), (3, 4)] {
            probe.checkpoint("constructor refusal baseline");
            let err = open(experts, used)
                .err()
                .expect("invalid route width must refuse");
            assert!(matches!(&err, EngError::BadRequest(message)
                if message.contains(&format!("unsupported route width {used} for {experts} experts"))));
            probe.assert_no_allocation_since_checkpoint();
            assert_eq!((live_device_bytes(), ctx.live_owners()), before);
            probe.checkpoint("constructor refusal complete");
            eprintln!(
                "clamp refusal: experts={experts} used={used} live_device_bytes={}",
                before.0
            );
        }
        let valid = open(40, 32).expect("top-32 must pass the constructor guard");
        assert!(live_device_bytes() > before.0);
        probe.checkpoint("positive constructor control");
        drop(valid);
        drop(ctx);
        assert_eq!(live_device_bytes(), 0);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn physical_evict_restore_frees_real_vram_and_preserves_graph_and_parity() {
        if !device_present("physical_evict_restore_frees_real_vram_and_preserves_graph_and_parity")
        {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("fifi_s5b_store_test_{}.gguf", std::process::id()));
        // 4 layers x 64 experts x (hidden=512, inter=512) Q4_K -> ~147 KiB/expert, ~37 MiB total.
        let (layers, n_experts, hidden, inter, top_k) =
            (4usize, 64usize, 512usize, 512usize, 4usize);
        write_synthetic_moe_gguf(&tmp, layers, n_experts, hidden, inter);
        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let model_layers: Vec<Layer> = (0..layers)
            .map(|l| Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: format!("blk.{l}"),
                        gate: None,
                        sinks: None,
                    },
                    slot: l,
                },
                forward: Forward::Routed(Names {
                    router: format!("blk.{l}.ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: [
                        format!("blk.{l}.ffn_gate_exps.weight"),
                        format!("blk.{l}.ffn_up_exps.weight"),
                        format!("blk.{l}.ffn_down_exps.weight"),
                    ],
                    shared: [String::new(), String::new(), String::new()],
                }),
            })
            .collect();
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: true,
            decode_reload_budget_us_per_token: 500.0,
            prefill_pcie_budget_bytes_per_k_tokens: 512 << 20,
            max_evict_pct: 25,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 2 << 20,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            32,
            10_880,
            cfg,
        )
        .expect("build store");

        // Build synthetic heat: experts 0..16 hot, 16..64 cold.
        let geom = MoeHeatGeometry::with_default_granule(
            layers,
            n_experts,
            top_k,
            store.layers[0].expert_bytes(),
            10_880,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; layers * n_experts];
        for l in 0..layers {
            for e in 0..16 {
                dec[l * n_experts + e] = 100;
            }
        }
        heat.ingest_epoch_deltas(&dec, &[0u32; 4 * 64]);

        // 1. Demand-driven: zero deficit -> no-op, zero compacted layers.
        let p0 = store.plan(&heat, MemoryPressureDemand::default());
        assert!(p0.is_noop());
        assert!(!store.any_compacted());

        // 2. Pressure-triggered eviction -> physically compacts layers & frees VRAM.
        let vram_before_evict: u64 = store
            .layers
            .iter()
            .map(LayerEntry::current_vram_bytes)
            .sum();
        let p_evict = store.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 4 << 20,
                ..Default::default()
            },
        );
        assert!(matches!(
            p_evict.reason,
            EvictPlanReason::PressureEvict | EvictPlanReason::BudgetCapped
        ));
        assert!(!p_evict.to_evict.is_empty());
        let (mig, err) = store
            .apply_plan(&ctx, &stream, &heat, &p_evict)
            .expect("apply evict");
        assert!(err.is_none());
        assert!(mig.layers_changed > 0);
        assert!(store.any_compacted());
        let vram_after_evict: u64 = store
            .layers
            .iter()
            .map(LayerEntry::current_vram_bytes)
            .sum();
        assert!(
            vram_after_evict < vram_before_evict,
            "physical expert VRAM must shrink: before={vram_before_evict}, after={vram_after_evict}"
        );

        // 3. CUDA Graph capture + replay over compacted bank with hot picks.
        let mut replay: Replay<usize> = Replay::default();
        store.prepare_decode_step();
        let LayerResidency::Compacted {
            bank,
            slot_row_dev,
            last_seen_dev,
            ..
        } = &store.layers[0].residency
        else {
            panic!("layer 0 expected compacted");
        };
        let hot_ids = ctx
            .upload(&encode_i32s(&[0, 1, 2, 3]))
            .expect("upload hot_ids");
        let weights = ctx
            .upload(&encode_f32s(&[0.25, 0.25, 0.25, 0.25]))
            .expect("upload weights");
        let norm_row = ctx
            .upload(&encode_f32s(&vec![0.1f32; hidden]))
            .expect("upload norm_row");
        let out_buf = ctx
            .upload(&encode_f32s(&vec![0.0f32; hidden]))
            .expect("upload out_buf");
        let mailbox = store.mailbox.as_ref().expect("mailbox active");
        for _ in 0..3 {
            let _ = replay
                .run(&ctx, &stream, || {
                    ctx.tiered_classify_lru_to_mailbox(
                        &stream,
                        ClassifyCall {
                            shape: ClassifyShape {
                                n_expert: n_experts,
                                slots: bank.slots_of(),
                                top_k,
                                hidden,
                                layer: 0,
                            },
                            ids: hot_ids.range(0, top_k * 4)?,
                            weights: weights.range(0, top_k * 4)?,
                            slot_row: slot_row_dev.range(0, n_experts * 4)?,
                            norm_row: norm_row.range(0, hidden * 4)?,
                            slot_ids_out: store.scratch.slot_ids.range(0, top_k * 4)?,
                            weights_out: store.scratch.weights.range(0, top_k * 4)?,
                            log_out: store.scratch.log_out.range(0, top_k * LOG_BYTES_PER_PICK)?,
                            ctrl: store.scratch.ctrl.range(0, CTRL_BYTES)?,
                            word: store.scratch.word.range(0, 4)?,
                            mbox_req: store.scratch.dummy_mbox_req.range(0, REQUEST_BYTES)?,
                            mbox_row: store.scratch.dummy_mbox_row.range(0, hidden * 4)?,
                        },
                        last_seen_dev.range(0, bank.slots_of() * size_of::<u64>())?,
                        mailbox,
                    )?;
                    ctx.tiered_wait_add(
                        &stream,
                        WaitAddCall {
                            hidden,
                            ctrl: store.scratch.ctrl.range(0, CTRL_BYTES)?,
                            word: store.scratch.word.range(0, 4)?,
                            resid: out_buf.range(0, hidden * 4)?,
                            mailbox,
                            timeout_ns: MAILBOX_WAIT_TIMEOUT_NS,
                        },
                    )?;
                    Ok(0usize)
                })
                .expect("graph replay");
        }
        assert!(
            replay.recorded(),
            "compacted decode must capture and replay CUDA Graph"
        );
        stream.synchronize().expect("sync");
        store
            .finish_decode_after_sync(&ctx, &stream)
            .expect("mailbox ok");
        let mut visit_bytes = [0u8; 8];
        store
            .scratch
            .ctrl
            .read_at(&stream, 24, &mut visit_bytes)
            .expect("read ctrl[3]");
        let expected_visit = n_experts as u64 + 3;
        assert_eq!(u64::from_le_bytes(visit_bytes), expected_visit);
        let mut seen_raw = vec![0u8; bank.slots_of() * size_of::<u64>()];
        last_seen_dev
            .read_at(&stream, 0, &mut seen_raw)
            .expect("read last_seen_dev");
        let seen: Vec<u64> = seen_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        for (pick, &stamp) in seen.iter().enumerate().take(top_k) {
            assert_eq!(stamp, (expected_visit << 4) | pick as u64);
        }
        for (slot, &stamp) in seen.iter().enumerate().skip(top_k) {
            assert_eq!(stamp, slot as u64);
        }
        // Trigger wrap-around reset via `finish_decode_after_sync` and confirm re-seeding.
        store
            .scratch
            .ctrl
            .write_at(&stream, 24, &LRU_VISIT_WRAP_THRESHOLD.to_le_bytes())
            .expect("inject wrap ctrl[3]");
        store.prepare_decode_step();
        store
            .finish_decode_after_sync(&ctx, &stream)
            .expect("wrap reset ok");
        store
            .scratch
            .ctrl
            .read_at(&stream, 24, &mut visit_bytes)
            .expect("read reset ctrl[3]");
        assert_eq!(u64::from_le_bytes(visit_bytes), n_experts as u64);
        last_seen_dev
            .read_at(&stream, 0, &mut seen_raw)
            .expect("read reset last_seen_dev");
        let reset_seen: Vec<u64> = seen_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        for (slot, &stamp) in reset_seen.iter().enumerate() {
            assert_eq!(stamp, slot as u64);
        }

        // 4. Invalidate graph BEFORE full restoration -> restores to Full & drops cold stages.
        replay = Replay::default();
        let _ = replay;
        let p_restore = store.plan(
            &heat,
            MemoryPressureDemand {
                force_restore_all: true,
                ..Default::default()
            },
        );
        assert!(!p_restore.to_restore.is_empty());
        let (mig_r, err_r) = store
            .apply_plan(&ctx, &stream, &heat, &p_restore)
            .expect("apply restore");
        assert!(err_r.is_none());
        assert!(mig_r.restored_delta == mig.evicted_delta);
        assert!(!store.any_compacted());
        let vram_after_restore: u64 = store
            .layers
            .iter()
            .map(LayerEntry::current_vram_bytes)
            .sum();
        assert_eq!(vram_after_restore, vram_before_evict);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn compacted_forward_matches_full_resident_with_live_cold_misses() {
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use std::rc::Rc;

        if !device_present("compacted_forward_matches_full_resident_with_live_cold_misses") {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("fifi_s5b_parity_test_{}.gguf", std::process::id()));
        let (layers, n_experts, hidden, inter, top_k) =
            (1usize, 32usize, 512usize, 512usize, 4usize);
        let mut seed = 0x5BE2_0001u64;
        // Include router (F32 [hidden, n_experts]) and shared FFN (Q4_K) so we test the REAL
        // `CompactedExpertStore::forward_routed` end-to-end across all 3 paths!
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            g,
        ));
        entries.push((
            "blk.0.ffn_up_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            u,
        ));
        entries.push((
            "blk.0.ffn_down_exps.weight".into(),
            vec![inter as u64, hidden as u64, n_experts as u64],
            12,
            d,
        ));
        // Router weights engineered so every input row strongly selects a mix of hot (0, 1) and
        // cold (24, 25) experts -> guaranteed live cold misses on every path!
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        for (e, bias) in [(0usize, 3.0f32), (1, 2.5), (24, 2.8), (25, 2.2)] {
            for j in 0..hidden {
                router_f32[e * hidden + j] = bias / (hidden as f32).sqrt();
            }
        }
        entries.push((
            "blk.0.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0, // F32
            encode_f32s(&router_f32),
        ));
        let sg = random_q4k_weight(inter, hidden, &mut seed);
        let su = random_q4k_weight(inter, hidden, &mut seed);
        let sd = random_q4k_weight(hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            sg,
        ));
        entries.push((
            "blk.0.ffn_up_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            su,
        ));
        entries.push((
            "blk.0.ffn_down_shexp.weight".into(),
            vec![inter as u64, hidden as u64],
            12,
            sd,
        ));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims, ty, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, out).expect("write parity gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let non_routed_names = vec![
            "blk.0.ffn_gate_inp.weight".to_string(),
            "blk.0.ffn_gate_shexp.weight".to_string(),
            "blk.0.ffn_up_shexp.weight".to_string(),
            "blk.0.ffn_down_shexp.weight".to_string(),
        ];
        let dense_names = vec![
            "blk.0.ffn_gate_shexp.weight".to_string(),
            "blk.0.ffn_up_shexp.weight".to_string(),
            "blk.0.ffn_down_shexp.weight".to_string(),
        ];
        let weights =
            BorrowedLoader::load_native_dense(&ctx, &gguf, &non_routed_names, &dense_names, &[])
                .expect("load non-routed");
        let make_moe_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".into(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [
                "blk.0.ffn_gate_shexp.weight".into(),
                "blk.0.ffn_up_shexp.weight".into(),
                "blk.0.ffn_down_shexp.weight".into(),
            ],
        };
        let moe_names = make_moe_names();
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(make_moe_names()),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 16usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: true,
            decode_reload_budget_us_per_token: 2000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 2 << 20,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            max_rows,
            10_880,
            cfg,
        )
        .expect("store");

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let shared_gu = alloc.floats(max_rows * 2 * inter).expect("shared_gu");
        let shared_act = alloc.floats(max_rows * inter).expect("shared_act");
        let shared_act_q8 = alloc.zeroed(q8(inter, max_rows)).expect("shared_act_q8");

        let io = StepIo {
            family: "test_moe",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        // Helper to run `forward_routed` on `n` deterministic positive rows and read back `out`.
        // `exact` forces the f32 reference path even when the mailbox is armed, so the tag must
        // follow the dispatch rather than the arm state.
        let run_case_io =
            |store: &CompactedExpertStore, n: usize, use_mailbox: bool, exact: bool| -> Vec<f32> {
                let step_io = StepIo { exact, ..io };
                let expected_path = if !store.any_compacted() {
                    moe::ExpertExecPath::FullGpu
                } else if use_mailbox && !exact {
                    moe::ExpertExecPath::MailboxCpuCold
                } else {
                    moe::ExpertExecPath::StagedGpu
                };
                let _ = take_path_notes();
                let before = store.report();
                let mut x_host = vec![0.0f32; n * hidden];
                for r in 0..n {
                    for j in 0..hidden {
                        x_host[r * hidden + j] = 0.05 + 0.002 * ((r * 13 + j * 7) % 17) as f32;
                    }
                }
                let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
                let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
                CudaDev::quantize_q8_1_rows(
                    &io,
                    x_f32.range(0, n * hidden * 4).unwrap(),
                    &x_q8,
                    hidden,
                    n,
                )
                .expect("quantize x");
                let out_buf = alloc.floats(n * hidden).expect("out");
                let shared_sc = ffn::Scratch {
                    gate: Out {
                        dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                        ld: 2 * inter,
                        col_off: 0,
                    },
                    up: Out {
                        dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                        ld: 2 * inter,
                        col_off: inter,
                    },
                    act: Rows::both(&shared_act_q8, &shared_act),
                };
                if use_mailbox {
                    store.prepare_decode_step();
                }
                store
                    .forward_routed(
                        &step_io,
                        0,
                        &moe_names,
                        (dims, ffn::Join::Swiglu),
                        &sc,
                        Some(shared_sc),
                        Rows::both(&x_q8, &x_f32),
                        n,
                        &out_buf,
                        use_mailbox,
                    )
                    .expect("forward_routed");
                stream.synchronize().expect("sync");
                if use_mailbox {
                    store
                        .finish_decode_after_sync(&ctx, &stream)
                        .expect("finish mailbox");
                }
                // The tag must name the path that ran. The store's own counters are the
                // independent witness: only the mailbox path answers cold experts on the CPU pool,
                // and only the staged path reloads cold experts over PCIe.
                assert_eq!(
                    take_path_notes(),
                    vec![(expected_path, 0)],
                    "execution-path tag must name the path that ran"
                );
                let after = store.report();
                match expected_path {
                    moe::ExpertExecPath::MailboxCpuCold => {
                        assert!(
                            after.mailbox_decode_misses_total > before.mailbox_decode_misses_total,
                            "mailbox tag without a CPU-pool cold answer"
                        );
                        assert_eq!(
                            after.physical_reload_bytes_total, before.physical_reload_bytes_total,
                            "mailbox tag with unexpected PCIe cold reload"
                        );
                    }
                    moe::ExpertExecPath::StagedGpu => {
                        assert!(
                            after.physical_reload_bytes_total > before.physical_reload_bytes_total,
                            "staged tag without a PCIe cold reload"
                        );
                        assert_eq!(
                            after.mailbox_decode_misses_total, before.mailbox_decode_misses_total,
                            "staged tag with unexpected CPU-pool cold answer"
                        );
                    }
                    moe::ExpertExecPath::FullGpu => {}
                }
                let mut raw = vec![0u8; n * hidden * 4];
                out_buf.read_at(&stream, 0, &mut raw).expect("read out");
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
        let run_case = |store: &CompactedExpertStore, n: usize, use_mailbox: bool| -> Vec<f32> {
            run_case_io(store, n, use_mailbox, false)
        };

        // 1. Capture Full-resident reference outputs for n=1, n=4 (small-n), n=12 (grouped).
        let ref_n1 = run_case(&store, 1, false);
        let ref_n4 = run_case(&store, 4, false);
        let ref_n12 = run_case(&store, 12, false);

        // 2. Evict cold experts (including 24 and 25, which our router explicitly selects!).
        let geom = MoeHeatGeometry::with_default_granule(
            layers,
            n_experts,
            top_k,
            store.layers[0].expert_bytes(),
            10_880,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; n_experts];
        dec[..16].fill(100);
        heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
        let plan = store.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 4 << 20,
                ..Default::default()
            },
        );
        let (mig, err) = store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("evict");
        assert!(err.is_none());
        assert!(mig.evicted_delta >= 8);
        assert!(store.any_compacted());

        // 3. Verify all 3 compacted paths WITH LIVE COLD MISSES against Full-resident reference!
        let cmp_n1_mailbox = run_case(&store, 1, true);
        let cmp_n4_staged = run_case(&store, 4, false);
        let cmp_n4_staged_repeat = run_case(&store, 4, false); // verifies PinnedBuf reuse!
        let cmp_n12_grouped = run_case(&store, 12, false);

        crate::test_parity::assert_non_trivial_finite("compacted_forward ref_n1", &ref_n1, 1e-3);
        crate::test_parity::assert_non_trivial_finite("compacted_forward ref_n4", &ref_n4, 1e-3);
        crate::test_parity::assert_non_trivial_finite("compacted_forward ref_n12", &ref_n12, 1e-3);
        crate::test_parity::assert_all_finite("compacted_forward cmp_n1_mailbox", &cmp_n1_mailbox);
        // Armed mailbox + `io.exact`: the dispatch must take the staged f32 path, not the mailbox.
        let cmp_n1_armed_exact = run_case_io(&store, 1, true, true);
        crate::test_parity::assert_all_finite(
            "compacted_forward cmp_n1_armed_exact",
            &cmp_n1_armed_exact,
        );

        let err_n1 = crate::test_parity::strict_max_rel_err(&ref_n1, &cmp_n1_mailbox, 1e-3);
        let err_n4 = crate::test_parity::strict_max_rel_err(&ref_n4, &cmp_n4_staged, 1e-3);
        let err_n4_rep =
            crate::test_parity::strict_max_rel_err(&ref_n4, &cmp_n4_staged_repeat, 1e-3);
        let err_n12 = crate::test_parity::strict_max_rel_err(&ref_n12, &cmp_n12_grouped, 1e-3);
        assert!(
            err_n1 < 2e-2,
            "n=1 Mailbox compacted vs Full diverged: max_rel_err={err_n1}"
        );
        crate::test_parity::assert_bits_eq_finite(
            &format!(
                "n=4 small-n GPU staged vs Full must be 0-ULP bit-exact (max_rel_err={err_n4})"
            ),
            &cmp_n4_staged,
            &ref_n4,
        );
        crate::test_parity::assert_bits_eq_finite(
            &format!(
                "n=4 repeat GPU staged vs Full must be 0-ULP bit-exact (max_rel_err={err_n4_rep})"
            ),
            &cmp_n4_staged_repeat,
            &ref_n4,
        );
        crate::test_parity::assert_bits_eq_finite(
            &format!(
                "n=12 grouped GPU staged vs Full must be 0-ULP bit-exact (max_rel_err={err_n12})"
            ),
            &cmp_n12_grouped,
            &ref_n12,
        );

        // Verify live telemetry recorded BOTH mailbox decode misses AND real PCIe H2D staging!
        let rep = store.report();
        assert!(
            rep.mailbox_decode_misses_total >= 1,
            "n=1 mailbox must serve live cold misses (got {})",
            rep.mailbox_decode_misses_total
        );
        assert!(
            rep.physical_reload_bytes_total > 0,
            "n=4 and n=12 GPU staging must record real PCIe H2D reload bytes"
        );
        // Device pass receipt: the cuda-device qualification surface reads it as GPU evidence.
        crate::kernels::cuda::record_device_test_passed(
            "compacted_forward_matches_full_resident_with_live_cold_misses",
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[derive(Clone, Copy)]
    enum SituInputPattern {
        PositiveRamp,
        SignedCentered,
    }

    fn verify_situ_mixed_quant_case(
        ctx: &std::rc::Rc<CudaContext>,
        stream: &DeviceStream,
        label: &str,
        mut seed: u64,
        pattern: SituInputPattern,
    ) {
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use std::rc::Rc;

        let tmp = std::env::temp_dir().join(format!(
            "fifi_s5c_raon_situ_parity_{}_{}.gguf",
            std::process::id(),
            label
        ));
        // Mirror Raon-1's exact routed geometry pattern:
        // - Leading dense block (`blk.0` absent from routed stacks; routed layer is `blk.1`)
        // - Non-256 intermediate width (`inter = 128`, multiple of 32)
        // - Mixed quantization (`gate = Q4_K`, `up = Q4_K`, `down = Q8_0`)
        // - `Router::Sigmoid { bias }` + `ffn::Join::Situ { beta: 4.0, linear_beta: 25.0 }`
        let (layers, n_experts, hidden, inter, top_k) =
            (1usize, 32usize, 512usize, 128usize, 6usize);
        let situ_join = ffn::Join::Situ {
            beta: 4.0,
            linear_beta: 25.0,
        };
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((*s >> 40) as f32) / (1u32 << 24) as f32;
            (v - 0.5) * 0.25
        };
        let random_q8_0 = |rows: usize, k: usize, s: &mut u64| -> Vec<u8> {
            let vals: Vec<f32> = (0..rows * k).map(|_| next_f32(s)).collect();
            crate::weights::encode_q8_0(&vals).expect("encode q8_0")
        };

        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q8_0(n_experts * hidden, inter, &mut seed);
        entries.push((
            "blk.1.ffn_gate_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12, // Q4_K
            g,
        ));
        entries.push((
            "blk.1.ffn_up_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12, // Q4_K
            u,
        ));
        entries.push((
            "blk.1.ffn_down_exps.weight".into(),
            vec![inter as u64, hidden as u64, n_experts as u64],
            8, // Q8_0
            d,
        ));
        // Router + bias engineered to strongly select hot (0, 1, 2, 3) AND cold (24, 25) experts!
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        for (e, w) in [
            (0usize, 3.0f32),
            (1, 2.8),
            (2, 2.6),
            (3, 2.4),
            (24, 2.7),
            (25, 2.5),
        ] {
            for j in 0..hidden {
                router_f32[e * hidden + j] = w / (hidden as f32).sqrt();
            }
        }
        entries.push((
            "blk.1.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            encode_f32s(&router_f32),
        ));
        let bias_f32 = vec![0.05f32; n_experts];
        entries.push((
            "blk.1.exp_probs_b.bias".into(),
            vec![n_experts as u64],
            0,
            encode_f32s(&bias_f32),
        ));
        let sg = random_q4k_weight(inter, hidden, &mut seed);
        let su = random_q4k_weight(inter, hidden, &mut seed);
        let sd = random_q8_0(hidden, inter, &mut seed);
        entries.push((
            "blk.1.ffn_gate_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            sg,
        ));
        entries.push((
            "blk.1.ffn_up_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            su,
        ));
        entries.push((
            "blk.1.ffn_down_shexp.weight".into(),
            vec![inter as u64, hidden as u64],
            8,
            sd,
        ));

        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims, ty, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, out).expect("write raon situ gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let non_routed_names = vec![
            "blk.1.ffn_gate_inp.weight".to_string(),
            "blk.1.exp_probs_b.bias".to_string(),
            "blk.1.ffn_gate_shexp.weight".to_string(),
            "blk.1.ffn_up_shexp.weight".to_string(),
            "blk.1.ffn_down_shexp.weight".to_string(),
        ];
        let dense_names = vec![
            "blk.1.ffn_gate_shexp.weight".to_string(),
            "blk.1.ffn_up_shexp.weight".to_string(),
            "blk.1.ffn_down_shexp.weight".to_string(),
        ];
        let weights =
            BorrowedLoader::load_native_dense(ctx, &gguf, &non_routed_names, &dense_names, &[])
                .expect("load non-routed");
        let make_moe_names = || Names {
            router: "blk.1.ffn_gate_inp.weight".into(),
            rule: moe::Router::Sigmoid {
                bias: Some("blk.1.exp_probs_b.bias".into()),
                rule: moe::SigmoidRule::Device,
            },
            stacks: [
                "blk.1.ffn_gate_exps.weight".into(),
                "blk.1.ffn_up_exps.weight".into(),
                "blk.1.ffn_down_exps.weight".into(),
            ],
            shared: [
                "blk.1.ffn_gate_shexp.weight".into(),
                "blk.1.ffn_up_shexp.weight".into(),
                "blk.1.ffn_down_shexp.weight".into(),
            ],
        };
        let moe_names = make_moe_names();
        let model_layers = vec![
            // Leading dense layer (`blk.0`) skipped by CompactedExpertStore
            Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: "blk.0".into(),
                        gate: None,
                        sinks: None,
                    },
                    slot: 0,
                },
                forward: Forward::Dense([
                    "blk.0.ffn_gate.weight".into(),
                    "blk.0.ffn_up.weight".into(),
                    "blk.0.ffn_down.weight".into(),
                ]),
            },
            // First routed layer at `blk.1` -> routed_idx = 0!
            Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: "blk.1".into(),
                        gate: None,
                        sinks: None,
                    },
                    slot: 1,
                },
                forward: Forward::Routed(make_moe_names()),
            },
        ];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 16usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: true,
            decode_reload_budget_us_per_token: 2000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 2 << 20,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf_with_join(
            ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            situ_join,
            max_rows,
            8_064,
            cfg,
        )
        .expect("store");
        assert_eq!(store.routed_layer_count(), 1);

        let alloc = OnDevice(ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let shared_gu = alloc.floats(max_rows * 2 * inter).expect("shared_gu");
        let shared_act = alloc.floats(max_rows * inter).expect("shared_act");
        let shared_act_q8 = alloc.zeroed(q8(inter, max_rows)).expect("shared_act_q8");

        let make_io = |exact: bool| StepIo {
            family: "test_raon_situ",
            ctx: Rc::as_ref(ctx),
            stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact,
        };

        let run_case_with_exact =
            |store: &CompactedExpertStore, n: usize, use_mailbox: bool, exact: bool| -> Vec<f32> {
                let io = make_io(exact);
                let mut x_host = vec![0.0f32; n * hidden];
                for r in 0..n {
                    for j in 0..hidden {
                        x_host[r * hidden + j] = match pattern {
                            SituInputPattern::PositiveRamp => {
                                0.05 + 0.002 * ((r * 13 + j * 7) % 17) as f32
                            }
                            SituInputPattern::SignedCentered => {
                                0.035 + 0.006 * (((r * 17 + j * 11 + 5) % 29) as f32 - 14.0)
                            }
                        };
                    }
                }
                let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
                let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
                CudaDev::quantize_q8_1_rows(
                    &io,
                    x_f32.range(0, n * hidden * 4).unwrap(),
                    &x_q8,
                    hidden,
                    n,
                )
                .expect("quantize x");
                let out_buf = alloc.floats(n * hidden).expect("out");
                let shared_sc = ffn::Scratch {
                    gate: Out {
                        dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                        ld: 2 * inter,
                        col_off: 0,
                    },
                    up: Out {
                        dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                        ld: 2 * inter,
                        col_off: inter,
                    },
                    act: Rows::both(&shared_act_q8, &shared_act),
                };
                if use_mailbox {
                    store.prepare_decode_step();
                }
                store
                    .forward_routed(
                        &io,
                        0,
                        &moe_names,
                        (dims, situ_join),
                        &sc,
                        Some(shared_sc),
                        Rows::both(&x_q8, &x_f32),
                        n,
                        &out_buf,
                        use_mailbox,
                    )
                    .expect("forward_routed");
                stream.synchronize().expect("sync");
                if use_mailbox {
                    store
                        .finish_decode_after_sync(ctx, stream)
                        .expect("finish mailbox");
                }
                let mut raw = vec![0u8; n * hidden * 4];
                out_buf.read_at(stream, 0, &mut raw).expect("read out");
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
        let run_case = |store: &CompactedExpertStore, n: usize, use_mailbox: bool| -> Vec<f32> {
            run_case_with_exact(store, n, use_mailbox, false)
        };

        let ref_n1 = run_case(&store, 1, false);
        let ref_n1_exact = run_case_with_exact(&store, 1, false, true);
        let ref_n4 = run_case(&store, 4, false);
        let ref_n12 = run_case(&store, 12, false);

        // Cold-boot eviction keeping 0..16 hot and evicting 24, 25.
        let geom = MoeHeatGeometry::with_default_granule(
            layers,
            n_experts,
            top_k,
            store.layers[0].expert_bytes(),
            8_064,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; n_experts];
        dec[..16].fill(100);
        heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
        let plan = store.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 2 << 20,
                ..Default::default()
            },
        );
        let (mig, err) = store.apply_plan(ctx, stream, &heat, &plan).expect("evict");
        assert!(err.is_none());
        assert!(mig.evicted_delta >= 8);
        assert!(store.any_compacted());
        assert!(
            store.mailbox.is_some(),
            "{label}: offset blk.1 routed layer with Q4_K+Q8_0 and inter=128 must arm Mailbox"
        );

        let cmp_n1_mailbox = run_case(&store, 1, true);
        let cmp_n1_staged_exact = run_case_with_exact(&store, 1, false, true);
        let cmp_n4_staged = run_case(&store, 4, false);
        let cmp_n12_grouped = run_case(&store, 12, false);

        // 1. Exact IEEE-754 bitwise GPU equivalence (`n=4` small-`n` staged and `n=12` grouped vs `Full`).
        crate::test_parity::assert_non_trivial_finite(
            &format!("Raon SiTU [{label}] ref_n4"),
            &ref_n4,
            1e-3,
        );
        crate::test_parity::assert_non_trivial_finite(
            &format!("Raon SiTU [{label}] ref_n12"),
            &ref_n12,
            1e-3,
        );
        crate::test_parity::assert_bits_eq_finite(
            &format!("Raon SiTU [{label}] n=4 staged vs Full (0-ULP GPU Q8_1)"),
            &cmp_n4_staged,
            &ref_n4,
        );
        crate::test_parity::assert_bits_eq_finite(
            &format!("Raon SiTU [{label}] n=12 grouped vs Full (0-ULP GPU Q8_1)"),
            &cmp_n12_grouped,
            &ref_n12,
        );

        // 2. Equivalent-precision (`f32`-vs-`f32` `exact=true`): GPU staged `exact=true` vs `Full (exact=true)`.
        crate::test_parity::assert_non_trivial_finite(
            &format!("Raon SiTU [{label}] ref_n1_exact"),
            &ref_n1_exact,
            1e-3,
        );
        crate::test_parity::assert_all_finite(
            &format!("Raon SiTU [{label}] cmp_n1_staged_exact"),
            &cmp_n1_staged_exact,
        );
        let err_n1_exact =
            crate::test_parity::strict_max_rel_err(&cmp_n1_staged_exact, &ref_n1_exact, 1e-3);
        assert!(
            err_n1_exact < 1e-4,
            "Raon SiTU [{label}] n=1 exact=true staged vs Full diverged: max_rel_err={err_n1_exact}"
        );
        crate::test_parity::assert_bits_eq_finite(
            &format!(
                "Raon SiTU [{label}] n=1 staged (exact=true) vs Full (exact=true) (0-ULP f32, max_rel_err={err_n1_exact})"
            ),
            &cmp_n1_staged_exact,
            &ref_n1_exact,
        );

        // 3. Cross-precision path (`CPU f32` `expert_cpu_any` cold misses + `GPU Q8_1` shared/hits vs
        //    `Full GPU double-Q8_1`). On mixed-quant layers (`[Q4_K, Q4_K, Q8_0]`), `CpuPool`
        //    evaluates cold misses `[24, 25]` in unquantized `f32`, while GPU `Full (exact=false)`
        //    and Mailbox's `shared` + resident hits quantize both `x_q8` and `situ_quant` to symmetric
        //    8-bit `Q8_1` (single-stage half-LSB step bound `1 / 254 ~= 3.94e-3`). Following
        //    `expert_cpu_q8k.rs:675,723` (`5%` scale floor for cancellation coordinates, `< 3e-2`
        //    mean relative error), enforce `max_abs <= 2.5e-3 * rms` (< one `Q8_1` half-step),
        //    `mean_rel_err < 1e-2` (floor `0.05 * rms`), `max_rel_err < 5e-2` (= `2.5e-3 / 0.05`),
        //    and cosine `>= 0.9999`.
        let cross_bounds = crate::test_parity::CrossPrecisionBounds {
            min_ref_max_abs: 1e-3,
            min_cosine: 0.9999,
            max_rms_rel_abs: 2.5e-3,
            floor_rms_fraction: 0.05,
            min_floor: 1e-3,
            max_mean_rel_err: 1e-2,
            max_rel_err: 5e-2,
        };
        let _cross_metrics = crate::test_parity::assert_cross_precision_parity(
            &format!("Raon SiTU [{label}] n=1 Mailbox (CPU f32 misses) vs Full Q8_1"),
            &cmp_n1_mailbox,
            &ref_n1,
            cross_bounds,
        );
        let rep = store.report();
        assert!(
            rep.mailbox_decode_misses_total >= 1,
            "{label}: Raon SiTU n=1 Mailbox must serve live cold misses"
        );
        assert!(
            rep.physical_reload_bytes_total > 0,
            "{label}: Raon SiTU n=4/n=12 GPU staging must record real PCIe H2D reload bytes"
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn situ_mixed_quant_offset_compacted_forward_matches_full_resident_with_live_cold_misses() {
        use std::rc::Rc;

        if !device_present(
            "situ_mixed_quant_offset_compacted_forward_matches_full_resident_with_live_cold_misses",
        ) {
            return;
        }
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        for (label, seed, pattern) in [
            (
                "seed_5c01_pos",
                0x5C01_9A01u64,
                SituInputPattern::PositiveRamp,
            ),
            (
                "seed_9e37_signed",
                0x9E37_79B9_7F4A_7C15u64,
                SituInputPattern::SignedCentered,
            ),
        ] {
            verify_situ_mixed_quant_case(&ctx, &stream, label, seed, pattern);
        }
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn isolate_compacted_expert_parity_factors() {
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use crate::kernels::expert_cpu::{ExpertActivation, ExpertShape, ExpertSlices};
        use crate::kernels::expert_cpu_q8g::{
            ExpertScratchQ8g, expert_forward_q8g_with_activation,
        };
        use std::rc::Rc;

        if !crate::kernels::cuda::device_present("isolate_compacted_expert_parity_factors") {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_s5_parity_iso_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        // Match Qwen3.6-35B-A3B exact MoE geometry (`hidden=2048, inter=512, top_k=8`, Q4_K).
        // Use `n_experts=48` with `max_evict_pct=50` so 24 cold experts [24..48) can be evicted
        // (3 batches of `stage_cap=8`) while [0..24) stay resident.
        let (layers, n_experts, hidden, inter, top_k) =
            (1usize, 48usize, 2048usize, 512usize, 8usize);
        let mut seed = 0x5BE2_9001u64;
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "blk.0.ffn_gate_exps.weight".into(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                g.clone(),
            ),
            (
                "blk.0.ffn_up_exps.weight".into(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                u.clone(),
            ),
            (
                "blk.0.ffn_down_exps.weight".into(),
                vec![inter as u64, hidden as u64, n_experts as u64],
                12,
                d.clone(),
            ),
        ];

        // Engineer router logits across 5 orthogonal one-hot columns (0..5) so we can exercise
        // every compacted routing regime deterministically on the exact same GGUF & store:
        // - col 0 (mixed): interleaved hot/cold [0, 24, 1, 25, 2, 26, 3, 27] (4 hot, 4 cold)
        // - col 1 (c_used=1): single cold miss  [0, 1, 2, 3, 4, 5, 6, 24]    (7 hot, 1 cold)
        // - col 2 (all_cold_a): all cold A      [24..32) (0 hot, 8 cold)
        // - col 3 (all_cold_b): all cold B      [32..40) (0 hot, 8 cold)
        // - col 4 (all_cold_c): all cold C      [40..48) (0 hot, 8 cold)
        // Combining cols 2 & 3 hits 16 unique cold experts (2 batches, dual-bank fast path);
        // combining cols 2, 3 & 4 hits 24 unique cold experts (3 batches, full ping-pong path).
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        let patterns: [(usize, [(usize, f32); 8]); 5] = [
            (
                0,
                [
                    (0, 4.0),
                    (24, 3.8),
                    (1, 3.6),
                    (25, 3.4),
                    (2, 3.2),
                    (26, 3.0),
                    (3, 2.8),
                    (27, 2.6),
                ],
            ),
            (
                1,
                [
                    (0, 4.0),
                    (1, 3.8),
                    (2, 3.6),
                    (3, 3.4),
                    (4, 3.2),
                    (5, 3.0),
                    (6, 2.8),
                    (24, 2.6),
                ],
            ),
            (
                2,
                [
                    (24, 4.0),
                    (25, 3.8),
                    (26, 3.6),
                    (27, 3.4),
                    (28, 3.2),
                    (29, 3.0),
                    (30, 2.8),
                    (31, 2.6),
                ],
            ),
            (
                3,
                [
                    (32, 4.0),
                    (33, 3.8),
                    (34, 3.6),
                    (35, 3.4),
                    (36, 3.2),
                    (37, 3.0),
                    (38, 2.8),
                    (39, 2.6),
                ],
            ),
            (
                4,
                [
                    (40, 4.0),
                    (41, 3.8),
                    (42, 3.6),
                    (43, 3.4),
                    (44, 3.2),
                    (45, 3.0),
                    (46, 2.8),
                    (47, 2.6),
                ],
            ),
        ];
        for (col, biases) in patterns {
            for (e, bias) in biases {
                router_f32[e * hidden + col] = bias;
            }
        }
        entries.push((
            "blk.0.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            encode_f32s(&router_f32),
        ));
        // Non-zero gated shared-expert vector matching Qwen3.6 (`Router::Softmax { shared_gate }`).
        let mut shared_gate_f32 = vec![0.0f32; hidden];
        shared_gate_f32[0..5].fill(0.75);
        entries.push((
            "blk.0.ffn_gate_inp_shexp.weight".into(),
            vec![hidden as u64],
            0,
            encode_f32s(&shared_gate_f32),
        ));
        let sg = random_q4k_weight(inter, hidden, &mut seed);
        let su = random_q4k_weight(inter, hidden, &mut seed);
        let sd = random_q4k_weight(hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            sg,
        ));
        entries.push((
            "blk.0.ffn_up_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            su,
        ));
        entries.push((
            "blk.0.ffn_down_shexp.weight".into(),
            vec![inter as u64, hidden as u64],
            12,
            sd,
        ));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims, ty, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, out).expect("write parity gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let non_routed_names = vec![
            "blk.0.ffn_gate_inp.weight".to_string(),
            "blk.0.ffn_gate_inp_shexp.weight".to_string(),
            "blk.0.ffn_gate_shexp.weight".to_string(),
            "blk.0.ffn_up_shexp.weight".to_string(),
            "blk.0.ffn_down_shexp.weight".to_string(),
        ];
        let dense_names = vec![
            "blk.0.ffn_gate_shexp.weight".to_string(),
            "blk.0.ffn_up_shexp.weight".to_string(),
            "blk.0.ffn_down_shexp.weight".to_string(),
        ];
        let weights =
            BorrowedLoader::load_native_dense(&ctx, &gguf, &non_routed_names, &dense_names, &[])
                .expect("load non-routed");
        let make_moe_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".into(),
            rule: moe::Router::Softmax {
                shared_gate: "blk.0.ffn_gate_inp_shexp.weight".into(),
            },
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [
                "blk.0.ffn_gate_shexp.weight".into(),
                "blk.0.ffn_up_shexp.weight".into(),
                "blk.0.ffn_down_shexp.weight".into(),
            ],
        };
        let moe_names = make_moe_names();
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(make_moe_names()),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: true,
        };
        let max_rows = 16usize;
        // `staging_reserve_bytes: 1` clamps `cold_cap` to `top_k` (8), forcing multi-batch
        // staging (`cold_unique.len() == 16 > stage_cap == 8`) in the multi-batch test below.
        let cfg = MoeEvictConfig {
            enabled: true,
            decode_reload_budget_us_per_token: 2000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 1,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            max_rows,
            10_880,
            cfg,
        )
        .expect("store");
        assert_eq!(
            store.cold_cap, top_k,
            "cold_cap must clamp to top_k for multi-batch test"
        );

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let shared_gu = alloc.floats(max_rows * 2 * inter).expect("shared_gu");
        let shared_act = alloc.floats(max_rows * inter).expect("shared_act");
        let shared_act_q8 = alloc.zeroed(q8(inter, max_rows)).expect("shared_act_q8");

        let io = StepIo {
            family: "iso_moe",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        // f32-dequant accuracy reference (no q8_1 step); forces the GPU f32 path and
        // bypasses the mailbox CPU-cold routing (`!io.exact` gate in forward_routed).
        let io_exact = StepIo { exact: true, ..io };

        let make_x_host = |row_cols: &[usize]| -> Vec<f32> {
            let n = row_cols.len();
            let mut x_host = vec![0.0f32; n * hidden];
            for (r, &col) in row_cols.iter().enumerate() {
                x_host[r * hidden + col] = 1.0; // drives router & shared_gate cleanly
                for j in 5..hidden {
                    // Signed varied activations with slight positive mean so Q4_K (q*d - dmin)
                    // produces realistic mixed-sign gate/up pre-activations with active SwiGLU.
                    let v = ((r * 37 + j * 131 + (j / 32) * 19) % 200) as f32 / 100.0 - 0.75;
                    x_host[r * hidden + j] = v * (0.2 + ((j / 32) % 5) as f32 * 0.25);
                }
            }
            x_host
        };

        let read_f32s = |buf: &DeviceBuffer, count: usize| -> Vec<f32> {
            let mut raw = vec![0u8; count * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read f32s");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        let run_case_io = |store: &CompactedExpertStore,
                           row_cols: &[usize],
                           use_mailbox: bool,
                           io: &StepIo|
         -> Vec<f32> {
            let n = row_cols.len();
            let x_host = make_x_host(row_cols);
            let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize x");
            let out_buf = alloc.floats(n * hidden).expect("out");
            let shared_sc = ffn::Scratch {
                gate: Out {
                    dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                    ld: 2 * inter,
                    col_off: 0,
                },
                up: Out {
                    dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                    ld: 2 * inter,
                    col_off: inter,
                },
                act: Rows::both(&shared_act_q8, &shared_act),
            };
            if use_mailbox {
                store.prepare_decode_step();
            }
            store
                .forward_routed(
                    io,
                    0,
                    &moe_names,
                    (dims, ffn::Join::Swiglu),
                    &sc,
                    Some(shared_sc),
                    Rows::both(&x_q8, &x_f32),
                    n,
                    &out_buf,
                    use_mailbox,
                )
                .expect("forward_routed");
            stream.synchronize().expect("sync");
            if use_mailbox {
                store
                    .finish_decode_after_sync(&ctx, &stream)
                    .expect("finish mailbox");
            }
            read_f32s(&out_buf, n * hidden)
        };

        let assert_bit_exact = |label: &str, expected: &[f32], actual: &[f32]| {
            crate::test_parity::assert_bits_eq_finite(
                &format!("{label}: must be 0-ULP bit-exact with Full"),
                actual,
                expected,
            );
        };
        let run_case = |store: &CompactedExpertStore, row_cols: &[usize], use_mailbox: bool| {
            run_case_io(store, row_cols, use_mailbox, &io)
        };

        // Row routing schedules covering every compacted edge case:
        let mixed_1 = [0usize];
        let mixed_4 = [0usize; 4];
        let mixed_12 = [0usize; 12];
        let single_miss_1 = [1usize];
        let single_miss_4 = [1usize; 4];
        let single_miss_12 = [1usize; 12];
        let all_cold_1 = [2usize];
        let all_cold_4 = [2usize; 4];
        let all_cold_12 = [2usize; 12];
        // Multi-batch schedules:
        // - 2-batch (`16` unique cold experts == 2 * stage_cap(8)): dual-bank `[0,1,2]` fast path.
        // - 3-batch (`24` unique cold experts == 3 * stage_cap(8)): full ping-pong Phase 1 `[0,1]` + Phase 2 `[2]`.
        let multibatch_4 = [2usize, 3, 0, 1];
        let multibatch_12 = [2usize, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1];
        let multibatch3_4 = [4usize, 2, 3, 0];
        let multibatch3_12 = [4usize, 2, 3, 0, 4, 2, 3, 1, 4, 2, 3, 0];

        // Capture Full-resident references AND capture per-expert GPU `sc.down` + router
        // `ids/weights` + gated `shared` at n=1!
        let ref_n1 = run_case(&store, &mixed_1, false);
        let ref_down_n1 = read_f32s(&sc.down, top_k * hidden);
        let ref_shared_n1 = read_f32s(&sc.shared, hidden);
        let ref_shared_gate_n1 = read_f32s(&sc.gated.as_ref().expect("gated").0, 1)[0];
        let mut ids_raw = vec![0u8; top_k * 4];
        sc.ids.read_at(&stream, 0, &mut ids_raw).expect("read ids");
        let ref_ids: Vec<i32> = ids_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let ref_weights = read_f32s(&sc.weights, top_k);
        let rms = |xs: &[f32]| {
            (xs.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / xs.len() as f64).sqrt()
        };
        let down_rms = rms(&ref_down_n1);
        let shared_rms = rms(&ref_shared_n1);
        let out_rms = rms(&ref_n1);
        eprintln!(
            "ISO_PARITY | ref_down_n1 rms={down_rms:.6e} ref_shared_n1 rms={shared_rms:.6e} shared_gate={ref_shared_gate_n1:.6} ref_n1 rms={out_rms:.6e}"
        );
        assert!(
            down_rms > 1e-2,
            "ref_down_n1 must be non-trivial (got rms={down_rms})"
        );
        assert!(
            shared_rms > 1e-2,
            "ref_shared_n1 must be non-trivial (got rms={shared_rms})"
        );
        assert!(
            ref_shared_gate_n1 > 0.5 && ref_shared_gate_n1 < 0.9,
            "unexpected shared_gate={ref_shared_gate_n1}"
        );
        assert!(
            out_rms > 1e-2,
            "ref_n1 must be non-trivial (got rms={out_rms})"
        );

        let ref_n4 = run_case(&store, &mixed_4, false);
        let ref_n12 = run_case(&store, &mixed_12, false);
        let ref_single_1 = run_case(&store, &single_miss_1, false);
        let ref_single_4 = run_case(&store, &single_miss_4, false);
        let ref_single_12 = run_case(&store, &single_miss_12, false);
        let ref_all_cold_1 = run_case(&store, &all_cold_1, false);
        let ref_all_cold_4 = run_case(&store, &all_cold_4, false);
        let ref_all_cold_12 = run_case(&store, &all_cold_12, false);
        let ref_multibatch_4 = run_case(&store, &multibatch_4, false);
        let ref_multibatch_12 = run_case(&store, &multibatch_12, false);
        let ref_multibatch3_4 = run_case(&store, &multibatch3_4, false);
        let ref_multibatch3_12 = run_case(&store, &multibatch3_12, false);

        // Evict cold experts [24..48) (24 cold experts, keeping [0..24) resident).
        let geom = MoeHeatGeometry::with_default_granule(
            layers,
            n_experts,
            top_k,
            store.layers[0].expert_bytes(),
            10_880,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; n_experts];
        dec[..24].fill(100);
        heat.ingest_epoch_deltas(&dec, &vec![0u32; n_experts]);
        let plan = store.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 64 << 20,
                ..Default::default()
            },
        );
        let (mig, err) = store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("evict");
        assert!(
            err.is_none() && mig.evicted_delta == 24,
            "expected 24 evicted experts for 3-batch test, got {} (err={err:?})",
            mig.evicted_delta
        );
        let expected_stage_vram = 2u64 * (store.cold_cap as u64) * store.layers[0].expert_bytes();
        assert_eq!(
            store.staging_vram_bytes(),
            expected_stage_vram,
            "double-buffered staging_vram_bytes must equal 2 * cold_cap * expert_bytes"
        );

        // With `use_mailbox = false` (default), Mailbox is NOT armed (`disables_graph() == true`).
        assert!(store.mailbox.is_none());
        assert!(store.disables_graph());

        let cmp_n1_mailbox = run_case(&store, &mixed_1, true);
        let cmp_n1_staged = run_case(&store, &mixed_1, false);
        let cmp_n4_staged = run_case(&store, &mixed_4, false);
        let cmp_n12_grouped = run_case(&store, &mixed_12, false);

        // Emulate exact `moe_combine` pick-order accumulation on host (matching moe_combine.cu):
        // s = w[0]*d[0]; for i in 1..top_k { s += w[i]*d[i]; } s += shared_gate * shared; out = 0 + s.
        let exact_combine = |downs: &[Vec<f32>]| -> Vec<f32> {
            let mut out = vec![0.0f32; hidden];
            for col in 0..hidden {
                let mut s = ref_weights[0] * downs[0][col];
                for k in 1..top_k {
                    s += ref_weights[k] * downs[k][col];
                }
                s += ref_shared_gate_n1 * ref_shared_n1[col];
                out[col] = 0.0f32 + s;
            }
            out
        };

        // Compute CPU Q8g outputs for the 4 missed experts independently, then combine with GPU hits
        // in EXACT pick order to isolate Factor 1 (CPU Q8g arithmetic) with ZERO split-combine noise!
        let x1 = make_x_host(&mixed_1);
        let gate_stride = g.len() / n_experts;
        let up_stride = u.len() / n_experts;
        let down_stride = d.len() / n_experts;
        let shape = ExpertShape { hidden, inter };
        let mut q8g_scratch = ExpertScratchQ8g::new(shape);
        let downs_gpu: Vec<Vec<f32>> = (0..top_k)
            .map(|k| ref_down_n1[k * hidden..(k + 1) * hidden].to_vec())
            .collect();
        let mut downs_factor1 = downs_gpu.clone();
        let mut downs_factor1_rounded = downs_gpu.clone();

        let stats = |name: &str, a: &[f32], b: &[f32]| {
            assert_eq!(
                a.len(),
                b.len(),
                "ISO_PARITY {name}: length mismatch ({} vs {})",
                a.len(),
                b.len()
            );
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            let mut max_ulp = 0u32;
            let mut exact_bits = 0usize;
            let mut non_finite = 0usize;
            for (&x, &y) in a.iter().zip(b) {
                if !x.is_finite() || !y.is_finite() {
                    non_finite += 1;
                    max_abs = f32::INFINITY;
                    max_rel = f32::INFINITY;
                    max_ulp = u32::MAX;
                    continue;
                }
                let diff = (x - y).abs();
                let rel = diff / x.abs().max(y.abs()).max(1e-3);
                if !diff.is_finite() || !rel.is_finite() {
                    non_finite += 1;
                    max_abs = f32::INFINITY;
                    max_rel = f32::INFINITY;
                    max_ulp = u32::MAX;
                    continue;
                }
                if diff > max_abs {
                    max_abs = diff;
                }
                if rel > max_rel {
                    max_rel = rel;
                }
                if x.to_bits() == y.to_bits() {
                    exact_bits += 1;
                } else {
                    let ulp = crate::test_parity::strict_ulp_apart(x, y).unwrap_or(u32::MAX);
                    if ulp > max_ulp {
                        max_ulp = ulp;
                    }
                }
            }
            eprintln!(
                "ISO_PARITY | {name:44} | max_abs={max_abs:.6e} | max_rel={max_rel:.6e} | max_ulp={max_ulp:>10} | exact_bits={exact_bits}/{total} | non_finite={non_finite}",
                total = a.len()
            );
            assert_eq!(
                non_finite, 0,
                "ISO_PARITY {name}: detected {non_finite} non-finite elements"
            );
        };

        let rounded_policy = crate::kernels::expert_cpu_q8g::Q8QuantPolicy::RoundedFp16Scale;
        eprintln!("ISO_PARITY | router picks={ref_ids:?} weights={ref_weights:?}");
        for k in 0..top_k {
            let eid = ref_ids[k] as usize;
            if eid >= 24 {
                let slices = ExpertSlices {
                    gate: &g[eid * gate_stride..(eid + 1) * gate_stride],
                    up: &u[eid * up_stride..(eid + 1) * up_stride],
                    down: &d[eid * down_stride..(eid + 1) * down_stride],
                };
                let mut cpu_out = vec![0.0f32; hidden];
                expert_forward_q8g_with_activation(
                    DotBackend::detect(),
                    shape,
                    &slices,
                    &x1,
                    ExpertActivation::Swiglu,
                    &mut q8g_scratch,
                    &mut cpu_out,
                )
                .expect("q8g legacy");
                stats(
                    &format!("PER_EXPERT_Q8G_LEGACY_vs_GPU (pick={k},e={eid})"),
                    &downs_gpu[k],
                    &cpu_out,
                );
                downs_factor1[k] = cpu_out;

                let mut cpu_rounded = vec![0.0f32; hidden];
                crate::kernels::expert_cpu_q8g::expert_forward_q8g_with_activation_and_policy(
                    DotBackend::detect(),
                    shape,
                    &slices,
                    &x1,
                    ExpertActivation::Swiglu,
                    rounded_policy,
                    &mut q8g_scratch,
                    &mut cpu_rounded,
                )
                .expect("q8g rounded");
                stats(
                    &format!("PER_EXPERT_Q8G_ROUNDED_FP16_vs_GPU (p={k},e={eid})"),
                    &downs_gpu[k],
                    &cpu_rounded,
                );
                downs_factor1_rounded[k] = cpu_rounded;
            }
        }

        // Emulate Factor 2 ALONE on host using EXACT GPU downs, AND rounded Q8g + split combine.
        let split_combine = |downs: &[Vec<f32>]| -> Vec<f32> {
            let mut out = vec![0.0f32; hidden];
            for col in 0..hidden {
                let mut hit_sum = 0.0f32;
                let mut first_hit = true;
                for k in 0..top_k {
                    let prod = if (ref_ids[k] as usize) < 24 {
                        ref_weights[k] * downs[k][col]
                    } else {
                        0.0f32
                    };
                    if first_hit {
                        hit_sum = prod;
                        first_hit = false;
                    } else {
                        hit_sum += prod;
                    }
                }
                let mut acc = hit_sum + ref_shared_gate_n1 * ref_shared_n1[col];
                let mut miss_sum = 0.0f32;
                let mut first_miss = true;
                for k in 0..top_k {
                    if (ref_ids[k] as usize) >= 24 {
                        let prod = ref_weights[k] * downs[k][col];
                        if first_miss {
                            miss_sum = prod;
                            first_miss = false;
                        } else {
                            miss_sum += prod;
                        }
                    }
                }
                acc += miss_sum;
                out[col] = acc;
            }
            out
        };
        let host_exact_gpu = exact_combine(&downs_gpu);
        let host_factor1_only = exact_combine(&downs_factor1);
        let host_factor1_rounded = exact_combine(&downs_factor1_rounded);
        let host_factor2_only = split_combine(&downs_gpu);
        let host_rounded_plus_split = split_combine(&downs_factor1_rounded);

        stats(
            "0_CONTROL_host_exact_combine_vs_GPU_Full_n1",
            &ref_n1,
            &host_exact_gpu,
        );
        stats("1_GROUPED_n12_vs_Full_n12", &ref_n12, &cmp_n12_grouped);
        stats("2a_DEFAULT_GPU_staged_n1_vs_Full", &ref_n1, &cmp_n1_staged);
        stats("2b_DEFAULT_GPU_staged_n4_vs_Full", &ref_n4, &cmp_n4_staged);
        stats("2c_HOST_OLD_SPLIT_vs_Full_n1", &ref_n1, &host_factor2_only);
        stats(
            "3a_FACTOR1_Q8G_LEGACY_exact_combine_n1",
            &ref_n1,
            &host_factor1_only,
        );
        stats(
            "3b_FACTOR1_Q8G_ROUNDED_exact_combine_n1",
            &ref_n1,
            &host_factor1_rounded,
        );
        stats(
            "3c_COMBINED_Q8G_ROUNDED_PLUS_SPLIT_n1",
            &ref_n1,
            &host_rounded_plus_split,
        );
        stats(
            "4_DEFAULT_n1_allow_mailbox_flag_true",
            &ref_n1,
            &cmp_n1_mailbox,
        );

        // io.exact = f32-dequant accuracy reference (no q8_1 step). It forces the GPU
        // f32 path and bypasses the mailbox CPU-cold routing (`!io.exact` gate), so the
        // compacted-exact path is compared against Full-exact; q8-vs-f32 records the
        // quantization error of the route. Characterization only (stats, no hard gate).
        let ref_n1_exact = run_case_io(&store, &mixed_1, false, &io_exact);
        let cmp_n1_mailbox_exact = run_case_io(&store, &mixed_1, true, &io_exact);
        let cmp_n1_staged_exact = run_case_io(&store, &mixed_1, false, &io_exact);
        stats("9a_EXACT_f32_Full_n1_vs_q8_Full", &ref_n1, &ref_n1_exact);
        stats(
            "9b_EXACT_n1_mailbox_vs_Full_exact",
            &ref_n1_exact,
            &cmp_n1_mailbox_exact,
        );
        stats(
            "9c_EXACT_n1_staged_vs_Full_exact",
            &ref_n1_exact,
            &cmp_n1_staged_exact,
        );
        stats(
            "9d_EXACT_n1_mailbox_vs_q8_mailbox",
            &cmp_n1_mailbox,
            &cmp_n1_mailbox_exact,
        );

        // Scenario A: mixed interleaved hot/cold -> 0-ULP bit-exact across n=1, n=4, n=12.
        assert_bit_exact("0_CONTROL host exact combine", &ref_n1, &host_exact_gpu);
        assert_bit_exact("mixed n=1 staged", &ref_n1, &cmp_n1_staged);
        assert_bit_exact(
            "mixed n=1 allow_mailbox_graph=true",
            &ref_n1,
            &cmp_n1_mailbox,
        );
        assert_bit_exact("mixed n=4 staged", &ref_n4, &cmp_n4_staged);
        assert_bit_exact("mixed n=12 grouped", &ref_n12, &cmp_n12_grouped);

        // Scenario B: single cold miss (`c_used == 1` zero-copy direct write into `sc.down`).
        let cmp_single_1 = run_case(&store, &single_miss_1, false);
        let cmp_single_4 = run_case(&store, &single_miss_4, false);
        let cmp_single_12 = run_case(&store, &single_miss_12, false);
        stats("5a_SINGLE_MISS_c_used_1_n1", &ref_single_1, &cmp_single_1);
        stats("5b_SINGLE_MISS_c_used_1_n4", &ref_single_4, &cmp_single_4);
        stats(
            "5c_SINGLE_MISS_c_used_1_n12",
            &ref_single_12,
            &cmp_single_12,
        );
        assert_bit_exact("single_miss c_used=1 n=1", &ref_single_1, &cmp_single_1);
        assert_bit_exact("single_miss c_used=1 n=4", &ref_single_4, &cmp_single_4);
        assert_bit_exact("single_miss c_used=1 n=12", &ref_single_12, &cmp_single_12);

        // Scenario C: all selected experts cold (`has_any_hit == false`, Step 1 skipped).
        let cmp_all_cold_1 = run_case(&store, &all_cold_1, false);
        let cmp_all_cold_4 = run_case(&store, &all_cold_4, false);
        let cmp_all_cold_12 = run_case(&store, &all_cold_12, false);
        stats("6a_ALL_COLD_n1", &ref_all_cold_1, &cmp_all_cold_1);
        stats("6b_ALL_COLD_n4", &ref_all_cold_4, &cmp_all_cold_4);
        stats("6c_ALL_COLD_n12", &ref_all_cold_12, &cmp_all_cold_12);
        assert_bit_exact("all_cold n=1", &ref_all_cold_1, &cmp_all_cold_1);
        assert_bit_exact("all_cold n=4", &ref_all_cold_4, &cmp_all_cold_4);
        assert_bit_exact("all_cold n=12", &ref_all_cold_12, &cmp_all_cold_12);

        // Scenario D: 2-batch dual-bank fast path (`cold_unique.len() == 16 == 2 * stage_cap(8)`).
        let reloads_before = store.report().physical_reloads_total;
        let cmp_multibatch_4 = run_case(&store, &multibatch_4, false);
        let reloads_after_4 = store.report().physical_reloads_total;
        assert_eq!(
            reloads_after_4,
            reloads_before + 2,
            "2-batch n=4 must stage exactly 2 batches"
        );
        let cmp_multibatch_12 = run_case(&store, &multibatch_12, false);
        let reloads_after_12 = store.report().physical_reloads_total;
        assert_eq!(
            reloads_after_12,
            reloads_after_4 + 2,
            "2-batch n=12 dual-bank fast path must stage exactly 2 batches (0 Phase-2 reloads)"
        );
        stats(
            "7a_MULTIBATCH_2x_16_cold_n4",
            &ref_multibatch_4,
            &cmp_multibatch_4,
        );
        stats(
            "7b_MULTIBATCH_2x_16_cold_n12",
            &ref_multibatch_12,
            &cmp_multibatch_12,
        );
        assert_bit_exact(
            "multibatch 2x 16 cold n=4",
            &ref_multibatch_4,
            &cmp_multibatch_4,
        );
        assert_bit_exact(
            "multibatch 2x 16 cold n=12",
            &ref_multibatch_12,
            &cmp_multibatch_12,
        );

        // Scenario D2: 3-batch full ping-pong (`cold_unique.len() == 24 > 2 * stage_cap(8)`).
        let cmp_multibatch3_4 = run_case(&store, &multibatch3_4, false);
        let reloads_after_3x_4 = store.report().physical_reloads_total;
        assert_eq!(
            reloads_after_3x_4,
            reloads_after_12 + 3,
            "3-batch n=4 must stage exactly 3 batches"
        );
        let cmp_multibatch3_12 = run_case(&store, &multibatch3_12, false);
        let reloads_after_3x_12 = store.report().physical_reloads_total;
        assert_eq!(
            reloads_after_3x_12,
            reloads_after_3x_4 + 6,
            "3-batch n=12 ping-pong must stage 3 Phase-1 + 3 Phase-2 batches"
        );
        stats(
            "7c_MULTIBATCH_3x_24_cold_n4",
            &ref_multibatch3_4,
            &cmp_multibatch3_4,
        );
        stats(
            "7d_MULTIBATCH_3x_24_cold_n12",
            &ref_multibatch3_12,
            &cmp_multibatch3_12,
        );
        assert_bit_exact(
            "multibatch 3x 24 cold n=4",
            &ref_multibatch3_4,
            &cmp_multibatch3_4,
        );
        assert_bit_exact(
            "multibatch 3x 24 cold n=12",
            &ref_multibatch3_12,
            &cmp_multibatch3_12,
        );

        // Scenario D3: Back-to-back unsynchronized async forward calls transitioning
        // 1-batch -> 2-batch -> 3-batch with zero intervening `stream.synchronize()` to lock down
        // cross-layer `bank_live` WAR fencing on `copy_stream`.
        let enqueue_nosync = |row_cols: &[usize]| -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
            let n = row_cols.len();
            let x_host = make_x_host(row_cols);
            let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                &io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize x");
            let out_buf = alloc.floats(n * hidden).expect("out");
            let shared_sc = ffn::Scratch {
                gate: Out {
                    dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                    ld: 2 * inter,
                    col_off: 0,
                },
                up: Out {
                    dst: shared_gu.range(0, n * 2 * inter * 4).unwrap(),
                    ld: 2 * inter,
                    col_off: inter,
                },
                act: Rows::both(&shared_act_q8, &shared_act),
            };
            store
                .forward_routed(
                    &io,
                    0,
                    &moe_names,
                    (dims, ffn::Join::Swiglu),
                    &sc,
                    Some(shared_sc),
                    Rows::both(&x_q8, &x_f32),
                    n,
                    &out_buf,
                    false,
                )
                .expect("forward_routed nosync");
            (x_f32, x_q8, out_buf)
        };
        let (_x1_f, _x1_q, out_1b) = enqueue_nosync(&mixed_12);
        let (_x2_f, _x2_q, out_2b) = enqueue_nosync(&multibatch_12);
        let (_x3_f, _x3_q, out_3b) = enqueue_nosync(&multibatch3_12);
        stream.synchronize().expect("sync back-to-back");
        assert_bit_exact(
            "nosync back-to-back 1-batch n=12",
            &ref_n12,
            &read_f32s(&out_1b, 12 * hidden),
        );
        assert_bit_exact(
            "nosync back-to-back 2-batch n=12",
            &ref_multibatch_12,
            &read_f32s(&out_2b, 12 * hidden),
        );
        assert_bit_exact(
            "nosync back-to-back 3-batch n=12",
            &ref_multibatch3_12,
            &read_f32s(&out_3b, 12 * hidden),
        );

        // Verify deferred async TimingEvent calibration harvested positive H2D time.
        store
            .finish_decode_after_sync(&ctx, &stream)
            .expect("harvest async stage timings");
        assert!(
            store.report().physical_reload_us_total > 0,
            "async CalibTiming must harvest positive PCIe reload microseconds"
        );

        // Scenario E: compaction -> full restoration -> 0-ULP exact continuation + graph re-enabled.
        let restore_plan = store.plan(
            &heat,
            MemoryPressureDemand {
                force_restore_all: true,
                ..Default::default()
            },
        );
        let (r_mig, r_err) = store
            .apply_plan(&ctx, &stream, &heat, &restore_plan)
            .expect("restore");
        assert!(r_err.is_none() && r_mig.layers_changed > 0);
        assert!(
            !store.any_compacted(),
            "store must be uncompacted after restore"
        );
        assert_eq!(
            store.staging_vram_bytes(),
            0,
            "staging VRAM must be 0 after full restore"
        );
        assert!(
            !store.disables_graph(),
            "CUDA Graph must re-enable after full restoration"
        );
        let post_n1 = run_case(&store, &mixed_1, true);
        let post_n4 = run_case(&store, &mixed_4, false);
        let post_n12 = run_case(&store, &mixed_12, false);
        stats("8a_POST_RESTORE_n1", &ref_n1, &post_n1);
        stats("8b_POST_RESTORE_n4", &ref_n4, &post_n4);
        stats("8c_POST_RESTORE_n12", &ref_n12, &post_n12);
        assert_bit_exact("post_restore n=1", &ref_n1, &post_n1);
        assert_bit_exact("post_restore n=4", &ref_n4, &post_n4);
        assert_bit_exact("post_restore n=12", &ref_n12, &post_n12);
        // Device pass receipt: the cuda-device qualification surface reads it as GPU evidence.
        crate::kernels::cuda::record_device_test_passed("isolate_compacted_expert_parity_factors");

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn in_place_rebalance_swaps_experts_with_zero_vram_alloc_and_zero_ulp_parity() {
        rebalance_witness(
            "in_place_rebalance_swaps_experts_with_zero_vram_alloc_and_zero_ulp_parity",
            None,
        );
    }

    #[test]
    #[ignore = "injects failures after real H2D copies on an admitted CUDA device"]
    fn packed_swap_partial_copy_recovers_victim_and_retries() {
        let name = "packed_swap_partial_copy_recovers_victim_and_retries";
        rebalance_witness(name, Some((1, 1)));
    }

    #[test]
    #[ignore = "injects cancellation with a committed prefix on an admitted CUDA device"]
    fn packed_swap_cancellation_preserves_completed_prefix() {
        let name = "packed_swap_cancellation_preserves_completed_prefix";
        rebalance_witness(name, Some((1, 0)));
    }

    #[test]
    #[ignore = "injects publication fence failure after real H2D on an admitted CUDA device"]
    fn packed_swap_failed_publication_rebuilds_the_device_row() {
        let name = "packed_swap_failed_publication_rebuilds_the_device_row";
        rebalance_witness(name, Some((3, 3)));
    }

    #[test]
    #[ignore = "injects backing reconstruction failure on an admitted CUDA device"]
    fn packed_swap_poisoned_store_blocks_reuse_and_reopens() {
        FAIL_SWAP_VICTIM_READ.set(true);
        rebalance_witness(
            "packed_swap_poisoned_store_blocks_reuse_and_reopens",
            Some((0, 1)),
        );
        FAIL_SWAP_VICTIM_READ.set(false);
    }

    #[test]
    #[ignore = "injects partial expert migration on an admitted VMM CUDA device"]
    fn packed_swap_vmm_restores_backing_after_partial_copy() {
        rebalance_witness(
            "packed_swap_vmm_restores_backing_after_partial_copy",
            Some((1, 1)),
        );
    }

    fn verify_rebalance_failure(
        store: &CompactedExpertStore,
        ctx: &CudaContext,
        stream: &DeviceStream,
        heat: &mut MoeHeatEpochTracker,
        shifted: &[u32],
        fault: (usize, usize),
        check_forward: impl FnOnce(),
    ) {
        use crate::expert_tier::{BlockReaderKind, BlockSlotState};
        use crate::kernels::cuda::live_device_bytes;

        let unrecoverable = FAIL_SWAP_VICTIM_READ.get();
        store.drain_cold_stages();
        let samples_before = store.report().bandwidth_samples;
        let layer = &store.layers[0];
        let LayerResidency::Compacted {
            bank,
            slot_row_dev,
            block_table,
            ..
        } = &layer.residency
        else {
            panic!("expected compacted bank");
        };
        let kind = |slot| {
            if slot % 2 == 0 {
                BlockReaderKind::Compute
            } else {
                BlockReaderKind::CopySource
            }
        };
        let occupied = bank.slots_of();
        let baseline = (live_device_bytes(), ctx.live_owners().pinned);
        let vmm_backing = || {
            [bank.gate(), bank.up(), bank.down()].map(|w| {
                w.buffer().vmm().map(|b| {
                    (
                        b.va_base(),
                        b.backing_generation(),
                        b.accounting().committed_physical_bytes,
                    )
                })
            })
        };
        let initial_backing = vmm_backing();
        for slot in 0..occupied {
            block_table
                .borrow_mut()
                .acquire_slot_reader(slot, kind(slot), 0)
                .unwrap();
        }
        let before = block_table.borrow().clone();
        let zeros = vec![0; shifted.len()];
        let plan = (0..12)
            .find_map(|_| {
                heat.ingest_epoch_deltas(&zeros, shifted);
                let mut ctrl = store.controller.borrow_mut();
                let context = store.rebalance_context(true, &ctrl);
                if !ctrl.is_rebalance_epoch_due(heat) {
                    return None;
                }
                let plan = ctrl.plan_rebalance_for_context(heat, context);
                (!plan.swaps.is_empty()).then_some(plan)
            })
            .expect("a due hot/cold plan with victims");
        assert!(plan.swaps.len() > 1, "the witness needs a multi-swap batch");
        assert_eq!(
            store
                .maybe_rebalance_in_place(ctx, stream, heat, true, 512)
                .unwrap(),
            0
        );
        assert_eq!(
            *block_table.borrow(),
            before,
            "active readers cannot be overwritten"
        );
        for slot in 0..occupied {
            block_table
                .borrow_mut()
                .release_slot_reader(slot, kind(slot))
                .unwrap();
        }

        // The reader-conflict attempt consumed its epoch but committed nothing.
        heat.ingest_epoch_deltas(&zeros, shifted);
        let fault = if fault.1 == 3 {
            (plan.swaps.len() - 1, 3)
        } else {
            fault
        };
        let before = block_table.borrow().clone();
        let reclaimable_before = store.potential_reclaimable();
        if unrecoverable {
            assert!(reclaimable_before.0 > 0 && reclaimable_before.1 > 0);
        }
        PACKED_SWAP_FAULT.with(|v| v.set(Some(fault)));
        let err = store
            .maybe_rebalance_in_place(ctx, stream, heat, true, 512)
            .unwrap_err();
        assert!(
            err.describe().contains("injected packed swap"),
            "{}",
            err.describe()
        );
        PACKED_SWAP_FAULT.with(|v| assert_eq!(v.get(), None));
        assert_eq!(
            store.report().bandwidth_samples,
            samples_before,
            "discard failed swap timing"
        );
        assert_eq!(vmm_backing(), initial_backing);
        if unrecoverable {
            assert!(
                !FAIL_SWAP_VICTIM_READ.get(),
                "failed the checkpoint read after real enqueue"
            );
            assert!(store.swap_backing_unusable.get());
            assert_eq!(
                store.potential_reclaimable(),
                (0, 0),
                "quarantine must suppress reclaimable capacity {reclaimable_before:?}",
            );
            assert!(store.disables_graph());
            store.prepare_decode_step();
            assert!(!store.is_mailbox_armed());
            let (plan, disposition) = store.plan_and_assess_demand(
                Some(ctx),
                heat,
                MemoryPressureDemand::default(),
                0,
                true,
            );
            assert!(plan.is_none());
            assert!(matches!(
                disposition,
                ReclaimDisposition::ResourceConstrained {
                    reason: "expert_backing_quarantined"
                }
            ));
            assert_eq!((live_device_bytes(), ctx.live_owners().pinned), baseline);
            let after = block_table.borrow();
            let slot = (0..occupied)
                .find(|&slot| {
                    after.slot_descriptor(slot).unwrap().state == BlockSlotState::Poisoned
                })
                .expect("poison a single victim");
            let victim = before.slot_descriptor(slot).unwrap();
            assert_eq!(after.slot_of(victim.id.block), None);
            assert_eq!(after.slot_descriptor(slot).unwrap().backing, victim.backing);
            let mut raw = vec![0; layer.n_experts * 4];
            slot_row_dev.read_at(stream, 0, &mut raw).unwrap();
            assert_eq!(raw, encode_i32s(after.block_to_slot().unwrap()));
            assert_eq!(store.report().swaps_committed_total, 0);
            check_forward();
            eprintln!(
                "quarantine receipt: slot={slot} state=Poisoned retained_device_bytes={} retained_pinned_bytes={} reclaimable_before={reclaimable_before:?} reclaimable_after=(0, 0)",
                baseline.0, baseline.1
            );
            return;
        }
        assert!(!store.swap_backing_unusable.get());
        assert!(!store.slot_row_sync_failed.get());
        assert_eq!(store.report().swaps_committed_total, fault.0 as u64);
        assert_eq!((live_device_bytes(), ctx.live_owners().pinned), baseline);
        {
            let after = block_table.borrow();
            after.check_invariants().unwrap();
            let row = encode_i32s(after.block_to_slot().unwrap());
            let mut device_row = vec![0; row.len()];
            slot_row_dev.read_at(stream, 0, &mut device_row).unwrap();
            assert_eq!(device_row, row);
            let mut replaced = 0;
            for slot in 0..occupied {
                let old = before.slot_descriptor(slot).unwrap();
                let new = after.slot_descriptor(slot).unwrap();
                if old.id == new.id {
                    assert_eq!(new.backing, old.backing);
                } else {
                    replaced += 1;
                    assert_ne!(new.backing, old.backing);
                }
                assert!(
                    !store
                        .controller
                        .borrow()
                        .is_evicted(0, new.id.block as usize)
                );
                for (which, weight) in [bank.gate(), bank.up(), bank.down()]
                    .into_iter()
                    .enumerate()
                {
                    let n = layer.slice_bytes[which];
                    let mut want = vec![0; n];
                    let mut got = vec![0; n];
                    store
                        .read_expert_slice(layer, which, new.id.block as usize, &mut want)
                        .unwrap();
                    weight.buffer().read_at(stream, slot * n, &mut got).unwrap();
                    assert_eq!(got, want, "slot {slot}, projection {which}");
                }
            }
            assert_eq!(replaced, fault.0);
        }
        check_forward();
        for _ in 0..12 {
            heat.ingest_epoch_deltas(&zeros, shifted);
            store
                .maybe_rebalance_in_place(ctx, stream, heat, true, 512)
                .unwrap();
        }
        assert!(store.report().swaps_committed_total > fault.0 as u64);
        assert_eq!((live_device_bytes(), ctx.live_owners().pinned), baseline);
        eprintln!(
            "packed swap receipt: fault={fault:?} committed_prefix={} retry_swaps={} live_device_bytes={} live_pinned_bytes={}",
            fault.0,
            store.report().swaps_committed_total,
            baseline.0,
            baseline.1
        );
    }

    fn rebalance_witness(name: &str, fault: Option<(usize, usize)>) {
        use std::rc::Rc;

        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};

        if !crate::kernels::cuda::device_present(name) {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_e1_rebalance_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let (layers, n_experts, hidden, inter, top_k) =
            (1usize, 32usize, 512usize, 256usize, 4usize);
        let mut seed = 0xE1A0_7711u64;
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        // Router col 0 picks [24, 25, 26, 27] (initially evicted cold, then promoted hot!).
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        for (e, bias) in [(24usize, 4.0f32), (25, 3.8), (26, 3.6), (27, 3.4)] {
            router_f32[e * hidden] = bias;
        }
        let entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "blk.0.ffn_gate_exps.weight".into(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                g,
            ),
            (
                "blk.0.ffn_up_exps.weight".into(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                u,
            ),
            (
                "blk.0.ffn_down_exps.weight".into(),
                vec![inter as u64, hidden as u64, n_experts as u64],
                12,
                d,
            ),
            (
                "blk.0.ffn_gate_inp.weight".into(),
                vec![hidden as u64, n_experts as u64],
                0,
                encode_f32s(&router_f32),
            ),
        ];
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims, ty, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, out).expect("write rebalance gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let non_routed_names = vec!["blk.0.ffn_gate_inp.weight".to_string()];
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &non_routed_names, &[], &[])
            .expect("load router");
        let make_moe_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".into(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let moe_names = make_moe_names();
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(make_moe_names()),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 16usize;
        let unrecoverable = FAIL_SWAP_VICTIM_READ.get();
        let kv_bytes_per_cell = if unrecoverable { 512 } else { 10_880 };
        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::CostAware,
            decode_reload_budget_us_per_token: 2000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            // Leave headroom after the first eight evictions in the quarantine arm.
            max_evict_pct: if unrecoverable { 50 } else { 25 },
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            min_swap_dwell_epochs: 2,
            swap_hysteresis_ratio: 1.5,
            swap_payback_epochs: 4.0,
            max_swaps_per_layer_per_epoch: 4,
            staging_reserve_bytes: 512 << 10,
            use_mailbox: unrecoverable,
            ..MoeEvictConfig::default()
        };
        let open_store = || {
            CompactedExpertStore::from_gguf(
                &ctx,
                Arc::clone(&gguf),
                Some(&tmp),
                &model_layers,
                dims,
                max_rows,
                kv_bytes_per_cell,
                cfg,
            )
            .expect("store")
        };
        let mut store = open_store();
        if name == "packed_swap_vmm_restores_backing_after_partial_copy" {
            assert!(store.is_vmm_backed(), "VMM witness must not fall back");
        }

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let io = StepIo {
            family: "e1_rebalance",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        let try_run_n = |store: &CompactedExpertStore, n: usize| -> Result<Vec<f32>, EngError> {
            let mut x_host = vec![0.0f32; n * hidden];
            for r in 0..n {
                x_host[r * hidden] = 1.0;
                for j in 1..hidden {
                    let v = ((r * 31 + j * 97) % 200) as f32 / 100.0 - 0.75;
                    x_host[r * hidden + j] = v * 0.4;
                }
            }
            let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                &io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize");
            let out_buf = alloc.floats(n * hidden).expect("out");
            store.forward_routed(
                &io,
                0,
                &moe_names,
                (dims, ffn::Join::Swiglu),
                &sc,
                None,
                Rows::both(&x_q8, &x_f32),
                n,
                &out_buf,
                false,
            )?;
            stream.synchronize().expect("sync");
            let mut raw = vec![0u8; n * hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read");
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };
        let run_n = |store: &CompactedExpertStore, n| try_run_n(store, n).expect("forward_routed");

        // 1. Capture exact Full-resident references.
        let ref_1 = run_n(&store, 1);
        let ref_4 = run_n(&store, 4);
        let ref_12 = run_n(&store, 12);
        crate::test_parity::assert_non_trivial_finite("in_place_rebalance ref_1", &ref_1, 1e-3);
        crate::test_parity::assert_non_trivial_finite("in_place_rebalance ref_4", &ref_4, 1e-3);
        crate::test_parity::assert_non_trivial_finite("in_place_rebalance ref_12", &ref_12, 1e-3);

        // 2. Evict [24..32) initially (so router picks [24, 25, 26, 27] are ALL cold misses!).
        let expert_bytes = store.layers[0].expert_bytes();
        let geom = MoeHeatGeometry::with_default_granule(
            layers,
            n_experts,
            top_k,
            expert_bytes,
            kv_bytes_per_cell,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut init_pre = vec![0u32; n_experts];
        init_pre[..24].fill(64);
        heat.ingest_epoch_deltas(&vec![0u32; n_experts], &init_pre);
        let plan = store.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: if unrecoverable {
                    8 * expert_bytes - cfg.staging_reserve_bytes
                } else {
                    32 << 20
                },
                prefill_active: true,
                prefill_chunk_tokens: 512,
                ..Default::default()
            },
        );
        let (mig, err) = store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("evict");
        assert!(err.is_none() && mig.evicted_delta == 8);
        let vram_before_swap = store.layers[0].current_vram_bytes();
        let slots_before_swap = store.layers[0].resident_slots();
        let reloads_before_cold = store.report().physical_reloads_total;
        let cold_1 = run_n(&store, 1);
        assert!(
            store.report().physical_reloads_total > reloads_before_cold,
            "before rebalance, [24..28) must be cold misses"
        );
        crate::test_parity::assert_bits_eq_finite(
            "pre-swap cold path must be 0-ULP bit-exact",
            &cold_1,
            &ref_1,
        );

        // 3. Shift heat: [24..28) become hot across 6 prefill chunks while [16..24) go cold!
        //    Enqueue an unsynchronized `forward_routed(n=12)` right before the async E1.2 swap so
        //    GPU-only WAR (`swap_readers_done`) and RAW (`swap_ready`) fences are directly stressed.
        let graph_inv_before = store.report().graph_invalidations_total;
        let (bank_gate_ptr_before, slot_row_ptr_before) = match &store.layers[0].residency {
            LayerResidency::Compacted {
                bank, slot_row_dev, ..
            } => (
                bank.gate().buffer() as *const DeviceBuffer as usize,
                slot_row_dev as *const DeviceBuffer as usize,
            ),
            _ => panic!("expected compacted layer 0"),
        };
        let mut shifted_pre = vec![0u32; n_experts];
        shifted_pre[..16].fill(64);
        shifted_pre[24..28].fill(64);
        let zeros = vec![0u32; n_experts];
        if let Some(fault) = fault {
            if unrecoverable {
                assert!(
                    store.mailbox.is_some() && !store.disables_graph(),
                    "real mailbox eligible before quarantine"
                );
            }
            verify_rebalance_failure(
                &store,
                &ctx,
                &stream,
                &mut heat,
                &shifted_pre,
                fault,
                || {
                    if unrecoverable {
                        assert!(
                            try_run_n(&store, 1)
                                .unwrap_err()
                                .describe()
                                .contains("rebuild the store")
                        );
                    } else {
                        let got = run_n(&store, 1);
                        crate::test_parity::assert_bits_eq_finite("before retry", &got, &ref_1);
                    }
                },
            );
            if unrecoverable {
                use crate::kernels::cuda::live_device_bytes;
                let before = (live_device_bytes(), ctx.live_owners().pinned);
                drop(store);
                let after = (live_device_bytes(), ctx.live_owners().pinned);
                assert!(
                    after.0 < before.0 && after.1 < before.1,
                    "old owner releases after teardown"
                );
                store = open_store();
                eprintln!("quarantine teardown: before={before:?} after={after:?}");
            }
            let got = run_n(&store, 1);
            crate::test_parity::assert_bits_eq_finite(
                "continued from recovered bank",
                &got,
                &ref_1,
            );
            std::fs::remove_file(&tmp).expect("remove witness GGUF");
            return;
        }
        let mut total_swaps = 0usize;
        let out_pre_swap = alloc.floats(12 * hidden).expect("out_pre_swap");
        let out_post_swap = alloc.floats(12 * hidden).expect("out_post_swap");
        let mut x12_host = vec![0.0f32; 12 * hidden];
        for r in 0..12 {
            x12_host[r * hidden] = 1.0;
            for j in 1..hidden {
                let v = ((r * 31 + j * 97) % 200) as f32 / 100.0 - 0.75;
                x12_host[r * hidden + j] = v * 0.4;
            }
        }
        let x12_f32 = ctx.upload(&encode_f32s(&x12_host)).expect("x12_f32");
        let x12_q8 = alloc.zeroed(q8(hidden, 12)).expect("x12_q8");
        CudaDev::quantize_q8_1_rows(
            &io,
            x12_f32.range(0, 12 * hidden * 4).unwrap(),
            &x12_q8,
            hidden,
            12,
        )
        .expect("q x12");
        let mut swap_epoch_seen = None;
        for iter in 0..6 {
            heat.ingest_epoch_deltas(&zeros, &shifted_pre);
            if iter == 1 {
                // Unsynchronized compute directly preceding the async swap (stresses WAR fence!).
                store
                    .forward_routed(
                        &io,
                        0,
                        &moe_names,
                        (dims, ffn::Join::Swiglu),
                        &sc,
                        None,
                        Rows::both(&x12_q8, &x12_f32),
                        12,
                        &out_pre_swap,
                        false,
                    )
                    .expect("pre-swap unsync forward");
            }
            let reloads_pre_call = store.report().physical_reloads_total;
            let reload_bytes_pre_call = store.report().physical_reload_bytes_total;
            let swapped_now = store
                .maybe_rebalance_in_place(&ctx, &stream, &heat, true, 512)
                .expect("rebalance");
            assert_eq!(
                store.report().physical_reloads_total,
                reloads_pre_call,
                "async in-place swap must not increment physical_reloads_total"
            );
            assert_eq!(
                store.report().physical_reload_bytes_total,
                reload_bytes_pre_call,
                "async in-place swap must not increment physical_reload_bytes_total"
            );
            if let Some(prev_ep) = swap_epoch_seen {
                // Within `DEFAULT_SWAP_MIN_EPOCH_INTERVAL` (4 epochs), cadence cooldown must hold.
                if heat.epochs_ingested().saturating_sub(prev_ep) < 4 {
                    assert_eq!(
                        swapped_now, 0,
                        "swap cadence cooldown must hold before interval"
                    );
                }
            }
            if swapped_now > 0 {
                swap_epoch_seen = Some(heat.epochs_ingested());
                // Unsynchronized compute immediately following async swap (stresses RAW fence!).
                store
                    .forward_routed(
                        &io,
                        0,
                        &moe_names,
                        (dims, ffn::Join::Swiglu),
                        &sc,
                        None,
                        Rows::both(&x12_q8, &x12_f32),
                        12,
                        &out_post_swap,
                        false,
                    )
                    .expect("post-swap unsync forward");
            }
            total_swaps += swapped_now;
        }
        stream.synchronize().expect("sync unsync swap sequence");
        let mut raw_pre = vec![0u8; 12 * hidden * 4];
        let mut raw_post = vec![0u8; 12 * hidden * 4];
        out_pre_swap
            .read_at(&stream, 0, &mut raw_pre)
            .expect("read pre");
        out_post_swap
            .read_at(&stream, 0, &mut raw_post)
            .expect("read post");
        let pre_f32: Vec<f32> = raw_pre
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let post_f32: Vec<f32> = raw_post
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        crate::test_parity::assert_bits_eq_finite(
            "unsync pre-swap output must be 0-ULP bit-exact (WAR fence)",
            &pre_f32,
            &ref_12,
        );
        crate::test_parity::assert_bits_eq_finite(
            "unsync post-swap output must be 0-ULP bit-exact (RAW fence)",
            &post_f32,
            &ref_12,
        );
        assert!(
            total_swaps >= 4,
            "expected [24..28) promoted in-place, got {total_swaps} swaps"
        );
        assert_eq!(
            store.layers[0].current_vram_bytes(),
            vram_before_swap,
            "in-place rebalance must preserve exact VRAM footprint"
        );
        assert_eq!(
            store.layers[0].resident_slots(),
            slots_before_swap,
            "in-place rebalance must preserve exact resident slot count"
        );
        assert_eq!(
            store.report().graph_invalidations_total,
            graph_inv_before,
            "in-place rebalance must not invalidate CUDA Graphs"
        );
        assert_eq!(store.report().swaps_committed_total, total_swaps as u64);
        assert_eq!(
            store.report().swap_bytes_total,
            (total_swaps as u64) * store.layers[0].expert_bytes()
        );
        // Verify device `slot_row_dev` matches host `expert_to_slot` bit-for-bit and neither
        // `ExpertBank` nor `slot_row_dev` was reallocated.
        match &store.layers[0].residency {
            LayerResidency::Compacted {
                bank,
                slot_row_dev,
                block_table,
                ..
            } => {
                assert_eq!(
                    bank.gate().buffer() as *const DeviceBuffer as usize,
                    bank_gate_ptr_before
                );
                assert_eq!(
                    slot_row_dev as *const DeviceBuffer as usize,
                    slot_row_ptr_before
                );
                let mut raw = vec![0u8; n_experts * 4];
                slot_row_dev
                    .read_at(&stream, 0, &mut raw)
                    .expect("read slot_row_dev");
                let dev_slots: Vec<i32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                let table = block_table.borrow();
                assert!(table.check_invariants().is_ok());
                assert_eq!(
                    dev_slots,
                    table.block_to_slot().unwrap(),
                    "device slot_row_dev must match shared LayerBlockTable after in-place swap"
                );
            }
            _ => panic!("expected compacted layer 0"),
        }

        // 4. After rebalance, [24..28) are ALL resident bank hits (0 physical reloads!) and
        //    match Full-resident to 0 ULP across n=1, n=4, n=12!
        let reloads_after_swap = store.report().physical_reloads_total;
        let hot_1 = run_n(&store, 1);
        let hot_4 = run_n(&store, 4);
        let hot_12 = run_n(&store, 12);
        assert_eq!(
            store.report().physical_reloads_total,
            reloads_after_swap,
            "promoted [24..28) must execute as 0-reload resident bank hits"
        );
        crate::test_parity::assert_bits_eq_finite(
            "post-swap n=1 must be 0-ULP bit-exact",
            &hot_1,
            &ref_1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "post-swap n=4 must be 0-ULP bit-exact",
            &hot_4,
            &ref_4,
        );
        crate::test_parity::assert_bits_eq_finite(
            "post-swap n=12 must be 0-ULP bit-exact",
            &hot_12,
            &ref_12,
        );

        // 5. Verify same-binary E2-disabled synchronous control (`async_cold_staging = false`)
        //    also preserves 0-ULP bit-exact parity across n=1, n=4, n=12 and sync swap fallback.
        let sync_cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::PhaseAware,
            async_cold_staging: false,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 1,
            min_resident_dwell_epochs: 1,
            min_swap_dwell_epochs: 2,
            max_evict_pct: 25,
            max_evicted_layers_pct: 100,
            staging_reserve_bytes: 512 << 10,
            decode_reload_budget_us_per_token: 10_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
            ..MoeEvictConfig::default()
        };
        let mut sync_store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            max_rows,
            10_880,
            sync_cfg,
        )
        .expect("sync store");
        let (smig, serr) = sync_store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("sync evict");
        assert!(serr.is_none() && smig.evicted_delta == 8);
        crate::test_parity::assert_bits_eq_finite(
            "E2=0 sync control n=1 must be 0-ULP bit-exact",
            &run_n(&sync_store, 1),
            &ref_1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "E2=0 sync control n=4 must be 0-ULP bit-exact",
            &run_n(&sync_store, 4),
            &ref_4,
        );
        crate::test_parity::assert_bits_eq_finite(
            "E2=0 sync control n=12 must be 0-ULP bit-exact",
            &run_n(&sync_store, 12),
            &ref_12,
        );
        // Exercise synchronous in-place rebalance fallback on `sync_store` too.
        for _ in 0..3 {
            heat.ingest_epoch_deltas(&zeros, &shifted_pre);
        }
        let sync_swaps = sync_store
            .maybe_rebalance_in_place(&ctx, &stream, &heat, true, 512)
            .expect("sync rebalance");
        assert!(
            sync_swaps >= 4,
            "sync fallback must promote [24..28), got {sync_swaps}"
        );
        crate::test_parity::assert_bits_eq_finite(
            "E2=0 post-sync-swap n=12 must be 0-ULP bit-exact",
            &run_n(&sync_store, 12),
            &ref_12,
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn summarize_and_load_planned_routed_gguf_exercises_host_spill_on_cuda() {
        if !device_present("summarize_and_load_planned_routed_gguf_exercises_host_spill_on_cuda") {
            return;
        }
        let ctx = std::rc::Rc::new(CudaContext::new().expect("cuda ctx"));
        let tmp = std::env::temp_dir().join(format!(
            "fifi_expert_spill_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        // 2 layers, 4 experts, hidden=256, inter=256 Q4_K (all 6 routed stacks spillable).
        write_synthetic_moe_gguf(&tmp, 2, 4, 256, 256);
        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = GgufWeights::open_any_type(&tmp, limits, None).expect("open");
        let name_strs: Vec<String> = (0..2)
            .flat_map(|l| {
                [
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    format!("blk.{l}.ffn_up_exps.weight"),
                    format!("blk.{l}.ffn_down_exps.weight"),
                ]
            })
            .collect();
        let name_refs: Vec<&str> = name_strs.iter().map(String::as_str).collect();
        let mut fake_layers = Vec::new();
        for l in 0..2 {
            fake_layers.push(Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: format!("blk.{l}."),
                        gate: None,
                        sinks: None,
                    },
                    slot: 0,
                },
                forward: Forward::Routed(Names {
                    router: format!("blk.{l}.ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: [
                        format!("blk.{l}.ffn_gate_exps.weight"),
                        format!("blk.{l}.ffn_up_exps.weight"),
                        format!("blk.{l}.ffn_down_exps.weight"),
                    ],
                    shared: [
                        format!("blk.{l}.ffn_gate_shexp.weight"),
                        format!("blk.{l}.ffn_up_shexp.weight"),
                        format!("blk.{l}.ffn_down_shexp.weight"),
                    ],
                }),
            });
        }
        let summary =
            summarize_routed_weights(&gguf, Some(&fake_layers), &name_refs, &[], &[]).unwrap();
        let stack_bytes = summary.candidates[0].1;
        assert_eq!(summary.spillable_routed_bytes, stack_bytes * 6);

        // Constrained synthetic budget forces 2 whole stacks (~2 * stack_bytes) onto host.
        let spill_plan = plan_routed_host_spill(
            "test-spill",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: stack_bytes * 4 + 1024,
                device_reserve_bytes: 1024,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Discrete,
            },
            HostPlacementBudget::from_host_facts("test-spill", 0, 2 * stack_bytes).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(spill_plan.planned_host_bytes, stack_bytes * 2);

        // Execute real upload via BorrowedLoader with the planned host spill and verify discrete vs UMA behavior.
        if crate::kernels::cuda::device_is_integrated_on(ctx.device()).unwrap_or(false) {
            let uma_refusal =
                crate::family::project::cuda::BorrowedLoader::load_native_dense_with_host_experts(
                    &ctx,
                    &gguf,
                    &name_strs,
                    &[],
                    &[],
                    spill_plan.planned_host_bytes,
                );
            assert!(
                matches!(uma_refusal, Err(EngError::MemoryPlan(_))),
                "integrated GPU must refuse host spillover"
            );
        } else {
            let loaded =
                crate::family::project::cuda::BorrowedLoader::load_native_dense_with_host_experts(
                    &ctx,
                    &gguf,
                    &name_strs,
                    &[],
                    &[],
                    spill_plan.planned_host_bytes,
                )
                .expect("load with host expert spill");
            assert_eq!(loaded.len(), 6);
            assert_eq!(loaded.device_bytes(), (stack_bytes * 6) as usize);
            assert_eq!(loaded.physical_device_bytes(), (stack_bytes * 4) as usize);
            assert_eq!(loaded.host_mapped_bytes(), (stack_bytes * 2) as usize);
            let metrics = loaded
                .physical_metrics("test-spill", false)
                .expect("discrete physical metrics");
            assert_eq!(metrics.logical_bytes(), stack_bytes * 6);
            assert_eq!(metrics.device_backed_bytes, stack_bytes * 4);
            assert_eq!(metrics.host_mapped_bytes, stack_bytes * 2);
            assert_eq!(metrics.peak_unified_physical_bytes, None);
            let device_vram_bytes: usize = loaded
                .device_buffers()
                .filter(|b| b.backing_label() == "device")
                .map(|b| b.bytes())
                .sum();
            let host_mapped_bytes: usize = loaded
                .device_buffers()
                .filter(|b| b.backing_label() == "host-mapped")
                .map(|b| b.bytes())
                .sum();
            assert_eq!(device_vram_bytes, (stack_bytes * 4) as usize);
            assert_eq!(host_mapped_bytes, (stack_bytes * 2) as usize);
        }

        // Heterogeneous sliced plan across two unequal cards sharing one host budget.
        let half_slice = (
            "blk.0.ffn_gate_exps.weight",
            crate::family::project::cuda::SliceSpec {
                cols: 0..256,
                rows: std::iter::once(0..128).collect(), // half of 256 per-expert rows across all 4 experts
            },
        );
        let sliced_summary = summarize_routed_weights(
            &gguf,
            Some(&fake_layers),
            &name_refs,
            &[],
            std::slice::from_ref(&half_slice),
        )
        .unwrap();
        assert_eq!(sliced_summary.candidates[0].1, stack_bytes / 2);
        let hetero = plan_heterogeneous_routed_host_spill(
            &[
                CardSpillRequest {
                    label: "card0".into(),
                    summary: &summary,
                    device: DevicePlacementBudget {
                        free_device_bytes: stack_bytes * 6 + 1024,
                        device_reserve_bytes: 1024,
                        outstanding_reservations_bytes: 0,
                        temporary_staging_bytes: 0,
                        topology: PlacementTopology::Discrete,
                    },
                    explicit_override: None,
                },
                CardSpillRequest {
                    label: "card1".into(),
                    summary: &sliced_summary,
                    device: DevicePlacementBudget {
                        free_device_bytes: stack_bytes * 4,
                        device_reserve_bytes: 1024,
                        outstanding_reservations_bytes: 0,
                        temporary_staging_bytes: 0,
                        topology: PlacementTopology::Discrete,
                    },
                    explicit_override: None,
                },
            ],
            HostPlacementBudget::from_host_facts("test-hetero", 0, 2 * stack_bytes).unwrap(),
        )
        .unwrap();
        assert_eq!(hetero.cards[0].planned_host_bytes, 0);
        assert!(hetero.cards[1].planned_host_bytes >= stack_bytes * 3 / 2);

        // Normal full-VRAM caller path (`load_planned_native_dense`) plans 0 spill on RTX GPUs.
        let (normal_loaded, normal_plan) = load_planned_native_dense(
            "test-normal",
            &ctx,
            &gguf,
            &fake_layers,
            &name_strs,
            &[],
            &[],
            1024,
            &[],
        )
        .expect("normal planned load");
        assert_eq!(normal_plan.planned_host_bytes, 0);
        assert_eq!(normal_loaded.device_bytes(), (stack_bytes * 6) as usize);
        assert_eq!(
            normal_loaded.physical_device_bytes(),
            (stack_bytes * 6) as usize
        );
        assert_eq!(normal_loaded.host_mapped_bytes(), 0);
        let integrated = crate::kernels::cuda::device_is_integrated_on(ctx.device()).unwrap();
        let normal_metrics = normal_loaded
            .physical_metrics("test-normal", integrated)
            .expect("normal physical metrics");
        assert_eq!(normal_metrics.device_backed_bytes, stack_bytes * 6);
        assert_eq!(normal_metrics.host_mapped_bytes, 0);
        assert_eq!(
            normal_metrics.peak_unified_physical_bytes,
            integrated.then_some(stack_bytes * 6)
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn migrate_layer_uses_pinned_uploader_and_enforces_low_vram_gate_on_cuda() {
        if !device_present("migrate_layer_uses_pinned_uploader_and_enforces_low_vram_gate_on_cuda")
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_p1_expert_store_transactional_{}.gguf",
            std::process::id()
        ));
        let (layers, n_experts, hidden, inter, top_k) =
            (2usize, 32usize, 512usize, 512usize, 4usize);
        write_synthetic_moe_gguf(&tmp, layers, n_experts, hidden, inter);
        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let model_layers: Vec<Layer> = (0..layers)
            .map(|l| Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: format!("blk.{l}"),
                        gate: None,
                        sinks: None,
                    },
                    slot: l,
                },
                forward: Forward::Routed(Names {
                    router: format!("blk.{l}.ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: [
                        format!("blk.{l}.ffn_gate_exps.weight"),
                        format!("blk.{l}.ffn_up_exps.weight"),
                        format!("blk.{l}.ffn_down_exps.weight"),
                    ],
                    shared: [String::new(), String::new(), String::new()],
                }),
            })
            .collect();
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let cfg = MoeEvictConfig {
            enabled: true,
            async_cold_staging: true,
            low_vram_shrink: false,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            max_evict_pct: 50,
            max_evicted_layers_pct: 100,
            staging_reserve_bytes: 1 << 20,
            decode_reload_budget_us_per_token: 10_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            16,
            10_880,
            cfg,
        )
        .expect("build store");

        let geom = MoeHeatGeometry::with_default_granule(
            layers,
            n_experts,
            top_k,
            store.layers[0].expert_bytes(),
            10_880,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; layers * n_experts];
        for l in 0..layers {
            for e in 0..16 {
                dec[l * n_experts + e] = 100;
            }
        }
        heat.ingest_epoch_deltas(&dec, &vec![0u32; layers * n_experts]);

        let full_before = store.full_layer_count();
        let total_before = store.total_vram_bytes();
        assert_eq!(full_before, layers);
        assert!(total_before > 0);
        assert_eq!(store.compacted_vram_bytes(), store.staging_vram_bytes());

        let mut invalidations = 0usize;
        let evicted = store
            .evict_whole_layers_for_headroom(&ctx, &stream, &heat, 2 << 20, || {
                invalidations += 1;
            })
            .expect("evict via shared headroom helper");
        assert!(!evicted.is_empty());
        assert_eq!(invalidations, 1, "eviction must fence/invalidate readers");
        assert!(store.any_compacted());
        assert!(store.full_layer_count() < full_before);
        assert!(
            store.total_vram_bytes() < total_before,
            "headroom eviction must yield strictly positive net VRAM recovery after cold staging"
        );
        assert!(store.compacted_vram_bytes() > 0);
        let occ = store.indexed_occupancy_summary();
        assert_eq!(
            occ.resident_bytes,
            store
                .compacted_vram_bytes()
                .saturating_sub(store.staging_vram_bytes()),
            "shared LayerBlockTable occupancy must match physical compacted bank bytes"
        );
        assert_eq!(occ.staging_bytes, 0);
        assert_eq!(occ.draining_bytes, 0);
        assert_eq!(occ.poisoned_bytes, 0);

        // Neither device pressure nor exhausted expert budget should mutate residency or fence.
        let full_compacted = store.full_layer_count();
        for (headroom_bytes, max_growth_bytes) in [(u64::MAX, u64::MAX), (0, 0)] {
            let limit = ExpertGrowthLimit {
                headroom_bytes,
                max_growth_bytes,
            };
            let refused = store
                .promote_whole_layers_for_headroom(&ctx, &stream, &heat, limit, || {
                    invalidations += 1;
                })
                .expect("no headroom or budget returns empty promotion");
            assert!(refused.promoted_layers.is_empty());
            assert_eq!(invalidations, 1);
            assert_eq!(store.full_layer_count(), full_compacted);
        }

        let limit = ExpertGrowthLimit {
            headroom_bytes: 64 << 20,
            max_growth_bytes: u64::MAX,
        };
        let outcome = store
            .promote_whole_layers_for_headroom(&ctx, &stream, &heat, limit, || {
                invalidations += 1;
            })
            .expect("promote via PinnedUploader");
        assert!(!outcome.promoted_layers.is_empty());
        assert_eq!(invalidations, 2, "promotion must fence/invalidate readers");
        assert!(outcome.pinned_dma);
        assert!(store.report().physical_reloads_total > 0);
        let target_only = outcome.promoted_layers[0];
        let vram_before_demote = store.total_vram_bytes();
        let rolled = store.evict_specific_layers(&ctx, &stream, &heat, &[target_only], || {
            invalidations += 1;
        });
        assert_eq!(
            invalidations, 3,
            "targeted demotion/rollback must fence/invalidate readers"
        );
        assert!(rolled > 0 || store.any_compacted());
        assert!(store.total_vram_bytes() <= vram_before_demote);
        assert!(store.layers[target_only as usize].is_compacted());
        if outcome.promoted_layers.len() > 1 {
            let untouched = outcome.promoted_layers[1] as usize;
            assert!(
                !store.layers[untouched].is_compacted(),
                "evict_specific_layers must not evict untargeted layers"
            );
        }
        // Exercise the P1 heterogeneous residency bridge on the live compacted store.
        let live_geom = store
            .bank_geometry()
            .expect("live heterogeneous bank geometry");
        assert_eq!(live_geom.layers(), layers);
        assert_eq!(live_geom.experts, n_experts);
        assert_eq!(live_geom.top_k, top_k);
        let target_slots = vec![n_experts / 2, n_experts];
        let target_geom = HeterogeneousBankGeometry::new(
            n_experts,
            top_k,
            target_slots.clone(),
            live_geom.layer_record_bytes.clone(),
        )
        .expect("valid heterogeneous target geometry");
        let hetero_plan = store
            .plan_heterogeneous_target(&target_geom, None, 99)
            .expect("plan heterogeneous target on live store");
        let (_, apply_err) = store
            .apply_plan(&ctx, &stream, &heat, &hetero_plan)
            .expect("apply heterogeneous target plan");
        assert!(
            apply_err.is_none(),
            "unexpected apply_plan error: {apply_err:?}"
        );
        let after_geom = store
            .bank_geometry()
            .expect("post-apply heterogeneous geometry");
        assert_eq!(after_geom.layer_slots, target_slots);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn coalesced_block_transfers_match_parity_and_measure_hardware_efficiency() {
        use crate::expert_tier::{
            BlockGranularity, LayerBlockTable, LogicalBlockKind, copy_coalesced_pinned_slots,
            plan_coalesced_slot_copies,
        };
        use crate::family::mem::resource_cost::resolve_cuda_context_link;
        use crate::kernels::cuda::{device_present, record_device_test_passed};

        let test_name = "coalesced_block_transfers_match_parity_and_measure_hardware_efficiency";
        if !device_present(test_name) {
            return;
        }
        let ctx = CudaContext::new().expect("open CUDA context");
        let compute_stream = ctx.stream().expect("compute stream");
        let copy_stream = ctx.stream().expect("copy stream");
        let (hw_class, bus_id, pcie_link) = resolve_cuda_context_link(&ctx);
        let pcie_ceiling_gb_s = pcie_link.map(|l| l.estimated_effective_gb_s());

        // 1. Measure FullDirect vs Indexed lookup overhead (2M lookups, zero allocation).
        let n_blocks = 160usize;
        let kept_blocks: Vec<u32> = (0..32)
            .chain(40..72)
            .chain(80..112)
            .chain(120..152)
            .collect();
        let kept_len = kept_blocks.len(); // 128 blocks in 4 contiguous runs of 32
        let block_bytes = 512usize * 1024; // 512 KiB/block -> 64 MiB transfer payload
        let total_bytes = (kept_len * block_bytes) as u64;
        let direct_table = LayerBlockTable::new_full_direct(
            [0x55; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            n_blocks as u32,
            0,
        );
        let indexed_table = LayerBlockTable::new_indexed_from_slots(
            [0x55; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            n_blocks,
            &kept_blocks,
            block_bytes as u64,
            0,
            BlockGranularity::for_transfer_chunk(
                block_bytes as u64,
                COALESCED_TRANSFER_CHUNK_BYTES,
            ),
        )
        .expect("indexed table");
        assert!(indexed_table.check_invariants().is_ok());

        let lookup_iters = 2_000_000usize;
        let t_direct = Instant::now();
        let mut direct_acc = 0usize;
        for i in 0..lookup_iters {
            if std::hint::black_box(direct_table.is_full_direct()) {
                direct_acc = direct_acc.wrapping_add(i % n_blocks);
            }
        }
        let direct_ns_per_lookup = t_direct.elapsed().as_nanos() as f64 / lookup_iters as f64;
        let t_indexed = Instant::now();
        let mut indexed_acc = 0usize;
        for i in 0..lookup_iters {
            let b = (i % n_blocks) as u32;
            if let Some(slot) = std::hint::black_box(indexed_table.slot_of(b)) {
                indexed_acc = indexed_acc.wrapping_add(slot);
            }
        }
        let indexed_ns_per_lookup = t_indexed.elapsed().as_nanos() as f64 / lookup_iters as f64;
        std::hint::black_box((direct_acc, indexed_acc));

        // 2. Measure VRAM and pinned host buffer allocation overhead + transient VRAM peak.
        let vram_free_before_bytes = ctx.memory_info().expect("mem before").free as u64;
        let t_alloc_vram = Instant::now();
        let src_dev = ctx.allocate(n_blocks * block_bytes).expect("alloc src_dev");
        let dst_d2d_uncoal = ctx
            .allocate(kept_len * block_bytes)
            .expect("alloc dst_d2d_uncoal");
        let dst_d2d_coal = ctx
            .allocate(kept_len * block_bytes)
            .expect("alloc dst_d2d_coal");
        let dst_h2d_uncoal = ctx
            .allocate(kept_len * block_bytes)
            .expect("alloc dst_h2d_uncoal");
        let dst_h2d_coal = ctx
            .allocate(kept_len * block_bytes)
            .expect("alloc dst_h2d_coal");
        let alloc_vram_us = t_alloc_vram.elapsed().as_micros() as u64;
        let vram_free_min_bytes = ctx.memory_info().expect("mem min").free as u64;
        let transient_vram_peak_bytes = vram_free_before_bytes.saturating_sub(vram_free_min_bytes);

        let t_alloc_pinned = Instant::now();
        let mut src_pinned = ctx
            .pinned_buf(n_blocks * block_bytes)
            .expect("alloc pinned");
        let alloc_pinned_us = t_alloc_pinned.elapsed().as_micros() as u64;
        let pinned_memory_bytes = src_pinned.len() as u64;

        // Seed deterministic per-block byte pattern across all 160 source blocks.
        let mut host_seed = vec![0u8; n_blocks * block_bytes];
        for b in 0..n_blocks {
            let base = b * block_bytes;
            let tag = (b as u8).wrapping_mul(31).wrapping_add(7);
            host_seed[base] = tag;
            host_seed[base + 1] = (b >> 8) as u8;
            host_seed[base + block_bytes / 2] = tag ^ 0x5a;
            host_seed[base + block_bytes - 1] = tag.wrapping_add(0x33);
        }
        src_pinned.write(0, &host_seed).expect("write pinned seed");
        ctx.upload_at(&src_dev, 0, &host_seed)
            .expect("upload src_dev");
        compute_stream.synchronize().expect("sync seed");

        let pairs: Vec<(usize, usize)> = kept_blocks
            .iter()
            .enumerate()
            .map(|(dst, &src)| (src as usize, dst))
            .collect();
        let (coal_runs, coal_summary) =
            plan_coalesced_slot_copies(&pairs, block_bytes, COALESCED_TRANSFER_CHUNK_BYTES)
                .expect("coalesce plan");
        assert_eq!(coal_summary.logical_spans, 128);
        assert_eq!(coal_summary.physical_transfers, 4);
        assert_eq!(coal_summary.total_bytes, total_bytes);

        let t0 = ctx.event_timing().expect("t0");
        let t1 = ctx.event_timing().expect("t1");
        let sync_ev = ctx.host_sync_event().expect("sync_ev");
        let iters = 5usize;

        // 3. GPU D2D: Uncoalesced (128 copies) vs Coalesced (4 copies).
        let mut d2d_uncoal_ms = 0.0f64;
        let mut d2d_coal_ms = 0.0f64;
        for iter in 0..=iters {
            compute_stream.record_timing(&t0).expect("rec t0");
            for &(src_slot, dst_slot) in &pairs {
                ctx.copy_device(
                    &compute_stream,
                    src_dev
                        .range(src_slot * block_bytes, block_bytes)
                        .expect("src range"),
                    dst_d2d_uncoal
                        .range(dst_slot * block_bytes, block_bytes)
                        .expect("dst range"),
                )
                .expect("uncoal d2d");
            }
            compute_stream.record_timing(&t1).expect("rec t1");
            compute_stream.synchronize().expect("sync uncoal d2d");
            if iter > 0 {
                d2d_uncoal_ms += f64::from(t0.elapsed_ms_since(&t1).expect("elapsed"));
            }

            compute_stream.record_timing(&t0).expect("rec t0");
            for run in &coal_runs {
                ctx.copy_device(
                    &compute_stream,
                    src_dev
                        .range(run.src_offset as usize, run.byte_len as usize)
                        .expect("coal src"),
                    dst_d2d_coal
                        .range(run.dst_offset as usize, run.byte_len as usize)
                        .expect("coal dst"),
                )
                .expect("coal d2d");
            }
            compute_stream.record_timing(&t1).expect("rec t1");
            compute_stream.synchronize().expect("sync coal d2d");
            if iter > 0 {
                d2d_coal_ms += f64::from(t0.elapsed_ms_since(&t1).expect("elapsed"));
            }
        }
        let d2d_uncoal_avg_ms = (d2d_uncoal_ms / iters as f64).max(1e-6);
        let d2d_coal_avg_ms = (d2d_coal_ms / iters as f64).max(1e-6);
        let d2d_uncoal_gb_s = (total_bytes as f64 / 1e9) / (d2d_uncoal_avg_ms / 1e3);
        let d2d_coal_gb_s = (total_bytes as f64 / 1e9) / (d2d_coal_avg_ms / 1e3);

        // 4. Pinned H2D PCIe DMA: Uncoalesced (128 copies) vs Coalesced (4 pre-planned copies,
        //    measuring pure GPU DMA time without CPU planning bias; also verifying
        //    `copy_coalesced_pinned_slots` end-to-end below).
        let mut h2d_uncoal_ms = 0.0f64;
        let mut h2d_coal_ms = 0.0f64;
        for iter in 0..=iters {
            copy_stream.record_timing(&t0).expect("rec t0");
            for &(src_slot, dst_slot) in &pairs {
                let dst = dst_h2d_uncoal
                    .range(dst_slot * block_bytes, block_bytes)
                    .expect("dst h2d");
                ctx.copy_from_pinned(&copy_stream, &mut src_pinned, src_slot * block_bytes, dst)
                    .expect("uncoal h2d");
            }
            copy_stream.record_timing(&t1).expect("rec t1");
            copy_stream.record(&sync_ev).expect("rec sync");
            sync_ev.synchronize().expect("sync uncoal h2d");
            src_pinned.wait(&sync_ev).expect("wait pinned");
            if iter > 0 {
                h2d_uncoal_ms += f64::from(t0.elapsed_ms_since(&t1).expect("elapsed"));
            }

            copy_stream.record_timing(&t0).expect("rec t0");
            for run in &coal_runs {
                let dst = dst_h2d_coal
                    .range(run.dst_offset as usize, run.byte_len as usize)
                    .expect("coal dst h2d");
                ctx.copy_from_pinned(&copy_stream, &mut src_pinned, run.src_offset as usize, dst)
                    .expect("coal h2d");
            }
            copy_stream.record_timing(&t1).expect("rec t1");
            copy_stream.record(&sync_ev).expect("rec sync");
            sync_ev.synchronize().expect("sync coal h2d");
            src_pinned.wait(&sync_ev).expect("wait pinned");
            if iter > 0 {
                h2d_coal_ms += f64::from(t0.elapsed_ms_since(&t1).expect("elapsed"));
            }
        }
        let zeros = vec![0u8; kept_len * block_bytes];
        ctx.upload_at(&dst_h2d_coal, 0, &zeros)
            .expect("zero dst_h2d_coal before helper parity");
        compute_stream.synchronize().expect("sync zero");
        let helper_summary = copy_coalesced_pinned_slots(
            &ctx,
            &copy_stream,
            &mut src_pinned,
            &dst_h2d_coal,
            &pairs,
            block_bytes,
            COALESCED_TRANSFER_CHUNK_BYTES,
        )
        .expect("coal h2d helper");
        assert_eq!(helper_summary.physical_transfers, 4);
        copy_stream.record(&sync_ev).expect("rec helper sync");
        sync_ev.synchronize().expect("sync helper h2d");
        src_pinned.wait(&sync_ev).expect("wait helper pinned");
        let mut buf_h2d_helper = vec![0u8; kept_len * block_bytes];
        ctx.download(&dst_h2d_coal, &mut buf_h2d_helper)
            .expect("dl h2d_helper");
        for (dst_slot, &src_block) in kept_blocks.iter().enumerate() {
            let src_slice = &host_seed
                [src_block as usize * block_bytes..(src_block as usize + 1) * block_bytes];
            let dst_slice = &buf_h2d_helper[dst_slot * block_bytes..(dst_slot + 1) * block_bytes];
            assert_eq!(
                dst_slice, src_slice,
                "copy_coalesced_pinned_slots block {src_block} -> slot {dst_slot} parity"
            );
        }
        ctx.upload_at(&dst_h2d_coal, 0, &zeros)
            .expect("zero dst_h2d_coal before overlap loop");
        compute_stream
            .synchronize()
            .expect("sync zero before overlap");

        let h2d_uncoal_avg_ms = (h2d_uncoal_ms / iters as f64).max(1e-6);
        let h2d_coal_avg_ms = (h2d_coal_ms / iters as f64).max(1e-6);
        let h2d_uncoal_gb_s = (total_bytes as f64 / 1e9) / (h2d_uncoal_avg_ms / 1e3);
        let h2d_coal_gb_s = (total_bytes as f64 / 1e9) / (h2d_coal_avg_ms / 1e3);

        // 5. Async stream overlap: concurrent coalesced H2D on copy_stream + coalesced D2D on
        //    compute_stream fenced and timed purely via GPU events (apples-to-apples with
        //    `serial_sum_ms`).
        let ov_start = ctx.event().expect("ov_start");
        let copy_done = ctx.event().expect("copy_done");
        let mut overlap_ms = 0.0f64;
        let mut host_wall_overlap_ms = 0.0f64;
        for iter in 0..=iters {
            let t_wall = Instant::now();
            compute_stream.record_timing(&t0).expect("ov t0");
            compute_stream.record(&ov_start).expect("rec ov_start");
            copy_stream.wait(&ov_start).expect("copy wait ov_start");
            for run in &coal_runs {
                let dst = dst_h2d_coal
                    .range(run.dst_offset as usize, run.byte_len as usize)
                    .expect("ov h2d dst");
                ctx.copy_from_pinned(&copy_stream, &mut src_pinned, run.src_offset as usize, dst)
                    .expect("overlap h2d");
            }
            copy_stream.record(&copy_done).expect("rec copy_done");
            copy_stream.record(&sync_ev).expect("rec sync_ev");
            for run in &coal_runs {
                ctx.copy_device(
                    &compute_stream,
                    src_dev
                        .range(run.src_offset as usize, run.byte_len as usize)
                        .expect("ov src"),
                    dst_d2d_coal
                        .range(run.dst_offset as usize, run.byte_len as usize)
                        .expect("ov dst"),
                )
                .expect("overlap d2d");
            }
            compute_stream.wait(&copy_done).expect("gpu wait copy_done");
            compute_stream.record_timing(&t1).expect("ov t1");
            compute_stream.synchronize().expect("sync overlap");
            src_pinned.wait(&sync_ev).expect("wait overlap pinned");
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
            if iter > 0 {
                host_wall_overlap_ms += wall_ms;
                overlap_ms += f64::from(t0.elapsed_ms_since(&t1).expect("ov elapsed"));
            }
        }
        let overlap_avg_ms = (overlap_ms / iters as f64).max(1e-6);
        let host_wall_overlap_avg_ms = (host_wall_overlap_ms / iters as f64).max(1e-6);
        let host_dispatch_sync_overhead_ms = (host_wall_overlap_avg_ms - overlap_avg_ms).max(0.0);
        let gpu_idle_exposed_stall_ms = (overlap_avg_ms - d2d_coal_avg_ms).max(0.0);
        let serial_sum_ms = h2d_coal_avg_ms + d2d_coal_avg_ms;
        let overlap_savings_pct = if serial_sum_ms > 0.0 {
            ((serial_sum_ms - overlap_avg_ms) / serial_sum_ms) * 100.0
        } else {
            0.0
        };
        let actual_transferred_bytes: u64 = coal_runs.iter().map(|r| r.byte_len).sum();
        let overfetch_bytes = actual_transferred_bytes.saturating_sub(total_bytes);
        let overfetch_pct = if total_bytes > 0 {
            (overfetch_bytes as f64 / total_bytes as f64) * 100.0
        } else {
            0.0
        };
        let coarse_span_bytes = (n_blocks * block_bytes) as u64;
        let coarse_overfetch_pct = if total_bytes > 0 {
            ((coarse_span_bytes.saturating_sub(total_bytes)) as f64 / total_bytes as f64) * 100.0
        } else {
            0.0
        };

        // 6. Verify 100% bit-exact parity across all 4 destination buffers against host_seed.
        let mut buf_d2d_u = vec![0u8; kept_len * block_bytes];
        let mut buf_d2d_c = vec![0u8; kept_len * block_bytes];
        let mut buf_h2d_u = vec![0u8; kept_len * block_bytes];
        let mut buf_h2d_c = vec![0u8; kept_len * block_bytes];
        ctx.download(&dst_d2d_uncoal, &mut buf_d2d_u)
            .expect("dl d2d_u");
        ctx.download(&dst_d2d_coal, &mut buf_d2d_c)
            .expect("dl d2d_c");
        ctx.download(&dst_h2d_uncoal, &mut buf_h2d_u)
            .expect("dl h2d_u");
        ctx.download(&dst_h2d_coal, &mut buf_h2d_c)
            .expect("dl h2d_c");
        assert_eq!(buf_d2d_u, buf_d2d_c, "coalesced D2D must be bit-exact");
        assert_eq!(buf_h2d_u, buf_h2d_c, "coalesced H2D must be bit-exact");
        assert_eq!(buf_d2d_c, buf_h2d_c, "D2D and H2D must be bit-exact");
        for (dst_slot, &src_block) in kept_blocks.iter().enumerate() {
            let src_slice = &host_seed
                [src_block as usize * block_bytes..(src_block as usize + 1) * block_bytes];
            let dst_slice = &buf_h2d_c[dst_slot * block_bytes..(dst_slot + 1) * block_bytes];
            assert_eq!(
                dst_slice, src_slice,
                "block {src_block} -> slot {dst_slot} parity"
            );
        }

        let ceiling_util_pct = pcie_ceiling_gb_s.map(|c| (h2d_coal_gb_s / c) * 100.0);
        let receipt = serde_json::json!({
            "hardware": format!("{hw_class:?}"),
            "bus_id": bus_id,
            "pcie_gen": pcie_link.map(|l| l.generation),
            "pcie_width": pcie_link.map(|l| l.width),
            "pcie_prior_gb_s": pcie_ceiling_gb_s,
            "payload_bytes": total_bytes,
            "logical_requested_bytes": total_bytes,
            "actual_transferred_bytes": actual_transferred_bytes,
            "overfetch_bytes": overfetch_bytes,
            "overfetch_pct": overfetch_pct,
            "coarse_span_bytes": coarse_span_bytes,
            "coarse_overfetch_pct": coarse_overfetch_pct,
            "logical_spans": coal_summary.logical_spans,
            "coalesced_transfers": coal_summary.physical_transfers,
            "direct_lookup_ns": direct_ns_per_lookup,
            "indexed_lookup_ns": indexed_ns_per_lookup,
            "alloc_vram_us": alloc_vram_us,
            "alloc_pinned_us": alloc_pinned_us,
            "pinned_memory_bytes": pinned_memory_bytes,
            "vram_free_before_bytes": vram_free_before_bytes,
            "vram_free_min_bytes": vram_free_min_bytes,
            "transient_vram_peak_bytes": transient_vram_peak_bytes,
            "d2d_uncoal_ms": d2d_uncoal_avg_ms,
            "d2d_coal_ms": d2d_coal_avg_ms,
            "d2d_uncoal_gb_s": d2d_uncoal_gb_s,
            "d2d_coal_gb_s": d2d_coal_gb_s,
            "h2d_uncoal_ms": h2d_uncoal_avg_ms,
            "h2d_coal_ms": h2d_coal_avg_ms,
            "h2d_uncoal_gb_s": h2d_uncoal_gb_s,
            "h2d_coal_gb_s": h2d_coal_gb_s,
            "h2d_pct_of_prior": ceiling_util_pct,
            "overlap_ms": overlap_avg_ms,
            "host_wall_overlap_ms": host_wall_overlap_avg_ms,
            "host_dispatch_sync_overhead_ms": host_dispatch_sync_overhead_ms,
            "gpu_idle_exposed_stall_ms": gpu_idle_exposed_stall_ms,
            "serial_sum_ms": serial_sum_ms,
            "overlap_savings_pct": overlap_savings_pct,
        });
        eprintln!("BLOCK_EFFICIENCY_RECEIPT: {receipt}");
        record_device_test_passed(test_name);
    }

    /// End-to-end live CUDA pressure qualification test covering:
    /// 1. FullDirect occupancy + pinned host accounting.
    /// 2. Shared `MemoryPressureDemand::from_shared_headroom` KV-growth + workspace + outstanding
    ///    commitments pressure -> physical compaction & VRAM reclamation.
    /// 3. Three consecutive async hot/cold migrations on `copy_stream` with 0-ULP GPU output parity.
    /// 4. Dual-reader fencing (`Compute` + `CopySource`), staging cancellation & expiry, failed
    ///    transfer -> poisoned slot non-reclaimable accounting -> `reclaim_poisoned`.
    /// 5. Tight host capacity refusal, oscillation dwell guard, and full restoration (`Indexed -> Full`)
    ///    with 0-ULP GPU output parity.
    #[test]
    #[ignore = "requires live CUDA device"]
    fn pressure_driven_kv_growth_migration_cancellation_poison_and_restore_parity() {
        use std::rc::Rc;

        use crate::expert_tier::{BlockReaderKind, BlockSlotState};
        use crate::family::mem::moe_evict::EvictPlanReason;
        use crate::family::mem::resource_cost::MemoryHeadroomInput;
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use crate::kernels::cuda::{device_present, record_device_test_passed};

        struct DropFile(std::path::PathBuf);
        impl Drop for DropFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let test_name =
            "pressure_driven_kv_growth_migration_cancellation_poison_and_restore_parity";
        if !device_present(test_name) {
            return;
        }
        let hidden = 512usize;
        let inter = 256usize;
        let n_experts = 32usize;
        let top_k = 4usize;
        let layers = 1usize;

        let tmp = std::env::temp_dir().join(format!(
            "fifi_pressure_qual_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let mut seed = 0x5A1C_2026u64;
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        for (e, bias) in [(24usize, 4.0f32), (25, 3.8), (26, 3.6), (27, 3.4)] {
            router_f32[e * hidden] = bias;
        }
        let entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "blk.0.ffn_gate_exps.weight".into(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                g,
            ),
            (
                "blk.0.ffn_up_exps.weight".into(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                u,
            ),
            (
                "blk.0.ffn_down_exps.weight".into(),
                vec![inter as u64, hidden as u64, n_experts as u64],
                12,
                d,
            ),
            (
                "blk.0.ffn_gate_inp.weight".into(),
                vec![hidden as u64, n_experts as u64],
                0,
                encode_f32s(&router_f32),
            ),
        ];
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims, ty, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, out).expect("write pressure gguf");
        let _cleanup = DropFile(tmp.clone());

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let non_routed_names = vec!["blk.0.ffn_gate_inp.weight".to_string()];
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &non_routed_names, &[], &[])
            .expect("load router");
        let make_moe_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".into(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let moe_names = make_moe_names();
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(make_moe_names()),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 8usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::CostAware,
            async_cold_staging: true,
            decode_reload_budget_us_per_token: 5_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 25,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 2,
            min_resident_dwell_epochs: 0,
            min_swap_dwell_epochs: 1,
            swap_hysteresis_ratio: 1.2,
            swap_payback_epochs: 4.0,
            max_swaps_per_layer_per_epoch: 4,
            staging_reserve_bytes: 512 << 10,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            max_rows,
            10_880,
            cfg,
        )
        .expect("store");

        // 1. FullDirect occupancy & pinned host accounting before any compaction.
        let expert_bytes = store.layers[0].expert_bytes();
        let full_occ = store.total_occupancy_summary();
        assert_eq!(full_occ.resident_blocks, n_experts);
        assert_eq!(full_occ.resident_bytes, expert_bytes * n_experts as u64);
        assert_eq!(full_occ.reclaimable_bytes, expert_bytes * n_experts as u64);
        assert!(
            store.pinned_host_bytes() > 0,
            "route readback pinned buffer accounted"
        );

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup").max(256))
            .expect("fixup");
        let io = StepIo {
            family: "pressure_qual",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        let run_forward = |store: &CompactedExpertStore, n: usize| -> Vec<f32> {
            let mut host = vec![0.0f32; n * hidden];
            for r in 0..n {
                host[r * hidden] = 1.0;
                for j in 1..hidden {
                    host[r * hidden + j] = (((r * 19 + j * 53) % 100) as f32 / 100.0 - 0.5) * 0.4;
                }
            }
            let x_f32 = ctx.upload(&encode_f32s(&host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                &io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize");
            let out_buf = alloc.floats(n * hidden).expect("out");
            store
                .forward_routed(
                    &io,
                    0,
                    &moe_names,
                    (dims, ffn::Join::Swiglu),
                    &sc,
                    None,
                    Rows::both(&x_q8, &x_f32),
                    n,
                    &out_buf,
                    false,
                )
                .expect("forward_routed");
            stream.synchronize().expect("sync");
            let mut raw = vec![0u8; n * hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let ref_1 = run_forward(&store, 1);
        let ref_6 = run_forward(&store, 6);
        crate::test_parity::assert_non_trivial_finite("pressure ref_1", &ref_1, 1e-3);
        crate::test_parity::assert_non_trivial_finite("pressure ref_6", &ref_6, 1e-3);

        let geom =
            MoeHeatGeometry::with_default_granule(layers, n_experts, top_k, expert_bytes, 10_880);
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut base_heat = vec![0u32; n_experts];
        base_heat[..24].fill(80);
        heat.ingest_epoch_deltas(&base_heat, &vec![0u32; n_experts]);

        // 2a. Tight host capacity must refuse eviction cleanly.
        let dev_pressure = MemoryHeadroomInput {
            capacity_bytes: 24 << 30,
            committed_physical_bytes: (24 << 30) - (16 << 20),
            reclaimable_bytes: 2 << 30,
            transient_peak_bytes: 4 << 20,
            active_sessions: 4,
        };
        let host_tight = MemoryHeadroomInput {
            capacity_bytes: 16 << 30,
            committed_physical_bytes: (16 << 30) - (128 << 10),
            reclaimable_bytes: 0,
            transient_peak_bytes: 0,
            active_sessions: 4,
        };
        let tight_demand = MemoryPressureDemand::from_shared_headroom(
            dev_pressure,
            Some(host_tight),
            32 << 20,
            4 << 20,
            8 << 20,
            expert_bytes * 24,
            store.pinned_host_bytes(),
            false,
            512,
        );
        let blocked = store.plan(&heat, tight_demand);
        assert_eq!(blocked.reason, EvictPlanReason::BudgetCapped);
        assert!(blocked.to_evict.is_empty());

        // 2b. Healthy host headroom + KV growth + workspace + commitments triggers compaction.
        let host_ok = MemoryHeadroomInput {
            capacity_bytes: 64 << 30,
            committed_physical_bytes: 16 << 30,
            reclaimable_bytes: 4 << 30,
            transient_peak_bytes: 0,
            active_sessions: 4,
        };
        let kv_demand = MemoryPressureDemand::from_shared_headroom(
            dev_pressure,
            Some(host_ok),
            32 << 20,
            4 << 20,
            8 << 20,
            expert_bytes * 24,
            store.pinned_host_bytes(),
            false,
            512,
        );
        let plan = store.plan(&heat, kv_demand);
        assert!(!plan.to_evict.is_empty());
        let vram_before = store.layers[0].current_vram_bytes();
        let (mig, err) = store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("compact");
        assert!(err.is_none() && mig.evicted_delta == 8);
        assert!(store.layers[0].current_vram_bytes() < vram_before);
        crate::test_parity::assert_bits_eq_finite(
            "compacted n=1 0-ULP parity",
            &run_forward(&store, 1),
            &ref_1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "compacted n=6 0-ULP parity",
            &run_forward(&store, 6),
            &ref_6,
        );
        assert!(store.total_occupancy_summary().staging_bytes > 0);
        assert!(store.pinned_host_bytes() > store.scratch.ids_pinned.borrow().len() as u64);

        // 2c. Immediate pressure oscillation back to slack within `min_evict_dwell_epochs` must be
        //     resisted (zero premature restore thrash).
        let slack_demand = MemoryPressureDemand {
            deficit_bytes: 0,
            slack_bytes: 2 << 30,
            host_available_bytes: Some(32 << 30),
            ..MemoryPressureDemand::default()
        };
        let osc_hold = store.plan(&heat, slack_demand);
        assert!(
            osc_hold.to_restore.is_empty(),
            "hysteresis dwell must resist immediate pressure oscillation right after compaction"
        );

        // 3. Repeated async migrations (3 distinct hot-set shifts) with 0-ULP GPU parity each time.
        let mut total_rebalanced = 0usize;
        let shift_ranges = [24..28, 28..32, 16..20];
        for (cycle, hot_range) in shift_ranges.iter().enumerate() {
            let mut shifted = vec![0u32; n_experts];
            shifted[..16].fill(80);
            for e in hot_range.clone() {
                shifted[e] = 160;
            }
            for _ in 0..3 {
                heat.ingest_epoch_deltas(&shifted, &vec![0u32; n_experts]);
                total_rebalanced += store
                    .maybe_rebalance_in_place(&ctx, &stream, &heat, false, 512)
                    .expect("rebalance");
            }
            crate::test_parity::assert_bits_eq_finite(
                &format!("post-migration cycle {cycle} n=1 0-ULP parity"),
                &run_forward(&store, 1),
                &ref_1,
            );
            crate::test_parity::assert_bits_eq_finite(
                &format!("post-migration cycle {cycle} n=6 0-ULP parity"),
                &run_forward(&store, 6),
                &ref_6,
            );
        }
        assert!(
            total_rebalanced >= 4,
            "expected repeated in-place migrations, saw {total_rebalanced}"
        );

        // 4. Reader fencing, staging cancellation, expiry, and poisoned-slot non-reclaimable accounting
        //    verified directly on a cloned layer table matching the live compacted layer.
        let mut sim_table = match &store.layers[0].residency {
            LayerResidency::Compacted { block_table, .. } => block_table.borrow().clone(),
            _ => panic!("expected compacted layer 0"),
        };
        sim_table.check_invariants().expect("live table invariants");
        sim_table
            .acquire_slot_reader(0, BlockReaderKind::Compute, 10)
            .unwrap();
        sim_table
            .acquire_slot_reader(0, BlockReaderKind::CopySource, 10)
            .unwrap();
        assert!(
            sim_table.poison_slot(0).is_err(),
            "pinned readers must block poison"
        );
        let b0 = sim_table.slot_descriptor(0).unwrap().id.block;
        assert!(sim_table.unpublish_block(b0).is_ok());
        assert_eq!(sim_table.slot_state(0).unwrap(), BlockSlotState::Draining);
        assert_eq!(sim_table.occupancy_snapshot().draining_bytes, expert_bytes);
        sim_table
            .release_slot_reader(0, BlockReaderKind::Compute)
            .unwrap();
        assert_eq!(sim_table.slot_state(0).unwrap(), BlockSlotState::Draining);
        let (rem, freed) = sim_table
            .release_slot_reader(0, BlockReaderKind::CopySource)
            .unwrap();
        assert_eq!((rem, freed), (0, Some(expert_bytes)));
        assert_eq!(sim_table.slot_state(0).unwrap(), BlockSlotState::Free);

        // Stage + abort -> returns slot to Free cleanly; stage + expire -> Poisoned retained in occupied bytes.
        let cold_block = (0..n_experts as u32)
            .find(|&b| sim_table.slot_of(b).is_none())
            .expect("cold block");
        let (s_cancel, _) = sim_table
            .stage_block_auto(cold_block, expert_bytes, 0, 77, 1000, 11)
            .unwrap();
        assert_eq!(s_cancel, 0);
        assert_eq!(sim_table.occupancy_snapshot().staging_bytes, expert_bytes);
        sim_table.abort_stage(s_cancel).unwrap();
        assert_eq!(
            sim_table.slot_state(s_cancel).unwrap(),
            BlockSlotState::Free
        );

        let (s_exp, _) = sim_table
            .stage_block_auto(cold_block, expert_bytes, 0, 88, 500, 12)
            .unwrap();
        assert_eq!(sim_table.expire_staging(600), vec![s_exp]);
        assert_eq!(
            sim_table.slot_state(s_exp).unwrap(),
            BlockSlotState::Poisoned
        );
        let poisoned_occ = sim_table.occupancy_snapshot();
        assert_eq!(poisoned_occ.poisoned_bytes, expert_bytes);
        assert_eq!(
            sim_table.occupied_slot_bytes(),
            poisoned_occ.resident_bytes + expert_bytes
        );
        assert_eq!(sim_table.reclaim_poisoned(s_exp).unwrap(), expert_bytes);
        sim_table.check_invariants().unwrap();

        // 5. Clean full restoration (`Indexed -> Full`) with 0-ULP GPU output parity.
        let restore_plan = store.plan(
            &heat,
            MemoryPressureDemand {
                force_restore_all: true,
                ..slack_demand
            },
        );
        let (rmig, rerr) = store
            .apply_plan(&ctx, &stream, &heat, &restore_plan)
            .expect("restore");
        assert!(rerr.is_none() && rmig.restored_delta == 8);
        assert_eq!(store.full_layer_count(), layers);
        assert_eq!(
            store.total_occupancy_summary().resident_bytes,
            expert_bytes * n_experts as u64
        );
        crate::test_parity::assert_bits_eq_finite(
            "restored Full n=1 0-ULP parity",
            &run_forward(&store, 1),
            &ref_1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "restored Full n=6 0-ULP parity",
            &run_forward(&store, 6),
            &ref_6,
        );
        record_device_test_passed(test_name);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn raw_stage_pool_mixed_quant_coalesces_fetches_and_matches_full_zero_ulp() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::rows::Rows;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use std::rc::Rc;

        let test_name = "raw_stage_pool_mixed_quant_coalesces_fetches_and_matches_full_zero_ulp";
        if !device_present(test_name) {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_raw_stage_mixed_quant_{}.gguf",
            std::process::id()
        ));
        let (layers, n_experts, hidden, inter, top_k) =
            (2usize, 32usize, 512usize, 512usize, 4usize);
        let mut seed = 0x5BE4_2001u64;
        let gen_q5k = |rows: usize, k: usize, seed: &mut u64| -> Vec<u8> {
            let mut out = vec![0u8; (rows * k / 256) * 176];
            for blk in out.as_chunks_mut::<176>().0 {
                blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
                for b in &mut blk[4..] {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (*seed >> 24) as u8;
                }
            }
            out
        };
        let gen_q6k = |rows: usize, k: usize, seed: &mut u64| -> Vec<u8> {
            let mut out = vec![0u8; (rows * k / 256) * 210];
            for blk in out.as_chunks_mut::<210>().0 {
                for b in &mut blk[..208] {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (*seed >> 24) as u8;
                }
                blk[208..210].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            out
        };

        // Layer 0 uses `[Q4_K, Q4_K, Q6_K]`; Layer 1 uses `[Q4_K, Q5_K, Q6_K]`.
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        for l in 0..layers {
            let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
            let (u_ty, u) = if l == 0 {
                (
                    12u32,
                    random_q4k_weight(n_experts * inter, hidden, &mut seed),
                )
            } else {
                (13u32, gen_q5k(n_experts * inter, hidden, &mut seed))
            };
            let d = gen_q6k(n_experts * hidden, inter, &mut seed);
            entries.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                g,
            ));
            entries.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![hidden as u64, inter as u64, n_experts as u64],
                u_ty,
                u,
            ));
            entries.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![inter as u64, hidden as u64, n_experts as u64],
                14,
                d,
            ));
            let mut router_f32 = vec![0.0f32; n_experts * hidden];
            for (e, w) in [(0usize, 3.2f32), (1, 3.0), (28, 2.9), (29, 2.7)] {
                router_f32[e * hidden..(e + 1) * hidden].fill(w / (hidden as f32).sqrt());
            }
            entries.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_experts as u64],
                0,
                encode_f32s(&router_f32),
            ));
        }
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims_v, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dims_v.len() as u32).to_le_bytes());
            for &dim in dims_v {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, raw_gguf).expect("write mixed-quant gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let router_names: Vec<String> = (0..layers)
            .map(|l| format!("blk.{l}.ffn_gate_inp.weight"))
            .collect();
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &router_names, &[], &[])
            .expect("routers");
        let names_for = |l: usize| Names {
            router: format!("blk.{l}.ffn_gate_inp.weight"),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                format!("blk.{l}.ffn_gate_exps.weight"),
                format!("blk.{l}.ffn_up_exps.weight"),
                format!("blk.{l}.ffn_down_exps.weight"),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let model_layers: Vec<Layer> = (0..layers)
            .map(|l| Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        stem: format!("blk.{l}"),
                        norms: true,
                        gate: None,
                        sinks: None,
                    },
                    slot: l,
                },
                forward: Forward::Routed(names_for(l)),
            })
            .collect();
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 16usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: false,
            decode_reload_budget_us_per_token: 2000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            max_evicted_layers_pct: 100,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 8 << 20,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            10_880,
            cfg,
            CompactedStoreOptions {
                raw_stage_pool: true,
                ..CompactedStoreOptions::default()
            },
        )
        .expect("raw pool store");

        let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 64 << 30));
        store.bind_resource_ledger(&ledger, true);
        let init_snap = ledger.snapshot();
        assert_eq!(
            init_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            store.total_vram_bytes()
        );

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes").max(256))
            .expect("fixup");
        let io = StepIo {
            family: "test_raw_stage_pool",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        let run_layer = |store: &CompactedExpertStore, l: usize, n: usize| -> Vec<f32> {
            let mut x_host = vec![0.0f32; n * hidden];
            for r in 0..n {
                for j in 0..hidden {
                    x_host[r * hidden + j] = 0.1 + 0.003 * ((r * 11 + j * 5) % 19) as f32;
                }
            }
            let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                &io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize x");
            let out_buf = alloc.floats(n * hidden).expect("out");
            store
                .forward_routed(
                    &io,
                    l,
                    &names_for(l),
                    (dims, ffn::Join::Swiglu),
                    &sc,
                    None,
                    Rows::both(&x_q8, &x_f32),
                    n,
                    &out_buf,
                    false,
                )
                .expect("forward_routed");
            stream.synchronize().expect("sync");
            let mut raw = vec![0u8; n * hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read out");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        let refs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..layers)
            .map(|l| {
                (
                    run_layer(&store, l, 1),
                    run_layer(&store, l, 4),
                    run_layer(&store, l, 12),
                )
            })
            .collect();

        let mean_bytes = (store.layers[0].expert_bytes() + store.layers[1].expert_bytes()) / 2;
        let geom =
            MoeHeatGeometry::with_default_granule(layers, n_experts, top_k, mean_bytes, 10_880);
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; layers * n_experts];
        let zero_pre = vec![0u32; layers * n_experts];
        for l in 0..layers {
            dec[l * n_experts..l * n_experts + 16].fill(100);
        }
        heat.ingest_epoch_deltas(&dec, &zero_pre);
        let plan = store.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 8 << 20,
                ..Default::default()
            },
        );
        let (_, err) = store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("evict");
        assert!(err.is_none());
        assert!(store.raw_pool.borrow().is_some());
        assert!(store.cold_stages.borrow().is_empty());
        assert_eq!(store.staging_vram_bytes(), 8 << 20);
        let evict_snap = ledger.snapshot();
        assert_eq!(
            evict_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            store.staging_vram_bytes()
        );
        assert_eq!(
            evict_snap
                .domain(PhysicalMemoryDomain::HostRam)
                .pinned_bytes,
            store.pinned_host_bytes()
        );

        for (l, (r1, r4, r12)) in refs.iter().enumerate() {
            crate::test_parity::assert_non_trivial_finite(
                &format!("raw_stage_pool layer {l} r1"),
                r1,
                1e-3,
            );
            crate::test_parity::assert_non_trivial_finite(
                &format!("raw_stage_pool layer {l} r4"),
                r4,
                1e-3,
            );
            crate::test_parity::assert_non_trivial_finite(
                &format!("raw_stage_pool layer {l} r12"),
                r12,
                1e-3,
            );
            let c1 = run_layer(&store, l, 1);
            let c4 = run_layer(&store, l, 4);
            let c12 = run_layer(&store, l, 12);
            crate::test_parity::assert_bits_eq_finite(
                &format!("layer {l} n=1 must match Full to 0 ULP"),
                &c1,
                r1,
            );
            crate::test_parity::assert_bits_eq_finite(
                &format!("layer {l} n=4 must match Full to 0 ULP"),
                &c4,
                r4,
            );
            crate::test_parity::assert_bits_eq_finite(
                &format!("layer {l} n=12 must match Full to 0 ULP"),
                &c12,
                r12,
            );
        }

        let tel = store.stage_pool_telemetry();
        assert!(tel.raw_stage_batches >= 6);
        assert!(tel.coalesced_fetches >= 12);
        assert!(tel.coalesced_transfers_saved >= 50);

        let restore = store.plan(
            &heat,
            MemoryPressureDemand {
                force_restore_all: true,
                ..Default::default()
            },
        );
        let (_, err_r) = store
            .apply_plan(&ctx, &stream, &heat, &restore)
            .expect("restore");
        assert!(err_r.is_none());
        assert_eq!(store.staging_vram_bytes(), 0);
        let restored_snap = ledger.snapshot();
        assert_eq!(
            restored_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            restored_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            store.total_vram_bytes()
        );
        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn mask_absent_slots_with_zero_weight_handles_small_bank_and_duplicates() {
        // Simulates bank_slots < top_k (e.g. only 2 resident slots 0 & 1 for top_k = 4) and
        // rows where active slot 0 coexists with multiple absent (-1) misses.
        let slot_ids = vec![
            0, -1, 1, -1, // active slot 0 + active slot 1 + two absent misses
            -1, -1, -1, -1, // all misses
            1, 0, -1, -1, // active slot 1 & 0 + two misses
        ];
        let (ids, weights) = mask_absent_slots_with_zero_weight(&slot_ids);
        assert_eq!(ids, vec![0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(
            weights,
            vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
    }

    #[test]
    fn scratch_le_encoders_match_allocating_helpers_across_reuse() {
        let mut ids_buf = Vec::with_capacity(12 * size_of::<i32>());
        let mut weights_buf = Vec::with_capacity(12 * size_of::<f32>());

        let long = [0, -1, 5, -2, 12, 0, -1, 3];
        encode_i32s_into(&long, &mut ids_buf);
        assert_eq!(ids_buf, encode_i32s(&long));
        encode_masked_slots_into(&long, &mut ids_buf, &mut weights_buf);
        let (want_ids, want_weights) = mask_absent_slots_with_zero_weight(&long);
        assert_eq!(ids_buf, encode_i32s(&want_ids));
        assert_eq!(weights_buf, encode_f32s(&want_weights));

        // Reusing with a shorter slice, extremes, and empty slice must leave no trailing bytes
        // and preserve capacity.
        let cap_before = (ids_buf.capacity(), weights_buf.capacity());
        for slice in [&[-1, 7][..], &[i32::MIN, i32::MAX, 0, -1][..], &[][..]] {
            encode_i32s_into(slice, &mut ids_buf);
            assert_eq!(ids_buf, encode_i32s(slice));
            encode_masked_slots_into(slice, &mut ids_buf, &mut weights_buf);
            let (want_ids, want_weights) = mask_absent_slots_with_zero_weight(slice);
            assert_eq!(ids_buf, encode_i32s(&want_ids));
            assert_eq!(weights_buf, encode_f32s(&want_weights));
        }
        assert_eq!((ids_buf.capacity(), weights_buf.capacity()), cap_before);
    }

    #[test]
    fn c4_vmm_in_place_compact_restore_parity_stable_va_and_conservation() {
        let test_name = "c4_vmm_in_place_compact_restore_parity_stable_va_and_conservation";
        if !device_present(test_name) {
            return;
        }
        use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::OnDevice;
        use std::rc::Rc;

        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let caps = ctx.probe_vmm();
        if !caps.supported {
            eprintln!("skipping {test_name}: VMM unsupported ({:?})", caps.refusal);
            return;
        }
        let stream = ctx.stream().expect("stream");
        let granule = caps.recommended_granularity as u64;

        // 32 Q4_K experts of 512x512 => 147,456 B/slice => 4,718,592 B/stack => 3 x 2 MiB granules
        // (6 MiB/stack, 18 MiB/layer); compacting to 10 experts => 1,474,560 B/stack => 1 granule
        // (2 MiB/stack, 6 MiB/layer), reclaiming 12 MiB of real physical VRAM in-place.
        let (hidden, inter, n_experts, top_k, layers) =
            (512usize, 512usize, 32usize, 4usize, 1usize);
        let tmp =
            std::env::temp_dir().join(format!("fifi_c4_vmm_in_place_{}.gguf", std::process::id()));
        let mut seed = 0xC402_BEEFu64;
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            g,
        ));
        entries.push((
            "blk.0.ffn_up_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            u,
        ));
        entries.push((
            "blk.0.ffn_down_exps.weight".into(),
            vec![inter as u64, hidden as u64, n_experts as u64],
            12,
            d,
        ));
        // Router 0 picks resident + tail experts [0, 1, 28, 29]; Router 1 picks evicted cold
        // experts [10, 11, 12, 13] so compacted execution verifies both evacuated D2D slots and
        // cold-staged misses against the conventional full baseline.
        let mut router_hot = vec![0.0f32; n_experts * hidden];
        for (e, w) in [(0usize, 3.2f32), (1, 3.0), (28, 2.9), (29, 2.7)] {
            router_hot[e * hidden..(e + 1) * hidden].fill(w / (hidden as f32).sqrt());
        }
        let mut router_cold = vec![0.0f32; n_experts * hidden];
        for (e, w) in [(10usize, 3.3f32), (11, 3.1), (12, 2.95), (13, 2.75)] {
            router_cold[e * hidden..(e + 1) * hidden].fill(w / (hidden as f32).sqrt());
        }
        entries.push((
            "blk.0.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            encode_f32s(&router_hot),
        ));
        entries.push((
            "blk.0.ffn_gate_inp_cold.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            encode_f32s(&router_cold),
        ));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims_v, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dims_v.len() as u32).to_le_bytes());
            for &dim in dims_v {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, raw_gguf).expect("write c4 vmm gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let router_names = vec![
            "blk.0.ffn_gate_inp.weight".to_owned(),
            "blk.0.ffn_gate_inp_cold.weight".to_owned(),
        ];
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &router_names, &[], &[])
            .expect("routers");
        let mk_names = |router: &str| Names {
            router: router.to_owned(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let names_hot = mk_names("blk.0.ffn_gate_inp.weight");
        let names_cold = mk_names("blk.0.ffn_gate_inp_cold.weight");
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    stem: "blk.0.".into(),
                    norms: true,
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(mk_names("blk.0.ffn_gate_inp.weight")),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 8usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: false,
            low_vram_shrink: false,
            decode_reload_budget_us_per_token: 5000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            max_evicted_layers_pct: 100,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 4 << 20,
            ..MoeEvictConfig::default()
        };

        let conv_store = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            10_880,
            cfg,
            CompactedStoreOptions {
                raw_stage_pool: false,
                compacted_overlap: false,
                pinned_host_cache: false,
                vmm: VmmSwitchConfig::explicit_disabled(),
                vmm_ledger: None,
                initial_slots: None,
            },
        )
        .expect("conv store");
        assert!(!conv_store.is_vmm_backed());

        let ledger = VmmAdmission::cuda(&ctx, None).unwrap().ledger;
        let mut vmm_store = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            10_880,
            cfg,
            CompactedStoreOptions {
                raw_stage_pool: false,
                compacted_overlap: false,
                pinned_host_cache: false,
                vmm: VmmSwitchConfig::explicit_enabled(),
                vmm_ledger: Some(Arc::clone(&ledger)),
                initial_slots: None,
            },
        )
        .expect("vmm store");
        assert!(vmm_store.is_vmm_backed());
        vmm_store.bind_resource_ledger(&ledger, true);

        let tel_init = vmm_store.vmm_telemetry();
        assert_eq!(tel_init.vmm_backed_layers, layers);
        assert_eq!(tel_init.granule_bytes, granule);
        let init_snap = ledger.snapshot();
        assert_eq!(
            init_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            tel_init.mapped_physical_bytes,
            "ResourceLedger must track exact VMM expert bytes with zero double-counting"
        );

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = ctx
            .allocate(crate::family::step::rows::q8(hidden.max(inter), max_rows))
            .expect("pq8");
        let fixup = ctx.allocate(1024).expect("fixup");
        let x_host: Vec<f32> = (0..max_rows * hidden)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.015)
            .collect();
        let x_f32_buf = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
        let x_q8_buf = ctx
            .allocate(crate::family::step::rows::q8(hidden, max_rows))
            .expect("x_q8");
        let out_buf = ctx.allocate(max_rows * hidden * 4).expect("out");
        let io = StepIo {
            family: "c4-vmm-test",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        CudaDev::quantize_rows(
            &io,
            x_f32_buf.range(0, max_rows * hidden * 4).unwrap(),
            x_q8_buf
                .range(0, crate::family::step::rows::q8(hidden, max_rows))
                .unwrap(),
            hidden,
            max_rows,
        )
        .expect("quantize");
        stream.synchronize().expect("sync quant");

        let run_fwd = |st: &CompactedExpertStore, nm: &Names, n: usize| -> Vec<f32> {
            out_buf.zero_at(&stream, 0, n * hidden * 4).expect("zero");
            st.forward_routed(
                &io,
                0,
                nm,
                (dims, ffn::Join::Swiglu),
                &sc,
                None,
                Rows::both(&x_q8_buf, &x_f32_buf),
                n,
                &out_buf,
                false,
            )
            .expect("forward_routed");
            stream.synchronize().expect("sync fwd");
            let mut raw = vec![0u8; n * hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read out");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };

        let ref_hot_n1 = run_fwd(&conv_store, &names_hot, 1);
        let ref_hot_n4 = run_fwd(&conv_store, &names_hot, 4);
        let ref_cold_n1 = run_fwd(&conv_store, &names_cold, 1);
        let ref_cold_n4 = run_fwd(&conv_store, &names_cold, 4);

        crate::test_parity::assert_bits_eq_finite(
            "VMM Full hot n=1 matches conventional to 0 ULP",
            &run_fwd(&vmm_store, &names_hot, 1),
            &ref_hot_n1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "VMM Full hot n=4 matches conventional to 0 ULP",
            &run_fwd(&vmm_store, &names_hot, 4),
            &ref_hot_n4,
        );

        let va_before = vmm_store.layer_va_bases(0).expect("va_before");
        let gen_before = vmm_store
            .layer_vmm_backing_generations(0)
            .expect("gen_before");

        // Build an explicit non-prefix eviction plan keeping [0..8, 24..32] (evicting 8..24 = 50%)
        // so all 8 tail experts 24..31 must evacuate in-place into holes 8..15 and reclaim 1 full
        // 2 MiB physical granule per stack (6 MiB total) without allocating a replacement bank!
        let evict_ids: Vec<usize> = (8..24).collect();
        let e_bytes = vmm_store.layers[0].expert_bytes();
        let evict_plan = EvictPlan {
            reason: EvictPlanReason::PressureEvict,
            epoch: 1,
            gross_evict_bytes: e_bytes * evict_ids.len() as u64,
            restore_bytes: 0,
            to_evict: evict_ids
                .iter()
                .map(|&expert| crate::family::mem::moe_evict::ExpertMigration {
                    layer: 0,
                    expert,
                    bytes: e_bytes,
                    marginal_decode_us_per_tok_x1000: 100,
                })
                .collect(),
            to_restore: Vec::new(),
            resulting_net_reclaimed_bytes: e_bytes * evict_ids.len() as u64,
            projected_decode_reload_us_per_tok: 1.0,
            projected_prefill_bytes_per_k_tok: 0,
        };

        // Under tight headroom (~64 KiB free after protected commitments), conventional FastD2d
        // MUST refuse before disruption, whereas VmmInPlaceCompact MUST admit and succeed with
        // near-zero temporary VRAM (only `slot_row_dev` = 128 B).
        let free_now = ctx.memory_info().expect("mem info").free as u64;
        let tight_protected = free_now.saturating_sub(64 * 1024);
        assert!(
            conv_store
                .assess_plan_feasibility(&ctx, &evict_plan, tight_protected, true)
                .is_err(),
            "conventional FastD2dCompact must refuse under 64 KiB tight headroom"
        );
        // Note: on first compaction, cold staging reserve (~3.4 MiB) + D2D_COMPACT_HEADROOM_BYTES
        // (64 MiB) = ~67.4 MiB is assessed against post-compaction free VRAM, whereas conventional
        // FastD2dCompact must FIRST hold the 6 MiB replacement bank + 64 MiB headroom (70 MiB)
        // before freeing anything. Give 65 MiB headroom (strictly below FastD2d's 70 MiB, while
        // VmmInPlaceCompact compacts in-place using only 128 B metadata, frees +6 MiB -> 71 MiB,
        // and clears the 67.4 MiB staging check!).
        let stage_plus_tight = free_now.saturating_sub(65 * 1024 * 1024);
        assert!(
            conv_store
                .assess_plan_feasibility(&ctx, &evict_plan, stage_plus_tight, true)
                .is_err(),
            "conventional FastD2dCompact (requiring 6 MiB bank + 64 MiB headroom = 70 MiB) must refuse at 65 MiB"
        );
        let feas_vmm = vmm_store
            .assess_plan_feasibility(&ctx, &evict_plan, stage_plus_tight, true)
            .expect("VmmInPlaceCompact must admit under 65 MiB headroom where FastD2d refused");
        assert!(
            feas_vmm.expected_net_vram_delta_bytes > 0,
            "expected positive net VRAM recovery, got {}",
            feas_vmm.expected_net_vram_delta_bytes
        );

        let heat = MoeHeatEpochTracker::new(
            MoeHeatGeometry::with_default_granule(1, n_experts, top_k, e_bytes, 10_880),
            MoeHeatConfig::default(),
        )
        .expect("heat");
        let (mig_c, err_c) = vmm_store
            .apply_plan_with_protected(&ctx, &stream, &heat, &evict_plan, stage_plus_tight)
            .expect("vmm compact");
        assert!(err_c.is_none(), "unexpected partial err: {err_c:?}");
        assert_eq!(mig_c.layers_changed, 1);
        assert_eq!(mig_c.evicted_delta, evict_ids.len());

        let va_after_compact = vmm_store.layer_va_bases(0).expect("va_after_compact");
        let gen_after_compact = vmm_store
            .layer_vmm_backing_generations(0)
            .expect("gen_after_compact");
        assert_eq!(
            va_after_compact, va_before,
            "VMM compaction must preserve stable VAs"
        );
        for w in 0..3 {
            assert!(
                gen_after_compact[w] > gen_before[w],
                "VMM unmap must bump backing_generation for stack {w}"
            );
        }
        let tel_compact = vmm_store.vmm_telemetry();
        assert_eq!(tel_compact.in_place_compacts, 1);
        assert_eq!(tel_compact.va_bases_stable_preserved, 1);
        assert!(
            tel_compact.mapped_physical_bytes < tel_init.mapped_physical_bytes,
            "in-place VMM shrink must reclaim real physical granules"
        );
        assert_eq!(
            tel_init.mapped_physical_bytes - tel_compact.mapped_physical_bytes,
            tel_compact.physical_bytes_reclaimed
        );
        assert!(
            tel_compact.peak_temporary_vram_bytes
                <= (n_experts * (size_of::<i32>() + size_of::<u64>())) as u64,
            "VMM in-place compaction must allocate zero replacement bank (peak={} B)",
            tel_compact.peak_temporary_vram_bytes
        );
        let compact_snap = ledger.snapshot();
        assert_eq!(
            compact_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            tel_compact.mapped_physical_bytes,
            "ResourceLedger must conserve exact physical bytes after VMM shrink"
        );

        // Verify 0-ULP forward parity on VMM-compacted bank for BOTH hot evacuated tail experts
        // and cold-staged evicted experts across n=1 and n=4!
        crate::test_parity::assert_bits_eq_finite(
            "VMM Compacted hot (evacuated tail) n=1 must match Full to 0 ULP",
            &run_fwd(&vmm_store, &names_hot, 1),
            &ref_hot_n1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "VMM Compacted hot (evacuated tail) n=4 must match Full to 0 ULP",
            &run_fwd(&vmm_store, &names_hot, 4),
            &ref_hot_n4,
        );
        crate::test_parity::assert_bits_eq_finite(
            "VMM Compacted cold n=1 must match Full to 0 ULP",
            &run_fwd(&vmm_store, &names_cold, 1),
            &ref_cold_n1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "VMM Compacted cold n=4 must match Full to 0 ULP",
            &run_fwd(&vmm_store, &names_cold, 4),
            &ref_cold_n4,
        );

        // Exercise active-reader fencing BEFORE full restoration: acquiring a reader on any
        // resident block must refuse migration fail-closed before touching VMM mappings.
        let restore_plan = EvictPlan {
            reason: EvictPlanReason::ForceRestoreAll,
            epoch: 2,
            gross_evict_bytes: 0,
            restore_bytes: e_bytes * evict_ids.len() as u64,
            to_evict: Vec::new(),
            to_restore: evict_ids
                .iter()
                .map(|&expert| crate::family::mem::moe_evict::ExpertMigration {
                    layer: 0,
                    expert,
                    bytes: e_bytes,
                    marginal_decode_us_per_tok_x1000: 100,
                })
                .collect(),
            resulting_net_reclaimed_bytes: 0,
            projected_decode_reload_us_per_tok: 0.0,
            projected_prefill_bytes_per_k_tok: 0,
        };
        if let LayerResidency::Compacted { block_table, .. } = &vmm_store.layers[0].residency {
            block_table
                .borrow_mut()
                .acquire_reader(0, 1)
                .expect("acquire reader");
        }
        assert!(
            matches!(
                vmm_store.assess_plan_feasibility(&ctx, &restore_plan, 0, false),
                Err(MigrationInfeasibility::ActiveReaders {
                    layer: 0,
                    readers: 1
                })
            ),
            "active reader fence must refuse VMM migration before disruption"
        );
        if let LayerResidency::Compacted { block_table, .. } = &vmm_store.layers[0].residency {
            block_table
                .borrow_mut()
                .release_reader(0)
                .expect("release reader");
        }

        // Restore Layer 0 back to Full via VmmInPlaceFull (in-place identity cycles + pinned H2D).
        let (mig_r, err_r) = vmm_store
            .apply_plan(&ctx, &stream, &heat, &restore_plan)
            .expect("vmm restore");
        assert!(err_r.is_none(), "unexpected restore partial err: {err_r:?}");
        assert_eq!(mig_r.layers_changed, 1);
        assert_eq!(mig_r.restored_delta, evict_ids.len());
        assert_eq!(vmm_store.full_layer_count(), 1);
        assert_eq!(vmm_store.staging_vram_bytes(), 0);

        let va_after_restore = vmm_store.layer_va_bases(0).expect("va_after_restore");
        let gen_after_restore = vmm_store
            .layer_vmm_backing_generations(0)
            .expect("gen_after_restore");
        assert_eq!(
            va_after_restore, va_before,
            "VMM full restore must keep identical stable VAs"
        );
        for w in 0..3 {
            assert!(
                gen_after_restore[w] > gen_after_compact[w],
                "VMM remap must bump backing_generation for stack {w}"
            );
        }
        let tel_restored = vmm_store.vmm_telemetry();
        assert_eq!(tel_restored.in_place_restores, 1);
        assert_eq!(tel_restored.va_bases_stable_preserved, 2);
        assert_eq!(
            tel_restored.mapped_physical_bytes, tel_init.mapped_physical_bytes,
            "VMM full restore must map exact initial physical bytes"
        );
        let restored_snap = ledger.snapshot();
        assert_eq!(
            restored_snap
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            tel_init.mapped_physical_bytes
        );

        crate::test_parity::assert_bits_eq_finite(
            "VMM Restored Full hot n=1 must match conventional to 0 ULP",
            &run_fwd(&vmm_store, &names_hot, 1),
            &ref_hot_n1,
        );
        crate::test_parity::assert_bits_eq_finite(
            "VMM Restored Full cold n=4 must match conventional to 0 ULP",
            &run_fwd(&vmm_store, &names_cold, 4),
            &ref_cold_n4,
        );

        drop(vmm_store);
        let dropped_snap = ledger.snapshot();
        let after_drop = dropped_snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(
            after_drop.backed_bytes, 0,
            "teardown must release all VMM physical bytes"
        );
        assert_eq!(
            after_drop.quarantined_bytes, 0,
            "clean teardown must leave 0 quarantined bytes"
        );

        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn c4_native_weight_vmm_dense_matvec_parity_and_copy_nonoverlapping_guards() {
        let test_name = "c4_native_weight_vmm_dense_matvec_parity_and_copy_nonoverlapping_guards";
        if !device_present(test_name) {
            return;
        }
        use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
        use crate::family::step::rows::NativeRow;

        let ctx = CudaContext::new().expect("cuda ctx");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            eprintln!("skipping {test_name}: VMM unsupported ({:?})", caps.refusal);
            return;
        }
        let stream = ctx.stream().expect("stream");
        let (rows, k) = (512usize, 512usize);
        let mut seed = 0xAC74_D3A5u64;
        let weight_bytes = random_q4k_weight(rows, k, &mut seed);
        let tensor = QuantTensor {
            name: "dense.test.weight",
            ty: GgufType::Q4K,
            n_rows: rows,
            k,
            source_len: weight_bytes.len(),
        };
        let mut read_conv = |off: usize, out: &mut [u8]| {
            out.copy_from_slice(&weight_bytes[off..off + out.len()]);
            Ok(())
        };
        let conv_w = ctx
            .upload_native(tensor, CHUNK_LIMIT, &mut read_conv)
            .expect("conv dense upload");

        let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 64 << 30));
        let owner = ledger.register_owner(ResourceOwnerKind::ExpertPool, "c4_dense_vmm_test");
        let hooks = ledger.device_vmm_hooks(owner, ResourceCategory::DenseWeights);
        let mut read_vmm = |off: usize, out: &mut [u8]| {
            out.copy_from_slice(&weight_bytes[off..off + out.len()]);
            Ok(())
        };
        let vmm_w = ctx
            .upload_native_vmm(tensor, CHUNK_LIMIT, hooks, &mut read_vmm)
            .expect("vmm dense upload");
        assert!(vmm_w.is_vmm());
        let dense_cat = ledger.snapshot().category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
        );
        assert_eq!(
            dense_cat.backed_bytes,
            vmm_w.vmm().unwrap().accounting().published_physical_bytes
        );

        let x_host: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin() * 0.25).collect();
        let x_dev = ctx.upload(&encode_f32s(&x_host)).expect("x");
        let scratch = ctx.allocate(q8(k, 1)).expect("scratch");
        let y_conv_exact = ctx.allocate(rows * 4).expect("y_ce");
        let y_vmm_exact = ctx.allocate(rows * 4).expect("y_ve");
        let y_conv_q8 = ctx.allocate(rows * 4).expect("y_cq");
        let y_vmm_q8 = ctx.allocate(rows * 4).expect("y_vq");

        NativeRow {
            weight: &conv_w,
            input: x_dev.range(0, k * 4).unwrap(),
            output: y_conv_exact.range(0, rows * 4).unwrap(),
        }
        .exact(&ctx, &stream)
        .expect("conv exact");
        NativeRow {
            weight: &vmm_w,
            input: x_dev.range(0, k * 4).unwrap(),
            output: y_vmm_exact.range(0, rows * 4).unwrap(),
        }
        .exact(&ctx, &stream)
        .expect("vmm exact");
        NativeRow {
            weight: &conv_w,
            input: x_dev.range(0, k * 4).unwrap(),
            output: y_conv_q8.range(0, rows * 4).unwrap(),
        }
        .quantized(&ctx, &stream, scratch.range(0, q8(k, 1)).unwrap())
        .expect("conv q8");
        NativeRow {
            weight: &vmm_w,
            input: x_dev.range(0, k * 4).unwrap(),
            output: y_vmm_q8.range(0, rows * 4).unwrap(),
        }
        .quantized(&ctx, &stream, scratch.range(0, q8(k, 1)).unwrap())
        .expect("vmm q8");
        stream.synchronize().expect("sync dense");

        let read_f32 = |buf: &DeviceBuffer| -> Vec<f32> {
            let mut raw = vec![0u8; rows * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        crate::test_parity::assert_bits_eq_finite(
            "VMM dense NativeRow::exact matches conventional to 0 ULP",
            &read_f32(&y_vmm_exact),
            &read_f32(&y_conv_exact),
        );
        crate::test_parity::assert_bits_eq_finite(
            "VMM dense NativeRow::quantized matches conventional to 0 ULP",
            &read_f32(&y_vmm_q8),
            &read_f32(&y_conv_q8),
        );

        // Whole-weight surrender and restore cycle: non-VMM refusal, lease
        // refusal, generation bump, idempotence, read-error rollback, and parity.
        let mut conv_w = conv_w;
        assert!(
            conv_w
                .surrender_vmm_backing(&ctx, &|| false)
                .unwrap_err()
                .describe()
                .contains("dense_vmm_not_backed")
        );
        let mut vmm_w = vmm_w;
        let va_before = vmm_w.vmm().unwrap().va_base();
        let gen_before = vmm_w.vmm().unwrap().backing_generation();
        let held_lease = vmm_w.acquire_active_vmm_lease().expect("active lease");
        assert!(vmm_w.surrender_vmm_backing(&ctx, &|| false).is_err());
        drop(held_lease);
        let freed = vmm_w
            .surrender_vmm_backing(&ctx, &|| false)
            .expect("surrender dense VMM");
        assert!(freed > 0 && !vmm_w.vmm_resident());
        assert_eq!(freed, dense_cat.backed_bytes);
        assert_eq!(vmm_w.surrender_vmm_backing(&ctx, &|| false).unwrap(), 0);
        assert!(vmm_w.vmm().unwrap().backing_generation() > gen_before);
        assert!(vmm_w.acquire_active_vmm_lease().is_err());
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
            0
        );
        let mut fail_read = |_off: usize, _out: &mut [u8]| Err(EngError::Checkpoint("io".into()));
        assert!(
            vmm_w
                .restore_vmm_backing(&ctx, CHUNK_LIMIT, &mut fail_read, &|| false)
                .is_err()
        );
        assert!(!vmm_w.vmm_resident());
        assert_eq!(vmm_w.vmm().unwrap().va_base(), va_before);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
            0
        );
        let mut ok_read = |off: usize, out: &mut [u8]| {
            out.copy_from_slice(&weight_bytes[off..off + out.len()]);
            Ok(())
        };
        let mapped = vmm_w
            .restore_vmm_backing(&ctx, CHUNK_LIMIT, &mut ok_read, &|| false)
            .expect("restore dense VMM");
        assert_eq!(mapped, freed);
        assert!(vmm_w.vmm_resident());
        assert_eq!(
            vmm_w
                .restore_vmm_backing(&ctx, CHUNK_LIMIT, &mut ok_read, &|| false)
                .unwrap(),
            0
        );
        assert_eq!(vmm_w.vmm().unwrap().va_base(), va_before);
        NativeRow {
            weight: &vmm_w,
            input: x_dev.range(0, k * 4).unwrap(),
            output: y_vmm_exact.range(0, rows * 4).unwrap(),
        }
        .exact(&ctx, &stream)
        .expect("restored vmm exact");
        stream.synchronize().expect("sync restored");
        crate::test_parity::assert_bits_eq_finite(
            "Restored VMM dense NativeRow::exact matches conventional to 0 ULP",
            &read_f32(&y_vmm_exact),
            &read_f32(&y_conv_exact),
        );

        // Verify `copy_device_nonoverlapping` refuses overlapping same-buffer ranges fail-closed
        // and succeeds bit-exact on disjoint same-buffer ranges under VMM leases.
        let vmm_buf = vmm_w.buffer();
        let lease = vmm_w.acquire_active_vmm_lease().expect("lease");
        let ov_src = vmm_buf.range_or_leased(lease.as_ref(), 0, 4096).unwrap();
        let ov_dst = vmm_buf.range_or_leased(lease.as_ref(), 2048, 4096).unwrap();
        assert!(
            ctx.copy_device_nonoverlapping(&stream, ov_src, ov_dst)
                .is_err(),
            "overlapping same-buffer copy must refuse fail-closed"
        );
        let ok_src = vmm_buf.range_or_leased(lease.as_ref(), 0, 4096).unwrap();
        let ok_dst = vmm_buf.range_or_leased(lease.as_ref(), 8192, 4096).unwrap();
        ctx.copy_device_nonoverlapping(&stream, ok_src, ok_dst)
            .expect("disjoint same-buffer VMM copy must succeed");
        vmm_w.finish_vmm_lease(&ctx, &stream, lease).expect("fence");
        stream.synchronize().expect("sync copy");
        let mut got = vec![0u8; 4096];
        vmm_buf.read_at(&stream, 8192, &mut got).expect("read back");
        assert_eq!(got, &weight_bytes[..4096]);

        drop(vmm_w);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
            0,
            "dropping VMM dense NativeWeight must release 100% of DenseWeights backing"
        );
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn c4_vmm_post_commit_error_commits_controller_without_split_brain() {
        let mk_mig = |layer: usize, expert: usize| crate::family::mem::moe_evict::ExpertMigration {
            layer,
            expert,
            bytes: 1_048_576,
            marginal_decode_us_per_tok_x1000: 100,
        };
        let plan = EvictPlan {
            reason: EvictPlanReason::PressureEvict,
            epoch: 1,
            gross_evict_bytes: 2 * 1_048_576,
            restore_bytes: 0,
            to_evict: vec![mk_mig(0, 1), mk_mig(1, 2)],
            to_restore: Vec::new(),
            resulting_net_reclaimed_bytes: 2 * 1_048_576,
            projected_decode_reload_us_per_tok: 1.0,
            projected_prefill_bytes_per_k_tok: 0,
        };

        // 1. Post-commit error (`Ok(Some(err))`) on layer 0 MUST commit layer 0 into
        //    `committed_evict` so controller matches committed residency, record `first_err`, and
        //    halt remaining layers (`stop == true`).
        let mut changed = 0usize;
        let mut committed_evict = Vec::new();
        let mut committed_restore = Vec::new();
        let mut first_err = None;
        let stop = apply_layer_migrate_outcome(
            Ok(Some(EngError::Backend {
                operation: "vmm_unmap",
                message: "simulated partial tail unmap failure".into(),
            })),
            0,
            &plan,
            &mut changed,
            &mut committed_evict,
            &mut committed_restore,
            &mut first_err,
        );
        assert!(stop, "post-commit error must halt remaining layers");
        assert_eq!(changed, 1, "committed layer must increment layers_changed");
        assert_eq!(
            committed_evict.len(),
            1,
            "post-commit error must record committed layer into controller commit list"
        );
        assert_eq!(committed_evict[0].layer, 0);
        assert!(first_err.is_some());

        // 2. Pre-commit error (`Err(err)`) on layer 1 MUST NOT commit layer 1.
        let mut changed2 = 0usize;
        let mut committed_evict2 = Vec::new();
        let mut committed_restore2 = Vec::new();
        let mut first_err2 = None;
        let stop2 = apply_layer_migrate_outcome(
            Err(EngError::MemoryPlan("pre-mutation OOM".into())),
            1,
            &plan,
            &mut changed2,
            &mut committed_evict2,
            &mut committed_restore2,
            &mut first_err2,
        );
        assert!(stop2, "pre-commit error must halt remaining layers");
        assert_eq!(changed2, 0);
        assert!(
            committed_evict2.is_empty(),
            "aborted pre-commit layer must never enter controller commit list"
        );
        assert!(first_err2.is_some());
    }

    #[test]
    fn c4_vmm_expert_store_graph_replay_arms_active_stream_fences() {
        let test_name = "c4_vmm_expert_store_graph_replay_arms_active_stream_fences";
        if !device_present(test_name) {
            return;
        }
        use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::recipe::{Forward, Layer};
        use crate::family::step::replay::Replay;
        use crate::family::step::scratch::OnDevice;
        use std::rc::Rc;

        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let caps = ctx.probe_vmm();
        if !caps.supported {
            eprintln!("skipping {test_name}: VMM unsupported ({:?})", caps.refusal);
            return;
        }
        let stream = ctx.stream().expect("stream");
        let (hidden, inter, n_experts, top_k) = (512usize, 512usize, 32usize, 4usize);
        let tmp = std::env::temp_dir().join(format!(
            "fifi_c4_vmm_graph_fence_{}.gguf",
            std::process::id()
        ));
        let mut seed = 0xC403_F3A5u64;
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            g,
        ));
        entries.push((
            "blk.0.ffn_up_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            u,
        ));
        entries.push((
            "blk.0.ffn_down_exps.weight".into(),
            vec![inter as u64, hidden as u64, n_experts as u64],
            12,
            d,
        ));
        let mut router_hot = vec![0.0f32; n_experts * hidden];
        for (e, w) in [(0usize, 3.2f32), (1, 3.0), (28, 2.9), (29, 2.7)] {
            router_hot[e * hidden..(e + 1) * hidden].fill(w / (hidden as f32).sqrt());
        }
        entries.push((
            "blk.0.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            encode_f32s(&router_hot),
        ));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims_v, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dims_v.len() as u32).to_le_bytes());
            for &dim in dims_v {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, raw_gguf).expect("write c4 graph gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let router_names = vec!["blk.0.ffn_gate_inp.weight".to_owned()];
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &router_names, &[], &[])
            .expect("routers");
        let mk_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".to_owned(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let names = mk_names();
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    stem: "blk.0.".into(),
                    norms: true,
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(mk_names()),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: false,
            ..MoeEvictConfig::default()
        };
        let ledger = VmmAdmission::cuda(&ctx, None).unwrap().ledger;
        let vmm_store = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            4,
            10_880,
            cfg,
            CompactedStoreOptions {
                raw_stage_pool: false,
                compacted_overlap: false,
                pinned_host_cache: false,
                vmm: VmmSwitchConfig::explicit_enabled(),
                vmm_ledger: Some(Arc::clone(&ledger)),
                initial_slots: None,
            },
        )
        .expect("vmm store");

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, 4).expect("moe scratch");
        let product_q8 = ctx
            .allocate(crate::family::step::rows::q8(hidden.max(inter), 4))
            .expect("pq8");
        let fixup = ctx.allocate(1024).expect("fixup");
        let x_host: Vec<f32> = (0..hidden)
            .map(|i| (((i * 29 + 5) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let x_f32_buf = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
        let x_q8_buf = ctx
            .allocate(crate::family::step::rows::q8(hidden, 1))
            .expect("x_q8");
        let out_eager = ctx.allocate(hidden * 4).expect("out eager");
        let out_graph = ctx.allocate(hidden * 4).expect("out graph");
        let io = StepIo {
            family: "c4-vmm-graph-test",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        CudaDev::quantize_rows(
            &io,
            x_f32_buf.range(0, hidden * 4).unwrap(),
            x_q8_buf
                .range(0, crate::family::step::rows::q8(hidden, 1))
                .unwrap(),
            hidden,
            1,
        )
        .expect("quantize");
        stream.synchronize().expect("sync quant");

        // Eager reference output.
        out_eager.zero_at(&stream, 0, hidden * 4).expect("zero");
        vmm_store
            .forward_routed(
                &io,
                0,
                &names,
                (dims, ffn::Join::Swiglu),
                &sc,
                None,
                Rows::both(&x_q8_buf, &x_f32_buf),
                1,
                &out_eager,
                false,
            )
            .expect("eager forward");
        stream.synchronize().expect("sync eager");
        let mut raw_eager = vec![0u8; hidden * 4];
        out_eager
            .read_at(&stream, 0, &mut raw_eager)
            .expect("read eager");
        let ref_vals: Vec<f32> = raw_eager
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        // Capture + replay via `Replay::run` (step 0 warms eager, step 1 captures & launches,
        // step 2 replays captured graph) and arm `record_vmm_graph_replay_fences` on every
        // recorded launch, verifying active stream fences on all 3 VMM stacks.
        let mut replay = Replay::<()>::default();
        for step in 0..3 {
            out_graph.zero_at(&stream, 0, hidden * 4).expect("zero");
            replay
                .run(&ctx, &stream, || {
                    vmm_store.forward_routed(
                        &io,
                        0,
                        &names,
                        (dims, ffn::Join::Swiglu),
                        &sc,
                        None,
                        Rows::both(&x_q8_buf, &x_f32_buf),
                        1,
                        &out_graph,
                        false,
                    )
                })
                .expect("replay step");
            if replay.recorded() {
                vmm_store
                    .record_vmm_graph_replay_fences(&ctx, &stream)
                    .expect("record graph replay fences");
                let fences = vmm_store
                    .layer_vmm_pending_fences(0)
                    .expect("layer 0 VMM stacks");
                assert!(
                    fences.iter().all(|&f| f >= 1),
                    "step {step}: captured/replayed CUDA Graph MUST arm >=1 stream fence on all 3 VMM stacks, got {fences:?}"
                );
            }
        }
        assert!(replay.recorded(), "Replay must have captured a CUDA graph");
        let mut raw_graph = vec![0u8; hidden * 4];
        out_graph
            .read_at(&stream, 0, &mut raw_graph)
            .expect("read graph");
        let got_vals: Vec<f32> = raw_graph
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        crate::test_parity::assert_bits_eq_finite(
            "VMM expert store CUDA Graph replay matches eager to 0 ULP",
            &got_vals,
            &ref_vals,
        );

        // Replay once more and intentionally drop `replay` + `vmm_store` WITHOUT a preceding
        // `stream.synchronize()` to verify `DeviceVmmBuffer::drop` drains active graph replay
        // fences safely before `cuMemUnmap`/`cuMemRelease` (validated under 4/4 compute-sanitizer).
        replay
            .run(&ctx, &stream, || {
                vmm_store.forward_routed(
                    &io,
                    0,
                    &names,
                    (dims, ffn::Join::Swiglu),
                    &sc,
                    None,
                    Rows::both(&x_q8_buf, &x_f32_buf),
                    1,
                    &out_graph,
                    false,
                )
            })
            .expect("final async graph replay");
        vmm_store
            .record_vmm_graph_replay_fences(&ctx, &stream)
            .expect("final graph replay fences");
        drop(replay);
        drop(vmm_store);
        let after_drop = ledger.snapshot().category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(after_drop.backed_bytes, 0);
        assert_eq!(after_drop.quarantined_bytes, 0);
        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn admit_and_resize_host_staging_buf_enforces_transient_peak_ledger_reserve_and_rollback() {
        let buf = RefCell::new(vec![0u8; 1_000_000]);
        let cap_cell = Cell::new(buf.borrow().capacity() as u64);
        // Tight host RAM capacity (16 MiB) so we can also exercise ResourceLedger concurrent-KV
        // contention refusal + zero-leak rollback.
        let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 16 << 20));
        let owner = ledger.register_owner(
            ResourceOwnerKind::ExpertPool,
            "compacted_expert_store_overlay",
        );
        let kv_owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, "kv_peer_staging");

        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n";
        // Covers net growth (100_000 B) only, NOT transient reallocation peak (1_100_000 B).
        let net_only = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 512 * 1024),
        )
        .expect("net-only facts");
        let peak_ample = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 1_200_000),
        )
        .expect("peak-ample facts");

        // 1. Transient-peak refusal against HostFacts leaves buffer, cell, and ledger unchanged
        // with zero leaked reservations.
        for label in [
            "expert_store pre-stage host buffer",
            "expert_store sync-fill host buffer",
        ] {
            let mut b = buf.borrow_mut();
            let err = CompactedExpertStore::admit_and_resize_host_staging_buf(
                &mut b,
                &cap_cell,
                1_100_000,
                &net_only,
                Some((&ledger, owner)),
                label,
            )
            .expect_err("headroom below transient peak N must fail closed");
            assert!(matches!(err, EngError::MemoryPlan(_)));
            assert_eq!(b.capacity(), 1_000_000);
            assert_eq!(cap_cell.get(), 1_000_000);
            assert_eq!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .outstanding_credits,
                0
            );
        }

        // 2. Concurrent KV staging consuming host RAM causes ResourceLedger peak refusal cleanly.
        let kv_res = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                (16 << 20) - 512 * 1024,
            )
            .expect("kv reserve");
        {
            let mut b = buf.borrow_mut();
            let err = CompactedExpertStore::admit_and_resize_host_staging_buf(
                &mut b,
                &cap_cell,
                1_100_000,
                &peak_ample,
                Some((&ledger, owner)),
                "expert_store pre-stage host buffer",
            )
            .expect_err("ResourceLedger host overcommit must fail closed");
            assert!(matches!(err, EngError::MemoryPlan(_)));
            assert_eq!(b.capacity(), 1_000_000);
            assert_eq!(cap_cell.get(), 1_000_000);
        }
        drop(kv_res);

        // 3. Admitted transient-peak growth succeeds, settles its transient reservation back to 0,
        // and keeps actual capacity visible in `cap_cell` even while `buf` is mutably borrowed.
        {
            let mut b = buf.borrow_mut();
            let grew = CompactedExpertStore::admit_and_resize_host_staging_buf(
                &mut b,
                &cap_cell,
                1_100_000,
                &peak_ample,
                Some((&ledger, owner)),
                "expert_store sync-fill host buffer",
            )
            .expect("ample HostFacts + ResourceLedger must admit transient peak");
            assert!(grew);
            let new_cap = b.capacity() as u64;
            assert!(new_cap >= 1_100_000 && new_cap <= peak_ample.payload_spare());
            assert_eq!(cap_cell.get(), new_cap);
            assert!(
                buf.try_borrow().is_err(),
                "buffer intentionally held borrowed"
            );
            assert_eq!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .outstanding_credits,
                0,
                "transient peak reservation must be settled after swap"
            );
            ledger.record_expert_residency_for_owner(
                Some(owner),
                ExpertResidencyLedgerInput {
                    logical_expert_bytes: 0,
                    occupancy: LayerOccupancySnapshot::default(),
                    device_staging_bytes: 0,
                    device_staging_reclaimable_bytes: 0,
                    host_pinned_expert_bytes: 0,
                    host_pinned_staging_bytes: 0,
                    host_pageable_staging_bytes: cap_cell.get(),
                    transient_migration_bytes: 0,
                    adopt_preallocated: false,
                },
            );
        }
        let final_stage = ledger.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(final_stage.backed_bytes, cap_cell.get());
        assert_eq!(final_stage.outstanding_credits, 0);
        ledger.remove_owner_overlay(owner);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers,
                )
                .backed_bytes,
            0
        );
    }

    #[test]
    fn admit_and_resize_host_staging_buf_with_host_ledger_fails_closed_on_stage_error() {
        use crate::family::mem::HostLedger;
        use std::cell::{Cell, RefCell};

        let dir = tempfile::tempdir().expect("tempdir");
        let ledger_dir = dir.path().join("ledger");
        let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 16 << 20));
        let owner = ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert_host_ledger_test");
        let buf = RefCell::new(vec![0xABu8; 1_000_000]);
        let cap_cell = Cell::new(buf.borrow().capacity() as u64);
        assert_eq!(cap_cell.get(), 1_000_000);

        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n";
        // Covers transient peak 1_100_000 B ONCE (not twice).
        let single_peak = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 1_200_000),
        )
        .expect("single-peak facts");

        HostLedger::with_test_ledger(&ledger_dir, || {
            // Forced stage publication failure leaves buffer, capacity cell, ResourceLedger, and
            // HostLedger completely unchanged.
            let err = HostLedger::with_test_stage_publish_failure(|| {
                let mut b = buf.borrow_mut();
                CompactedExpertStore::admit_and_resize_host_staging_buf(
                    &mut b,
                    &cap_cell,
                    1_100_000,
                    &single_peak,
                    Some((&ledger, owner)),
                    "expert_store host-ledger publish fail",
                )
            })
            .expect_err("forced stage publication failure must fail closed");
            assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
            assert_eq!(buf.borrow().capacity(), 1_000_000);
            assert_eq!(cap_cell.get(), 1_000_000);
            assert_eq!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .outstanding_credits,
                0
            );
            assert_eq!(
                HostLedger::try_others_promised_bytes().expect("clean ledger"),
                0
            );

            // Without failure injection, growth succeeds at single-peak headroom (proving own stage
            // is excluded from own re-check), updates `cap_cell`, settles `ResourceLedger`
            // outstanding credits, and removes the `HostLedger` stage entry.
            let grew = {
                let mut b = buf.borrow_mut();
                CompactedExpertStore::admit_and_resize_host_staging_buf(
                    &mut b,
                    &cap_cell,
                    1_100_000,
                    &single_peak,
                    Some((&ledger, owner)),
                    "expert_store host-ledger single peak",
                )
                .expect("growth must succeed when spare covers peak once")
            };
            assert!(grew);
            let new_cap = buf.borrow().capacity() as u64;
            assert!((1_100_000..=1_200_000).contains(&new_cap));
            assert_eq!(cap_cell.get(), new_cap);
            assert_eq!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .outstanding_credits,
                0
            );
            assert_eq!(
                HostLedger::try_others_promised_bytes().expect("stage withdrawn"),
                0
            );
        });
    }

    #[test]
    fn transfer_host_buf_admission_guards_actual_pre_stage_and_sync_fill_paths_on_cuda() {
        let test_name =
            "transfer_host_buf_admission_guards_actual_pre_stage_and_sync_fill_paths_on_cuda";
        if !device_present(test_name) {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_r3_1_prod_staging_guards_{}.gguf",
            std::process::id()
        ));
        let (layers, n_experts, hidden, inter, top_k) =
            (1usize, 16usize, 512usize, 512usize, 4usize);
        write_synthetic_moe_gguf(&tmp, layers, n_experts, hidden, inter);
        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(Names {
                router: "blk.0.ffn_gate_inp.weight".into(),
                rule: moe::Router::SoftmaxOnly,
                stacks: [
                    "blk.0.ffn_gate_exps.weight".into(),
                    "blk.0.ffn_up_exps.weight".into(),
                    "blk.0.ffn_down_exps.weight".into(),
                ],
                shared: [String::new(), String::new(), String::new()],
            }),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n";

        // Part A: Exercise the ACTUAL synchronous `fill_bank_slot_from_file` path reached via
        // `upload_bank_slots(..., staged_bytes = None)` under `async_cold_staging = false`
        // (same semantics as `FIFI_MOE_EVICT_ASYNC_STAGE=0`).
        {
            let cfg_sync = MoeEvictConfig {
                enabled: true,
                policy: MoeEvictPolicy::CostAware,
                async_cold_staging: false,
                min_epochs_before_evict: 1,
                min_evict_dwell_epochs: 0,
                min_resident_dwell_epochs: 0,
                max_evict_pct: 50,
                ..MoeEvictConfig::default()
            };
            let store = CompactedExpertStore::from_gguf(
                &ctx,
                Arc::clone(&gguf),
                Some(&tmp),
                &model_layers,
                dims,
                4,
                4096,
                cfg_sync,
            )
            .expect("sync store");
            let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 32 << 30));
            let kv_owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, "kv_concurrent");
            let kv_res = ledger
                .try_reserve(
                    kv_owner,
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers,
                    8 << 20,
                )
                .expect("kv reserve");
            store.bind_resource_ledger(&ledger, true);
            let expert_bytes = store.layers[0].expert_bytes();
            let bank = ExpertBank::new(&ctx, store.layers[0].geometry, 4).expect("bank");

            // Pre-seed half an expert so `N - C` fits, but transient peak `N` does NOT fit.
            let half = (expert_bytes as usize) / 2;
            {
                let mut b = store.transfer_host_buf.borrow_mut();
                *b = vec![0u8; half];
                store
                    .transfer_host_buf_capacity_bytes
                    .set(b.capacity() as u64);
            }
            store.sync_resource_ledger(false);
            let cap_before = store.transfer_host_buf.borrow().capacity();
            let stage_before = ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers,
                )
                .backed_bytes;

            let net_only = HostFacts::from_meminfo(
                "test",
                meminfo,
                Some(crate::family::mem::HOST_MARGIN_BYTES + expert_bytes - 4096),
            )
            .expect("net-only facts");
            *store.test_host_facts.borrow_mut() = Some(net_only);
            let err = store
                .upload_bank_slots(&ctx, &stream, &store.layers[0], &bank, &[(0, 0)], None)
                .expect_err(
                    "sync fill_bank_slot_from_file must fail closed below transient peak N",
                );
            assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
            assert_eq!(store.transfer_host_buf.borrow().capacity(), cap_before);
            assert_eq!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .backed_bytes,
                stage_before
            );

            // Ample transient-peak headroom admits actual sync fill and publishes to ResourceLedger.
            let peak_ample = HostFacts::from_meminfo(
                "test",
                meminfo,
                Some(crate::family::mem::HOST_MARGIN_BYTES + expert_bytes + (2 << 20)),
            )
            .expect("peak-ample facts");
            *store.test_host_facts.borrow_mut() = Some(peak_ample);
            let (bytes_copied, _us) = store
                .upload_bank_slots(&ctx, &stream, &store.layers[0], &bank, &[(0, 0)], None)
                .expect("sync fill_bank_slot_from_file must succeed under transient-peak headroom");
            assert_eq!(bytes_copied, expert_bytes);
            let cap_after = store.transfer_host_buf.borrow().capacity() as u64;
            assert!(cap_after >= expert_bytes);
            assert_eq!(store.transfer_host_buf_capacity_bytes.get(), cap_after);
            assert!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .backed_bytes
                    >= cap_after
            );

            // Destruction removes only the store's ExpertPool overlay, preserving concurrent KV.
            drop(store);
            let post_drop = ledger.snapshot().category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
            );
            assert_eq!(post_drop.backed_bytes, 0);
            assert_eq!(post_drop.outstanding_credits, 8 << 20);
            drop(kv_res);
        }

        // Part B: Exercise the ACTUAL `maybe_rebalance_in_place` (`pre_stage`) path.
        {
            let cfg_async = MoeEvictConfig {
                enabled: true,
                policy: MoeEvictPolicy::CostAware,
                async_cold_staging: true,
                decode_reload_budget_us_per_token: 50_000.0,
                prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
                max_evict_pct: 50,
                min_epochs_before_evict: 1,
                min_evict_dwell_epochs: 0,
                min_resident_dwell_epochs: 0,
                min_swap_dwell_epochs: 0,
                swap_min_epoch_interval: 1,
                swap_hysteresis_ratio: 1.01,
                swap_payback_epochs: 1.0,
                max_swaps_per_layer_per_epoch: 4,
                staging_reserve_bytes: 64 << 10,
                ..MoeEvictConfig::default()
            };
            let mut store = CompactedExpertStore::from_gguf(
                &ctx,
                Arc::clone(&gguf),
                Some(&tmp),
                &model_layers,
                dims,
                4,
                4096,
                cfg_async,
            )
            .expect("async store");
            let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 32 << 30));
            store.bind_resource_ledger(&ledger, true);
            let expert_bytes = store.layers[0].expert_bytes();
            let geom = MoeHeatGeometry {
                layers,
                routed_visits_per_token: layers,
                experts_per_layer: n_experts,
                top_k,
                expert_bytes,
                kv_bytes_per_cell: 4096,
                cell_granule: 1024,
            };
            let mut heat = MoeHeatEpochTracker::new(geom, Default::default()).expect("heat");
            // Epoch 1: experts 0..12 hot, 12..16 cold -> compact layer 0 to evict 12..16.
            let zeros = vec![0u32; n_experts];
            let mut counts = vec![0u32; n_experts];
            for c in counts.iter_mut().take(12) {
                *c = 200;
            }
            heat.ingest_epoch_deltas(&counts, &zeros);
            let plan = store.controller.borrow_mut().plan(
                &heat,
                MemoryPressureDemand {
                    deficit_bytes: 32 << 20,
                    ..Default::default()
                },
            );
            assert!(
                !plan.to_evict.is_empty(),
                "must compact at least one expert"
            );
            let (_mig, perr) = store
                .apply_plan(&ctx, &stream, &heat, &plan)
                .expect("compact layer");
            assert!(perr.is_none());
            assert!(store.any_compacted());

            // Pre-seed half an expert so net increase fits while transient peak `>= expert_bytes`
            // does NOT fit.
            {
                let mut b = store.transfer_host_buf.borrow_mut();
                *b = vec![0u8; (expert_bytes as usize) / 2];
                store
                    .transfer_host_buf_capacity_bytes
                    .set(b.capacity() as u64);
            }
            store.sync_resource_ledger(false);
            let cap_before = store.transfer_host_buf.borrow().capacity();

            // Epoch 2-3: invert heat so evicted experts [12..16) become hot and trigger in-place swap.
            let mut hot_evicted = vec![0u32; n_experts];
            hot_evicted[12..n_experts].fill(5_000);
            for _ in 0..3 {
                heat.ingest_epoch_deltas(&hot_evicted, &zeros);
            }

            let net_only = HostFacts::from_meminfo(
                "test",
                meminfo,
                Some(crate::family::mem::HOST_MARGIN_BYTES + expert_bytes - 4096),
            )
            .expect("net-only facts");
            *store.test_host_facts.borrow_mut() = Some(net_only);
            let err = store
                .maybe_rebalance_in_place(&ctx, &stream, &heat, false, 0)
                .expect_err("pre_stage must fail closed when headroom is below transient peak N");
            assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
            assert_eq!(store.transfer_host_buf.borrow().capacity(), cap_before);

            // Epoch 3 with ample transient-peak headroom: actual pre_stage succeeds and publishes
            // retained capacity to ResourceLedger.
            heat.ingest_epoch_deltas(&hot_evicted, &zeros);
            let peak_ample = HostFacts::from_meminfo(
                "test",
                meminfo,
                Some(crate::family::mem::HOST_MARGIN_BYTES + expert_bytes * 8 + (4 << 20)),
            )
            .expect("peak-ample facts");
            *store.test_host_facts.borrow_mut() = Some(peak_ample);
            let swapped = store
                .maybe_rebalance_in_place(&ctx, &stream, &heat, false, 0)
                .expect("pre_stage must succeed under transient-peak headroom");
            assert!(swapped > 0, "expected at least one in-place rebalance swap");
            let cap_after = store.transfer_host_buf.borrow().capacity() as u64;
            assert!(cap_after >= expert_bytes);
            assert_eq!(store.transfer_host_buf_capacity_bytes.get(), cap_after);
            assert!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .backed_bytes
                    >= cap_after
            );
            drop(store);
            assert_eq!(
                ledger
                    .snapshot()
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .backed_bytes,
                0
            );
        }

        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn open_shard_regions_maps_single_and_split_ggufs() {
        use crate::weights::gguf_experts::test_support::{LIMITS, kv_u16, write};
        let dir = tempfile::tempdir().expect("tempdir");
        let single_path = dir.path().join("single.gguf");
        write(&single_path, &[], &[]);
        let single_gguf =
            GgufWeights::open_any_type(&single_path, LIMITS, None).expect("open single");
        let single = open_shard_regions(&single_gguf, Some(&single_path));
        let single_reg = single.single.expect("single-file mapping");
        assert_eq!(single.shards.len(), 1);
        assert!(Arc::ptr_eq(&single_reg, &single.shards[0]));

        let first = dir.path().join("split-00001-of-00002.gguf");
        let second = dir.path().join("split-00002-of-00002.gguf");
        for (no, path) in [(0u16, &first), (1u16, &second)] {
            write(
                path,
                &[
                    kv_u16("split.no", no),
                    kv_u16("split.count", 2),
                    kv_u16("split.tensors.count", 0),
                ],
                &[],
            );
        }
        let split_gguf = GgufWeights::open_any_type(&first, LIMITS, None).expect("open split");
        assert!(split_gguf.is_split());
        let first_bytes = std::fs::read(&first).expect("read shard 1");
        let second_bytes = std::fs::read(&second).expect("read shard 2");
        let split = open_shard_regions(&split_gguf, Some(&second));
        assert!(
            split.single.is_none(),
            "mapped_slice stays single-file only"
        );
        assert_eq!(split.shards.len(), 2);
        assert_eq!(split.shards[0].bytes(), first_bytes.as_slice());
        assert_eq!(split.shards[1].bytes(), second_bytes.as_slice());
        drop(split);

        let no_path = open_shard_regions(&split_gguf, None);
        assert!(no_path.single.is_none());
        assert!(no_path.shards.is_empty());

        // Truncate shard 2 after dropping live mappings to confirm any shard error drops all partial mappings.
        let shard2 = &split_gguf.paths()[1];
        let orig_len = split_gguf.shard_lens()[1];
        std::fs::OpenOptions::new()
            .write(true)
            .open(shard2)
            .expect("open shard2")
            .set_len(orig_len - 1)
            .expect("truncate shard2");
        let bad = open_shard_regions(&split_gguf, Some(&first));
        assert!(bad.single.is_none());
        assert!(bad.shards.is_empty());
    }

    #[test]
    fn shared_cost_guards_cover_default_async_and_sync_upload_and_rebalance_paths_on_cuda() {
        use crate::family::step::recipe::{Forward, Layer};
        use std::rc::Rc;

        let test_name = "family::step::expert_store::tests::shared_cost_guards_cover_default_async_and_sync_upload_and_rebalance_paths_on_cuda";
        if !device_present(test_name) {
            return;
        }
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let hidden = 256usize;
        let inter = 256usize;
        let n_experts = 16usize;
        let top_k = 2usize;
        let tmp = std::env::temp_dir().join(format!(
            "fifi_r32_shared_cost_guards_{}.gguf",
            std::process::id()
        ));
        write_synthetic_moe_gguf(&tmp, 1, n_experts, hidden, inter);
        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(Names {
                router: String::new(),
                rule: moe::Router::SoftmaxOnly,
                stacks: [
                    "blk.0.ffn_gate_exps.weight".into(),
                    "blk.0.ffn_up_exps.weight".into(),
                    "blk.0.ffn_down_exps.weight".into(),
                ],
                shared: [String::new(), String::new(), String::new()],
            }),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::CostAware,
            decode_reload_budget_us_per_token: 2_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            min_swap_dwell_epochs: 1,
            swap_min_epoch_interval: 1,
            swap_hysteresis_ratio: 1.5,
            swap_payback_epochs: 4.0,
            max_swaps_per_layer_per_epoch: 2,
            staging_reserve_bytes: 64 << 10,
            use_mailbox: false,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            8,
            10_880,
            cfg,
        )
        .expect("store");
        let shared = SharedResourceCost::shared(
            crate::family::mem::resource_cost::HardwareClass::DiscreteCuda,
        );
        store.attach_shared_cost(Arc::clone(&shared));

        let bank = ExpertBank::new(&ctx, store.layers[0].geometry, 4).expect("bank");
        let uploads = [(0usize, 0usize), (1usize, 1usize)];

        // 1. Negative control: solo default async upload_bank_slots records ZERO contention events.
        store.async_cold_staging = true;
        let _ = store
            .upload_bank_slots(&ctx, &stream, &store.layers[0], &bank, &uploads, None)
            .expect("solo async upload");
        let solo_snap = shared.snapshot_telemetry();
        assert_eq!(solo_snap.pcie_contention_events, 0);
        assert_eq!(solo_snap.nvme_contention_events, 0);
        assert_eq!(solo_snap.in_flight_pcie_h2d, 0);
        assert_eq!(solo_snap.in_flight_nvme_read, 0);

        // 2. Default async upload_bank_slots (`async_cold_staging=true`) with concurrent shared
        //    NvmeRead + HostToDevicePcie transfers MUST report contention on both channels.
        {
            let before = shared.snapshot_telemetry();
            let _kv_nvme = shared.begin_transfer(TransferChannel::NvmeRead);
            let _kv_pcie = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            let _ = store
                .upload_bank_slots(&ctx, &stream, &store.layers[0], &bank, &uploads, None)
                .expect("contended async upload");
            let after = shared.snapshot_telemetry();
            assert!(
                after.pcie_contention_events > before.pcie_contention_events,
                "default async upload_bank_slots must hold PCIe H2D guard"
            );
            assert!(
                after.nvme_contention_events > before.nvme_contention_events,
                "default async upload_bank_slots must hold NVMe read guard"
            );
        }

        // 3. Sync fallback upload_bank_slots (`FIFI_MOE_EVICT_ASYNC_STAGE=0`) MUST also report
        //    contention on both channels.
        store.async_cold_staging = false;
        {
            let before = shared.snapshot_telemetry();
            let _kv_nvme = shared.begin_transfer(TransferChannel::NvmeRead);
            let _kv_pcie = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            let _ = store
                .upload_bank_slots(&ctx, &stream, &store.layers[0], &bank, &uploads, None)
                .expect("contended sync upload");
            let after = shared.snapshot_telemetry();
            assert!(
                after.pcie_contention_events > before.pcie_contention_events,
                "sync upload_bank_slots fallback must hold PCIe H2D guard"
            );
            assert!(
                after.nvme_contention_events > before.nvme_contention_events,
                "sync upload_bank_slots fallback must hold NVMe read guard"
            );
        }
        drop(bank);

        // 4. Compact layer 0 so `maybe_rebalance_in_place` executes real in-place swaps on BOTH
        //    the default async `copy_stream` path AND the synchronous fallback path.
        let geom = MoeHeatGeometry {
            layers: 1,
            routed_visits_per_token: 1,
            experts_per_layer: n_experts,
            top_k,
            expert_bytes: store.layers[0].expert_bytes(),
            kv_bytes_per_cell: 10_880,
            cell_granule: 1024,
        };
        let mut heat =
            MoeHeatEpochTracker::new(geom, crate::family::mem::moe_heat::MoeHeatConfig::default())
                .expect("heat");
        let mut init_dec = vec![0u32; n_experts];
        init_dec[..12].fill(1_000);
        let zeros = vec![0u32; n_experts];
        for _ in 0..3 {
            heat.ingest_epoch_deltas(&init_dec, &zeros);
        }
        let plan = store.controller.borrow_mut().plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 32 << 20,
                ..Default::default()
            },
        );
        assert!(!plan.to_evict.is_empty(), "must evict cold experts");
        let (_mig, perr) = store
            .apply_plan(&ctx, &stream, &heat, &plan)
            .expect("apply_plan");
        assert!(perr.is_none());

        // Shift heat so evicted experts [12..16) become hot and trigger in-place swaps.
        let mut hot_evicted = vec![0u32; n_experts];
        hot_evicted[12..n_experts].fill(5_000);

        // 4a. Default async `maybe_rebalance_in_place` (`async_cold_staging=true`).
        store.async_cold_staging = true;
        {
            let before = shared.snapshot_telemetry();
            let _kv_nvme = shared.begin_transfer(TransferChannel::NvmeRead);
            let _kv_pcie = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            let mut swapped = 0usize;
            for _ in 0..6 {
                heat.ingest_epoch_deltas(&hot_evicted, &zeros);
                swapped += store
                    .maybe_rebalance_in_place(&ctx, &stream, &heat, false, 512)
                    .expect("async rebalance");
                if swapped > 0 {
                    break;
                }
            }
            assert!(
                swapped > 0,
                "async maybe_rebalance_in_place must perform >=1 swap"
            );
            let after = shared.snapshot_telemetry();
            assert!(
                after.nvme_contention_events > before.nvme_contention_events,
                "async maybe_rebalance_in_place must hold NVMe read guard during pre_stage"
            );
            assert!(
                after.pcie_contention_events > before.pcie_contention_events,
                "async maybe_rebalance_in_place must hold PCIe H2D guard during copy_stream enqueue"
            );
        }
        // Completion-bound lifetime check for async `maybe_rebalance_in_place`: right after return
        // (with zero host sync on the happy path), the `RingSlot`-owned H2D flight guard MUST
        // still be active so concurrent restores observe contention until retirement/drain.
        {
            let post_return = shared.snapshot_telemetry();
            assert!(
                post_return.in_flight_pcie_h2d >= 1,
                "async maybe_rebalance_in_place flight guard must persist after return until completion/retire (got {})",
                post_return.in_flight_pcie_h2d
            );
            let before_c = post_return.pcie_contention_events;
            let _peer_restore = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            assert!(
                shared.snapshot_telemetry().pcie_contention_events > before_c,
                "peer transfer started after async rebalance return must observe live PCIe contention"
            );
        }
        if let Some(cs) = store.copy_stream.borrow().as_ref() {
            cs.synchronize().expect("sync copy_stream");
        }
        store.harvest_stage_timings();
        assert_eq!(
            shared.snapshot_telemetry().in_flight_pcie_h2d,
            0,
            "non-blocking retirement after copy_stream completion must clear async rebalance flights"
        );

        // 4b. Sync fallback `maybe_rebalance_in_place` (`async_cold_staging=false`).
        store.async_cold_staging = false;
        let mut flip_heat = vec![0u32; n_experts];
        flip_heat[..12].fill(20_000);
        {
            let before = shared.snapshot_telemetry();
            let _kv_nvme = shared.begin_transfer(TransferChannel::NvmeRead);
            let _kv_pcie = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            let mut swapped = 0usize;
            for _ in 0..8 {
                heat.ingest_epoch_deltas(&flip_heat, &zeros);
                swapped += store
                    .maybe_rebalance_in_place(&ctx, &stream, &heat, false, 512)
                    .expect("sync rebalance");
                if swapped > 0 {
                    break;
                }
            }
            assert!(
                swapped > 0,
                "sync maybe_rebalance_in_place must perform >=1 swap"
            );
            let after = shared.snapshot_telemetry();
            assert!(
                after.nvme_contention_events > before.nvme_contention_events,
                "sync maybe_rebalance_in_place must hold NVMe read guard during pre_stage"
            );
            assert!(
                after.pcie_contention_events > before.pcie_contention_events,
                "sync maybe_rebalance_in_place must hold PCIe H2D guard during sync H2D copies"
            );
        }

        // 5. Direct completion-bound lifetime verification for `ColdStageBank::stage_into(..., false)`
        //    (default async cold-stage refill) including drain and drop/unwind cleanup.
        let copy_stream = ctx.stream().expect("copy_stream");
        {
            let mut cold =
                ColdStageBank::new(&ctx, store.layers[0].geometry, 4).expect("cold stage bank");
            let staged = cold
                .stage_into(
                    &ctx,
                    &copy_stream,
                    0,
                    0,
                    &store.layers[0],
                    &[0, 1],
                    &[0, 1, 2],
                    &store.gguf,
                    store.region.as_ref(),
                    Some(&shared),
                    None,
                    &CassetteOverrideMap::new(),
                    false,
                )
                .expect("async cold stage_into");
            assert!(staged.bytes > 0);
            let after_enqueue = shared.snapshot_telemetry();
            assert!(
                after_enqueue.in_flight_pcie_h2d >= 1,
                "ColdStageBank async stage_into must keep in_flight_pcie_h2d > 0 after return"
            );
            let before_c = after_enqueue.pcie_contention_events;
            let _peer = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            assert!(
                shared.snapshot_telemetry().pcie_contention_events > before_c,
                "peer transfer after ColdStageBank async return must observe PCIe contention"
            );
            drop(_peer);
            let _ = cold.drain(&copy_stream);
            assert_eq!(
                shared.snapshot_telemetry().in_flight_pcie_h2d,
                0,
                "ColdStageBank::drain must release all completion-bound flights"
            );

            // Drop/unwind without drain releases pending RingSlot guards with zero leak.
            let _ = cold
                .stage_into(
                    &ctx,
                    &copy_stream,
                    1,
                    0,
                    &store.layers[0],
                    &[2, 3],
                    &[0, 1, 2],
                    &store.gguf,
                    store.region.as_ref(),
                    Some(&shared),
                    None,
                    &CassetteOverrideMap::new(),
                    false,
                )
                .expect("second async cold stage_into");
            assert!(shared.snapshot_telemetry().in_flight_pcie_h2d >= 1);
            copy_stream.synchronize().expect("sync before drop");
            drop(cold);
            assert_eq!(
                shared.snapshot_telemetry().in_flight_pcie_h2d,
                0,
                "dropping ColdStageBank must release all pending flight guards"
            );
        }

        // 6. Direct completion-bound lifetime verification for `RawStagePool::stage_into(..., false)`
        //    including drain and drop/unwind cleanup.
        {
            let raw_plan = store.build_raw_stage_pool_plan().expect("raw stage plan");
            let mut raw = RawStagePool::new(&ctx, &copy_stream, raw_plan).expect("raw stage pool");
            let staged = raw
                .stage_into(
                    &ctx,
                    &copy_stream,
                    0,
                    0,
                    &store.layers[0],
                    &[0, 1],
                    &[0, 1, 2],
                    &store.gguf,
                    store.region.as_ref(),
                    Some(&shared),
                    None,
                    &CassetteOverrideMap::new(),
                    false,
                )
                .expect("async raw stage_into");
            assert!(staged.bytes > 0);
            let after_enqueue = shared.snapshot_telemetry();
            assert!(
                after_enqueue.in_flight_pcie_h2d >= 1,
                "RawStagePool async stage_into must keep in_flight_pcie_h2d > 0 after return"
            );
            let before_c = after_enqueue.pcie_contention_events;
            let _peer = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            assert!(
                shared.snapshot_telemetry().pcie_contention_events > before_c,
                "peer transfer after RawStagePool async return must observe PCIe contention"
            );
            drop(_peer);
            let _ = raw.drain(&copy_stream);
            assert_eq!(
                shared.snapshot_telemetry().in_flight_pcie_h2d,
                0,
                "RawStagePool::drain must release all completion-bound flights"
            );

            // Drop/unwind without drain releases pending RingSlot guards with zero leak.
            let _ = raw
                .stage_into(
                    &ctx,
                    &copy_stream,
                    1,
                    0,
                    &store.layers[0],
                    &[2, 3],
                    &[0, 1, 2],
                    &store.gguf,
                    store.region.as_ref(),
                    Some(&shared),
                    None,
                    &CassetteOverrideMap::new(),
                    false,
                )
                .expect("second async raw stage_into");
            assert!(shared.snapshot_telemetry().in_flight_pcie_h2d >= 1);
            copy_stream.synchronize().expect("sync before drop");
            drop(raw);
            assert_eq!(
                shared.snapshot_telemetry().in_flight_pcie_h2d,
                0,
                "dropping RawStagePool must release all pending flight guards"
            );
        }

        let final_snap = shared.snapshot_telemetry();
        assert_eq!(final_snap.in_flight_pcie_h2d, 0);
        assert_eq!(final_snap.in_flight_nvme_read, 0);
        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn compacted_overlap_switch_defaults_off_and_honors_tri_state_rollback() {
        use std::ffi::OsStr;
        assert!(!crate::env_switch::eval_scoped_switch(
            ENV_COMPACTED_OVERLAP,
            None,
            false
        ));
        for on in ["1", "true", "ON", " True "] {
            assert!(crate::env_switch::eval_scoped_switch(
                ENV_COMPACTED_OVERLAP,
                Some(OsStr::new(on)),
                false
            ));
        }
        for off in ["0", "false", "off", "no", "maybe", ""] {
            assert!(!crate::env_switch::eval_scoped_switch(
                ENV_COMPACTED_OVERLAP,
                Some(OsStr::new(off)),
                false
            ));
        }
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn compacted_overlap_and_pinned_host_cache_preserve_parity_ledger_and_fallback() {
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use std::rc::Rc;

        let test_name =
            "compacted_overlap_and_pinned_host_cache_preserve_parity_ledger_and_fallback";
        if !device_present(test_name) {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_b_compacted_overlap_test_{}.gguf",
            std::process::id()
        ));
        let (n_layers, n_experts, hidden, inter, top_k) =
            (1usize, 32usize, 512usize, 512usize, 4usize);
        let mut seed = 0x5BE4_0001u64;
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            g,
        ));
        entries.push((
            "blk.0.ffn_up_exps.weight".into(),
            vec![hidden as u64, inter as u64, n_experts as u64],
            12,
            u,
        ));
        entries.push((
            "blk.0.ffn_down_exps.weight".into(),
            vec![inter as u64, hidden as u64, n_experts as u64],
            12,
            d,
        ));
        // Bias router strongly toward 2 hot experts (0, 1) and 2 cold experts (24, 25) so every
        // forward pass exercises resident hits AND `c_used = 2` cold misses (`b_out_slots`).
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        for (e, bias) in [(0usize, 3.0f32), (1, 2.5), (24, 2.8), (25, 2.2)] {
            for j in 0..hidden {
                router_f32[e * hidden + j] = bias / (hidden as f32).sqrt();
            }
        }
        entries.push((
            "blk.0.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            encode_f32s(&router_f32),
        ));
        let sg = random_q4k_weight(inter, hidden, &mut seed);
        let su = random_q4k_weight(inter, hidden, &mut seed);
        let sd = random_q4k_weight(hidden, inter, &mut seed);
        entries.push((
            "blk.0.ffn_gate_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            sg,
        ));
        entries.push((
            "blk.0.ffn_up_shexp.weight".into(),
            vec![hidden as u64, inter as u64],
            12,
            su,
        ));
        entries.push((
            "blk.0.ffn_down_shexp.weight".into(),
            vec![inter as u64, hidden as u64],
            12,
            sd,
        ));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dm, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dm.len() as u32).to_le_bytes());
            for &dim in dm {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, raw_gguf).expect("write parity gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let non_routed_names = vec![
            "blk.0.ffn_gate_inp.weight".to_string(),
            "blk.0.ffn_gate_shexp.weight".to_string(),
            "blk.0.ffn_up_shexp.weight".to_string(),
            "blk.0.ffn_down_shexp.weight".to_string(),
        ];
        let dense_names = vec![
            "blk.0.ffn_gate_shexp.weight".to_string(),
            "blk.0.ffn_up_shexp.weight".to_string(),
            "blk.0.ffn_down_shexp.weight".to_string(),
        ];
        let weights =
            BorrowedLoader::load_native_dense(&ctx, &gguf, &non_routed_names, &dense_names, &[])
                .expect("load non-routed");
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 12usize;
        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let shared_gu = alloc.floats(max_rows * 2 * inter).expect("shared_gu");
        let shared_act = alloc.floats(max_rows * inter).expect("shared_act");
        let shared_act_q8 = alloc.zeroed(q8(inter, max_rows)).expect("shared_act_q8");
        let io = StepIo {
            family: "compacted_overlap_test",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        let make_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".into(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [
                "blk.0.ffn_gate_shexp.weight".into(),
                "blk.0.ffn_up_shexp.weight".into(),
                "blk.0.ffn_down_shexp.weight".into(),
            ],
        };
        let names = make_names();
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    norms: true,
                    stem: "blk.0".into(),
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(make_names()),
        }];
        let evict_cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: false,
            decode_reload_budget_us_per_token: 2000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            max_evict_pct: 50,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 2 << 20,
            ..MoeEvictConfig::default()
        };

        for (join_tag, join) in [
            ("swiglu", ffn::Join::Swiglu),
            (
                "situ",
                ffn::Join::Situ {
                    beta: 4.0,
                    linear_beta: 25.0,
                },
            ),
        ] {
            for raw_stage_pool in [false, true] {
                let mut baseline = CompactedExpertStore::from_gguf_with_options(
                    &ctx,
                    Arc::clone(&gguf),
                    Some(&tmp),
                    &model_layers,
                    dims,
                    join,
                    max_rows,
                    10_880,
                    evict_cfg,
                    CompactedStoreOptions {
                        raw_stage_pool,
                        compacted_overlap: false,
                        pinned_host_cache: false,
                        vmm: VmmSwitchConfig::explicit_disabled(),
                        vmm_ledger: None,
                        initial_slots: None,
                    },
                )
                .expect("baseline store");
                let mut overlap_store = CompactedExpertStore::from_gguf_with_options(
                    &ctx,
                    Arc::clone(&gguf),
                    Some(&tmp),
                    &model_layers,
                    dims,
                    join,
                    max_rows,
                    10_880,
                    evict_cfg,
                    CompactedStoreOptions {
                        raw_stage_pool,
                        compacted_overlap: true,
                        pinned_host_cache: true,
                        vmm: VmmSwitchConfig::explicit_disabled(),
                        vmm_ledger: None,
                        initial_slots: None,
                    },
                )
                .expect("overlap store");
                let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 64 << 30));
                overlap_store.bind_resource_ledger(&ledger, true);
                let host_dom = ledger.canonical_host_domain();

                let geom = MoeHeatGeometry::with_default_granule(
                    n_layers,
                    n_experts,
                    top_k,
                    baseline.layers[0].expert_bytes(),
                    10_880,
                );
                let mut heat = MoeHeatEpochTracker::new(
                    geom,
                    MoeHeatConfig {
                        mode: MoeHeatMode::Gpu,
                        staging_reserve_bytes: 0,
                        ..MoeHeatConfig::default()
                    },
                )
                .expect("heat");
                let mut dec = vec![0u32; n_layers * n_experts];
                dec[..16].fill(200);
                heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
                let p_evict = baseline.plan(
                    &heat,
                    MemoryPressureDemand {
                        deficit_bytes: 4 << 20,
                        ..Default::default()
                    },
                );
                assert!(!p_evict.to_evict.is_empty());
                let (mig0, e0) = baseline
                    .apply_plan(&ctx, &stream, &heat, &p_evict)
                    .expect("baseline compact");
                assert!(e0.is_none() && mig0.evicted_delta >= 8 && baseline.any_compacted());
                let p_evict_2 = overlap_store.plan(
                    &heat,
                    MemoryPressureDemand {
                        deficit_bytes: 4 << 20,
                        ..Default::default()
                    },
                );
                let (mig1, e1) = overlap_store
                    .apply_plan(&ctx, &stream, &heat, &p_evict_2)
                    .expect("overlap compact");
                assert!(e1.is_none() && mig1.evicted_delta >= 8 && overlap_store.any_compacted());
                assert_eq!(overlap_store.pinned_host_expert_bytes(), 0);

                let run = |store: &CompactedExpertStore, n: usize, seed_in: u64, exact: bool| {
                    let mut x_host = vec![0.0f32; n * hidden];
                    for (i, slot) in x_host.iter_mut().enumerate().take(n * hidden) {
                        *slot = 0.05 + 0.002 * ((i as u64 * 17 + seed_in) % 29) as f32;
                    }
                    let x_f32_buf = ctx.upload(&encode_f32s(&x_host)).expect("upload x");
                    let x_q8_buf = alloc.zeroed(q8(hidden, n)).expect("q8 buf");
                    CudaDev::quantize_q8_1_rows(
                        &io,
                        x_f32_buf.range(0, n * hidden * 4).expect("xf32"),
                        &x_q8_buf,
                        hidden,
                        n,
                    )
                    .expect("quantize x");
                    let out_buf = alloc.floats(n * hidden).expect("out buf");
                    let shared_sc = ffn::Scratch {
                        gate: Out {
                            dst: shared_gu.range(0, n * 2 * inter * 4).expect("s_gu_g"),
                            ld: 2 * inter,
                            col_off: 0,
                        },
                        up: Out {
                            dst: shared_gu.range(0, n * 2 * inter * 4).expect("s_gu_u"),
                            ld: 2 * inter,
                            col_off: inter,
                        },
                        act: Rows::both(&shared_act_q8, &shared_act),
                    };
                    let step_io = StepIo { exact, ..io };
                    store
                        .forward_routed(
                            &step_io,
                            0,
                            &names,
                            (dims, join),
                            &sc,
                            Some(shared_sc),
                            Rows::both(&x_q8_buf, &x_f32_buf),
                            n,
                            &out_buf,
                            false,
                        )
                        .expect("forward_routed");
                    stream.synchronize().expect("sync forward");
                    let mut raw_out = vec![0u8; n * hidden * 4];
                    out_buf.read_at(&stream, 0, &mut raw_out).expect("read out");
                    raw_out
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect::<Vec<f32>>()
                };

                for (n, seed_in, exact) in [
                    (1usize, 101u64, false),
                    (1, 202, false),
                    (3, 303, false),
                    (10, 404, false),
                    (1, 505, true),
                ] {
                    let ref_y = run(&baseline, n, seed_in, exact);
                    let opt_y = run(&overlap_store, n, seed_in, exact);
                    crate::test_parity::assert_bits_eq_finite(
                        &format!(
                            "overlap+host_cache join={join_tag} raw={raw_stage_pool} n={n} exact={exact}"
                        ),
                        &opt_y,
                        &ref_y,
                    );
                }

                // Repeat n=3 pass must record live cache hits and matching ResourceLedger bytes.
                let host_exp = overlap_store.pinned_host_expert_bytes();
                assert!(
                    host_exp > 0,
                    "PinnedHostExpertCache must lazily populate host slabs on cold misses"
                );
                assert_eq!(
                    ledger
                        .snapshot()
                        .category(host_dom, ResourceCategory::ExpertWeights)
                        .pinned_bytes,
                    host_exp
                );
                let rep_ref = run(&baseline, 3, 303, false);
                let rep_opt = run(&overlap_store, 3, 303, false);
                crate::test_parity::assert_bits_eq_finite(
                    "repeat pass with host cache hits must match baseline 0-ULP",
                    &rep_opt,
                    &rep_ref,
                );
                let (hits, misses, alloc_b) = overlap_store
                    .pinned_host_cache
                    .borrow()
                    .as_ref()
                    .expect("host cache")
                    .stats();
                assert!(hits >= 2 && misses >= 2 && alloc_b == host_exp);

                // Tight budget forces fallback to RingSlot and drops host_pinned_expert_bytes to 0.
                let rec_bytes: Vec<usize> = overlap_store
                    .layers
                    .iter()
                    .map(|l| l.expert_bytes() as usize)
                    .collect();
                *overlap_store.pinned_host_cache.borrow_mut() =
                    Some(PinnedHostExpertCache::new(&rec_bytes, n_experts, 1));
                let tightened_ref = run(&baseline, 3, 606, false);
                let tightened_opt = run(&overlap_store, 3, 606, false);
                crate::test_parity::assert_bits_eq_finite(
                    "tight host_cache fallback must match baseline 0-ULP",
                    &tightened_opt,
                    &tightened_ref,
                );
                assert_eq!(overlap_store.pinned_host_expert_bytes(), 0);
                assert_eq!(
                    ledger
                        .snapshot()
                        .category(host_dom, ResourceCategory::ExpertWeights)
                        .pinned_bytes,
                    0
                );
                if !raw_stage_pool
                    && join_tag == "swiglu"
                    && let LayerResidency::Compacted { bank, .. } =
                        &overlap_store.layers[0].residency
                {
                    let bank_slots = bank.slots_of();
                    let x_guard_f32 = alloc.floats(hidden).expect("guard f32");
                    let x_guard_q8 = alloc.zeroed(q8(hidden, 1)).expect("guard q8");
                    let guard_step = StepIo { exact: false, ..io };
                    let mixed_err =
                        crate::family::step::moe::run_stacks_down_cuda_with_decision_out_slots(
                            &guard_step,
                            [bank.gate(), bank.up(), bank.down()],
                            bank_slots,
                            (dims, join),
                            &sc,
                            &overlap_store.scratch.slot_ids,
                            None,
                            Rows::both(&x_guard_q8, &x_guard_f32),
                            1,
                            crate::family::step::moe::MoeDispatchDecision {
                                gate_up: true,
                                down: false,
                                reason:
                                    crate::family::step::moe::MoeDispatchReason::AdaptiveCostModel,
                                effective_unique_experts: 0.0,
                                cost_loop_us: 0.0,
                                cost_grouped_us: 0.0,
                                gate_up_pad_efficiency: 1.0,
                                down_pad_efficiency: 1.0,
                                uses_fused_swiglu_in_loop: false,
                            },
                            Some((&overlap_store.scratch.out_slots, top_k)),
                        );
                    assert!(
                        matches!(mixed_err, Err(EngError::BadRequest(_))),
                        "out_slots must fail closed on mixed grouped dispatch: {mixed_err:?}"
                    );
                    let total_err =
                        crate::family::step::moe::run_stacks_down_cuda_with_decision_out_slots(
                            &guard_step,
                            [bank.gate(), bank.up(), bank.down()],
                            bank_slots,
                            (dims, join),
                            &sc,
                            &overlap_store.scratch.slot_ids,
                            None,
                            Rows::both(&x_guard_q8, &x_guard_f32),
                            1,
                            crate::family::step::moe::MoeDispatchDecision {
                                gate_up: false,
                                down: false,
                                reason: crate::family::step::moe::MoeDispatchReason::ForcedLoop,
                                effective_unique_experts: 0.0,
                                cost_loop_us: 0.0,
                                cost_grouped_us: 0.0,
                                gate_up_pad_efficiency: 1.0,
                                down_pad_efficiency: 1.0,
                                uses_fused_swiglu_in_loop: true,
                            },
                            Some((&overlap_store.scratch.out_slots, top_k + 1)),
                        );
                    assert!(
                        matches!(total_err, Err(EngError::BadRequest(_))),
                        "out_slots must fail closed when total != used: {total_err:?}"
                    );
                }
                drop(overlap_store);
            }
        }
        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn validate_initial_slots_enforces_bounds_and_allows_vmm_with_compaction() {
        let dims = moe::Dims {
            hidden: 64,
            inner: 32,
            experts: 16,
            used: 4,
            gated_shared: false,
        };
        assert_eq!(
            validate_initial_slots(None, 3, dims, false).expect("none"),
            vec![16, 16, 16]
        );
        assert_eq!(
            validate_initial_slots(Some(&[16, 16, 16]), 3, dims, false).expect("full"),
            vec![16, 16, 16]
        );
        assert_eq!(
            validate_initial_slots(Some(&[5, 8, 16]), 3, dims, true).expect("valid compacted"),
            vec![5, 8, 16]
        );
        // VMM backing does not restrict compacted slot plans; the prefix upload reserves full-stack
        // VA and maps only the active prefix.
        assert_eq!(
            validate_initial_slots(Some(&[8, 16, 16]), 3, dims, true).expect("compacted with vmm"),
            vec![8, 16, 16]
        );
        assert!(matches!(
            validate_initial_slots(Some(&[8, 8]), 3, dims, true),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_initial_slots(Some(&[4, 8, 8]), 3, dims, true),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_initial_slots(Some(&[17, 8, 8]), 3, dims, true),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_initial_slots(Some(&[8, 16, 16]), 3, dims, false),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn prefix_upload_vmm_selects_vmm_only_for_vmm_backed_stores() {
        let ledger = Arc::new(ResourceLedger::discrete(8 << 30, 16 << 30));
        let owner = ledger.register_owner(ResourceOwnerKind::ExpertPool, "prefix_upload_test");
        let hooks = ledger.device_vmm_hooks(owner, ResourceCategory::ExpertWeights);
        let slice_bytes = 147_456usize;
        let slots = 10usize;
        let experts = 32usize;
        let source_len = slice_bytes * slots;
        let full_stack_bytes = slice_bytes * experts;

        assert!(
            prefix_upload_vmm(None, source_len)
                .expect("conventional")
                .is_none(),
            "conventional stores keep ctx.upload_native"
        );
        let decision = prefix_upload_vmm(Some((&hooks, full_stack_bytes)), source_len)
            .expect("vmm prefix")
            .expect("vmm backing");
        assert_eq!(decision.reserve_bytes, full_stack_bytes);
        assert!(decision.reserve_bytes > source_len);
        assert!(matches!(
            prefix_upload_vmm(Some((&hooks, source_len - 1)), source_len),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    #[ignore = "requires an admitted CUDA device"]
    fn direct_to_compacted_cold_start_matches_full_on_cold_misses() {
        let test_name = "direct_to_compacted_cold_start_matches_full_on_cold_misses";
        if !device_present(test_name) {
            return;
        }
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::{Alloc, OnDevice};
        use std::rc::Rc;
        let (layers, n_experts, top_k, hidden, inter) =
            (2usize, 16usize, 4usize, 256usize, 256usize);
        let tmp_dir = tempfile::tempdir().expect("tempdir");
        let tmp = tmp_dir.path().join("direct-compacted.gguf");
        let mut seed = 0x451C_0001u64;
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        for l in 0..layers {
            entries.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12, // Q4_K
                random_q4k_weight(n_experts * inter, hidden, &mut seed),
            ));
            entries.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12, // Q4_K
                random_q4k_weight(n_experts * inter, hidden, &mut seed),
            ));
            entries.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![inter as u64, hidden as u64, n_experts as u64],
                12, // Q4_K
                random_q4k_weight(n_experts * hidden, inter, &mut seed),
            ));
            // Bias routers strongly toward cold experts [12..16] so forward hits cold staging.
            let mut router_f32 = vec![-0.1f32; n_experts * hidden];
            for e in (n_experts - top_k)..n_experts {
                for j in 0..hidden {
                    router_f32[e * hidden + j] = 0.5 + 0.01 * ((e + j) % 7) as f32;
                }
            }
            entries.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_experts as u64],
                0,
                encode_f32s(&router_f32),
            ));
        }
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims_v, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dims_v.len() as u32).to_le_bytes());
            for &dim in dims_v {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, raw_gguf).expect("write gguf");
        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let router_names: Vec<String> = (0..layers)
            .map(|l| format!("blk.{l}.ffn_gate_inp.weight"))
            .collect();
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &router_names, &[], &[])
            .expect("routers");
        let names_for = |l: usize| Names {
            router: format!("blk.{l}.ffn_gate_inp.weight"),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                format!("blk.{l}.ffn_gate_exps.weight"),
                format!("blk.{l}.ffn_up_exps.weight"),
                format!("blk.{l}.ffn_down_exps.weight"),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let model_layers: Vec<Layer> = (0..layers)
            .map(|l| Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        stem: format!("blk.{l}"),
                        norms: true,
                        gate: None,
                        sinks: None,
                    },
                    slot: l,
                },
                forward: Forward::Routed(names_for(l)),
            })
            .collect();
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 8usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: false,
            staging_reserve_bytes: 8 << 20,
            ..MoeEvictConfig::default()
        };
        let full = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            10_880,
            cfg,
            CompactedStoreOptions::default(),
        )
        .expect("full store");
        let direct = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            10_880,
            cfg,
            CompactedStoreOptions {
                raw_stage_pool: true,
                initial_slots: Some(vec![6, n_experts]),
                ..CompactedStoreOptions::default()
            },
        )
        .expect("direct compacted store");
        assert!(direct.any_compacted());
        assert_eq!(direct.compacted_layers, 1);
        assert!(direct.raw_pool.borrow().is_some());
        assert_eq!(direct.report().evicted_experts, 10);
        assert_eq!(direct.report().evictions_committed_total, 0);
        assert_eq!(direct.layers[0].resident_slots(), 6);
        assert_eq!(direct.layers[1].resident_slots(), n_experts);

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes").max(256))
            .expect("fixup");
        let io = StepIo {
            family: "test_direct_compacted",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        let run_layer = |store: &CompactedExpertStore, l: usize, n: usize| -> Vec<f32> {
            let mut x_host = vec![0.0f32; n * hidden];
            for r in 0..n {
                for j in 0..hidden {
                    x_host[r * hidden + j] = 0.1 + 0.003 * ((r * 11 + j * 5) % 19) as f32;
                }
            }
            let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                &io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize x");
            let out_buf = alloc.floats(n * hidden).expect("out");
            store
                .forward_routed(
                    &io,
                    l,
                    &names_for(l),
                    (dims, ffn::Join::Swiglu),
                    &sc,
                    None,
                    Rows::both(&x_q8, &x_f32),
                    n,
                    &out_buf,
                    false,
                )
                .expect("forward_routed");
            stream.synchronize().expect("sync");
            let mut raw = vec![0u8; n * hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read out");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        for l in 0..layers {
            for n in [1usize, 4usize] {
                let want = run_layer(&full, l, n);
                let got = run_layer(&direct, l, n);
                let max_abs = want
                    .iter()
                    .zip(&got)
                    .map(|(&w, &g)| (w - g).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= 1e-4,
                    "layer {l} n={n} direct compacted vs Full diverged: max_abs={max_abs}"
                );
            }
        }
        assert!(
            direct.stage_telemetry.get().raw_stage_batches > 0,
            "layer 0 cold experts [12..16] must trigger RawStagePool cold staging"
        );
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn overlay_stack_range_applies_unaligned_partial_and_multi_expert_patches() {
        let mut overrides = CassetteOverrideMap::new();
        overrides.insert((2, 1, 1), vec![10, 11, 12, 13]);
        overrides.insert((2, 1, 3), vec![30, 31, 32, 33]);
        // Unrelated layer/stack/expert stay untouched.
        overrides.insert((0, 1, 1), vec![99, 99, 99, 99]);

        let mut buf: Vec<u8> = (0u8..16).collect();
        // Range [2..14) spans tail of expert 0, all of 1, all of 2, and head of 3.
        overlay_stack_range(&overrides, 2, 1, 4, 2, &mut buf[2..14]);
        assert_eq!(
            buf,
            vec![0, 1, 2, 3, 10, 11, 12, 13, 8, 9, 10, 11, 30, 31, 14, 15]
        );

        let mut sliced = vec![0u8; 3];
        overlay_stack_range(&overrides, 2, 1, 4, 5, &mut sliced);
        assert_eq!(sliced, vec![11, 12, 13]);

        let mut empty_ov = vec![7u8; 4];
        overlay_stack_range(&CassetteOverrideMap::new(), 2, 1, 4, 0, &mut empty_ov);
        assert_eq!(empty_ov, vec![7, 7, 7, 7]);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn compacted_store_cassette_patches_hot_cold_bypasses_mailbox_and_reverts() {
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::cassette::{
            CASSETTE_SCHEMA_VERSION, CassetteBundle, CassetteManifest, CassetteRegistry,
            CassetteSelectOp, CassetteTargetMetadata, execute_cuda_cassette_op,
        };
        use crate::family::step::scratch::{Alloc, OnDevice};
        use sha2::{Digest, Sha256};
        use std::rc::Rc;
        use std::sync::Mutex;

        let sha = |bytes: &[u8]| -> String {
            let d = Sha256::digest(bytes);
            d.iter().map(|b| format!("{b:02x}")).collect()
        };

        let test_name = "compacted_store_cassette_patches_hot_cold_bypasses_mailbox_and_reverts";
        if !device_present(test_name) {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "fifi_b_cassette_compacted_test_{}.gguf",
            std::process::id()
        ));
        let (n_layers, n_experts, hidden, inter, top_k) =
            (1usize, 16usize, 256usize, 256usize, 4usize);
        let mut seed = 0xCA55_E77Eu64;
        let g = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let u = random_q4k_weight(n_experts * inter, hidden, &mut seed);
        let d = random_q4k_weight(n_experts * hidden, inter, &mut seed);
        let mut router_f32 = vec![0.0f32; n_experts * hidden];
        for (e, bias) in [(0usize, 3.0f32), (1, 2.5), (12, 2.8), (13, 2.2)] {
            for j in 0..hidden {
                router_f32[e * hidden + j] = bias / (hidden as f32).sqrt();
            }
        }
        let entries = vec![
            (
                "blk.0.ffn_gate_exps.weight".to_owned(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12u32,
                g,
            ),
            (
                "blk.0.ffn_up_exps.weight".to_owned(),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12u32,
                u,
            ),
            (
                "blk.0.ffn_down_exps.weight".to_owned(),
                vec![inter as u64, hidden as u64, n_experts as u64],
                12u32,
                d.clone(),
            ),
            (
                "blk.0.ffn_gate_inp.weight".to_owned(),
                vec![hidden as u64, n_experts as u64],
                0u32,
                encode_f32s(&router_f32),
            ),
        ];
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dm, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dm.len() as u32).to_le_bytes());
            for &dim in dm {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        let file_size = raw_gguf.len() as u64;
        std::fs::write(&tmp, raw_gguf).expect("write cassette gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let stream = ctx.stream().expect("stream");
        let router_names = vec!["blk.0.ffn_gate_inp.weight".to_owned()];
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &router_names, &[], &[])
            .expect("routers");
        let make_names = || Names {
            router: "blk.0.ffn_gate_inp.weight".to_owned(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".to_owned(),
                "blk.0.ffn_up_exps.weight".to_owned(),
                "blk.0.ffn_down_exps.weight".to_owned(),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let names = make_names();
        let model_layers: Vec<Layer> = (0..n_layers)
            .map(|l| Layer {
                norms: [None, None],
                site: crate::family::step::recipe::Site::Plain,
                mixer: crate::family::step::recipe::Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        stem: format!("blk.{l}"),
                        norms: true,
                        gate: None,
                        sinks: None,
                    },
                    slot: l,
                },
                forward: Forward::Routed(make_names()),
            })
            .collect();
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let max_rows = 8usize;
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: true,
            staging_reserve_bytes: 8 << 20,
            ..MoeEvictConfig::default()
        };
        let mut store = CompactedExpertStore::from_gguf_with_options(
            &ctx,
            Arc::clone(&gguf),
            Some(&tmp),
            &model_layers,
            dims,
            ffn::Join::Swiglu,
            max_rows,
            10_880,
            cfg,
            CompactedStoreOptions {
                pinned_host_cache: true,
                initial_slots: Some(vec![6]),
                ..CompactedStoreOptions::default()
            },
        )
        .expect("compacted store");
        // Ensure cold host cache admits slabs during this test regardless of OS headroom helper.
        let rec_bytes: Vec<usize> = store
            .layers
            .iter()
            .map(|l| l.expert_bytes() as usize)
            .collect();
        *store.pinned_host_cache.borrow_mut() =
            Some(PinnedHostExpertCache::new(&rec_bytes, n_experts, 16 << 20));

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, max_rows).expect("moe scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(hidden.max(inter), max_rows * top_k).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes").max(256))
            .expect("fixup");
        let io = StepIo {
            family: "test_cassette_compacted",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        let run_step = |st: &CompactedExpertStore, n: usize, use_mailbox: bool| -> Vec<f32> {
            let mut x_host = vec![0.0f32; n * hidden];
            for r in 0..n {
                for j in 0..hidden {
                    x_host[r * hidden + j] = 0.05 + 0.002 * ((r * 13 + j * 7) % 17) as f32;
                }
            }
            let x_f32 = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
            let x_q8 = alloc.zeroed(q8(hidden, n)).expect("x_q8");
            CudaDev::quantize_q8_1_rows(
                &io,
                x_f32.range(0, n * hidden * 4).unwrap(),
                &x_q8,
                hidden,
                n,
            )
            .expect("quantize x");
            let out_buf = alloc.floats(n * hidden).expect("out");
            if use_mailbox {
                st.prepare_decode_step();
            }
            st.forward_routed(
                &io,
                0,
                &names,
                (dims, ffn::Join::Swiglu),
                &sc,
                None,
                Rows::both(&x_q8, &x_f32),
                n,
                &out_buf,
                use_mailbox,
            )
            .expect("forward_routed");
            stream.synchronize().expect("sync");
            if use_mailbox {
                st.finish_decode_after_sync(&ctx, &stream)
                    .expect("finish mailbox");
            }
            let mut raw = vec![0u8; n * hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read out");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        // 1. Prime baseline + cold host cache for expert 12.
        let _ = take_path_notes();
        let base_n1_mb = run_step(&store, 1, true);
        if store.mailbox.is_some() {
            assert_eq!(
                take_path_notes(),
                vec![(moe::ExpertExecPath::MailboxCpuCold, 0)]
            );
        }
        let base_n1_staged = run_step(&store, 1, false);
        let base_n4 = run_step(&store, 4, false);

        // 2. Build valid Q4_K cassette patching hot expert 0 and cold expert 12.
        let slice_len = store.layers[0].slice_bytes[2];
        let down_abs = data_start as u64 + offsets[2];
        let orig_0 = &d[0..slice_len];
        let new_0 = &d[4 * slice_len..5 * slice_len];
        let orig_12 = &d[12 * slice_len..13 * slice_len];
        let new_12 = &d[5 * slice_len..6 * slice_len];
        assert_ne!(orig_0, new_0);
        assert_ne!(orig_12, new_12);
        let mut payload = Vec::with_capacity(slice_len * 4);
        let o0 = payload.len() as u64;
        payload.extend_from_slice(orig_0);
        let n0 = payload.len() as u64;
        payload.extend_from_slice(new_0);
        let o12 = payload.len() as u64;
        payload.extend_from_slice(orig_12);
        let n12 = payload.len() as u64;
        payload.extend_from_slice(new_12);
        let bundle = CassetteBundle::from_parts(
            CassetteManifest {
                schema: CASSETTE_SCHEMA_VERSION,
                kind: "patch".to_owned(),
                arch: "test_moe".to_owned(),
                source_file_size: file_size,
                expert_count: n_experts,
                payload_file: "patch.bin".to_owned(),
                payload_bytes: payload.len() as u64,
                entries: vec![
                    CassetteEntry {
                        layer: 0,
                        slot: 0,
                        tensor: "blk.0.ffn_down_exps.weight".to_owned(),
                        tensor_type: "Q4_K".to_owned(),
                        abs_offset: down_abs,
                        byte_len: slice_len,
                        orig_sha256: sha(orig_0),
                        new_sha256: sha(new_0),
                        orig_payload_offset: o0,
                        new_payload_offset: n0,
                    },
                    CassetteEntry {
                        layer: 0,
                        slot: 12,
                        tensor: "blk.0.ffn_down_exps.weight".to_owned(),
                        tensor_type: "Q4_K".to_owned(),
                        abs_offset: down_abs + (12 * slice_len) as u64,
                        byte_len: slice_len,
                        orig_sha256: sha(orig_12),
                        new_sha256: sha(new_12),
                        orig_payload_offset: o12,
                        new_payload_offset: n12,
                    },
                ],
            },
            payload,
        )
        .expect("bundle");
        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        reg.lock()
            .unwrap()
            .register("p1", bundle)
            .expect("register");
        let target = CassetteTargetMetadata {
            arch: Some("test_moe".to_owned()),
            expert_count: Some(n_experts),
            source_file_size: Some(file_size),
        };
        let apply_op = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("p1".to_owned()),
        };
        let revert_op = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: None,
        };

        // 3. Apply while compacted: MailboxCpuCold bypassed, graphs disabled, host cache invalidated.
        let out = execute_cuda_cassette_op(
            &ctx,
            &stream,
            &weights,
            Some(&store),
            target.clone(),
            &apply_op,
        );
        assert!(out.result.is_ok(), "apply failed: {:?}", out.result);
        assert!(out.invalidated);
        assert!(store.has_cassette_overrides());
        assert!(store.disables_graph());

        let _ = take_path_notes();
        let patched_n1_mb = run_step(&store, 1, true);
        assert_eq!(
            take_path_notes(),
            vec![(moe::ExpertExecPath::StagedGpu, 0)],
            "active cassette overrides must bypass MailboxCpuCold"
        );
        assert_ne!(patched_n1_mb, base_n1_staged);
        let patched_n4_miss = run_step(&store, 4, false);
        let patched_n4_hit = run_step(&store, 4, false);
        assert_ne!(patched_n4_miss, base_n4);
        assert_eq!(
            patched_n4_miss, patched_n4_hit,
            "PinnedHostExpertCache hit must return patched expert bytes"
        );

        // 4. Negative controls leave overrides untouched and keep CUDA stream usable.
        let bad_dtype = CassetteEntry {
            layer: 0,
            slot: 0,
            tensor: "blk.0.ffn_down_exps.weight".to_owned(),
            tensor_type: "F32".to_owned(),
            abs_offset: down_abs,
            byte_len: slice_len,
            orig_sha256: sha(orig_0),
            new_sha256: sha(new_0),
            orig_payload_offset: 0,
            new_payload_offset: 0,
        };
        let mut bad_buf = vec![0u8; slice_len];
        assert!(matches!(
            store.write_cassette_slice(&ctx, &stream, &bad_dtype, &bad_buf),
            Err(EngError::BadRequest(_))
        ));
        let mut bad_len = bad_dtype.clone();
        bad_len.tensor_type = "Q4_K".to_owned();
        bad_len.byte_len = slice_len - 1;
        let mut bad_synced = false;
        assert!(matches!(
            store.read_cassette_slice(
                &ctx,
                &stream,
                &bad_len,
                &mut bad_buf[..slice_len - 1],
                &mut bad_synced,
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(!bad_synced);
        let mut bad_slot = bad_dtype;
        bad_slot.tensor_type = "Q4_K".to_owned();
        bad_slot.slot = n_experts;
        assert!(matches!(
            store.write_cassette_slice(&ctx, &stream, &bad_slot, &bad_buf),
            Err(EngError::BadRequest(_))
        ));
        assert!(store.has_cassette_overrides());

        // 5. Revert while compacted clears overrides, restores bit-exact outputs, resumes Mailbox.
        let rev = execute_cuda_cassette_op(
            &ctx,
            &stream,
            &weights,
            Some(&store),
            target.clone(),
            &revert_op,
        );
        assert!(rev.result.is_ok() && rev.invalidated && !rev.active_after);
        assert!(!store.has_cassette_overrides());
        assert!(!reg.lock().unwrap().is_dirty());
        assert_eq!(run_step(&store, 1, false), base_n1_staged);
        assert_eq!(run_step(&store, 4, false), base_n4);
        if store.mailbox.is_some() {
            let _ = take_path_notes();
            let rev_mb = run_step(&store, 1, true);
            assert_eq!(
                take_path_notes(),
                vec![(moe::ExpertExecPath::MailboxCpuCold, 0)]
            );
            assert_eq!(rev_mb, base_n1_mb);
        }

        // 6. Re-apply while compacted, then full-restore back to VRAM: overlays must survive restore!
        let re_apply = execute_cuda_cassette_op(
            &ctx,
            &stream,
            &weights,
            Some(&store),
            target.clone(),
            &apply_op,
        );
        assert!(re_apply.result.is_ok());
        let e_bytes = store.layers[0].expert_bytes();
        let geom =
            MoeHeatGeometry::with_default_granule(n_layers, n_experts, top_k, e_bytes, 10_880);
        let heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let restore_plan = EvictPlan {
            reason: crate::family::mem::moe_evict::EvictPlanReason::ForceRestoreAll,
            epoch: 1,
            gross_evict_bytes: 0,
            restore_bytes: (n_experts - 6) as u64 * e_bytes,
            to_evict: Vec::new(),
            to_restore: (6..n_experts)
                .map(|expert| crate::family::mem::moe_evict::ExpertMigration {
                    layer: 0,
                    expert,
                    bytes: e_bytes,
                    marginal_decode_us_per_tok_x1000: 100,
                })
                .collect(),
            resulting_net_reclaimed_bytes: 0,
            projected_decode_reload_us_per_tok: 0.0,
            projected_prefill_bytes_per_k_tok: 0,
        };
        let (_mig, partial_err) = store
            .apply_plan(&ctx, &stream, &heat, &restore_plan)
            .expect("full restore");
        assert!(partial_err.is_none());
        assert!(!store.any_compacted());
        assert!(store.has_cassette_overrides());
        let restored_patched_n4 = run_step(&store, 4, false);
        let max_abs_restore = restored_patched_n4
            .iter()
            .zip(&patched_n4_miss)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_restore <= 1e-4,
            "full restore must apply active cassette overrides onto restored VRAM stacks (max_abs={max_abs_restore})"
        );

        // 7. Revert after full restore restores base output bit-for-bit.
        let final_rev =
            execute_cuda_cassette_op(&ctx, &stream, &weights, Some(&store), target, &revert_op);
        assert!(final_rev.result.is_ok() && !store.has_cassette_overrides());
        assert_eq!(run_step(&store, 4, false), base_n4);

        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[test]
    fn c5_compacted_vmm_prefix_va_ledger_mailbox_and_restore() {
        let test_name = "c5_compacted_vmm_prefix_va_ledger_mailbox_and_restore";
        if !device_present(test_name) {
            return;
        }
        use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::scratch::OnDevice;
        use std::rc::Rc;

        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let caps = ctx.probe_vmm();
        if !caps.supported {
            eprintln!("skipping {test_name}: VMM unsupported ({:?})", caps.refusal);
            return;
        }
        let stream = ctx.stream().expect("stream");
        let (hidden, inter, n_experts, top_k, slots) =
            (512usize, 512usize, 32usize, 4usize, 16usize);
        let tmp =
            std::env::temp_dir().join(format!("fifi_c5_compacted_vmm_{}.gguf", std::process::id()));
        let mut seed = 0xC502_BEEFu64;
        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        for which in 0..3 {
            let (rows, k) = if which == 2 {
                (hidden, inter)
            } else {
                (inter, hidden)
            };
            let suffix = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"][which];
            entries.push((
                format!("blk.0.{suffix}.weight"),
                vec![hidden as u64, inter as u64, n_experts as u64],
                12,
                random_q4k_weight(n_experts * rows, k, &mut seed),
            ));
        }
        let mk_router = |hot: bool| {
            let mut out = vec![0.0f32; n_experts * hidden];
            let picks: [(usize, f32); 4] = if hot {
                [(0, 3.2), (1, 3.0), (2, 2.8), (3, 2.6)]
            } else {
                [(28, 3.4), (29, 3.2), (30, 3.0), (31, 2.8)]
            };
            for (e, bias) in picks {
                out[e * hidden..(e + 1) * hidden].fill(bias / (hidden as f32).sqrt());
            }
            encode_f32s(&out)
        };
        entries.push((
            "blk.0.ffn_gate_inp.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            mk_router(true),
        ));
        entries.push((
            "blk.0.ffn_gate_inp_cold.weight".into(),
            vec![hidden as u64, n_experts as u64],
            0,
            mk_router(false),
        ));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut raw_gguf = Vec::new();
        raw_gguf.extend_from_slice(b"GGUF");
        raw_gguf.extend_from_slice(&3u32.to_le_bytes());
        raw_gguf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        raw_gguf.extend_from_slice(&0u64.to_le_bytes());
        for ((name, dims_v, ty, _), &off) in entries.iter().zip(&offsets) {
            raw_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw_gguf.extend_from_slice(name.as_bytes());
            raw_gguf.extend_from_slice(&(dims_v.len() as u32).to_le_bytes());
            for &dim in dims_v {
                raw_gguf.extend_from_slice(&dim.to_le_bytes());
            }
            raw_gguf.extend_from_slice(&ty.to_le_bytes());
            raw_gguf.extend_from_slice(&off.to_le_bytes());
        }
        while raw_gguf.len() % 32 != 0 {
            raw_gguf.push(0);
        }
        let data_start = raw_gguf.len();
        for ((_, _, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if raw_gguf.len() < at + payload.len() {
                raw_gguf.resize(at + payload.len(), 0);
            }
            raw_gguf[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(&tmp, raw_gguf).expect("write c5 gguf");

        let limits = GgufLimits {
            max_header_bytes: 16 << 20,
            max_tensor_bytes: 1 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&tmp, limits, None).expect("open gguf"));
        let routers = vec![
            "blk.0.ffn_gate_inp.weight".to_owned(),
            "blk.0.ffn_gate_inp_cold.weight".to_owned(),
        ];
        let weights =
            BorrowedLoader::load_native_dense(&ctx, &gguf, &routers, &[], &[]).expect("routers");
        let mk_names = |router: &str| Names {
            router: router.to_owned(),
            rule: moe::Router::SoftmaxOnly,
            stacks: [
                "blk.0.ffn_gate_exps.weight".into(),
                "blk.0.ffn_up_exps.weight".into(),
                "blk.0.ffn_down_exps.weight".into(),
            ],
            shared: [String::new(), String::new(), String::new()],
        };
        let names_hot = mk_names("blk.0.ffn_gate_inp.weight");
        let names_cold = mk_names("blk.0.ffn_gate_inp_cold.weight");
        let model_layers = vec![Layer {
            norms: [None, None],
            site: crate::family::step::recipe::Site::Plain,
            mixer: crate::family::step::recipe::Mixer::Attend {
                scoring: crate::family::step::attend::Scoring::Rotary {
                    stem: "blk.0.".into(),
                    norms: true,
                    gate: None,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(mk_names("blk.0.ffn_gate_inp.weight")),
        }];
        let dims = moe::Dims {
            hidden,
            inner: inter,
            experts: n_experts,
            used: top_k,
            gated_shared: false,
        };
        let cfg = MoeEvictConfig {
            enabled: true,
            use_mailbox: true,
            staging_reserve_bytes: 4 << 20,
            ..MoeEvictConfig::default()
        };
        let ledger = VmmAdmission::cuda(&ctx, None).unwrap().ledger;
        let open = |vmm: VmmSwitchConfig,
                    vmm_ledger: Option<Arc<ResourceLedger>>,
                    initial_slots: Option<Vec<usize>>| {
            CompactedExpertStore::from_gguf_with_options(
                &ctx,
                Arc::clone(&gguf),
                Some(&tmp),
                &model_layers,
                dims,
                ffn::Join::Swiglu,
                4,
                10_880,
                cfg,
                CompactedStoreOptions {
                    raw_stage_pool: false,
                    compacted_overlap: false,
                    pinned_host_cache: false,
                    vmm,
                    vmm_ledger,
                    initial_slots,
                },
            )
            .expect("store")
        };
        let conv_store = open(
            VmmSwitchConfig::explicit_disabled(),
            None,
            Some(vec![slots]),
        );
        let mut vmm_store = open(
            VmmSwitchConfig::explicit_enabled(),
            Some(Arc::clone(&ledger)),
            Some(vec![slots]),
        );
        assert!(vmm_store.is_vmm_backed());
        assert!(vmm_store.mailbox.is_some());
        assert!(!vmm_store.disables_graph());
        vmm_store.bind_resource_ledger(&ledger, true);
        let va_before = vmm_store.layer_va_bases(0).expect("va_before");
        let tel_init = vmm_store.vmm_telemetry();
        assert_eq!(tel_init.vmm_backed_layers, 1);
        let backed_bytes = || {
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights,
                )
                .backed_bytes
        };
        assert_eq!(backed_bytes(), tel_init.mapped_physical_bytes);
        vmm_store.sync_resource_ledger(false);
        assert_eq!(backed_bytes(), tel_init.mapped_physical_bytes);

        let LayerResidency::Compacted { bank, .. } = &vmm_store.layers[0].residency else {
            panic!("expected compacted initial VMM residency");
        };
        for (w, stack) in [bank.gate(), bank.up(), bank.down()].iter().enumerate() {
            let vmm = stack.vmm().expect("vmm stack");
            let prefix = vmm_published_prefix_chunks(vmm);
            assert!(
                prefix > 0 && prefix < vmm.chunk_count(),
                "stack {w} must reserve full-stack VA beyond the mapped prefix"
            );
            assert_eq!(vmm.chunk_state(prefix), Some(VmmChunkState::Unallocated));
        }

        let alloc = OnDevice(&ctx);
        let sc = moe::Scratch::new(&alloc, dims, 1).expect("moe scratch");
        let product_q8 = ctx
            .allocate(crate::family::step::rows::q8(hidden.max(inter), 1))
            .expect("pq8");
        let fixup = ctx.allocate(1024).expect("fixup");
        let x_host: Vec<f32> = (0..hidden)
            .map(|i| 0.05 + 0.002 * ((i * 7) % 17) as f32)
            .collect();
        let x_f32_buf = ctx.upload(&encode_f32s(&x_host)).expect("x_f32");
        let x_q8_buf = ctx.allocate(q8(hidden, 1)).expect("x_q8");
        let out_buf = ctx.allocate(hidden * 4).expect("out");
        let io = StepIo {
            family: "c5-vmm-compacted-test",
            ctx: ctx.as_ref(),
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };
        CudaDev::quantize_q8_1_rows(
            &io,
            x_f32_buf.range(0, hidden * 4).unwrap(),
            &x_q8_buf,
            hidden,
            1,
        )
        .expect("quantize");
        stream.synchronize().expect("sync quant");

        let run_mailbox = |st: &CompactedExpertStore, nm: &Names| -> Vec<f32> {
            out_buf.zero_at(&stream, 0, hidden * 4).expect("zero");
            st.prepare_decode_step();
            st.forward_routed(
                &io,
                0,
                nm,
                (dims, ffn::Join::Swiglu),
                &sc,
                None,
                Rows::both(&x_q8_buf, &x_f32_buf),
                1,
                &out_buf,
                true,
            )
            .expect("forward_routed");
            stream.synchronize().expect("sync fwd");
            st.finish_decode_after_sync(&ctx, &stream)
                .expect("finish mailbox");
            let mut raw = vec![0u8; hidden * 4];
            out_buf.read_at(&stream, 0, &mut raw).expect("read out");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        crate::test_parity::assert_bits_eq_finite(
            "compacted VMM mailbox hot matches conventional to 0 ULP",
            &run_mailbox(&vmm_store, &names_hot),
            &run_mailbox(&conv_store, &names_hot),
        );
        let misses_before = vmm_store.report().mailbox_decode_misses_total;
        crate::test_parity::assert_bits_eq_finite(
            "compacted VMM mailbox cold matches conventional to 0 ULP",
            &run_mailbox(&vmm_store, &names_cold),
            &run_mailbox(&conv_store, &names_cold),
        );
        assert!(
            vmm_store.report().mailbox_decode_misses_total > misses_before,
            "cold router must exercise the FIFI_MOE_EVICT_MAILBOX=1 CPU path"
        );

        vmm_store
            .migrate_layer_vmm_in_place_full(&ctx, &stream, 0)
            .expect("in-place full restore");
        assert_eq!(vmm_store.layer_va_bases(0), Some(va_before));
        let LayerResidency::Full(stacks) = &vmm_store.layers[0].residency else {
            panic!("expected restored full VMM residency");
        };
        for stack in stacks {
            assert!(stack.vmm_resident());
        }
        let tel_restored = vmm_store.vmm_telemetry();
        assert_eq!(backed_bytes(), tel_restored.mapped_physical_bytes);
        let conv_full = open(VmmSwitchConfig::explicit_disabled(), None, None);
        crate::test_parity::assert_bits_eq_finite(
            "restored compacted VMM stack matches conventional full to 0 ULP",
            &run_mailbox(&vmm_store, &names_cold),
            &run_mailbox(&conv_full, &names_cold),
        );

        let _ = std::fs::remove_file(&tmp);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }
}
