//! The tiered runtime of the resident step: what the step needs, beyond the plain weights, to run
//! the tiered MoE block of `moe/tiered.rs` in every layer.
//!
//! WHAT: [`TieredRuntime`] owns the per-layer expert banks, the scratch buffers and the host
//! (`TieredHost`: policy, residency ledger, CPU pool), and borrows each layer's router and shared
//! expert weights from the loaded model ([`LayerParts`]); the routed expert stacks are NOT loaded
//! in this mode (the bank holds the hot experts). [`TieredRuntime::run_layer`] runs one layer's
//! block, [`TieredRuntime::end_token`] runs the token boundary: policy P decides the swaps and the
//! bank slots are filled with blocking writes.

use crate::family::exl3::launch::{Launch, MoeDims};
use std::ops::Range;
use std::sync::Arc;

use super::super::tiered::cpu_pool::MappedRegion;
use super::super::tiered::host::{BankDevice, ChunkColdStage, HostError, TieredHost};
use super::super::tiered::locator::ExpertRanges;
use super::super::tiered::report::TokenReport;
use super::mixer_weights::DenseWeight;
use super::moe::tiered::{
    LayerPlan, RouteRead, TieredBlock, TieredLayerHost, TieredScratch, run_moe_block_tiered,
};
use super::moe::{MoeBuffers, MoeLayerWeights, StackWeights};
use super::run_report::HostSyncs;
use crate::EngError;
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, ExpertBank,
    ExpertBankGeometry, NativeWeight, PinnedBuf,
};

/// The cold staging bank of the chunked tiered prefill: ONE zero-initialised
/// [`ExpertBank`] of `cap` slots reused by every layer — the misses of the layer's
/// hottest `cap` distinct cold experts are gathered from the checkpoint mapping into a
/// pinned ring and DMA'd in stack-major, then served by the same grouped MMQ launches
/// as the banks (numerically identical to a hit; strictly closer than the CPU partial).
/// Zero-filled at attach, so an unstaged slot a bug could still address yields a finite
/// zero row (the `0 * Inf` argument of the dummy slot).
///
/// The chunk path reassigns the whole staging every layer (the channels travel in the
/// plan's `cold_ids`); a decode-side reuse would add an expert→slot directory on top.
pub(super) struct ColdStaging {
    bank: ExpertBank,
    cap: usize,
    ring: Vec<RingSlot>,
}

/// One slot of the pinned staging ring: a slice-sized page-locked buffer, the event
/// recorded behind its last DMA and whether a transfer is still outstanding. The host
/// gather (mmap → pinned) runs ahead of the device inside the ring, so the ~9 ms/layer
/// of memcpy hides under the ~12 ms/layer of DMA.
struct RingSlot {
    buf: PinnedBuf,
    event: DeviceEvent,
    pending: bool,
}

/// Ring depth: eight batch-sized slots (~18.9 MiB at the Qwen slice of 589,824 B and
/// batches of four) — enough ahead-runs to keep the DMA fed while one slot waits its
/// event.
const COLD_RING_DEPTH: usize = 8;

impl ColdStaging {
    /// Builds the zero-filled staging bank of `cap` slots plus its ring. Refuses before
    /// any allocation for a cap the bank geometry refuses (below `top_k`).
    pub(super) fn new(
        ctx: &CudaContext,
        geometry: ExpertBankGeometry,
        cap: usize,
    ) -> Result<Self, EngError> {
        let bank = ExpertBank::new(ctx, geometry, cap)?;
        let slot_bytes = bank.slice_bytes()?.into_iter().max().unwrap_or(0) * Self::BATCH;
        let mut ring = Vec::with_capacity(COLD_RING_DEPTH);
        for _ in 0..COLD_RING_DEPTH {
            ring.push(RingSlot {
                buf: ctx.pinned_buf(slot_bytes)?,
                event: ctx.host_sync_event()?,
                pending: false,
            });
        }
        Ok(Self { bank, cap, ring })
    }

    pub(super) fn cap(&self) -> usize {
        self.cap
    }

    /// The staged gate/up/down stacks for the cold grouped launches.
    pub(super) fn weights(&self) -> (&NativeWeight, &NativeWeight, &NativeWeight) {
        (self.bank.gate(), self.bank.up(), self.bank.down())
    }

    /// Slices per ring batch: consecutive cold channels are contiguous in the staging
    /// stacks (the list is channel-ordered), so one pinned slot carries a batch as one
    /// wide DMA — a 590 KiB copy runs the link at a third of a 2.4 MiB one (measured
    /// 3.4 GB/s per-slice early layers).
    const BATCH: usize = 4;

    /// Stages one chunk layer's cold experts: for each stack (gate, up, down —
    /// stack-major), batches of [`Self::BATCH`] consecutive channels' slices are
    /// gathered mapping → ring slot on the host and queued ring slot → staging as one
    /// DMA on `stream` (enqueue-only; the waits that recycle a ring slot synchronize
    /// only that slot's event). The launches queued behind this on the same stream read
    /// the staged bytes in order.
    pub(super) fn stage(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        cold: &[ChunkColdStage],
        region: &Arc<dyn MappedRegion>,
    ) -> Result<(), EngError> {
        if cold.is_empty() {
            return Ok(());
        }
        let bytes = region.bytes();
        let ColdStaging { bank, cap, ring } = self;
        let [gate_bytes, up_bytes, down_bytes] = bank.slice_bytes()?;
        type ColdStack<'a> = (
            &'a DeviceBuffer,
            usize,
            fn(&ChunkColdStage) -> &Range<usize>,
        );
        let stacks: [ColdStack<'_>; 3] = [
            (bank.gate().buffer(), gate_bytes, |c| &c.gate),
            (bank.up().buffer(), up_bytes, |c| &c.up),
            (bank.down().buffer(), down_bytes, |c| &c.down),
        ];
        let mut at = 0usize;
        for (stack, slice_bytes, range_of) in stacks {
            for batch in cold.chunks(Self::BATCH) {
                let first = usize::from(batch[0].channel);
                if first + batch.len() > *cap {
                    return Err(EngError::BadRequest(format!(
                        "tiered cold staging: channels {first}..{} of {cap}",
                        first + batch.len()
                    )));
                }
                // Consecutive channels, or the batched DMA would scramble slots.
                for (step, entry) in batch.iter().enumerate() {
                    if usize::from(entry.channel) != first + step {
                        return Err(EngError::BadRequest(format!(
                            "tiered cold staging: channel {} follows {} — the staging list is \
                             not channel-ordered",
                            entry.channel, first
                        )));
                    }
                }
                let at_slot = at % ring.len();
                at += 1;
                let slot = &mut ring[at_slot];
                if slot.pending {
                    slot.buf.wait(&slot.event)?;
                    slot.pending = false;
                }
                for (step, entry) in batch.iter().enumerate() {
                    let range = range_of(entry);
                    let slice = bytes.get(range.clone()).ok_or_else(|| {
                        EngError::Checkpoint(format!(
                            "tiered cold staging: expert {} range {range:?} is outside the mapping",
                            entry.expert
                        ))
                    })?;
                    if slice.len() != slice_bytes {
                        return Err(EngError::Checkpoint(format!(
                            "tiered cold staging: expert {} slice holds {} bytes, a slot holds {slice_bytes}",
                            entry.expert,
                            slice.len()
                        )));
                    }
                    slot.buf.write(step * slice_bytes, slice)?;
                }
                let dst = stack.range(first * slice_bytes, batch.len() * slice_bytes)?;
                ctx.copy_from_pinned(stream, &mut slot.buf, 0, dst)?;
                stream.record(&slot.event)?;
                slot.pending = true;
            }
        }
        Ok(())
    }
}

/// The cold staging banks of the chunked prefill, one per distinct record-type triple of the
/// layers: a staging bank is typed like the stacks it serves, so a file that mixes types across
/// layers gets one bank per triple, each of the same depth.
#[derive(Default)]
pub(super) struct ColdSet {
    stagings: Vec<ColdStaging>,
    /// The staging of each layer, `None` when admission built none.
    of_layer: Vec<Option<usize>>,
}

impl ColdSet {
    /// No staging: every miss of a chunk goes to the CPU pool.
    pub(super) fn none() -> Self {
        Self::default()
    }

    /// The set over `stagings`, with the staging each layer uses.
    pub(super) fn new(stagings: Vec<ColdStaging>, of_layer: Vec<Option<usize>>) -> Self {
        Self { stagings, of_layer }
    }

    fn of(&self, layer: usize) -> Option<usize> {
        self.of_layer.get(layer).copied().flatten()
    }

    /// The staging depth of `layer` (0 when admission built none).
    pub(super) fn cap(&self, layer: usize) -> usize {
        self.of(layer)
            .and_then(|index| self.stagings.get(index))
            .map_or(0, ColdStaging::cap)
    }
}

/// The weights of one layer's MoE block that stay in the loaded model: the router, the shared
/// gate vector and the shared expert's three projections.
pub(super) struct LayerParts<'w> {
    pub(super) router: &'w DeviceBuffer,
    pub(super) router_shared: &'w DeviceBuffer,
    pub(super) shared_gate: DenseWeight<'w>,
    pub(super) shared_up: DenseWeight<'w>,
    pub(super) shared_down: DenseWeight<'w>,
}

fn host_error(error: HostError) -> EngError {
    EngError::Backend {
        operation: "tiered_host",
        message: error.to_string(),
    }
}

/// The block-side view of the host: converts the plain route into the host's slices and its
/// plan and errors back, and issues the router-guess prefetch fills of the advice that
/// arrived for this layer (advice exists to be early: it publishes at the token boundary
/// and serves a later token, so issuing it here cannot change this token's result).
struct HostAdapter<'h, 'd> {
    host: &'h mut TieredHost,
    fills: &'d mut dyn BankDevice,
}

impl TieredLayerHost for HostAdapter<'_, '_> {
    fn begin_layer(&mut self, layer: usize, route: &RouteRead) -> Result<LayerPlan, EngError> {
        let plan = self
            .host
            .begin_layer(
                layer,
                &route.ids,
                &route.weights,
                &route.hidden,
                &route.resid,
            )
            .map_err(host_error)?;
        if let Some((target, advice)) = self.host.take_arrived_advice() {
            self.host
                .prefetch(self.fills, target, &advice)
                .map_err(host_error)?;
        }
        Ok(LayerPlan {
            slot_ids: plan.slot_ids,
            device_weights: plan.device_weights,
        })
    }

    fn finish_layer(&mut self, layer: usize) -> Result<Option<Vec<f32>>, EngError> {
        self.host.finish_layer(layer).map_err(host_error)
    }
}

/// The copy stream of the bank fills and the event recorded behind the last fill queued on it.
/// Fills run here, beside the compute stream, so a swap never drains the compute work and the
/// copies of one boundary overlap the next token.
pub(super) struct FillQueue {
    stream: DeviceStream,
    event: DeviceEvent,
    queued: bool,
}

impl Drop for FillQueue {
    fn drop(&mut self) {
        // A copy still reading the host store must finish before the store is released.
        let _ = self.wait();
    }
}

impl FillQueue {
    pub(super) fn new(ctx: &CudaContext) -> Result<Self, EngError> {
        Ok(Self {
            stream: ctx.stream()?,
            event: ctx.host_sync_event()?,
            queued: false,
        })
    }

    /// Waits for every fill queued so far. Nothing is waited when none is queued.
    pub(super) fn wait(&mut self) -> Result<(), EngError> {
        if self.queued {
            self.event.synchronize()?;
            self.queued = false;
        }
        Ok(())
    }
}

/// The device half of a bank change: the three slices of one expert are queued into a slot on
/// the copy stream. A slot becomes readable only when the host has waited the fill and
/// published it, which orders the copy before every launch that reads the slot.
pub(super) struct BankFill<'d> {
    pub(super) banks: &'d [ExpertBank],
    pub(super) queue: &'d mut FillQueue,
}

impl BankDevice for BankFill<'_> {
    fn fill_slot(
        &mut self,
        layer: usize,
        slot: usize,
        ranges: &ExpertRanges,
        region: &Arc<dyn MappedRegion>,
    ) -> Result<(), HostError> {
        let device = |what: String| HostError::Device(what);
        let bank = self
            .banks
            .get(layer)
            .ok_or_else(|| device(format!("no bank for layer {layer}")))?;
        let bytes = region.bytes();
        let cut = |range: &Range<usize>| {
            bytes
                .get(range.clone())
                .ok_or_else(|| device(format!("expert range {range:?} is outside the region")))
        };
        let queue = &mut *self.queue;
        bank.fill(
            &queue.stream,
            slot,
            cut(&ranges.gate)?,
            cut(&ranges.up)?,
            cut(&ranges.down)?,
        )
        .map_err(|error| device(format!("{error:?}")))?;
        queue
            .stream
            .record(&queue.event)
            .map_err(|error| device(format!("{error:?}")))?;
        queue.queued = true;
        Ok(())
    }

    fn wait_fills(&mut self) -> Result<(), HostError> {
        self.queue
            .wait()
            .map_err(|error| HostError::Device(format!("{error:?}")))
    }

    fn defers_publication(&self) -> bool {
        true
    }
}

/// The prefill warm-up's one-shot switch: `Q36_TIERED_PREFILL_WARM=1` arms it for the
/// session, it fires for the first chunk that commits with at least [`WARM_MIN_ROWS`]
/// rows, and it stays off afterwards. A shorter chunk carries too few rows for its last
/// 32 to mean anything.
pub(super) struct WarmGate {
    armed: bool,
}

/// The first chunk size that fires the warm-up.
const WARM_MIN_ROWS: usize = 64;

impl WarmGate {
    pub(super) fn from_env(value: Option<&std::ffi::OsStr>) -> Self {
        Self {
            armed: value == Some(std::ffi::OsStr::new("1")),
        }
    }

    /// True once, for the first chunk of at least [`WARM_MIN_ROWS`] rows.
    pub(super) fn fire(&mut self, rows: usize) -> bool {
        if !self.armed || rows < WARM_MIN_ROWS {
            return false;
        }
        self.armed = false;
        true
    }
}

pub(super) struct TieredRuntime<'w> {
    /// The copy stream the bank fills run on. First, so it drops (and waits its last copy)
    /// before the host releases the memory those copies read.
    fills: FillQueue,
    parts: Vec<LayerParts<'w>>,
    banks: Vec<ExpertBank>,
    scratch: TieredScratch,
    host: TieredHost,
    /// The cold staging banks of the chunked prefill: empty when admission left no spare VRAM
    /// for them (the chunk path then keeps the CPU pool for every miss).
    cold: ColdSet,
    /// The bank depth (slots per layer) every bank was built with.
    slot_count: usize,
    /// The prefill warm-up's one-shot switch (Q36_TIERED_PREFILL_WARM=1).
    warm: WarmGate,
    /// The host waits of the token so far: the layers' and, after `end_token`, the bank fills'.
    syncs: HostSyncs,
    /// The TCAP sync-vs-drain probe's state (Q36_TIERED_PROBE=1 only): the previous
    /// token's device-span event pair, the summed route waits, and a token counter.
    probe_start: Option<crate::kernels::cuda::TimingEvent>,
    probe_end: Option<crate::kernels::cuda::TimingEvent>,
    probe_waits_ns: u128,
    /// Probe: the per-layer host-phase sums (parse, begin, plan, launch, finish) —
    /// the host-paced phases where the 52%-util decode idles the device.
    probe_phases_ns: [u128; 5],
    /// Probe: the host wall of `end_token` (policy decision, bank fills, publish), summed
    /// over the window.
    probe_end_ns: u128,
    probe_tokens: u64,
    /// Probe: one timing event per layer start, layer 1 on (layer 0's start IS
    /// `probe_start`), for the span-interior split of the device timeline.
    probe_layers: Vec<crate::kernels::cuda::TimingEvent>,
    /// Probe: the token-report sum since the last print — bank hits and CPU serves
    /// per token are the bytes/token crossing PCIe.
    probe_report: TokenReport,
    /// Probe: `probe_tokens` at the last counter print, the window's denominator.
    probe_report_base: u64,
    /// Reusable buffers of the chunk route readback and the pool-partial add. A fresh
    /// 15.85 MB pinned allocation (cudaHostAlloc + full memset) whose drop runs a
    /// device-wide synchronize, per layer, measured 5-27 ms/layer at m up to 2,048
    /// (the round-2 panel); these grow only when the piece's m grows.
    route: RouteScratch,
    ledger: crate::family::mem::ExpertLedgerBinding,
}

/// The layout of one layer's route readback inside [`RouteScratch::pinned`].
#[derive(Clone, Copy)]
pub(super) struct RouteLayout {
    pub(super) ids_bytes: usize,
    pub(super) weights_bytes: usize,
    pub(super) total: usize,
}

/// Persistent pinned/device buffers of the chunk route readback and the overflow
/// partial upload (grow-only in `m`; a few tens of MiB, below any admission ledger).
#[derive(Default)]
pub(super) struct RouteScratch {
    pinned: Option<PinnedBuf>,
    event: Option<DeviceEvent>,
    cap: usize,
    partial: Option<PinnedBuf>,
    partial_event: Option<DeviceEvent>,
    partial_cap: usize,
    partial_bytes: Vec<u8>,
    partial_dst: Option<DeviceBuffer>,
    /// `m` ones of f32, the weights of the overflow partial's combine: uploaded once and grown
    /// with `m`, not per layer.
    ones: Option<DeviceBuffer>,
    /// The hidden block's f32 staging, grown with m and refilled per layer.
    hidden_f32: Vec<f32>,
}

impl<'w> TieredRuntime<'w> {
    /// The host bytes this runtime pins: the cold staging ring and the route scratch (the route
    /// readback and the pool-partial upload buffers). The experts themselves are not pinned.
    pub(super) fn pinned_bytes(&self) -> u64 {
        let ring: usize = self
            .cold
            .stagings
            .iter()
            .map(|cold| cold.ring.iter().map(|slot| slot.buf.len()).sum::<usize>())
            .sum();
        let route = self.route.pinned.as_ref().map_or(0, PinnedBuf::len)
            + self.route.partial.as_ref().map_or(0, PinnedBuf::len);
        u64::try_from(ring + route).unwrap_or(u64::MAX)
    }

    pub(super) fn new(
        parts: Vec<LayerParts<'w>>,
        banks: Vec<ExpertBank>,
        scratch: TieredScratch,
        host: TieredHost,
        fills: FillQueue,
        cold: ColdSet,
    ) -> Result<Self, EngError> {
        if parts.len() != banks.len() {
            return Err(EngError::BadRequest(format!(
                "tiered runtime: {} layers of weights but {} banks",
                parts.len(),
                banks.len()
            )));
        }
        let slot_count = banks.first().map(ExpertBank::slots_of).unwrap_or(0);
        Ok(Self {
            parts,
            banks,
            scratch,
            host,
            fills,
            cold,
            slot_count,
            warm: WarmGate::from_env(std::env::var_os("Q36_TIERED_PREFILL_WARM").as_deref()),
            syncs: HostSyncs::default(),
            probe_start: None,
            probe_end: None,
            probe_waits_ns: 0,
            probe_phases_ns: [0; 5],
            probe_end_ns: 0,
            probe_tokens: 0,
            probe_layers: Vec::new(),
            probe_report: TokenReport::default(),
            probe_report_base: 0,
            route: RouteScratch::default(),
            ledger: Default::default(),
        })
    }

    pub(super) fn attach_ledger(&mut self, ledger: &Arc<crate::family::mem::ResourceLedger>) {
        let cold: u64 = self
            .cold
            .stagings
            .iter()
            .map(|s| s.bank.total_bytes())
            .sum();
        let banks_total: u64 = self.banks.iter().map(|b| b.total_bytes()).sum();
        let mut occ = self.host.occupancy_summary();
        occ.resident_bytes = occ.resident_bytes.max(banks_total);
        self.ledger
            .bind(ledger, banks_total, cold, self.pinned_bytes(), occ, false);
    }

    fn sync_ledger(&self) {
        let cold: u64 = self
            .cold
            .stagings
            .iter()
            .map(|s| s.bank.total_bytes())
            .sum();
        let banks_total: u64 = self.banks.iter().map(|b| b.total_bytes()).sum();
        let mut occ = self.host.occupancy_summary();
        occ.resident_bytes = occ.resident_bytes.max(banks_total);
        self.ledger.sync_with(occ, cold, self.pinned_bytes(), false);
    }

    /// The weights of `layer` for any MoE launch — the per-token block today, the chunk
    /// arm of batched prefill (MR #20 slice 4) tomorrow: the router and shared parts from
    /// the loaded model, the three BANK stacks in place of the full-depth stacks.
    pub(super) fn layer_weights(&self, layer: usize) -> Result<MoeLayerWeights<'_>, EngError> {
        let missing = || EngError::BadRequest(format!("tiered runtime: layer {layer} has no bank"));
        let (parts, bank) = (
            self.parts.get(layer).ok_or_else(missing)?,
            self.banks.get(layer).ok_or_else(missing)?,
        );
        Ok(MoeLayerWeights {
            router: parts.router,
            router_shared: parts.router_shared,
            gate: StackWeights::Native(bank.gate()),
            up: StackWeights::Native(bank.up()),
            down: StackWeights::Native(bank.down()),
            shared_gate: parts.shared_gate,
            shared_up: parts.shared_up,
            shared_down: parts.shared_down,
        })
    }

    /// The types of each layer's shared and routed projections as loaded, for the chunk path's
    /// checks: every weight is read in the type its file stores.
    pub(super) fn types(&self) -> Vec<super::prefill::TieredTypes> {
        let of = |weight: &DenseWeight<'_>| match weight {
            DenseWeight::Native(native) => Some(native.quant()),
            _ => None,
        };
        self.parts
            .iter()
            .zip(&self.banks)
            .map(|(part, bank)| super::prefill::TieredTypes {
                shared: [
                    of(&part.shared_gate),
                    of(&part.shared_up),
                    of(&part.shared_down),
                ],
                routed: [
                    Some(bank.gate().quant()),
                    Some(bank.up().quant()),
                    Some(bank.down().quant()),
                ],
            })
            .collect()
    }

    /// The bank depth every layer was built with (the tiered plan's slots per layer).
    pub(super) fn slots(&self) -> usize {
        self.banks.first().map(|_| self.slot_count).unwrap_or(0)
    }

    /// The router buffers of `layer` (the raw F32 matrix and the shared gate),
    /// at the parts' 'w lifetime — the chunk's router stage reads them.
    pub(super) fn router_of(
        &self,
        layer: usize,
    ) -> Result<
        (
            &'w crate::kernels::cuda::DeviceBuffer,
            &'w crate::kernels::cuda::DeviceBuffer,
        ),
        EngError,
    > {
        let parts = self.parts.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("tiered runtime: layer {layer} has no parts"))
        })?;
        Ok((parts.router, parts.router_shared))
    }

    /// Starts the grouped pool serving of a chunk layer's misses (the delegate to
    /// the host's `start_chunk_pool`): one GroupedExpertJob per DISTINCT missed expert,
    /// started BEFORE the GPU stages so the CPU work overlaps them.
    pub(super) fn start_chunk_pool(
        &mut self,
        layer: usize,
        misses: &[super::super::tiered::host::ChunkMissGroup],
        block: &[f32],
        m: usize,
    ) -> Result<
        Option<super::super::tiered::cpu_pool::PendingChunk>,
        super::super::tiered::host::HostError,
    > {
        self.host.start_chunk_pool(layer, misses, block, m)
    }

    /// Enqueues the batched route readback (ids, weights, normed rows) into the
    /// REUSABLE pinned buffer, growing it only when the piece's `m` grows.
    #[allow(clippy::too_many_arguments)] // The buffer ranges and their shape form one transfer.
    pub(super) fn route_enqueue(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        ids: DeviceRange<'_>,
        weights: DeviceRange<'_>,
        x2: DeviceRange<'_>,
        m: usize,
        top_k: usize,
        hidden: usize,
    ) -> Result<RouteLayout, EngError> {
        let layout = RouteLayout {
            ids_bytes: m * top_k * 4,
            weights_bytes: m * top_k * 4,
            total: m * (2 * top_k + hidden) * 4,
        };
        if self.route.cap < layout.total {
            self.route.pinned = Some(ctx.pinned_buf(layout.total)?);
            self.route.cap = layout.total;
        }
        let pinned = self
            .route
            .pinned
            .as_mut()
            .expect("the route buffer was just grown");
        ctx.copy_to_pinned(stream, ids, pinned, 0)?;
        ctx.copy_to_pinned(stream, weights, pinned, layout.ids_bytes)?;
        // The normed row the CPU experts read: the router's x2 (the post-norm hidden).
        ctx.copy_to_pinned(stream, x2, pinned, layout.ids_bytes + layout.weights_bytes)?;
        let event = match &self.route.event {
            Some(event) => event,
            None => {
                self.route.event = Some(ctx.host_sync_event()?);
                self.route.event.as_ref().expect("just created")
            }
        };
        stream.record(event)?;
        Ok(layout)
    }

    /// Waits the readback and parses ONLY the ids and weights (the hidden block stays
    /// in pinned memory — the pool reads it through [`Self::pool_dispatch`]).
    pub(super) fn route_finish(
        &mut self,
        layout: RouteLayout,
    ) -> Result<(Vec<i32>, Vec<f32>), EngError> {
        let route = &mut self.route;
        let (pinned, event) = (
            route.pinned.as_mut().expect("route_enqueue ran first"),
            route.event.as_ref().expect("route_enqueue ran first"),
        );
        pinned.wait(event)?;
        let mut raw = vec![0u8; layout.ids_bytes + layout.weights_bytes];
        pinned.read(0, &mut raw)?;
        let floats = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect()
        };
        let ints = |bytes: &[u8]| -> Vec<i32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| i32::from_le_bytes(*w))
                .collect()
        };
        Ok((
            ints(&raw[..layout.ids_bytes]),
            floats(&raw[layout.ids_bytes..]),
        ))
    }

    /// Dispatches the overflow pool jobs with the hidden block read out of the pinned
    /// route buffer through the word-wide `read_f32` (the per-byte read plus per-value
    /// f32 conversion of 3.9 M values measured 4-15 ms/layer at m 1,922 — the round-2
    /// panel's MoeStart decomposition). Skips the read entirely when there is no
    /// overflow (the pool is hidden's only consumer).
    pub(super) fn pool_dispatch(
        &mut self,
        layer: usize,
        misses: &[super::super::tiered::host::ChunkMissGroup],
        layout: RouteLayout,
        m: usize,
    ) -> Result<Option<super::super::tiered::cpu_pool::PendingChunk>, EngError> {
        let values = (layout.total - layout.ids_bytes - layout.weights_bytes) / 4;
        let block: &[f32] = if misses.is_empty() {
            &[]
        } else {
            let route = &mut self.route;
            route.hidden_f32.resize(values, 0.0);
            let pinned = route.pinned.as_mut().expect("route_enqueue ran first");
            // `route_finish` already waited the readback's event, which releases the
            // buffer's pending copy — `read_f32` refuses only while one is outstanding
            // (and `wait` refuses when none is).
            pinned.read_f32(
                layout.ids_bytes + layout.weights_bytes,
                &mut route.hidden_f32,
            )?;
            &route.hidden_f32
        };
        self.host
            .start_chunk_pool(layer, misses, block, m)
            .map_err(|e| EngError::Backend {
                operation: "tiered_chunk_pool",
                message: e.to_string(),
            })
    }

    /// Uploads the pool partial through the REUSED pinned staging and device buffer
    /// and adds it in place (1.0 * partial, top_k 1) — the pageable `ctx.upload` per
    /// layer (fresh device alloc + 15.7 MB pageable copy + device free) was the
    /// MoeCombine interval's growth to 14.8 ms/layer at m 1,922.
    pub(super) fn add_pool_partial(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        res: DeviceRange<'_>,
        partial: &[f32],
        m: usize,
        hidden: usize,
    ) -> Result<(), EngError> {
        let bytes = m * hidden * 4;
        self.route.partial_bytes.clear();
        self.route.partial_bytes.reserve(bytes);
        for value in partial {
            self.route
                .partial_bytes
                .extend_from_slice(&value.to_le_bytes());
        }
        if self.route.partial_cap < bytes {
            self.route.partial = Some(ctx.pinned_buf(bytes)?);
            self.route.partial_cap = bytes;
            self.route.partial_dst = None;
            // A fresh buffer holds no outstanding copy; `wait` refuses without one.
            self.route.partial_event = None;
        }
        {
            let route = &mut self.route;
            let event = route.partial_event.as_ref();
            let pinned = route.partial.as_mut().expect("just grown");
            // Steady state: the previous layer's copy_from_pinned is the only
            // outstanding transfer and this wait releases it (a no-op for the
            // device — long complete — but it clears the write refusal).
            if let Some(event) = event {
                pinned.wait(event)?;
            }
            pinned.write(0, &route.partial_bytes)?;
        }
        // The destination grows only with m; the first copy allocates it.
        if self
            .route
            .partial_dst
            .as_ref()
            .is_none_or(|dst| dst.bytes() < bytes)
        {
            self.route.partial_dst = Some(ctx.upload(&self.route.partial_bytes)?);
        } else {
            let dst_range = self
                .route
                .partial_dst
                .as_ref()
                .expect("checked above")
                .range(0, bytes)?;
            let pinned = self.route.partial.as_mut().expect("grown above");
            ctx.copy_from_pinned(stream, pinned, 0, dst_range)?;
            let event = match &self.route.partial_event {
                Some(event) => event,
                None => {
                    self.route.partial_event = Some(ctx.host_sync_event()?);
                    self.route.partial_event.as_ref().expect("just created")
                }
            };
            stream.record(event)?;
        }
        let ones_bytes = m * 4;
        if self
            .route
            .ones
            .as_ref()
            .is_none_or(|ones| ones.bytes() < ones_bytes)
        {
            let ones: Vec<u8> = [0x00, 0x00, 0x80, 0x3f].repeat(m); // 1.0f32 LE
            self.route.ones = Some(ctx.upload(&ones)?);
        }
        let ones_buf = self.route.ones.as_ref().expect("grown above");
        let down = self
            .route
            .partial_dst
            .as_ref()
            .expect("grown above")
            .range(0, bytes)?;
        ctx.moe_combine(
            stream,
            crate::kernels::cuda::resident::moe_combine::CombineCall {
                shape: crate::kernels::cuda::resident::moe_combine::CombineShape {
                    m,
                    n: hidden,
                    top_k: 1,
                    ld_down: hidden,
                },
                res,
                down,
                weights: ones_buf.range(0, ones_bytes)?,
                shared: None,
                out: crate::kernels::cuda::resident::moe_combine::CombineOut::InPlace,
            },
        )?;
        Ok(())
    }

    /// The M-row classification delegate: the chunk arm's route readback flows through
    /// the host's `begin_chunk_layer`, with the cold staging's capacity as the cut.
    pub(super) fn begin_chunk(
        &mut self,
        layer: usize,
        rows: &[super::super::tiered::host::ChunkRouteRow],
    ) -> Result<
        (
            super::super::tiered::host::ChunkLayerPlanHost,
            Vec<super::super::tiered::host::ChunkMissGroup>,
            Vec<super::super::tiered::host::ChunkColdStage>,
        ),
        super::super::tiered::host::HostError,
    > {
        let allocated = self.cold.cap(layer);
        // Experiment: trade fewer PCIe expert transfers for more CPU overflow work.
        // The allocation, admission charge and launch bank depth remain unchanged.
        static LIMIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let limit = LIMIT.get_or_init(|| {
            std::env::var("Q36_TIERED_COLD_LIMIT")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
        });
        // Opt-in short-chunk cap: leave the ordinary limit as a hard ceiling,
        // but avoid staging as many experts for chunks with less reuse. This
        // changes only classification; the existing per-expert minimum-use
        // filter, allocated bank and admission charge are unchanged.
        static SHORT_LIMIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let short_limit = SHORT_LIMIT.get_or_init(|| {
            std::env::var("Q36_TIERED_COLD_SHORT_LIMIT")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
        });
        let cap =
            super::super::tiered::host::chunk_cold_cap(allocated, *limit, *short_limit, rows.len());
        if short_limit.is_some() && layer == 0 {
            eprintln!("tiered-cold-short-limit: rows {} using {cap}", rows.len());
        }
        if limit.is_some() && layer == 0 {
            eprintln!("tiered-cold-limit: allocated {allocated} using {cap}");
        }
        self.host.begin_chunk_layer(layer, rows, cap)
    }

    /// The configured tiered pool timeout, so chunk joins wait the same budget
    /// the decode path does (not a hard-coded wall-clock of their own).
    pub(super) fn pool_timeout(&self) -> std::time::Duration {
        self.host.pool_timeout()
    }

    /// The checkpoint mapping the cold staging fill gathers its slices from.
    pub(super) fn cold_region(&self) -> Arc<dyn MappedRegion> {
        self.host.cold_region()
    }

    /// Queues one layer's cold staging fills (the delegate over [`ColdStaging::stage`]);
    /// a no-op without a staging bank or cold experts.
    pub(super) fn stage_cold(
        &mut self,
        layer: usize,
        ctx: &CudaContext,
        stream: &DeviceStream,
        cold: &[super::super::tiered::host::ChunkColdStage],
        region: &Arc<dyn MappedRegion>,
    ) -> Result<(), EngError> {
        if let Some(index) = self.cold.of(layer)
            && let Some(staging) = self.cold.stagings.get_mut(index)
        {
            staging.stage(ctx, stream, cold, region)?;
        }
        Ok(())
    }

    /// The cold staging stacks for the cold grouped launches, borrowed beside the banks'
    /// own in `layer_weights`.
    pub(super) fn cold_weights(
        &self,
        layer: usize,
    ) -> Result<(&NativeWeight, &NativeWeight, &NativeWeight), EngError> {
        let staging = self
            .cold
            .of(layer)
            .and_then(|index| self.cold.stagings.get(index))
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "tiered runtime: layer {layer} has no cold staging bank"
                ))
            })?;
        Ok(staging.weights())
    }

    /// Runs the MoE block of `layer` with the host decision between the router and the experts.
    /// The weights construction stays inline: block borrow of `scratch`/`host` beside an
    /// immutable `self` is the disjoint-field shape the accessor cannot express.
    pub(super) fn run_layer(
        &mut self,
        launch: &Launch<'_>,
        layer: usize,
        bufs: &MoeBuffers<'_>,
        dims: &MoeDims,
    ) -> Result<(), EngError> {
        if layer == 0 && super::moe::tiered::tiered_probe() {
            // Close the previous token: device span vs the summed route waits. The
            // waits minus the span (clamped at zero) is the SYNC share TCAP could
            // remove; anything the span covers is drain that returns at the boundary.
            if let (Some(start), Some(end)) = (self.probe_start.take(), self.probe_end.take()) {
                // The end event completed long ago (the whole boundary ran since);
                // elapsed on a completed event needs no host sync.
                let span_ms = start.elapsed_ms_since(&end)?;
                let waits_ms = self.probe_waits_ns as f32 / 1e6;
                let sync_ms = (waits_ms - span_ms).max(0.0);
                // The layer-duration stats: consecutive deltas over the layer start
                // events (layer 1 on) plus the token-end event cover every layer.
                let mut count = 0usize;
                let (mut sum, mut min, mut max) = (0.0f32, f32::INFINITY, 0.0f32);
                let mut prev = &start;
                for event in self.probe_layers.iter().chain(std::iter::once(&end)) {
                    let ms = prev.elapsed_ms_since(event)?;
                    count += 1;
                    sum += ms;
                    min = min.min(ms);
                    max = max.max(ms);
                    prev = event;
                }
                self.probe_layers.clear();
                self.probe_tokens += 1;
                if self.probe_tokens % 50 == 1 {
                    let window = (self.probe_tokens - self.probe_report_base).max(1);
                    let per_token = |n: u32| n as f32 / window as f32;
                    let report = std::mem::take(&mut self.probe_report);
                    let (avg_ms, min_ms, max_ms) = if count > 0 {
                        (sum / count as f32, min, max)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let [parse, begin, plan, launch, finish] = self.probe_phases_ns;
                    let phase_ms = |ns: u128| ns as f32 / 1e6 / window as f32;
                    let expert_bytes = self
                        .banks
                        .first()
                        .and_then(|bank| bank.slice_bytes().ok())
                        .map_or(0, |slices| slices.iter().sum::<usize>());
                    let moved_mb =
                        |fills: u32| fills as f32 * expert_bytes as f32 / 1e6 / window as f32;
                    let end_ms = phase_ms(self.probe_end_ns);
                    // Bytes the boundary swaps and the guess prefetch moved to the card per token,
                    // and the rate the boundary achieved over them.
                    let swap_gbs = if end_ms > 0.0 {
                        moved_mb(report.swaps) / end_ms
                    } else {
                        0.0
                    };
                    eprintln!(
                        "tcap-probe-xfer: window {} end_token_ms/tok {:.3} swap_MB/tok {:.2} swap_GBps {:.2} guess_fills/tok {:.2} guess_evicts/tok {:.2} guess_recall {}/{} miss_MB/tok {:.2} expert_bytes {}",
                        window,
                        end_ms,
                        moved_mb(report.swaps),
                        swap_gbs,
                        per_token(report.guess_fills),
                        per_token(report.guess_evicts),
                        report.guess_hits,
                        report.guess_samples,
                        moved_mb(report.cpu_served),
                        expert_bytes,
                    );
                    eprintln!(
                        "tcap-probe: token {} device_span_ms {:.2} waits_ms {:.2} sync_share_ms {:.2} layer_ms avg {:.3} min {:.3} max {:.3} hits/tok {:.2} cpu_served/tok {:.2} swaps/tok {:.2} host_ms/tok parse {:.2} begin {:.2} plan {:.2} launch {:.2} finish {:.2}",
                        self.probe_tokens,
                        span_ms,
                        waits_ms,
                        sync_ms,
                        avg_ms,
                        min_ms,
                        max_ms,
                        per_token(report.bank_hits),
                        per_token(report.cpu_served),
                        per_token(report.swaps),
                        phase_ms(parse),
                        phase_ms(begin),
                        phase_ms(plan),
                        phase_ms(launch),
                        phase_ms(finish),
                    );
                    self.probe_phases_ns = [0; 5];
                    self.probe_end_ns = 0;
                    self.probe_report_base = self.probe_tokens;
                }
                self.probe_waits_ns = 0;
            }
            let start = launch.ctx.event_timing()?;
            launch.stream.record_timing(&start)?;
            self.probe_start = Some(start);
        }
        let missing = || EngError::BadRequest(format!("tiered runtime: layer {layer} has no bank"));
        let (parts, bank) = (
            self.parts.get(layer).ok_or_else(missing)?,
            self.banks.get(layer).ok_or_else(missing)?,
        );
        let weights = MoeLayerWeights {
            router: parts.router,
            router_shared: parts.router_shared,
            gate: StackWeights::Native(bank.gate()),
            up: StackWeights::Native(bank.up()),
            down: StackWeights::Native(bank.down()),
            shared_gate: parts.shared_gate,
            shared_up: parts.shared_up,
            shared_down: parts.shared_down,
        };
        let mut block = TieredBlock {
            weights: &weights,
            bufs,
            scratch: &mut self.scratch,
            dims,
        };
        let mut fills = BankFill {
            banks: &self.banks,
            queue: &mut self.fills,
        };
        let made = run_moe_block_tiered(
            launch,
            &mut HostAdapter {
                host: &mut self.host,
                fills: &mut fills,
            },
            layer,
            &mut block,
        )?;
        self.syncs.add(made);
        if super::moe::tiered::tiered_probe() {
            // The per-layer route wait sample landed in the scratch's cell.
            self.probe_waits_ns += self.scratch.probe_route_ns.get() as u128;
            self.scratch.probe_route_ns.set(0);
            let scratch = &self.scratch;
            for (sum, cell) in self.probe_phases_ns.iter_mut().zip([
                scratch.probe_parse_ns.get(),
                scratch.probe_begin_ns.get(),
                scratch.probe_plan_ns.get(),
                scratch.probe_launch_ns.get(),
                scratch.probe_finish_ns.get(),
            ]) {
                *sum += cell as u128;
            }
            // The next layer's start event: layer 0's start IS probe_start.
            if layer > 0 {
                let event = launch.ctx.event_timing()?;
                launch.stream.record_timing(&event)?;
                self.probe_layers.push(event);
            }
            let layers = self.parts.len();
            if layer + 1 == layers {
                let end = launch.ctx.event_timing()?;
                launch.stream.record_timing(&end)?;
                self.probe_end = Some(end);
            }
        }
        Ok(())
    }

    pub(super) fn preload(&mut self) -> Result<usize, EngError> {
        let mut fills = BankFill {
            banks: &self.banks,
            queue: &mut self.fills,
        };
        let n = self.host.preload_all(&mut fills).map_err(host_error)?;
        self.sync_ledger();
        Ok(n)
    }

    pub(super) fn abort_token(&mut self) {
        self.host.abort_token();
        self.syncs = HostSyncs::default();
    }

    /// The host waits of the token that just ended (layers and fills), and zero for the next one.
    pub(super) fn take_syncs(&mut self) -> HostSyncs {
        std::mem::take(&mut self.syncs)
    }

    pub(super) fn end_token(&mut self) -> Result<TokenReport, EngError> {
        let mut fills = BankFill {
            banks: &self.banks,
            queue: &mut self.fills,
        };
        let end_t0 = std::time::Instant::now();
        let report = self.host.end_token(&mut fills).map_err(host_error)?;
        if super::moe::tiered::tiered_probe() {
            self.probe_end_ns += end_t0.elapsed().as_nanos();
            self.probe_report.merge(&report);
        }
        self.sync_ledger();
        Ok(report)
    }

    /// The prefill warm-up, once per session after a chunk commits
    /// (Q36_TIERED_PREFILL_WARM=1): the commit's revalidation synchronized the compute
    /// stream, so the chunk's bank readers are done before any fill overwrites a slot.
    /// Returns the swaps it made.
    pub(super) fn warm_after_prefill(&mut self, rows: usize) -> Result<usize, EngError> {
        if !self.warm.fire(rows) {
            return Ok(0);
        }
        let start = std::time::Instant::now();
        let mut fills = BankFill {
            banks: &self.banks,
            queue: &mut self.fills,
        };
        let swaps = self.host.warm_prefill(&mut fills).map_err(host_error)?;
        eprintln!(
            "tiered-prefill-warm: {swaps} swaps in {:.1} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        Ok(swaps)
    }
}

#[cfg(test)]
mod warm_gate_tests {
    use super::{WARM_MIN_ROWS, WarmGate};

    #[test]
    fn the_warm_gate_fires_once_and_only_for_a_chunk_of_the_minimum_rows() {
        assert_eq!(WARM_MIN_ROWS, 64, "the documented minimum");
        let mut gate = WarmGate::from_env(Some(std::ffi::OsStr::new("1")));
        assert!(!gate.fire(WARM_MIN_ROWS - 1));
        assert!(gate.fire(WARM_MIN_ROWS));
        assert!(!gate.fire(4096), "the warm-up runs once per session");
    }

    #[test]
    fn only_one_arms_the_warm_gate() {
        for value in ["0", "true", "yes", ""] {
            let mut gate = WarmGate::from_env(Some(std::ffi::OsStr::new(value)));
            assert!(!gate.fire(4096), "{value:?}");
        }
        let mut unset = WarmGate::from_env(None);
        assert!(!unset.fire(4096));
    }
}
