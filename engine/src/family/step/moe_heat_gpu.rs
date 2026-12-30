//! Stream-ordered GPU-resident routed-MoE hit counter observer with double-buffered async epoch
//! handoff (`FIFI_MOE_HEAT_TELEMETRY=gpu`).
//!
//! Design properties:
//! - **Zero CUDA Graph recaptures**: allocates one fixed `dev_counters` buffer (`2 * layers *
//!   experts * 4` bytes: decode monotonic wrapping `u32` counters followed by prefill monotonic
//!   wrapping `u32` counters). Decode graphs bake fixed counter addresses once and never recapture
//!   across epoch boundaries.
//! - **Race-free point-in-time snapshots**: `copy_to_pinned` is enqueued on the compute stream
//!   strictly between steps/graph replays. CUDA stream ordering guarantees all `atomicAdd` writes
//!   from step `k` complete before the D2H snapshot begins, and the snapshot completes before step
//!   `k + 1` writes again.
//! - **Zero per-layer or per-step host synchronization**: double-buffered [`PinnedBuf`] slots
//!   paired with [`DeviceEvent`]s are polled non-blockingly via [`PinnedBuf::try_wait`] in strict
//!   FIFO submission order.

use std::cell::RefCell;
use std::time::Instant;

use crate::EngError;
use crate::family::mem::moe_heat::{
    MoeHeatConfig, MoeHeatCountsSnapshot, MoeHeatEpochTracker, MoeHeatGeometry, MoeHeatGpuStats,
    MoeHeatMode, MoeHeatReport, MoeHeatTracker, MonotonicCounterDiffer,
};
use crate::family::step::expert_store::routed_stack_entries;
use crate::family::step::recipe::Layer;
use crate::kernels::cuda::resident::moe_heat_tally::{
    MAX_MOE_HEAT_TALLY_EXPERTS, MoeHeatTallyCall,
};
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, PinnedBuf,
};

struct EpochSlot {
    pinned: PinnedBuf,
    event: DeviceEvent,
    /// Monotonic submission sequence (`Some(seq)` while DMA is in flight, `None` while idle).
    in_flight_seq: Option<u64>,
    /// CUDA stream ID that recorded `event` for the in-flight snapshot.
    stream_id: u64,
    /// Snapshot of monotonic host-routed decode/prefill totals captured alongside `pinned`.
    host_decode_snap: Vec<u32>,
    host_prefill_snap: Vec<u32>,
}

/// Model-agnostic CUDA routed-MoE counter observer owned by a resident step (`LoopStep`).
pub(crate) struct GpuMoeHeatObserver {
    geom: MoeHeatGeometry,
    cfg: MoeHeatConfig,
    /// Fixed device buffer `[decode: phase_bytes | prefill: phase_bytes]`, zeroed once at startup.
    dev_counters: DeviceBuffer,
    phase_bytes: usize,
    total_bytes: usize,
    slots: [EpochSlot; 2],
    next_slot: usize,
    next_seq: u64,
    differ: MonotonicCounterDiffer,
    epoch_tracker: MoeHeatEpochTracker,
    scratch_bytes: Vec<u8>,
    scratch_decode: Vec<u32>,
    scratch_prefill: Vec<u32>,
    /// Monotonic wrapping host-routed hit totals (folded into GPU snapshots so layers running on
    /// host-routed streamed/compacted paths still feed `epoch_tracker`).
    host_decode_total: Vec<u32>,
    host_prefill_total: Vec<u32>,
    pending_decode_steps: usize,
    epochs_enqueued: u64,
    epochs_completed: u64,
    epochs_skipped_busy: u64,
    handoff_us_sum: u64,
    handoff_us_max: u64,
    graph_captures: u64,
    graph_replays: u64,
}

impl GpuMoeHeatObserver {
    pub(crate) fn new(
        ctx: &CudaContext,
        geom: MoeHeatGeometry,
        cfg: MoeHeatConfig,
    ) -> Result<Self, EngError> {
        let epoch_tracker = MoeHeatEpochTracker::new(geom, cfg)?;
        if geom.experts_per_layer > MAX_MOE_HEAT_TALLY_EXPERTS {
            return Err(EngError::BadRequest(format!(
                "moe_heat_gpu: experts_per_layer ({}) exceeds tally kernel limit ({MAX_MOE_HEAT_TALLY_EXPERTS})",
                geom.experts_per_layer
            )));
        }
        let total_experts = geom.total_experts()?;
        let phase_bytes = total_experts
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| EngError::BadRequest("moe_heat_gpu: phase bytes overflow".to_owned()))?;
        let total_bytes = phase_bytes
            .checked_mul(2)
            .ok_or_else(|| EngError::BadRequest("moe_heat_gpu: total bytes overflow".to_owned()))?;
        let dev_counters = ctx.upload(&vec![0u8; total_bytes])?;
        let slot0 = EpochSlot {
            pinned: ctx.pinned_buf(total_bytes)?,
            event: ctx.event()?,
            in_flight_seq: None,
            stream_id: 0,
            host_decode_snap: vec![0u32; total_experts],
            host_prefill_snap: vec![0u32; total_experts],
        };
        let slot1 = EpochSlot {
            pinned: ctx.pinned_buf(total_bytes)?,
            event: ctx.event()?,
            in_flight_seq: None,
            stream_id: 0,
            host_decode_snap: vec![0u32; total_experts],
            host_prefill_snap: vec![0u32; total_experts],
        };
        Ok(Self {
            geom,
            cfg,
            dev_counters,
            phase_bytes,
            total_bytes,
            slots: [slot0, slot1],
            next_slot: 0,
            next_seq: 1,
            differ: MonotonicCounterDiffer::new(total_experts),
            epoch_tracker,
            scratch_bytes: vec![0u8; total_bytes],
            scratch_decode: vec![0u32; total_experts],
            scratch_prefill: vec![0u32; total_experts],
            host_decode_total: vec![0u32; total_experts],
            host_prefill_total: vec![0u32; total_experts],
            pending_decode_steps: 0,
            epochs_enqueued: 0,
            epochs_completed: 0,
            epochs_skipped_busy: 0,
            handoff_us_sum: 0,
            handoff_us_max: 0,
            graph_captures: 0,
            graph_replays: 0,
        })
    }

    /// Enqueues the CUDA-Graph-capturable device counter tally for one routed layer pass.
    pub(crate) fn tally_layer(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        routed_layer: usize,
        is_prefill: bool,
        ids: DeviceRange<'_>,
        total_ids: usize,
    ) -> Result<(), EngError> {
        if routed_layer >= self.geom.layers || total_ids == 0 {
            return Ok(());
        }
        let layer_bytes = self.geom.experts_per_layer * size_of::<u32>();
        let phase_offset = if is_prefill { self.phase_bytes } else { 0 };
        let offset = phase_offset + routed_layer * layer_bytes;
        let counts = self.dev_counters.range(offset, layer_bytes)?;
        ctx.moe_heat_tally(
            stream,
            MoeHeatTallyCall {
                ids,
                counts,
                total_ids,
                n_expert: self.geom.experts_per_layer,
            },
        )
    }

    pub(crate) fn record_graph_step(&mut self, captured: bool, replayed: bool) {
        if captured {
            self.graph_captures += 1;
        }
        if replayed {
            self.graph_replays += 1;
        }
    }

    /// Accumulates host-routed expert hits for one routed layer pass. Callers use it for a layer on
    /// a host-routed streamed/compacted path instead of GPU-routed `tally_layer`.
    pub(crate) fn observe_host_ids(&mut self, routed_layer: usize, is_prefill: bool, ids: &[i32]) {
        if routed_layer >= self.geom.layers || ids.is_empty() {
            return;
        }
        let base = routed_layer * self.geom.experts_per_layer;
        let totals = if is_prefill {
            &mut self.host_prefill_total
        } else {
            &mut self.host_decode_total
        };
        for &raw_id in ids {
            if let Ok(eid) = usize::try_from(raw_id)
                && eid < self.geom.experts_per_layer
            {
                let slot = &mut totals[base + eid];
                *slot = slot.wrapping_add(1);
            }
        }
    }

    /// Non-blocking harvest of completed pinned snapshots in strict FIFO submission order.
    pub(crate) fn harvest_ready(&mut self) -> Result<usize, EngError> {
        let mut harvested = 0usize;
        loop {
            // Pick the in-flight slot with the smallest submission sequence so wrapping diffs are
            // always strictly monotonic.
            let oldest = match (self.slots[0].in_flight_seq, self.slots[1].in_flight_seq) {
                (Some(s0), Some(s1)) => Some(if s0 <= s1 { 0 } else { 1 }),
                (Some(_), None) => Some(0),
                (None, Some(_)) => Some(1),
                (None, None) => None,
            };
            let Some(idx) = oldest else {
                break;
            };
            let ready = {
                let slot = &mut self.slots[idx];
                slot.pinned.try_wait(&slot.event)?
            };
            if !ready {
                break;
            }
            let started = Instant::now();
            self.slots[idx].pinned.read(0, &mut self.scratch_bytes)?;
            self.slots[idx].in_flight_seq = None;

            let (dec_bytes, pre_bytes) = self.scratch_bytes.split_at(self.phase_bytes);
            let slot = &self.slots[idx];
            for ((dst, chunk), &host) in self
                .scratch_decode
                .iter_mut()
                .zip(dec_bytes.as_chunks::<4>().0)
                .zip(&slot.host_decode_snap)
            {
                *dst = u32::from_le_bytes(*chunk).wrapping_add(host);
            }
            for ((dst, chunk), &host) in self
                .scratch_prefill
                .iter_mut()
                .zip(pre_bytes.as_chunks::<4>().0)
                .zip(&slot.host_prefill_snap)
            {
                *dst = u32::from_le_bytes(*chunk).wrapping_add(host);
            }
            let (dec_delta, pre_delta) = self
                .differ
                .diff_snapshot(&self.scratch_decode, &self.scratch_prefill);
            self.epoch_tracker.ingest_epoch_deltas(dec_delta, pre_delta);

            let us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            self.handoff_us_sum = self.handoff_us_sum.saturating_add(us);
            self.handoff_us_max = self.handoff_us_max.max(us);
            self.epochs_completed += 1;
            harvested += 1;
        }
        Ok(harvested)
    }

    /// Inserts a zero-host-sync GPU event wait on `stream` for any in-flight snapshot submitted on
    /// a different CUDA stream. This prevents cross-stream races on `dev_counters`. It also
    /// preserves strict monotonic snapshot ordering across multi-stream families (for example,
    /// Inkling2 prefill versus decode streams). Call it outside CUDA Graph capture.
    pub(crate) fn wait_other_streams(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let cur = stream.id();
        for slot in &self.slots {
            if slot.in_flight_seq.is_some() && slot.stream_id != cur {
                stream.wait(&slot.event)?;
            }
        }
        Ok(())
    }

    /// Called after each decode step or prefill call (outside CUDA Graph capture). Polls any
    /// ready pinned snapshot non-blockingly. At an epoch boundary, it enqueues a new
    /// stream-ordered snapshot.
    pub(crate) fn on_step_end(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        is_prefill: bool,
    ) -> Result<(), EngError> {
        let _ = self.harvest_ready()?;
        let trigger = if is_prefill {
            true
        } else {
            self.pending_decode_steps += 1;
            self.pending_decode_steps >= self.cfg.epoch_steps
        };
        if !trigger {
            return Ok(());
        }
        let idx = self.next_slot;
        if self.slots[idx].in_flight_seq.is_some() {
            self.epochs_skipped_busy += 1;
            return Ok(());
        }
        self.wait_other_streams(stream)?;
        let src = self.dev_counters.range(0, self.total_bytes)?;
        ctx.copy_to_pinned(stream, src, &mut self.slots[idx].pinned, 0)?;
        stream.record(&self.slots[idx].event)?;
        self.slots[idx]
            .host_decode_snap
            .copy_from_slice(&self.host_decode_total);
        self.slots[idx]
            .host_prefill_snap
            .copy_from_slice(&self.host_prefill_total);
        self.slots[idx].in_flight_seq = Some(self.next_seq);
        self.slots[idx].stream_id = stream.id();
        self.next_seq = self.next_seq.saturating_add(1);
        self.next_slot ^= 1;
        self.epochs_enqueued += 1;
        if !is_prefill {
            self.pending_decode_steps = 0;
        }
        Ok(())
    }

    /// Non-blocking telemetry snapshot for `/metrics`.
    pub(crate) fn report(&mut self) -> MoeHeatReport {
        let _ = self.harvest_ready();
        let handoff_us_avg = self
            .handoff_us_sum
            .checked_div(self.epochs_completed)
            .unwrap_or(0);
        let stats = MoeHeatGpuStats {
            device_bytes: self.total_bytes as u64,
            pinned_bytes: (self.total_bytes * 2) as u64,
            epochs_enqueued: self.epochs_enqueued,
            epochs_completed: self.epochs_completed,
            epochs_skipped_busy: self.epochs_skipped_busy,
            handoff_us_avg,
            handoff_us_max: self.handoff_us_max,
            graph_captures: self.graph_captures,
            graph_replays: self.graph_replays,
        };
        self.epoch_tracker.report(Some(stats))
    }

    /// Synchronizes streams that hold in-flight snapshot events and `stream`, harvests ready
    /// epochs, and flushes pending device counters so trailing steps appear in cumulative counts.
    /// Call outside CUDA Graph capture.
    pub(crate) fn flush_and_harvest(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        self.wait_other_streams(stream)?;
        stream.synchronize()?;
        let _ = self.harvest_ready()?;
        let idx = self.next_slot;
        if self.slots[idx].in_flight_seq.is_some() {
            return Err(EngError::BadRequest(
                "moe_heat_gpu: snapshot slot still in flight after sync".into(),
            ));
        }
        let src = self.dev_counters.range(0, self.total_bytes)?;
        ctx.copy_to_pinned(stream, src, &mut self.slots[idx].pinned, 0)?;
        stream.record(&self.slots[idx].event)?;
        self.slots[idx]
            .host_decode_snap
            .copy_from_slice(&self.host_decode_total);
        self.slots[idx]
            .host_prefill_snap
            .copy_from_slice(&self.host_prefill_total);
        self.slots[idx].in_flight_seq = Some(self.next_seq);
        self.slots[idx].stream_id = stream.id();
        self.next_seq = self.next_seq.saturating_add(1);
        self.next_slot ^= 1;
        self.epochs_enqueued += 1;
        stream.synchronize()?;
        let _ = self.harvest_ready()?;
        Ok(())
    }

    /// Forces a synchronous flush and harvest of the current device counters (tests only).
    #[cfg(test)]
    pub(crate) fn flush_and_sync_for_test(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<MoeHeatReport, EngError> {
        self.flush_and_harvest(ctx, stream)?;
        Ok(self.report())
    }
}

fn parse_blk_layer(stack_name: &str) -> Option<usize> {
    let rest = stack_name.strip_prefix("blk.")?;
    let digits = rest.split('.').next()?;
    digits.parse::<usize>().ok()
}

/// Maps dense routed-layer indices to physical GGUF block indices from stack names (dense fallback).
pub(crate) fn routed_layer_map(layers: &[Layer]) -> Vec<usize> {
    let (_, entries) = routed_stack_entries(layers);
    let mut parsed = Vec::with_capacity(entries.len());
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    for stacks in &entries {
        match stacks.first().and_then(|s| parse_blk_layer(s)) {
            Some(idx) if seen.insert(idx) => parsed.push(idx),
            _ => return (0..entries.len()).collect(),
        }
    }
    parsed
}

/// Returns cumulative per-`(layer, expert)` counts using a precomputed `layer_map`.
pub(crate) fn moe_heat_counts_from_map(
    heat: Option<&StepMoeHeat>,
    ctx: &CudaContext,
    stream: &DeviceStream,
    layer_map: &[usize],
) -> Option<MoeHeatCountsSnapshot> {
    heat.and_then(|h| h.counts_snapshot(ctx, stream, layer_map))
}

/// Maps trunk visit indices to dense routed-layer entries `[0..routed_count)`. Visits that read the
/// same expert stacks (looped passes) share one entry. This function computes the mean weight bytes
/// per routed expert across distinct `Forward::Routed` and `Forward::RoutedUngated` layers. That
/// mean is accurate for mixed-quant models.
pub(crate) fn routed_visit_map_and_expert_bytes(
    layers: &[Layer],
    experts_per_layer: usize,
    mut stack_bytes: impl FnMut(&str) -> Result<u64, EngError>,
) -> Result<(Vec<Option<usize>>, usize, u64), EngError> {
    let (visit_to_routed, entries) = routed_stack_entries(layers);
    let routed_count = entries.len();
    let mut total_routed_bytes = 0u64;
    for stack in entries.iter().flatten() {
        total_routed_bytes = total_routed_bytes.saturating_add(stack_bytes(stack)?);
    }
    let total_experts = (routed_count as u64)
        .saturating_mul(experts_per_layer as u64)
        .max(1);
    let mean_expert_bytes = (total_routed_bytes / total_experts).max(1);
    Ok((visit_to_routed, routed_count, mean_expert_bytes))
}

pub(crate) struct HostStepMoeHeat {
    tracker: MoeHeatTracker,
    pinned: Option<PinnedBuf>,
}

/// Shared CUDA step-level MoE heat observer unifying `exact`, `gpu`, and `compare` modes across
/// every routed-MoE family running on `family::step::recipe::Walk`.
pub(crate) enum StepMoeHeat {
    Host(Box<RefCell<HostStepMoeHeat>>),
    Gpu(Box<RefCell<GpuMoeHeatObserver>>),
}

impl StepMoeHeat {
    /// Initializes the routed-MoE heat observer from `FIFI_MOE_HEAT_TELEMETRY`. With that
    /// variable unset or disabled (`""`, `"0"`, `"false"`, `"off"`, `"no"`, case-insensitive) and
    /// `force_gpu` true (for example, `FIFI_MOE_EVICT=1`), this method automatically enables the
    /// non-blocking GPU counter observer. A non-GPU mode with `force_gpu` true returns
    /// `Err(EngError::BadRequest)`.
    pub(crate) fn from_env_or_gpu(
        ctx: &CudaContext,
        family: &str,
        geom: MoeHeatGeometry,
        force_gpu: bool,
    ) -> Result<Option<Self>, EngError> {
        let cfg = match MoeHeatConfig::from_env()? {
            Some(cfg) if force_gpu && cfg.mode != MoeHeatMode::Gpu => {
                return Err(EngError::BadRequest(
                    "FIFI_MOE_EVICT=1 requires GPU heat telemetry (unset FIFI_MOE_HEAT_TELEMETRY or set FIFI_MOE_HEAT_TELEMETRY=gpu)"
                        .to_owned(),
                ));
            }
            Some(cfg) => cfg,
            None if force_gpu => MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                ..MoeHeatConfig::default()
            },
            None => return Ok(None),
        };
        eprintln!(
            "{family} cuda: moe heat telemetry ON (mode={:?}, layers={}, visits={}, experts={}, top_k={}, mean_expert_bytes={}, kv_bytes_per_cell={}, staging_reserve={} B, pcie={:.1} GB/s, epoch_steps={})",
            cfg.mode,
            geom.layers,
            geom.routed_visits_per_token,
            geom.experts_per_layer,
            geom.top_k,
            geom.expert_bytes,
            geom.kv_bytes_per_cell,
            cfg.staging_reserve_bytes,
            cfg.pcie_gb_s,
            cfg.epoch_steps
        );
        let observer = match cfg.mode {
            MoeHeatMode::Gpu => Self::Gpu(Box::new(RefCell::new(GpuMoeHeatObserver::new(
                ctx, geom, cfg,
            )?))),
            MoeHeatMode::Exact | MoeHeatMode::Compare => {
                Self::Host(Box::new(RefCell::new(HostStepMoeHeat {
                    tracker: MoeHeatTracker::new(geom, cfg)?,
                    pinned: None,
                })))
            }
        };
        Ok(Some(observer))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_with_default_granule(
        ctx: &CudaContext,
        family: &str,
        routed_count: usize,
        experts: usize,
        used: usize,
        expert_bytes: u64,
        kv_bytes_per_cell: u64,
        force_gpu: bool,
    ) -> Result<Option<Self>, EngError> {
        if routed_count == 0 {
            return Ok(None);
        }
        let geom = MoeHeatGeometry::with_default_granule(
            routed_count,
            experts,
            used,
            expert_bytes,
            kv_bytes_per_cell,
        );
        Self::from_env_or_gpu(ctx, family, geom, force_gpu)
    }

    /// True for host-side per-step observation that requires disabling CUDA Graph capture.
    pub(crate) fn disables_graph(&self) -> bool {
        matches!(self, Self::Host(_))
    }

    /// Records one routed layer pass from device expert IDs (`i32[n_tokens * top_k]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_ids(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        routed_idx: usize,
        is_prefill: bool,
        n_tokens: usize,
        top_k: usize,
        ids_buf: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let Some(byte_len) = n_tokens
            .checked_mul(top_k)
            .and_then(|count| count.checked_mul(size_of::<i32>()))
        else {
            return Ok(());
        };
        if byte_len == 0 || byte_len > ids_buf.bytes() {
            return Ok(());
        }
        self.observe_range(
            ctx,
            stream,
            routed_idx,
            is_prefill,
            n_tokens,
            top_k,
            ids_buf.range(0, byte_len)?,
        )
    }

    /// With an epoch D2H snapshot in flight on another CUDA stream, inserts a zero-host-sync GPU
    /// event wait on `stream` before running tally kernels. For a family that switches streams
    /// (for example, prefill versus decode), call it outside CUDA Graph capture.
    pub(crate) fn fence_stream(&self, stream: &DeviceStream) -> Result<(), EngError> {
        if let Self::Gpu(obs) = self {
            obs.borrow().wait_other_streams(stream)?;
        }
        Ok(())
    }

    /// Records one routed layer pass from a sub-allocated device range (`i32[n_tokens * top_k]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_range(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        routed_idx: usize,
        is_prefill: bool,
        n_tokens: usize,
        top_k: usize,
        ids: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Some(count) = n_tokens.checked_mul(top_k) else {
            return Ok(());
        };
        let Some(byte_len) = count.checked_mul(size_of::<i32>()) else {
            return Ok(());
        };
        if byte_len == 0 || byte_len > ids.bytes() {
            return Ok(());
        }
        let ids = ids.slice(0, byte_len)?;
        match self {
            Self::Gpu(obs) => obs
                .borrow()
                .tally_layer(ctx, stream, routed_idx, is_prefill, ids, count),
            Self::Host(host_cell) => {
                let mut host = host_cell.borrow_mut();
                if host.pinned.as_ref().is_none_or(|buf| buf.len() < byte_len) {
                    host.pinned = Some(ctx.pinned_buf(byte_len.max(4096))?);
                }
                let pinned = host.pinned.as_mut().expect("pinned buffer allocated");
                let queued = ctx.copy_to_pinned(stream, ids, pinned, 0);
                pinned.synchronize_after_enqueue(stream, queued)?;
                let mut raw = vec![0u8; byte_len];
                pinned.read(0, &mut raw)?;
                let host_ids: Vec<i32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                host.tracker
                    .observe_layer(routed_idx, is_prefill, n_tokens, &host_ids);
                Ok(())
            }
        }
    }

    /// Enqueues the GPU counter tally for a sub-allocated device range in `Gpu` mode only (no-op in
    /// `Host` mode where the caller already downloads route IDs and feeds [`Self::observe_host_ids`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_range_gpu_only(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        routed_idx: usize,
        is_prefill: bool,
        n_tokens: usize,
        top_k: usize,
        ids: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Self::Gpu(obs) = self else {
            return Ok(());
        };
        let Some(count) = n_tokens.checked_mul(top_k) else {
            return Ok(());
        };
        let Some(byte_len) = count.checked_mul(size_of::<i32>()) else {
            return Ok(());
        };
        if byte_len == 0 || byte_len > ids.bytes() {
            return Ok(());
        }
        obs.borrow().tally_layer(
            ctx,
            stream,
            routed_idx,
            is_prefill,
            ids.slice(0, byte_len)?,
            count,
        )
    }

    /// Records one routed layer pass from host expert IDs (`i32[n_tokens * top_k]`) on fallback
    /// paths where routing already completed on the host.
    pub(crate) fn observe_host_ids(
        &self,
        routed_idx: usize,
        is_prefill: bool,
        n_tokens: usize,
        ids: &[i32],
    ) {
        match self {
            Self::Host(host_cell) => {
                host_cell
                    .borrow_mut()
                    .tracker
                    .observe_layer(routed_idx, is_prefill, n_tokens, ids);
            }
            Self::Gpu(obs) => {
                obs.borrow_mut()
                    .observe_host_ids(routed_idx, is_prefill, ids);
            }
        }
    }

    pub(crate) fn record_graph_step(&self, captured: bool, replayed: bool) {
        if let Self::Gpu(obs) = self {
            obs.borrow_mut().record_graph_step(captured, replayed);
        }
    }

    pub(crate) fn on_step_end(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        is_prefill: bool,
    ) -> Result<(), EngError> {
        match self {
            Self::Gpu(obs) => obs.borrow_mut().on_step_end(ctx, stream, is_prefill),
            Self::Host(host_cell) => {
                host_cell.borrow_mut().tracker.on_step_end(is_prefill);
                Ok(())
            }
        }
    }

    pub(crate) fn report(&self) -> MoeHeatReport {
        match self {
            Self::Host(host_cell) => host_cell.borrow().tracker.report(),
            Self::Gpu(obs) => obs.borrow_mut().report(),
        }
    }

    /// Flushes pending counters outside CUDA Graph capture and returns cumulative hit histograms.
    pub(crate) fn counts_snapshot(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer_map: &[usize],
    ) -> Option<MoeHeatCountsSnapshot> {
        match self {
            Self::Host(host_cell) => {
                let host = host_cell.borrow();
                let t = &host.tracker;
                MoeHeatCountsSnapshot::from_slices(
                    layer_map.to_vec(),
                    t.experts_per_layer(),
                    t.decode_counts(),
                    t.prefill_counts(),
                )
                .ok()
            }
            Self::Gpu(obs) => {
                let mut guard = obs.borrow_mut();
                if let Err(err) = guard.flush_and_harvest(ctx, stream) {
                    eprintln!("moe_heat_gpu: failed to flush counters for snapshot: {err:?}");
                    return None;
                }
                let t = &guard.epoch_tracker;
                MoeHeatCountsSnapshot::from_slices(
                    layer_map.to_vec(),
                    t.geometry().experts_per_layer,
                    t.decode_counts(),
                    t.prefill_counts(),
                )
                .ok()
            }
        }
    }

    /// Drains any completed non-blocking epoch snapshots (or flushes pending counters for a
    /// supplied `sync_stream`). It then invokes `f` with the live [`MoeHeatEpochTracker`]
    /// for eviction planning.
    pub(crate) fn with_epoch_tracker<R>(
        &self,
        f: impl FnOnce(&MoeHeatEpochTracker) -> R,
    ) -> Option<R> {
        match self {
            Self::Gpu(obs) => {
                let mut guard = obs.borrow_mut();
                let _ = guard.harvest_ready();
                Some(f(&guard.epoch_tracker))
            }
            Self::Host(_) => None,
        }
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::family::mem::moe_heat::MoeHeatMode;
    use crate::family::step::replay::Replay;
    use crate::kernels::cuda::device_present;

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn gpu_counters_capture_in_cuda_graph_with_zero_recaptures_and_exact_counts() {
        if !device_present(
            "gpu_counters_capture_in_cuda_graph_with_zero_recaptures_and_exact_counts",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("open cuda context");
        let stream = ctx.stream().expect("create stream");
        let geom = MoeHeatGeometry::with_default_granule(2, 16, 4, 1_000_000, 1_000);
        let cfg = MoeHeatConfig {
            mode: MoeHeatMode::Gpu,
            epoch_steps: 2,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut obs = GpuMoeHeatObserver::new(&ctx, geom, cfg).expect("open observer");

        // Layer 0 picks [0, 1, 2, 3], layer 1 picks [4, 5, 6, 7].
        let ids0: Vec<u8> = [0i32, 1, 2, 3]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let ids1: Vec<u8> = [4i32, 5, 6, 7]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let d_ids0 = ctx.upload(&ids0).expect("upload ids0");
        let d_ids1 = ctx.upload(&ids1).expect("upload ids1");

        let mut replay: Replay<usize> = Replay::default();
        let mut captures = 0u64;
        let mut replays = 0u64;
        // Run 10 steps across 5 epoch boundaries: step 0 warm, step 1 capture, steps 2..10 replay.
        for _ in 0..10 {
            let was_recorded = replay.recorded();
            let _ = replay
                .run(&ctx, &stream, || {
                    obs.tally_layer(&ctx, &stream, 0, false, d_ids0.range(0, 16)?, 4)?;
                    obs.tally_layer(&ctx, &stream, 1, false, d_ids1.range(0, 16)?, 4)?;
                    Ok(0usize)
                })
                .expect("graph step");
            let now_recorded = replay.recorded();
            let captured = !was_recorded && now_recorded;
            let replayed = was_recorded && now_recorded;
            if captured {
                captures += 1;
            }
            if replayed {
                replays += 1;
            }
            obs.record_graph_step(captured, replayed);
            obs.on_step_end(&ctx, &stream, false).expect("epoch end");
        }

        // Also tally 1 prefill pass on layer 0 picking [12, 13, 14, 15].
        let p_ids: Vec<u8> = [12i32, 13, 14, 15]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let d_pids = ctx.upload(&p_ids).expect("upload prefill ids");
        obs.tally_layer(&ctx, &stream, 0, true, d_pids.range(0, 16).unwrap(), 4)
            .expect("prefill tally");
        obs.on_step_end(&ctx, &stream, true).expect("prefill end");

        let rep = obs.flush_and_sync_for_test(&ctx, &stream).expect("flush");
        let stats = rep.gpu_stats.expect("gpu stats");
        assert_eq!(
            captures, 1,
            "graph must capture exactly once across 5 epochs"
        );
        assert_eq!(
            replays, 8,
            "all 8 post-capture steps must replay without recapture"
        );
        assert_eq!(stats.graph_captures, 1);
        assert_eq!(stats.graph_replays, 8);
        assert_eq!(stats.device_bytes, 2 * 2 * 16 * 4);
        assert_eq!(stats.pinned_bytes, 2 * stats.device_bytes);
        // 10 decode steps * 2 layers * 4 top_k = 80 decode lookups; 4 prefill lookups.
        assert_eq!(rep.decode_lookups, 80);
        assert_eq!(rep.prefill_lookups, 4);
        assert_eq!(rep.decode_tokens, 10);
        assert_eq!(rep.prefill_tokens, 1);
    }

    #[test]
    fn parse_blk_layer_extracts_physical_indices_with_fallback() {
        assert_eq!(parse_blk_layer("blk.1.ffn_gate_exps.weight"), Some(1));
        assert_eq!(parse_blk_layer("blk.51.ffn_gate_exps.weight"), Some(51));
        assert_eq!(parse_blk_layer("blk.bad.ffn_gate_exps.weight"), None);
        assert_eq!(parse_blk_layer("custom.layer"), None);
    }

    #[test]
    fn routed_layer_map_deduplicates_loops_and_avoids_collisions() {
        use crate::family::step::moe::{Names, Router, SigmoidRule};
        use crate::family::step::recipe::{Forward, Mixer, Site};
        let routed_layer = |gate: &str| Layer {
            norms: [Some("n0".into()), Some("n1".into())],
            site: Site::Plain,
            mixer: Mixer::None,
            forward: Forward::Routed(Names {
                router: "r".into(),
                rule: Router::Sigmoid {
                    bias: None,
                    rule: SigmoidRule::Device,
                },
                stacks: [gate.into(), "u".into(), "d".into()],
                shared: ["sg".into(), "su".into(), "sd".into()],
            }),
        };
        // Repeated visits sharing the same stack tuple emit one physical layer index.
        let layers = vec![
            routed_layer("blk.2.ffn_gate_exps.weight"),
            routed_layer("blk.5.ffn_gate_exps.weight"),
            routed_layer("blk.2.ffn_gate_exps.weight"),
        ];
        assert_eq!(routed_layer_map(&layers), vec![2, 5]);
        // Mixed custom and blk.N naming falls back to dense indices to avoid collisions.
        let mixed = vec![
            routed_layer("custom.layer"),
            routed_layer("blk.0.ffn_gate_exps.weight"),
        ];
        assert_eq!(routed_layer_map(&mixed), vec![0, 1]);
    }

    #[test]
    fn routed_layer_map_and_expert_bytes_cover_routed_ungated() {
        use crate::family::step::recipe::{Forward, Mixer, Site};
        let ungated = |blk: usize| Layer {
            norms: [None, Some(format!("blk.{blk}.attn_norm.weight"))],
            site: Site::Plain,
            mixer: Mixer::None,
            forward: Forward::RoutedUngated {
                router: format!("blk.{blk}.ffn_gate_inp.weight"),
                bias: Some(format!("blk.{blk}.exp_probs_b.bias")),
                stacks: [
                    format!("blk.{blk}.ffn_up_exps.weight"),
                    format!("blk.{blk}.ffn_down_exps.weight"),
                ],
                shared: None,
            },
        };
        let non_routed = Layer {
            norms: [None, None],
            site: Site::Plain,
            mixer: Mixer::None,
            forward: Forward::None,
        };
        let layers = vec![non_routed, ungated(3), ungated(7), ungated(3)];
        assert_eq!(routed_layer_map(&layers), vec![3, 7]);
        let (visit_to_routed, routed_count, mean_expert_bytes) =
            routed_visit_map_and_expert_bytes(&layers, 4, |name| {
                Ok(match name {
                    "blk.3.ffn_up_exps.weight" => 160,
                    "blk.3.ffn_down_exps.weight" => 240,
                    "blk.7.ffn_up_exps.weight" => 320,
                    "blk.7.ffn_down_exps.weight" => 80,
                    other => panic!("unexpected stack {other}"),
                })
            })
            .unwrap();
        assert_eq!(visit_to_routed, vec![None, Some(0), Some(1), Some(0)]);
        assert_eq!(routed_count, 2);
        // (160 + 240 + 320 + 80) / (2 * 4) = 800 / 8 = 100.
        assert_eq!(mean_expert_bytes, 100);
    }
}
