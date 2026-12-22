//! The card half of layer-major expert streaming: an [`ExpertTransport`] that copies a layer's
//! expert stacks from pinned host memory, or from the model file read in place, into staging
//! slots on the card, on a copy stream ordered against the compute stream by events.
//!
//! Layout. A layer has one or more stacks (gate, up, down), each `experts` equal records in the
//! file's own quantization; the launches address expert `e` of a stack at `e * stack_bytes /
//! experts`. A staging slot holds, for each distinct (stack index, byte count, shape) of the
//! model, one device buffer of exactly that size, so a stack the transport staged can be a
//! [`NativeWeight`] over its own buffer ([`CardTransport::staged`]): the launches that read a
//! resident stack read the staged one unchanged, and layers of different size or quantization
//! each get a buffer that fits them. A whole-layer copy and a subset copy both leave expert `e`
//! at its natural offset, so the router's ids index the staged stack unchanged.
//!
//! Order. `begin` makes the copy stream wait for the slot's `used` event (recorded on the compute
//! stream by `release`, so a copy never overwrites bytes a launch still reads), queues the
//! copies, and records the slot's `copied` event. The consumer makes its compute stream wait on
//! [`CardTransport::copied`] before the first launch that reads the slot. `wait` blocks the host
//! until the copies finished, so the seconds it reports are the copy stream's own (timing events
//! around the copies) and the seconds the host spends inside `wait` are the exposed part.
//!
//! Sources. A pinned source is page-locked host memory the caller filled at load (the copy is
//! one asynchronous transfer per stack, or per coalesced expert run for a subset). A file source is
//! read in place into the slot's pinned bounce buffer on `begin` (the host is busy for the read,
//! which the report counts in `read_seconds`) and then copied the same way.

use std::{fs::File, os::unix::fs::FileExt, sync::Arc, time::Instant};

use super::extent_read::{ExtentPlan, read_extent, span_of};
use super::host_tier::SECTOR;
use crate::family::engine_owner::Handle;

use super::layer_stream::{ExpertTransport, TransferReport, UploadSet};
use crate::{
    EngError,
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, NativeWeight, PinnedBuf,
        TimingEvent, resident::matvec_q::QuantType,
    },
};

fn transport_error(detail: String) -> EngError {
    EngError::BadRequest(format!("expert layer transport: {detail}"))
}

/// Where the bytes of one stack of one layer are held between prompts.
pub(crate) enum StackHome {
    /// In the pinned buffer `buf` of the transport's store, from `offset`.
    Pinned { buf: usize, offset: usize },
    /// In a model file, from `offset`. Reads through `direct` (a handle opened for direct reads,
    /// several threads at once) in sector-aligned extents when there is one — whole layers
    /// directly, subsets as coalesced overlapping-sector runs; otherwise falls back to `file`.
    File {
        file: Arc<File>,
        direct: Option<Arc<File>>,
        offset: u64,
    },
}

/// The quantization and shape of a stack, when the staged copy is read as a [`NativeWeight`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct StackShape {
    pub(crate) quant: QuantType,
    pub(crate) k: usize,
    /// Rows of the whole stack (experts times rows of one expert).
    pub(crate) n_rows: usize,
}

/// One stack of one layer.
pub(crate) struct StackSpan {
    pub(crate) bytes: usize,
    pub(crate) home: StackHome,
    pub(crate) shape: Option<StackShape>,
}

/// What `begin` hands back: the layer, the slot, the bytes queued and the host seconds spent
/// reading files.
pub(crate) struct CardTicket {
    layer: usize,
    slot: usize,
    bytes: u64,
    read_seconds: f64,
}

/// One staged stack: a raw buffer, or a native weight over one.
enum Stage {
    Raw(DeviceBuffer),
    Native(NativeWeight),
}

impl Stage {
    fn buffer(&self) -> &DeviceBuffer {
        match self {
            Self::Raw(buffer) => buffer,
            Self::Native(weight) => weight.buffer(),
        }
    }
}

/// The key of a staging buffer: its stack index, byte count and shape.
#[derive(Clone, Copy, PartialEq, Eq)]
struct StageKey {
    stack: usize,
    bytes: usize,
    shape: Option<StackShape>,
}

struct Slot {
    stages: Vec<Stage>,
    bounce: Option<PinnedBuf>,
    used: DeviceEvent,
    used_recorded: bool,
    copied: DeviceEvent,
    start: TimingEvent,
    end: TimingEvent,
}

/// A pair of timing events on the compute stream around its wait for a slot's copy.
struct StallPair {
    layer: usize,
    start: TimingEvent,
    end: TimingEvent,
}

/// The transport over one card.
pub(crate) struct CardTransport<'a> {
    ctx: Handle<'a, CudaContext>,
    compute: Handle<'a, DeviceStream>,
    copy: DeviceStream,
    experts: usize,
    layers: Vec<Vec<StackSpan>>,
    /// `stage_of[layer][stack]` indexes every slot's `stages`.
    stage_of: Vec<Vec<usize>>,
    /// Where each stack of each layer sits in a slot's bounce buffer (file sources).
    bounce_at: Vec<Vec<usize>>,
    store: Vec<PinnedBuf>,
    slots: Vec<Slot>,
    extent: ExtentPlan,
    read_seconds: f64,
    read_bytes: u64,
    stalls: Vec<StallPair>,
    spare_stalls: Vec<(TimingEvent, TimingEvent)>,
}

/// Sorts and deduplicates `experts` into contiguous `(first, count)` runs, rejecting ids
/// `>= max_experts`.
fn coalesce_expert_runs(
    experts: &[u32],
    max_experts: usize,
) -> Result<Vec<(usize, usize)>, EngError> {
    if experts.is_empty() {
        return Ok(Vec::new());
    }
    let mut sorted = Vec::with_capacity(experts.len());
    for &expert in experts {
        let id = expert as usize;
        if id >= max_experts {
            return Err(transport_error(format!(
                "expert {id} is out of range for {max_experts} experts"
            )));
        }
        sorted.push(id);
    }
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for id in sorted {
        if let Some(last) = runs.last_mut()
            && last.0 + last.1 == id
        {
            last.1 += 1;
        } else {
            runs.push((id, 1));
        }
    }
    Ok(runs)
}

/// Converts sorted, disjoint, in-range contiguous expert runs (as produced by
/// [`coalesce_expert_runs`]) into sector-aligned direct-read spans
/// `(bounce_base, file_offset, raw_bytes, span_len)`, merging strictly overlapping sectors so no
/// physical disk sector is read twice per layer visit.
fn merge_direct_subset_spans(
    runs: &[(usize, usize)],
    record: usize,
    file_offset: u64,
    bounce_at: usize,
) -> Vec<(usize, u64, usize, usize)> {
    let mut spans: Vec<(usize, u64, usize, usize)> = Vec::with_capacity(runs.len());
    for &(first, count) in runs {
        let rel = first * record;
        let len = count * record;
        let run_off = file_offset + rel as u64;
        let (span_len, delta) = span_of(run_off, len);
        let base = (bounce_at + rel) - delta;
        if let Some(prev) = spans.last_mut()
            && base < prev.0 + prev.3
        {
            let end = (prev.1 + prev.2 as u64).max(run_off + len as u64);
            let merged_len = (end - prev.1) as usize;
            let (merged_span, _) = span_of(prev.1, merged_len);
            prev.2 = merged_len;
            prev.3 = merged_span;
        } else {
            spans.push((base, run_off, len, span_len));
        }
    }
    spans
}

impl<'a> CardTransport<'a> {
    /// Allocates `slots` staging slots on the card (and a bounce buffer per slot when any layer
    /// is read from a file). `layers[l]` lists the stacks of layer `l`; every layer has the same
    /// number of stacks and `experts` equal records per stack. `store` holds the pinned buffers
    /// the [`StackHome::Pinned`] spans index.
    pub(crate) fn new(
        ctx: impl Into<Handle<'a, CudaContext>>,
        compute: impl Into<Handle<'a, DeviceStream>>,
        experts: usize,
        layers: Vec<Vec<StackSpan>>,
        store: Vec<PinnedBuf>,
        slots: usize,
    ) -> Result<Self, EngError> {
        let (ctx, compute) = (ctx.into(), compute.into());
        let stacks = layers.first().map_or(0, Vec::len);
        if stacks == 0 || slots == 0 || experts == 0 {
            return Err(transport_error("no stacks, slots or experts".into()));
        }
        for (layer, spans) in layers.iter().enumerate() {
            if spans.len() != stacks {
                return Err(transport_error(format!(
                    "layer {layer} has {} stacks, layer 0 has {stacks}",
                    spans.len()
                )));
            }
            for span in spans {
                if span.bytes == 0 || span.bytes % experts != 0 {
                    return Err(transport_error(format!(
                        "a stack of layer {layer} has {} bytes for {experts} experts",
                        span.bytes
                    )));
                }
                if let StackHome::Pinned { buf, offset } = &span.home {
                    let held = store.get(*buf).map_or(0, PinnedBuf::len);
                    if offset + span.bytes > held {
                        return Err(transport_error(format!(
                            "a stack of layer {layer} lies outside pinned buffer {buf}"
                        )));
                    }
                }
            }
        }
        let mut keys: Vec<StageKey> = Vec::new();
        let mut stage_of: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
        for spans in &layers {
            let mut row = Vec::with_capacity(stacks);
            for (stack, span) in spans.iter().enumerate() {
                let key = StageKey {
                    stack,
                    bytes: span.bytes,
                    shape: span.shape,
                };
                let at = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                    keys.push(key);
                    keys.len() - 1
                });
                row.push(at);
            }
            stage_of.push(row);
        }
        let any_file = layers
            .iter()
            .flatten()
            .any(|span| matches!(span.home, StackHome::File { .. }));
        // The bounce layout of the file sources. A stack read through a direct handle needs its
        // aligned span at a sector-aligned address, so the stack's own bytes start `offset mod
        // sector` bytes into a sector; the others are packed.
        let mut bounce_at: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
        let mut bounce_bytes = 0usize;
        for spans in &layers {
            let mut at_row = Vec::with_capacity(stacks);
            let mut cursor = 0usize;
            for span in spans {
                let at = match &span.home {
                    StackHome::File {
                        direct: Some(_),
                        offset,
                        ..
                    } => {
                        let (_, delta) = span_of(*offset, span.bytes);
                        cursor.next_multiple_of(SECTOR as usize) + delta
                    }
                    _ => cursor,
                };
                at_row.push(at);
                cursor = at + span.bytes;
            }
            bounce_bytes =
                bounce_bytes.max(cursor.next_multiple_of(SECTOR as usize) + SECTOR as usize);
            bounce_at.push(at_row);
        }
        let copy = ctx.stream()?;
        let mut staged = Vec::with_capacity(slots);
        for _ in 0..slots {
            let mut stages = Vec::with_capacity(keys.len());
            for key in &keys {
                let buffer = ctx.allocate(key.bytes)?;
                stages.push(match key.shape {
                    Some(shape) => Stage::Native(NativeWeight::from_buffer(
                        buffer,
                        shape.quant,
                        shape.k,
                        shape.n_rows,
                        Some(experts),
                    )?),
                    None => Stage::Raw(buffer),
                });
            }
            staged.push(Slot {
                stages,
                bounce: if any_file {
                    Some(ctx.pinned_buf(bounce_bytes)?)
                } else {
                    None
                },
                used: ctx.event()?,
                used_recorded: false,
                copied: ctx.host_sync_event()?,
                start: ctx.event_timing()?,
                end: ctx.event_timing()?,
            });
        }
        Ok(Self {
            ctx,
            compute,
            copy,
            experts,
            layers,
            stage_of,
            bounce_at,
            store,
            slots: staged,
            extent: ExtentPlan::DEFAULT,
            read_seconds: 0.0,
            read_bytes: 0,
            stalls: Vec::new(),
            spare_stalls: Vec::new(),
        })
    }

    fn stage(&self, layer: usize, slot: usize, stack: usize) -> Result<&Stage, EngError> {
        let index = self
            .stage_of
            .get(layer)
            .and_then(|row| row.get(stack))
            .copied()
            .ok_or_else(|| {
                transport_error(format!("layer {layer} stack {stack} does not exist"))
            })?;
        self.slots
            .get(slot)
            .and_then(|s| s.stages.get(index))
            .ok_or_else(|| transport_error(format!("slot {slot} does not exist")))
    }

    /// The exact bytes of stack `stack` of `layer` in staging slot `slot`.
    pub(crate) fn stack(
        &self,
        layer: usize,
        slot: usize,
        stack: usize,
    ) -> Result<DeviceRange<'_>, EngError> {
        let buffer = self.stage(layer, slot, stack)?.buffer();
        buffer.range(0, buffer.bytes())
    }

    /// Stack `stack` of `layer` in `slot` as a native weight over its staging buffer. Refuses a
    /// stack declared without a shape.
    pub(crate) fn staged(
        &self,
        layer: usize,
        slot: usize,
        stack: usize,
    ) -> Result<&NativeWeight, EngError> {
        match self.stage(layer, slot, stack)? {
            Stage::Native(weight) => Ok(weight),
            Stage::Raw(_) => Err(transport_error(format!(
                "layer {layer} stack {stack} was declared without a quantization shape"
            ))),
        }
    }

    /// The event recorded on the copy stream after the slot's copies: the compute stream waits
    /// on it before the first launch that reads the slot.
    pub(crate) fn copied(&self, slot: usize) -> &DeviceEvent {
        &self.slots[slot].copied
    }

    /// Host seconds spent reading model files in `begin`, over the transport's life.
    pub(crate) fn read_seconds(&self) -> f64 {
        self.read_seconds
    }

    /// Replaces the plan of the direct extent reads (see
    /// [`probe_plan`](super::extent_read::probe_plan)).
    pub(crate) fn set_extent_plan(&mut self, plan: ExtentPlan) {
        self.extent = plan;
    }

    /// Bytes the drive was asked for in direct extent reads, and the host seconds all file reads
    /// took, over the transport's life: the rate of the file source.
    pub(crate) fn read_totals(&self) -> (u64, f64) {
        (self.read_bytes, self.read_seconds)
    }

    /// Reads `bytes` from `file` at `offset` directly into pinned `bounce` at `at`; returns the
    /// host seconds it took (zero temporary heap buffer or extra memcpy).
    fn read_into(
        bounce: &mut PinnedBuf,
        at: usize,
        file: &File,
        offset: u64,
        bytes: usize,
    ) -> Result<f64, EngError> {
        let started = Instant::now();
        bounce.fill_range(at, bytes, |dst| {
            file.read_exact_at(dst, offset)
                .map_err(|error| transport_error(format!("reading the model file: {error}")))
        })?;
        Ok(started.elapsed().as_secs_f64())
    }
}

impl ExpertTransport for CardTransport<'_> {
    type Ticket = CardTicket;

    fn begin(
        &mut self,
        layer: usize,
        set: &UploadSet,
        slot: usize,
    ) -> Result<Self::Ticket, EngError> {
        let spans = self
            .layers
            .get(layer)
            .ok_or_else(|| transport_error(format!("layer {layer} does not exist")))?;
        if slot >= self.slots.len() {
            return Err(transport_error(format!("slot {slot} does not exist")));
        }
        let runs = match set {
            UploadSet::Whole => None,
            UploadSet::Subset(experts) => Some(coalesce_expert_runs(experts, self.experts)?),
        };
        let stage_of = &self.stage_of[layer];
        let state = &mut self.slots[slot];
        if state.used_recorded {
            self.copy.wait(&state.used)?;
        }
        self.copy.record_timing(&state.start)?;
        // File sources are read into the slot's bounce buffer first, every stack before the
        // first copy: the buffer cannot be written while a copy of it is outstanding.
        let mut read_seconds = 0f64;
        let mut read_bytes = 0u64;
        let bounce_row = &self.bounce_at[layer];
        for (index, span) in spans.iter().enumerate() {
            let StackHome::File {
                file,
                direct,
                offset,
            } = &span.home
            else {
                continue;
            };
            let at = bounce_row[index];
            let bounce = state
                .bounce
                .as_mut()
                .ok_or_else(|| transport_error("a file source needs the bounce buffer".into()))?;
            let plan = self.extent;
            match (&runs, direct) {
                (None, Some(direct)) => {
                    let (span_len, delta) = span_of(*offset, span.bytes);
                    let base = at - delta;
                    let mut stats = None;
                    bounce.fill_range(base, span_len, |dst| {
                        stats = Some(read_extent(direct, *offset, span.bytes, dst, plan)?);
                        Ok(())
                    })?;
                    if let Some(stats) = stats {
                        read_seconds += stats.seconds;
                        read_bytes += stats.bytes;
                    }
                }
                (None, None) => {
                    read_seconds += Self::read_into(bounce, at, file, *offset, span.bytes)?;
                }
                (Some(runs), Some(direct)) => {
                    let record = span.bytes / self.experts;
                    for (base, run_off, run_len, span_len) in
                        merge_direct_subset_spans(runs, record, *offset, at)
                    {
                        let mut stats = None;
                        bounce.fill_range(base, span_len, |dst| {
                            stats = Some(read_extent(direct, run_off, run_len, dst, plan)?);
                            Ok(())
                        })?;
                        if let Some(stats) = stats {
                            read_seconds += stats.seconds;
                            read_bytes += stats.bytes;
                        }
                    }
                }
                (Some(runs), None) => {
                    let record = span.bytes / self.experts;
                    for &(first, count) in runs {
                        let rel = first * record;
                        read_seconds += Self::read_into(
                            bounce,
                            at + rel,
                            file,
                            *offset + rel as u64,
                            count * record,
                        )?;
                    }
                }
            }
        }
        let mut bytes = 0u64;
        for (index, span) in spans.iter().enumerate() {
            let dst = state.stages[stage_of[index]].buffer();
            // Where this stack's bytes sit in host memory: a pinned buffer and offset.
            let (from_file, base) = match &span.home {
                StackHome::Pinned { buf, offset } => (false, (*buf, *offset)),
                StackHome::File { .. } => (true, (usize::MAX, bounce_row[index])),
            };
            let record = span.bytes / self.experts;
            let mut copy_range = |rel: usize, len: usize| -> Result<(), EngError> {
                let target = dst.range(rel, len)?;
                let source = if from_file {
                    state.bounce.as_mut().ok_or_else(|| {
                        transport_error("a file source needs the bounce buffer".into())
                    })?
                } else {
                    self.store
                        .get_mut(base.0)
                        .ok_or_else(|| transport_error("a pinned span lost its buffer".into()))?
                };
                self.ctx
                    .copy_from_pinned(&self.copy, source, base.1 + rel, target)
            };
            match &runs {
                None => {
                    copy_range(0, span.bytes)?;
                    bytes += span.bytes as u64;
                }
                Some(runs) => {
                    for &(first, count) in runs {
                        let len = count * record;
                        copy_range(first * record, len)?;
                        bytes += len as u64;
                    }
                }
            }
        }
        // The end mark is recorded before the copied event: a host wait on the event then
        // proves the end mark complete, and the elapsed time can be read.
        self.copy.record_timing(&state.end)?;
        self.copy.record(&state.copied)?;
        self.read_seconds += read_seconds;
        self.read_bytes += read_bytes;
        Ok(CardTicket {
            layer,
            slot,
            bytes,
            read_seconds,
        })
    }

    fn wait(&mut self, ticket: Self::Ticket) -> Result<TransferReport, EngError> {
        let state = &mut self.slots[ticket.slot];
        state.copied.synchronize()?;
        // Launches queued on the compute stream after this point read the slot behind its copy.
        // Timing events around the wait measure how long the compute stream sat blocked on the
        // copy: the part of the copy that compute did not hide.
        let (start, end) = match self.spare_stalls.pop() {
            Some(pair) => pair,
            None => (self.ctx.event_timing()?, self.ctx.event_timing()?),
        };
        self.compute.record_timing(&start)?;
        self.compute.wait(&state.copied)?;
        self.compute.record_timing(&end)?;
        self.stalls.push(StallPair {
            layer: ticket.layer,
            start,
            end,
        });
        // The copies are complete: the bounce buffer may be written again by the host. The pinned
        // stores are only read after load and need no release.
        if let Some(bounce) = state.bounce.as_mut()
            && bounce.pending_stream().is_some()
        {
            bounce.wait(&state.copied)?;
        }
        let millis = state.start.elapsed_ms_since(&state.end)?;
        Ok(TransferReport {
            bytes: ticket.bytes,
            seconds: f64::from(millis) / 1000.0 + ticket.read_seconds,
        })
    }

    fn take_stalls(&mut self) -> Result<Vec<(usize, f64)>, EngError> {
        if self.stalls.is_empty() {
            return Ok(Vec::new());
        }
        self.compute.synchronize()?;
        let mut out = Vec::with_capacity(self.stalls.len());
        for pair in self.stalls.drain(..) {
            let millis = pair.start.elapsed_ms_since(&pair.end)?;
            out.push((pair.layer, f64::from(millis) / 1000.0));
            self.spare_stalls.push((pair.start, pair.end));
        }
        Ok(out)
    }

    fn release(&mut self, slot: usize) -> Result<(), EngError> {
        let state = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| transport_error(format!("slot {slot} does not exist")))?;
        self.compute.record(&state.used)?;
        state.used_recorded = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_expert_runs_sorts_dedups_merges_and_checks_bounds() {
        assert_eq!(coalesce_expert_runs(&[], 8).unwrap(), vec![]);
        assert_eq!(
            coalesce_expert_runs(&[5, 2, 3, 2, 7, 4], 8).unwrap(),
            vec![(2, 4), (7, 1)]
        );
        assert!(coalesce_expert_runs(&[8], 8).is_err());
    }

    #[test]
    fn merge_direct_subset_spans_aligns_and_merges_overlapping_sectors() {
        let sector = SECTOR as usize;
        let file_offset = 1536u64;
        let record = 1024usize;
        let experts = 12usize;
        let (_, delta) = span_of(file_offset, experts * record);
        let bounce_at = sector + delta;
        let bounce_bytes = (bounce_at + experts * record).next_multiple_of(sector) + sector;
        // Experts 0 and 2 share the initial sector; expert 10 lands in a separate later sector.
        let runs = coalesce_expert_runs(&[0, 2, 10], experts).unwrap();
        let spans = merge_direct_subset_spans(&runs, record, file_offset, bounce_at);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].1, file_offset);
        assert_eq!(spans[0].2, 3 * record);
        assert_eq!(spans[1].1, file_offset + (10 * record) as u64);
        assert_eq!(spans[1].2, record);
        for (base, run_off, run_len, span_len) in spans {
            assert_eq!(base % sector, 0);
            assert!(base + span_len <= bounce_bytes);
            assert_eq!(
                (bounce_at + (run_off - file_offset) as usize) - base,
                (run_off % sector as u64) as usize
            );
            let (want_span, _) = span_of(run_off, run_len);
            assert_eq!(span_len, want_span);
        }
        // `base == 0` when `bounce_at == delta`, and a run ending at the final expert fits cleanly.
        let tail_runs = coalesce_expert_runs(&[11], experts).unwrap();
        let tail_spans = merge_direct_subset_spans(&tail_runs, record, file_offset, delta);
        assert_eq!(tail_spans.len(), 1);
        let first_runs = coalesce_expert_runs(&[0], experts).unwrap();
        let first_spans = merge_direct_subset_spans(&first_runs, record, file_offset, delta);
        assert_eq!(first_spans[0].0, 0);
        assert!(tail_spans[0].0 + tail_spans[0].3 <= bounce_bytes);
    }
}
