//! The card implementation of [`TokenDevice`]: the decode step (`step.rs`) with the split MoE block
//! (`moe_block.rs`) over the expert bank.
//!
//! WHAT: [`CardDevice`] owns a [`FlashStep`] and a [`SplitMoeAt`] and maps the driver's calls onto the
//! step's launches. The token start is written with synchronous copies on the step's stream (the
//! step parameters in the words block, the stream in the step arena), so they are ordered before the
//! first layer. The stream read-back at the PLE layer and the logits read-back wait for the queued
//! work.
//!
//! The split block is the step's MoE seam: `SplitMoeAt` (in `step.rs`) maps a model layer to the bank
//! row and delegates to the block's own `run`.

use std::ops::Range;

use super::{
    driver::TokenDevice,
    feeds::StartSink,
    ple_feed::PleKeyValue,
    state::StateSlot,
    step::{FlashStep, SplitMoeAt},
    step_plan::Slot,
};
use crate::family::qwen::flash_next::cuda::feeds::device::DevicePle;
use crate::{
    EngError,
    family::{
        exl3_tensors::f32_le_bytes, scoring::CompactRow,
        step::stepper::compact_row_from_device_range,
    },
    kernels::cuda::resident::step_params::StepParams,
};

pub(super) struct CardDevice {
    step: FlashStep<'static>,
    moe: SplitMoeAt<'static>,
    /// `branches * hidden`.
    stream_width: usize,
    /// The width of the head's output (the padded vocabulary).
    logits_width: usize,
    accounting: crate::family::mem::accounting_report::AccountingSlot,
    /// The arena bytes this device last published, and the backing generation it published
    /// them under. The generation advances only when the bytes an owner would report change.
    published_state: std::sync::atomic::AtomicU64,
    published_scratch: std::sync::atomic::AtomicU64,
    backing_generation: std::sync::atomic::AtomicU64,
}

impl CardDevice {
    pub(super) fn new(step: FlashStep<'static>, moe: SplitMoeAt<'static>) -> Self {
        let stream_width = step.geometry.branches * step.geometry.hidden;
        let logits_width = step.model.vocab;
        Self {
            step,
            moe,
            stream_width,
            logits_width,
            accounting: crate::family::mem::accounting_report::AccountingSlot::new(),
            published_state: std::sync::atomic::AtomicU64::new(0),
            published_scratch: std::sync::atomic::AtomicU64::new(0),
            backing_generation: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// The kernel the single-row EXL3 projections of this context run on (`legacy`, `wide1`, ...),
    /// from `FIFI_EXL3_SINGLE_GATHER` or the shuffle kernel; the Flash-Next load line does not print it.
    #[cfg(test)]
    pub(super) fn single_row_kernel_name(&self) -> Result<&'static str, EngError> {
        self.step.ctx.single_row_kernel_name()
    }

    /// The single-row launch counters of this context, since it was made: the receipt run's proof
    /// that the grouped launches of the served step (the mixer inputs and the shared expert) ran
    /// on the wide kernel, one launch per group.
    #[cfg(test)]
    pub(super) fn kernel_launches(&self) -> crate::kernels::single_row::SingleRowLaunches {
        self.step.ctx.exl3_launch_counts()
    }

    /// The bank's statistics line for the load log and the per-job report.
    pub(super) fn bank_misses(&self) -> u64 {
        self.moe.bank().stats().misses
    }

    /// The bank's admit-path counters for the request log's `prefill_bank_*` keys (log-only).
    pub(super) fn bank_report(&self) -> crate::sched::job::PrefillBankReport {
        self.moe.bank().prefill_report()
    }

    /// The bank's placement digest ([`bank_placement_digest`]): what a run record's step-0
    /// logits hash compares at.
    #[cfg(test)]
    pub(super) fn placement_digest(&self) -> (u32, String) {
        bank_placement_digest(&self.moe)
    }
}

/// The expert bank's placement state: slots per layer and a SHA-256 over every layer's
/// `(place, expert)` residents, by place. The step-0 logits of a run follow this state (the
/// bank size and the free VRAM at load pick the residents), so two run records compare only
/// at the same digest.
#[cfg(test)]
fn bank_placement_digest(moe: &SplitMoeAt<'static>) -> (u32, String) {
    use sha2::{Digest, Sha256};
    let state = moe.bank().state();
    let geometry = *state.geometry();
    let mut hasher = Sha256::new();
    for layer in 0..geometry.layers {
        hasher.update((layer as u32).to_le_bytes());
        for (place, expert) in state.places().occupied(layer) {
            hasher.update(place.to_le_bytes());
            hasher.update(expert.to_le_bytes());
        }
    }
    (geometry.slots as u32, format!("{:x}", hasher.finalize()))
}

impl StartSink for CardDevice {
    fn write_step_params(&mut self, token: i32, pos: i32) -> Result<(), EngError> {
        let params = StepParams::new(token, pos)?;
        let range = self.step.params()?;
        range
            .buffer()
            .write_at(&self.step.stream, range.offset(), &params.to_bytes())
    }

    fn write_stream(&mut self, stream: &[f32]) -> Result<(), EngError> {
        let range = self.step.slot(Slot::Stream)?;
        range
            .buffer()
            .write_at(&self.step.stream, range.offset(), &f32_le_bytes(stream))
    }

    /// The PLE projections stage their own embedding; the start needs no copy of it.
    fn write_ple_embedding(&mut self, _embedding: &[f32]) -> Result<(), EngError> {
        Ok(())
    }
}

impl TokenDevice for CardDevice {
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        Some(CardDevice::accounting_slot(self))
    }
    fn publish_accounting(&self) -> bool {
        CardDevice::publish_accounting(self)
    }

    fn begin_token(&mut self) -> Result<(), EngError> {
        self.step.begin_token()
    }

    fn layers(&mut self, range: Range<usize>, pos: usize) -> Result<(), EngError> {
        if range.is_empty() {
            return Ok(());
        }
        self.step.run_layers(range, pos, 1, &mut self.moe)
    }

    fn read_stream(&mut self) -> Result<Vec<f32>, EngError> {
        self.step
            .read_f32(self.step.slot(Slot::Stream)?, self.stream_width)
    }

    fn write_stream_back(&mut self, stream: &[f32]) -> Result<(), EngError> {
        StartSink::write_stream(self, stream)
    }

    fn head(&mut self) -> Result<(), EngError> {
        self.step.head(1)
    }

    fn read_logits(&mut self) -> Result<Vec<f32>, EngError> {
        self.step
            .read_f32(self.step.slot(Slot::Logits)?, self.logits_width)
    }

    fn compact_vocab(&self) -> Option<usize> {
        Some(self.logits_width)
    }

    fn compact_row(
        &mut self,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        let logits = self.step.slot(Slot::Logits)?;
        let score = compact_row_from_device_range(
            &self.step.ctx,
            &self.step.stream,
            logits,
            self.logits_width,
            sampler_vocab,
            selected,
        )?;
        Ok(Some(score))
    }

    /// Drains the token's work and refuses a nonzero status word or EXL3 flag (the step poisons
    /// itself, and the driver poisons with it).
    fn check_health(&mut self) -> Result<(), EngError> {
        self.step.finish_token()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        // A reset ends the turn's rung accounting whole — open step and
        // bins — so a turn that never printed its line leaves nothing
        // for the next one.
        self.moe.inner.bank_mut().reset_decode_misses();
        self.step.reset()
    }

    fn bank_misses(&self) -> Option<u64> {
        Some(CardDevice::bank_misses(self))
    }

    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        Some(CardDevice::bank_report(self))
    }

    fn rung_miss_line(&self) -> Option<String> {
        self.moe.bank().decode_miss_line()
    }

    fn discard_decode_step(&self) {
        self.moe.bank().discard_decode_step()
    }
}

impl super::driver::StateIo for CardDevice {
    fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>, EngError> {
        self.step.read_fixed_state()
    }

    fn fixed_state_bytes(&self) -> u64 {
        self.step.fixed_state_bytes()
    }

    fn write_fixed_state(&mut self, parts: &[(StateSlot, Vec<u8>)]) -> Result<(), EngError> {
        self.step.write_fixed_state(parts)
    }

    fn device_snapshot_shape(
        &self,
        tail_bytes: usize,
    ) -> Option<Result<crate::family::step::snapshot::SnapshotShape, EngError>> {
        Some(self.step.snapshot_shape_with_tail(tail_bytes))
    }

    fn export_device_snapshot(
        &self,
        fed: usize,
        tail: &[u8],
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.step.export_snapshot_with_tail(fed, tail).map(Some)
    }

    fn import_device_snapshot<'s>(
        &mut self,
        snap: &'s crate::family::step::snapshot::StateSnapshot,
        tail_bytes: usize,
    ) -> Result<(usize, &'s [u8]), EngError> {
        self.moe.inner.bank_mut().reset_decode_misses();
        self.step.import_snapshot_with_tail(snap, tail_bytes)
    }
}

/// The card implementation of [`ChunkDevice`]: the same [`FlashStep`] and [`SplitMoeAt`] as
/// [`CardDevice`], one step whose plan holds `rows` rows, every launch at the chunk's row count.
/// The chunk's row count is remembered from `write_chunk_params`, so the read-backs know their
/// width.
pub(super) struct CardChunkDevice {
    step: FlashStep<'static>,
    moe: SplitMoeAt<'static>,
    accounting: crate::family::mem::accounting_report::AccountingSlot,
    /// The arena bytes this device last published, and the backing generation it published
    /// them under. The generation advances only when the bytes an owner would report change.
    published_state: std::sync::atomic::AtomicU64,
    published_scratch: std::sync::atomic::AtomicU64,
    backing_generation: std::sync::atomic::AtomicU64,

    /// The PLE projections on the card, when the device route is on: `write_chunk_ple` stages the
    /// chunk's embeddings here and `ple_project_chunk` runs them.
    ple: Option<DevicePle<'static>>,
    stream_width: usize,
    logits_width: usize,
    /// The rows of the chunk in flight, set by `write_chunk_params`.
    m: usize,
}

impl CardChunkDevice {
    pub(super) fn new(step: FlashStep<'static>, moe: SplitMoeAt<'static>) -> Self {
        Self::with_ple(step, moe, None)
    }

    pub(super) fn with_ple(
        step: FlashStep<'static>,
        moe: SplitMoeAt<'static>,
        ple: Option<DevicePle<'static>>,
    ) -> Self {
        let stream_width = step.geometry.branches * step.geometry.hidden;
        let logits_width = step.model.vocab;
        Self {
            step,
            moe,
            ple,
            stream_width,
            logits_width,
            m: 1,
            accounting: crate::family::mem::accounting_report::AccountingSlot::new(),
            published_state: std::sync::atomic::AtomicU64::new(0),
            published_scratch: std::sync::atomic::AtomicU64::new(0),
            backing_generation: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl CardChunkDevice {
    #[cfg(test)]
    pub(super) fn single_row_kernel_name(&self) -> Result<&'static str, EngError> {
        self.step.ctx.single_row_kernel_name()
    }

    #[cfg(test)]
    pub(super) fn kernel_launches(&self) -> crate::kernels::single_row::SingleRowLaunches {
        self.step.ctx.exl3_launch_counts()
    }

    /// The bank's statistics line, as 's.
    pub(super) fn bank_misses(&self) -> u64 {
        self.moe.bank().stats().misses
    }

    /// The bank's admit-path counters for the request log's `prefill_bank_*` keys (log-only).
    pub(super) fn bank_report(&self) -> crate::sched::job::PrefillBankReport {
        self.moe.bank().prefill_report()
    }

    /// The bank's placement digest (slots per layer, SHA-256 of the residents at load):
    /// what a run record's step-0 logits hash compares at.
    #[cfg(test)]
    pub(super) fn placement_digest(&self) -> (u32, String) {
        bank_placement_digest(&self.moe)
    }
}

impl super::driver::chunk::ChunkDevice for CardChunkDevice {
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        Some(CardChunkDevice::accounting_slot(self))
    }
    fn publish_accounting(&self) -> bool {
        CardChunkDevice::publish_accounting(self)
    }

    fn drain(&mut self) -> Result<(), EngError> {
        self.step.stream.synchronize()
    }

    fn write_chunk_params(&mut self, token0: i32, pos: i32, m: i32) -> Result<(), EngError> {
        self.m = usize::try_from(m).map_err(|_| {
            EngError::BadRequest(format!("Flash-Next chunk driver: a negative row count {m}"))
        })?;
        // The kernels read the position word; the token word is unused at m > 1 (the projections
        // carry the rows).
        let params = StepParams::new(token0, pos)?;
        let range = self.step.params()?;
        range
            .buffer()
            .write_at(&self.step.stream, range.offset(), &params.to_bytes())
    }

    fn write_chunk_stream(&mut self, rows: &[f32]) -> Result<(), EngError> {
        let range = self.step.slot(Slot::Stream)?;
        range
            .buffer()
            .write_at(&self.step.stream, range.offset(), &f32_le_bytes(rows))
    }

    /// The device route stages the chunk's embeddings and queues both projections right away:
    /// they depend only on the embeddings, so the two launches ride ahead of the layers and are
    /// done when `ple_project_chunk` reads them back. Without the route there is nothing to
    /// stage; the projections run on the host inside `ple_update`.
    fn write_chunk_ple(&mut self, rows: &[f32]) -> Result<(), EngError> {
        let Some(ple) = self.ple.as_mut() else {
            return Ok(());
        };
        let m = self.m;
        ple.enqueue_chunk(&self.step.ctx, &self.step.stream, rows, m)
    }

    fn ple_project_chunk(&mut self) -> Result<Vec<PleKeyValue>, EngError> {
        let m = self.m;
        let Some(ple) = self.ple.as_ref() else {
            return Err(EngError::Backend {
                operation: "flash_next_cuda_chunk",
                message: "the PLE device route was armed but this device has no projections"
                    .to_string(),
            });
        };
        ple.collect_chunk(&self.step.stream, m)
    }

    fn begin_chunk(&mut self) -> Result<(), EngError> {
        self.moe.begin_chunk();
        self.step.begin_chunk(self.m)
    }

    fn begin_prefill(&mut self) -> Result<(), EngError> {
        // Set the window flag only once the ring's begin_prefill succeeds, so a failed
        // reopen does not leave the window marked open for later logits/decode steps.
        self.moe.begin_prefill()?;
        self.step.prefill_window.set(true);
        Ok(())
    }

    fn begin_prefill_logits(&mut self) -> Result<(), EngError> {
        // Keep the shared kernels for the logits row. Once the pinned stores are drained,
        // its routed experts can use the bank's union admit on the bank stream.
        self.moe.end_prefill()
    }

    fn end_prefill(&mut self) -> Result<(), EngError> {
        self.step.prefill_window.set(false);
        self.moe.end_prefill()
    }

    fn layers(
        &mut self,
        range: std::ops::Range<usize>,
        pos: usize,
        m: usize,
    ) -> Result<(), EngError> {
        if range.is_empty() {
            return Ok(());
        }
        self.step.run_layers(range, pos, m, &mut self.moe)
    }

    fn read_stream(&mut self) -> Result<Vec<f32>, EngError> {
        self.step
            .read_f32(self.step.slot(Slot::Stream)?, self.m * self.stream_width)
    }

    fn write_stream_back(&mut self, rows: &[f32]) -> Result<(), EngError> {
        <Self as super::driver::chunk::ChunkDevice>::write_chunk_stream(self, rows)
    }

    fn head(&mut self) -> Result<(), EngError> {
        self.step.head(self.m)
    }

    fn read_logits(&mut self) -> Result<Vec<f32>, EngError> {
        // The last row of the plan's `[rows][vocab]` logits slot.
        let range = self.step.slot(Slot::Logits)?;
        let last = range.buffer().range(
            range.offset() + (self.m - 1) * self.logits_width * super::step::F32,
            self.logits_width * super::step::F32,
        )?;
        self.step.read_f32(last, self.logits_width)
    }

    fn check_health(&mut self) -> Result<(), EngError> {
        self.step.finish_token()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.m = 1;
        // A reset can land inside an open prefill window; close it so the next single-row
        // step does not ride a stale plan. Best-effort: a failure here means the card is
        // going down, and the step reset below still clears what it can.
        if let Err(error) = self.moe.end_prefill() {
            eprintln!("flash-next cuda: ending the prefill window on reset failed: {error:?}");
        }
        // A reset ends the turn's rung accounting whole — open step and
        // bins — so a turn that never printed its line leaves nothing
        // for the next one.
        self.moe.inner.bank_mut().reset_decode_misses();
        self.step.reset()
    }

    fn bank_misses(&self) -> Option<u64> {
        Some(self.moe.bank().stats().misses)
    }

    fn rung_miss_line(&self) -> Option<String> {
        self.moe.bank().decode_miss_line()
    }

    fn discard_decode_step(&self) {
        self.moe.bank().discard_decode_step()
    }

    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        Some(CardChunkDevice::bank_report(self))
    }
}

impl super::driver::StateIo for CardChunkDevice {
    fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>, EngError> {
        self.step.read_fixed_state()
    }

    fn fixed_state_bytes(&self) -> u64 {
        self.step.fixed_state_bytes()
    }

    fn write_fixed_state(&mut self, parts: &[(StateSlot, Vec<u8>)]) -> Result<(), EngError> {
        self.step.write_fixed_state(parts)
    }

    fn device_snapshot_shape(
        &self,
        tail_bytes: usize,
    ) -> Option<Result<crate::family::step::snapshot::SnapshotShape, EngError>> {
        Some(self.step.snapshot_shape_with_tail(tail_bytes))
    }

    fn export_device_snapshot(
        &self,
        fed: usize,
        tail: &[u8],
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.step.export_snapshot_with_tail(fed, tail).map(Some)
    }

    fn import_device_snapshot<'s>(
        &mut self,
        snap: &'s crate::family::step::snapshot::StateSnapshot,
        tail_bytes: usize,
    ) -> Result<(usize, &'s [u8]), EngError> {
        self.moe.inner.bank_mut().reset_decode_misses();
        self.step.import_snapshot_with_tail(snap, tail_bytes)
    }
}

impl CardDevice {
    /// This device's accounting publication point, for the owner thread to publish into.
    pub(super) fn accounting_slot(
        &self,
    ) -> crate::family::mem::accounting_report::AccountingSlot {
        self.accounting.clone()
    }

    /// Publish what this device can prove at an owner-thread lifecycle boundary: the bytes its
    /// own arenas back. Occupancy, liveness, retention and credit stay absent, so the parent
    /// keeps its conservative commitment for them rather than reading an absent figure as zero.
    pub(super) fn publish_accounting(&self) -> bool {
        let (state_bytes, scratch_bytes) = self.step.accounting_backed_bytes();
        let generation = observe_backing_generation(
            &self.accounting,
            &self.published_state,
            &self.published_scratch,
            &self.backing_generation,
            state_bytes,
            scratch_bytes,
        );
        publish_arena_rows(&self.accounting, generation, state_bytes, scratch_bytes)
    }
}

impl Drop for CardDevice {
    fn drop(&mut self) {
        // A cancelled or terminated device must not leave an actionable report behind.
        self.accounting.invalidate();
    }
}

impl CardChunkDevice {
    /// This device's accounting publication point, for the owner thread to publish into.
    pub(super) fn accounting_slot(
        &self,
    ) -> crate::family::mem::accounting_report::AccountingSlot {
        self.accounting.clone()
    }

    /// Publish what this device can prove at an owner-thread lifecycle boundary.
    pub(super) fn publish_accounting(&self) -> bool {
        let (state_bytes, scratch_bytes) = self.step.accounting_backed_bytes();
        let generation = observe_backing_generation(
            &self.accounting,
            &self.published_state,
            &self.published_scratch,
            &self.backing_generation,
            state_bytes,
            scratch_bytes,
        );
        publish_arena_rows(&self.accounting, generation, state_bytes, scratch_bytes)
    }
}

impl Drop for CardChunkDevice {
    fn drop(&mut self) {
        // A cancelled or terminated device must not leave an actionable report behind.
        self.accounting.invalidate();
    }
}

/// The backing generation for the arena bytes an owner would report. It advances only when the
/// bytes change, so an unchanged device publishes once and an ordinary decode pays for nothing.
fn observe_backing_generation(
    accounting: &crate::family::mem::accounting_report::AccountingSlot,
    published_state: &std::sync::atomic::AtomicU64,
    published_scratch: &std::sync::atomic::AtomicU64,
    backing_generation: &std::sync::atomic::AtomicU64,
    state_bytes: u64,
    scratch_bytes: u64,
) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let previous = (published_state.load(Relaxed), published_scratch.load(Relaxed));
    if previous != (state_bytes, scratch_bytes) {
        published_state.store(state_bytes, Relaxed);
        published_scratch.store(scratch_bytes, Relaxed);
        accounting.mark_dirty();
        return backing_generation.fetch_add(1, Relaxed).saturating_add(1);
    }
    backing_generation.load(Relaxed)
}

/// Publish the rows a card device states: its state arena and its scratch arena, with every
/// figure the device does not track left absent.
fn publish_arena_rows(
    accounting: &crate::family::mem::accounting_report::AccountingSlot,
    generation: u64,
    state_bytes: u64,
    scratch_bytes: u64,
) -> bool {
    use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
    use crate::family::mem::resource_ledger::ResourceCategory;
    if !accounting.take_dirty() && accounting.published_generation() == Some(generation) {
        return false;
    }
    let row = |category, backed_bytes| CategoryAccounting {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
        category,
        finalized_requirement_bytes: None,
        backed_bytes,
        occupied_bytes: None,
        live_bytes: None,
        retained_bytes: None,
        sidecar_bytes: None,
        outstanding_credit_bytes: None,
    };
    accounting.publish_at(
        generation,
        AccountingReport {
            worker_instance_id: String::new(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: generation,
            snapshot_sequence: 0,
            categories: vec![
                row(ResourceCategory::GlobalKv, state_bytes),
                row(ResourceCategory::ExecutionWorkspace, scratch_bytes),
            ],
        },
    )
}

#[cfg(test)]
mod accounting_tests {
    use super::*;

    /// The rows a card device states carry the arenas' own bytes and nothing the device cannot
    /// prove: an absent occupancy is not a zero.
    #[test]
    fn the_rows_state_only_what_the_arenas_back() {
        use crate::family::mem::accounting_report::AccountingSlot;
        use crate::family::mem::resource_ledger::ResourceCategory;

        let slot = AccountingSlot::new();
        slot.set_worker_instance("w1");
        assert!(publish_arena_rows(&slot, 1, 4096, 2048));
        let report = slot.latest().expect("a published snapshot");
        assert_eq!(report.worker_instance_id, "w1");
        assert_eq!(report.allocation_generation, 1);
        let kv = report
            .row(crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice, ResourceCategory::GlobalKv)
            .expect("the state arena row");
        assert_eq!(kv.backed_bytes, 4096);
        assert!(kv.occupied_bytes.is_none() && kv.live_bytes.is_none());
        let workspace = report
            .row(crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice, ResourceCategory::ExecutionWorkspace)
            .expect("the scratch arena row");
        assert_eq!(workspace.backed_bytes, 2048);
        assert!(
            !report.authorizes(crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice, ResourceCategory::GlobalKv),
            "a row that cannot account for its occupancy authorizes nothing"
        );
        // An unchanged device publishes once.
        assert!(!publish_arena_rows(&slot, 1, 4096, 2048));
    }
}
