//! The card implementation of [`TokenDevice`] for a Flash-Next GGUF: the GGUF decode step
//! (`staged_moe.rs`) over the routed-expert owner, for the opt-in serving path
//! (`INFERENCE_FLASH_NEXT_GGUF_SERVE`, `load/gguf/start.rs`).
//!
//! WHAT: [`GgufCardDevice`] owns a [`GgufStep`] and the [`GgufMoeOwner`] bound to it and maps the
//! driver's calls onto the step's launches, method for method as the EXL3 pack's `CardDevice`
//! (`device.rs`) does. The token start is written with synchronous copies on the step's stream
//! (the step parameters in the words block, the stream in the step arena), ordered before the
//! first layer; the stream read-back at the PLE layer and the logits read-back wait for the
//! queued work.
//!
//! Each side of the PLE update is a separate layer walk with one MoE binding. The step refuses
//! ranges outside its layer window or across the PLE boundary.
//!
//! A GGUF trunk has no expert bank and no disk rung, so the bank and rung reports keep the
//! trait's `None` defaults.

use std::{ops::Range, time::Duration};

use super::{
    driver::{FlashStateDevice, StateIo, StateSlot, TokenDevice},
    feeds::StartSink,
    phases::Phases,
    staged_moe::{GgufMoeOwner, GgufStep},
    step::FlashStatePart,
    step_plan::Slot,
};
use crate::{
    EngError,
    family::{expert_bank::BankStats, tensor_bytes::f32_le_bytes},
    kernels::cuda::resident::step_params::StepParams,
};

/// The GGUF step and its MoE owner behind the token driver.
pub(in crate::family::qwen::flash_next) struct GgufCardDevice<'a> {
    step: GgufStep<'a>,
    moe: GgufMoeOwner<'a>,
    /// `branches * hidden`.
    stream_width: usize,
    /// The width of the head's output (the padded vocabulary).
    logits_width: usize,
    /// The bank's counters at the last report; `None` until the first.
    reported: Option<BankStats>,
}

crate::family::mem::accounting_report::forward_accounting_owner!(['a] GgufCardDevice<'a>, step);

impl<'a> GgufCardDevice<'a> {
    /// `moe` must have been built from `step` (`GgufMoeOwner::new`); every bind below checks it.
    pub(super) fn new(step: GgufStep<'a>, moe: GgufMoeOwner<'a>) -> Self {
        let inner = step.step();
        let stream_width = inner.geometry.branches * inner.geometry.hidden;
        let logits_width = inner.model.vocab;
        Self {
            step,
            moe,
            stream_width,
            logits_width,
            reported: None,
        }
    }
}

impl StartSink for GgufCardDevice<'_> {
    fn write_step_params(&mut self, token: i32, pos: i32) -> Result<(), EngError> {
        let params = StepParams::new(token, pos)?;
        let step = self.step.step();
        let range = step.params()?;
        range
            .buffer()
            .write_at_enqueue(&step.stream, range.offset(), &params.to_bytes())
    }

    fn write_stream(&mut self, stream: &[f32]) -> Result<(), EngError> {
        let step = self.step.step();
        let range = step.slot(Slot::Stream)?;
        range
            .buffer()
            .write_at_enqueue(&step.stream, range.offset(), &f32_le_bytes(stream))
    }

    /// The GGUF feed stages its own PLE rows on the host (`GgufTokenFeeds`); the start needs no
    /// copy of the embedding, as for the pack.
    fn write_ple_embedding(&mut self, _embedding: &[f32]) -> Result<(), EngError> {
        Ok(())
    }
}

impl GgufCardDevice<'_> {
    /// Prints the phase clock's report and the expert bank's counters since the last report.
    fn report(&mut self) {
        eprint!("{}", self.step.step().clock.take_report());
        let now = self.moe.stats().clone();
        if let Some(before) = self.reported.replace(now.clone()) {
            let mib =
                |passes: u64| passes as f64 * self.moe.record_bytes() as f64 / (1u64 << 20) as f64;
            eprintln!(
                "flash-next gguf cuda: expert bank since the last report: {} picks, {} hits, {} \
                 misses ({:.1}% of the picks held a slot), {} demotions, {:.1} MiB of misses at \
                 {} record bytes",
                now.picks - before.picks,
                now.hits - before.hits,
                now.misses - before.misses,
                100.0 * (now.hits - before.hits) as f64 / (now.picks - before.picks).max(1) as f64,
                now.demotions - before.demotions,
                mib(now.misses - before.misses),
                self.moe.record_bytes(),
            );
        }
    }
}

impl TokenDevice for GgufCardDevice<'_> {
    fn begin_token(&mut self) -> Result<(), EngError> {
        self.step.step().clock.begin_step();
        self.step.step().begin_token()
    }
    fn mark(&mut self, phase: usize) -> Result<(), EngError> {
        self.step.step().mark(phase);
        Ok(())
    }
    fn host_phase(&mut self, phase: Phases, spent: Duration) {
        self.step.step().clock.host_only(phase.index(), spent);
    }
    fn step_kind(&mut self, sampled: bool) {
        self.step.step().clock.set_group(usize::from(sampled));
    }

    fn layers(&mut self, range: Range<usize>, pos: usize) -> Result<(), EngError> {
        self.step.run_layers(&mut self.moe, range, pos)
    }

    fn read_stream(&mut self) -> Result<Vec<f32>, EngError> {
        let step = self.step.step();
        step.read_f32(step.slot(Slot::Stream)?, self.stream_width)
    }

    fn write_stream_back(&mut self, stream: &[f32]) -> Result<(), EngError> {
        StartSink::write_stream(self, stream)
    }

    fn head(&mut self) -> Result<(), EngError> {
        self.step.step().head(1)
    }

    fn read_logits(&mut self) -> Result<Vec<f32>, EngError> {
        let step = self.step.step();
        step.read_f32(step.slot(Slot::Logits)?, self.logits_width)
    }

    /// Drains the token's work and refuses a nonzero status word or arithmetic flag (the step
    /// poisons itself, and the driver poisons with it).
    fn check_health(&mut self) -> Result<(), EngError> {
        let done = self.step.step().finish_token();
        let step = self.step.step();
        let _ = step.clock.close(&step.stream, Phases::End.index(), 0);
        done
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.report();
        self.step.step().reset()
    }
}

impl StateIo for GgufCardDevice<'_> {
    fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>, EngError> {
        self.step.step().read_fixed_state()
    }

    fn fixed_state_bytes(&self) -> u64 {
        self.step.step().fixed_state_bytes()
    }

    fn write_fixed_state(&mut self, parts: &[(StateSlot, Vec<u8>)]) -> Result<(), EngError> {
        self.step.step_mut().write_fixed_state(parts)
    }

    fn device_snapshot_shape(
        &self,
        tail_bytes: usize,
    ) -> Option<Result<crate::family::step::snapshot::SnapshotShape, EngError>> {
        Some(self.step.step().snapshot_shape_with_tail(tail_bytes))
    }

    fn export_device_snapshot(
        &self,
        fed: usize,
        tail: &[u8],
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.step
            .step()
            .export_snapshot_with_tail(fed, tail)
            .map(Some)
    }

    fn import_device_snapshot<'s>(
        &mut self,
        snap: &'s crate::family::step::snapshot::StateSnapshot,
        tail_bytes: usize,
    ) -> Result<(usize, &'s [u8]), EngError> {
        self.step
            .step_mut()
            .import_snapshot_with_tail(snap, tail_bytes)
    }
}

impl FlashStateDevice for GgufCardDevice<'_> {
    type StatePart = FlashStatePart;

    fn new_state_part(&mut self) -> Result<Self::StatePart, EngError> {
        self.step.new_state_part()
    }

    fn swap_state_part(&mut self, part: &mut Self::StatePart) {
        self.step.swap_state_part(part);
    }

    fn state_bytes(&self) -> u64 {
        self.step.state_bytes()
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.step.free_device_bytes()
    }

    fn embedding_rows(&self) -> usize {
        self.step.step().model.vocab
    }

    fn state_is_poisoned(&self) -> bool {
        self.step.state_is_poisoned()
    }

    fn sync_stream(&self) -> Result<(), EngError> {
        self.step.sync_stream()
    }
}
