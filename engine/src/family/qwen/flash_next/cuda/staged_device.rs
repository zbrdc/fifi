//! The card implementation of [`TokenDevice`] for a Flash-Next GGUF: the GGUF decode step
//! (`staged_moe.rs`) over the routed-expert owner, for the opt-in serving path
//! (`INFERENCE_FLASH_NEXT_GGUF_SERVE`, `load/gguf/start.rs`).
//!
//! WHAT: [`GgufCardDevice`] owns a [`GgufStep`] and the [`GgufMoeOwner`] bound to it. It maps
//! the driver's calls onto the step's kernel calls, method for method as the EXL3 pack's
//! `CardDevice` (`device.rs`) does. Synchronous copies on the step's stream write the token
//! start before the first layer. These copies write the step parameters in the words block
//! and the stream in the step arena. The stream read-back at the PLE layer and the logits
//! read-back wait for the queued work.
//!
//! Each side of the PLE update is a separate layer walk with one MoE binding. The step refuses
//! ranges outside its layer window or across the PLE boundary.
//!
//! A GGUF trunk has no expert bank and no disk rung, so the bank and rung reports keep the
//! trait's `None` defaults.

use std::{ops::Range, time::Duration};

use super::{
    driver::{FlashStateDevice, StateIo, StateSlot, TokenDevice, TokenFeeds},
    feeds::StartSink,
    phases::Phases,
    staged_moe::{GgufMoeOwner, GgufStep},
    step::FlashStatePart,
    step_plan::Slot,
};
use crate::{
    EngError,
    family::{
        decode_step::draw::{DrawBuffers, route},
        expert_bank::BankStats,
        sampler::Sampler,
        scoring::CompactRow,
        step::stepper::compact_row_from_device_range,
        tensor_bytes::f32_le_bytes,
    },
    kernels::cuda::resident::{shortlist::WIDE_K, step_params::StepParams},
};

/// The GGUF step and its MoE owner behind the token driver.
pub(in crate::family::qwen::flash_next) struct GgufCardDevice<'a> {
    step: GgufStep<'a>,
    moe: GgufMoeOwner<'a>,
    /// `branches * hidden`.
    stream_width: usize,
    /// The width of the head's output (the padded vocabulary).
    logits_width: usize,
    /// The bank's counters at the last report. Holds `None` until the first report.
    reported: Option<BankStats>,
    /// Cached `(row_cap, sampler_vocab, buffers)` for batched decode windows so repeated windows
    /// reuse device draw scratch and `probs` instead of allocating and freeing per step.
    window_draw: Option<(usize, usize, DrawBuffers)>,
}

crate::family::mem::accounting_report::forward_accounting_owner!(['a] GgufCardDevice<'a>, step);

impl<'a> GgufCardDevice<'a> {
    /// The caller must build `moe` from `step` (`GgufMoeOwner::new`). Every bind below checks it.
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
            window_draw: None,
        }
    }

    /// Opens the optional Honeycomb store for this device (`SessionParkMode::Off` default).
    pub(super) fn open_mixed_park(
        &self,
        weights_hex: &str,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
        share_with_kv_disk: bool,
    ) -> Result<Option<crate::family::session_park::SessionParkStore>, EngError> {
        let (ctx, _stream, arena, plan) = self.step.step().park_parts();
        plan.open_honeycomb_park(
            ctx,
            arena,
            "flash_next",
            "flash-next gguf cuda",
            weights_hex,
            text_identity,
            "flash-next-cuda-qsa",
            crate::family::session_park::SessionParkMode::Off,
            kv_cache,
            share_with_kv_disk,
        )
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

    /// The GGUF feed stages its own PLE rows on the host (`GgufTokenFeeds`). The start needs no
    /// copy of the embedding, as for the pack.
    fn write_ple_embedding(&mut self, _embedding: &[f32]) -> Result<(), EngError> {
        Ok(())
    }
}

impl GgufCardDevice<'_> {
    /// Runs one exact batched decode window. It writes row starts into each part's state words
    /// and the shared stream slot. Layers run in two walks around the host PLE update. The head
    /// projects all rows and draws each row from its own sampler.
    pub(super) fn step_parts<F: TokenFeeds>(
        &mut self,
        parts: &mut [&mut FlashStatePart],
        feeds: &mut [&mut F],
        tokens: &[u32],
        positions: &[usize],
        samplers: &[&Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        let result =
            self.step_parts_inner(parts, feeds, tokens, positions, samplers, sampler_vocab);
        if result.is_err() {
            // The window drops its rows on an error: drain queued work before their state
            // buffers are released.
            let _ = self.step.sync_stream();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn step_parts_inner<F: TokenFeeds>(
        &mut self,
        parts: &mut [&mut FlashStatePart],
        feeds: &mut [&mut F],
        tokens: &[u32],
        positions: &[usize],
        samplers: &[&Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        let m = parts.len();
        let inner_rows = self.step.step().rows;
        if m < 2
            || m != feeds.len()
            || m != tokens.len()
            || m != positions.len()
            || m != samplers.len()
            || m > inner_rows
        {
            return Err(EngError::BadRequest(format!(
                "a Flash-Next GGUF batched step needs 2 to {inner_rows} matching rows"
            )));
        }
        let (positions_cap, ple_embed) = {
            let inner = self.step.step();
            (inner.state_plan.positions(), inner.geometry.ple_embed)
        };
        if sampler_vocab == 0 || sampler_vocab > self.logits_width {
            return Err(EngError::BadRequest(format!(
                "the sampler vocabulary {sampler_vocab} is outside 0..{}",
                self.logits_width
            )));
        }
        if positions.iter().any(|&pos| pos >= positions_cap) {
            return Err(EngError::ContextLimit(format!(
                "a batched Flash-Next row reaches the {positions_cap} cached positions"
            )));
        }
        if parts.iter().any(|part| part.is_poisoned()) {
            return Err(EngError::BadRequest(
                "a Flash-Next batched row's state part is poisoned".into(),
            ));
        }
        for &token in tokens {
            if token as usize >= sampler_vocab {
                return Err(EngError::BadRequest(format!(
                    "token id {token} is outside the sampler vocabulary 0..{sampler_vocab}"
                )));
            }
        }
        // Host rows first: a feed failure changes no device state.
        let mut starts = Vec::with_capacity(m);
        for (r, &token) in tokens.iter().enumerate() {
            let start = feeds[r].begin(token)?;
            if start.stream.len() != self.stream_width {
                return Err(EngError::BadRequest(format!(
                    "the start stream has {} values, expected {}",
                    start.stream.len(),
                    self.stream_width
                )));
            }
            if start.ple_embedding.len() != ple_embed {
                return Err(EngError::BadRequest(format!(
                    "the PLE embedding has {} values, expected {ple_embed}",
                    start.ple_embedding.len()
                )));
            }
            starts.push(start);
        }
        self.step.step().clock.begin_step();
        self.step.step().begin_token()?;
        for r in 0..m {
            self.step.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let step = self.step.step();
                step.begin_token()?;
                let token = i32::try_from(tokens[r]).map_err(|_| {
                    EngError::BadRequest("batched token does not fit an i32".into())
                })?;
                let pos = i32::try_from(positions[r]).map_err(|_| {
                    EngError::BadRequest("batched position does not fit an i32".into())
                })?;
                let params = StepParams::new(token, pos)?;
                let range = step.params()?;
                range
                    .buffer()
                    .write_at_enqueue(&step.stream, range.offset(), &params.to_bytes())
            })();
            self.step.swap_state_part(parts[r]);
            result?;
            let step = self.step.step();
            let stream_row = step.slot_row(Slot::Stream, r, self.stream_width)?;
            stream_row.buffer().write_at_enqueue(
                &step.stream,
                stream_row.offset(),
                &f32_le_bytes(&starts[r].stream),
            )?;
        }
        let layers = self.step.step().layers.clone();
        let ple = self.step.step().ple_layer();
        {
            let Self { step, moe, .. } = self;
            step.run_parts_layers(moe, layers.start..ple, positions, parts)?;
        }
        // The stream comes back at the PLE layer, each row updates its feed's PLE state, and the
        // summed rows go back before the second layer walk.
        {
            let mut values = {
                let inner = self.step.step();
                let range = inner.slot(Slot::Stream)?;
                inner.read_f32(range, m * self.stream_width)?
            };
            for r in 0..m {
                feeds[r].prepare_ple(tokens[r])?;
                let begin = r * self.stream_width;
                let end = begin + self.stream_width;
                let update = feeds[r].ple_update(tokens[r], &values[begin..end])?;
                if update.len() != self.stream_width {
                    return Err(EngError::BadRequest(format!(
                        "the PLE update has {} values for a stream of {}",
                        update.len(),
                        self.stream_width
                    )));
                }
                for (value, delta) in values[begin..end].iter_mut().zip(&update) {
                    *value += delta;
                }
            }
            StartSink::write_stream(self, &values)?;
        }
        {
            let Self { step, moe, .. } = self;
            step.run_parts_layers(moe, ple..layers.end, positions, parts)?;
        }
        let drawn = {
            let inner = self.step.step();
            inner.head(m)?;
            let routes: Vec<_> = positions
                .iter()
                .zip(samplers)
                .map(|(&pos, sampler)| route(sampler, pos as u64, WIDE_K, sampler_vocab))
                .collect();
            let logits = inner.slot(Slot::Logits)?;
            if self
                .window_draw
                .as_ref()
                .is_none_or(|(have, vocab, _)| *have < m || *vocab != sampler_vocab)
            {
                let cap = crate::family::decode_step::window::window_capacity(m)?;
                self.window_draw = Some((
                    cap,
                    sampler_vocab,
                    DrawBuffers::new_strided(
                        &inner.ctx,
                        cap,
                        sampler_vocab,
                        self.logits_width,
                        WIDE_K,
                    )?,
                ));
            }
            let (_, _, draw) = self.window_draw.as_ref().expect("window draw initialized");
            let drawn = draw.draw_at(&inner.ctx, &inner.stream, logits, &routes)?;
            inner.finish_token()?;
            drawn
        };
        for part in parts.iter_mut() {
            self.step.swap_state_part(part);
            let result = self.step.step().finish_token();
            self.step.swap_state_part(part);
            result?;
        }
        Ok(drawn)
    }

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

    fn compact_vocab(&self) -> Option<usize> {
        Some(self.logits_width)
    }

    fn compact_row(
        &mut self,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        let step = self.step.step();
        let score = compact_row_from_device_range(
            &step.ctx,
            &step.stream,
            step.slot(Slot::Logits)?,
            self.logits_width,
            sampler_vocab,
            selected,
        )?;
        Ok(Some(score))
    }

    fn takes_tokens(&self) -> bool {
        true
    }

    fn greedy_token(&mut self, sampler_vocab: usize) -> Result<Option<u32>, EngError> {
        let step = self.step.step();
        let token = step.argmax_token(sampler_vocab);
        let _ = step.clock.close(&step.stream, Phases::End.index(), 0);
        token.map(Some)
    }

    fn takes_shortlist(&self) -> bool {
        true
    }

    fn shortlist_token(
        &self,
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        self.step
            .step()
            .shortlist_token(sampler, sampler_vocab)
            .map(Some)
    }

    fn shortlist_token_masked(
        &self,
        sampler: &mut crate::family::sampler::Sampler,
        bitmask: &crate::tokenizer::lazy_grammar::LogitBitmask,
        sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        self.step
            .step()
            .shortlist_token_masked(sampler, bitmask, sampler_vocab)
            .map(Some)
    }

    fn finish_resident_head(&self) -> Result<(), EngError> {
        let done = self.step.step().finish_token();
        let step = self.step.step();
        let _ = step.clock.close(&step.stream, Phases::End.index(), 0);
        done
    }

    /// Drains the token's work and refuses a nonzero status word or arithmetic flag (the step
    /// poisons itself, and the driver poisons with it).
    fn check_health(&mut self) -> Result<(), EngError> {
        self.finish_resident_head()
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

    fn save_mixed_park_anchor(
        &self,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        tail: &[u8],
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        let (ctx, stream, arena, plan) = self.step.step().park_parts();
        plan.save_mixed_park_anchor(ctx, stream, arena, park, key, kind, tail, cancel)
    }

    fn restore_mixed_park_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<Option<(usize, Vec<u8>)>, EngError> {
        let step = self.step.step_mut();
        let (ctx, stream, arena, plan) = step.park_parts();
        let out = plan.restore_mixed_park_anchor(ctx, stream, arena, park, prompt, limit)?;
        if out.is_some() {
            step.clear_after_restore();
        }
        Ok(out)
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

    fn batched(&self) -> bool {
        self.step.step().gguf_decode_step() && self.step.step().rows >= 2
    }

    fn direct_window_rows(&self) -> usize {
        self.step.step().rows
    }

    fn step_parts<F: TokenFeeds>(
        &mut self,
        parts: &mut [&mut Self::StatePart],
        feeds: &mut [&mut F],
        tokens: &[u32],
        positions: &[usize],
        samplers: &[&Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        GgufCardDevice::step_parts(
            self,
            parts,
            feeds,
            tokens,
            positions,
            samplers,
            sampler_vocab,
        )
    }
}
