//! The `ExecutorOps` adapter of the resident Qwen3.6 step.
//!
//! `QwenResidentStep` is the adapter itself, not a new trait. It is the model side of the shared
//! decode session (`family/session.rs`) and implements [`TokenStepper`]. The session type is the
//! shared [`DecodeSession`]. It owns the committed tokens, the pending token, the finish flag, EOS,
//! the output limit, the context limit, and cancellation. This file holds no finish rule of its
//! own. The device state lives in the step.
//!
//! The call order and behaviour match the Flash-Next and Q36 executors: `reset`, `boundary`,
//! `prefill` for each chunk, then `decode` until a finish. A prompt feeds every token except the
//! last through `feed`. The step computes those logits and does not read them, keeping one code
//! path. Each `decode` uses device sampling by default. Greedy decoding uses argmax. top_k1..20
//! reads compact candidates for the same host draw. Q36_CUDA_DEVICE_SHORTLIST=0 restores the host
//! path. Unsupported requests retain the full host path. For non-greedy requests, the device argmax
//! is still only the chain value, not the sampler's choice.
//!
//! Errors. A failure inside the step poisons the state (`step.rs`) and returns the original error
//! unchanged. After any error, the caller resets the session before reusing it. The engine worker
//! owns that recovery (`sched/worker.rs`), exactly as for the Q36 executor.
//!
//! `Projector` stays the parity oracle for `linear` and `expert_linear`, and `rows` keeps
//! returning `BadRequest`: nothing here touches either.
//!
//! Prefix reuse adds no rule of its own. The two methods below are the same glue as the Mac arm,
//! and the shared session rules decide everything. What differs is the state value. The CUDA export
//! copies slot 0 and the first `tokens` KV rows to host bytes. The restore copies those bytes back
//! into the same buffers. These copies preserve saved bytes, but chunk partitioning can change
//! after a restore. Comparisons against cold chunked prefill use numerical tolerances, not bitwise
//! equality. Tiered prefix saving is experimental and requires `Q36_TIERED_PREFIX=1`. Check its
//! numerical behavior against a fresh prefill. A capture needs no invalidation because the graph
//! bakes addresses, not positions. The next token rewrites the `pos`/`kv_len` words from the
//! imported `tokens` count.

use super::prefix::{CudaPrefillPath, CudaSavedPrefix, entry_bytes, stored_prefix_report};
use super::step::{ChunkVerdict, QwenResidentStep};
use crate::{
    EngError,
    family::{
        decode_step::draw::host_draw,
        executor::{
            BackgroundPhase, ExecutorOps, GenerationState, impl_serial_score, score_serial_rows,
        },
        kv_disk::{DiskOwner, SharedDiskBudget},
        kv_format::KvTransformMeta,
        mem::resource_ledger::ResourceLedger,
        prefill::piece_rows::{MEASURED_ANCHORS, piece_rows},
        sampler::Sampler,
        scoring::CompactRow,
        session::{
            DecodeSession, Limits, PrefixIdentity, SaveKind, StoreLimits, TokenStepper,
            check_prompt, shadow_block_lcp_enabled,
        },
        session_park::shared_disk_and_park_budget,
    },
    sched::job::PrefixReport,
    tokenizer::DecodeBatch,
};
use std::sync::Arc;
use std::time::Instant;

type Result<T> = std::result::Result<T, EngError>;

/// The prefill arm `feed_rows` takes for one chunk-gate verdict. This enum is the one switch of the
/// chunk path. Every refusal maps to the per-token arm. The accept maps to the `Chunked` arm (with
/// the `m_sess` cap of the accept verdict) and the driver call in `feed_rows`. The exhaustive match
/// there makes the switch one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkPath {
    /// One token per step: the default `TokenStepper::feed_rows` loop's own arm.
    PerToken,
    /// The chunk driver, at the admitted M_sess of the arena.
    Chunked { m_sess: usize },
}

pub(super) fn chunk_path_of(verdict: &ChunkVerdict) -> ChunkPath {
    match verdict {
        ChunkVerdict::Ready { m_sess } => ChunkPath::Chunked { m_sess: *m_sess },
        _ => ChunkPath::PerToken,
    }
}

/// The rows of a worker piece at `p0`. This equals the admitted arena, cut by the piece-time model
/// at the piece's end depth. The chunk loop plans its pieces by the same rule.
pub(super) fn piece_of(verdict: &ChunkVerdict, p0: usize, sm_count: usize) -> Option<usize> {
    match verdict {
        ChunkVerdict::Ready { m_sess } => Some(piece_rows(MEASURED_ANCHORS, sm_count, p0, *m_sess)),
        _ => None,
    }
}

/// Feeds `tokens` one by one and stops at the first failure. This is the default
/// `TokenStepper::feed_rows` loop's body. The CUDA override shares it so the two cannot drift
/// while the chunk path is staged.
pub(super) fn feed_per_token(step: &mut impl TokenStepper, tokens: &[u32]) -> Result<()> {
    tokens.iter().try_for_each(|&token| step.feed(token))
}

impl TokenStepper for QwenResidentStep<'_> {
    const OPERATION: &'static str = "qwen36_cuda";

    /// Feeds one prompt token: the whole step runs, nothing is read back.
    fn feed(&mut self, token: u32) -> Result<()> {
        self.run_token(token, false).map(|_| ())
    }

    /// Feeds `tokens` in order as prompt rows, routed through the chunk gate, as in the Flash-Next
    /// executor.
    fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
        let verdict = self.chunk_ready();
        self.note_feed_rows(&verdict, tokens.len());
        match chunk_path_of(&verdict) {
            ChunkPath::PerToken => {
                // The per-token arm records its rows too, so the report rows sum to the
                // prompt on every path and the job line can carry them.
                for &token in tokens {
                    let p0 = self.tokens();
                    let opened = Instant::now();
                    TokenStepper::feed(self, token)?;
                    let ns = u64::try_from(opened.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    self.record_feed(p0, ns);
                }
                Ok(())
            }
            ChunkPath::Chunked { m_sess } => self.feed_rows_chunked(tokens, m_sess),
        }
    }

    fn supports_compact_scoring(&self) -> bool {
        true
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>> {
        self.compact_score_row(token, selected, sampler_vocab)
    }

    /// Feeds `token` and returns the full logits row of the next token.
    fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.run_token(token, true)?;
        Ok(self.logits_values())
    }

    fn compact_batch_size(&self) -> usize {
        piece_of(&self.chunk_ready(), self.tokens(), self.prefill_sm_count()).unwrap_or(1)
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>> {
        self.compact_rows_device(inputs, selected, sampler_vocab)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        if let Some(id) = self.try_device_shortlist_token(token, sampler, sampler_vocab)? {
            return Ok(id);
        }
        let logits = self.logits(token)?;
        host_draw(Self::OPERATION, &logits, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.tokens()
    }

    fn reset(&mut self) -> Result<()> {
        self.reset_state()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        Some(self.accounting_slot())
    }

    fn on_turn_end(&mut self, _aborted: bool) {
        self.publish_accounting_if_dirty();
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        QwenResidentStep::numerical_terms(self)
    }
}

impl ExecutorOps for QwenResidentStep<'_> {
    type Session = DecodeSession;

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        Some(self.accounting_slot())
    }

    /// Refuses a prompt that cannot fit before any state changes. The limit is the same KV
    /// capacity that `prefill` enforces chunk by chunk (`self.context_limit()`).
    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        check_prompt(prompt_tokens, self.context_limit())
    }

    fn kv_dtype_label(&self) -> Option<String> {
        Some(self.state.identity().kv_mode.canonical_label().to_owned())
    }

    fn kv_transform(&self) -> KvTransformMeta {
        self.state.kv_transform()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        TokenStepper::numerical_terms(self)
    }

    fn prefix_limits(&self) -> StoreLimits {
        effective_prefix_limits(
            self.is_tiered(),
            tiered_prefix_enabled(std::env::var_os(TIERED_PREFIX_VAR).as_deref()),
            self.prefix.limits(),
        )
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        crate::family::step::state_disk::bind_step_tenant_scope(
            &mut self.prefix,
            self.disk.as_mut(),
            self.park.as_mut(),
            scope,
        );
    }

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }

    fn reset(&mut self, st: &mut DecodeSession) -> Result<()> {
        // A job whose line was never taken must not cross into the next job.
        self.log_prefill_job();
        st.reset(self)
    }

    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<()> {
        let context_limit = self.context_limit();
        let began = Instant::now();
        let out = st.prefill(self, toks, context_limit);
        self.record_prefill_piece(toks.len(), began);
        self.pump_disk_prefill();
        self.mark_prefill_vram(toks.len());
        out
    }

    /// The worker refreshes this hint between pieces so a deep piece is itself cancellable.
    /// Refused sessions retain the worker's existing fallback.
    fn prefill_piece(&self) -> Option<usize> {
        piece_of(&self.chunk_ready(), self.tokens(), self.prefill_sm_count())
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        // The ids are shared, so the limits do not borrow the step that `decode` borrows mutably.
        let eos = Arc::clone(&self.rules.eos);
        let limits = Limits {
            eos: &eos,
            sampler_vocab: self.rules.sampler_vocab,
            context_limit: self.context_limit(),
        };
        self.log_prefill_job();
        let batch = st.decode(self, generation, &limits);
        self.mark_free_vram("a decode batch");
        batch
    }

    fn after_emit(&mut self) -> Result<()> {
        self.complete_prefix_save()?;
        self.pump_disk_emit();
        Ok(())
    }

    fn background_pending(&self) -> bool {
        self.disk_pending()
    }

    fn background_step(&mut self) {
        // A save that publishes while the engine is idle (the last one of a job) is offered
        // here, so the copy to disk starts without waiting for the next request.
        if let Err(error) = self.complete_prefix_save() {
            self.note_background_error("while idle", &error);
        }
        self.pump_disk_idle();
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        match phase {
            BackgroundPhase::Decode => {}
            BackgroundPhase::Prefill => self.pump_disk_prefill(),
            BackgroundPhase::Idle => self.background_step(),
        }
    }

    fn background_drain(&mut self) {
        if let Err(error) = self.complete_prefix_save() {
            self.note_background_error("at shutdown", &error);
        }
        self.drain_disk();
    }

    fn has_disk_tier(&self) -> bool {
        DiskOwner::disk_ref(self).is_some()
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        shared_disk_and_park_budget(self.disk.as_mut(), self.park.as_ref())
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    // Scoring reuses this same stepper through the shared serial scoring path: no second
    // executor, no duplicated model execution. The step is the stepper, so the macro's body
    // hands it to `score_serial_rows` directly.
    impl_serial_score!(DecodeSession, |this, _st, req, cancel| {
        let vocab = this.rules.sampler_vocab;
        score_serial_rows(this, req, cancel, vocab)
    });

    /// No transient routing or draft state exists: the step keeps nothing between turns.
    fn boundary(&mut self, _st: &mut DecodeSession) {}

    /// Pinned CUDA stages Block and Tip entries. The admitted limits determine how many entries
    /// remain. The caller supplies `kind`, and the session rules check the save point.
    ///
    /// Tiered mode saves only under `Q36_TIERED_PREFIX=1`. The exported state holds the step's KV
    /// planes and position, and banks are weights that a save never includes. Thus nothing
    /// structurally blocks a tiered save. However, the combination was never qualified, so the flag
    /// ships it dark like every other new path.
    fn save_prefix(&mut self, st: &DecodeSession, key: &[u32], kind: SaveKind) -> Result<bool> {
        if self.prefix_limits().entries == 0 {
            return Ok(false);
        }
        if self.pinned_prefix_enabled() {
            return self.stage_pinned_prefix(st, key, kind, self.prefill_path());
        }
        let fed = self.tokens();
        let began = Instant::now();
        // The slot leaves the step for the call, so the snapshot closure can borrow the step.
        let mut slot = std::mem::take(&mut self.prefix);
        let admit = || super::prefix::admit_pageable(std::iter::once((self.state_layout(), fed)));
        let saved = st.save_prefix_if(
            &mut slot,
            key,
            self.prefill_path(),
            fed,
            kind,
            Some(&admit),
            || self.export_state().map(CudaSavedPrefix::Pageable),
        );
        self.prefix = slot;
        if matches!(saved, Ok(true)) {
            self.spill_after_save();
            self.log_prefix("saved", began);
        }
        saved
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        Some(stored_prefix_report(
            &self.prefix,
            self.last_prefill_report().prefix_lookup,
        ))
    }

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        let limits = self.prefix_limits();
        let mut out = if limits.entries > 0 || limits.roots > 0 {
            self.prefix.catalog_for_path(&self.prefill_path(), |_| None)
        } else {
            Vec::new()
        };
        crate::family::session_park::merge_park_catalog(&mut out, self.park.as_ref());
        out
    }

    /// Copies the saved entry into the reset state after the session rules accept the prompt.
    fn restore_prefix(&mut self, st: &mut DecodeSession, prompt: &[u32]) -> Result<usize> {
        self.complete_prefix_save()?;
        let began = Instant::now();
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        self.promote_from_disk((), prompt);
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = st.restore_prefix(
            &mut slot,
            prompt,
            self.prefill_path(),
            |saved| match saved {
                CudaSavedPrefix::Pageable(saved) => self.import_state(saved),
                CudaSavedPrefix::Pinned { state, .. } => self.restore_pinned_prefix(state),
            },
        );
        self.prefix = slot;
        if let Ok(n) = covered {
            self.record_prefix_lookup(prompt, n);
            if n > 0 {
                self.log_prefix("restored", began);
            }
        }
        covered
    }
}

impl QwenResidentStep<'_> {
    /// The prefill path under which every entry of this step is saved and restored: the one value
    /// `CudaPrefillPath` holds today, from one place. Thus a second variant (chunked prefill)
    /// changes only this body, like the Mac glue. Writes the one prefill line of a job once: on the
    /// first decode after the prefill, or on the next reset with no decode.
    pub(super) fn log_prefill_job(&mut self) {
        // A session that has not fed a row yet has nothing to report: an empty line at the
        // first reset would name no path and no pieces.
        if self.last_prefill_report().feed_rows_calls().is_empty() {
            return;
        }
        if let Some(line) = self.take_job_line() {
            eprintln!("{line}");
        }
    }

    /// The numeric path with the load identity: a state restores only under the path and the
    /// load that saved it.
    pub(super) fn prefill_path(&self) -> (CudaPrefillPath, PrefixIdentity) {
        let path = CudaPrefillPath::for_kv(self.state_layout().kv.mode, self.state.kv_transform());
        (path, self.prefix_identity())
    }

    /// Writes one stderr line per saved or restored entry. The turn gate's log parser reads the
    /// copy times. The reported save or restore has already completed, so this line cannot fail the
    /// call. Instead, the line names any charge that it cannot compute. The line's `positions` is
    /// the entry's committed row count, `key.len() - 1` (the pending token is not a row). By
    /// contrast, the request log's `reused_tokens` is `key.len()`. That parser adds one to this
    /// line's `positions` to get the reused count.
    fn log_prefix(&self, what: &str, began: Instant) {
        let positions = self.tokens();
        let charge = entry_bytes(self.state_layout(), positions)
            .map_or_else(|error| format!("{error:?}"), |bytes| format!("{bytes} B"));
        eprintln!(
            "q36 cuda: prefix {what} {positions} positions, {charge}, {:.1} ms",
            began.elapsed().as_secs_f64() * 1000.0
        );
    }
}

/// Whether tiered sessions may save and restore prefixes (`Q36_TIERED_PREFIX=1`). The
/// default stays off: tiered prefix reuse was gated out of the original executor and
/// re-enabling it is new behaviour pending device qualification.
const TIERED_PREFIX_VAR: &str = "Q36_TIERED_PREFIX";
fn tiered_prefix_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

fn effective_prefix_limits(tiered: bool, enabled: bool, configured: StoreLimits) -> StoreLimits {
    if tiered && !enabled {
        StoreLimits {
            roots: 0,
            entries: 0,
        }
    } else {
        configured
    }
}

#[cfg(test)]
mod tiered_prefix_tests {
    use super::{TIERED_PREFIX_VAR, effective_prefix_limits, tiered_prefix_enabled};
    use crate::family::session::StoreLimits;
    use std::ffi::OsStr;

    /// Exactly `1` enables; anything else (including unset) keeps the gate closed.
    #[test]
    fn the_tiered_prefix_flag_is_exactly_one() {
        assert_eq!(TIERED_PREFIX_VAR, "Q36_TIERED_PREFIX");
        assert!(tiered_prefix_enabled(Some(OsStr::new("1"))));
        assert!(!tiered_prefix_enabled(Some(OsStr::new("0"))));
        assert!(!tiered_prefix_enabled(Some(OsStr::new("yes"))));
        assert!(!tiered_prefix_enabled(None));
    }

    #[test]
    fn tiered_opt_in_exposes_configured_slots_to_the_save_scheduler() {
        let configured = StoreLimits {
            roots: 0,
            entries: 1,
        };
        let disabled = StoreLimits {
            roots: 0,
            entries: 0,
        };
        assert_eq!(effective_prefix_limits(true, false, configured), disabled);
        assert_eq!(effective_prefix_limits(true, true, configured), configured);
        assert_eq!(
            effective_prefix_limits(false, false, configured),
            configured
        );
        assert_eq!(effective_prefix_limits(false, true, configured), configured);
        assert_eq!(effective_prefix_limits(true, true, disabled), disabled);
    }
}
