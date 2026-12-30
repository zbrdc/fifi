//! The decode session shared by the resident executors.
//!
//! The Flash-Next executor and the Q36 executor use one `DecodeSession`. It owns the token side of
//! a session: the committed tokens, the pending token, and the finish flag. The model side stays
//! with each executor behind `TokenStepper`.
//!
//! Call order: `reset`, `prefill` for each chunk, then `decode` until a finish. A prompt feeds
//! every token except the last one through `TokenStepper::feed`. The last token stays pending.
//! Each `decode` feeds the pending token through `TokenStepper::next_token`, which by default reads
//! `TokenStepper::logits` and draws the next token from the job's sampler, and keeps that token
//! pending. One token leaves per call.
//!
//! The finish rules are pure functions in this file. The session owns EOS, the output limit, the
//! context limit, and cancellation.
//!
//! Prefix reuse: `DecodeSession::save_prefix` and `DecodeSession::restore_prefix` are the one
//! authority for the reuse rules of every family. An engine owns one `PrefixStore` with pinned
//! roots beside an LRU list of entries. Each entry carries the numeric path that built it and its
//! `SaveKind`. The rules decide save timing, which entry a restore takes, and how the token side
//! changes. A restore takes the longest stored key that the prompt extends under the same numeric
//! path. The closures only copy or share model state: the store never inspects a saved state. The
//! byte accounting of the entries stays with the executor.

use crate::{
    EngError,
    family::{executor::GenerationState, sampler::Sampler, scoring::CompactRow},
    tokenizer::{DecodeBatch, DecodeFinish},
};
use std::{cmp::Reverse, ops::ControlFlow, sync::atomic::Ordering};

type Result<T> = std::result::Result<T, EngError>;

/// The model side of one session. An executor builds one value per call from its decoder and its
/// native state. The session never holds it, so no native value leaves the executor.
pub(crate) trait TokenStepper {
    /// This stepper's accounting publication point, for a device behind it that owns one.
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        None
    }

    /// The `operation` of the `Backend` error for logits that are narrower than the sampler vocabulary.
    const OPERATION: &'static str;
    /// Feeds one prompt token. No head runs and nothing is read back.
    fn feed(&mut self, token: u32) -> Result<()>;
    /// Supplies the admitted request's total prompt length and optional decode token limit
    /// before prefill starts. This lets phase-aware residency and progressive KV planners avoid
    /// redundant intermediate transitions across chunked prefill pieces.
    fn set_request_budget(&mut self, _prompt_tokens: usize, _completion_limit: Option<u32>) {}
    /// Resolves an optional reasoning effort to `(scale, is_default)` for forward steering.
    /// Returns `Ok(None)` for models without forward steering.
    fn resolve_forward_steer_effort(
        &self,
        _effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        Ok(None)
    }
    /// Applies an optional per-request reasoning effort to the active sequence before prefill.
    fn set_forward_steer_effort(
        &mut self,
        _effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        Ok(())
    }
    /// Feeds `tokens` in order as prompt rows. The default feeds them one by one. A model that
    /// feeds a prompt in chunks (the Flash-Next executor) overrides it.
    fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
        tokens.iter().try_for_each(|&token| self.feed(token))
    }
    /// Whether [`Self::feed_embed_rows`] accepts precomputed embedding rows directly.
    fn supports_embed_rows(&self) -> bool {
        false
    }
    /// Feeds precomputed `[n_rows, row_width]` embedding rows in feed order without running the
    /// output head. Default refuses with `BadRequest`.
    fn feed_embed_rows(&mut self, _rows: &[f32], _row_width: usize) -> Result<()> {
        Err(EngError::BadRequest(format!(
            "{}: precomputed embedding row feeds are not supported",
            Self::OPERATION
        )))
    }
    /// Feeds `token`, runs the head, and returns the full logits row of the next token.
    fn logits(&mut self, token: u32) -> Result<Vec<f32>>;
    /// Whether [`Self::compact_row`] can report a device reduction without reading the row back.
    /// The default is `false`. A device stepper reports it only with both its logits buffer and the
    /// shared row-score kernel available.
    fn supports_compact_scoring(&self) -> bool {
        false
    }

    /// Feeds `token`, scores the resulting row on the device for `selected` over the first
    /// `sampler_vocab` ids, and returns the compact report. The default is `None`. A caller chooses
    /// this path only after [`Self::supports_compact_scoring`] says yes. A `None` here is a
    /// contract violation and is refused rather than silently read back in full.
    fn compact_row(
        &mut self,
        _token: u32,
        _selected: u32,
        _sampler_vocab: usize,
    ) -> Result<Option<CompactRow>> {
        Ok(None)
    }

    /// Maximum admitted continuation chunk size accepted by [`Self::compact_rows_batch`].
    ///
    /// Callers must treat this only as a hint and always bound chunks with
    /// `compact_batch_size().clamp(1, rem)` (never `.max(1)` alone). Callers must never interpret
    /// it as guaranteeing that a row is scored in isolation.
    fn compact_batch_size(&self) -> usize {
        1
    }

    /// Feeds `inputs` in feed order and scores each resulting row on the device for `selected`
    /// over the first `sampler_vocab` ids.
    ///
    /// Unified batching contract invariants:
    /// - **Pre-call & post-call length parity**: callers check
    ///   `inputs.len() == selected.len()` before a call and check
    ///   `rows.len() == selected.len()` on `Ok(Some(rows))`.
    /// - **Partial tail batches**: tail chunks shorter
    ///   than [`Self::compact_batch_size`] are first-class inputs.
    /// - **Side-effect-free fallback**: returning `Ok(None)` must leave stepper
    ///   and device state completely untouched. The caller can then fall back cleanly
    ///   to [`Self::compact_row`].
    /// - **Teacher-forcing & implicit position metadata**: position is implicit in
    ///   feed order. For `include_prompt_logprobs` from `fed == 0`, `inputs[0]` is
    ///   `prompt[0]`. For continuation-only scoring, it is the last prompt token
    ///   after any prefix fed via `feed_rows`. In both cases, `inputs[i]` precedes
    ///   `selected[i]`, and row `i` scores `selected[i]`.
    /// - **Causal masking & recurrent-state order**: row `i` may attend only to
    ///   positions `<= i` (never future tokens in the batch). Recurrent/GDN state
    ///   must evolve in the exact order of `inputs.len()` serial steps.
    /// - **Cancellation & session ownership**: on `Err` or cancellation, callers
    ///   treat the session as dirty and call the owning reset path instead of
    ///   returning uncleared state.
    /// - **Path separation & resource backing**: reserved for compact 60-byte scoring
    ///   (`top_n <= 5`, including `include_prompt_logprobs` from a fresh `fed == 0`
    ///   cursor). Never conflate it with full-row `logits`. Shared execution,
    ///   `TierPlan`, and `ResourceLedger` contracts govern batch scratch.
    fn compact_rows_batch(
        &mut self,
        _inputs: &[u32],
        _selected: &[u32],
        _sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>> {
        Ok(None)
    }

    /// Feeds `token` and returns the next token. The default reads the full logits row through
    /// `logits`, hands the first `sampler_vocab` values to `sampler`, and returns its draw. A
    /// model that draws on its own device overrides it. A row narrower than `sampler_vocab` is a
    /// `Backend` error of `OPERATION`.
    ///
    /// The fed rule: `DecodeSession::decode` clears the pending token after an `Err` solely for
    /// a call that changed `fed`. Thus `fed` must advance for, and only for, a call whose model
    /// state consumed the token. An override owns the same contract. Two paths differ from the
    /// code before this hook existed:
    /// - A CUDA tiered-mode failure in `end_tiered_token` after the step committed
    ///   (`qwen36/cuda/step.rs`, `run_token_inner`). `fed` advanced, so the pending token is
    ///   now cleared where it stayed before. The state is poisoned. The worker resets the
    ///   session on any non-`Backend` error and fails the engine on a `Backend` error, so the
    ///   difference is harmless.
    /// - The unreachable error "the logits step returned no logits" after a commit. It follows
    ///   the same rule.
    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        let logits = self.logits(token)?;
        sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab)
    }
    /// Whether every constrained token this stepper picks goes through `sampler` with checked
    /// device-shortcut stand-down on its active backend.
    fn enforces_output_constraints(&self) -> bool {
        true
    }
    fn fed(&self) -> usize;
    fn reset(&mut self) -> Result<()>;
    /// The bytes of one [`Kept`] of this model, or `None` for a model that keeps none: prompt reuse
    /// between requests is then off for it.
    fn kept_bytes(&self) -> Option<u64> {
        None
    }
    /// Load-time arithmetic inputs only. Unknown is not a shared empty identity.
    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        None
    }
    /// What keeps this model from serving the way its load was planned, as one line for
    /// `/v1/engines`, or `None` otherwise. A model whose load left weights on the host says
    /// so here.
    fn residency_degradation(&self) -> Option<String> {
        None
    }
    /// Copies the running state after the `fed` positions.
    fn keep(&mut self) -> Result<Kept> {
        Err(EngError::BadRequest(
            "this model keeps no state".to_string(),
        ))
    }
    /// Puts a kept state back and makes `fed` its position count. The rows a cache holds by
    /// position stay as they are. The caller has checked that those below the kept position are the
    /// rows the state was kept with.
    fn put_back(&mut self, _kept: &Kept) -> Result<()> {
        Err(EngError::BadRequest(
            "this model keeps no state".to_string(),
        ))
    }
    /// Counts up on any event that may overwrite the rows a kept state relies on. These events are
    /// a sequence that starts at position 0, or a clear after a failure. A kept state is put back
    /// only under the count it was kept under.
    fn kept_generation(&self) -> u64 {
        0
    }
    /// Whether this stepper's RAM [`Kept`] entries carry complete self-contained sequence state,
    /// including all attention KV rows. Restoring a shorter prefix then never overwrites longer
    /// snapshots stored in host RAM.
    fn keeps_full_state_in_ram(&self) -> bool {
        false
    }
    /// Whether this stepper can export and import self-contained full [`StateSnapshot`]s
    /// (including all attention KV planes) that survive full process restarts.
    fn supports_full_snapshot(&self) -> bool {
        false
    }
    /// Whether this stepper supports zero-expansion sparse incremental disk spills and streaming
    /// chunk-by-chunk NVMe restoration directly into device KV buffers. This bypasses monolithic
    /// host `Vec<u8>` landings for 256K–512K contexts on unified-memory hosts.
    fn supports_streaming_disk_io(&self) -> bool {
        false
    }
    /// Exports a sparse [`crate::family::kv_disk::SlotBytes`] carrying fixed/windowed state plus
    /// only dirty global rows `skip_prefix_rows..self.fed()` at their exact canonical slab offsets.
    /// Returns `(positions, full_snapshot_bytes, slot)`.
    #[allow(clippy::type_complexity)]
    fn export_sparse_slot(
        &mut self,
        _skip_prefix_rows: usize,
    ) -> Result<
        Option<(
            usize,
            u64,
            std::rc::Rc<dyn crate::family::kv_disk::SlotBytes>,
        )>,
    > {
        Ok(None)
    }
    /// Prepares the stepper to receive a checked disk checkpoint of `positions` rows via
    /// [`Self::place_streaming_chunk`] followed by [`Self::finish_streaming_restore`].
    fn begin_streaming_restore(&mut self, _positions: usize) -> Result<()> {
        Err(EngError::BadRequest(
            "this stepper does not support streaming disk restore".to_string(),
        ))
    }
    /// Places one checked chunk at `slab_offset` directly into the stepper's device rings
    /// or recurrent state during a streaming disk restore.
    fn place_streaming_chunk(&mut self, _slab_offset: usize, _bytes: &[u8]) -> Result<()> {
        Err(EngError::BadRequest(
            "this stepper does not support streaming disk restore".to_string(),
        ))
    }
    /// Commits a completed streaming restore of `positions` rows, advancing `self.fed()`.
    fn finish_streaming_restore(&mut self, _positions: usize) -> Result<()> {
        Err(EngError::BadRequest(
            "this stepper does not support streaming disk restore".to_string(),
        ))
    }
    /// Aborts any partial state from a streaming disk restore.
    fn abort_streaming_restore(&mut self) {}
    /// Optional zero-copy parallel direct streaming restore hook for unified-memory steppers
    /// whose device buffers can be written directly via disjoint `(slab_offset, &mut [u8])` slices.
    /// Returns `Ok(true)` after a successful `read` that commits the restored state. Returns
    /// `Ok(false)` to fall back to [`Self::begin_streaming_restore`]. Returns `Err(removed)`
    /// after resetting partial state on read failure.
    #[allow(clippy::type_complexity)]
    fn try_direct_streaming_restore(
        &mut self,
        _positions: usize,
        _read: &mut dyn FnMut(
            &mut [crate::family::kv_disk::SlabTarget<'_>],
        ) -> std::result::Result<(), bool>,
    ) -> std::result::Result<bool, bool> {
        Ok(false)
    }
    /// Exports a full self-contained [`StateSnapshot`] at `self.fed()` positions, where supported.
    fn export_snapshot(&mut self) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
        Ok(None)
    }
    /// Restores a full self-contained [`StateSnapshot`] onto the device, advancing `self.fed()`.
    fn import_snapshot(
        &mut self,
        _snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<()> {
        Err(EngError::BadRequest(
            "this stepper does not support full state snapshots".to_string(),
        ))
    }
    /// Builds the in-memory [`Kept`] entry used to warm `PrefixStore` immediately after
    /// [`Self::import_snapshot`] succeeds.
    fn warm_kept_from_snapshot(
        &mut self,
        snap: crate::family::step::snapshot::StateSnapshot,
    ) -> Result<Kept> {
        if self.keeps_full_state_in_ram() {
            Ok(snap.into_single_kept())
        } else {
            Ok(snap.recurrent_kept())
        }
    }
    /// Preferred prompt chunk width under [`crate::family::executor::SerialDecode`]
    /// or [`crate::family::executor::SpeculativeDecode`].
    fn stepper_prefill_piece(&self) -> Option<usize> {
        None
    }
    /// Optional prefill expert-bank counter snapshot under a shared executor.
    fn stepper_prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        None
    }
    /// The layer visits of a looped-depth model's visit list (`None` for a stock list or a
    /// stepper that keeps none).
    fn stepper_layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        None
    }
    /// Portable dormant KV recall telemetry snapshot while armed on this stepper
    /// (`None` otherwise).
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        None
    }
    /// Opt-in routed-MoE working-set heat and shadow eviction report (`None` otherwise).
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        None
    }
    /// Returns per-`(layer, expert)` cumulative hit counts (`None` for inactive telemetry).
    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        None
    }
    /// Opt-in physical routed-MoE expert eviction controller report (`None` otherwise).
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        None
    }
    /// Active native KV representation label on this stepper (`None` while unreported).
    fn kv_dtype_label(&self) -> Option<String> {
        None
    }
    /// Active native KV transform on this stepper ([`KvTransformMeta::NONE`] while untransformed).
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }
    /// Called once after a decode turn finishes (`aborted = false`) or ends by
    /// cancellation/error (`aborted = true`). Steppers with per-turn diagnostics can then emit
    /// or discard open counters.
    fn on_turn_end(&mut self, _aborted: bool) {}
    /// Whether this stepper has bounded idle maintenance work (such as MoE expert slack
    /// restoration) that should be polled while the worker is otherwise idle.
    fn idle_work_pending(&self) -> bool {
        false
    }
    /// Runs one bounded idle maintenance step while no request is in flight.
    fn idle_work_step(&mut self) {}
    /// Returns the stepper's GPU-direct Honeycomb [`SessionParkStore`] while armed. Shared
    /// [`TokenStepper`] default methods can then report telemetry, catalog hints, and NVMe status
    /// without per-family boilerplate.
    fn direct_park_store(&self) -> Option<&crate::family::session_park::SessionParkStore> {
        None
    }
    /// Whether this stepper owns a GPU-direct Honeycomb [`SessionParkStore`] that handles
    /// prefix save/restore directly without host F32 [`Kept`] materialization.
    fn has_direct_park_store(&self) -> bool {
        self.direct_park_store().is_some()
    }
    /// Whether the stepper's direct [`SessionParkStore`] has an NVMe spill tier attached.
    fn direct_park_has_nvme(&self) -> bool {
        self.direct_park_store()
            .is_some_and(crate::family::session_park::SessionParkStore::has_nvme)
    }
    /// Saves the stepper's current device state into its direct [`SessionParkStore`] at `key`.
    fn direct_park_set_tenant_scope(&mut self, _scope: Option<&str>) {}

    /// Clears any parked anchors held by this stepper's direct [`SessionParkStore`].
    fn direct_park_clear_anchors(&mut self) {}

    /// Applies a step-boundary MoE cassette selection to the underlying device.
    fn apply_cassette_op(
        &mut self,
        _op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        crate::family::step::cassette::unsupported_outcome()
    }

    fn direct_park_save(&mut self, _key: &[u32], _kind: SaveKind) -> Result<bool> {
        Ok(false)
    }
    /// Restores the longest matching prefix of `prompt` within `tip` directly onto the device
    /// from the stepper's [`SessionParkStore`], returning `Some(key_len)` on hit.
    fn direct_park_restore(&mut self, _prompt: &[u32], _tip: usize) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Latest Honeycomb [`PrefixReport`] from the stepper's direct [`SessionParkStore`].
    fn direct_park_prefix_report(&self) -> Option<crate::sched::job::PrefixReport> {
        self.direct_park_store()
            .map(crate::family::session_park::SessionParkStore::prefix_report)
    }
    /// Prefix catalog entries (including byte-accurate `restore_bytes` and `restore_ms_hint`)
    /// from the stepper's direct [`SessionParkStore`].
    fn direct_park_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        let mut out = Vec::new();
        crate::family::session_park::merge_park_catalog(&mut out, self.direct_park_store());
        out
    }
    /// Shared Honeycomb telemetry handle for `/metrics` while direct parking is armed.
    fn direct_park_telemetry(
        &self,
    ) -> Option<std::sync::Arc<crate::family::session_park::SessionParkTelemetry>> {
        self.direct_park_store()
            .map(crate::family::session_park::SessionParkStore::telemetry_arc)
            .cloned()
    }
    /// Shared authoritative [`ResourceLedger`] owned by this stepper, after it is bound.
    fn resource_ledger_arc(
        &self,
    ) -> Option<std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        None
    }
    /// Binds an authoritative shared [`ResourceLedger`] into stepper-owned state for a stepper
    /// that did not construct its own domain-aware ledger.
    fn bind_resource_ledger(
        &mut self,
        _ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
    }
    /// Reports whether this stepper supports token scoring.
    fn supports_score(&self) -> bool {
        true
    }
    /// Checks scoring eligibility before the executor resets the session.
    fn check_score_support(&self) -> Result<()> {
        if self.supports_score() {
            Ok(())
        } else {
            Err(EngError::BadRequest(
                "score: unsupported by this stepper".to_string(),
            ))
        }
    }
    /// Runs right before decode checks cancellation and feeds the next token.
    fn stepper_before_decode(&mut self) {}
    /// Runs after each prefill chunk completes or returns an error.
    fn after_prefill_chunk(&mut self, _tokens: usize) {}
    /// Runs after each decode batch completes or returns an error.
    fn after_decode_batch(&mut self) {}
    /// Reports the configured limits of a stepper-owned direct prefix store.
    fn direct_park_prefix_limits(&self) -> StoreLimits {
        StoreLimits {
            roots: 4,
            entries: 16,
        }
    }
    /// Saves the current session prefix into a stepper-owned direct store.
    fn direct_park_save_session(
        &mut self,
        st: &DecodeSession,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool> {
        let _ = st.prepare_prefix_save(key, self.fed())?;
        self.direct_park_save(key, kind)
    }
    /// Restores the longest matching prefix below `tip` from a stepper-owned direct store.
    fn direct_park_restore_session(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        let Some(key_len) = self.direct_park_restore(prompt, tip)? else {
            return Ok(0);
        };
        st.apply_restored_prefix(&prompt[..key_len]);
        Ok(key_len)
    }
}

/// The part of a model state that cannot be cut back to an earlier position, after `rows`
/// positions. It holds byte copies of the state's buffers, in the model's own order. A cache
/// addressed by position needs no copy, because later rows are written over. A running state does
/// need a copy.
pub(crate) struct Kept {
    pub(crate) rows: usize,
    pub(crate) parts: Vec<Vec<u8>>,
}

impl Kept {
    pub(crate) fn bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.len() as u64).sum()
    }

    /// Checks that `self.parts` totals `expected` bytes. Returns a borrowed slice for a
    /// single-buffer payload, or an exact fallibly-allocated joined buffer otherwise.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "shared zero-copy single-part Kept view used by CUDA put_back and tests"
        )
    )]
    pub(crate) fn contiguous_bytes(
        &self,
        label: &str,
        expected: usize,
    ) -> Result<std::borrow::Cow<'_, [u8]>> {
        let got = self
            .parts
            .iter()
            .try_fold(0usize, |acc, part| acc.checked_add(part.len()))
            .ok_or_else(|| EngError::Checkpoint(format!("{label}: kept parts overflow")))?;
        if got != expected {
            return Err(EngError::Checkpoint(format!(
                "{label}: kept state has {got} bytes, expected {expected}"
            )));
        }
        match self.parts.as_slice() {
            [] => Ok(std::borrow::Cow::Borrowed(&[])),
            [single] => Ok(std::borrow::Cow::Borrowed(single.as_slice())),
            parts => {
                let mut joined = Vec::new();
                joined
                    .try_reserve_exact(expected)
                    .map_err(|e| EngError::MemoryPlan(e.to_string()))?;
                for part in parts {
                    joined.extend_from_slice(part);
                }
                Ok(std::borrow::Cow::Owned(joined))
            }
        }
    }
}

/// Samples only the tokenizer-visible vocabulary, with the same width check for solo and rows.
pub(crate) fn sample_logits(
    operation: &'static str,
    logits: &[f32],
    sampler: &mut Sampler,
    sampler_vocab: usize,
) -> Result<u32> {
    let visible = logits
        .get(..sampler_vocab)
        .ok_or_else(|| EngError::Backend {
            operation,
            message: "the logits are narrower than the sampler vocabulary".to_string(),
        })?;
    sampler.sample(visible)
}

#[derive(Clone, Copy)]
pub(crate) struct Limits<'a> {
    /// Every id that ends generation (`TokenizerBundle::eos_token_ids`).
    pub(crate) eos: &'a [u32],
    /// The number of logits that the sampler may choose from (`TokenizerBundle::vocab_size`). The
    /// model head can be wider than the tokenizer, and the extra ids have no text.
    pub(crate) sampler_vocab: usize,
    /// The number of positions that the model accepts.
    pub(crate) context_limit: usize,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct DecodeSession {
    /// Every committed token: the prompt and the sampled tokens, including a final EOS token.
    history: Vec<u32>,
    /// The number of leading `history` tokens that came from `prefill` (the held prompt).
    prompt_len: usize,
    /// The token that the next step feeds. `None` before a prompt and after EOS.
    pending: Option<u32>,
    /// True after a finish. A new job starts with `reset`.
    finished: bool,
    /// The store entry this session restored. Saves protect and replace only this lineage.
    restored_prefix: Option<u64>,
}

/// The shared policy decision before a solo or row-window model step.
pub(crate) enum DecodePreparation {
    /// Feed this pending token once.
    Token(u32),
    /// No model step is needed. The finish, text tail, and cancellation reset are complete.
    Finished(DecodeBatch),
}

impl DecodeSession {
    pub(crate) fn history(&self) -> &[u32] {
        &self.history
    }

    pub(crate) fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    pub(crate) fn pending(&self) -> Option<u32> {
        self.pending
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    /// Clears the model state, then the tokens. A failed model reset leaves the tokens in place.
    pub(crate) fn reset(&mut self, step: &mut impl TokenStepper) -> Result<()> {
        step.reset()?;
        self.history.clear();
        self.prompt_len = 0;
        self.pending = None;
        self.finished = false;
        self.restored_prefix = None;
        Ok(())
    }

    /// Clears only the token-side session tracking (used by multi-session executors whose model
    /// state resets separately).
    pub(crate) fn clear_tokens(&mut self) {
        self.history.clear();
        self.prompt_len = 0;
        self.pending = None;
        self.finished = false;
        self.restored_prefix = None;
    }

    /// Takes and clears any held unfed trailing prompt token.
    pub(crate) fn take_pending(&mut self) -> Option<u32> {
        self.pending.take()
    }

    /// Records `toks` after the backing stack already consumed all of them eagerly
    /// (`pending = None`).
    pub(crate) fn push_eager_prompt(&mut self, toks: &[u32]) {
        self.history.extend_from_slice(toks);
        self.prompt_len = self.history.len();
    }

    /// Records a sampled output token after the backing stack already consumed it into its
    /// live state.
    pub(crate) fn finish_eager_token(&mut self, token: u32, finished: bool) {
        self.history.push(token);
        self.finished = finished;
    }

    /// Marks this token session finished without pushing another token.
    pub(crate) fn mark_finished(&mut self) {
        self.finished = true;
    }

    /// The entry this session restored. Eviction callers pass it as the denied job's protected
    /// lineage. The store-global marker names whichever session restored last, which is another
    /// conversation in an interleaved batch.
    pub(crate) fn restored_anchor(&self) -> Option<u64> {
        self.restored_prefix
    }

    /// Updates token-side session state after restoring a semantic GDN anchor covering `key`.
    pub(crate) fn apply_restored_prefix(&mut self, key: &[u32]) {
        if let Some(&pending) = key.last() {
            self.history.clear();
            self.history.extend_from_slice(key);
            self.prompt_len = key.len();
            self.pending = Some(pending);
            self.finished = false;
            self.restored_prefix = None;
        }
    }

    /// Consumes one non-empty prompt chunk. It rejects a prompt of `context_limit` tokens or more
    /// before it feeds a token. The last token of the chunk stays pending.
    pub(crate) fn prefill(
        &mut self,
        step: &mut impl TokenStepper,
        toks: &[u32],
        context_limit: usize,
    ) -> Result<()> {
        let _ = self.prefill_with(toks, context_limit, |rows| {
            step.feed_rows(rows)?;
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(())
    }

    /// Commits the prompt only after its forward completes. A break requires a session reset.
    pub(crate) fn prefill_with(
        &mut self,
        toks: &[u32],
        context_limit: usize,
        feed_rows: impl FnOnce(&[u32]) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        let Some((&last, head)) = toks.split_last() else {
            return Err(EngError::BadRequest("empty prefill chunk".to_string()));
        };
        if self.finished {
            return Err(EngError::BadRequest("prefill after finish".to_string()));
        }
        let total = self
            .history
            .len()
            .checked_add(toks.len())
            .ok_or_else(|| EngError::BadRequest("prompt length overflows".to_string()))?;
        check_prompt(total, context_limit)?;
        // The token that was last in the earlier chunk is not last any more.
        let mut rows = Vec::with_capacity(toks.len());
        rows.extend(self.pending.take());
        rows.extend_from_slice(head);
        if !rows.is_empty() && feed_rows(&rows)?.is_break() {
            return Ok(ControlFlow::Break(()));
        }
        self.history.extend_from_slice(toks);
        self.prompt_len = self.history.len();
        self.pending = Some(last);
        Ok(ControlFlow::Continue(()))
    }

    /// Commits one batch of tokens: feeds the pending token through `TokenStepper::next_token`,
    /// which draws the next token from the job's sampler, and keeps it pending. One token leaves
    /// per call. A job that was cancelled, has no tokens left, or hits a limit ends with a finish
    /// reason. On a `next_token` failure, the pending token stays only for a model that did not
    /// feed it.
    pub(crate) fn decode<S: TokenStepper>(
        &mut self,
        step: &mut S,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Result<DecodeBatch> {
        let pending = match self.prepare_decode(step, generation)? {
            DecodePreparation::Token(pending) => pending,
            DecodePreparation::Finished(batch) => return Ok(batch),
        };
        if let Some(t_trans) = generation.pending_answer_transition().map(|t| t.to_vec()) {
            let new_total = self
                .history
                .len()
                .checked_add(t_trans.len())
                .ok_or_else(|| EngError::BadRequest("transition length overflows".to_string()))?;
            if new_total >= limits.context_limit {
                return Err(EngError::ContextLimit(format!(
                    "decode transition exceeds context limit ({new_total} >= {})",
                    limits.context_limit
                )));
            }
            let Some((&last_trans, head_trans)) = t_trans.split_last() else {
                return Err(EngError::BadRequest(
                    "empty transition sequence".to_string(),
                ));
            };
            if t_trans.iter().any(|tok| limits.eos.contains(tok)) {
                return Err(EngError::BadRequest(
                    "phase-transition sequence cannot include EOS".to_string(),
                ));
            }
            if t_trans
                .iter()
                .any(|&tok| usize::try_from(tok).map_or(true, |id| id >= limits.sampler_vocab))
            {
                return Err(EngError::Backend {
                    operation: S::OPERATION,
                    message: format!(
                        "phase-transition token exceeds sampler vocabulary {}",
                        limits.sampler_vocab
                    ),
                });
            }
            let mut rows = Vec::with_capacity(t_trans.len());
            rows.push(pending);
            rows.extend_from_slice(head_trans);
            let fed_before = step.fed();
            if let Err(error) = step.feed_rows(&rows) {
                self.record_feed(fed_before, step.fed());
                return Err(error);
            }
            self.pending = None;
            let mut prefix_tokens = Vec::with_capacity(t_trans.len());
            let mut prefix_text = String::new();
            for &tok in &t_trans {
                generation.sampler.record_device_draw(tok);
                if let Err(error) = generation.sampler.observe_external_token(tok) {
                    self.reset(step)?;
                    return Err(error);
                }
                self.history.push(tok);
                match generation.decoder.push(tok) {
                    Ok(piece) => {
                        generation.record_text_piece(&piece);
                        prefix_text.push_str(&piece);
                    }
                    Err(error) => {
                        self.reset(step)?;
                        return Err(error);
                    }
                }
                generation.record_generated(1);
                prefix_tokens.push(tok);
            }
            self.pending = Some(last_trans);
            generation.mark_answer_transition_injected();
            return match self.prepare_decode(step, generation)? {
                DecodePreparation::Token(_) => Ok(DecodeBatch {
                    tokens: prefix_tokens,
                    text: prefix_text,
                    finish: None,
                }),
                DecodePreparation::Finished(mut batch) => {
                    prefix_tokens.append(&mut batch.tokens);
                    prefix_text.push_str(&batch.text);
                    batch.tokens = prefix_tokens;
                    batch.text = prefix_text;
                    Ok(batch)
                }
            };
        }
        // The token is consumed exactly when the model fed it. A failure before the feed (a failing
        // `logits`) keeps the token pending; a failure after it (a narrow row, an invalid row)
        // leaves no pending token, because a retry would feed the token twice.
        let fed_before = step.fed();
        let banned = generation.min_tokens_remaining() > 0;
        if banned {
            generation.sampler.set_banned_tokens(limits.eos);
        }
        let sampled = step.next_token(pending, &mut generation.sampler, limits.sampler_vocab);
        if banned {
            generation.sampler.set_banned_tokens(&[]);
        }
        let token = match sampled {
            Ok(token) => token,
            Err(error) => {
                self.record_feed(fed_before, step.fed());
                return Err(error);
            }
        };
        self.finish_decode_token(step, generation, limits, token)
    }

    /// Checks the token-side decode state without mutation or model calls.
    pub(crate) fn checked_pending(&self) -> Result<u32> {
        if self.finished {
            return Err(EngError::BadRequest("decode after finish".to_string()));
        }
        self.pending
            .ok_or_else(|| EngError::BadRequest("decode before prefill".to_string()))
    }

    /// Applies the same pre-step policy to solo and window decoding, including cancellation
    /// precedence and decoder tails. A ready row retains its pending token until the feed.
    pub(crate) fn prepare_decode<S: TokenStepper>(
        &mut self,
        step: &mut S,
        generation: &mut GenerationState,
    ) -> Result<DecodePreparation> {
        let pending = self.checked_pending()?;
        if generation.cancel.load(Ordering::SeqCst) {
            return self
                .end(
                    step,
                    generation,
                    Vec::new(),
                    String::new(),
                    DecodeFinish::Cancelled,
                )
                .map(DecodePreparation::Finished);
        }
        if let Some(reason) = before_step(generation.remaining_tokens()) {
            return self
                .end(step, generation, Vec::new(), String::new(), reason)
                .map(DecodePreparation::Finished);
        }
        Ok(DecodePreparation::Token(pending))
    }

    /// Records model consumption before sampling can fail. An unfed pending token stays retryable.
    pub(crate) fn record_feed(&mut self, before: usize, after: usize) {
        if before != after {
            self.pending = None;
        }
    }

    /// Publishes one sampled token through the same history, EOS, limit, and text policy as solo
    /// decoding. The caller has already consumed the model input and checked the sampled token.
    pub(crate) fn finish_decode_token<S: TokenStepper>(
        &mut self,
        step: &mut S,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
        token: u32,
    ) -> Result<DecodeBatch> {
        let fed = step.fed();
        self.publish_token(step, generation, limits, (token, fed))
    }

    /// Publishes the tokens of one checked window, in order, as one batch. Each token goes through
    /// the policy of a solo token. The model has already consumed the rows that made them, and the
    /// last token is the pending one. Thus `step.fed()` counts the rows of the token before it
    /// as well. The finish test of an earlier token therefore sees the positions that a solo run
    /// would have fed by then. A finish ends the batch at the token that caused it.
    pub(crate) fn finish_decode_tokens<S: TokenStepper>(
        &mut self,
        step: &mut S,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
        tokens: &[u32],
    ) -> Result<DecodeBatch> {
        let mut merged: Option<DecodeBatch> = None;
        for (index, &token) in tokens.iter().enumerate() {
            let fed = step.fed().saturating_sub(tokens.len() - 1 - index);
            let one = self.publish_token(step, generation, limits, (token, fed))?;
            let finished = one.finish.is_some();
            match merged.as_mut() {
                None => merged = Some(one),
                Some(batch) => {
                    batch.tokens.extend(one.tokens);
                    batch.text.push_str(&one.text);
                    batch.finish = one.finish;
                }
            }
            if finished {
                break;
            }
        }
        merged.ok_or_else(|| EngError::BadRequest("no token to publish".to_string()))
    }

    /// The policy of one published token. `fed` is the number of positions fed to the model at the
    /// time the token is counted.
    fn publish_token<S: TokenStepper>(
        &mut self,
        step: &mut S,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
        (token, fed): (u32, usize),
    ) -> Result<DecodeBatch> {
        self.pending = None;
        self.history.push(token);
        let mut text = String::new();
        if !limits.eos.contains(&token) {
            match generation.decoder.push(token) {
                Ok(piece) => {
                    generation.record_text_piece(&piece);
                    text = piece;
                }
                Err(error) => {
                    self.reset(step)?;
                    return Err(error);
                }
            }
            generation.record_generated(1);
            self.pending = Some(token);
            if generation.remaining_tokens() == Some(0) {
                let context_remaining = limits.context_limit.saturating_sub(self.history.len());
                let _ = generation.maybe_extend_answer_on_exhaust(context_remaining);
            }
        }
        match after_token(
            limits.eos,
            token,
            generation.remaining_tokens(),
            fed,
            limits.context_limit,
        ) {
            Some(reason) => self.end(step, generation, vec![token], text, reason),
            None => Ok(DecodeBatch {
                tokens: vec![token],
                text,
                finish: None,
            }),
        }
    }

    /// Ends the job: adds the decoder tail, and either resets a cancelled session or marks the
    /// session finished. A failed tail resets the session and returns the error.
    fn end(
        &mut self,
        step: &mut impl TokenStepper,
        generation: &mut GenerationState,
        tokens: Vec<u32>,
        mut text: String,
        reason: DecodeFinish,
    ) -> Result<DecodeBatch> {
        match generation.decoder.finish() {
            Ok(tail) => text.push_str(&tail),
            Err(error) => {
                self.reset(step)?;
                return Err(error);
            }
        }
        if reason == DecodeFinish::Cancelled {
            self.reset(step)?;
        } else {
            self.finished = true;
        }
        Ok(DecodeBatch {
            tokens,
            text,
            finish: Some(reason),
        })
    }

    /// Saves the model state in the store as `kind`. The state must be the state after the held
    /// prompt, which only `prefill` produces. The call needs a pending token, an unfinished
    /// session, and a `key` that equals the held prompt exactly. The model must also have fed every
    /// key token except the pending one (`fed + 1 == key.len()`, where `fed` is
    /// `TokenStepper::fed`). Any other session returns `BadRequest` and keeps the store unchanged.
    /// That includes a session that decoded a token or one whose model is not at the position of
    /// the key.
    ///
    /// A stored entry with the same key and the same path is a use. It becomes the most recently
    /// used entry of its list, and `snapshot` does not run. A `Root` save whose key equals a stored
    /// LRU entry promotes that entry to a pinned root in the same way. An entry with the same key
    /// and another path is dropped. A `Root` save fills the pinned root list, and the other kinds
    /// fill the LRU list. `StoreLimits` bounds each list. A `MemoryPlan` error from `snapshot`
    /// drops one eligible victim before the next `snapshot` call. The victim is the least recently
    /// used LRU entry that this session did not restore and the retention policy does not protect.
    /// Only for a `Root` save, it can be the least recently used root other than this session's
    /// restored root. This repeats until the save succeeds or no victim is left, which returns
    /// `Ok(false)`. Any other error propagates. The entries dropped before either end stay dropped.
    /// A tip whose key extends the key of the Tip entry that this session restored drops that entry
    /// after the save succeeds. This also happens for a tip key that repeats a stored key. In a
    /// protected store, a full Tip save drops its restored ancestor Tip before any other room
    /// victim, preserving a newly saved Block. Legacy stores drop that ancestor before the snapshot
    /// only with no other entry left to go. The session never changes.
    pub(crate) fn save_prefix<S, P: PartialEq>(
        &self,
        store: &mut PrefixStore<S, P>,
        key: &[u32],
        path: P,
        fed: usize,
        kind: SaveKind,
        snapshot: impl FnMut() -> Result<S>,
    ) -> Result<bool> {
        self.save_prefix_if(store, key, path, fed, kind, None, snapshot)
    }

    /// Consult a live resource budget only for a new copy, before evicting any warm state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_prefix_if<S, P: PartialEq>(
        &self,
        store: &mut PrefixStore<S, P>,
        key: &[u32],
        path: P,
        fed: usize,
        kind: SaveKind,
        admit: Option<&dyn Fn() -> Result<bool>>,
        mut snapshot: impl FnMut() -> Result<S>,
    ) -> Result<bool> {
        let pending = self.prefix_save_pending(key, fed)?;
        if let Some(admit) = admit {
            // An exact match can be reused or promoted without a copy or a memory probe.
            let duplicate = store.contains_exact(key, &path);
            if !duplicate && !admit()? {
                store.save_refusals += 1;
                return Ok(false);
            }
        }
        // The store keeps the last restore for reports. Only this save uses our own lineage,
        // including when a denied snapshot evicts entries or returns an error.
        let observed = std::mem::replace(&mut store.restored, self.restored_prefix);
        let result = store.save(key, pending, path, kind, &mut snapshot);
        store.restored = observed;
        result
    }

    /// Reserves the incoming snapshot against the host bytes that survive the room step.
    /// A tip can spend its own superseded snapshot to fit the replacement.
    ///
    /// The native Flash-Next executors use this while enforcing a snapshot byte limit.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)] // the store's save seam: key/path/fed/kind plus the snapshot budget
    pub(crate) fn save_prefix_budgeted<S, P: PartialEq>(
        &self,
        store: &mut PrefixStore<S, P>,
        key: &[u32],
        path: P,
        fed: usize,
        kind: SaveKind,
        budget: SnapshotBudget<'_, S>,
        mut snapshot: impl FnMut() -> Result<S>,
    ) -> Result<bool> {
        let pending = self.prefix_save_pending(key, fed)?;
        let observed = std::mem::replace(&mut store.restored, self.restored_prefix);
        let result = store.save_charged(key, pending, path, kind, Some(budget), &mut snapshot);
        store.restored = observed;
        result
    }

    /// Freezes the checked token-side save point while device state is staged separately.
    pub(crate) fn prepare_prefix_save(&self, key: &[u32], fed: usize) -> Result<Self> {
        self.prefix_save_pending(key, fed)?;
        Ok(self.clone())
    }

    /// Saves the model state of a finished decoded session into the store as a tip entry.
    /// The call requires a pending token, a finished session, a `key` equal to the held history,
    /// and `fed + 1 == key.len()`. Prefill saves must continue to use [`Self::save_prefix`].
    pub(crate) fn save_finished_prefix<S, P: PartialEq>(
        &self,
        store: &mut PrefixStore<S, P>,
        key: &[u32],
        path: P,
        fed: usize,
        mut snapshot: impl FnMut() -> Result<S>,
    ) -> Result<bool> {
        let pending = self.checked_save_pending(key, fed, true)?;
        let observed = std::mem::replace(&mut store.restored, self.restored_prefix);
        let result = store.save(key, pending, path, SaveKind::Tip, &mut snapshot);
        store.restored = observed;
        result
    }

    fn prefix_save_pending(&self, key: &[u32], fed: usize) -> Result<u32> {
        self.checked_save_pending(key, fed, false)
    }

    fn checked_save_pending(&self, key: &[u32], fed: usize, require_finished: bool) -> Result<u32> {
        let Some(pending) = self.pending else {
            return Err(EngError::BadRequest(
                "a prefix save needs a pending token".to_string(),
            ));
        };
        if require_finished && !self.finished {
            return Err(EngError::BadRequest(
                "a finished prefix save requires a finished session".to_string(),
            ));
        }
        let state_ok = if require_finished {
            self.history == key
        } else {
            !self.finished && self.history == key && self.prompt_len == key.len()
        };
        if !state_ok {
            return Err(EngError::BadRequest(
                "the prefix key differs from the held prompt".to_string(),
            ));
        }
        if fed.checked_add(1) != Some(key.len()) {
            return Err(EngError::BadRequest(format!(
                "the model has fed {fed} positions; a prefix of {} tokens needs {}",
                key.len(),
                key.len().saturating_sub(1)
            )));
        }
        Ok(pending)
    }

    /// Replaces the model state and the tokens of this session with the best stored entry.
    /// Candidates are every stored root or LRU entry whose `path` equals `path`. Each candidate's
    /// key must also be shorter than `prompt` and a prefix of `prompt`. The longest key is tried
    /// first. With no candidate, nothing changes and the call returns 0. The caller resets the
    /// session first and prefills `prompt[covered..]` afterwards.
    ///
    /// `restore` shares or copies the saved state into the model state. A `MemoryPlan` error from
    /// it evicts ONE other entry in the radix order and retries the SAME candidate once. The failed
    /// candidate stays protected, except as the only entry: the last resort then spends it
    /// and counts it as a drop. A second `MemoryPlan` error drops that entry, and the next
    /// candidate is tried. `restore` must leave the model state unchanged on an error return. Any
    /// other error propagates and keeps the entries. Per restore call this spends at most one
    /// victim per candidate tried. The candidates list is fixed on entry, so a persistent denial
    /// can spend up to K entries in radix order. Shallower candidates of the same prompt are NOT
    /// protected. On success the entry becomes the most recently used entry of its list and this
    /// session's protected lineage for saves. The store records the restore for reports. The
    /// history is the key, the pending token is the saved one, and the session is not finished.
    /// The call returns the number of prompt tokens that the state covers.
    pub(crate) fn restore_prefix<S, P: PartialEq>(
        &mut self,
        store: &mut PrefixStore<S, P>,
        prompt: &[u32],
        path: P,
        mut restore: impl FnMut(&S) -> Result<()>,
    ) -> Result<usize> {
        store.begin_request();
        store.restored = None;
        store.restored_kind = None;
        // The shadow observation of this lookup, taken over the store exactly as the lookup sees
        // it, before the restore moves an entry or drops a candidate. It changes nothing: the walk
        // only reads keys and paths.
        if store.shadow_enabled {
            store.shadow = Some(store.block_lcp_shadow(prompt, &path));
        }
        for (id, is_root, _len) in store.candidates(prompt, &path) {
            if let Some((key, pending)) = store.restore_entry(id, is_root, &mut restore)? {
                if store.protect_recent_longer {
                    store.touch_ancestors(&key, &path);
                }
                self.history.clear();
                self.history.extend_from_slice(&key);
                self.prompt_len = key.len();
                self.pending = Some(pending);
                self.finished = false; // a restored session is not finished
                self.restored_prefix = Some(id);
                return Ok(key.len());
            }
        }
        Ok(0)
    }
}

impl<S, P: PartialEq> PrefixStore<S, P> {
    /// The shadow block-LCP of one lookup (shadow only). It records the longest token run that any
    /// same-path entry shares with `prompt`, floored to the 128- and 256-token block granularities.
    /// It also holds the greatest checkpoint the exact-key contract could use. That is the longest
    /// same-path key that is a full prefix of `prompt` and strictly shorter than it. This matches
    /// the `q < prompt_len` rule. The unfloored shared length is the divergence offset.
    ///
    /// Cost: one early-exit walk per held entry, the sum of `min(key length, prompt length)` token
    /// comparisons over the entries — never a re-walk per block. The report carries the exact spend
    /// in `token_comparisons`, so a report can check the bound.
    pub(crate) fn block_lcp_shadow(&self, prompt: &[u32], path: &P) -> ShadowLcp {
        let mut same_path = false;
        let mut best_lcp = 0usize;
        let mut usable = 0usize;
        let mut not_shorter = false;
        let mut comparisons = 0u64;
        for stored in self.roots.iter().chain(&self.lru) {
            if !self.matches_scope(stored, path) {
                continue;
            }
            same_path = true;
            let key = &stored.saved.key;
            let mut shared = 0usize;
            for (key_token, prompt_token) in key.iter().zip(prompt) {
                comparisons += 1;
                if key_token != prompt_token {
                    break;
                }
                shared += 1;
            }
            best_lcp = best_lcp.max(shared);
            // A full-prefix key is a checkpoint the exact-key contract could take, but only
            // a strictly shorter one passes the q < prompt_len rule of the restore.
            if shared == key.len() {
                if key.len() < prompt.len() {
                    usable = usable.max(key.len());
                } else {
                    not_shorter = true;
                }
            }
        }
        let reason = if self.roots.is_empty() && self.lru.is_empty() {
            ShadowReason::NoTokenMatch
        } else if !same_path {
            ShadowReason::PathMismatch
        } else if usable > 0 {
            ShadowReason::SameAsActual
        } else if not_shorter {
            ShadowReason::QNotBelowPrompt
        } else if best_lcp > 0 {
            ShadowReason::NoUsableCheckpoint
        } else {
            ShadowReason::NoTokenMatch
        };
        ShadowLcp {
            block_lcp_128: u32::try_from(best_lcp / 128 * 128).unwrap_or(u32::MAX),
            block_lcp_256: u32::try_from(best_lcp / 256 * 256).unwrap_or(u32::MAX),
            usable_checkpoint_tokens: u32::try_from(usable).unwrap_or(u32::MAX),
            divergence_offset: u32::try_from(best_lcp).unwrap_or(u32::MAX),
            reason,
            token_comparisons: comparisons,
        }
    }
}

/// The persisted-identity half of a prefix path tag. It holds the content digests of the artifacts
/// a saved entry belongs to: the weights the loader checked and the pinned tokenizer. Each digest
/// is 64 lowercase hex digits, or empty for a family that checked none. It is constant for one
/// loaded model, so folding it into a path leaves live save/restore hit behaviour unchanged. An
/// in-process path always agrees with itself. It exists because a persisted or cross-step store
/// must refuse an entry saved under another load, which the numeric path alone cannot express.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefixIdentity {
    /// The load identity of the weights: layout plus sampled content, not a full digest. For a
    /// pack, it is the layout digest (file names, sizes, and bounded content samples). For a
    /// GGUF, it is the header digest plus a bounded tensor-data sample. Empty for a loader
    /// that pinned none.
    pub(crate) weights: std::sync::Arc<str>,
    /// The pinned tokenizer digest, empty for an unpinned family load.
    pub(crate) tokenizer: std::sync::Arc<str>,
    /// The pinned chat-template digest, empty for a family that records none. A render that changes
    /// the prompt tokens for the same messages changes the tokens a key holds. A persisted entry
    /// also names the template its tokens came from.
    pub(crate) template: std::sync::Arc<str>,
    /// Canonical tenant or trusted shared-namespace scope (empty while unscoped).
    pub(crate) tenant: std::sync::Arc<str>,
}

impl PrefixIdentity {
    /// Constructs a pinned model identity with unscoped tenant (default).
    pub(crate) fn pinned(
        weights: impl Into<std::sync::Arc<str>>,
        tokenizer: impl Into<std::sync::Arc<str>>,
        template: impl Into<std::sync::Arc<str>>,
    ) -> Self {
        Self {
            weights: weights.into(),
            tokenizer: tokenizer.into(),
            template: template.into(),
            tenant: std::sync::Arc::default(),
        }
    }

    /// Returns a copy of this identity scoped to canonical `tenant` namespace.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn with_tenant(mut self, tenant: impl Into<std::sync::Arc<str>>) -> Self {
        self.tenant = tenant.into();
        self
    }

    /// Both halves are pinned. Two unpinned loads compare equal. On a false result, a persisted
    /// store must therefore refuse to write or restore an entry instead of trusting an empty
    /// identity's equality.
    pub(crate) fn is_pinned(&self) -> bool {
        !self.weights.is_empty() && !self.tokenizer.is_empty()
    }

    /// Every digest a persisted entry carries is present. An entry that reaches storage
    /// outside this process must name the weights, tokenizer and template it was built under.
    pub(crate) fn is_persistable(&self) -> bool {
        self.is_pinned() && !self.template.is_empty()
    }
}

/// What kind of save produced a stored entry: a pinned root, a periodic checkpoint of a long
/// prompt, or the tip of the last prompt. The block cut is a fourth kind. It is the one rolling
/// intermediate entry per lineage that the block prefix-match flag captures at the last block
/// boundary below the tip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaveKind {
    /// The state at the end of the first system message of a prompt.
    Root,
    /// A periodic checkpoint of a long prompt.
    Periodic,
    /// The state at the last message boundary of a prompt.
    Tip,
    /// The rolling block cut of a lineage: an LRU entry like a periodic one. Unlike a periodic
    /// entry, a `Block` save replaces the previous `Block` entry of its lineage. A store without
    /// `with_blocks_per_lineage` treats every `Block` of the path as one lineage. A store with it
    /// replaces only the `Block` whose key is a strict prefix of the new key. Either way one
    /// lineage holds at most one cut at a time.
    Block,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoreLimits {
    /// The number of pinned roots (`SaveKind::Root` entries).
    pub(crate) roots: usize,
    /// The number of LRU entries (`SaveKind::Periodic` and `SaveKind::Tip`).
    pub(crate) entries: usize,
}

impl StoreLimits {
    /// Limits for an executor that keeps no prefix store.
    pub(crate) const NONE: Self = Self {
        roots: 0,
        entries: 0,
    };
}

/// Default prefix-store limits for pooled and host-snapshot step hosts: one pinned root plus three
/// LRU entries (four slots total, matching `HostStoreDisk` spill accounting).
pub(crate) const POOLED_PREFIX_LIMITS: StoreLimits = StoreLimits {
    roots: 1,
    entries: 3,
};

impl Default for StoreLimits {
    fn default() -> Self {
        Self {
            roots: 0,
            entries: 1,
        }
    }
}

/// Whether the shadow block-LCP observation runs: on only for `ENGINESRV_SHADOW_BLOCK_LCP` set to
/// `1`, `true`, or `on`. The shadow is a read-only observation for the request log. The flag never
/// changes restore or save behavior.
pub(crate) fn shadow_block_lcp_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var_os("ENGINESRV_SHADOW_BLOCK_LCP");
        matches!(
            enabled.as_deref().and_then(std::ffi::OsStr::to_str),
            Some("1" | "true" | "on")
        )
    })
}

/// The block prefix-match spacing (default ON): `None` only on the explicit rollback. A set
/// `ENGINESRV_PREFIX_BLOCK_MATCH` keeps the feature on solely for `1`/`true`/`on` (trimmed,
/// case-folded). Every other value, including empty, garbage, and non-UTF-8, disables it (the
/// `env_allows` fail-safe rule). An unset variable keeps the default ON.
///
/// The save planner targets the last spacing boundary strictly before the tip. `save_points` moves
/// that target to the next chunk end relative to its cursor. It skips that move for a target not at
/// a chunk end of the cursor, with no deeper periodic kept by the ride rule. The cut then emits at
/// its true boundary, and the chunk that contains it is re-anchored. The result must stay
/// before the tip. A Periodic save takes precedence at a shared position, including at the
/// true-position cut owned by a dropped periodic.
///
/// A store keeps at most one Block per stored path. An exception is a store built with
/// `with_blocks_per_lineage` (Q36 CUDA), which keeps one per conversation. There, a new Block
/// replaces only the Block whose key is a strict prefix of it. The Blocks of other conversations
/// fall under the entry limit and the LRU order. Recent-longer protection can retain a longer Block
/// through one unrelated request instead of replacing it with a shorter cut. Other stores keep
/// rolling replacement per path.
///
/// `ENGINESRV_PREFIX_BLOCK_TOKENS` sets the spacing
/// (a value below 1 falls back to the default). Unset, the spacing follows the prompt, between
/// 1,024 and 4,096 tokens (`block_spacing_for`). The restore contract is unchanged.
pub(crate) fn prefix_block_spacing() -> Option<usize> {
    static SPACING: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *SPACING.get_or_init(|| {
        let enabled = match std::env::var_os("ENGINESRV_PREFIX_BLOCK_MATCH") {
            // Only a genuinely absent variable keeps the new default; a set
            // value that is not UTF-8 is a mis-set rollback and disables.
            None => true,
            Some(value) => value.to_str().is_some_and(|text| {
                let folded = text.trim().to_ascii_lowercase();
                folded == "1" || folded == "true" || folded == "on"
            }),
        };
        if !enabled {
            return None;
        }
        let tokens = std::env::var_os("ENGINESRV_PREFIX_BLOCK_TOKENS")
            .and_then(|value| value.to_str().and_then(|text| text.parse::<usize>().ok()))
            .filter(|&tokens| tokens >= 1)
            .unwrap_or(DEFAULT_BLOCK_SPACING);
        Some(tokens)
    })
}

/// The spacing the block cut uses for a prompt whose tip is `tip` tokens, given the configured
/// spacing. An explicit `ENGINESRV_PREFIX_BLOCK_TOKENS` (or any spacing but the default) is taken
/// as given. Otherwise the spacing follows the prompt: an eighth of the tip rounded down to a power
/// of two. It never goes below 1,024 tokens (a finer index costs more than a turn saves) and never
/// above the configured default. The cut then lands within an eighth of the tip, where a fixed
/// 4,096 left a 4,000-token prompt with no cut at all.
pub(crate) fn block_spacing_for(tip: usize, configured: usize) -> usize {
    if configured != DEFAULT_BLOCK_SPACING
        || std::env::var_os("ENGINESRV_PREFIX_BLOCK_TOKENS").is_some()
    {
        return configured;
    }
    let eighth = (tip / 8).max(1);
    let floor_pow2 = 1usize << (usize::BITS - 1 - eighth.leading_zeros());
    floor_pow2.max(MIN_AUTO_BLOCK_SPACING).min(configured)
}

/// The default block spacing with nothing set, and the least an automatic spacing goes down to.
const DEFAULT_BLOCK_SPACING: usize = 4_096;
const MIN_AUTO_BLOCK_SPACING: usize = 1_024;

/// Why a shadow block-LCP observation stands where it does. It names the class of the gap between
/// what a block-granular restore could use and what the exact-key contract holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShadowReason {
    /// No same-path entry shares even one token with the prompt, including an empty store.
    NoTokenMatch,
    /// Same-path entries share tokens, but none of their keys is a full prefix of the prompt. The
    /// exact-key contract restores nothing, and only a block-granular restore could use the
    /// shared run.
    NoUsableCheckpoint,
    /// The store holds entries, but none of them was built on the numeric path of this
    /// lookup.
    PathMismatch,
    /// A same-path key is a full prefix of the prompt, but none is strictly shorter. The
    /// `q < prompt_len` rule of the restore contract therefore keeps every one of them out.
    QNotBelowPrompt,
    /// A strictly shorter full-prefix key exists, so the exact-key contract could take the same
    /// checkpoint the shadow reports. `reused_tokens` beside the report shows whether the restore
    /// realized it.
    SameAsActual,
}

impl ShadowReason {
    /// The name of the reason in a request-log line.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::NoTokenMatch => "no-token-match",
            Self::NoUsableCheckpoint => "no-usable-checkpoint",
            Self::PathMismatch => "path-mismatch",
            Self::QNotBelowPrompt => "q-not-below-prompt",
            Self::SameAsActual => "same-as-actual",
        }
    }
}

/// The shadow block-LCP observation of one lookup (shadow only): what a block-granular restore
/// could have used, beside what the exact-key contract holds. The observation changes no behavior.
/// It rides the prefix report to the request log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowLcp {
    /// The longest token run any same-path entry shares with the prompt, floored to a whole
    /// number of 128-token blocks.
    pub(crate) block_lcp_128: u32,
    /// The same run floored to a whole number of 256-token blocks.
    pub(crate) block_lcp_256: u32,
    /// The greatest checkpoint the exact-key contract could use at or before the shared run. It is
    /// the longest same-path key that is a full prefix of the prompt and strictly shorter than it.
    /// This follows the `q < prompt_len` rule, with `q = key.len()`.
    pub(crate) usable_checkpoint_tokens: u32,
    /// Where the best entry's key diverges from the prompt: the shared run before flooring.
    pub(crate) divergence_offset: u32,
    /// The class of the observation.
    pub(crate) reason: ShadowReason,
    /// The token comparisons the walk spent, so a report can check the cost bound. It is one
    /// early-exit walk per held entry: the sum of `min(key length, prompt length)` over the
    /// entries, never a re-walk per block.
    pub(crate) token_comparisons: u64,
}

impl Default for ShadowLcp {
    /// The observation of a lookup that shared nothing: all zero with `NoTokenMatch`.
    fn default() -> Self {
        Self {
            block_lcp_128: 0,
            block_lcp_256: 0,
            usable_checkpoint_tokens: 0,
            divergence_offset: 0,
            reason: ShadowReason::NoTokenMatch,
            token_comparisons: 0,
        }
    }
}

/// The prefix store of an engine: up to `limits.roots` pinned roots and up to `limits.entries`
/// entries in an LRU list. `S` is the model state that the executor saves, and `P` names the
/// numeric path that built it. A state restores only under the path that built it, because a
/// batched prefill matches one-token steps only within a tolerance. The store holds each entry
/// as its own value: it never clones, copies, inspects, or sizes an `S`. The byte accounting of the
/// entries stays with the executor. The executor owns the store and declares it before its decoder,
/// so the saved arrays drop before the decoder starts its teardown.
pub(crate) struct PrefixStore<S, P> {
    /// The pinned roots, from the least to the most recently used.
    roots: Vec<Stored<S, P>>,
    /// The LRU entries, from the least to the most recently used.
    lru: Vec<Stored<S, P>>,
    /// Scoped radix index mirroring `roots` and `lru` by `(tenant, path_id)` and entry `id`.
    index: ScopedRadix,
    limits: StoreLimits,
    /// CUDA pinned stores opt in. Other executors keep the legacy eviction rules.
    protect_recent_longer: bool,
    /// A new `Block` save rolls away only a stored `Block` of its own conversation instead of every
    /// `Block` of the path. That stored cut is the one whose key is a strict prefix of the new key.
    /// Off keeps one `Block` per path.
    blocks_per_lineage: bool,
    /// The id of the next stored entry. Ids count up and are never reused.
    next_id: u64,
    /// The last restore observation, temporarily replaced by the saving session's lineage.
    restored: Option<u64>,
    /// The kind of the entry that the last `restore_prefix` call restored. It is kept beside
    /// `restored`, because the lineage rule may drop the restored entry before a report reads the
    /// id back.
    restored_kind: Option<SaveKind>,
    /// Whether the shadow block-LCP observation runs. Off by default, and the flag never changes
    /// restore or save behavior.
    shadow_enabled: bool,
    /// The shadow observation of the last `restore_prefix` call on an enabled store. It is stashed
    /// over the store exactly as the lookup saw it, before any restore moved an entry.
    shadow: Option<ShadowLcp>,
    /// Restore-side attribution counters: candidates dropped after an adoption `MemoryPlan` denial,
    /// and entries spent by `evict_lru_one` (the tiered eviction order). These are LIFETIME store
    /// totals, never reset. Each request line carries ONE sample. The sample is taken right
    /// after the request's own (last) restore on the batch worker and after its prefill on the
    /// single worker. Lines are written at completion, so attribute a request's own restore drops
    /// against the sample of the restore that ran just before it. Never attribute them against the
    /// previous line. `restore_drops` rises only at restores, so ordering samples by value recovers
    /// restore order. `evictions` counts only `evict_lru_one` spends and also rises between samples
    /// through other slots' denial evictions. A self-spend counts BOTH counters once, so drops +
    /// evictions over-counts entries lost by the number of self-evictions. A delta across two
    /// request lines attributes nothing, because a request writes exactly one line. They ride the
    /// store's `PrefixReport`.
    restore_drops: u64,
    evictions: u64,
    /// Save-side attribution counters. `room_removals` counts entries silently removed to admit
    /// OTHER saves (the room loop and the denial retry inside `save`). These removals are NOT
    /// `evictions`, which only counts `evict_lru_one` spends. A store that churns entries under
    /// save pressure therefore reports `evictions` 0. `save_refusals` counts saves that returned
    /// without storing. These refusals include a full room with every entry protected and a zero
    /// limit. They also include no victim left for a denial retry and a root promotion that found
    /// no victim. `duplicate_uses` counts saves that were a use, not a snapshot (rule a).
    /// `block_rolls` counts Block cuts that rolled the lineage's previous cut away (rule b2).
    /// `restored_replaces` counts tips that replaced the restored entry in place (rules a/f). These
    /// are LIFETIME totals with the same one-sample-per-request-line attribution rule as the
    /// restore-side pair.
    room_removals: u64,
    save_refusals: u64,
    duplicate_uses: u64,
    block_rolls: u64,
    restored_replaces: u64,
    /// Active canonical tenant-scope digest (`[0u8; 32]` while unscoped).
    active_tenant: [u8; 32],
    /// Optional canonical tenant-scope label for disk spill namespace attribution.
    active_tenant_label: Option<std::sync::Arc<str>>,
}

/// The old name of `PrefixStore`, kept for the executors' field declarations.
pub(crate) type PrefixSlot<S, P> = PrefixStore<S, P>;

/// The save-side counter snapshot carried by `PrefixReport`: flat lifetime totals of the store's
/// save decisions. A request line can then attribute a lineage's lost marks to a mechanism
/// instead of guessing. Mechanisms are room churn, refusal, duplicate use, block roll, or an
/// in-place replace.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub(crate) struct SaveSideTotals {
    pub(crate) room_removals: u64,
    pub(crate) save_refusals: u64,
    pub(crate) duplicate_uses: u64,
    pub(crate) block_rolls: u64,
    pub(crate) restored_replaces: u64,
}

/// Host payload budget for a snapshot and the entries retained beside it.
pub(crate) struct SnapshotBudget<'a, S> {
    pub(crate) limit: u64,
    pub(crate) incoming: u64,
    pub(crate) size: &'a dyn Fn(&S) -> u64,
}

/// What `reserve_tip` did to make a budgeted tip fit. Counters are deferred: the replacement counts
/// only after the read-back succeeded (`save_charged`). A failed read-back counts the spent entry
/// as a plain drop.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TipReserve {
    /// The budget refused the save, so nothing changed.
    Refused,
    /// Retired `room` entries (intermediate checkpoints or a slot victim) and optionally the
    /// restored Tip ancestor to fit the new tip.
    Spent { ancestor: bool, room: u64 },
    /// Nothing needed retiring.
    Kept,
}

impl<S> SnapshotBudget<'_, S> {
    fn remaining_after<'a>(&self, mut snapshots: impl Iterator<Item = &'a S>) -> Option<u64>
    where
        S: 'a,
    {
        snapshots.try_fold(self.limit.checked_sub(self.incoming)?, |left, snapshot| {
            left.checked_sub((self.size)(snapshot))
        })
    }
}

impl<S, P> Default for PrefixStore<S, P> {
    fn default() -> Self {
        Self::with_limits(StoreLimits::default())
    }
}

impl<S, P> PrefixStore<S, P> {
    pub(crate) fn with_limits(limits: StoreLimits) -> Self {
        Self {
            roots: Vec::new(),
            lru: Vec::new(),
            index: ScopedRadix::new(),
            limits,
            protect_recent_longer: false,
            blocks_per_lineage: false,
            next_id: 0,
            restored: None,
            restored_kind: None,
            shadow_enabled: false,
            shadow: None,
            restore_drops: 0,
            evictions: 0,
            room_removals: 0,
            save_refusals: 0,
            duplicate_uses: 0,
            block_rolls: 0,
            restored_replaces: 0,
            active_tenant: [0u8; 32],
            active_tenant_label: None,
        }
    }

    /// Sets the active canonical tenant/namespace scope used by subsequent prefix saves, lookups,
    /// shadow LCP reports, and catalog queries on this store.
    pub(crate) fn set_tenant_scope(&mut self, scope: Option<&str>) {
        let normalized = scope.filter(|s| !s.is_empty());
        self.active_tenant =
            crate::family::step::chunk_identity::optional_tenant_scope_digest(normalized);
        self.active_tenant_label = normalized.map(std::sync::Arc::from);
    }

    /// Returns any set active canonical tenant/namespace scope.
    pub(crate) fn tenant_scope(&self) -> Option<&str> {
        self.active_tenant_label.as_deref()
    }

    /// Preserves a longer entry through one subsequent request.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn with_recent_longer_protection(mut self) -> Self {
        self.protect_recent_longer = true;
        self
    }

    /// Keeps one `Block` per conversation instead of one per path. Two prompts belong to the same
    /// conversation for a stored cut that is a prefix of the new one. A later cut of a conversation
    /// then replaces its earlier cut. It leaves the cuts of other conversations to the entry limit
    /// and the LRU order.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn with_blocks_per_lineage(mut self) -> Self {
        self.blocks_per_lineage = true;
        self
    }

    fn begin_request(&mut self) {
        if !self.protect_recent_longer {
            return;
        }
        for stored in self.roots.iter_mut().chain(&mut self.lru) {
            stored.requests_since_use = stored.requests_since_use.saturating_add(1);
        }
    }

    /// The number of key tokens of the most recently used entry, or `None` for an empty store. The
    /// LRU list wins over the roots. With the `Default` limits this is the one entry.
    pub(crate) fn key_len(&self) -> Option<usize> {
        self.lru
            .last()
            .or_else(|| self.roots.last())
            .map(|stored| stored.saved.key.len())
    }

    pub(crate) fn roots_len(&self) -> usize {
        self.roots.len()
    }

    pub(crate) fn entries_len(&self) -> usize {
        self.lru.len()
    }

    pub(crate) fn limits(&self) -> StoreLimits {
        self.limits
    }

    /// Restore-side attribution: candidates dropped after an adoption denial, and entries spent by
    /// the radix-order eviction. These are LIFETIME totals under the field docs' attribution rule:
    /// one sample per request line. Compare against the PREVIOUS RESTORE's sample, not the
    /// previous line.
    pub(crate) fn restore_drop_count(&self) -> u32 {
        u32::try_from(self.restore_drops).unwrap_or(u32::MAX)
    }

    pub(crate) fn eviction_count(&self) -> u32 {
        u32::try_from(self.evictions).unwrap_or(u32::MAX)
    }

    pub(crate) fn save_side_totals(&self) -> SaveSideTotals {
        // u64 end-to-end: these are lifetime totals, and a clamped u32 readout would
        // silently stop reflecting the store's history once it saturates.
        SaveSideTotals {
            room_removals: self.room_removals,
            save_refusals: self.save_refusals,
            duplicate_uses: self.duplicate_uses,
            block_rolls: self.block_rolls,
            restored_replaces: self.restored_replaces,
        }
    }

    /// The kind of the entry that the last `restore_prefix` call restored, or `None` after no
    /// restore. The kind survives the lineage drop of the restored entry. A report taken after the
    /// job's saves therefore still names the entry the job restored.
    pub(crate) fn restored_kind(&self) -> Option<SaveKind> {
        self.restored_kind
    }

    /// Turns the shadow block-LCP observation on. It runs before a conversation holds entries,
    /// beside the limits.
    pub(crate) fn set_shadow_enabled(&mut self, enabled: bool) {
        self.shadow_enabled = enabled;
    }

    /// The shadow observation of the last `restore_prefix` call, or `None` for a store that never
    /// ran an enabled lookup.
    pub(crate) fn shadow_report(&self) -> Option<ShadowLcp> {
        self.shadow
    }

    /// Every stored state, roots first, each list from the least to the most recently used.
    /// The store never sizes a state itself: the executor sums the charge of its own
    /// snapshots, and a save budget sizes them through its `size` function.
    pub(crate) fn snapshots(&self) -> impl Iterator<Item = &S> {
        self.roots
            .iter()
            .chain(&self.lru)
            .map(|stored| &stored.saved.state)
    }

    /// Looks up a stored snapshot by exact key and path across both pinned roots and LRU entries.
    pub(crate) fn snapshot_for(&self, key: &[u32], path: &P) -> Option<&S>
    where
        P: PartialEq,
    {
        let path_id = self.find_path_id(path)?;
        if let Some(id) = self.index.get_id(true, self.active_tenant, path_id, key) {
            return self
                .roots
                .iter()
                .find(|stored| stored.id == id)
                .map(|stored| &stored.saved.state);
        }
        let id = self.index.get_id(false, self.active_tenant, path_id, key)?;
        self.lru
            .iter()
            .find(|stored| stored.id == id)
            .map(|stored| &stored.saved.state)
    }

    /// The prompt tokens shared with a stored key beyond the `restored` tokens. This is the longest
    /// common prefix length between `prompt` and ANY stored key, of any numeric path, minus
    /// `restored`, saturating at 0. The literal common prefix counts, not a full stored key. A
    /// conversation that diverges from a stored tip at token 30,000 still shares 30,000 tokens with
    /// it. The tokens between the restore and the divergence are exactly the ones no checkpoint
    /// covers. A restore that took the longest common prefix reports 0.
    pub(crate) fn uncached_shared(&self, prompt: &[u32], restored: usize) -> u32 {
        // `restored` is the floor: the count saturates at 0 when every key shares less.
        let longest = restored.max(self.index.longest_lcp_in_tenant(self.active_tenant, prompt));
        u32::try_from(longest - restored).unwrap_or(u32::MAX)
    }

    /// Every stored entry as `(key, kind, state)`, roots first, each list from the least to the
    /// most recently used.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn entries_lru(&self) -> impl Iterator<Item = (&[u32], SaveKind, &S)> {
        self.roots
            .iter()
            .chain(&self.lru)
            .map(|stored| (stored.saved.key.as_ref(), stored.kind, &stored.saved.state))
    }

    /// Every stored entry together with its owning canonical tenant label (while scoped).
    pub(crate) fn entries_lru_with_tenant(
        &self,
    ) -> impl Iterator<Item = (&[u32], SaveKind, &S, Option<&str>)> {
        self.roots.iter().chain(&self.lru).map(|stored| {
            (
                stored.saved.key.as_ref(),
                stored.kind,
                &stored.saved.state,
                stored.saved.tenant_label.as_deref(),
            )
        })
    }

    /// Zero-copy counterpart of [`Self::entries_lru_with_tenant`] exposing shared `Arc<[u32]>`
    /// keys so radix pickers avoid copying prompt tokens.
    pub(crate) fn entries_lru_with_tenant_arc(
        &self,
    ) -> impl Iterator<Item = (&std::sync::Arc<[u32]>, SaveKind, &S, Option<&str>)> {
        self.roots.iter().chain(&self.lru).map(|stored| {
            (
                &stored.saved.key,
                stored.kind,
                &stored.saved.state,
                stored.saved.tenant_label.as_deref(),
            )
        })
    }

    /// The key length and `is_root` of every stored entry, roots first, each list from the least
    /// to the most recently used. For tests and logs.
    pub(crate) fn keys(&self) -> Vec<(usize, bool)> {
        self.roots
            .iter()
            .chain(&self.lru)
            .map(|stored| (stored.saved.key.len(), stored.kind == SaveKind::Root))
            .collect()
    }
}

impl<S, P> PrefixStore<S, P> {
    fn push_root(&mut self, stored: Stored<S, P>) {
        self.index.insert(
            true,
            stored.saved.tenant,
            stored.path_id,
            std::sync::Arc::clone(&stored.saved.key),
            stored.id,
        );
        self.roots.push(stored);
    }

    fn push_lru(&mut self, stored: Stored<S, P>) {
        self.index.insert(
            false,
            stored.saved.tenant,
            stored.path_id,
            std::sync::Arc::clone(&stored.saved.key),
            stored.id,
        );
        self.lru.push(stored);
    }

    fn remove_root_at(&mut self, pos: usize) -> Stored<S, P> {
        let removed = self.roots.remove(pos);
        self.index.remove(
            true,
            removed.saved.tenant,
            removed.path_id,
            &removed.saved.key,
            removed.id,
        );
        removed
    }

    fn remove_lru_at(&mut self, pos: usize) -> Stored<S, P> {
        let removed = self.lru.remove(pos);
        self.index.remove(
            false,
            removed.saved.tenant,
            removed.path_id,
            &removed.saved.key,
            removed.id,
        );
        removed
    }

    fn retain_roots(&mut self, mut keep: impl FnMut(&Stored<S, P>) -> bool) {
        let mut kept = Vec::with_capacity(self.roots.len());
        for entry in self.roots.drain(..) {
            if keep(&entry) {
                kept.push(entry);
            } else {
                self.index.remove(
                    true,
                    entry.saved.tenant,
                    entry.path_id,
                    &entry.saved.key,
                    entry.id,
                );
            }
        }
        self.roots = kept;
    }

    fn retain_lru(&mut self, mut keep: impl FnMut(&Stored<S, P>) -> bool) {
        let mut kept = Vec::with_capacity(self.lru.len());
        for entry in self.lru.drain(..) {
            if keep(&entry) {
                kept.push(entry);
            } else {
                self.index.remove(
                    false,
                    entry.saved.tenant,
                    entry.path_id,
                    &entry.saved.key,
                    entry.id,
                );
            }
        }
        self.lru = kept;
    }
}

impl<S, P: PartialEq> PrefixStore<S, P> {
    fn find_path_id(&self, path: &P) -> Option<u64> {
        self.roots
            .iter()
            .chain(&self.lru)
            .find(|stored| &stored.saved.path == path)
            .map(|stored| stored.path_id)
    }

    fn acquire_path_id(&mut self, path: &P) -> u64 {
        self.find_path_id(path)
            .unwrap_or_else(|| self.index.alloc_path_id())
    }

    fn contains_exact(&self, key: &[u32], path: &P) -> bool {
        let Some(path_id) = self.find_path_id(path) else {
            return false;
        };
        self.index
            .get_id(true, self.active_tenant, path_id, key)
            .is_some()
            || self
                .index
                .get_id(false, self.active_tenant, path_id, key)
                .is_some()
    }

    fn touch_ancestors(&mut self, key: &[u32], path: &P) {
        let Some(path_id) = self.find_path_id(path) else {
            return;
        };
        let root_ids = self
            .index
            .prefix_ids(true, self.active_tenant, path_id, key, key.len());
        if !root_ids.is_empty() {
            for stored in &mut self.roots {
                if root_ids.contains(&stored.id) {
                    stored.requests_since_use = 0;
                }
            }
        }
        let lru_ids = self
            .index
            .prefix_ids(false, self.active_tenant, path_id, key, key.len());
        if !lru_ids.is_empty() {
            for stored in &mut self.lru {
                if lru_ids.contains(&stored.id) {
                    stored.requests_since_use = 0;
                }
            }
        }
    }

    #[inline]
    fn matches_scope(&self, stored: &Stored<S, P>, path: &P) -> bool {
        &stored.saved.path == path && stored.saved.tenant == self.active_tenant
    }

    /// Live catalog of entries matching `path`, with optional per-entry restoration latency
    /// hints (ms), for prefix-aware SLO admission.
    pub(crate) fn catalog_for_path(
        &self,
        path: &P,
        mut restore_ms: impl FnMut(&S) -> Option<f64>,
    ) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        self.catalog_for_path_with_bytes(path, |s| (restore_ms(s), 0))
    }

    /// Live catalog of entries matching `path`, supplying both optional per-entry tier
    /// restoration latency hints (ms) and host-to-device payload byte sizes.
    pub(crate) fn catalog_for_path_with_bytes(
        &self,
        path: &P,
        mut describe: impl FnMut(&S) -> (Option<f64>, u64),
    ) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        self.roots
            .iter()
            .chain(&self.lru)
            .filter(|stored| self.matches_scope(stored, path))
            .map(|stored| {
                let (restore_ms_hint, restore_bytes) = describe(&stored.saved.state);
                crate::sched::slo::PrefixCatalogEntry {
                    key: std::sync::Arc::clone(&stored.saved.key),
                    pinned: stored.kind == SaveKind::Root,
                    restore_ms_hint,
                    restore_bytes,
                }
            })
            .collect()
    }

    /// Returns the sole non-root LRU entry `(key, kind, state, tenant_label)` for a store holding
    /// zero pinned roots and a single LRU tip (`roots == 0, lru.len() == 1`).
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        allow(
            dead_code,
            reason = "used by single-session unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn only_lru_entry(&self) -> Option<(&[u32], SaveKind, &S, Option<&str>)> {
        if !self.roots.is_empty() || self.lru.len() != 1 {
            return None;
        }
        let stored = self.lru.first()?;
        (stored.saved.tenant == self.active_tenant).then_some((
            stored.saved.key.as_ref(),
            stored.kind,
            &stored.saved.state,
            stored.saved.tenant_label.as_deref(),
        ))
    }

    /// Returns the active tenant's most recently restored non-root LRU entry, or none.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        allow(
            dead_code,
            reason = "used by single-session unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn restored_lru_entry(&self) -> Option<(&[u32], SaveKind, &S, Option<&str>)> {
        let restored = self.restored?;
        let stored = self.lru.iter().find(|entry| entry.id == restored)?;
        (stored.saved.tenant == self.active_tenant).then_some((
            stored.saved.key.as_ref(),
            stored.kind,
            &stored.saved.state,
            stored.saved.tenant_label.as_deref(),
        ))
    }

    /// Removes the exact matching non-root LRU entry for `(key, active_tenant)` from host RAM.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        allow(
            dead_code,
            reason = "used by single-session unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn remove_lru_key(&mut self, key: &[u32]) -> bool {
        let ids = self.index.exact_ids(false, self.active_tenant, key);
        if ids.is_empty() {
            return false;
        }
        let Some(index) = self.lru.iter().position(|stored| ids.contains(&stored.id)) else {
            return false;
        };
        let removed = self.remove_lru_at(index);
        if self.restored == Some(removed.id) {
            self.restored = None;
        }
        true
    }

    /// Transfers a replaceable Tip only after the executor proves exclusive live ownership.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn take_tip_if(
        &mut self,
        key: &[u32],
        path: &P,
        eligible: impl Fn(&S) -> bool,
    ) -> Option<S> {
        if !self.protect_recent_longer || key.is_empty() {
            return None;
        }
        let path_id = self.find_path_id(path)?;
        let ids = self
            .index
            .prefix_ids(false, self.active_tenant, path_id, key, key.len() - 1);
        if ids.is_empty() {
            return None;
        }
        let index = self.lru.iter().position(|stored| {
            stored.kind == SaveKind::Tip
                && ids.contains(&stored.id)
                && eligible(&stored.saved.state)
        })?;
        let stored = self.remove_lru_at(index);
        if self.restored == Some(stored.id) {
            self.restored = None;
            self.restored_replaces += 1;
        }
        Some(stored.saved.state)
    }

    /// Steps (a) to (f) of a save, after `DecodeSession::save_prefix` checked the session, in this
    /// order. First use a duplicate (or promote it to a root), then drop a same-key entry of
    /// another path, then make room. Then take the snapshot with eviction retries on a denied
    /// permit, and apply the lineage rule.
    fn save(
        &mut self,
        key: &[u32],
        pending: u32,
        path: P,
        kind: SaveKind,
        snapshot: &mut dyn FnMut() -> Result<S>,
    ) -> Result<bool> {
        self.save_charged(key, pending, path, kind, None, snapshot)
    }

    fn make_checkpoint_room(
        &mut self,
        key: &[u32],
        path: &P,
        kind: SaveKind,
        budget: Option<&SnapshotBudget<'_, S>>,
    ) -> bool {
        let per_lineage = self.blocks_per_lineage;
        let active_tenant = self.active_tenant;
        let exact_ids = self.index.exact_ids_all(active_tenant, key);
        let lineage_ids = if kind == SaveKind::Block && per_lineage && !key.is_empty() {
            self.find_path_id(path)
                .map(|pid| {
                    self.index
                        .prefix_ids(false, active_tenant, pid, key, key.len() - 1)
                })
                .unwrap_or_default()
        } else {
            std::collections::HashSet::new()
        };
        let rolls = |entry: &Stored<S, P>| {
            kind == SaveKind::Block
                && entry.kind == SaveKind::Block
                && entry.saved.path == *path
                && entry.saved.tenant == active_tenant
                && (!per_lineage || lineage_ids.contains(&entry.id))
        };
        let (list, limit) = if kind == SaveKind::Root {
            (&self.roots, self.limits.roots)
        } else {
            (&self.lru, self.limits.entries)
        };
        if limit == 0
            || list
                .iter()
                .any(|e| rolls(e) && self.protects_longer(e, key.len()))
        {
            return false;
        }
        // A duplicate returned before room planning. An equal key still here belongs
        // to a different path within the same tenant and will be replaced, whether it is a root
        // or an LRU entry.
        let replaced = |entry: &Stored<S, P>| exact_ids.contains(&entry.id) || rolls(entry);
        let victim = if list.len() >= limit && !list.iter().any(replaced) {
            let index = if kind == SaveKind::Root {
                self.first_unprotected_root(key.len())
            } else {
                self.first_unprotected(key.len())
            };
            let Some(index) = index else { return false };
            Some(list[index].id)
        } else {
            None
        };
        let survives = |entry: &Stored<S, P>| !replaced(entry) && Some(entry.id) != victim;
        if let Some(budget) = budget {
            let survivors = self
                .roots
                .iter()
                .chain(&self.lru)
                .filter(|entry| survives(entry))
                .map(|entry| &entry.saved.state);
            if budget.remaining_after(survivors).is_none() {
                return false;
            }
        }
        self.retain_roots(survives);
        let mut rolled = 0u64;
        self.retain_lru(|entry| {
            rolled += u64::from(rolls(entry));
            survives(entry)
        });
        self.block_rolls += rolled;
        self.room_removals += u64::from(victim.is_some());
        true
    }

    /// Duplicate uses need no allocation. New entries must fit beside the surviving snapshots.
    fn save_charged(
        &mut self,
        key: &[u32],
        pending: u32,
        path: P,
        kind: SaveKind,
        budget: Option<SnapshotBudget<'_, S>>,
        snapshot: &mut dyn FnMut() -> Result<S>,
    ) -> Result<bool> {
        // (a) A stored entry with the same key and the same path is a use, not a new snapshot.
        // A repeated tip that extends the restored entry still replaces that entry (rule 4).
        if let Some(done) = self.use_duplicate(key, &path, kind) {
            if kind == SaveKind::Tip && self.drop_restored_ancestor(key) {
                self.restored_replaces += 1;
            }
            if done {
                self.duplicate_uses += 1;
            } else {
                self.save_refusals += 1; // a root promotion that found no victim
            }
            return Ok(done);
        }
        let Some(tip_reserve) = self.check_save_budget(key, kind, budget.as_ref()) else {
            return Ok(false);
        };
        // (b)+(c) Replacement and room. A non-tip save plans its whole cut
        // in make_checkpoint_room — same-key replacement, the capacity victim
        // and the byte budget alike — so a save that cannot fit refuses
        // BEFORE anything is removed: a refusal must not cost the store the
        // entries it would have evicted to make room. Tips keep the staged
        // path; the reserve above already made their room.
        if kind == SaveKind::Tip {
            if !self.make_tip_room(key, &path) {
                return Ok(false);
            }
        } else if !self.make_checkpoint_room(key, &path, kind, budget.as_ref()) {
            self.save_refusals += 1;
            return Ok(false);
        }
        // (d) The snapshot, with one eviction before each retry of a denied permit. The victim is
        // dropped before the next `snapshot` call: dropping releases its charge.
        loop {
            match snapshot() {
                Ok(state) => {
                    self.commit_stored((key, pending, path, kind), state, tip_reserve);
                    return Ok(true);
                }
                Err(EngError::MemoryPlan(_)) => {
                    if !self.evict_after_memory_plan_err(key.len(), kind, tip_reserve) {
                        return Ok(false);
                    }
                }
                Err(error) => {
                    self.account_failed_tip_reserve(tip_reserve);
                    return Err(error);
                }
            }
        }
    }

    fn check_save_budget(
        &mut self,
        key: &[u32],
        kind: SaveKind,
        budget: Option<&SnapshotBudget<'_, S>>,
    ) -> Option<Option<TipReserve>> {
        let Some(budget) = budget else {
            return Some(None);
        };
        if budget.incoming > budget.limit {
            self.save_refusals += 1;
            return None;
        }
        if kind == SaveKind::Tip {
            match self.reserve_tip(key, budget) {
                TipReserve::Refused => {
                    self.save_refusals += 1;
                    return None;
                }
                reserved => return Some(Some(reserved)),
            }
        }
        Some(None)
    }

    fn make_tip_room(&mut self, key: &[u32], path: &P) -> bool {
        let active_tenant = self.active_tenant;
        let root_same_ids = self.index.exact_ids(true, active_tenant, key);
        if !root_same_ids.is_empty() {
            self.retain_roots(|stored| {
                !(root_same_ids.contains(&stored.id) && stored.saved.path != *path)
            });
        }
        let lru_same_ids = self.index.exact_ids(false, active_tenant, key);
        if !lru_same_ids.is_empty() {
            self.retain_lru(|stored| {
                !(lru_same_ids.contains(&stored.id) && stored.saved.path != *path)
            });
        }
        if self.limits.entries == 0 {
            self.save_refusals += 1;
            return false;
        }
        while self.lru.len() >= self.limits.entries {
            // Keep a new boundary Block when its restored Tip is superseded.
            if self.protect_recent_longer && self.drop_restored_ancestor(key) {
                self.restored_replaces += 1;
                continue;
            }
            match self.first_unprotected(key.len()) {
                Some(pos) => {
                    self.remove_lru_at(pos);
                    self.room_removals += 1;
                }
                None => {
                    // Last resort: the restored entry goes, before the snapshot, when the
                    // tip extends it.
                    if self.drop_restored_ancestor(key) {
                        self.restored_replaces += 1;
                        continue;
                    }
                    self.save_refusals += 1; // every entry is protected
                    return false;
                }
            }
        }
        true
    }

    fn commit_stored(
        &mut self,
        meta: (&[u32], u32, P, SaveKind),
        state: S,
        tip_reserve: Option<TipReserve>,
    ) {
        let (key, pending, path, kind) = meta;
        let path_id = self.acquire_path_id(&path);
        let stored = Stored {
            id: self.next_id,
            path_id,
            kind,
            requests_since_use: 0,
            saved: SavedPrefix {
                key: std::sync::Arc::from(key),
                pending,
                path,
                tenant: self.active_tenant,
                tenant_label: self.active_tenant_label.clone(),
                state,
            },
        };
        self.next_id += 1;
        match kind {
            SaveKind::Root => self.push_root(stored),
            SaveKind::Periodic | SaveKind::Block => self.push_lru(stored),
            SaveKind::Tip => {
                self.push_lru(stored);
                // (f) A tip that extends the restored entry replaces it.
                if self.drop_restored_ancestor(key) {
                    self.restored_replaces += 1;
                }
                if let Some(TipReserve::Spent { ancestor, room }) = tip_reserve {
                    self.restored_replaces += u64::from(ancestor);
                    self.room_removals += room;
                }
            }
        }
    }

    fn evict_after_memory_plan_err(
        &mut self,
        key_len: usize,
        kind: SaveKind,
        tip_reserve: Option<TipReserve>,
    ) -> bool {
        match self.first_unprotected(key_len) {
            Some(pos) => {
                self.remove_lru_at(pos);
                self.room_removals += 1;
                true
            }
            None if kind == SaveKind::Root => match self.first_unprotected_root(key_len) {
                Some(pos) => {
                    self.remove_root_at(pos);
                    self.room_removals += 1;
                    true
                }
                None => {
                    self.save_refusals += 1; // no victim is left
                    false
                }
            },
            None => {
                self.save_refusals += 1; // no victim is left
                self.account_failed_tip_reserve(tip_reserve);
                false
            }
        }
    }

    /// A read-back that failed after the reserve step spent an entry leaves the store with no
    /// replacement for it. The spend counts as a plain drop. The request's prefix report thus shows
    /// a `room_removals` rise with no new entry, and its next restore is a cold prefill.
    fn account_failed_tip_reserve(&mut self, tip_reserve: Option<TipReserve>) {
        if let Some(TipReserve::Spent { ancestor, room }) = tip_reserve {
            self.room_removals += u64::from(ancestor) + room;
        }
    }

    /// Step (a): a stored entry with the same key and the same path is a use. It moves to the
    /// most recently used place of its own list. A `Root` save that finds the key in the LRU
    /// list promotes that entry to a pinned root instead, without a new snapshot. It takes a
    /// root place. With full roots, it drops a no-longer root other than the restored one, in
    /// LRU order. Returns `None` for no matching entry, else whether the save counts as done. A
    /// promotion that finds no root to drop leaves the entry in the LRU list as a use
    /// and returns `Some(false)`.
    fn use_duplicate(&mut self, key: &[u32], path: &P, kind: SaveKind) -> Option<bool> {
        let path_id = self.find_path_id(path)?;
        if let Some(id) = self.index.get_id(true, self.active_tenant, path_id, key) {
            let pos = self.roots.iter().position(|stored| stored.id == id)?;
            let mut stored = self.roots.remove(pos);
            stored.requests_since_use = 0;
            self.roots.push(stored);
            return Some(true);
        }
        let id = self.index.get_id(false, self.active_tenant, path_id, key)?;
        let pos = self.lru.iter().position(|stored| stored.id == id)?;
        let mut stored = self.lru.remove(pos);
        stored.requests_since_use = 0;
        if kind != SaveKind::Root || self.limits.roots == 0 {
            self.lru.push(stored);
            return Some(true);
        }
        if self.roots.len() >= self.limits.roots {
            let Some(victim) = self.first_unprotected_root(key.len()) else {
                self.lru.push(stored);
                return Some(false);
            };
            self.remove_root_at(victim);
            // An unrelated root spent to admit this promotion is the same churn the room
            // loop counts: without this, a promotion that discards a root reads as a plain
            // duplicate use and the lost root is invisible in the totals.
            self.room_removals += 1;
        }
        self.index.remove(
            false,
            stored.saved.tenant,
            stored.path_id,
            &stored.saved.key,
            stored.id,
        );
        stored.kind = SaveKind::Root;
        self.push_root(stored);
        Some(true)
    }

    fn protects_longer(&self, stored: &Stored<S, P>, key_len: usize) -> bool {
        self.protect_recent_longer
            && stored.saved.key.len() > key_len
            && stored.requests_since_use <= 1
    }

    /// The oldest entry protected by neither the saving session nor the optional policy.
    fn first_unprotected(&self, max_key_len: usize) -> Option<usize> {
        self.lru.iter().position(|stored| {
            self.restored != Some(stored.id) && !self.protects_longer(stored, max_key_len)
        })
    }

    /// Drops one LRU entry per call, never more than one, in radix-compression order. Tier (0)
    /// covers dead TIP leaves, which never match the next turn of any conversation. Tier (1) covers
    /// single-chain interior anchors: entries with exactly one maximal same-path extender (per32
    /// under per49). That deeper extender (per49) serves every prompt that extends it, though a
    /// prompt diverging between per32 and per49 loses its per32 hit. Tier (2) covers anchor leaves,
    /// each lineage's deepest entry and best restore. Tier (3) covers branch points, entries
    /// extended by two or more incomparable branches (a shared header). Oldest entries go first
    /// within each tier. The DENIED job's own lineage is the explicit `protect` and spends last.
    /// The call never uses the store-global last-restore marker, which names another conversation
    /// in an interleaved batch. Dropping the restored entry is safe because the session
    /// that restored it holds its own permit for the shared arrays. The cost is one cache miss
    /// for that conversation, never a correctness change. Returns whether an entry was removed.
    pub(crate) fn evict_lru_one(&mut self, protect: Option<u64>) -> bool {
        // Compute maximal-extension ranks across every `(tenant, path_id)` LRU trie in one
        // `O(nodes)` post-order pass instead of an `O(N^2 * L)` suffix comparison loop. Grouping
        // by `(tenant, path_id)` also prevents another tenant's prompts from affecting rank.
        let ranks = self.index.lru_branch_ranks();
        let rank_of = |index: usize| {
            let stored = &self.lru[index];
            let branches = ranks.get(&stored.id).copied().unwrap_or(0);
            match (branches, stored.kind == SaveKind::Tip) {
                (0, true) => 0,
                (1, _) => 1,
                (0, false) => 2,
                (_, _) => 3,
            }
        };
        let victim = self
            .lru
            .iter()
            .enumerate()
            .filter(|(_, stored)| protect != Some(stored.id))
            .map(|(index, _)| index)
            .min_by_key(|&index| (rank_of(index), index))
            .or_else(|| {
                self.lru
                    .iter()
                    .position(|stored| protect == Some(stored.id))
            });
        match victim {
            Some(pos) => {
                let dropped = self.remove_lru_at(pos);
                if self.restored == Some(dropped.id) {
                    self.restored = None;
                    self.restored_kind = None;
                }
                self.evictions += 1;
                true
            }
            None => false,
        }
    }

    /// The oldest root protected by neither the saving session nor the optional policy.
    fn first_unprotected_root(&self, max_key_len: usize) -> Option<usize> {
        self.roots.iter().position(|stored| {
            self.restored != Some(stored.id) && !self.protects_longer(stored, max_key_len)
        })
    }

    /// Step (f) and the last-resort drop of the room step cover a saving session that restored a
    /// still-stored LRU entry of kind `Tip`. For a new tip extending its key, that entry is dropped
    /// and the call reports `true`.
    ///
    /// Periodic entries and roots are never dropped this way, so a restored `Periodic` entry stays.
    /// A restored root is not in the LRU list at all. The last resort of the room step uses the
    /// same filter. It matters only for a store with one LRU entry. Its default limits (0 roots, 1
    /// entry) never hold a periodic entry because the worker emits no periodic point below two
    /// entries. With limits (2, 1) the worker emits no periodic point either. No periodic entry can
    /// therefore share the list with the tip. A direct `save_prefix` call that stores a periodic
    /// entry in a one-entry list is outside the rules. The restored periodic entry then stays
    /// and the tip save is skipped.
    fn drop_restored_ancestor(&mut self, key: &[u32]) -> bool {
        let Some(pos) = self.restored_tip_ancestor(key) else {
            return false;
        };
        self.remove_lru_at(pos);
        true
    }

    fn restored_tip_ancestor(&self, key: &[u32]) -> Option<usize> {
        let id = self.restored?;
        self.lru.iter().position(|stored| {
            stored.id == id
                && stored.kind == SaveKind::Tip
                && key.len() > stored.saved.key.len()
                && key.starts_with(&stored.saved.key)
        })
    }

    fn fits_after_evicting(
        &self,
        planned: &[u64],
        same_tenant_ids: &std::collections::HashSet<u64>,
        budget: &SnapshotBudget<'_, S>,
    ) -> bool {
        let survivors = self
            .roots
            .iter()
            .chain(&self.lru)
            .filter(|stored| !planned.contains(&stored.id) && !same_tenant_ids.contains(&stored.id))
            .map(|stored| &stored.saved.state);
        budget.remaining_after(survivors).is_some()
    }

    fn collect_checkpoint_victims<F>(
        &self,
        planned: &mut Vec<u64>,
        same_tenant_ids: &std::collections::HashSet<u64>,
        budget: &SnapshotBudget<'_, S>,
        eligible: F,
    ) -> bool
    where
        F: Fn(&Stored<S, P>) -> bool,
    {
        for stored in &self.lru {
            if planned.contains(&stored.id) || same_tenant_ids.contains(&stored.id) {
                continue;
            }
            if matches!(stored.kind, SaveKind::Block | SaveKind::Periodic) && eligible(stored) {
                planned.push(stored.id);
                if self.fits_after_evicting(planned, same_tenant_ids, budget) {
                    return true;
                }
            }
        }
        false
    }

    /// Choose space for a budgeted tip without evicting a warm conversation on a byte refusal.
    /// Plans removals atomically before mutating `self.lru`:
    /// 1. For a required slot, retires the restored Tip ancestor or an unprotected LRU victim.
    /// 2. For a tight byte budget, reclaims the restored Tip ancestor and shorter same-lineage
    ///    `Block`/`Periodic` checkpoints superseded by `key`. It also reclaims other unprotected
    ///    `Block`/`Periodic` checkpoints, never evicting another conversation's warm `Tip` on a
    ///    pure byte refusal.
    ///
    /// Counters are deferred: `save_charged` counts replacements only after read-back succeeds. On
    /// read-back failure, it converts every spent entry into `room_removals`.
    fn reserve_tip(&mut self, key: &[u32], budget: &SnapshotBudget<'_, S>) -> TipReserve {
        let ancestor = self.restored_tip_ancestor(key);
        let ancestor_id = ancestor.map(|pos| self.lru[pos].id);
        // A same-key entry here has another path (duplicate uses already returned), so
        // the normal path replacement will free its slot before the snapshot.
        let active_tenant = self.active_tenant;
        let same_tenant_ids = self.index.exact_ids_all(active_tenant, key);
        let needs_slot = self.lru.len() >= self.limits.entries
            && !self
                .lru
                .iter()
                .any(|stored| same_tenant_ids.contains(&stored.id));
        let primary_victim = if needs_slot {
            // The ancestor is spent first even without protect_recent_longer: spending the
            // superseded tip is the only choice that can never evict a warm conversation to
            // fit an over-budget tip (an unprotected entry is the fallback when there is no
            // ancestor to spend).
            let Some(pos) = ancestor.or_else(|| self.first_unprotected(key.len())) else {
                return TipReserve::Refused;
            };
            Some(self.lru[pos].id)
        } else {
            ancestor_id
        };

        let mut planned: Vec<u64> = Vec::new();
        if needs_slot && let Some(id) = primary_victim {
            planned.push(id);
        }
        let mut fits = self.fits_after_evicting(&planned, &same_tenant_ids, budget);
        if !fits
            && let Some(id) = primary_victim
            && !planned.contains(&id)
        {
            planned.push(id);
            fits = self.fits_after_evicting(&planned, &same_tenant_ids, budget);
        }
        // Same-lineage shorter Block/Periodic checkpoints superseded by this Tip go first.
        if !fits {
            let lineage_ids = if key.is_empty() {
                std::collections::HashSet::new()
            } else {
                self.index
                    .prefix_ids_in_tenant(false, active_tenant, key, key.len() - 1)
            };
            fits =
                self.collect_checkpoint_victims(&mut planned, &same_tenant_ids, budget, |stored| {
                    lineage_ids.contains(&stored.id)
                });
        }
        // Any remaining unprotected Block/Periodic checkpoints go oldest first.
        if !fits {
            fits =
                self.collect_checkpoint_victims(&mut planned, &same_tenant_ids, budget, |stored| {
                    !self.protects_longer(stored, key.len())
                });
        }
        if !fits {
            return TipReserve::Refused;
        }
        if planned.is_empty() {
            return TipReserve::Kept;
        }
        let spent_ancestor = ancestor_id.is_some_and(|id| planned.contains(&id));
        let room = planned.len() as u64 - u64::from(spent_ancestor);
        self.retain_lru(|stored| !planned.contains(&stored.id));
        TipReserve::Spent {
            ancestor: spent_ancestor,
            room,
        }
    }

    /// The restore candidates for `prompt` under `path`: every stored entry whose path equals
    /// `path` and whose key is a strict prefix of `prompt`, longest key first.
    fn candidates(&self, prompt: &[u32], path: &P) -> Vec<(u64, bool, usize)> {
        if prompt.is_empty() {
            return Vec::new();
        }
        let Some(path_id) = self.find_path_id(path) else {
            return Vec::new();
        };
        let mut found =
            self.index
                .candidates(self.active_tenant, path_id, prompt, prompt.len() - 1);
        found.sort_by_key(|&(_, _, len)| Reverse(len));
        found
    }

    /// Drops every entry whose key is longer than `boundary`, of every path. The executor
    /// whose restore continues from `boundary` calls this before any continuation row is written.
    /// The continuation overwrites the rows those entries describe. A restore does not start a
    /// fresh sequence, so a counter-based validity rule never retires them. The restored entry
    /// itself (`key.len() == boundary`) and every deeper entry stay. The Flash executor compiles
    /// only under `test` or `native-cuda` on Linux (`cuda/mod.rs`), so a plain non-test build has
    /// no caller.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn drop_above(&mut self, boundary: usize) {
        self.retain_roots(|stored| stored.saved.key.len() <= boundary);
        self.retain_lru(|stored| stored.saved.key.len() <= boundary);
    }

    /// Drops every entry whose `path` differs from `path`. A store keyed by an arena generation
    /// never candidates those entries again (the restore walk matches the path exactly). A budgeted
    /// executor therefore reclaims their host bytes before a save charges the line, so stale
    /// generations cannot wedge the budget. Same compile visibility as `drop_above`.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn retain_path(&mut self, path: &P) {
        self.retain_roots(|stored| stored.saved.path == *path);
        self.retain_lru(|stored| stored.saved.path == *path);
    }

    /// Drops every cached prefix entry and clears transient lookup state while preserving lifetime
    /// attribution counters.
    pub(crate) fn clear(&mut self) {
        self.retain_roots(|_| false);
        self.retain_lru(|_| false);
        self.restored = None;
        self.restored_kind = None;
        self.shadow = None;
    }

    /// The first candidate a `restore_prefix` for `prompt` under `path` would try. An
    /// admission-rebuild eviction protects it while no session exists. Thus the rebuild does not
    /// free the very anchor its next attempt restores.
    pub(crate) fn restore_candidate(&self, prompt: &[u32], path: &P) -> Option<u64> {
        self.candidates(prompt, path).first().map(|&(id, _, _)| id)
    }

    /// The key length of the entry a `restore_prefix` for `prompt` under `path` would try first,
    /// or `None` with no qualifying entry.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn longest_candidate_len(&self, prompt: &[u32], path: &P) -> Option<usize> {
        self.candidates(prompt, path)
            .first()
            .map(|&(_, _, len)| len)
    }

    /// Stores a state from another tier (a disk read) as an entry of `kind`. It follows the same
    /// room, replacement, and lineage rules as a save. The caller has already checked that `key`
    /// ends in `pending`. Returns whether the entry is stored.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn save_loaded(
        &mut self,
        key: &[u32],
        pending: u32,
        path: P,
        kind: SaveKind,
        state: S,
    ) -> Result<bool> {
        let mut cell = Some(state);
        let observed = self.restored.take();
        // The state is loaded for the request that is about to restore it, so no resident entry
        // is protected against it: the protection exists for a shorter save, not for this use.
        let protection = std::mem::replace(&mut self.protect_recent_longer, false);
        let result = self.save_charged(key, pending, path, kind, None, &mut || {
            cell.take()
                .ok_or_else(|| EngError::BadRequest("a loaded prefix state was used twice".into()))
        });
        self.protect_recent_longer = protection;
        self.restored = observed;
        result
    }

    /// One restore attempt on the entry `id`: run `restore` on its state. On success the entry
    /// becomes the most recently used entry of its list and the protected entry (root or not).
    /// Its key and pending token are then returned. A first `MemoryPlan` error evicts one other
    /// entry and retries this entry once. This entry stays protected, except alone in the list:
    /// it then spends itself and counts as a drop. A second `MemoryPlan` error drops the entry
    /// and returns `None`, so the caller tries the next candidate. Any other error propagates
    /// and keeps the entries.
    fn restore_entry(
        &mut self,
        id: u64,
        is_root: bool,
        restore: &mut dyn FnMut(&S) -> Result<()>,
    ) -> Result<Option<(std::sync::Arc<[u32]>, u32)>> {
        // Two attempts at most. The first adoption `MemoryPlan` denial does NOT drop the candidate
        // (in a replayed trace, the periodic anchor that a 90K turn restores was the candidate, and
        // dropping it made the sixth turn a 410 s re-prefill instead of a 235 s restore): mirror
        // the save path's step (d) - evict ONE victim in the radix order with the failed candidate
        // itself protected, then RETRY THE SAME candidate. Only a second denial (no victim existed,
        // or the pool freed by one victim still could not adopt) runs the drop-and-next behavior.
        // Re-locate the entry after the eviction: the victim may share this list.
        for attempt in 0..2 {
            let list = if is_root {
                &mut self.roots
            } else {
                &mut self.lru
            };
            let Some(pos) = list.iter().position(|stored| stored.id == id) else {
                return Ok(None);
            };
            match restore(&list[pos].saved.state) {
                Ok(()) => {
                    let mut stored = list.remove(pos);
                    stored.requests_since_use = 0;
                    let given = (
                        std::sync::Arc::clone(&stored.saved.key),
                        stored.saved.pending,
                    );
                    let id = stored.id;
                    let kind = stored.kind;
                    list.push(stored);
                    self.restored = Some(id);
                    self.restored_kind = Some(kind);
                    return Ok(Some(given));
                }
                Err(EngError::MemoryPlan(_)) => {
                    if attempt == 0 && self.evict_lru_one(Some(id)) {
                        // The freed victim lets the SAME candidate retry - unless the tier-4 last
                        // resort spent the candidate ITSELF (nothing else existed), which IS the
                        // legacy drop: the anchor died to its own denial, so count it and stop (a
                        // singleton's report must not say zero drops).
                        let still_present = if is_root {
                            self.roots.iter().any(|stored| stored.id == id)
                        } else {
                            self.lru.iter().any(|stored| stored.id == id)
                        };
                        if still_present {
                            continue;
                        }
                        self.restore_drops += 1;
                        return Ok(None);
                    }
                    self.restore_drops += 1;
                    if is_root {
                        if let Some(pos) = self.roots.iter().position(|stored| stored.id == id) {
                            self.remove_root_at(pos);
                        }
                    } else if let Some(pos) = self.lru.iter().position(|stored| stored.id == id) {
                        self.remove_lru_at(pos);
                    }
                    return Ok(None);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }
}

struct ScopedRadix {
    next_path_id: u64,
    roots: std::collections::HashMap<
        ([u8; 32], u64),
        crate::family::prefix_index::TokenPrefixIndex<u64>,
    >,
    lru: std::collections::HashMap<
        ([u8; 32], u64),
        crate::family::prefix_index::TokenPrefixIndex<u64>,
    >,
}

impl ScopedRadix {
    fn new() -> Self {
        Self {
            next_path_id: 0,
            roots: std::collections::HashMap::new(),
            lru: std::collections::HashMap::new(),
        }
    }

    fn alloc_path_id(&mut self) -> u64 {
        let id = self.next_path_id;
        self.next_path_id = self.next_path_id.wrapping_add(1);
        id
    }

    fn map_mut(
        &mut self,
        is_root: bool,
    ) -> &mut std::collections::HashMap<
        ([u8; 32], u64),
        crate::family::prefix_index::TokenPrefixIndex<u64>,
    > {
        if is_root {
            &mut self.roots
        } else {
            &mut self.lru
        }
    }

    fn map(
        &self,
        is_root: bool,
    ) -> &std::collections::HashMap<
        ([u8; 32], u64),
        crate::family::prefix_index::TokenPrefixIndex<u64>,
    > {
        if is_root { &self.roots } else { &self.lru }
    }

    fn insert(
        &mut self,
        is_root: bool,
        tenant: [u8; 32],
        path_id: u64,
        key: std::sync::Arc<[u32]>,
        id: u64,
    ) {
        self.map_mut(is_root)
            .entry((tenant, path_id))
            .or_default()
            .insert(key, id);
    }

    fn remove(&mut self, is_root: bool, tenant: [u8; 32], path_id: u64, key: &[u32], id: u64) {
        let map = self.map_mut(is_root);
        let bucket = (tenant, path_id);
        let empty = if let Some(trie) = map.get_mut(&bucket) {
            let removed = trie.remove_matching(key, |&v| v == id);
            debug_assert_eq!(removed, Some(id));
            trie.is_empty()
        } else {
            debug_assert!(false, "prefix store radix missing bucket for removed entry");
            false
        };
        if empty {
            map.remove(&bucket);
        }
    }

    fn get_id(&self, is_root: bool, tenant: [u8; 32], path_id: u64, key: &[u32]) -> Option<u64> {
        self.map(is_root).get(&(tenant, path_id))?.get(key).copied()
    }

    fn exact_ids(
        &self,
        is_root: bool,
        tenant: [u8; 32],
        key: &[u32],
    ) -> std::collections::HashSet<u64> {
        let mut out = std::collections::HashSet::new();
        for (&(t, _), trie) in self.map(is_root) {
            if t == tenant
                && let Some(&id) = trie.get(key)
            {
                out.insert(id);
            }
        }
        out
    }

    fn exact_ids_all(&self, tenant: [u8; 32], key: &[u32]) -> std::collections::HashSet<u64> {
        let mut out = self.exact_ids(true, tenant, key);
        for (&(t, _), trie) in &self.lru {
            if t == tenant
                && let Some(&id) = trie.get(key)
            {
                out.insert(id);
            }
        }
        out
    }

    fn prefix_ids(
        &self,
        is_root: bool,
        tenant: [u8; 32],
        path_id: u64,
        key: &[u32],
        max_len: usize,
    ) -> std::collections::HashSet<u64> {
        self.map(is_root)
            .get(&(tenant, path_id))
            .map(|trie| {
                trie.collect_prefixes_descending(key, max_len)
                    .into_iter()
                    .map(|(_, &id)| id)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn prefix_ids_in_tenant(
        &self,
        is_root: bool,
        tenant: [u8; 32],
        key: &[u32],
        max_len: usize,
    ) -> std::collections::HashSet<u64> {
        let mut out = std::collections::HashSet::new();
        for (&(t, _), trie) in self.map(is_root) {
            if t == tenant {
                for (_, &id) in trie.collect_prefixes_descending(key, max_len) {
                    out.insert(id);
                }
            }
        }
        out
    }

    fn candidates(
        &self,
        tenant: [u8; 32],
        path_id: u64,
        prompt: &[u32],
        max_len: usize,
    ) -> Vec<(u64, bool, usize)> {
        let mut found = Vec::new();
        for (is_root, map) in [(true, &self.roots), (false, &self.lru)] {
            if let Some(trie) = map.get(&(tenant, path_id)) {
                for (len, &id) in trie.collect_prefixes_descending(prompt, max_len) {
                    found.push((id, is_root, len));
                }
            }
        }
        found
    }

    fn longest_lcp_in_tenant(&self, tenant: [u8; 32], prompt: &[u32]) -> usize {
        let mut best = 0usize;
        for map in [&self.roots, &self.lru] {
            for (&(t, _), trie) in map {
                if t == tenant {
                    best = best.max(trie.longest_lcp_len(prompt));
                }
            }
        }
        best
    }

    fn lru_branch_ranks(&self) -> std::collections::HashMap<u64, u8> {
        let mut ranks = std::collections::HashMap::new();
        for trie in self.lru.values() {
            trie.for_each_branch_rank(|&id, rank| {
                ranks.insert(id, rank);
            });
        }
        ranks
    }
}

struct Stored<S, P> {
    id: u64,
    path_id: u64,
    kind: SaveKind,
    /// Requests since the last successful use, saturated rather than wrapped.
    requests_since_use: u8,
    saved: SavedPrefix<S, P>,
}

/// The saved prefix of an entry: the state after the key tokens and the token that the next step
/// feeds.
struct SavedPrefix<S, P> {
    /// The committed prompt tokens that the state covers.
    key: std::sync::Arc<[u32]>,
    /// The token that the next step feeds after a restore.
    pending: u32,
    /// The numeric path that built the state.
    path: P,
    /// Canonical tenant-scope digest isolating entries within shared stores.
    tenant: [u8; 32],
    /// Optional canonical tenant-scope label for disk spill namespace attribution.
    tenant_label: Option<std::sync::Arc<str>>,
    state: S,
}

/// Rejects a prompt that leaves no room to generate. A prompt of `total` tokens needs `total` fed
/// positions, and the first sampled token needs one more. Thus `total` must stay below
/// `context_limit`. For example, 32,768 positions allow 32,767 prompt tokens. This is the one
/// authority for the rule and its message. The session applies it in `prefill`, and the executors
/// apply it through `ExecutorOps::check_prompt` before a job starts.
pub(crate) fn check_prompt(total: usize, context_limit: usize) -> Result<()> {
    if total < context_limit {
        return Ok(());
    }
    Err(EngError::PromptTooLong {
        prompt_tokens: total as u64,
        limit_tokens: context_limit.saturating_sub(1) as u64,
    })
}

/// The finish reason before a step, or `None`. A job with no tokens left ends without a step.
/// `remaining` is `GenerationState::remaining_tokens`.
fn before_step(remaining: Option<u32>) -> Option<DecodeFinish> {
    (remaining == Some(0)).then_some(DecodeFinish::Length)
}

/// The finish reason after the sampler chose `token`, or `None`.
///
/// `eos` holds the end-of-sequence ids. `remaining` is `GenerationState::remaining_tokens` after
/// the caller counted `token` (an EOS token is not counted). `fed` is the number of positions
/// fed to the model so far. The sampled token needs position `fed` in the next step, so `fed` at
/// or above `context_limit` ends the job with `Length`. The order is EOS, output limit, context.
fn after_token(
    eos: &[u32],
    token: u32,
    remaining: Option<u32>,
    fed: usize,
    context_limit: usize,
) -> Option<DecodeFinish> {
    if eos.contains(&token) {
        return Some(DecodeFinish::Stop);
    }
    if remaining == Some(0) || fed >= context_limit {
        return Some(DecodeFinish::Length);
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_block_spacing_follows_the_prompt_between_1k_and_4k_tokens() {
        // An eighth of the tip rounded down to a power of two, at least 1,024, at most 4,096.
        assert_eq!(block_spacing_for(4_050, 4_096), 1_024);
        assert_eq!(block_spacing_for(500, 4_096), 1_024);
        assert_eq!(block_spacing_for(16_384, 4_096), 2_048);
        assert_eq!(block_spacing_for(32_004, 4_096), 2_048);
        assert_eq!(block_spacing_for(128_000, 4_096), 4_096);
        // A spacing that is not the default was set by someone: it is taken as given.
        assert_eq!(block_spacing_for(32_004, 64), 64);
        assert_eq!(block_spacing_for(32_004, 8_192), 8_192);
        // The cut a 4,050-token tip gets: 3,072 at 1,024, where 4,096 left none.
        let cut = |spacing: usize| (4_050 - 1) / spacing * spacing;
        assert_eq!(cut(block_spacing_for(4_050, 4_096)), 3_072);
        assert_eq!(cut(4_096), 0);
    }

    use super::{
        DecodePreparation, DecodeSession, Limits, PrefixIdentity, PrefixStore, Result, SaveKind,
        ShadowReason, SnapshotBudget, StoreLimits, TokenStepper, after_token, before_step,
        block_spacing_for, check_prompt,
    };
    use crate::{
        EngError,
        family::{
            executor::GenerationState,
            sampler::{Sampler, SamplingParams},
        },
        tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, Tokenizer},
    };
    use std::sync::atomic::Ordering;

    /// The synthetic tokenizer: ids 0 to 7 are the letters a to h.
    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;

    /// The decoder of the rewriting fixture of `tokenizer/tests.rs`: pushing ids 0 and 1 and then
    /// calling `finish` fails, because the final text no longer extends the text already sent.
    const REWRITING_TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"X"}]},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2},"merges":[]}}"#;

    /// A tokenizer whose id 0 is the first byte of a two-byte character (see `tokenizer/tests.rs`).
    const SPLIT_TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":4,"content":"<end>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"Ã":0,"©":1,"Ã©":2,"a":3},"merges":[]}}"#;

    const VOCAB: usize = 8;

    /// A scripted model: it records every call and has no native state. A logits step on token `t`
    /// returns a row whose largest value is at id `(t + 1) % VOCAB`, so a greedy job counts up.
    #[derive(Default)]
    struct Fake {
        /// The tokens fed so far, by `feed` or `logits`, in call order.
        fed: Vec<u32>,
        /// The number of `reset` calls that succeeded.
        resets: usize,
        /// `feed` fails for this token.
        fail_feed_on: Option<u32>,
        fail_reset: bool,
        /// The batches that `feed_rows` received, in call order.
        batches: Vec<Vec<u32>>,
        fail_logits: bool,
        /// The width of a logits row. A row wider than `VOCAB` ends with the value 100.0.
        width: usize,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                width: VOCAB,
                ..Self::default()
            }
        }
    }

    impl TokenStepper for Fake {
        const OPERATION: &'static str = "fake";

        fn feed(&mut self, token: u32) -> Result<()> {
            if self.fail_feed_on == Some(token) {
                return Err(EngError::Backend {
                    operation: "fake",
                    message: format!("feed {token} failed"),
                });
            }
            self.fed.push(token);
            Ok(())
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
            self.batches.push(tokens.to_vec());
            tokens.iter().try_for_each(|&token| self.feed(token))
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
            if self.fail_logits {
                return Err(EngError::Backend {
                    operation: "fake",
                    message: "logits failed".to_string(),
                });
            }
            self.fed.push(token);
            let mut row = vec![0.0; self.width];
            if let Some(slot) = row.get_mut((token as usize + 1) % VOCAB) {
                *slot = 1.0;
            }
            if self.width > VOCAB
                && let Some(last) = row.last_mut()
            {
                *last = 100.0;
            }
            Ok(row)
        }

        fn fed(&self) -> usize {
            self.fed.len()
        }

        fn reset(&mut self) -> Result<()> {
            if self.fail_reset {
                return Err(EngError::Backend {
                    operation: "fake",
                    message: "reset failed".to_string(),
                });
            }
            self.fed.clear();
            self.resets += 1;
            Ok(())
        }
    }

    /// A scripted model whose largest logit is always the EOS id, so only an active EOS mask
    /// keeps a decode alive.
    #[derive(Default)]
    struct EosStep {
        eos: u32,
        fed: usize,
    }

    impl TokenStepper for EosStep {
        const OPERATION: &'static str = "eos";

        fn feed(&mut self, _token: u32) -> Result<()> {
            self.fed += 1;
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
            self.fed += 1;
            let mut row = vec![0.0; VOCAB];
            row[self.eos as usize] = 1.0;
            Ok(row)
        }

        fn fed(&self) -> usize {
            self.fed
        }

        fn reset(&mut self) -> Result<()> {
            self.fed = 0;
            Ok(())
        }
    }

    const LIMIT: usize = 32_768;
    const EOS_NONE: [u32; 0] = [];

    fn limits(eos: &[u32]) -> Limits<'_> {
        Limits {
            eos,
            sampler_vocab: VOCAB,
            context_limit: LIMIT,
        }
    }

    fn generation() -> GenerationState {
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        GenerationState::new(IncrementalDecoder::new(&tokenizer))
    }

    fn tokenizer_with_vocab(size: usize) -> Tokenizer {
        let full = r#""vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7}"#;
        let ids: Vec<String> = "abcdefgh"
            .chars()
            .take(size)
            .enumerate()
            .map(|(id, c)| format!("\"{c}\":{id}"))
            .collect();
        let json = TOKENIZER_JSON.replace(full, &format!("\"vocab\":{{{}}}", ids.join(",")));
        assert_ne!(json, TOKENIZER_JSON, "the vocabulary was not replaced");
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    /// What `decode_all` saw: the batches in call order, the error that stopped the loop, and
    /// whether the last batch carried a finish reason. The helper never panics, so a wrong
    /// behavior fails in the assertions of the calling test.
    struct Run {
        batches: Vec<DecodeBatch>,
        error: Option<EngError>,
        finished: bool,
    }

    impl Run {
        /// The batches of a job that finished without an error. Both conditions are assertions.
        fn finished_batches(self) -> Vec<DecodeBatch> {
            assert_eq!(self.error, None, "a decode call failed");
            assert!(self.finished, "the job did not finish in 100 decode calls");
            self.batches
        }
    }

    /// Calls `decode` until a batch carries a finish reason, an error, or 100 calls.
    fn decode_all(
        session: &mut DecodeSession,
        step: &mut impl TokenStepper,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Run {
        let mut run = Run {
            batches: Vec::new(),
            error: None,
            finished: false,
        };
        for _ in 0..100 {
            match session.decode(step, generation, limits) {
                Ok(batch) => {
                    run.finished = batch.finish.is_some();
                    run.batches.push(batch);
                }
                Err(error) => {
                    run.error = Some(error);
                    return run;
                }
            }
            if run.finished {
                return run;
            }
        }
        run
    }

    fn tokens_of(batches: &[DecodeBatch]) -> Vec<u32> {
        batches.iter().flat_map(|b| b.tokens.clone()).collect()
    }

    #[test]
    fn a_prompt_below_the_limit_is_accepted() {
        assert_eq!(check_prompt(32_767, 32_768), Ok(()));
        assert_eq!(check_prompt(1, 32_768), Ok(()));
    }

    #[test]
    fn a_prompt_at_the_limit_names_both_numbers() {
        assert_eq!(
            check_prompt(32_768, 32_768),
            Err(EngError::PromptTooLong {
                prompt_tokens: 32_768,
                limit_tokens: 32_767
            })
        );
        assert!(matches!(
            check_prompt(40_000, 32_768),
            Err(EngError::PromptTooLong { .. })
        ));
    }

    #[test]
    fn a_new_session_is_empty() {
        let session = DecodeSession::default();
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.prompt_len(), 0, "prompt length");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "finished");
    }

    #[test]
    fn a_prompt_feeds_all_but_its_last_token_and_keeps_the_last_pending() {
        let mut step = Fake::default();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        assert_eq!(step.fed, vec![1, 2], "fed tokens");
        assert_eq!(session.pending(), Some(3), "pending token");
        assert_eq!(session.history(), [1, 2, 3], "history");
        assert_eq!(session.prompt_len(), 3, "prompt length");
    }

    #[test]
    fn a_prompt_in_chunks_feeds_the_same_tokens_as_one_chunk() {
        let mut whole = Fake::default();
        let mut one = DecodeSession::default();
        one.prefill(&mut whole, &[1, 2, 3, 4, 5], LIMIT).unwrap();
        let mut parts = Fake::default();
        let mut two = DecodeSession::default();
        two.prefill(&mut parts, &[1, 2], LIMIT).unwrap();
        assert_eq!(parts.fed, vec![1], "after the first chunk");
        two.prefill(&mut parts, &[3, 4, 5], LIMIT).unwrap();
        assert_eq!(parts.fed, whole.fed, "fed tokens");
        assert_eq!(
            parts.fed,
            vec![1, 2, 3, 4],
            "the pending token of chunk 1 is fed first"
        );
        assert_eq!(two.history(), one.history(), "history");
        assert_eq!(two.pending(), Some(5), "pending token");
        assert_eq!(two.prompt_len(), 5, "prompt length");
    }

    #[test]
    fn a_prompt_reaches_the_model_as_one_batch_per_chunk_with_the_pending_token_first() {
        let mut step = Fake::default();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[7], LIMIT).unwrap();
        assert!(step.batches.is_empty(), "a single token has no rows");
        session.prefill(&mut step, &[1, 2], LIMIT).unwrap();
        session.prefill(&mut step, &[3, 4, 5], LIMIT).unwrap();
        assert_eq!(
            step.batches,
            vec![vec![7, 1], vec![2, 3, 4]],
            "each chunk feeds the pending token of the earlier chunk and its own head"
        );
        assert_eq!(step.fed, vec![7, 1, 2, 3, 4], "fed tokens");
        assert_eq!(session.pending(), Some(5), "pending token");
    }

    /// A stepper that keeps the default `feed_rows`.
    struct Plain(Vec<u32>);

    impl TokenStepper for Plain {
        const OPERATION: &'static str = "plain";

        fn feed(&mut self, token: u32) -> Result<()> {
            self.0.push(token);
            Ok(())
        }

        // Like the real steppers, `logits` advances the position that `fed` reads.
        fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
            self.0.push(token);
            Ok(Vec::new())
        }

        fn fed(&self) -> usize {
            self.0.len()
        }

        fn reset(&mut self) -> Result<()> {
            self.0.clear();
            Ok(())
        }
    }

    #[test]
    fn the_default_feed_rows_feeds_one_token_at_a_time_in_order() {
        let mut step = Plain(Vec::new());
        step.feed_rows(&[4, 5, 6]).unwrap();
        assert_eq!(step.0, vec![4, 5, 6]);
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        assert_eq!(step.0, vec![4, 5, 6, 1, 2], "a prompt through the default");
    }

    #[test]
    fn an_empty_chunk_is_rejected_and_changes_nothing() {
        let mut step = Fake::default();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2], LIMIT).unwrap();
        let result = session.prefill(&mut step, &[], LIMIT);
        assert_eq!(
            result,
            Err(EngError::BadRequest("empty prefill chunk".to_string()))
        );
        assert_eq!(step.fed, vec![1], "fed tokens");
        assert_eq!(session.pending(), Some(2), "pending token");
        assert_eq!(session.history(), [1, 2], "history");
    }

    #[test]
    fn a_chunk_that_crosses_the_limit_is_rejected_before_any_feed() {
        let mut step = Fake::default();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2], 4).unwrap();
        let result = session.prefill(&mut step, &[3, 4], 4);
        assert!(
            matches!(result, Err(EngError::PromptTooLong { .. })),
            "{result:?}"
        );
        assert_eq!(step.fed, vec![1], "no token of the rejected chunk was fed");
        assert_eq!(session.pending(), Some(2), "pending token");
        assert_eq!(session.history(), [1, 2], "history");
        session.prefill(&mut step, &[3], 4).unwrap();
        assert_eq!(
            session.history(),
            [1, 2, 3],
            "a chunk below the limit is accepted"
        );
    }

    #[test]
    fn a_failed_feed_leaves_the_history_unchanged() {
        let mut step = Fake {
            fail_feed_on: Some(2),
            ..Fake::default()
        };
        let mut session = DecodeSession::default();
        let result = session.prefill(&mut step, &[1, 2, 3], LIMIT);
        assert!(
            matches!(result, Err(EngError::Backend { .. })),
            "{result:?}"
        );
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.prompt_len(), 0, "prompt length");
        assert_eq!(session.pending(), None, "pending token");
    }

    #[test]
    fn a_reset_clears_the_model_and_the_tokens() {
        let mut step = Fake::default();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        session.reset(&mut step).unwrap();
        assert_eq!(step.resets, 1, "model resets");
        assert!(step.fed.is_empty(), "model state");
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.prompt_len(), 0, "prompt length");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "finished");
    }

    #[test]
    fn a_failed_model_reset_keeps_the_tokens() {
        let mut step = Fake::default();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        step.fail_reset = true;
        let result = session.reset(&mut step);
        assert!(
            matches!(result, Err(EngError::Backend { .. })),
            "{result:?}"
        );
        assert_eq!(session.history(), [1, 2, 3], "history");
        assert_eq!(session.pending(), Some(3), "pending token");
    }

    #[test]
    fn a_job_with_no_tokens_left_ends_before_the_step() {
        assert_eq!(before_step(Some(0)), Some(DecodeFinish::Length));
        assert_eq!(before_step(Some(1)), None);
        assert_eq!(before_step(None), None);
    }

    #[test]
    fn an_eos_token_stops_even_when_the_other_limits_are_reached() {
        let eos = [248_046, 248_044];
        for id in eos {
            assert_eq!(
                after_token(&eos, id, Some(0), 9_999, 32_768),
                Some(DecodeFinish::Stop),
                "eos {id}"
            );
        }
    }

    #[test]
    fn the_last_allowed_token_ends_with_length() {
        let eos = [248_046, 248_044];
        assert_eq!(
            after_token(&eos, 7, Some(0), 10, 32_768),
            Some(DecodeFinish::Length)
        );
        assert_eq!(after_token(&eos, 7, Some(1), 10, 32_768), None);
        assert_eq!(after_token(&eos, 7, None, 10, 32_768), None);
    }

    #[test]
    fn a_sampled_token_that_has_no_position_ends_with_length() {
        let eos = [248_046, 248_044];
        assert_eq!(after_token(&eos, 7, None, 32_767, 32_768), None);
        assert_eq!(
            after_token(&eos, 7, None, 32_768, 32_768),
            Some(DecodeFinish::Length)
        );
        assert_eq!(
            after_token(&eos, 7, Some(5), 32_769, 32_768),
            Some(DecodeFinish::Length)
        );
    }

    /// Runs the window-facing policy hooks around an independently supplied model step.
    fn split_decode(
        session: &mut DecodeSession,
        step: &mut Fake,
        job: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Result<DecodeBatch> {
        let pending = match session.prepare_decode(step, job)? {
            DecodePreparation::Finished(batch) => return Ok(batch),
            DecodePreparation::Token(pending) => pending,
        };
        let before = step.fed();
        let sampled = step.next_token(pending, &mut job.sampler, limits.sampler_vocab);
        session.record_feed(before, step.fed());
        session.finish_decode_token(step, job, limits, sampled?)
    }

    #[test]
    fn row_policy_hooks_match_solo_sampling_eos_limits_and_cancellation() {
        for seeded in [false, true] {
            for (eos, max_tokens, cancelled, context) in [
                (vec![], 3, false, LIMIT),
                (vec![4, 6], 10, false, LIMIT),
                (vec![], 0, false, LIMIT),
                (vec![], 0, true, LIMIT),
                (vec![], 10, false, 3),
            ] {
                let make_job = || {
                    let mut job = generation().with_max_tokens(max_tokens);
                    if seeded {
                        job.sampler = Sampler::new(SamplingParams::new(1.0, 1.0, 0).unwrap(), 41);
                    }
                    job.cancel.store(cancelled, Ordering::SeqCst);
                    job
                };
                let (mut solo, mut row) = (DecodeSession::default(), DecodeSession::default());
                let (mut solo_step, mut row_step) = (Fake::new(), Fake::new());
                let (mut solo_job, mut row_job) = (make_job(), make_job());
                solo.prefill(&mut solo_step, &[1, 2, 3], LIMIT).unwrap();
                row.prefill(&mut row_step, &[1, 2, 3], LIMIT).unwrap();
                let limits = Limits {
                    context_limit: context,
                    ..limits(&eos)
                };
                for _ in 0..12 {
                    let expected = solo.decode(&mut solo_step, &mut solo_job, &limits).unwrap();
                    let actual =
                        split_decode(&mut row, &mut row_step, &mut row_job, &limits).unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(row.history(), solo.history());
                    assert_eq!(row.pending(), solo.pending());
                    assert_eq!(row.is_finished(), solo.is_finished());
                    assert_eq!(row_step.fed, solo_step.fed);
                    assert_eq!(row_step.resets, solo_step.resets);
                    assert_eq!(row_job.remaining_tokens(), solo_job.remaining_tokens());
                    if actual.finish.is_some() {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn row_policy_hooks_preserve_pending_only_when_the_input_was_not_fed() {
        for (fail_logits, width, expected_pending) in [(true, VOCAB, Some(3)), (false, 1, None)] {
            let mut session = DecodeSession::default();
            let mut step = Fake::new();
            let mut job = generation();
            session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
            step.fail_logits = fail_logits;
            step.width = width;
            assert!(matches!(
                split_decode(&mut session, &mut step, &mut job, &limits(&EOS_NONE)),
                Err(EngError::Backend { .. })
            ));
            assert_eq!(session.pending(), expected_pending);
            assert_eq!(session.history(), [1, 2, 3]);
        }
        let mut session = DecodeSession::default();
        assert!(matches!(
            session.prepare_decode(&mut Fake::new(), &mut generation()),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn greedy_decode_follows_the_model_and_ends_at_max_tokens() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(3);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let batches =
            decode_all(&mut session, &mut step, &mut job, &limits(&EOS_NONE)).finished_batches();
        assert_eq!(tokens_of(&batches), vec![4, 5, 6], "tokens");
        assert_eq!(batches.len(), 3, "one token per call");
        assert!(
            batches[..2].iter().all(|b| b.finish.is_none()),
            "early finish"
        );
        assert_eq!(batches[2].finish, Some(DecodeFinish::Length), "last finish");
        let text: String = batches.iter().map(|b| b.text.as_str()).collect();
        assert_eq!(text, "efg", "text");
        assert_eq!(session.history(), [1, 2, 3, 4, 5, 6], "history");
        // Two prompt tokens and three pending tokens are fed. The sixth token is pending.
        assert_eq!(step.fed, vec![1, 2, 3, 4, 5], "fed tokens");
        assert_eq!(session.pending(), Some(6), "pending token");
        assert!(session.is_finished(), "finished");
    }

    #[test]
    fn min_tokens_masks_eos_until_the_floor_is_reached() {
        let mut step = EosStep { eos: 6, fed: 0 };
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(10).with_min_tokens(3);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let batches =
            decode_all(&mut session, &mut step, &mut job, &limits(&[6])).finished_batches();
        assert_eq!(tokens_of(&batches), vec![0, 0, 0, 6], "tokens");
        assert_eq!(batches.last().unwrap().finish, Some(DecodeFinish::Stop));
        assert_eq!(
            job.remaining_tokens(),
            Some(7),
            "three non-EOS tokens count"
        );
        assert_eq!(session.history(), [1, 2, 3, 0, 0, 0, 6], "history");
    }

    #[test]
    fn an_eos_token_ends_the_job_with_stop_and_adds_no_text() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(10);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let eos = [6];
        let batches =
            decode_all(&mut session, &mut step, &mut job, &limits(&eos)).finished_batches();
        assert_eq!(tokens_of(&batches), vec![4, 5, 6], "tokens up to EOS");
        let last = batches.last().unwrap();
        assert_eq!(last.finish, Some(DecodeFinish::Stop), "finish");
        assert_eq!(last.tokens, vec![6], "the EOS token is in the batch");
        assert_eq!(last.text, "", "EOS adds no text");
        assert_eq!(session.history(), [1, 2, 3, 4, 5, 6], "EOS is committed");
        assert_eq!(session.pending(), None, "EOS is not fed");
        assert_eq!(job.remaining_tokens(), Some(8), "EOS does not count");
    }

    #[test]
    fn a_limit_of_zero_ends_before_any_step() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(0);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let result = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(
            result,
            Ok(DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: Some(DecodeFinish::Length),
            })
        );
        assert_eq!(step.fed, vec![1, 2], "the pending token was not fed");
        assert!(session.is_finished(), "finished");
    }

    #[test]
    fn a_cancelled_job_resets_the_session_and_the_next_job_is_clean() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut cancelled = generation();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        cancelled.cancel.store(true, Ordering::SeqCst);
        let result = session.decode(&mut step, &mut cancelled, &limits(&EOS_NONE));
        assert_eq!(
            result,
            Ok(DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: Some(DecodeFinish::Cancelled),
            })
        );
        assert_eq!(step.resets, 1, "model resets");
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "the session is reset, not finished");
        let mut next = generation().with_max_tokens(2);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let batches =
            decode_all(&mut session, &mut step, &mut next, &limits(&EOS_NONE)).finished_batches();
        assert_eq!(tokens_of(&batches), vec![4, 5], "tokens after the cancel");
    }

    #[test]
    fn a_cancel_wins_over_a_limit_of_zero() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(0);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        job.cancel.store(true, Ordering::SeqCst);
        let result = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(
            result,
            Ok(DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: Some(DecodeFinish::Cancelled),
            })
        );
        assert_eq!(step.resets, 1, "model resets");
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "the session is reset, not finished");
    }

    #[test]
    fn checked_pending_validates_without_changing_the_session() {
        let mut session = DecodeSession::default();
        assert_eq!(
            session.checked_pending(),
            Err(EngError::BadRequest("decode before prefill".to_string()))
        );
        let mut step = Fake::new();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        assert_eq!(session.checked_pending(), Ok(3));
        assert_eq!(session.history(), [1, 2, 3]);
        assert_eq!(session.prompt_len(), 3);
        assert_eq!(session.pending(), Some(3));
        assert!(!session.is_finished());
        assert_eq!(step.fed, [1, 2]);
        assert_eq!(step.resets, 0);
        session.finished = true;
        session.pending = None;
        assert_eq!(
            session.checked_pending(),
            Err(EngError::BadRequest("decode after finish".to_string()))
        );
        assert!(session.is_finished());
        assert_eq!(session.pending(), None);
    }

    #[test]
    fn a_decode_before_prefill_is_rejected() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let result = session.decode(&mut step, &mut generation(), &limits(&EOS_NONE));
        assert_eq!(
            result,
            Err(EngError::BadRequest("decode before prefill".to_string()))
        );
        assert!(step.fed.is_empty(), "no step ran");
    }

    #[test]
    fn a_decode_after_a_finish_needs_a_reset() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(1);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let first = decode_all(&mut session, &mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(
            first.finished_batches().len(),
            1,
            "the first job ends after one token"
        );
        let fed = step.fed.clone();
        let result = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(
            result,
            Err(EngError::BadRequest("decode after finish".to_string()))
        );
        assert_eq!(step.fed, fed, "no step ran");
        session.reset(&mut step).unwrap();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let mut next = generation().with_max_tokens(1);
        let batches =
            decode_all(&mut session, &mut step, &mut next, &limits(&EOS_NONE)).finished_batches();
        assert_eq!(tokens_of(&batches), vec![4], "tokens after the reset");
    }

    #[test]
    fn a_prefill_after_a_finish_needs_a_reset() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(1);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let batches =
            decode_all(&mut session, &mut step, &mut job, &limits(&EOS_NONE)).finished_batches();
        assert_eq!(tokens_of(&batches), vec![4], "tokens of the first job");
        let held = session.history().to_vec();
        let fed = step.fed.clone();
        let result = session.prefill(&mut step, &[5, 6], LIMIT);
        assert_eq!(
            result,
            Err(EngError::BadRequest("prefill after finish".to_string()))
        );
        assert_eq!(step.fed, fed, "no token was fed");
        assert_eq!(session.history(), held.as_slice(), "history kept");
        assert_eq!(session.pending(), Some(4), "pending kept");
        assert!(session.is_finished(), "still finished");
        session.reset(&mut step).unwrap();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        assert_eq!(session.history(), [1, 2, 3], "after the reset");
    }

    #[test]
    fn a_job_ends_with_length_when_the_next_feed_has_no_position() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let mut job = generation();
        session.prefill(&mut step, &[1, 2, 3], 5).unwrap();
        let eos = EOS_NONE;
        let small = Limits {
            eos: &eos,
            sampler_vocab: VOCAB,
            context_limit: 5,
        };
        let batches = decode_all(&mut session, &mut step, &mut job, &small).finished_batches();
        assert_eq!(tokens_of(&batches), vec![4, 5, 6], "tokens");
        assert_eq!(batches.len(), 3, "the third feed reaches position 5");
        assert_eq!(batches[2].finish, Some(DecodeFinish::Length), "finish");
        assert_eq!(step.fed.len(), 5, "fed positions");
    }

    #[test]
    fn the_sampler_sees_only_the_sampler_vocabulary() {
        let mut step = Fake {
            width: VOCAB + 2,
            ..Fake::default()
        };
        let mut session = DecodeSession::default();
        let mut job = generation().with_max_tokens(3);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let run = decode_all(&mut session, &mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(
            tokens_of(&run.batches),
            vec![4, 5, 6],
            "the value 100.0 beyond the vocabulary must not be drawn"
        );
        assert_eq!(run.error, None, "a decode call failed");
        assert!(run.finished, "the job did not finish");
    }

    /// A job on a model whose logits rows are `width` wide, against a sampler vocabulary of `VOCAB`.
    fn narrow_logits_result(width: usize) -> Result<DecodeBatch> {
        let mut step = Fake {
            width,
            ..Fake::default()
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        session.decode(&mut step, &mut generation(), &limits(&EOS_NONE))
    }

    fn narrow_logits_error() -> EngError {
        EngError::Backend {
            operation: "fake",
            message: "the logits are narrower than the sampler vocabulary".to_string(),
        }
    }

    #[test]
    fn logits_narrower_than_the_sampler_vocabulary_give_a_backend_error() {
        assert_eq!(narrow_logits_result(VOCAB - 4), Err(narrow_logits_error()));
    }

    #[test]
    fn logits_one_short_of_the_sampler_vocabulary_give_a_backend_error() {
        assert_eq!(narrow_logits_result(VOCAB - 1), Err(narrow_logits_error()));
        let result = narrow_logits_result(VOCAB);
        assert_eq!(
            result.map(|b| b.tokens),
            Ok(vec![4]),
            "tokens at the exact width"
        );
    }

    #[test]
    fn a_failed_step_leaves_the_tokens_and_the_pending_token_unchanged() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        step.fail_logits = true;
        let result = session.decode(&mut step, &mut generation(), &limits(&EOS_NONE));
        assert!(
            matches!(result, Err(EngError::Backend { .. })),
            "{result:?}"
        );
        assert_eq!(session.history(), [1, 2, 3], "history");
        assert_eq!(session.pending(), Some(3), "pending token");
        assert!(!session.is_finished(), "finished");
    }

    /// When an `Override` fails.
    #[derive(Clone, Copy)]
    enum Failure {
        /// Never: `next_token` returns the scripted token.
        Never,
        /// `next_token` fails before it feeds the token.
        BeforeFeed,
        /// `next_token` feeds the token and then fails.
        AfterFeed,
    }

    /// A stepper that overrides `next_token`. Its `logits` counts the call and fails, so a decode
    /// that reaches `logits` is visible in `logits_calls` and in the error.
    struct Override {
        /// The token that `next_token` returns.
        token: u32,
        failure: Failure,
        /// The positions fed so far.
        fed: usize,
        /// The `logits` calls.
        logits_calls: usize,
        /// The arguments of every `next_token` call: the token and the sampler vocabulary.
        calls: Vec<(u32, usize)>,
    }

    impl TokenStepper for Override {
        const OPERATION: &'static str = "override";

        fn feed(&mut self, _token: u32) -> Result<()> {
            self.fed += 1;
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
            self.logits_calls += 1;
            Err(EngError::Backend {
                operation: "override",
                message: "logits must not run".to_string(),
            })
        }

        fn next_token(
            &mut self,
            token: u32,
            _sampler: &mut Sampler,
            sampler_vocab: usize,
        ) -> Result<u32> {
            self.calls.push((token, sampler_vocab));
            if matches!(self.failure, Failure::BeforeFeed) {
                return Err(EngError::Backend {
                    operation: "override",
                    message: "failed before the feed".to_string(),
                });
            }
            self.fed += 1;
            if matches!(self.failure, Failure::AfterFeed) {
                return Err(EngError::Backend {
                    operation: "override",
                    message: "failed after the feed".to_string(),
                });
            }
            Ok(self.token)
        }

        fn fed(&self) -> usize {
            self.fed
        }

        fn reset(&mut self) -> Result<()> {
            self.fed = 0;
            Ok(())
        }
    }

    /// An `Override` that returns `token` or fails as `failure` says, and a session that holds the
    /// prompt `[1, 2, 3]`: two positions are fed and the token 3 is pending.
    fn prefilled_override(token: u32, failure: Failure) -> (Override, DecodeSession) {
        let mut step = Override {
            token,
            failure,
            fed: 0,
            logits_calls: 0,
            calls: Vec::new(),
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        (step, session)
    }

    // The override returns the token 6, where the counting `Fake` would give 4. The session records
    // 6 and keeps it pending; the hook gets the pending token 3 and the sampler vocabulary; the
    // default `logits` is not called; and the job's sampler is not touched (its next 16 draws
    // equal those of a fresh sampler with the same seed).
    //
    // Mutation check: in `decode`, replace the `step.next_token(...)` call by `step.logits(pending)`
    // followed by `generation.sampler.sample(..)`. The override is then bypassed, `logits` runs
    // and fails, and the test fails.
    #[test]
    fn an_overridden_next_token_supplies_the_token_without_logits_or_the_sampler() {
        let (mut step, mut session) = prefilled_override(6, Failure::Never);
        let settings = SamplingParams::new(1.0, 1.0, 0).unwrap();
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let mut job = GenerationState::with_sampler(
            IncrementalDecoder::new(&tokenizer),
            Sampler::new(settings, 9),
        );
        let batch = session
            .decode(&mut step, &mut job, &limits(&EOS_NONE))
            .unwrap();
        assert_eq!(batch.tokens, vec![6], "batch tokens");
        assert_eq!(session.history(), [1, 2, 3, 6], "history");
        assert_eq!(session.pending(), Some(6), "pending token");
        assert_eq!(step.calls, vec![(3, VOCAB)], "next_token calls");
        assert_eq!(step.logits_calls, 0, "logits calls");
        let row = [0.0_f32; 8];
        let mut fresh = Sampler::new(settings, 9);
        for draw in 0..16 {
            assert_eq!(
                job.sampler.sample(&row),
                fresh.sample(&row),
                "draw {draw}: the sampler was used"
            );
        }
    }

    // The default hook with a stepper whose `OPERATION` is "plain": its `logits` returns an empty
    // row, which is narrower than the sampler vocabulary 8, so the error carries the label of the
    // stepper, not a fixed text of the session. The `Fake` tests above pin the same error for the
    // label "fake".
    //
    // Mutation check: in the default body of `next_token`, replace `Self::OPERATION` by "fake".
    // The label is then "fake" instead of "plain" and the test fails.
    #[test]
    fn the_default_next_token_labels_a_narrow_row_with_the_operation_of_the_stepper() {
        let mut step = Plain(Vec::new());
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let result = session.decode(&mut step, &mut generation(), &limits(&EOS_NONE));
        assert_eq!(
            result,
            Err(EngError::Backend {
                operation: "plain",
                message: "the logits are narrower than the sampler vocabulary".to_string(),
            })
        );
        assert_eq!(session.pending(), None, "pending token");
    }

    // After the model fed the token and the row was narrower than the sampler vocabulary, the
    // token is gone: today's code clears `pending` after `logits` and before the narrowing. The
    // history keeps the prompt, and the model fed the token (three positions).
    //
    // Mutation check: in `decode`, delete the `self.pending = None;` inside the `Err` arm. The
    // pending token 3 then survives the error and the test fails.
    #[test]
    fn a_narrow_row_consumes_the_pending_token() {
        let mut step = Fake {
            width: VOCAB - 1,
            ..Fake::default()
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let result = session.decode(&mut step, &mut generation(), &limits(&EOS_NONE));
        assert_eq!(result, Err(narrow_logits_error()));
        assert_eq!(step.fed, vec![1, 2, 3], "the model fed the token");
        assert_eq!(session.history(), [1, 2, 3], "history");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "finished");
    }

    // A sampler vocabulary of 0 hands the sampler an empty row, which the sampler refuses with a
    // `Backend` error of the operation "sample". The model fed the token before, so the token is
    // gone, exactly as after a narrow row.
    //
    // Mutation check: in `decode`, delete the `self.pending = None;` inside the `Err` arm. The
    // pending token 3 then survives the error and the test fails.
    #[test]
    fn a_sampler_failure_consumes_the_pending_token() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let empty = Limits {
            eos: &EOS_NONE,
            sampler_vocab: 0,
            context_limit: LIMIT,
        };
        let result = session.decode(&mut step, &mut generation(), &empty);
        assert!(
            matches!(
                &result,
                Err(EngError::Backend {
                    operation: "sample",
                    ..
                })
            ),
            "{result:?}"
        );
        assert_eq!(step.fed, vec![1, 2, 3], "the model fed the token");
        assert_eq!(session.history(), [1, 2, 3], "history");
        assert_eq!(session.pending(), None, "pending token");
    }

    // An override that fails before it feeds the token leaves the token pending, as a failing
    // `logits` does (`a_failed_step_leaves_the_tokens_and_the_pending_token_unchanged`). One that
    // fails after the feed consumes it. Both leave the history at the prompt.
    //
    // Mutation check: in `decode`, replace the `if step.fed() != fed_before` condition of the `Err`
    // arm by `true`. The before-feed case then loses its pending token and the test fails.
    #[test]
    fn an_override_that_fails_keeps_the_token_pending_only_when_it_did_not_feed_it() {
        let (mut step, mut session) = prefilled_override(6, Failure::BeforeFeed);
        let result = session.decode(&mut step, &mut generation(), &limits(&EOS_NONE));
        assert!(
            matches!(result, Err(EngError::Backend { .. })),
            "{result:?}"
        );
        assert_eq!(session.pending(), Some(3), "pending token before the feed");
        assert_eq!(session.history(), [1, 2, 3], "history before the feed");
        let (mut step, mut session) = prefilled_override(6, Failure::AfterFeed);
        let result = session.decode(&mut step, &mut generation(), &limits(&EOS_NONE));
        assert!(
            matches!(result, Err(EngError::Backend { .. })),
            "{result:?}"
        );
        assert_eq!(session.pending(), None, "pending token after the feed");
        assert_eq!(session.history(), [1, 2, 3], "history after the feed");
        assert_eq!(step.logits_calls, 0, "logits calls");
    }

    #[test]
    fn a_token_that_the_text_decoder_rejects_resets_the_session() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        // The cut tokenizer knows the ids 0 to 4. The model draws 4 and then 5.
        let mut job = GenerationState::new(IncrementalDecoder::new(&tokenizer_with_vocab(5)));
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let first = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(first.map(|b| b.tokens), Ok(vec![4]), "token 4 decodes");
        let failed = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert!(
            matches!(&failed, Err(EngError::Checkpoint(_))),
            "{failed:?}"
        );
        assert_eq!(step.resets, 1, "model resets");
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "the session is reset, not finished");
    }

    #[test]
    fn a_failed_decoder_tail_resets_the_session() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        let rewriting = Tokenizer::from_bytes(REWRITING_TOKENIZER_JSON.as_bytes()).unwrap();
        let mut decoder = IncrementalDecoder::new(&rewriting);
        assert_eq!(decoder.push(0).unwrap(), "a");
        assert_eq!(decoder.push(1).unwrap(), "");
        // A limit of zero ends the job in `end` before any step, and `finish` then fails.
        let mut job = GenerationState::new(decoder).with_max_tokens(0);
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let failed = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert!(
            matches!(&failed, Err(EngError::Checkpoint(m)) if m.contains("prefix")),
            "{failed:?}"
        );
        assert_eq!(step.resets, 1, "model resets");
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.pending(), None, "pending token");
        assert!(!session.is_finished(), "the session is reset, not finished");
    }

    #[test]
    fn the_decoder_tail_joins_the_text_of_the_last_batch() {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        // The split tokenizer holds the id 0 as half of a UTF-8 sequence. The model draws 0 after 7.
        let split = Tokenizer::from_bytes(SPLIT_TOKENIZER_JSON.as_bytes()).unwrap();
        let mut job = GenerationState::new(IncrementalDecoder::new(&split)).with_max_tokens(1);
        session.prefill(&mut step, &[1, 2, 7], LIMIT).unwrap();
        let result = session.decode(&mut step, &mut job, &limits(&EOS_NONE));
        assert_eq!(
            result,
            Ok(DecodeBatch {
                tokens: vec![0],
                text: "\u{fffd}".to_string(),
                finish: Some(DecodeFinish::Length),
            })
        );
        assert!(session.is_finished(), "finished");
    }

    /// A scripted stepper for the tests that pin what a job must not do and what a finish must
    /// carry: it hands out its scripted tokens in order and records every draw and every feed.
    /// It has no logits row, because `next_token` is overridden.
    #[derive(Default)]
    struct Scripted {
        /// The tokens fed, in call order.
        fed: Vec<u32>,
        resets: usize,
        /// The tokens handed out by `next_token`, in call order.
        drawn: Vec<u32>,
        tokens: Vec<u32>,
    }

    impl TokenStepper for Scripted {
        const OPERATION: &'static str = "scripted";

        fn feed(&mut self, token: u32) -> Result<()> {
            self.fed.push(token);
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
            panic!("the scripted stepper draws through next_token")
        }

        fn next_token(
            &mut self,
            _token: u32,
            _sampler: &mut Sampler,
            _sampler_vocab: usize,
        ) -> Result<u32> {
            let token = self.tokens[self.drawn.len()];
            self.drawn.push(token);
            Ok(token)
        }

        fn fed(&self) -> usize {
            self.fed.len()
        }

        fn reset(&mut self) -> Result<()> {
            self.fed.clear();
            self.resets += 1;
            Ok(())
        }
    }

    // Mutation check: in `prepare_decode`, drop the cancellation test. A cancelled job then
    // samples, and this test fails on `drawn`.
    #[test]
    fn a_cancelled_job_neither_samples_nor_feeds() {
        let mut step = Scripted {
            tokens: vec![4, 5],
            ..Default::default()
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let mut job = generation().with_max_tokens(4);
        job.cancel.store(true, Ordering::SeqCst);
        let batch = session
            .decode(&mut step, &mut job, &limits(&EOS_NONE))
            .unwrap();
        assert!(step.drawn.is_empty(), "a cancelled job must not sample");
        assert_eq!(step.resets, 1, "the session is reset");
        assert!(
            step.fed.is_empty(),
            "the reset cleared the prompt and nothing was fed after it"
        );
        assert_eq!(batch.finish, Some(DecodeFinish::Cancelled));
        assert!(batch.tokens.is_empty());
        assert!(batch.text.is_empty());
        assert!(session.history().is_empty());
        assert_eq!(session.pending(), None);
        assert!(!session.is_finished());
        assert_eq!(job.remaining_tokens(), Some(4));
    }

    // Mutation check: in `prepare_decode`, drop the `before_step` test. A job with no tokens left
    // then samples, and this test fails on `drawn`.
    #[test]
    fn a_zero_budget_job_neither_samples_nor_feeds() {
        let mut step = Scripted {
            tokens: vec![4],
            ..Default::default()
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let fed = step.fed.clone();
        let mut job = generation().with_max_tokens(0);
        let batch = session
            .decode(&mut step, &mut job, &limits(&EOS_NONE))
            .unwrap();
        assert!(step.drawn.is_empty(), "a zero-budget job must not sample");
        assert_eq!(step.fed, fed, "a zero-budget job must not feed");
        assert_eq!(batch.finish, Some(DecodeFinish::Length));
        assert!(batch.tokens.is_empty());
        assert_eq!(session.history(), [1, 2, 3]);
        assert!(session.is_finished());
        assert_eq!(job.remaining_tokens(), Some(0));
    }

    // Mutation check: in `end`, drop the `decoder.finish()` tail. The buffered half of the
    // character is then lost, and this test fails on the batch text.
    #[test]
    fn an_eos_token_flushes_the_buffered_tail() {
        let split = Tokenizer::from_bytes(SPLIT_TOKENIZER_JSON.as_bytes()).unwrap();
        let mut job = GenerationState::new(IncrementalDecoder::new(&split)).with_max_tokens(4);
        // Id 0 is the first byte of a two-byte character: nothing is text until it completes.
        assert_eq!(job.decoder.push(0).expect("half a character"), "");
        let mut step = Scripted {
            tokens: vec![4],
            ..Default::default()
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let fed = step.fed.clone();
        let batch = session.decode(&mut step, &mut job, &limits(&[4])).unwrap();
        assert_eq!(
            batch.text, "\u{fffd}",
            "the buffered half is flushed as the replacement character"
        );
        assert_eq!(batch.finish, Some(DecodeFinish::Stop));
        assert_eq!(batch.tokens, vec![4], "the EOS token is in the batch");
        assert_eq!(step.drawn, vec![4]);
        assert_eq!(step.fed, fed, "the EOS token is not fed");
        assert_eq!(job.decoder.finish().expect("already flushed"), "");
        assert_eq!(job.remaining_tokens(), Some(4), "EOS does not count");
        assert!(session.is_finished());
    }

    // Mutation check: in `end`, drop the `decoder.finish()` tail. The buffered half of the
    // character is then lost, and this test fails on the batch text.
    #[test]
    fn a_length_finish_flushes_the_buffered_tail() {
        let split = Tokenizer::from_bytes(SPLIT_TOKENIZER_JSON.as_bytes()).unwrap();
        let mut job = GenerationState::new(IncrementalDecoder::new(&split)).with_max_tokens(1);
        // Id 0 is the first byte of a two-byte character, and it is the only token the job draws.
        let mut step = Scripted {
            tokens: vec![0],
            ..Default::default()
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut step, &[1, 2, 3], LIMIT).unwrap();
        let fed = step.fed.clone();
        let batch = session
            .decode(&mut step, &mut job, &limits(&EOS_NONE))
            .unwrap();
        assert_eq!(
            batch.text, "\u{fffd}",
            "the half character the last token drew is flushed as the replacement character"
        );
        assert_eq!(batch.finish, Some(DecodeFinish::Length));
        assert_eq!(batch.tokens, vec![0]);
        assert_eq!(step.drawn, vec![0]);
        assert_eq!(step.fed, fed, "the scripted stepper consumes nothing");
        assert_eq!(session.history(), [1, 2, 3, 0]);
        assert_eq!(session.pending(), Some(0), "the drawn token is held");
        assert_eq!(job.decoder.finish().expect("already flushed"), "");
        assert_eq!(job.remaining_tokens(), Some(0));
        assert!(session.is_finished());
    }

    /// The prefix store of the tests: the snapshot is the list of tokens that the fake has fed,
    /// and the numeric path is a small number.
    type Slot = PrefixStore<Vec<u32>, u8>;

    fn store(roots: usize, entries: usize) -> Slot {
        PrefixStore::with_limits(StoreLimits { roots, entries })
    }

    /// A state that arrives from another tier is stored under the room rules of a save, except
    /// that the recent-longer protection does not hold against it: with one slot, an unrelated
    /// resident entry makes room for it, longer or shorter, in either kind.
    #[test]
    fn a_loaded_state_takes_the_place_of_an_unrelated_resident_entry() {
        for protected in [false, true] {
            let mut slot = store(0, 1).with_blocks_per_lineage();
            if protected {
                slot = slot.with_recent_longer_protection();
            }
            let resident: Vec<u32> = (0..80).collect();
            let loaded: Vec<u32> = (100..150).collect();
            assert_eq!(
                slot.save_loaded(&resident, 79, 1u8, SaveKind::Tip, vec![1]),
                Ok(true)
            );
            assert_eq!(
                slot.save_loaded(&loaded, 149, 1u8, SaveKind::Tip, vec![2]),
                Ok(true),
                "protected {protected}"
            );
            assert_eq!(slot.keys(), vec![(50, false)]);
            assert_eq!(
                slot.save_loaded(&resident, 79, 1u8, SaveKind::Periodic, vec![3]),
                Ok(true)
            );
            assert_eq!(slot.keys(), vec![(80, false)]);
        }
    }

    /// Saves the tokens that `step` has fed as a tip.
    fn save(
        session: &DecodeSession,
        slot: &mut Slot,
        step: &Fake,
        key: &[u32],
        path: u8,
    ) -> Result<bool> {
        save_as(session, slot, step, key, path, SaveKind::Tip)
    }

    /// Saves the tokens that `step` has fed as `kind`.
    fn save_as(
        session: &DecodeSession,
        slot: &mut Slot,
        step: &Fake,
        key: &[u32],
        path: u8,
        kind: SaveKind,
    ) -> Result<bool> {
        session.save_prefix(slot, key, path, step.fed(), kind, || Ok(step.fed.clone()))
    }

    /// Gives the saved tokens back to `step`.
    fn restore(
        session: &mut DecodeSession,
        slot: &mut Slot,
        step: &mut Fake,
        prompt: &[u32],
        path: u8,
    ) -> Result<usize> {
        session.restore_prefix(slot, prompt, path, |fed| {
            step.fed.clone_from(fed);
            Ok(())
        })
    }

    /// A session whose prompt `tokens` is prefilled in one chunk.
    fn held(tokens: &[u32]) -> (Fake, DecodeSession) {
        let mut step = Fake::new();
        let mut session = DecodeSession::default();
        session.prefill(&mut step, tokens, LIMIT).unwrap();
        (step, session)
    }

    #[test]
    fn retain_path_keeps_one_generation_and_drops_the_rest() {
        let tokens: Vec<u32> = (0..9_000).collect();
        let mut slot = store(1, 3);
        // Path 1: a root and a tip. Path 2: a tip of the same lineage shape.
        let (step, session) = held(&tokens[..4_000]);
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &tokens[..4_000],
                1,
                SaveKind::Root
            ),
            Ok(true)
        );
        let (step, session) = held(&tokens[..5_000]);
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &tokens[..5_000],
                1,
                SaveKind::Tip
            ),
            Ok(true)
        );
        let (step, session) = held(&tokens[..6_000]);
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &tokens[..6_000],
                2,
                SaveKind::Tip
            ),
            Ok(true)
        );

        slot.retain_path(&1);

        // Path 1 still restores (both its entries), path 2 is gone: its prompt now falls
        // through to path 1's shorter cut.
        let (mut step, mut session) = held(&tokens[..7_000]);
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &tokens[..7_000], 1),
            Ok(5_000)
        );
        let (mut step, mut session) = held(&tokens[..7_000]);
        session.reset(&mut step).unwrap();
        // Path 2 is gone entirely: the restore walk matches the path exactly, so a
        // foreign path never adopts another path's cut.
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &tokens[..7_000], 2),
            Ok(0)
        );
    }

    #[test]
    fn drop_above_keeps_the_boundary_entry_and_drops_only_longer_keys() {
        let tokens: Vec<u32> = (0..9_000).collect();
        let mut slot = store(0, 3);
        for (len, kind) in [
            (3_000, SaveKind::Block),
            (5_000, SaveKind::Tip),
            (7_000, SaveKind::Tip),
        ] {
            let (step, session) = held(&tokens[..len]);
            assert_eq!(
                save_as(&session, &mut slot, &step, &tokens[..len], 1, kind),
                Ok(true)
            );
        }

        slot.drop_above(5_000);

        // A prompt that once restored the 7_000 cut now falls to exactly the 5_000 boundary
        // entry (kept: its key equals the boundary), and the 3_000 cut below it also stays.
        let (mut step, mut session) = held(&tokens[..8_000]);
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &tokens[..8_000], 1),
            Ok(5_000)
        );
        slot.drop_above(3_000);
        let (mut step, mut session) = held(&tokens[..8_000]);
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &tokens[..8_000], 1),
            Ok(3_000)
        );
    }

    #[test]
    fn a_budgeted_tip_preserves_the_other_conversation_and_frees_its_ancestor_before_copy() {
        use std::rc::Rc;

        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        });
        let a = [1, 2, 3, 4];
        let b = [5, 6];
        let old = Rc::new(());
        let ancestor = Rc::downgrade(&old);
        store
            .save(&b, 6, 1, SaveKind::Tip, &mut || Ok((3_u64, Rc::new(()))))
            .unwrap();
        store
            .save(&a[..3], 3, 1, SaveKind::Tip, &mut || {
                Ok((2, Rc::clone(&old)))
            })
            .unwrap();
        drop(old);

        let size = |s: &(u64, Rc<()>)| s.0;
        let mut row = DecodeSession::default();
        assert_eq!(
            row.restore_prefix(&mut store, &a, 1, |_| Ok(())).unwrap(),
            3
        );
        row.prefill(&mut Fake::new(), &a[3..], LIMIT).unwrap();
        let save_tip =
            |store: &mut PrefixStore<_, _>, incoming, snapshot: &mut dyn FnMut() -> _| {
                row.save_prefix_budgeted(
                    store,
                    &a,
                    1,
                    a.len() - 1,
                    SaveKind::Tip,
                    SnapshotBudget {
                        limit: 5,
                        incoming,
                        size: &size,
                    },
                    snapshot,
                )
            };

        // Even retiring A would leave only two bytes beside B.
        assert!(!save_tip(&mut store, 3, &mut || panic!("over-budget read-back")).unwrap());
        assert!(ancestor.upgrade().is_some());
        assert_eq!(store.save_side_totals().room_removals, 0);
        assert_eq!(store.save_side_totals().restored_replaces, 0);

        assert!(
            save_tip(&mut store, 2, &mut || {
                assert!(
                    ancestor.upgrade().is_none(),
                    "retired bytes still overlap the allocation"
                );
                Ok((2, Rc::new(())))
            })
            .unwrap()
        );
        assert_eq!(store.save_side_totals().restored_replaces, 1);
        assert_eq!(store.save_side_totals().room_removals, 0);
        assert_eq!(
            row.restore_prefix(&mut store, &[5, 6, 7], 1, |_| Ok(()))
                .unwrap(),
            b.len()
        );
        assert_eq!(
            row.restore_prefix(&mut store, &[1, 2, 3, 4, 5], 1, |_| Ok(()))
                .unwrap(),
            a.len()
        );
    }

    #[test]
    fn a_failed_read_back_after_the_reserve_counts_the_spend_as_a_drop() {
        use std::rc::Rc;

        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        });
        let a = [1, 2, 3, 4];
        let b = [5, 6];
        let old = Rc::new(());
        let ancestor = Rc::downgrade(&old);
        store
            .save(&b, 6, 1, SaveKind::Tip, &mut || Ok((3_u64, Rc::new(()))))
            .unwrap();
        store
            .save(&a[..3], 3, 1, SaveKind::Tip, &mut || {
                Ok((2, Rc::clone(&old)))
            })
            .unwrap();
        drop(old);

        let size = |s: &(u64, Rc<()>)| s.0;
        let mut row = DecodeSession::default();
        assert_eq!(
            row.restore_prefix(&mut store, &a, 1, |_| Ok(())).unwrap(),
            3
        );
        row.prefill(&mut Fake::new(), &a[3..], LIMIT).unwrap();
        // incoming 2 spends the ancestor's 2 bytes to fit beside B's 3 (limit 5);
        // the read-back then fails after the spend.
        let failed = row
            .save_prefix_budgeted(
                &mut store,
                &a,
                1,
                a.len() - 1,
                SaveKind::Tip,
                SnapshotBudget {
                    limit: 5,
                    incoming: 2,
                    size: &size,
                },
                || Err(EngError::Checkpoint("read-back failed".to_string())),
            )
            .unwrap_err();
        assert!(matches!(failed, EngError::Checkpoint(_)), "{failed:?}");
        // The spend counts as a plain drop; no replacement is recorded.
        assert_eq!(store.save_side_totals().room_removals, 1);
        assert_eq!(store.save_side_totals().restored_replaces, 0);
        // The ancestor is gone and nothing dangles beside B.
        assert!(ancestor.upgrade().is_none());
        assert_eq!(store.snapshots().count(), 1);
        // The next restore of A's lineage is a cold prefill: nothing matches.
        assert_eq!(
            row.restore_prefix(&mut store, &a, 1, |_| Ok(())).unwrap(),
            0
        );
    }

    #[test]
    fn budgeted_tip_reclaims_periodic_checkpoint_before_live_admission_check() {
        use std::cell::Cell;
        use std::rc::Rc;

        // Reproduces the Xavier SM72 16K scenario:
        // - Live spare above OS floor is 181 MB while a 219 MB periodic/block checkpoint sits in
        //   the store (total reclaimable host budget = 219 + 181 = 400 MB).
        // - Incoming 16K Tip requires 233 MB (> 181 MB immediate spare, <= 400 MB after reclaim).
        const MB: u64 = 1024 * 1024;
        let spare = Rc::new(Cell::new(181 * MB));
        struct Tracked {
            bytes: u64,
            spare: Rc<Cell<u64>>,
        }
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.spare.set(self.spare.get() + self.bytes);
            }
        }

        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 6,
        });
        let p_12k: Vec<u32> = (1..=12).collect();
        let p_16k: Vec<u32> = (1..=16).collect();
        // Seed the 219 MB Block checkpoint (as saved at 12K during a cold 16K prefill).
        store
            .save(&p_12k, 12, 1, SaveKind::Block, &mut || {
                Ok(Tracked {
                    bytes: 219 * MB,
                    spare: Rc::clone(&spare),
                })
            })
            .unwrap();
        assert_eq!(spare.get(), 181 * MB);

        let mut row = DecodeSession::default();
        row.prefill(&mut Fake::new(), &p_16k, LIMIT).unwrap();
        let held_bytes: u64 = store.snapshots().map(|s| s.bytes).sum();
        let live_budget = held_bytes + spare.get();
        assert_eq!(live_budget, 400 * MB);

        let size = |s: &Tracked| s.bytes;
        let saved = row
            .save_prefix_budgeted(
                &mut store,
                &p_16k,
                1,
                p_16k.len() - 1,
                SaveKind::Tip,
                SnapshotBudget {
                    limit: live_budget,
                    incoming: 233 * MB,
                    size: &size,
                },
                || {
                    // Live OS reserve admission runs AFTER PrefixStore reclaims the 219 MB Block:
                    if 233 * MB > spare.get() {
                        return Err(EngError::MemoryPlan("below OS reserve floor".into()));
                    }
                    spare.set(spare.get() - 233 * MB);
                    Ok(Tracked {
                        bytes: 233 * MB,
                        spare: Rc::clone(&spare),
                    })
                },
            )
            .unwrap();

        assert!(saved, "16K Tip must succeed after reclaiming 219 MB Block");
        assert_eq!(spare.get(), (400 - 233) * MB);
        assert_eq!(store.save_side_totals().room_removals, 1);
        // Repeated 16K prompt now restores the saved Tip instead of cold prefill.
        let mut repeat = Vec::from(p_16k.as_slice());
        repeat.push(99);
        let mut repeat_row = DecodeSession::default();
        assert_eq!(
            repeat_row
                .restore_prefix(&mut store, &repeat, 1, |_| Ok(()))
                .unwrap(),
            p_16k.len()
        );
    }

    #[test]
    fn budgeted_tip_refuses_cleanly_when_reclaimable_memory_is_still_insufficient() {
        const MB: u64 = 1024 * 1024;
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 6,
        });
        let p_4k: Vec<u32> = (1..=4).collect();
        let p_16k: Vec<u32> = (1..=16).collect();
        // Only 40 MB held + 181 MB live spare = 221 MB < 233 MB incoming: genuinely unrecoverable.
        store
            .save(&p_4k, 4, 1, SaveKind::Periodic, &mut || Ok(40 * MB))
            .unwrap();

        let mut row = DecodeSession::default();
        row.prefill(&mut Fake::new(), &p_16k, LIMIT).unwrap();
        let size = |s: &u64| *s;
        let saved = row
            .save_prefix_budgeted(
                &mut store,
                &p_16k,
                1,
                p_16k.len() - 1,
                SaveKind::Tip,
                SnapshotBudget {
                    limit: (40 + 181) * MB,
                    incoming: 233 * MB,
                    size: &size,
                },
                || panic!("unrecoverable shortage must refuse before snapshot export"),
            )
            .unwrap();

        assert!(!saved);
        assert_eq!(store.save_side_totals().save_refusals, 1);
        assert_eq!(store.save_side_totals().room_removals, 0);
        // Existing 40 MB periodic checkpoint was NOT needlessly evicted on refusal.
        assert_eq!(store.snapshots().count(), 1);
    }

    #[test]
    fn budgeted_tip_handles_live_memory_drop_inside_admission_without_breaching_floor() {
        const MB: u64 = 1024 * 1024;
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 6,
        });
        let p_12k: Vec<u32> = (1..=12).collect();
        let p_16k: Vec<u32> = (1..=16).collect();
        store
            .save(&p_12k, 12, 1, SaveKind::Block, &mut || Ok(219 * MB))
            .unwrap();

        let mut row = DecodeSession::default();
        row.prefill(&mut Fake::new(), &p_16k, LIMIT).unwrap();
        let size = |s: &u64| *s;
        // Budget initially looked sufficient (400 >= 233), so Block@12k is reclaimed, then another
        // process grabs RAM and live `keep::admit` refuses with `EngError::MemoryPlan`.
        let saved = row
            .save_prefix_budgeted(
                &mut store,
                &p_16k,
                1,
                p_16k.len() - 1,
                SaveKind::Tip,
                SnapshotBudget {
                    limit: 400 * MB,
                    incoming: 233 * MB,
                    size: &size,
                },
                || Err(EngError::MemoryPlan("concurrent host memory drop".into())),
            )
            .unwrap();

        assert!(!saved);
        assert_eq!(store.save_side_totals().save_refusals, 1);
        assert_eq!(store.save_side_totals().room_removals, 1);
        assert_eq!(store.snapshots().count(), 0);
    }

    /// A budgeted Tip of `incoming` bytes for the prompt `[1, 2, 3, 4]`: its snapshot holds
    /// `incoming` bytes.
    fn save_tip(store: &mut PrefixStore<u64, u8>, limit: u64, incoming: u64) -> bool {
        let mut row = DecodeSession::default();
        row.prefill(&mut Fake::new(), &[1, 2, 3, 4], LIMIT).unwrap();
        row.save_prefix_budgeted(
            store,
            &[1, 2, 3, 4],
            1,
            3,
            SaveKind::Tip,
            SnapshotBudget {
                limit,
                incoming,
                size: &|bytes| *bytes,
            },
            || Ok(incoming),
        )
        .unwrap()
    }

    /// A store of six entries whose snapshots are plain byte counts.
    fn byte_store(roots: usize) -> PrefixStore<u64, u8> {
        PrefixStore::with_limits(StoreLimits { roots, entries: 6 })
    }

    #[test]
    fn a_budgeted_tip_never_retires_another_conversations_tip_for_its_bytes() {
        const MB: u64 = 1024 * 1024;
        let mut store = byte_store(0);
        let p_other: Vec<u32> = (20..=30).collect();
        store
            .save(&p_other, 0, 1, SaveKind::Tip, &mut || Ok(219 * MB))
            .unwrap();

        // The Xavier figures: 233 MB fit the 400 MB budget only if the 219 MB Tip goes.
        assert!(!save_tip(&mut store, 400 * MB, 233 * MB));
        assert_eq!(store.keys(), vec![(11, false)]);
        let totals = store.save_side_totals();
        assert_eq!((totals.save_refusals, totals.room_removals), (1, 0));
        // The other conversation restores its warm Tip whole.
        let mut repeat = Vec::from(p_other.as_slice());
        repeat.push(99);
        let mut other = DecodeSession::default();
        assert_eq!(
            other
                .restore_prefix(&mut store, &repeat, 1, |_| Ok(()))
                .unwrap(),
            p_other.len()
        );
    }

    #[test]
    fn a_budgeted_tip_never_retires_a_recently_saved_longer_entry_for_its_bytes() {
        let mut store = byte_store(0).with_recent_longer_protection();
        for (key, bytes) in [(&[8][..], 10_u64), (&[9, 10, 11, 12, 13, 14][..], 60)] {
            store
                .save(key, 0, 1, SaveKind::Periodic, &mut || Ok(bytes))
                .unwrap();
        }

        // Saved within the previous request, the longer entry is protected: the 10 bytes of the
        // other one cannot fund 50 beside its 60.
        store.begin_request();
        assert!(!save_tip(&mut store, 60, 50));
        assert_eq!(store.keys(), vec![(1, false), (6, false)]);
        // Two requests later it is unprotected: both entries go.
        store.begin_request();
        assert!(save_tip(&mut store, 60, 50));
        assert_eq!(store.keys(), vec![(4, false)]);
        assert_eq!(store.save_side_totals().room_removals, 2);
    }

    #[test]
    fn a_budgeted_tip_refuses_before_any_removal_across_several_entries() {
        let mut store = byte_store(0);
        for (key, kind, bytes) in [
            (&[11, 12, 13][..], SaveKind::Tip, 60_u64),
            (&[8][..], SaveKind::Periodic, 20),
            (&[9][..], SaveKind::Periodic, 30),
            (&[10][..], SaveKind::Periodic, 40),
        ] {
            store.save(key, 0, 1, kind, &mut || Ok(bytes)).unwrap();
        }

        // The Tip is never a candidate, and the three checkpoints cannot fund 100 beside its
        // 60: refused before any removal.
        assert!(!save_tip(&mut store, 150, 100));
        assert_eq!(
            store.keys(),
            vec![(3, false), (1, false), (1, false), (1, false)]
        );
        let totals = store.save_side_totals();
        assert_eq!((totals.save_refusals, totals.room_removals), (1, 0));
        // 45 fits beside the Tip and the youngest checkpoint once the oldest two go.
        assert!(save_tip(&mut store, 150, 45));
        assert_eq!(store.keys(), vec![(3, false), (1, false), (4, false)]);
        assert_eq!(store.save_side_totals().room_removals, 2);
    }

    #[test]
    fn a_budgeted_tip_never_spends_a_root_for_its_bytes() {
        let mut store = byte_store(1);
        for (key, kind, bytes) in [
            (&[7][..], SaveKind::Root, 100_u64),
            (&[8][..], SaveKind::Periodic, 10),
        ] {
            store.save(key, 0, 1, kind, &mut || Ok(bytes)).unwrap();
        }

        // The root alone overflows the budget: the checkpoint is not spent for a save that
        // cannot fit beside it.
        assert!(!save_tip(&mut store, 100, 50));
        assert_eq!(store.keys(), vec![(1, true), (1, false)]);
        let totals = store.save_side_totals();
        assert_eq!((totals.save_refusals, totals.room_removals), (1, 0));
    }

    #[test]
    fn denied_block_periodic_and_root_replacements_keep_both_conversations() {
        for kind in [SaveKind::Block, SaveKind::Periodic, SaveKind::Root] {
            let mut store = PrefixStore::with_limits(StoreLimits {
                roots: 1,
                entries: 2,
            });
            for (key, save_kind, bytes) in [([1, 1], kind, 4_u64), ([2, 2], SaveKind::Tip, 5)] {
                assert!(
                    store
                        .save(&key, key[1], 7, save_kind, &mut || Ok(bytes))
                        .unwrap()
                );
            }
            for (incoming, fits) in [(6, false), (5, true)] {
                let budget = SnapshotBudget {
                    limit: 10,
                    incoming,
                    size: &|bytes| *bytes,
                };
                let saved = store
                    .save_charged(&[3; 3], 3, 7, kind, Some(budget), &mut || {
                        assert!(fits, "denied save attempted a snapshot");
                        Ok(incoming)
                    })
                    .unwrap();
                assert_eq!(saved, fits);
                let totals = store.save_side_totals();
                assert_eq!(totals.save_refusals, 1);
                assert_eq!(
                    totals.block_rolls,
                    u64::from(fits && kind == SaveKind::Block)
                );
                assert_eq!(
                    totals.room_removals,
                    u64::from(fits && kind != SaveKind::Block)
                );
                // Touch the independent tip second so relative LRU order is preserved.
                for (id, bytes) in [(if fits { 3 } else { 1 }, if fits { 5 } else { 4 }), (2, 5)] {
                    let depth = if id == 3 { 3 } else { 2 };
                    let mut session = DecodeSession::default();
                    let restored = session
                        .restore_prefix(&mut store, &vec![id; depth + 1], 7, |saved| {
                            assert_eq!(*saved, bytes);
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(restored, depth, "lost checkpoint in {kind:?}");
                    assert_eq!(session.history(), &vec![id; depth]);
                }
            }
        }
    }

    #[test]
    fn a_budget_refusal_keeps_the_entries_the_save_would_have_evicted() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 2,
        });
        slot.save(&[1], 1, 1, SaveKind::Block, &mut || Ok(4_u64))
            .unwrap();
        slot.save(&[2], 2, 3, SaveKind::Block, &mut || Ok(4))
            .unwrap();
        // incoming 9, limit 10: even after rolling the same-path block
        // (4 bytes), the surviving block (4 bytes) leaves the save unable
        // to fit, so the rolled block must survive the refusal.
        let budget = SnapshotBudget {
            limit: 10,
            incoming: 9,
            size: &|bytes| *bytes,
        };
        assert!(
            !slot
                .save_charged(&[3], 3, 1, SaveKind::Block, Some(budget), &mut || {
                    panic!("a refused save must not read back")
                })
                .unwrap()
        );
        assert_eq!(
            slot.snapshots().count(),
            2,
            "the rolled block must survive the refusal"
        );
        // The other-path replace suffers the same loss: an entry with the
        // same key under another path is removed before the byte refusal.
        let budget = SnapshotBudget {
            limit: 10,
            incoming: 9,
            size: &|bytes| *bytes,
        };
        assert!(
            !slot
                .save_charged(&[1], 1, 2, SaveKind::Periodic, Some(budget), &mut || {
                    panic!("a refused save must not read back")
                })
                .unwrap()
        );
        assert_eq!(
            slot.snapshots().count(),
            2,
            "the replaced entry must survive the refusal"
        );
        assert_eq!(slot.save_side_totals().save_refusals, 2);
    }

    #[test]
    fn a_budget_refusal_of_a_block_root_or_periodic_save_takes_no_snapshot() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 1,
        });
        slot.save(&[1], 1, 1, SaveKind::Root, &mut || Ok(6_u64))
            .unwrap();
        slot.save(&[2], 2, 1, SaveKind::Root, &mut || Ok(6))
            .unwrap();
        slot.save(&[3], 3, 1, SaveKind::Periodic, &mut || Ok(4))
            .unwrap();
        // incoming 6 with 12+ bytes of roots beside the entry: every non-tip
        // kind must refuse at the budget gate, before any read-back.
        for kind in [SaveKind::Block, SaveKind::Periodic] {
            let budget = SnapshotBudget {
                limit: 10,
                incoming: 6,
                size: &|bytes| *bytes,
            };
            let saved = slot
                .save_charged(&[4], 4, 1, kind, Some(budget), &mut || {
                    panic!("a refused {kind:?} save must not read back")
                })
                .unwrap();
            assert!(!saved, "{kind:?}");
        }
        let budget = SnapshotBudget {
            limit: 10,
            incoming: 6,
            size: &|bytes| *bytes,
        };
        assert!(
            !slot
                .save_charged(&[5], 5, 1, SaveKind::Root, Some(budget), &mut || {
                    panic!("a refused Root save must not read back")
                })
                .unwrap()
        );
        assert_eq!(slot.snapshots().count(), 3);
        assert_eq!(slot.roots_len(), 2);
        assert_eq!(slot.entries_len(), 1);
        assert_eq!(slot.save_side_totals().save_refusals, 3);
    }

    #[test]
    fn a_denied_new_tip_keeps_both_restorable_checkpoints() {
        let tokens: Vec<u32> = (0..9_000).collect();
        let mut slot = store(0, 2);
        for len in [3_000, 5_000] {
            let (step, session) = held(&tokens[..len]);
            assert_eq!(
                save(&session, &mut slot, &step, &tokens[..len], 1),
                Ok(true)
            );
        }
        let incoming = vec![2; 7_000];
        let (step, session) = held(&incoming);
        let mut took_snapshot = false;
        let refused = session
            .save_prefix_budgeted(
                &mut slot,
                &incoming,
                1,
                step.fed(),
                SaveKind::Tip,
                SnapshotBudget {
                    limit: 10_000,
                    incoming: 6_999,
                    size: &|fed: &Vec<u32>| fed.len() as u64,
                },
                || {
                    took_snapshot = true;
                    Ok(step.fed.clone())
                },
            )
            .unwrap();
        assert!(!refused, "the refusing charge answers false");
        assert!(!took_snapshot, "no snapshot was taken");
        assert_eq!(
            slot.save_side_totals().save_refusals,
            1,
            "one refusal counted"
        );
        assert_eq!(
            slot.save_side_totals().room_removals,
            0,
            "a refused new tip must not consume a checkpoint"
        );
        let (mut step, mut session) = held(&tokens[..4_000]);
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &tokens[..4_000], 1),
            Ok(3_000)
        );
        let (mut step, mut session) = held(&tokens[..8_000]);
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &tokens[..8_000], 1),
            Ok(5_000)
        );
        // Once the replacement fits beside the surviving 4,999-byte entry, spend just
        // the ordinary LRU victim and publish the new tip.
        let (step, session) = held(&incoming);
        assert!(
            session
                .save_prefix_budgeted(
                    &mut slot,
                    &incoming,
                    1,
                    step.fed(),
                    SaveKind::Tip,
                    SnapshotBudget {
                        limit: 11_998,
                        incoming: 6_999,
                        size: &|fed: &Vec<u32>| fed.len() as u64
                    },
                    || Ok(step.fed.clone()),
                )
                .unwrap()
        );
        assert_eq!(slot.keys(), [(5_000, false), (7_000, false)]);
        assert_eq!(slot.save_side_totals().room_removals, 1);
    }

    #[test]
    fn a_root_save_replaces_the_same_key_root_of_another_path() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 1,
        });
        slot.save(&[1], 1, 1, SaveKind::Root, &mut || Ok(4_u64))
            .unwrap();
        slot.save(&[2], 2, 1, SaveKind::Root, &mut || Ok(4))
            .unwrap();
        // The roots list is full, but the same-key root of the other path is
        // the replacement, so the save fits with no capacity victim.
        assert!(
            slot.save(&[1], 1, 2, SaveKind::Root, &mut || Ok(5))
                .unwrap()
        );
        assert_eq!(slot.roots_len(), 2);
        let totals = slot.save_side_totals();
        assert_eq!(totals.room_removals, 0);
        assert_eq!(totals.save_refusals, 0);
        // The other-path root is gone; the untouched root survives.
        assert_eq!(slot.snapshots().copied().collect::<Vec<_>>(), vec![4, 5]);
    }

    #[test]
    fn a_victim_only_cut_removes_exactly_one_entry() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 1,
            entries: 1,
        });
        slot.save(&[3], 3, 1, SaveKind::Periodic, &mut || Ok(4_u64))
            .unwrap();
        // No same-key entry anywhere: the single cut is the capacity victim.
        assert!(
            slot.save(&[4], 4, 1, SaveKind::Periodic, &mut || Ok(5))
                .unwrap()
        );
        assert_eq!(slot.entries_len(), 1);
        assert_eq!(slot.snapshots().copied().collect::<Vec<_>>(), vec![5]);
        assert_eq!(slot.save_side_totals().room_removals, 1);
        assert_eq!(slot.save_side_totals().block_rolls, 0);
    }

    #[test]
    fn a_combined_cut_removes_the_same_key_entry_and_one_victim() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 1,
            entries: 1,
        });
        slot.save(&[1], 1, 1, SaveKind::Periodic, &mut || Ok(4_u64))
            .unwrap();
        slot.save(&[2], 2, 1, SaveKind::Root, &mut || Ok(4))
            .unwrap();
        // The roots list is full with no same-key entry, so its cut needs a
        // capacity victim; the same-key Periodic entry sits in the LRU list
        // and is replaced in the same plan - two cut sources, one save.
        assert!(
            slot.save(&[1], 1, 2, SaveKind::Root, &mut || Ok(6))
                .unwrap()
        );
        assert_eq!(slot.roots_len(), 1);
        assert_eq!(slot.entries_len(), 0);
        assert_eq!(slot.snapshots().copied().collect::<Vec<_>>(), vec![6]);
        let totals = slot.save_side_totals();
        assert_eq!(totals.room_removals, 1);
        assert_eq!(totals.block_rolls, 0);
    }

    #[test]
    fn an_exact_fit_replacement_retires_only_the_selected_entry() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 1,
            entries: 2,
        });
        slot.save(&[1], 1, 1, SaveKind::Periodic, &mut || Ok(4_u64))
            .unwrap();
        // The list is not full: replacing the same-key entry of the other
        // path retires exactly that entry, with no victim and no refusal.
        assert!(
            slot.save(&[1], 1, 2, SaveKind::Periodic, &mut || Ok(5))
                .unwrap()
        );
        assert_eq!(slot.entries_len(), 1);
        assert_eq!(slot.snapshots().copied().collect::<Vec<_>>(), vec![5]);
        let totals = slot.save_side_totals();
        assert_eq!(totals.room_removals, 0);
        assert_eq!(totals.save_refusals, 0);
    }

    #[test]
    fn a_successful_charged_save_reports_exact_room_counters() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 2,
        });
        slot.save(&[1], 1, 1, SaveKind::Block, &mut || Ok(4_u64))
            .unwrap();
        slot.save(&[2], 2, 3, SaveKind::Block, &mut || Ok(4))
            .unwrap();
        // incoming 5 beside the surviving 4 fits the limit: the same-path
        // block rolls, the other survives, no victim, no refusal.
        let budget = SnapshotBudget {
            limit: 10,
            incoming: 5,
            size: &|bytes| *bytes,
        };
        assert!(
            slot.save_charged(&[3], 3, 1, SaveKind::Block, Some(budget), &mut || Ok(5))
                .unwrap()
        );
        assert_eq!(slot.snapshots().copied().collect::<Vec<_>>(), vec![4, 5]);
        let totals = slot.save_side_totals();
        assert_eq!(totals.block_rolls, 1);
        assert_eq!(totals.room_removals, 0);
        assert_eq!(totals.save_refusals, 0);
    }

    #[test]
    fn a_budgeted_tip_counts_a_different_path_replacement_once() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 1,
            entries: 1,
        });
        slot.save(&[1], 1, 1, SaveKind::Root, &mut || Ok(6_u64))
            .unwrap();
        slot.save(&[2], 2, 1, SaveKind::Tip, &mut || Ok(4)).unwrap();
        for (incoming, fits) in [(5, false), (4, true)] {
            let budget = SnapshotBudget {
                limit: 10,
                incoming,
                size: &|bytes| *bytes,
            };
            let saved = slot
                .save_charged(&[2], 2, 2, SaveKind::Tip, Some(budget), &mut || {
                    assert!(fits, "an over-budget replacement tried to allocate");
                    Ok(incoming)
                })
                .unwrap();
            assert_eq!(saved, fits);
            assert_eq!(slot.roots[0].saved.state, 6);
            assert_eq!(slot.lru[0].saved.path, if fits { 2 } else { 1 });
            assert_eq!(slot.save_side_totals().room_removals, 0);
        }
    }

    #[test]
    fn a_crossing_tip_preserves_its_new_block_only_when_protection_is_enabled() {
        let tokens: Vec<u32> = (0..9_500).collect();
        for protected in [false, true] {
            let mut slot = store(0, 2);
            if protected {
                slot = slot.with_recent_longer_protection();
            }
            for (len, kind) in [(4_096, SaveKind::Block), (5_000, SaveKind::Tip)] {
                let key = &tokens[..len];
                let (step, session) = held(key);
                assert_eq!(save_as(&session, &mut slot, &step, key, 1, kind), Ok(true));
            }
            let (mut step, mut session) = held(&tokens[..5_000]);
            session.reset(&mut step).unwrap();
            assert_eq!(
                restore(&mut session, &mut slot, &mut step, &tokens, 1),
                Ok(5_000)
            );
            session
                .prefill(&mut step, &tokens[5_000..8_192], LIMIT)
                .unwrap();
            assert_eq!(
                save_as(
                    &session,
                    &mut slot,
                    &step,
                    &tokens[..8_192],
                    1,
                    SaveKind::Block
                ),
                Ok(true)
            );
            session.prefill(&mut step, &tokens[8_192..], LIMIT).unwrap();
            assert_eq!(save(&session, &mut slot, &step, &tokens, 1), Ok(true));
            let expected = if protected {
                vec![(8_192, false), (9_500, false)]
            } else {
                vec![(9_500, false)]
            };
            assert_eq!(slot.keys(), expected, "protected={protected}");
            assert_eq!(
                slot.save_side_totals(),
                super::SaveSideTotals {
                    room_removals: if protected { 0 } else { 1 },
                    block_rolls: 1,
                    restored_replaces: 1,
                    ..super::SaveSideTotals::default()
                }
            );
            let mut rewrite = tokens.clone();
            rewrite[8_192] = 42_000;
            session.reset(&mut step).unwrap();
            assert_eq!(
                restore(&mut session, &mut slot, &mut step, &rewrite, 1),
                Ok(if protected { 8_192 } else { 0 }),
                "protected={protected}"
            );
        }
    }

    #[test]
    fn restored_replaces_counts_the_c2_take_tip_of_the_restored_entry_once() {
        let tip = [1, 2, 3];
        let extension = [1, 2, 3, 4];
        let next = [1, 2, 3, 4, 5];
        let mut slot = store(1, 1).with_recent_longer_protection();
        let (mut step, mut session) = held(&tip);
        assert_eq!(save(&session, &mut slot, &step, &tip, 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &extension, 1),
            Ok(3)
        );
        session.prefill(&mut step, &extension[3..], LIMIT).unwrap();
        let expected = super::SaveSideTotals {
            restored_replaces: 1,
            ..super::SaveSideTotals::default()
        };
        assert!(slot.take_tip_if(&extension, &1, |_| true).is_some());
        assert_eq!(slot.save_side_totals(), expected);
        assert_eq!(save(&session, &mut slot, &step, &extension, 1), Ok(true));
        assert_eq!(slot.save_side_totals(), expected);
        // A different restored id distinguishes identity from mere restored-state presence.
        let root = [9, 10];
        let (root_step, root_session) = held(&root);
        assert_eq!(
            save_as(
                &root_session,
                &mut slot,
                &root_step,
                &root,
                1,
                SaveKind::Root
            ),
            Ok(true)
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[9, 10, 11], 1),
            Ok(2)
        );
        assert!(slot.take_tip_if(&next, &1, |_| true).is_some());
        assert_eq!(slot.save_side_totals(), expected);
    }

    #[test]
    fn taking_a_recycled_tip_requires_policy_kind_exact_prefix_path_and_ownership() {
        let key = [1, 2, 3];
        let extension = [1, 2, 3, 4];
        let divergent = [1, 2, 9, 4];
        for (enabled, kind, next, path, eligible, expected) in [
            (true, SaveKind::Tip, &extension[..], 1, true, true),
            (false, SaveKind::Tip, &extension[..], 1, true, false),
            (true, SaveKind::Block, &extension[..], 1, true, false),
            (true, SaveKind::Root, &extension[..], 1, true, false),
            (true, SaveKind::Tip, &key[..], 1, true, false),
            (true, SaveKind::Tip, &divergent[..], 1, true, false),
            (true, SaveKind::Tip, &extension[..], 2, true, false),
            (true, SaveKind::Tip, &extension[..], 1, false, false),
        ] {
            let (step, session) = held(&key);
            let mut slot = store(1, 1);
            if enabled {
                slot = slot.with_recent_longer_protection();
            }
            assert_eq!(save_as(&session, &mut slot, &step, &key, 1, kind), Ok(true));
            let keys = slot.keys();
            let taken = slot.take_tip_if(next, &path, |_| eligible);
            assert_eq!(taken.is_some(), expected);
            if expected {
                assert_eq!(taken, Some(step.fed));
                assert!(slot.keys().is_empty());
            } else {
                assert_eq!(slot.keys(), keys, "a rejected source must stay restorable");
            }
        }
    }

    #[test]
    fn a_prepared_prefix_keeps_the_original_point_after_the_live_session_resets() {
        let prompt = [1, 2, 3, 4, 5, 6];
        let key = &prompt[..4];
        let (mut step, mut session) = held(key);
        let point = step.fed.clone();
        let frozen = session.prepare_prefix_save(key, point.len()).unwrap();
        session.reset(&mut step).unwrap();
        let mut slot = store(0, 1);
        assert!(
            frozen
                .save_prefix(&mut slot, key, 7, point.len(), SaveKind::Tip, || Ok(
                    point.clone()
                ))
                .unwrap()
        );
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &prompt, 7).unwrap(),
            key.len()
        );
        assert_eq!(session.history(), key);
        assert_eq!(step.fed, point);
    }

    #[test]
    fn evictions_spend_dead_tips_before_periodic_anchors() {
        // Two lineages (paths 1 and 2), each with a periodic anchor and a longer tip of
        // the same path. Every TIP here is its branch's only deeper entry, so the tips
        // are tier 0 and go first, oldest first, and the periodic anchors - covered
        // by their tips, tier 1 - wait: a later turn restores exactly a periodic anchor
        // while a tip never matches again.
        //
        // Mutation check: a PURE LRU order drops lineage 1's PERIODIC anchor first - the oldest
        // entry - and the sequence below fails. The tier discriminations this fixture CANNOT make
        // (its periodics are all tier 1, its tips all tier 0, and no key crosses paths) are pinned
        // by a_covered_interior_anchor_spends_before_an_older_anchor_leaf (tier 1 vs tier 2) and
        // a_foreign_deeper_key_of_another_path_does_not_demote_the_anchor (path scoping).
        // One held session per save: a prefix save requires the session's held prompt to
        // BE the key (the pending token is the entry's).
        let (step_a, session_a) = held(&[1, 2]);
        let (step_b, session_b) = held(&[1, 2, 3, 4]);
        let (step_c, session_c) = held(&[2, 2, 2]);
        let (step_d, session_d) = held(&[2, 2, 2, 3, 3]);
        let mut slot = store(0, 4);
        save_as(
            &session_a,
            &mut slot,
            &step_a,
            &[1, 2],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        save(&session_b, &mut slot, &step_b, &[1, 2, 3, 4], 1).unwrap();
        save_as(
            &session_c,
            &mut slot,
            &step_c,
            &[2, 2, 2],
            2,
            SaveKind::Periodic,
        )
        .unwrap();
        save(&session_d, &mut slot, &step_d, &[2, 2, 2, 3, 3], 2).unwrap();
        let lens = |slot: &Slot| slot.keys().iter().map(|key| key.0).collect::<Vec<_>>();
        // No protection: the oldest leaf, lineage 1's tip, goes first. With the tip gone, Dead tips
        // first, oldest first: lineage 1's tip, then lineage 2's tip. Kind is what ranks them: a
        // lineage spends its dead tip before ANY lineage's anchor; a leaf-age order would drop
        // lineage 1's anchor second.
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens(&slot), vec![2, 3, 5]);
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens(&slot), vec![2, 3]);
        // Only now the periodic anchors, oldest first.
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens(&slot), vec![3]);
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens(&slot), Vec::<usize>::new());
        assert!(!slot.evict_lru_one(None));
        drop((
            step_a, session_a, step_b, session_b, step_c, session_c, step_d, session_d,
        ));
    }

    #[test]
    fn a_foreign_deeper_key_of_another_path_does_not_demote_the_anchor() {
        // The two-path discriminator. Path 1 holds a dead tip and - the YOUNGEST entry - an anchor
        // [1,2]; path 2 holds an OLDER anchor [1,2,3] that extends [1,2] across paths. Extension
        // counting is PATH-SCOPED, so [1,2] has no same-path extender: it is its lineage's anchor
        // leaf (tier 2) and - being the youngest of the tier - survives while the older path-2
        // anchor spends. A foreign deeper key must not change what a lineage's own tree owes it.
        //
        // Mutation check: dropping the path comparison in `branches_of` counts the
        // foreign [1,2,3] as an extender, demotes [1,2] to a redundant interior
        // (tier 1), and spends it SECOND: the keys assertion [3] fails - the withdrawn
        // ancestor-first order's exact trap.
        let (step_b, session_b) = held(&[1, 2, 3]);
        let (tip_step, tip) = held(&[5, 5, 9]);
        let (step_a, session_a) = held(&[1, 2]);
        let mut slot = store(0, 3);
        save_as(
            &session_b,
            &mut slot,
            &step_b,
            &[1, 2, 3],
            2,
            SaveKind::Periodic,
        )
        .unwrap();
        save(&tip, &mut slot, &tip_step, &[5, 5, 9], 1).unwrap();
        save_as(
            &session_a,
            &mut slot,
            &step_a,
            &[1, 2],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        // The dead tip first (tier 0).
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens_of(&slot), vec![3, 2]);
        // The older ANCHOR LEAF, not the cross-path-"covered" younger one.
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens_of(&slot), vec![2]);
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens_of(&slot), Vec::<usize>::new());
        drop((step_b, session_b, tip_step, tip, step_a, session_a));
    }

    #[test]
    fn a_covered_interior_anchor_spends_before_an_older_anchor_leaf() {
        // The tier discriminator. Lineage B's anchor [9,9] is saved FIRST - the OLDEST entry - and
        // is its lineage's only entry: an anchor LEAF (tier 2). Lineage A holds a CHAIN {per@3,
        // per@4}, so per@3 is a redundant interior (tier 1: one maximal extender, per@4) and
        // per@4 - with its cover gone after per@3 spends - is A's anchor leaf (tier 2). The real
        // order: per@3 FIRST (tier 1 beats tier 2 even though B is OLDER), then B, then per@4.
        // Distinct lengths keep every step unambiguous.
        //
        // Mutation checks: collapsing tiers 1 and 2 to one age order spends B first
        // (it is the oldest) and the first assertion fails; a pure-LRU order does the
        // same; and after per@3 is gone the recomputed order still ranks B (older)
        // ahead of per@4, so the middle assertion pins tier-2 AGE order too.
        let (b_step, b) = held(&[9, 9]);
        let (per3_step, per3) = held(&[1, 2, 3]);
        let (per4_step, per4) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 3);
        save_as(&b, &mut slot, &b_step, &[9, 9], 1, SaveKind::Periodic).unwrap();
        save_as(
            &per3,
            &mut slot,
            &per3_step,
            &[1, 2, 3],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        save_as(
            &per4,
            &mut slot,
            &per4_step,
            &[1, 2, 3, 4],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        // Tier 1 beats tier 2 regardless of age: A's redundant per@3 goes FIRST,
        // before the OLDER lineage-B anchor.
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens_of(&slot), vec![2, 4], "the interior went first");
        // Tier 2, oldest first: B before A's now-uncovered per@4.
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens_of(&slot), vec![4], "the older anchor leaf went second");
        assert!(slot.evict_lru_one(None));
        assert_eq!(lens_of(&slot), Vec::<usize>::new());
        drop((b_step, b, per3_step, per3, per4_step, per4));
    }

    #[test]
    fn duplicate_maximal_extensions_count_until_a_longer_entry_covers_both() {
        fn victim(keys: &[&[u32]]) -> u64 {
            let mut slot = store(0, keys.len());
            for (id, &key) in keys.iter().enumerate() {
                let path_id = slot.acquire_path_id(&1);
                slot.push_lru(super::Stored {
                    id: id as u64,
                    path_id,
                    kind: SaveKind::Periodic,
                    requests_since_use: 0,
                    saved: super::SavedPrefix {
                        key: std::sync::Arc::from(key),
                        pending: 0,
                        path: 1,
                        tenant: [0u8; 32],
                        tenant_label: None,
                        state: Vec::new(),
                    },
                });
            }
            assert!(slot.evict_lru_one(None));
            (0..keys.len() as u64)
                .find(|&id| slot.lru.iter().all(|entry| entry.id != id))
                .unwrap()
        }
        assert_eq!(victim(&[&[9], &[1], &[1, 2], &[1, 2]]), 0);
        assert_eq!(victim(&[&[9], &[1], &[1, 2], &[1, 2], &[1, 2, 3]]), 1);
        assert_eq!(victim(&[&[9], &[1], &[1, 2, 3], &[1, 2], &[1, 2]]), 1);
    }

    #[test]
    fn the_eviction_order_is_unchanged_on_a_mixed_multi_entry_store() {
        // Same-path store mixing every shape the classifier ranks: a covered
        // chain interior ([1,2] under [1,2,3,4]), leaves ([9], [1,3]) and a
        // branch point ([1] with two incomparable chains). Classification is
        // recomputed on the survivors at every eviction, exactly as the old
        // two-pass code recomputed its extender vectors: after [1,3] is gone,
        // [1] is no longer a branch point — it re-classifies as a chain
        // interior under [1,2,3,4] and dies before the deepest leaf.
        let keys: [&[u32]; 5] = [&[9], &[1], &[1, 2], &[1, 3], &[1, 2, 3, 4]];
        let mut slot = store(0, keys.len());
        for (id, &key) in keys.iter().enumerate() {
            let path_id = slot.acquire_path_id(&1);
            slot.push_lru(super::Stored {
                id: id as u64,
                path_id,
                kind: SaveKind::Periodic,
                requests_since_use: 0,
                saved: super::SavedPrefix {
                    key: std::sync::Arc::from(key),
                    pending: 0,
                    path: 1,
                    tenant: [0u8; 32],
                    tenant_label: None,
                    state: Vec::new(),
                },
            });
        }
        let mut victims = Vec::new();
        loop {
            let before: Vec<u64> = slot.lru.iter().map(|entry| entry.id).collect();
            if !slot.evict_lru_one(None) {
                break;
            }
            let after: Vec<u64> = slot.lru.iter().map(|entry| entry.id).collect();
            if let Some(&id) = before.iter().find(|id| !after.contains(id)) {
                victims.push(id);
            }
        }
        assert_eq!(victims, vec![2, 0, 3, 1, 4]);
    }

    #[test]
    fn an_eviction_protects_the_denied_lineage_not_the_last_restore() {
        // The interleave: lineage A saves its anchor, lineage B saves its own, and B restores - so
        // the store-global `restored` marker names B. A's denial must protect A's anchor, not the
        // marker's: the eviction with `protect` = A's entry drops B's and keeps A's.
        //
        // Mutation check: filtering on the store-global `restored` marker instead of the passed
        // lineage protects B and drops A, so the keys assertion fails; deleting the protect filter
        // entirely spends whichever entry is oldest, which is A's. Distinct lengths: lens==[2]
        // cannot tell A from B.
        let (step, session) = held(&[1, 2]);
        let (mut other_step, mut other) = held(&[2, 2, 2]);
        let mut slot = store(0, 2);
        save_as(&session, &mut slot, &step, &[1, 2], 1, SaveKind::Periodic).unwrap();
        save_as(
            &other,
            &mut slot,
            &other_step,
            &[2, 2, 2],
            2,
            SaveKind::Periodic,
        )
        .unwrap();
        let a_id = slot.lru[0].id;
        let b_id = slot.lru[1].id;
        // B restores: the entry moves to the MRU end and the store marker names B.
        assert_eq!(
            restore(&mut other, &mut slot, &mut other_step, &[2, 2, 2, 9], 2).unwrap(),
            3
        );
        assert_eq!(slot.restored, Some(b_id));
        assert_ne!(slot.restored, Some(a_id));
        // A's denial, protecting its own anchor: B's entry goes, and the marker it held
        // is cleared rather than left dangling.
        assert!(slot.evict_lru_one(Some(a_id)));
        let lens = |slot: &Slot| slot.keys().iter().map(|key| key.0).collect::<Vec<_>>();
        // B's 3-token anchor went: the surviving length names A unambiguously.
        assert_eq!(lens(&slot), vec![2]);
        let survivor = slot.lru[0].id;
        assert_eq!(survivor, a_id);
        assert_ne!(survivor, b_id);
        assert_eq!(slot.restored, None);
        drop((step, session, other_step, other));
    }

    #[test]
    fn a_protected_entry_is_the_last_resort_victim() {
        // One entry, and it is the denied job's own anchor: the eviction takes it - the
        // pre-incremental semantics at the limit - and clears the restored marker.
        let (mut step, mut session) = held(&[1, 2]);
        let mut slot = store(0, 1);
        save_as(&session, &mut slot, &step, &[1, 2], 1, SaveKind::Periodic).unwrap();
        let id = slot.lru[0].id;
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 9], 1).unwrap(),
            2
        );
        assert!(slot.evict_lru_one(Some(id)));
        assert_eq!(lens_of(&slot), Vec::<usize>::new());
        assert_eq!(slot.restored, None);
        assert!(!slot.evict_lru_one(Some(id)));
    }

    fn lens_of(slot: &Slot) -> Vec<usize> {
        slot.keys().iter().map(|key| key.0).collect()
    }

    #[test]
    fn save_side_totals_count_duplicate_uses_and_block_rolls() {
        use super::SaveSideTotals;

        // The two save-side counters the sched pins leave at zero: a repeated same-key save of
        // the same kind and path counts one duplicate use (a use, not a second snapshot), and a
        // Block cut that a later Block of the same path extends rolls the stored cut away (the
        // rolling lineage cut).
        let mut slot = store(0, 6);
        let path = 7u8;
        let a = vec![2u32; 8];
        let mut b = a.clone();
        b.extend_from_slice(&[9, 9]);

        let (step, session) = held(&a);
        assert!(save_as(&session, &mut slot, &step, &a, path, SaveKind::Block).unwrap());
        assert!(save_as(&session, &mut slot, &step, &a, path, SaveKind::Block).unwrap());
        assert_eq!(
            slot.save_side_totals(),
            SaveSideTotals {
                duplicate_uses: 1,
                ..SaveSideTotals::default()
            },
            "the repeated key is a use, not a second snapshot"
        );

        let (step_b, session_b) = held(&b);
        assert!(save_as(&session_b, &mut slot, &step_b, &b, path, SaveKind::Block).unwrap());
        assert_eq!(
            slot.save_side_totals(),
            SaveSideTotals {
                duplicate_uses: 1,
                block_rolls: 1,
                ..SaveSideTotals::default()
            },
            "the extending Block rolls the stored cut"
        );
        assert_eq!(
            slot.keys(),
            vec![(b.len(), false)],
            "only the rolled-in cut stays"
        );
    }

    #[test]
    fn a_root_promotion_that_spends_an_unrelated_root_counts_a_room_removal() {
        use super::SaveSideTotals;

        // Promoting an LRU entry to a full root set drops the least recently used other root. That
        // lost root is room churn exactly like the room loop's spends, so it must count - not hide
        // behind the duplicate-use counter.
        let mut slot = store(1, 1);
        let (step_a, session_a) = held(&[2, 2, 2, 2]);
        assert!(
            save_as(
                &session_a,
                &mut slot,
                &step_a,
                &[2, 2, 2, 2],
                1,
                SaveKind::Root
            )
            .unwrap()
        );
        let (step_b, session_b) = held(&[3, 3, 3, 3]);
        assert!(
            save_as(
                &session_b,
                &mut slot,
                &step_b,
                &[3, 3, 3, 3],
                1,
                SaveKind::Tip
            )
            .unwrap()
        );
        // The same key saved as a Root promotes the tip; the root set is full, so the
        // promotion spends A's root.
        assert!(
            save_as(
                &session_b,
                &mut slot,
                &step_b,
                &[3, 3, 3, 3],
                1,
                SaveKind::Root
            )
            .unwrap()
        );
        assert_eq!(
            slot.save_side_totals(),
            SaveSideTotals {
                duplicate_uses: 1,
                room_removals: 1,
                ..SaveSideTotals::default()
            },
            "the promotion's victim root is a room removal, not an invisible loss"
        );
    }

    #[test]
    fn a_restored_prefix_continues_like_a_full_prefill() {
        let prompt = [1, 2, 3, 4, 5, 6];
        let (mut whole, mut full) = held(&prompt);
        let (mut step, mut session) = held(&prompt[..4]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &prompt[..4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        let covered = restore(&mut session, &mut slot, &mut step, &prompt, 1).unwrap();
        assert_eq!(covered, 4, "covered tokens");
        assert_eq!(session.history(), &prompt[..4], "restored history");
        assert_eq!(session.prompt_len(), 4, "restored prompt length");
        assert_eq!(session.pending(), Some(4), "restored pending token");
        assert!(!session.is_finished(), "finished");
        assert_eq!(step.fed, vec![1, 2, 3], "fed tokens after the restore");
        session.prefill(&mut step, &prompt[4..], LIMIT).unwrap();
        assert_eq!(
            step.fed, whole.fed,
            "fed tokens after the rest of the prompt"
        );
        assert_eq!(session.history(), full.history(), "history");
        assert_eq!(session.prompt_len(), 6, "prompt length");
        assert_eq!(session.pending(), Some(6), "pending token");
        let reused = decode_all(
            &mut session,
            &mut step,
            &mut generation(),
            &limits(&EOS_NONE),
        );
        let fresh = decode_all(&mut full, &mut whole, &mut generation(), &limits(&EOS_NONE));
        assert_eq!(
            tokens_of(&reused.batches),
            tokens_of(&fresh.batches),
            "tokens"
        );
    }

    #[test]
    fn a_restore_replaces_a_finished_session() {
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3], 1), Ok(true));
        let mut ended = generation().with_max_tokens(0);
        let batch = session
            .decode(&mut step, &mut ended, &limits(&EOS_NONE))
            .unwrap();
        assert_eq!(batch.finish, Some(DecodeFinish::Length), "finish");
        assert!(session.is_finished(), "the job ended");
        let covered = restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 9], 1).unwrap();
        assert_eq!(covered, 3, "covered tokens");
        assert!(!session.is_finished(), "a restored session is not finished");
        assert_eq!(session.pending(), Some(3), "pending token");
    }

    /// Asserts that a save is rejected as `BadRequest`, that the snapshot closure did not run, and
    /// that the entry of key length 3 is still stored.
    fn assert_save_rejected(
        session: &DecodeSession,
        step: &Fake,
        slot: &mut Slot,
        key: &[u32],
        what: &str,
    ) {
        let ran = std::cell::Cell::new(false);
        let result = session.save_prefix(slot, key, 1, step.fed(), SaveKind::Tip, || {
            ran.set(true);
            Ok(Vec::new())
        });
        assert!(
            matches!(result, Err(EngError::BadRequest(_))),
            "{what}: {result:?}"
        );
        assert!(!ran.get(), "{what}: the snapshot ran");
        assert_eq!(slot.key_len(), Some(3), "{what}: the earlier entry");
    }

    #[test]
    fn live_budget_refusal_preserves_warm_state_and_duplicate_uses_skip_admission() {
        let a = [1, 2, 3];
        let b = [4, 5, 6];
        let (mut step, mut session) = held(&a);
        let mut slot = store(1, 1);
        assert!(save(&session, &mut slot, &step, &a, 1).unwrap());
        let (other, incoming) = held(&b);
        for kind in [
            SaveKind::Root,
            SaveKind::Periodic,
            SaveKind::Block,
            SaveKind::Tip,
        ] {
            assert!(
                !incoming
                    .save_prefix_if(
                        &mut slot,
                        &b,
                        1,
                        other.fed(),
                        kind,
                        Some(&|| Ok(false)),
                        || panic!("denied copy")
                    )
                    .unwrap()
            );
        }
        assert!(
            !session
                .save_prefix_if(
                    &mut slot,
                    &a,
                    2,
                    step.fed(),
                    SaveKind::Tip,
                    Some(&|| Ok(false)),
                    || panic!("denied path replacement")
                )
                .unwrap()
        );
        assert_eq!(slot.save_refusals, 5);
        assert!(
            session
                .save_prefix_if(
                    &mut slot,
                    &a,
                    1,
                    step.fed(),
                    SaveKind::Tip,
                    Some(&|| panic!("duplicate probe")),
                    || panic!("duplicate copy")
                )
                .unwrap()
        );
        assert!(matches!(
            session.save_prefix_if(
                &mut slot,
                &b,
                1,
                step.fed(),
                SaveKind::Tip,
                Some(&|| panic!("invalid probe")),
                || panic!("invalid copy")
            ),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 9], 1).unwrap(),
            a.len()
        );
    }

    #[test]
    fn a_save_needs_a_pending_token_and_the_held_prompt() {
        let empty = DecodeSession::default();
        let mut none = Slot::default();
        let early = empty.save_prefix(&mut none, &[], 1, 0, SaveKind::Tip, || Ok(Vec::new()));
        assert!(matches!(early, Err(EngError::BadRequest(_))), "{early:?}");
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3], 1), Ok(true));
        assert_save_rejected(&session, &step, &mut slot, &[1, 2], "a shorter key");
        assert_save_rejected(&session, &step, &mut slot, &[1, 2, 9], "a divergent key");
        assert_save_rejected(&session, &step, &mut slot, &[1, 2, 3, 4], "a longer key");
        session.prefill(&mut step, &[4], LIMIT).unwrap();
        assert_save_rejected(&session, &step, &mut slot, &[1, 2, 3], "a stale key");
        // A decoded token joins the history but not the held prompt, so even the full history
        // is rejected: only a prefill produces an entry.
        session
            .decode(&mut step, &mut generation(), &limits(&EOS_NONE))
            .unwrap();
        let history = session.history().to_vec();
        assert_eq!(history.len(), 5, "history after one decoded token");
        assert_save_rejected(
            &session,
            &step,
            &mut slot,
            &history,
            "a key with a decoded token",
        );
    }

    #[test]
    fn a_finished_session_cannot_be_saved() {
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        let mut ended = generation().with_max_tokens(0);
        session
            .decode(&mut step, &mut ended, &limits(&EOS_NONE))
            .unwrap();
        assert!(session.is_finished(), "the job ended");
        // The history still equals the key, so only the finish flag rejects the save.
        let result = save(&session, &mut slot, &step, &[1, 2, 3], 1);
        assert!(matches!(result, Err(EngError::BadRequest(_))), "{result:?}");
        assert_eq!(slot.key_len(), None, "no entry");
    }

    #[test]
    fn a_model_that_is_not_at_the_position_of_the_key_cannot_be_saved() {
        // The session holds the key [1, 2, 3], so the model must have fed 2 positions.
        for (name, fed) in [("a model ahead of the key", 3), ("a model behind it", 1)] {
            let (mut step, session) = held(&[1, 2, 3]);
            step.fed.resize(fed, 9);
            let mut slot = Slot::default();
            let ran = std::cell::Cell::new(false);
            let result =
                session.save_prefix(&mut slot, &[1, 2, 3], 1, step.fed(), SaveKind::Tip, || {
                    ran.set(true);
                    Ok(Vec::new())
                });
            assert!(
                matches!(result, Err(EngError::BadRequest(_))),
                "{name}: {result:?}"
            );
            assert!(!ran.get(), "{name}: the snapshot ran");
            assert_eq!(slot.key_len(), None, "{name}: no entry");
        }
    }

    #[test]
    fn a_save_after_a_failed_prefill_is_refused_and_creates_no_entry() {
        // `fail_feed_on` 3 fails on the first row, the pending token, so the model stays at 2
        // positions. 5 fails on the third row, after two rows reached the model.
        for (name, fail_on) in [("the first row fails", 3), ("a later row fails", 5)] {
            let (mut step, mut session) = held(&[1, 2, 3]);
            step.fail_feed_on = Some(fail_on);
            let failed = session.prefill(&mut step, &[4, 5, 6], LIMIT);
            assert!(failed.is_err(), "{name}: the prefill must fail");
            assert_eq!(session.history(), [1, 2, 3], "{name}: history");
            let mut slot = Slot::default();
            let result = save(&session, &mut slot, &step, &[1, 2, 3], 1);
            assert!(
                matches!(result, Err(EngError::BadRequest(_))),
                "{name}: {result:?}"
            );
            assert_eq!(slot.key_len(), None, "{name}: no entry");
        }
    }

    #[test]
    fn a_saved_prefix_restores_again_for_every_job_that_extends_it() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        for job in 1..=3 {
            session.reset(&mut step).unwrap();
            let covered = restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1);
            assert_eq!(covered, Ok(4), "job {job}: covered tokens");
            assert_eq!(session.history(), [1, 2, 3, 4], "job {job}: history");
            assert_eq!(session.pending(), Some(4), "job {job}: pending token");
            assert_eq!(slot.key_len(), Some(4), "job {job}: the entry stays");
        }
    }

    fn backend_error(message: &str) -> EngError {
        EngError::Backend {
            operation: "fake",
            message: message.to_string(),
        }
    }

    /// A snapshot that counts the copies alive.
    struct Live(std::rc::Rc<std::cell::Cell<usize>>);

    impl Live {
        fn new(count: &std::rc::Rc<std::cell::Cell<usize>>) -> Self {
            count.set(count.get() + 1);
            Self(std::rc::Rc::clone(count))
        }
    }

    impl Drop for Live {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }

    #[test]
    fn a_save_drops_the_earlier_entry_before_it_takes_the_snapshot() {
        let count = std::rc::Rc::new(std::cell::Cell::new(0));
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot: PrefixStore<Live, u8> = PrefixStore::default();
        let first =
            session.save_prefix(&mut slot, &[1, 2, 3], 1, step.fed(), SaveKind::Tip, || {
                Ok(Live::new(&count))
            });
        assert_eq!(first, Ok(true), "first save");
        assert_eq!(count.get(), 1, "one snapshot alive");
        session.prefill(&mut step, &[4, 5], LIMIT).unwrap();
        let alive_during = std::cell::Cell::new(usize::MAX);
        let second = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || {
                alive_during.set(count.get());
                Ok(Live::new(&count))
            },
        );
        assert_eq!(second, Ok(true), "second save");
        assert_eq!(
            alive_during.get(),
            0,
            "snapshots alive when the new one is taken"
        );
        assert_eq!(count.get(), 1, "snapshots alive after the second save");
        assert_eq!(slot.key_len(), Some(5), "the entry holds the new key");
    }

    #[test]
    fn a_denied_snapshot_returns_false_and_leaves_the_slot_empty() {
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3], 1), Ok(true));
        // A save of a new key drops the earlier entry before the snapshot runs, so a denial
        // leaves the store empty (a save of the same key is a touch and takes no snapshot).
        session.prefill(&mut step, &[4, 5], LIMIT).unwrap();
        let denied = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || Err(EngError::MemoryPlan("no room".to_string())),
        );
        assert_eq!(denied, Ok(false), "a denied charge reports false");
        assert_eq!(slot.key_len(), None, "no entry after a denial");
        assert_eq!(
            session.history(),
            [1, 2, 3, 4, 5],
            "the session is unchanged"
        );
    }

    #[test]
    fn a_snapshot_error_other_than_memory_plan_propagates_and_leaves_the_slot_empty() {
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3], 1), Ok(true));
        session.prefill(&mut step, &[4, 5], LIMIT).unwrap();
        let failed = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || Err(backend_error("snapshot failed")),
        );
        assert_eq!(failed, Err(backend_error("snapshot failed")), "the error");
        assert_eq!(slot.key_len(), None, "no entry after a failure");
    }

    #[test]
    fn a_prompt_that_does_not_extend_the_key_restores_nothing() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        let cases: [(&str, &[u32]); 3] = [
            ("equal prompt", &[1, 2, 3, 4]),
            ("shorter prompt", &[1, 2, 3]),
            ("divergent prompt", &[1, 2, 9, 4, 5]),
        ];
        for (name, prompt) in cases {
            let ran = std::cell::Cell::new(false);
            let covered = session.restore_prefix(&mut slot, prompt, 1, |_| {
                ran.set(true);
                Ok(())
            });
            assert_eq!(covered, Ok(0), "{name}: covered tokens");
            assert!(!ran.get(), "{name}: the model state was restored");
            assert!(session.history().is_empty(), "{name}: history");
            assert_eq!(session.pending(), None, "{name}: pending token");
            assert_eq!(slot.key_len(), Some(4), "{name}: a miss keeps the entry");
        }
    }

    #[test]
    fn an_empty_slot_restores_nothing() {
        let mut session = DecodeSession::default();
        let mut slot = Slot::default();
        let covered = session.restore_prefix(&mut slot, &[1, 2], 1, |_| {
            panic!("the model state must not be restored")
        });
        assert_eq!(covered, Ok(0));
    }

    #[test]
    fn a_saved_prefix_restores_only_under_the_numeric_path_that_built_it() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        let other = restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 2);
        assert_eq!(other, Ok(0), "covered tokens under another path");
        assert!(session.history().is_empty(), "history");
        assert_eq!(slot.key_len(), Some(4), "the entry stays for its own path");
        let same = restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1);
        assert_eq!(same, Ok(4), "covered tokens under the same path");
    }

    /// The replay that gates this behaviour: with one model loaded (one constant
    /// identity component), the identity-tagged key saves, hits and misses exactly
    /// as the plain numeric key did — the tag changes nothing live. The same
    /// three-phase sequence (save, restore under the saving path, restore under
    /// another path) runs against both key kinds and the outcomes compare phase
    /// by phase.
    #[test]
    fn a_constant_identity_tag_replays_the_plain_paths_outcomes() {
        fn replay<P: Clone + PartialEq>(path: P, other: P) -> Vec<(bool, usize)> {
            let (mut step, mut session) = held(&[1, 2, 3, 4]);
            let mut slot = PrefixStore::<Vec<u32>, P>::with_limits(StoreLimits {
                roots: 0,
                entries: 2,
            });
            let saved = session
                .save_prefix(
                    &mut slot,
                    &[1, 2, 3, 4],
                    path.clone(),
                    step.fed(),
                    SaveKind::Tip,
                    || Ok(step.fed.clone()),
                )
                .unwrap();
            session.reset(&mut step).unwrap();
            let hit = session
                .restore_prefix(&mut slot, &[1, 2, 3, 4, 5], path, |fed| {
                    step.fed.clone_from(fed);
                    Ok(())
                })
                .unwrap();
            session.reset(&mut step).unwrap();
            let miss = session
                .restore_prefix(&mut slot, &[1, 2, 3, 4, 5], other, |fed| {
                    step.fed.clone_from(fed);
                    Ok(())
                })
                .unwrap();
            vec![(saved, 0), (false, hit), (false, miss)]
        }
        let plain = replay(1u8, 2u8);
        let load = PrefixIdentity::default();
        let tagged = replay((1u8, load.clone()), (2u8, load));
        assert_eq!(plain, tagged, "the identity tag changed a live outcome");
        assert_eq!(plain[1].1, 4, "the same-path restore covers the key");
        assert_eq!(plain[2].1, 0, "the other-path restore misses");
    }

    /// The persisted-store rule the tag exists for: an entry saved under one load's
    /// identity never restores under another load's, even with the numeric path equal.
    #[test]
    fn a_saved_prefix_refuses_another_loads_identity() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let load = PrefixIdentity::default();
        let mut slot = PrefixStore::<Vec<u32>, (u8, PrefixIdentity)>::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        });
        session
            .save_prefix(
                &mut slot,
                &[1, 2, 3, 4],
                (1u8, load.clone()),
                step.fed(),
                SaveKind::Tip,
                || Ok(step.fed.clone()),
            )
            .unwrap();
        session.reset(&mut step).unwrap();
        let foreign = PrefixIdentity {
            weights: "another-load".into(),
            tokenizer: "".into(),
            ..PrefixIdentity::default()
        };
        let miss = session
            .restore_prefix(&mut slot, &[1, 2, 3, 4, 5], (1u8, foreign), |fed| {
                step.fed.clone_from(fed);
                Ok(())
            })
            .unwrap();
        assert_eq!(miss, 0, "covered tokens under another load's identity");
        session.reset(&mut step).unwrap();
        let hit = session
            .restore_prefix(&mut slot, &[1, 2, 3, 4, 5], (1u8, load), |fed| {
                step.fed.clone_from(fed);
                Ok(())
            })
            .unwrap();
        assert_eq!(hit, 4, "covered tokens under the saving load");
    }

    #[test]
    fn a_restore_denied_by_the_memory_plan_drops_the_entry_and_changes_nothing() {
        let (step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        // The worker resets first. This test skips the reset to show that a denial leaves the
        // tokens of the session as they were.
        let denied = session.restore_prefix(&mut slot, &[1, 2, 3, 4, 5], 1, |_| {
            Err(EngError::MemoryPlan("no room".to_string()))
        });
        assert_eq!(denied, Ok(0), "covered tokens");
        assert_eq!(slot.key_len(), None, "the denied restore drops the entry");
        assert_eq!(session.history(), [1, 2, 3, 4], "history");
        assert_eq!(session.pending(), Some(4), "pending token");
    }

    #[test]
    fn an_adoption_denial_evicts_one_victim_and_retries_the_same_candidate() {
        // From a replayed trace: the periodic anchor at 49,152 was the candidate a 90K turn
        // restores, and the adoption MemoryPlan denial dropped it - the entry that would have made
        // the sixth turn a 235 s restore instead of a 410 s re-prefill. The store mirrors the save
        // path's step (d): deny -> evict ONE victim (the candidate itself protected, leaf-first) ->
        // retry the SAME candidate; only a second denial drops it. Here the closure is the budget:
        // it denies ONCE (the pool was one victim short) and succeeds after, and the older
        // spendable leaf of the same path is the victim.
        //
        // Without the retry, the drop happens without any eviction and the restore covers 0 while
        // the anchor is GONE.
        let (old_step, old) = held(&[1, 2]);
        let (tip_step, tip) = held(&[1, 2, 3, 4]);
        let (anchor_step, mut anchor) = held(&[1, 2, 9]);
        let mut slot = store(0, 3);
        save_as(&old, &mut slot, &old_step, &[1, 2], 1, SaveKind::Periodic).unwrap();
        save(&tip, &mut slot, &tip_step, &[1, 2, 3, 4], 1).unwrap();
        save_as(
            &anchor,
            &mut slot,
            &anchor_step,
            &[1, 2, 9],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        let mut denials = 0;
        let covered = anchor.restore_prefix(&mut slot, &[1, 2, 9, 9], 1, |_| {
            denials += 1;
            if denials == 1 {
                Err(EngError::MemoryPlan("one victim short".to_string()))
            } else {
                Ok(())
            }
        });
        assert_eq!(covered, Ok(3), "the retried candidate restores");
        // The eviction spent the kind-order victim - the dead TIP [1,2,3,4], tier 0 -
        // while the retried candidate survives: one victim, exactly.
        assert_eq!(lens_of(&slot), vec![2, 3], "one victim, the dead tip");
        drop((old_step, old, tip_step, tip, anchor_step, anchor));
    }

    #[test]
    fn a_singleton_candidate_denied_adoption_is_dropped_and_counted() {
        // With no other victim, the tier-4 last resort spends the candidate ITSELF. That is the
        // legacy drop-and-next outcome - the anchor died to its own denial - so `restore_drops`
        // must count it; a silent disappearance would report zero drops and misattribute the replay
        // miss.
        let (step, mut session) = held(&[1, 2]);
        let mut slot = store(0, 3);
        save_as(&session, &mut slot, &step, &[1, 2], 1, SaveKind::Periodic).unwrap();
        let mut denials = 0;
        let covered = session.restore_prefix(&mut slot, &[1, 2, 3], 1, |_| {
            denials += 1;
            Err(EngError::MemoryPlan("nothing to free".to_string()))
        });
        assert_eq!(covered, Ok(0), "no candidate survives");
        assert!(slot.key_len().is_none(), "the singleton is gone");
        assert_eq!(slot.restore_drop_count(), 1, "the drop is counted");
        assert_eq!(
            slot.eviction_count(),
            1,
            "spent through the last-resort eviction"
        );
        drop((step, session));
    }

    #[test]
    fn a_persistent_denial_spends_one_victim_then_drops_the_candidate() {
        // Denial -> one victim -> SAME candidate retried -> denied AGAIN
        // -> the legacy drop-and-next: the candidate leaves, the next (shorter)
        // candidate restores, and both counters tell the story. Exactly two adoption
        // attempts on the first candidate, never more.
        let (victim_step, victim) = held(&[5, 6]);
        let (anchor_step, mut anchor) = held(&[1, 2, 9]);
        let (short_step, short) = held(&[1, 2]);
        let mut slot = store(0, 6);
        save(&victim, &mut slot, &victim_step, &[5, 6], 1).unwrap();
        save_as(
            &anchor,
            &mut slot,
            &anchor_step,
            &[1, 2, 9],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        save_as(
            &short,
            &mut slot,
            &short_step,
            &[1, 2],
            1,
            SaveKind::Periodic,
        )
        .unwrap();
        let mut denials = 0;
        let covered = anchor.restore_prefix(&mut slot, &[1, 2, 9, 9], 1, |_| {
            denials += 1;
            if denials <= 2 {
                Err(EngError::MemoryPlan("persistent".to_string()))
            } else {
                Ok(())
            }
        });
        assert_eq!(covered, Ok(2), "the fallback candidate restores");
        assert_eq!(
            denials, 3,
            "two attempts on the candidate, then the fallback"
        );
        assert_eq!(
            lens_of(&slot),
            vec![2],
            "the victim and the dropped candidate are both gone"
        );
        assert_eq!(slot.restore_drop_count(), 1, "the candidate's drop");
        assert_eq!(slot.eviction_count(), 1, "exactly one victim was spent");
        drop((victim_step, victim, anchor_step, anchor, short_step, short));
    }

    #[test]
    fn a_restore_error_other_than_memory_plan_propagates_and_changes_nothing() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        let failed = session.restore_prefix(&mut slot, &[1, 2, 3, 4, 5], 1, |_| {
            Err(backend_error("restore failed"))
        });
        assert_eq!(failed, Err(backend_error("restore failed")), "the error");
        assert!(session.history().is_empty(), "history");
        assert_eq!(session.pending(), None, "pending token");
        assert_eq!(slot.key_len(), Some(4), "the entry stays");
    }

    #[test]
    fn the_longest_stored_key_wins() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(2, 6);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the root of 4 tokens"
        );
        session.prefill(&mut step, &[5, 6, 7, 8], LIMIT).unwrap();
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1,
                SaveKind::Tip
            ),
            Ok(true),
            "the tip of 8 tokens"
        );
        session.reset(&mut step).unwrap();
        let extends_tip = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &extends_tip, 1).unwrap(),
            8,
            "the tip covers 8"
        );
        session.reset(&mut step).unwrap();
        let extends_root = [1, 2, 3, 4, 9, 10, 11];
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &extends_root, 1).unwrap(),
            4,
            "the root covers 4"
        );
        assert_eq!(session.history(), [1, 2, 3, 4], "the root history");
    }

    #[test]
    fn a_second_conversation_with_the_same_system_prompt_restores_the_root() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 6);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true)
        );
        session.prefill(&mut step, &[5, 6, 7, 8], LIMIT).unwrap();
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1,
                SaveKind::Tip
            ),
            Ok(true)
        );
        session.reset(&mut step).unwrap();
        let second = [1, 2, 3, 4, 9, 9, 9, 9, 9];
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &second, 1).unwrap(),
            4,
            "the root covers the system prompt"
        );
        assert_eq!(
            session.pending(),
            Some(4),
            "the pending token is the root's"
        );
    }

    #[test]
    fn the_least_recently_used_entry_is_dropped_first() {
        let mut slot = store(0, 3);
        let (mut step_a, mut a) = held(&[1, 2, 3]);
        let (step_b, b) = held(&[4, 5, 6, 7]);
        let (step_c, c) = held(&[8, 9]);
        assert_eq!(save(&a, &mut slot, &step_a, &[1, 2, 3], 1), Ok(true));
        assert_eq!(save(&b, &mut slot, &step_b, &[4, 5, 6, 7], 1), Ok(true));
        assert_eq!(save(&c, &mut slot, &step_c, &[8, 9], 1), Ok(true));
        assert_eq!(
            slot.keys(),
            vec![(3, false), (4, false), (2, false)],
            "least to most recently used"
        );
        assert_eq!(
            restore(&mut a, &mut slot, &mut step_a, &[1, 2, 3, 4], 1).unwrap(),
            3,
            "the first entry restores"
        );
        assert_eq!(
            slot.keys(),
            vec![(4, false), (2, false), (3, false)],
            "the restore made the first entry the most recently used"
        );
        let (step_d, d) = held(&[3, 3, 3, 3, 3]);
        assert_eq!(save(&d, &mut slot, &step_d, &[3, 3, 3, 3, 3], 1), Ok(true));
        assert_eq!(
            slot.keys(),
            vec![(2, false), (3, false), (5, false)],
            "the second is gone; the first, third, and fourth remain"
        );
    }

    #[test]
    fn a_pinned_root_survives_every_lru_drop() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 2);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the root"
        );
        for last in 5..=9u32 {
            session.prefill(&mut step, &[last], LIMIT).unwrap();
            let key: Vec<u32> = (1..=last).collect();
            assert_eq!(
                save_as(&session, &mut slot, &step, &key, 1, SaveKind::Tip),
                Ok(true),
                "the tip that ends in {last}"
            );
        }
        assert_eq!(slot.roots_len(), 1, "the root survived five tip saves");
        assert_eq!(slot.entries_len(), 2, "only the last two tips remain");
        session.reset(&mut step).unwrap();
        let other = [1, 2, 3, 4, 9, 9, 9];
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &other, 1).unwrap(),
            4,
            "the root still restores"
        );
        assert_eq!(session.history(), [1, 2, 3, 4], "the root history");
    }

    #[test]
    fn a_tip_that_extends_the_restored_entry_replaces_it() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 6);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "the entry restores"
        );
        session.prefill(&mut step, &[5], LIMIT).unwrap();
        assert_eq!(
            save(&session, &mut slot, &step, &[1, 2, 3, 4, 5], 1),
            Ok(true)
        );
        assert_eq!(
            slot.keys(),
            vec![(5, false)],
            "the restored entry is gone; the new key is present"
        );
    }

    #[test]
    fn a_denied_tip_keeps_the_restored_entry() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 6);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "the entry restores"
        );
        session.prefill(&mut step, &[5], LIMIT).unwrap();
        let denied = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || Err(EngError::MemoryPlan("no room".to_string())),
        );
        assert_eq!(denied, Ok(false), "the denied save reports false");
        assert_eq!(
            slot.keys(),
            vec![(4, false)],
            "the restored entry is protected from the denial"
        );
    }

    /// A store with limits `(0, 1)` after a restore: the tip of 4 tokens was saved, a job
    /// restored it for the prompt `[1, 2, 3, 4, 5]`, and the job prefilled the fifth token.
    /// Returns the session and the fake that hold the state of the key `[1, 2, 3, 4, 5]`.
    fn restored_one_entry_store() -> (Fake, DecodeSession, Slot) {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 1);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "the entry restores"
        );
        session.prefill(&mut step, &[5], LIMIT).unwrap();
        (step, session, slot)
    }

    /// With the default limits (no root, one entry) a tip that extends the restored entry replaces
    /// it. This is the normal flow of every worker job.
    ///
    /// Mutation check: removing the last-resort drop of the restored entry in the room step makes
    /// the save return `Ok(false)` and keeps the old key, so both assertions fail.
    #[test]
    fn a_tip_replaces_the_restored_entry_when_it_is_the_only_one() {
        let (step, session, mut slot) = restored_one_entry_store();
        let calls = std::cell::Cell::new(0usize);
        let saved = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || {
                calls.set(calls.get() + 1);
                Ok(step.fed.clone())
            },
        );
        assert_eq!(saved, Ok(true), "the tip is saved");
        assert_eq!(calls.get(), 1, "one snapshot");
        assert_eq!(
            slot.keys(),
            vec![(5, false)],
            "the entry of 4 tokens is gone; the entry of 5 tokens is stored"
        );
    }

    /// The restored entry goes before the snapshot, so a denied snapshot leaves the store empty.
    ///
    /// Mutation check: keeping the restored entry in the room step makes the save return
    /// `Ok(false)` without a snapshot call and leaves one entry, so the call count and the key
    /// list assertions fail.
    #[test]
    fn a_denied_tip_leaves_the_store_empty_when_the_restored_entry_was_the_only_one() {
        let (step, session, mut slot) = restored_one_entry_store();
        let calls = std::cell::Cell::new(0usize);
        let denied = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || {
                calls.set(calls.get() + 1);
                Err(EngError::MemoryPlan("no room".to_string()))
            },
        );
        assert_eq!(denied, Ok(false), "the denied save reports false");
        assert_eq!(calls.get(), 1, "the snapshot ran once");
        assert!(
            slot.keys().is_empty(),
            "the store is empty: {:?}",
            slot.keys()
        );
    }

    /// A store with `(roots, entries)` limits after a restore of an entry of `kind`: a job saved
    /// the key `[1, 2, 3, 4]` as `kind`, a second job restored it for the prompt `[1, 2, 3, 4, 5]`
    /// and prefilled the fifth token, and the job then saves the tip `[1, 2, 3, 4, 5]`. Returns
    /// the result of the tip save, the number of snapshots that the tip save took, and the store.
    fn tip_after_a_restore_of(
        roots: usize,
        entries: usize,
        kind: SaveKind,
    ) -> (Result<bool>, usize, Slot) {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(roots, entries);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, kind),
            Ok(true),
            "the entry of 4 tokens is stored"
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "the entry restores"
        );
        session.prefill(&mut step, &[5], LIMIT).unwrap();
        let calls = std::cell::Cell::new(0usize);
        let saved = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Tip,
            || {
                calls.set(calls.get() + 1);
                Ok(step.fed.clone())
            },
        );
        (saved, calls.get(), slot)
    }

    /// A periodic entry is never dropped by the lineage rule. The tip of 5 tokens extends the
    /// restored periodic entry of 4 tokens, and the list has room for both.
    ///
    /// Mutation check: removing the `Tip` kind test from `drop_restored_ancestor` drops the
    /// periodic entry, so the key list is `[(5, false)]`.
    #[test]
    fn a_restored_periodic_entry_survives_a_tip_that_extends_it() {
        let (saved, calls, slot) = tip_after_a_restore_of(0, 2, SaveKind::Periodic);
        assert_eq!(saved, Ok(true), "the tip is saved");
        assert_eq!(calls, 1, "one snapshot");
        // The restore made the periodic entry the most recently used one; the tip is newer.
        assert_eq!(
            slot.keys(),
            vec![(4, false), (5, false)],
            "the periodic entry of 4 tokens and the tip of 5 tokens"
        );
    }

    /// A full list drops the other entry for the room, the restored periodic entry stays, and the
    /// lineage rule does not take it afterwards.
    ///
    /// Mutation check: removing the `Tip` kind test from `drop_restored_ancestor` drops the
    /// periodic entry after the save, so the key list is `[(4, false)]` without the periodic
    /// entry of 3 tokens.
    #[test]
    fn a_full_list_keeps_a_restored_periodic_entry_and_drops_the_other_entry() {
        let (mut step_a, mut a) = held(&[1, 2, 3]);
        let (step_b, b) = held(&[5, 6, 7, 8, 9]);
        let mut slot = store(0, 2);
        assert_eq!(
            save_as(&a, &mut slot, &step_a, &[1, 2, 3], 1, SaveKind::Periodic),
            Ok(true),
            "the periodic entry A"
        );
        assert_eq!(save(&b, &mut slot, &step_b, &[5, 6, 7, 8, 9], 1), Ok(true));
        a.reset(&mut step_a).unwrap();
        assert_eq!(
            restore(&mut a, &mut slot, &mut step_a, &[1, 2, 3, 4], 1).unwrap(),
            3,
            "A restores"
        );
        a.prefill(&mut step_a, &[4], LIMIT).unwrap();
        assert_eq!(
            save(&a, &mut slot, &step_a, &[1, 2, 3, 4], 1),
            Ok(true),
            "the tip is saved"
        );
        assert_eq!(
            slot.keys(),
            vec![(3, false), (4, false)],
            "B went in the room step; A (3 tokens) stays beside the tip (4 tokens)"
        );
    }

    /// The last resort of clarification 1 drops a restored entry of kind `Tip` only. A restored
    /// periodic entry in a one-entry list is outside the rules of the worker (it emits no
    /// periodic point below two entries); the store keeps the entry and skips the tip save.
    ///
    /// Mutation check: removing the `Tip` kind test from `drop_restored_ancestor` replaces the
    /// periodic entry, so the call count is 1 and the key list is `[(5, false)]`.
    #[test]
    fn the_last_resort_does_not_drop_a_restored_periodic_entry() {
        let (saved, calls, slot) = tip_after_a_restore_of(0, 1, SaveKind::Periodic);
        assert_eq!(saved, Ok(false), "the tip save is skipped");
        assert_eq!(calls, 0, "no snapshot");
        assert_eq!(slot.keys(), vec![(4, false)], "the periodic entry stays");
    }

    /// A restored root survives a tip that extends it: roots are not in the LRU list, so the
    /// lineage rule cannot reach them. The tip takes the one LRU place.
    #[test]
    fn a_restored_root_survives_a_tip_that_extends_it() {
        let (saved, calls, slot) = tip_after_a_restore_of(1, 1, SaveKind::Root);
        assert_eq!(saved, Ok(true), "the tip is saved");
        assert_eq!(calls, 1, "one snapshot");
        assert_eq!(
            slot.keys(),
            vec![(4, true), (5, false)],
            "the root of 4 tokens (roots first) and the tip of 5 tokens"
        );
    }

    /// A restored entry of kind `Tip` is still replaced by a tip that extends it (rule 4), both
    /// with room in the list and as the last resort in a one-entry list.
    ///
    /// Mutation check: making `drop_restored_ancestor` always return `false` leaves the entry of
    /// 4 tokens beside the tip in the first case and skips the save in the second.
    #[test]
    fn a_restored_tip_entry_is_still_replaced_by_a_tip_that_extends_it() {
        let (saved, calls, slot) = tip_after_a_restore_of(0, 2, SaveKind::Tip);
        assert_eq!(saved, Ok(true), "with room: the tip is saved");
        assert_eq!(calls, 1, "with room: one snapshot");
        assert_eq!(
            slot.keys(),
            vec![(5, false)],
            "with room: the old tip is gone"
        );
        let (saved, calls, slot) = tip_after_a_restore_of(0, 1, SaveKind::Tip);
        assert_eq!(saved, Ok(true), "one entry: the tip is saved");
        assert_eq!(calls, 1, "one entry: one snapshot");
        assert_eq!(
            slot.keys(),
            vec![(5, false)],
            "one entry: the old tip is gone"
        );
    }

    /// A store `(0, 2)` whose list holds the restored entry A of 3 tokens at the front (least
    /// recently used) and a second entry B of 5 tokens behind it. The returned session holds the
    /// key `[1, 2, 3, 4]`, which extends A.
    fn restored_entry_at_the_front() -> (Fake, DecodeSession, Slot) {
        let (mut step_a, mut a) = held(&[1, 2, 3]);
        let (step_b, b) = held(&[5, 6, 7, 8, 9]);
        let mut slot = store(0, 2);
        assert_eq!(save(&a, &mut slot, &step_a, &[1, 2, 3], 1), Ok(true));
        assert_eq!(save(&b, &mut slot, &step_b, &[5, 6, 7, 8, 9], 1), Ok(true));
        a.reset(&mut step_a).unwrap();
        assert_eq!(
            restore(&mut a, &mut slot, &mut step_a, &[1, 2, 3, 4], 1).unwrap(),
            3,
            "A restores"
        );
        // The restore made A the most recently used entry. A repeated save of B is a use and
        // moves A to the front.
        assert_eq!(
            save(&b, &mut slot, &step_b, &[5, 6, 7, 8, 9], 1),
            Ok(true),
            "the use of B"
        );
        assert_eq!(
            slot.keys(),
            vec![(3, false), (5, false)],
            "A is at the front"
        );
        a.prefill(&mut step_a, &[4], LIMIT).unwrap();
        (step_a, a, slot)
    }

    /// With a full list the room step drops the entry other than the restored one, the restored
    /// entry stays until the tip is stored, and the lineage rule then drops it.
    ///
    /// Mutation check: replacing the victim lookup of the room step by the first entry drops A
    /// first, so B stays and the final key list is `[(5, false), (4, false)]`.
    #[test]
    fn a_full_list_drops_the_other_entry_and_the_lineage_drops_the_restored_one() {
        let (step, session, mut slot) = restored_entry_at_the_front();
        assert_eq!(
            save(&session, &mut slot, &step, &[1, 2, 3, 4], 1),
            Ok(true),
            "the tip is saved"
        );
        assert_eq!(
            slot.keys(),
            vec![(4, false)],
            "B went in the room step, A went in the lineage step"
        );
    }

    /// With a full list and a denied snapshot the other entry is gone and the restored entry
    /// stays.
    ///
    /// Mutation check: replacing the victim lookup of the room step by the first entry drops A in
    /// the room step and B in the retry, so the final key list is empty.
    #[test]
    fn a_denied_tip_with_a_full_list_keeps_the_restored_entry_and_drops_the_other() {
        let (step, session, mut slot) = restored_entry_at_the_front();
        let denied = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4],
            1,
            step.fed(),
            SaveKind::Tip,
            || Err(EngError::MemoryPlan("no room".to_string())),
        );
        assert_eq!(denied, Ok(false), "the denied save reports false");
        assert_eq!(
            slot.keys(),
            vec![(3, false)],
            "B was the victim; A stays because it was restored"
        );
    }

    /// A root save never drops the root that the job restored. With one root place and that root
    /// restored, the save has no victim and is skipped before the snapshot.
    ///
    /// Mutation check: letting the room step of a root save drop the first root (the restored
    /// one) reaches the snapshot closure, which panics, so the test fails.
    #[test]
    fn a_root_save_never_drops_the_restored_root() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 0);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the root R"
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "R restores"
        );
        session.prefill(&mut step, &[5], LIMIT).unwrap();
        let skipped = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4, 5],
            1,
            step.fed(),
            SaveKind::Root,
            || panic!("a root save without a victim must not run the snapshot"),
        );
        assert_eq!(skipped, Ok(false), "the save is skipped");
        assert_eq!(slot.keys(), vec![(4, true)], "R is still stored");
    }

    /// With two root places the least recently used root other than the restored one is the
    /// victim, even when the restored root is the least recently used one.
    ///
    /// Mutation check: letting the room step of a root save drop the first root drops the
    /// restored root R2 and leaves `[(4, true), (4, true)]`.
    #[test]
    fn a_root_save_drops_the_other_root_when_the_restored_root_is_the_oldest() {
        let (mut step2, mut second) = held(&[5, 6, 7]);
        let (step1, first) = held(&[1, 2, 3, 4]);
        let mut slot = store(2, 0);
        assert_eq!(
            save_as(&second, &mut slot, &step2, &[5, 6, 7], 1, SaveKind::Root),
            Ok(true),
            "R2"
        );
        assert_eq!(
            save_as(&first, &mut slot, &step1, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "R1"
        );
        // The restore of R2 makes it the most recently used root. A repeated save of R1 is a use
        // and puts R2 at the front again.
        second.reset(&mut step2).unwrap();
        assert_eq!(
            restore(&mut second, &mut slot, &mut step2, &[5, 6, 7, 8], 1).unwrap(),
            3,
            "R2 restores"
        );
        assert_eq!(
            save_as(&first, &mut slot, &step1, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the use of R1"
        );
        assert_eq!(
            slot.keys(),
            vec![(3, true), (4, true)],
            "R2 is at the front"
        );
        second.prefill(&mut step2, &[8], LIMIT).unwrap();
        assert_eq!(
            save_as(&second, &mut slot, &step2, &[5, 6, 7, 8], 1, SaveKind::Root),
            Ok(true),
            "the third root"
        );
        assert_eq!(
            slot.keys(),
            vec![(3, true), (4, true)],
            "R1 was the victim; the restored R2 stays"
        );
    }

    /// A root save whose key equals a stored tip promotes that entry to a pinned root without a
    /// new snapshot. The system prompt then survives the LRU drops.
    ///
    /// Mutation check: treating the promotion as a plain use leaves the entry in the LRU list, so
    /// the first key list assertion fails (`[(4, false)]`).
    #[test]
    fn a_root_save_promotes_a_stored_tip_with_the_same_key() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 2);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        let promoted = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4],
            1,
            step.fed(),
            SaveKind::Root,
            || panic!("a promotion must not run the snapshot"),
        );
        assert_eq!(promoted, Ok(true), "the promotion is a use");
        assert_eq!(slot.keys(), vec![(4, true)], "the entry is a root now");
        assert_eq!(slot.entries_len(), 0, "the LRU list is empty");
        // Three further tips: the list holds two, so the third save drops the first tip.
        for key in [&[5u32, 6][..], &[7, 8, 9][..], &[2, 2, 2, 2, 2][..]] {
            let (other_step, other) = held(key);
            assert_eq!(
                save(&other, &mut slot, &other_step, key, 1),
                Ok(true),
                "the tip {key:?}"
            );
        }
        assert_eq!(
            slot.keys(),
            vec![(4, true), (3, false), (5, false)],
            "the root stays; the two newest tips stay"
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 9], 1).unwrap(),
            4,
            "the promoted root restores"
        );
    }

    /// A tip that repeats a stored key is a use, and when it extends the restored entry the lineage
    /// rule still drops that entry.
    ///
    /// Mutation check: returning at the duplicate branch without the lineage drop leaves the
    /// restored entry of 3 tokens in the list, so the key list assertion fails.
    #[test]
    fn a_repeated_tip_that_extends_the_restored_entry_still_drops_it() {
        let (mut step_a, mut a) = held(&[1, 2, 3]);
        let (step_t, tip) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 4);
        assert_eq!(save(&a, &mut slot, &step_a, &[1, 2, 3], 1), Ok(true));
        assert_eq!(save(&tip, &mut slot, &step_t, &[1, 2, 3, 4], 1), Ok(true));
        a.reset(&mut step_a).unwrap();
        assert_eq!(
            restore(&mut a, &mut slot, &mut step_a, &[1, 2, 3, 9], 1).unwrap(),
            3,
            "A restores"
        );
        a.prefill(&mut step_a, &[4], LIMIT).unwrap();
        let repeated = a.save_prefix(
            &mut slot,
            &[1, 2, 3, 4],
            1,
            step_a.fed(),
            SaveKind::Tip,
            || panic!("a repeated tip must not run the snapshot"),
        );
        assert_eq!(repeated, Ok(true), "the repeated tip is a use");
        assert_eq!(
            slot.keys(),
            vec![(4, false)],
            "the restored entry of 3 tokens is gone; the tip stays once"
        );
    }

    /// A prompt equal to a stored tip key restores the longest key that is strictly shorter,
    /// here the root.
    ///
    /// Mutation check: accepting a key of the same length as the prompt restores the tip and
    /// returns 8 instead of 4.
    #[test]
    fn a_prompt_equal_to_the_tip_key_restores_the_root() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 2);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the root"
        );
        session.prefill(&mut step, &[5, 6, 7, 8], LIMIT).unwrap();
        assert_eq!(
            save(&session, &mut slot, &step, &[1, 2, 3, 4, 5, 6, 7, 8], 1),
            Ok(true),
            "the tip"
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(
                &mut session,
                &mut slot,
                &mut step,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1
            )
            .unwrap(),
            4,
            "the root covers 4; the equal tip does not restore"
        );
    }

    #[test]
    fn a_denied_permit_evicts_and_retries() {
        let mut slot = store(0, 4);
        let (step_a, a) = held(&[1, 2, 3]);
        let (step_b, b) = held(&[4, 5, 6, 7]);
        let (step_c, c) = held(&[8, 9]);
        assert_eq!(save(&a, &mut slot, &step_a, &[1, 2, 3], 1), Ok(true));
        assert_eq!(save(&b, &mut slot, &step_b, &[4, 5, 6, 7], 1), Ok(true));
        // The third entry is a periodic checkpoint: periodic entries share the LRU list and its
        // eviction rules with tips.
        assert_eq!(
            save_as(&c, &mut slot, &step_c, &[8, 9], 1, SaveKind::Periodic),
            Ok(true)
        );
        // The list holds 3 of 4 entries, so the room step drops none. Each denial drops the
        // least recently used entry before the next snapshot: the first denial drops the entry
        // of 3 tokens, the second the entry of 4 tokens. The entry of 2 tokens stays.
        let (step_d, d) = held(&[3, 3, 3, 3, 3]);
        let calls = std::cell::Cell::new(0usize);
        let saved = d.save_prefix(
            &mut slot,
            &[3, 3, 3, 3, 3],
            1,
            step_d.fed(),
            SaveKind::Tip,
            || {
                calls.set(calls.get() + 1);
                if calls.get() <= 2 {
                    Err(EngError::MemoryPlan("no room".to_string()))
                } else {
                    Ok(step_d.fed.clone())
                }
            },
        );
        assert_eq!(saved, Ok(true), "the third snapshot is stored");
        assert_eq!(calls.get(), 3, "the snapshot ran three times");
        assert_eq!(
            slot.keys(),
            vec![(2, false), (5, false)],
            "the two least recently used entries are gone; the newest one and the new one stay"
        );
    }

    #[test]
    fn a_denied_permit_with_nothing_to_evict_skips_the_save() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 1);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true)
        );
        // A tip save never drops a root, so a denial with an empty LRU list skips the save.
        let (step_t, tip) = held(&[5, 6, 7, 8]);
        let denied = tip.save_prefix(
            &mut slot,
            &[5, 6, 7, 8],
            1,
            step_t.fed(),
            SaveKind::Tip,
            || Err(EngError::MemoryPlan("no room".to_string())),
        );
        assert_eq!(denied, Ok(false), "a tip save never drops the root");
        assert_eq!(slot.roots_len(), 1, "the root is intact");
        assert_eq!(slot.keys(), vec![(4, true)], "only the root is stored");
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 9], 1).unwrap(),
            4,
            "the root still restores"
        );
    }

    #[test]
    fn a_third_root_replaces_the_least_recently_used_root() {
        let mut slot = store(2, 0);
        let (mut step1, mut first) = held(&[1, 2, 3, 4]);
        let (step2, second) = held(&[1, 2, 3, 4, 5, 6]);
        let (step3, third) = held(&[7, 8]);
        assert_eq!(
            save_as(&first, &mut slot, &step1, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true)
        );
        assert_eq!(
            save_as(
                &second,
                &mut slot,
                &step2,
                &[1, 2, 3, 4, 5, 6],
                1,
                SaveKind::Root
            ),
            Ok(true)
        );
        // A restore of the first root is a use: the second root stays the least recently used.
        first.reset(&mut step1).unwrap();
        assert_eq!(
            restore(&mut first, &mut slot, &mut step1, &[1, 2, 3, 4, 9], 1).unwrap(),
            4,
            "the first root restores"
        );
        assert_eq!(
            slot.keys(),
            vec![(6, true), (4, true)],
            "least to most recently used"
        );
        assert_eq!(
            save_as(&third, &mut slot, &step3, &[7, 8], 1, SaveKind::Root),
            Ok(true)
        );
        assert_eq!(
            slot.keys(),
            vec![(4, true), (2, true)],
            "the second root is the victim"
        );
        assert_eq!(slot.entries_len(), 0, "the LRU list stays empty");
    }

    #[test]
    fn a_repeated_root_is_a_touch_not_a_second_snapshot() {
        let (step, session) = held(&[1, 2, 3, 4]);
        let mut slot = store(2, 0);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the first save takes the snapshot"
        );
        let again = session.save_prefix(
            &mut slot,
            &[1, 2, 3, 4],
            1,
            step.fed(),
            SaveKind::Root,
            || panic!("a repeated root must not run the snapshot again"),
        );
        assert_eq!(again, Ok(true), "the repeated save reports a use");
        assert_eq!(slot.roots_len(), 1, "one root, not two");
    }

    #[test]
    fn a_denied_restore_drops_that_entry_and_falls_back_to_the_root() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(2, 6);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true)
        );
        session.prefill(&mut step, &[5, 6, 7, 8], LIMIT).unwrap();
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1,
                SaveKind::Tip
            ),
            Ok(true)
        );
        session.reset(&mut step).unwrap();
        // The tip snapshot holds 7 fed tokens, the root snapshot 3: the restore is denied for
        // the tip and succeeds for the root.
        let covered = session.restore_prefix(&mut slot, &[1, 2, 3, 4, 5, 6, 7, 8, 9], 1, |fed| {
            if fed.len() > 3 {
                Err(EngError::MemoryPlan("no room".to_string()))
            } else {
                step.fed.clone_from(fed);
                Ok(())
            }
        });
        assert_eq!(covered, Ok(4), "the root covers 4 after the tip is denied");
        assert_eq!(session.history(), [1, 2, 3, 4], "the root history");
        assert_eq!(session.pending(), Some(4), "the root's pending token");
        assert_eq!(slot.keys(), vec![(4, true)], "the denied tip is dropped");
    }

    #[test]
    fn an_entry_of_another_numeric_path_never_restores_and_is_replaced_on_save() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 2);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 2).unwrap(),
            0,
            "another path restores nothing"
        );
        assert_eq!(slot.entries_len(), 1, "the entry stays for its own path");
        let (mut step2, mut other) = held(&[1, 2, 3, 4]);
        assert_eq!(
            save_as(&other, &mut slot, &step2, &[1, 2, 3, 4], 2, SaveKind::Tip),
            Ok(true)
        );
        assert_eq!(slot.keys(), vec![(4, false)], "one entry, the new path's");
        other.reset(&mut step2).unwrap();
        assert_eq!(
            restore(&mut other, &mut slot, &mut step2, &[1, 2, 3, 4, 5], 2).unwrap(),
            4,
            "the new entry restores under its own path"
        );
    }

    #[test]
    fn the_default_limits_keep_exactly_one_entry() {
        let (mut step, mut session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3], 1), Ok(true));
        session.prefill(&mut step, &[4, 5], LIMIT).unwrap();
        assert_eq!(
            save(&session, &mut slot, &step, &[1, 2, 3, 4, 5], 1),
            Ok(true)
        );
        assert_eq!(slot.roots_len(), 0, "no roots by default");
        assert_eq!(slot.entries_len(), 1, "exactly one entry");
        assert_eq!(slot.keys(), vec![(5, false)], "the second key");
    }

    #[test]
    fn a_root_save_is_refused_when_the_limits_have_no_roots() {
        let (step, session) = held(&[1, 2, 3]);
        let mut slot = Slot::default();
        let refused =
            session.save_prefix(&mut slot, &[1, 2, 3], 1, step.fed(), SaveKind::Root, || {
                Ok(step.fed.clone())
            });
        assert_eq!(
            refused,
            Ok(false),
            "a root save without root slots is refused"
        );
        assert!(slot.keys().is_empty(), "nothing is stored");
        assert_eq!(slot.entries_len(), 0, "no LRU entry either");
    }

    /// The report accessors of the store: `restored_kind` names the entry the last restore took, of
    /// either list, and `None` after a restore that took nothing. The kind survives the lineage
    /// drop of the restored entry: the tip that replaces the restored entry erases the id but not
    /// the kind.
    ///
    /// Mutation check: clearing `restored_kind` in the lineage drop makes the kind row fail.
    #[test]
    fn the_store_names_the_kind_of_the_entry_the_last_restore_took() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(1, 6);
        assert_eq!(slot.restored_kind(), None, "a fresh store restored nothing");
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Root),
            Ok(true),
            "the root"
        );
        session.prefill(&mut step, &[5, 6, 7, 8], LIMIT).unwrap();
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1,
                SaveKind::Tip
            ),
            Ok(true),
            "the tip"
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 9], 1).unwrap(),
            4,
            "the root restores for a divergent continuation"
        );
        assert_eq!(slot.restored_kind(), Some(SaveKind::Root), "the root kind");
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[9, 9, 9], 1).unwrap(),
            0,
            "nothing matches"
        );
        assert_eq!(slot.restored_kind(), None, "the kind is cleared");
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(
                &mut session,
                &mut slot,
                &mut step,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9],
                1
            )
            .unwrap(),
            8,
            "the tip restores"
        );
        assert_eq!(slot.restored_kind(), Some(SaveKind::Tip), "the tip kind");
        session.prefill(&mut step, &[9], LIMIT).unwrap();
        assert_eq!(
            save_as(
                &session,
                &mut slot,
                &step,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9],
                1,
                SaveKind::Tip
            ),
            Ok(true),
            "the extending tip replaces the restored entry"
        );
        assert_eq!(
            slot.restored_kind(),
            Some(SaveKind::Tip),
            "the kind survives the lineage drop"
        );
    }

    /// `uncached_shared` takes the literal longest common prefix with any stored key: a prompt that
    /// diverges from the stored tip after the first token still shares that token with it, a prompt
    /// that diverges after three tokens shares three, and a restore that took the longest common
    /// prefix reports 0. A key of another numeric path counts too: its tokens are shared but no
    /// checkpoint could serve them.
    ///
    /// Mutation check: restoring the old `prompt.starts_with(key)` filter makes the divergent
    /// rows report 0.
    #[test]
    fn uncached_shared_takes_the_longest_common_prefix_with_any_stored_key() {
        let (step, session) = held(&[1, 2, 3, 4]);
        let (step_root, root_session) = held(&[1, 2]);
        let mut slot = store(1, 6);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3, 4], 1, SaveKind::Tip),
            Ok(true),
            "the tip"
        );
        assert_eq!(
            save_as(
                &root_session,
                &mut slot,
                &step_root,
                &[1, 2],
                2,
                SaveKind::Root
            ),
            Ok(true),
            "a root of another path"
        );
        // A prompt that diverges from both keys after the first token still shares it: the tip
        // [1, 2, 3, 4] and the root [1, 2] each hold a first token of 1.
        assert_eq!(
            slot.uncached_shared(&[1, 9, 3, 4, 5], 0),
            1,
            "the longest common prefix with the tip is the single token 1"
        );
        // The prompt diverges from the tip after three tokens, so three tokens are shared with
        // the stored tip that no checkpoint of this restore covered (the root of the other path
        // shares only two).
        assert_eq!(
            slot.uncached_shared(&[1, 2, 3, 9, 9], 0),
            3,
            "the tip shares its first three tokens"
        );
        // The tip key covers the first four tokens of the prompt; a restore under another path
        // took none of them, so all four are shared but uncached.
        assert_eq!(
            slot.uncached_shared(&[1, 2, 3, 4, 5], 0),
            4,
            "the full tip key counts beyond a zero restore"
        );
        assert_eq!(
            slot.uncached_shared(&[1, 2, 3, 4, 5], 4),
            0,
            "the restored key"
        );
        assert_eq!(
            slot.uncached_shared(&[1, 2, 3, 4, 5], 2),
            2,
            "the tip covers two tokens beyond the shorter restore"
        );
        // A key of equal length covers the whole prompt.
        assert_eq!(
            slot.uncached_shared(&[1, 2, 3, 4], 0),
            4,
            "a key equal to the prompt covers it"
        );
        // A store whose every key shares less than the restore saturates at 0.
        let empty = store(0, 1);
        assert_eq!(
            empty.uncached_shared(&[7, 7], 2),
            0,
            "no stored key, a restore of two: nothing beyond it"
        );
    }

    /// `uncached_shared` counts a pinned root, too: a store whose only long shared key is a
    /// `SaveKind::Root` entry, beside an LRU tip that shares nothing with the prompt, reports
    /// the root's shared tokens against a zero restore, and 0 for a prompt that shares
    /// nothing.
    ///
    /// Mutation check: skipping `self.roots` in the scan (the LRU list only) makes the root
    /// row report 0.
    #[test]
    fn uncached_shared_counts_a_root_when_no_lru_entry_shares_more() {
        let (step, session) = held(&[5, 6, 7, 8]);
        let (tip_step, tip_session) = held(&[9]);
        let mut slot = store(1, 6);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[5, 6, 7, 8], 1, SaveKind::Root),
            Ok(true),
            "the root"
        );
        assert_eq!(
            save_as(&tip_session, &mut slot, &tip_step, &[9], 2, SaveKind::Tip),
            Ok(true),
            "an LRU tip that shares nothing with the prompt"
        );
        assert_eq!(
            slot.keys(),
            vec![(4, true), (1, false)],
            "the root, then the tip"
        );
        // The prompt [5, 6, 7, 9] shares its first three tokens with the root [5, 6, 7, 8]
        // and nothing with the tip, so a zero restore leaves three shared tokens uncached.
        assert_eq!(
            slot.uncached_shared(&[5, 6, 7, 9], 0),
            3,
            "the root shares its first three tokens beyond the zero restore"
        );
        assert_eq!(
            slot.uncached_shared(&[1, 2], 0),
            0,
            "a prompt that shares nothing with either key reports 0"
        );
    }

    // --- The shadow block-LCP of one lookup (shadow only, no behavior change) ---

    /// The shadow of a full hit: the stored key is a strict prefix of the prompt, the real
    /// restore takes it, and the shadow reports the same usable checkpoint with the raw
    /// shared length as the divergence offset.
    #[test]
    fn the_shadow_of_a_full_hit_matches_the_restore() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 6);
        slot.set_shadow_enabled(true);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "the entry restores"
        );
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 4, "the raw shared length");
        assert_eq!(shadow.usable_checkpoint_tokens, 4, "the full-prefix key");
        assert_eq!(shadow.block_lcp_128, 0, "four tokens floor to no 128 block");
        assert_eq!(shadow.block_lcp_256, 0, "four tokens floor to no 256 block");
        assert_eq!(shadow.reason, ShadowReason::SameAsActual);
    }

    /// The core case of block prefix-match: the prompt diverges from every stored key
    /// mid-conversation, so the exact-key restore finds nothing, but a block-granular restore could
    /// use the shared blocks. 200 shared tokens floor to one 128 block and no 256 block.
    #[test]
    fn the_shadow_floors_a_mid_conversation_divergence_to_the_block_granularity() {
        let key: Vec<u32> = (1..=300u32).map(|i| i * 2).collect();
        let (mut step, mut session) = held(&key);
        let mut slot = store(0, 6);
        slot.set_shadow_enabled(true);
        assert_eq!(save(&session, &mut slot, &step, &key, 1), Ok(true));
        session.reset(&mut step).unwrap();
        let mut prompt: Vec<u32> = (1..=200u32).map(|i| i * 2).collect();
        prompt.extend([7, 7, 7, 7]);
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &prompt, 1).unwrap(),
            0,
            "the key is not a prefix, so nothing restores"
        );
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 200, "the shared run");
        assert_eq!(shadow.block_lcp_128, 128, "one 128 block");
        assert_eq!(shadow.block_lcp_256, 0, "no 256 block");
        assert_eq!(shadow.usable_checkpoint_tokens, 0);
        assert_eq!(shadow.reason, ShadowReason::NoUsableCheckpoint);
    }

    /// Entries on another numeric path never count: the shadow reports the path mismatch, not
    /// the tokens those entries share.
    #[test]
    fn the_shadow_ignores_entries_of_another_path() {
        let (step, session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 6);
        slot.set_shadow_enabled(true);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 2), Ok(true));
        let (mut other_step, mut other_session) = held(&[9]);
        assert_eq!(
            restore(
                &mut other_session,
                &mut slot,
                &mut other_step,
                &[1, 2, 3, 4, 5],
                1
            )
            .unwrap(),
            0,
            "the other-path entry is not a candidate"
        );
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 0);
        assert_eq!(shadow.usable_checkpoint_tokens, 0);
        assert_eq!(shadow.reason, ShadowReason::PathMismatch);
    }

    /// The q rule of the restore contract, preserved: a stored key that is not strictly
    /// shorter than the prompt (q < prompt_len fails) is no usable checkpoint, even though
    /// every token is shared.
    #[test]
    fn the_shadow_excludes_a_key_that_is_not_strictly_shorter() {
        let key: Vec<u32> = (1..=300u32).collect();
        let (mut step, mut session) = held(&key);
        let mut slot = store(0, 6);
        slot.set_shadow_enabled(true);
        assert_eq!(save(&session, &mut slot, &step, &key, 1), Ok(true));
        session.reset(&mut step).unwrap();
        let prompt = key.clone();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &prompt, 1).unwrap(),
            0,
            "q == prompt_len, so the entry is not a candidate"
        );
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 300, "every token is shared");
        assert_eq!(shadow.block_lcp_128, 256, "two 128 blocks");
        assert_eq!(shadow.block_lcp_256, 256, "one 256 block");
        assert_eq!(shadow.usable_checkpoint_tokens, 0);
        assert_eq!(shadow.reason, ShadowReason::QNotBelowPrompt);
    }

    /// A same-path entry that shares no token with the prompt: the no-token-match class of a
    /// conversation whose system area changed entirely.
    #[test]
    fn the_shadow_reports_no_token_match_when_nothing_is_shared() {
        let (mut step, mut session) = held(&[5, 6, 7, 8]);
        let mut slot = store(0, 6);
        slot.set_shadow_enabled(true);
        assert_eq!(save(&session, &mut slot, &step, &[5, 6, 7, 8], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 9], 1).unwrap(),
            0,
            "nothing restores"
        );
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 0);
        assert_eq!(shadow.reason, ShadowReason::NoTokenMatch);
    }

    /// The cost bound: one early-exit walk per held entry, never a re-walk per block. Eight
    /// entries of 1001 tokens over a 1000-token shared run spend exactly 8 x 1001 comparisons;
    /// an anchor-style per-block re-walk would spend blocks x tokens per entry.
    #[test]
    fn the_shadow_walk_spends_one_pass_per_entry() {
        let base: Vec<u32> = (1..=1000u32).collect();
        let mut slot = store(2, 6);
        slot.set_shadow_enabled(true);
        for (k, kind) in (1..=8u32).zip(
            [SaveKind::Root, SaveKind::Root]
                .into_iter()
                .chain(std::iter::repeat(SaveKind::Tip)),
        ) {
            let mut key = base.clone();
            key.push(k);
            let (step, session) = held(&key);
            assert_eq!(
                save_as(&session, &mut slot, &step, &key, 1, kind),
                Ok(true),
                "entry {k}"
            );
        }
        let mut prompt = base;
        prompt.push(99);
        let shadow = slot.block_lcp_shadow(&prompt, &1);
        assert_eq!(shadow.token_comparisons, 8 * 1001, "one walk per entry");
        assert_eq!(shadow.divergence_offset, 1000);
        assert_eq!(
            shadow.usable_checkpoint_tokens, 0,
            "no key is a full prefix"
        );
    }

    /// Heterogeneous entries pin both maxima against last-entry-wins bugs: a root that
    /// diverges mid-run (200 shared, no checkpoint), the longest full-prefix tip (500, the
    /// usable maximum), an early-mismatch tip (one comparison), and a shorter full-prefix tip
    /// saved LAST (300 - assignment instead of max would report its numbers), plus a long
    /// other-path entry whose 2000 shared tokens must not be compared at all.
    #[test]
    fn the_shadow_picks_the_maxima_across_heterogeneous_entries() {
        let base: Vec<u32> = (1..=500u32).collect();
        let mut slot = store(2, 6);
        slot.set_shadow_enabled(true);
        // A: diverges after 200 tokens - 201 comparisons, no checkpoint candidate.
        let mut key_a = base[..200].to_vec();
        key_a.push(7001);
        let (step_a, session_a) = held(&key_a);
        assert_eq!(
            save_as(&session_a, &mut slot, &step_a, &key_a, 1, SaveKind::Root),
            Ok(true)
        );
        // B: the longest full prefix of the prompt - the usable maximum (500).
        let key_b = base.clone();
        let (step_b, session_b) = held(&key_b);
        assert_eq!(
            save_as(&session_b, &mut slot, &step_b, &key_b, 1, SaveKind::Tip),
            Ok(true)
        );
        // C: an early mismatch - exactly one comparison.
        let key_c: Vec<u32> = (9000..=9100u32).collect();
        let (step_c, session_c) = held(&key_c);
        assert_eq!(
            save_as(&session_c, &mut slot, &step_c, &key_c, 1, SaveKind::Tip),
            Ok(true)
        );
        // E: a shorter full prefix saved last - max must keep B's numbers.
        let key_e = base[..300].to_vec();
        let (step_e, session_e) = held(&key_e);
        assert_eq!(
            save_as(&session_e, &mut slot, &step_e, &key_e, 1, SaveKind::Tip),
            Ok(true)
        );
        // D: a long other-path entry - excluded from the walk entirely.
        let key_d: Vec<u32> = (1..=2000u32).collect();
        let (step_d, session_d) = held(&key_d);
        assert_eq!(
            save_as(&session_d, &mut slot, &step_d, &key_d, 2, SaveKind::Tip),
            Ok(true)
        );
        let mut prompt = base;
        prompt.extend([6001, 6002]);
        let (mut step, mut session) = held(&prompt);
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &prompt, 1).unwrap(),
            500,
            "the longest full prefix restores"
        );
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 500, "the longest shared run");
        assert_eq!(shadow.block_lcp_128, 384, "three 128 blocks of 500");
        assert_eq!(shadow.block_lcp_256, 256, "one 256 block of 500");
        assert_eq!(
            shadow.usable_checkpoint_tokens, 500,
            "the greatest usable checkpoint, not the last entry's 300"
        );
        assert_eq!(shadow.reason, ShadowReason::SameAsActual);
        assert_eq!(
            shadow.token_comparisons, 1002,
            "201 (A diverges) + 500 (B prefix) + 1 (C mismatch) + 300 (E prefix); D other path"
        );
    }

    /// The default is off: no shadow is computed or stashed until the store is enabled.
    #[test]
    fn the_shadow_is_silent_until_enabled() {
        let (mut step, mut session) = held(&[1, 2, 3, 4]);
        let mut slot = store(0, 6);
        assert_eq!(save(&session, &mut slot, &step, &[1, 2, 3, 4], 1), Ok(true));
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "the entry still restores"
        );
        assert_eq!(slot.shadow_report(), None, "no shadow ran");
    }

    #[test]
    fn a_short_block_preserves_longer_checkpoints_before_snapshot() {
        let mut slot = store(0, 3).with_recent_longer_protection();
        let long = [1, 2, 3, 4, 5, 6];
        let (step, session) = held(&long);
        assert_eq!(
            save_as(&session, &mut slot, &step, &long, 1, SaveKind::Block),
            Ok(true)
        );
        let short = [9, 8, 7];
        let (step, session) = held(&short);
        assert_eq!(
            session.save_prefix(
                &mut slot,
                &short,
                1,
                step.fed(),
                SaveKind::Block,
                || panic!("a declined short block must not take a snapshot")
            ),
            Ok(false)
        );
        assert_eq!(slot.keys(), vec![(long.len(), false)]);
        assert_eq!(
            slot.save_side_totals(),
            super::SaveSideTotals {
                save_refusals: 1,
                ..super::SaveSideTotals::default()
            }
        );
    }

    #[test]
    fn legacy_store_replaces_a_long_tip_with_a_new_shorter_conversation() {
        let mut slot = Slot::default();
        let long = [1, 2, 3, 4, 5, 6];
        let (step, session) = held(&long);
        assert_eq!(save(&session, &mut slot, &step, &long, 1), Ok(true));

        let short = [9, 8, 7];
        let (mut step, mut session) = held(&short);
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &short, 1),
            Ok(0)
        );
        session.prefill(&mut step, &short, LIMIT).unwrap();
        assert_eq!(save(&session, &mut slot, &step, &short, 1), Ok(true));
        assert_eq!(slot.keys(), vec![(3, false)]);

        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[9, 8, 7, 6], 1),
            Ok(3)
        );
        assert_eq!(step.fed, vec![9, 8]);
    }

    #[test]
    fn a_long_conversation_survives_one_side_request_but_not_two() {
        for side_count in [1, 2] {
            let mut slot = store(0, 2).with_recent_longer_protection();
            let long = [1, 2, 3, 4, 5, 6, 7, 8, 9];
            for (key, kind) in [(&long[..6], SaveKind::Block), (&long[..8], SaveKind::Tip)] {
                let (step, session) = held(key);
                assert_eq!(save_as(&session, &mut slot, &step, key, 1, kind), Ok(true));
            }
            for side in 0..side_count {
                let short = [9 + side, 8, 7];
                let (mut step, mut session) = held(&short);
                session.reset(&mut step).unwrap();
                assert_eq!(
                    restore(&mut session, &mut slot, &mut step, &short, 1),
                    Ok(0)
                );
                for (key, kind) in [(&short[..2], SaveKind::Block), (&short[..], SaveKind::Tip)] {
                    let (step, session) = held(key);
                    assert_eq!(
                        save_as(&session, &mut slot, &step, key, 1, kind),
                        Ok(side == 1)
                    );
                }
            }
            let (mut step, mut session) = held(&long);
            session.reset(&mut step).unwrap();
            assert_eq!(
                restore(&mut session, &mut slot, &mut step, &long, 1),
                Ok(if side_count == 1 { 8 } else { 0 })
            );
        }
    }

    #[test]
    fn a_restored_tip_keeps_only_its_same_path_block_recent() {
        let main = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let unrelated = [31, 32, 33, 34];
        for (block, block_path, retained) in [
            (&main[..4], 1, true),
            (&main[..4], 2, false),
            (&unrelated[..], 1, false),
        ] {
            let mut slot = store(0, 2).with_recent_longer_protection();
            for (key, path, kind) in [
                (block, block_path, SaveKind::Block),
                (&main[..6], 1, SaveKind::Tip),
            ] {
                let (step, session) = held(key);
                assert_eq!(
                    save_as(&session, &mut slot, &step, key, path, kind),
                    Ok(true)
                );
            }
            let mut side_saved = None;
            for (key, hit) in [(&main[..8], 6), (&main[..10], 8)] {
                let (mut step, mut session) = held(key);
                session.reset(&mut step).unwrap();
                assert_eq!(restore(&mut session, &mut slot, &mut step, key, 1), Ok(hit));
                session.prefill(&mut step, &key[hit..], LIMIT).unwrap();
                // The CUDA append retires its exclusive Tip before publishing its replacement.
                assert!(slot.take_tip_if(key, &1, |_| true).is_some());
                assert_eq!(save(&session, &mut slot, &step, key, 1), Ok(true));
                if key.len() == 8 {
                    let side = [91, 92];
                    let (mut step, mut session) = held(&side);
                    session.reset(&mut step).unwrap();
                    assert_eq!(restore(&mut session, &mut slot, &mut step, &side, 1), Ok(0));
                    session.prefill(&mut step, &side, LIMIT).unwrap();
                    side_saved = Some(save(&session, &mut slot, &step, &side, 1).unwrap());
                }
            }
            let rewrite = [1, 2, 3, 4, 21, 22, 23, 24, 25, 26, 27];
            let (mut step, mut session) = held(&rewrite);
            session.reset(&mut step).unwrap();
            assert_eq!(
                restore(&mut session, &mut slot, &mut step, &rewrite, 1),
                Ok(if retained { 4 } else { 0 }),
                "append then SIDE must not evict the active lineage's Block"
            );
            assert_eq!(side_saved, Some(!retained));
        }
    }

    #[test]
    fn a_failed_restore_does_not_refresh_its_ancestors() {
        let main = [1, 2, 3, 4, 5, 6, 7];
        let mut slot = store(0, 2).with_recent_longer_protection();
        for (key, kind) in [(&main[..4], SaveKind::Block), (&main[..6], SaveKind::Tip)] {
            let (step, session) = held(key);
            assert_eq!(save_as(&session, &mut slot, &step, key, 1, kind), Ok(true));
        }
        let mut session = DecodeSession::default();
        assert!(matches!(
            session.restore_prefix(&mut slot, &main, 1, |_| {
                Err(EngError::BadRequest("restore failed".into()))
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(slot.lru.iter().all(|stored| stored.requests_since_use == 1));
    }

    #[test]
    fn alternating_conversations_keep_the_other_tip_when_replacing_the_restored_tip() {
        let mut slot = store(0, 2).with_recent_longer_protection();
        let first = [1, 2, 3, 4, 5, 6];
        let second = [9, 8, 7, 6, 5, 4];
        for (prompt, covered) in [
            (&first[..4], 0),
            (&second[..4], 0),
            (&first[..5], 4),
            (&second[..5], 4),
            (&first[..], 5),
            (&second[..], 5),
        ] {
            let (mut step, mut session) = held(prompt);
            session.reset(&mut step).unwrap();
            assert_eq!(
                restore(&mut session, &mut slot, &mut step, prompt, 1),
                Ok(covered)
            );
            session
                .prefill(&mut step, &prompt[covered..], LIMIT)
                .unwrap();
            assert_eq!(save(&session, &mut slot, &step, prompt, 1), Ok(true));
        }
        assert_eq!(slot.entries_len(), 2);
        assert_eq!(slot.save_side_totals().room_removals, 0);
    }

    #[test]
    fn a_shorter_conversation_is_admitted_on_turn_two_and_hits_on_turn_three() {
        let mut slot = store(0, 2).with_recent_longer_protection();
        let long = [1, 2, 3, 4, 5, 6, 7, 8];
        for (key, kind) in [(&long[..6], SaveKind::Block), (&long[..], SaveKind::Tip)] {
            let (step, session) = held(key);
            assert_eq!(save_as(&session, &mut slot, &step, key, 1, kind), Ok(true));
        }
        for (prompt, expected_hit, expected_save) in [
            (&[9, 8, 7][..], 0, false),
            (&[9, 8, 7, 6][..], 0, true),
            (&[9, 8, 7, 6, 5][..], 4, true),
        ] {
            let (mut step, mut session) = held(prompt);
            session.reset(&mut step).unwrap();
            assert_eq!(
                restore(&mut session, &mut slot, &mut step, prompt, 1),
                Ok(expected_hit)
            );
            session
                .prefill(&mut step, &prompt[expected_hit..], LIMIT)
                .unwrap();
            // Two saves in one request must not age the old conversation twice.
            for _ in 0..2 {
                assert_eq!(
                    save(&session, &mut slot, &step, prompt, 1),
                    Ok(expected_save)
                );
            }
        }
    }

    #[test]
    fn a_short_save_preserves_longer_checkpoints() {
        for (roots, entries, previous, incoming) in [
            (0, 3, SaveKind::Block, SaveKind::Block),
            (0, 1, SaveKind::Tip, SaveKind::Tip),
            (1, 0, SaveKind::Root, SaveKind::Root),
            (0, 3, SaveKind::Tip, SaveKind::Periodic),
            (2, 0, SaveKind::Root, SaveKind::Root),
        ] {
            let mut slot = store(roots, entries).with_recent_longer_protection();
            let long = [1, 2, 3, 4, 5, 6];
            let (step, session) = held(&long);
            assert_eq!(
                save_as(&session, &mut slot, &step, &long, 1, previous),
                Ok(true)
            );
            let short = [9, 8, 7];
            let (step, session) = held(&short);
            assert_eq!(
                session.save_prefix(&mut slot, &short, 1, step.fed(), incoming, || {
                    Err(EngError::MemoryPlan("denied short checkpoint".into()))
                }),
                Ok(false)
            );
            assert_eq!(
                slot.keys(),
                vec![(long.len(), previous == SaveKind::Root)],
                "{previous:?} -> {incoming:?}, roots={roots}, entries={entries}"
            );
        }
    }

    #[test]
    fn root_promotion_preserves_longer_checkpoints() {
        let mut slot = store(1, 1).with_recent_longer_protection();
        let long = [1, 2, 3, 4, 5, 6];
        let (step, session) = held(&long);
        assert_eq!(
            save_as(&session, &mut slot, &step, &long, 1, SaveKind::Root),
            Ok(true)
        );
        let short = [9, 8, 7];
        let (step, session) = held(&short);
        assert_eq!(
            save_as(&session, &mut slot, &step, &short, 1, SaveKind::Tip),
            Ok(true)
        );
        assert_eq!(
            save_as(&session, &mut slot, &step, &short, 1, SaveKind::Root),
            Ok(false)
        );
        assert_eq!(slot.keys(), vec![(long.len(), true), (short.len(), false)]);
    }

    #[test]
    fn a_save_skips_longer_checkpoints_when_choosing_a_victim() {
        let mut slot = store(0, 2).with_recent_longer_protection();
        for key in [&[1, 2, 3, 4, 5, 6][..], &[8, 9][..], &[9, 8, 7][..]] {
            let (step, session) = held(key);
            assert_eq!(
                save_as(&session, &mut slot, &step, key, 1, SaveKind::Tip),
                Ok(true)
            );
        }
        assert_eq!(slot.keys(), vec![(6, false), (3, false)]);
    }

    // --- The block prefix-match cut (flag-gated capture, one rolling per lineage) ---

    /// K=1: one rolling Block cut per lineage. A new `Block` save on a path drops the `Block` entry
    /// that path held before, in the same save, so a lineage's cut tracks its conversation end
    /// without a third entry.
    #[test]
    fn a_new_block_cut_replaces_the_lineages_previous_one() {
        let mut slot = store(0, 4);
        let (step_a, session_a) = held(&[1, 2, 3, 4]);
        assert_eq!(
            save_as(
                &session_a,
                &mut slot,
                &step_a,
                &[1, 2, 3, 4],
                1,
                SaveKind::Block
            ),
            Ok(true)
        );
        let (step_b, session_b) = held(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(
            save_as(
                &session_b,
                &mut slot,
                &step_b,
                &[1, 2, 3, 4, 5, 6],
                1,
                SaveKind::Block
            ),
            Ok(true)
        );
        assert_eq!(
            slot.keys(),
            vec![(6, false)],
            "the previous cut of the lineage is gone: one rolling Block per path"
        );
    }

    /// K=1 is per lineage (path), not global: the cuts of two conversations coexist.
    #[test]
    fn block_cuts_of_different_paths_coexist() {
        let mut slot = store(0, 4);
        let (step_a, session_a) = held(&[1, 2, 3, 4]);
        assert_eq!(
            save_as(
                &session_a,
                &mut slot,
                &step_a,
                &[1, 2, 3, 4],
                1,
                SaveKind::Block
            ),
            Ok(true)
        );
        let (step_b, session_b) = held(&[5, 6, 7, 8]);
        assert_eq!(
            save_as(
                &session_b,
                &mut slot,
                &step_b,
                &[5, 6, 7, 8],
                2,
                SaveKind::Block
            ),
            Ok(true)
        );
        assert_eq!(slot.keys(), vec![(4, false), (4, false)]);
    }

    /// Saves `key` as a `Block` on path 1 and returns whether it was stored.
    fn save_block(slot: &mut Slot, key: &[u32]) -> bool {
        let (step, session) = held(key);
        save_as(&session, slot, &step, key, 1, SaveKind::Block).unwrap()
    }

    /// Restores `prompt` on path 1 and returns the covered tokens.
    fn restored_cover(slot: &mut Slot, prompt: &[u32]) -> usize {
        let (mut step, mut session) = held(&[9]);
        restore(&mut session, slot, &mut step, prompt, 1).unwrap()
    }

    /// With per-lineage cuts, two conversations on one path interleave their turns and each keeps
    /// and restores its own cut; a later cut of a conversation rolls only that conversation's
    /// earlier cut.
    #[test]
    fn interleaved_lineages_each_keep_and_restore_their_own_block() {
        let mut slot = store(0, 4).with_blocks_per_lineage();
        let a1 = [1, 2, 3, 4];
        let b1 = [5, 6, 7, 8];
        assert!(save_block(&mut slot, &a1));
        assert!(save_block(&mut slot, &b1));
        assert_eq!(slot.keys(), vec![(4, false), (4, false)]);
        // A's second turn restores A's cut, then cuts further along its own conversation.
        assert_eq!(restored_cover(&mut slot, &[1, 2, 3, 4, 9, 9, 9]), 4);
        let a2 = [1, 2, 3, 4, 9, 9];
        assert!(save_block(&mut slot, &a2));
        assert_eq!(
            slot.save_side_totals().block_rolls,
            1,
            "only A's earlier cut rolls"
        );
        assert_eq!(restored_cover(&mut slot, &[5, 6, 7, 8, 9, 9, 9]), 4);
        let b2 = [5, 6, 7, 8, 7, 7];
        assert!(save_block(&mut slot, &b2));
        assert_eq!(slot.save_side_totals().block_rolls, 2);
        assert_eq!(slot.keys().len(), 2);
        assert_eq!(restored_cover(&mut slot, &[1, 2, 3, 4, 9, 9, 8]), 6);
        assert_eq!(restored_cover(&mut slot, &[5, 6, 7, 8, 7, 7, 8]), 6);
    }

    /// A third conversation takes the entry limit's room by evicting the least recently used
    /// cut, not by rolling a cut of another conversation.
    #[test]
    fn a_third_lineage_evicts_the_least_recently_used_block() {
        let mut slot = store(0, 2).with_blocks_per_lineage();
        let a = [1, 2, 3, 4];
        let b = [5, 6, 7, 8];
        let c = [9, 10, 11, 12];
        assert!(save_block(&mut slot, &a));
        assert!(save_block(&mut slot, &b));
        // Using A makes B the least recently used.
        assert_eq!(restored_cover(&mut slot, &[1, 2, 3, 4, 0]), 4);
        assert!(save_block(&mut slot, &c));
        assert_eq!(slot.keys().len(), 2);
        assert_eq!(slot.save_side_totals().block_rolls, 0);
        assert_eq!(slot.save_side_totals().room_removals, 1);
        assert_eq!(
            restored_cover(&mut slot, &[5, 6, 7, 8, 0]),
            0,
            "B was evicted"
        );
        assert_eq!(restored_cover(&mut slot, &[1, 2, 3, 4, 0]), 4);
        assert_eq!(restored_cover(&mut slot, &[9, 10, 11, 12, 0]), 4);
    }

    /// A shorter cut inside a stored cut's own key is another entry, never a replacement of the
    /// longer cut: the longer one is not a candidate for a prompt that diverges before its end.
    #[test]
    fn a_shorter_cut_of_a_shared_prefix_leaves_the_longer_block() {
        let mut slot = store(0, 4)
            .with_recent_longer_protection()
            .with_blocks_per_lineage();
        assert!(save_block(&mut slot, &[1, 2, 3, 4, 5, 6]));
        assert!(save_block(&mut slot, &[1, 2, 3]));
        assert_eq!(slot.keys(), vec![(6, false), (3, false)]);
        assert_eq!(slot.save_side_totals().block_rolls, 0);
        assert_eq!(restored_cover(&mut slot, &[1, 2, 3, 7, 7]), 3);
        assert_eq!(restored_cover(&mut slot, &[1, 2, 3, 4, 5, 6, 7]), 6);
    }

    /// Per-lineage cuts keep the recent-longer rule for the limit: an unrelated cut cannot spend
    /// a protected longer cut when the list is full.
    #[test]
    fn per_lineage_blocks_keep_the_recent_longer_protection_at_the_limit() {
        let mut slot = store(0, 1)
            .with_recent_longer_protection()
            .with_blocks_per_lineage();
        let long = [1, 2, 3, 4, 5, 6];
        assert!(save_block(&mut slot, &long));
        let (step, session) = held(&[9, 8, 7]);
        assert_eq!(
            session.save_prefix(
                &mut slot,
                &[9, 8, 7],
                1,
                step.fed(),
                SaveKind::Block,
                || { panic!("a declined short block must not take a snapshot") }
            ),
            Ok(false)
        );
        assert_eq!(slot.keys(), vec![(long.len(), false)]);
    }

    /// A Block cut is an LRU entry like a Periodic one: it fills `entries`, never a root
    /// place, and the oldest entry evicts when the list is full.
    #[test]
    fn a_block_cut_takes_an_lru_place() {
        let mut slot = store(0, 1);
        let (step_a, session_a) = held(&[1, 2, 3, 4]);
        assert_eq!(
            save_as(
                &session_a,
                &mut slot,
                &step_a,
                &[1, 2, 3, 4],
                1,
                SaveKind::Block
            ),
            Ok(true)
        );
        let (step_b, session_b) = held(&[1, 2, 3, 4, 5]);
        assert_eq!(
            save_as(
                &session_b,
                &mut slot,
                &step_b,
                &[1, 2, 3, 4, 5],
                1,
                SaveKind::Tip
            ),
            Ok(true)
        );
        assert_eq!(
            slot.keys(),
            vec![(5, false)],
            "the tip evicts the older block cut: both are LRU entries"
        );
    }

    /// The restore contract is unchanged for a Block cut: it is a candidate like any entry,
    /// and the longest full-prefix key wins, so a rewritten prompt restores the cut below its
    /// divergence (the turn-boundary win the shadow measured as an opportunity).
    #[test]
    fn a_block_cut_restores_a_rewritten_prompt() {
        let mut slot = store(0, 4);
        let (step_a, session_a) = held(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            save_as(
                &session_a,
                &mut slot,
                &step_a,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1,
                SaveKind::Block
            ),
            Ok(true)
        );
        let (step_b, session_b) = held(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(
            save(
                &session_b,
                &mut slot,
                &step_b,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                1
            ),
            Ok(true)
        );
        let (mut step_c, mut session_c) = held(&[9]);
        let rewritten: Vec<u32> = [1, 2, 3, 4, 5, 6, 7, 8, 9].to_vec();
        let covered = restore(&mut session_c, &mut slot, &mut step_c, &rewritten, 1).unwrap();
        assert_eq!(covered, 8, "the cut is the longest full-prefix candidate");
        assert_eq!(slot.restored_kind(), Some(SaveKind::Block));
    }

    /// When a block cut makes the rewrite restorable, the shadow agrees with the actual restore -
    /// the same-as-actual class on the very case (a mid-key divergence) that without the cut would
    /// stand as the no-usable-checkpoint gap the shadow was built to measure.
    #[test]
    fn the_shadow_agrees_when_a_block_cut_restores() {
        let mut slot = store(0, 4);
        slot.set_shadow_enabled(true);
        let (step_a, session_a) = held(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            save_as(
                &session_a,
                &mut slot,
                &step_a,
                &[1, 2, 3, 4, 5, 6, 7, 8],
                1,
                SaveKind::Block
            ),
            Ok(true)
        );
        let (step_b, session_b) = held(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(
            save(
                &session_b,
                &mut slot,
                &step_b,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                1
            ),
            Ok(true)
        );
        let (mut step_c, mut session_c) = held(&[9]);
        let rewritten: Vec<u32> = [1, 2, 3, 4, 5, 6, 7, 8, 9].to_vec();
        let covered = restore(&mut session_c, &mut slot, &mut step_c, &rewritten, 1).unwrap();
        assert_eq!(covered, 8, "the cut restores below the divergence");
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.divergence_offset, 9, "the raw shared run");
        assert_eq!(
            shadow.usable_checkpoint_tokens, 8,
            "the shadow's usable checkpoint is the cut the restore took"
        );
        assert_eq!(shadow.reason, ShadowReason::SameAsActual);
    }

    /// The flag-off case of the test above: without the cut, the same rewrite stands as the gap
    /// (`NoUsableCheckpoint`) the shadow exists to measure - the pin that the shadow does not
    /// silently start agreeing once the entries exist but the flag is off.
    #[test]
    fn the_shadow_keeps_reporting_the_gap_when_the_cut_is_absent() {
        let mut slot = store(0, 4);
        slot.set_shadow_enabled(true);
        let (step_b, session_b) = held(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(
            save(
                &session_b,
                &mut slot,
                &step_b,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                1
            ),
            Ok(true)
        );
        let (mut step_c, mut session_c) = held(&[9]);
        let rewritten: Vec<u32> = [1, 2, 3, 4, 5, 6, 7, 8, 9].to_vec();
        let covered = restore(&mut session_c, &mut slot, &mut step_c, &rewritten, 1).unwrap();
        assert_eq!(covered, 0, "no full-prefix entry: the tip is not a prefix");
        let shadow = slot.shadow_report().expect("the shadow ran");
        assert_eq!(shadow.usable_checkpoint_tokens, 0);
        assert_eq!(shadow.reason, ShadowReason::NoUsableCheckpoint);
    }

    /// The environment parser behind `prefix_block_spacing`: the `OnceLock` caches the first read
    /// process-wide, so every case runs in a fresh child process with its own uninitialized lock.
    /// The parent spawns the test binary per case with the case's variables (both removed first, so
    /// the parent's environment cannot leak in) and asserts the spacing the child prints for both
    /// calls - parsing plus repeated-read coverage; both reads see unchanged variables, so this
    /// does not isolate the OnceLock caching itself (the expected values hold with the lock
    /// removed). Block prefix-match is ON by default, fail-safe: a set value keeps it on only for
    /// `1`/`true`/`on` (trimmed, case-folded); every other value — `0`/`false`/`off`, empty,
    /// garbage, non-UTF-8 — rolls it back (the env_allows convention).
    #[test]
    fn the_prefix_block_environment_parses_in_child_processes() {
        let cases: &[(&[(&str, &str)], &str)] = &[
            (&[], "Some(4096) Some(4096)"),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", "0")], "None None"),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", "false")], "None None"),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", "off")], "None None"),
            (
                &[("ENGINESRV_PREFIX_BLOCK_MATCH", "1")],
                "Some(4096) Some(4096)",
            ),
            (
                &[
                    ("ENGINESRV_PREFIX_BLOCK_MATCH", "true"),
                    ("ENGINESRV_PREFIX_BLOCK_TOKENS", "512"),
                ],
                "Some(512) Some(512)",
            ),
            (
                &[
                    ("ENGINESRV_PREFIX_BLOCK_MATCH", "on"),
                    ("ENGINESRV_PREFIX_BLOCK_TOKENS", "abc"),
                ],
                "Some(4096) Some(4096)",
            ),
            (
                &[
                    ("ENGINESRV_PREFIX_BLOCK_MATCH", "1"),
                    ("ENGINESRV_PREFIX_BLOCK_TOKENS", "0"),
                ],
                "Some(4096) Some(4096)",
            ),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", "maybe")], "None None"),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", "OFF")], "None None"),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", " 0 ")], "None None"),
            (&[("ENGINESRV_PREFIX_BLOCK_MATCH", "")], "None None"),
            (
                &[("ENGINESRV_PREFIX_BLOCK_MATCH", " ON ")],
                "Some(4096) Some(4096)",
            ),
            (
                &[("ENGINESRV_PREFIX_BLOCK_TOKENS", "512")],
                "Some(512) Some(512)",
            ),
        ];
        if std::env::var_os("PREFIX_BLOCK_CHILD").is_none() {
            for (vars, expected) in cases {
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args([
                        "--exact",
                        "family::session::tests::the_prefix_block_environment_parses_in_child_processes",
                        "--test-threads=1",
                        "--nocapture",
                    ])
                    .env("PREFIX_BLOCK_CHILD", "1")
                    .env_remove("ENGINESRV_PREFIX_BLOCK_MATCH")
                    .env_remove("ENGINESRV_PREFIX_BLOCK_TOKENS");
                for (name, value) in *vars {
                    command.env(name, value);
                }
                let output = command.output().expect("spawn the prefix block child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "prefix block child exited with {}\nstdout:\n{stdout}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr),
                );
                assert!(
                    stdout.contains(&format!("prefix block child: {expected}")),
                    "child stdout missing 'prefix block child: {expected}':\n{stdout}"
                );
            }
            // A non-UTF-8 value cannot ride the &str case table; spawn it directly:
            // a mis-set rollback value disables the feature (the fail-safe rule).
            {
                use std::os::unix::ffi::OsStrExt;
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args([
                        "--exact",
                        "family::session::tests::the_prefix_block_environment_parses_in_child_processes",
                        "--test-threads=1",
                        "--nocapture",
                    ])
                    .env("PREFIX_BLOCK_CHILD", "1")
                    .env_remove("ENGINESRV_PREFIX_BLOCK_TOKENS")
                    .env(
                        "ENGINESRV_PREFIX_BLOCK_MATCH",
                        std::ffi::OsStr::from_bytes(b"\xff"),
                    );
                let output = command
                    .output()
                    .expect("spawn the non-UTF-8 prefix block child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "non-UTF-8 prefix block child exited with {}\nstdout:\n{stdout}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr),
                );
                assert!(
                    stdout.contains("prefix block child: None None"),
                    "non-UTF-8 child stdout missing the disabled spacing:\n{stdout}"
                );
            }
            return;
        }
        // The child: print the parsed spacing twice - the second call must return the
        // cached first read.
        let first = super::prefix_block_spacing();
        let second = super::prefix_block_spacing();
        println!("prefix block child: {first:?} {second:?}");
    }

    #[test]
    fn interleaved_prefix_saves_keep_each_sessions_lineage_and_prepared_point() {
        let mut slot = store(0, 4);
        let (mut step_a, mut a) = held(&[1, 2]);
        let (mut step_b, mut b) = held(&[5, 6, 7]);
        assert_eq!(save(&a, &mut slot, &step_a, &[1, 2], 1), Ok(true));
        assert_eq!(
            save_as(&b, &mut slot, &step_b, &[5, 6, 7], 1, SaveKind::Periodic),
            Ok(true)
        );
        a.reset(&mut step_a).unwrap();
        b.reset(&mut step_b).unwrap();
        assert_eq!(
            restore(&mut a, &mut slot, &mut step_a, &[1, 2, 3, 4], 1),
            Ok(2)
        );
        assert_eq!(
            restore(&mut b, &mut slot, &mut step_b, &[5, 6, 7, 8, 9], 1),
            Ok(3)
        );
        let observed = slot.restored;
        a.prefill(&mut step_a, &[3, 4], LIMIT).unwrap();
        let point = a.prepare_prefix_save(&[1, 2, 3, 4], step_a.fed()).unwrap();
        let fed = step_a.fed.clone();
        a.reset(&mut step_a).unwrap();
        assert_eq!(a.restored_prefix, None, "reset clears the live lineage");
        assert_eq!(
            point.save_prefix(
                &mut slot,
                &[1, 2, 3, 4],
                1,
                fed.len(),
                SaveKind::Tip,
                || Ok(fed.clone())
            ),
            Ok(true)
        );
        assert_eq!(
            slot.keys(),
            vec![(3, false), (4, false)],
            "only A's ancestor is replaced"
        );
        assert_eq!(
            slot.restored, observed,
            "A's save preserves B's restore observation"
        );
        assert_eq!(slot.restored_kind(), Some(SaveKind::Periodic));
        assert_eq!(
            point.save_prefix(
                &mut slot,
                &[1, 2, 3, 4],
                1,
                fed.len(),
                SaveKind::Tip,
                || panic!("a duplicate takes no snapshot")
            ),
            Ok(true)
        );
        b.prefill(&mut step_b, &[8, 9], LIMIT).unwrap();
        assert_eq!(save(&b, &mut slot, &step_b, &[5, 6, 7, 8, 9], 1), Ok(true));
        assert_eq!(
            slot.keys(),
            vec![(3, false), (4, false), (5, false)],
            "B's periodic ancestor stays"
        );
        assert_eq!(slot.restored, observed);
    }

    #[test]
    fn interleaved_denied_prefix_saves_protect_their_own_charged_snapshot() {
        let count = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 3,
        });
        let (mut step_a, mut a) = held(&[1, 2]);
        let (mut step_b, mut b) = held(&[5, 6, 7]);
        for (session, step, key) in [(&a, &step_a, &[1, 2][..]), (&b, &step_b, &[5, 6, 7][..])] {
            assert_eq!(
                session.save_prefix(&mut slot, key, 1u8, step.fed(), SaveKind::Tip, || Ok((
                    step.fed.clone(),
                    Live::new(&count)
                ))),
                Ok(true)
            );
        }
        a.reset(&mut step_a).unwrap();
        b.reset(&mut step_b).unwrap();
        assert_eq!(
            a.restore_prefix(&mut slot, &[1, 2, 3], 1, |state| {
                step_a.fed.clone_from(&state.0);
                Ok(())
            }),
            Ok(2)
        );
        assert_eq!(
            b.restore_prefix(&mut slot, &[5, 6, 7, 8], 1, |state| {
                step_b.fed.clone_from(&state.0);
                Ok(())
            }),
            Ok(3)
        );
        let observed = slot.restored;
        a.prefill(&mut step_a, &[3], LIMIT).unwrap();
        let mut charges = Vec::new();
        assert_eq!(
            a.save_prefix(
                &mut slot,
                &[1, 2, 3],
                1,
                step_a.fed(),
                SaveKind::Tip,
                || {
                    charges.push(count.get());
                    Err(EngError::MemoryPlan("no room".to_string()))
                }
            ),
            Ok(false)
        );
        assert_eq!(charges, [2, 1], "B's charge drops before the retry");
        assert_eq!(
            slot.keys(),
            vec![(2, false)],
            "A's restored snapshot stays protected"
        );
        assert_eq!(count.get(), 1);
        assert_eq!(slot.restored, observed);
        assert_eq!(
            a.save_prefix(
                &mut slot,
                &[1, 2, 3],
                1,
                step_a.fed(),
                SaveKind::Tip,
                || Err(backend_error("snapshot failed"))
            ),
            Err(backend_error("snapshot failed"))
        );
        assert_eq!(
            slot.restored, observed,
            "an error also preserves the observation"
        );
        assert_eq!(
            a.save_prefix(
                &mut slot,
                &[1, 2, 3],
                1,
                step_a.fed(),
                SaveKind::Tip,
                || {
                    assert_eq!(count.get(), 1, "A stays charged until the tip succeeds");
                    Ok((step_a.fed.clone(), Live::new(&count)))
                }
            ),
            Ok(true)
        );
        assert_eq!(
            slot.keys(),
            vec![(3, false)],
            "the retry replaces A's ancestor"
        );
        assert_eq!(count.get(), 1);
        assert_eq!(slot.restored, observed);
        drop(slot);
        assert_eq!(count.get(), 0);
    }

    #[test]
    fn a_session_without_a_restore_does_not_protect_another_sessions_root() {
        let mut slot = store(1, 0);
        let (mut step, mut session) = held(&[1, 2, 3]);
        assert_eq!(
            save_as(&session, &mut slot, &step, &[1, 2, 3], 1, SaveKind::Root),
            Ok(true)
        );
        session.reset(&mut step).unwrap();
        assert_eq!(
            restore(&mut session, &mut slot, &mut step, &[1, 2, 3, 4], 1),
            Ok(3)
        );
        let observed = slot.restored;
        let (fresh_step, fresh) = held(&[5, 6]);
        assert_eq!(
            save_as(&fresh, &mut slot, &fresh_step, &[5, 6], 1, SaveKind::Root),
            Ok(true)
        );
        assert_eq!(slot.keys(), vec![(2, true)]);
        assert_eq!(slot.restored, observed);
    }

    #[test]
    fn two_sessions_restore_one_entry_and_keep_their_own_tokens() {
        let mut slot = store(0, 2);
        let (mut step_a, mut a) = held(&[1, 2, 3, 4]);
        assert_eq!(save(&a, &mut slot, &step_a, &[1, 2, 3, 4], 1), Ok(true));
        // Session B, a fresh session, restores the entry and advances on its own.
        let mut step_b = Fake::new();
        let mut b = DecodeSession::default();
        assert_eq!(
            restore(&mut b, &mut slot, &mut step_b, &[1, 2, 3, 4, 5], 1).unwrap(),
            4,
            "B restores the entry A saved"
        );
        assert_eq!(b.history(), [1, 2, 3, 4], "B holds the key");
        b.prefill(&mut step_b, &[5, 6], LIMIT).unwrap();
        assert_eq!(b.pending(), Some(6), "B advances past the key");
        assert_eq!(
            step_b.fed,
            vec![1, 2, 3, 4, 5],
            "B's model state is its own"
        );
        // A restores the same entry again; B's work never reached A.
        a.reset(&mut step_a).unwrap();
        assert_eq!(
            restore(&mut a, &mut slot, &mut step_a, &[1, 2, 3, 4, 7], 1).unwrap(),
            4,
            "A restores the entry"
        );
        assert_eq!(a.history(), [1, 2, 3, 4], "A holds the key");
        assert_eq!(a.pending(), Some(4), "A's pending token is the key's");
        assert_eq!(
            step_a.fed,
            vec![1, 2, 3],
            "A's model state is the saved one"
        );
    }

    /// The 90K eviction cliff (root cause: the fixed six-entry LRU of the `prefix_reuse` store), at
    /// the store level with the limits the engine really ships. Four paths at 90K-equivalent depths
    /// stagger their saves (deepest anchor, then tip) as a concurrent turn-group does. At the
    /// DEFAULT cap of six the first path's entries evict wholesale - it restores zero tokens and
    /// re-prefills everything (in a replay: 391 s TTFT at the sixth turn; three of the four paths
    /// survive in this shape). With the operator's exact `prefix_store_entries` override every path
    /// keeps its TIP - its deepest restorable state - and no agent re-prefills. The default stays
    /// six (an entry's real cost grows with its depth), so the override is the opt-in.
    #[test]
    fn four_paths_at_ninety_k_depths_the_default_wipes_the_first_and_the_override_keeps_all() {
        let history = |path: u8, len: u32| -> Vec<u32> {
            std::iter::once(u32::from(path))
                .chain((0..len).map(|i| i % 251 + 1))
                .collect()
        };
        let anchor: u32 = 3 * 16_384; // the deepest periodic multiple below the 61.5K tips
        // The fake session's own prefill limit is 32,768; these depths need a bigger one.
        let held_deep = |tokens: &[u32]| {
            let mut step = Fake::new();
            let mut session = DecodeSession::default();
            session.prefill(&mut step, tokens, 1 << 17).unwrap();
            (step, session)
        };
        let run_group = |limits: StoreLimits| -> Vec<usize> {
            let mut slot = PrefixStore::with_limits(limits);
            // Staggered as concurrent prefills complete: each path's anchor and tip land
            // together, so at a small cap the later paths' saves evict the earlier paths'
            // entries wholesale - the arm-1 pattern.
            for path in 1..=4u8 {
                let key = history(path, anchor);
                let (step, session) = held_deep(&key);
                assert!(
                    save_as(&session, &mut slot, &step, &key, path, SaveKind::Periodic).unwrap(),
                    "path {path} saves its deepest anchor"
                );
                let tip = history(path, anchor + 1);
                let (step, session) = held_deep(&tip);
                assert!(
                    save(&session, &mut slot, &step, &tip, path).unwrap(),
                    "path {path} saves its tip"
                );
            }
            // The next turn of every path restores its deepest restorable state - the tip
            // entry, whose key is one path token plus anchor+1 history tokens.
            (1..=4u8)
                .map(|path| {
                    let key = history(path, anchor + 2);
                    let (mut step, mut session) = held_deep(&key);
                    restore(&mut session, &mut slot, &mut step, &key, path).unwrap()
                })
                .collect()
        };
        // Default reuse profile mirrored locally (two pinned roots, six LRU
        // entries; the override replaces the cap): a shared module's tests do
        // not import a family.
        let reuse_limits = |entries: usize| StoreLimits { roots: 2, entries };
        // The DEFAULT: the first path is wiped - the cliff, in the store itself.
        assert_eq!(
            run_group(reuse_limits(6)),
            vec![
                0,
                anchor as usize + 2,
                anchor as usize + 2,
                anchor as usize + 2
            ],
            "at the default cap path 1 restores nothing; the other three keep their tips"
        );
        // The operator's exact override: every path keeps its tip.
        assert_eq!(
            run_group(reuse_limits(16)),
            vec![anchor as usize + 2; 4],
            "with the override every path keeps its tip: no agent re-prefills"
        );
    }

    #[test]
    fn seeded_sampling_matches_solo_batched_reordered_cancelled_and_restored() {
        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let params = SamplingParams::new(0.9, 0.95, 4)
            .unwrap()
            .with_penalties(0.4, 0.6)
            .unwrap();
        let make_gen = |seed: u64, limit: u32| {
            let sampler = Sampler::new(params, seed)
                .with_logit_bias(vec![(1, 0.75)])
                .unwrap();
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), sampler)
                .with_max_tokens(limit)
        };
        let eos: [u32; 0] = [];
        let lim = limits(&eos);

        // 1. Solo decode reference.
        let mut solo_step = Fake::new();
        let mut solo_sess = DecodeSession::default();
        solo_sess
            .prefill(&mut solo_step, &[0, 1, 2], LIMIT)
            .unwrap();
        let mut solo_gen = make_gen(77, 6);
        let solo_toks: Vec<u32> = decode_all(&mut solo_sess, &mut solo_step, &mut solo_gen, &lim)
            .finished_batches()
            .into_iter()
            .flat_map(|b| b.tokens)
            .collect();
        assert_eq!(solo_toks.len(), 6);

        // 2. Prefix-restored decode produces identical tokens (prompt never enters penalty counts).
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 1,
            entries: 4,
        });
        let prefix_prompt = [0, 1];
        let full_prompt = [0, 1, 2];
        let mut cold_step = Fake::new();
        let mut cold_sess = DecodeSession::default();
        cold_sess
            .prefill(&mut cold_step, &prefix_prompt, LIMIT)
            .unwrap();
        assert!(save(&cold_sess, &mut store, &cold_step, &prefix_prompt, 1).unwrap());

        let mut warm_step = Fake::new();
        let mut warm_sess = DecodeSession::default();
        let covered = restore(&mut warm_sess, &mut store, &mut warm_step, &full_prompt, 1).unwrap();
        assert_eq!(covered, prefix_prompt.len());
        warm_sess
            .prefill(&mut warm_step, &full_prompt[covered..], LIMIT)
            .unwrap();
        let mut warm_gen = make_gen(77, 6);
        let warm_toks: Vec<u32> = decode_all(&mut warm_sess, &mut warm_step, &mut warm_gen, &lim)
            .finished_batches()
            .into_iter()
            .flat_map(|b| b.tokens)
            .collect();
        assert_eq!(
            warm_toks, solo_toks,
            "restored prefix must preserve seed+penalty stream"
        );

        // 3. Cancellation of another sampler does not affect independent request state.
        let row = [1.0f32, 1.2, 0.8, 1.1, 0.5];
        let mut other_gen = make_gen(999, 6);
        let _ = other_gen.sampler.sample(&row).unwrap();
        other_gen
            .cancel
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let mut fresh_step = Fake::new();
        let mut fresh_sess = DecodeSession::default();
        fresh_sess
            .prefill(&mut fresh_step, &[0, 1, 2], LIMIT)
            .unwrap();
        let mut fresh_gen = make_gen(77, 6);
        let fresh_toks: Vec<u32> =
            decode_all(&mut fresh_sess, &mut fresh_step, &mut fresh_gen, &lim)
                .finished_batches()
                .into_iter()
                .flat_map(|b| b.tokens)
                .collect();
        assert_eq!(fresh_toks, solo_toks);

        // 4. Batched row sampling in reversed order produces exact same sequence per slot.
        let mut gen_a = make_gen(77, 6);
        let mut gen_b = make_gen(55, 6);
        let mut b_before = make_gen(55, 6);
        let expected_b: Vec<u32> = (0..6)
            .map(|_| b_before.sampler.sample(&row).unwrap())
            .collect();
        let mut step_logits = Fake::new();
        let mut sess_a = DecodeSession::default();
        sess_a.prefill(&mut step_logits, &[0, 1, 2], LIMIT).unwrap();
        let got_a: Vec<u32> = decode_all(&mut sess_a, &mut step_logits, &mut gen_a, &lim)
            .finished_batches()
            .into_iter()
            .flat_map(|b| b.tokens)
            .collect();
        let mut got_b = Vec::new();
        for _ in 0..6 {
            got_b.push(gen_b.sampler.sample(&row).unwrap());
        }
        assert_eq!(got_a, solo_toks);
        assert_eq!(got_b, expected_b);
    }

    #[test]
    fn tenant_namespace_isolates_prefix_store_across_tenants_and_shares_mapped_namespace() {
        let mut slot = PrefixStore::with_limits(StoreLimits {
            roots: 2,
            entries: 4,
        });
        let root = vec![0, 1, 2];
        let tip = vec![0, 1, 2, 3, 4];
        let followup = vec![0, 1, 2, 3, 4, 5];

        // Tenant A populates both a root and a tip under scope "tenant:alpha".
        slot.set_tenant_scope(Some("tenant:alpha"));
        let (step_root, session_root) = held(&root);
        assert!(
            save_as(
                &session_root,
                &mut slot,
                &step_root,
                &root,
                0,
                SaveKind::Root
            )
            .unwrap()
        );
        let (step_tip, session_tip) = held(&tip);
        assert!(save(&session_tip, &mut slot, &step_tip, &tip, 0).unwrap());

        // Tenant B with identical tokens and path MUST miss completely.
        slot.set_tenant_scope(Some("tenant:beta"));
        assert_eq!(slot.uncached_shared(&followup, 0), 0);
        let (mut step_b, mut session_b) = (Fake::new(), DecodeSession::default());
        assert_eq!(
            restore(&mut session_b, &mut slot, &mut step_b, &followup, 0).unwrap(),
            0
        );
        // Tenant B saving the identical tokens keeps its own isolated entry without colliding.
        let (step_b_save, session_b_save) = held(&root);
        assert!(
            save_as(
                &session_b_save,
                &mut slot,
                &step_b_save,
                &root,
                0,
                SaveKind::Root
            )
            .unwrap()
        );
        assert_eq!(slot.roots_len(), 2);

        // Tenant A & C mapped into trusted shared namespace "shared:team" share entries cleanly.
        slot.set_tenant_scope(Some("shared:team"));
        assert_eq!(
            restore(&mut session_b, &mut slot, &mut step_b, &followup, 0).unwrap(),
            0
        );
        let (step_shared, session_shared) = held(&tip);
        assert!(save(&session_shared, &mut slot, &step_shared, &tip, 0).unwrap());

        let (mut step_c, mut session_c) = (Fake::new(), DecodeSession::default());
        slot.set_tenant_scope(Some("shared:team"));
        assert_eq!(
            restore(&mut session_c, &mut slot, &mut step_c, &followup, 0).unwrap(),
            tip.len()
        );

        // Explicit pinned PrefixIdentity helpers produce distinct identities per tenant.
        let id_alpha = PrefixIdentity::pinned("w", "tok", "tpl").with_tenant("alpha");
        let id_beta = PrefixIdentity::pinned("w", "tok", "tpl").with_tenant("beta");
        let id_alpha_dup = PrefixIdentity::pinned("w", "tok", "tpl").with_tenant("alpha");
        assert_ne!(id_alpha, id_beta);
        assert_eq!(id_alpha, id_alpha_dup);
    }

    #[test]
    fn answer_phase_transition_matches_differential_replay_and_conserves_max_tokens() {
        use crate::tokenizer::{ChatProtocol, OutputAssembler, toolcall::Start};

        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let eos: [u32; 0] = [];
        let lim = limits(&eos);

        let mut native_step = Fake::new();
        let mut native_sess = DecodeSession::default();
        native_sess
            .prefill(&mut native_step, &[0, 1], LIMIT)
            .unwrap();
        let mut native_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(5)
                .with_answer_phase_transition(
                    Start::Reasoning,
                    ChatProtocol::GENERIC,
                    vec![6, 7],
                    3,
                );

        let b1 = native_sess
            .decode(&mut native_step, &mut native_gen, &lim)
            .unwrap();
        assert_eq!(b1.tokens, [2]);
        assert_eq!(native_gen.remaining_tokens(), Some(4));

        let b2 = native_sess
            .decode(&mut native_step, &mut native_gen, &lim)
            .unwrap();
        assert_eq!(b2.tokens, [3]);
        assert_eq!(native_gen.remaining_tokens(), Some(3));

        // Transition fires atomically at remaining == 3: emits [6, 7] leaving 7 pending;
        // if the next next_token call fails before consuming pending 7, retrying recovers cleanly
        // without dropping or double-injecting [6, 7].
        let b3 = native_sess
            .decode(&mut native_step, &mut native_gen, &lim)
            .unwrap();
        assert_eq!(b3.tokens, [6, 7]);
        assert_eq!(b3.text, "gh");
        assert_eq!(b3.finish, None);
        assert_eq!(native_gen.remaining_tokens(), Some(1));

        native_step.fail_logits = true;
        assert!(
            native_sess
                .decode(&mut native_step, &mut native_gen, &lim)
                .is_err()
        );
        native_step.fail_logits = false;

        let b4 = native_sess
            .decode(&mut native_step, &mut native_gen, &lim)
            .unwrap();
        assert_eq!(b4.tokens, [0]);
        assert_eq!(b4.text, "a");
        assert_eq!(b4.finish, Some(DecodeFinish::Length));
        assert_eq!(native_gen.remaining_tokens(), Some(0));

        // OutputAssembler sees transition + post-transition answer text across batches and stops cleanly.
        let mut stop_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(8)
                .with_answer_phase_transition(
                    Start::Reasoning,
                    ChatProtocol::GENERIC,
                    vec![6, 7],
                    8,
                );
        let mut stop_step = Fake::new();
        let mut stop_sess = DecodeSession::default();
        stop_sess.prefill(&mut stop_step, &[0, 1], LIMIT).unwrap();
        let mut assembler = OutputAssembler::new(vec!["gha".to_string()]).unwrap();
        let sb1 = stop_sess
            .decode(&mut stop_step, &mut stop_gen, &lim)
            .unwrap();
        assert_eq!(assembler.push_batch(&sb1).unwrap().finish, None);
        let sb2 = stop_sess
            .decode(&mut stop_step, &mut stop_gen, &lim)
            .unwrap();
        let delta = assembler.push_batch(&sb2).unwrap();
        assert_eq!(delta.finish, Some(DecodeFinish::Stop));

        // Greedy differential parity: uninterrupted prefill([0, 1, 2, 3, 6, 7]) + 1 greedy decode.
        let mut replay_step = Fake::new();
        let mut replay_sess = DecodeSession::default();
        replay_sess
            .prefill(&mut replay_step, &[0, 1, 2, 3, 6, 7], LIMIT)
            .unwrap();
        let mut replay_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(1);
        let rb = replay_sess
            .decode(&mut replay_step, &mut replay_gen, &lim)
            .unwrap();
        assert_eq!(rb.tokens, [0]);
        assert_eq!(native_sess.history(), replay_sess.history());
        assert_eq!(native_step.fed, replay_step.fed);

        // Differential parity with non-greedy seeded sampler + penalties:
        // verifies transition tokens update penalty token_counts WITHOUT advancing RNG state,
        // yielding bit-identical state_digest, history, feeds, and post-transition draws.
        let params = SamplingParams::new(0.85, 0.95, 4)
            .unwrap()
            .with_penalties(0.4, 0.6)
            .unwrap();
        let make_pen_sampler = || Sampler::new(params, 123);
        let mut pen_native_step = Fake::new();
        let mut pen_native_sess = DecodeSession::default();
        pen_native_sess
            .prefill(&mut pen_native_step, &[0, 1], LIMIT)
            .unwrap();
        let mut pen_native_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), make_pen_sampler())
                .with_max_tokens(7)
                .with_answer_phase_transition(
                    Start::Reasoning,
                    ChatProtocol::GENERIC,
                    vec![6, 7],
                    5,
                );
        let p1 = pen_native_sess
            .decode(&mut pen_native_step, &mut pen_native_gen, &lim)
            .unwrap();
        let p2 = pen_native_sess
            .decode(&mut pen_native_step, &mut pen_native_gen, &lim)
            .unwrap();
        let rng_before_trans = pen_native_gen.sampler.rng_state();
        // Fires transition [6, 7] atomically (0 RNG draws), then 3 post-transition draws.
        let p3 = pen_native_sess
            .decode(&mut pen_native_step, &mut pen_native_gen, &lim)
            .unwrap();
        assert_eq!(p3.tokens, [6, 7]);
        assert_eq!(
            pen_native_gen.sampler.rng_state(),
            rng_before_trans,
            "transition injection must not advance RNG"
        );
        let p4 = pen_native_sess
            .decode(&mut pen_native_step, &mut pen_native_gen, &lim)
            .unwrap();
        let p5 = pen_native_sess
            .decode(&mut pen_native_step, &mut pen_native_gen, &lim)
            .unwrap();
        let p6 = pen_native_sess
            .decode(&mut pen_native_step, &mut pen_native_gen, &lim)
            .unwrap();

        let mut pen_replay_step = Fake::new();
        let mut pen_replay_sess = DecodeSession::default();
        pen_replay_sess
            .prefill(&mut pen_replay_step, &[0, 1], LIMIT)
            .unwrap();
        let mut pen_replay_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), make_pen_sampler())
                .with_max_tokens(7);
        let rp1 = pen_replay_sess
            .decode(&mut pen_replay_step, &mut pen_replay_gen, &lim)
            .unwrap();
        let rp2 = pen_replay_sess
            .decode(&mut pen_replay_step, &mut pen_replay_gen, &lim)
            .unwrap();
        assert_eq!((&p1.tokens, &p2.tokens), (&rp1.tokens, &rp2.tokens));
        let mut replay_sampler = pen_replay_gen.sampler;
        assert_eq!(replay_sampler.rng_state(), rng_before_trans);
        // Externally injecting [6, 7] updates penalties without advancing RNG:
        let digest_before = replay_sampler.state_digest();
        replay_sampler.observe_external_token(6).unwrap();
        replay_sampler.observe_external_token(7).unwrap();
        assert_eq!(
            replay_sampler.rng_state(),
            rng_before_trans,
            "RNG must not advance on injected transition tokens"
        );
        assert_ne!(
            replay_sampler.state_digest(),
            digest_before,
            "penalty token_counts must update state_digest"
        );
        // Verify uninterrupted prefill of [0, 1, p1, p2, 6, 7] with that exact sampler state matches step-for-step:
        let mut unint_step = Fake::new();
        let mut unint_sess = DecodeSession::default();
        let mut pre = vec![0u32, 1];
        pre.extend_from_slice(&p1.tokens);
        pre.extend_from_slice(&p2.tokens);
        pre.extend_from_slice(&[6, 7]);
        unint_sess.prefill(&mut unint_step, &pre, LIMIT).unwrap();
        let mut unint_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), replay_sampler)
                .with_max_tokens(3);
        let r1 = unint_sess
            .decode(&mut unint_step, &mut unint_gen, &lim)
            .unwrap();
        let r2 = unint_sess
            .decode(&mut unint_step, &mut unint_gen, &lim)
            .unwrap();
        let r3 = unint_sess
            .decode(&mut unint_step, &mut unint_gen, &lim)
            .unwrap();
        assert_eq!(
            (&p4.tokens[..], &p5.tokens[..], &p6.tokens[..]),
            (&r1.tokens[..], &r2.tokens[..], &r3.tokens[..])
        );
        assert_eq!(pen_native_sess.history(), unint_sess.history());
        assert_eq!(pen_native_step.fed, unint_step.fed);
        assert_eq!(
            pen_native_gen.sampler.state_digest(),
            unint_gen.sampler.state_digest()
        );
    }

    #[test]
    fn answer_phase_transition_respects_cancellation_and_advances_grammar_constraints() {
        use crate::tokenizer::{
            ChatProtocol, OutputConstraintKind, compile_output_constraint, toolcall::Start,
        };

        // 1. Pre-cleanup non-mutation cancellation verification: use an audit stepper that logs
        // every feed/reset event persistently so we assert ZERO mutation happened BEFORE end() reset.
        struct AuditStepper {
            inner: Fake,
            pre_reset_fed: Vec<Vec<u32>>,
        }
        impl TokenStepper for AuditStepper {
            const OPERATION: &'static str = "audit_cancel";
            fn feed(&mut self, token: u32) -> Result<()> {
                self.inner.feed(token)
            }
            fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
                self.inner.feed_rows(tokens)
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
                self.inner.logits(token)
            }
            fn fed(&self) -> usize {
                self.inner.fed()
            }
            fn reset(&mut self) -> Result<()> {
                self.pre_reset_fed.push(self.inner.fed.clone());
                self.inner.reset()
            }
        }

        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let eos: [u32; 0] = [];
        let lim = limits(&eos);
        let mut cancel_step = AuditStepper {
            inner: Fake::new(),
            pre_reset_fed: Vec::new(),
        };
        let mut cancel_sess = DecodeSession::default();
        cancel_sess
            .prefill(&mut cancel_step, &[0, 1], LIMIT)
            .unwrap();
        let mut cancel_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(3)
                .with_answer_phase_transition(
                    Start::Reasoning,
                    ChatProtocol::GENERIC,
                    vec![6, 7],
                    3,
                );
        cancel_gen.cancel.store(true, Ordering::SeqCst);
        // Even BEFORE decode()/end() runs, cancellation immediately suppresses transition trigger
        // and keeps history/remaining/batches intact.
        assert_eq!(cancel_gen.pending_answer_transition(), None);
        assert_eq!(cancel_gen.remaining_tokens(), Some(3));
        assert_eq!(cancel_sess.history(), &[0, 1]);

        let cancelled = cancel_sess
            .decode(&mut cancel_step, &mut cancel_gen, &lim)
            .unwrap();
        assert!(cancelled.tokens.is_empty());
        assert_eq!(cancelled.finish, Some(DecodeFinish::Cancelled));
        assert_eq!(
            cancel_step.pre_reset_fed,
            vec![vec![0]],
            "state BEFORE reset never saw transition tokens"
        );
        assert_eq!(cancel_step.inner.batches, vec![vec![0]]);
        assert_eq!(cancel_step.inner.resets, 1);
        assert_eq!(cancel_gen.remaining_tokens(), Some(3));
        assert!(cancel_sess.history().is_empty());

        // 2. Grammar constraint updates cleanly when transition tokens cross reasoning close.
        let json_tok_spec = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":0,"content":"<eos>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":1,"content":"</think>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"<eos>":0,"</think>":1,"{":2,"}":3,"\"":4,"a":5,":":6,"1":7},"merges":[]}}"#;
        let g_tok = Tokenizer::from_bytes(json_tok_spec.as_bytes()).unwrap();
        let eos_ids = [0u32];
        let g_lim = Limits {
            eos: &eos_ids,
            sampler_vocab: g_tok.vocab_size() as usize,
            context_limit: LIMIT,
        };
        let ctrl = compile_output_constraint(
            &OutputConstraintKind::JsonObject,
            ChatProtocol::GENERIC,
            Start::Reasoning,
            true,
            &g_tok,
            &eos_ids,
        )
        .unwrap();
        let sampler = Sampler::greedy().with_lazy_grammar(ctrl);
        let mut g_step = Fake::new();
        let mut g_sess = DecodeSession::default();
        g_sess.prefill(&mut g_step, &[5], LIMIT).unwrap(); // token "a" inside reasoning
        let mut g_gen = GenerationState::with_sampler(IncrementalDecoder::new(&g_tok), sampler)
            .with_max_tokens(3)
            .with_answer_phase_transition(Start::Reasoning, ChatProtocol::GENERIC, vec![1], 3);
        let gb1 = g_sess.decode(&mut g_step, &mut g_gen, &g_lim).unwrap();
        assert_eq!(
            gb1.tokens,
            [1],
            "transition </think> token emitted atomically first"
        );
        let gb2 = g_sess.decode(&mut g_step, &mut g_gen, &g_lim).unwrap();
        assert_eq!(
            gb2.tokens[0], 2,
            "after </think>, JsonObject grammar must permit '{{' (token 2)"
        );
    }

    #[test]
    fn answer_phase_extension_grants_bounded_extra_budget_only_on_exhaustion_in_reasoning() {
        use crate::tokenizer::{ChatProtocol, toolcall::Start};

        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let eos = [7u32];
        let lim = limits(&eos);

        let mut step = Fake::new();
        let mut sess = DecodeSession::default();
        sess.prefill(&mut step, &[0, 1], LIMIT).unwrap();
        // max_tokens = 2 inside reasoning; on exhaustion at token 2, extend by |T_trans|(1) + 2 = 3.
        let mut ext_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(2)
                .with_answer_phase_extension(Start::Reasoning, ChatProtocol::GENERIC, vec![5], 2);

        let b1 = sess.decode(&mut step, &mut ext_gen, &lim).unwrap();
        assert_eq!((b1.tokens.as_slice(), b1.finish), (&[2][..], None));

        let b2 = sess.decode(&mut step, &mut ext_gen, &lim).unwrap();
        // Token #2 reached max_tokens=2 inside reasoning -> granted +3 (still None, not Length!).
        assert_eq!((b2.tokens.as_slice(), b2.finish), (&[3][..], None));
        assert_eq!(ext_gen.remaining_tokens(), Some(3));

        // Next decode injects transition token [5] atomically (from feed [3]); then decodes 6, then EOS 7.
        let b3 = sess.decode(&mut step, &mut ext_gen, &lim).unwrap();
        assert_eq!((b3.tokens.as_slice(), b3.finish), (&[5][..], None));
        assert_eq!(ext_gen.remaining_tokens(), Some(2));

        let b4 = sess.decode(&mut step, &mut ext_gen, &lim).unwrap();
        assert_eq!((b4.tokens.as_slice(), b4.finish), (&[6][..], None));
        assert_eq!(ext_gen.remaining_tokens(), Some(1));

        // Final decode emits EOS token [7] and stops cleanly.
        let b5 = sess.decode(&mut step, &mut ext_gen, &lim).unwrap();
        assert_eq!(
            (b5.tokens.as_slice(), b5.finish),
            (&[7][..], Some(DecodeFinish::Stop))
        );

        // If reasoning closed naturally before max_tokens=2, NO extension is granted (ends Length at 2).
        let mut closed_step = Fake::new();
        let mut closed_sess = DecodeSession::default();
        closed_sess
            .prefill(&mut closed_step, &[0, 1], LIMIT)
            .unwrap();
        let mut closed_gen =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(2)
                .with_answer_phase_extension(Start::Reasoning, ChatProtocol::GENERIC, vec![5], 2);
        closed_gen.record_text_piece("</think>answer");
        let c1 = closed_sess
            .decode(&mut closed_step, &mut closed_gen, &lim)
            .unwrap();
        assert_eq!(c1.finish, None);
        let c2 = closed_sess
            .decode(&mut closed_step, &mut closed_gen, &lim)
            .unwrap();
        assert_eq!(c2.finish, Some(DecodeFinish::Length));
        assert_eq!(closed_gen.remaining_tokens(), Some(0));
    }

    #[test]
    #[ignore = "release benchmark probe for PrefixStore radix-index scaling"]
    fn prefix_store_radix_scale_probe() {
        const SHARED: usize = 4_096;
        const TAIL: usize = 64;
        for &n in &[256usize, 1_024, 4_096] {
            let mut store = PrefixStore::<u64, u8>::with_limits(StoreLimits {
                roots: 4,
                entries: n + n / 16 + 8,
            });
            let mut base_key: Vec<u32> = (0..SHARED as u32).collect();
            let mut keys: Vec<Vec<u32>> = Vec::with_capacity(n);
            for i in 0..n {
                base_key.truncate(SHARED);
                for j in 0..TAIL {
                    base_key.push(100_000 + (i as u32).wrapping_mul(131).wrapping_add(j as u32));
                }
                if i % 16 == 0 {
                    // Add an interior branch point so evict_lru_one tests all tiers (0/1/2/3).
                    let short = base_key[..SHARED - (i % 64)].to_vec();
                    let _ = store.save_loaded(
                        &short,
                        short[short.len() - 1],
                        0,
                        SaveKind::Periodic,
                        i as u64,
                    );
                }
                let kind = if i % 4 == 0 {
                    SaveKind::Periodic
                } else {
                    SaveKind::Tip
                };
                assert!(
                    store
                        .save_loaded(&base_key, base_key[base_key.len() - 1], 0, kind, i as u64)
                        .unwrap()
                );
                keys.push(base_key.clone());
            }
            let mut query = keys[n - 1].clone();
            query.push(999_999);
            let iters = if n <= 1_024 { 50 } else { 20 };

            let t0 = std::time::Instant::now();
            let mut last_cand = None;
            for _ in 0..iters {
                last_cand = store.restore_candidate(&query, &0);
            }
            let cand_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;

            let t1 = std::time::Instant::now();
            let mut last_uncached = 0;
            for _ in 0..iters {
                last_uncached = store.uncached_shared(&query, 0);
            }
            let uncached_us = t1.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;

            let dup_key = &keys[n / 2];
            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                assert!(store.use_duplicate(dup_key, &0, SaveKind::Tip).unwrap());
            }
            let dup_us = t2.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;

            let (evict_ms, evicted_id) =
                if n <= 1_024 || std::env::var_os("FIFI_PROBE_EVICT_4096").is_some() {
                    let before: std::collections::HashSet<u64> =
                        store.lru.iter().map(|s| s.id).collect();
                    let t3 = std::time::Instant::now();
                    let ok = store.evict_lru_one(None);
                    let ms = t3.elapsed().as_secs_f64() * 1_000.0;
                    assert!(ok);
                    let dropped = before
                        .into_iter()
                        .find(|id| !store.lru.iter().any(|s| s.id == *id));
                    (ms, dropped)
                } else {
                    (-1.0, None)
                };
            println!(
                "n={n} shared={SHARED} tail={TAIL} cand_id={last_cand:?} uncached={last_uncached} \
                 candidates_us={cand_us:.3} uncached_us={uncached_us:.3} dup_us={dup_us:.3} \
                 evict_ms={evict_ms:.3} evicted_id={evicted_id:?} lru_after={}",
                store.entries_len()
            );
        }
    }

    #[test]
    fn radix_index_stays_in_sync_across_tenants_paths_promotions_and_evictions() {
        use crate::family::prefix_index::TokenPrefixIndex;
        let assert_in_sync = |s: &PrefixStore<u64, u8>| {
            let r_cnt: usize = s.index.roots.values().map(TokenPrefixIndex::len).sum();
            let l_cnt: usize = s.index.lru.values().map(TokenPrefixIndex::len).sum();
            assert_eq!(r_cnt, s.roots.len(), "root radix count diverged");
            assert_eq!(l_cnt, s.lru.len(), "lru radix count diverged");
        };

        let mut s = PrefixStore::<u64, u8>::with_limits(StoreLimits {
            roots: 2,
            entries: 8,
        })
        .with_recent_longer_protection()
        .with_blocks_per_lineage();

        // Tenant A, path 0: root [1,2], periodic [1,2,3], tip [1,2,3,4], block [1,2,5].
        s.set_tenant_scope(Some("tenant-a"));
        assert!(s.save_loaded(&[1, 2], 2, 0, SaveKind::Root, 10).unwrap());
        assert!(
            s.save_loaded(&[1, 2, 3], 3, 0, SaveKind::Periodic, 20)
                .unwrap()
        );
        assert!(
            s.save_loaded(&[1, 2, 3, 4], 4, 0, SaveKind::Tip, 30)
                .unwrap()
        );
        assert!(
            s.save_loaded(&[1, 2, 7], 7, 0, SaveKind::Block, 40)
                .unwrap()
        );
        // Promote [1,2,3] to Root (exercises lru -> root reindex).
        assert_eq!(s.use_duplicate(&[1, 2, 3], &0, SaveKind::Root), Some(true));
        // Tenant A, path 1: same key [1,2,5] gets replaced when Tip [1,2,5] arrives on path 0.
        assert!(
            s.save_loaded(&[1, 2, 5], 5, 1, SaveKind::Periodic, 50)
                .unwrap()
        );
        // Tenant B, path 0: shares prefix [1,2] and key [1,2,5] — must stay isolated.
        s.set_tenant_scope(Some("tenant-b"));
        assert!(s.save_loaded(&[1, 2, 5], 5, 0, SaveKind::Tip, 60).unwrap());
        assert!(
            s.save_loaded(&[1, 2, 5, 6], 6, 0, SaveKind::Periodic, 70)
                .unwrap()
        );
        assert_in_sync(&s);

        // Tenant A queries must never see tenant B's entries.
        s.set_tenant_scope(Some("tenant-a"));
        assert_eq!(s.uncached_shared(&[1, 2, 5, 6, 7], 0), 3);
        assert_eq!(s.longest_candidate_len(&[1, 2, 3, 4, 9], &0), Some(4));
        assert_eq!(s.snapshot_for(&[1, 2, 5], &1), Some(&50));
        // Tip on path 0 replaces same-key path 1 within tenant-a only.
        assert!(s.save_loaded(&[1, 2, 5], 5, 0, SaveKind::Tip, 80).unwrap());
        assert_eq!(s.snapshot_for(&[1, 2, 5], &1), None);
        assert_eq!(s.snapshot_for(&[1, 2, 5], &0), Some(&80));
        assert_in_sync(&s);

        // Verify tenant B isolation and remove_lru_key.
        s.set_tenant_scope(Some("tenant-b"));
        assert_eq!(s.snapshot_for(&[1, 2, 5], &0), Some(&60));
        assert!(s.remove_lru_key(&[1, 2, 5]));
        assert_eq!(s.snapshot_for(&[1, 2, 5], &0), None);
        assert_in_sync(&s);

        // Verify take_tip_if, drop_above, retain_path, and full eviction keep index in sync.
        s.set_tenant_scope(Some("tenant-a"));
        assert_eq!(s.take_tip_if(&[1, 2, 3, 4, 9], &0, |_| true), Some(30));
        assert_in_sync(&s);
        s.drop_above(3);
        assert_in_sync(&s);
        s.retain_path(&0);
        assert_in_sync(&s);
        while s.evict_lru_one(None) {
            assert_in_sync(&s);
        }
        assert_eq!(s.entries_len(), 0);
        assert_in_sync(&s);

        // Verify shared Kept::contiguous_bytes zero-copy single-part borrow, multi-part join,
        // empty slice, and length mismatch error.
        let empty = super::Kept {
            rows: 0,
            parts: Vec::new(),
        };
        assert!(empty.contiguous_bytes("t", 0).unwrap().is_empty());
        let single = super::Kept {
            rows: 1,
            parts: vec![vec![1, 2, 3, 4]],
        };
        let borrowed = single.contiguous_bytes("t", 4).unwrap();
        assert!(matches!(borrowed, std::borrow::Cow::Borrowed(_)));
        assert!(std::ptr::eq(borrowed.as_ref(), single.parts[0].as_slice()));
        let multi = super::Kept {
            rows: 2,
            parts: vec![vec![1, 2], vec![3, 4, 5]],
        };
        let owned = multi.contiguous_bytes("t", 5).unwrap();
        assert!(matches!(owned, std::borrow::Cow::Owned(_)));
        assert_eq!(owned.as_ref(), &[1, 2, 3, 4, 5]);
        assert!(multi.contiguous_bytes("t", 4).is_err());
    }

    #[test]
    fn save_finished_prefix_parks_decoded_turn_and_preserves_prefill_contract() {
        let mut store: PrefixStore<Vec<u32>, u32> = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        });
        let mut session = DecodeSession::default();
        let mut model = Fake::new();
        let prompt = [1u32, 2, 3];
        session.prefill(&mut model, &prompt, LIMIT).unwrap();
        // Unfinished session is rejected by save_finished_prefix.
        assert!(matches!(
            session.save_finished_prefix(&mut store, &prompt, 0, model.fed(), || Ok(model
                .fed
                .clone())),
            Err(EngError::BadRequest(_))
        ));
        let mut job = generation().with_max_tokens(2);
        let batches =
            decode_all(&mut session, &mut model, &mut job, &limits(&EOS_NONE)).finished_batches();
        assert_eq!(batches.last().unwrap().finish, Some(DecodeFinish::Length));
        assert!(session.is_finished());
        let key = session.history().to_vec();
        let fed = model.fed();
        assert_eq!(fed + 1, key.len());
        assert!(session.pending().is_some());

        // Prefill-only save_prefix still refuses finished sessions.
        assert!(matches!(
            session.save_prefix(&mut store, &key, 0, fed, SaveKind::Tip, || Ok(model
                .fed
                .clone())),
            Err(EngError::BadRequest(_))
        ));
        // Wrong fed count or wrong key is rejected.
        assert!(matches!(
            session.save_finished_prefix(&mut store, &key, 0, fed.saturating_sub(1), || Ok(
                Vec::new()
            )),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            session.save_finished_prefix(&mut store, &prompt, 0, fed, || Ok(Vec::new())),
            Err(EngError::BadRequest(_))
        ));
        // Valid finished decoded turn saves cleanly as Tip and restores into a fresh session.
        assert!(
            session
                .save_finished_prefix(&mut store, &key, 0, fed, || Ok(model.fed.clone()))
                .unwrap()
        );
        assert_eq!(store.entries_len(), 1);
        let mut extended = key.clone();
        extended.push(6);
        let mut next = DecodeSession::default();
        let mut restored_state = Vec::new();
        let covered = next
            .restore_prefix(&mut store, &extended, 0, |saved| {
                restored_state = saved.clone();
                Ok(())
            })
            .unwrap();
        assert_eq!(covered, key.len());
        assert_eq!(restored_state, model.fed);
        assert_eq!(next.pending(), session.pending());
        assert!(!next.is_finished());

        // EOS-finished turn clears pending, so save_finished_prefix refuses it.
        let mut eos_session = DecodeSession::default();
        let mut eos_model = EosStep { eos: 7, fed: 0 };
        eos_session.prefill(&mut eos_model, &[1, 2], LIMIT).unwrap();
        let mut eos_job = generation().with_max_tokens(4);
        let eos_batches = decode_all(
            &mut eos_session,
            &mut eos_model,
            &mut eos_job,
            &limits(&[7]),
        )
        .finished_batches();
        assert_eq!(eos_batches[0].finish, Some(DecodeFinish::Stop));
        assert!(eos_session.is_finished());
        assert_eq!(eos_session.pending(), None);
        let eos_key = eos_session.history().to_vec();
        assert!(matches!(
            eos_session
                .save_finished_prefix(&mut store, &eos_key, 0, eos_model.fed(), || Ok(Vec::new())),
            Err(EngError::BadRequest(_))
        ));
    }
}
