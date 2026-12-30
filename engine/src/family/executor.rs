//! The scripted test fake for the `ExecutorOps` seam lives in `crate::exec_fake`.

use crate::EngError;
use crate::family::kv_disk::PumpPhase;
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::sampler::{Sampler, TokenLogprob};
use crate::family::scoring::{CompactRow, ScoreOutput, ScoreRequest, score_row};
use crate::family::session::{
    self, DecodeSession, Kept, Limits, PrefixStore, SaveKind, SnapshotBudget, StoreLimits,
    TokenStepper,
};
use crate::family::session_park::{AnchorKind, ParkReason, SessionParkTelemetry};
use crate::family::speculate::budget::DraftBudget;
use crate::family::speculate::driver::{Drafter, Speculator, WindowModel};
use crate::family::step::state_disk::{StepDiskStats, StepDiskTier};
use crate::sched::job::{PrefillBankReport, PrefixHit, PrefixReport};
use crate::sched::worker::Engine;
use crate::tokenizer::toolcall::{Start, ToolCallParser, ToolSchemas};
use crate::tokenizer::{ChatProtocol, DecodeBatch, IncrementalDecoder, TokenizerBundle};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

type Result<T> = std::result::Result<T, EngError>;

/// What the batch worker does beyond its shared rules, per executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchPolicy {
    /// While no stream decodes, a tick feeds each cold prompt a whole planned piece, for up to
    /// this many cold prompts. 1 keeps the shared budget of one piece per tick for all of them.
    pub(crate) idle_pieces: usize,
    /// A pooled session that idled this long is released, while one session stays for an idle
    /// engine. `None` keeps every session for the life of the engine.
    pub(crate) idle_trim: Option<std::time::Duration>,
}

impl Default for BatchPolicy {
    fn default() -> Self {
        Self {
            idle_pieces: 1,
            idle_trim: None,
        }
    }
}

/// The most cold prompts that take a whole piece in one idle tick for an executor that opts in.
pub(crate) const IDLE_PIECES_PER_TICK: usize = 8;

/// Engine handle, tokenizer bundle, and admitted context limit returned by a family factory.
pub struct StartedEngine {
    /// The engine thread. The caller stops it with `Engine::shutdown`.
    pub engine: Engine,
    pub bundle: TokenizerBundle,
    pub context_limit: u32,
}

/// How long a batch engine sits with no request before it keeps one session. A chat user pauses for
/// seconds between turns, so a pool that outlives that spares the next burst its allocations. A
/// pool that outlives minutes holds a burst's memory for the life of the process. Seven sessions on
/// a Bolt engine are 6.5 GiB.
pub(crate) const DEFAULT_SESSION_IDLE_TRIM: std::time::Duration =
    std::time::Duration::from_secs(30);

/// Causal L1 repetition detector aligned with `arc_signals::StreamingSignals::_count_line`
/// (`max_line_repeat >= 4` on trimmed lines `> 20` bytes) for comparator E (`FIFI_R2_ADAPTIVE_EARLY`).
struct AdaptiveEarlyL1 {
    partial_line: String,
    line_counts: Vec<(u64, u16)>,
    max_line_repeat: u16,
}

impl AdaptiveEarlyL1 {
    const MIN_LINE_BYTES: usize = 20;
    const REPEAT_TRIGGER: u16 = 4;
    const MAX_TRACKED_LINES: usize = 32;

    fn new() -> Self {
        Self {
            partial_line: String::new(),
            line_counts: Vec::new(),
            max_line_repeat: 0,
        }
    }

    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn push_piece(&mut self, piece: &str) {
        self.partial_line.push_str(piece);
        while let Some(pos) = self.partial_line.find('\n') {
            let trimmed = self.partial_line[..pos].trim();
            if trimmed.len() > Self::MIN_LINE_BYTES {
                let key = Self::fnv1a64(trimmed.as_bytes());
                if let Some((_, count)) = self.line_counts.iter_mut().find(|(k, _)| *k == key) {
                    *count = count.saturating_add(1);
                    if *count > self.max_line_repeat {
                        self.max_line_repeat = *count;
                    }
                } else {
                    if self.line_counts.len() >= Self::MAX_TRACKED_LINES {
                        self.line_counts.remove(0);
                    }
                    self.line_counts.push((key, 1));
                    self.max_line_repeat = self.max_line_repeat.max(1);
                }
            }
            self.partial_line.drain(..=pos);
        }
        // Cap unbounded lines without newlines to avoid unbounded string growth.
        if self.partial_line.len() > 1024 {
            let cut = self.partial_line.len() - 512;
            let mut safe = cut;
            while safe < self.partial_line.len() && !self.partial_line.is_char_boundary(safe) {
                safe += 1;
            }
            self.partial_line.drain(..safe);
        }
    }

    fn stalled(&self) -> bool {
        self.max_line_repeat >= Self::REPEAT_TRIGGER
    }
}

/// Worker-side deterministic reasoning-phase & state-preserving transition config (opt-in R2).
pub(crate) struct AnswerPhaseTransition {
    parser: ToolCallParser,
    transition_tokens: Vec<u32>,
    trigger_at_remaining: u32,
    extend_on_exhaust: u32,
    adaptive_l1: Option<AdaptiveEarlyL1>,
    transition_injected: bool,
}

impl AnswerPhaseTransition {
    pub(crate) fn new(
        start: Start,
        protocol: ChatProtocol,
        transition_tokens: Vec<u32>,
        trigger_at_remaining: u32,
        extend_on_exhaust: u32,
        adaptive_early: bool,
    ) -> Self {
        Self {
            parser: ToolCallParser::for_protocol(start, ToolSchemas::default(), "", protocol),
            transition_tokens,
            trigger_at_remaining,
            extend_on_exhaust,
            adaptive_l1: adaptive_early.then(AdaptiveEarlyL1::new),
            transition_injected: false,
        }
    }
}

/// Per-job generation state. The executor feeds the decoder inside `decode`.
pub(crate) struct GenerationState {
    pub(crate) decoder: IncrementalDecoder,
    pub(crate) cancel: Arc<AtomicBool>,
    /// The sampler of this job. The executor draws from it inside `decode`.
    pub(crate) sampler: Sampler,
    /// Reset on each generation the worker creates, including on prefix hits.
    pub(crate) draft_budget: DraftBudget,
    max_tokens: Option<u32>,
    /// The minimum number of non-EOS tokens before EOS may end the job. Zero disables the floor.
    min_tokens: u32,
    generated: u32,
    logprobs_tx: Option<tokio::sync::mpsc::UnboundedSender<Vec<TokenLogprob>>>,
    phase_transition: Option<AnswerPhaseTransition>,
}

impl GenerationState {
    pub(crate) fn new(decoder: IncrementalDecoder) -> Self {
        Self::with_sampler(decoder, Sampler::greedy())
    }

    /// Builds a placeholder state for non-sampling jobs such as `POST /v1/decision`.
    pub(crate) fn non_sampling(decoder: IncrementalDecoder) -> Self {
        Self::new(decoder)
    }

    pub(crate) fn with_sampler(decoder: IncrementalDecoder, sampler: Sampler) -> Self {
        Self {
            decoder,
            cancel: Arc::new(AtomicBool::new(false)),
            sampler,
            draft_budget: DraftBudget::default(),
            max_tokens: None,
            min_tokens: 0,
            generated: 0,
            logprobs_tx: None,
            phase_transition: None,
        }
    }

    /// Arms worker-side phase-tracked answer reservation inside existing `max_tokens`.
    pub(crate) fn with_answer_phase_transition(
        mut self,
        start: Start,
        protocol: ChatProtocol,
        transition_tokens: Vec<u32>,
        trigger_at_remaining: u32,
    ) -> Self {
        if !transition_tokens.is_empty() && trigger_at_remaining > transition_tokens.len() as u32 {
            self.phase_transition = Some(AnswerPhaseTransition::new(
                start,
                protocol,
                transition_tokens,
                trigger_at_remaining,
                0,
                false,
            ));
        }
        self
    }

    /// Arms worker-side causal L1 adaptive early finalization (Comparator E) with fallback reserve.
    pub(crate) fn with_answer_phase_adaptive(
        mut self,
        start: Start,
        protocol: ChatProtocol,
        transition_tokens: Vec<u32>,
        trigger_at_remaining: u32,
    ) -> Self {
        if !transition_tokens.is_empty() && trigger_at_remaining > transition_tokens.len() as u32 {
            self.phase_transition = Some(AnswerPhaseTransition::new(
                start,
                protocol,
                transition_tokens,
                trigger_at_remaining,
                0,
                true,
            ));
        }
        self
    }

    /// Opt-in experimental R2 comparator (`+R` extra answer tokens only on exhaustion in reasoning).
    pub(crate) fn with_answer_phase_extension(
        mut self,
        start: Start,
        protocol: ChatProtocol,
        transition_tokens: Vec<u32>,
        extra_answer_tokens: u32,
    ) -> Self {
        if !transition_tokens.is_empty() && extra_answer_tokens > 0 {
            self.phase_transition = Some(AnswerPhaseTransition::new(
                start,
                protocol,
                transition_tokens,
                0,
                extra_answer_tokens,
                false,
            ));
        }
        self
    }

    /// Grants a one-shot answer-generation extension at `max_tokens` exhaustion while still
    /// inside reasoning, bounded by `max_context_remaining` and suppressing further extension.
    pub(crate) fn maybe_extend_answer_on_exhaust(&mut self, max_context_remaining: usize) -> bool {
        let Some(t) = &mut self.phase_transition else {
            return false;
        };
        if t.transition_injected
            || t.extend_on_exhaust == 0
            || self.cancel.load(std::sync::atomic::Ordering::SeqCst)
            || !t.parser.in_reasoning()
        {
            return false;
        }
        let Some(limit) = self.max_tokens else {
            return false;
        };
        if self.generated != limit {
            return false;
        }
        let grant = (t.transition_tokens.len() as u32).saturating_add(t.extend_on_exhaust);
        if max_context_remaining < grant as usize {
            return false;
        }
        let Some(new_limit) = limit.checked_add(grant) else {
            return false;
        };
        self.max_tokens = Some(new_limit);
        t.trigger_at_remaining = grant;
        t.extend_on_exhaust = 0;
        true
    }

    pub(crate) fn record_text_piece(&mut self, piece: &str) {
        if let Some(t) = &mut self.phase_transition
            && !piece.is_empty()
        {
            let _ = t.parser.push(piece);
            if t.parser.in_reasoning()
                && let Some(l1) = &mut t.adaptive_l1
            {
                l1.push_piece(piece);
            }
        }
    }

    pub(crate) fn pending_answer_transition(&self) -> Option<&[u32]> {
        let t = self.phase_transition.as_ref()?;
        if t.transition_injected
            || self.cancel.load(std::sync::atomic::Ordering::SeqCst)
            || !t.parser.in_reasoning()
        {
            return None;
        }
        let rem = self.remaining_tokens()?;
        let trans_len = t.transition_tokens.len() as u32;
        if rem <= t.trigger_at_remaining && rem >= trans_len {
            return Some(&t.transition_tokens);
        }
        if let (Some(l1), Some(limit)) = (&t.adaptive_l1, self.max_tokens)
            && l1.stalled()
            && u64::from(self.generated).saturating_mul(4) >= u64::from(limit).saturating_mul(3)
            && rem > trans_len
        {
            return Some(&t.transition_tokens);
        }
        None
    }

    /// Context cells required by `decode`: `history_len` plus any pending transition rows.
    pub(crate) fn decode_room_needed(&self, history_len: usize) -> usize {
        history_len.saturating_add(self.pending_answer_transition().map_or(0, <[u32]>::len))
    }

    /// Speculative standdown guard ensuring drafts never cross a pending or imminent answer-phase transition.
    pub(crate) fn should_standdown_for_answer_transition(&self, draft_cap: usize) -> bool {
        let Some(t) = self.phase_transition.as_ref() else {
            return false;
        };
        if t.transition_injected || !t.parser.in_reasoning() {
            return false;
        }
        if self.pending_answer_transition().is_some() {
            return true;
        }
        let Some(rem) = self.remaining_tokens() else {
            return false;
        };
        let cap = u32::try_from(draft_cap).unwrap_or(u32::MAX);
        if t.trigger_at_remaining > 0 && rem <= t.trigger_at_remaining.saturating_add(cap) {
            return true;
        }
        if t.adaptive_l1.is_some()
            && let Some(limit) = self.max_tokens
            && u64::from(self.generated)
                .saturating_add(u64::from(cap))
                .saturating_mul(4)
                >= u64::from(limit).saturating_mul(3)
        {
            return true;
        }
        if t.extend_on_exhaust > 0 && rem <= cap {
            return true;
        }
        false
    }

    pub(crate) fn mark_answer_transition_injected(&mut self) {
        if let Some(t) = &mut self.phase_transition {
            t.transition_injected = true;
        }
    }

    /// Attaches an unbounded logprob batch sender wired by `Job::new` with `logprobs` armed.
    pub(crate) fn set_logprobs_sender(
        &mut self,
        tx: tokio::sync::mpsc::UnboundedSender<Vec<TokenLogprob>>,
    ) {
        self.logprobs_tx = Some(tx);
    }

    /// Flushes newly sampled `TokenLogprob` records to `JobHandle` before sending `JobEvent::Batch`.
    pub(crate) fn flush_logprobs(&mut self) {
        if let Some(tx) = &self.logprobs_tx {
            let batch = self.sampler.take_logprobs();
            if !batch.is_empty() {
                let _ = tx.send(batch);
            }
        }
    }

    /// A limit of zero ends the job on its first `decode` call.
    pub(crate) fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Suppresses EOS until `min_tokens` non-EOS tokens have been generated. The admission path
    /// clamps this to the effective `max_tokens`, so the floor never contradicts the cap.
    pub(crate) fn with_min_tokens(mut self, min_tokens: u32) -> Self {
        self.min_tokens = min_tokens;
        self
    }

    /// The non-EOS tokens still needed before EOS may end the job.
    pub(crate) fn min_tokens_remaining(&self) -> u32 {
        self.min_tokens.saturating_sub(self.generated)
    }

    pub(crate) fn remaining_tokens(&self) -> Option<u32> {
        self.max_tokens
            .map(|limit| limit.saturating_sub(self.generated))
    }

    /// The tokens that count toward `max_tokens`. An EOS token never counts.
    pub(crate) fn record_generated(&mut self, count: u32) {
        self.generated = self.generated.saturating_add(count);
    }
}

pub(crate) enum PrefillPairOutcome {
    Declined,
    Completed,
    Cancelled,
}

/// Execution phase passed to [`ExecutorOps::background_step_phase`] so background disk
/// write-behind can match its emission budget to decode, prefill, or idle ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BackgroundPhase {
    Decode,
    Prefill,
    Idle,
}

/// Opt-out switch for non-blocking asynchronous NVMe promotion + copy-stream H2D restoration.
/// Default is ON. Set `FIFI_ASYNC_DISK_PROMOTE=0`/`false`/`off`/`no` for synchronous rollback.
pub(crate) const ASYNC_DISK_PROMOTE_VAR: &str = "FIFI_ASYNC_DISK_PROMOTE";

pub(crate) fn async_disk_promote_enabled() -> bool {
    crate::env_switch::rollback_default_on(ASYNC_DISK_PROMOTE_VAR)
}

/// Opt-in per-request prefix save/restore timing trace (`FIFI_PREFIX_RESTORE_TIMING=1`). Default is
/// off. Emits one compact JSON line per save/restore splitting match vs state restore.
pub(crate) fn prefix_restore_timing_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("FIFI_PREFIX_RESTORE_TIMING").is_some_and(|v| v == "1"))
}

/// Outcome of attempting to start an asynchronous background NVMe promotion for a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsyncDiskPromoteStart {
    /// No background disk read is needed (or async promotion is off). Proceed synchronously.
    NotNeeded,
    /// Concurrent reader cap reached, same prefix is already loading, or combined landing memory
    /// exceeds host room. Caller should wait and retry.
    Busy,
    /// Background NVMe read + SHA-256 check has started under this opaque promotion ID.
    Started(u64),
}

/// Shared KV cell capacity bounds published by session-pooling executors for pre-stream
/// admission and SLO slot-wait estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SessionCapacityBounds {
    /// Total KV cells shared across concurrent sessions (`CellPool::total`).
    pub(crate) total_cells: usize,
    /// Maximum KV cells a single session can obtain with no other live sessions holding VRAM.
    pub(crate) max_session_cells: usize,
}

/// The calls the engine worker makes on an executor, in the worker's call order. `check_prompt`
/// comes first. The worker asks it at the start of every job, before it resets a session or feeds a
/// token. Thus a prompt that cannot fit is refused before any engine work.
pub(crate) trait ExecutorOps {
    type Session;
    /// Existing executors keep their single-session path.
    fn max_seqs(&self) -> usize {
        1
    }
    /// Allocates independent mutable state on this executor's engine thread.
    fn new_session(&mut self) -> Result<Self::Session> {
        Err(EngError::BadRequest(
            "this executor does not support independent batch sessions".into(),
        ))
    }
    /// Advances a row-ordered window. Outer errors invalidate every affected session. Inner errors
    /// refuse only that row before its feed. A Backend error at either level is terminal before any
    /// publication. This default never simulates batching.
    fn decode_window(
        &mut self,
        _sessions: &mut [&mut Self::Session],
        _generations: &mut [&mut GenerationState],
    ) -> Result<Vec<Result<DecodeBatch>>> {
        Err(EngError::BadRequest(
            "this executor does not support decode windows".into(),
        ))
    }
    /// Whether every token this executor commits is drawn through the job's `Sampler` or a device
    /// shortcut. That shortcut stands down while a constraint is attached
    /// (`Sampler::blocks_device_draw`). A `true` return value means the executor enforces a
    /// request's output constraint (`response_format`, `text.format`, or a forced `tool_choice`).
    /// An executor that emits tokens without consulting the sampler says `false`. The workers then
    /// refuse a constrained request instead of answering it with unconstrained text.
    ///
    /// The default is `true` for host-checked executors whose sampler enforces the constraint. Two
    /// kinds of executors override this to `false`. These are executors that script tokens without
    /// the sampler (`fake`) and backends not yet qualified on hardware (Apple Metal / MLX).
    fn enforces_output_constraints(&self) -> bool {
        true
    }
    /// Whether a new session can be allocated now. The batch worker asks before a timed retry of
    /// a job that the executor refused for lack of memory. Thus a retry that cannot fit avoids
    /// an allocation, a zero fill, and a stream drain while other streams decode. The default
    /// says yes.
    fn can_admit_session(&self) -> bool {
        true
    }
    /// Whether evicting prefix entries can free the memory a new session needs. Executors
    /// whose entries share the session budget (Qwen3.6) say yes. The worker then evicts one entry
    /// at a time before it reports a denial. An executor says no for entries in host memory
    /// and sessions on the device. Dropping host entries does not cure a device shortage, so those
    /// entries stay.
    fn eviction_frees_session_memory(&self) -> bool {
        true
    }
    /// The choices of the batch worker that an executor opts into after it has measured them. The
    /// default keeps the worker's shared budget and keeps every session for the life of the engine.
    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::default()
    }
    /// The prompt rows the batch worker feeds per tick, over all cold slots together, while a
    /// stream decodes, beside the decode rows. `None` keeps the worker's rule: the iteration's
    /// rows, never below one row per live slot, less the decode rows. The cold prompts take turns
    /// and receive whole pieces from that budget, at least one a tick and at most one each.
    /// `Some(n)` makes the share independent of the piece size. The worker feeds at least one
    /// planned piece, and at most `n` rows for a larger `n`. A cold slot may run several pieces in
    /// a tick until its part is spent. With no stream decoding, every cold prompt takes whole
    /// pieces whatever the share. Only the batch worker reads it.
    fn prompt_rows_per_tick(&self) -> Option<usize> {
        None
    }
    /// An executor with a context limit returns the typed over-length refusal for a prompt
    /// that cannot fit. It changes no state. Executors without a limit accept every prompt.
    fn check_prompt(&self, _prompt_tokens: usize) -> Result<()> {
        Ok(())
    }
    /// The committed tokens of the session.
    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32];
    /// The fed position and pending token of one session, for an executor whose session exposes
    /// them: the token-position kind of the state contract. `None` is the report of a session
    /// that keeps both inside its executor. The caller then records that kind as dropped rather
    /// than guessing it. Both workers ask this at a job's end: the serial worker after its last
    /// decode step, the batch worker at a finished row's end. The answer is the named session's own
    /// position. A position held in state shared across the rows of a decode window is not one. An
    /// executor that runs windows reports `None` without per-session position tracking.
    fn state_positions(&self, _st: &Self::Session) -> Option<(usize, Option<u32>)> {
        None
    }
    fn reset(&mut self, st: &mut Self::Session) -> Result<()>;
    /// Resets a session for an admitted request before any prefix restore or prefill.
    /// A fresh request with a known generation limit may size its initial buffers here.
    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        _prompt_tokens: usize,
        _completion_limit: Option<u32>,
        _has_prefix_boundary: bool,
    ) -> Result<()> {
        self.reset(st)
    }
    /// Binds the active request's canonical tenant/namespace scope onto this executor before
    /// prefix restore, prefill, and prefix/anchor saves run.
    fn set_tenant_scope(&mut self, _scope: Option<&str>) {}
    /// Resolves an optional reasoning effort to `(scale, is_default)` for forward steering.
    /// Returns `Ok(None)` for models without forward steering.
    fn resolve_forward_steer_effort(
        &self,
        _effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        Ok(None)
    }
    /// Applies an optional per-request reasoning effort onto `st` before prefill or restore.
    fn set_reasoning_effort(
        &mut self,
        _st: &mut Self::Session,
        _effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        Ok(())
    }
    /// Applies a step-boundary MoE cassette selection and invalidates dependent caches.
    fn apply_cassette(
        &mut self,
        _op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        crate::family::step::cassette::unsupported_outcome()
    }
    /// Consumes one non-empty prompt chunk.
    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()>;
    /// Consumes the final piece for a request that will decode next. The worker has finished
    /// saving prefixes and will call only decode or reset on this session.
    fn prefill_for_decode(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.prefill(st, toks)
    }
    /// Tries to consume a fresh prompt as two pieces in one call. A declined
    /// pair leaves the session untouched. A cancelled pair requires a reset.
    fn try_prefill_pair(
        &mut self,
        _st: &mut Self::Session,
        _tokens: &[u32],
        _first_piece: usize,
        _cancel: &AtomicBool,
    ) -> Result<PrefillPairOutcome> {
        Ok(PrefillPairOutcome::Declined)
    }
    /// Commits one batch of tokens, or reports `Cancelled`.
    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch>;
    /// Whether this executor implements [`Self::score`]. The default is `false`, so an executor
    /// that cannot expose a logits row advertises absence rather than refusing on a score request.
    fn supports_score(&self) -> bool {
        false
    }
    /// Scores a prompt and continuation through the same model state and one-row path that
    /// decoding uses. A scoring job is serialized by the worker like any other job, so it never
    /// runs beside a live decode. The default is an explicit capability refusal: an executor that
    /// cannot expose a logits row must say so rather than return a fabricated score.
    fn score(
        &mut self,
        _st: &mut Self::Session,
        _request: &ScoreRequest,
        _cancel: &AtomicBool,
    ) -> Result<ScoreOutput> {
        Err(EngError::BadRequest(
            "this executor does not support token scoring".into(),
        ))
    }
    /// Reports true for an executor that implements [`Self::decision`].
    /// The default is `false` so generation executors refuse `POST /v1/decision`.
    fn supports_decision(&self) -> bool {
        false
    }
    /// Returns an optional stateless validator run before queueing a decision request.
    fn decision_validator(&self) -> Option<crate::family::decision::DecisionValidator> {
        None
    }
    /// Answers one structured decision request serialized on the engine worker thread.
    /// Returns `Ok(None)` on cancellation. The default returns an explicit capability refusal.
    fn decision(
        &mut self,
        _request: &crate::family::decision::DecisionRequest,
        _cancel: &AtomicBool,
    ) -> Result<Option<crate::family::decision::DecisionOutput>> {
        Err(EngError::BadRequest(
            "this executor does not support decision requests".into(),
        ))
    }
    /// Completes deferred work after a batch is sent, before another decode or job reset.
    fn after_emit(&mut self) -> Result<()> {
        Ok(())
    }
    /// Clears transient routing and draft state at a turn boundary.
    fn boundary(&mut self, st: &mut Self::Session);
    /// The number of prompt tokens that one worker piece feeds for an executor that plans its own
    /// chunks. The worker refreshes this hint between pieces. `None` means the caller's fallback.
    /// `Some(0)` is invalid and is checked at startup and between pieces.
    fn prefill_piece(&self) -> Option<usize> {
        None
    }
    /// A request's prefill width after reset. The worker bounds it by the startup ceiling
    /// and applies it to save points and every prefill piece of this session.
    fn request_prefill_piece(&self, _st: &Self::Session) -> Option<std::num::NonZeroUsize> {
        None
    }
    /// An optional report from startup after the executor has applied its plan.
    fn mlx_execution_plan(&self) -> Option<&super::mlx_report::MlxExecutionPlan> {
        None
    }
    /// Load-time arithmetic inputs only. Unknown is not a shared empty identity.
    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        None
    }
    /// The routed experts' placement after startup has built the bank.
    fn expert_placement(&self) -> Option<&super::expert_placement::ExpertPlacement> {
        None
    }
    /// What a ready executor serves without because device memory was short at build time, in its
    /// own words. `None` is the planned resident path. The worker publishes it once, after the
    /// build, and `/v1/engines` carries a `Some` as the row's `degradation`.
    fn residency_degradation(&self) -> Option<String> {
        None
    }
    /// The limits of this executor's prefix store: how many pinned roots and how many LRU entries
    /// it holds. The worker asks once per job and plans its save points with the answer. It emits a
    /// root point only for `roots > 0`. Thus a job with a root boundary behaves like a job without
    /// one on an engine that keeps no roots. It emits periodic points only for `entries >= 2`,
    /// because with one entry the tip would replace a periodic entry at once. The default is a
    /// store of zero roots and one entry. An executor that enables the set overrides this method
    /// and must answer with its own store's limits. The Qwen3.6 engine will answer two roots
    /// and six entries.
    fn prefix_limits(&self) -> StoreLimits {
        StoreLimits::default()
    }
    /// Whether this executor maintains an active host prefix store that can save or restore
    /// prompt state across requests. Serial executors whose `None` store keeps
    /// [`StoreLimits::default()`] as a legacy limit override this so prefix-reuse-off scoring
    /// feeds the prompt directly through `step.feed_rows` rather than running empty store chunks.
    fn prefix_store_active(&self) -> bool {
        self.prefix_limits().entries > 0
    }
    /// The block prefix-match spacing (default ON). `None` applies only on the fail-safe rollback.
    /// A set value keeps the feature on solely for `1`/`true`/`on`, trimmed and case-folded.
    /// Everything else, including non-UTF-8, disables the feature. `Some(tokens)` cuts one rolling
    /// intermediate entry per stored path at the last block boundary below the tip. Each stored
    /// path holds at most one rolling Block. A protected store may retain a recent longer Block
    /// instead of a shorter replacement. The default reads `ENGINESRV_PREFIX_BLOCK_MATCH`
    /// and `ENGINESRV_PREFIX_BLOCK_TOKENS` once. A test fake overrides this to control the spacing
    /// without the environment.
    fn prefix_block_spacing(&self) -> Option<usize> {
        crate::family::session::prefix_block_spacing()
    }
    /// Alignment granularity required for saved tip checkpoints under lattice-aligned reuse,
    /// or `None` to persist any token boundary directly.
    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        None
    }
    /// Lattice granularity enforced by [`Self::save_prefix`] (whether RAM-only or disk-backed),
    /// or `None` to save any token boundary directly.
    /// The default is [`Self::aligned_tip_checkpoint_piece`]. The two names are one rule: an
    /// executor with a lattice piece overrides that method only.
    fn prefix_lattice_piece(&self) -> Option<usize> {
        self.aligned_tip_checkpoint_piece()
    }
    /// Exact KV / chunk feed multiple enforced below `prefix_len` before saving a scoring prefix.
    /// Feeding to that multiple commits `fed` tokens into the model, leaving `prefix_len - fed`
    /// tokens for the trailing tail. It is `None`
    /// where [`Self::prefix_lattice_piece`] alone applies.
    fn score_prefix_fed_align(&self) -> Option<usize> {
        None
    }
    /// Saves the session as an entry of the engine's prefix store. `kind` names the save point.
    /// `SaveKind::Root` is a pinned root at the end of the first system message.
    /// `SaveKind::Periodic` is a periodic checkpoint of a long prompt. `SaveKind::Tip` is the last
    /// message boundary. `key` holds the committed prompt tokens of the session. Returns
    /// `Ok(false)` for an executor that cannot save, or for a charge denied by the memory plan. It
    /// never changes the session. Executors that keep no prefix state use this default.
    fn save_prefix(&mut self, _st: &Self::Session, _key: &[u32], _kind: SaveKind) -> Result<bool> {
        Ok(false)
    }
    /// Replaces the reset session with the saved prefix state. It does so only for a saved key
    /// that is shorter than `prompt`, equals its first tokens, and comes from the current
    /// numeric path. Returns the number of prompt tokens that the state covers, or 0 with the
    /// session unchanged.
    fn restore_prefix(&mut self, _st: &mut Self::Session, _prompt: &[u32]) -> Result<usize> {
        Ok(0)
    }
    /// [`Self::restore_prefix`] for a job whose last message boundary is `tip` prompt tokens. The
    /// worker calls this one. An executor whose restore depends on where the worker cuts the prompt
    /// overrides it. The default does not read the tip.
    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        _tip: usize,
    ) -> Result<usize> {
        self.restore_prefix(st, prompt)
    }
    /// The prefix-store report of this executor, taken by the worker once per job after prefill
    /// and carried in `JobUsage`. It lists the held entries, the charged bytes of their snapshots,
    /// and the kind of the restored entry. It also lists the prompt tokens shared with a stored key
    /// beyond the restored prefix. Executors that keep no prefix report use this default: `None`.
    /// The request log then omits its four `prefix_*` keys even for a request with a boundary (no
    /// false zeros). The Flash-Next executor keeps this default: it reports nothing.
    fn prefix_report(&self) -> Option<PrefixReport> {
        None
    }
    /// Live cached prefix entries currently resident in this executor's prefix store, with
    /// optional tier-specific restoration latency hints (ms), for prefix-aware SLO admission.
    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        Vec::new()
    }
    /// The expert-bank admit-path counters of this executor. The worker snapshots them
    /// before and after prefill and logs a per-request delta in `JobUsage`. They hold admit passes
    /// and misses, the miss and rows-per-expert route histograms, and the admit copy spans' upload
    /// bytes and wall time. Decode traffic never enters them. Executors without an expert bank use
    /// this default: `None`, and the request log omits the `prefill_bank_*` keys (no false zeros).
    fn prefill_bank_report(&self) -> Option<PrefillBankReport> {
        None
    }
    /// The layer visits of a looped-depth model's visit list (log-only, `None` for a stock
    /// list or an executor that keeps none).
    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        None
    }
    /// Portable dormant KV recall and tiering snapshot with `FIFI_KV_DORMANT_RECALL=1` armed on
    /// this executor (`None` while dormant recall is off).
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        None
    }
    /// Opt-in routed-MoE working-set heat and shadow eviction snapshot (`None` while off).
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        None
    }
    /// Returns per-`(layer, expert)` cumulative hit counts (`None` for inactive telemetry).
    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        None
    }
    /// Opt-in physical routed-MoE expert eviction controller snapshot (`None` while off).
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        None
    }
    /// Active native KV representation label on this executor (`None` where unreported).
    fn kv_dtype_label(&self) -> Option<String> {
        None
    }
    /// Active native KV transform on this executor ([`KvTransformMeta::NONE`] where untransformed).
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }
    /// Evicts ONE of the engine's evictable prefix entries per the incremental denial order. Order:
    /// dead tips first, then redundant single-chain interior anchors, then anchor leaves, then
    /// branch points (a shared header), oldest first within each tier. `protect` (the denied job's
    /// restored anchor) goes last. Roots stay pinned. Returns the bytes released from the session
    /// budget, or `None` with no evictable entry remaining. On an empty result, the caller's
    /// eviction loop ends and the denial stands for classification. Executors that keep no prefix
    /// state use this default: nothing to free.
    // shortcut: the freed-byte count is not logged anywhere - the sched worker has no log
    // channel; log it where the server's request log lives when a failing test needs it.
    fn evict_one_prefix_entry(&mut self, _protect: Option<u64>) -> Option<u64> {
        None
    }
    /// The entry the denying session restored, to protect it last in
    /// [`Self::evict_one_prefix_entry`]. Executors that keep no prefix state - or callers
    /// with no session yet, like an admission rebuild - use this default: no protected
    /// lineage.
    fn restored_anchor_of(&self, _st: &Self::Session) -> Option<u64> {
        None
    }
    /// The entry a restart of `prompt` would restore first. An admission-rebuild eviction protects
    /// it for two reasons. No session exists there to carry the lineage. Also, the rebuild must not
    /// free the very anchor its next attempt restores. Executors that keep no prefix state use this
    /// default: no candidate.
    fn restore_candidate(&self, _prompt: &[u32]) -> Option<u64> {
        None
    }
    /// Whether the executor has background work (a write-behind of saved prefixes) that the engine
    /// thread should advance while it waits for the next job. Executors without any use this
    /// default: nothing pending.
    fn background_pending(&self) -> bool {
        false
    }
    /// Optional deadline until deferred idle background work (such as long-idle session parking)
    /// becomes ready with no immediate background step pending yet.
    fn next_background_wait(&self) -> Option<std::time::Duration> {
        None
    }
    /// Advances the background work by one bounded step. The worker calls it between jobs, never
    /// during one.
    fn background_step(&mut self) {}
    /// Phase-aware variant of [`Self::background_step`] used by batching workers so active decode
    /// ticks protect inter-token latency while prefill and idle ticks drain spills rapidly.
    fn background_step_phase(&mut self, _phase: BackgroundPhase) {
        self.background_step();
    }
    /// Finishes the background work before the engine thread ends, within a bound.
    fn background_drain(&mut self) {}
    /// True for an executor that persists prefix snapshots to a durable disk tier (`kv_disk`).
    fn has_disk_tier(&self) -> bool {
        false
    }
    /// Starts an off-thread NVMe read + check into the host `PrefixStore` for a disk prefix of
    /// `prompt` longer than RAM. This keeps disk I/O off the active decode worker.
    fn start_async_disk_promote(
        &mut self,
        _prompt: &[u32],
        _tip: Option<usize>,
        _cancel: std::sync::Arc<AtomicBool>,
    ) -> AsyncDiskPromoteStart {
        AsyncDiskPromoteStart::NotNeeded
    }
    /// Non-blocking poll across all active asynchronous NVMe promotions, returning every
    /// completed `(promote_id, promoted_ok)`.
    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        Vec::new()
    }
    /// Cancels one active asynchronous NVMe promotion by `promote_id`, leaving any other
    /// concurrent promotion running cleanly.
    fn cancel_async_disk_promote_id(&mut self, _id: u64) {
        self.cancel_async_disk_promote();
    }
    /// Cancels all in-flight asynchronous NVMe promotions cleanly without deleting valid entries.
    fn cancel_async_disk_promote(&mut self) {}
    /// Starts an incremental copy-stream H2D prefix restore directly into `st`'s inactive device
    /// buffers. Returns `Ok(Some(covered))` for an active async H2D restore, or `Ok(None)` to fall
    /// back to synchronous [`Self::restore_prefix_under`].
    fn begin_async_h2d_restore(
        &mut self,
        _st: &mut Self::Session,
        _prompt: &[u32],
        _tip: Option<usize>,
    ) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Advances an active copy-stream H2D restore by up to `max_chunks` pinned staging chunks.
    /// Returns `Ok(true)` after the transfer finishes and is fenced onto the compute stream.
    fn step_async_h2d_restore(
        &mut self,
        _st: &mut Self::Session,
        _max_chunks: usize,
        _blocking: bool,
    ) -> Result<bool> {
        Ok(true)
    }
    /// Cancels an active copy-stream H2D restore, draining pending pinned chunks and resetting
    /// `st`'s device state so no partial restore can be observed.
    fn abort_async_h2d_restore(&mut self, _st: &mut Self::Session) {}
    /// Whether idle-session parking with physical VRAM and lease reclamation is armed.
    fn session_parking_armed(&self) -> bool {
        false
    }
    /// Whether budgeted semantic GDN anchors are armed.
    fn semantic_anchors_armed(&self) -> bool {
        false
    }
    /// Whether this executor supports exact-length (`key.len() == prompt.len()`) semantic-anchor
    /// restore for mid-decode preemption swaps.
    fn supports_exact_length_anchor_swap(&self) -> bool {
        false
    }
    /// Restores up to exact `prompt.len()` for a mid-decode `PostDecode` anchor swap on
    /// supporting executors, or a strict prefix strictly below `prompt.len()` otherwise.
    fn restore_prefix_exact_or_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
    ) -> Result<usize> {
        let limit = prompt.len().saturating_sub(1);
        self.restore_prefix_under(st, prompt, limit)
    }
    /// Anchors exact KV blocks and GDN state at a semantic turn/root boundary.
    fn save_semantic_anchor(
        &mut self,
        _st: &Self::Session,
        _key: &[u32],
        _kind: AnchorKind,
        _cancel: &AtomicBool,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Parks an idle session, optionally anchoring `PostDecode` and reclaiming GPU buffers + cell leases.
    fn park_idle_session(
        &mut self,
        _st: &mut Self::Session,
        _reason: ParkReason,
        _cancel: &AtomicBool,
    ) -> Result<()> {
        Ok(())
    }
    /// Shared atomic telemetry handle for `/metrics`, with parking or semantic anchors armed.
    fn session_park_telemetry_arc(&self) -> Option<Arc<SessionParkTelemetry>> {
        None
    }
    /// The execution owner's accounting publication point, where it owns one.
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        None
    }
    /// Shared lock-free physical resource ledger handle for `/metrics` and `FIFI_RESOURCE_AUDIT`.
    fn resource_ledger_arc(
        &self,
    ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        None
    }
    /// Shared physical NVMe budget (`KvDisk` + Honeycomb) owned by this executor, while armed.
    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        None
    }
    /// The largest prompt, in tokens, that the session budget could still admit for a fresh attempt
    /// of `st`. This is the pool-derived effective ceiling, not the configured context limit. The
    /// worker reports it as `PromptTooLong::limit_tokens` for an unserved admission after eviction.
    /// A client can then compact to a size that fits. The ceiling counts the pool's free bytes plus
    /// the bytes `st` itself would release on its next reset. The reason is that every attempt
    /// starts from a reset session. `None` means the executor budgets nothing and reports
    /// no ceiling.
    fn pool_prompt_ceiling(&self, _st: &Self::Session) -> Option<u64> {
        None
    }
    /// Current total and single-session satisfiable KV cell bounds for pre-stream admission.
    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        None
    }
    /// Whether in-flight cold-prefix coalescing (`FIFI_HONEYCOMB_COALESCE`) is qualified to be
    /// enabled automatically on this executor and hardware with the environment override unset.
    /// Unqualified executors and devices keep the default `false` (opt-in via `=1`). Qualified
    /// paths return `true` while honoring explicit `FIFI_HONEYCOMB_COALESCE=0` rollback.
    fn coalesce_qualified_default(&self) -> bool {
        false
    }
}

/// Runs one model state through the shared decode policy. With [`Self::with_reuse`], a request
/// whose prompt starts like an earlier one starts from a kept state instead of position 0.
///
/// # Prompt reuse
///
/// A reused request has the bits of a cold start. A cold start is the same request, with the
/// same boundary mark, served by this engine from an empty store. Chunks of more than a few
/// rows give a row bits that depend on the chunk it sits in. Thus the two runs must cut the
/// prompt alike. They do for two reasons. A state is kept only at a multiple of the worker's
/// piece. It is put back only below the tip of the request:
///
/// - a cold start cuts every piece at a multiple of the piece below its tip. It cuts once at
///   the tip and starts its pieces again there.
/// - a kept key is a multiple of the piece. Thus a cold start of any prompt with a tip above
///   the key ends a chunk there. The pieces after a restore fall where the cold ones fall.
/// - a key at or above the tip is not taken. The cold start would have cut at its tip below
///   the key.
///
/// The rows a cache holds by position stay on the device, so one sequence is held at a time. The
/// model counts a generation up as a sequence starts at position 0. A restore drops every longer
/// entry before a row is written over.
/// Both save paths refuse a key off the lattice with or without a disk tier (#521).
fn aligned_piece_for(piece: Option<usize>, has_kept_bytes: bool) -> Option<usize> {
    if !has_kept_bytes {
        return None;
    }
    piece.filter(|&p| p > 1)
}

fn attach_stepper_ledger<S: TokenStepper>(step: &mut S) -> Arc<ResourceLedger> {
    let ledger = step
        .resource_ledger_arc()
        .unwrap_or_else(|| Arc::new(ResourceLedger::from_current_host(0, 0, 0)));
    step.bind_resource_ledger(&ledger);
    ledger
}

pub(crate) struct SerialDecode<S> {
    step: S,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: usize,
    reuse: Option<Reuse>,
    ledger: Arc<ResourceLedger>,
}

/// The kept states of one executor: each is tagged with the generation of the model that
/// kept it and with the piece.
struct Reuse {
    store: PrefixStore<Kept, (u64, usize)>,
    piece: usize,
    /// The host bytes the kept states may take together.
    budget: u64,
    /// Asks the host whether one more copy of this many bytes fits now.
    admit: HostAdmit,
    /// True while every prefill piece since reset or restore landed on the `piece` lattice.
    on_lattice: bool,
    /// Opt-in persistent disk tier for spilling and promoting checked step checkpoints.
    disk_tier: Option<StepDiskTier>,
    /// The store's limits, reported to the worker by [`ExecutorOps::prefix_limits`].
    limits: StoreLimits,
    /// Optional explicit rolling block spacing override (`None` delegates to trait default).
    block_spacing: Option<usize>,
}

/// The host admission of one kept state: a `MemoryPlan` refusal skips the save.
pub(crate) type HostAdmit = fn(usize) -> Result<()>;

/// The fewest entries with which the worker plans a cut below the tip. One conversation uses
/// one: a later cut of a prompt replaces the earlier one.
pub(crate) const KEPT_LIMITS: StoreLimits = StoreLimits {
    roots: 0,
    entries: 2,
};

impl<S: TokenStepper> SerialDecode<S> {
    pub(crate) fn new(
        mut step: S,
        eos: Vec<u32>,
        sampler_vocab: usize,
        context_limit: usize,
    ) -> Self {
        let ledger = attach_stepper_ledger(&mut step);
        Self {
            step,
            eos,
            sampler_vocab,
            context_limit,
            reuse: None,
            ledger,
        }
    }

    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "wired by CUDA starts providing a device-aware ledger"
        )
    )]
    pub(crate) fn with_resource_ledger(mut self, ledger: Arc<ResourceLedger>) -> Self {
        self.step.bind_resource_ledger(&ledger);
        if let Some(reuse) = self.reuse.as_mut()
            && let Some(tier) = reuse.disk_tier.as_mut()
        {
            tier.attach_resource_ledger(&ledger);
        }
        self.ledger = ledger;
        self
    }

    /// Turns prompt reuse on for a model that keeps its state. `piece` is the prompt piece of the
    /// worker that drives this executor. `budget` is the host bytes the kept states may take
    /// together. (`None` applies for unknown host memory: each save then asks `admit` alone.)
    /// `admit` is the host admission of one more state.
    pub(crate) fn with_reuse(self, piece: usize, budget: Option<u64>, admit: HostAdmit) -> Self {
        self.with_reuse_limits(piece, budget, admit, KEPT_LIMITS)
    }

    /// Like [`Self::with_reuse`], with the kept-state store bounded by `limits` instead of
    /// [`KEPT_LIMITS`] (an operator's `prefix_store_entries`, for example).
    pub(crate) fn with_reuse_limits(
        mut self,
        piece: usize,
        budget: Option<u64>,
        admit: HostAdmit,
        limits: StoreLimits,
    ) -> Self {
        if piece > 0 && self.step.kept_bytes().is_some() {
            self.reuse = Some(Reuse {
                store: PrefixStore::with_limits(limits),
                piece,
                budget: budget.unwrap_or(u64::MAX),
                admit,
                on_lattice: true,
                disk_tier: None,
                limits,
                block_spacing: None,
            });
        }
        self
    }

    /// Enables recent-longer block protection on the underlying [`PrefixStore`]. Thus a Tip save on
    /// a turn that restored an earlier Tip preserves a rolling Block ancestor beside it.
    #[allow(
        dead_code,
        reason = "wired by rolling-block resume executors and tests"
    )]
    pub(crate) fn with_recent_longer_protection(mut self) -> Self {
        if let Some(reuse) = self.reuse.as_mut() {
            let store = std::mem::replace(&mut reuse.store, PrefixStore::with_limits(reuse.limits));
            reuse.store = store.with_recent_longer_protection();
        }
        self
    }

    /// Keeps one rolling `SaveKind::Block` checkpoint per conversation lineage within the
    /// configured LRU `entries` limit instead of letting an unrelated conversation's `Block`
    /// replace another active session's `Block`.
    #[allow(
        dead_code,
        reason = "wired by native Metal serving executors and unit tests"
    )]
    pub(crate) fn with_blocks_per_lineage(mut self) -> Self {
        if let Some(reuse) = self.reuse.as_mut() {
            let store = std::mem::replace(&mut reuse.store, PrefixStore::with_limits(reuse.limits));
            reuse.store = store.with_blocks_per_lineage();
        }
        self
    }

    /// Overrides the rolling block spacing reported by [`ExecutorOps::prefix_block_spacing`] with
    /// prompt reuse armed.
    #[allow(
        dead_code,
        reason = "wired by rolling-block resume executors and tests"
    )]
    pub(crate) fn with_block_spacing(mut self, spacing: usize) -> Self {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.block_spacing = Some(spacing);
        }
        self
    }

    /// Disarms prompt reuse on an existing executor, restoring mainline unarmed trait defaults.
    #[allow(dead_code, reason = "used by unarmed specialist starts and tests")]
    pub(crate) fn without_reuse(mut self) -> Self {
        self.reuse = None;
        self
    }

    /// Attaches an opt-in persistent disk tier to an executor whose prompt reuse is enabled. Leaves
    /// behavior untouched while prompt reuse is off.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_disk_tier(mut self, mut tier: StepDiskTier) -> Self {
        if let Some(reuse) = self.reuse.as_mut() {
            tier.attach_resource_ledger(&self.ledger);
            reuse.disk_tier = Some(tier);
        }
        self
    }

    /// Diagnostics counters of the attached disk tier, or `None` while the disk tier is off.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn disk_tier_stats(&self) -> Option<StepDiskStats> {
        self.reuse
            .as_ref()
            .and_then(|reuse| reuse.disk_tier.as_ref())
            .map(StepDiskTier::disk_stats)
    }

    /// Mutable access to the attached disk tier (e.g., startup index consistency cleanup).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn disk_tier_mut(&mut self) -> Option<&mut StepDiskTier> {
        self.reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
    }

    #[allow(
        dead_code,
        reason = "accessed by executor tests and specialist wrappers"
    )]
    pub(crate) fn context_limit(&self) -> usize {
        self.context_limit
    }

    #[allow(
        dead_code,
        reason = "accessed by executor tests and specialist wrappers"
    )]
    pub(crate) fn step(&self) -> &S {
        &self.step
    }

    #[allow(
        dead_code,
        reason = "accessed by executor tests and specialist wrappers"
    )]
    pub(crate) fn step_mut(&mut self) -> &mut S {
        &mut self.step
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn clear_ram_store_for_test(&mut self) {
        if let Some(reuse) = self.reuse.as_mut() {
            let mut fresh = PrefixStore::with_limits(reuse.limits);
            if reuse.block_spacing.is_some() {
                fresh = fresh.with_recent_longer_protection();
            }
            reuse.store = fresh;
        }
    }
}

/// Checks `request` against `exec`'s context limit and resets `st`. For
/// `!include_prompt_logprobs`, optionally restores/saves the shared prompt prefix through `exec`'s
/// existing prefix store. Runs `run`, then invokes `exec.boundary(st)` on both `Ok` and `Err`
/// so transient caches are always released.
pub(crate) fn score_serial_session<E: ExecutorOps>(
    exec: &mut E,
    st: &mut E::Session,
    request: &ScoreRequest,
    cancel: &AtomicBool,
    run: impl FnOnce(&mut E, &mut E::Session, &ScoreRequest, &AtomicBool) -> Result<ScoreOutput>,
) -> Result<ScoreOutput> {
    if request.prompt.is_empty() {
        return Err(EngError::BadRequest(
            "score: the prompt needs at least one token".into(),
        ));
    }
    let total = request
        .prompt
        .len()
        .checked_add(request.continuation.len())
        .ok_or_else(|| EngError::BadRequest("score: the context length overflows".into()))?;
    exec.check_prompt(total)?;
    let mut restored = 0usize;
    let prefix_len = request.prompt.len() - 1;
    let reuse_enabled = !request.include_prompt_logprobs
        && prefix_len > 0
        && (exec.prefix_store_active()
            || exec.session_parking_armed()
            || exec.semantic_anchors_armed()
            || exec.has_disk_tier());
    if reuse_enabled {
        let completion_hint = u32::try_from(request.continuation.len()).unwrap_or(u32::MAX);
        exec.reset_for_request(st, request.prompt.len(), Some(completion_hint), true)?;
    } else {
        exec.reset(st)?;
    }
    let prep: Result<()> = (|| {
        if reuse_enabled {
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(EngError::BadRequest("score: cancelled".into()));
            }
            // Pass `request.prompt.len()` as the tip bound so saved prefix keys up to `prefix_len`
            // (`key.len() < request.prompt.len()`) match without consuming the final prompt token.
            restored = exec.restore_prefix_under(st, &request.prompt, request.prompt.len())?;
            if restored > prefix_len {
                return Err(EngError::BadRequest(format!(
                    "score: restored prefix ({restored}) exceeds prompt prefix ({prefix_len})"
                )));
            }
            let align = exec.prefix_lattice_piece().unwrap_or(1).max(1);
            let raw_piece = exec.prefill_piece().unwrap_or(256).max(1);
            let piece = if raw_piece.is_multiple_of(align) {
                raw_piece
            } else {
                align
            };
            let fed_align = exec.score_prefix_fed_align();
            let hold_pending = align == 1 && fed_align.is_some();
            let save_at = score_prefix_save_at(prefix_len, align, fed_align);
            if save_at > restored {
                prefill_score_range(
                    exec,
                    st,
                    &request.prompt,
                    restored,
                    save_at,
                    piece,
                    hold_pending,
                    cancel,
                )?;
                if !cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    let save_key = &request.prompt[..save_at];
                    if !exec.semantic_anchors_armed() || exec.has_disk_tier() {
                        match exec.save_prefix(st, save_key, SaveKind::Tip) {
                            Ok(saved) => {
                                // Finalize any deferred pinned-prefix save (e.g. `Qwen36Cuda`)
                                // while the saved prefix rows are still live before scoring or
                                // post-score cleanup resets the session.
                                if saved && let Err(err) = exec.after_emit() {
                                    tracing::debug!(error = ?err, "score: deferred prefix finalize skipped");
                                }
                            }
                            Err(err) => {
                                tracing::debug!(error = ?err, "score: prefix save skipped");
                            }
                        }
                    }
                    if exec.semantic_anchors_armed()
                        && let Err(err) = exec.save_semantic_anchor(
                            st,
                            save_key,
                            AnchorKind::TurnPreThink,
                            cancel,
                        )
                    {
                        tracing::debug!(error = ?err, "score: semantic anchor save skipped");
                    }
                }
            }
            let cursor = save_at.max(restored);
            if cursor > 0 {
                // Flush the held pending token from `restore_prefix_under`/`save_prefix` plus any
                // unaligned prompt tail so `step.fed() == prefix_len` while the final prompt token
                // stays pending for `score_serial_rows`.
                prefill_score_range(
                    exec,
                    st,
                    &request.prompt,
                    cursor,
                    request.prompt.len(),
                    piece,
                    hold_pending,
                    cancel,
                )?;
            }
        }
        Ok(())
    })();
    // Capture prefix-store telemetry after restore/save and before `run` (whose pooled cleanup
    // reset can clear per-request lookup state before the worker reads `prefix_report()`).
    let prefix = if prep.is_ok() {
        exec.prefix_report()
    } else {
        None
    };
    let result = match prep {
        Ok(()) => run(exec, st, request, cancel).map(|mut out| {
            out.reused_tokens = restored;
            out.prefix = prefix;
            out
        }),
        Err(err) => Err(err),
    };
    exec.boundary(st);
    result
}

/// Least common multiple of two positive alignments, clamped to at least 1.
pub(crate) fn lcm_usize(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a.max(1), b.max(1));
    let orig_y = y;
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a.max(1) / x.max(1)).saturating_mul(orig_y)
}

fn score_prefix_save_at(prefix_len: usize, align: usize, fed_align: Option<usize>) -> usize {
    if align == 1
        && let Some(fed_step) = fed_align.filter(|&n| n > 1)
    {
        // A saved prefix key of length `save_at` has `fed = save_at - 1` committed rows plus one
        // held pending token. Keeping `fed < prefix_len` and aligned to `fed_step` guarantees both
        // Loop 1 and the flushed tail preserve exact uninterrupted `prefill_piece` chunking.
        let fed = (prefix_len.saturating_sub(1) / fed_step) * fed_step;
        return if fed == 0 { 0 } else { fed + 1 };
    }
    prefix_len - (prefix_len % align)
}

/// Prefills `prompt[from..to]` in `piece` chunks. For `hold_pending` true (`align == 1` with
/// `score_prefix_fed_align`), the underlying `DecodeSession::prefill` holds one token pending.
/// Thus an empty session receives `piece + 1` tokens on chunk 0 to emit an exact `piece`-row batch.
/// For `hold_pending` false (including `SerialDecode` lattice executors with `align > 1`), every
/// chunk stays within `piece` and preserves exact `align`-multiple history lengths.
#[allow(clippy::too_many_arguments)]
fn prefill_score_range<E: ExecutorOps>(
    exec: &mut E,
    st: &mut E::Session,
    prompt: &[u32],
    mut from: usize,
    to: usize,
    piece: usize,
    hold_pending: bool,
    cancel: &AtomicBool,
) -> Result<()> {
    if hold_pending && from == 0 && from < to && exec.history(st).is_empty() {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(EngError::BadRequest("score: cancelled".into()));
        }
        let end = (from + piece + 1).min(to);
        exec.prefill(st, &prompt[from..end])?;
        from = end;
    }
    for chunk in prompt[from..to].chunks(piece) {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(EngError::BadRequest("score: cancelled".into()));
        }
        exec.prefill(st, chunk)?;
    }
    Ok(())
}

/// Implements `ExecutorOps::supports_score` and `ExecutorOps::score` for a serial executor
/// whose scoring path reuses its [`TokenStepper`] through [`score_serial_session`] and
/// [`score_serial_rows`].
#[allow(
    unused_macros,
    reason = "re-exported via pub(crate) use for sibling executors across backends"
)]
macro_rules! impl_serial_score {
    ($session:ty, |$this:ident, $st:ident| $stepper:expr) => {
        fn supports_score(&self) -> bool {
            true
        }

        fn score(
            &mut self,
            st: &mut $session,
            request: &crate::family::scoring::ScoreRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> std::result::Result<crate::family::scoring::ScoreOutput, crate::EngError> {
            crate::family::executor::score_serial_session(
                self,
                st,
                request,
                cancel,
                |$this, $st, req, cancel| {
                    let (mut step, vocab) = $stepper;
                    crate::family::executor::score_serial_rows(&mut step, req, cancel, vocab)
                },
            )
        }
    };
    ($session:ty, |$this:ident, $st:ident, $req:ident, $cancel:ident| $body:expr) => {
        fn supports_score(&self) -> bool {
            true
        }

        fn score(
            &mut self,
            st: &mut $session,
            request: &crate::family::scoring::ScoreRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> std::result::Result<crate::family::scoring::ScoreOutput, crate::EngError> {
            crate::family::executor::score_serial_session(
                self,
                st,
                request,
                cancel,
                |$this, $st, $req, $cancel| $body,
            )
        }
    };
}
#[cfg(any(
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
#[allow(unused_imports)]
pub(crate) use impl_serial_score;

fn compact_score_pairs<'a>(
    request: &'a ScoreRequest,
    prompt_scored: usize,
) -> (Vec<u32>, std::borrow::Cow<'a, [u32]>) {
    let total_scored = prompt_scored + request.continuation.len();
    if request.include_prompt_logprobs {
        let mut ins = Vec::with_capacity(total_scored);
        let mut sels = Vec::with_capacity(total_scored);
        if request.continuation.is_empty() {
            ins.extend_from_slice(&request.prompt[..prompt_scored]);
        } else {
            ins.extend_from_slice(&request.prompt);
            ins.extend_from_slice(&request.continuation[..request.continuation.len() - 1]);
        }
        sels.extend_from_slice(&request.prompt[1..]);
        sels.extend_from_slice(&request.continuation);
        (ins, std::borrow::Cow::Owned(sels))
    } else if !request.continuation.is_empty() {
        let mut ins = Vec::with_capacity(request.continuation.len());
        ins.push(request.prompt[request.prompt.len() - 1]);
        ins.extend_from_slice(&request.continuation[..request.continuation.len() - 1]);
        (ins, std::borrow::Cow::Borrowed(&request.continuation))
    } else {
        (Vec::new(), std::borrow::Cow::Borrowed(&[]))
    }
}

fn validate_score_cursor(step: &mut impl TokenStepper, request: &ScoreRequest) -> Result<usize> {
    if request.include_prompt_logprobs {
        let fed = step.fed();
        if fed != 0 {
            return Err(EngError::BadRequest(format!(
                "score: include_prompt_logprobs requires fresh session cursor 0, got {fed}"
            )));
        }
        return Ok(request.prompt.len() - 1);
    }
    let prefix_len = request.prompt.len() - 1;
    let fed = step.fed();
    if fed > prefix_len {
        return Err(EngError::BadRequest(format!(
            "score: session cursor ({fed}) exceeds prompt prefix ({prefix_len})"
        )));
    }
    if fed < prefix_len {
        step.feed_rows(&request.prompt[fed..prefix_len])?;
    }
    Ok(0)
}

fn score_compact_rows_single(
    step: &mut impl TokenStepper,
    inputs: &[u32],
    selected: &[u32],
    cancel: &AtomicBool,
    sampler_vocab: usize,
    compact_rows: &mut Vec<CompactRow>,
) -> Result<usize> {
    let mut count = 0usize;
    for (&input, &sel) in inputs.iter().zip(selected.iter()) {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(EngError::BadRequest("score: cancelled".into()));
        }
        compact_rows.push(
            step.compact_row(input, sel, sampler_vocab)?
                .ok_or_else(|| {
                    EngError::BadRequest(
                        "score: compact scoring is unavailable after its capability was reported"
                            .into(),
                    )
                })?,
        );
        count += 1;
    }
    Ok(count)
}

fn score_serial_compact_rows(
    step: &mut impl TokenStepper,
    request: &ScoreRequest,
    cancel: &AtomicBool,
    sampler_vocab: usize,
) -> Result<ScoreOutput> {
    let request_started = std::time::Instant::now();
    let prompt_started = std::time::Instant::now();
    let prompt_scored = validate_score_cursor(step, request)?;
    let prompt_elapsed = prompt_started.elapsed();
    let prefill_ns = prompt_elapsed.as_nanos() as u64;
    let prompt_ms = prompt_elapsed.as_secs_f64() * 1e3;
    let cont_started = std::time::Instant::now();
    let total_scored = prompt_scored + request.continuation.len();
    let mut compact_rows = Vec::with_capacity(total_scored);
    let mut batches = 0usize;
    let mut synchronizations = 0usize;
    let mut readback_bytes = 0usize;
    // Teacher-forcing alignment: position `i` scores `selected[i]` from the row following
    // `inputs[i]`. When `include_prompt_logprobs` is set, score prompt positions `1..P` and
    // continuation positions `0..C` in one contiguous compact pass (`60 B/tok` instead of
    // full-vocabulary logits rows, reusing `compact_rows_batch` across the prompt too).
    let (inputs, selected) = compact_score_pairs(request, prompt_scored);
    if inputs.len() != selected.len() || selected.len() != total_scored {
        return Err(EngError::BadRequest(
            "score: compact input/selected length mismatch".into(),
        ));
    }
    if total_scored > 1 && step.compact_batch_size() > 1 {
        let mut off = 0usize;
        while off < total_scored {
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(EngError::BadRequest("score: cancelled".into()));
            }
            let chunk_len = step.compact_batch_size().clamp(1, total_scored - off);
            let in_chunk = &inputs[off..off + chunk_len];
            let sel_chunk = &selected[off..off + chunk_len];
            if chunk_len >= 2
                && let Some(rows) = step.compact_rows_batch(in_chunk, sel_chunk, sampler_vocab)?
            {
                if rows.len() != sel_chunk.len() {
                    return Err(EngError::BadRequest(
                        "score: compact batch row count mismatch".into(),
                    ));
                }
                compact_rows.extend(rows);
                batches += 1;
                synchronizations += 1;
                readback_bytes = readback_bytes.saturating_add(sel_chunk.len().saturating_mul(60));
            } else {
                let count = score_compact_rows_single(
                    step,
                    in_chunk,
                    sel_chunk,
                    cancel,
                    sampler_vocab,
                    &mut compact_rows,
                )?;
                synchronizations += count;
                readback_bytes = readback_bytes.saturating_add(count.saturating_mul(60));
            }
            off += chunk_len;
        }
    } else {
        let count = score_compact_rows_single(
            step,
            &inputs,
            &selected,
            cancel,
            sampler_vocab,
            &mut compact_rows,
        )?;
        synchronizations += count;
        readback_bytes = readback_bytes.saturating_add(count.saturating_mul(60));
    }
    let cont_elapsed = cont_started.elapsed();
    let row_ns = cont_elapsed.as_nanos() as u64;
    let continuation_ms = cont_elapsed.as_secs_f64() * 1e3;
    let post_started = std::time::Instant::now();
    let mut iter = compact_rows.into_iter();
    let mut prompt = vec![None; request.prompt.len()];
    for (idx, &token) in request.prompt[1..].iter().enumerate().take(prompt_scored) {
        let current = iter
            .next()
            .ok_or_else(|| EngError::BadRequest("score: compact prompt row went missing".into()))?;
        prompt[idx + 1] = Some(current.into_token_score(idx + 1, token, request.top_n)?);
    }
    let mut continuation = Vec::with_capacity(request.continuation.len());
    for (position, &token) in request.continuation.iter().enumerate() {
        let current = iter.next().ok_or_else(|| {
            EngError::BadRequest("score: compact continuation row went missing".into())
        })?;
        continuation.push(current.into_token_score(position, token, request.top_n)?);
    }
    let post_elapsed = post_started.elapsed();
    let build_ns = post_elapsed.as_nanos() as u64;
    let host_post_ms = post_elapsed.as_secs_f64() * 1e3;
    let profile = crate::family::scoring::take_score_profile();
    tracing::info!(
        rows = total_scored.max(profile.rows as usize),
        batches,
        readback_bytes,
        synchronizations,
        prompt_ms,
        continuation_ms,
        host_post_ms,
        top_n = request.top_n,
        prefill_us = prefill_ns / 1_000,
        row_us = row_ns / 1_000,
        build_us = build_ns / 1_000,
        upload_us = profile.upload_ns / 1_000,
        launch_us = profile.launch_ns / 1_000,
        sync_us = profile.sync_ns / 1_000,
        download_us = profile.download_ns / 1_000,
        decode_us = profile.decode_ns / 1_000,
        request_us = request_started.elapsed().as_micros() as u64,
        "score: compact device row path"
    );
    step.on_turn_end(false);
    ScoreOutput::from_records(
        request.prompt.len(),
        request.continuation.len(),
        prompt,
        continuation,
    )
}

/// Scores one prepared serial session through its existing [`TokenStepper`]. Checks the request
/// length, sets the request budget, and checks cancellation before feeding any prompt token. Runs
/// the prompt/continuation row walk so every serial executor shares one scoring contract.
pub(crate) fn score_serial_rows(
    step: &mut impl TokenStepper,
    request: &ScoreRequest,
    cancel: &AtomicBool,
    sampler_vocab: usize,
) -> Result<ScoreOutput> {
    if request.prompt.is_empty() {
        return Err(EngError::BadRequest(
            "score: the prompt needs at least one token".into(),
        ));
    }
    let total = request
        .prompt
        .len()
        .checked_add(request.continuation.len())
        .ok_or_else(|| EngError::BadRequest("score: the context length overflows".into()))?;
    step.set_request_budget(
        total,
        Some(u32::try_from(request.continuation.len()).unwrap_or(u32::MAX)),
    );
    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return Err(EngError::BadRequest("score: cancelled".into()));
    }
    if request.top_n <= 5 && step.supports_compact_scoring() {
        return score_serial_compact_rows(step, request, cancel, sampler_vocab);
    }
    let top_n = request.top_n;
    let prompt_scored = validate_score_cursor(step, request)?;
    let mut prompt = vec![None; request.prompt.len()];
    let mut row = if prompt_scored > 0 {
        let mut row = step.logits(request.prompt[0])?;
        for position in 1..request.prompt.len() {
            prompt[position] = Some(score_row(
                position,
                &row,
                sampler_vocab,
                request.prompt[position],
                top_n,
            )?);
            row = step.logits(request.prompt[position])?;
        }
        row
    } else {
        step.logits(request.prompt[request.prompt.len() - 1])?
    };
    let mut continuation = Vec::with_capacity(request.continuation.len());
    for (position, &token) in request.continuation.iter().enumerate() {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(EngError::BadRequest("score: cancelled".into()));
        }
        continuation.push(score_row(position, &row, sampler_vocab, token, top_n)?);
        if position + 1 < request.continuation.len() {
            row = step.logits(token)?;
        }
    }
    step.on_turn_end(false);
    ScoreOutput::from_records(
        request.prompt.len(),
        request.continuation.len(),
        prompt,
        continuation,
    )
}

/// Builds the live prefix report from one reuse store and its optional disk tier.
fn prefix_report_from<S>(
    store: &PrefixStore<S, (u64, usize)>,
    disk_tier: Option<&StepDiskTier>,
    snapshot_bytes: impl FnMut(&S) -> u64,
) -> Option<PrefixReport> {
    let disk_tier = disk_tier?;
    let tier = disk_tier.last_tier();
    let hit = if tier.source == crate::sched::job::PrefixSource::Disk {
        PrefixHit::Tip
    } else {
        match store.restored_kind() {
            Some(SaveKind::Root) => PrefixHit::Root,
            Some(SaveKind::Periodic) => PrefixHit::Periodic,
            Some(SaveKind::Block) => PrefixHit::Block,
            Some(SaveKind::Tip) => PrefixHit::Tip,
            None => PrefixHit::Miss,
        }
    };
    Some(PrefixReport {
        entries: u32::try_from(store.entries_len() + store.roots_len()).unwrap_or(u32::MAX),
        bytes: store.snapshots().map(snapshot_bytes).sum(),
        hit,
        tier,
        ..PrefixReport::default()
    })
}

// Saves one warmed snapshot when host admission and the store byte budget allow it.
fn cache_warmed_prefix_entry<S>(
    store: &mut PrefixStore<S, (u64, usize)>,
    budget: u64,
    admit: HostAdmit,
    key: &[u32],
    path: (u64, usize),
    entry: S,
    bytes_of: fn(&S) -> u64,
) {
    let Some(&pending) = key.last() else {
        return;
    };
    let incoming = bytes_of(&entry);
    let need = usize::try_from(incoming).unwrap_or(usize::MAX);
    if incoming > budget || admit(need).is_err() {
        return;
    }
    while store.snapshots().map(bytes_of).sum::<u64>() + incoming > budget {
        if !store.evict_lru_one(None) {
            break;
        }
    }
    if store.snapshots().map(bytes_of).sum::<u64>() + incoming <= budget {
        let _ = store.save_loaded(key, pending, path, SaveKind::Tip, entry);
    }
}

fn try_restore_prefix_from_disk<S: TokenStepper>(
    step: &mut S,
    reuse: &mut Reuse,
    st: &mut DecodeSession,
    below: &[u32],
    prompt_len: usize,
    ram_best: usize,
) -> Result<Option<usize>> {
    let restore_began = std::time::Instant::now();
    if step.supports_streaming_disk_io() {
        let Some(disk_tier) = reuse.disk_tier.as_mut() else {
            return Ok(None);
        };
        let Some(key_len) =
            disk_tier.promote_streaming_for_prompt(step, below, prompt_len, ram_best, reuse.piece)
        else {
            return Ok(None);
        };
        st.apply_restored_prefix(&below[..key_len]);
        let new_path = (step.kept_generation(), reuse.piece);
        reuse.store.retain_path(&new_path);
        if !step.keeps_full_state_in_ram() {
            reuse.store.drop_above(key_len);
        }
        return Ok(Some(key_len));
    }
    if !step.supports_full_snapshot() {
        return Ok(None);
    }
    let Some(disk_tier) = reuse.disk_tier.as_mut() else {
        return Ok(None);
    };
    let Some((key_len, snap)) =
        disk_tier.promote_snapshot_for_prompt(below, prompt_len, ram_best, reuse.piece)
    else {
        return Ok(None);
    };
    let snap_bytes = snap.payload_bytes();
    step.import_snapshot(&snap)?;
    let restore_ms = restore_began.elapsed().as_secs_f64() * 1_000.0;
    disk_tier.record_restore_sample(snap_bytes, restore_ms);
    st.apply_restored_prefix(&below[..key_len]);
    let new_path = (step.kept_generation(), reuse.piece);
    reuse.store.retain_path(&new_path);
    if !step.keeps_full_state_in_ram() {
        reuse.store.drop_above(key_len);
    }
    if let Ok(kept) = step.warm_kept_from_snapshot(snap) {
        cache_warmed_prefix_entry(
            &mut reuse.store,
            reuse.budget,
            reuse.admit,
            &below[..key_len],
            new_path,
            kept,
            Kept::bytes,
        );
    }
    Ok(Some(key_len))
}

fn try_restore_spec_prefix_from_disk<S: WindowModel, D: Drafter>(
    model: &mut S,
    speculator: &mut Speculator<D>,
    reuse: &mut SpecReuse,
    st: &mut DecodeSession,
    below: &[u32],
    prompt_len: usize,
    ram_best: usize,
) -> Result<Option<usize>> {
    let restore_began = std::time::Instant::now();
    if !model.supports_full_snapshot() {
        return Ok(None);
    }
    let Some(disk_tier) = reuse.disk_tier.as_mut() else {
        return Ok(None);
    };
    let Some((key_len, snap)) =
        disk_tier.promote_snapshot_for_prompt(below, prompt_len, ram_best, reuse.piece)
    else {
        return Ok(None);
    };
    let snap_bytes = snap.payload_bytes();
    model.import_snapshot(&snap)?;
    let restore_ms = restore_began.elapsed().as_secs_f64() * 1_000.0;
    disk_tier.record_restore_sample(snap_bytes, restore_ms);
    st.apply_restored_prefix(&below[..key_len]);
    speculator.reset_acceptance();
    let new_path = (model.kept_generation(), reuse.piece);
    reuse.store.retain_path(&new_path);
    if !model.keeps_full_state_in_ram() {
        reuse.store.drop_above(key_len);
    }
    if let Ok(kept) = model.warm_kept_from_snapshot(snap) {
        let taps = model.snapshot_taps();
        if taps.as_ref().is_none_or(|t| t.total_rows() == kept.rows) {
            cache_warmed_prefix_entry(
                &mut reuse.store,
                reuse.budget,
                reuse.admit,
                &below[..key_len],
                new_path,
                SpecKept { kept, taps },
                SpecKept::bytes,
            );
        }
    }
    Ok(Some(key_len))
}

impl<S: TokenStepper> ExecutorOps for SerialDecode<S> {
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.step.accounting_slot()
    }

    type Session = DecodeSession;

    fn enforces_output_constraints(&self) -> bool {
        self.step.enforces_output_constraints()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.step.numerical_terms()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.step.residency_degradation()
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        session::check_prompt(prompt_tokens, self.context_limit)
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        st.history()
    }

    fn state_positions(&self, st: &Self::Session) -> Option<(usize, Option<u32>)> {
        Some((self.step.fed(), st.pending()))
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<()> {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.on_lattice = true;
        }
        st.reset(&mut self.step)?;
        if let Some(reuse) = self.reuse.as_mut() {
            let path = (self.step.kept_generation(), reuse.piece);
            reuse.store.retain_path(&path);
        }
        Ok(())
    }

    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        _has_prefix_boundary: bool,
    ) -> Result<()> {
        self.reset(st)?;
        self.step
            .set_request_budget(prompt_tokens, completion_limit);
        Ok(())
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        let start = st.history().len();
        let fed_before = self.step.fed();
        let began = std::time::Instant::now();
        let result = st.prefill(&mut self.step, toks, self.context_limit);
        self.step.after_prefill_chunk(toks.len());
        result?;
        let elapsed_ms = began.elapsed().as_secs_f64() * 1_000.0;
        let fed_rows = self.step.fed().saturating_sub(fed_before);
        if let Some(reuse) = self.reuse.as_mut() {
            let end = st.history().len();
            if !start.is_multiple_of(reuse.piece) || !end.is_multiple_of(reuse.piece) {
                reuse.on_lattice = false;
            }
            if let Some(disk_tier) = reuse.disk_tier.as_mut() {
                disk_tier.record_prefill_sample(fed_rows, elapsed_ms);
                disk_tier.pump_background_phase(PumpPhase::Prefill);
            }
        }
        Ok(())
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        self.step.stepper_before_decode();
        let batch = st.decode(
            &mut self.step,
            generation,
            &Limits {
                eos: &self.eos,
                sampler_vocab: self.sampler_vocab,
                context_limit: self.context_limit,
            },
        );
        self.step.after_decode_batch();
        match &batch {
            Ok(b) => match b.finish {
                Some(crate::tokenizer::DecodeFinish::Cancelled) => self.step.on_turn_end(true),
                Some(_) => self.step.on_turn_end(false),
                None => {}
            },
            Err(_) => self.step.on_turn_end(true),
        }
        batch
    }

    fn supports_score(&self) -> bool {
        self.step.supports_score()
    }

    fn score(
        &mut self,
        st: &mut DecodeSession,
        request: &ScoreRequest,
        cancel: &AtomicBool,
    ) -> Result<ScoreOutput> {
        self.step.check_score_support()?;
        score_serial_session(self, st, request, cancel, |this, _st, req, cancel| {
            score_serial_rows(&mut this.step, req, cancel, this.sampler_vocab)
        })
    }

    fn after_emit(&mut self) -> Result<()> {
        if let Some(disk_tier) = self
            .reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
        {
            disk_tier.pump_background_phase(PumpPhase::Decode);
        }
        Ok(())
    }

    fn boundary(&mut self, _st: &mut Self::Session) {}

    fn prefill_piece(&self) -> Option<usize> {
        self.step.stepper_prefill_piece()
    }

    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        aligned_piece_for(
            self.reuse.as_ref().map(|r| r.piece),
            self.step.kept_bytes().is_some(),
        )
    }

    fn prefill_bank_report(&self) -> Option<PrefillBankReport> {
        self.step.stepper_prefill_bank_report()
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.step.stepper_layer_visit_report()
    }

    fn background_pending(&self) -> bool {
        self.reuse
            .as_ref()
            .and_then(|reuse| reuse.disk_tier.as_ref())
            .is_some_and(StepDiskTier::pending)
            || self.step.idle_work_pending()
    }

    fn background_step(&mut self) {
        if let Some(disk_tier) = self
            .reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
        {
            disk_tier.pump_background_phase(PumpPhase::Idle);
        }
        self.step.idle_work_step();
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        match phase {
            BackgroundPhase::Decode => {}
            BackgroundPhase::Prefill => {
                if let Some(disk_tier) = self
                    .reuse
                    .as_mut()
                    .and_then(|reuse| reuse.disk_tier.as_mut())
                {
                    disk_tier.pump_background_phase(PumpPhase::Prefill);
                }
            }
            BackgroundPhase::Idle => self.background_step(),
        }
    }

    fn background_drain(&mut self) {
        if let Some(disk_tier) = self
            .reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
        {
            disk_tier.drain_pending();
        }
    }

    fn has_disk_tier(&self) -> bool {
        self.step.direct_park_has_nvme()
            || self
                .reuse
                .as_ref()
                .is_some_and(|reuse| reuse.disk_tier.is_some())
    }

    fn prefix_limits(&self) -> StoreLimits {
        match &self.reuse {
            Some(reuse) => reuse.limits,
            None if self.step.has_direct_park_store() => self.step.direct_park_prefix_limits(),
            None => StoreLimits::default(),
        }
    }

    fn prefix_store_active(&self) -> bool {
        self.reuse
            .as_ref()
            .is_some_and(|reuse| reuse.limits.entries > 0)
            || (self.step.has_direct_park_store()
                && self.step.direct_park_prefix_limits().entries > 0)
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.store.set_tenant_scope(scope);
            if let Some(disk_tier) = reuse.disk_tier.as_mut() {
                disk_tier.set_tenant_scope(scope);
            }
        }
        self.step.direct_park_set_tenant_scope(scope);
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        self.step.resolve_forward_steer_effort(effort)
    }

    fn set_reasoning_effort(
        &mut self,
        _st: &mut Self::Session,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        self.step.set_forward_steer_effort(effort)
    }

    fn apply_cassette(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let outcome = self.step.apply_cassette_op(op);
        if outcome.invalidated {
            self.step.direct_park_clear_anchors();
            if let Some(reuse) = self.reuse.as_mut() {
                reuse.store.clear();
                if let Some(disk_tier) = reuse.disk_tier.as_mut() {
                    disk_tier.set_cassette_active(outcome.active_after);
                }
            }
        }
        outcome
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        if let Some(spacing) = self.reuse.as_ref().and_then(|r| r.block_spacing) {
            Some(spacing)
        } else {
            crate::family::session::prefix_block_spacing()
        }
    }

    /// Keeps the state at `key` for a cold start of a longer prompt that ends a chunk there. A host
    /// without the room skips the save. The request is served the same. With an opt-in disk tier
    /// attached, eligible saves are queued for non-blocking background spill.
    fn save_prefix(&mut self, st: &Self::Session, key: &[u32], kind: SaveKind) -> Result<bool> {
        if self.step.has_direct_park_store() {
            return self.step.direct_park_save_session(st, key, kind);
        }
        let (Some(reuse), Some(incoming)) = (self.reuse.as_mut(), self.step.kept_bytes()) else {
            return Ok(false);
        };
        if !reuse.on_lattice || !key.len().is_multiple_of(reuse.piece) {
            return Ok(false);
        }
        let path = (self.step.kept_generation(), reuse.piece);
        // The states of an earlier generation never match again: their bytes go first.
        reuse.store.retain_path(&path);
        let budget = SnapshotBudget {
            limit: reuse.budget,
            incoming,
            size: &Kept::bytes,
        };
        let admit = reuse.admit;
        let need = usize::try_from(incoming).unwrap_or(usize::MAX);
        let timing_on = prefix_restore_timing_enabled();
        let save_t0 = timing_on.then(std::time::Instant::now);
        let step = &mut self.step;
        let fed = step.fed();
        let saved =
            st.save_prefix_budgeted(&mut reuse.store, key, path, fed, kind, budget, || {
                admit(need)?;
                step.keep()
            })?;
        if saved && let Some(t0) = save_t0 {
            eprintln!(
                "serial_prefix_save {}",
                serde_json::json!({
                    "key_tokens": key.len(),
                    "incoming_bytes": incoming,
                    "total_us": t0.elapsed().as_micros() as u64,
                })
            );
        }
        let mut spilled_to_disk = false;
        if let Some(disk_tier) = reuse.disk_tier.as_mut()
            && disk_tier.would_spill(key)
        {
            if self.step.supports_streaming_disk_io() {
                disk_tier.flush_pending_before_spill(std::time::Duration::from_secs(30));
                if let Ok((reused, skip_prefix_rows)) = disk_tier.reusable_chunks_for(key)
                    && let Ok(Some((positions, total_bytes, slot))) =
                        self.step.export_sparse_slot(skip_prefix_rows)
                {
                    spilled_to_disk = disk_tier.spill_sparse_slot(
                        key,
                        kind,
                        positions,
                        total_bytes,
                        slot,
                        reused,
                    );
                }
            } else if saved {
                if self.step.supports_full_snapshot() {
                    if let Ok(Some(snap)) = self.step.export_snapshot() {
                        spilled_to_disk = disk_tier.spill_snapshot(key, kind, snap);
                    }
                } else if let Some(kept) = reuse
                    .store
                    .entries_lru()
                    .find(|(stored_key, _, _)| *stored_key == key)
                    .map(|(_, _, kept)| kept)
                {
                    spilled_to_disk =
                        disk_tier.spill_if_eligible(&reuse.store, key, path, kind, kept);
                }
            }
        }
        Ok(saved || spilled_to_disk)
    }

    fn restore_prefix(&mut self, st: &mut Self::Session, prompt: &[u32]) -> Result<usize> {
        self.restore_prefix_under(st, prompt, prompt.len())
    }

    /// Puts back the longest kept state whose key the prompt starts with below `tip`. Drops
    /// every longer state where KV rows share one device buffer: the rest of the prompt is
    /// written over the rows those describe. For an attached disk tier holding a strictly longer
    /// admissible checkpoint than RAM, promotes that checkpoint before restoring. Promotion uses
    /// full `StateSnapshot` for a stepper that supports it, otherwise `Kept` with
    /// checkpoint-aware evict-and-shorten.
    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        if self.step.has_direct_park_store() {
            return self.step.direct_park_restore_session(st, prompt, tip);
        }
        let Some(reuse) = self.reuse.as_mut() else {
            return Ok(0);
        };
        reuse.on_lattice = true;
        let path = (self.step.kept_generation(), reuse.piece);
        reuse.store.retain_path(&path);
        let below = if reuse.piece == 1 {
            prompt
        } else {
            &prompt[..tip.min(prompt.len())]
        };
        let ram_best = reuse.store.longest_candidate_len(below, &path).unwrap_or(0);
        if let Some(key_len) =
            try_restore_prefix_from_disk(&mut self.step, reuse, st, below, prompt.len(), ram_best)?
        {
            return Ok(key_len);
        }
        let mut promoted_from_disk = false;
        if !self.step.supports_full_snapshot()
            && let Some(disk_tier) = reuse.disk_tier.as_mut()
        {
            let admit = reuse.admit;
            promoted_from_disk = disk_tier.promote_prefix_budgeted(
                &mut reuse.store,
                below,
                prompt.len(),
                path,
                Some(reuse.budget),
                admit,
            );
        }
        let timing_on = prefix_restore_timing_enabled();
        let restore_t0 = timing_on.then(std::time::Instant::now);
        let mut put_back_us: u64 = 0;
        let step = &mut self.step;
        let restored = st.restore_prefix(&mut reuse.store, below, path, |kept| {
            let pb_t0 = timing_on.then(std::time::Instant::now);
            let res = step.put_back(kept);
            if let Some(t0) = pb_t0 {
                put_back_us = put_back_us.saturating_add(t0.elapsed().as_micros() as u64);
            }
            res
        })?;
        if let Some(t0) = restore_t0 {
            let total_us = t0.elapsed().as_micros() as u64;
            let match_us = total_us.saturating_sub(put_back_us);
            eprintln!(
                "serial_prefix_restore {}",
                serde_json::json!({
                    "prompt_tokens": prompt.len(),
                    "reused_tokens": restored,
                    "match_us": match_us,
                    "put_back_us": put_back_us,
                    "total_us": total_us,
                })
            );
        }
        if !promoted_from_disk && let Some(disk_tier) = reuse.disk_tier.as_mut() {
            disk_tier.note_ram_restore(restored);
        }
        if restored > 0 && !self.step.keeps_full_state_in_ram() {
            reuse.store.drop_above(restored);
        }
        Ok(restored)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        if self.step.has_direct_park_store() {
            return self.step.direct_park_prefix_report();
        }
        let reuse = self.reuse.as_ref()?;
        prefix_report_from(&reuse.store, reuse.disk_tier.as_ref(), Kept::bytes)
    }

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        if self.step.has_direct_park_store() {
            return self.step.direct_park_catalog();
        }
        let Some(reuse) = self.reuse.as_ref() else {
            return Vec::new();
        };
        let path = (self.step.kept_generation(), reuse.piece);
        reuse.store.catalog_for_path(&path, |_| None)
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.step.dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.step.moe_heat_report()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.step.moe_heat_counts()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.step.moe_evict_report()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.step.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.step.kv_transform()
    }

    fn session_park_telemetry_arc(&self) -> Option<Arc<SessionParkTelemetry>> {
        self.step.direct_park_telemetry()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        self.reuse
            .as_mut()
            .and_then(|r| r.disk_tier.as_mut())
            .map(StepDiskTier::ensure_shared_budget)
    }
}

/// Kept running state plus an optional trailing target-feature tap window for speculative prefix
/// reuse across multi-turn sessions.
struct SpecKept {
    kept: Kept,
    taps: Option<crate::family::speculate::taps::TapSnapshot>,
}

impl SpecKept {
    fn bytes(&self) -> u64 {
        self.kept
            .bytes()
            .saturating_add(self.taps.as_ref().map_or(0, |t| t.bytes()))
    }
}

struct SpecReuse {
    piece: usize,
    budget: u64,
    admit: HostAdmit,
    limits: StoreLimits,
    store: PrefixStore<SpecKept, (u64, usize)>,
    on_lattice: bool,
    disk_tier: Option<StepDiskTier>,
}

/// Runs one [`WindowModel`] through [`Speculator`], publishing the exact token stream a one-row
/// [`SerialDecode`] would while advancing up to `max_drafts + 1` tokens per decode call.
pub(crate) struct SpeculativeDecode<S, D> {
    model: S,
    speculator: Speculator<D>,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: usize,
    reuse: Option<SpecReuse>,
    ledger: Arc<ResourceLedger>,
}

impl<S: WindowModel, D: Drafter> SpeculativeDecode<S, D> {
    #[allow(
        dead_code,
        reason = "constructed by CPU and CUDA speculative serving and tests"
    )]
    pub(crate) fn new(
        mut model: S,
        speculator: Speculator<D>,
        eos: Vec<u32>,
        sampler_vocab: usize,
        context_limit: usize,
    ) -> Self {
        let ledger = attach_stepper_ledger(&mut model);
        Self {
            model,
            speculator,
            eos,
            sampler_vocab,
            context_limit,
            reuse: None,
            ledger,
        }
    }

    /// Enables host prefix reuse (recurrent running state + trailing feature-tap window) on
    /// `piece`-aligned boundaries bounded by `budget`, `admit`, and `limits`.
    #[allow(
        dead_code,
        reason = "wired by CPU and CUDA speculative serving and tests"
    )]
    pub(crate) fn with_reuse_limits(
        mut self,
        piece: usize,
        budget: Option<u64>,
        admit: HostAdmit,
        limits: StoreLimits,
    ) -> Self {
        if piece > 0 && self.model.kept_bytes().is_some() {
            self.reuse = Some(SpecReuse {
                piece,
                budget: budget.unwrap_or(u64::MAX),
                admit,
                limits,
                store: PrefixStore::with_limits(limits),
                on_lattice: true,
                disk_tier: None,
            });
        }
        self
    }

    /// Attaches an opt-in persistent disk tier to a speculative executor whose prompt reuse is enabled.
    #[allow(
        dead_code,
        reason = "wired by CPU and CUDA speculative serving and tests"
    )]
    pub(crate) fn with_disk_tier(mut self, mut tier: StepDiskTier) -> Self {
        if let Some(reuse) = self.reuse.as_mut() {
            tier.attach_resource_ledger(&self.ledger);
            reuse.disk_tier = Some(tier);
        }
        self
    }

    #[cfg(test)]
    pub(crate) fn speculator(&self) -> &Speculator<D> {
        &self.speculator
    }

    #[cfg(test)]
    pub(crate) fn speculator_mut(&mut self) -> &mut Speculator<D> {
        &mut self.speculator
    }

    #[cfg(test)]
    pub(crate) fn model(&self) -> &S {
        &self.model
    }

    #[cfg(test)]
    pub(crate) fn model_mut(&mut self) -> &mut S {
        &mut self.model
    }
}

impl<S: WindowModel, D: Drafter> ExecutorOps for SpeculativeDecode<S, D> {
    type Session = DecodeSession;

    /// The speculative arm has no independent target logits row: scoring through it would
    /// fabricate a target score. Refuse explicitly until a plain scoring arm is selected.
    fn supports_score(&self) -> bool {
        false
    }

    fn enforces_output_constraints(&self) -> bool {
        self.model.enforces_output_constraints()
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        session::check_prompt(prompt_tokens, self.context_limit)
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        st.history()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.model.residency_degradation()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.model.numerical_terms()
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<()> {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.on_lattice = true;
        }
        self.speculator.reset_acceptance();
        st.reset(&mut self.model)?;
        if let Some(reuse) = self.reuse.as_mut() {
            let path = (self.model.kept_generation(), reuse.piece);
            reuse.store.retain_path(&path);
        }
        Ok(())
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        let start = st.history().len();
        let fed_before = self.model.fed();
        let began = std::time::Instant::now();
        st.prefill(&mut self.model, toks, self.context_limit)?;
        let elapsed_ms = began.elapsed().as_secs_f64() * 1_000.0;
        let fed_rows = self.model.fed().saturating_sub(fed_before);
        if let Some(reuse) = self.reuse.as_mut() {
            let end = st.history().len();
            if !start.is_multiple_of(reuse.piece) || !end.is_multiple_of(reuse.piece) {
                reuse.on_lattice = false;
            }
            if let Some(disk_tier) = reuse.disk_tier.as_mut() {
                disk_tier.record_prefill_sample(fed_rows, elapsed_ms);
                disk_tier.pump_background_phase(PumpPhase::Prefill);
            }
        }
        Ok(())
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        let batch = self.speculator.decode(
            st,
            &mut self.model,
            generation,
            &Limits {
                eos: &self.eos,
                sampler_vocab: self.sampler_vocab,
                context_limit: self.context_limit,
            },
        );
        match &batch {
            Ok(b) => match b.finish {
                Some(crate::tokenizer::DecodeFinish::Cancelled) => self.model.on_turn_end(true),
                Some(_) => self.model.on_turn_end(false),
                None => {}
            },
            Err(_) => self.model.on_turn_end(true),
        }
        batch
    }

    fn after_emit(&mut self) -> Result<()> {
        if let Some(disk_tier) = self
            .reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
        {
            disk_tier.pump_background_phase(PumpPhase::Decode);
        }
        Ok(())
    }

    fn boundary(&mut self, _st: &mut Self::Session) {
        if self.speculator.stats.windows > 0 {
            let t = self.speculator.timing();
            eprintln!(
                "speculate: {} | {} | draft={:.2}ms/call verify={:.2}ms/call",
                self.speculator.stats.line(),
                self.speculator.stats.position_summary(),
                t.mean_draft_ms(),
                t.mean_verify_ms(),
            );
        }
    }

    fn prefill_piece(&self) -> Option<usize> {
        self.model.stepper_prefill_piece()
    }

    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        aligned_piece_for(
            self.reuse.as_ref().map(|r| r.piece),
            self.model.kept_bytes().is_some(),
        )
    }

    fn prefill_bank_report(&self) -> Option<PrefillBankReport> {
        self.model.stepper_prefill_bank_report()
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.model.stepper_layer_visit_report()
    }

    fn background_pending(&self) -> bool {
        self.reuse
            .as_ref()
            .and_then(|reuse| reuse.disk_tier.as_ref())
            .is_some_and(StepDiskTier::pending)
            || self.model.idle_work_pending()
    }

    fn background_step(&mut self) {
        if let Some(disk_tier) = self
            .reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
        {
            disk_tier.pump_background_phase(PumpPhase::Idle);
        }
        self.model.idle_work_step();
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        match phase {
            BackgroundPhase::Decode => {}
            BackgroundPhase::Prefill => {
                if let Some(disk_tier) = self
                    .reuse
                    .as_mut()
                    .and_then(|reuse| reuse.disk_tier.as_mut())
                {
                    disk_tier.pump_background_phase(PumpPhase::Prefill);
                }
            }
            BackgroundPhase::Idle => self.background_step(),
        }
    }

    fn background_drain(&mut self) {
        if let Some(disk_tier) = self
            .reuse
            .as_mut()
            .and_then(|reuse| reuse.disk_tier.as_mut())
        {
            disk_tier.drain_pending();
        }
    }

    fn has_disk_tier(&self) -> bool {
        self.reuse
            .as_ref()
            .is_some_and(|reuse| reuse.disk_tier.is_some())
    }

    fn prefix_limits(&self) -> StoreLimits {
        match &self.reuse {
            Some(reuse) => reuse.limits,
            None => StoreLimits::default(),
        }
    }

    fn prefix_store_active(&self) -> bool {
        self.reuse
            .as_ref()
            .is_some_and(|reuse| reuse.limits.entries > 0)
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.store.set_tenant_scope(scope);
            if let Some(disk_tier) = reuse.disk_tier.as_mut() {
                disk_tier.set_tenant_scope(scope);
            }
        }
    }

    fn save_prefix(&mut self, st: &Self::Session, key: &[u32], kind: SaveKind) -> Result<bool> {
        let (Some(reuse), Some(kept_bytes)) = (self.reuse.as_mut(), self.model.kept_bytes()) else {
            return Ok(false);
        };
        if !reuse.on_lattice || !key.len().is_multiple_of(reuse.piece) {
            return Ok(false);
        }
        let path = (self.model.kept_generation(), reuse.piece);
        reuse.store.retain_path(&path);
        let incoming = kept_bytes.saturating_add(self.model.tap_snapshot_bytes());
        let budget = SnapshotBudget {
            limit: reuse.budget,
            incoming,
            size: &SpecKept::bytes,
        };
        let admit = reuse.admit;
        let need = usize::try_from(incoming).unwrap_or(usize::MAX);
        let model = &mut self.model;
        let fed = model.fed();
        let saved =
            st.save_prefix_budgeted(&mut reuse.store, key, path, fed, kind, budget, || {
                admit(need)?;
                let kept = model.keep()?;
                let taps = model.snapshot_taps();
                if let Some(ref snap) = taps
                    && snap.total_rows() != kept.rows
                {
                    return Err(EngError::BadRequest(format!(
                        "tap snapshot rows {} differ from kept state rows {}",
                        snap.total_rows(),
                        kept.rows
                    )));
                }
                Ok(SpecKept { kept, taps })
            })?;
        if saved
            && let Some(disk_tier) = reuse.disk_tier.as_mut()
            && disk_tier.would_spill(key)
            && self.model.supports_full_snapshot()
            && let Ok(Some(snap)) = self.model.export_snapshot()
        {
            let _ = disk_tier.spill_snapshot(key, kind, snap);
        }
        Ok(saved)
    }

    fn restore_prefix(&mut self, st: &mut Self::Session, prompt: &[u32]) -> Result<usize> {
        self.restore_prefix_under(st, prompt, prompt.len())
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        let Some(reuse) = self.reuse.as_mut() else {
            return Ok(0);
        };
        reuse.on_lattice = true;
        let path = (self.model.kept_generation(), reuse.piece);
        reuse.store.retain_path(&path);
        let below = if reuse.piece == 1 {
            prompt
        } else {
            &prompt[..tip.min(prompt.len())]
        };
        let ram_best = reuse.store.longest_candidate_len(below, &path).unwrap_or(0);
        if let Some(key_len) = try_restore_spec_prefix_from_disk(
            &mut self.model,
            &mut self.speculator,
            reuse,
            st,
            below,
            prompt.len(),
            ram_best,
        )? {
            return Ok(key_len);
        }
        let model = &mut self.model;
        let restored = st.restore_prefix(&mut reuse.store, below, path, |entry| {
            if let Some(ref taps) = entry.taps
                && taps.total_rows() != entry.kept.rows
            {
                return Err(EngError::BadRequest(format!(
                    "tap snapshot rows {} differ from kept state rows {}",
                    taps.total_rows(),
                    entry.kept.rows
                )));
            }
            model.put_back(&entry.kept)?;
            if let Some(ref taps) = entry.taps {
                model.restore_taps(taps)?;
            }
            Ok(())
        })?;
        if let Some(disk_tier) = reuse.disk_tier.as_mut() {
            disk_tier.note_ram_restore(restored);
        }
        if restored > 0 {
            self.speculator.reset_acceptance();
            if !self.model.keeps_full_state_in_ram() {
                reuse.store.drop_above(restored);
            }
        }
        Ok(restored)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        let reuse = self.reuse.as_ref()?;
        prefix_report_from(&reuse.store, reuse.disk_tier.as_ref(), SpecKept::bytes)
    }

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        let Some(reuse) = self.reuse.as_ref() else {
            return Vec::new();
        };
        let path = (self.model.kept_generation(), reuse.piece);
        reuse.store.catalog_for_path(&path, |_| None)
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.model.dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.model.moe_heat_report()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.model.moe_heat_counts()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.model.moe_evict_report()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.model.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.model.kv_transform()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        self.reuse
            .as_mut()
            .and_then(|r| r.disk_tier.as_mut())
            .map(StepDiskTier::ensure_shared_budget)
    }
}

/// Dispatches between a default plain executor and an opt-in speculative executor without dynamic
/// dispatch or touching the plain path's CUDA graph replay or prefix-reuse behavior.
#[allow(dead_code, reason = "constructed by CPU and CUDA serving and tests")]
pub(crate) enum EitherExecutor<A, B> {
    Plain(A),
    Spec(B),
}

/// Generic `ExecutorOps` adapter for classifier-style decision engines.
pub(crate) struct DecisionAdapter<R>(pub(crate) R);

impl<R: crate::family::decision::DecisionRunner> ExecutorOps for DecisionAdapter<R> {
    type Session = ();

    fn enforces_output_constraints(&self) -> bool {
        false
    }

    fn supports_decision(&self) -> bool {
        true
    }

    fn decision_validator(&self) -> Option<crate::family::decision::DecisionValidator> {
        self.0.decision_validator()
    }

    fn decision(
        &mut self,
        request: &crate::family::decision::DecisionRequest,
        cancel: &AtomicBool,
    ) -> Result<Option<crate::family::decision::DecisionOutput>> {
        self.0.run_decision(request, cancel)
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        self.0.resource_ledger_arc()
    }

    fn check_prompt(&self, _prompt_tokens: usize) -> Result<()> {
        Err(EngError::BadRequest(
            "this engine serves decision requests via POST /v1/decision only".into(),
        ))
    }

    fn history<'s>(&self, _st: &'s Self::Session) -> &'s [u32] {
        &[]
    }

    fn reset(&mut self, _st: &mut Self::Session) -> Result<()> {
        Ok(())
    }

    fn prefill(&mut self, _st: &mut Self::Session, _toks: &[u32]) -> Result<()> {
        Err(EngError::BadRequest(
            "this engine serves decision requests via POST /v1/decision only".into(),
        ))
    }

    fn decode(
        &mut self,
        _st: &mut Self::Session,
        _generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        Err(EngError::BadRequest(
            "this engine serves decision requests via POST /v1/decision only".into(),
        ))
    }

    fn boundary(&mut self, _st: &mut Self::Session) {}
}

impl<A, B> ExecutorOps for EitherExecutor<A, B>
where
    A: ExecutorOps<Session = DecodeSession>,
    B: ExecutorOps<Session = DecodeSession>,
{
    type Session = DecodeSession;

    /// The wrapper answers for the side that is actually running: a side that cannot enforce an
    /// output constraint must not be reported as enforcing it.
    fn enforces_output_constraints(&self) -> bool {
        match self {
            Self::Plain(a) => a.enforces_output_constraints(),
            Self::Spec(b) => b.enforces_output_constraints(),
        }
    }

    /// The wrapper is transparent for scoring too. The arm that is running owns both the capability
    /// answer and the implementation. Thus a speculative arm that cannot expose a logits row is not
    /// reported as a scoring executor.
    fn supports_score(&self) -> bool {
        match self {
            Self::Plain(a) => a.supports_score(),
            Self::Spec(b) => b.supports_score(),
        }
    }

    fn score(
        &mut self,
        st: &mut Self::Session,
        request: &ScoreRequest,
        cancel: &AtomicBool,
    ) -> Result<ScoreOutput> {
        match self {
            Self::Plain(a) => a.score(st, request, cancel),
            Self::Spec(b) => b.score(st, request, cancel),
        }
    }

    fn supports_decision(&self) -> bool {
        match self {
            Self::Plain(a) => a.supports_decision(),
            Self::Spec(b) => b.supports_decision(),
        }
    }

    fn decision_validator(&self) -> Option<crate::family::decision::DecisionValidator> {
        match self {
            Self::Plain(a) => a.decision_validator(),
            Self::Spec(b) => b.decision_validator(),
        }
    }

    fn decision(
        &mut self,
        request: &crate::family::decision::DecisionRequest,
        cancel: &AtomicBool,
    ) -> Result<Option<crate::family::decision::DecisionOutput>> {
        match self {
            Self::Plain(a) => a.decision(request, cancel),
            Self::Spec(b) => b.decision(request, cancel),
        }
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        match self {
            Self::Plain(a) => a.check_prompt(prompt_tokens),
            Self::Spec(b) => b.check_prompt(prompt_tokens),
        }
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        match self {
            Self::Plain(a) => a.numerical_terms(),
            Self::Spec(b) => b.numerical_terms(),
        }
    }

    fn residency_degradation(&self) -> Option<String> {
        match self {
            Self::Plain(a) => a.residency_degradation(),
            Self::Spec(b) => b.residency_degradation(),
        }
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        match self {
            Self::Plain(a) => a.history(st),
            Self::Spec(b) => b.history(st),
        }
    }

    fn state_positions(&self, st: &Self::Session) -> Option<(usize, Option<u32>)> {
        match self {
            Self::Plain(a) => a.state_positions(st),
            Self::Spec(b) => b.state_positions(st),
        }
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<()> {
        match self {
            Self::Plain(a) => a.reset(st),
            Self::Spec(b) => b.reset(st),
        }
    }

    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        match self {
            Self::Plain(a) => {
                a.reset_for_request(st, prompt_tokens, completion_limit, has_prefix_boundary)
            }
            Self::Spec(b) => {
                b.reset_for_request(st, prompt_tokens, completion_limit, has_prefix_boundary)
            }
        }
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        match self {
            Self::Plain(a) => a.prefill(st, toks),
            Self::Spec(b) => b.prefill(st, toks),
        }
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        match self {
            Self::Plain(a) => a.decode(st, generation),
            Self::Spec(b) => b.decode(st, generation),
        }
    }

    fn after_emit(&mut self) -> Result<()> {
        match self {
            Self::Plain(a) => a.after_emit(),
            Self::Spec(b) => b.after_emit(),
        }
    }

    fn boundary(&mut self, st: &mut Self::Session) {
        match self {
            Self::Plain(a) => a.boundary(st),
            Self::Spec(b) => b.boundary(st),
        }
    }

    fn prefill_piece(&self) -> Option<usize> {
        match self {
            Self::Plain(a) => a.prefill_piece(),
            Self::Spec(b) => b.prefill_piece(),
        }
    }

    fn prefill_bank_report(&self) -> Option<PrefillBankReport> {
        match self {
            Self::Plain(a) => a.prefill_bank_report(),
            Self::Spec(b) => b.prefill_bank_report(),
        }
    }

    fn background_pending(&self) -> bool {
        match self {
            Self::Plain(a) => a.background_pending(),
            Self::Spec(b) => b.background_pending(),
        }
    }

    fn next_background_wait(&self) -> Option<std::time::Duration> {
        match self {
            Self::Plain(a) => a.next_background_wait(),
            Self::Spec(b) => b.next_background_wait(),
        }
    }

    fn background_step(&mut self) {
        match self {
            Self::Plain(a) => a.background_step(),
            Self::Spec(b) => b.background_step(),
        }
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        match self {
            Self::Plain(a) => a.background_step_phase(phase),
            Self::Spec(b) => b.background_step_phase(phase),
        }
    }

    fn background_drain(&mut self) {
        match self {
            Self::Plain(a) => a.background_drain(),
            Self::Spec(b) => b.background_drain(),
        }
    }

    fn has_disk_tier(&self) -> bool {
        match self {
            Self::Plain(a) => a.has_disk_tier(),
            Self::Spec(b) => b.has_disk_tier(),
        }
    }

    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        match self {
            Self::Plain(a) => a.aligned_tip_checkpoint_piece(),
            Self::Spec(b) => b.aligned_tip_checkpoint_piece(),
        }
    }

    fn prefix_lattice_piece(&self) -> Option<usize> {
        match self {
            Self::Plain(a) => a.prefix_lattice_piece(),
            Self::Spec(b) => b.prefix_lattice_piece(),
        }
    }

    fn score_prefix_fed_align(&self) -> Option<usize> {
        match self {
            Self::Plain(a) => a.score_prefix_fed_align(),
            Self::Spec(b) => b.score_prefix_fed_align(),
        }
    }

    fn prefix_limits(&self) -> StoreLimits {
        match self {
            Self::Plain(a) => a.prefix_limits(),
            Self::Spec(b) => b.prefix_limits(),
        }
    }

    fn prefix_store_active(&self) -> bool {
        match self {
            Self::Plain(a) => a.prefix_store_active(),
            Self::Spec(b) => b.prefix_store_active(),
        }
    }

    fn save_prefix(&mut self, st: &Self::Session, key: &[u32], kind: SaveKind) -> Result<bool> {
        match self {
            Self::Plain(a) => a.save_prefix(st, key, kind),
            Self::Spec(b) => b.save_prefix(st, key, kind),
        }
    }

    fn restore_prefix(&mut self, st: &mut Self::Session, prompt: &[u32]) -> Result<usize> {
        match self {
            Self::Plain(a) => a.restore_prefix(st, prompt),
            Self::Spec(b) => b.restore_prefix(st, prompt),
        }
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        match self {
            Self::Plain(a) => a.restore_prefix_under(st, prompt, tip),
            Self::Spec(b) => b.restore_prefix_under(st, prompt, tip),
        }
    }

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        match self {
            Self::Plain(a) => a.prefix_catalog(),
            Self::Spec(b) => b.prefix_catalog(),
        }
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        match self {
            Self::Plain(a) => a.dormant_report(),
            Self::Spec(b) => b.dormant_report(),
        }
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        match self {
            Self::Plain(a) => a.moe_heat_report(),
            Self::Spec(b) => b.moe_heat_report(),
        }
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        match self {
            Self::Plain(a) => a.moe_heat_counts(),
            Self::Spec(b) => b.moe_heat_counts(),
        }
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        match self {
            Self::Plain(a) => a.moe_evict_report(),
            Self::Spec(b) => b.moe_evict_report(),
        }
    }

    fn kv_dtype_label(&self) -> Option<String> {
        match self {
            Self::Plain(a) => a.kv_dtype_label(),
            Self::Spec(b) => b.kv_dtype_label(),
        }
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        match self {
            Self::Plain(a) => a.kv_transform(),
            Self::Spec(b) => b.kv_transform(),
        }
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        match self {
            Self::Plain(a) => a.prefix_report(),
            Self::Spec(b) => b.prefix_report(),
        }
    }

    fn session_parking_armed(&self) -> bool {
        match self {
            Self::Plain(a) => a.session_parking_armed(),
            Self::Spec(b) => b.session_parking_armed(),
        }
    }

    fn semantic_anchors_armed(&self) -> bool {
        match self {
            Self::Plain(a) => a.semantic_anchors_armed(),
            Self::Spec(b) => b.semantic_anchors_armed(),
        }
    }

    fn supports_exact_length_anchor_swap(&self) -> bool {
        match self {
            Self::Plain(a) => a.supports_exact_length_anchor_swap(),
            Self::Spec(b) => b.supports_exact_length_anchor_swap(),
        }
    }

    fn restore_prefix_exact_or_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
    ) -> Result<usize> {
        match self {
            Self::Plain(a) => a.restore_prefix_exact_or_under(st, prompt),
            Self::Spec(b) => b.restore_prefix_exact_or_under(st, prompt),
        }
    }

    fn save_semantic_anchor(
        &mut self,
        st: &Self::Session,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        match self {
            Self::Plain(a) => a.save_semantic_anchor(st, key, kind, cancel),
            Self::Spec(b) => b.save_semantic_anchor(st, key, kind, cancel),
        }
    }

    fn park_idle_session(
        &mut self,
        st: &mut Self::Session,
        reason: crate::family::session_park::ParkReason,
        cancel: &AtomicBool,
    ) -> Result<()> {
        match self {
            Self::Plain(a) => a.park_idle_session(st, reason, cancel),
            Self::Spec(b) => b.park_idle_session(st, reason, cancel),
        }
    }

    fn session_park_telemetry_arc(
        &self,
    ) -> Option<std::sync::Arc<crate::family::session_park::SessionParkTelemetry>> {
        match self {
            Self::Plain(a) => a.session_park_telemetry_arc(),
            Self::Spec(b) => b.session_park_telemetry_arc(),
        }
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        match self {
            Self::Plain(a) => a.resource_ledger_arc(),
            Self::Spec(b) => b.resource_ledger_arc(),
        }
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        match self {
            Self::Plain(a) => a.shared_disk_budget(),
            Self::Spec(b) => b.shared_disk_budget(),
        }
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        match self {
            Self::Plain(a) => a.accounting_slot(),
            Self::Spec(b) => b.accounting_slot(),
        }
    }

    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        match self {
            Self::Plain(a) => a.session_capacity_bounds(),
            Self::Spec(b) => b.session_capacity_bounds(),
        }
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        match self {
            Self::Plain(a) => a.set_tenant_scope(scope),
            Self::Spec(b) => b.set_tenant_scope(scope),
        }
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        match self {
            Self::Plain(a) => a.resolve_forward_steer_effort(effort),
            Self::Spec(b) => b.resolve_forward_steer_effort(effort),
        }
    }

    fn set_reasoning_effort(
        &mut self,
        st: &mut Self::Session,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        match self {
            Self::Plain(a) => a.set_reasoning_effort(st, effort),
            Self::Spec(b) => b.set_reasoning_effort(st, effort),
        }
    }

    fn apply_cassette(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        match self {
            Self::Plain(a) => a.apply_cassette(op),
            Self::Spec(b) => b.apply_cassette(op),
        }
    }

    fn coalesce_qualified_default(&self) -> bool {
        match self {
            Self::Plain(a) => a.coalesce_qualified_default(),
            Self::Spec(b) => b.coalesce_qualified_default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BatchPolicy, ExecutorOps, GenerationState, KEPT_LIMITS, SerialDecode};
    use crate::EngError;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::session::{DecodeSession, Kept, SaveKind, StoreLimits, TokenStepper};
    use crate::tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, Tokenizer};
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0},"merges":[]}}"#;

    fn new_decoder() -> IncrementalDecoder {
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("parse tokenizer");
        IncrementalDecoder::new(&tokenizer)
    }

    fn new_state() -> GenerationState {
        GenerationState::new(new_decoder())
    }

    #[test]
    fn the_helper_builds_a_state_whose_decoder_decodes() {
        let mut state = new_state();
        assert_eq!(state.decoder.push(0).expect("push token 0"), "a");
    }

    #[test]
    fn a_new_generation_state_starts_uncancelled_and_owns_its_flag() {
        let first = new_state();
        let second = new_state();
        assert!(!first.cancel.load(Ordering::SeqCst), "first starts set");
        first.cancel.store(true, Ordering::SeqCst);
        assert!(first.cancel.load(Ordering::SeqCst), "store is lost");
        assert!(
            !second.cancel.load(Ordering::SeqCst),
            "second shares the flag of first"
        );
    }

    #[test]
    fn a_new_generation_state_samples_greedily() {
        let mut state = new_state();
        for _ in 0..5 {
            let id = state.sampler.sample(&[0.0, 2.0, 1.0]).expect("sample");
            assert_eq!(id, 1);
        }
    }

    #[derive(Default)]
    struct Step(Vec<u32>);

    impl TokenStepper for Step {
        const OPERATION: &'static str = "test_serial_decode";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.0.push(token);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.feed(token)?;
            assert_eq!(self.0, [0, 0, 0]);
            Ok(vec![1.0])
        }

        fn fed(&self) -> usize {
            self.0.len()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.0.clear();
            Ok(())
        }
    }

    struct ScoreStep {
        fed: Vec<u32>,
    }

    impl TokenStepper for ScoreStep {
        const OPERATION: &'static str = "test_score";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.fed.push(token);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.fed.push(token);
            Ok(match self.fed.len() {
                1 => vec![0.0, 2.0, 0.0],
                2 => vec![0.0, 0.0, 2.0],
                _ => vec![0.0, 0.0, 0.0],
            })
        }

        fn fed(&self) -> usize {
            self.fed.len()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.fed.clear();
            Ok(())
        }
    }

    #[test]
    fn score_separates_prompt_and_continuation_and_reports_full_rows() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8);
        let mut session = DecodeSession::default();
        let request = crate::family::scoring::ScoreRequest {
            prompt: vec![0, 1],
            continuation: vec![2],
            top_n: 2,
            include_prompt_logprobs: true,
        };
        let output = executor
            .score(
                &mut session,
                &request,
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(output.prompt_tokens, 2);
        assert_eq!(output.continuation_tokens, 1);
        assert!(output.prompt[0].is_none());
        let prompt = output.prompt[1].as_ref().unwrap();
        assert_eq!((prompt.position, prompt.token, prompt.argmax), (1, 1, 1));
        let lse = (2.0_f64 + 2.0_f64.exp()).ln();
        assert!((prompt.logprob - (2.0 - lse)).abs() < 1e-12);
        let continuation = &output.continuation[0];
        assert_eq!(
            (
                continuation.position,
                continuation.token,
                continuation.argmax
            ),
            (0, 2, 2)
        );
        assert!((continuation.logprob - (2.0 - lse)).abs() < 1e-12);
        assert_eq!(continuation.top_logprobs.len(), 2);
        assert!((output.nll.unwrap() - (lse - 2.0)).abs() < 1e-12);
        assert_eq!(executor.step.fed, [0, 1]);
    }

    fn score_request(
        prompt: Vec<u32>,
        continuation: Vec<u32>,
        include_prompt_logprobs: bool,
    ) -> crate::family::scoring::ScoreRequest {
        crate::family::scoring::ScoreRequest {
            prompt,
            continuation,
            top_n: 2,
            include_prompt_logprobs,
        }
    }

    #[test]
    fn prompt_logprobs_are_optional_and_do_not_change_the_continuation() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8);
        let mut session = DecodeSession::default();
        let output = executor
            .score(
                &mut session,
                &score_request(vec![0, 1], vec![2], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap();
        assert!(output.prompt.iter().all(Option::is_none));
        assert_eq!(output.continuation.len(), 1);
        let lse = (2.0_f64 + 2.0_f64.exp()).ln();
        assert!((output.continuation[0].logprob - (2.0 - lse)).abs() < 1e-12);
        assert_eq!(executor.step.fed, [0, 1]);
    }

    #[test]
    fn a_one_token_prompt_scores_the_continuation_from_its_row() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8);
        let mut session = DecodeSession::default();
        let output = executor
            .score(
                &mut session,
                &score_request(vec![0], vec![1], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap();
        let lse = (2.0_f64 + 2.0_f64.exp()).ln();
        assert!((output.continuation[0].logprob - (2.0 - lse)).abs() < 1e-12);
        assert_eq!(executor.step.fed, [0]);
    }

    #[test]
    fn an_empty_continuation_has_no_summary_but_scores_the_prompt() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8);
        let mut session = DecodeSession::default();
        let output = executor
            .score(
                &mut session,
                &score_request(vec![0, 1], Vec::new(), true),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap();
        assert!(output.nll.is_none());
        assert!(output.mean_logprob.is_none());
        assert!(output.perplexity.is_none());
        assert!(output.entropy.is_none());
        assert!(output.prompt[1].is_some());
        assert!(output.continuation.is_empty());
        assert_eq!(executor.step.fed, [0, 1]);
    }

    #[test]
    fn a_score_that_does_not_fit_refuses_before_touching_the_session() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 4);
        let mut session = DecodeSession::default();
        // A two-token prefill feeds its head row and leaves the last token pending.
        executor.prefill(&mut session, &[0, 1]).unwrap();
        assert_eq!(session.history(), [0, 1]);
        assert_eq!(executor.step.fed, [0]);
        let error = executor
            .score(
                &mut session,
                &score_request(vec![0, 1, 2], vec![3], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap_err();
        assert!(matches!(error, EngError::PromptTooLong { .. }), "{error:?}");
        assert_eq!(session.history(), [0, 1]);
        assert_eq!(executor.step.fed, [0]);
    }

    #[test]
    fn a_cancelled_score_resets_the_session_and_reports_cancelled() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8);
        let mut session = DecodeSession::default();
        executor.prefill(&mut session, &[0]).unwrap();
        let error = executor
            .score(
                &mut session,
                &score_request(vec![0], vec![1], false),
                &std::sync::atomic::AtomicBool::new(true),
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("cancelled"));
        assert!(session.history().is_empty());
        assert!(executor.step.fed.is_empty());
    }

    #[test]
    fn a_score_reads_only_the_sampler_vocabulary() {
        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 2, 8);
        let mut session = DecodeSession::default();
        let output = executor
            .score(
                &mut session,
                &score_request(vec![0], vec![1], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap();
        let lse = (1.0 + 2.0_f64.exp()).ln();
        assert!((output.continuation[0].logprob - (2.0 - lse)).abs() < 1e-12);
        let error = executor
            .score(
                &mut session,
                &score_request(vec![0], vec![2], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap_err();
        assert!(format!("{error:?}").contains("outside the 2-id vocabulary"));
    }

    #[test]
    fn serial_decode_feeds_each_prompt_token_once_and_honors_the_budget() {
        for pieces in [&[&[0, 0, 0][..]][..], &[&[0][..], &[0, 0][..]][..]] {
            let mut executor = SerialDecode::new(Step::default(), vec![], 1, 4);
            let mut session = DecodeSession::default();
            for piece in pieces {
                executor.prefill(&mut session, piece).unwrap();
            }
            assert_eq!(executor.step.fed(), 2);
            let mut generation = new_state().with_max_tokens(1);
            let batch = executor.decode(&mut session, &mut generation).unwrap();
            assert_eq!(batch.tokens, [0]);
            assert_eq!(batch.text, "a");
            assert!(matches!(batch.finish, Some(DecodeFinish::Length)));
            assert_eq!(executor.history(&session), [0, 0, 0, 0]);
            executor.reset(&mut session).unwrap();
            assert_eq!(executor.step.fed(), 0);
            assert!(executor.history(&session).is_empty());
        }
    }

    struct Bare;

    impl ExecutorOps for Bare {
        type Session = Vec<u32>;
        fn history<'s>(&self, st: &'s Vec<u32>) -> &'s [u32] {
            st
        }
        fn reset(&mut self, st: &mut Vec<u32>) -> Result<(), EngError> {
            st.clear();
            Ok(())
        }
        fn prefill(&mut self, st: &mut Vec<u32>, toks: &[u32]) -> Result<(), EngError> {
            st.extend_from_slice(toks);
            Ok(())
        }
        fn decode(
            &mut self,
            _st: &mut Vec<u32>,
            _generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            Err(EngError::BadRequest(
                "bare executor does not decode".to_string(),
            ))
        }
        fn boundary(&mut self, _st: &mut Vec<u32>) {}
    }

    #[test]
    fn an_executor_without_window_support_keeps_solo_defaults() {
        let mut executor = Bare;
        assert_eq!(executor.max_seqs(), 1);
        // Nor does it opt into the batch worker's measured choices.
        assert_eq!(executor.batch_policy(), BatchPolicy::default());
        assert_eq!(executor.batch_policy().idle_pieces, 1);
        assert_eq!(executor.batch_policy().idle_trim, None);
        assert!(matches!(
            executor.new_session(),
            Err(EngError::BadRequest(_))
        ));
        let mut session = vec![1, 2, 3];
        let mut generation = new_state();
        assert!(matches!(
            executor.decode_window(&mut [&mut session], &mut [&mut generation]),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(session, [1, 2, 3]);
    }

    #[test]
    fn an_executor_without_prefix_support_saves_nothing_and_restores_nothing() {
        let mut executor = Bare;
        let mut session = vec![1, 2, 3];
        assert!(
            !executor
                .save_prefix(&session, &[1, 2, 3], SaveKind::Tip)
                .expect("save")
        );
        assert_eq!(
            executor
                .restore_prefix(&mut session, &[1, 2, 3, 4])
                .expect("restore"),
            0
        );
        assert_eq!(session, vec![1, 2, 3], "the session is unchanged");
    }

    #[test]
    fn an_executor_without_prefix_support_reports_the_addendum_one_limits() {
        assert_eq!(
            Bare.prefix_limits(),
            StoreLimits {
                roots: 0,
                entries: 1
            },
            "zero roots and one entry (a literal, not the default under test)"
        );
    }

    /// The default `prefix_report` of an executor without a prefix report is `None`: its request
    /// lines omit the four `prefix_*` keys instead of carrying false zeros.
    #[test]
    fn an_executor_without_prefix_support_reports_no_prefix_report() {
        assert_eq!(
            Bare.prefix_report(),
            None,
            "no report, taken with `&self`, after any call sequence"
        );
    }

    #[test]
    fn a_generation_state_keeps_the_sampler_it_is_given() {
        let params = SamplingParams::new(1.0, 1.0, 0).expect("params");
        let mut state = GenerationState::with_sampler(new_decoder(), Sampler::new(params, 0));
        let id = state.sampler.sample(&[0.0; 4]).expect("sample");
        assert_eq!(id, 3);
    }

    #[test]
    fn a_new_generation_state_has_no_token_limit() {
        let mut state = new_state();
        assert_eq!(state.remaining_tokens(), None, "fresh state");
        state.record_generated(3);
        assert_eq!(
            state.remaining_tokens(),
            None,
            "recording keeps it unlimited"
        );
    }

    #[test]
    fn with_max_tokens_sets_the_limit_and_keeps_the_sampler() {
        let params = SamplingParams::new(1.0, 1.0, 0).expect("params");
        let mut state = GenerationState::with_sampler(new_decoder(), Sampler::new(params, 0))
            .with_max_tokens(5);
        assert_eq!(state.remaining_tokens(), Some(5), "limit");
        let id = state.sampler.sample(&[0.0; 4]).expect("sample");
        assert_eq!(id, 3, "the sampler given to the state is kept");
    }

    #[test]
    fn recorded_tokens_reduce_the_remaining_limit_and_saturate() {
        let mut state = new_state().with_max_tokens(5);
        state.record_generated(2);
        assert_eq!(state.remaining_tokens(), Some(3), "after two tokens");
        state.record_generated(10);
        assert_eq!(state.remaining_tokens(), Some(0), "past the limit");
    }

    #[test]
    fn the_generated_counter_saturates_instead_of_wrapping() {
        let mut state = new_state().with_max_tokens(5);
        state.record_generated(u32::MAX);
        state.record_generated(2);
        assert_eq!(state.remaining_tokens(), Some(0), "counter does not wrap");
    }

    /// A model whose bits depend on how its rows were cut into chunks, as the batched products
    /// of a device step do: a running state that folds every chunk with its length, and a row
    /// per position that holds where in its chunk the token sat. Its "logits" are a fingerprint
    /// of the running state and of the rows below the position, so a row at or above it is
    /// never read, and a stale row below it is.
    struct Chunky {
        running: u64,
        rows: Vec<u64>,
        pos: usize,
        generation: u64,
        log: Arc<std::sync::Mutex<Chunks>>,
    }

    /// What a [`Chunky`] ran: every chunk as (first position, rows, fingerprint after it), and
    /// the fingerprint behind every decoded token.
    #[derive(Default, Clone, PartialEq, Debug)]
    struct Chunks {
        chunks: Vec<(usize, usize, u64)>,
        decoded: Vec<u64>,
    }

    fn mix(a: u64, b: u64) -> u64 {
        (a ^ b).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ b
    }

    impl Chunky {
        fn new(context: usize, log: &Arc<std::sync::Mutex<Chunks>>) -> Self {
            Self {
                running: 0,
                rows: vec![0; context],
                pos: 0,
                generation: 0,
                log: Arc::clone(log),
            }
        }

        fn fingerprint(&self) -> u64 {
            self.rows[..self.pos]
                .iter()
                .fold(self.running, |h, &row| mix(h, row))
        }

        fn run(&mut self, tokens: &[u32]) {
            if self.pos == 0 {
                self.generation += 1;
            }
            let n = tokens.len() as u64;
            self.running = mix(self.running, n);
            for (at, &token) in tokens.iter().enumerate() {
                self.running = mix(self.running, u64::from(token));
                self.rows[self.pos + at] = mix(self.running, (n << 32) | at as u64);
            }
            let first = self.pos;
            self.pos += tokens.len();
            let after = self.fingerprint();
            let mut log = self.log.lock().unwrap();
            log.chunks.push((first, tokens.len(), after));
        }
    }

    impl TokenStepper for Chunky {
        const OPERATION: &'static str = "test_chunky";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.feed_rows(&[token])
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            self.run(tokens);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.run(&[token]);
            let row = self.fingerprint();
            self.log.lock().unwrap().decoded.push(row);
            Ok(vec![1.0])
        }

        fn fed(&self) -> usize {
            self.pos
        }

        fn reset(&mut self) -> Result<(), EngError> {
            (self.running, self.pos) = (0, 0);
            Ok(())
        }

        fn kept_bytes(&self) -> Option<u64> {
            Some(8)
        }

        fn keep(&mut self) -> Result<Kept, EngError> {
            Ok(Kept {
                rows: self.pos,
                parts: vec![self.running.to_le_bytes().to_vec()],
            })
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            let bytes: [u8; 8] = kept.parts[0][..].try_into().expect("eight bytes");
            (self.running, self.pos) = (u64::from_le_bytes(bytes), kept.rows);
            Ok(())
        }

        fn kept_generation(&self) -> u64 {
            self.generation
        }
    }

    /// The prompt piece of the worker in the reuse tests, and the context of the model.
    const PIECE: usize = 256;
    const CONTEXT: usize = 8192;
    /// The tokens after the last message boundary of a test prompt.
    const TAIL: usize = 4;

    /// An engine over a [`Chunky`] on the real worker. `kept_piece` is the piece the executor
    /// keeps states at (`None` leaves reuse off); the worker's piece is [`PIECE`].
    struct Served {
        engine: crate::sched::worker::Engine,
        log: Arc<std::sync::Mutex<Chunks>>,
    }

    impl Served {
        fn start(kept_piece: Option<usize>) -> Self {
            let log = Arc::new(std::sync::Mutex::new(Chunks::default()));
            let thread_log = Arc::clone(&log);
            let engine = crate::sched::worker::spawn_engine(PIECE, move |_| {
                let step = Chunky::new(CONTEXT, &thread_log);
                let mut executor = SerialDecode::new(step, vec![], 1, CONTEXT);
                if let Some(piece) = kept_piece {
                    executor = executor.with_reuse(piece, None, |_| Ok(()));
                }
                Ok((executor, DecodeSession::default()))
            })
            .expect("the engine starts");
            Self { engine, log }
        }

        /// Serves `prompt`, whose last message ends [`TAIL`] tokens before its end, and three
        /// tokens after it. Returns what the model ran, the tokens and the reused count.
        fn request(&self, prompt: &[u32]) -> (Chunks, Vec<u32>, u32) {
            *self.log.lock().unwrap() = Chunks::default();
            let generation = new_state().with_max_tokens(3);
            let (job, mut handle) =
                crate::sched::job::Job::new(prompt.to_vec(), generation).expect("a job");
            let job = job
                .with_prefix_boundary(prompt.len() - TAIL)
                .expect("a boundary inside the prompt");
            assert!(
                self.engine.handle().try_submit(job).is_ok(),
                "the job queues"
            );
            let (mut tokens, mut reused) = (Vec::new(), None);
            while let Some(event) = handle.events.blocking_recv() {
                match event {
                    crate::sched::job::JobEvent::Batch(batch) => tokens.extend(batch.tokens),
                    crate::sched::job::JobEvent::Finished(usage) => {
                        reused = Some(usage.reused_tokens);
                    }
                    crate::sched::job::JobEvent::Error(error) => panic!("{error:?}"),
                    crate::sched::job::JobEvent::Overloaded { message, .. } => {
                        panic!("overloaded: {message}")
                    }
                    crate::sched::job::JobEvent::Started => {}
                }
            }
            let ran = self.log.lock().unwrap().clone();
            (ran, tokens, reused.expect("the job finished"))
        }

        /// What a cold start runs: the same request on an engine that has served nothing.
        fn cold(kept_piece: Option<usize>, prompt: &[u32]) -> (Chunks, Vec<u32>) {
            let (ran, tokens, reused) = Self::start(kept_piece).request(prompt);
            assert_eq!(reused, 0, "a cold start reuses nothing");
            (ran, tokens)
        }
    }

    fn ids(count: usize, salt: u32) -> Vec<u32> {
        (0..count as u32)
            .map(|i| (i ^ salt).wrapping_mul(2_654_435_761) >> 12)
            .collect()
    }

    /// The reused request ran exactly the chunks of the cold one above `kept`, on the same
    /// bits, and decoded from the same bits.
    fn assert_the_chunks_of_the_cold_start(warm: &Chunks, cold: &Chunks, kept: usize) {
        // A key of `kept` tokens is the state after `kept - 1` rows.
        let above: Vec<_> = cold
            .chunks
            .iter()
            .copied()
            .filter(|&(first, _, _)| first + 1 >= kept)
            .collect();
        assert_eq!(
            warm.chunks.first().map(|c| c.0),
            Some(kept - 1),
            "the first row fed"
        );
        assert_eq!(warm.chunks, above, "the chunks above the kept position");
        assert_eq!(
            warm.decoded, cold.decoded,
            "the rows behind the decoded tokens"
        );
    }

    /// The acceptance case: request 1, then request 2 = request 1, its completion and a new
    /// turn. Request 2 starts from the state kept at the last piece boundary below the last
    /// message of request 1. It feeds only the rows above it and runs the chunks of its cold
    /// start.
    #[test]
    fn a_reused_request_runs_the_chunks_of_its_cold_start_with_the_same_boundary_mark() {
        let served = Served::start(Some(PIECE));
        let first = ids(2_600, 1);
        let (_, completion, reused) = served.request(&first);
        assert_eq!(reused, 0);
        let mut second = first.clone();
        second.extend(&completion);
        second.extend(ids(300, 2));
        let (warm, warm_tokens, reused) = served.request(&second);
        // The last message of request 1 ends at 2,596 tokens: ten pieces fit below it.
        assert_eq!(reused, 2_560);
        let (cold, cold_tokens) = Served::cold(Some(PIECE), &second);
        assert_the_chunks_of_the_cold_start(&warm, &cold, 2_560);
        assert_eq!(warm_tokens, cold_tokens);
        // A third turn starts from the cut request 2 left: 2,899 tokens, eleven pieces.
        let mut third = second.clone();
        third.extend(&warm_tokens);
        third.extend(ids(1_500, 3));
        let (warm, _, reused) = served.request(&third);
        assert_eq!(reused, 2_816, "request 2 cut below its last message");
        let (cold, _) = Served::cold(Some(PIECE), &third);
        assert_the_chunks_of_the_cold_start(&warm, &cold, 2_816);
        let mut fourth = third.clone();
        fourth.extend(ids(40, 4));
        // The last message of request 3 ends at 4,402 tokens: seventeen pieces.
        let (warm, _, reused) = served.request(&fourth);
        assert_eq!(reused, 4_352, "request 3 cut below its last message");
        let (cold, _) = Served::cold(Some(PIECE), &fourth);
        assert_the_chunks_of_the_cold_start(&warm, &cold, 4_352);
    }

    /// The model of these tests can see a wrong cut: an executor that keeps the state at the
    /// tip itself, which is no multiple of the worker's piece, serves other bits than the cold
    /// start. This is the restore the executor refuses.
    #[test]
    fn a_state_kept_off_the_piece_lattice_would_not_have_the_bits_of_a_cold_start() {
        let served = Served::start(Some(1));
        let first = ids(2_600, 1);
        let (_, completion, _) = served.request(&first);
        let mut second = first.clone();
        second.extend(&completion);
        second.extend(ids(300, 2));
        let (warm, _, reused) = served.request(&second);
        assert_eq!(reused, 2_596, "the tip of request 1");
        let (cold, _) = Served::cold(Some(1), &second);
        assert_ne!(warm.decoded, cold.decoded);
    }

    /// A request repeated, and a second conversation that shares the head of the first, both
    /// start from the kept state and both have the chunks of their cold start.
    #[test]
    fn a_repeated_request_and_a_fork_below_the_tip_reuse_the_kept_state() {
        let served = Served::start(Some(PIECE));
        let first = ids(2_600, 1);
        served.request(&first);
        let (warm, _, reused) = served.request(&first);
        // The last message of the repeated request ends at 2,596 tokens: ten pieces, 2,560.
        assert_eq!(reused, 2_560);
        let (cold, _) = Served::cold(Some(PIECE), &first);
        assert_the_chunks_of_the_cold_start(&warm, &cold, 2_560);
        let mut fork = first[..2_300].to_vec();
        fork.extend(ids(900, 5));
        let (warm, _, reused) = served.request(&fork);
        // The fork shares 2,300 tokens with request 1: the piece at 2,560 is not its prefix.
        // The block cut at 2,048 is the one stored key under the shared head.
        assert_eq!(reused, 2_048);
        let (cold, _) = Served::cold(Some(PIECE), &fork);
        assert_the_chunks_of_the_cold_start(&warm, &cold, 2_048);
    }

    /// What is not reused, each served with the bits of its cold start: a prompt whose tip is
    /// not above the kept key (the cold start cuts at its tip below the key), a prompt after
    /// another sequence wrote over the rows, and a prompt that leaves the kept one below the
    /// key.
    #[test]
    fn a_kept_state_is_refused_at_or_above_the_tip_and_after_another_sequence() {
        let first = ids(2_600, 1);
        let all_cold = |prompt: &[u32], served: &Served| {
            let (ran, tokens, reused) = served.request(prompt);
            assert_eq!(reused, 0);
            assert_eq!((ran, tokens), Served::cold(Some(PIECE), prompt));
        };
        // The generation tail spans the kept key: tip 2,046, key 2,048, prompt 2,050.
        let served = Served::start(Some(PIECE));
        served.request(&first);
        all_cold(&first[..2_050], &served);
        // Another sequence from position 0, then the first conversation again.
        let served = Served::start(Some(PIECE));
        served.request(&first);
        served.request(&ids(40, 9));
        all_cold(&first, &served);
        // A prompt that differs below the key.
        let served = Served::start(Some(PIECE));
        served.request(&first);
        let mut other = first.clone();
        other[2_000] ^= 1;
        all_cold(&other, &served);
    }

    /// Without `with_reuse`, and for a model that keeps no state, the executor is the one it
    /// was: the default limits, nothing saved, nothing restored.
    #[test]
    fn reuse_is_off_unless_asked_for_and_the_model_keeps_its_state() {
        let off = SerialDecode::new(
            Chunky::new(8, &Arc::new(std::sync::Mutex::new(Chunks::default()))),
            vec![],
            1,
            8,
        );
        assert_eq!(off.prefix_limits(), StoreLimits::default());
        let keeps_none =
            SerialDecode::new(Step::default(), vec![], 1, 4).with_reuse(PIECE, None, |_| Ok(()));
        assert_eq!(keeps_none.prefix_limits(), StoreLimits::default());
        let served = Served::start(None);
        let first = ids(2_600, 1);
        served.request(&first);
        let (_, _, reused) = served.request(&first);
        assert_eq!(reused, 0);
    }

    /// `with_reuse` keeps [`KEPT_LIMITS`]; `with_reuse_limits` bounds the kept states by the
    /// given limits and reports them to the worker. With one entry, a later save evicts the
    /// earlier cut, so a fork below the later cut finds nothing to restore.
    #[test]
    fn reuse_limits_bound_the_kept_states_and_reach_the_worker() {
        let log = Arc::new(std::sync::Mutex::new(Chunks::default()));
        let prompt = ids(256, 7);
        let mut fork = prompt[..96].to_vec();
        fork.extend(ids(32, 8));
        let one = StoreLimits {
            roots: 0,
            entries: 1,
        };
        for (limits, restored) in [(None, 64), (Some(one), 0)] {
            let exec = SerialDecode::new(Chunky::new(1024, &log), vec![], 1, 1024);
            let mut exec = match limits {
                None => exec.with_reuse(64, None, |_| Ok(())),
                Some(limits) => exec.with_reuse_limits(64, None, |_| Ok(()), limits),
            };
            assert_eq!(exec.prefix_limits(), limits.unwrap_or(KEPT_LIMITS));
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            exec.prefill(&mut st, &prompt[..64]).unwrap();
            assert!(
                exec.save_prefix(&st, &prompt[..64], SaveKind::Block)
                    .unwrap()
            );
            exec.prefill(&mut st, &prompt[64..128]).unwrap();
            assert!(
                exec.save_prefix(&st, &prompt[..128], SaveKind::Tip)
                    .unwrap()
            );
            exec.reset(&mut st).unwrap();
            assert_eq!(
                exec.restore_prefix_under(&mut st, &fork, 96).unwrap(),
                restored,
                "{limits:?}"
            );
        }
    }

    /// Restoring a shallower entry in the same generation drops every deeper entry so a later
    /// request cannot match rows that were written over, even though `generation` did not change.
    #[test]
    fn restoring_a_shallower_entry_drops_deeper_entries_in_the_same_generation() {
        let log = Arc::new(std::sync::Mutex::new(Chunks::default()));
        let mut exec = SerialDecode::new(Chunky::new(1024, &log), vec![], 1, 1024).with_reuse(
            64,
            None,
            |_| Ok(()),
        );
        let mut st = DecodeSession::default();
        let prompt = ids(256, 7);
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &prompt[..64]).unwrap();
        assert!(
            exec.save_prefix(&st, &prompt[..64], SaveKind::Block)
                .unwrap()
        );
        exec.prefill(&mut st, &prompt[64..128]).unwrap();
        assert!(
            exec.save_prefix(&st, &prompt[..128], SaveKind::Tip)
                .unwrap()
        );
        // Fork at 96: restores 64 (below tip 96) and must drop the 128 entry.
        let mut fork = prompt[..96].to_vec();
        fork.extend(ids(32, 8));
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix_under(&mut st, &fork, 96).unwrap(), 64);
        exec.prefill(&mut st, &fork[64..128]).unwrap();
        // Returning to the original 256-token prompt must NOT restore the overwritten 128 entry.
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.restore_prefix_under(&mut st, &prompt, 200).unwrap(),
            64
        );
    }

    /// Host budget enforcement, `admit` MemoryPlan skips vs non-MemoryPlan errors, and off-lattice
    /// prefill cuts refusing later on-lattice saves.
    #[test]
    fn reuse_enforces_budget_admit_errors_and_piece_lattice_cuts() {
        let log = Arc::new(std::sync::Mutex::new(Chunks::default()));
        let prompt = ids(256, 11);
        // Budget smaller than one 8-byte kept state: save is skipped without calling admit.
        let mut under_budget = SerialDecode::new(Chunky::new(512, &log), vec![], 1, 512)
            .with_reuse(64, Some(4), |_| {
                panic!("admit should not run when incoming exceeds budget")
            });
        let mut st = DecodeSession::default();
        under_budget.reset(&mut st).unwrap();
        under_budget.prefill(&mut st, &prompt[..64]).unwrap();
        assert!(
            !under_budget
                .save_prefix(&st, &prompt[..64], SaveKind::Block)
                .unwrap()
        );

        // admit returning MemoryPlan skips the save cleanly.
        let mut denied = SerialDecode::new(Chunky::new(512, &log), vec![], 1, 512).with_reuse(
            64,
            Some(64),
            |_| Err(EngError::MemoryPlan("host tight".into())),
        );
        let mut st = DecodeSession::default();
        denied.reset(&mut st).unwrap();
        denied.prefill(&mut st, &prompt[..64]).unwrap();
        assert!(
            !denied
                .save_prefix(&st, &prompt[..64], SaveKind::Block)
                .unwrap()
        );

        // admit returning a non-MemoryPlan error propagates.
        let mut fatal = SerialDecode::new(Chunky::new(512, &log), vec![], 1, 512).with_reuse(
            64,
            Some(64),
            |_| Err(EngError::BadRequest("bad admit".into())),
        );
        let mut st = DecodeSession::default();
        fatal.reset(&mut st).unwrap();
        fatal.prefill(&mut st, &prompt[..64]).unwrap();
        assert!(matches!(
            fatal.save_prefix(&st, &prompt[..64], SaveKind::Block),
            Err(EngError::BadRequest(_))
        ));

        // An off-lattice prefill cut (0..96 then 96..128) refuses an on-lattice save at 128.
        let mut off_cut =
            SerialDecode::new(Chunky::new(512, &log), vec![], 1, 512)
                .with_reuse(64, None, |_| Ok(()));
        let mut st = DecodeSession::default();
        off_cut.reset(&mut st).unwrap();
        off_cut.prefill(&mut st, &prompt[..96]).unwrap();
        off_cut.prefill(&mut st, &prompt[96..128]).unwrap();
        assert!(
            !off_cut
                .save_prefix(&st, &prompt[..128], SaveKind::Tip)
                .unwrap()
        );
    }

    /// Fake stepper backed by a validated [`StepStateLayout`] that produces deterministic,
    /// non-poison `Kept` snapshots and records every `put_back` payload for exact parity checks.
    struct LayoutStepper {
        layout: crate::family::step::layout::StepStateLayout,
        tokens: Vec<u32>,
        generation: u64,
        last_kept: Option<Kept>,
        last_put_back: Option<Kept>,
    }

    impl LayoutStepper {
        fn new(layout: crate::family::step::layout::StepStateLayout) -> Self {
            Self {
                layout,
                tokens: Vec::new(),
                generation: 0,
                last_kept: None,
                last_put_back: None,
            }
        }

        fn deterministic_kept(&self) -> Result<Kept, EngError> {
            let rows = self.tokens.len();
            let shape = crate::family::step::snapshot::SnapshotShape::from_layout(&self.layout, 0)?;
            let mut seed = rows as u64;
            for &tok in &self.tokens {
                seed = mix(seed, u64::from(tok));
            }
            let shape_parts = shape.parts(rows)?;
            let mut parts = Vec::with_capacity(shape_parts.len());
            for (obj_idx, sp) in shape_parts.into_iter().filter(|p| p.bytes > 0).enumerate() {
                let len = sp.bytes;
                let mut part = Vec::with_capacity(len);
                let obj_seed = mix(seed, obj_idx as u64 + 1);
                for byte_idx in 0..len {
                    let raw = mix(obj_seed, byte_idx as u64) as u8;
                    part.push(if raw == crate::family::step::layout::POISON_BYTE {
                        raw ^ 0x11
                    } else {
                        raw
                    });
                }
                parts.push(part);
            }
            Ok(Kept { rows, parts })
        }
    }

    impl TokenStepper for LayoutStepper {
        const OPERATION: &'static str = "test_layout_stepper";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            if self.tokens.is_empty() {
                self.generation += 1;
            }
            self.tokens.push(token);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.feed(token)?;
            Ok(vec![1.0])
        }

        fn fed(&self) -> usize {
            self.tokens.len()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.tokens.clear();
            Ok(())
        }

        fn kept_bytes(&self) -> Option<u64> {
            if self.tokens.is_empty() {
                return Some(self.layout.recurrent_exact_bytes().max(1) as u64);
            }
            let shape =
                crate::family::step::snapshot::SnapshotShape::from_layout(&self.layout, 0).ok()?;
            let total = shape.bytes(self.tokens.len()).ok()?;
            Some(total as u64)
        }

        fn keep(&mut self) -> Result<Kept, EngError> {
            let kept = self.deterministic_kept()?;
            self.last_kept = Some(Kept {
                rows: kept.rows,
                parts: kept.parts.clone(),
            });
            Ok(kept)
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.last_put_back = Some(Kept {
                rows: kept.rows,
                parts: kept.parts.clone(),
            });
            self.tokens.resize(kept.rows, 0);
            Ok(())
        }

        fn kept_generation(&self) -> u64 {
            self.generation
        }
    }

    fn test_disk_tier(
        dir: &std::path::Path,
        layout: &crate::family::step::layout::StepStateLayout,
        tag: &str,
        part_lengths: Vec<usize>,
    ) -> crate::family::step::state_disk::StepDiskTier {
        use crate::family::kv_disk::{HostStoreDisk, Resolved};
        use crate::family::session::PrefixIdentity;
        use crate::family::step::layout::{CheckpointPlan, PositionEncoding};
        use crate::family::step::snapshot::SnapshotShape;
        use crate::family::step::state_disk::{StepDiskTier, family_contract, load_identity};

        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        let plan = CheckpointPlan::for_layout(layout, 256, 2, None).expect("checkpoint plan");
        let shape = SnapshotShape::from_layout(layout, 0).expect("shape");
        let pos = PositionEncoding::None;
        let contract = family_contract("step.host", "host", &shape, &pos, "chat");
        let prefix_id = PrefixIdentity::pinned(
            format!("weights-{tag}"),
            format!("tok-{tag}"),
            format!("tpl-{tag}"),
        );
        let identity = load_identity(&prefix_id, &shape, contract, format!("step-{tag}"));
        let mut disk = crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || HostStoreDisk::open("step-exec-test", &resolved, "test", &identity, 4),
        )
        .expect("disk tier opens");
        disk.tier.cache.set_min_free(0);
        StepDiskTier::new(disk, layout, plan, part_lengths).expect("step disk tier")
    }

    fn drain_via_after_emit<S: TokenStepper>(exec: &mut SerialDecode<S>) {
        let began = std::time::Instant::now();
        while exec.background_pending() {
            exec.after_emit().expect("after_emit pumps disk writes");
            assert!(began.elapsed().as_secs() < 120, "disk writer stalled");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn serial_decode_without_disk_tier_preserves_existing_ram_only_reuse() {
        let log = Arc::new(std::sync::Mutex::new(Chunks::default()));
        let mut exec = SerialDecode::new(Chunky::new(1024, &log), vec![], 1, 1024).with_reuse(
            64,
            None,
            |_| Ok(()),
        );
        assert!(exec.reuse.as_ref().unwrap().disk_tier.is_none());
        assert_eq!(exec.disk_tier_stats(), None);
        assert!(!exec.background_pending());
        exec.after_emit().expect("after_emit is a no-op");

        let prompt = ids(256, 21);
        let mut st = DecodeSession::default();
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &prompt[..64]).unwrap();
        assert!(
            exec.save_prefix(&st, &prompt[..64], SaveKind::Block)
                .unwrap()
        );
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.restore_prefix_under(&mut st, &prompt, 128).unwrap(),
            64
        );
        assert_eq!(exec.disk_tier_stats(), None);
    }

    #[test]
    fn serial_decode_with_disk_tier_spills_survives_ram_eviction_and_promotes_on_restore() {
        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::step::layout::StepStateLayout;
        use crate::family::step::state_disk::StepDiskStats;

        let dir = tempfile::tempdir().unwrap();
        let layout = StepStateLayout::builder(4_096)
            .recurrent(2, 64, 256)
            .attention_uniform(
                2,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .unwrap();
        let tier = test_disk_tier(dir.path(), &layout, "spill-promote", Vec::new());
        let mut exec = SerialDecode::new(LayoutStepper::new(layout), vec![], 1, 4_096)
            .with_reuse(PIECE, None, |_| Ok(()))
            .with_disk_tier(tier);

        let saved_len = 1_280; // 1,279 committed positions >= MIN_POSITIONS (1,024)
        let prompt = ids(2_048, 31);
        let mut st = DecodeSession::default();
        exec.reset(&mut st).unwrap();
        for chunk in prompt[..saved_len].chunks(PIECE) {
            exec.prefill(&mut st, chunk).unwrap();
        }
        assert!(
            exec.save_prefix(&st, &prompt[..saved_len], SaveKind::Periodic)
                .unwrap()
        );
        let saved_kept = exec.step.last_kept.take().expect("keep captured snapshot");
        assert_eq!(saved_kept.rows, saved_len - 1);
        assert_eq!(
            exec.disk_tier_stats(),
            Some(StepDiskStats {
                spills: 1,
                promotions: 0,
                shortened_promotions: 0,
                cost_skipped_promotions: 0,
                corrupt_rejects: 0,
            })
        );

        // Drain queued spill cleanly via after_emit().
        drain_via_after_emit(&mut exec);
        assert!(
            exec.disk_tier_mut()
                .unwrap()
                .has_exact(&prompt[..saved_len])
        );

        // Evict all RAM entries and confirm RAM PrefixStore is completely empty.
        {
            let store = &mut exec.reuse.as_mut().unwrap().store;
            while store.evict_lru_one(None) {}
            assert_eq!(store.entries_len(), 0);
        }

        // Follow-up request must promote the persisted snapshot from disk and restore exact bytes.
        exec.reset(&mut st).unwrap();
        let restored = exec
            .restore_prefix_under(&mut st, &prompt, 1_536)
            .expect("disk promote and restore");
        assert_eq!(restored, saved_len);
        let put_back = exec
            .step
            .last_put_back
            .take()
            .expect("put_back called with promoted Kept");
        assert_eq!(put_back.rows, saved_kept.rows);
        assert_eq!(put_back.parts, saved_kept.parts);
        assert_eq!(
            exec.disk_tier_stats(),
            Some(StepDiskStats {
                spills: 1,
                promotions: 1,
                shortened_promotions: 0,
                cost_skipped_promotions: 0,
                corrupt_rejects: 0,
            })
        );
    }

    #[test]
    fn serial_decode_disk_tier_shortens_checkpoint_under_tight_ram_admission_and_survives_restart()
    {
        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::step::layout::StepStateLayout;
        use crate::family::step::state_disk::StepDiskStats;
        use std::sync::atomic::AtomicUsize;

        static TIGHT_ADMIT_LIMIT: AtomicUsize = AtomicUsize::new(0);
        fn tight_admit(need: usize) -> Result<(), EngError> {
            let limit = TIGHT_ADMIT_LIMIT.load(Ordering::SeqCst);
            if need > limit {
                return Err(EngError::MemoryPlan(format!(
                    "tight RAM admission denies {need} B over {limit} B"
                )));
            }
            Ok(())
        }

        let dir = tempfile::tempdir().unwrap();
        let layout = StepStateLayout::builder(4_096)
            .recurrent(2, 64, 256)
            .attention_uniform(
                2,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .unwrap();

        let short_len = 1_280;
        let long_len = 2_560;
        let prompt = ids(3_200, 47);

        let short_kept;
        let short_bytes;
        let long_bytes;
        {
            let tier = test_disk_tier(dir.path(), &layout, "shorten-restart", Vec::new());
            let mut exec = SerialDecode::new(LayoutStepper::new(layout.clone()), vec![], 1, 4_096)
                .with_reuse(PIECE, None, |_| Ok(()))
                .with_disk_tier(tier);
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();

            for chunk in prompt[..short_len].chunks(PIECE) {
                exec.prefill(&mut st, chunk).unwrap();
            }
            assert!(
                exec.save_prefix(&st, &prompt[..short_len], SaveKind::Periodic)
                    .unwrap()
            );
            short_kept = exec.step.last_kept.take().expect("short checkpoint");
            short_bytes = usize::try_from(short_kept.bytes()).unwrap();

            for chunk in prompt[short_len..long_len].chunks(PIECE) {
                exec.prefill(&mut st, chunk).unwrap();
            }
            assert!(
                exec.save_prefix(&st, &prompt[..long_len], SaveKind::Tip)
                    .unwrap()
            );
            let long_kept = exec.step.last_kept.take().expect("long checkpoint");
            long_bytes = usize::try_from(long_kept.bytes()).unwrap();
            assert!(short_bytes < long_bytes);

            drain_via_after_emit(&mut exec);
            let disk = exec.disk_tier_mut().unwrap();
            assert_eq!(disk.entry_count(), 2);
            assert!(disk.has_exact(&prompt[..short_len]));
            assert!(disk.has_exact(&prompt[..long_len]));
        }

        // Reopen after restart with tight RAM admission denying `long_bytes` while admitting
        // `short_bytes`: restore must shorten cleanly to `short_len` instead of falling back to 0.
        TIGHT_ADMIT_LIMIT.store(short_bytes + 1_024, Ordering::SeqCst);
        assert!(short_bytes + 1_024 < long_bytes);

        let reopened_tier = test_disk_tier(dir.path(), &layout, "shorten-restart", Vec::new());
        let mut reopened = SerialDecode::new(LayoutStepper::new(layout), vec![], 1, 4_096)
            .with_reuse(PIECE, None, tight_admit)
            .with_disk_tier(reopened_tier);
        let mut st = DecodeSession::default();
        reopened.reset(&mut st).unwrap();

        let restored = reopened
            .restore_prefix_under(&mut st, &prompt, 3_000)
            .expect("shortened disk restore");
        assert_eq!(restored, short_len);
        let put_back = reopened
            .step
            .last_put_back
            .take()
            .expect("put_back called with shortened Kept");
        assert_eq!(put_back.rows, short_kept.rows);
        assert_eq!(put_back.parts, short_kept.parts);
        assert_eq!(
            reopened.disk_tier_stats(),
            Some(StepDiskStats {
                spills: 0,
                promotions: 1,
                shortened_promotions: 1,
                cost_skipped_promotions: 0,
                corrupt_rejects: 0,
            })
        );

        // Delete one object file on disk and confirm startup index verification cleans the stale
        // manifest cleanly without crashing or dropping intact entries.
        let objects_dir = dir.path().join("cache").join("objects");
        let mut object_files: Vec<_> = std::fs::read_dir(&objects_dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .collect();
        object_files.sort();
        assert!(!object_files.is_empty());
        std::fs::remove_file(&object_files[0]).unwrap();

        let report = reopened
            .disk_tier_mut()
            .unwrap()
            .verify_startup_index()
            .expect("startup index consistency check");
        assert!(report.dropped_stale_entries >= 1);
        assert!(report.missing_objects >= 1);
        assert!(reopened.disk_tier_mut().unwrap().entry_count() < 2);
    }

    #[test]
    fn speculative_decode_and_either_executor_match_serial_decode() {
        use super::{EitherExecutor, SpeculativeDecode};
        use crate::family::speculate::driver::{RepeatDrafter, Speculator};
        use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};

        struct CyclicBackend {
            fed: Vec<u32>,
        }

        impl CyclicBackend {
            fn logits_for(&self, seq: &[u32]) -> Vec<f32> {
                let last = seq.last().copied().unwrap_or(0) as usize;
                let mut row = vec![-5.0f32; 4];
                row[(last + 1) % 4] = 8.0;
                row
            }
        }

        impl StepVerifyBackend for CyclicBackend {
            const OPERATION: &'static str = "cyclic_test";

            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.fed.truncate(pos);
                self.fed.extend_from_slice(tokens);
                Ok(())
            }

            fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                self.fed.truncate(pos);
                self.fed.push(token);
                Ok(self.logits_for(&self.fed))
            }

            fn verify_rows_logits(
                &mut self,
                tokens: &[u32],
                pos: usize,
            ) -> Result<Vec<Vec<f32>>, EngError> {
                self.fed.truncate(pos);
                let mut out = Vec::with_capacity(tokens.len());
                for &t in tokens {
                    self.fed.push(t);
                    out.push(self.logits_for(&self.fed));
                }
                Ok(out)
            }

            fn reset(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }

            fn reset_running(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }

            fn kept_bytes(&self) -> u64 {
                0
            }

            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows,
                    parts: Vec::new(),
                })
            }

            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.fed.truncate(kept.rows);
                Ok(())
            }
        }

        let tok_json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
        let prompt = [0u32, 1, 2, 3, 0, 1, 2];

        let run_exec = |exec: &mut EitherExecutor<
            SerialDecode<StepWindowModel<CyclicBackend>>,
            SpeculativeDecode<StepWindowModel<CyclicBackend>, RepeatDrafter>,
        >| {
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            exec.prefill(&mut st, &prompt).unwrap();
            let mut gstate =
                GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(16);
            let mut out = Vec::new();
            loop {
                let batch = exec.decode(&mut st, &mut gstate).unwrap();
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            exec.boundary(&mut st);
            out
        };

        let mut plain = EitherExecutor::Plain(SerialDecode::new(
            StepWindowModel::over(CyclicBackend { fed: Vec::new() }),
            vec![],
            4,
            128,
        ));
        let mut spec = EitherExecutor::Spec(SpeculativeDecode::new(
            StepWindowModel::over(CyclicBackend { fed: Vec::new() }),
            Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 4),
            vec![],
            4,
            128,
        ));
        let a = run_exec(&mut plain);
        let b = run_exec(&mut spec);
        assert_eq!(a.len(), 16);
        assert_eq!(a, b);
        if let EitherExecutor::Spec(s) = &spec {
            assert!(s.speculator().stats.windows > 0);
            assert!(s.speculator().stats.accepted > 0);
        }
    }

    /// The plain-or-spec wrapper is transparent for the state contract: the token positions the
    /// receipt carries are the ones of the arm that runs, not a silent drop at the wrapper.
    #[test]
    fn the_plain_or_spec_wrapper_answers_with_the_positions_of_the_arm_that_runs() {
        // The same local backend the neighbouring wrapper test uses, owned by this test so the
        // test reads on its own.
        use super::{EitherExecutor, SpeculativeDecode};
        use crate::family::speculate::driver::{RepeatDrafter, Speculator};
        use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};

        struct CyclicBackend {
            fed: Vec<u32>,
        }

        impl CyclicBackend {
            fn logits_for(&self, seq: &[u32]) -> Vec<f32> {
                let last = seq.last().copied().unwrap_or(0) as usize;
                let mut row = vec![-5.0f32; 4];
                row[(last + 1) % 4] = 8.0;
                row
            }
        }

        impl StepVerifyBackend for CyclicBackend {
            const OPERATION: &'static str = "cyclic_test";

            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.fed.truncate(pos);
                self.fed.extend_from_slice(tokens);
                Ok(())
            }

            fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                self.fed.truncate(pos);
                self.fed.push(token);
                Ok(self.logits_for(&self.fed))
            }

            fn verify_rows_logits(
                &mut self,
                tokens: &[u32],
                pos: usize,
            ) -> Result<Vec<Vec<f32>>, EngError> {
                self.fed.truncate(pos);
                let mut out = Vec::with_capacity(tokens.len());
                for &t in tokens {
                    self.fed.push(t);
                    out.push(self.logits_for(&self.fed));
                }
                Ok(out)
            }

            fn reset(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }

            fn reset_running(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }

            fn kept_bytes(&self) -> u64 {
                0
            }

            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows,
                    parts: Vec::new(),
                })
            }

            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.fed.truncate(kept.rows);
                Ok(())
            }
        }
        // Both arms of the wrapper in one named type, as the neighbouring test's closure does:
        // without it the speculative arm's type is not known where the plain arm is bound.
        type Arms = EitherExecutor<
            SerialDecode<StepWindowModel<CyclicBackend>>,
            SpeculativeDecode<StepWindowModel<CyclicBackend>, RepeatDrafter>,
        >;
        let prompt = [0u32, 1, 2, 3, 0, 1, 2];
        let mut plain: Arms = EitherExecutor::Plain(SerialDecode::new(
            StepWindowModel::over(CyclicBackend { fed: Vec::new() }),
            vec![],
            4,
            128,
        ));
        let spec: Arms = EitherExecutor::Spec(SpeculativeDecode::new(
            StepWindowModel::over(CyclicBackend { fed: Vec::new() }),
            Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 4),
            vec![],
            4,
            128,
        ));
        let mut st = DecodeSession::default();
        plain.reset(&mut st).unwrap();
        plain.prefill(&mut st, &prompt).unwrap();
        let inner = match &plain {
            EitherExecutor::Plain(serial) => serial.state_positions(&st),
            EitherExecutor::Spec(_) => unreachable!("the plain arm runs here"),
        };
        assert!(
            inner.is_some(),
            "the serial arm exposes its session's positions"
        );
        assert_eq!(plain.state_positions(&st), inner);
        // The speculative arm keeps its positions inside its own window and says so: the wrapper
        // reports the arm's answer, not a guess of its own.
        let inner_spec = match &spec {
            EitherExecutor::Spec(speculative) => speculative.state_positions(&st),
            EitherExecutor::Plain(_) => unreachable!("the speculative arm runs here"),
        };
        assert_eq!(inner_spec, None);
        assert_eq!(spec.state_positions(&st), None);
    }

    /// A stepper that serves without a part of its plan and says so.
    struct Degraded;

    impl TokenStepper for Degraded {
        const OPERATION: &'static str = "degraded";

        fn feed(&mut self, _token: u32) -> Result<(), EngError> {
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            Ok(vec![0.0; 4])
        }

        fn fed(&self) -> usize {
            0
        }

        fn reset(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
            Some(crate::family::execution_identity::NumericalTerms {
                weights: Some("target".into()),
                ..Default::default()
            })
        }

        fn residency_degradation(&self) -> Option<String> {
            Some("5 of 72 projection groups stayed on the host".to_string())
        }
    }

    impl crate::family::speculate::driver::WindowModel for Degraded {
        fn run_window(&mut self, _inputs: &[u32]) -> Result<(), EngError> {
            Ok(())
        }

        fn draw(
            &mut self,
            _row: usize,
            _sampler: &mut Sampler,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            Ok(0)
        }

        fn commit_window(
            &mut self,
            _commit: &crate::family::speculate::window::Commit,
        ) -> Result<(), EngError> {
            Ok(())
        }
    }

    #[test]
    fn both_either_executor_arms_answer_the_steppers_residency_degradation() {
        use super::{EitherExecutor, SpeculativeDecode};
        use crate::family::speculate::driver::{RepeatDrafter, Speculator};

        let text = "5 of 72 projection groups stayed on the host";
        let plain = EitherExecutor::<_, SpeculativeDecode<Degraded, RepeatDrafter>>::Plain(
            SerialDecode::new(Degraded, vec![], 4, 128),
        );
        let spec = EitherExecutor::<SerialDecode<Degraded>, _>::Spec(SpeculativeDecode::new(
            Degraded,
            Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 4),
            vec![],
            4,
            128,
        ));
        assert_eq!(plain.numerical_terms(), Degraded.numerical_terms());
        assert_eq!(spec.numerical_terms(), Degraded.numerical_terms());
        assert_eq!(plain.residency_degradation().as_deref(), Some(text));
        assert_eq!(spec.residency_degradation().as_deref(), Some(text));
    }

    #[test]
    fn speculative_decode_prefix_reuse_restores_running_state_and_taps_identically() {
        use super::{EitherExecutor, SpeculativeDecode};
        use crate::family::speculate::driver::{
            DraftOutput, Drafter, Proposal, Speculator, TargetConditioning,
        };
        use crate::family::speculate::taps::{FeatureTapBuffer, TapSnapshot, TargetTapSpec};
        use crate::family::speculate::window::Window;
        use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};

        struct DummyOutput;
        impl DraftOutput for DummyOutput {
            fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
                Ok(vec![token as f32])
            }
            fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
                Ok(hidden.to_vec())
            }
        }

        struct TappedRecurrentBackend {
            running: u64,
            rows: Vec<u32>,
            taps: FeatureTapBuffer,
            output: DummyOutput,
            total_fed_rows: usize,
            fail_next_feed: bool,
        }

        impl TappedRecurrentBackend {
            fn new() -> Self {
                let spec = TargetTapSpec::new(vec![0], 2, 1).expect("spec");
                Self {
                    running: 0,
                    rows: Vec::new(),
                    // Retain 8 rows (4-row drafter window + 4-row rollback slack), mirroring
                    // production's `sliding_window + 64`.
                    taps: FeatureTapBuffer::with_retain_tail(spec, 8),
                    output: DummyOutput,
                    total_fed_rows: 0,
                    fail_next_feed: false,
                }
            }

            fn step_one(&mut self, token: u32, pos: usize) -> Vec<f32> {
                self.running = mix(self.running, (token as u64) ^ ((pos as u64) << 8));
                if pos < self.rows.len() {
                    self.rows[pos] = token;
                } else {
                    self.rows.resize(pos, 0);
                    self.rows.push(token);
                }
                self.taps.begin_chunk(1);
                self.taps
                    .record_tap(0, &[token as f32, (self.running & 0xff) as f32])
                    .expect("record tap");
                self.taps.finish_chunk(1).expect("commit tap");
                self.total_fed_rows += 1;
                let next = ((self.running ^ (token as u64)) & 3) as usize;
                let mut logits = vec![0.0f32; 4];
                logits[next] = 10.0;
                logits
            }
        }

        impl StepVerifyBackend for TappedRecurrentBackend {
            const OPERATION: &'static str = "test_tapped_prefix";

            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                if self.fail_next_feed {
                    self.fail_next_feed = false;
                    return Err(EngError::Backend {
                        operation: Self::OPERATION,
                        message: "injected feed failure".into(),
                    });
                }
                if pos < self.taps.len() {
                    self.taps.truncate(pos);
                }
                for (i, &tok) in tokens.iter().enumerate() {
                    let _ = self.step_one(tok, pos + i);
                }
                Ok(())
            }

            fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                if pos < self.taps.len() {
                    self.taps.truncate(pos);
                }
                Ok(self.step_one(token, pos))
            }

            fn verify_rows_logits(
                &mut self,
                tokens: &[u32],
                pos: usize,
            ) -> Result<Vec<Vec<f32>>, EngError> {
                if pos < self.taps.len() {
                    self.taps.truncate(pos);
                }
                let mut out = Vec::with_capacity(tokens.len());
                for (i, &tok) in tokens.iter().enumerate() {
                    out.push(self.step_one(tok, pos + i));
                }
                Ok(out)
            }

            fn reset(&mut self) -> Result<(), EngError> {
                self.running = 0;
                self.rows.clear();
                self.taps.reset();
                Ok(())
            }

            fn reset_running(&mut self) -> Result<(), EngError> {
                self.running = 0;
                self.taps.reset();
                Ok(())
            }

            fn kept_bytes(&self) -> u64 {
                8
            }

            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows,
                    parts: vec![self.running.to_le_bytes().to_vec()],
                })
            }

            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                let bytes: [u8; 8] = kept.parts[0]
                    .as_slice()
                    .try_into()
                    .expect("8-byte running state");
                self.running = u64::from_le_bytes(bytes);
                self.taps.truncate(kept.rows);
                Ok(())
            }

            fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
                Some(self.taps.as_conditioning(&self.output))
            }

            fn tap_snapshot_bytes(&self) -> u64 {
                self.taps.snapshot_bytes()
            }

            fn snapshot_taps(&self) -> Option<TapSnapshot> {
                Some(self.taps.snapshot())
            }

            fn restore_taps(&mut self, snapshot: &TapSnapshot) -> Result<(), EngError> {
                self.taps.restore_snapshot(snapshot)
            }
        }

        struct TapCheckingDrafter {
            seen_tail_rows: Vec<Vec<f32>>,
        }

        impl Drafter for TapCheckingDrafter {
            fn propose(&mut self, _history: &[u32], _room: usize) -> Result<Proposal, EngError> {
                Ok(Proposal::default())
            }

            fn propose_conditioned(
                &mut self,
                history: &[u32],
                room: usize,
                target: Option<TargetConditioning<'_>>,
            ) -> Result<Proposal, EngError> {
                let ctx = target.expect("target conditioning");
                let committed = history.len().saturating_sub(1);
                assert_eq!(ctx.features.len(), committed);
                let tail_start = committed.saturating_sub(4);
                for row in &ctx.features[tail_start..] {
                    assert_eq!(row.len(), 2, "trailing tap row must stay populated");
                }
                if self.seen_tail_rows.is_empty() && committed > 0 {
                    self.seen_tail_rows = ctx.features[tail_start..]
                        .iter()
                        .map(|r| r.to_vec())
                        .collect();
                }
                let draft = vec![(history.last().copied().unwrap_or(0) + 1) & 3; room.min(2)];
                Ok(Proposal {
                    tokens: draft,
                    scores: Vec::new(),
                })
            }

            fn observe(
                &mut self,
                _window: &Window,
                _accepted: &crate::family::speculate::accept::Accepted,
            ) -> Result<(), EngError> {
                Ok(())
            }
        }

        let tok_json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
        let limits = StoreLimits {
            roots: 1,
            entries: 4,
        };
        let mut exec = EitherExecutor::<SerialDecode<Step>, _>::Spec(
            SpeculativeDecode::new(
                StepWindowModel::over(TappedRecurrentBackend::new()),
                Speculator::new(
                    TapCheckingDrafter {
                        seen_tail_rows: Vec::new(),
                    },
                    2,
                ),
                vec![],
                4,
                128,
            )
            .with_reuse_limits(4, Some(1024 * 1024), |_| Ok(()), limits),
        );
        assert_eq!(exec.prefix_limits(), limits);

        // Turn 1: prefill 8 tokens in piece=4 chunks, saving Root@4 and Tip@8, then decode 4 tokens.
        let turn1: Vec<u32> = vec![0, 1, 2, 3, 1, 2, 3, 0];
        let mut st = DecodeSession::default();
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &turn1[..4]).unwrap();
        assert!(exec.save_prefix(&st, &turn1[..4], SaveKind::Root).unwrap());
        exec.prefill(&mut st, &turn1[4..8]).unwrap();
        assert!(exec.save_prefix(&st, &turn1[..8], SaveKind::Tip).unwrap());
        assert_eq!(exec.prefix_catalog().len(), 2);
        let mut g1 = GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(4);
        let mut turn1_out = Vec::new();
        loop {
            let batch = exec.decode(&mut st, &mut g1).unwrap();
            turn1_out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(turn1_out.len(), 4);

        // Turn 2 (prefix-restored): extend Turn 1 prompt + reply + user suffix (14 tokens total).
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&turn1_out);
        turn2.extend_from_slice(&[2, 1]);
        exec.reset(&mut st).unwrap();
        if let EitherExecutor::Spec(s) = &mut exec {
            s.speculator_mut().drafter.seen_tail_rows.clear();
        }
        let fed_before_restore = match &exec {
            EitherExecutor::Spec(s) => s.model().backend().total_fed_rows,
            _ => unreachable!(),
        };
        let restored = exec
            .restore_prefix_under(&mut st, &turn2, turn2.len())
            .unwrap();
        assert_eq!(restored, 8, "must restore Turn 1 Tip at 8 tokens");
        // Feed only the 6 delta tokens (4 lattice-aligned + 2 tail).
        exec.prefill(&mut st, &turn2[8..12]).unwrap();
        assert!(exec.save_prefix(&st, &turn2[..12], SaveKind::Tip).unwrap());
        exec.prefill(&mut st, &turn2[12..14]).unwrap();
        let fed_after_delta = match &exec {
            EitherExecutor::Spec(s) => s.model().backend().total_fed_rows,
            _ => unreachable!(),
        };
        assert_eq!(
            fed_after_delta - fed_before_restore,
            6,
            "prefix restore must feed only the 6 delta rows (not the 7 restored prefix rows)"
        );
        let mut g2 = GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(8);
        let mut warm_out = Vec::new();
        loop {
            let batch = exec.decode(&mut st, &mut g2).unwrap();
            warm_out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        let warm_tail = match &exec {
            EitherExecutor::Spec(s) => s.speculator().drafter.seen_tail_rows.clone(),
            _ => unreachable!(),
        };

        // Cold reference on identical Turn 2 prompt in piece=4 chunks.
        let mut cold_exec = SpeculativeDecode::new(
            StepWindowModel::over(TappedRecurrentBackend::new()),
            Speculator::new(
                TapCheckingDrafter {
                    seen_tail_rows: Vec::new(),
                },
                2,
            ),
            vec![],
            4,
            128,
        );
        let mut cold_st = DecodeSession::default();
        cold_exec.reset(&mut cold_st).unwrap();
        for chunk in turn2.chunks(4) {
            cold_exec.prefill(&mut cold_st, chunk).unwrap();
        }
        let mut g2_cold = GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(8);
        let mut cold_out = Vec::new();
        loop {
            let batch = cold_exec.decode(&mut cold_st, &mut g2_cold).unwrap();
            cold_out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        let cold_tail = cold_exec.speculator().drafter.seen_tail_rows.clone();
        assert_eq!(
            warm_out, cold_out,
            "prefix-restored Turn 2 must match cold Turn 2 exactly"
        );
        assert_eq!(
            warm_tail, cold_tail,
            "restored trailing tap rows must match cold Turn 2 bit-for-bit"
        );

        // Gate 1 (branch from earlier turn + drop_above): branch off Root@4 with a new suffix.
        let branch_prompt: Vec<u32> = vec![0, 1, 2, 3, 3, 2, 1, 0, 2, 2];
        exec.reset(&mut st).unwrap();
        let restored_branch = exec
            .restore_prefix_under(&mut st, &branch_prompt, branch_prompt.len())
            .unwrap();
        assert_eq!(restored_branch, 4, "branched turn must restore Root@4");
        // Deeper Tip@12 must have been dropped by `drop_above(4)`.
        assert_eq!(
            exec.prefix_catalog().len(),
            1,
            "deeper entries above restored branch point must be dropped"
        );
        exec.prefill(&mut st, &branch_prompt[4..8]).unwrap();
        exec.prefill(&mut st, &branch_prompt[8..10]).unwrap();
        let mut g_br = GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(6);
        let mut br_out = Vec::new();
        loop {
            let batch = exec.decode(&mut st, &mut g_br).unwrap();
            br_out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        // Verify branched restore matches a cold run of `branch_prompt` bit-for-bit.
        cold_exec.reset(&mut cold_st).unwrap();
        for chunk in branch_prompt.chunks(4) {
            cold_exec.prefill(&mut cold_st, chunk).unwrap();
        }
        let mut g_br_cold = GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(6);
        let mut br_cold_out = Vec::new();
        loop {
            let batch = cold_exec.decode(&mut cold_st, &mut g_br_cold).unwrap();
            br_cold_out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            br_out, br_cold_out,
            "branched restore off Root@4 must match cold execution bit-for-bit"
        );

        // Gate 3 (isolation & state-change invalidation):
        // (a) Disjoint prompt / tenant prefix never restores.
        let other_tenant: Vec<u32> = vec![3, 2, 1, 0, 1, 2, 3, 0];
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.restore_prefix_under(&mut st, &other_tenant, other_tenant.len())
                .unwrap(),
            0,
            "disjoint prompt prefix must never match stored entries"
        );
        // (b) Backend failure forces full reset with generation bump, invalidating all entries.
        if let EitherExecutor::Spec(s) = &mut exec {
            s.model_mut().backend_mut().fail_next_feed = true;
        }
        assert!(exec.prefill(&mut st, &other_tenant[..4]).is_err());
        exec.reset(&mut st).unwrap();
        assert!(
            exec.prefix_catalog().is_empty(),
            "generation bump after failure must invalidate prior prefix entries"
        );
        assert_eq!(
            exec.restore_prefix_under(&mut st, &branch_prompt, branch_prompt.len())
                .unwrap(),
            0
        );
    }

    #[test]
    fn serial_decode_with_blocks_per_lineage_keeps_concurrent_sessions_independent() {
        /// Full-state-in-RAM stepper (like Inkling `CpuForward`): `reset` never bumps generation.
        #[derive(Default)]
        struct FullStateStepper {
            tokens: Vec<u32>,
        }
        impl TokenStepper for FullStateStepper {
            const OPERATION: &'static str = "test_full_state_stepper";
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.tokens.push(token);
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                self.feed(token)?;
                Ok(vec![1.0])
            }
            fn fed(&self) -> usize {
                self.tokens.len()
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.tokens.clear();
                Ok(())
            }
            fn keeps_full_state_in_ram(&self) -> bool {
                true
            }
            fn kept_bytes(&self) -> Option<u64> {
                Some(8)
            }
            fn keep(&mut self) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows: self.tokens.len(),
                    parts: vec![(self.tokens.len() as u64).to_le_bytes().to_vec()],
                })
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.tokens.resize(kept.rows, 0);
                Ok(())
            }
        }

        let limits = StoreLimits {
            roots: 0,
            entries: 2,
        };
        let mut exec = SerialDecode::new(FullStateStepper::default(), vec![], 8, 64)
            .with_reuse_limits(2, None, |_| Ok(()), limits)
            .with_blocks_per_lineage();
        let mut st = DecodeSession::default();

        let sess_a_block = [1u32, 2, 3, 4];
        let sess_b_block = [5u32, 6, 7, 8];
        let sess_c_block = [9u32, 10, 11, 12];

        // Session A saves Block@4.
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &sess_a_block).unwrap();
        assert!(
            exec.save_prefix(&st, &sess_a_block, SaveKind::Block)
                .unwrap()
        );

        // Session B saves Block@4 without replacing Session A's Block.
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &sess_b_block).unwrap();
        assert!(
            exec.save_prefix(&st, &sess_b_block, SaveKind::Block)
                .unwrap()
        );

        // Both Session A and Session B restore independently on subsequent turns.
        let sess_a_t2 = [1u32, 2, 3, 4, 20, 21];
        let sess_b_t2 = [5u32, 6, 7, 8, 30, 31];
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix(&mut st, &sess_a_t2).unwrap(), 4);
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix(&mut st, &sess_b_t2).unwrap(), 4);

        // A 3rd independent session evicts the LRU lineage (Session A) while keeping Session B.
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &sess_c_block).unwrap();
        assert!(
            exec.save_prefix(&st, &sess_c_block, SaveKind::Block)
                .unwrap()
        );
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix(&mut st, &sess_a_t2).unwrap(), 0);
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix(&mut st, &sess_b_t2).unwrap(), 4);
    }

    #[test]
    fn serial_decode_direct_park_hooks_save_restore_and_expose_telemetry() {
        use crate::family::session_park::SessionParkTelemetry;
        use crate::sched::job::{PrefixHit, PrefixReport};

        #[derive(Default)]
        struct DirectParkStepper {
            fed: usize,
            saved: Vec<(Vec<u32>, SaveKind)>,
            telemetry: Arc<SessionParkTelemetry>,
        }

        impl TokenStepper for DirectParkStepper {
            const OPERATION: &'static str = "direct_park_test";
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                self.fed += 1;
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            }
            fn fed(&self) -> usize {
                self.fed
            }
            fn reset(&mut self) -> super::Result<()> {
                self.fed = 0;
                Ok(())
            }
            fn has_direct_park_store(&self) -> bool {
                true
            }
            fn direct_park_has_nvme(&self) -> bool {
                true
            }
            fn direct_park_save(&mut self, key: &[u32], kind: SaveKind) -> super::Result<bool> {
                self.saved.push((key.to_vec(), kind));
                Ok(true)
            }
            fn direct_park_restore(
                &mut self,
                prompt: &[u32],
                tip: usize,
            ) -> super::Result<Option<usize>> {
                let max_len = tip.min(prompt.len().saturating_sub(1));
                let best = self
                    .saved
                    .iter()
                    .filter(|(k, _)| k.len() <= max_len && prompt.starts_with(k))
                    .map(|(k, _)| k.len())
                    .max();
                if let Some(len) = best {
                    self.fed = len - 1;
                    self.telemetry.set_last_restore(
                        PrefixHit::Tip,
                        crate::sched::job::PrefixSource::Disk,
                        4096,
                        2,
                    );
                }
                Ok(best)
            }
            fn direct_park_prefix_report(&self) -> Option<PrefixReport> {
                Some(self.telemetry.prefix_report())
            }
            fn direct_park_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
                self.saved
                    .iter()
                    .map(|(k, kind)| crate::sched::slo::PrefixCatalogEntry {
                        key: Arc::from(k.as_slice()),
                        pinned: *kind == SaveKind::Root,
                        restore_ms_hint: Some(1.5),
                        restore_bytes: 4096,
                    })
                    .collect()
            }
            fn direct_park_telemetry(&self) -> Option<Arc<SessionParkTelemetry>> {
                Some(Arc::clone(&self.telemetry))
            }
        }

        // Note: NO `.with_reuse_limits(...)` attached — simulates `device_only_kv = true` + Honeycomb!
        let mut exec = SerialDecode::new(DirectParkStepper::default(), vec![3], 4, 64);
        assert!(exec.has_disk_tier());
        assert!(exec.prefix_limits().entries > 0);
        assert!(exec.session_park_telemetry_arc().is_some());

        let mut st = DecodeSession::default();
        let turn1 = [1u32, 2, 1, 2, 1];
        exec.prefill(&mut st, &turn1).unwrap();
        assert!(exec.save_prefix(&st, &turn1, SaveKind::Tip).unwrap());
        assert_eq!(exec.prefix_catalog().len(), 1);
        assert_eq!(exec.prefix_catalog()[0].restore_bytes, 4096);

        let turn2 = [1u32, 2, 1, 2, 1, 0, 2];
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix(&mut st, &turn2).unwrap(), turn1.len());
        assert_eq!(exec.step.fed(), turn1.len() - 1);
        let rep = exec.prefix_report().expect("direct park report");
        assert_eq!(rep.hit, PrefixHit::Tip);
        assert_eq!(rep.tier.source, crate::sched::job::PrefixSource::Disk);
        assert_eq!(rep.tier.disk_bytes, 4096);
    }

    #[test]
    fn serial_decode_forwards_stepper_score_refusal_before_reset() {
        use crate::family::scoring::ScoreRequest;
        use std::sync::atomic::AtomicBool;

        struct UnscorableStepper {
            fed: usize,
            resets: usize,
        }
        impl TokenStepper for UnscorableStepper {
            const OPERATION: &'static str = "unscorable_test";
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                self.fed += 1;
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            }
            fn fed(&self) -> usize {
                self.fed
            }
            fn reset(&mut self) -> super::Result<()> {
                self.resets += 1;
                self.fed = 0;
                Ok(())
            }
            fn supports_score(&self) -> bool {
                false
            }
            fn check_score_support(&self) -> super::Result<()> {
                Err(EngError::BadRequest(
                    "score: custom mixed-cc refusal".into(),
                ))
            }
        }
        let mut exec = SerialDecode::new(UnscorableStepper { fed: 0, resets: 0 }, vec![3], 4, 64);
        let mut st = DecodeSession::default();
        exec.prefill(&mut st, &[1, 2]).unwrap();
        assert!(!exec.supports_score());
        let err = exec
            .score(
                &mut st,
                &ScoreRequest {
                    prompt: vec![1, 2],
                    continuation: vec![1],
                    top_n: 0,
                    include_prompt_logprobs: false,
                },
                &AtomicBool::new(false),
            )
            .expect_err("stepper must refuse score");
        assert!(
            err.describe().contains("custom mixed-cc refusal"),
            "{err:?}"
        );
        assert_eq!(exec.step().resets, 0, "refusal must precede session reset");
    }

    #[test]
    fn serial_decode_invokes_before_decode_and_telemetry_hooks() {
        use std::sync::atomic::AtomicBool;

        struct HookStepper {
            fed: usize,
            cancel: Arc<AtomicBool>,
            events: Vec<&'static str>,
            prefill_tokens: Vec<usize>,
            fail_prefill: bool,
        }
        impl TokenStepper for HookStepper {
            const OPERATION: &'static str = "hook_test";
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                if self.fail_prefill {
                    return Err(EngError::BadRequest("prefill boom".into()));
                }
                self.fed += 1;
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            }
            fn fed(&self) -> usize {
                self.fed
            }
            fn reset(&mut self) -> super::Result<()> {
                self.fed = 0;
                Ok(())
            }
            fn stepper_before_decode(&mut self) {
                self.events.push("stepper_before_decode");
                self.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            fn after_prefill_chunk(&mut self, tokens: usize) {
                self.events.push("after_prefill_chunk");
                self.prefill_tokens.push(tokens);
            }
            fn after_decode_batch(&mut self) {
                self.events.push("after_decode_batch");
            }
        }
        let tok = crate::tokenizer::Tokenizer::from_bytes(include_bytes!(
            "../server/testdata/tokenizer/tokenizer.json"
        ))
        .unwrap();
        let mut generation = GenerationState::new(crate::tokenizer::IncrementalDecoder::new(&tok))
            .with_max_tokens(1);
        let cancel = Arc::clone(&generation.cancel);
        let mut exec = SerialDecode::new(
            HookStepper {
                fed: 0,
                cancel,
                events: Vec::new(),
                prefill_tokens: Vec::new(),
                fail_prefill: false,
            },
            vec![3],
            4,
            64,
        );
        let mut st = DecodeSession::default();
        exec.prefill(&mut st, &[1, 2, 1]).unwrap();
        let batch = exec.decode(&mut st, &mut generation).unwrap();
        assert_eq!(
            batch.finish,
            Some(crate::tokenizer::DecodeFinish::Cancelled)
        );
        assert!(batch.tokens.is_empty());
        assert_eq!(
            exec.step().events,
            vec![
                "after_prefill_chunk",
                "stepper_before_decode",
                "after_decode_batch"
            ]
        );
        assert_eq!(exec.step().prefill_tokens, vec![3]);
        // Telemetry hook still fires when prefill fails.
        exec.step_mut().fail_prefill = true;
        assert!(exec.prefill(&mut st, &[1, 2]).is_err());
        assert_eq!(exec.step().prefill_tokens, vec![3, 2]);
    }

    #[test]
    fn serial_decode_forwards_direct_park_limits_and_session_hooks() {
        struct SessionParkStepper {
            fed: usize,
            limits: StoreLimits,
            saved: Vec<(Vec<u32>, SaveKind, usize)>,
            restored_tip: Option<usize>,
        }
        impl TokenStepper for SessionParkStepper {
            const OPERATION: &'static str = "session_park_test";
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                self.fed += 1;
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            }
            fn fed(&self) -> usize {
                self.fed
            }
            fn reset(&mut self) -> super::Result<()> {
                self.fed = 0;
                Ok(())
            }
            fn has_direct_park_store(&self) -> bool {
                self.limits.entries > 0 || self.limits.roots > 0
            }
            fn direct_park_prefix_limits(&self) -> StoreLimits {
                self.limits
            }
            fn direct_park_save_session(
                &mut self,
                st: &DecodeSession,
                key: &[u32],
                kind: SaveKind,
            ) -> super::Result<bool> {
                self.saved.push((key.to_vec(), kind, st.history().len()));
                Ok(true)
            }
            fn direct_park_restore_session(
                &mut self,
                st: &mut DecodeSession,
                prompt: &[u32],
                tip: usize,
            ) -> super::Result<usize> {
                self.restored_tip = Some(tip);
                let covered = tip.min(prompt.len()).min(2);
                self.fed = covered - 1;
                st.apply_restored_prefix(&prompt[..covered]);
                Ok(covered)
            }
        }
        let mut exec = SerialDecode::new(
            SessionParkStepper {
                fed: 0,
                limits: StoreLimits {
                    roots: 2,
                    entries: 0,
                },
                saved: Vec::new(),
                restored_tip: None,
            },
            vec![3],
            4,
            64,
        );
        assert_eq!(
            exec.prefix_limits(),
            StoreLimits {
                roots: 2,
                entries: 0
            }
        );
        assert!(!exec.prefix_store_active());
        exec.step_mut().limits = StoreLimits {
            roots: 1,
            entries: 3,
        };
        assert_eq!(
            exec.prefix_limits(),
            StoreLimits {
                roots: 1,
                entries: 3
            }
        );
        assert!(exec.prefix_store_active());
        let mut st = DecodeSession::default();
        exec.prefill(&mut st, &[1, 2, 1]).unwrap();
        assert!(exec.save_prefix(&st, &[1, 2, 1], SaveKind::Tip).unwrap());
        assert_eq!(exec.step().saved, vec![(vec![1, 2, 1], SaveKind::Tip, 3)]);
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.restore_prefix_under(&mut st, &[1, 2, 1, 2], 3)
                .unwrap(),
            2
        );
        assert_eq!(exec.step().restored_tip, Some(3));
        assert_eq!(st.history(), &[1, 2]);
    }

    #[test]
    fn serial_decode_direct_park_tenant_scope_isolates_anchors_and_preflight() {
        use std::sync::atomic::AtomicBool;

        use crate::family::parking::{PARK_FORMAT_VERSION, ParkIdentity, ParkProfile};
        use crate::family::session_park::{
            AnchorKind, AttentionVisitKind, AttentionVisitMeta, BlockTier, GdnSnapshot,
            RecurrentKind, SessionParkConfig, SessionParkStore,
        };
        use crate::family::step::chunk_identity::{CausalChunkNamespace, CausalNamespaceSpec};

        struct MixedDirectParkStepper {
            store: SessionParkStore,
            fed: usize,
            cancel: AtomicBool,
        }

        impl TokenStepper for MixedDirectParkStepper {
            const OPERATION: &'static str = "direct_park_tenant_test";
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                self.fed += 1;
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            }
            fn fed(&self) -> usize {
                self.fed
            }
            fn reset(&mut self) -> super::Result<()> {
                self.fed = 0;
                Ok(())
            }
            fn direct_park_store(&self) -> Option<&SessionParkStore> {
                Some(&self.store)
            }
            fn direct_park_set_tenant_scope(&mut self, scope: Option<&str>) {
                self.store.set_tenant_scope(scope);
            }
            fn direct_park_save(&mut self, key: &[u32], kind: SaveKind) -> super::Result<bool> {
                let anchor_kind = if kind == SaveKind::Root {
                    AnchorKind::Root
                } else {
                    AnchorKind::PostDecode
                };
                self.store.save_mixed_anchor_with_blocks(
                    key,
                    anchor_kind,
                    &self.cancel,
                    |_, _| Ok(None),
                    || {
                        Ok(Some((
                            Vec::new(),
                            vec![vec![0x11; 256]],
                            GdnSnapshot {
                                buffers: vec![vec![0x22; 64]],
                            },
                        )))
                    },
                )
            }
            fn direct_park_restore(
                &mut self,
                prompt: &[u32],
                tip: usize,
            ) -> super::Result<Option<usize>> {
                let len = self
                    .store
                    .restore_longest_prefix(prompt, tip, |anchor, _| {
                        self.fed = anchor.key.len() - 1;
                        Ok(vec![
                            (BlockTier::HostRam, 128, 1);
                            anchor.block_chunks.len()
                        ])
                    })?;
                Ok((len > 0).then_some(len))
            }
        }

        let base_spec = CausalNamespaceSpec {
            model_digest: [0x11; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: [0x44; 32],
            tenant_scope: [0x55; 32],
        };
        let ns = CausalChunkNamespace::from_spec(&base_spec);
        let ident = ParkIdentity {
            model: base_spec.model_digest,
            template: base_spec.tokenizer_digest,
            cache_config: base_spec.rope_and_layout_digest,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::F16,
            images: Vec::new(),
        };
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            block_tokens: 4,
            gdn_budget_bytes: 4096,
            park_budget_bytes: 4096,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let visit_meta = vec![AttentionVisitMeta {
            kind: AttentionVisitKind::LocalWindow { window_rows: 16 },
            row_bytes: 128,
        }];
        let store = SessionParkStore::new_host_mixed(
            cfg,
            ns,
            ident,
            visit_meta,
            0,
            RecurrentKind::ConvOnly,
            1,
            32,
            crate::family::session_park::ParkKvFormat::from_q8_kv(false),
            false,
            64,
        )
        .expect("mixed host store")
        .with_namespace_spec(base_spec);
        let stepper = MixedDirectParkStepper {
            store,
            fed: 0,
            cancel: AtomicBool::new(false),
        };
        let mut exec = SerialDecode::new(stepper, vec![3], 4, 64);
        let mut st = DecodeSession::default();
        let key = [10u32, 20, 30];
        let prompt = [10u32, 20, 30, 40];

        exec.set_tenant_scope(Some("tenant:alpha"));
        exec.prefill(&mut st, &key).unwrap();
        assert!(exec.save_prefix(&st, &key, SaveKind::Tip).unwrap());
        assert_eq!(
            exec.step
                .direct_park_store()
                .unwrap()
                .longest_mixed_anchor_len(&prompt, 8),
            Some(key.len())
        );

        exec.set_tenant_scope(Some("tenant:beta"));
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.step
                .direct_park_store()
                .unwrap()
                .longest_mixed_anchor_len(&prompt, 8),
            None
        );
        assert_eq!(exec.restore_prefix(&mut st, &prompt).unwrap(), 0);

        exec.set_tenant_scope(None);
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.step
                .direct_park_store()
                .unwrap()
                .longest_mixed_anchor_len(&prompt, 8),
            None
        );
        assert_eq!(exec.restore_prefix(&mut st, &prompt).unwrap(), 0);

        exec.set_tenant_scope(Some("tenant:alpha"));
        exec.reset(&mut st).unwrap();
        assert_eq!(
            exec.step
                .direct_park_store()
                .unwrap()
                .longest_mixed_anchor_len(&prompt, 8),
            Some(key.len())
        );
        assert_eq!(exec.restore_prefix(&mut st, &prompt).unwrap(), key.len());
    }

    #[test]
    fn either_executor_forwards_coalesce_qualified_default() {
        struct FlagExec(bool);
        impl ExecutorOps for FlagExec {
            type Session = DecodeSession;
            fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
                st.history()
            }
            fn reset(&mut self, _st: &mut DecodeSession) -> Result<(), EngError> {
                Ok(())
            }
            fn prefill(&mut self, _st: &mut DecodeSession, _toks: &[u32]) -> Result<(), EngError> {
                Ok(())
            }
            fn decode(
                &mut self,
                _st: &mut DecodeSession,
                _generation: &mut GenerationState,
            ) -> Result<DecodeBatch, EngError> {
                Err(EngError::BadRequest("unused".to_string()))
            }
            fn boundary(&mut self, _st: &mut DecodeSession) {}
            fn coalesce_qualified_default(&self) -> bool {
                self.0
            }
        }
        let plain: super::EitherExecutor<FlagExec, FlagExec> =
            super::EitherExecutor::Plain(FlagExec(true));
        let spec: super::EitherExecutor<FlagExec, FlagExec> =
            super::EitherExecutor::Spec(FlagExec(false));
        assert!(plain.coalesce_qualified_default());
        assert!(!spec.coalesce_qualified_default());
    }

    #[test]
    fn aligned_tip_checkpoint_persists_last_lattice_cut_before_unaligned_tip() {
        #[derive(Default)]
        struct LatticeStepper {
            tokens: Vec<u32>,
        }
        impl TokenStepper for LatticeStepper {
            const OPERATION: &'static str = "test_lattice_stepper";
            fn stepper_prefill_piece(&self) -> Option<usize> {
                Some(8)
            }
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.tokens.push(token);
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                self.feed(token)?;
                Ok(vec![0.0; 8])
            }
            fn fed(&self) -> usize {
                self.tokens.len()
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.tokens.clear();
                Ok(())
            }
            fn kept_bytes(&self) -> Option<u64> {
                Some(self.tokens.len() as u64 * 8)
            }
            fn keep(&mut self) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows: self.tokens.len(),
                    parts: vec![(self.tokens.len() as u64).to_le_bytes().to_vec()],
                })
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.tokens.resize(kept.rows, 0);
                Ok(())
            }
        }

        let limits = StoreLimits {
            roots: 0,
            entries: 4,
        };
        let mut exec = SerialDecode::new(LatticeStepper::default(), vec![], 8, 256)
            .with_reuse_limits(8, None, |_| Ok(()), limits);
        let mut st = DecodeSession::default();
        // No disk tier is armed here. The piece is reported all the same: the save path refuses
        // a key off the lattice with or without one, so the worker has to end the deepest
        // checkpoint below an unaligned boundary at a multiple of the piece (#521).
        assert!(!exec.has_disk_tier());
        assert_eq!(exec.aligned_tip_checkpoint_piece(), Some(8));
        let prompt1: Vec<u32> = (1..=30).collect();
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &prompt1[..24]).unwrap();
        assert!(
            exec.save_prefix(&st, &prompt1[..24], SaveKind::Tip)
                .unwrap(),
            "lattice-aligned end-of-prefill checkpoint must commit"
        );
        // Unaligned tip tail pushes off-lattice and declines without clobbering 24.
        exec.prefill(&mut st, &prompt1[24..29]).unwrap();
        assert!(
            !exec
                .save_prefix(&st, &prompt1[..29], SaveKind::Tip)
                .unwrap()
        );
        exec.prefill(&mut st, &prompt1[29..30]).unwrap();

        let prompt2: Vec<u32> = (1..=35).collect();
        exec.reset(&mut st).unwrap();
        assert_eq!(exec.restore_prefix(&mut st, &prompt2).unwrap(), 24);
    }

    #[test]
    fn aligned_piece_needs_kept_states_and_a_piece_above_one() {
        assert_eq!(super::aligned_piece_for(Some(8), true), Some(8));
        assert_eq!(super::aligned_piece_for(Some(1), true), None);
        assert_eq!(super::aligned_piece_for(None, true), None);
        assert_eq!(super::aligned_piece_for(Some(8), false), None);
    }

    #[test]
    fn serial_decode_and_either_executor_expose_resource_ledger_and_bind_session_park_telemetry() {
        use crate::family::executor::{EitherExecutor, SpeculativeDecode};
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceLedger};
        use crate::family::session_park::SessionParkTelemetry;
        use crate::family::speculate::driver::RepeatDrafter;

        let exec = SerialDecode::new(Step::default(), vec![1], 4, 64);
        let ledger = exec
            .resource_ledger_arc()
            .expect("SerialDecode exposes ResourceLedger");
        let custom = Arc::new(ResourceLedger::discrete(0, 1 << 30));
        let wrapped = EitherExecutor::<_, SpeculativeDecode<Degraded, RepeatDrafter>>::Plain(
            SerialDecode::new(Degraded, vec![1], 4, 32).with_resource_ledger(Arc::clone(&custom)),
        );
        assert!(Arc::ptr_eq(
            &wrapped
                .resource_ledger_arc()
                .expect("EitherExecutor delegates ledger"),
            &custom
        ));
        let tel = SessionParkTelemetry::default();
        tel.attach_resource_ledger(Arc::clone(&ledger));
        tel.set_storage_gauges(0, 1, 2048, 2048, 0);
        assert_eq!(ledger.snapshot().local_nvme().occupied_bytes, 2048);
        assert_eq!(
            ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::LocalNvme)
                .occupied_bytes,
            2048
        );

        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::step::layout::StepStateLayout;
        let disk_dir = tempfile::tempdir().expect("tempdir for disk tier");
        let layout = StepStateLayout::builder(4_096)
            .recurrent(2, 64, 256)
            .attention_uniform(
                2,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .unwrap();
        let tier = test_disk_tier(disk_dir.path(), &layout, "cross-engine-ledger", Vec::new());
        let custom_disk_ledger = Arc::new(ResourceLedger::discrete(0, 1 << 30));
        let mut disk_exec = SerialDecode::new(LayoutStepper::new(layout), vec![1], 4, 64)
            .with_reuse(256, None, |_| Ok(()))
            .with_disk_tier(tier)
            .with_resource_ledger(Arc::clone(&custom_disk_ledger));
        let shared_budget = disk_exec
            .shared_disk_budget()
            .expect("SerialDecode with StepDiskTier exposes SharedDiskBudget");
        shared_budget.reconcile_tier(
            crate::family::kv_disk::SharedDiskTier::KvDisk,
            0,
            8192,
            0,
            0,
        );
        assert_eq!(
            custom_disk_ledger.snapshot().local_nvme().occupied_bytes,
            8192
        );
    }

    #[test]
    fn either_executor_delegates_scoring_to_the_running_arm() {
        struct NoScore;

        impl ExecutorOps for NoScore {
            type Session = DecodeSession;

            fn history<'s>(&self, _st: &'s Self::Session) -> &'s [u32] {
                &[]
            }

            fn reset(&mut self, _st: &mut Self::Session) -> std::result::Result<(), EngError> {
                Ok(())
            }

            fn prefill(
                &mut self,
                _st: &mut Self::Session,
                _toks: &[u32],
            ) -> std::result::Result<(), EngError> {
                Ok(())
            }

            fn boundary(&mut self, _st: &mut Self::Session) {}

            fn decode(
                &mut self,
                _st: &mut Self::Session,
                _generation: &mut GenerationState,
            ) -> std::result::Result<DecodeBatch, EngError> {
                Err(EngError::BadRequest("no score arm".into()))
            }
        }

        let request = score_request(vec![0], vec![1], false);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut session = DecodeSession::default();
        let mut plain = super::EitherExecutor::<SerialDecode<ScoreStep>, NoScore>::Plain(
            SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8),
        );
        assert!(plain.supports_score());
        let output = plain.score(&mut session, &request, &cancel).unwrap();
        assert_eq!(output.continuation[0].token, 1);

        let mut spec =
            super::EitherExecutor::<SerialDecode<ScoreStep>, SerialDecode<ScoreStep>>::Spec(
                SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8),
            );
        assert!(spec.supports_score());
        let output = spec.score(&mut session, &request, &cancel).unwrap();
        assert_eq!(output.continuation[0].token, 1);

        let mut unsupported = super::EitherExecutor::<NoScore, NoScore>::Spec(NoScore);
        assert!(!unsupported.supports_score());
        let error = unsupported
            .score(&mut session, &request, &cancel)
            .unwrap_err();
        assert!(
            matches!(&error, EngError::BadRequest(message) if message.contains("does not support token scoring")),
            "{error:?}"
        );
    }

    #[test]
    fn speculative_decode_refuses_scoring_without_mutating_the_session() {
        use crate::family::speculate::driver::{RepeatDrafter, Speculator};
        use std::sync::atomic::AtomicBool;

        let mut spec = super::SpeculativeDecode::new(
            Degraded,
            Speculator::new(RepeatDrafter::new((1, 1), (2, 2)), 2),
            vec![],
            4,
            8,
        );
        assert!(!spec.supports_score());
        let mut session = DecodeSession::default();
        let before = spec.history(&session).to_vec();
        let request = score_request(vec![0], vec![1], false);
        let cancel = AtomicBool::new(false);
        let error = spec.score(&mut session, &request, &cancel).unwrap_err();
        assert!(
            matches!(&error, EngError::BadRequest(message) if message.contains("does not support token scoring")),
            "{error:?}"
        );
        assert_eq!(spec.history(&session), before);
    }

    #[test]
    fn answer_phase_transition_handles_delimited_and_section_tagged_protocols() {
        use crate::tokenizer::protocol::{
            CallGrammar, HistoryPolicy, LoadVerification, ReasoningFraming, ThinkingSchema,
        };
        use crate::tokenizer::{ChatProtocol, toolcall::Start};

        let delimited = ChatProtocol::GENERIC;
        let mut g_delim = new_state()
            .with_max_tokens(10)
            .with_answer_phase_transition(Start::Reasoning, delimited, vec![1, 2], 4);
        assert_eq!(g_delim.pending_answer_transition(), None);
        g_delim.record_generated(6); // remaining = 4 <= trigger_at_remaining(4)
        assert_eq!(g_delim.pending_answer_transition(), Some(&[1, 2][..]));
        g_delim.mark_answer_transition_injected();
        assert_eq!(g_delim.pending_answer_transition(), None);

        // Natural close before trigger suppresses transition injection.
        let mut g_closed = new_state()
            .with_max_tokens(10)
            .with_answer_phase_transition(Start::Reasoning, delimited, vec![1, 2], 4);
        g_closed.record_text_piece("draft</think>final");
        g_closed.record_generated(6);
        assert_eq!(g_closed.pending_answer_transition(), None);

        // SectionTagged protocol (e.g., Inkling2 Mini / Solar): only fires inside reasoning section.
        let section_proto = ChatProtocol {
            name: "section_test",
            thinking: ThinkingSchema::BooleanFlag { default_on: true },
            framing: ReasoningFraming::SectionTagged {
                turn_header: Some("<|message_model|>"),
                thinking: "<|content_thinking|>",
                content: "<|content_text|>",
                end: "<|end_message|>",
            },
            calls: CallGrammar::XmlFunction,
            history: HistoryPolicy {
                developer_as_system: true,
                escape_chatml: true,
                strip_reasoning_unless_replay: true,
                allow_tools: true,
                openai_tool_call_shape: false,
                data_ordinary: false,
            },
            preserved_markers: &[],
            verification: LoadVerification {
                enabled: false,
                required_tokens: &[],
                require_special_markers: false,
                expected_generation_suffix: None,
                thinking_on_marker: None,
                thinking_off_marker: None,
            },
        };
        assert_eq!(
            section_proto.framing.transition_close_text_for_mode(true),
            "<|content_text|>"
        );
        assert_eq!(
            section_proto.framing.transition_close_text_for_mode(false),
            "<|end_message|><|message_model|><|content_text|>"
        );
        let mut g_section = new_state().with_max_tokens(8).with_answer_phase_transition(
            Start::Content,
            section_proto,
            vec![3, 4],
            4,
        );
        g_section.record_text_piece("<|content_thinking|>reasoning...");
        g_section.record_generated(2); // remaining = 6 -> speculative cap=2 stands down
        assert!(g_section.should_standdown_for_answer_transition(2));
        assert!(!g_section.should_standdown_for_answer_transition(1));
        g_section.record_generated(2); // remaining = 4 <= 4
        assert_eq!(g_section.pending_answer_transition(), Some(&[3, 4][..]));

        // Cancellation blocks transition injection cleanly.
        g_section.cancel.store(true, Ordering::SeqCst);
        assert_eq!(g_section.pending_answer_transition(), None);

        // Causal L1 native adaptive early finalization (Comparator E):
        // triggers at >= 0.75 * max_tokens AND max_line_repeat >= 4 before fallback reserve.
        let mut g_adapt = new_state().with_max_tokens(100).with_answer_phase_adaptive(
            Start::Reasoning,
            delimited,
            vec![1, 2],
            10,
        );
        for _ in 0..4 {
            g_adapt.record_text_piece("Wait let me re-verify step x = 42 again.\n");
        }
        g_adapt.record_generated(74); // 74% < 75%: must not trigger yet
        assert_eq!(g_adapt.pending_answer_transition(), None);
        g_adapt.record_generated(1); // 75% >= 75%, remaining = 25 > 10: triggers early!
        assert_eq!(g_adapt.pending_answer_transition(), Some(&[1, 2][..]));

        // Streaming-fragmentation invariance: identical trigger when lines arrive byte-by-byte / sub-chunks.
        let mut g_frag = new_state().with_max_tokens(100).with_answer_phase_adaptive(
            Start::Reasoning,
            delimited,
            vec![1, 2],
            10,
        );
        let trace_text = "Wait let me re-verify step x = 42 again.\n".repeat(4);
        for chunk in trace_text.as_bytes().chunks(3) {
            g_frag.record_text_piece(std::str::from_utf8(chunk).unwrap());
        }
        g_frag.record_generated(74);
        assert_eq!(g_frag.pending_answer_transition(), None);
        g_frag.record_generated(1);
        assert_eq!(g_frag.pending_answer_transition(), Some(&[1, 2][..]));
    }

    #[test]
    fn scoring_and_answer_transition_preserve_committed_session_state() {
        use crate::tokenizer::{ChatProtocol, toolcall::Start};

        const MULTI_TOK: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#;
        let tok = Tokenizer::from_bytes(MULTI_TOK.as_bytes()).expect("parse multi tokenizer");

        let mut executor = SerialDecode::new(ScoreStep { fed: Vec::new() }, vec![], 3, 8);
        let mut session = DecodeSession::default();
        executor.prefill(&mut session, &[0, 1]).unwrap();
        let mut generation = GenerationState::new(IncrementalDecoder::new(&tok))
            .with_max_tokens(5)
            .with_min_tokens(3)
            .with_answer_phase_transition(Start::Reasoning, ChatProtocol::GENERIC, vec![2], 3);

        // First two decodes consume pending tokens cleanly before hitting trigger_at_remaining(3).
        let b1 = executor.decode(&mut session, &mut generation).unwrap();
        let b2 = executor.decode(&mut session, &mut generation).unwrap();
        assert_eq!(b1.tokens.len() + b2.tokens.len(), 2);
        // Remaining == 3 triggers transition [2] while min_tokens remaining > 0 stays enforced.
        let b3 = executor.decode(&mut session, &mut generation).unwrap();
        assert_eq!(b3.tokens, [2]);
        let committed_history = session.history().to_vec();
        let committed_fed = executor.step.fed.clone();

        // An over-context score request refuses without mutating committed post-transition state.
        let err = executor
            .score(
                &mut session,
                &score_request(vec![0, 1, 2, 0, 1, 2, 0], vec![1, 2], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap_err();
        assert!(matches!(err, EngError::PromptTooLong { .. }), "{err:?}");
        assert_eq!(session.history(), committed_history.as_slice());
        assert_eq!(executor.step.fed, committed_fed);

        // Cancelled scoring resets cleanly without leaving partial state.
        let cancel = std::sync::atomic::AtomicBool::new(true);
        let err = executor
            .score(
                &mut session,
                &score_request(vec![0], vec![1], false),
                &cancel,
            )
            .unwrap_err();
        assert!(format!("{err:?}").contains("cancelled"), "{err:?}");
        assert!(session.history().is_empty());
        assert!(executor.step.fed.is_empty());
    }

    #[test]
    fn compact_score_is_used_only_for_continuation_only_top_five_requests() {
        use crate::family::{
            executor::score_serial_rows,
            scoring::{CompactRow, ScoreRequest, TopLogprob},
        };

        struct CompactStep {
            fed: Vec<u32>,
            host_calls: usize,
            enabled: bool,
        }
        impl TokenStepper for CompactStep {
            const OPERATION: &'static str = "test_compact_score";

            fn reset(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.fed.push(token);
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                self.host_calls += 1;
                self.fed.push(token);
                Ok(vec![0.0, 1.0, 2.0, 3.0])
            }
            fn supports_compact_scoring(&self) -> bool {
                self.enabled
            }
            fn compact_row(
                &mut self,
                token: u32,
                selected: u32,
                _sampler_vocab: usize,
            ) -> Result<Option<CompactRow>, EngError> {
                self.fed.push(token);
                Ok(Some(CompactRow {
                    selected_logprob: -1.0,
                    entropy: 0.5,
                    argmax: 0,
                    runner_up: 1,
                    margin: 0.25,
                    top: vec![
                        TopLogprob {
                            token: 0,
                            logprob: -0.1,
                        },
                        TopLogprob {
                            token: selected,
                            logprob: -0.2,
                        },
                    ],
                }))
            }
            fn fed(&self) -> usize {
                self.fed.len()
            }
        }

        let request = |top_n, include_prompt| ScoreRequest {
            prompt: vec![0, 1],
            continuation: vec![2, 3],
            top_n,
            include_prompt_logprobs: include_prompt,
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);

        let mut compact = CompactStep {
            fed: Vec::new(),
            host_calls: 0,
            enabled: true,
        };
        let out = score_serial_rows(&mut compact, &request(2, false), &cancel, 4).unwrap();
        assert_eq!(
            compact.host_calls, 0,
            "compact path must not read the full row"
        );
        assert_eq!(out.continuation.len(), 2);
        assert_eq!(out.continuation[0].logprob, -1.0);
        assert_eq!(out.continuation[0].top_logprobs.len(), 2);
        assert!(out.prompt.iter().all(Option::is_none));
        assert!((out.nll.unwrap() - 2.0).abs() < 1e-12);

        let mut executor = SerialDecode::new(
            CompactStep {
                fed: Vec::new(),
                host_calls: 0,
                enabled: true,
            },
            Vec::new(),
            4,
            8,
        );
        let out = executor
            .score(&mut DecodeSession::default(), &request(2, false), &cancel)
            .unwrap();
        assert_eq!(out.continuation.len(), 2);
        assert_eq!(executor.step.host_calls, 0);

        let mut five = CompactStep {
            fed: Vec::new(),
            host_calls: 0,
            enabled: true,
        };
        let out = score_serial_rows(&mut five, &request(5, false), &cancel, 4).unwrap();
        assert_eq!(
            five.host_calls, 0,
            "top_n=5 is the inclusive compact boundary"
        );
        assert_eq!(out.continuation.len(), 2);

        let mut full = CompactStep {
            fed: Vec::new(),
            host_calls: 0,
            enabled: true,
        };
        let out = score_serial_rows(&mut full, &request(6, false), &cancel, 4).unwrap();
        assert!(full.host_calls > 0, "a wider top-N must use the full row");
        assert_eq!(out.continuation.len(), 2);

        let mut prompt = CompactStep {
            fed: Vec::new(),
            host_calls: 0,
            enabled: true,
        };
        let out = score_serial_rows(&mut prompt, &request(2, true), &cancel, 4).unwrap();
        assert_eq!(
            prompt.host_calls, 0,
            "prompt logprobs within top_n <= 5 must reuse compact scoring"
        );
        assert!(out.prompt[0].is_none());
        assert!(out.prompt[1].is_some());
        assert_eq!(out.continuation.len(), 2);

        let mut prompt_fresh_err = CompactStep {
            fed: vec![0],
            host_calls: 0,
            enabled: true,
        };
        let err =
            score_serial_rows(&mut prompt_fresh_err, &request(2, true), &cancel, 4).unwrap_err();
        assert!(format!("{err:?}").contains("cursor 0"), "{err:?}");
    }

    #[test]
    fn batched_compact_scoring_chunks_continuations_and_handles_tail_and_fallback() {
        use crate::family::{
            executor::score_serial_rows,
            scoring::{CompactRow, ScoreRequest, TopLogprob},
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        struct BatchStep {
            fed: Vec<u32>,
            batched_calls: Vec<(Vec<u32>, Vec<u32>)>,
            single_calls: Vec<(u32, u32)>,
            batch_size: usize,
            allow_batch: bool,
            cancel_after_first_batch: Option<std::sync::Arc<AtomicBool>>,
        }
        impl BatchStep {
            fn row_for(input: u32, selected: u32) -> CompactRow {
                let base = -0.1 * f64::from(input + 1);
                CompactRow {
                    selected_logprob: base,
                    entropy: 0.25 + 0.05 * f64::from(input),
                    argmax: 0,
                    runner_up: 1,
                    margin: 0.1 + 0.01 * f64::from(selected),
                    top: vec![
                        TopLogprob {
                            token: 0,
                            logprob: base,
                        },
                        TopLogprob {
                            token: selected,
                            logprob: base - 0.5,
                        },
                    ],
                }
            }
        }
        impl TokenStepper for BatchStep {
            const OPERATION: &'static str = "test_batch_compact";

            fn reset(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.fed.push(token);
                Ok(())
            }
            fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
                self.fed.extend_from_slice(tokens);
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
                panic!("full-row logits must not be called on compact batched path");
            }
            fn supports_compact_scoring(&self) -> bool {
                true
            }
            fn compact_batch_size(&self) -> usize {
                self.batch_size
            }
            fn compact_row(
                &mut self,
                token: u32,
                selected: u32,
                _sampler_vocab: usize,
            ) -> Result<Option<CompactRow>, EngError> {
                self.fed.push(token);
                self.single_calls.push((token, selected));
                Ok(Some(Self::row_for(token, selected)))
            }
            fn compact_rows_batch(
                &mut self,
                inputs: &[u32],
                selected: &[u32],
                _sampler_vocab: usize,
            ) -> Result<Option<Vec<CompactRow>>, EngError> {
                if !self.allow_batch {
                    return Ok(None);
                }
                self.fed.extend_from_slice(inputs);
                self.batched_calls
                    .push((inputs.to_vec(), selected.to_vec()));
                if let Some(cancel) = &self.cancel_after_first_batch {
                    cancel.store(true, Ordering::SeqCst);
                }
                Ok(Some(
                    inputs
                        .iter()
                        .zip(selected.iter())
                        .map(|(&i, &s)| Self::row_for(i, s))
                        .collect(),
                ))
            }
            fn fed(&self) -> usize {
                self.fed.len()
            }
        }

        let req = ScoreRequest {
            prompt: vec![7, 8, 9],
            continuation: vec![1, 2, 3, 0, 2, 1, 3],
            top_n: 2,
            include_prompt_logprobs: false,
        };
        let cancel = AtomicBool::new(false);

        let mut batched = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: true,
            cancel_after_first_batch: None,
        };
        let got_batched = score_serial_rows(&mut batched, &req, &cancel, 4).unwrap();
        assert_eq!(
            batched.batched_calls,
            vec![
                (vec![9, 1, 2], vec![1, 2, 3]),
                (vec![3, 0, 2], vec![0, 2, 1]),
            ]
        );
        assert_eq!(batched.single_calls, vec![(1, 3)]);
        assert_eq!(batched.fed, vec![7, 8, 9, 1, 2, 3, 0, 2, 1]);

        let mut serial = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 1,
            allow_batch: false,
            cancel_after_first_batch: None,
        };
        let got_serial = score_serial_rows(&mut serial, &req, &cancel, 4).unwrap();
        assert_eq!(got_batched, got_serial);

        let mut fallback = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: false,
            cancel_after_first_batch: None,
        };
        let got_fallback = score_serial_rows(&mut fallback, &req, &cancel, 4).unwrap();
        assert_eq!(got_fallback, got_serial);
        assert!(fallback.batched_calls.is_empty());
        assert_eq!(fallback.single_calls.len(), 7);

        let cancel_flag = std::sync::Arc::new(AtomicBool::new(false));
        let mut cancelled = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: true,
            cancel_after_first_batch: Some(std::sync::Arc::clone(&cancel_flag)),
        };
        let err = score_serial_rows(&mut cancelled, &req, &cancel_flag, 4).unwrap_err();
        assert!(format!("{err:?}").contains("cancelled"), "{err:?}");
        assert_eq!(cancelled.batched_calls.len(), 1);
        assert!(cancelled.single_calls.is_empty());

        let prompt_req = ScoreRequest {
            prompt: vec![7, 8, 9],
            continuation: vec![1, 2],
            top_n: 2,
            include_prompt_logprobs: true,
        };
        let mut p_batched = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: true,
            cancel_after_first_batch: None,
        };
        let got_p_batched = score_serial_rows(&mut p_batched, &prompt_req, &cancel, 4).unwrap();
        assert_eq!(
            p_batched.batched_calls,
            vec![(vec![7, 8, 9], vec![8, 9, 1])]
        );
        assert_eq!(p_batched.single_calls, vec![(1, 2)]);
        assert_eq!(p_batched.fed, vec![7, 8, 9, 1]);
        assert!(got_p_batched.prompt[0].is_none());
        assert_eq!(got_p_batched.prompt[1].as_ref().unwrap().position, 1);
        assert_eq!(got_p_batched.prompt[1].as_ref().unwrap().token, 8);
        assert_eq!(got_p_batched.prompt[2].as_ref().unwrap().position, 2);
        assert_eq!(got_p_batched.prompt[2].as_ref().unwrap().token, 9);
        assert_eq!(got_p_batched.continuation[0].position, 0);
        assert_eq!(got_p_batched.continuation[1].position, 1);

        let mut p_serial = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 1,
            allow_batch: false,
            cancel_after_first_batch: None,
        };
        let got_p_serial = score_serial_rows(&mut p_serial, &prompt_req, &cancel, 4).unwrap();
        assert_eq!(got_p_batched, got_p_serial);

        let prompt_only_req = ScoreRequest {
            prompt: vec![7, 8, 9],
            continuation: Vec::new(),
            top_n: 2,
            include_prompt_logprobs: true,
        };
        let mut p_only = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: true,
            cancel_after_first_batch: None,
        };
        let got_p_only = score_serial_rows(&mut p_only, &prompt_only_req, &cancel, 4).unwrap();
        assert_eq!(p_only.batched_calls, vec![(vec![7, 8], vec![8, 9])]);
        assert!(p_only.single_calls.is_empty());
        assert!(got_p_only.continuation.is_empty());
        assert!(got_p_only.nll.is_none());

        let one_prompt_req = ScoreRequest {
            prompt: vec![7],
            continuation: vec![1, 2],
            top_n: 2,
            include_prompt_logprobs: true,
        };
        let mut p_one = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: true,
            cancel_after_first_batch: None,
        };
        let got_p_one = score_serial_rows(&mut p_one, &one_prompt_req, &cancel, 4).unwrap();
        assert_eq!(p_one.batched_calls, vec![(vec![7, 1], vec![1, 2])]);
        assert_eq!(got_p_one.prompt, vec![None]);
        assert_eq!(got_p_one.continuation.len(), 2);

        let empty_both_req = ScoreRequest {
            prompt: vec![7],
            continuation: Vec::new(),
            top_n: 2,
            include_prompt_logprobs: true,
        };
        let mut p_empty = BatchStep {
            fed: Vec::new(),
            batched_calls: Vec::new(),
            single_calls: Vec::new(),
            batch_size: 3,
            allow_batch: true,
            cancel_after_first_batch: None,
        };
        let got_p_empty = score_serial_rows(&mut p_empty, &empty_both_req, &cancel, 4).unwrap();
        assert!(p_empty.batched_calls.is_empty());
        assert!(p_empty.single_calls.is_empty());
        assert!(p_empty.fed.is_empty());
        assert_eq!(got_p_empty.prompt, vec![None]);
        assert!(got_p_empty.continuation.is_empty());
    }

    #[test]
    fn compact_batch_scoring_property_matches_serial_and_rejects_contract_defects() {
        use crate::family::{
            executor::score_serial_rows,
            scoring::{CompactRow, ScoreOutput, ScoreRequest, score_row},
        };
        use std::sync::atomic::AtomicBool;

        #[derive(Clone, Copy)]
        enum Defect {
            None,
            WrongRowCountDrop,
            WrongRowCountExtra,
            SwapAdjacentRows,
            LeakFutureToken,
            DeclineLeaveStateUntouched,
        }

        // Independent stateful causal + recurrent reference stepper over a 6-token vocabulary.
        struct CausalRecurrentRefStep {
            history: Vec<u32>,
            recurrent_state: u64,
            batch_size: usize,
            defect: Defect,
            vocab: usize,
        }

        impl CausalRecurrentRefStep {
            fn new(batch_size: usize, defect: Defect) -> Self {
                Self {
                    history: Vec::new(),
                    recurrent_state: 0x9e37_79b9_7f4a_7c15,
                    batch_size,
                    defect,
                    vocab: 6,
                }
            }

            fn advance_state(state: u64, history_len: usize, token: u32) -> u64 {
                let mixed = state
                    .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                    .wrapping_add(u64::from(token) * 31 + history_len as u64 + 7);
                mixed ^ (mixed >> 29)
            }

            fn logits_for(
                state: u64,
                history: &[u32],
                vocab: usize,
                leak: Option<u32>,
            ) -> Vec<f32> {
                let last = history.last().copied().unwrap_or(0);
                (0..vocab)
                    .map(|tok| {
                        let base = (((state >> ((tok * 7) % 32)) ^ u64::from(last)) & 0xff) as f32;
                        let leak_bias = leak
                            .map_or(0.0, |future| if tok as u32 == future { 4.5 } else { -1.0 });
                        (base / 64.0) - 2.0 + leak_bias
                    })
                    .collect()
            }

            fn compact_from_logits(
                logits: &[f32],
                selected: u32,
                vocab: usize,
            ) -> Result<CompactRow, EngError> {
                let scored = score_row(0, logits, vocab, selected, 3)?;
                let mut sorted: Vec<(u32, f32)> = logits
                    .iter()
                    .take(vocab)
                    .enumerate()
                    .map(|(i, &v)| (i as u32, v))
                    .collect();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let argmax = sorted[0].0;
                let runner_up = sorted[1].0;
                let margin = f64::from(sorted[0].1 - sorted[1].1);
                let max_l = f64::from(sorted[0].1);
                let probs: Vec<f64> = logits
                    .iter()
                    .take(vocab)
                    .map(|&v| (f64::from(v) - max_l).exp())
                    .collect();
                let sum: f64 = probs.iter().sum();
                let entropy = -probs
                    .iter()
                    .map(|&p| {
                        let q = p / sum;
                        if q > 0.0 { q * q.ln() } else { 0.0 }
                    })
                    .sum::<f64>();
                Ok(CompactRow {
                    selected_logprob: scored.logprob,
                    entropy,
                    argmax,
                    runner_up,
                    margin,
                    top: scored.top_logprobs,
                })
            }

            fn expected_output(req: &ScoreRequest, vocab: usize) -> ScoreOutput {
                let mut ref_step = Self::new(1, Defect::None);
                score_serial_rows(&mut ref_step, req, &AtomicBool::new(false), vocab)
                    .expect("serial reference score")
            }
        }

        impl TokenStepper for CausalRecurrentRefStep {
            const OPERATION: &'static str = "causal_recurrent_ref";

            fn reset(&mut self) -> Result<(), EngError> {
                self.history.clear();
                self.recurrent_state = 0x9e37_79b9_7f4a_7c15;
                Ok(())
            }
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.history.push(token);
                self.recurrent_state =
                    Self::advance_state(self.recurrent_state, self.history.len(), token);
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                self.feed(token)?;
                Ok(Self::logits_for(
                    self.recurrent_state,
                    &self.history,
                    self.vocab,
                    None,
                ))
            }
            fn supports_compact_scoring(&self) -> bool {
                true
            }
            fn compact_batch_size(&self) -> usize {
                self.batch_size
            }
            fn compact_row(
                &mut self,
                token: u32,
                selected: u32,
                sampler_vocab: usize,
            ) -> Result<Option<CompactRow>, EngError> {
                let logits = self.logits(token)?;
                Self::compact_from_logits(&logits, selected, sampler_vocab).map(Some)
            }
            fn compact_rows_batch(
                &mut self,
                inputs: &[u32],
                selected: &[u32],
                sampler_vocab: usize,
            ) -> Result<Option<Vec<CompactRow>>, EngError> {
                assert_eq!(inputs.len(), selected.len(), "pre-call length contract");
                if matches!(self.defect, Defect::DeclineLeaveStateUntouched) {
                    return Ok(None);
                }
                let mut rows = Vec::with_capacity(inputs.len());
                for (i, (&input, &sel)) in inputs.iter().zip(selected.iter()).enumerate() {
                    self.feed(input)?;
                    let leak = if matches!(self.defect, Defect::LeakFutureToken) {
                        inputs.get(i + 1).copied()
                    } else {
                        None
                    };
                    let logits =
                        Self::logits_for(self.recurrent_state, &self.history, self.vocab, leak);
                    rows.push(Self::compact_from_logits(&logits, sel, sampler_vocab)?);
                }
                match self.defect {
                    Defect::WrongRowCountDrop if !rows.is_empty() => {
                        rows.pop();
                    }
                    Defect::WrongRowCountExtra => {
                        rows.push(rows[0].clone());
                    }
                    Defect::SwapAdjacentRows if rows.len() >= 2 => {
                        rows.swap(0, 1);
                    }
                    _ => {}
                }
                Ok(Some(rows))
            }
            fn fed(&self) -> usize {
                self.history.len()
            }
        }

        // Property campaign: randomized prompts/continuations (including partial tails and len=1)
        // match serial compact_row and full-row host logits bit-for-bit.
        let started = crate::property::report::started();
        let seed = crate::property::report::seed_for("family.compact_batch_parity");
        let mut rng = seed;
        let mut next = || -> u32 {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % 6) as u32
        };
        let mut digest = crate::property::digest::SequenceDigest::new();
        let mut cases = 0u32;
        let mut total_rows = 0u64;
        for batch_size in [1usize, 2, 3, 4, 8] {
            for cont_len in [1usize, 2, 3, 4, 5, 7, 11, 15] {
                let prompt_len = ((next() as usize) % 4) + 1;
                let prompt: Vec<u32> = (0..prompt_len).map(|_| next()).collect();
                let continuation: Vec<u32> = (0..cont_len).map(|_| next()).collect();
                let req = ScoreRequest {
                    prompt,
                    continuation,
                    top_n: 3,
                    include_prompt_logprobs: false,
                };
                digest.add(&(batch_size, &req.prompt, &req.continuation));

                let mut batched = CausalRecurrentRefStep::new(batch_size, Defect::None);
                let got = score_serial_rows(&mut batched, &req, &AtomicBool::new(false), 6)
                    .expect("batched score");
                let expected_serial = CausalRecurrentRefStep::expected_output(&req, 6);
                assert_eq!(
                    got, expected_serial,
                    "batch_size={batch_size} cont_len={cont_len}"
                );

                // Compare against full-row logits path (compact disabled via top_n > 5? No, direct ref)
                let mut full_ref = CausalRecurrentRefStep::new(1, Defect::None);
                let full_req = ScoreRequest {
                    top_n: 6,
                    ..req.clone()
                };
                let got_full =
                    score_serial_rows(&mut full_ref, &full_req, &AtomicBool::new(false), 6)
                        .expect("full logits ref");
                assert!((got.nll.unwrap() - got_full.nll.unwrap()).abs() < 1e-12);
                for (a, b) in got.continuation.iter().zip(got_full.continuation.iter()) {
                    assert_eq!(a.token, b.token);
                    assert!((a.logprob - b.logprob).abs() < 1e-12);
                    assert_eq!(a.top_logprobs, b.top_logprobs[..3]);
                }
                cases += 1;
                total_rows += cont_len as u64;
            }
        }
        let mut run = crate::property::report::PropertyRun::new(
            "family.compact_batch_parity",
            seed,
            cases,
            started.elapsed(),
            vec![("scored_rows", total_rows)],
        );
        run.sequence_digest = digest.finish();
        run.finish();

        // Negative controls (§6): every batching contract violation must be detected.
        let neg_req = ScoreRequest {
            prompt: vec![1, 2],
            continuation: vec![0, 3, 5, 2, 4],
            top_n: 3,
            include_prompt_logprobs: false,
        };
        let baseline = CausalRecurrentRefStep::expected_output(&neg_req, 6);

        for defect in [Defect::WrongRowCountDrop, Defect::WrongRowCountExtra] {
            let mut bad = CausalRecurrentRefStep::new(3, defect);
            let err = score_serial_rows(&mut bad, &neg_req, &AtomicBool::new(false), 6)
                .expect_err("wrong row count must be rejected");
            assert!(format!("{err:?}").contains("mismatch"), "{err:?}");
        }

        let mut swapped = CausalRecurrentRefStep::new(3, Defect::SwapAdjacentRows);
        let got_swapped = score_serial_rows(&mut swapped, &neg_req, &AtomicBool::new(false), 6)
            .expect("returns mismatched rows");
        assert_ne!(
            got_swapped, baseline,
            "reordered rows must break reference parity"
        );

        let mut leaky = CausalRecurrentRefStep::new(3, Defect::LeakFutureToken);
        let got_leaky = score_serial_rows(&mut leaky, &neg_req, &AtomicBool::new(false), 6)
            .expect("returns leaky rows");
        assert_ne!(
            got_leaky, baseline,
            "broken causal mask must break reference parity"
        );

        let mut decline = CausalRecurrentRefStep::new(4, Defect::DeclineLeaveStateUntouched);
        let got_decline = score_serial_rows(&mut decline, &neg_req, &AtomicBool::new(false), 6)
            .expect("declining batch must fall back cleanly to compact_row");
        assert_eq!(
            got_decline, baseline,
            "serial fallback must match pre-batch output"
        );
    }

    #[test]
    fn serial_score_session_runs_boundary_on_error_and_checks_cancel_before_prompt() {
        struct BudgetFailStep {
            fed: Vec<u32>,
            budget: Option<(usize, Option<u32>)>,
            fail_logits: bool,
        }
        impl TokenStepper for BudgetFailStep {
            const OPERATION: &'static str = "test_serial_score";

            fn reset(&mut self) -> Result<(), EngError> {
                self.fed.clear();
                Ok(())
            }
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.fed.push(token);
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                if self.fail_logits {
                    return Err(EngError::Backend {
                        operation: Self::OPERATION,
                        message: "synthetic stepper failure".into(),
                    });
                }
                self.fed.push(token);
                Ok(vec![0.0, 1.0, 2.0])
            }
            fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
                self.budget = Some((prompt_tokens, completion_limit));
            }
            fn fed(&self) -> usize {
                self.fed.len()
            }
        }
        struct BorrowedStep<'a>(&'a mut BudgetFailStep);
        impl TokenStepper for BorrowedStep<'_> {
            const OPERATION: &'static str = "test_serial_score";

            fn reset(&mut self) -> Result<(), EngError> {
                self.0.reset()
            }
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.0.feed(token)
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                self.0.logits(token)
            }
            fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
                self.0.set_request_budget(prompt_tokens, completion_limit);
            }
            fn fed(&self) -> usize {
                self.0.fed()
            }
        }
        struct BoundarySpy {
            step: BudgetFailStep,
            boundaries: usize,
        }
        impl ExecutorOps for BoundarySpy {
            type Session = DecodeSession;
            fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
                crate::family::session::check_prompt(prompt_tokens, 8)
            }
            fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
                st.history()
            }
            fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
                st.reset(&mut self.step)
            }
            fn prefill(&mut self, _st: &mut Self::Session, _toks: &[u32]) -> Result<(), EngError> {
                Ok(())
            }
            fn decode(
                &mut self,
                _st: &mut Self::Session,
                _generation: &mut GenerationState,
            ) -> Result<DecodeBatch, EngError> {
                Err(EngError::BadRequest("unused".into()))
            }
            fn boundary(&mut self, _st: &mut Self::Session) {
                self.boundaries += 1;
            }
            impl_serial_score!(DecodeSession, |this, _st| (BorrowedStep(&mut this.step), 3));
        }

        let mut exec = BoundarySpy {
            step: BudgetFailStep {
                fed: Vec::new(),
                budget: None,
                fail_logits: false,
            },
            boundaries: 0,
        };
        let mut session = DecodeSession::default();
        assert!(exec.supports_score());

        // Success path sets budget and runs boundary once.
        let ok = exec
            .score(
                &mut session,
                &score_request(vec![0, 1], vec![2], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("score ok");
        assert_eq!(ok.continuation_tokens, 1);
        assert_eq!(exec.step.budget, Some((3, Some(1))));
        assert_eq!(exec.boundaries, 1);

        // Pre-prompt cancellation refuses before feeding any prompt token and still runs boundary.
        exec.step.budget = None;
        let cancel_err = exec
            .score(
                &mut session,
                &score_request(vec![0, 1], vec![2], false),
                &std::sync::atomic::AtomicBool::new(true),
            )
            .unwrap_err();
        assert!(
            format!("{cancel_err:?}").contains("cancelled"),
            "{cancel_err:?}"
        );
        assert!(
            exec.step.fed.is_empty(),
            "pre-prompt cancel must feed zero tokens"
        );
        assert_eq!(exec.boundaries, 2);

        // Stepper error still invokes boundary() so transient caches cannot leak.
        exec.step.fail_logits = true;
        let step_err = exec
            .score(
                &mut session,
                &score_request(vec![0], vec![1], false),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap_err();
        assert!(
            format!("{step_err:?}").contains("synthetic stepper failure"),
            "{step_err:?}"
        );
        assert_eq!(exec.boundaries, 3);
    }

    #[test]
    fn serial_and_speculative_executors_delegate_enforces_output_constraints() {
        use crate::family::speculate::driver::{RepeatDrafter, Speculator, WindowModel};
        use crate::family::speculate::window::Commit;

        struct CapabilityStepper {
            enforces: bool,
        }

        impl TokenStepper for CapabilityStepper {
            const OPERATION: &'static str = "cap_stepper";
            fn enforces_output_constraints(&self) -> bool {
                self.enforces
            }
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                Ok(vec![0.0; 4])
            }
            fn fed(&self) -> usize {
                0
            }
            fn reset(&mut self) -> super::Result<()> {
                Ok(())
            }
        }

        impl WindowModel for CapabilityStepper {
            fn run_window(&mut self, _inputs: &[u32]) -> super::Result<()> {
                Ok(())
            }
            fn draw(
                &mut self,
                _row: usize,
                _sampler: &mut Sampler,
                _vocab: usize,
            ) -> super::Result<u32> {
                Ok(0)
            }
            fn commit_window(&mut self, _commit: &Commit) -> super::Result<()> {
                Ok(())
            }
        }

        for expected in [false, true] {
            let serial =
                SerialDecode::new(CapabilityStepper { enforces: expected }, vec![0], 4, 32);
            assert_eq!(serial.enforces_output_constraints(), expected);

            let spec = super::SpeculativeDecode::new(
                CapabilityStepper { enforces: expected },
                Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 2),
                vec![0],
                4,
                32,
            );
            assert_eq!(spec.enforces_output_constraints(), expected);
        }
    }

    #[test]
    fn score_serial_session_reuses_and_saves_prefix_with_exact_parity() {
        use crate::family::session::Kept;
        use std::sync::atomic::AtomicBool;

        struct HistoryStepper {
            history: Vec<u32>,
            fed_calls: Vec<u32>,
            cancel_after: Option<(usize, std::sync::Arc<AtomicBool>)>,
        }

        impl HistoryStepper {
            fn new() -> Self {
                Self {
                    history: Vec::new(),
                    fed_calls: Vec::new(),
                    cancel_after: None,
                }
            }

            fn row_for(&self) -> Vec<f32> {
                let mut h = 0.25f32;
                for (i, &t) in self.history.iter().enumerate() {
                    h = (h * 1.37 + (t as f32 + 1.0) * ((i + 1) as f32) * 0.19) % 3.5;
                }
                vec![h, -0.5 * h + 0.7, 0.3 * h - 0.4, 0.1 * h + 0.2]
            }
        }

        impl TokenStepper for HistoryStepper {
            const OPERATION: &'static str = "history_score_prefix";

            fn feed(&mut self, token: u32) -> super::Result<()> {
                self.history.push(token);
                self.fed_calls.push(token);
                if let Some((limit, flag)) = &self.cancel_after
                    && self.fed_calls.len() >= *limit
                {
                    flag.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                Ok(())
            }

            fn logits(&mut self, token: u32) -> super::Result<Vec<f32>> {
                self.feed(token)?;
                Ok(self.row_for())
            }

            fn fed(&self) -> usize {
                self.history.len()
            }

            fn reset(&mut self) -> super::Result<()> {
                self.history.clear();
                Ok(())
            }

            fn kept_bytes(&self) -> Option<u64> {
                Some((self.history.len() * 4).max(4) as u64)
            }

            fn keep(&mut self) -> super::Result<Kept> {
                let bytes: Vec<u8> = self.history.iter().flat_map(|t| t.to_le_bytes()).collect();
                Ok(Kept {
                    rows: self.history.len(),
                    parts: vec![bytes],
                })
            }

            fn put_back(&mut self, kept: &Kept) -> super::Result<()> {
                let toks: Vec<u32> = kept
                    .parts
                    .first()
                    .map(|p| {
                        p.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| u32::from_le_bytes(*c))
                            .collect()
                    })
                    .unwrap_or_default();
                assert_eq!(toks.len(), kept.rows);
                self.history = toks;
                Ok(())
            }
        }

        let prompt = vec![0u32, 1, 2, 3, 0];
        let cont_a = vec![1u32, 2, 3];
        let cont_b = vec![3u32, 0, 1];
        let cancel = AtomicBool::new(false);

        // Uninterrupted reference (prefix reuse off).
        let mut ref_exec = SerialDecode::new(HistoryStepper::new(), vec![3], 4, 32);
        let mut ref_st = DecodeSession::default();
        let ref_a = ref_exec
            .score(
                &mut ref_st,
                &score_request(prompt.clone(), cont_a.clone(), false),
                &cancel,
            )
            .unwrap();
        let ref_b = ref_exec
            .score(
                &mut ref_st,
                &score_request(prompt.clone(), cont_b.clone(), false),
                &cancel,
            )
            .unwrap();
        assert_eq!(ref_a.reused_tokens, 0);
        assert_eq!(ref_b.reused_tokens, 0);

        // Prefix-reuse-enabled executor: first call misses and caches prompt[..4]; second call
        // restores all 4 prefix tokens with zero prefix feed calls and bit-exact scores.
        let mut exec = SerialDecode::new(HistoryStepper::new(), vec![3], 4, 32).with_reuse(
            2,
            None,
            |_| Ok(()),
        );
        let mut st = DecodeSession::default();
        let out_a = exec
            .score(
                &mut st,
                &score_request(prompt.clone(), cont_a.clone(), false),
                &cancel,
            )
            .unwrap();
        assert_eq!(out_a.reused_tokens, 0);
        assert_eq!(out_a.continuation, ref_a.continuation);
        assert_eq!(out_a.nll, ref_a.nll);

        exec.step.fed_calls.clear();
        let out_b = exec
            .score(
                &mut st,
                &score_request(prompt.clone(), cont_b.clone(), false),
                &cancel,
            )
            .unwrap();
        assert_eq!(out_b.reused_tokens, prompt.len() - 1);
        assert_eq!(out_b.continuation, ref_b.continuation);
        assert_eq!(out_b.nll, ref_b.nll);
        // Saved prefix holds prompt[..3] in KV state + prompt[3] pending; restore skips prompt[..3]
        // and feeds only the pending boundary token prompt[3], final prompt[4], and continuation[:-1].
        assert_eq!(
            exec.step.fed_calls,
            vec![prompt[3], prompt[4], cont_b[0], cont_b[1]]
        );

        // Fresh RAM-only executor (no prior aligned call, no disk tier) with unaligned prompt
        // length (prefix_len=5, piece=2 -> lattice save_at=4) must save on call 1 and restore
        // all 4 lattice tokens on call 2 with bit-exact parity.
        let unaligned_prompt = vec![0u32, 1, 2, 3, 2, 1];
        let ref_u = ref_exec
            .score(
                &mut ref_st,
                &score_request(unaligned_prompt.clone(), cont_b.clone(), false),
                &cancel,
            )
            .unwrap();
        let mut fresh_unaligned = SerialDecode::new(HistoryStepper::new(), vec![3], 4, 32)
            .with_reuse(2, None, |_| Ok(()));
        let mut fresh_st = DecodeSession::default();
        let out_u1 = fresh_unaligned
            .score(
                &mut fresh_st,
                &score_request(unaligned_prompt.clone(), cont_b.clone(), false),
                &cancel,
            )
            .unwrap();
        assert_eq!(out_u1.reused_tokens, 0);
        assert_eq!(out_u1.continuation, ref_u.continuation);
        assert_eq!(out_u1.nll, ref_u.nll);
        assert_eq!(
            fresh_unaligned
                .reuse
                .as_ref()
                .map(|r| r.store.entries_len() + r.store.roots_len())
                .unwrap_or(0),
            1,
            "fresh RAM-only unaligned prompt must still save its lattice-aligned prefix"
        );
        fresh_unaligned.step.fed_calls.clear();
        let out_u2 = fresh_unaligned
            .score(
                &mut fresh_st,
                &score_request(unaligned_prompt.clone(), cont_b.clone(), false),
                &cancel,
            )
            .unwrap();
        assert_eq!(out_u2.reused_tokens, 4);
        assert_eq!(out_u2.continuation, ref_u.continuation);
        assert_eq!(out_u2.nll, ref_u.nll);
        assert_eq!(
            fresh_unaligned.step.fed_calls,
            vec![
                unaligned_prompt[3],
                unaligned_prompt[4],
                unaligned_prompt[5],
                cont_b[0],
                cont_b[1]
            ]
        );

        // Compact scoring path (`top_n == 0` with `supports_compact_scoring() == true`) must also
        // restore and save prefixes with bit-exact continuation parity.
        struct CompactHistoryStepper(HistoryStepper);
        impl TokenStepper for CompactHistoryStepper {
            const OPERATION: &'static str = "compact_history_score_prefix";
            fn feed(&mut self, token: u32) -> super::Result<()> {
                self.0.feed(token)
            }
            fn logits(&mut self, token: u32) -> super::Result<Vec<f32>> {
                self.0.logits(token)
            }
            fn supports_compact_scoring(&self) -> bool {
                true
            }
            fn compact_row(
                &mut self,
                token: u32,
                selected: u32,
                sampler_vocab: usize,
            ) -> super::Result<Option<crate::family::scoring::CompactRow>> {
                let logits = self.0.logits(token)?;
                let scored =
                    crate::family::scoring::score_row(0, &logits, sampler_vocab, selected, 2)?;
                Ok(Some(crate::family::scoring::CompactRow {
                    selected_logprob: scored.logprob,
                    entropy: scored.entropy,
                    argmax: scored.argmax,
                    runner_up: scored.runner_up,
                    margin: scored.margin,
                    top: scored.top_logprobs,
                }))
            }
            fn fed(&self) -> usize {
                self.0.fed()
            }
            fn reset(&mut self) -> super::Result<()> {
                self.0.reset()
            }
            fn kept_bytes(&self) -> Option<u64> {
                self.0.kept_bytes()
            }
            fn keep(&mut self) -> super::Result<Kept> {
                self.0.keep()
            }
            fn put_back(&mut self, kept: &Kept) -> super::Result<()> {
                self.0.put_back(kept)
            }
        }
        let compact_req = crate::family::scoring::ScoreRequest {
            prompt: prompt.clone(),
            continuation: cont_b.clone(),
            top_n: 0,
            include_prompt_logprobs: false,
        };
        let mut ref_compact =
            SerialDecode::new(CompactHistoryStepper(HistoryStepper::new()), vec![3], 4, 32);
        let mut ref_cst = DecodeSession::default();
        let ref_c = ref_compact
            .score(&mut ref_cst, &compact_req, &cancel)
            .unwrap();
        let mut compact_exec =
            SerialDecode::new(CompactHistoryStepper(HistoryStepper::new()), vec![3], 4, 32)
                .with_reuse(2, None, |_| Ok(()));
        let mut cst = DecodeSession::default();
        let out_c1 = compact_exec.score(&mut cst, &compact_req, &cancel).unwrap();
        assert_eq!(out_c1.reused_tokens, 0);
        assert_eq!(out_c1.continuation, ref_c.continuation);
        let out_c2 = compact_exec.score(&mut cst, &compact_req, &cancel).unwrap();
        assert_eq!(out_c2.reused_tokens, 4);
        assert_eq!(out_c2.continuation, ref_c.continuation);
        assert_eq!(out_c2.nll, ref_c.nll);

        // include_prompt_logprobs must bypass prefix restore so every prompt position is scored.
        let out_prompt = exec
            .score(
                &mut st,
                &score_request(prompt.clone(), cont_a.clone(), true),
                &cancel,
            )
            .unwrap();
        assert_eq!(out_prompt.reused_tokens, 0);
        assert!(out_prompt.prompt[0].is_none());
        assert!(out_prompt.prompt[1..].iter().all(Option::is_some));

        // Mid-prefill cancellation must abort without caching an incomplete prefix.
        let mut cancel_exec =
            SerialDecode::new(HistoryStepper::new(), vec![3], 4, 512)
                .with_reuse(64, None, |_| Ok(()));
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        cancel_exec.step.cancel_after = Some((1, std::sync::Arc::clone(&flag)));
        let mut cancel_st = DecodeSession::default();
        let long_prompt: Vec<u32> = (0..350).map(|i| (i % 4) as u32).collect();
        let err = cancel_exec
            .score(
                &mut cancel_st,
                &score_request(long_prompt, vec![1], false),
                &flag,
            )
            .unwrap_err();
        assert!(format!("{err:?}").contains("cancelled"), "{err:?}");
        assert_eq!(
            cancel_exec.prefix_report().map(|r| r.entries).unwrap_or(0),
            0,
            "cancelled prefix prefill must not save partial state"
        );
    }

    #[test]
    fn score_serial_session_aligns_fed_prefix_to_prefill_piece_without_lone_tail_rows() {
        use crate::sched::job::{PrefixHit, PrefixReport};
        use std::collections::BTreeMap;
        use std::sync::atomic::AtomicBool;

        struct ChunkedExec {
            piece: usize,
            fed_align: usize,
            reuse: bool,
            vocab: usize,
            fed_chunks: Vec<Vec<u32>>,
            stored: BTreeMap<Vec<u32>, (u32, usize)>,
            restored_hit: PrefixHit,
        }

        impl ChunkedExec {
            fn new(piece: usize, fed_align: usize, reuse: bool) -> Self {
                Self {
                    piece,
                    fed_align,
                    reuse,
                    vocab: 4,
                    fed_chunks: Vec::new(),
                    stored: BTreeMap::new(),
                    restored_hit: PrefixHit::Miss,
                }
            }

            fn row_logits(history: &[u32], token: u32, vocab: usize) -> Vec<f32> {
                let sum: f32 = history
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| ((i + 1) as f32) * 0.13 * (t as f32 + 1.0))
                    .sum();
                let seed = sum + (token as f32 + 1.0) * 0.41;
                (0..vocab)
                    .map(|v| (seed * (v as f32 + 1.0)).sin())
                    .collect()
            }
        }

        struct ChunkedSession {
            core: DecodeSession,
            fed: usize,
            fed_history: Vec<u32>,
        }

        struct ChunkedStepper<'a> {
            exec: &'a mut ChunkedExec,
            fed: &'a mut usize,
            fed_history: &'a mut Vec<u32>,
        }

        impl TokenStepper for ChunkedStepper<'_> {
            const OPERATION: &'static str = "chunked_score_prefix";

            fn feed(&mut self, token: u32) -> super::Result<()> {
                self.feed_rows(&[token])
            }

            fn feed_rows(&mut self, tokens: &[u32]) -> super::Result<()> {
                for chunk in tokens.chunks(self.exec.piece) {
                    self.exec.fed_chunks.push(chunk.to_vec());
                    *self.fed += chunk.len();
                    self.fed_history.extend_from_slice(chunk);
                }
                Ok(())
            }

            fn logits(&mut self, token: u32) -> super::Result<Vec<f32>> {
                self.feed(token)?;
                Ok(ChunkedExec::row_logits(
                    self.fed_history,
                    token,
                    self.exec.vocab,
                ))
            }

            fn fed(&self) -> usize {
                *self.fed
            }

            fn reset(&mut self) -> super::Result<()> {
                *self.fed = 0;
                self.fed_history.clear();
                Ok(())
            }
        }

        impl ExecutorOps for ChunkedExec {
            type Session = ChunkedSession;

            fn check_prompt(&self, _prompt_tokens: usize) -> super::Result<()> {
                Ok(())
            }

            fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
                st.core.history()
            }

            fn reset(&mut self, st: &mut Self::Session) -> super::Result<()> {
                self.restored_hit = PrefixHit::Miss;
                st.fed = 0;
                st.fed_history.clear();
                st.core.reset(&mut ChunkedStepper {
                    exec: self,
                    fed: &mut st.fed,
                    fed_history: &mut st.fed_history,
                })
            }

            fn prefill_piece(&self) -> Option<usize> {
                Some(self.piece)
            }

            fn score_prefix_fed_align(&self) -> Option<usize> {
                Some(self.fed_align)
            }

            fn prefix_limits(&self) -> StoreLimits {
                StoreLimits {
                    roots: usize::from(self.reuse),
                    entries: usize::from(self.reuse),
                }
            }

            fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> super::Result<()> {
                st.core.prefill(
                    &mut ChunkedStepper {
                        exec: self,
                        fed: &mut st.fed,
                        fed_history: &mut st.fed_history,
                    },
                    toks,
                    512,
                )
            }

            fn boundary(&mut self, _st: &mut Self::Session) {}

            fn decode(
                &mut self,
                _st: &mut Self::Session,
                _generation: &mut GenerationState,
            ) -> super::Result<DecodeBatch> {
                unreachable!()
            }

            fn save_prefix(
                &mut self,
                st: &Self::Session,
                key: &[u32],
                _kind: SaveKind,
            ) -> super::Result<bool> {
                let pending = st.core.history().last().copied().expect("pending");
                assert_eq!(st.fed + 1, key.len());
                assert_eq!(st.fed % self.fed_align, 0);
                self.stored.insert(key.to_vec(), (pending, st.fed));
                Ok(true)
            }

            fn restore_prefix_under(
                &mut self,
                st: &mut Self::Session,
                prompt: &[u32],
                tip: usize,
            ) -> super::Result<usize> {
                if let Some((key, &(pending, fed))) = self
                    .stored
                    .iter()
                    .rfind(|(k, _)| k.len() < tip && prompt.starts_with(k))
                {
                    st.fed = fed;
                    st.fed_history = prompt[..fed].to_vec();
                    let _ = pending;
                    st.core.apply_restored_prefix(key);
                    self.restored_hit = PrefixHit::Tip;
                    return Ok(key.len());
                }
                self.restored_hit = PrefixHit::Miss;
                Ok(0)
            }

            fn prefix_report(&self) -> Option<PrefixReport> {
                self.reuse.then_some(PrefixReport {
                    entries: u32::try_from(self.stored.len()).unwrap_or(u32::MAX),
                    bytes: 0,
                    hit: self.restored_hit,
                    uncached_shared: 0,
                    shadow: None,
                    restore_drops: 0,
                    evictions: 0,
                    save_side: crate::family::session::SaveSideTotals::default(),
                    tier: crate::sched::job::PrefixTier::default(),
                })
            }

            fn supports_score(&self) -> bool {
                true
            }

            fn score(
                &mut self,
                st: &mut Self::Session,
                request: &crate::family::scoring::ScoreRequest,
                cancel: &AtomicBool,
            ) -> super::Result<crate::family::scoring::ScoreOutput> {
                super::score_serial_session(self, st, request, cancel, |this, st, req, cancel| {
                    let vocab = this.vocab;
                    let mut step = ChunkedStepper {
                        exec: this,
                        fed: &mut st.fed,
                        fed_history: &mut st.fed_history,
                    };
                    super::score_serial_rows(&mut step, req, cancel, vocab)
                })
            }
        }

        let cancel = AtomicBool::new(false);
        let run_case = |prompt: Vec<u32>, cont: Vec<u32>| {
            let mut ref_exec = ChunkedExec::new(4, 8, false);
            let mut ref_st = ChunkedSession {
                core: DecodeSession::default(),
                fed: 0,
                fed_history: Vec::new(),
            };
            let out_ref = ref_exec
                .score(
                    &mut ref_st,
                    &score_request(prompt.clone(), cont.clone(), false),
                    &cancel,
                )
                .unwrap();

            let mut reuse_exec = ChunkedExec::new(4, 8, true);
            let mut reuse_st = ChunkedSession {
                core: DecodeSession::default(),
                fed: 0,
                fed_history: Vec::new(),
            };
            let out_miss = reuse_exec
                .score(
                    &mut reuse_st,
                    &score_request(prompt.clone(), cont.clone(), false),
                    &cancel,
                )
                .unwrap();
            assert_eq!(out_miss.reused_tokens, 0);
            assert_eq!(
                reuse_exec.fed_chunks,
                ref_exec.fed_chunks,
                "cold miss chunk sequence must match uninterrupted baseline exactly (prompt_len={})",
                prompt.len()
            );
            assert_eq!(out_miss.continuation, out_ref.continuation);
            assert_eq!(out_miss.nll, out_ref.nll);

            reuse_exec.fed_chunks.clear();
            let out_hit = reuse_exec
                .score(
                    &mut reuse_st,
                    &score_request(prompt.clone(), cont, false),
                    &cancel,
                )
                .unwrap();
            assert_eq!(out_hit.continuation, out_ref.continuation);
            assert_eq!(out_hit.nll, out_ref.nll);
            (
                out_miss,
                out_hit,
                ref_exec.fed_chunks,
                reuse_exec.fed_chunks,
            )
        };

        // 1. Exact block multiple prefix (`prompt.len() == 17`, `prefix_len == 16`, `piece == 4`,
        //    `fed_align == 8`): saves `fed = 8` (`key.len() = 9`), zero lone tail rows in miss or hit!
        let p16: Vec<u32> = (0..17).map(|i| (i % 4) as u32).collect();
        let (miss16, hit16, ref_chunks16, hit_chunks16) = run_case(p16, vec![1, 2, 3]);
        assert!(miss16.continuation.len() == 3);
        assert_eq!(
            ref_chunks16.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![4, 4, 4, 4, 1, 1, 1]
        );
        assert_eq!(hit16.reused_tokens, 9);
        assert_eq!(
            hit_chunks16.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![4, 4, 1, 1, 1]
        );

        // 2. Unaligned prompt (`prefix_len == 19`) and exact `+1` prompt (`prefix_len == 17`)
        //    and short prompt (`prefix_len == 6 < fed_align == 8`).
        let (_, hit19, _, hit_chunks19) =
            run_case((0..20).map(|i| (i % 4) as u32).collect(), vec![2, 1]);
        assert_eq!(hit19.reused_tokens, 17);
        assert_eq!(
            hit_chunks19.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![3, 1, 1]
        );

        let (_, hit17, _, hit_chunks17) =
            run_case((0..18).map(|i| (i % 4) as u32).collect(), vec![2, 1]);
        assert_eq!(hit17.reused_tokens, 17);
        assert_eq!(
            hit_chunks17.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![1, 1, 1]
        );

        let (_, hit6, ref_chunks6, hit_chunks6) =
            run_case((0..7).map(|i| (i % 4) as u32).collect(), vec![2, 1]);
        assert_eq!(hit6.reused_tokens, 0);
        assert_eq!(hit_chunks6, ref_chunks6);

        // 3. `SerialDecode`-style lattice alignment (`align = 64, piece = 64, score_prefix_fed_align = None`)
        //    with `save_at = 192 > piece = 64`: empty session must feed exact `piece` chunks (not `piece + 1`).
        assert_eq!(super::lcm_usize(64, 128), 128);
        let req200 = score_request((0..201).map(|i| (i % 7) as u32).collect(), vec![1], false);
        assert_eq!(
            super::score_prefix_save_at(200, 64, None),
            192,
            "lattice align > 1 keeps multiple-of-align save boundary"
        );
        let mut seen = Vec::new();
        struct LatticeCapture<'a>(&'a mut Vec<usize>);
        impl ExecutorOps for LatticeCapture<'_> {
            type Session = Vec<u32>;
            fn check_prompt(&self, _: usize) -> super::Result<()> {
                Ok(())
            }
            fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
                st
            }
            fn reset(&mut self, st: &mut Self::Session) -> super::Result<()> {
                st.clear();
                Ok(())
            }
            fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> super::Result<()> {
                self.0.push(toks.len());
                st.extend_from_slice(toks);
                Ok(())
            }
            fn boundary(&mut self, _: &mut Self::Session) {}
            fn decode(
                &mut self,
                _: &mut Self::Session,
                _: &mut GenerationState,
            ) -> super::Result<DecodeBatch> {
                unreachable!()
            }
            fn prefill_piece(&self) -> Option<usize> {
                Some(64)
            }
            fn prefix_lattice_piece(&self) -> Option<usize> {
                Some(64)
            }
            fn prefix_limits(&self) -> StoreLimits {
                StoreLimits {
                    roots: 1,
                    entries: 1,
                }
            }
            fn save_prefix(
                &mut self,
                st: &Self::Session,
                key: &[u32],
                _: SaveKind,
            ) -> super::Result<bool> {
                assert_eq!(st.len(), key.len());
                assert_eq!(st.len() % 64, 0, "lattice save must stay aligned");
                Ok(true)
            }
            fn restore_prefix_under(
                &mut self,
                _: &mut Self::Session,
                _: &[u32],
                _: usize,
            ) -> super::Result<usize> {
                Ok(0)
            }
        }
        let mut cap_exec = LatticeCapture(&mut seen);
        let mut cap_st = Vec::new();
        let _ = super::score_serial_session(
            &mut cap_exec,
            &mut cap_st,
            &req200,
            &cancel,
            |_, _, r, _| {
                crate::family::scoring::ScoreOutput::from_records(
                    r.prompt.len(),
                    r.continuation.len(),
                    vec![None; r.prompt.len()],
                    Vec::new(),
                )
            },
        )
        .unwrap();
        assert_eq!(seen, vec![64, 64, 64, 9]);
    }

    #[test]
    fn score_serial_session_honors_reset_for_request_after_emit_prefix_report_and_semantic_anchors()
    {
        use crate::family::session_park::AnchorKind;
        use crate::sched::job::{PrefixHit, PrefixReport};
        use std::sync::atomic::AtomicBool;

        struct ContractExec {
            semantic: bool,
            has_disk: bool,
            events: Vec<String>,
            saved_key: Option<Vec<u32>>,
            report: PrefixReport,
        }

        impl ContractExec {
            fn new(semantic: bool, has_disk: bool) -> Self {
                Self {
                    semantic,
                    has_disk,
                    events: Vec::new(),
                    saved_key: None,
                    report: PrefixReport {
                        entries: 0,
                        bytes: 0,
                        hit: PrefixHit::Miss,
                        uncached_shared: 0,
                        shadow: None,
                        restore_drops: 0,
                        evictions: 0,
                        save_side: crate::family::session::SaveSideTotals::default(),
                        tier: crate::sched::job::PrefixTier::default(),
                    },
                }
            }
        }

        impl ExecutorOps for ContractExec {
            type Session = DecodeSession;
            fn check_prompt(&self, _prompt_tokens: usize) -> super::Result<()> {
                Ok(())
            }
            fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
                st.history()
            }
            fn reset(&mut self, _st: &mut Self::Session) -> super::Result<()> {
                self.events.push("reset".into());
                self.report.hit = PrefixHit::Miss;
                Ok(())
            }
            fn reset_for_request(
                &mut self,
                _st: &mut Self::Session,
                prompt_tokens: usize,
                completion_limit: Option<u32>,
                has_prefix_boundary: bool,
            ) -> super::Result<()> {
                self.events.push(format!(
                    "reset_for_request:{prompt_tokens}:{completion_limit:?}:{has_prefix_boundary}"
                ));
                Ok(())
            }
            fn prefill(&mut self, _st: &mut Self::Session, toks: &[u32]) -> super::Result<()> {
                self.events.push(format!("prefill:{}", toks.len()));
                Ok(())
            }
            fn decode(
                &mut self,
                _st: &mut Self::Session,
                _generation: &mut GenerationState,
            ) -> super::Result<DecodeBatch> {
                unreachable!()
            }
            fn after_emit(&mut self) -> super::Result<()> {
                self.events.push("after_emit".into());
                Ok(())
            }
            fn boundary(&mut self, _st: &mut Self::Session) {
                self.events.push("boundary".into());
            }
            fn prefix_limits(&self) -> StoreLimits {
                StoreLimits {
                    roots: 1,
                    entries: usize::from(!self.semantic),
                }
            }
            fn semantic_anchors_armed(&self) -> bool {
                self.semantic
            }
            fn has_disk_tier(&self) -> bool {
                self.has_disk
            }
            fn save_prefix(
                &mut self,
                _st: &Self::Session,
                key: &[u32],
                _kind: SaveKind,
            ) -> super::Result<bool> {
                self.events.push(format!("save_prefix:{}", key.len()));
                self.saved_key = Some(key.to_vec());
                self.report.entries = 1;
                Ok(true)
            }
            fn save_semantic_anchor(
                &mut self,
                _st: &Self::Session,
                key: &[u32],
                kind: AnchorKind,
                _cancel: &AtomicBool,
            ) -> super::Result<bool> {
                self.events
                    .push(format!("save_semantic_anchor:{}:{kind:?}", key.len()));
                self.saved_key = Some(key.to_vec());
                self.report.entries = 1;
                Ok(true)
            }
            fn restore_prefix_under(
                &mut self,
                _st: &mut Self::Session,
                prompt: &[u32],
                tip: usize,
            ) -> super::Result<usize> {
                self.events.push(format!("restore:{tip}"));
                if let Some(saved) = &self.saved_key
                    && saved.len() < tip
                    && prompt.starts_with(saved)
                {
                    self.report.hit = PrefixHit::Tip;
                    return Ok(saved.len());
                }
                self.report.hit = PrefixHit::Miss;
                Ok(0)
            }
            fn prefix_report(&self) -> Option<PrefixReport> {
                Some(self.report)
            }
        }

        let cancel = AtomicBool::new(false);
        let req = score_request(vec![1, 2, 3, 4, 5], vec![6, 7], false);
        let run_with_cleanup_reset = |exec: &mut ContractExec,
                                      st: &mut DecodeSession,
                                      r: &crate::family::scoring::ScoreRequest,
                                      _: &AtomicBool| {
            exec.events.push("run".into());
            // Simulate `PooledSessions::score` wiping per-request lookup report on reset.
            exec.reset(st)?;
            crate::family::scoring::ScoreOutput::from_records(
                r.prompt.len(),
                r.continuation.len(),
                vec![None; r.prompt.len()],
                Vec::new(),
            )
        };

        // 1. Standard / deferred pinned prefix path: `reset_for_request` runs before restore,
        // `after_emit` runs after `save_prefix` and before `run`, and `out.prefix` preserves the
        // `PrefixHit::Full` report even after `run` calls `reset()`.
        let mut exec = ContractExec::new(false, false);
        let mut st = DecodeSession::default();
        let out1 =
            super::score_serial_session(&mut exec, &mut st, &req, &cancel, run_with_cleanup_reset)
                .unwrap();
        assert_eq!(out1.reused_tokens, 0);
        assert_eq!(
            exec.events,
            vec![
                "reset_for_request:5:Some(2):true",
                "restore:5",
                "prefill:4",
                "save_prefix:4",
                "after_emit",
                "prefill:1",
                "run",
                "reset",
                "boundary",
            ]
        );
        exec.events.clear();
        let out2 =
            super::score_serial_session(&mut exec, &mut st, &req, &cancel, run_with_cleanup_reset)
                .unwrap();
        assert_eq!(out2.reused_tokens, 4);
        assert_eq!(out2.prefix.map(|p| p.hit), Some(PrefixHit::Tip));
        // Even though `run` wiped `exec.report.hit` back to `Miss`, `out2.prefix` preserved `Tip`.
        assert_eq!(exec.prefix_report().map(|p| p.hit), Some(PrefixHit::Miss));

        // 2. Honeycomb semantic anchor mode (`semantic_anchors_armed() == true && !has_disk_tier()`):
        // must save via `save_semantic_anchor(TurnPreThink)` and NOT legacy `save_prefix`.
        let mut sem = ContractExec::new(true, false);
        let out_sem1 =
            super::score_serial_session(&mut sem, &mut st, &req, &cancel, run_with_cleanup_reset)
                .unwrap();
        assert_eq!(out_sem1.reused_tokens, 0);
        assert_eq!(
            sem.events,
            vec![
                "reset_for_request:5:Some(2):true",
                "restore:5",
                "prefill:4",
                "save_semantic_anchor:4:TurnPreThink",
                "prefill:1",
                "run",
                "reset",
                "boundary",
            ]
        );
        sem.events.clear();
        let out_sem2 =
            super::score_serial_session(&mut sem, &mut st, &req, &cancel, run_with_cleanup_reset)
                .unwrap();
        assert_eq!(out_sem2.reused_tokens, 4);
        assert_eq!(out_sem2.prefix.map(|p| p.hit), Some(PrefixHit::Tip));
    }

    #[test]
    fn score_serial_session_skips_inactive_store_and_preserves_device_prefill_piece() {
        use std::sync::atomic::AtomicBool;

        struct ProbeStepper {
            piece: Option<usize>,
            kept: bool,
            direct_park: bool,
            feed_batches: Vec<usize>,
            pos: usize,
        }

        impl ProbeStepper {
            fn new(piece: Option<usize>, kept: bool, direct_park: bool) -> Self {
                Self {
                    piece,
                    kept,
                    direct_park,
                    feed_batches: Vec::new(),
                    pos: 0,
                }
            }
        }

        impl TokenStepper for ProbeStepper {
            const OPERATION: &'static str = "probe_serial_score_piece";
            fn stepper_prefill_piece(&self) -> Option<usize> {
                self.piece
            }
            fn feed(&mut self, _token: u32) -> super::Result<()> {
                self.feed_batches.push(1);
                self.pos += 1;
                Ok(())
            }
            fn feed_rows(&mut self, tokens: &[u32]) -> super::Result<()> {
                self.feed_batches.push(tokens.len());
                self.pos += tokens.len();
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> super::Result<Vec<f32>> {
                self.pos += 1;
                Ok(vec![1.0, 2.0, 0.5, -0.5])
            }
            fn fed(&self) -> usize {
                self.pos
            }
            fn reset(&mut self) -> super::Result<()> {
                self.pos = 0;
                Ok(())
            }
            fn kept_bytes(&self) -> Option<u64> {
                self.kept.then_some(64)
            }
            fn keep(&mut self) -> super::Result<Kept> {
                Ok(Kept {
                    rows: self.pos,
                    parts: Vec::new(),
                })
            }
            fn put_back(&mut self, kept: &Kept) -> super::Result<()> {
                self.pos = kept.rows;
                Ok(())
            }
            fn has_direct_park_store(&self) -> bool {
                self.direct_park
            }
        }

        use super::SpeculativeDecode;
        use crate::family::speculate::driver::{RepeatDrafter, Speculator, WindowModel};
        use crate::family::speculate::window::Commit;
        impl WindowModel for ProbeStepper {
            fn run_window(&mut self, _inputs: &[u32]) -> super::Result<()> {
                Ok(())
            }
            fn draw(
                &mut self,
                _row: usize,
                _sampler: &mut Sampler,
                _vocab: usize,
            ) -> super::Result<u32> {
                Ok(0)
            }
            fn commit_window(&mut self, _commit: &Commit) -> super::Result<()> {
                Ok(())
            }
        }

        let prompt: Vec<u32> = (0..21).collect();
        let req = crate::family::scoring::ScoreRequest {
            prompt: prompt.clone(),
            continuation: vec![1, 2],
            top_n: 1,
            include_prompt_logprobs: false,
        };
        let cancel = AtomicBool::new(false);

        // 1. With no reuse store (`self.reuse == None`) and no direct park store,
        // `prefix_limits()` preserves `StoreLimits::default()` while `prefix_store_active()`
        // reports `false`, so `score` bypasses `exec.prefill` chunking and hands the entire prefix
        // directly to `feed_rows`.
        let mut off = SerialDecode::new(ProbeStepper::new(Some(8), false, false), vec![3], 4, 64);
        assert_eq!(off.prefix_limits(), StoreLimits::default());
        assert!(!off.prefix_store_active());
        let mut off_st = DecodeSession::default();
        let off_out = off.score(&mut off_st, &req, &cancel).unwrap();
        assert_eq!(off_out.reused_tokens, 0);
        assert_eq!(
            off.step.feed_batches,
            vec![20],
            "inactive store must invoke feed_rows once for the full prefix instead of chunking"
        );

        // Check `EitherExecutor::prefix_store_active()` forwarding across Plain/Spec arms too.
        let active_plain =
            SerialDecode::new(ProbeStepper::new(Some(8), true, false), vec![3], 4, 64).with_reuse(
                8,
                None,
                |_| Ok(()),
            );
        assert!(active_plain.prefix_store_active());
        let either_off: super::EitherExecutor<_, SerialDecode<ProbeStepper>> =
            super::EitherExecutor::Plain(off);
        let either_on: super::EitherExecutor<SerialDecode<ProbeStepper>, _> =
            super::EitherExecutor::Spec(active_plain);
        assert!(!either_off.prefix_store_active());
        assert!(either_on.prefix_store_active());

        let spec_off = SpeculativeDecode::new(
            ProbeStepper::new(Some(8), false, false),
            Speculator::new(RepeatDrafter::new((1, 1), (2, 2)), 2),
            vec![3],
            4,
            64,
        );
        let spec_on = SpeculativeDecode::new(
            ProbeStepper::new(Some(8), true, false),
            Speculator::new(RepeatDrafter::new((1, 1), (2, 2)), 2),
            vec![3],
            4,
            64,
        )
        .with_reuse_limits(8, None, |_| Ok(()), StoreLimits::default());
        assert!(!spec_off.prefix_store_active());
        assert!(spec_on.prefix_store_active());

        // 2. When `prefix_store_active()` is true with `align == 1` (`with_reuse(1, ...)`),
        // `score_serial_session` chunks `prompt[..save_at]` at `exec.prefill_piece()` (`8`)
        // through `exec.prefill()` (holding one pending token per call, then flushing `[20..]`),
        // yielding `[7, 8, 4, 1]` rather than a 256-token `[19, 1]` chunk.
        let mut on = SerialDecode::new(ProbeStepper::new(Some(8), true, false), vec![3], 4, 64)
            .with_reuse(1, None, |_| Ok(()));
        assert!(on.prefix_store_active());
        let mut on_st = DecodeSession::default();
        let _ = on.score(&mut on_st, &req, &cancel).unwrap();
        assert_eq!(
            on.step.feed_batches,
            vec![7, 8, 4, 1],
            "active reuse with align=1 must chunk at the stepper's prefill_piece (8), not 256"
        );

        // 3. When a direct-park store is active with `self.reuse == None`,
        // `prefix_store_active()` reports `true` and chunks at `exec.prefill_piece()` (`8`).
        let mut parked = SerialDecode::new(ProbeStepper::new(Some(8), false, true), vec![3], 4, 64);
        assert!(parked.prefix_store_active());
        let mut parked_st = DecodeSession::default();
        let _ = parked.score(&mut parked_st, &req, &cancel).unwrap();
        assert_eq!(
            parked.step.feed_batches,
            vec![7, 8, 4, 1],
            "active direct-park store must chunk at the stepper's prefill_piece (8), not 256"
        );
    }
}
