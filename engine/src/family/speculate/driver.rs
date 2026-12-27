//! One speculative decode step: draft, run a window, accept, commit.
//!
//! The step replaces `DecodeSession::decode` for a job whose engine has speculation on. It
//! publishes the same tokens a one-row `decode` loop would, several per call. When there is no
//! draft, or no room for one, it calls the one-row `decode`, so a stand-down is the plain path.

use std::sync::Arc;
use std::time::Instant;

use super::{
    accept::{Accepted, accept_run},
    config::{DraftMode, SpecConfig, draft_mode_name},
    exact_sample::{ChainVerdict, DraftProb, probs_from_logits, verify_speculative_chain},
    planner::{LaneOffer, RowPlan, VerifyCostModel, VerifyStepKind},
    repeat::RepeatIndex,
    rollback::{RecurrentRollbackRing, ReplayPlan, SwaRingSpec},
    stats::{SpecStats, StandDown},
    window::{Commit, Window, drafts_allowed},
};
use crate::{
    EngError,
    family::{
        executor::GenerationState,
        sampler::{Sampler, SamplingParams},
        session::{DecodePreparation, DecodeSession, Limits, TokenStepper},
    },
    tokenizer::DecodeBatch,
};

type Result<T> = std::result::Result<T, EngError>;

/// What a drafter offers for the tokens after the pending token.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Proposal {
    pub(crate) tokens: Vec<u32>,
    /// The drafter's confidence score of each token, or empty when it has none.
    pub(crate) scores: Vec<f32>,
}

/// Ranked top-`k` candidates `(token_id, logit)` for one draft position.
pub(crate) type TopKRow = Vec<(usize, f32)>;

/// The target operations shared by a model-conditioned draft.
pub(crate) trait DraftOutput {
    fn embedding(&self, token: u32) -> Result<Vec<f32>>;
    fn project(&self, hidden: &[f32]) -> Result<Vec<f32>>;

    /// Projects a batch of hidden rows to vocabulary logits. Backends with batched GPU GEMV
    /// override this to project all draft positions in one kernel launch.
    fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        hidden.iter().map(|row| self.project(row)).collect()
    }

    /// Optional compact batched top-`k` projection (descending `(id, logit)` per row, matching
    /// `f32::total_cmp` with lower index winning ties). Returns `Ok(None)` when unsupported or
    /// when a row requires the full-logits fallback (e.g., non-finite logits or signed-zero ties).
    fn project_batch_top_k(&self, _hidden: &[Vec<f32>], _k: usize) -> Result<Option<Vec<TopKRow>>> {
        Ok(None)
    }

    /// Optional device-resident compact top-`k` projection reading `[rows, hidden]` F32 directly
    /// from `hidden` after a GPU-side wait on `ready`, eliminating the hidden-state D2H/H2D
    /// round-trip. Implementers must finish consuming `hidden` before returning (including on
    /// error paths). Returns `Ok(None)` when unsupported or when a full-logits fallback is needed.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn project_device_top_k(
        &self,
        _hidden: crate::kernels::cuda::DeviceRange<'_>,
        _ready: &crate::kernels::cuda::DeviceEvent,
        _rows: usize,
        _k: usize,
    ) -> Result<Option<Vec<TopKRow>>> {
        Ok(None)
    }

    /// Optional compact top-1 token and softmax probability projection for a single hidden row
    /// (`inv_temperature = 1.0`). Returns `Ok(None)` when unsupported or when a fallback is needed.
    fn project_top1_prob(&self, _hidden: &[f32]) -> Result<Option<(u32, f32)>> {
        Ok(None)
    }

    /// An optional target implementation of DSpark's corrected greedy head.
    fn project_corrected_greedy(
        &self,
        _rows: [&[f32]; 2],
        _vocab: usize,
        _cap: f32,
    ) -> Result<Option<u32>> {
        Ok(None)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn cuda_context(&self) -> Option<&crate::kernels::cuda::CudaContext> {
        None
    }
}

/// Device-resident target feature taps staged tap-major as
/// `[n_taps][window_rows][per_tap_width]` for zero-H2D transfer into a CUDA drafter.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[derive(Clone, Copy)]
pub(crate) struct DeviceTaps<'a> {
    pub(crate) buf: &'a crate::kernels::cuda::DeviceBuffer,
    pub(crate) ready: &'a crate::kernels::cuda::DeviceEvent,
    /// Recorded on the drafter's stream after copying out of `buf` so the target stream can wait
    /// without a CPU sync before reusing `buf`.
    pub(crate) consumed: &'a crate::kernels::cuda::DeviceEvent,
    pub(crate) consumed_pending: &'a std::cell::Cell<bool>,
    /// Committed token position stored at row `0` of each tap slab.
    pub(crate) start_pos: usize,
    /// Row stride (`m`) between consecutive tap slabs in `buf`.
    pub(crate) window_rows: usize,
    /// Number of accepted committed rows from `start_pos` (`<= window_rows`).
    pub(crate) valid_rows: usize,
    pub(crate) visits: &'a [usize],
    pub(crate) per_tap_width: usize,
}

/// Features of all committed inputs, in position order. The pending token in the
/// session has not been fed and does not appear in these rows.
pub(crate) struct TargetConditioning<'a> {
    pub(crate) features: &'a [Arc<[f32]>],
    /// Changes whenever the committed stream can diverge at an existing position.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) lineage: &'a Arc<()>,
    /// Optional device-resident copy of the most recently committed verify window's accepted taps.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) device_taps: Option<DeviceTaps<'a>>,
    pub(crate) output: &'a dyn DraftOutput,
}

/// A source of drafts.
pub(crate) trait Drafter {
    /// Guesses at most `room` tokens that follow the last token of `history`, which is the
    /// pending token. An empty proposal means no guess.
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal>;

    /// Offers a proposal with the target's committed features where available.
    fn propose_conditioned(
        &mut self,
        history: &[u32],
        room: usize,
        _target: Option<TargetConditioning<'_>>,
    ) -> Result<Proposal> {
        self.propose(history, room)
    }

    /// Learns the verdict of the window that carried the proposal.
    fn observe(&mut self, window: &Window, accepted: &Accepted) -> Result<()>;
}

impl<T: Drafter + ?Sized> Drafter for Box<T> {
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal> {
        (**self).propose(history, room)
    }

    fn propose_conditioned(
        &mut self,
        history: &[u32],
        room: usize,
        target: Option<TargetConditioning<'_>>,
    ) -> Result<Proposal> {
        (**self).propose_conditioned(history, room, target)
    }

    fn observe(&mut self, window: &Window, accepted: &Accepted) -> Result<()> {
        (**self).observe(window, accepted)
    }
}

/// The model side of a window.
pub(crate) trait WindowModel: TokenStepper {
    fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
        None
    }

    /// Feeds `inputs` as rows after the committed ones and keeps the result of every row. The
    /// rows are not committed: `fed` is unchanged until `commit_window`.
    fn run_window(&mut self, inputs: &[u32]) -> Result<()>;

    /// Optional fast path for greedy verification over `sampler_vocab` that keeps logits on
    /// device and returns only argmax token IDs. Defaults to [`Self::run_window`].
    fn run_window_greedy(&mut self, inputs: &[u32], _sampler_vocab: usize) -> Result<()> {
        self.run_window(inputs)
    }

    /// Whether a verify window of `rows` inputs with `params` over `sampler_vocab` can run
    /// device-only and be finalized directly by [`Self::verify_rows_exact`] without downloading
    /// full-vocabulary logits.
    fn can_verify_rows_exact(
        &self,
        _rows: usize,
        _sampler_vocab: usize,
        _params: SamplingParams,
    ) -> bool {
        false
    }

    /// Optional fast path for device-side exact OneHot verification that keeps logits on device
    /// so [`Self::verify_rows_exact`] reads only `8 * rows` verdict bytes instead of full
    /// `[rows][vocab]` logits. Defaults to [`Self::run_window`].
    fn run_window_exact(
        &mut self,
        inputs: &[u32],
        _sampler_vocab: usize,
        _params: SamplingParams,
    ) -> Result<()> {
        self.run_window(inputs)
    }

    /// Draws the token of window row `row` with `sampler`, from the first `sampler_vocab` logits.
    fn draw(&mut self, row: usize, sampler: &mut Sampler, sampler_vocab: usize) -> Result<u32>;

    /// Optional target logits row for exact speculative rejection sampling.
    fn row_logits(&mut self, _row: usize, _sampler_vocab: usize) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Optional device-side exact OneHot speculative verification. `tokens` holds the pending
    /// token followed by the drafts. Returning `Ok(None)` keeps the host FP64 reference path.
    #[allow(clippy::too_many_arguments)]
    fn verify_rows_exact(
        &mut self,
        _tokens: &[u32],
        _pos: usize,
        _sampler_vocab: usize,
        _seed: u64,
        _params: SamplingParams,
        _eos: &[u32],
        _limit: usize,
    ) -> Result<Option<ChainVerdict>> {
        Ok(None)
    }

    /// Optional hook notified with the rollback ring's `ReplayPlan` after verification.
    fn apply_replay_plan(&mut self, _plan: &ReplayPlan) -> Result<()> {
        Ok(())
    }

    /// Execution mode of the most recent decode or verify step, separating eager warmup and
    /// first-time graph capture from steady-state replay. Defaults to [`VerifyStepKind::Replay`].
    fn last_verify_step_kind(&self) -> VerifyStepKind {
        VerifyStepKind::Replay
    }

    /// Host-memory bytes of the trailing target-feature tap window captured on prefix save.
    fn tap_snapshot_bytes(&self) -> u64 {
        0
    }

    /// Captures the trailing target-feature tap window for prefix reuse when the model records
    /// conditioning taps.
    fn snapshot_taps(&self) -> Option<super::taps::TapSnapshot> {
        None
    }

    /// Restores a previously captured target-feature tap snapshot after prefix state restore.
    fn restore_taps(&mut self, _snapshot: &super::taps::TapSnapshot) -> Result<()> {
        Ok(())
    }

    /// Keeps the rows and the state that `commit` names and drops the rest.
    fn commit_window(&mut self, commit: &Commit) -> Result<()>;
}

/// The n-gram and hybrid drafter: it reads only the committed tokens.
pub(crate) struct RepeatDrafter {
    index: RepeatIndex,
    /// The most drafts of an n-gram window and of a hybrid window.
    plain_cap: usize,
    hybrid_cap: usize,
}

impl RepeatDrafter {
    /// `ngram_match_min` and `hybrid_tokens` are the tail lengths; the caps are the draft
    /// ceilings of the two kinds of window.
    pub(crate) fn new(
        (ngram_match_min, hybrid_tokens): (usize, usize),
        (plain_cap, hybrid_cap): (usize, usize),
    ) -> Self {
        Self {
            index: RepeatIndex::new(ngram_match_min, hybrid_tokens),
            plain_cap,
            hybrid_cap,
        }
    }
}

impl Drafter for RepeatDrafter {
    /// A hybrid draft wins when a long passage repeats; otherwise the n-gram draft.
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal> {
        self.index.sync(history);
        let found = self
            .index
            .hybrid(room.min(self.hybrid_cap))
            .or_else(|| self.index.ngram(room.min(self.plain_cap)));
        Ok(found.map_or_else(Proposal::default, |draft| Proposal {
            tokens: draft.tokens,
            scores: Vec::new(),
        }))
    }

    fn observe(&mut self, _window: &Window, _accepted: &Accepted) -> Result<()> {
        Ok(())
    }
}

/// Accumulated wall-clock phase timings and exploration telemetry for speculative decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SpecTiming {
    pub(crate) draft_ms: f64,
    pub(crate) draft_calls: u64,
    pub(crate) verify_ms: f64,
    pub(crate) verify_calls: u64,
    pub(crate) plain_ms: f64,
    pub(crate) plain_calls: u64,
    pub(crate) capture_calls: u64,
    pub(crate) capture_ms: f64,
    pub(crate) eager_calls: u64,
    pub(crate) eager_ms: f64,
    pub(crate) replay_calls: u64,
    pub(crate) replay_ms: f64,
    pub(crate) upward_probes: u64,
    pub(crate) standdown_probes: u64,
    /// Per-depth invocation counts: index `0` = plain decode, `1..=8` = draft count `k`.
    pub(crate) depth_counts: [u64; 9],
}

impl SpecTiming {
    pub(crate) fn mean_draft_ms(&self) -> f64 {
        if self.draft_calls == 0 {
            0.0
        } else {
            self.draft_ms / self.draft_calls as f64
        }
    }

    pub(crate) fn mean_verify_ms(&self) -> f64 {
        if self.verify_calls == 0 {
            0.0
        } else {
            self.verify_ms / self.verify_calls as f64
        }
    }

    pub(crate) fn mean_replay_ms(&self) -> f64 {
        if self.replay_calls == 0 {
            0.0
        } else {
            self.replay_ms / self.replay_calls as f64
        }
    }

    pub(crate) fn record_step_kind(&mut self, kind: VerifyStepKind, ms: f64) {
        match kind {
            VerifyStepKind::Capture => {
                self.capture_calls += 1;
                self.capture_ms += ms;
            }
            VerifyStepKind::EagerWarm => {
                self.eager_calls += 1;
                self.eager_ms += ms;
            }
            VerifyStepKind::Replay => {
                self.replay_calls += 1;
                self.replay_ms += ms;
            }
        }
    }

    pub(crate) fn record_depth(&mut self, drafts: usize) {
        let idx = drafts.min(self.depth_counts.len() - 1);
        self.depth_counts[idx] += 1;
    }
}

/// Initial and maximum stand-down probe interval (exponential backoff `4 -> 8 -> 16`).
const ADAPTIVE_EXPLORE_MIN: u32 = 4;
const ADAPTIVE_EXPLORE_MAX: u32 = 16;
/// Initial and maximum periodic upward-depth probe interval (`8 -> 16 -> 32`).
const ADAPTIVE_UPWARD_PROBE_MIN: u32 = 8;
const ADAPTIVE_UPWARD_PROBE_MAX: u32 = 32;
/// Minimum observed frontier reach required before periodic upward depth probing.
const ADAPTIVE_UPWARD_PROBE_FLOOR: f64 = 0.45;
/// Untried-position staleness threshold (windows) before relaxing tail estimates toward the
/// observed geometric continuation.
const ADAPTIVE_STALENESS_WINDOW: u32 = 8;
/// Initial per-position geometric reach prior for a fresh request.
const DEFAULT_ACCEPT_PRIOR: f64 = 0.78;

fn default_pos_reach(max_drafts: usize) -> Vec<f64> {
    let mut reach = Vec::with_capacity(max_drafts);
    let mut p = 1.0f64;
    for _ in 0..max_drafts {
        p *= DEFAULT_ACCEPT_PRIOR;
        reach.push(p);
    }
    reach
}

/// The speculative step of one engine: its drafter, the draft ceiling and the counters.
pub(crate) struct Speculator<D> {
    pub(crate) drafter: D,
    /// The most drafts any window may carry (`draft_max_rows - 1`).
    pub(crate) max_drafts: usize,
    pub(crate) stats: SpecStats,
    pub(crate) timing: SpecTiming,
    adaptive_drafts: bool,
    cost_model: Option<VerifyCostModel>,
    accept_rate_ema: f64,
    pos_reach_ema: Vec<f64>,
    pos_staleness: Vec<u32>,
    request_windows: u64,
    draft_ms_ema: f64,
    standdown_streak: u32,
    standdown_probe_interval: u32,
    full_accept_streak: u32,
    steps_since_upward_probe: u32,
    upward_probe_interval: u32,
    rollback_ring: Option<RecurrentRollbackRing>,
    swa_spec: Option<SwaRingSpec>,
    exact_rejection: bool,
}

struct ProbePlan {
    target_room: usize,
    is_standdown_probe: bool,
    upward_probed_from: Option<usize>,
}

impl<D: Drafter> Speculator<D> {
    pub(crate) fn new(drafter: D, max_drafts: usize) -> Self {
        Self {
            drafter,
            max_drafts,
            stats: SpecStats::default(),
            timing: SpecTiming::default(),
            adaptive_drafts: false,
            cost_model: None,
            accept_rate_ema: DEFAULT_ACCEPT_PRIOR,
            pos_reach_ema: default_pos_reach(max_drafts),
            pos_staleness: vec![0; max_drafts],
            request_windows: 0,
            draft_ms_ema: 0.0,
            standdown_streak: 0,
            standdown_probe_interval: ADAPTIVE_EXPLORE_MIN,
            full_accept_streak: 0,
            steps_since_upward_probe: 0,
            upward_probe_interval: ADAPTIVE_UPWARD_PROBE_MIN,
            rollback_ring: None,
            swa_spec: None,
            exact_rejection: false,
        }
    }

    /// Resets per-request acceptance and exploration state between independent prompts while
    /// preserving learned hardware verification timings (`cost_model` and `draft_ms_ema`).
    pub(crate) fn reset_acceptance(&mut self) {
        self.accept_rate_ema = DEFAULT_ACCEPT_PRIOR;
        self.pos_reach_ema = default_pos_reach(self.max_drafts);
        self.pos_staleness.resize(self.max_drafts, 0);
        self.pos_staleness.fill(0);
        self.request_windows = 0;
        self.standdown_streak = 0;
        self.standdown_probe_interval = ADAPTIVE_EXPLORE_MIN;
        self.full_accept_streak = 0;
        self.steps_since_upward_probe = 0;
        self.upward_probe_interval = ADAPTIVE_UPWARD_PROBE_MIN;
    }

    pub(crate) fn timing(&self) -> SpecTiming {
        self.timing
    }

    pub(crate) fn with_adaptive_drafts(mut self) -> Self {
        self.adaptive_drafts = true;
        self
    }

    /// Attaches an online verification cost model for adaptive depth selection and batch planning.
    pub(crate) fn with_cost_model(mut self, model: VerifyCostModel) -> Self {
        self.cost_model = Some(model);
        self
    }

    /// Attaches a 3-slot recurrent rollback ring tracked across verification windows.
    pub(crate) fn with_rollback_ring(mut self, ring: RecurrentRollbackRing) -> Self {
        self.rollback_ring = Some(ring);
        self
    }

    /// Validates and attaches a sliding-window attention slack specification.
    pub(crate) fn with_swa_spec(mut self, spec: SwaRingSpec, ring_capacity: usize) -> Result<Self> {
        spec.validate_capacity(ring_capacity, self.max_drafts)?;
        self.swa_spec = Some(spec);
        Ok(self)
    }

    /// Enables counter-hash exact speculative rejection sampling when the model exposes row logits.
    pub(crate) fn with_exact_rejection(mut self) -> Self {
        self.exact_rejection = true;
        self
    }

    pub(crate) fn cost_model(&self) -> Option<&VerifyCostModel> {
        self.cost_model.as_ref()
    }

    pub(crate) fn cost_model_mut(&mut self) -> Option<&mut VerifyCostModel> {
        self.cost_model.as_mut()
    }

    pub(crate) fn rollback_ring(&self) -> Option<&RecurrentRollbackRing> {
        self.rollback_ring.as_ref()
    }

    pub(crate) fn swa_spec(&self) -> Option<SwaRingSpec> {
        self.swa_spec
    }

    /// Plans multi-lane draft counts with the attached cost model.
    pub(crate) fn plan_batch(
        &self,
        lanes: &[LaneOffer],
        row_cap: usize,
        held_layouts: &[usize],
    ) -> Option<RowPlan> {
        let model = self.cost_model.as_ref()?;
        if held_layouts.is_empty() {
            Some(model.plan_rows(lanes, row_cap))
        } else {
            Some(model.choose_rows(lanes, row_cap, held_layouts))
        }
    }

    /// One call of the job's decode loop. It finishes the job exactly where the one-row loop
    /// would, and publishes between one and `max_drafts + 1` tokens.
    pub(crate) fn decode<M: WindowModel>(
        &mut self,
        session: &mut DecodeSession,
        model: &mut M,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Result<DecodeBatch> {
        if let DecodePreparation::Finished(batch) = session.prepare_decode(model, generation)? {
            return Ok(batch);
        }
        // The EOS floor is a one-row policy: drafting past it could propose EOS before the
        // floor. A pending native answer transition is likewise a one-row policy so the
        // transition injection lands before any draft can cross it. The plain path sets the
        // sampler's mask and takes one token.
        if generation.min_tokens_remaining() > 0
            || generation.should_standdown_for_answer_transition(self.max_drafts)
        {
            return self.plain(StandDown::NoRoom, session, model, generation, limits);
        }
        let draft_cap = if self.adaptive_drafts {
            if generation.draft_budget.suspended() {
                return self.plain(StandDown::Adaptive, session, model, generation, limits);
            }
            generation.draft_budget.cap(self.max_drafts)
        } else {
            self.max_drafts
        };
        let room = drafts_allowed(
            draft_cap,
            model.fed(),
            limits.context_limit,
            generation.remaining_tokens(),
        );
        if room == 0 {
            return self.plain(StandDown::NoRoom, session, model, generation, limits);
        }
        let remaining_tokens = generation
            .remaining_tokens()
            .map_or(usize::MAX, |tokens| tokens as usize);
        let Some(probe) = self.choose_target_room(room, remaining_tokens) else {
            return self.plain(StandDown::Adaptive, session, model, generation, limits);
        };
        let target_room = probe.target_room;
        let draft_start = Instant::now();
        let mut proposal = self.drafter.propose_conditioned(
            session.history(),
            target_room,
            model.draft_conditioning(),
        )?;
        let draft_ms = draft_start.elapsed().as_secs_f64() * 1000.0;
        self.timing.draft_ms += draft_ms;
        self.timing.draft_calls += 1;
        self.draft_ms_ema = if self.timing.draft_calls == 1 {
            draft_ms
        } else {
            0.7 * self.draft_ms_ema + 0.3 * draft_ms
        };
        proposal.tokens.truncate(target_room);
        proposal.scores.truncate(target_room);
        if proposal.tokens.is_empty() {
            return self.plain(StandDown::NoDraft, session, model, generation, limits);
        }
        if !self.truncate_proposal_by_confidence(&mut proposal, target_room, remaining_tokens) {
            return self.plain(StandDown::Adaptive, session, model, generation, limits);
        }
        self.standdown_streak = 0;
        let pending = session.checked_pending()?;
        let base_pos = model.fed();
        let window = Window::new(base_pos, proposal.tokens, proposal.scores);
        let inputs = window.input(pending);
        generation.sampler.checkpoint_state()?;
        if let Some(ring) = &mut self.rollback_ring
            && let Err(err) = ring.begin_verify_rows(base_pos, &inputs)
        {
            let _ = generation.sampler.rollback_state(1);
            return Err(err);
        }
        let verify_start = Instant::now();
        let greedy_fast = generation.sampler.allows_device_greedy() && !self.exact_rejection;
        let exact_fast = self.exact_rejection
            && !generation.sampler.blocks_device_draw()
            && model.can_verify_rows_exact(
                inputs.len(),
                limits.sampler_vocab,
                generation.sampler.params(),
            );
        let mut run_and_commit = || -> Result<(VerifyStepKind, Accepted)> {
            if greedy_fast {
                model.run_window_greedy(&inputs, limits.sampler_vocab)?;
            } else if exact_fast {
                model.run_window_exact(
                    &inputs,
                    limits.sampler_vocab,
                    generation.sampler.params(),
                )?;
            } else {
                model.run_window(&inputs)?;
            }
            let step_kind = model.last_verify_step_kind();
            let accepted = self.verify_window(
                &window,
                &inputs,
                base_pos,
                remaining_tokens,
                model,
                generation,
                limits,
            )?;
            if let Some(ring) = &mut self.rollback_ring {
                let plan = ring.commit(accepted.rows_kept(), window.rows())?;
                model.apply_replay_plan(&plan)?;
            }
            model.commit_window(&window.commit(&accepted)?)?;
            Ok((step_kind, accepted))
        };
        let (step_kind, accepted) = match run_and_commit() {
            Ok(outcome) => {
                generation.sampler.clear_grammar_checkpoints();
                outcome
            }
            Err(err) => {
                if let Some(ring) = &mut self.rollback_ring {
                    ring.abort_verify();
                }
                let _ = generation.sampler.rollback_state(1);
                return Err(err);
            }
        };
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        self.timing.verify_ms += verify_ms;
        self.timing.verify_calls += 1;
        self.timing.record_step_kind(step_kind, verify_ms);
        let n_drafts = window.drafts().len();
        self.timing.record_depth(n_drafts);
        if let Some(cost_model) = &mut self.cost_model
            && verify_ms > 0.0
        {
            cost_model.record_step_kind(window.rows(), verify_ms, step_kind);
        }
        let n_acc = accepted.drafts_accepted();
        self.update_adaptive_reach(n_drafts, n_acc, probe);
        self.drafter.observe(&window, &accepted)?;
        if self.adaptive_drafts {
            generation
                .draft_budget
                .observe(self.max_drafts, n_drafts, n_acc);
        }
        self.stats.window(window.rows(), accepted.rows_kept());
        session.finish_decode_tokens(model, generation, limits, &accepted.tokens)
    }

    fn choose_target_room(&mut self, room: usize, remaining_tokens: usize) -> Option<ProbePlan> {
        let Some(cost_model) = &self.cost_model else {
            return Some(ProbePlan {
                target_room: room,
                is_standdown_probe: false,
                upward_probed_from: None,
            });
        };
        // Measure real T(1) on the first token if no single-row baseline has been observed yet,
        // preventing a stale prior_base_ms from distorting slope or causing false stand-downs.
        if !cost_model.has_bucket(1) {
            return None;
        }
        let explore = self.standdown_streak >= self.standdown_probe_interval;
        let offer = if self.request_windows >= 2 {
            let reach: Vec<f64> = self.pos_reach_ema.iter().copied().take(room).collect();
            LaneOffer::from_reach(reach, self.draft_ms_ema, explore)
        } else {
            LaneOffer::from_ema(room, self.accept_rate_ema, self.draft_ms_ema, explore)
        };
        let choice = cost_model.choose_depth_for_horizon(&offer, room, remaining_tokens);
        if choice.drafts == 0 {
            self.standdown_streak = self.standdown_streak.saturating_add(1);
            return None;
        }
        let is_standdown_probe = if explore {
            self.timing.standdown_probes += 1;
            true
        } else {
            false
        };
        let mut chosen = choice.drafts;
        let mut upward_probed_from = None;
        // Bounded upward exploration: climb one slot when two consecutive windows hit 100%
        // acceptance, or refresh untried deeper positions periodically when the current
        // frontier acceptance is healthy (>= 0.45), with exponential backoff on misses so
        // low-acceptance prose does not repeatedly incur unproductive deep drafts.
        if !explore && chosen < room {
            let frontier_reach = self
                .pos_reach_ema
                .get(chosen - 1)
                .copied()
                .unwrap_or(self.accept_rate_ema);
            let fast_climb = self.full_accept_streak >= 2;
            let periodic_refresh = self.steps_since_upward_probe >= self.upward_probe_interval
                && frontier_reach >= ADAPTIVE_UPWARD_PROBE_FLOOR;
            if fast_climb || periodic_refresh {
                upward_probed_from = Some(chosen);
                chosen = (chosen + 1).min(room);
                self.timing.upward_probes += 1;
                self.steps_since_upward_probe = 0;
            } else {
                self.steps_since_upward_probe = self.steps_since_upward_probe.saturating_add(1);
            }
        } else if chosen == room {
            self.steps_since_upward_probe = 0;
        }
        Some(ProbePlan {
            target_room: chosen,
            is_standdown_probe,
            upward_probed_from,
        })
    }

    fn truncate_proposal_by_confidence(
        &mut self,
        proposal: &mut Proposal,
        target_room: usize,
        remaining_tokens: usize,
    ) -> bool {
        if let Some(cost_model) = &self.cost_model
            && proposal.scores.len() == proposal.tokens.len()
        {
            let probs: Vec<f64> = proposal
                .scores
                .iter()
                .map(|&s| 1.0 / (1.0 + (-f64::from(s)).exp()))
                .collect();
            let offer = LaneOffer::from_confidences(&probs, self.draft_ms_ema, false);
            let choice = cost_model.choose_depth_for_horizon(&offer, target_room, remaining_tokens);
            if choice.drafts == 0 {
                self.standdown_streak = self.standdown_streak.saturating_add(1);
                return false;
            }
            proposal.tokens.truncate(choice.drafts);
            proposal.scores.truncate(choice.drafts);
        }
        true
    }

    fn update_adaptive_reach(&mut self, n_drafts: usize, n_acc: usize, probe: ProbePlan) {
        let rate = n_acc as f64 / n_drafts.max(1) as f64;
        self.request_windows = self.request_windows.saturating_add(1);
        self.accept_rate_ema = 0.7 * self.accept_rate_ema + 0.3 * rate;
        if probe.is_standdown_probe {
            if n_acc > 0 {
                self.standdown_probe_interval = ADAPTIVE_EXPLORE_MIN;
            } else {
                self.standdown_probe_interval =
                    (self.standdown_probe_interval.saturating_mul(2)).min(ADAPTIVE_EXPLORE_MAX);
            }
        } else if n_acc > 0 {
            self.standdown_probe_interval = ADAPTIVE_EXPLORE_MIN;
        }
        if let Some(base_k) = probe.upward_probed_from {
            if n_acc > base_k {
                self.upward_probe_interval = ADAPTIVE_UPWARD_PROBE_MIN;
            } else {
                self.upward_probe_interval =
                    (self.upward_probe_interval.saturating_mul(2)).min(ADAPTIVE_UPWARD_PROBE_MAX);
            }
        }
        if n_drafts > 0 && n_acc == n_drafts {
            self.full_accept_streak = self.full_accept_streak.saturating_add(1);
        } else {
            self.full_accept_streak = 0;
        }
        if self.pos_reach_ema.len() < n_drafts {
            self.pos_reach_ema.resize(n_drafts, rate);
        }
        if self.pos_staleness.len() < self.pos_reach_ema.len() {
            self.pos_staleness.resize(self.pos_reach_ema.len(), 0);
        }
        for j in 0..n_drafts {
            let survived = if j < n_acc { 1.0 } else { 0.0 };
            self.pos_reach_ema[j] = 0.88 * self.pos_reach_ema[j] + 0.12 * survived;
            self.pos_staleness[j] = 0;
        }
        // Prevent untried tail positions from becoming permanently stale: extrapolate upward on
        // full acceptance, and relax positions untried for >= ADAPTIVE_STALENESS_WINDOW windows
        // gently toward the geometric continuation of the observed frontier.
        if n_drafts > 0 && n_drafts < self.pos_reach_ema.len() {
            let cond = self.pos_reach_ema[n_drafts - 1]
                .powf(1.0 / n_drafts as f64)
                .clamp(0.45, 0.92);
            let full_accept = n_acc == n_drafts;
            for j in n_drafts..self.pos_reach_ema.len() {
                self.pos_staleness[j] = self.pos_staleness[j].saturating_add(1);
                if full_accept || self.pos_staleness[j] >= ADAPTIVE_STALENESS_WINDOW {
                    let ext = self.pos_reach_ema[j - 1] * cond;
                    self.pos_reach_ema[j] = 0.88 * self.pos_reach_ema[j] + 0.12 * ext;
                }
            }
        }
        // Maintain monotonic non-increasing reach curve across all positions.
        for j in 1..self.pos_reach_ema.len() {
            if self.pos_reach_ema[j] > self.pos_reach_ema[j - 1] {
                self.pos_reach_ema[j] = self.pos_reach_ema[j - 1];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_window<M: WindowModel>(
        &self,
        window: &Window,
        inputs: &[u32],
        base_pos: usize,
        limit: usize,
        model: &mut M,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Result<Accepted> {
        if self.exact_rejection
            && !generation.sampler.blocks_device_draw()
            && let Some(verdict) = model.verify_rows_exact(
                inputs,
                base_pos,
                limits.sampler_vocab,
                generation.sampler.seed(),
                generation.sampler.params(),
                limits.eos,
                limit,
            )?
        {
            return Ok(verdict.to_accepted());
        }
        if self.exact_rejection
            && !generation.sampler.blocks_device_draw()
            && let Some(first_logits) = model.row_logits(0, limits.sampler_vocab)?
        {
            let params = generation.sampler.params();
            let mut target_probs = Vec::with_capacity(window.rows());
            target_probs.push(probs_from_logits(&first_logits, params)?);
            for row in 1..window.rows() {
                let logits = model
                    .row_logits(row, limits.sampler_vocab)?
                    .ok_or_else(|| EngError::Backend {
                        operation: "speculate_verify",
                        message: format!("missing logits for verify row {row}"),
                    })?;
                target_probs.push(probs_from_logits(&logits, params)?);
            }
            let target_refs: Vec<&[f64]> = target_probs.iter().map(Vec::as_slice).collect();
            let draft_rows = vec![DraftProb::OneHot; window.drafts().len()];
            let verdict = verify_speculative_chain(
                window.drafts(),
                &target_refs,
                &draft_rows,
                generation.sampler.seed(),
                base_pos as u64,
                limit,
                |token| limits.eos.contains(&token),
            )?;
            return Ok(verdict.to_accepted());
        }
        accept_run(
            window.drafts(),
            limit,
            |row| model.draw(row, &mut generation.sampler, limits.sampler_vocab),
            |token| limits.eos.contains(&token),
        )
    }

    fn plain<M: WindowModel>(
        &mut self,
        why: StandDown,
        session: &mut DecodeSession,
        model: &mut M,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Result<DecodeBatch> {
        self.stats.stand_down(why);
        let start = Instant::now();
        let batch = session.decode(model, generation, limits)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let step_kind = model.last_verify_step_kind();
        self.timing.plain_ms += elapsed_ms;
        self.timing.plain_calls += 1;
        self.timing.record_step_kind(step_kind, elapsed_ms);
        self.timing.record_depth(0);
        if let Some(cost_model) = &mut self.cost_model
            && elapsed_ms > 0.0
        {
            cost_model.record_step_kind(1, elapsed_ms, step_kind);
        }
        Ok(batch)
    }
}

/// Per-model prior of the n-gram arm's verification cost curve, in milliseconds: the single-row
/// step, the marginal cost of each further row and the sampler overhead of a verify step. The
/// Qwen3.6 window is eager — every row goes through the one-row `run_token` — so the marginal
/// cost of a row is about one more single-row step and the prior seeds it that way. `Speculator`
/// measures `T(1)` with one plain step before it prices any depth, and the online medians then
/// replace both figures, so the prior only shapes the first windows.
const NGRAM_PRIOR_BASE_MS: f64 = 10.0;
const NGRAM_PRIOR_SLOPE_MS_PER_ROW: f64 = 10.0;
const NGRAM_PRIOR_SAMPLER_MS: f64 = 0.0;

/// `speculator` priced against the plain one-row step when `price` is on: the shared
/// [`VerifyCostModel`] carries the n-gram prior and `k = 0` becomes a candidate like any other,
/// so an unprofitable window stands down instead of spending the whole room. With `price` off
/// the speculator is returned as it is, so the explicit rollback keeps the full-room drafter.
pub(crate) fn priced_ngram(
    speculator: Speculator<RepeatDrafter>,
    price: bool,
) -> Speculator<RepeatDrafter> {
    if !price {
        return speculator;
    }
    speculator.with_cost_model(VerifyCostModel::new(
        NGRAM_PRIOR_BASE_MS,
        NGRAM_PRIOR_SLOPE_MS_PER_ROW,
        NGRAM_PRIOR_SAMPLER_MS,
    ))
}

/// The n-gram arm a config asks for, priced against the plain one-row step when `price` is on.
/// A disabled entry arms nothing; any other mode is refused, because a `Speculator` over
/// [`RepeatDrafter`] carries the n-gram arm only. A family keeps its own window cap in front of
/// this call.
pub(crate) fn ngram_speculator(
    config: &SpecConfig,
    price: bool,
) -> Result<Option<Speculator<RepeatDrafter>>> {
    match config.mode {
        DraftMode::Disabled => Ok(None),
        DraftMode::Ngram => Ok(Some(priced_ngram(
            Speculator::new(
                RepeatDrafter::new(
                    (config.ngram_match_min, config.hybrid_tokens),
                    (config.window_drafts(), config.hybrid_drafts()),
                ),
                config.max_rows - 1,
            ),
            price,
        ))),
        _ => Err(EngError::BadRequest(format!(
            "draft_mode {} has no draft step yet",
            draft_mode_name(config.mode)
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_price_attaches_the_pricer_only_when_the_decision_is_on() {
        let arm = || Speculator::new(RepeatDrafter::new((2, 64), (4, 2)), 7);
        let unpriced = priced_ngram(arm(), false);
        assert!(
            unpriced.cost_model().is_none(),
            "the rollback keeps the full-room drafter"
        );
        let priced = priced_ngram(arm(), true);
        let model = priced.cost_model().expect("a pricer");
        assert_eq!(model.forward_ms(1), 10.0, "the eager-window prior");
        assert_eq!(
            model.slope_ms_per_row(),
            10.0,
            "one more single-row step per row"
        );
        assert!(
            !model.has_bucket(1),
            "the first decode measures T(1) with a plain step before any depth is priced"
        );
    }

    use crate::{
        family::sampler::SamplingParams,
        tokenizer::{DecodeFinish, IncrementalDecoder, Tokenizer},
    };
    use std::collections::VecDeque;

    /// The synthetic tokenizer: ids 0 to 7 are the letters a to h.
    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;
    const VOCAB: usize = 8;
    const CONTEXT: usize = 4096;

    /// How the fake model scores the next token.
    #[derive(Clone, Copy)]
    enum Shape {
        /// The token after `t` is `(t + 1) % 8`, by a margin of 10.
        Sharp,
        /// The same peak by a margin of 2: sampled runs leave it often.
        Soft,
        /// An irregular function of the last two tokens.
        Hashy,
    }

    struct Lm {
        shape: Shape,
        fed: Vec<u32>,
        window: Vec<u32>,
        replays: Vec<ReplayPlan>,
        fail_draw_row: Option<usize>,
        fail_commit: bool,
        greedy_windows: usize,
        logits_windows: usize,
    }

    impl Lm {
        fn new(shape: Shape) -> Self {
            Self {
                shape,
                fed: Vec::new(),
                window: Vec::new(),
                replays: Vec::new(),
                fail_draw_row: None,
                fail_commit: false,
                greedy_windows: 0,
                logits_windows: 0,
            }
        }

        fn row(&self, seq: &[u32]) -> Vec<f32> {
            let last = *seq.last().expect("a token") as usize;
            let prev = seq.len().checked_sub(2).map_or(0, |i| seq[i] as usize);
            (0..VOCAB)
                .map(|v| match self.shape {
                    Shape::Sharp => {
                        if v == (last + 1) % VOCAB {
                            10.0
                        } else {
                            0.0
                        }
                    }
                    Shape::Soft => {
                        if v == (last + 1) % VOCAB {
                            2.0
                        } else {
                            0.0
                        }
                    }
                    Shape::Hashy => ((last * 31 + prev * 17 + v * 7) % 11) as f32 * 0.3,
                })
                .collect()
        }
    }

    impl TokenStepper for Lm {
        const OPERATION: &'static str = "fake";

        fn feed(&mut self, token: u32) -> Result<()> {
            self.fed.push(token);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
            self.fed.push(token);
            Ok(self.row(&self.fed))
        }

        fn fed(&self) -> usize {
            self.fed.len()
        }

        fn reset(&mut self) -> Result<()> {
            self.fed.clear();
            self.window.clear();
            Ok(())
        }
    }

    impl WindowModel for Lm {
        fn run_window(&mut self, inputs: &[u32]) -> Result<()> {
            self.logits_windows += 1;
            self.window = inputs.to_vec();
            Ok(())
        }

        fn run_window_greedy(&mut self, inputs: &[u32], _sampler_vocab: usize) -> Result<()> {
            self.greedy_windows += 1;
            self.window = inputs.to_vec();
            Ok(())
        }

        fn draw(&mut self, row: usize, sampler: &mut Sampler, vocab: usize) -> Result<u32> {
            if self.fail_draw_row == Some(row) {
                return Err(EngError::Backend {
                    operation: "fake_window",
                    message: format!("injected draw error on row {row}"),
                });
            }
            let mut seq = self.fed.clone();
            seq.extend_from_slice(&self.window[..=row]);
            sampler.sample(&self.row(&seq)[..vocab])
        }

        fn row_logits(&mut self, row: usize, vocab: usize) -> Result<Option<Vec<f32>>> {
            let mut seq = self.fed.clone();
            seq.extend_from_slice(&self.window[..=row]);
            Ok(Some(self.row(&seq)[..vocab].to_vec()))
        }

        fn apply_replay_plan(&mut self, plan: &ReplayPlan) -> Result<()> {
            self.replays.push(*plan);
            Ok(())
        }

        fn commit_window(&mut self, commit: &Commit) -> Result<()> {
            if self.fail_commit {
                return Err(EngError::Backend {
                    operation: "fake_window",
                    message: "injected commit error".into(),
                });
            }
            self.fed.extend_from_slice(&self.window[..commit.kept_rows]);
            self.window.clear();
            Ok(())
        }
    }

    const PROMPT: [u32; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3];

    fn generation(sampler: Sampler, max_tokens: u32) -> GenerationState {
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
        GenerationState::with_sampler(IncrementalDecoder::new(&tokenizer), sampler)
            .with_max_tokens(max_tokens)
    }

    fn sampled(seed: u64) -> Sampler {
        Sampler::new(SamplingParams::new(1.0, 1.0, 8).expect("params"), seed)
    }

    struct Outcome {
        tokens: Vec<u32>,
        finish: Option<DecodeFinish>,
        text: String,
    }

    fn drive(
        (context, shape): (usize, Shape),
        eos: &[u32],
        (sampler, max_tokens): (Sampler, u32),
        mut step: impl FnMut(
            &mut DecodeSession,
            &mut Lm,
            &mut GenerationState,
            &Limits<'_>,
        ) -> Result<DecodeBatch>,
    ) -> Outcome {
        let mut lm = Lm::new(shape);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, context).expect("prefill");
        let mut generation = generation(sampler, max_tokens);
        let requested = generation.sampler.params();
        let limits = Limits {
            eos,
            sampler_vocab: VOCAB,
            context_limit: context,
        };
        let mut out = Outcome {
            tokens: Vec::new(),
            finish: None,
            text: String::new(),
        };
        for _ in 0..1000 {
            let batch = step(&mut session, &mut lm, &mut generation, &limits).expect("step");
            out.tokens.extend(batch.tokens);
            out.text.push_str(&batch.text);
            if batch.finish.is_some() {
                out.finish = batch.finish;
                break;
            }
        }
        // Every driver run doubles as the check that speculation never rewrites the settings
        // the request resolved: a window may stand down, roll back or take the greedy fast
        // path, but the sampler the job started with is the sampler it ends with.
        assert_eq!(
            generation.sampler.params(),
            requested,
            "a speculative step must not alter the job's sampling parameters"
        );
        out
    }

    fn solo_in(context: usize, shape: Shape, eos: &[u32], run: (Sampler, u32)) -> Outcome {
        drive(
            (context, shape),
            eos,
            run,
            |session, lm, generation, limits| session.decode(lm, generation, limits),
        )
    }

    fn solo(shape: Shape, eos: &[u32], run: (Sampler, u32)) -> Outcome {
        solo_in(CONTEXT, shape, eos, run)
    }

    fn speculative_in(
        context: usize,
        shape: Shape,
        eos: &[u32],
        run: (Sampler, u32),
    ) -> (Outcome, SpecStats) {
        let drafter = RepeatDrafter::new((2, 0), (4, 0));
        let mut speculator = Speculator::new(drafter, 7);
        let out = drive(
            (context, shape),
            eos,
            run,
            |session, lm, generation, limits| speculator.decode(session, lm, generation, limits),
        );
        (out, speculator.stats)
    }

    fn speculative(shape: Shape, eos: &[u32], run: (Sampler, u32)) -> (Outcome, SpecStats) {
        speculative_in(CONTEXT, shape, eos, run)
    }

    fn same(a: &Outcome, b: &Outcome) {
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.finish, b.finish);
        assert_eq!(a.text, b.text);
    }

    struct ScriptedDraft {
        accepted_prefixes: VecDeque<usize>,
        budgets: Vec<usize>,
    }

    impl ScriptedDraft {
        fn new(prefixes: impl IntoIterator<Item = usize>) -> Self {
            Self {
                accepted_prefixes: prefixes.into_iter().collect(),
                budgets: Vec::new(),
            }
        }
    }

    impl Drafter for ScriptedDraft {
        fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal> {
            self.budgets.push(room);
            let prefix = self.accepted_prefixes.pop_front().unwrap_or(room);
            let last = *history.last().unwrap() as usize;
            let tokens = (0..room)
                .map(|index| ((last + 1 + index + usize::from(index >= prefix)) % VOCAB) as u32)
                .collect();
            Ok(Proposal {
                tokens,
                scores: Vec::new(),
            })
        }

        fn observe(&mut self, _: &Window, _: &Accepted) -> Result<()> {
            Ok(())
        }
    }

    fn drive_adaptive(
        speculator: &mut Speculator<ScriptedDraft>,
        shape: Shape,
        sampler: Sampler,
        max_tokens: u32,
    ) -> Outcome {
        drive(
            (CONTEXT, shape),
            &[],
            (sampler, max_tokens),
            |session, lm, generation, limits| speculator.decode(session, lm, generation, limits),
        )
    }

    #[test]
    fn adaptive_budget_probes_after_first_rejection_and_resets_for_a_new_generation() {
        let mut speculator = Speculator::new(ScriptedDraft::new([0, 0]), 7).with_adaptive_drafts();
        let first = drive_adaptive(&mut speculator, Shape::Sharp, Sampler::greedy(), 20);
        same(&first, &solo(Shape::Sharp, &[], (Sampler::greedy(), 20)));
        assert_eq!(speculator.drafter.budgets, [7, 1]);
        let stats = std::mem::take(&mut speculator.stats);
        assert!(stats.line().contains("stand_down_adaptive=18"));
        assert_eq!(stats.acceptance(), Some(0.0));

        let second = drive_adaptive(&mut speculator, Shape::Sharp, Sampler::greedy(), 16);
        same(&second, &solo(Shape::Sharp, &[], (Sampler::greedy(), 16)));
        assert_eq!(speculator.drafter.budgets, [7, 1, 7, 7]);
        assert_eq!(speculator.stats.acceptance(), Some(1.0));
        assert!(!speculator.stats.line().contains("stand_down_adaptive"));
    }

    #[test]
    fn adaptive_budget_reduces_partial_windows_and_recovers_after_full_acceptance() {
        let mut speculator = Speculator::new(ScriptedDraft::new([2]), 7).with_adaptive_drafts();
        let run = drive_adaptive(&mut speculator, Shape::Sharp, Sampler::greedy(), 22);
        same(&run, &solo(Shape::Sharp, &[], (Sampler::greedy(), 22)));
        assert_eq!(speculator.drafter.budgets, [7, 3, 6, 7]);
        assert!(!speculator.stats.line().contains("stand_down_adaptive"));
    }

    #[test]
    fn adaptive_budget_stand_down_preserves_seeded_target_draws() {
        let mut speculator = Speculator::new(ScriptedDraft::new([0; 64]), 7).with_adaptive_drafts();
        let run = drive_adaptive(&mut speculator, Shape::Hashy, sampled(17), 60);
        same(&run, &solo(Shape::Hashy, &[], (sampled(17), 60)));
        assert!(speculator.stats.line().contains("stand_down_adaptive="));
    }

    #[test]
    fn a_greedy_job_commits_the_same_tokens_and_takes_fewer_steps() {
        let reference = solo(Shape::Sharp, &[], (Sampler::greedy(), 40));
        let (out, stats) = speculative(Shape::Sharp, &[], (Sampler::greedy(), 40));
        same(&out, &reference);
        assert_eq!(out.tokens.len(), 40);
        assert_eq!(out.finish, Some(DecodeFinish::Length));
        let per_step = stats.tokens_per_step().expect("steps");
        assert!(per_step > 3.0, "{per_step}");
        assert_eq!(stats.acceptance(), Some(1.0));
    }

    #[test]
    fn a_seeded_sampler_commits_the_same_tokens() {
        let mut partial = 0;
        for seed in 0..20 {
            let reference = solo(Shape::Soft, &[], (sampled(seed), 60));
            let (out, stats) = speculative(Shape::Soft, &[], (sampled(seed), 60));
            same(&out, &reference);
            if stats.acceptance().is_some_and(|a| a < 1.0) {
                partial += 1;
            }
        }
        assert!(
            partial > 10,
            "the fixture must exercise rejections: {partial}"
        );
    }

    #[test]
    fn an_irregular_model_with_few_matches_still_commits_the_same_tokens() {
        for seed in 0..10 {
            let reference = solo(Shape::Hashy, &[], (sampled(seed), 50));
            let (out, _) = speculative(Shape::Hashy, &[], (sampled(seed), 50));
            same(&out, &reference);
        }
        let reference = solo(Shape::Hashy, &[], (Sampler::greedy(), 50));
        let (out, _) = speculative(Shape::Hashy, &[], (Sampler::greedy(), 50));
        same(&out, &reference);
    }

    #[test]
    fn an_end_token_inside_a_window_ends_the_job_there() {
        // The counting model emits 4, 5, 6, 7, 0 ...; 6 ends the job.
        let reference = solo(Shape::Sharp, &[6], (Sampler::greedy(), 100));
        let (out, _) = speculative(Shape::Sharp, &[6], (Sampler::greedy(), 100));
        same(&out, &reference);
        assert_eq!(out.finish, Some(DecodeFinish::Stop));
        assert_eq!(out.tokens.last(), Some(&6));
    }

    #[test]
    fn the_output_limit_cuts_a_window() {
        for max in 1..12 {
            let reference = solo(Shape::Sharp, &[], (Sampler::greedy(), max));
            let (out, _) = speculative(Shape::Sharp, &[], (Sampler::greedy(), max));
            same(&out, &reference);
            assert_eq!(out.tokens.len(), max as usize);
        }
    }

    #[test]
    fn the_context_limit_cuts_a_window() {
        // The cache ends a few positions after the prompt: a window must stop where the
        // one-row run stops, with the same finish.
        for room in 1..9 {
            let context = PROMPT.len() + room;
            let reference = solo_in(context, Shape::Sharp, &[], (Sampler::greedy(), 100));
            let (out, _) = speculative_in(context, Shape::Sharp, &[], (Sampler::greedy(), 100));
            same(&out, &reference);
            assert_eq!(out.finish, Some(DecodeFinish::Length), "room {room}");
        }
    }

    #[test]
    fn the_model_state_follows_the_committed_rows() {
        let mut lm = Lm::new(Shape::Sharp);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
        let mut generation = generation(Sampler::greedy(), 30);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let mut speculator = Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 7);
        for _ in 0..5 {
            speculator
                .decode(&mut session, &mut lm, &mut generation, &limits)
                .expect("step");
            // Every committed token but the pending one has been fed.
            assert_eq!(lm.fed(), session.history().len() - 1);
            assert_eq!(lm.fed, session.history()[..session.history().len() - 1]);
        }
    }

    #[test]
    fn the_hybrid_draft_takes_a_long_repeat_in_one_window() {
        let mut lm = Lm::new(Shape::Sharp);
        let mut session = DecodeSession::default();
        let prompt: Vec<u32> = (0..24).map(|i| i % 8).collect();
        session.prefill(&mut lm, &prompt, CONTEXT).expect("prefill");
        let mut generation = generation(Sampler::greedy(), 20);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let mut speculator = Speculator::new(RepeatDrafter::new((2, 8), (2, 7)), 7);
        let batch = speculator
            .decode(&mut session, &mut lm, &mut generation, &limits)
            .expect("step");
        assert_eq!(batch.tokens.len(), 8, "seven drafts and the bonus");
    }

    #[test]
    fn cost_model_rollback_ring_and_swa_spec_wire_into_speculator() {
        let mut lm = Lm::new(Shape::Sharp);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
        let mut generation = generation(Sampler::greedy(), 24);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let model = VerifyCostModel::with_buckets([(1, 10.0), (4, 11.0), (8, 12.0)], 0.5, 0.1);
        let ring = RecurrentRollbackRing::new(8).expect("ring");
        let swa = SwaRingSpec::new(64, 7).expect("swa");
        let mut speculator = Speculator::new(ScriptedDraft::new([7, 2, 7]), 7)
            .with_cost_model(model)
            .with_rollback_ring(ring)
            .with_swa_spec(swa, 72)
            .expect("swa fits");
        assert_eq!(speculator.swa_spec(), Some(swa));
        assert!(speculator.cost_model().is_some());
        speculator
            .cost_model_mut()
            .expect("cost model")
            .mark_layout_held(4);

        let lanes = [
            LaneOffer::from_ema(4, 0.85, 0.1, false),
            LaneOffer::from_ema(3, 0.70, 0.1, false),
        ];
        let batch_plan = speculator.plan_batch(&lanes, 8, &[4]).expect("plan");
        assert!(batch_plan.total_rows <= 8);

        let mut emitted = Vec::new();
        for _ in 0..20 {
            let batch = speculator
                .decode(&mut session, &mut lm, &mut generation, &limits)
                .expect("step");
            emitted.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        let reference = solo(Shape::Sharp, &[], (Sampler::greedy(), 24));
        assert_eq!(emitted, reference.tokens);
        assert!(
            lm.replays.iter().any(|p| p.replay_rows == 0),
            "full accepts emit zero-copy swap"
        );
        assert!(
            lm.replays.iter().any(|p| p.replay_rows > 0),
            "partial accept emits bounded replay plan"
        );
        let ring_stats = speculator.rollback_ring().expect("ring").stats();
        assert!(ring_stats.full_accepts >= 1);
        assert!(ring_stats.partial_replays >= 1);
    }

    #[test]
    fn exact_rejection_driver_matches_greedy_and_is_depth_invariant() {
        // Greedy run with exact rejection matches solo greedy decode bit-for-bit.
        let mut speculator =
            Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 7).with_exact_rejection();
        let out = drive(
            (CONTEXT, Shape::Sharp),
            &[],
            (Sampler::greedy(), 32),
            |session, lm, generation, limits| speculator.decode(session, lm, generation, limits),
        );
        same(&out, &solo(Shape::Sharp, &[], (Sampler::greedy(), 32)));

        // Non-greedy run with exact rejection produces valid tokens and respects stop tokens.
        let mut sampled_spec =
            Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 4).with_exact_rejection();
        let sampled_out = drive(
            (CONTEXT, Shape::Soft),
            &[6],
            (sampled(42), 40),
            |session, lm, generation, limits| sampled_spec.decode(session, lm, generation, limits),
        );
        assert!(!sampled_out.tokens.is_empty());
        assert!(sampled_out.finish.is_some());
    }

    #[test]
    fn adaptive_calibrates_t1_resets_acceptance_and_uses_greedy_window_path() {
        struct CountingGreedyLm {
            inner: Lm,
            greedy_windows: usize,
            logits_windows: usize,
        }
        impl TokenStepper for CountingGreedyLm {
            const OPERATION: &'static str = "counting_greedy_lm";
            fn feed(&mut self, token: u32) -> Result<()> {
                self.inner.feed(token)
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
                self.inner.logits(token)
            }
            fn fed(&self) -> usize {
                self.inner.fed()
            }
            fn reset(&mut self) -> Result<()> {
                self.inner.reset()
            }
        }
        impl WindowModel for CountingGreedyLm {
            fn run_window(&mut self, inputs: &[u32]) -> Result<()> {
                self.logits_windows += 1;
                self.inner.run_window(inputs)
            }
            fn run_window_greedy(&mut self, inputs: &[u32], _sampler_vocab: usize) -> Result<()> {
                self.greedy_windows += 1;
                self.inner.run_window(inputs)
            }
            fn draw(&mut self, row: usize, sampler: &mut Sampler, vocab: usize) -> Result<u32> {
                self.inner.draw(row, sampler, vocab)
            }
            fn commit_window(&mut self, commit: &Commit) -> Result<()> {
                self.inner.commit_window(commit)
            }
        }

        let mut lm = CountingGreedyLm {
            inner: Lm::new(Shape::Sharp),
            greedy_windows: 0,
            logits_windows: 0,
        };
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
        let mut generation = generation(Sampler::greedy(), 16);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        // Unseeded cost model (no bucket 1 yet): first decode measures T(1) via plain step,
        // then subsequent greedy steps use `run_window_greedy`. Use zero prior slope so the
        // microsecond CPU mock is not distorted by a GPU-scale millisecond slope prior.
        let mut spec = Speculator::new(ScriptedDraft::new([3, 3, 3, 3]), 4)
            .with_cost_model(VerifyCostModel::new(10.0, 0.0, 0.0));
        assert!(!spec.cost_model().unwrap().has_bucket(1));
        let first = spec
            .decode(&mut session, &mut lm, &mut generation, &limits)
            .expect("first step");
        assert_eq!(first.tokens.len(), 1);
        assert!(spec.cost_model().unwrap().has_bucket(1));
        assert_eq!(spec.timing().plain_calls, 1);

        let mut emitted = first.tokens;
        while emitted.len() < 16 {
            let batch = spec
                .decode(&mut session, &mut lm, &mut generation, &limits)
                .expect("step");
            emitted.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            emitted,
            solo(Shape::Sharp, &[], (Sampler::greedy(), 16)).tokens
        );
        assert!(
            lm.greedy_windows > 0,
            "greedy decode must use run_window_greedy"
        );
        assert_eq!(lm.logits_windows, 0);

        // `reset_acceptance` clears per-request EMA and standdown streak without dropping learned T(1).
        spec.standdown_streak = 9;
        spec.pos_reach_ema.fill(0.05);
        spec.reset_acceptance();
        assert_eq!(spec.standdown_streak, 0);
        assert!(spec.pos_reach_ema[0] > 0.7);
        assert!(spec.cost_model().unwrap().has_bucket(1));
    }

    #[test]
    fn exact_rejection_uses_run_window_exact_and_falls_back_when_ineligible() {
        use crate::family::speculate::exact_sample::{
            DraftProb, probs_from_logits, verify_speculative_chain,
        };

        struct CountingExactLm {
            inner: Lm,
            can_exact: bool,
            exact_windows: usize,
            exact_verdicts: usize,
            logits_windows: usize,
            row_logits_calls: usize,
        }
        impl TokenStepper for CountingExactLm {
            const OPERATION: &'static str = "counting_exact_lm";
            fn feed(&mut self, token: u32) -> Result<()> {
                self.inner.feed(token)
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
                self.inner.logits(token)
            }
            fn fed(&self) -> usize {
                self.inner.fed()
            }
            fn reset(&mut self) -> Result<()> {
                self.inner.reset()
            }
        }
        impl WindowModel for CountingExactLm {
            fn run_window(&mut self, inputs: &[u32]) -> Result<()> {
                self.logits_windows += 1;
                self.inner.run_window(inputs)
            }
            fn can_verify_rows_exact(
                &self,
                rows: usize,
                _sampler_vocab: usize,
                params: SamplingParams,
            ) -> bool {
                self.can_exact
                    && rows >= 2
                    && !params.is_greedy()
                    && params.top_k() == 0
                    && params.top_p() >= 1.0
                    && !params.has_distribution_truncation()
            }
            fn run_window_exact(
                &mut self,
                inputs: &[u32],
                _sampler_vocab: usize,
                _params: SamplingParams,
            ) -> Result<()> {
                self.exact_windows += 1;
                self.inner.run_window(inputs)
            }
            fn draw(&mut self, row: usize, sampler: &mut Sampler, vocab: usize) -> Result<u32> {
                self.inner.draw(row, sampler, vocab)
            }
            fn row_logits(&mut self, row: usize, vocab: usize) -> Result<Option<Vec<f32>>> {
                self.row_logits_calls += 1;
                self.inner.row_logits(row, vocab)
            }
            fn verify_rows_exact(
                &mut self,
                tokens: &[u32],
                pos: usize,
                sampler_vocab: usize,
                seed: u64,
                params: SamplingParams,
                eos: &[u32],
                limit: usize,
            ) -> Result<Option<ChainVerdict>> {
                self.exact_verdicts += 1;
                let mut target = Vec::with_capacity(tokens.len());
                for row in 0..tokens.len() {
                    let logits = self.inner.row_logits(row, sampler_vocab)?.expect("logits");
                    target.push(probs_from_logits(&logits, params)?);
                }
                let refs: Vec<&[f64]> = target.iter().map(Vec::as_slice).collect();
                let drafts = vec![DraftProb::OneHot; tokens.len() - 1];
                let verdict = verify_speculative_chain(
                    &tokens[1..],
                    &refs,
                    &drafts,
                    seed,
                    pos as u64,
                    limit,
                    |t| eos.contains(&t),
                )?;
                Ok(Some(verdict))
            }
            fn commit_window(&mut self, commit: &Commit) -> Result<()> {
                self.inner.commit_window(commit)
            }
        }

        let run = |can_exact, params| {
            let mut lm = CountingExactLm {
                inner: Lm::new(Shape::Sharp),
                can_exact,
                exact_windows: 0,
                exact_verdicts: 0,
                logits_windows: 0,
                row_logits_calls: 0,
            };
            let mut session = DecodeSession::default();
            session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
            let mut state = generation(Sampler::new(params, 7), 12);
            let limits = Limits {
                eos: &[],
                sampler_vocab: VOCAB,
                context_limit: CONTEXT,
            };
            let mut spec = Speculator::new(ScriptedDraft::new([3, 3, 3, 3]), 4)
                .with_exact_rejection()
                .with_cost_model(VerifyCostModel::new(10.0, 0.0, 0.0));
            let mut emitted = Vec::new();
            while emitted.len() < 12 {
                let batch = spec
                    .decode(&mut session, &mut lm, &mut state, &limits)
                    .expect("decode");
                emitted.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            (
                lm.exact_windows,
                lm.exact_verdicts,
                lm.logits_windows,
                lm.row_logits_calls,
                emitted,
            )
        };

        let plain = SamplingParams::new(0.8, 1.0, 0).expect("plain temp");
        let (ex_w, ex_v, lg_w, rl_calls, tokens) = run(true, plain);
        assert!(ex_w > 0, "expected run_window_exact calls");
        assert_eq!(ex_v, ex_w);
        assert_eq!(lg_w, 0, "eligible exact verify must skip run_window");
        assert_eq!(rl_calls, 0, "eligible exact verify must skip row_logits");
        assert_eq!(tokens.len(), 12);

        let top_k = SamplingParams::new(0.8, 1.0, 4).expect("top_k");
        let (ex_w, _, lg_w, _, _) = run(true, top_k);
        assert_eq!(ex_w, 0);
        assert!(lg_w > 0);

        let top_p = SamplingParams::new(0.8, 0.9, 0).expect("top_p");
        let (ex_w, _, lg_w, _, _) = run(true, top_p);
        assert_eq!(ex_w, 0);
        assert!(lg_w > 0);

        let (ex_w, _, lg_w, _, tokens_fb) = run(false, plain);
        assert_eq!(ex_w, 0);
        assert!(lg_w > 0);
        assert_eq!(tokens, tokens_fb);
    }

    #[test]
    fn a_priced_ngram_drafter_stands_down_to_the_plain_step_when_a_row_costs_more_than_it_wins() {
        // `k = 0` is a first-class candidate: with a curve whose every extra row costs far more
        // than the token it can win, the priced n-gram drafter must emit exactly the plain step's
        // tokens and spend its steps on plain decode.
        let mut lm = Lm::new(Shape::Sharp);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
        let mut state = generation(Sampler::greedy(), 24);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let curve = VerifyCostModel::with_buckets(
            [(1, 16.0), (2, 400.0), (3, 800.0), (4, 1200.0)],
            400.0,
            0.0,
        );
        let mut spec =
            Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 3).with_cost_model(curve);
        let mut emitted = Vec::new();
        while emitted.len() < 24 {
            let batch = spec
                .decode(&mut session, &mut lm, &mut state, &limits)
                .expect("decode");
            emitted.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            emitted,
            solo(Shape::Sharp, &[], (Sampler::greedy(), 24)).tokens
        );
        let timing = spec.timing();
        assert!(
            timing.depth_counts[0] > 0,
            "the pricer must choose the plain step, got depth_counts={:?}",
            timing.depth_counts
        );
        assert!(
            timing.depth_counts[1..].iter().sum::<u64>() < timing.depth_counts[0],
            "an unprofitable curve must keep most steps plain, got depth_counts={:?}",
            timing.depth_counts
        );
        assert!(spec.stats.line().contains("stand_down_adaptive="));
    }

    #[test]
    fn adaptive_upward_probe_standdown_backoff_and_staleness_refresh() {
        // 1. Upward probe: seed cost model favoring k=2 over k=3 initially (low stale pos_reach[2]),
        // with a sharp drafter that gets 100% acceptance so full_accept_streak >= 2 climbs to k=3+.
        let mut lm = Lm::new(Shape::Sharp);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
        let mut gen1 = generation(Sampler::greedy(), 24);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let mut cm = VerifyCostModel::with_buckets(
            [(1, 16.0), (2, 20.0), (3, 25.0), (4, 28.0), (5, 32.0)],
            4.0,
            0.0,
        );
        cm.mark_layout_held(1);
        cm.mark_layout_held(3);
        cm.mark_layout_held(4);
        let mut spec = Speculator::new(ScriptedDraft::new([4; 24]), 4).with_cost_model(cm);
        // Simulate stale low tail estimate at pos 2 and 3 (e.g. from an earlier hard passage).
        spec.request_windows = 4;
        spec.pos_reach_ema = vec![0.90, 0.85, 0.05, 0.05];
        spec.draft_ms_ema = 5.0;

        let mut emitted = Vec::new();
        while emitted.len() < 24 {
            let batch = spec
                .decode(&mut session, &mut lm, &mut gen1, &limits)
                .expect("decode");
            emitted.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            emitted,
            solo(Shape::Sharp, &[], (Sampler::greedy(), 24)).tokens
        );
        assert!(
            spec.timing().upward_probes > 0,
            "full acceptance must trigger bounded upward depth probe"
        );
        assert!(
            spec.timing().depth_counts[3] + spec.timing().depth_counts[4] > 0,
            "upward probe must reach k=3 or k=4, got depth_counts={:?}",
            spec.timing().depth_counts
        );
        assert!(
            spec.pos_reach_ema[2] > 0.25,
            "stale tail reach must recover after probing, got {:?}",
            spec.pos_reach_ema
        );

        // 2. Stand-down backoff: a drafter that never matches (always wrong token) backs off
        // 4 -> 8 -> 16 instead of repeatedly probing every 4 tokens.
        struct AlwaysWrongDraft;
        impl Drafter for AlwaysWrongDraft {
            fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal> {
                let last = *history.last().unwrap_or(&0);
                let wrong = (last + 5) % (VOCAB as u32);
                Ok(Proposal {
                    tokens: vec![wrong; room],
                    scores: Vec::new(),
                })
            }
            fn observe(&mut self, _window: &Window, _accepted: &Accepted) -> Result<()> {
                Ok(())
            }
        }
        let mut lm2 = Lm::new(Shape::Sharp);
        let mut session2 = DecodeSession::default();
        session2
            .prefill(&mut lm2, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen2 = generation(Sampler::greedy(), 40);
        let cm2 = VerifyCostModel::with_buckets([(1, 16.0), (2, 22.0), (3, 27.0)], 5.0, 0.0);
        let mut spec2 = Speculator::new(AlwaysWrongDraft, 2).with_cost_model(cm2);
        spec2.request_windows = 4;
        spec2.pos_reach_ema = vec![0.05, 0.02];
        spec2.draft_ms_ema = 6.0;
        while spec2
            .decode(&mut session2, &mut lm2, &mut gen2, &limits)
            .expect("decode")
            .finish
            .is_none()
        {}
        assert!(
            spec2.standdown_probe_interval >= ADAPTIVE_EXPLORE_MAX,
            "unproductive stand-down probes must back off to max interval, got {}",
            spec2.standdown_probe_interval
        );
        assert!(
            spec2.timing().standdown_probes <= 4,
            "bounded backoff must cap probe count on 40 unproductive tokens, got {}",
            spec2.timing().standdown_probes
        );
    }

    #[test]
    fn speculative_standdown_resolves_pending_state_before_answer_phase_transition() {
        use crate::tokenizer::{ChatProtocol, toolcall::Start};

        let mut lm = Lm::new(Shape::Sharp);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");

        let mut gen_spec = generation(Sampler::greedy(), 8).with_answer_phase_transition(
            Start::Reasoning,
            ChatProtocol::GENERIC,
            vec![6, 7],
            4,
        );
        let drafter = RepeatDrafter::new((2, 0), (4, 0));
        let mut speculator = Speculator::new(drafter, 4);
        let limits = Limits {
            eos: &[],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let mut spec_tokens = Vec::new();
        loop {
            let batch = speculator
                .decode(&mut session, &mut lm, &mut gen_spec, &limits)
                .expect("decode");
            spec_tokens.extend_from_slice(&batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }

        // Compare against plain serial decode under the exact same GenerationState transition config.
        let mut lm_solo = Lm::new(Shape::Sharp);
        let mut sess_solo = DecodeSession::default();
        sess_solo
            .prefill(&mut lm_solo, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_solo = generation(Sampler::greedy(), 8).with_answer_phase_transition(
            Start::Reasoning,
            ChatProtocol::GENERIC,
            vec![6, 7],
            4,
        );
        let mut solo_tokens = Vec::new();
        loop {
            let b = sess_solo
                .decode(&mut lm_solo, &mut gen_solo, &limits)
                .expect("solo decode");
            solo_tokens.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }

        assert_eq!(spec_tokens.len(), 8);
        assert_eq!(spec_tokens, solo_tokens);
        assert_eq!(session.history(), sess_solo.history());
        assert_eq!(&spec_tokens[4..6], &[6, 7]);

        // AdaptiveEarlyL1 speculative parity: must stand down before crossing 0.75 * limit so
        // speculative drafting cannot overshoot the causal L1 trigger point.
        let mut lm_adapt_spec = Lm::new(Shape::Sharp);
        let mut sess_adapt_spec = DecodeSession::default();
        sess_adapt_spec
            .prefill(&mut lm_adapt_spec, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_adapt_spec = generation(Sampler::greedy(), 12).with_answer_phase_adaptive(
            Start::Reasoning,
            ChatProtocol::GENERIC,
            vec![6, 7],
            3,
        );
        let mut lm_adapt_solo = Lm::new(Shape::Sharp);
        let mut sess_adapt_solo = DecodeSession::default();
        sess_adapt_solo
            .prefill(&mut lm_adapt_solo, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_adapt_solo = generation(Sampler::greedy(), 12).with_answer_phase_adaptive(
            Start::Reasoning,
            ChatProtocol::GENERIC,
            vec![6, 7],
            3,
        );
        for _ in 0..4 {
            gen_adapt_spec.record_text_piece("Wait let me re-verify step x = 42 again.\n");
            gen_adapt_solo.record_text_piece("Wait let me re-verify step x = 42 again.\n");
        }
        let mut adapt_speculator = Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 4);
        let mut adapt_spec_tokens = Vec::new();
        loop {
            let b = adapt_speculator
                .decode(
                    &mut sess_adapt_spec,
                    &mut lm_adapt_spec,
                    &mut gen_adapt_spec,
                    &limits,
                )
                .expect("adapt spec decode");
            adapt_spec_tokens.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        let mut adapt_solo_tokens = Vec::new();
        loop {
            let b = sess_adapt_solo
                .decode(&mut lm_adapt_solo, &mut gen_adapt_solo, &limits)
                .expect("adapt solo decode");
            adapt_solo_tokens.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(adapt_spec_tokens, adapt_solo_tokens);
        // 0.75 * 12 = 9 generated tokens -> [6, 7] injects at index 9..11 (exact match, 0 overshoot).
        assert_eq!(&adapt_spec_tokens[9..11], &[6, 7]);
    }

    #[test]
    fn speculative_standdown_min_tokens_sampling_extensions_preserve_transition_and_committed_state()
     {
        use crate::tokenizer::{ChatProtocol, toolcall::Start};

        let params = SamplingParams::new(0.85, 0.95, 6)
            .expect("params")
            .with_penalties(0.25, 0.35)
            .expect("penalties")
            .with_extensions(0.05, 0.85, 1.15)
            .expect("extensions");
        let make_sampler = || Sampler::new(params, 42);

        let mut lm = Lm::new(Shape::Soft);
        let mut session = DecodeSession::default();
        session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
        let mut gen_spec = generation(make_sampler(), 8)
            .with_min_tokens(5)
            .with_answer_phase_transition(Start::Reasoning, ChatProtocol::GENERIC, vec![6, 7], 4);
        let drafter = RepeatDrafter::new((2, 0), (4, 0));
        let mut speculator = Speculator::new(drafter, 4);
        let limits = Limits {
            eos: &[0, 4],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };

        let mut spec_tokens = Vec::new();
        let mut rng_before_transition = None;
        let mut digest_before_transition = None;
        let mut saw_transition = false;
        loop {
            let pre_rng = gen_spec.sampler.rng_state();
            let pre_digest = gen_spec.sampler.state_digest();
            let batch = speculator
                .decode(&mut session, &mut lm, &mut gen_spec, &limits)
                .expect("spec decode");
            if batch.tokens.as_slice() == [6, 7] {
                rng_before_transition = Some((pre_rng, gen_spec.sampler.rng_state()));
                digest_before_transition = Some((pre_digest, gen_spec.sampler.state_digest()));
                saw_transition = true;
            }
            spec_tokens.extend_from_slice(&batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert!(
            saw_transition,
            "expected [6, 7] transition batch: {spec_tokens:?}"
        );
        let (rng_pre, rng_post) = rng_before_transition.unwrap();
        assert_eq!(
            rng_pre, rng_post,
            "transition injection must preserve RNG state"
        );
        let (dig_pre, dig_post) = digest_before_transition.unwrap();
        assert_ne!(
            dig_pre, dig_post,
            "transition injection must record penalty/repetition state"
        );
        assert_eq!(&spec_tokens[4..6], &[6, 7]);
        assert!(
            spec_tokens.iter().take(5).all(|t| !limits.eos.contains(t)),
            "min_tokens=5 must suppress EOS before floor: {spec_tokens:?}"
        );

        let mut lm_solo = Lm::new(Shape::Soft);
        let mut sess_solo = DecodeSession::default();
        sess_solo
            .prefill(&mut lm_solo, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_solo = generation(make_sampler(), 8)
            .with_min_tokens(5)
            .with_answer_phase_transition(Start::Reasoning, ChatProtocol::GENERIC, vec![6, 7], 4);
        let mut solo_tokens = Vec::new();
        loop {
            let b = sess_solo
                .decode(&mut lm_solo, &mut gen_solo, &limits)
                .expect("solo decode");
            solo_tokens.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }

        assert_eq!(spec_tokens, solo_tokens);
        assert_eq!(session.history(), sess_solo.history());
        assert_eq!(gen_spec.sampler.rng_state(), gen_solo.sampler.rng_state());
        assert_eq!(
            gen_spec.sampler.state_digest(),
            gen_solo.sampler.state_digest()
        );
    }

    #[test]
    fn speculator_enforces_lazy_grammar_and_sampling_modifiers_with_exact_solo_parity() {
        use crate::tokenizer::{
            AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        // Trigger [4, 5], mask unconstrained choice 6 down to [0], close on 1, then stop on EOS 7.
        let make_ctrl = || {
            LazyGrammarController::new(
                LazyGrammarConfig::new(VOCAB, 7, vec![4, 5]).with_reenter(false),
                AllowedTokenSet::new(vec![0], vec![1]),
            )
            .into_boxed()
        };

        let limits = Limits {
            eos: &[7],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };

        // Greedy exact-rejection + constrained speculator must stand down from device greedy &
        // exact rejection and produce bit-exact tokens, grammar state, and logprobs vs solo.
        let make_greedy = || {
            Sampler::greedy()
                .with_logprobs(Some(2))
                .expect("logprobs")
                .with_lazy_grammar(make_ctrl())
        };
        let mut lm_spec = Lm::new(Shape::Sharp);
        let mut sess_spec = DecodeSession::default();
        sess_spec
            .prefill(&mut lm_spec, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_spec = generation(make_greedy(), 10);
        let mut spec = Speculator::new(ScriptedDraft::new([2, 0, 1]), 3).with_exact_rejection();
        let mut spec_tokens = Vec::new();
        loop {
            let batch = spec
                .decode(&mut sess_spec, &mut lm_spec, &mut gen_spec, &limits)
                .expect("spec decode");
            spec_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            lm_spec.greedy_windows, 0,
            "constrained speculative windows must bypass run_window_greedy"
        );
        assert!(lm_spec.logits_windows > 0);

        let mut lm_solo = Lm::new(Shape::Sharp);
        let mut sess_solo = DecodeSession::default();
        sess_solo
            .prefill(&mut lm_solo, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_solo = generation(make_greedy(), 10);
        let mut solo_tokens = Vec::new();
        loop {
            let batch = sess_solo
                .decode(&mut lm_solo, &mut gen_solo, &limits)
                .expect("solo decode");
            solo_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(spec_tokens, vec![4, 5, 0, 1, 7]);
        assert_eq!(spec_tokens, solo_tokens);
        assert_eq!(sess_spec.history(), sess_solo.history());
        assert_eq!(gen_spec.sampler.rng_state(), gen_solo.sampler.rng_state());
        assert_eq!(
            gen_spec.sampler.state_digest(),
            gen_solo.sampler.state_digest()
        );
        assert_eq!(
            gen_spec.sampler.grammar_state_digest(),
            gen_solo.sampler.grammar_state_digest()
        );
        assert_eq!(
            gen_spec.sampler.grammar_phase(),
            Some(&GrammarPhase::Finished)
        );
        assert_eq!(
            gen_spec.sampler.take_logprobs(),
            gen_solo.sampler.take_logprobs()
        );

        // Sampled + penalties + logit_bias + logprobs under lazy grammar on Soft logits.
        let make_sampled = || {
            let params = SamplingParams::new(0.85, 0.9, 4)
                .expect("params")
                .with_penalties(0.25, 0.35)
                .expect("penalties")
                .with_repetition_penalty(1.15)
                .expect("rep penalty");
            Sampler::new(params, 99)
                .with_logit_bias(vec![(6, 1.5)])
                .expect("bias")
                .with_logprobs(Some(3))
                .expect("logprobs")
                .with_lazy_grammar(make_ctrl())
        };
        let mut lm_s_spec = Lm::new(Shape::Soft);
        let mut sess_s_spec = DecodeSession::default();
        sess_s_spec
            .prefill(&mut lm_s_spec, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_s_spec = generation(make_sampled(), 10);
        let mut spec_s = Speculator::new(RepeatDrafter::new((2, 0), (4, 0)), 3);
        let mut s_spec_tokens = Vec::new();
        loop {
            let batch = spec_s
                .decode(&mut sess_s_spec, &mut lm_s_spec, &mut gen_s_spec, &limits)
                .expect("spec sampled decode");
            s_spec_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        let mut lm_s_solo = Lm::new(Shape::Soft);
        let mut sess_s_solo = DecodeSession::default();
        sess_s_solo
            .prefill(&mut lm_s_solo, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_s_solo = generation(make_sampled(), 10);
        let mut s_solo_tokens = Vec::new();
        loop {
            let batch = sess_s_solo
                .decode(&mut lm_s_solo, &mut gen_s_solo, &limits)
                .expect("solo sampled decode");
            s_solo_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(s_spec_tokens, s_solo_tokens);
        assert_eq!(sess_s_spec.history(), sess_s_solo.history());
        assert_eq!(
            gen_s_spec.sampler.rng_state(),
            gen_s_solo.sampler.rng_state()
        );
        assert_eq!(
            gen_s_spec.sampler.state_digest(),
            gen_s_solo.sampler.state_digest()
        );
        assert_eq!(
            gen_s_spec.sampler.grammar_state_digest(),
            gen_s_solo.sampler.grammar_state_digest()
        );
        assert_eq!(
            gen_s_spec.sampler.take_logprobs(),
            gen_s_solo.sampler.take_logprobs()
        );
    }

    #[test]
    fn speculator_rolls_back_sampler_and_ring_on_draw_or_commit_error_and_bounds_checkpoints() {
        use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

        let make_ctrl = || {
            LazyGrammarController::new(
                LazyGrammarConfig::new(VOCAB, 7, vec![4]),
                AllowedTokenSet::new(vec![0, 1, 2, 3, 4, 5, 6], vec![]),
            )
            .into_boxed()
        };
        let make_sampler = || {
            let params = SamplingParams::new(0.8, 0.95, 4)
                .expect("params")
                .with_penalties(0.3, 0.2)
                .expect("penalties");
            Sampler::new(params, 777)
                .with_logprobs(Some(2))
                .expect("logprobs")
                .with_lazy_grammar(make_ctrl())
        };
        let limits = Limits {
            eos: &[7],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };

        // 1. Run 24 consecutive windows under active grammar + logprobs (> MAX_GRAMMAR_CHECKPOINTS
        // = 16) to prove checkpoints clear cleanly on commit without exhausting capacity.
        let mut lm_many = Lm::new(Shape::Sharp);
        let mut sess_many = DecodeSession::default();
        sess_many
            .prefill(&mut lm_many, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_many = generation(make_sampler(), 24);
        let mut spec_many = Speculator::new(ScriptedDraft::new([5, 6]), 2)
            .with_rollback_ring(RecurrentRollbackRing::new(8).expect("ring"));
        let mut emitted = Vec::new();
        for _ in 0..24 {
            let b = spec_many
                .decode(&mut sess_many, &mut lm_many, &mut gen_many, &limits)
                .expect("unbounded window sequence must clear checkpoints");
            emitted.extend(b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(emitted.len(), 24);

        // 2. Mid-window draw error on row 1 (after row 0 already mutated RNG, grammar, counts,
        // and logprobs) and commit_window error must both restore pre-window sampler & ring state.
        for inject_commit in [false, true] {
            let mut lm = Lm::new(Shape::Sharp);
            if inject_commit {
                lm.fail_commit = true;
            } else {
                lm.fail_draw_row = Some(1);
            }
            let mut session = DecodeSession::default();
            session.prefill(&mut lm, &PROMPT, CONTEXT).expect("prefill");
            // Pending token is 3 -> sharp model draws 4, firing trigger [4] on row 0, and draft
            // matches 4 -> row 1 runs and hits failure before commit.
            let mut gen_state = generation(make_sampler(), 8);
            let pre_rng = gen_state.sampler.rng_state();
            let pre_digest = gen_state.sampler.state_digest();
            let pre_grammar = gen_state.sampler.grammar_state_digest();
            let pre_phase = gen_state.sampler.grammar_phase().cloned();
            let mut spec = Speculator::new(ScriptedDraft::new([4, 5]), 2)
                .with_rollback_ring(RecurrentRollbackRing::new(8).expect("ring"));
            let err = spec
                .decode(&mut session, &mut lm, &mut gen_state, &limits)
                .expect_err("injected mid-window failure");
            assert!(matches!(err, EngError::Backend { .. }), "{err:?}");
            assert_eq!(gen_state.sampler.rng_state(), pre_rng);
            assert_eq!(gen_state.sampler.state_digest(), pre_digest);
            assert_eq!(gen_state.sampler.grammar_state_digest(), pre_grammar);
            assert_eq!(gen_state.sampler.grammar_phase(), pre_phase.as_ref());
            assert!(gen_state.sampler.take_logprobs().is_empty());
            assert!(
                spec.rollback_ring
                    .as_mut()
                    .expect("ring")
                    .begin_verify_rows(12, &[3, 4])
                    .is_ok(),
                "aborted verification must release active_verify_rows"
            );
        }
    }

    #[test]
    fn speculator_rejects_drafts_and_stops_on_fully_masked_grammar_row() {
        use crate::tokenizer::{
            AllowedTokenSet, DecodeFinish, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        let limits = Limits {
            eos: &[7],
            sampler_vocab: VOCAB,
            context_limit: CONTEXT,
        };
        let make_ctrl = |eos: u32| {
            LazyGrammarController::new(
                LazyGrammarConfig::new(VOCAB, eos, vec![4]).with_reenter(false),
                AllowedTokenSet::new(vec![], vec![]),
            )
            .into_boxed()
        };

        // Row 0 draws 4 (matching draft 0) and enters Constrained with an empty mask; row 1
        // substitutes EOS 7, rejects remaining drafts [5, 6], and stops cleanly matching solo.
        let mut lm_spec = Lm::new(Shape::Sharp);
        let mut sess_spec = DecodeSession::default();
        sess_spec
            .prefill(&mut lm_spec, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_spec = generation(Sampler::greedy().with_lazy_grammar(make_ctrl(7)), 10);
        let mut spec = Speculator::new(ScriptedDraft::new([4, 5, 6]), 3);
        let spec_batch = spec
            .decode(&mut sess_spec, &mut lm_spec, &mut gen_spec, &limits)
            .expect("spec decode");
        assert_eq!(spec_batch.tokens, vec![4, 7]);
        assert_eq!(spec_batch.finish, Some(DecodeFinish::Stop));
        assert_eq!(
            gen_spec.sampler.grammar_phase(),
            Some(&GrammarPhase::Finished)
        );

        let mut lm_solo = Lm::new(Shape::Sharp);
        let mut sess_solo = DecodeSession::default();
        sess_solo
            .prefill(&mut lm_solo, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_solo = generation(Sampler::greedy().with_lazy_grammar(make_ctrl(7)), 10);
        let mut solo_tokens = Vec::new();
        loop {
            let b = sess_solo
                .decode(&mut lm_solo, &mut gen_solo, &limits)
                .expect("solo decode");
            solo_tokens.extend(b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(spec_batch.tokens, solo_tokens);
        assert_eq!(
            gen_spec.sampler.grammar_state_digest(),
            gen_solo.sampler.grammar_state_digest()
        );

        // Negative control: out-of-vocab EOS fails row 1 with BadRequest and rolls back grammar
        // state to pre-window Unconstrained without committing draft 0.
        let mut lm_err = Lm::new(Shape::Sharp);
        let mut sess_err = DecodeSession::default();
        sess_err
            .prefill(&mut lm_err, &PROMPT, CONTEXT)
            .expect("prefill");
        let mut gen_err = generation(
            Sampler::greedy().with_lazy_grammar(make_ctrl(VOCAB as u32)),
            10,
        );
        let pre_phase = gen_err.sampler.grammar_phase().cloned();
        let pre_grammar = gen_err.sampler.grammar_state_digest();
        let mut spec_err = Speculator::new(ScriptedDraft::new([4, 5, 6]), 3)
            .with_rollback_ring(RecurrentRollbackRing::new(8).expect("ring"));
        let err = spec_err
            .decode(&mut sess_err, &mut lm_err, &mut gen_err, &limits)
            .expect_err("unusable EOS on empty mask must fail");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        assert_eq!(gen_err.sampler.grammar_phase(), pre_phase.as_ref());
        assert_eq!(gen_err.sampler.grammar_state_digest(), pre_grammar);
    }
}
