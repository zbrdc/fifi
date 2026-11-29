//! One speculative decode step: draft, run a window, accept, commit.
//!
//! The step replaces `DecodeSession::decode` for a job whose engine has speculation on. It
//! publishes the same tokens a one-row `decode` loop would, several per call. When there is no
//! draft, or no room for one, it calls the one-row `decode`, so a stand-down is the plain path.

use std::sync::Arc;
use std::time::Instant;

use super::{
    accept::{Accepted, accept_run},
    exact_sample::{DraftProb, probs_from_logits, verify_speculative_chain},
    planner::{LaneOffer, RowPlan, VerifyCostModel},
    repeat::RepeatIndex,
    rollback::{RecurrentRollbackRing, ReplayPlan, SwaRingSpec},
    stats::{SpecStats, StandDown},
    window::{Commit, Window, drafts_allowed},
};
use crate::{
    EngError,
    family::{
        executor::GenerationState,
        sampler::Sampler,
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

/// The target operations shared by a model-conditioned draft.
pub(crate) trait DraftOutput {
    fn embedding(&self, token: u32) -> Result<Vec<f32>>;
    fn project(&self, hidden: &[f32]) -> Result<Vec<f32>>;

    /// Projects a batch of hidden rows to vocabulary logits. Backends with batched GPU GEMV
    /// override this to project all draft positions in one kernel launch.
    fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        hidden.iter().map(|row| self.project(row)).collect()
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

/// Features of all committed inputs, in position order. The pending token in the
/// session has not been fed and does not appear in these rows.
pub(crate) struct TargetConditioning<'a> {
    pub(crate) features: &'a [Arc<[f32]>],
    /// Changes whenever the committed stream can diverge at an existing position.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) lineage: &'a Arc<()>,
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

    /// Draws the token of window row `row` with `sampler`, from the first `sampler_vocab` logits.
    fn draw(&mut self, row: usize, sampler: &mut Sampler, sampler_vocab: usize) -> Result<u32>;

    /// Optional target logits row for exact speculative rejection sampling.
    fn row_logits(&mut self, _row: usize, _sampler_vocab: usize) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Optional hook notified with the rollback ring's `ReplayPlan` after verification.
    fn apply_replay_plan(&mut self, _plan: &ReplayPlan) -> Result<()> {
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

/// Accumulated wall-clock phase timings for speculative decoding telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SpecTiming {
    pub(crate) draft_ms: f64,
    pub(crate) draft_calls: u64,
    pub(crate) verify_ms: f64,
    pub(crate) verify_calls: u64,
    pub(crate) plain_ms: f64,
    pub(crate) plain_calls: u64,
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
}

/// Stand-down streak interval before probing one draft step to let EMA recover.
const ADAPTIVE_EXPLORE_INTERVAL: u32 = 16;

fn default_pos_reach(max_drafts: usize) -> Vec<f64> {
    let mut reach = Vec::with_capacity(max_drafts);
    let mut p = 1.0f64;
    for _ in 0..max_drafts {
        p *= 0.70;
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
    draft_ms_ema: f64,
    standdown_streak: u32,
    rollback_ring: Option<RecurrentRollbackRing>,
    swa_spec: Option<SwaRingSpec>,
    exact_rejection: bool,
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
            accept_rate_ema: 0.65,
            pos_reach_ema: default_pos_reach(max_drafts),
            draft_ms_ema: 0.0,
            standdown_streak: 0,
            rollback_ring: None,
            swa_spec: None,
            exact_rejection: false,
        }
    }

    /// Resets per-request acceptance state between independent prompts while preserving learned
    /// hardware verification timings (`cost_model` and `draft_ms_ema`).
    pub(crate) fn reset_acceptance(&mut self) {
        self.accept_rate_ema = 0.65;
        self.pos_reach_ema = default_pos_reach(self.max_drafts);
        self.standdown_streak = 0;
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
        let target_room = if let Some(cost_model) = &self.cost_model {
            // Measure real T(1) on the first token if no single-row baseline has been observed yet,
            // preventing a stale prior_base_ms from distorting slope or causing false stand-downs.
            if !cost_model.has_bucket(1) {
                return self.plain(StandDown::Adaptive, session, model, generation, limits);
            }
            let explore = self.standdown_streak >= ADAPTIVE_EXPLORE_INTERVAL;
            let offer = if self.stats.windows >= 2 {
                let reach: Vec<f64> = self.pos_reach_ema.iter().copied().take(room).collect();
                LaneOffer::from_reach(reach, self.draft_ms_ema, explore)
            } else {
                LaneOffer::from_ema(room, self.accept_rate_ema, self.draft_ms_ema, explore)
            };
            let choice = cost_model.choose_depth(&offer, room);
            if choice.drafts == 0 {
                self.standdown_streak = self.standdown_streak.saturating_add(1);
                return self.plain(StandDown::Adaptive, session, model, generation, limits);
            }
            choice.drafts
        } else {
            room
        };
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
        if let Some(cost_model) = &self.cost_model
            && proposal.scores.len() == proposal.tokens.len()
        {
            let probs: Vec<f64> = proposal
                .scores
                .iter()
                .map(|&s| 1.0 / (1.0 + (-f64::from(s)).exp()))
                .collect();
            let offer = LaneOffer::from_confidences(&probs, self.draft_ms_ema, false);
            let choice = cost_model.choose_depth(&offer, target_room);
            if choice.drafts == 0 {
                self.standdown_streak = self.standdown_streak.saturating_add(1);
                return self.plain(StandDown::Adaptive, session, model, generation, limits);
            }
            proposal.tokens.truncate(choice.drafts);
            proposal.scores.truncate(choice.drafts);
        }
        self.standdown_streak = 0;
        let pending = session.checked_pending()?;
        let base_pos = model.fed();
        let window = Window::new(base_pos, proposal.tokens, proposal.scores);
        let inputs = window.input(pending);
        if let Some(ring) = &mut self.rollback_ring {
            ring.begin_verify_rows(base_pos, &inputs)?;
        }
        let verify_start = Instant::now();
        let greedy_fast = generation.sampler.is_greedy()
            && !generation.sampler.capture_armed()
            && !self.exact_rejection;
        let run_res = if greedy_fast {
            model.run_window_greedy(&inputs, limits.sampler_vocab)
        } else {
            model.run_window(&inputs)
        };
        if let Err(err) = run_res {
            if let Some(ring) = &mut self.rollback_ring {
                ring.abort_verify();
            }
            return Err(err);
        }
        let left = generation
            .remaining_tokens()
            .map_or(usize::MAX, |tokens| tokens as usize);
        let accepted = self.verify_window(&window, base_pos, left, model, generation, limits)?;
        if let Some(ring) = &mut self.rollback_ring {
            let plan = ring.commit(accepted.rows_kept(), window.rows())?;
            model.apply_replay_plan(&plan)?;
        }
        model.commit_window(&window.commit(&accepted)?)?;
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        self.timing.verify_ms += verify_ms;
        self.timing.verify_calls += 1;
        if let Some(cost_model) = &mut self.cost_model
            && verify_ms > 0.0
        {
            cost_model.record_step(window.rows(), verify_ms);
        }
        let n_drafts = window.drafts().len();
        let n_acc = accepted.drafts_accepted();
        let rate = n_acc as f64 / n_drafts.max(1) as f64;
        self.accept_rate_ema = 0.7 * self.accept_rate_ema + 0.3 * rate;
        if self.pos_reach_ema.len() < n_drafts {
            self.pos_reach_ema.resize(n_drafts, rate);
        }
        for j in 0..n_drafts {
            let survived = if j < n_acc { 1.0 } else { 0.0 };
            self.pos_reach_ema[j] = 0.88 * self.pos_reach_ema[j] + 0.12 * survived;
        }
        // When every proposed draft is accepted, extrapolate the unobserved tail upward so
        // adaptive depth selection can expand on high-acceptance workloads (e.g. math/code).
        if n_acc == n_drafts && n_drafts > 0 && n_drafts < self.pos_reach_ema.len() {
            let cond = self.pos_reach_ema[n_drafts - 1]
                .powf(1.0 / n_drafts as f64)
                .clamp(0.45, 0.92);
            for j in n_drafts..self.pos_reach_ema.len() {
                let ext = self.pos_reach_ema[j - 1] * cond;
                self.pos_reach_ema[j] = 0.88 * self.pos_reach_ema[j] + 0.12 * ext;
            }
        }
        // Maintain monotonic non-increasing reach curve across all positions.
        for j in 1..self.pos_reach_ema.len() {
            if self.pos_reach_ema[j] > self.pos_reach_ema[j - 1] {
                self.pos_reach_ema[j] = self.pos_reach_ema[j - 1];
            }
        }
        self.drafter.observe(&window, &accepted)?;
        if self.adaptive_drafts {
            generation
                .draft_budget
                .observe(self.max_drafts, n_drafts, n_acc);
        }
        self.stats.window(window.rows(), accepted.rows_kept());
        session.finish_decode_tokens(model, generation, limits, &accepted.tokens)
    }

    fn verify_window<M: WindowModel>(
        &self,
        window: &Window,
        base_pos: usize,
        limit: usize,
        model: &mut M,
        generation: &mut GenerationState,
        limits: &Limits<'_>,
    ) -> Result<Accepted> {
        if self.exact_rejection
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
        self.timing.plain_ms += elapsed_ms;
        self.timing.plain_calls += 1;
        if let Some(cost_model) = &mut self.cost_model
            && elapsed_ms > 0.0
        {
            cost_model.record_step(1, elapsed_ms);
        }
        Ok(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    }

    impl Lm {
        fn new(shape: Shape) -> Self {
            Self {
                shape,
                fed: Vec::new(),
                window: Vec::new(),
                replays: Vec::new(),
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
            self.window = inputs.to_vec();
            Ok(())
        }

        fn draw(&mut self, row: usize, sampler: &mut Sampler, vocab: usize) -> Result<u32> {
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
        assert!(spec.pos_reach_ema[0] > 0.6);
        assert!(spec.cost_model().unwrap().has_bucket(1));
    }
}
