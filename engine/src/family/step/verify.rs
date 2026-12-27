//! Shared multi-row speculative verification adapter, recurrent rollback, and round coordinator
//! over any `family::step` backend.
//!
//! [`StepVerifyBackend`] defines the minimal model-side contract for feeding rows, decoding a
//! single logits row, evaluating a multi-row speculative verify window, and snapshotting/restoring
//! non-positional recurrent state. [`StepWindowModel`] implements both [`TokenStepper`] and
//! [`WindowModel`] over any [`StepVerifyBackend`]:
//!
//! - guards sliding-window attention rings via [`SwaRingSpec::allows_verify_window`] before
//!   mutating backend state;
//! - snapshots pre-window recurrent state via `keep` when `kept_bytes() > 0` and tracks transitions
//!   in an optional 3-slot [`RecurrentRollbackRing`];
//! - commits full accepts at zero rollback cost, and on partial or single-row accepts restores the
//!   pre-window snapshot via `put_back` and replays only the accepted input prefix via `feed_rows`
//!   so recurrent state matches sequential one-row execution bit-for-bit;
//! - routes uncaptured greedy draws through [`StepVerifyBackend::certified_greedy_row`] when
//!   available and exposes per-row logits via [`WindowModel::row_logits`] for exact speculative
//!   rejection sampling;
//! - latches failure on any backend error, clears pending window state, and forces a full backend
//!   reset with a generation increment on the next `reset`.
//!
//! The test-only [`StepVerifyCoordinator`] ties [`VerifyCostModel`], [`InFlightPipeline`], and an optional
//! [`CertifiedHeadScreen`] together for callers orchestrating multi-round speculative decode.

use std::time::Instant;

use crate::EngError;
use crate::family::sampler::{Sampler, SamplingParams};
use crate::family::session::{Kept, TokenStepper, sample_logits};
use crate::family::speculate::driver::{TargetConditioning, WindowModel};
use crate::family::speculate::exact_sample::ChainVerdict;
#[cfg(test)]
use crate::family::speculate::planner::{DepthChoice, LaneOffer};
use crate::family::speculate::planner::{VerifyCostModel, VerifyStepKind};
use crate::family::speculate::rollback::{RecurrentRollbackRing, ReplayPlan, SwaRingSpec};
use crate::family::speculate::window::Commit;
use crate::family::step::async_pipe::InFlightPipeline;
#[cfg(test)]
use crate::family::step::async_pipe::{RoundCommit, RoundKey, RoundOutcome};
#[cfg(test)]
use crate::family::step::cert_head::{CertArgmaxResult, CertifiedHeadScreen};

/// Model-side contract for single-row decode and multi-row speculative verification over a
/// `family::step` backend.
pub(crate) trait StepVerifyBackend {
    /// Operation label attached to backend and sampling errors.
    const OPERATION: &'static str;

    /// Feeds `tokens` starting at `pos` without running the output head.
    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError>;

    /// Evaluates one decode token at `pos` and returns its host logits row.
    fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError>;

    /// Optional GPU-side greedy argmax for one solo decode token over `sampler_vocab`.
    fn decode_row_greedy(
        &mut self,
        _token: u32,
        _pos: usize,
        _sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        Ok(None)
    }

    /// Evaluates `tokens` starting at `pos` and returns one logits row per input token.
    fn verify_rows_logits(&mut self, tokens: &[u32], pos: usize)
    -> Result<Vec<Vec<f32>>, EngError>;

    /// Optional GPU-side greedy argmax across all `tokens` over `sampler_vocab`, avoiding full
    /// logits D2H on greedy verification.
    fn verify_rows_greedy(
        &mut self,
        _tokens: &[u32],
        _pos: usize,
        _sampler_vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        Ok(None)
    }

    /// Whether a verify window of `rows` inputs starting at `pos` can run device-only for
    /// [`Self::verify_rows_exact`] without downloading full-vocabulary logits.
    fn can_verify_rows_exact(
        &self,
        _rows: usize,
        _pos: usize,
        _sampler_vocab: usize,
        _params: SamplingParams,
    ) -> bool {
        false
    }

    /// Optional device-only forward pass for exact OneHot verification, keeping `[rows][vocab]`
    /// logits on device for [`Self::verify_rows_exact`]. Returning `Ok(false)` leaves state clean
    /// for fallback to [`Self::verify_rows_logits`].
    fn verify_rows_device_only(
        &mut self,
        _tokens: &[u32],
        _pos: usize,
        _sampler_vocab: usize,
        _params: SamplingParams,
    ) -> Result<bool, EngError> {
        Ok(false)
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
    ) -> Result<Option<ChainVerdict>, EngError> {
        Ok(None)
    }

    /// Full clear after a failed step: zeroes both running state and position-addressed cache.
    fn reset(&mut self) -> Result<(), EngError>;

    /// Clears only the running state so position-addressed cache rows stay for prefix reuse.
    fn reset_running(&mut self) -> Result<(), EngError>;

    /// Byte size of one kept running-state snapshot (`0` when the model carries no recurrent state).
    fn kept_bytes(&self) -> u64;

    /// Snapshots the running state after `rows` positions.
    fn keep(&self, rows: usize) -> Result<Kept, EngError>;

    /// Restores a previously kept running-state snapshot.
    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;

    /// Sliding-window attention ring bounds, when any layer uses a sliding ring cache.
    fn swa_ring(&self) -> Option<SwaRingSpec> {
        None
    }

    /// Optional lossless certified greedy argmax for window `row` over the first `vocab` ids.
    ///
    /// Returning `Ok(None)` falls back to host sampling over the row's logits.
    fn certified_greedy_row(&self, _row: usize, _vocab: usize) -> Result<Option<u32>, EngError> {
        Ok(None)
    }

    /// Execution mode of the most recent decode or verify step.
    fn last_verify_step_kind(&self) -> VerifyStepKind {
        VerifyStepKind::Replay
    }

    /// Active native KV representation label on this backend (`None` when unreported).
    fn kv_dtype_label(&self) -> Option<String> {
        None
    }

    /// Active native KV transform on this backend ([`KvTransformMeta::NONE`] when untransformed).
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }

    /// Optional committed-feature conditioning exposed to model-conditioned drafters.
    fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
        None
    }

    /// Host-memory bytes of the trailing target-feature tap window captured on prefix save.
    fn tap_snapshot_bytes(&self) -> u64 {
        0
    }

    /// Captures the trailing target-feature tap window for prefix reuse.
    fn snapshot_taps(&self) -> Option<crate::family::speculate::taps::TapSnapshot> {
        None
    }

    /// Restores a previously captured target-feature tap snapshot after prefix state restore.
    fn restore_taps(
        &mut self,
        _snapshot: &crate::family::speculate::taps::TapSnapshot,
    ) -> Result<(), EngError> {
        Ok(())
    }

    /// Notifies the backend of the committed row count after a verify window finishes.
    ///
    /// Pure-attention backends (`kept_bytes() == 0`) do not take a recurrent rollback snapshot;
    /// this hook lets them truncate feature-tap buffers or per-row sidecar state to
    /// `committed_rows` when drafts are rejected. Backends that return `true` from
    /// [`Self::handles_window_rollback`] also restore their on-device recurrent checkpoint here.
    fn commit_rows(&mut self, _committed_rows: usize) -> Result<(), EngError> {
        Ok(())
    }

    /// When true, the backend checkpoints per-row recurrent state on-device during
    /// [`Self::verify_rows_logits`] and restores the exact committed state in
    /// [`Self::commit_rows`], avoiding host snapshot roundtrips and full-trunk replay on partial
    /// acceptance.
    fn handles_window_rollback(&self) -> bool {
        false
    }
}

struct ActiveWindow {
    base_pos: usize,
    pending_inputs: Vec<u32>,
    window_logits: Vec<Vec<f32>>,
    window_greedy: Option<Vec<u32>>,
    window_device_only: bool,
    pre_window_kept: Option<Kept>,
    ring_opened: bool,
}

enum WindowMode {
    Logits,
    Greedy(usize),
    DeviceExact {
        sampler_vocab: usize,
        params: SamplingParams,
    },
}

/// Shared [`TokenStepper`] and [`WindowModel`] adapter over any [`StepVerifyBackend`].
pub(crate) struct StepWindowModel<B> {
    backend: B,
    pos: usize,
    generation: u64,
    failed: bool,
    active_window: Option<ActiveWindow>,
    rollback_ring: Option<RecurrentRollbackRing>,
    pipeline: Option<InFlightPipeline<usize>>,
    cost_model: VerifyCostModel,
    last_replay_plan: Option<ReplayPlan>,
}

impl<B> StepWindowModel<B> {
    /// Wraps `backend` with default cost-model priors and no rollback ring or async pipeline.
    pub(crate) fn over(backend: B) -> Self {
        Self {
            backend,
            pos: 0,
            generation: 0,
            failed: false,
            active_window: None,
            rollback_ring: None,
            pipeline: None,
            cost_model: VerifyCostModel::new(1.0, 0.0, 0.0),
            last_replay_plan: None,
        }
    }

    /// Attaches a 3-slot [`RecurrentRollbackRing`] tracked across verify windows.
    pub(crate) fn with_rollback_ring(mut self, ring: RecurrentRollbackRing) -> Self {
        self.rollback_ring = Some(ring);
        self
    }

    /// Attaches a bounded [`InFlightPipeline`] round tracker.
    pub(crate) fn with_pipeline(mut self, pipeline: InFlightPipeline<usize>) -> Self {
        self.pipeline = Some(pipeline);
        self
    }

    /// Replaces the [`VerifyCostModel`] updated from verify-window timings.
    pub(crate) fn with_cost_model(mut self, cost_model: VerifyCostModel) -> Self {
        self.cost_model = cost_model;
        self
    }

    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }

    pub(crate) fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub(crate) fn rollback_ring(&self) -> Option<&RecurrentRollbackRing> {
        self.rollback_ring.as_ref()
    }

    pub(crate) fn pipeline(&self) -> Option<&InFlightPipeline<usize>> {
        self.pipeline.as_ref()
    }

    pub(crate) fn pipeline_mut(&mut self) -> Option<&mut InFlightPipeline<usize>> {
        self.pipeline.as_mut()
    }

    pub(crate) fn cost_model(&self) -> &VerifyCostModel {
        &self.cost_model
    }

    pub(crate) fn cost_model_mut(&mut self) -> &mut VerifyCostModel {
        &mut self.cost_model
    }

    pub(crate) fn last_replay_plan(&self) -> Option<ReplayPlan> {
        self.last_replay_plan
    }

    pub(crate) fn has_pending_window(&self) -> bool {
        self.active_window.is_some()
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    fn begin(&mut self) {
        if self.pos == 0 {
            self.generation += 1;
        }
    }

    fn latch_failure(&mut self) {
        self.failed = true;
        if let Some(active) = self.active_window.take()
            && active.ring_opened
            && let Some(ring) = &mut self.rollback_ring
        {
            ring.abort_verify();
        }
        if let Some(pipe) = &mut self.pipeline {
            pipe.abort_active();
        }
    }

    fn checked<T>(&mut self, result: Result<T, EngError>) -> Result<T, EngError> {
        if result.is_err() {
            self.latch_failure();
        }
        result
    }
}

impl<B: StepVerifyBackend> TokenStepper for StepWindowModel<B> {
    const OPERATION: &'static str = B::OPERATION;

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.feed_rows(&[token])
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        if self.active_window.is_some() {
            return Err(EngError::BadRequest(
                "step verify adapter: cannot feed rows while a verify window is active".to_owned(),
            ));
        }
        self.begin();
        let fed = self.backend.feed_rows(tokens, self.pos);
        self.checked(fed)?;
        self.pos += tokens.len();
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        if self.active_window.is_some() {
            return Err(EngError::BadRequest(
                "step verify adapter: cannot decode a solo row while a verify window is active"
                    .to_owned(),
            ));
        }
        self.begin();
        let row = self.backend.decode_row_logits(token, self.pos);
        let row = self.checked(row)?;
        self.pos += 1;
        Ok(row)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        if sampler.allows_device_greedy() {
            if self.active_window.is_some() {
                return Err(EngError::BadRequest(
                    "step verify adapter: cannot decode a solo row while a verify window is active"
                        .to_owned(),
                ));
            }
            self.begin();
            let picked = self
                .backend
                .decode_row_greedy(token, self.pos, sampler_vocab);
            if let Some(tok) = self.checked(picked)? {
                if (tok as usize) >= sampler_vocab {
                    self.latch_failure();
                    return Err(EngError::Backend {
                        operation: B::OPERATION,
                        message: format!(
                            "decode_row_greedy returned token {tok} outside sampler_vocab {sampler_vocab}"
                        ),
                    });
                }
                self.pos += 1;
                return Ok(tok);
            }
        }
        let logits = self.logits(token)?;
        let drawn = sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab);
        self.checked(drawn)
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.active_window = None;
        self.last_replay_plan = None;
        if let Some(ring) = &mut self.rollback_ring {
            ring.reset();
        }
        if let Some(pipe) = &mut self.pipeline {
            let _ = pipe.flush_all();
            *pipe = InFlightPipeline::new(0);
        }
        if self.failed {
            self.backend.reset()?;
            self.generation += 1;
            self.failed = false;
        } else {
            let cleared = self.backend.reset_running();
            self.checked(cleared)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(self.backend.kept_bytes())
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let kept = self.backend.keep(self.pos);
        if !matches!(kept, Err(EngError::MemoryPlan(_))) {
            return self.checked(kept);
        }
        kept
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        if let Some(active) = self.active_window.take()
            && active.ring_opened
            && let Some(ring) = &mut self.rollback_ring
        {
            ring.abort_verify();
        }
        let put = self.backend.put_back(kept);
        if !matches!(put, Err(EngError::MemoryPlan(_))) {
            self.checked(put)?;
        } else {
            put?;
        }
        self.pos = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.generation
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.backend.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.backend.kv_transform()
    }
}

// Outputs produced by one backend verify-window evaluation before state commit.
struct WindowEval {
    logits: Vec<Vec<f32>>,
    greedy: Option<Vec<u32>>,
    device_only: bool,
}

impl<B: StepVerifyBackend> StepWindowModel<B> {
    fn abort_and_latch(&mut self, ring_opened: bool) {
        if ring_opened && let Some(ring) = &mut self.rollback_ring {
            ring.abort_verify();
        }
        self.latch_failure();
    }

    fn validate_window_start(&self, inputs: &[u32]) -> Result<(), EngError> {
        if inputs.is_empty() {
            return Err(EngError::BadRequest(
                "step verify adapter: verify window requires at least one input token".to_owned(),
            ));
        }
        if self.active_window.is_some() {
            return Err(EngError::BadRequest(
                "step verify adapter: a verify window is already active".to_owned(),
            ));
        }
        if let Some(spec) = self.backend.swa_ring()
            && !spec.allows_verify_window(inputs.len())
        {
            return Err(EngError::BadRequest(format!(
                "step verify adapter: verify window of {} rows exceeds sliding-window ring slack {} (max {} rows)",
                inputs.len(),
                spec.slack,
                spec.slack.saturating_add(1),
            )));
        }
        Ok(())
    }

    fn snapshot_pre_window(&mut self) -> Result<Option<Kept>, EngError> {
        if self.backend.handles_window_rollback() || self.backend.kept_bytes() == 0 {
            return Ok(None);
        }
        match self.backend.keep(self.pos) {
            Ok(kept) => Ok(Some(kept)),
            Err(err) => {
                if !matches!(err, EngError::MemoryPlan(_)) {
                    self.latch_failure();
                }
                Err(err)
            }
        }
    }

    fn eval_window_greedy(
        &mut self,
        inputs: &[u32],
        vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        let Some(tokens) = self.backend.verify_rows_greedy(inputs, self.pos, vocab)? else {
            return Ok(None);
        };
        if tokens.len() != inputs.len() || tokens.iter().any(|&t| (t as usize) >= vocab) {
            return Err(EngError::Backend {
                operation: B::OPERATION,
                message: format!(
                    "verify_rows_greedy returned invalid tokens (len={}, expected={}, vocab={vocab})",
                    tokens.len(),
                    inputs.len()
                ),
            });
        }
        Ok(Some(tokens))
    }

    fn eval_window_logits(&mut self, inputs: &[u32]) -> Result<Vec<Vec<f32>>, EngError> {
        let rows = self.backend.verify_rows_logits(inputs, self.pos)?;
        if rows.len() != inputs.len() {
            return Err(EngError::Backend {
                operation: B::OPERATION,
                message: format!(
                    "verify_rows_logits returned {} rows for {} inputs",
                    rows.len(),
                    inputs.len()
                ),
            });
        }
        Ok(rows)
    }

    fn eval_window_backend(
        &mut self,
        inputs: &[u32],
        mode: WindowMode,
    ) -> Result<WindowEval, EngError> {
        let mut greedy = None;
        let mut device_only = false;
        match mode {
            WindowMode::Greedy(vocab) => {
                greedy = self.eval_window_greedy(inputs, vocab)?;
            }
            WindowMode::DeviceExact {
                sampler_vocab,
                params,
            } => {
                device_only = self.backend.verify_rows_device_only(
                    inputs,
                    self.pos,
                    sampler_vocab,
                    params,
                )?;
            }
            WindowMode::Logits => {}
        }
        let logits = if greedy.is_none() && !device_only {
            self.eval_window_logits(inputs)?
        } else {
            Vec::new()
        };
        Ok(WindowEval {
            logits,
            greedy,
            device_only,
        })
    }

    fn run_window_inner(&mut self, inputs: &[u32], mode: WindowMode) -> Result<(), EngError> {
        self.validate_window_start(inputs)?;
        let pre_window_kept = self.snapshot_pre_window()?;

        let mut ring_opened = false;
        if let Some(ring) = &mut self.rollback_ring {
            ring.begin_verify_rows(self.pos, inputs)?;
            ring_opened = true;
        }

        self.begin();
        let start = Instant::now();
        let eval = match self.eval_window_backend(inputs, mode) {
            Ok(eval) => eval,
            Err(err) => {
                self.abort_and_latch(ring_opened);
                return Err(err);
            }
        };
        // On `WindowMode::DeviceExact`, this records the forward pass only; `driver.rs` records
        // the full `run_and_commit` span including `verify_onehot_rows` and tap readback.
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        if elapsed_ms > 0.0 {
            self.cost_model.record_step(inputs.len(), elapsed_ms);
        }

        self.active_window = Some(ActiveWindow {
            base_pos: self.pos,
            pending_inputs: inputs.to_vec(),
            window_logits: eval.logits,
            window_greedy: eval.greedy,
            window_device_only: eval.device_only,
            pre_window_kept,
            ring_opened,
        });
        Ok(())
    }
}

impl<B: StepVerifyBackend> WindowModel for StepWindowModel<B> {
    fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
        self.backend.draft_conditioning()
    }

    fn run_window(&mut self, inputs: &[u32]) -> Result<(), EngError> {
        self.run_window_inner(inputs, WindowMode::Logits)
    }

    fn run_window_greedy(&mut self, inputs: &[u32], sampler_vocab: usize) -> Result<(), EngError> {
        self.run_window_inner(inputs, WindowMode::Greedy(sampler_vocab))
    }

    fn can_verify_rows_exact(
        &self,
        rows: usize,
        sampler_vocab: usize,
        params: SamplingParams,
    ) -> bool {
        self.backend
            .can_verify_rows_exact(rows, self.pos, sampler_vocab, params)
    }

    fn run_window_exact(
        &mut self,
        inputs: &[u32],
        sampler_vocab: usize,
        params: SamplingParams,
    ) -> Result<(), EngError> {
        self.run_window_inner(
            inputs,
            WindowMode::DeviceExact {
                sampler_vocab,
                params,
            },
        )
    }

    fn draw(
        &mut self,
        row: usize,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let Some(active) = &self.active_window else {
            return Err(EngError::BadRequest(
                "step verify adapter: draw called with no active verify window".to_owned(),
            ));
        };
        let total_rows = active.pending_inputs.len();
        if row >= total_rows {
            return Err(EngError::BadRequest(format!(
                "step verify adapter: draw row {row} is outside {total_rows} window rows"
            )));
        }

        if sampler.allows_device_greedy() {
            if let Some(tokens) = &active.window_greedy {
                return Ok(tokens[row]);
            }
            let certified = self.backend.certified_greedy_row(row, sampler_vocab);
            if let Some(token) = self.checked(certified)? {
                if (token as usize) >= sampler_vocab {
                    self.latch_failure();
                    return Err(EngError::Backend {
                        operation: B::OPERATION,
                        message: format!(
                            "certified greedy head returned token {token} outside sampler_vocab {sampler_vocab}"
                        ),
                    });
                }
                return Ok(token);
            }
        }

        let active = self
            .active_window
            .as_ref()
            .expect("active window checked above");
        let Some(logits) = active.window_logits.get(row) else {
            let mode = if active.window_device_only {
                "device-only exact"
            } else {
                "greedy-only"
            };
            return Err(EngError::Backend {
                operation: B::OPERATION,
                message: format!("row {row} logits unavailable on {mode} verify window"),
            });
        };
        let drawn = sample_logits(Self::OPERATION, logits, sampler, sampler_vocab);
        self.checked(drawn)
    }

    fn row_logits(
        &mut self,
        row: usize,
        sampler_vocab: usize,
    ) -> Result<Option<Vec<f32>>, EngError> {
        let Some(active) = &self.active_window else {
            return Err(EngError::BadRequest(
                "step verify adapter: row_logits called with no active verify window".to_owned(),
            ));
        };
        let Some(logits) = active.window_logits.get(row) else {
            if active.window_device_only {
                return Err(EngError::Backend {
                    operation: B::OPERATION,
                    message: format!(
                        "row {row} logits unavailable on device-only exact verify window"
                    ),
                });
            }
            return Err(EngError::BadRequest(format!(
                "step verify adapter: row_logits row {row} is outside {} window rows",
                active.window_logits.len()
            )));
        };
        if sampler_vocab == 0 || logits.len() < sampler_vocab {
            return Err(EngError::Backend {
                operation: B::OPERATION,
                message: format!(
                    "row {row} logits length {} is narrower than sampler_vocab {sampler_vocab}",
                    logits.len()
                ),
            });
        }
        Ok(Some(logits[..sampler_vocab].to_vec()))
    }

    fn apply_replay_plan(&mut self, plan: &ReplayPlan) -> Result<(), EngError> {
        if let Some(active) = &self.active_window
            && plan.replay_rows > active.pending_inputs.len()
        {
            return Err(EngError::BadRequest(format!(
                "step verify adapter: replay plan requests {} rows but active window has {}",
                plan.replay_rows,
                active.pending_inputs.len()
            )));
        }
        self.last_replay_plan = Some(*plan);
        Ok(())
    }

    fn last_verify_step_kind(&self) -> VerifyStepKind {
        self.backend.last_verify_step_kind()
    }

    fn tap_snapshot_bytes(&self) -> u64 {
        self.backend.tap_snapshot_bytes()
    }

    fn snapshot_taps(&self) -> Option<crate::family::speculate::taps::TapSnapshot> {
        self.backend.snapshot_taps()
    }

    fn restore_taps(
        &mut self,
        snapshot: &crate::family::speculate::taps::TapSnapshot,
    ) -> Result<(), EngError> {
        self.backend.restore_taps(snapshot)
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
    ) -> Result<Option<ChainVerdict>, EngError> {
        self.backend
            .verify_rows_exact(tokens, pos, sampler_vocab, seed, params, eos, limit)
    }

    fn commit_window(&mut self, commit: &Commit) -> Result<(), EngError> {
        let Some(active) = self.active_window.take() else {
            return Err(EngError::BadRequest(
                "step verify adapter: commit_window called with no active verify window".to_owned(),
            ));
        };
        let total_rows = active.pending_inputs.len();
        let valid_commit = commit.kept_rows > 0
            && commit.kept_rows <= total_rows
            && commit.kept_rows.saturating_add(commit.discarded_rows) == total_rows
            && commit.committed_rows == active.base_pos.saturating_add(commit.kept_rows);
        if !valid_commit {
            if active.ring_opened
                && let Some(ring) = &mut self.rollback_ring
            {
                ring.abort_verify();
            }
            return Err(EngError::BadRequest(format!(
                "step verify adapter: commit {commit:?} does not match active window (base_pos={}, total_rows={total_rows})",
                active.base_pos
            )));
        }

        if commit.discarded_rows > 0
            && !self.backend.handles_window_rollback()
            && self.backend.kept_bytes() > 0
        {
            let Some(snapshot) = &active.pre_window_kept else {
                if active.ring_opened
                    && let Some(ring) = &mut self.rollback_ring
                {
                    ring.abort_verify();
                }
                self.latch_failure();
                return Err(EngError::Backend {
                    operation: B::OPERATION,
                    message: "missing pre-window recurrent snapshot for partial verify rollback"
                        .to_owned(),
                });
            };
            if let Err(err) = self.backend.put_back(snapshot) {
                if active.ring_opened
                    && let Some(ring) = &mut self.rollback_ring
                {
                    ring.abort_verify();
                }
                if !matches!(err, EngError::MemoryPlan(_)) {
                    self.latch_failure();
                }
                return Err(err);
            }
            let accepted_inputs = &active.pending_inputs[..commit.kept_rows];
            if let Err(err) = self.backend.feed_rows(accepted_inputs, active.base_pos) {
                if active.ring_opened
                    && let Some(ring) = &mut self.rollback_ring
                {
                    ring.abort_verify();
                }
                self.latch_failure();
                return Err(err);
            }
        }

        if let Err(err) = self.backend.commit_rows(commit.committed_rows) {
            if active.ring_opened
                && let Some(ring) = &mut self.rollback_ring
            {
                ring.abort_verify();
            }
            self.latch_failure();
            return Err(err);
        }

        self.pos = commit.committed_rows;
        if active.ring_opened
            && let Some(ring) = &mut self.rollback_ring
        {
            let plan = ring.commit(commit.kept_rows, total_rows)?;
            self.last_replay_plan = Some(plan);
        }
        Ok(())
    }
}

/// Multi-round speculative decode coordinator tying [`VerifyCostModel`], [`InFlightPipeline`],
/// and an optional [`CertifiedHeadScreen`] together.
#[cfg(test)]
pub(crate) struct StepVerifyCoordinator<M = usize> {
    cost_model: VerifyCostModel,
    pipeline: InFlightPipeline<M>,
    cert_head: Option<CertifiedHeadScreen>,
    max_drafts: usize,
    next_assumed_pos: usize,
    last_depth: Option<DepthChoice>,
}

#[cfg(test)]
impl<M> StepVerifyCoordinator<M> {
    /// Creates a coordinator starting at `initial_pos` with draft ceiling `max_drafts`.
    pub(crate) fn new(initial_pos: usize, max_drafts: usize, cost_model: VerifyCostModel) -> Self {
        Self {
            cost_model,
            pipeline: InFlightPipeline::new(initial_pos),
            cert_head: None,
            max_drafts,
            next_assumed_pos: initial_pos,
            last_depth: None,
        }
    }

    /// Attaches a [`CertifiedHeadScreen`] for lossless quantized greedy argmax screening.
    pub(crate) fn with_certified_head(mut self, screen: CertifiedHeadScreen) -> Self {
        self.cert_head = Some(screen);
        self
    }

    pub(crate) fn cost_model(&self) -> &VerifyCostModel {
        &self.cost_model
    }

    pub(crate) fn cost_model_mut(&mut self) -> &mut VerifyCostModel {
        &mut self.cost_model
    }

    pub(crate) fn pipeline(&self) -> &InFlightPipeline<M> {
        &self.pipeline
    }

    pub(crate) fn certified_head(&self) -> Option<&CertifiedHeadScreen> {
        self.cert_head.as_ref()
    }

    pub(crate) fn max_drafts(&self) -> usize {
        self.max_drafts
    }

    pub(crate) fn next_assumed_pos(&self) -> usize {
        self.next_assumed_pos
    }

    pub(crate) fn last_depth(&self) -> Option<DepthChoice> {
        self.last_depth
    }

    /// Chooses speculative draft depth `k` via [`VerifyCostModel::choose_depth`], falling back to
    /// `k = 0` (`rows = 1`) whenever drafting cost exceeds its expected token benefit.
    pub(crate) fn choose_depth(&mut self, offer: &LaneOffer, room: usize) -> DepthChoice {
        let choice = self
            .cost_model
            .choose_depth(offer, room.min(self.max_drafts));
        self.last_depth = Some(choice);
        choice
    }

    /// Queues a round of `rows` (`1 + drafts`) tokens on the in-flight pipeline at the current
    /// optimistic position.
    pub(crate) fn begin_round(&mut self, rows: usize, metadata: M) -> Result<RoundKey, EngError> {
        let next_pos = self.next_assumed_pos.checked_add(rows).ok_or_else(|| {
            EngError::BadRequest("step verify coordinator: assumed position overflows".to_owned())
        })?;
        let key = self
            .pipeline
            .begin_round(self.next_assumed_pos, rows, metadata)?;
        self.next_assumed_pos = next_pos;
        Ok(key)
    }

    /// Plans draft depth for `offer` under `room` and queues the resulting round in one step.
    pub(crate) fn begin_planned_round(
        &mut self,
        offer: &LaneOffer,
        room: usize,
        metadata: M,
    ) -> Result<(DepthChoice, RoundKey), EngError> {
        let choice = self
            .cost_model
            .choose_depth(offer, room.min(self.max_drafts));
        let key = self.begin_round(choice.rows, metadata)?;
        self.last_depth = Some(choice);
        Ok((choice, key))
    }

    /// Completes the oldest in-flight round, propagates position overshoot to any queued successor,
    /// suppresses a queued successor to `NoOp` on stop, and updates the cost model when
    /// `observed_forward_ms` is provided.
    pub(crate) fn complete_oldest(
        &mut self,
        accepted_tokens: usize,
        hit_eos_or_stop: bool,
        observed_forward_ms: Option<f64>,
    ) -> Result<RoundCommit<M>, EngError> {
        let commit = self
            .pipeline
            .complete_oldest(accepted_tokens, hit_eos_or_stop)?;
        match commit.outcome {
            RoundOutcome::Committed { hit_stop, .. } => {
                if hit_stop {
                    self.next_assumed_pos = commit.committed_pos;
                } else {
                    self.next_assumed_pos = self.next_assumed_pos.saturating_sub(commit.overshoot);
                }
                if let Some(ms) = observed_forward_ms {
                    self.cost_model.record_step(commit.key.nextn, ms);
                }
            }
            RoundOutcome::NoOp => {
                self.next_assumed_pos = commit.committed_pos;
            }
        }
        Ok(commit)
    }

    /// Runs the attached [`CertifiedHeadScreen`] over `hidden`, returning `Ok(None)` if no screen
    /// is configured.
    pub(crate) fn certify_greedy(
        &self,
        hidden: &[f32],
        exact_row: impl FnMut(usize) -> f64,
    ) -> Result<Option<CertArgmaxResult>, EngError> {
        let Some(screen) = &self.cert_head else {
            return Ok(None);
        };
        screen.certify_argmax(hidden, exact_row).map(Some)
    }

    /// Marks active in-flight rounds as `NoOp` and drains all deferred metadata in FIFO order.
    pub(crate) fn abort_and_flush(&mut self) -> Vec<M> {
        self.pipeline.abort_active();
        let released = self.pipeline.flush_all();
        self.next_assumed_pos = self.pipeline.committed_pos();
        released
    }

    /// Drains all deferred and uncompleted metadata in FIFO order and clears any stopped state.
    pub(crate) fn flush_all(&mut self) -> Vec<M> {
        let released = self.pipeline.flush_all();
        self.next_assumed_pos = self.pipeline.committed_pos();
        released
    }

    /// Flushes pending metadata and resets the pipeline to `initial_pos` while retaining learned
    /// cost-model buckets and any attached certified head screen.
    pub(crate) fn reset(&mut self, initial_pos: usize) -> Vec<M> {
        let released = self.pipeline.flush_all();
        self.pipeline = InFlightPipeline::new(initial_pos);
        self.next_assumed_pos = initial_pos;
        self.last_depth = None;
        released
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::speculate::accept::accept_run;
    use crate::family::speculate::exact_sample::{
        DraftProb, probs_from_logits, verify_speculative_chain,
    };
    use crate::family::speculate::window::Window;
    use crate::family::step::cert_head::exact_dot_f64;

    const VOCAB: usize = 16;
    const DIM: usize = 8;

    /// Deterministic SplitMix64 generator for reproducible randomized tests.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }

        fn signed_f32(&mut self) -> f32 {
            let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            unit * 2.0 - 1.0
        }
    }

    fn make_head_weights(seed: u64, vocab: usize, dim: usize) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..vocab * dim).map(|_| rng.signed_f32() * 1.25).collect()
    }

    /// Stateful fake backend with both a recurrent accumulator (rolling conv tail + nonlinear
    /// hidden state) and a positional KV cache, plus optional SWA ring guard, certified head
    /// screen, and fault injection hooks.
    struct FakeVerifyBackend {
        vocab: usize,
        dim: usize,
        head_weights: Vec<f32>,
        has_recurrent_state: bool,
        recurrent: Vec<f32>,
        conv_ring: [u32; 4],
        kv_cache: Vec<Vec<f32>>,
        last_window_hidden: Vec<Vec<f32>>,
        swa_ring: Option<SwaRingSpec>,
        cert_screen: Option<CertifiedHeadScreen>,
        // Counters & fault hooks
        verify_calls: usize,
        feed_calls: usize,
        put_back_calls: usize,
        full_resets: usize,
        running_resets: usize,
        cert_greedy_calls: Cell<usize>,
        fail_verify: bool,
        fail_feed: bool,
        fail_keep: Cell<Option<EngError>>,
        fail_put_back: Option<EngError>,
        wrong_verify_row_count: bool,
        committed_rows_seen: Vec<usize>,
    }

    impl FakeVerifyBackend {
        fn new(seed: u64, vocab: usize, dim: usize) -> Self {
            Self {
                vocab,
                dim,
                head_weights: make_head_weights(seed, vocab, dim),
                has_recurrent_state: true,
                recurrent: vec![0.0; dim],
                conv_ring: [0; 4],
                kv_cache: Vec::new(),
                last_window_hidden: Vec::new(),
                swa_ring: None,
                cert_screen: None,
                verify_calls: 0,
                feed_calls: 0,
                put_back_calls: 0,
                full_resets: 0,
                running_resets: 0,
                cert_greedy_calls: Cell::new(0),
                fail_verify: false,
                fail_feed: false,
                fail_keep: Cell::new(None),
                fail_put_back: None,
                wrong_verify_row_count: false,
                committed_rows_seen: Vec::new(),
            }
        }

        fn with_weights(head_weights: Vec<f32>, vocab: usize, dim: usize) -> Self {
            let mut backend = Self::new(1, vocab, dim);
            backend.head_weights = head_weights;
            backend
        }

        fn with_swa(mut self, spec: SwaRingSpec) -> Self {
            self.swa_ring = Some(spec);
            self
        }

        fn with_cert_screen(mut self, screen: CertifiedHeadScreen) -> Self {
            self.cert_screen = Some(screen);
            self
        }

        /// Advances both the recurrent state and positional KV cache by one token at `pos`,
        /// returning the hidden vector that projects onto the output head.
        fn step_one(&mut self, token: u32, pos: usize) -> Vec<f32> {
            // Update rolling convolution ring.
            self.conv_ring[0] = self.conv_ring[1];
            self.conv_ring[1] = self.conv_ring[2];
            self.conv_ring[2] = self.conv_ring[3];
            self.conv_ring[3] = token;

            // Update nonlinear recurrent state from previous state + conv ring + position.
            let mut next_rec = vec![0.0f32; self.dim];
            for (d, dst) in next_rec.iter_mut().enumerate() {
                let prev = self.recurrent[d];
                let prev_rot = self.recurrent[(d + 1) % self.dim];
                let conv = (self.conv_ring[d % 4] as f32 + 1.0) * 0.13;
                let tok_feat =
                    (((token as usize * 17 + d * 11 + pos * 5) % 23) as f32 - 11.0) * 0.08;
                *dst = (0.55 * prev - 0.25 * prev_rot + conv + tok_feat).tanh();
            }
            self.recurrent = next_rec;

            // Write positional KV row at `pos` (overwriting any stale speculative tail).
            if self.kv_cache.len() <= pos {
                self.kv_cache.resize(pos + 1, vec![0.0; self.dim]);
            }
            let kv_row: Vec<f32> = (0..self.dim)
                .map(|d| {
                    self.recurrent[d] * 0.7 + ((token as f32 + 1.0) * (d as f32 + 1.0)).sin() * 0.3
                })
                .collect();
            self.kv_cache[pos] = kv_row;

            // Combine current recurrent state with windowed attention summary over KV[..=pos].
            let attend_start = pos.saturating_sub(7);
            let count = (pos - attend_start + 1) as f32;
            let mut hidden = vec![0.0f32; self.dim];
            for (d, dst) in hidden.iter_mut().enumerate() {
                let mut attn_sum = 0.0f32;
                for kv in &self.kv_cache[attend_start..=pos] {
                    attn_sum += kv[d];
                }
                *dst = self.recurrent[d] + 0.5 * (attn_sum / count);
            }
            hidden
        }

        fn project_hidden(&self, hidden: &[f32]) -> Vec<f32> {
            (0..self.vocab)
                .map(|v| {
                    let row = &self.head_weights[v * self.dim..(v + 1) * self.dim];
                    exact_dot_f64(row, hidden) as f32
                })
                .collect()
        }

        fn recurrent_bytes(&self) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(self.dim * 4 + 16);
            for &v in &self.recurrent {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for &c in &self.conv_ring {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
            bytes
        }
    }

    impl StepVerifyBackend for FakeVerifyBackend {
        const OPERATION: &'static str = "fake_step_verify";

        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            if self.fail_feed {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected feed_rows error".to_owned(),
                });
            }
            self.feed_calls += 1;
            for (offset, &tok) in tokens.iter().enumerate() {
                let _ = self.step_one(tok, pos + offset);
            }
            Ok(())
        }

        fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
            let hidden = self.step_one(token, pos);
            Ok(self.project_hidden(&hidden))
        }

        fn verify_rows_logits(
            &mut self,
            tokens: &[u32],
            pos: usize,
        ) -> Result<Vec<Vec<f32>>, EngError> {
            if self.fail_verify {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected verify_rows_logits error".to_owned(),
                });
            }
            self.verify_calls += 1;
            self.last_window_hidden.clear();
            let mut rows = Vec::with_capacity(tokens.len());
            for (offset, &tok) in tokens.iter().enumerate() {
                let hidden = self.step_one(tok, pos + offset);
                rows.push(self.project_hidden(&hidden));
                self.last_window_hidden.push(hidden);
            }
            if self.wrong_verify_row_count {
                rows.pop();
            }
            Ok(rows)
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.full_resets += 1;
            self.recurrent.fill(0.0);
            self.conv_ring = [0; 4];
            self.kv_cache.clear();
            self.last_window_hidden.clear();
            Ok(())
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            self.running_resets += 1;
            self.recurrent.fill(0.0);
            self.conv_ring = [0; 4];
            self.last_window_hidden.clear();
            Ok(())
        }

        fn kept_bytes(&self) -> u64 {
            if self.has_recurrent_state {
                (self.dim * 4 + 16) as u64
            } else {
                0
            }
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            if let Some(err) = self.fail_keep.take() {
                return Err(err);
            }
            Ok(Kept {
                rows,
                parts: vec![self.recurrent_bytes()],
            })
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            if let Some(err) = self.fail_put_back.take() {
                return Err(err);
            }
            self.put_back_calls += 1;
            let bytes = &kept.parts[0];
            let (rec_chunks, _) = bytes[..self.dim * 4].as_chunks::<4>();
            for (dst, &chunk) in self.recurrent.iter_mut().zip(rec_chunks) {
                *dst = f32::from_le_bytes(chunk);
            }
            let (conv_chunks, _) = bytes[self.dim * 4..self.dim * 4 + 16].as_chunks::<4>();
            for (dst, &chunk) in self.conv_ring.iter_mut().zip(conv_chunks) {
                *dst = u32::from_le_bytes(chunk);
            }
            Ok(())
        }

        fn swa_ring(&self) -> Option<SwaRingSpec> {
            self.swa_ring
        }

        fn certified_greedy_row(&self, row: usize, vocab: usize) -> Result<Option<u32>, EngError> {
            let Some(screen) = &self.cert_screen else {
                return Ok(None);
            };
            if vocab != screen.vocab() {
                return Ok(None);
            }
            let Some(hidden) = self.last_window_hidden.get(row) else {
                return Ok(None);
            };
            self.cert_greedy_calls.set(self.cert_greedy_calls.get() + 1);
            let res = screen.certify_argmax(hidden, |v| {
                exact_dot_f64(&self.head_weights[v * self.dim..(v + 1) * self.dim], hidden)
            })?;
            Ok(Some(res.token_id))
        }

        fn commit_rows(&mut self, committed_rows: usize) -> Result<(), EngError> {
            self.committed_rows_seen.push(committed_rows);
            Ok(())
        }
    }

    #[test]
    fn greedy_full_partial_and_zero_accept_match_one_row_stepper() {
        let mut rng = Rng(0xA5A5_5A5A_0100);
        let mut full_accepts = 0usize;
        let mut partial_accepts = 0usize;
        let mut first_mismatches = 0usize;
        let mut eos_stops = 0usize;

        for trial in 0..100 {
            let seed = 0x1000 + trial as u64;
            let mut solo = StepWindowModel::over(FakeVerifyBackend::new(seed, VOCAB, DIM));
            let mut spec = StepWindowModel::over(FakeVerifyBackend::new(seed, VOCAB, DIM))
                .with_rollback_ring(RecurrentRollbackRing::new(8).unwrap());

            let prompt_len = 2 + rng.gen_range(5);
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|_| rng.gen_range(VOCAB) as u32)
                .collect();
            let (&pending_init, head) = prompt.split_last().unwrap();
            solo.feed_rows(head).unwrap();
            spec.feed_rows(head).unwrap();

            // Pick an EOS token that appears in roughly half the trials to exercise EOS stops.
            let eos_token = if trial % 2 == 0 {
                Some(rng.gen_range(VOCAB) as u32)
            } else {
                None
            };
            let max_tokens = 10 + rng.gen_range(12);

            // 1. Run 1-row sequential reference stepper.
            let mut solo_sampler = Sampler::greedy();
            let mut solo_pending = pending_init;
            let mut solo_tokens = Vec::new();
            for _ in 0..max_tokens {
                let tok = solo
                    .next_token(solo_pending, &mut solo_sampler, VOCAB)
                    .unwrap();
                solo_tokens.push(tok);
                if eos_token == Some(tok) {
                    break;
                }
                solo_pending = tok;
            }

            // 2. Run multi-row speculative verification with mixed full, partial, zero, and EOS windows.
            let mut spec_sampler = Sampler::greedy();
            let mut spec_pending = pending_init;
            let mut spec_tokens = Vec::new();
            let mut cursor = 0usize;

            while spec_tokens.len() < max_tokens {
                let remaining = max_tokens - spec_tokens.len();
                let draft_count = (1 + rng.gen_range(4)).min(remaining.saturating_sub(1));
                if draft_count == 0 {
                    let tok = spec
                        .next_token(spec_pending, &mut spec_sampler, VOCAB)
                        .unwrap();
                    spec_tokens.push(tok);
                    if eos_token == Some(tok) {
                        break;
                    }
                    spec_pending = tok;
                    continue;
                }

                // Build drafts intentionally covering full match, partial match, and first-token mismatch.
                let mode = (trial + spec_tokens.len()) % 3;
                let mut drafts = Vec::with_capacity(draft_count);
                for j in 0..draft_count {
                    let oracle = solo_tokens
                        .get(cursor + j)
                        .copied()
                        .unwrap_or_else(|| rng.gen_range(VOCAB) as u32);
                    let wrong = (oracle + 1 + (j as u32 % 3)) % (VOCAB as u32);
                    let draft_tok = if mode == 0 || (mode == 1 && j <= draft_count / 2) {
                        oracle
                    } else {
                        wrong
                    };
                    drafts.push(draft_tok);
                }

                let base_pos = spec.fed();
                let window = Window::new(base_pos, drafts, Vec::new());
                let inputs = window.input(spec_pending);
                let put_backs_before = spec.backend().put_back_calls;
                let feeds_before = spec.backend().feed_calls;

                spec.run_window(&inputs).unwrap();
                let accepted = accept_run(
                    window.drafts(),
                    remaining,
                    |row| spec.draw(row, &mut spec_sampler, VOCAB),
                    |tok| eos_token == Some(tok),
                )
                .unwrap();
                let commit = window.commit(&accepted).unwrap();
                spec.commit_window(&commit).unwrap();

                if commit.discarded_rows == 0 {
                    full_accepts += 1;
                    assert_eq!(
                        spec.backend().put_back_calls,
                        put_backs_before,
                        "full accept must incur zero rollback cost"
                    );
                    assert_eq!(spec.backend().feed_calls, feeds_before);
                } else if accepted.drafts_accepted() == 0 {
                    first_mismatches += 1;
                    assert_eq!(spec.backend().put_back_calls, put_backs_before + 1);
                    assert_eq!(spec.backend().feed_calls, feeds_before + 1);
                } else {
                    partial_accepts += 1;
                    assert_eq!(spec.backend().put_back_calls, put_backs_before + 1);
                    assert_eq!(spec.backend().feed_calls, feeds_before + 1);
                }

                spec_tokens.extend_from_slice(&accepted.tokens);
                cursor += accepted.tokens.len();
                if accepted.stopped {
                    eos_stops += 1;
                    break;
                }
                spec_pending = *accepted.tokens.last().unwrap();
            }

            assert_eq!(spec_tokens, solo_tokens, "trial {trial} token mismatch");
            assert_eq!(
                spec.fed(),
                solo.fed(),
                "trial {trial} fed position mismatch"
            );
            assert_eq!(
                spec.backend().recurrent,
                solo.backend().recurrent,
                "trial {trial} recurrent state mismatch"
            );
            assert_eq!(
                spec.backend().conv_ring,
                solo.backend().conv_ring,
                "trial {trial} conv ring mismatch"
            );
            assert_eq!(
                &spec.backend().kv_cache[..spec.fed()],
                &solo.backend().kv_cache[..solo.fed()],
                "trial {trial} committed positional KV mismatch"
            );
        }

        assert!(
            full_accepts > 20,
            "expected full accepts, got {full_accepts}"
        );
        assert!(
            partial_accepts > 20,
            "expected partial accepts, got {partial_accepts}"
        );
        assert!(
            first_mismatches > 20,
            "expected first-token mismatches, got {first_mismatches}"
        );
        assert!(eos_stops > 5, "expected EOS stops, got {eos_stops}");
    }

    #[test]
    fn exact_rejection_sampling_preserves_target_distribution_and_state() {
        let params = SamplingParams::new(0.85, 0.95, 0).unwrap();
        let seed = 0x51EC_7000;
        let prompt = [1u32, 4, 7, 2];

        let mut model = StepWindowModel::over(FakeVerifyBackend::new(42, VOCAB, DIM))
            .with_rollback_ring(RecurrentRollbackRing::new(8).unwrap());
        model.feed_rows(&prompt[..3]).unwrap();

        let mut committed = Vec::new();
        let mut pending = prompt[3];
        let mut partial_rollbacks = 0usize;

        for round in 0..24u64 {
            let base_pos = model.fed();
            // Propose 3 drafts whose first token alternates between plausible and mismatched ids.
            let drafts = vec![
                ((pending + 1 + (round as u32 % 3)) % VOCAB as u32),
                ((pending + 2) % VOCAB as u32),
                ((pending + 3) % VOCAB as u32),
            ];
            let window = Window::new(base_pos, drafts, Vec::new());
            let inputs = window.input(pending);

            model.run_window(&inputs).unwrap();

            let mut target_probs = Vec::with_capacity(window.rows());
            for row in 0..window.rows() {
                let logits = model.row_logits(row, VOCAB).unwrap().unwrap();
                assert_eq!(logits.len(), VOCAB);
                target_probs.push(probs_from_logits(&logits, params).unwrap());
            }
            let target_refs: Vec<&[f64]> = target_probs.iter().map(Vec::as_slice).collect();
            let draft_rows = vec![DraftProb::OneHot; window.drafts().len()];
            let verdict = verify_speculative_chain(
                window.drafts(),
                &target_refs,
                &draft_rows,
                seed,
                base_pos as u64,
                64,
                |_| false,
            )
            .unwrap();
            let accepted = verdict.to_accepted();
            let commit = window.commit(&accepted).unwrap();
            if commit.discarded_rows > 0 {
                partial_rollbacks += 1;
            }

            model.commit_window(&commit).unwrap();
            committed.extend_from_slice(&accepted.tokens);
            pending = *accepted.tokens.last().unwrap();
        }

        assert!(
            partial_rollbacks > 0,
            "expected stochastic rejections to exercise rollback"
        );
        assert!(!committed.is_empty());

        // Replay the exact committed sequence sequentially on a fresh 1-row stepper and verify
        // bit-exact recurrent and KV state parity.
        let mut reference = StepWindowModel::over(FakeVerifyBackend::new(42, VOCAB, DIM));
        reference.feed_rows(&prompt[..3]).unwrap();
        let mut ref_pending = prompt[3];
        for &tok in &committed {
            let _ = reference.logits(ref_pending).unwrap();
            ref_pending = tok;
        }

        assert_eq!(model.fed(), reference.fed());
        assert_eq!(model.backend().recurrent, reference.backend().recurrent);
        assert_eq!(model.backend().conv_ring, reference.backend().conv_ring);
        assert_eq!(
            &model.backend().kv_cache[..model.fed()],
            &reference.backend().kv_cache[..reference.fed()]
        );

        // Next logits row after all stochastic rollbacks must match sequential execution bit-for-bit.
        let spec_next = model.logits(pending).unwrap();
        let ref_next = reference.logits(ref_pending).unwrap();
        assert_eq!(spec_next, ref_next);
    }

    #[test]
    fn swa_ring_guard_rejects_oversized_verify_window_without_mutation() {
        let spec = SwaRingSpec {
            window: 8,
            slack: 2,
        };
        assert!(!spec.allows_verify_window(0));
        assert!(spec.allows_verify_window(1));
        assert!(spec.allows_verify_window(2));
        assert!(spec.allows_verify_window(3));
        assert!(!spec.allows_verify_window(4));

        let mut model =
            StepWindowModel::over(FakeVerifyBackend::new(77, VOCAB, DIM).with_swa(spec))
                .with_rollback_ring(RecurrentRollbackRing::new(8).unwrap());
        model.feed_rows(&[3, 5, 7]).unwrap();

        let pos_before = model.fed();
        let gen_before = model.kept_generation();
        let rec_before = model.backend().recurrent.clone();
        let conv_before = model.backend().conv_ring;
        let kv_before = model.backend().kv_cache.clone();

        // 4 rows (1 pending + 3 drafts) exceeds slack=2 -> rejected before touching backend.
        let err = model.run_window(&[1, 2, 3, 4]).unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)));
        assert_eq!(model.fed(), pos_before);
        assert_eq!(model.kept_generation(), gen_before);
        assert!(!model.has_pending_window());
        assert!(!model.is_failed());
        assert_eq!(model.backend().verify_calls, 0);
        assert_eq!(model.backend().recurrent, rec_before);
        assert_eq!(model.backend().conv_ring, conv_before);
        assert_eq!(model.backend().kv_cache, kv_before);
        assert!(!model.rollback_ring().unwrap().has_in_flight());

        // 3 rows (1 pending + 2 drafts) fits slack=2 -> admitted and commits cleanly.
        let window = Window::new(pos_before, vec![2, 3], Vec::new());
        model.run_window(&window.input(1)).unwrap();
        assert_eq!(model.backend().verify_calls, 1);
        let mut greedy = Sampler::greedy();
        let accepted = accept_run(
            window.drafts(),
            10,
            |row| model.draw(row, &mut greedy, VOCAB),
            |_| false,
        )
        .unwrap();
        let commit = window.commit(&accepted).unwrap();
        model.commit_window(&commit).unwrap();
        assert_eq!(model.fed(), pos_before + accepted.rows_kept());

        // Oversized window (5 rows) is again rejected without mutating post-commit state.
        let pos_after = model.fed();
        let rec_after = model.backend().recurrent.clone();
        assert!(matches!(
            model.run_window(&[0, 1, 2, 3, 4]),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(model.fed(), pos_after);
        assert_eq!(model.backend().recurrent, rec_after);
        assert_eq!(model.backend().verify_calls, 1);
    }

    #[test]
    fn certified_greedy_head_matches_exact_row_argmax() {
        let vocab = 64;
        let dim = 16;
        let mut weights = make_head_weights(0xCE17_0001, vocab, dim);

        // Introduce exact tied rows at indices 9, 27, and 51 to verify lowest-id tie breaking.
        let tied_row: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.21 - 1.3).cos()).collect();
        for &idx in &[9usize, 27, 51] {
            weights[idx * dim..(idx + 1) * dim].copy_from_slice(&tied_row);
        }
        // Make one strongly skewed row so interval screening prunes most rows on skewed inputs.
        let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, dim).unwrap();

        let mut model = StepWindowModel::over(
            FakeVerifyBackend::with_weights(weights.clone(), vocab, dim).with_cert_screen(screen),
        );
        model.feed_rows(&[2, 5, 11]).unwrap();

        // Run a 4-row verify window and check every row against exact host `sample_logits`.
        model.run_window(&[1, 3, 7, 13]).unwrap();
        let mut greedy = Sampler::greedy();
        let mut host_ref = Sampler::greedy();
        for row in 0..4 {
            let logits = model.row_logits(row, vocab).unwrap().unwrap();
            let want = sample_logits("ref", &logits, &mut host_ref, vocab).unwrap();
            let got = model.draw(row, &mut greedy, vocab).unwrap();
            assert_eq!(got, want, "row {row} certified greedy mismatch");
        }
        assert_eq!(model.backend().cert_greedy_calls.get(), 4);

        // Explicitly verify exact tie-breaking on both a non-zero tied row (rows 9/27/51 -> 9)
        // and a zero hidden state (all rows tie at 0.0 -> lowest id 0).
        let aligned_tied: Vec<f32> = tied_row.iter().map(|&v| v * 8.0).collect();
        model.backend_mut().last_window_hidden[0] = aligned_tied.clone();
        let tied_logits = model.backend().project_hidden(&aligned_tied);
        let want_aligned =
            sample_logits("ref", &tied_logits, &mut Sampler::greedy(), vocab).unwrap();
        let got_aligned = model.draw(0, &mut greedy, vocab).unwrap();
        assert_eq!(want_aligned, 9);
        assert_eq!(got_aligned, 9);

        let zero_hidden = vec![0.0; dim];
        model.backend_mut().last_window_hidden[0] = zero_hidden.clone();
        let zero_logits = model.backend().project_hidden(&zero_hidden);
        let want_tie = sample_logits("ref", &zero_logits, &mut Sampler::greedy(), vocab).unwrap();
        let got_tie = model.draw(0, &mut greedy, vocab).unwrap();
        assert_eq!(want_tie, 0);
        assert_eq!(got_tie, 0);
        assert_eq!(model.backend().cert_greedy_calls.get(), 6);

        // Armed capture bypasses certified_greedy_row and falls back to sample_logits.
        let calls_before = model.backend().cert_greedy_calls.get();
        let mut captured = Sampler::greedy();
        let handle = captured.arm_capture(4);
        let got_cap = model.draw(1, &mut captured, vocab).unwrap();
        let logits_1 = model.row_logits(1, vocab).unwrap().unwrap();
        let want_cap = sample_logits("ref", &logits_1, &mut Sampler::greedy(), vocab).unwrap();
        assert_eq!(got_cap, want_cap);
        assert_eq!(model.backend().cert_greedy_calls.get(), calls_before);
        assert_eq!(handle.lock().unwrap().positions.len(), 1);
    }

    #[test]
    fn coordinator_tracks_depth_adaptation_and_early_eos_suppression() {
        // Low marginal per-row cost favors drafting when acceptance is high.
        let cost = VerifyCostModel::with_buckets([(1, 10.0), (2, 10.5), (4, 11.2)], 0.4, 0.1);
        let weights = make_head_weights(0xC001, 32, 8);
        let screen = CertifiedHeadScreen::from_row_major(&weights, 32, 8).unwrap();
        let mut coord: StepVerifyCoordinator<u64> =
            StepVerifyCoordinator::new(10, 3, cost).with_certified_head(screen);

        // 1. High acceptance offer -> selects k > 0 and queues two rounds in flight.
        let good_offer = LaneOffer::from_ema(3, 0.9, 0.2, false);
        let (choice0, r0) = coord.begin_planned_round(&good_offer, 3, 100).unwrap();
        assert!(choice0.drafts > 0, "expected drafting on high acceptance");
        assert_eq!(r0.assumed_pos, 10);
        assert_eq!(r0.nextn, choice0.rows);

        let (choice1, r1) = coord.begin_planned_round(&good_offer, 3, 101).unwrap();
        assert_eq!(r1.assumed_pos, 10 + choice0.rows);

        // Complete round 0 with partial accept -> overshoot shifts round 1's effective_pos.
        let accepted0 = 2.min(choice0.rows);
        let overshoot0 = choice0.rows - accepted0;
        let c0 = coord.complete_oldest(accepted0, false, Some(11.1)).unwrap();
        assert_eq!(c0.committed_pos, 10 + accepted0);
        assert_eq!(c0.overshoot, overshoot0);
        assert_eq!(c0.next_corrected_pos, Some(10 + accepted0));
        assert_eq!(c0.ready_to_release, None);
        assert_eq!(coord.next_assumed_pos(), 10 + accepted0 + choice1.rows);

        // 2. Low acceptance + steep verification cost -> automatic fallback to k = 0 (1 row).
        let expensive = VerifyCostModel::with_buckets([(1, 10.0), (2, 18.0), (4, 34.0)], 8.0, 0.1);
        *coord.cost_model_mut() = expensive;
        let poor_offer = LaneOffer::from_ema(3, 0.15, 0.5, false);
        let fallback = coord.choose_depth(&poor_offer, 3);
        assert_eq!(fallback.drafts, 0, "expected auto-fallback to k = 0");
        assert_eq!(fallback.rows, 1);

        // Queue round 2 while round 1 is still in flight, then hit early EOS on round 1.
        let r2 = coord.begin_round(fallback.rows, 102).unwrap();
        assert_eq!(r2.assumed_pos, 10 + accepted0 + choice1.rows);

        let c1 = coord.complete_oldest(1, true, Some(12.0)).unwrap();
        assert_eq!(
            c1.outcome,
            RoundOutcome::Committed {
                accepted_tokens: 1,
                hit_stop: true,
            }
        );
        assert_eq!(c1.committed_pos, 10 + accepted0 + 1);
        assert_eq!(c1.next_corrected_pos, None);
        assert_eq!(c1.ready_to_release, Some(100));

        // Stopped pipeline rejects new rounds until flushed.
        assert!(coord.begin_round(1, 103).is_err());

        // Round 2 was already in flight -> suppressed to zero-token NoOp without advancing pos.
        let c2 = coord.complete_oldest(1, false, Some(10.0)).unwrap();
        assert_eq!(c2.outcome, RoundOutcome::NoOp);
        assert_eq!(c2.emitted_tokens, 0);
        assert_eq!(c2.committed_pos, c1.committed_pos);
        assert_eq!(c2.ready_to_release, Some(101));

        // Flushing drains remaining deferred metadata in FIFO order and re-enables rounds.
        assert_eq!(coord.flush_all(), vec![102]);
        assert_eq!(coord.next_assumed_pos(), c1.committed_pos);

        // Certified head helper matches exact argmax.
        let hidden = vec![0.5f32; 8];
        let cert = coord
            .certify_greedy(&hidden, |v| {
                exact_dot_f64(&weights[v * 8..(v + 1) * 8], &hidden)
            })
            .unwrap()
            .expect("certified head attached");
        let logits: Vec<f32> = (0..32)
            .map(|v| exact_dot_f64(&weights[v * 8..(v + 1) * 8], &hidden) as f32)
            .collect();
        let ref_tok = sample_logits("ref", &logits, &mut Sampler::greedy(), 32).unwrap();
        assert_eq!(cert.token_id, ref_tok);
    }

    #[test]
    fn backend_failure_latches_and_forces_full_reset_with_generation_bump() {
        let mut model = StepWindowModel::over(FakeVerifyBackend::new(99, VOCAB, DIM))
            .with_rollback_ring(RecurrentRollbackRing::new(8).unwrap());
        model.feed_rows(&[1, 2]).unwrap();
        let gen0 = model.kept_generation();

        // 1. MemoryPlan on keep during run_window does NOT latch failure.
        model
            .backend()
            .fail_keep
            .set(Some(EngError::MemoryPlan("oom".into())));
        assert!(matches!(
            model.run_window(&[3, 4]),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(!model.is_failed());
        assert!(!model.has_pending_window());

        // 2. Backend error during run_window latches failure, aborts ring, and forces full reset.
        model.backend_mut().fail_verify = true;
        assert!(model.run_window(&[3, 4]).is_err());
        assert!(model.is_failed());
        assert!(!model.has_pending_window());
        assert!(!model.rollback_ring().unwrap().has_in_flight());
        model.backend_mut().fail_verify = false;

        model.reset().unwrap();
        assert!(!model.is_failed());
        assert_eq!(model.fed(), 0);
        assert_eq!(model.backend().full_resets, 1);
        assert_eq!(model.backend().running_resets, 0);
        assert_eq!(model.kept_generation(), gen0 + 1);

        // Subsequent healthy reset uses reset_running without bumping generation.
        model.reset().unwrap();
        assert_eq!(model.backend().full_resets, 1);
        assert_eq!(model.backend().running_resets, 1);
        assert_eq!(model.kept_generation(), gen0 + 1);

        // 3. Backend error during commit_window rollback (put_back) latches failure & clears window.
        model.feed_rows(&[1, 2]).unwrap();
        let gen1 = model.kept_generation();
        let window = Window::new(model.fed(), vec![5, 6], Vec::new());
        model.run_window(&window.input(3)).unwrap();
        model.backend_mut().fail_put_back = Some(EngError::Backend {
            operation: "fake_step_verify",
            message: "h2d failed".to_owned(),
        });
        let partial_commit = Commit {
            committed_rows: 3,
            kept_rows: 1,
            discarded_rows: 2,
            state_slot: 0,
        };
        assert!(model.commit_window(&partial_commit).is_err());
        assert!(model.is_failed());
        assert!(!model.has_pending_window());
        assert!(!model.rollback_ring().unwrap().has_in_flight());

        model.reset().unwrap();
        assert_eq!(model.backend().full_resets, 2);
        assert_eq!(model.kept_generation(), gen1 + 1);

        // 4. Backend error during commit_window replay (feed_rows) latches failure & forces reset.
        model.feed_rows(&[1, 2]).unwrap();
        let gen2 = model.kept_generation();
        let window = Window::new(model.fed(), vec![5, 6], Vec::new());
        model.run_window(&window.input(3)).unwrap();
        model.backend_mut().fail_feed = true;
        assert!(model.commit_window(&partial_commit).is_err());
        assert!(model.is_failed());
        assert!(!model.has_pending_window());
        model.backend_mut().fail_feed = false;

        model.reset().unwrap();
        assert_eq!(model.backend().full_resets, 3);
        assert_eq!(model.kept_generation(), gen2 + 1);

        // 5. Row-count mismatch from verify_rows_logits latches failure and forces full reset.
        model.feed_rows(&[1, 2]).unwrap();
        let gen3 = model.kept_generation();
        model.backend_mut().wrong_verify_row_count = true;
        assert!(matches!(
            model.run_window(&[3, 4]),
            Err(EngError::Backend { .. })
        ));
        assert!(model.is_failed());
        assert!(!model.has_pending_window());
        model.backend_mut().wrong_verify_row_count = false;

        model.reset().unwrap();
        assert_eq!(model.backend().full_resets, 4);
        assert_eq!(model.kept_generation(), gen3 + 1);
    }

    #[test]
    fn commit_rows_hook_fires_for_non_recurrent_partial_accept() {
        let mut backend = FakeVerifyBackend::new(7, VOCAB, DIM);
        backend.has_recurrent_state = false;
        let mut model = StepWindowModel::over(backend);
        model.feed_rows(&[1, 2]).unwrap();

        let window = Window::new(model.fed(), vec![5, 6, 7], Vec::new());
        model.run_window(&window.input(3)).unwrap();
        let partial = Commit {
            committed_rows: 4,
            kept_rows: 2,
            discarded_rows: 2,
            state_slot: 0,
        };
        model.commit_window(&partial).unwrap();
        assert_eq!(model.fed(), 4);
        assert_eq!(model.backend().put_back_calls, 0);
        assert_eq!(model.backend().committed_rows_seen, vec![4]);
    }

    #[test]
    fn device_only_exact_verify_skips_logits_and_falls_back_cleanly() {
        struct ExactBackend {
            inner: FakeVerifyBackend,
            can_exact: bool,
            run_exact_ok: bool,
            fail_exact: bool,
            logits_calls: usize,
            device_only_calls: usize,
            exact_verdict: Option<ChainVerdict>,
        }
        impl StepVerifyBackend for ExactBackend {
            const OPERATION: &'static str = "fake_exact_backend";
            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.inner.feed_rows(tokens, pos)
            }
            fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                self.inner.decode_row_logits(token, pos)
            }
            fn verify_rows_logits(
                &mut self,
                tokens: &[u32],
                pos: usize,
            ) -> Result<Vec<Vec<f32>>, EngError> {
                self.logits_calls += 1;
                self.inner.verify_rows_logits(tokens, pos)
            }
            fn can_verify_rows_exact(
                &self,
                rows: usize,
                _pos: usize,
                _sampler_vocab: usize,
                params: SamplingParams,
            ) -> bool {
                self.can_exact && rows >= 2 && !params.is_greedy()
            }
            fn verify_rows_device_only(
                &mut self,
                tokens: &[u32],
                pos: usize,
                _sampler_vocab: usize,
                _params: SamplingParams,
            ) -> Result<bool, EngError> {
                self.device_only_calls += 1;
                if self.fail_exact {
                    return Err(EngError::Backend {
                        operation: Self::OPERATION,
                        message: "injected exact verify failure".to_owned(),
                    });
                }
                if !self.run_exact_ok {
                    return Ok(false);
                }
                let _ = self.inner.verify_rows_logits(tokens, pos)?;
                Ok(true)
            }
            fn verify_rows_exact(
                &mut self,
                _tokens: &[u32],
                _pos: usize,
                _sampler_vocab: usize,
                _seed: u64,
                _params: SamplingParams,
                _eos: &[u32],
                _limit: usize,
            ) -> Result<Option<ChainVerdict>, EngError> {
                Ok(self.exact_verdict.clone())
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.inner.reset()
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                self.inner.reset_running()
            }
            fn kept_bytes(&self) -> u64 {
                self.inner.kept_bytes()
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                self.inner.keep(rows)
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.inner.put_back(kept)
            }
        }

        let params = SamplingParams::new(0.8, 1.0, 0).expect("plain temperature");
        let make = |run_exact_ok, fail_exact| {
            let backend = ExactBackend {
                inner: FakeVerifyBackend::new(11, VOCAB, DIM),
                can_exact: true,
                run_exact_ok,
                fail_exact,
                logits_calls: 0,
                device_only_calls: 0,
                exact_verdict: Some(ChainVerdict {
                    tokens: vec![2, 3],
                    accepted_drafts: 1,
                    stopped: false,
                    row_overlaps: vec![0.0; 2],
                }),
            };
            StepWindowModel::over(backend)
                .with_rollback_ring(RecurrentRollbackRing::new(3).expect("ring"))
        };

        // 1. Device-only path skips verify_rows_logits and forbids host row_logits reads.
        let mut model = make(true, false);
        model.feed_rows(&[1, 2]).unwrap();
        assert!(model.can_verify_rows_exact(3, VOCAB, params));
        model.run_window_exact(&[3, 4, 5], VOCAB, params).unwrap();
        assert_eq!(model.backend().device_only_calls, 1);
        assert_eq!(model.backend().logits_calls, 0);
        let err = model.row_logits(0, VOCAB).unwrap_err();
        assert!(
            format!("{err:?}").contains("device-only exact verify"),
            "{err:?}"
        );
        let verdict = model
            .verify_rows_exact(&[3, 4, 5], 2, VOCAB, 42, params, &[], 8)
            .unwrap()
            .unwrap();
        assert_eq!(verdict.accepted_drafts, 1);
        model
            .commit_window(&Commit {
                committed_rows: 4,
                kept_rows: 2,
                discarded_rows: 1,
                state_slot: 0,
            })
            .unwrap();
        assert_eq!(model.fed(), 4);

        // 2. Ok(false) falls back seamlessly to verify_rows_logits.
        let mut fallback = make(false, false);
        fallback.feed_rows(&[1, 2]).unwrap();
        fallback
            .run_window_exact(&[3, 4, 5], VOCAB, params)
            .unwrap();
        assert_eq!(fallback.backend().device_only_calls, 1);
        assert_eq!(fallback.backend().logits_calls, 1);
        assert!(fallback.row_logits(0, VOCAB).unwrap().is_some());

        // 3. Err latches failure and aborts the rollback ring cleanly.
        let mut failing = make(true, true);
        failing.feed_rows(&[1, 2]).unwrap();
        assert!(matches!(
            failing.run_window_exact(&[3, 4, 5], VOCAB, params),
            Err(EngError::Backend { .. })
        ));
        assert!(failing.is_failed());
        assert!(!failing.has_pending_window());
        assert!(!failing.rollback_ring().unwrap().has_in_flight());

        // 4. Ok(None) from verify_rows_exact on a device-only window yields typed Err, no panic.
        let mut declined_exact = make(true, false);
        declined_exact.backend_mut().exact_verdict = None;
        declined_exact.feed_rows(&[1, 2]).unwrap();
        declined_exact
            .run_window_exact(&[3, 4, 5], VOCAB, params)
            .unwrap();
        assert!(
            declined_exact
                .verify_rows_exact(&[3, 4, 5], 2, VOCAB, 42, params, &[], 8)
                .unwrap()
                .is_none()
        );
        let draw_err = declined_exact
            .draw(0, &mut Sampler::greedy(), VOCAB)
            .unwrap_err();
        assert!(
            format!("{draw_err:?}").contains("device-only exact"),
            "{draw_err:?}"
        );
        let row_err = declined_exact.row_logits(0, VOCAB).unwrap_err();
        assert!(
            format!("{row_err:?}").contains("device-only exact"),
            "{row_err:?}"
        );
    }
}
