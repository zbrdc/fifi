//! [`DeviceStep`] over a step that runs embedding rows.
//!
//! A [`RowsStep`] runs f32 embedding rows through its layers and launches its output head; an
//! [`Embedding`] turns token ids into those rows on the host. [`RowsDeviceStep`] is the shared
//! [`ChunkStep`] over the two, so the walk bounds every feed, cuts its chunks and reads every
//! chunk's status word, and the [`DeviceStep`] the shared stepper drives: one decode through the
//! output head, and the prefix state through the `keep` contract.

use std::cell::Cell;
use std::rc::Rc;

use crate::EngError;
use crate::family::session::Kept;
use crate::family::step::keep;
use crate::family::step::scratch::Core;
use crate::family::step::snapshot::StateSnapshot;
use crate::family::step::state::{AsyncStageOwner, State};
use crate::family::step::stepper::{DeviceStep, ShortlistIo};
use crate::family::step::tail::read_logits_row;
use crate::family::step::walk::{self, ChunkStep, HeadRows};
use crate::kernels::cuda::{CudaContext, DeviceStream};

fn export_snapshot_maybe_staged(
    stage_owner: &AsyncStageOwner,
    ctx: &CudaContext,
    state: &State,
    stream: &DeviceStream,
    rows: usize,
) -> Result<Option<StateSnapshot>, EngError> {
    if let Some(res) = stage_owner.with_stage(ctx, |stage| {
        state.export_cuda_snapshot_staged(ctx, stream, stage, rows)
    }) {
        return res.map(Some);
    }
    state.export_cuda_snapshot(stream, rows).map(Some)
}

fn import_snapshot_maybe_staged(
    stage_owner: &AsyncStageOwner,
    ctx: &CudaContext,
    state: &State,
    stream: &DeviceStream,
    snap: &StateSnapshot,
) -> Result<(), EngError> {
    if let Some(res) = stage_owner.with_stage(ctx, |stage| {
        state.import_cuda_snapshot_staged(ctx, stream, stage, snap)
    }) {
        return res;
    }
    state.import_cuda_snapshot(stream, snap)
}

/// The embedding rows a step feeds.
pub(crate) trait Embedding {
    /// The token ids the table holds.
    #[cfg(test)]
    fn vocab(&self) -> usize;
    /// Appends the rows of `tokens`, `hidden` values each, or refuses an id outside the table.
    fn extend_rows(&self, tokens: &[u32], rows: &mut Vec<f32>) -> Result<(), EngError>;
}

/// A step over f32 embedding rows.
pub(crate) trait RowsStep {
    /// Operation label attached to backend and sampling errors.
    const OPERATION: &'static str;

    fn family(&self) -> &'static str;
    /// The most rows of one chunk.
    fn chunk_rows(&self) -> usize;
    fn hidden(&self) -> usize;
    fn vocab(&self) -> usize;
    /// Runs 1..=`chunk_rows` rows of `hidden` values, whose first row sits at `pos0`, through
    /// every layer without the output head. The step refuses a span past `state().rows()`: a
    /// decoded row reaches it without the walk's check.
    fn run(&mut self, rows: &[f32], pos0: usize) -> Result<(), EngError>;
    /// Reports whether [`Self::run`] accepts precomputed embedding rows directly.
    fn supports_embed_rows(&self) -> bool {
        true
    }
    /// Runs 1..=`chunk_rows` token ids alongside their embedding rows starting at `pos0`.
    /// Steps with token-conditioned per-layer inputs override this to capture `tokens`.
    fn run_tokens(&mut self, _tokens: &[u32], rows: &[f32], pos0: usize) -> Result<(), EngError> {
        self.run(rows, pos0)
    }
    /// Runs 1..=`chunk_rows` token ids and embedding rows when no logits row will be read.
    /// Defaults to [`Self::run_tokens`].
    fn run_tokens_no_logits(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos0: usize,
    ) -> Result<(), EngError> {
        self.run_tokens(tokens, rows, pos0)
    }
    /// Runs 1..=`chunk_rows` token ids directly via on-device embedding lookup starting at `pos0`.
    /// Defaults to refusing; steps with device-resident embedding tables override this.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "called by IdsDeviceStep when Bolt E4B serves via GemmaStep"
        )
    )]
    fn run_ids(&mut self, _tokens: &[u32], _pos0: usize) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: on-device token embedding is not supported",
            self.family()
        )))
    }
    /// Runs 1..=`chunk_rows` token ids on device when no logits row will be read.
    /// Defaults to [`Self::run_ids`].
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "called by IdsDeviceStep when Bolt E4B serves via GemmaStep"
        )
    )]
    fn run_ids_no_logits(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.run_ids(tokens, pos0)
    }
    /// Launches the output head of the chunk just run; the logits of its row `row` land in
    /// `core().logits`.
    fn head_row(&self, row: usize) -> Result<(), EngError>;
    /// The status word of the chunk just run, once its kernels finished.
    fn check_status(&self) -> Result<(), EngError> {
        Ok(())
    }
    /// Must return the same [`CudaContext`] across calls. `AsyncStageOwner` caches one
    /// `SnapshotStage` allocated against the first context seen.
    fn ctx(&self) -> &Rc<CudaContext>;
    fn stream(&self) -> &DeviceStream;
    fn core(&self) -> &Core;
    /// The position-addressed cache: its rows bound a feed, the `keep` contract rewinds it.
    fn state(&self) -> &State;
}

/// [`DeviceStep`] over an [`RowsStep`] and the embedding table `E` at the token ids.
pub(crate) struct RowsDeviceStep<S, E> {
    // Declared before `step` so pinned buffers/events drop before `S`'s `CudaContext`.
    stage_owner: AsyncStageOwner,
    pub(crate) step: S,
    embedding: E,
    /// Rows of the chunk in flight.
    rows: Cell<usize>,
}

impl<S: RowsStep, E: Embedding> RowsDeviceStep<S, E> {
    #[cfg(test)]
    pub(crate) fn new(step: S, embedding: E) -> Result<Self, EngError> {
        if embedding.vocab() != step.vocab() {
            return Err(EngError::BadRequest(format!(
                "{}: the embedding holds {} tokens and the step a vocabulary of {}",
                step.family(),
                embedding.vocab(),
                step.vocab()
            )));
        }
        Ok(Self {
            stage_owner: AsyncStageOwner::from_env(),
            step,
            embedding,
            rows: Cell::new(0),
        })
    }

    fn embedding_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut rows = Vec::new();
        self.embedding.extend_rows(tokens, &mut rows)?;
        let hidden = self.step.hidden();
        if rows.len() != tokens.len() * hidden {
            return Err(EngError::Backend {
                operation: S::OPERATION,
                message: format!(
                    "{}: the embedding returned {} values for {} rows of {hidden}",
                    self.step.family(),
                    rows.len(),
                    tokens.len()
                ),
            });
        }
        Ok(rows)
    }
}

impl<S: RowsStep, E: Embedding> ChunkStep for RowsDeviceStep<S, E> {
    fn family(&self) -> &'static str {
        self.step.family()
    }

    fn chunk_rows(&self) -> usize {
        self.step.chunk_rows()
    }

    fn cells(&self) -> usize {
        self.step.state().rows()
    }

    fn vocab(&self) -> usize {
        self.step.vocab()
    }

    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        let rows = self.embedding_rows(tokens)?;
        self.rows.set(tokens.len());
        self.step.run_tokens(tokens, &rows, pos0)
    }

    fn run_chunk_no_logits(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        let rows = self.embedding_rows(tokens)?;
        // Reject any `head_row` call after a chunk whose trailing non-state layers may have skipped.
        self.rows.set(0);
        self.step.run_tokens_no_logits(tokens, &rows, pos0)
    }

    fn check_status(&self) -> Result<(), EngError> {
        self.step.check_status()
    }

    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        walk::check_head_row(self.step.family(), row, self.rows.get())?;
        self.step.head_row(row)?;
        self.step.stream().synchronize()?;
        read_logits_row(self.step.stream(), &self.step.core().logits, self.vocab())
    }

    fn drain(&self) -> Result<(), EngError> {
        self.step.stream().synchronize()
    }
}

impl<S: RowsStep, E: Embedding> DeviceStep for RowsDeviceStep<S, E> {
    const OPERATION: &'static str = S::OPERATION;

    fn prefill_rows(&self) -> Option<usize> {
        Some(self.step.chunk_rows().max(1))
    }

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        walk::feed(self, tokens, pos, HeadRows::None)?;
        Ok(())
    }

    fn supports_embed_rows(&self) -> bool {
        self.step.supports_embed_rows()
    }

    fn feed_embed_rows(
        &mut self,
        rows: &[f32],
        row_width: usize,
        pos: usize,
    ) -> Result<(), EngError> {
        if !self.step.supports_embed_rows() {
            return Err(EngError::BadRequest(format!(
                "{}: precomputed embedding row feeds are not supported",
                self.step.family()
            )));
        }
        let hidden = self.step.hidden();
        if row_width != hidden {
            return Err(EngError::BadRequest(format!(
                "{}: embed row width {row_width} does not match hidden {hidden}",
                self.step.family()
            )));
        }
        if !rows.len().is_multiple_of(row_width) {
            return Err(EngError::BadRequest(format!(
                "{}: embed_rows length {} is not a multiple of hidden {hidden}",
                self.step.family(),
                rows.len()
            )));
        }
        if rows.is_empty() {
            return Ok(());
        }
        if let Some((idx, &val)) = rows.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngError::BadRequest(format!(
                "{}: embed_rows contains non-finite value {val} at element {idx}",
                self.step.family()
            )));
        }
        let total = rows.len() / row_width;
        let end = pos.checked_add(total).ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: position overflow in feed_embed_rows",
                self.step.family()
            ))
        })?;
        let state_rows = self.step.state().rows();
        if end > state_rows {
            return Err(EngError::BadRequest(format!(
                "{}: feed range {pos}..{end} exceeds state rows {state_rows}",
                self.step.family()
            )));
        }
        let chunk_elems = self
            .step
            .chunk_rows()
            .max(1)
            .checked_mul(hidden)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: chunk size overflow in feed_embed_rows",
                    self.step.family()
                ))
            })?;
        // Invalidate any prior chunk row count before feeding raw embedding rows.
        self.rows.set(0);
        let mut cur_pos = pos;
        for chunk in rows.chunks(chunk_elems) {
            let n = chunk.len() / hidden;
            self.step.run(chunk, cur_pos)?;
            self.step.check_status()?;
            cur_pos += n;
        }
        self.step.stream().synchronize()?;
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        self.run_chunk(&[token], pos)?;
        self.check_status()?;
        self.step.head_row(0)
    }

    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        Some(
            self.step
                .core()
                .shortlist_io(self.step.ctx(), self.step.stream(), self.vocab()),
        )
    }

    /// Greedy picks run through the logits row.
    fn takes_tokens(&self) -> bool {
        false
    }

    fn decode_token(&mut self, _token: u32, _pos: usize, _vocab: usize) -> Result<u32, EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this step samples from its logits row",
            self.step.family()
        )))
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.step.state().reset(self.step.stream())?;
        self.step.core().cur.set(0);
        self.step.stream().synchronize()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        keep::reset_running(self.step.state(), self.step.stream())?;
        self.step.core().cur.set(0);
        Ok(())
    }

    fn kept_bytes(&self) -> u64 {
        keep::bytes(self.step.state())
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        keep::keep(self.step.state(), self.step.stream(), rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        keep::put_back(self.step.state(), self.step.stream(), kept)?;
        self.step.core().cur.set(0);
        Ok(())
    }

    fn step_state(&self) -> Option<(&State, &DeviceStream)> {
        Some((self.step.state(), self.step.stream()))
    }

    fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>, EngError> {
        export_snapshot_maybe_staged(
            &self.stage_owner,
            self.step.ctx(),
            self.step.state(),
            self.step.stream(),
            rows,
        )
    }

    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        import_snapshot_maybe_staged(
            &self.stage_owner,
            self.step.ctx(),
            self.step.state(),
            self.step.stream(),
            snap,
        )?;
        self.after_state_import();
        Ok(())
    }

    /// An imported state starts a new chunk: the plane and the row count begin at zero.
    fn after_state_import(&mut self) {
        self.step.core().cur.set(0);
        self.rows.set(0);
    }
}

/// [`DeviceStep`] over a [`RowsStep`] that embeds token ids directly on device via
/// [`RowsStep::run_ids`], avoiding host embedding reads and double residency.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by staged Bolt E4B GemmaStep opener prior to serve cutover"
    )
)]
pub(crate) struct IdsDeviceStep<S> {
    // Declared before `step` so pinned buffers/events drop before `S`'s `CudaContext`.
    stage_owner: AsyncStageOwner,
    pub(crate) step: S,
    rows: Cell<usize>,
}

impl<S: RowsStep> IdsDeviceStep<S> {
    pub(crate) fn new(step: S) -> Self {
        Self {
            stage_owner: AsyncStageOwner::from_env(),
            step,
            rows: Cell::new(0),
        }
    }
}

impl<S: RowsStep> ChunkStep for IdsDeviceStep<S> {
    fn family(&self) -> &'static str {
        self.step.family()
    }

    fn chunk_rows(&self) -> usize {
        self.step.chunk_rows()
    }

    fn cells(&self) -> usize {
        self.step.state().rows()
    }

    fn vocab(&self) -> usize {
        self.step.vocab()
    }

    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.rows.set(tokens.len());
        self.step.run_ids(tokens, pos0)
    }

    fn run_chunk_no_logits(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        // Reject any `head_row` call after a chunk whose trailing non-state layers may have skipped.
        self.rows.set(0);
        self.step.run_ids_no_logits(tokens, pos0)
    }

    fn check_status(&self) -> Result<(), EngError> {
        self.step.check_status()
    }

    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        walk::check_head_row(self.step.family(), row, self.rows.get())?;
        self.step.head_row(row)?;
        self.step.stream().synchronize()?;
        read_logits_row(self.step.stream(), &self.step.core().logits, self.vocab())
    }

    fn drain(&self) -> Result<(), EngError> {
        self.step.stream().synchronize()
    }
}

impl<S: RowsStep> DeviceStep for IdsDeviceStep<S> {
    const OPERATION: &'static str = S::OPERATION;

    fn prefill_rows(&self) -> Option<usize> {
        Some(self.step.chunk_rows().max(1))
    }

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        walk::feed(self, tokens, pos, HeadRows::None)?;
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        self.run_chunk(&[token], pos)?;
        self.check_status()?;
        self.step.head_row(0)
    }

    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        Some(
            self.step
                .core()
                .shortlist_io(self.step.ctx(), self.step.stream(), self.vocab()),
        )
    }

    fn takes_tokens(&self) -> bool {
        false
    }

    fn decode_token(&mut self, _token: u32, _pos: usize, _vocab: usize) -> Result<u32, EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this step samples from its logits row",
            self.step.family()
        )))
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.step.state().reset(self.step.stream())?;
        self.step.core().cur.set(0);
        self.rows.set(0);
        self.step.stream().synchronize()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        keep::reset_running(self.step.state(), self.step.stream())?;
        self.step.core().cur.set(0);
        self.rows.set(0);
        Ok(())
    }

    fn kept_bytes(&self) -> u64 {
        keep::bytes(self.step.state())
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        keep::keep(self.step.state(), self.step.stream(), rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        keep::put_back(self.step.state(), self.step.stream(), kept)?;
        self.step.core().cur.set(0);
        Ok(())
    }

    fn step_state(&self) -> Option<(&State, &DeviceStream)> {
        Some((self.step.state(), self.step.stream()))
    }

    fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>, EngError> {
        export_snapshot_maybe_staged(
            &self.stage_owner,
            self.step.ctx(),
            self.step.state(),
            self.step.stream(),
            rows,
        )
    }

    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        import_snapshot_maybe_staged(
            &self.stage_owner,
            self.step.ctx(),
            self.step.state(),
            self.step.stream(),
            snap,
        )?;
        self.after_state_import();
        Ok(())
    }

    fn after_state_import(&mut self) {
        self.step.core().cur.set(0);
        self.rows.set(0);
    }
}
