//! The walk of a step.
//!
//! [`feed`] cuts tokens into pieces of the step's chunk size, checks the bounds and collects the
//! head rows. [`visits`] runs one chunk through a model's visits: every visit is a mixer half
//! and a feed-forward half, and every half reads its input rows from the residual, runs its
//! branch and returns the branch to the residual. A model supplies the three parts of a half
//! ([`Visits`]); the order, and the point after each half where a caller may read rows, are
//! shared.

use std::ops::Range;

use crate::EngError;

/// Which rows of a fed chunk run through the output head.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HeadRows {
    None,
    Last,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "multi-row verify head selection for shared speculative backends"
        )
    )]
    All,
}

/// A model's forward pass over one chunk of token rows.
pub(crate) trait ChunkStep {
    /// The name of the model in refusals.
    fn family(&self) -> &'static str;
    /// The most rows of one chunk.
    fn chunk_rows(&self) -> usize;
    /// Positions the state holds.
    fn cells(&self) -> usize;
    fn vocab(&self) -> usize;
    /// Runs `tokens` (at most [`Self::chunk_rows`]) at positions `pos0..` through every layer.
    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError>;
    /// Runs `tokens` when no logits row will be read from this chunk. Steps whose trailing layers
    /// write no persistent cross-token state override this to skip them; the default runs all
    /// layers.
    fn run_chunk_no_logits(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.run_chunk(tokens, pos0)
    }
    /// Reads the device status word of the chunk just run, once its kernels finished. A fault the
    /// kernels recorded is the error of the feed; the walk asks after every chunk. A step without
    /// a status word keeps the default.
    fn check_status(&self) -> Result<(), EngError> {
        Ok(())
    }
    /// The logits of row `row` of the chunk just run.
    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError>;
    /// Waits for the queued work of the step.
    fn drain(&self) -> Result<(), EngError>;
}

/// Refuses `n` rows at `pos0` that leave the `cells` positions the state holds.
pub(crate) fn check_span(
    family: &str,
    pos0: usize,
    n: usize,
    cells: usize,
) -> Result<(), EngError> {
    if pos0.checked_add(n).is_some_and(|end| end <= cells) {
        return Ok(());
    }
    Err(EngError::ContextLimit(format!(
        "{family}: {n} rows at position {pos0} exceed the {cells} cached positions"
    )))
}

/// Refuses head row `row` of a chunk of `n` rows: the residual of a row the chunk did not run
/// still holds the previous chunk's values.
pub(crate) fn check_head_row(family: &str, row: usize, n: usize) -> Result<(), EngError> {
    if row < n {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "{family}: head row {row} is outside the {n} rows of the chunk"
    )))
}

/// Feeds `tokens` at positions `pos0..`, in chunks. Returns the logits of the rows `head` names
/// (one row of `vocab` values each). The status word of every chunk is read before the next
/// chunk runs.
pub(crate) fn feed<S: ChunkStep>(
    step: &mut S,
    tokens: &[u32],
    pos0: usize,
    head: HeadRows,
) -> Result<Vec<Vec<f32>>, EngError> {
    let family = step.family();
    if tokens.is_empty() {
        return Err(EngError::BadRequest(format!(
            "{family}: a feed needs a token"
        )));
    }
    check_span(family, pos0, tokens.len(), step.cells())?;
    if let Some(&token) = tokens.iter().find(|&&t| t as usize >= step.vocab()) {
        return Err(EngError::BadRequest(format!(
            "{family}: token {token} is outside the vocabulary of {}",
            step.vocab()
        )));
    }
    let chunk = step.chunk_rows();
    let mut logits = Vec::new();
    let mut done = 0;
    while done < tokens.len() {
        let piece = &tokens[done..(done + chunk).min(tokens.len())];
        let last_piece = done + piece.len() == tokens.len();
        if head == HeadRows::None || (head == HeadRows::Last && !last_piece) {
            step.run_chunk_no_logits(piece, pos0 + done)?;
        } else {
            step.run_chunk(piece, pos0 + done)?;
        }
        step.check_status()?;
        match head {
            HeadRows::None => {}
            HeadRows::Last if !last_piece => {}
            HeadRows::Last => logits.push(step.head_row(piece.len() - 1)?),
            HeadRows::All => {
                for row in 0..piece.len() {
                    logits.push(step.head_row(row)?);
                }
            }
        }
        done += piece.len();
    }
    if head == HeadRows::None {
        step.drain()?;
    }
    Ok(logits)
}

/// The two halves of a visit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Half {
    Mixer,
    Forward,
}

/// Host cursor state mutated inside [`Visits::read`] / [`Visits::apply`] during a model walk.
/// Captured and replayed across per-layer CUDA Graph phases so residual alternation and deferred
/// forward-delta folding match eager execution identically.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "consumed by CUDA trunk-graphed walk paths")
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WalkGraphState {
    pub(crate) cur: usize,
    pub(crate) pending_forward_delta: bool,
}

/// Per-visit CUDA Graph segmentation strategy during trunk-graphed walks.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "consumed by CUDA trunk-graphed walk paths")
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VisitGraphMode {
    /// Capture/replay the full visit (`enter`, both halves, and `input_rows`) in one graph.
    WholeVisit,
    /// Capture/replay pre-forward, run `Forward::branch` eagerly, and capture/replay `Forward::apply`
    /// plus `input_rows` in a post-forward graph.
    PreForwardWithPost,
    /// Capture/replay pre-forward, run `Forward::branch` eagerly, and run `Forward::apply` plus
    /// `input_rows` eagerly (e.g., for a deferred delta that emits zero device launches).
    PreForwardOnly,
}

/// Lifecycle callback events from graphed walk runners keep model-local host state synchronized.
/// A runner emits them on a capture refusal with a retry, and on a captured-graph replay that
/// skips the body.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "consumed by CUDA trunk-graphed walk paths")
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphPhaseEvent {
    BeforeCaptureRetry,
    AfterReplayed,
}

/// The visits of a model over one chunk of rows.
pub(crate) trait Visits {
    /// Absolute visit indices of the whole walk.
    fn range(&self) -> Range<usize>;
    /// Queued before the first visit of a chunk of `n` rows.
    fn begin(&mut self, _n: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// Queued before the first half of visit `visit`, for a model whose state changes between
    /// visits outside their halves (a repeated pass that restarts its streams). Device work only:
    /// a recorded step replays it as recorded.
    fn enter(&mut self, _visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// The residual read of a half: its input rows, normed.
    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError>;
    /// The branch of a half over the rows the read left; `p0` is the position of row 0.
    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError>;
    /// The return of the branch rows to the residual.
    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError>;
    /// The input rows folded into the residual after `visit`: an n-gram block a model adds once
    /// the visit's feed-forward half returned. The default does nothing, so a model without them
    /// is unchanged; a model whose recipe names input rows implements this, and its open path
    /// refuses when it cannot apply them.
    fn input_rows(&mut self, _visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// Returns walk-local host cursor state (`cur`, `pending_forward_delta`) at phase boundaries.
    fn graph_state(&self) -> WalkGraphState {
        WalkGraphState::default()
    }
    /// Restores walk-local host cursor state after replaying or running a graphed visit phase.
    fn set_graph_state(&self, _state: WalkGraphState) {}
    /// Selects per-visit CUDA Graph segmentation for active per-layer trunk graphs.
    fn graph_mode(&self, _visit: usize) -> VisitGraphMode {
        VisitGraphMode::PreForwardOnly
    }
    /// Notifies the walk owner of a graphed phase that retries after refusal or replays.
    fn on_graph_phase(&self, _visit: usize, _is_post: bool, _event: GraphPhaseEvent) {}
}

/// Runs a chunk of `n` rows whose first row sits at `p0` through every visit of `model`. `tap`
/// runs after each half, behind its launches: a trace or a reader of the rows of that point.
pub(crate) fn visits<V: Visits + ?Sized>(
    model: &mut V,
    n: usize,
    p0: usize,
    tap: impl FnMut(usize, Half) -> Result<(), EngError>,
) -> Result<(), EngError> {
    model.begin(n)?;
    let range = model.range();
    visits_in(model, range, n, p0, tap)
}

/// Runs a caller-validated range of absolute visits on an already started chunk. A caller can
/// split the walk at an external residual update without running `begin` again.
pub(crate) fn visits_in<V: Visits + ?Sized>(
    model: &mut V,
    range: Range<usize>,
    n: usize,
    p0: usize,
    tap: impl FnMut(usize, Half) -> Result<(), EngError>,
) -> Result<(), EngError> {
    walk_ranks([model], range, n, p0, |_| Ok(()), tap)
}

/// Two attention shards with replicated feed-forwards. A failed sum must stop
/// both ranks before a site can fold a partial projection into its residual.
#[cfg(test)]
pub(crate) fn paired_attention<V: Visits>(
    [a, b]: [&mut V; 2],
    n: usize,
    p0: usize,
    sum: impl FnMut(usize) -> Result<(), EngError>,
) -> Result<(), EngError> {
    let range = a.range();
    if range.is_empty() || range != b.range() {
        return Err(EngError::BadRequest(
            "attention ranks need matching visits".into(),
        ));
    }
    a.begin(n)?;
    b.begin(n)?;
    walk_ranks([a, b], range, n, p0, sum, |_, _| Ok(()))
}

fn walk_ranks<V: Visits + ?Sized, const R: usize>(
    mut ranks: [&mut V; R],
    range: Range<usize>,
    n: usize,
    p0: usize,
    mut sum: impl FnMut(usize) -> Result<(), EngError>,
    mut tap: impl FnMut(usize, Half) -> Result<(), EngError>,
) -> Result<(), EngError> {
    for visit in range {
        for model in &mut ranks {
            model.enter(visit, n, p0)?;
        }
        for half in [Half::Mixer, Half::Forward] {
            for model in &mut ranks {
                model.read(visit, half, n)?;
                model.branch(visit, half, n, p0)?;
            }
            if half == Half::Mixer {
                sum(visit)?;
            }
            for model in &mut ranks {
                model.apply(visit, half, n)?;
            }
            tap(visit, half)?;
        }
        for model in &mut ranks {
            model.input_rows(visit, n, p0)?;
        }
    }
    Ok(())
}

/// Runs each visit in `range`, passing the static pre-forward prefix (`enter`, the full `Mixer`
/// half, and `Forward::read`) into `replay_pre` so compatible single-row decode steps can capture
/// and replay trunk launches per layer while leaving `Forward::branch` (e.g. dynamic MoE),
/// `Forward::apply`, and `input_rows` eager.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "consumed by CUDA graphed walk paths")
)]
pub(crate) fn visits_in_pre_forward_graphed<V: Visits + ?Sized>(
    model: &mut V,
    range: Range<usize>,
    n: usize,
    p0: usize,
    mut replay_pre: impl FnMut(usize, &mut dyn FnMut() -> Result<(), EngError>) -> Result<(), EngError>,
) -> Result<(), EngError> {
    for visit in range {
        replay_pre(visit, &mut || {
            model.enter(visit, n, p0)?;
            model.read(visit, Half::Mixer, n)?;
            model.branch(visit, Half::Mixer, n, p0)?;
            model.apply(visit, Half::Mixer, n)?;
            model.read(visit, Half::Forward, n)
        })?;
        model.branch(visit, Half::Forward, n, p0)?;
        model.apply(visit, Half::Forward, n)?;
        model.input_rows(visit, n, p0)?;
    }
    Ok(())
}

/// Runs each visit in `range` across per-layer graph phases. The segmentation covers whole dense
/// visits, pre-forward trunks, and optional post-forward applies. Dynamic `Forward::branch`
/// execution stays eager, and [`WalkGraphState`] survives the replayed phases.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "consumed by CUDA trunk-graphed walk paths")
)]
pub(crate) fn visits_in_trunk_graphed<V: Visits + ?Sized>(
    model: &mut V,
    range: Range<usize>,
    n: usize,
    p0: usize,
    mut replay: impl FnMut(
        usize,
        bool,
        &mut V,
        &mut dyn FnMut(&mut V) -> Result<WalkGraphState, EngError>,
    ) -> Result<WalkGraphState, EngError>,
) -> Result<(), EngError> {
    for visit in range {
        match model.graph_mode(visit) {
            VisitGraphMode::WholeVisit => {
                let out = replay(visit, false, model, &mut |m| {
                    m.enter(visit, n, p0)?;
                    for half in [Half::Mixer, Half::Forward] {
                        m.read(visit, half, n)?;
                        m.branch(visit, half, n, p0)?;
                        m.apply(visit, half, n)?;
                    }
                    m.input_rows(visit, n, p0)?;
                    Ok(m.graph_state())
                })?;
                model.set_graph_state(out);
            }
            mode @ (VisitGraphMode::PreForwardWithPost | VisitGraphMode::PreForwardOnly) => {
                let pre_out = replay(visit, false, model, &mut |m| {
                    m.enter(visit, n, p0)?;
                    m.read(visit, Half::Mixer, n)?;
                    m.branch(visit, Half::Mixer, n, p0)?;
                    m.apply(visit, Half::Mixer, n)?;
                    m.read(visit, Half::Forward, n)?;
                    Ok(m.graph_state())
                })?;
                model.set_graph_state(pre_out);
                model.branch(visit, Half::Forward, n, p0)?;
                if mode == VisitGraphMode::PreForwardWithPost {
                    let post_out = replay(visit, true, model, &mut |m| {
                        m.apply(visit, Half::Forward, n)?;
                        m.input_rows(visit, n, p0)?;
                        Ok(m.graph_state())
                    })?;
                    model.set_graph_state(post_out);
                } else {
                    model.apply(visit, Half::Forward, n)?;
                    model.input_rows(visit, n, p0)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
