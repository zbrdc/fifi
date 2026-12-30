//! The decode window driver shared by the executors that step several sessions at once.
//!
//! A window is one call of `ExecutorOps::decode_window`: one session per row, one pending token per
//! session. The policy around the model call is the same for every family, so it lives here once. A
//! family supplies only what differs: how to split a session into its token side and its model
//! side, and which rows the model refuses. It also supplies what one more position costs and one
//! batched step over rows.
//!
//! Order of a window:
//! 1. The shape is checked: equal nonempty slices within `max_seqs`.
//! 2. A window of one row calls the solo `decode`, so a lone request runs the code it always ran.
//! 3. Each row is checked (a pending token, the family's `check_row`) and takes its policy
//!    decision through `DecodeSession::prepare_decode`. Cancellation, the output limit, and decoder
//!    tails finish a row without a model step. A row that fails here, or whose growth cannot be
//!    reserved (`row_growth`, `reserve_growth`), is refused alone before its feed. Its result is
//!    its own error, and every other row still finishes, cancels, or steps. Only a `MemoryPlan`
//!    refusal before the feed can succeed on a later window (the worker waits and asks again).
//!    Any other refusal is final for that row.
//! 4. One row left runs the solo `decode`. Two or more run `step_rows` once. A failure of
//!    that step is an outer error: every stepped row is in an unknown state and the worker discards
//!    them.
//! 5. The driver records every consumed input before checking any result. Then each row is sampled
//!    with its own sampler and finished with the policy of a solo token. A sampler or finish error
//!    belongs to that row (its token was consumed, so its session needs a reset). The other rows'
//!    results stand.

use crate::EngError;
use crate::family::executor::{ExecutorOps, GenerationState};
use crate::family::sampler::Sampler;
use crate::family::session::{
    DecodePreparation, DecodeSession, Limits, TokenStepper, sample_logits,
};
use crate::tokenizer::DecodeBatch;
use std::sync::atomic::Ordering;

type Result<T> = std::result::Result<T, EngError>;

/// Splits `total` concurrent rows into `(start, len)` sub-windows of at most `max_rows`. The limit
/// is a runtime property of the executor, not a global row count. For `max_rows` above one, the
/// function avoids a trailing one-row chunk by borrowing one row from the previous chunk. Examples:
/// `9` at limit `8` -> `[(0, 7), (7, 2)]`, and `17` at limit `8` -> `[(0, 8), (8, 7), (15, 2)]`. A
/// limit of one returns one-row ranges.
pub(crate) fn window_chunk_ranges(total: usize, max_rows: usize) -> Vec<(usize, usize)> {
    assert!(max_rows > 0, "a decode window limit must be positive");
    if total == 0 {
        return Vec::new();
    }
    if total <= max_rows {
        return vec![(0, total)];
    }
    let mut out = Vec::with_capacity(total.div_ceil(max_rows));
    let mut start = 0;
    while start < total {
        let rem = total - start;
        let len = if rem <= max_rows {
            rem
        } else if max_rows > 1 && rem == max_rows + 1 {
            max_rows - 1
        } else {
            max_rows
        };
        out.push((start, len));
        start += len;
    }
    out
}

/// What a family supplies to run its windows through [`decode_window`].
pub(crate) trait WindowRows: ExecutorOps {
    /// The largest caller window this executor accepts. The default is its runtime, memory-funded
    /// `max_seqs`. A family with a smaller direct body overrides this and chunks larger calls
    /// exactly. Zero is refused by [`decode_window`].
    fn window_row_limit(&self) -> usize {
        self.max_seqs()
    }

    /// The model side of one session, built per call from the executor and the session.
    type Stepper<'a>: TokenStepper
    where
        Self: 'a;
    /// A growth reservation. It is held while the rows of one window are admitted and dropped
    /// before the step, because the step recharges what it uses.
    type Permit;
    /// The `operation` of the `Backend` errors this family's rows raise.
    const OPERATION: &'static str;

    /// Brings the model side of `session` to the row before the driver reads or changes it
    /// (`split`, a feed). A family whose model side runs one session at a time exchanges the
    /// session in here. A row that cannot be brought is refused alone, before its feed. The
    /// default has nothing to do.
    fn activate_row(&mut self, _session: &mut Self::Session) -> Result<()> {
        Ok(())
    }

    /// Splits one session into its token side, its model side, and the executor's limits.
    /// Before reading the model side, the driver calls [`Self::activate_row`] for the session.
    fn split<'a>(
        &'a mut self,
        session: &'a mut Self::Session,
    ) -> (&'a mut DecodeSession, Self::Stepper<'a>, Limits<'a>);

    /// The family's validation of one row that will run a model step: the position against the
    /// context limit and the token against the embedding table. It changes nothing.
    fn check_row(&self, session: &Self::Session, token: u32) -> Result<()>;

    /// The bytes one more position of this row costs. Zero where the cache is preallocated.
    fn row_growth(&self, session: &Self::Session) -> Result<u64>;

    /// Reserves `bytes` of growth. A `MemoryPlan` error refuses the row only.
    fn reserve_growth(&mut self, bytes: u64) -> Result<Self::Permit>;

    /// Steps every session once with its pending token and returns one logits row per session,
    /// in order. Called with two or more rows. The rows advance together, so an error leaves
    /// every session in an unknown state and the caller discards them.
    fn step_rows(
        &mut self,
        sessions: &mut [&mut Self::Session],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>>;

    /// Whether this family draws the next token of every row on its own device from the row's
    /// sampler. Thus the logits never leave the card. Such a family runs [`Self::step_rows_drawn`]
    /// and its `step_rows` is not called.
    fn draws_on_device(&self) -> bool {
        false
    }

    /// Whether the executor checks every non-terminating row before mutating any row. Also whether
    /// it propagates non-`MemoryPlan` admission, sampling, or finish errors as window-level errors
    /// before publishing partial rows.
    fn atomic_window(&self) -> bool {
        false
    }

    /// Steps every session once, as [`Self::step_rows`], and returns the token each row's sampler
    /// draws next, in order, one sampler per row. Called with two or more rows, only by a family
    /// whose [`Self::draws_on_device`] is true.
    fn step_rows_drawn(
        &mut self,
        _sessions: &mut [&mut Self::Session],
        _tokens: &[u32],
        _samplers: &[&Sampler],
    ) -> Result<Vec<u32>> {
        Err(window_error("this family draws on the host"))
    }
}

fn window_error(message: &str) -> EngError {
    EngError::Backend {
        operation: "decode window",
        message: message.to_string(),
    }
}

fn fed_of<F: WindowRows>(family: &mut F, session: &mut F::Session) -> Result<usize> {
    family.activate_row(session)?;
    let (_, step, _) = family.split(session);
    Ok(step.fed())
}

fn pending_of<F: WindowRows>(family: &mut F, session: &mut F::Session) -> Result<u32> {
    let (core, _, _) = family.split(session);
    core.checked_pending()
}

/// Advances a window of sessions by one token each. See the module documentation for the order
/// of the steps and the error rule.
pub(crate) fn decode_window<F: WindowRows>(
    family: &mut F,
    sessions: &mut [&mut F::Session],
    generations: &mut [&mut GenerationState],
) -> Result<Vec<Result<DecodeBatch>>> {
    let rows = sessions.len();
    if rows == 0 || rows != generations.len() || rows > family.max_seqs() {
        return Err(EngError::BadRequest(
            "a decode window needs equal nonempty slices within max_seqs".into(),
        ));
    }
    let max_rows = family.window_row_limit();
    if max_rows == 0 {
        return Err(EngError::BadRequest(
            "a decode window row limit must be positive".into(),
        ));
    }
    if rows > max_rows {
        // The caller's window limit is dynamic. Each sub-window calls the same driver, so row
        // order, per-row refusals and results are preserved at every runtime limit.
        let mut results = Vec::with_capacity(rows);
        for (start, len) in window_chunk_ranges(rows, max_rows) {
            let end = start + len;
            results.extend(decode_window(
                family,
                &mut sessions[start..end],
                &mut generations[start..end],
            )?);
        }
        return Ok(results);
    }
    if rows == 1 {
        return family
            .decode(&mut *sessions[0], &mut *generations[0])
            .map(|batch| vec![Ok(batch)]);
    }
    let atomic = family.atomic_window();
    if atomic {
        for (session, generation) in sessions.iter_mut().zip(generations.iter()) {
            let token = pending_of(family, *session)?;
            if generation.cancel.load(Ordering::SeqCst) || generation.remaining_tokens() == Some(0)
            {
                continue;
            }
            family.check_row(&**session, token)?;
        }
    }
    // Every refusal before the step belongs to its row: the other rows still finish, cancel or
    // step, so one bad row never loses another row's finish. The checks that change nothing run
    // first for each row; only a row that passes them reaches `prepare_decode`, which can finish
    // or reset it.
    let mut results: Vec<Option<Result<DecodeBatch>>> = (0..rows).map(|_| None).collect();
    let mut stepping = Vec::with_capacity(rows);
    for slot in 0..rows {
        if generations[slot].pending_answer_transition().is_some() {
            results[slot] = Some(family.decode(&mut *sessions[slot], &mut *generations[slot]));
            continue;
        }
        match prepare_row(family, &mut *sessions[slot], &mut *generations[slot]) {
            Ok(Prepared::Done(batch)) => results[slot] = Some(Ok(batch)),
            Ok(Prepared::Step(growth)) => stepping.push((slot, growth)),
            Err(error) => results[slot] = Some(Err(error)),
        }
    }
    // Rows are admitted against cumulative charges; the step recharges what it uses. A denied
    // charge refuses that row before its feed, whatever the error is.
    let mut permits = Vec::with_capacity(stepping.len());
    let mut admitted = Vec::with_capacity(stepping.len());
    for (slot, growth) in stepping {
        match family.reserve_growth(growth) {
            Ok(permit) => {
                permits.push(permit);
                admitted.push(slot);
            }
            Err(error) if !atomic || matches!(error, EngError::MemoryPlan(_)) => {
                results[slot] = Some(Err(error));
            }
            Err(error) => return Err(error),
        }
    }
    drop(permits);
    match admitted.len() {
        0 => {}
        1 => {
            let slot = admitted[0];
            results[slot] = Some(family.decode(&mut *sessions[slot], &mut *generations[slot]));
        }
        _ => step_window(family, sessions, generations, &admitted, &mut results)?,
    }
    results
        .into_iter()
        .map(|row| row.ok_or_else(|| window_error("the window omitted a result row")))
        .collect()
}

/// What one row does in a window.
enum Prepared {
    /// The row finished or was cancelled without a model step.
    Done(DecodeBatch),
    /// The row steps and needs this many bytes of growth.
    Step(u64),
}

/// Checks one row and takes its policy decision. A row that cannot step returns its own error.
fn prepare_row<F: WindowRows>(
    family: &mut F,
    session: &mut F::Session,
    generation: &mut GenerationState,
) -> Result<Prepared> {
    let token = pending_of(family, session)?;
    family.activate_row(session)?;
    let ends = generation.cancel.load(Ordering::SeqCst) || generation.remaining_tokens() == Some(0);
    if !ends {
        family.check_row(&*session, token)?;
    }
    let prepared = {
        let (core, mut step, _limits) = family.split(session);
        core.prepare_decode(&mut step, generation)?
    };
    match prepared {
        DecodePreparation::Finished(batch) => {
            generation.sampler.set_banned_tokens(&[]);
            Ok(Prepared::Done(batch))
        }
        DecodePreparation::Token(_) => Ok(Prepared::Step(family.row_growth(&*session)?)),
    }
}

/// Runs the batched step for the admitted rows and publishes one token for each. A failure of the
/// step itself is an outer error. A failure to sample or to finish one row belongs to that row
/// alone, which the model has already fed.
fn step_window<F: WindowRows>(
    family: &mut F,
    sessions: &mut [&mut F::Session],
    generations: &mut [&mut GenerationState],
    admitted: &[usize],
    results: &mut [Option<Result<DecodeBatch>>],
) -> Result<()> {
    let tokens = admitted
        .iter()
        .map(|&slot| pending_of(family, &mut *sessions[slot]))
        .collect::<Result<Vec<_>>>()?;
    let fed_before: Vec<usize> = admitted
        .iter()
        .map(|&slot| fed_of(family, &mut *sessions[slot]))
        .collect::<Result<_>>()?;
    for &slot in admitted {
        if generations[slot].min_tokens_remaining() > 0 {
            let (_, _, limits) = family.split(&mut *sessions[slot]);
            generations[slot].sampler.set_banned_tokens(limits.eos);
        } else {
            generations[slot].sampler.set_banned_tokens(&[]);
        }
    }
    let res = step_window_armed(
        family,
        sessions,
        generations,
        admitted,
        &tokens,
        &fed_before,
        results,
    );
    for &slot in admitted {
        generations[slot].sampler.set_banned_tokens(&[]);
    }
    res
}

fn step_window_armed<F: WindowRows>(
    family: &mut F,
    sessions: &mut [&mut F::Session],
    generations: &mut [&mut GenerationState],
    admitted: &[usize],
    tokens: &[u32],
    fed_before: &[usize],
    results: &mut [Option<Result<DecodeBatch>>],
) -> Result<()> {
    // A request that records its draw needs the host walk, so its window takes the logits rows.
    let drawn_on_device = family.draws_on_device()
        && !admitted
            .iter()
            .any(|&slot| generations[slot].sampler.blocks_unmasked_device_draw());
    let mut drawn: Result<Vec<u32>> = Ok(Vec::new());
    let stepped = {
        let mut rows: Vec<&mut F::Session> = sessions
            .iter_mut()
            .enumerate()
            .filter_map(|(slot, session)| admitted.contains(&slot).then_some(&mut **session))
            .collect();
        if drawn_on_device {
            let samplers: Vec<&Sampler> = admitted
                .iter()
                .map(|&slot| &generations[slot].sampler)
                .collect();
            drawn = family.step_rows_drawn(&mut rows, tokens, &samplers);
            Ok(Vec::new())
        } else {
            family.step_rows(&mut rows, tokens)
        }
    };
    // Record every consumed input before any result check or sampler can fail.
    for (&slot, &before) in admitted.iter().zip(fed_before) {
        let after = fed_of(family, &mut *sessions[slot])?;
        let (core, _, _) = family.split(&mut *sessions[slot]);
        core.record_feed(before, after);
    }
    let stepped = stepped?;
    let vocab = family.split(&mut *sessions[admitted[0]]).2.sampler_vocab;
    if drawn_on_device {
        let tokens = drawn?;
        if tokens.len() != admitted.len() {
            return Err(window_error("the step returned the wrong row count"));
        }
        for (&slot, &token) in admitted.iter().zip(&tokens) {
            results[slot] = Some(publish_drawn(
                family,
                &mut *sessions[slot],
                &mut *generations[slot],
                token,
                vocab,
            ));
        }
        return Ok(());
    }
    if stepped.len() != admitted.len() {
        return Err(window_error("the step returned the wrong row count"));
    }
    if family.atomic_window() {
        let mut sampled_tokens = Vec::with_capacity(admitted.len());
        for (&slot, logits) in admitted.iter().zip(&stepped) {
            sampled_tokens.push(sample_row_token(
                F::OPERATION,
                &mut *generations[slot],
                logits,
                vocab,
            )?);
        }
        for (&slot, token) in admitted.iter().zip(sampled_tokens) {
            family.activate_row(&mut *sessions[slot])?;
            let (core, mut step, limits) = family.split(&mut *sessions[slot]);
            results[slot] = Some(Ok(core.finish_decode_token(
                &mut step,
                &mut *generations[slot],
                &limits,
                token,
            )?));
        }
        return Ok(());
    }
    for (&slot, logits) in admitted.iter().zip(&stepped) {
        results[slot] = Some(publish_row(
            family,
            &mut *sessions[slot],
            &mut *generations[slot],
            logits,
            vocab,
        ));
    }
    Ok(())
}

/// Samples one row from its logits with symmetric EOS-floor unbanning and vocabulary bounds check.
fn sample_row_token(
    operation: &'static str,
    generation: &mut GenerationState,
    logits: &[f32],
    vocab: usize,
) -> Result<u32> {
    let sampled = sample_logits(operation, logits, &mut generation.sampler, vocab);
    generation.sampler.set_banned_tokens(&[]);
    let token = sampled?;
    if usize::try_from(token).map_or(true, |token| token >= vocab) {
        return Err(window_error(
            "a row returned a token outside the sampler vocabulary",
        ));
    }
    Ok(token)
}

/// Publishes the token the device drew for one row with the policy of a solo token.
fn publish_drawn<F: WindowRows>(
    family: &mut F,
    session: &mut F::Session,
    generation: &mut GenerationState,
    token: u32,
    vocab: usize,
) -> Result<DecodeBatch> {
    if usize::try_from(token).map_or(true, |token| token >= vocab) {
        return Err(window_error(
            "a row returned a token outside the sampler vocabulary",
        ));
    }
    generation.sampler.accept_device_draw(token)?;
    family.activate_row(session)?;
    let (core, mut step, limits) = family.split(session);
    core.finish_decode_token(&mut step, generation, &limits, token)
}

/// Samples one row from its logits and publishes the token with the policy of a solo token.
fn publish_row<F: WindowRows>(
    family: &mut F,
    session: &mut F::Session,
    generation: &mut GenerationState,
    logits: &[f32],
    vocab: usize,
) -> Result<DecodeBatch> {
    let token = sample_row_token(F::OPERATION, generation, logits, vocab)?;
    family.activate_row(session)?;
    let (core, mut step, limits) = family.split(session);
    core.finish_decode_token(&mut step, generation, &limits, token)
}

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
