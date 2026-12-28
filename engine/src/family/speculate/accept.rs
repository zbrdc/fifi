//! The acceptance rule of a verify window.
//!
//! The window fed the pending token and `k` drafts, so it holds `k + 1` logits rows: row `i`
//! is the model's view after `i` drafts. The job's sampler draws one token per row, in row
//! order. Draft `i + 1` is accepted exactly when it equals the draw of row `i`; the first row
//! whose draw differs from the next draft ends the run, and that draw is the bonus token. The
//! committed tokens are the draws themselves, so they are the tokens a one-row run would have
//! drawn with the same sampler state: the rule holds for greedy and for any sampler, and needs
//! no rejection sampling.
//!
//! Rows are drawn lazily and in order. A row after the run's end is never drawn, so a seeded
//! sampler advances exactly as far as a one-row run would have advanced it.

use crate::EngError;

/// The tokens a window commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Accepted {
    /// The draws of rows `0..tokens.len()`: the accepted drafts, then one token the model chose.
    pub(crate) tokens: Vec<u32>,
    /// True when the last token stops the job (the caller's stop test said so).
    pub(crate) stopped: bool,
}

impl Accepted {
    /// The drafts that were accepted.
    pub(crate) fn drafts_accepted(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// The rows of the window that stay committed. Each committed token came from a row whose
    /// input was valid, so the count equals the number of tokens.
    pub(crate) fn rows_kept(&self) -> usize {
        self.tokens.len()
    }
}

/// Runs the rule. `drafts` are the guesses after the pending token; `draw(row)` draws the token
/// of a row and may fail; `stops(token)` says whether a token ends the job; `limit` is the
/// number of tokens the job may still emit (at least 1). The run never emits more than `limit`
/// tokens and never draws past a stop token.
pub(crate) fn accept_run(
    drafts: &[u32],
    limit: usize,
    mut draw: impl FnMut(usize) -> Result<u32, EngError>,
    stops: impl Fn(u32) -> bool,
) -> Result<Accepted, EngError> {
    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    let mut stopped = false;
    for row in 0..=drafts.len() {
        if tokens.len() >= limit {
            break;
        }
        let token = draw(row)?;
        tokens.push(token);
        if stops(token) {
            stopped = true;
            break;
        }
        if drafts.get(row) != Some(&token) {
            break;
        }
    }
    Ok(Accepted { tokens, stopped })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};

    /// A sampler stand-in that returns scripted draws and counts how many it served.
    fn script(
        draws: &[u32],
    ) -> (
        impl FnMut(usize) -> Result<u32, EngError> + '_,
        Rc<Cell<usize>>,
    ) {
        let served = Rc::new(Cell::new(0));
        let counter = Rc::clone(&served);
        (
            move |row: usize| {
                counter.set(counter.get() + 1);
                Ok(draws[row])
            },
            served,
        )
    }

    fn never(_: u32) -> bool {
        false
    }

    #[test]
    fn every_draft_accepted_commits_the_draft_and_one_bonus() {
        let (draw, served) = script(&[5, 6, 7, 8]);
        let run = accept_run(&[5, 6, 7], 100, draw, never).expect("run");
        assert_eq!(run.tokens, [5, 6, 7, 8]);
        assert_eq!(run.drafts_accepted(), 3);
        assert_eq!(run.rows_kept(), 4);
        assert_eq!(served.get(), 4);
    }

    #[test]
    fn the_first_mismatch_ends_the_run_with_the_models_own_token() {
        let (draw, served) = script(&[5, 9, 7, 8]);
        let run = accept_run(&[5, 6, 7], 100, draw, never).expect("run");
        assert_eq!(run.tokens, [5, 9]);
        assert_eq!(run.drafts_accepted(), 1);
        assert_eq!(served.get(), 2, "rows after the mismatch are never drawn");
    }

    #[test]
    fn a_first_row_mismatch_is_a_plain_step() {
        let (draw, served) = script(&[1, 2]);
        let run = accept_run(&[9], 100, draw, never).expect("run");
        assert_eq!(run.tokens, [1]);
        assert_eq!(run.drafts_accepted(), 0);
        assert_eq!(run.rows_kept(), 1);
        assert!(!run.stopped);
        assert_eq!(served.get(), 1);
    }

    #[test]
    fn a_window_without_drafts_is_a_plain_step() {
        let (draw, served) = script(&[4]);
        let run = accept_run(&[], 100, draw, never).expect("run");
        assert_eq!(run.tokens, [4]);
        assert_eq!(run.drafts_accepted(), 0);
        assert_eq!(run.rows_kept(), 1);
        assert!(!run.stopped);
        assert_eq!(served.get(), 1);
    }

    #[test]
    fn a_stop_token_ends_the_run_even_when_the_draft_matches_it() {
        let (draw, served) = script(&[5, 2, 7]);
        let run = accept_run(&[5, 2], 100, draw, |t| t == 2).expect("run");
        assert_eq!(run.tokens, [5, 2]);
        assert_eq!(run.drafts_accepted(), 1);
        assert_eq!(run.rows_kept(), 2);
        assert!(run.stopped);
        assert_eq!(served.get(), 2);

        // Stop on row 0 matching the first draft.
        let (draw0, served0) = script(&[5, 6]);
        let run0 = accept_run(&[5], 100, draw0, |t| t == 5).expect("run");
        assert_eq!(run0.tokens, [5]);
        assert_eq!(run0.drafts_accepted(), 0);
        assert_eq!(run0.rows_kept(), 1);
        assert!(run0.stopped);
        assert_eq!(served0.get(), 1);

        // Stop on a mismatched draw still marks stopped and halts lazily.
        let (draw_mis, served_mis) = script(&[5, 2, 7]);
        let run_mis = accept_run(&[5, 9], 100, draw_mis, |t| t == 2).expect("run");
        assert_eq!(run_mis.tokens, [5, 2]);
        assert_eq!(run_mis.drafts_accepted(), 1);
        assert_eq!(run_mis.rows_kept(), 2);
        assert!(run_mis.stopped);
        assert_eq!(served_mis.get(), 2);
    }

    #[test]
    fn the_limit_cuts_the_run() {
        let (draw, served) = script(&[5, 6, 7, 8]);
        let run = accept_run(&[5, 6, 7], 2, draw, never).expect("run");
        assert_eq!(run.tokens, [5, 6]);
        assert_eq!(run.drafts_accepted(), 1);
        assert_eq!(run.rows_kept(), 2);
        assert!(!run.stopped);
        assert_eq!(served.get(), 2);

        // Zero limit draws nothing and preserves saturating drafts_accepted().
        let (draw0, served0) = script(&[5]);
        let run0 = accept_run(&[5], 0, draw0, never).expect("run");
        assert!(run0.tokens.is_empty());
        assert_eq!(run0.drafts_accepted(), 0);
        assert_eq!(run0.rows_kept(), 0);
        assert!(!run0.stopped);
        assert_eq!(served0.get(), 0);

        // Stop token on the final allowed slot still sets stopped = true.
        let (draw_stop, served_stop) = script(&[5, 6, 7]);
        let run_stop = accept_run(&[5, 6], 2, draw_stop, |t| t == 6).expect("run");
        assert_eq!(run_stop.tokens, [5, 6]);
        assert_eq!(run_stop.drafts_accepted(), 1);
        assert_eq!(run_stop.rows_kept(), 2);
        assert!(run_stop.stopped);
        assert_eq!(served_stop.get(), 2);
    }

    #[test]
    fn a_failed_draw_fails_the_run() {
        let result = accept_run(
            &[5, 6],
            100,
            |row| {
                if row == 1 {
                    Err(EngError::BadRequest("draw".into()))
                } else {
                    Ok(5)
                }
            },
            never,
        );
        assert!(result.is_err());
    }

    /// The committed tokens equal a one-row run for any draw sequence: a draw table where each
    /// row's draw depends only on the committed prefix is a stand-in for any sampler.
    #[test]
    fn the_committed_tokens_are_the_draws_a_one_row_run_makes() {
        // The model: the draw after a prefix is (sum of the prefix) % 7.
        let model = |prefix: &[u32]| prefix.iter().sum::<u32>() % 7;
        let mut committed = vec![3u32];
        for _ in 0..40 {
            let mut guess = Vec::new();
            let mut probe = committed.clone();
            for step in 0..3 {
                // A drafter that is right on even steps only.
                let token = model(&probe) + u32::from(step % 2 == 1);
                guess.push(token);
                probe.push(token);
            }
            let base = committed.clone();
            let run = accept_run(
                &guess,
                100,
                |row| {
                    let mut prefix = base.clone();
                    prefix.extend_from_slice(&guess[..row]);
                    Ok(model(&prefix))
                },
                never,
            )
            .expect("run");
            committed.extend_from_slice(&run.tokens);
        }
        let mut reference = vec![3u32];
        while reference.len() < committed.len() {
            let token = model(&reference);
            reference.push(token);
        }
        assert_eq!(committed, reference);

        // Property sweep over drafts, draws, output limits (including 0), and stop masks.
        use proptest::prelude::*;
        use proptest::test_runner::{Config, RngSeed, TestRunner};
        let name = "speculate_accept_run";
        let seed = crate::property::report::seed_for(name);
        let cases = crate::property::report::bounded_cases();
        let started = std::time::Instant::now();
        let mut runner = TestRunner::new(Config {
            cases,
            failure_persistence: None,
            rng_seed: RngSeed::Fixed(seed),
            ..Config::default()
        });
        let strategy = (0usize..=8).prop_flat_map(|draft_len| {
            (
                proptest::collection::vec(0u32..8, draft_len),
                proptest::collection::vec(0u32..8, draft_len + 1),
                0usize..=(draft_len + 2),
                any::<u8>(),
            )
        });
        let rows_drawn = Cell::new(0u64);
        runner
            .run(&strategy, |(drafts, draws, limit, stop_mask)| {
                let stops = |t: u32| (stop_mask & (1u8 << t)) != 0;
                let (draw, served) = script(&draws);
                let run = accept_run(&drafts, limit, draw, stops).expect("run");

                let mut exp_tokens = Vec::new();
                let mut exp_stopped = false;
                for (row, &tok) in draws.iter().enumerate() {
                    if exp_tokens.len() == limit {
                        break;
                    }
                    exp_tokens.push(tok);
                    if stops(tok) {
                        exp_stopped = true;
                        break;
                    }
                    if drafts.get(row) != Some(&tok) {
                        break;
                    }
                }

                prop_assert_eq!(&run.tokens, &exp_tokens);
                prop_assert_eq!(run.stopped, exp_stopped);
                prop_assert_eq!(run.stopped, run.tokens.last().is_some_and(|&t| stops(t)));
                prop_assert_eq!(served.get(), run.tokens.len());
                prop_assert!(run.tokens.len() <= limit);
                prop_assert_eq!(run.drafts_accepted(), run.tokens.len().saturating_sub(1));
                prop_assert_eq!(run.rows_kept(), run.tokens.len());
                rows_drawn.set(rows_drawn.get() + served.get() as u64);
                Ok(())
            })
            .expect("accept_run property failed");
        crate::property::report::PropertyRun::new(
            name,
            seed,
            cases,
            started.elapsed(),
            vec![("rows_drawn", rows_drawn.get())],
        )
        .finish();
    }
}
