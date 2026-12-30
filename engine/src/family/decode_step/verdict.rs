//! What the host decides from the result pair of a token of the resident step, and what it does
//! for a failed launch. No device type appears here, so the rules are tested on the CPU without
//! a `CudaContext`.
//!
//! # Status
//!
//! The status word has four masks. 1 is router fault (`route_experts`), and 2 is non-finite logits
//! (`sample`). 4 is invalid step state (`step_params`), and 8 is prefill chunk (`prefill_chunk`).
//! `argmax` is the LAST kernel that writes status, so the status half of the result pair is final.
//! `step_plan.rs` checks the phase table, and `step_ops.rs` checks the launch order.
//!
//! In stage 1 ANY non-zero status bit (1, 2, 4, 8, or an unknown one) poisons the state and commits
//! nothing. `ResidentState::commit_step(accepted, status)` does both and returns the error of the
//! wrapper's class (`book.rs::status_error`, precedence 4 > 8 > 1 > 2, `Backend`). Thus this file
//! does not classify a status itself. [`decide`] only keeps the order "status first, token second"
//! and the vocabulary check of a clean token.

use crate::{EngError, kernels::cuda::resident::step_params::ResultPair};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Hand the pair's status to `commit_step`. A clean status commits and yields `token`. A
    /// non-zero status is refused there, and the state is poisoned. For a non-clean status, `token`
    /// is 0 and unused: the filler token of a flagged row never reaches the sampler.
    Commit { token: u32, status: i32 },
    /// A clean status with a token outside `0..vocab`: poison, commit nothing.
    BadToken(i32),
}

/// Maps the status before the token: a flagged row is never judged by its token.
pub(crate) fn decide(pair: ResultPair, vocab: usize) -> Decision {
    if pair.status.0 != 0 {
        return Decision::Commit {
            token: 0,
            status: pair.status.0,
        };
    }
    match u32::try_from(pair.token) {
        Ok(token) if usize::try_from(token).is_ok_and(|id| id < vocab) => {
            Decision::Commit { token, status: 0 }
        }
        _ => Decision::BadToken(pair.token),
    }
}

pub(crate) fn bad_token_error(token: i32) -> EngError {
    EngError::Backend {
        operation: "sample",
        message: format!("the device argmax chose token {token}, outside the vocabulary"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailureAction {
    /// Nothing was queued: take the admitted step back (`cancel_enqueue`).
    Cancel,
    /// Work may be queued: poison the state.
    Poison,
}

/// `entered` counts the ops of the body that were entered, the failing one included. Op 1 is
/// `step_begin`, a single wrapper that queues nothing on refusal. Any later op may have queued work
/// (a block is entered whole). Thus any `run_block` error poisons.
pub(crate) fn action_for(entered: usize) -> FailureAction {
    if entered <= 1 {
        FailureAction::Cancel
    } else {
        FailureAction::Poison
    }
}

/// A synchronize error after op `entered` arrived means that op was QUEUED. It also means the
/// device faulted. However, `entered` still counts only the ops that ran. With `entered == 1`, the
/// failure rule of [`action_for`] would read "the first op refused to launch, nothing ran" and take
/// the step back. The failed sync counts as having entered the next op, so the rule poisons.
#[must_use]
pub(crate) fn entered_after_failed_sync(entered: usize) -> usize {
    entered + 1
}
