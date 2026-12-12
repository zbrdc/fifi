//! Generic sequence-model contract shared by every property campaign.

use std::fmt::Debug;

/// An independent reference model that both executes production operations and predicts
/// their accounting result.
pub(crate) trait SequenceModel {
    type Op: Clone + Debug;

    /// Executes `op` against production and updates the reference state.
    fn apply(&mut self, op: &Self::Op) -> Result<(), String>;

    /// Compares every modeled invariant against the production snapshot.
    fn check(&self) -> Result<(), String>;
}

/// Runs `ops` in order and checks every invariant after every operation.
pub(crate) fn run_sequence<M: SequenceModel>(model: &mut M, ops: &[M::Op]) -> Result<(), String> {
    for (index, op) in ops.iter().enumerate() {
        model
            .apply(op)
            .map_err(|reason| format!("step {index} ({op:?}) apply: {reason}"))?;
        model
            .check()
            .map_err(|reason| format!("step {index} ({op:?}) invariant: {reason}"))?;
    }
    model
        .check()
        .map_err(|reason| format!("final invariant: {reason}"))
}
