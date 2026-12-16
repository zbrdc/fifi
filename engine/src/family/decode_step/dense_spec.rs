//! Dense (non-stacked) weight role and shape descriptor checked by mixer loaders.

use crate::{EngError, family::gguf_model::Role};

/// Dense projection role, output rows, and input length `k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::family) struct DenseSpec {
    pub(in crate::family) role: Role,
    pub(in crate::family) rows: usize,
    pub(in crate::family) k: usize,
}

/// Refuses a dense weight whose shape does not match `want`, or that carries an expert stack depth.
pub(in crate::family) fn check_dense(
    name: &str,
    have: (usize, usize, Option<usize>),
    want: &DenseSpec,
) -> Result<(), EngError> {
    let (rows, k, experts) = have;
    if rows != want.rows || k != want.k || experts.is_some() {
        return Err(EngError::Checkpoint(format!(
            "mixer weights: {name} is {rows} rows of {k} (stack {experts:?}), the step needs {} rows of {} and no stack",
            want.rows, want.k
        )));
    }
    Ok(())
}
