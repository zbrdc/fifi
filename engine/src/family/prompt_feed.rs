//! Shared resident prompt feeding: the numeric chunked-prefill path, one prompt-feed unit, and
//! the feeder that walks tokens under the planned path. No device types live here, so the CUDA
//! decode step's tests and the MLX resident executors share one definition,
//! ungated by any backend.

use crate::EngError;

/// The numeric path of a chunked prefill. A saved prefix restores only under the path that built
/// it: a restore under `Chunked(n)` matches a full recompute only within the chunk-parity
/// tolerance, and only the `Steps` path is bitwise.
#[allow(
    dead_code,
    reason = "shared resident prefill path used by MLX resident executors and host tests"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillPath {
    /// One-token steps (the default).
    Steps,
    /// Chunks of this many rows (`plan_prefill`).
    Chunked(u32),
}

#[allow(
    dead_code,
    reason = "shared resident prefill path used by MLX resident executors and host tests"
)]
impl PrefillPath {
    /// The path of a planned chunk size. A size of one is a one-token step, so it gives `Steps`.
    /// This is the one place that decides the path: `feed_rows` and `prefill_path` both use it.
    pub(crate) fn of(chunk: Option<u32>) -> Self {
        chunk
            .filter(|&size| size > 1)
            .map_or(Self::Steps, Self::Chunked)
    }
}

/// One prompt-feed unit produced by [`feed_prompt_rows`].
#[allow(
    dead_code,
    reason = "shared resident prompt-feed unit consumed by MLX resident executors and host tests"
)]
pub(crate) enum FeedPiece<'a> {
    /// One row on the per-token prompt path.
    Single(u32),
    /// A multi-row chunk with the planned chunk width.
    Chunk { rows: &'a [u32], width: u32 },
}

/// Feeds `tokens` under the planned chunk path. A single-row piece takes the per-token prompt
/// path; a multi-row piece goes to the family's chunk path with the planned width. The family
/// owns its decoder call, recurrent/attention state, position handling, page-set lifecycle and
/// test observation through `visit`.
#[allow(
    dead_code,
    reason = "shared resident prompt feeder used by MLX resident executors and host tests"
)]
pub(crate) fn feed_prompt_rows(
    tokens: &[u32],
    chunk: Option<u32>,
    mut visit: impl FnMut(FeedPiece<'_>) -> Result<(), EngError>,
) -> Result<(), EngError> {
    let PrefillPath::Chunked(size) = PrefillPath::of(chunk) else {
        for &token in tokens {
            visit(FeedPiece::Single(token))?;
        }
        return Ok(());
    };
    let width = usize::try_from(size)
        .map_err(|_| EngError::MemoryPlan("the chunk size exceeds the platform size".into()))?;
    for rows in tokens.chunks(width) {
        match rows {
            &[token] => visit(FeedPiece::Single(token))?,
            _ => visit(FeedPiece::Chunk { rows, width: size })?,
        }
    }
    Ok(())
}
