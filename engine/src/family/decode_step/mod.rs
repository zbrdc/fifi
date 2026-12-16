//! The host side of a resident decode step, with no model in it: the failure rule of a step, how a
//! token is read back, the report of a run, and the types a step shares with its callers (the
//! cache form, the chunk-gate verdict). A child supplies its kernels and its state; what the host
//! does around a graph launch is here, once.

use crate::EngError;
pub(crate) use crate::family::step_dims::KvMode;

/// The typed verdict of the chunk gate: whether `feed_rows` may run the chunk path for this
/// session. Every refusal keeps the per-token prompt path; the run report records the reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkVerdict {
    /// The session may use the chunk path. `m_sess` is the ADMITTED `M_sess`, one of
    /// `M_LADDER` (`PrefillArena::m_sess`), never the raw cap: the arena admission narrows the
    /// cap of `set_m_sess_cap` to the largest ladder size whose device sum fits the budget.
    Ready {
        /// The first reader is the chunk list of the prefill driver.
        m_sess: usize,
    },
    /// The session runs the Tiled layout: the chunk path is defined for Native sessions only.
    TiledLayout,
    /// The `Int8G32` session has no explicit chunk-prefill opt-in and keeps per-token prefill.
    Kv8,
    /// The session is tiered: `chunk_ready` sends tiered sessions to the per-token loop; no
    /// batched tiered prefill exists yet.
    Tiered,
    /// The session admitted no prefill arena (no `M` of the ladder fits the budget, or
    /// `admit_prefill` was not called); the session keeps the per-token path.
    NoArena,
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_path_treats_one_and_none_as_single_steps() {
        assert_eq!(PrefillPath::of(None), PrefillPath::Steps);
        assert_eq!(PrefillPath::of(Some(0)), PrefillPath::Steps);
        assert_eq!(PrefillPath::of(Some(1)), PrefillPath::Steps);
        assert_eq!(PrefillPath::of(Some(2)), PrefillPath::Chunked(2));
    }

    #[test]
    fn feed_prompt_rows_preserves_order_single_rows_and_tail_chunks() {
        let tokens = [10, 11, 12, 13, 14];
        let mut seen: Vec<(bool, Vec<u32>)> = Vec::new();
        feed_prompt_rows(&tokens, Some(2), |piece| {
            match piece {
                FeedPiece::Single(token) => seen.push((false, vec![token])),
                FeedPiece::Chunk { rows, width } => {
                    assert_eq!(width, 2);
                    seen.push((true, rows.to_vec()));
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(
            seen,
            vec![
                (true, vec![10, 11]),
                (true, vec![12, 13]),
                (false, vec![14]),
            ]
        );

        let mut one_by_one = Vec::new();
        feed_prompt_rows(&tokens, Some(1), |piece| {
            if let FeedPiece::Single(token) = piece {
                one_by_one.push(token);
            } else {
                panic!("a chunk size of one must stay on the per-token path");
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(one_by_one, tokens.to_vec());

        let mut no_chunk = Vec::new();
        feed_prompt_rows(&tokens, None, |piece| {
            if let FeedPiece::Single(token) = piece {
                no_chunk.push(token);
            } else {
                panic!("no planned chunk must stay on the per-token path");
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(no_chunk, tokens.to_vec());

        let mut singleton_chunk = Vec::new();
        feed_prompt_rows(&[7], Some(4), |piece| {
            if let FeedPiece::Single(token) = piece {
                singleton_chunk.push(token);
            } else {
                panic!("a one-row prompt must remain a one-token step");
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(singleton_chunk, vec![7]);
    }
}

#[allow(
    dead_code,
    reason = "shared specialist arena state accessed by CUDA steps and host driver/executor tests"
)]
pub(crate) mod arena_state;
pub(in crate::family) mod dense_spec;
pub(crate) mod draw;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod flash_runtime;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod hadamard;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod launch;
pub(in crate::family) mod layer_table;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(
    dead_code,
    reason = "accessors that only the Flash-Next step and the tests reach until the shared resident step replaces both steppers"
)]
pub(crate) mod mixer_geometry;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod moe_bufs;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod paging_store;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod prefix;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod prefix_tests;
pub(crate) mod readback;
#[cfg(test)]
mod readback_tests;
pub(crate) mod run_report;
#[cfg(test)]
pub(crate) mod run_report_tests;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod shapes;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(
    dead_code,
    reason = "accessors that only the Flash-Next step and the tests reach until the shared resident step replaces both steppers"
)]
pub(crate) mod shard;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) mod state;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(
    dead_code,
    reason = "accessors that only the specialist CUDA steps and tests reach"
)]
pub(crate) mod state_layout;
pub(crate) mod verdict;
#[cfg(test)]
mod verdict_tests;
pub(crate) mod window;
