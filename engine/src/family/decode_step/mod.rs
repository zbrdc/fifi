//! The host side of a resident decode step holds no model. It defines the failure rule of a step,
//! how the host reads back a token, and the report of a run. It also defines the types a step
//! shares with its callers: the cache form and the chunk-gate verdict. A child supplies its kernels
//! and its state. What the host does around a graph launch is here, once.

pub(crate) use crate::family::step_dims::KvMode;

/// The typed verdict of the chunk gate: whether `feed_rows` may run the chunk path for this
/// session. Every refusal keeps the per-token prompt path. The run report records the reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkVerdict {
    /// The session may use the chunk path. `m_sess` is the ADMITTED `M_sess`, one of `M_LADDER`
    /// (`PrefillArena::m_sess`), never the raw cap. The arena admission narrows the cap of
    /// `set_m_sess_cap` to the largest ladder size whose device sum fits the budget.
    Ready {
        /// The first reader is the chunk list of the prefill driver.
        m_sess: usize,
    },
    /// The session runs the Tiled layout: the chunk path is defined for Native sessions only.
    TiledLayout,
    /// The `Int8G32` session has no explicit chunk-prefill opt-in and keeps per-token prefill.
    Kv8,
    /// The session is tiered. `chunk_ready` sends tiered sessions to the per-token loop. No batched
    /// tiered prefill exists yet.
    Tiered,
    /// The session admitted no prefill arena (no `M` of the ladder fits the budget,
    /// or `admit_prefill` was not called). The session keeps the per-token path.
    NoArena,
}

#[cfg(test)]
mod tests {
    use crate::family::prompt_feed::{FeedPiece, PrefillPath, feed_prompt_rows};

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
pub(in crate::family) mod moe_launch;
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
// TODO(witness-state-scope): crate scope only for the server-layer witness; revert to
// pub(in crate::family) when the witness retires.
pub(crate) mod state;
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
