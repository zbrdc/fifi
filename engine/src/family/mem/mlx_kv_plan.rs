//! Portable planning of the MLX attention capacity cache and depth-dependent prefill chunk.
//!
//! Capacity rounding, post-append capacity under quantum or geometric growth, logical session byte
//! accounting, and the score-matrix bound that shrinks prefill chunks at depth. Pure arithmetic
//! with no native MLX calls, compiled on every host.

use crate::EngError;

/// Growth quantum of capacity buffers, in positions.
pub(crate) const KV_STEP: usize = 256;

/// Score-matrix byte budget of one attention layer of one prefill chunk: 512 MiB.
pub(crate) const SCORE_BUDGET_BYTES: u64 = 512 << 20;

fn bad(message: &str) -> EngError {
    EngError::BadRequest(format!("q36 kv plan: {message}"))
}

/// Score-matrix bound of one prefill attention call: a byte budget. For composite attention
/// that runs queries in blocks, it also holds the rows of one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScoreBound {
    pub(crate) budget: u64,
    /// Query rows of one attention call, or `None` for a whole-chunk call.
    pub(crate) slice_rows: Option<u32>,
}

impl From<u64> for ScoreBound {
    fn from(budget: u64) -> Self {
        Self {
            budget,
            slice_rows: None,
        }
    }
}

/// Strictly parses a query-slice row count environment variable. Absent, empty, or `"0"` means off.
/// A positive `u32` sets the block row count. Anything else returns an error naming `var_name`.
pub(crate) fn parse_query_slice_var(
    var_name: &str,
    text: Option<&str>,
) -> Result<Option<u32>, String> {
    match text {
        None | Some("" | "0") => Ok(None),
        Some(text) => text
            .parse::<u32>()
            .map(Some)
            .map_err(|_| format!("{var_name} must be a row count, got {text:?}")),
    }
}

/// Query blocks `(start, stop)` of a chunk of `rows` rows, with at most `slice` rows per attention
/// call. A `slice` of `None` or one that covers the chunk produces one block for the whole chunk.
pub(crate) fn query_block_ranges(rows: u32, slice: Option<u32>) -> Vec<(u32, u32)> {
    let step = slice.map_or(rows, |slice| slice.clamp(1, rows.max(1)));
    (0..rows)
        .step_by(step.max(1) as usize)
        .map(|start| (start, start.saturating_add(step).min(rows)))
        .collect()
}

/// Largest power of two at most `requested` whose score matrix (`rep * rows * len * 4` bytes) stays
/// within `score_bound`. The result is floored at 16 rows, except for `requested < 16`.
pub(crate) fn chunk_rows_for_depth(
    requested: usize,
    len: usize,
    rep: u64,
    score_bound: impl Into<ScoreBound>,
) -> usize {
    let ScoreBound {
        budget: score_budget,
        slice_rows,
    } = score_bound.into();
    let requested = requested.max(1);
    let len = len as u64;
    let scored = |rows: u64| slice_rows.map_or(rows, |slice| rows.min(u64::from(slice)));
    let fits = |rows: u64| {
        rep.checked_mul(scored(rows))
            .and_then(|cells| cells.checked_mul(len))
            .and_then(|cells| cells.checked_mul(4))
            .is_some_and(|bytes| bytes <= score_budget)
    };
    let mut rows: u64 = 1;
    while rows
        .checked_mul(2)
        .is_some_and(|doubled| doubled <= requested as u64)
    {
        rows *= 2;
    }
    while rows > 1 && !fits(rows) {
        rows /= 2;
    }
    let floored = rows.max(16);
    usize::try_from(floored)
        .unwrap_or(usize::MAX)
        .min(requested)
}

/// Chunk ranges `(start, stop)` of `rows` prompt rows after a cache of `start_len` valid
/// positions, each bounded by [`chunk_rows_for_depth`] at its own depth.
pub(crate) fn depth_ranges(
    start_len: u32,
    rows: u32,
    requested: u32,
    rep: u64,
    score_bound: impl Into<ScoreBound>,
) -> Result<Vec<(u32, u32)>, EngError> {
    let score_bound = score_bound.into();
    if rows == 0 || requested == 0 {
        return Err(bad("depth ranges need positive rows and a requested chunk"));
    }
    let (requested, mut begin, mut len) = (
        usize::try_from(requested).map_err(|_| bad("the requested chunk exceeds the platform"))?,
        0usize,
        u64::from(start_len),
    );
    let total = usize::try_from(rows).map_err(|_| bad("the prompt rows exceed the platform"))?;
    let mut out = Vec::new();
    while begin < total {
        let len_now = usize::try_from(len).map_err(|_| bad("the cache length exceeds usize"))?;
        let take = chunk_rows_for_depth(requested, len_now, rep, score_bound).min(total - begin);
        let stop = begin
            .checked_add(take)
            .ok_or_else(|| bad("the chunk range overflows"))?;
        let (a, b) = (
            u32::try_from(begin).map_err(|_| bad("the chunk range exceeds u32"))?,
            u32::try_from(stop).map_err(|_| bad("the chunk range exceeds u32"))?,
        );
        out.push((a, b));
        begin = stop;
        len += u64::try_from(take).map_err(|_| bad("the chunk length exceeds u64"))?;
    }
    Ok(out)
}

/// Rounds `positions` up to a multiple of `step`. A zero step or overflow returns `BadRequest`.
pub(crate) fn round_up(positions: usize, step: usize) -> Result<usize, EngError> {
    if step == 0 {
        return Err(bad("the cache growth step is zero"));
    }
    positions
        .div_ceil(step)
        .checked_mul(step)
        .ok_or_else(|| bad("the cache capacity overflows usize"))
}

/// Capacity after appending `rows` positions to a buffer of `len` valid positions and `cap`
/// allocated positions under quantum (`ceiling == 0`) or geometric (`ceiling > 0`) growth.
pub(crate) fn next_capacity(
    len: usize,
    rows: usize,
    cap: usize,
    step: usize,
    ceiling: usize,
) -> Result<usize, EngError> {
    let needed = len
        .checked_add(rows)
        .ok_or_else(|| bad("the cache length overflows usize"))?;
    if needed <= cap {
        return Ok(cap);
    }
    let quantum = round_up(needed, step)?;
    if ceiling == 0 {
        return Ok(quantum);
    }
    let ceiling = round_up(ceiling, step)?;
    let doubled = cap.saturating_mul(2).max(quantum);
    Ok(doubled.min(ceiling.max(quantum)))
}

/// Logical byte count of `len` positions at `per_position` bytes each.
pub(crate) fn logical_bytes(len: usize, per_position: u64) -> Result<u64, EngError> {
    u64::try_from(len)
        .ok()
        .and_then(|len| len.checked_mul(per_position))
        .ok_or_else(|| EngError::MemoryPlan("q36 kv plan: the logical bytes overflow u64".into()))
}

/// Logical byte count of `layers` attention caches each holding `len` positions of `per_layer`
/// bytes per position.
pub(crate) fn session_bytes(layers: usize, len: usize, per_layer: u64) -> Result<u64, EngError> {
    let one_layer = logical_bytes(len, per_layer)?;
    let layers = u64::try_from(layers)
        .map_err(|_| EngError::MemoryPlan("q36 kv plan: the layer count overflows u64".into()))?;
    one_layer.checked_mul(layers).ok_or_else(|| {
        EngError::MemoryPlan("q36 kv plan: the session logical bytes overflow u64".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_up_moves_to_the_next_multiple_of_the_step() {
        assert_eq!(round_up(1, 256).unwrap(), 256);
        assert_eq!(round_up(256, 256).unwrap(), 256, "an exact multiple stays");
        assert_eq!(
            round_up(257, 256).unwrap(),
            512,
            "one over moves a whole step"
        );
        assert_eq!(round_up(7, 3).unwrap(), 9);
        assert_eq!(round_up(6, 3).unwrap(), 6);
        assert_eq!(round_up(0, 8).unwrap(), 0);
    }

    #[test]
    fn next_capacity_doubles_under_geometric_growth_and_clamps_at_the_ceiling() {
        assert_eq!(next_capacity(4, 1, 4, 4, 64).unwrap(), 8);
        assert_eq!(next_capacity(8, 1, 8, 4, 64).unwrap(), 16);
        assert_eq!(next_capacity(16, 1, 16, 4, 64).unwrap(), 32);
        assert_eq!(next_capacity(32, 1, 32, 4, 64).unwrap(), 64);
        assert_eq!(next_capacity(33, 1, 64, 4, 64).unwrap(), 64);
        assert_eq!(next_capacity(4, 1, 4, 4, 33).unwrap(), 8);
        assert_eq!(next_capacity(32, 1, 32, 4, 33).unwrap(), 36);
        assert_eq!(next_capacity(0, 1, 0, 256, 65_536).unwrap(), 256);
        assert_eq!(next_capacity(60, 8, 64, 4, 33).unwrap(), 68);
        assert_eq!(next_capacity(4, 100, 4, 4, 1_024).unwrap(), 104);
        assert_eq!(
            next_capacity(65_536, 256, 65_536, 256, 100_000).unwrap(),
            100_096
        );
        assert_eq!(next_capacity(1_024, 1, 1_024, 256, 1_000).unwrap(), 1_280);
    }

    #[test]
    fn a_full_geometric_walk_doubles_with_half_slack_and_lands_on_the_ceiling() {
        let step = 256;
        let ceiling = 262_144;
        let mut len = 0usize;
        let mut cap = 0usize;
        let mut first_cap = 0;
        let mut caps: Vec<usize> = Vec::new();
        while len < ceiling {
            let next = next_capacity(len, step, cap, step, ceiling).unwrap();
            if next > cap {
                if first_cap == 0 {
                    first_cap = next;
                } else {
                    assert!(
                        next <= cap.saturating_mul(2),
                        "a growth at len {len} more than doubles: {cap} -> {next}"
                    );
                    let slack = next - len - step;
                    assert!(
                        slack * 2 <= next,
                        "slack {slack} exceeds half of {next} at len {len}"
                    );
                }
                caps.push(next);
                cap = next;
            }
            len += step;
        }
        assert_eq!(cap, ceiling, "the walk lands exactly on the ceiling");
        assert_eq!(first_cap, step, "the first allocation is one quantum");
        assert_eq!(
            caps,
            [
                256, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144
            ],
            "eleven allocations, each doubling to the ceiling"
        );
    }

    #[test]
    fn round_up_rejects_a_zero_step_and_an_overflow() {
        assert!(round_up(5, 0).is_err(), "a zero step has no multiple");
        assert!(
            round_up(usize::MAX, 2).is_err(),
            "usize::MAX rounded up to a multiple of 2 overflows"
        );
    }

    #[test]
    fn next_capacity_keeps_a_fitting_buffer_and_grows_in_steps() {
        assert_eq!(next_capacity(0, 1, 0, 256, 0).unwrap(), 256);
        assert_eq!(next_capacity(0, 5, 0, 4, 0).unwrap(), 8);
        assert_eq!(next_capacity(2, 1, 3, 3, 0).unwrap(), 3);
        assert_eq!(
            next_capacity(3, 1, 4, 3, 0).unwrap(),
            4,
            "an exact fit does not grow"
        );
        assert_eq!(next_capacity(3, 1, 3, 3, 0).unwrap(), 6);
        assert_eq!(next_capacity(5, 1, 4, 3, 0).unwrap(), 6);
        assert_eq!(next_capacity(2, 5, 4, 4, 0).unwrap(), 8);
        assert_eq!(next_capacity(10, 512, 16, 256, 0).unwrap(), 512 + 256);
    }

    #[test]
    fn next_capacity_rejects_a_length_overflow() {
        assert!(
            next_capacity(usize::MAX, 1, 0, 256, 0).is_err(),
            "one more position past usize::MAX overflows"
        );
    }

    #[test]
    fn logical_bytes_multiply_positions_by_growth() {
        assert_eq!(logical_bytes(9, 512).unwrap(), 4_608);
        assert_eq!(logical_bytes(100, 4_096).unwrap(), 409_600);
        assert_eq!(logical_bytes(KV_STEP, 4_096).unwrap(), 1_048_576);
        assert_eq!(10 * logical_bytes(KV_STEP, 4_096).unwrap(), 10_485_760);
        assert_eq!(logical_bytes(0, 4_096).unwrap(), 0);
    }

    #[test]
    fn logical_bytes_reject_an_overflow() {
        assert!(
            logical_bytes(usize::MAX, u64::MAX).is_err(),
            "usize::MAX positions of u64::MAX bytes overflow"
        );
    }

    #[test]
    fn session_bytes_count_each_layer_once() {
        assert_eq!(session_bytes(2, 3, 512).unwrap(), 3_072);
        assert_eq!(session_bytes(10, 1, 4_096).unwrap(), 40_960);
        assert_eq!(
            session_bytes(10, KV_STEP, 4_096).unwrap(),
            KV_STEP as u64 * 40_960
        );
        assert_eq!(session_bytes(0, 512, 4_096).unwrap(), 0);
    }

    #[test]
    fn session_bytes_reject_an_overflow() {
        assert!(
            session_bytes(2, usize::MAX, u64::MAX).is_err(),
            "two layers of usize::MAX positions of u64::MAX bytes overflow"
        );
        assert!(
            session_bytes(usize::MAX, 1, 2).is_err(),
            "usize::MAX layers of two bytes overflow"
        );
    }

    #[test]
    fn the_growth_quantum_pins_the_slack_bound_of_the_docs() {
        assert_eq!(KV_STEP, 256, "the documented slack arithmetic assumes 256");
        assert!((KV_STEP - 1) as u64 * 4_096 * 10 < 10_485_760);
        assert_eq!(KV_STEP as u64 * 4_096 * 10, 10_485_760);
        assert!((KV_STEP - 1) as u64 * 1_088 * 10 < 2_785_280);
        assert_eq!(KV_STEP as u64 * 1_088 * 10, 2_785_280);
    }

    #[test]
    fn chunk_rows_for_depth_returns_256_to_len_65k_and_halves_beyond() {
        assert_eq!(SCORE_BUDGET_BYTES, 536_870_912, "512 MiB");
        assert_eq!(8u64 * 256 * 65_536 * 4, 536_870_912);
        assert_eq!(8u64 * 256 * 262_144 * 4, 2_147_483_648);
        let table = [
            (32_768usize, 256usize),
            (65_536, 256),
            (131_072, 128),
            (262_144, 64),
        ];
        for (len, want) in table {
            assert_eq!(
                chunk_rows_for_depth(256, len, 8, SCORE_BUDGET_BYTES),
                want,
                "the chunk at len {len}"
            );
        }
        assert_eq!(
            chunk_rows_for_depth(256, 65_537, 8, SCORE_BUDGET_BYTES),
            128
        );
        assert_eq!(
            chunk_rows_for_depth(256, 1 << 24, 8, SCORE_BUDGET_BYTES),
            16
        );
        assert_eq!(chunk_rows_for_depth(3, 0, 8, SCORE_BUDGET_BYTES), 3);
        assert_eq!(chunk_rows_for_depth(2, 1_000, 2, SCORE_BUDGET_BYTES), 2);
        assert_eq!(chunk_rows_for_depth(100, 0, 8, SCORE_BUDGET_BYTES), 64);
        assert_eq!(chunk_rows_for_depth(2_048, 0, 8, SCORE_BUDGET_BYTES), 2_048);
    }

    #[test]
    fn depth_ranges_split_a_prompt_by_the_depth_schedule() {
        assert_eq!(
            depth_ranges(0, 600, 256, 8, SCORE_BUDGET_BYTES).unwrap(),
            vec![(0, 256), (256, 512), (512, 600)]
        );
        assert_eq!(
            depth_ranges(65_536, 512, 256, 8, SCORE_BUDGET_BYTES).unwrap(),
            vec![(0, 256), (256, 384), (384, 512)]
        );
        assert_eq!(
            depth_ranges(0, 9, 3, 2, SCORE_BUDGET_BYTES).unwrap(),
            vec![(0, 3), (3, 6), (6, 9)]
        );
        let once = depth_ranges(5, 1, 256, 8, SCORE_BUDGET_BYTES).unwrap();
        assert_eq!(once, vec![(0, 1)]);
        assert_eq!(
            depth_ranges(5, 1, 256, 8, SCORE_BUDGET_BYTES).unwrap(),
            once,
            "the split is deterministic"
        );
        assert!(depth_ranges(0, 0, 256, 8, SCORE_BUDGET_BYTES).is_err());
        assert!(depth_ranges(0, 4, 0, 8, SCORE_BUDGET_BYTES).is_err());
    }

    #[test]
    fn the_query_slice_setting_parses_strictly() {
        assert_eq!(
            parse_query_slice_var("Q36_PREFILL_QUERY_SLICE", None),
            Ok(None)
        );
        assert_eq!(
            parse_query_slice_var("Q36_PREFILL_QUERY_SLICE", Some("")),
            Ok(None)
        );
        assert_eq!(
            parse_query_slice_var("Q36_PREFILL_QUERY_SLICE", Some("0")),
            Ok(None)
        );
        assert_eq!(
            parse_query_slice_var("Q36_PREFILL_QUERY_SLICE", Some("256")),
            Ok(Some(256))
        );
        for text in ["-1", "256 ", "2.5", "x", "4294967296"] {
            assert!(
                parse_query_slice_var("Q36_PREFILL_QUERY_SLICE", Some(text)).is_err(),
                "{text:?} is refused"
            );
        }
    }

    #[test]
    fn query_blocks_cover_the_chunk_in_order() {
        assert_eq!(query_block_ranges(1_024, None), vec![(0, 1_024)]);
        assert_eq!(query_block_ranges(1_024, Some(1_024)), vec![(0, 1_024)]);
        assert_eq!(query_block_ranges(300, Some(4_096)), vec![(0, 300)]);
        assert_eq!(
            query_block_ranges(1_024, Some(256)),
            vec![(0, 256), (256, 512), (512, 768), (768, 1_024)]
        );
        assert_eq!(
            query_block_ranges(5, Some(2)),
            vec![(0, 2), (2, 4), (4, 5)],
            "the last block is the remainder"
        );
        assert_eq!(query_block_ranges(3, Some(1)), vec![(0, 1), (1, 2), (2, 3)]);
        assert_eq!(query_block_ranges(u32::MAX, Some(u32::MAX - 1)).len(), 2);
        assert!(query_block_ranges(0, Some(256)).is_empty());
    }

    #[test]
    fn a_sliced_bound_keeps_full_chunks_until_the_block_passes_the_budget() {
        let sliced = ScoreBound {
            budget: SCORE_BUDGET_BYTES,
            slice_rows: Some(256),
        };
        assert_eq!(ScoreBound::from(SCORE_BUDGET_BYTES).slice_rows, None);
        for len in [0usize, 16_384, 49_421, 65_536] {
            assert_eq!(
                chunk_rows_for_depth(1_024, len, 8, sliced),
                1_024,
                "len {len}"
            );
        }
        assert_eq!(
            chunk_rows_for_depth(1_024, 49_421, 8, SCORE_BUDGET_BYTES),
            256
        );
        for len in [65_537usize, 131_072, 262_144] {
            assert_eq!(
                chunk_rows_for_depth(1_024, len, 8, sliced),
                chunk_rows_for_depth(256, len, 8, SCORE_BUDGET_BYTES),
                "beyond the block fit the planner halves as the unsliced one does, len {len}"
            );
        }
        let wide = ScoreBound {
            budget: SCORE_BUDGET_BYTES,
            slice_rows: Some(4_096),
        };
        for len in [0usize, 49_421, 131_072] {
            assert_eq!(
                chunk_rows_for_depth(1_024, len, 8, wide),
                chunk_rows_for_depth(1_024, len, 8, SCORE_BUDGET_BYTES)
            );
        }
        assert_eq!(
            depth_ranges(49_421, 2_048, 1_024, 8, sliced).unwrap(),
            vec![(0, 1_024), (1_024, 2_048)]
        );
        assert_eq!(
            depth_ranges(49_421, 2_048, 1_024, 8, SCORE_BUDGET_BYTES).unwrap(),
            vec![
                (0, 256),
                (256, 512),
                (512, 768),
                (768, 1_024),
                (1_024, 1_280),
                (1_280, 1_536),
                (1_536, 1_792),
                (1_792, 2_048)
            ]
        );
    }
}
