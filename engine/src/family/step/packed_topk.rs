//! Backend-agnostic packed 32-bit `(ordered_f16_score, inverted_u16_block_id)` top-k codec,
//! deterministic host reference, and score-ordered online-softmax reference.
//!
//! Each packed `u32` key places an order-preserving IEEE-754 `f16` score in bits `31..16` and
//! `!block_id` in bits `15..0`. Descending unsigned `u32` comparison therefore ranks higher scores
//! first and breaks ties in favor of the lower `block_id`. Every valid encoded key has high half
//! `>= 0x0001`, so `0` (`PACKED_KEY_PAD_SENTINEL`) stays strictly below every real key.
//!
//! All new execution switches stay off by default and parse through [`crate::env_switch`].

#![cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "staged packed top-k codec, oracle, and opt-in env readers for non-CUDA builds"
    )
)]

use crate::EngError;
use crate::env_switch::{parse_auto_or_bool, parse_auto_or_bool_env};
use crate::family::step::block_sketch::f32_to_f16_rne;

/// Maximum logical blocks addressable by a `u16` block index (`2^16`).
pub(crate) const MAX_PACKED_BLOCKS: usize = 65_536;

/// Maximum candidate blocks selected by the 16 KiB shared-memory packed top-k kernel.
pub(crate) const MAX_PACKED_TOP_K: usize = 4_096;

/// Canonical ordered `f16` encoding assigned to `NaN` scores so every valid key stays non-zero.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec constant retained for unit tests and future backends"
    )
)]
pub(crate) const ORDERED_F16_NAN: u16 = 0x0001;

/// Padding sentinel strictly below every valid packed `(ordered_f16_score, !block_id)` key.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec constant retained for unit tests and future backends"
    )
)]
pub(crate) const PACKED_KEY_PAD_SENTINEL: u32 = 0;

/// Opt-in environment variable for packed 32-bit `(score, block_id)` top-k execution.
pub(crate) const SPARSE_TOPK_PACKED_VAR: &str = "FIFI_SPARSE_TOPK_PACKED";

/// Opt-in environment variable for the score-ordered online-softmax decode fast path.
pub(crate) const SPARSE_DECODE_SCORE_ORDERED_VAR: &str = "FIFI_SPARSE_DECODE_SCORE_ORDERED";

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec helper retained for unit tests and future backends"
    )
)]
fn rule(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("packed_topk: {}", detail.into()))
}

/// Parses a tri-state opt-in value using the shared `env_switch` grammar (default off).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "env-parser test helper retained for unit tests")
)]
pub(crate) fn parse_opt_in_value(name: &str, raw: Option<&str>) -> Result<bool, EngError> {
    parse_auto_or_bool(name, raw)
        .map(|opt| opt.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Reads `FIFI_SPARSE_TOPK_PACKED` (default off) and fails closed on malformed or non-UTF-8 text.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "called by native-cuda SparseExec; retained for future backends"
    )
)]
pub(crate) fn parse_packed_topk_env() -> Result<bool, EngError> {
    parse_auto_or_bool_env(SPARSE_TOPK_PACKED_VAR)
        .map(|opt| opt.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Reads `FIFI_SPARSE_DECODE_SCORE_ORDERED` (default off) and fails closed on malformed or non-UTF-8 text.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "called by native-cuda SparseExec; retained for future backends"
    )
)]
pub(crate) fn parse_score_ordered_env() -> Result<bool, EngError> {
    parse_auto_or_bool_env(SPARSE_DECODE_SCORE_ORDERED_VAR)
        .map(|opt| opt.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Reports whether `(items, top_k)` fits the packed 32-bit top-k kernel limits.
pub(crate) const fn packed_topk_eligible(enabled: bool, items: usize, top_k: usize) -> bool {
    enabled && items >= 1 && items <= MAX_PACKED_BLOCKS && top_k >= 1 && top_k <= MAX_PACKED_TOP_K
}

/// Validates that `num_blocks` fits in a `u16` block index (`1..=65_536`).
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec helper retained for unit tests and future backends"
    )
)]
pub(crate) fn checked_packed_block_count(num_blocks: usize) -> Result<usize, EngError> {
    if !(1..=MAX_PACKED_BLOCKS).contains(&num_blocks) {
        return Err(rule(format!(
            "num_blocks {num_blocks} out of 1..={MAX_PACKED_BLOCKS}"
        )));
    }
    Ok(num_blocks)
}

/// Maps `f32` to a monotonic `u16` score key using IEEE-754 binary16 round-to-nearest-even.
///
/// `NaN` maps to [`ORDERED_F16_NAN`] (`0x0001`), `-inf` maps to `0x03ff`, `-0.0` normalizes to
/// `+0.0` (`0x8000`), and `+inf` maps to `0xfc00`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec helper retained for unit tests and future backends"
    )
)]
pub(crate) fn ordered_f16_from_f32(x: f32) -> u16 {
    let mut h = f32_to_f16_rne(x);
    if (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0 {
        return ORDERED_F16_NAN;
    }
    if h == 0x8000 {
        h = 0x0000;
    }
    if (h & 0x8000) != 0 { !h } else { h ^ 0x8000 }
}

/// Packs `(score, block_id)` into a `u32` key ordered by score descending, then `block_id` ascending.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec helper retained for unit tests and future backends"
    )
)]
pub(crate) fn pack_score_block_key(score: f32, block_id: u16) -> u32 {
    (u32::from(ordered_f16_from_f32(score)) << 16) | u32::from(!block_id)
}

/// Extracts the original `block_id` from a packed key produced by [`pack_score_block_key`].
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec helper retained for unit tests and future backends"
    )
)]
pub(crate) fn unpack_block_id(key: u32) -> u16 {
    !(key as u16)
}

/// Extracts the monotonic `ordered_f16` score field from a packed key.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k codec helper retained for unit tests and future backends"
    )
)]
pub(crate) fn unpack_ordered_f16(key: u32) -> u16 {
    (key >> 16) as u16
}

/// Computes deterministic packed top-k block selection followed by forced `sink` and `recent` ranges.
///
/// Returns `(indices, packed_keys)` with length `min(top_k, candidates) + sink + recent`.
/// Candidate entries occupy `0..take` in descending packed-key order. Forced sink and recent
/// entries occupy `take..` in ascending block order with `0` in `packed_keys`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host packed top-k oracle retained for unit tests and future backends"
    )
)]
pub(crate) fn deterministic_packed_block_topk(
    scores: &[f32],
    top_k: usize,
    sink: usize,
    recent: usize,
) -> Result<(Vec<u32>, Vec<u32>), EngError> {
    let blocks = checked_packed_block_count(scores.len())?;
    if !(1..=MAX_PACKED_TOP_K).contains(&top_k) {
        return Err(rule(format!("top_k {top_k} out of 1..={MAX_PACKED_TOP_K}")));
    }
    if sink.saturating_add(recent) >= blocks {
        return Err(rule(format!(
            "sink {sink} + recent {recent} leaves no candidate in {blocks} blocks"
        )));
    }
    let lo = sink;
    let hi = blocks - recent;
    let mut keys: Vec<u32> = (lo..hi)
        .map(|b| pack_score_block_key(scores[b], b as u16))
        .collect();
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let take = top_k.min(keys.len());
    let total = take + sink + recent;
    let mut indices = Vec::with_capacity(total);
    let mut packed_keys = Vec::with_capacity(total);
    for &k in &keys[..take] {
        indices.push(u32::from(unpack_block_id(k)));
        packed_keys.push(k);
    }
    for s in 0..sink {
        indices.push(s as u32);
        packed_keys.push(PACKED_KEY_PAD_SENTINEL);
    }
    for r in 0..recent {
        indices.push((blocks - recent + r) as u32);
        packed_keys.push(PACKED_KEY_PAD_SENTINEL);
    }
    Ok((indices, packed_keys))
}

/// Computes tile-wise online softmax over `logits` and `values`, skipping rescaling on tiles whose
/// maximum does not exceed the running maximum. Returns `(output, rescale_tiles)`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "host score-ordered softmax oracle retained for unit tests and future backends"
    )
)]
pub(crate) fn score_ordered_online_softmax_reference(
    logits: &[f32],
    values: &[f32],
    tile_size: usize,
) -> Result<(f32, usize), EngError> {
    if logits.len() != values.len() {
        return Err(rule(format!(
            "logits len {} != values len {}",
            logits.len(),
            values.len()
        )));
    }
    if tile_size == 0 {
        return Err(rule("tile_size must be nonzero"));
    }
    let mut m_run = f32::NEG_INFINITY;
    let mut l_run = 0.0f32;
    let mut acc = 0.0f32;
    let mut rescale_tiles = 0usize;
    for (tile_l, tile_v) in logits.chunks(tile_size).zip(values.chunks(tile_size)) {
        let mut m_new = m_run;
        for &sc in tile_l {
            if sc > m_new {
                m_new = sc;
            }
        }
        let prev_is_neg_inf = m_run.to_bits() == f32::NEG_INFINITY.to_bits();
        let unchanged = m_new == m_run && !prev_is_neg_inf;
        let corr = if unchanged {
            1.0f32
        } else {
            rescale_tiles += 1;
            if prev_is_neg_inf {
                0.0f32
            } else {
                (m_run - m_new).exp()
            }
        };
        let mut psum = 0.0f32;
        let mut tile_acc = 0.0f32;
        for (&sc, &v) in tile_l.iter().zip(tile_v) {
            if sc.to_bits() != f32::NEG_INFINITY.to_bits() {
                let p = (sc - m_new).exp();
                psum += p;
                tile_acc = p.mul_add(v, tile_acc);
            }
        }
        if unchanged {
            l_run += psum;
            acc += tile_acc;
        } else {
            l_run = l_run * corr + psum;
            acc = acc * corr + tile_acc;
            m_run = m_new;
        }
    }
    let out = if l_run > 0.0 { acc / l_run } else { 0.0 };
    Ok((out, rescale_tiles))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_online_softmax(logits: &[f32], values: &[f32], tile_size: usize) -> f32 {
        let mut m_run = f32::NEG_INFINITY;
        let mut l_run = 0.0f32;
        let mut acc = 0.0f32;
        for (tile_l, tile_v) in logits.chunks(tile_size).zip(values.chunks(tile_size)) {
            let mut m_new = m_run;
            for &sc in tile_l {
                if sc > m_new {
                    m_new = sc;
                }
            }
            let corr = if m_run.is_infinite() && m_run.is_sign_negative() {
                0.0
            } else {
                (m_run - m_new).exp()
            };
            let mut psum = 0.0f32;
            let mut tile_acc = 0.0f32;
            for (&sc, &v) in tile_l.iter().zip(tile_v) {
                if sc.to_bits() != f32::NEG_INFINITY.to_bits() {
                    let p = (sc - m_new).exp();
                    psum += p;
                    tile_acc = p.mul_add(v, tile_acc);
                }
            }
            l_run = l_run * corr + psum;
            acc = acc * corr + tile_acc;
            m_run = m_new;
        }
        if l_run > 0.0 { acc / l_run } else { 0.0 }
    }

    #[test]
    fn ordered_f16_and_packed_key_round_trip_and_tie_break() {
        assert_eq!(ordered_f16_from_f32(f32::NAN), ORDERED_F16_NAN);
        assert_eq!(ordered_f16_from_f32(f32::NEG_INFINITY), 0x03ff);
        assert_eq!(ordered_f16_from_f32(-0.0), 0x8000);
        assert_eq!(ordered_f16_from_f32(0.0), 0x8000);
        assert_eq!(ordered_f16_from_f32(f32::INFINITY), 0xfc00);

        let samples = [
            f32::NAN,
            f32::NEG_INFINITY,
            -65_504.0,
            -1.0,
            -1e-6,
            -0.0,
            0.0,
            1e-6,
            1.0,
            65_504.0,
            f32::INFINITY,
        ];
        let mapped: Vec<u16> = samples.iter().map(|&v| ordered_f16_from_f32(v)).collect();
        for pair in mapped.windows(2) {
            assert!(pair[0] <= pair[1], "order violated: {pair:?}");
        }
        for &m in &mapped {
            assert!(m >= ORDERED_F16_NAN);
        }

        let k_low = pack_score_block_key(2.5, 3);
        let k_high = pack_score_block_key(2.5, 7);
        assert!(k_low > k_high, "equal scores must prefer lower block_id");
        assert_eq!(unpack_block_id(k_low), 3);
        assert_eq!(unpack_block_id(k_high), 7);
        assert_eq!(unpack_ordered_f16(k_low), ordered_f16_from_f32(2.5));
        assert!(k_low > PACKED_KEY_PAD_SENTINEL);
        assert_eq!(
            unpack_block_id(pack_score_block_key(0.0, u16::MAX)),
            u16::MAX
        );
    }

    #[test]
    fn packed_block_count_enforces_u16_capacity_fail_closed() {
        assert!(checked_packed_block_count(0).is_err());
        assert_eq!(checked_packed_block_count(1).unwrap(), 1);
        assert_eq!(
            checked_packed_block_count(MAX_PACKED_BLOCKS).unwrap(),
            65_536
        );
        assert!(checked_packed_block_count(MAX_PACKED_BLOCKS + 1).is_err());

        let mut too_many = vec![0.0f32; MAX_PACKED_BLOCKS + 1];
        too_many[0] = 1.0;
        assert!(deterministic_packed_block_topk(&too_many, 4, 0, 0).is_err());
    }

    #[test]
    fn deterministic_packed_topk_orders_ties_and_appends_forced_bands() {
        let scores = [0.0f32, 3.0, 3.0, 1.0, 5.0, 3.0, 2.0, 9.0];
        let (idx, keys) = deterministic_packed_block_topk(&scores, 3, 1, 1).unwrap();
        assert_eq!(idx, vec![4, 1, 2, 0, 7]);
        assert_eq!(keys.len(), 5);
        assert!(keys[0] > keys[1] && keys[1] > keys[2]);
        assert_eq!(keys[3], 0);
        assert_eq!(keys[4], 0);
    }

    #[test]
    fn score_ordered_softmax_matches_standard_across_adversarial_cases() {
        let values: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.37).collect();
        let dec: Vec<f32> = (0..12).map(|i| 10.0 - i as f32 * 0.5).collect();
        let (got_dec, rescales_dec) =
            score_ordered_online_softmax_reference(&dec, &values, 4).unwrap();
        let want_dec = standard_online_softmax(&dec, &values, 4);
        assert_eq!(got_dec.to_bits(), want_dec.to_bits());
        assert_eq!(rescales_dec, 1);

        let inc: Vec<f32> = (0..12).map(|i| -5.0 + i as f32 * 1.5).collect();
        let (got_inc, rescales_inc) =
            score_ordered_online_softmax_reference(&inc, &values, 4).unwrap();
        let want_inc = standard_online_softmax(&inc, &values, 4);
        assert!((got_inc - want_inc).abs() <= 1e-6);
        assert_eq!(rescales_inc, 3);

        let ties = vec![4.0f32; 12];
        let (got_t, rescales_t) =
            score_ordered_online_softmax_reference(&ties, &values, 4).unwrap();
        assert_eq!(
            got_t.to_bits(),
            standard_online_softmax(&ties, &values, 4).to_bits()
        );
        assert_eq!(rescales_t, 1);

        let masked = [
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            88.0,
            87.5,
            f32::NEG_INFINITY,
            86.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let (got_m, rescales_m) =
            score_ordered_online_softmax_reference(&masked, &values, 4).unwrap();
        let want_m = standard_online_softmax(&masked, &values, 4);
        assert_eq!(got_m.to_bits(), want_m.to_bits());
        assert_eq!(rescales_m, 2);
        assert!(got_m.is_finite());

        let all_masked = vec![f32::NEG_INFINITY; 8];
        let (got_all, _) =
            score_ordered_online_softmax_reference(&all_masked, &values[..8], 4).unwrap();
        assert_eq!(got_all, 0.0);
    }

    #[test]
    fn opt_in_env_parser_is_default_off_and_fails_closed() {
        assert!(!parse_opt_in_value(SPARSE_TOPK_PACKED_VAR, None).unwrap());
        assert!(!parse_opt_in_value(SPARSE_TOPK_PACKED_VAR, Some("auto")).unwrap());
        assert!(!parse_opt_in_value(SPARSE_TOPK_PACKED_VAR, Some("0")).unwrap());
        assert!(!parse_opt_in_value(SPARSE_TOPK_PACKED_VAR, Some("off")).unwrap());
        assert!(parse_opt_in_value(SPARSE_TOPK_PACKED_VAR, Some("1")).unwrap());
        assert!(parse_opt_in_value(SPARSE_DECODE_SCORE_ORDERED_VAR, Some("true")).unwrap());
        assert!(parse_opt_in_value(SPARSE_DECODE_SCORE_ORDERED_VAR, Some("bogus")).is_err());
    }

    #[test]
    fn packed_topk_eligibility_enforces_u16_and_shared_mem_bounds() {
        assert!(!packed_topk_eligible(false, 1024, 256));
        assert!(packed_topk_eligible(true, 1, 1));
        assert!(packed_topk_eligible(
            true,
            MAX_PACKED_BLOCKS,
            MAX_PACKED_TOP_K
        ));
        assert!(!packed_topk_eligible(true, MAX_PACKED_BLOCKS + 1, 256));
        assert!(!packed_topk_eligible(true, 1024, MAX_PACKED_TOP_K + 1));
        assert!(!packed_topk_eligible(true, 0, 1));
        assert!(!packed_topk_eligible(true, 1024, 0));
    }
}
