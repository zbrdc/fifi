//! Serial-versus-window parity over any [`DeviceStep`], for every family the shared stepper
//! serves. One teacher-forced token stream runs once in one-row steps (the served decode) and
//! once in windows of K rows for each K under test (the trunk pass a pooled window takes). Every
//! position's logits row is hashed, so the receipt an identity ledger row cites stays small,
//! and another engine's rows on the same ids compare by hash or by the rows a caller saves.
//!
//! A family's device test supplies a closure that opens a fresh step and one that feeds a
//! window and returns each row's logits; a step without a multi-row path passes [`serial_rows`].
//! The sweep records where the routed experts ran and the MoE evict counters after every arm,
//! and judges nothing.
#![cfg(all(test, feature = "native-cuda"))]

use crate::EngError;
use crate::family::step::moe;
use crate::family::step::stepper::DeviceStep;
use serde::Serialize;
use std::path::Path;

/// The logits of one window: one row per token.
pub(crate) type WindowRows = Vec<Vec<f32>>;

/// The rows of a window fed one token at a time through the served decode.
pub(crate) fn serial_rows<S: DeviceStep>(
    step: &mut S,
    tokens: &[u32],
    pos: usize,
) -> Result<WindowRows, EngError> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| step.logits(token, pos + i))
        .collect()
}

/// One routed dispatch an arm took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(crate) struct DispatchRecord {
    pub rows: usize,
    pub gate_up_grouped: bool,
    pub down_grouped: bool,
    pub reason: &'static str,
}

/// The MoE evict counters after an arm, when the step keeps a store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct EvictRecord {
    pub enabled: bool,
    pub total_experts: u64,
    pub evicted_experts: u64,
    pub mailbox_decode_misses_total: u64,
    pub physical_reloads_total: u64,
    pub physical_reload_bytes_total: u64,
}

/// How a window's rows differ from the one-row steps' rows at the same positions.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RowDifference {
    /// Positions whose logits row differs in any bit.
    pub positions: Vec<usize>,
    /// The greatest absolute difference over the vocabulary of any differing row.
    pub max_abs: f32,
    /// Positions whose greedy pick differs.
    pub greedy_flips: Vec<usize>,
}

/// One window size over the stream.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct WindowArm {
    pub k: usize,
    pub seconds: f64,
    /// FNV-1a over each position's f32 logits row.
    pub row_hashes: Vec<u64>,
    /// `None` for the one-row arm and for a window that kept the one-row arm's bits.
    pub difference: Option<RowDifference>,
    /// The routed dispatches the arm took, each once.
    pub dispatches: Vec<DispatchRecord>,
    pub evict: Option<EvictRecord>,
    /// With `FIFI_WINDOW_PARITY_REPLAY` set: whether the stream run again on the same step
    /// after `reset` (`warm`) and after `put_back` of a snapshot taken at a window boundary
    /// (`reuse`) gave the first pass's bits. `None` without the variable; `reuse` is also `None`
    /// for a stream shorter than two windows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warm_equal: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reuse_equal: Option<bool>,
}

#[derive(Debug, Serialize)]
pub(crate) struct WindowParityReport {
    /// The step's operation label.
    pub operation: &'static str,
    pub tokens: usize,
    pub vocab: usize,
    pub arms: Vec<WindowArm>,
}

impl WindowParityReport {
    pub(crate) fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("the report serializes")
    }

    /// `(k, differing positions, greedy flips)` per arm, the one-row arm excluded.
    pub(crate) fn summary(&self) -> Vec<(usize, usize, usize)> {
        self.arms
            .iter()
            .filter(|arm| arm.k > 1)
            .map(|arm| {
                let (positions, flips) = arm
                    .difference
                    .as_ref()
                    .map(|d| (d.positions.len(), d.greedy_flips.len()))
                    .unwrap_or((0, 0));
                (arm.k, positions, flips)
            })
            .collect()
    }
}

/// FNV-1a over the row's f32 bits.
pub(crate) fn row_hash(row: &[f32]) -> u64 {
    row.iter()
        .flat_map(|v| v.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// `count` ids in `0..vocab`: the same stream for every engine and every run with `seed`.
pub(crate) fn hashed_ids(count: usize, vocab: usize, seed: u32) -> Vec<u32> {
    (1..=count as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(0x9e37_79b9)) >> 7)
        .map(|v| v % vocab.max(1) as u32)
        .collect()
}

/// The sweep's stream for the GGUF at `gguf`: with `FIFI_WINDOW_PARITY_PROMPT` set, the first
/// `count` ids below `vocab` of that text through the file's own tokenizer (natural text, the
/// way a session feeds rows); else [`hashed_ids`] of seed 16.
pub(crate) fn stream_ids(gguf: &Path, count: usize, vocab: usize) -> Result<Vec<u32>, EngError> {
    let Ok(prompt) = std::env::var("FIFI_WINDOW_PARITY_PROMPT") else {
        return Ok(hashed_ids(count, vocab, 16));
    };
    let bundle = crate::tokenizer::gguf::bundle_from_gguf(gguf)?;
    let ids = bundle.tokenizer().encode(&prompt)?;
    Ok(ids
        .into_iter()
        .filter(|&id| (id as usize) < vocab)
        .take(count)
        .collect())
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(best, value), (i, &v)| {
            if v > value { (i, v) } else { (best, value) }
        })
        .0
}

/// Whether two row sets hold the same bits, the rule of [`differing`]: `-0.0` is not `0.0`.
fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        })
}

pub(crate) fn differing(windows: &[Vec<f32>], steps: &[Vec<f32>]) -> Option<RowDifference> {
    let mut positions = Vec::new();
    let mut max_abs = 0.0f32;
    let mut greedy_flips = Vec::new();
    for (pos, (window, step)) in windows.iter().zip(steps).enumerate() {
        if same_bits(std::slice::from_ref(window), std::slice::from_ref(step)) {
            continue;
        }
        positions.push(pos);
        max_abs = max_abs.max(
            window
                .iter()
                .zip(step)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max),
        );
        if argmax(window) != argmax(step) {
            greedy_flips.push(pos);
        }
    }
    (!positions.is_empty()).then_some(RowDifference {
        positions,
        max_abs,
        greedy_flips,
    })
}

fn evict_record(step: &impl DeviceStep) -> Option<EvictRecord> {
    step.moe_evict_report().map(|report| EvictRecord {
        enabled: report.enabled,
        total_experts: report.total_experts,
        evicted_experts: report.evicted_experts,
        mailbox_decode_misses_total: report.mailbox_decode_misses_total,
        physical_reloads_total: report.physical_reloads_total,
        physical_reload_bytes_total: report.physical_reload_bytes_total,
    })
}

/// One arm: the stream `ids` in windows of `k` on `step`, each through `rows_of`. Takes the
/// routed dispatch notes the thread recorded before and after. With `FIFI_WINDOW_PARITY_REPLAY`
/// set, the arm also runs the stream again on the same step, once after `put_back` of the
/// snapshot a `keep` took at a window boundary near the middle of the stream (`reuse`) and once
/// after a `reset` (`warm`), and records whether each gave the first pass's bits.
pub(crate) fn arm<S: DeviceStep>(
    step: &mut S,
    rows_of: &mut impl FnMut(&mut S, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
    k: usize,
) -> Result<(WindowArm, Vec<Vec<f32>>), EngError> {
    let replay = std::env::var_os("FIFI_WINDOW_PARITY_REPLAY").is_some();
    arm_replaying(step, rows_of, ids, k, replay)
}

/// One arm whose first `start` ids take one-row steps on `step` and whose windows of `k` begin
/// at `start`: sets a window's own numerics apart from the state earlier windows left behind.
/// Returns the rows from `start`; `start` must leave at least one row.
pub(crate) fn arm_from<S: DeviceStep>(
    step: &mut S,
    rows_of: &mut impl FnMut(&mut S, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
    k: usize,
    start: usize,
) -> Result<WindowRows, EngError> {
    if start >= ids.len() {
        return Err(EngError::BadRequest(format!(
            "the start {start} leaves no row of the {} ids",
            ids.len()
        )));
    }
    for (pos, id) in ids[..start].iter().enumerate() {
        rows_of(step, std::slice::from_ref(id), pos)?;
    }
    windows(step, rows_of, ids, start, k, None, &mut None)
}

fn arm_replaying<S: DeviceStep>(
    step: &mut S,
    rows_of: &mut impl FnMut(&mut S, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
    k: usize,
    replay: bool,
) -> Result<(WindowArm, Vec<Vec<f32>>), EngError> {
    moe::take_dispatch_notes();
    let started = std::time::Instant::now();
    // A window boundary near the middle of the stream: where the reuse pass resumes.
    let boundary = replay.then(|| ids.len() / (2 * k) * k).filter(|&at| at > 0);
    let mut kept = None;
    let rows = windows(step, rows_of, ids, 0, k, boundary, &mut kept)?;
    let seconds = started.elapsed().as_secs_f64();
    let mut dispatches: Vec<DispatchRecord> = moe::take_dispatch_notes()
        .into_iter()
        .map(|note| DispatchRecord {
            rows: note.rows,
            gate_up_grouped: note.gate_up_grouped,
            down_grouped: note.down_grouped,
            reason: note.reason.as_str(),
        })
        .collect();
    dispatches.sort();
    dispatches.dedup();
    let (warm_equal, reuse_equal) = if replay {
        let reuse_equal = match (kept.take(), boundary) {
            (Some(snapshot), Some(at)) => {
                step.put_back(&snapshot)?;
                Some(same_bits(
                    &windows(step, rows_of, ids, at, k, None, &mut kept)?,
                    &rows[at..],
                ))
            }
            _ => None,
        };
        step.reset()?;
        (
            Some(same_bits(
                &windows(step, rows_of, ids, 0, k, None, &mut kept)?,
                &rows,
            )),
            reuse_equal,
        )
    } else {
        (None, None)
    };
    let arm = WindowArm {
        k,
        seconds,
        row_hashes: rows.iter().map(|row| row_hash(row)).collect(),
        difference: None,
        dispatches,
        evict: evict_record(step),
        warm_equal,
        reuse_equal,
    };
    Ok((arm, rows))
}

/// The windows of `k` rows over `ids[from..]`, each through `rows_of` from its position. A pass
/// over position `boundary` keeps the running state there first.
#[allow(clippy::too_many_arguments)]
fn windows<S: DeviceStep>(
    step: &mut S,
    rows_of: &mut impl FnMut(&mut S, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
    from: usize,
    k: usize,
    boundary: Option<usize>,
    kept: &mut Option<crate::family::session::Kept>,
) -> Result<WindowRows, EngError> {
    let mut rows = Vec::new();
    for (chunk, tokens) in ids[from..].chunks(k).enumerate() {
        let pos = from + chunk * k;
        if boundary == Some(pos) {
            *kept = Some(step.keep(pos)?);
        }
        rows.extend(rows_of(step, tokens, pos)?);
    }
    Ok(rows)
}

/// Runs the stream `ids` once per K of `ks` on a fresh step from `open`, each window through
/// `rows_of`, and compares every K's rows with the K = 1 arm's. Returns the report and the rows
/// per arm, in the order of `ks`; `ks` starts with 1, the reference arm, and holds no 0.
pub(crate) fn sweep<S: DeviceStep>(
    mut open: impl FnMut() -> Result<S, EngError>,
    mut rows_of: impl FnMut(&mut S, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
    ks: &[usize],
) -> Result<(WindowParityReport, Vec<WindowRows>), EngError> {
    if ks.first() != Some(&1) || ks.contains(&0) {
        return Err(EngError::BadRequest(
            "the window parity sweep needs the one-row arm first, as its reference, and no window of zero rows"
                .into(),
        ));
    }
    let mut arms = Vec::with_capacity(ks.len());
    let mut rows_per_arm = Vec::with_capacity(ks.len());
    for &k in ks {
        let mut step = open()?;
        let (arm, rows) = arm(&mut step, &mut rows_of, ids, k)?;
        drop(step);
        arms.push(arm);
        rows_per_arm.push(rows);
    }
    for (arm, rows) in arms.iter_mut().zip(&rows_per_arm) {
        if arm.k > 1 {
            arm.difference = differing(rows, &rows_per_arm[0]);
        }
    }
    let vocab = rows_per_arm[0].first().map_or(0, Vec::len);
    Ok((
        WindowParityReport {
            operation: S::OPERATION,
            tokens: ids.len(),
            vocab,
            arms,
        },
        rows_per_arm,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::session::Kept;

    /// A step whose row at `pos` is 1 at `token` and `pos / 8` elsewhere, over 16 ids. After
    /// `reset` the zero of position 0 comes back as `-0.0`: the same float, other bits.
    struct FakeStep {
        drift: f32,
        drift_from: usize,
        flip_at: Option<usize>,
        negated_zeros: bool,
    }

    impl FakeStep {
        fn new(drift: f32, drift_from: usize, flip_at: Option<usize>) -> Self {
            Self {
                drift,
                drift_from,
                flip_at,
                negated_zeros: false,
            }
        }
    }

    impl DeviceStep for FakeStep {
        const OPERATION: &'static str = "fake";
        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            Ok(())
        }
        fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
            Ok((0..16u32)
                .map(|v| {
                    let value = ((v == token) as u32 as f32) + pos as f32 / 8.0;
                    if value == 0.0 && self.negated_zeros {
                        -0.0
                    } else {
                        value
                    }
                })
                .collect())
        }
        fn takes_tokens(&self) -> bool {
            false
        }
        fn decode_token(&mut self, _: u32, _: usize, _: usize) -> Result<u32, EngError> {
            Err(EngError::BadRequest("fake".into()))
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.negated_zeros = true;
            Ok(())
        }
        fn reset_running(&mut self) -> Result<(), EngError> {
            Ok(())
        }
        fn kept_bytes(&self) -> u64 {
            0
        }
        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            Ok(Kept {
                rows,
                parts: Vec::new(),
            })
        }
        fn put_back(&mut self, _: &Kept) -> Result<(), EngError> {
            Ok(())
        }
    }

    /// The fake's window: the one-row rows, with the drift at positions divisible by four once
    /// the window has `drift_from` rows; `flip_at` moves that position's greedy pick.
    fn fake_rows(step: &mut FakeStep, tokens: &[u32], pos: usize) -> Result<WindowRows, EngError> {
        let mut rows = serial_rows(step, tokens, pos)?;
        if tokens.len() >= step.drift_from {
            for (i, row) in rows.iter_mut().enumerate() {
                if (pos + i).is_multiple_of(4) {
                    row[3] += step.drift;
                }
                if step.flip_at == Some(pos + i) {
                    row[5] += 10.0;
                }
            }
        }
        Ok(rows)
    }

    fn sweep_fake(
        drift: f32,
        drift_from: usize,
        flip_at: Option<usize>,
    ) -> (WindowParityReport, Vec<WindowRows>) {
        sweep(
            || Ok(FakeStep::new(drift, drift_from, flip_at)),
            fake_rows,
            &hashed_ids(32, 16, 1),
            &[1, 2, 8, 9, 16],
        )
        .unwrap()
    }

    #[test]
    fn an_arm_from_steps_its_prefix_one_row_at_a_time_then_windows_from_the_start() {
        let ids: Vec<u32> = (0..8).collect();
        let mut calls = Vec::new();
        let mut recording = |step: &mut FakeStep, tokens: &[u32], pos: usize| {
            calls.push((tokens.to_vec(), pos));
            fake_rows(step, tokens, pos)
        };
        let mut step = FakeStep::new(0.0, usize::MAX, None);
        let rows = arm_from(&mut step, &mut recording, &ids, 2, 3).unwrap();
        assert_eq!(rows.len(), 5);
        // A start past the last id refuses before any step.
        assert!(matches!(
            arm_from(&mut step, &mut recording, &ids, 2, 8),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(
            calls,
            vec![
                (vec![0], 0),
                (vec![1], 1),
                (vec![2], 2),
                (vec![3, 4], 3),
                (vec![5, 6], 5),
                (vec![7], 7),
            ]
        );
    }

    #[test]
    fn an_identical_window_has_no_difference_and_a_drifting_one_names_its_positions() {
        // A power of two: the fake's rows are multiples of 1/8, so the drift lands on the grid of
        // the f32 rows and the greatest absolute difference is the drift itself.
        let drift = 2f32.powi(-10);
        let (report, rows) = sweep_fake(drift, 9, None);
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[4].len(), 32);
        assert_eq!(
            (report.operation, report.tokens, report.vocab),
            ("fake", 32, 16)
        );
        assert_eq!(
            report.summary(),
            vec![(2, 0, 0), (8, 0, 0), (9, 7, 0), (16, 8, 0)]
        );
        let (one, nine) = (&report.arms[0], &report.arms[3]);
        assert!(one.difference.is_none());
        assert_eq!(one.row_hashes.len(), 32);
        // Windows of nine: positions divisible by four up to 24; the last window has five rows.
        assert_eq!(
            nine.difference.as_ref().map(|d| d.positions.clone()),
            Some(vec![0, 4, 8, 12, 16, 20, 24])
        );
        assert_eq!(nine.difference.as_ref().map(|d| d.max_abs), Some(drift));
    }

    #[test]
    fn a_greedy_flip_is_reported_apart_from_the_bit_difference() {
        let (report, _) = sweep_fake(0.0, 2, Some(7));
        assert_eq!(
            report.summary(),
            vec![(2, 1, 1), (8, 1, 1), (9, 1, 1), (16, 1, 1)]
        );
        let difference = report.arms[1].difference.as_ref().unwrap();
        assert_eq!(difference.positions, vec![7]);
        assert_eq!(difference.greedy_flips, vec![7]);
        assert_eq!(difference.max_abs, 10.0);
    }

    #[test]
    fn the_report_serializes_and_a_sweep_without_the_one_row_arm_first_refuses() {
        let (report, _) = sweep_fake(1.0, 16, None);
        let json = report.to_json();
        assert!(json.contains(r#""k": 16"#));
        assert!(json.contains(r#""operation": "fake""#));
        assert!(json.contains(r#""greedy_flips""#));
        assert_eq!(
            report.arms[4]
                .difference
                .as_ref()
                .map(|d| d.positions.len()),
            Some(8)
        );
        let fresh = || Ok(FakeStep::new(0.0, 2, None));
        assert!(sweep(fresh, fake_rows, &hashed_ids(4, 16, 1), &[2, 8]).is_err());
        // The reference is the first arm: a sweep that merely contains 1 compares windows with
        // windows.
        for ks in [[2, 1, 8], [1, 0, 2]] {
            assert!(sweep(fresh, fake_rows, &hashed_ids(4, 16, 1), &ks).is_err());
        }
    }

    #[test]
    fn a_replayed_arm_reports_whether_reset_and_put_back_kept_the_bits() {
        let ids = hashed_ids(32, 16, 1);
        let mut step = FakeStep::new(0.0, 2, None);
        // The warm pass runs after `reset`, which turns the zero of position 0 into `-0.0`:
        // a float `==` would call the passes equal. The reuse pass resumes at position 16.
        let (arm, _) = arm_replaying(&mut step, &mut fake_rows, &ids, 2, true).unwrap();
        assert_eq!((arm.warm_equal, arm.reuse_equal), (Some(false), Some(true)));
        // A stream of three rows holds one window of two and a short one: no boundary to resume.
        let mut step = FakeStep::new(0.0, 2, None);
        let (arm, _) = arm_replaying(&mut step, &mut fake_rows, &ids[..3], 2, true).unwrap();
        assert_eq!((arm.warm_equal, arm.reuse_equal), (Some(false), None));
        let (arm, _) = arm_replaying(&mut step, &mut fake_rows, &ids, 2, false).unwrap();
        assert_eq!((arm.warm_equal, arm.reuse_equal), (None, None));
    }

    #[test]
    fn hashed_ids_stay_in_the_vocabulary_and_follow_the_seed() {
        let ids = hashed_ids(64, 151_936, 7);
        assert_eq!(ids.len(), 64);
        assert!(ids.iter().all(|&id| id < 151_936));
        assert_ne!(ids, hashed_ids(64, 151_936, 8));
        assert_eq!(row_hash(&[1.0]), 0x4b72_477f_9c5c_2f98);
    }
}
