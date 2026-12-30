//! Serial-versus-window parity over any [`DeviceStep`], for every family the shared stepper serves.
//! One teacher-forced token stream runs once in one-row steps (the served decode). It also runs
//! once in windows of K rows for each K under test (the trunk pass a pooled window takes). Hashing
//! every position's logits row keeps the receipt cited by an identity ledger row small. Another
//! engine's rows on the same ids compare by hash or by the rows a caller saves.
//!
//! A family's device test supplies a closure that opens a fresh step. It also supplies a closure
//! that feeds a window and returns each row's logits. A step without a multi-row path passes
//! [`serial_rows`]. The sweep records where the routed experts ran and the MoE evict counters
//! after every arm, and judges nothing.
//!
//! The pooled arm ([`pooled`]) sets a step's pooled decode window (several sessions, one token
//! each) beside each session's one-row decodes. This covers every family whose step takes a pooled
//! decode window.
#![cfg(all(test, feature = "native-cuda"))]

use crate::EngError;
use crate::family::sampler::{Sampler, SamplingParams};
use crate::family::step::moe;
use crate::family::step::pooled_host::PooledDeviceStep;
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

/// The MoE evict counters after an arm for a step that keeps a store.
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
    /// With `FIFI_WINDOW_PARITY_REPLAY` set, records whether rerunning the stream on the same step
    /// after `reset` (`warm`) matched the first pass's bits. Also records whether rerunning
    /// after `put_back` of a snapshot taken at a window boundary (`reuse`) matched. Both hold
    /// `None` without the variable. `reuse` also holds `None` for a stream shorter
    /// than two windows.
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

/// The sweep's stream for the GGUF at `gguf`. With `FIFI_WINDOW_PARITY_PROMPT` set, tokenizes
/// that text with the file's own tokenizer (natural text, like a session). Returns the first
/// `count` ids below `vocab`. Otherwise returns [`hashed_ids`] of seed 16.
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

/// One arm: runs the stream `ids` in windows of `k` on `step`, each through `rows_of`. Takes the
/// routed dispatch notes the thread recorded before and after. With `FIFI_WINDOW_PARITY_REPLAY`
/// set, the arm reruns the stream twice on the same step. First, it reruns after `put_back` of the
/// snapshot a `keep` took at a window boundary near the middle of the stream (`reuse`). Second, it
/// reruns after a `reset` (`warm`). It records whether each rerun gave the first pass's bits.
pub(crate) fn arm<S: DeviceStep>(
    step: &mut S,
    rows_of: &mut impl FnMut(&mut S, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
    k: usize,
) -> Result<(WindowArm, Vec<Vec<f32>>), EngError> {
    let replay = std::env::var_os("FIFI_WINDOW_PARITY_REPLAY").is_some();
    arm_replaying(step, rows_of, ids, k, replay)
}

/// One arm whose first `start` ids take one-row steps on `step`. Its windows of `k` start at
/// `start`, setting a window's own numerics apart from earlier window state. Returns the rows from
/// `start`. Note that `start` must leave at least one row.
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
    let dispatches = dispatch_records();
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
/// `rows_of`. Compares every K's rows with the K = 1 arm's. Returns the report and the rows per
/// arm, in the order of `ks`. The slice `ks` starts with 1, the reference arm, and holds no 0.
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

/// The dispatch notes this thread recorded since the last take, each once.
fn dispatch_records() -> Vec<DispatchRecord> {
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
    dispatches
}

/// One pooled decode window configuration: the sessions `sessions` (indexes into the report's
/// streams) stepped together, one token each, for every window.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PooledArm {
    pub sessions: Vec<usize>,
    pub seconds: f64,
    /// Per window, per session of `sessions` in order: the FNV-1a of its logits row.
    pub row_hashes: Vec<Vec<u64>>,
    /// Per session: how its window rows differ from its one-row decodes' rows at the same
    /// positions. Holds `None` where the window kept the bits. `positions` and `greedy_flips` are
    /// window indexes.
    pub differences: Vec<Option<RowDifference>>,
    /// Per session: whether its part's prefix rows, fed one at a time, kept the reference's.
    pub prefix_equal: Vec<bool>,
    pub dispatches: Vec<DispatchRecord>,
    pub evict: Option<EvictRecord>,
}

/// The pooled decode window over several sessions, beside each session's one-row decodes.
#[derive(Debug, Serialize)]
pub(crate) struct PooledParityReport {
    pub operation: &'static str,
    /// Sessions, each with its own stream.
    pub sessions: usize,
    /// Rows each part takes one at a time before its first window.
    pub prefix: usize,
    pub windows: usize,
    pub vocab: usize,
    /// Per session: whether its stream fed again on another part gave the reference rows' bits.
    pub parts_repeat_equal: Vec<bool>,
    /// Per session, per window: the FNV-1a of its one-row decode's row.
    pub reference_hashes: Vec<Vec<u64>>,
    pub arms: Vec<PooledArm>,
    /// Whether the first arm, run again after the others on the same step, gave its rows' bits.
    pub repeat_equal: bool,
}

impl PooledParityReport {
    pub(crate) fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("the report serializes")
    }

    /// Per window: whether every arm holding `session` gave its row the same bits. A session
    /// no arm holds reads `false` in every window.
    pub(crate) fn rows_stable_across_arms(&self, session: usize) -> Vec<bool> {
        (0..self.windows)
            .map(|w| {
                let mut hashes = self.arms.iter().filter_map(|arm| {
                    arm.sessions
                        .iter()
                        .position(|&s| s == session)
                        .map(|at| arm.row_hashes[w][at])
                });
                hashes
                    .next()
                    .is_some_and(|first| hashes.all(|hash| hash == first))
            })
            .collect()
    }
}

/// Feeds `ids` to a new part of `step`, one row at a time from position 0 through `feed`.
fn fed<D: PooledDeviceStep>(
    step: &mut D,
    feed: &mut impl FnMut(&mut D, &mut D::Part, &[u32], usize) -> Result<WindowRows, EngError>,
    ids: &[u32],
) -> Result<WindowRows, EngError> {
    let mut part = step.new_part(ids.len())?;
    feed(step, &mut part, ids, 0)
}

/// Whether `arm` steps two or more distinct sessions of `sessions` streams.
fn well_formed(arm: &[usize], sessions: usize) -> bool {
    arm.len() >= 2
        && arm
            .iter()
            .enumerate()
            .all(|(i, &s)| s < sessions && !arm[..i].contains(&s))
}

/// Refuses a step that takes no pooled decode window.
fn require_window<D: PooledDeviceStep>(step: &D) -> Result<(), EngError> {
    if step.batched() {
        return Ok(());
    }
    Err(EngError::Backend {
        operation: "pooled window parity",
        message: format!("{} takes no pooled decode window", D::LABEL),
    })
}

/// The pooled decode window beside the served decode on one step, for any [`PooledDeviceStep`]
/// that takes one. `streams` is one teacher-forced stream per session. The reference feeds each
/// stream's first `prefix + windows` ids to a part of its own, one row at a time through `feed`
/// (the served decode). It then feeds those same ids to another part. `parts_repeat_equal` says
/// whether the second part gave the first's bits. Each arm feeds the prefix of each session to a
/// new part the same way. It then steps the parts together, one token each, for `windows` windows
/// through the step's pooled window. `window_rows_of` returns the rows a window left, one per
/// part in order. Each session's window rows compare with its reference rows at the same
/// positions. The first arm runs once more after the others. Records results and judges nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pooled<D: PooledDeviceStep>(
    step: &mut D,
    feed: &mut impl FnMut(&mut D, &mut D::Part, &[u32], usize) -> Result<WindowRows, EngError>,
    window_rows_of: &mut impl FnMut(&D, usize) -> Result<WindowRows, EngError>,
    streams: &[Vec<u32>],
    prefix: usize,
    windows: usize,
    arms: &[Vec<usize>],
    sampler_vocab: usize,
) -> Result<PooledParityReport, EngError> {
    let rows = prefix
        .checked_add(windows)
        .filter(|_| prefix > 0 && windows > 0)
        .ok_or_else(|| {
            EngError::BadRequest("the pooled window parity needs a prefix and windows".to_owned())
        })?;
    if arms.is_empty() || arms.iter().any(|arm| !well_formed(arm, streams.len())) {
        return Err(EngError::BadRequest(
            "every pooled window parity arm names two or more distinct sessions of the streams"
                .to_owned(),
        ));
    }
    if streams.iter().any(|stream| stream.len() < rows) {
        return Err(EngError::BadRequest(format!(
            "every pooled window parity stream holds at least {rows} ids"
        )));
    }
    require_window(step)?;

    let mut reference = Vec::with_capacity(streams.len());
    let mut parts_repeat_equal = Vec::with_capacity(streams.len());
    for stream in streams {
        let first = fed(step, feed, &stream[..rows])?;
        let second = fed(step, feed, &stream[..rows])?;
        parts_repeat_equal.push(same_bits(&second, &first));
        reference.push(first);
    }

    let mut runs = Vec::with_capacity(arms.len() + 1);
    for sessions in arms.iter().chain(arms.first()) {
        runs.push(pooled_arm(
            step,
            feed,
            window_rows_of,
            streams,
            &reference,
            sessions,
            prefix,
            windows,
            sampler_vocab,
        )?);
    }
    let repeated = runs.pop().expect("the first arm ran again");
    let repeat_equal = runs[0]
        .1
        .iter()
        .zip(&repeated.1)
        .all(|(first, again)| same_bits(first, again));
    let reference_hashes = reference
        .iter()
        .map(|rows| rows[prefix..].iter().map(|row| row_hash(row)).collect())
        .collect();
    let vocab = reference[0][0].len();
    Ok(PooledParityReport {
        operation: D::OPERATION,
        sessions: streams.len(),
        prefix,
        windows,
        vocab,
        parts_repeat_equal,
        reference_hashes,
        arms: runs.into_iter().map(|(arm, _)| arm).collect(),
        repeat_equal,
    })
}

/// One arm: `sessions` through `windows` pooled windows, each session's rows against its
/// reference. Returns the arm and, per session, its window rows.
#[allow(clippy::too_many_arguments)]
fn pooled_arm<D: PooledDeviceStep>(
    step: &mut D,
    feed: &mut impl FnMut(&mut D, &mut D::Part, &[u32], usize) -> Result<WindowRows, EngError>,
    window_rows_of: &mut impl FnMut(&D, usize) -> Result<WindowRows, EngError>,
    streams: &[Vec<u32>],
    reference: &[WindowRows],
    sessions: &[usize],
    prefix: usize,
    windows: usize,
    sampler_vocab: usize,
) -> Result<(PooledArm, Vec<WindowRows>), EngError> {
    require_window(step)?;
    let mut parts = Vec::with_capacity(sessions.len());
    let mut prefix_equal = Vec::with_capacity(sessions.len());
    for &session in sessions {
        let mut part = step.new_part(prefix + windows)?;
        let rows = feed(step, &mut part, &streams[session][..prefix], 0)?;
        prefix_equal.push(same_bits(&rows, &reference[session][..prefix]));
        parts.push(part);
    }
    let greedy = Sampler::new(SamplingParams::greedy(), 0);
    let samplers: Vec<&Sampler> = (0..sessions.len()).map(|_| &greedy).collect();
    moe::take_dispatch_notes();
    let started = std::time::Instant::now();
    let mut per_session: Vec<WindowRows> = vec![Vec::with_capacity(windows); sessions.len()];
    for w in 0..windows {
        let tokens: Vec<u32> = sessions
            .iter()
            .map(|&session| streams[session][prefix + w])
            .collect();
        let mut window: Vec<&mut D::Part> = parts.iter_mut().collect();
        step.step_parts_drawn(&mut window, &tokens, &samplers, sampler_vocab)?;
        let rows = window_rows_of(step, sessions.len())?;
        if rows.len() != sessions.len() {
            return Err(EngError::Backend {
                operation: "pooled window parity",
                message: format!(
                    "a window of {} parts left {} rows",
                    sessions.len(),
                    rows.len()
                ),
            });
        }
        for (into, row) in per_session.iter_mut().zip(rows) {
            into.push(row);
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let dispatches = dispatch_records();
    let differences = per_session
        .iter()
        .zip(sessions)
        .map(|(rows, &session)| differing(rows, &reference[session][prefix..]))
        .collect();
    let row_hashes = (0..windows)
        .map(|w| per_session.iter().map(|rows| row_hash(&rows[w])).collect())
        .collect();
    Ok((
        PooledArm {
            sessions: sessions.to_vec(),
            seconds,
            row_hashes,
            differences,
            prefix_equal,
            dispatches,
            evict: evict_record(step),
        },
        per_session,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_disk::RecurrenceDescriptor;
    use crate::family::session::Kept;
    use crate::family::step::snapshot::SnapshotShape;

    /// A step whose row at `pos` is 1 at `token` and `pos / 8` elsewhere, over 16 ids. After
    /// `reset` the zero of position 0 comes back as `-0.0`: the same float, other bits. Its
    /// pooled window gives every part its one-row row, plus `mate_drift` from four parts on.
    struct FakeStep {
        drift: f32,
        drift_from: usize,
        flip_at: Option<usize>,
        negated_zeros: bool,
        mate_drift: f32,
        batched: bool,
        last_window: std::cell::RefCell<Vec<Vec<f32>>>,
    }

    impl FakeStep {
        fn new(drift: f32, drift_from: usize, flip_at: Option<usize>) -> Self {
            Self::pooled(0.0, true).with_drift(drift, drift_from, flip_at)
        }

        fn pooled(mate_drift: f32, batched: bool) -> Self {
            Self {
                drift: 0.0,
                drift_from: usize::MAX,
                flip_at: None,
                negated_zeros: false,
                mate_drift,
                batched,
                last_window: std::cell::RefCell::new(Vec::new()),
            }
        }

        fn with_drift(mut self, drift: f32, drift_from: usize, flip_at: Option<usize>) -> Self {
            self.drift = drift;
            self.drift_from = drift_from;
            self.flip_at = flip_at;
            self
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

    /// A part of the fake's pooled window: where its stream stands.
    struct FakePart {
        fed: usize,
        failed: bool,
    }

    impl PooledDeviceStep for FakeStep {
        type Part = FakePart;
        type PrefixPath = ();
        const LABEL: &'static str = "fake";

        fn prefix_path(&self) {}

        fn context_cells(&self) -> usize {
            64
        }

        fn ceiling_cells(&self) -> usize {
            64
        }

        fn vocab_rows(&self) -> usize {
            16
        }

        fn new_part(&mut self, _cells: usize) -> Result<FakePart, EngError> {
            Ok(FakePart {
                fed: 0,
                failed: false,
            })
        }

        fn swap_part(&mut self, _part: &mut FakePart) {}

        fn grow_part(&mut self, _part: &mut FakePart, _cells: usize) -> Result<(), EngError> {
            Ok(())
        }

        fn part_cells(_part: &FakePart) -> usize {
            64
        }

        fn part_fed(part: &FakePart) -> usize {
            part.fed
        }

        fn part_cursor_mut(part: &mut FakePart) -> (&mut usize, &mut bool) {
            (&mut part.fed, &mut part.failed)
        }

        fn part_bytes_at(&self, _cells: usize) -> u64 {
            0
        }

        fn free_device_bytes(&self) -> Option<u64> {
            None
        }

        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn snapshot_shape(&self) -> SnapshotShape {
            SnapshotShape {
                recurrent_kind: None,
                ring: None,
                record: None,
                extra_fixed: None,
                visits: Vec::new(),
                visit_transforms: Vec::new(),
                position_encoding: None,
                recurrence: RecurrenceDescriptor::stock(),
            }
        }

        fn snapshot_bytes(&self, _fed: usize) -> Result<usize, EngError> {
            Ok(0)
        }

        fn batched(&self) -> bool {
            self.batched
        }

        fn step_parts_drawn(
            &mut self,
            parts: &mut [&mut FakePart],
            tokens: &[u32],
            _samplers: &[&Sampler],
            _sampler_vocab: usize,
        ) -> Result<Vec<u32>, EngError> {
            let drift = if parts.len() >= 4 {
                self.mate_drift
            } else {
                0.0
            };
            let mut rows = Vec::with_capacity(parts.len());
            for (part, &token) in parts.iter_mut().zip(tokens) {
                let mut row = self.logits(token, part.fed)?;
                row[1] += drift;
                part.fed += 1;
                rows.push(row);
            }
            *self.last_window.borrow_mut() = rows;
            Ok(tokens.to_vec())
        }
    }

    /// The rows of `ids` one at a time, the part's cursor left where the served decode leaves it.
    fn fake_feed(
        step: &mut FakeStep,
        part: &mut FakePart,
        ids: &[u32],
        pos: usize,
    ) -> Result<WindowRows, EngError> {
        let rows = serial_rows(step, ids, pos)?;
        part.fed = pos + ids.len();
        Ok(rows)
    }

    fn fake_window_rows(step: &FakeStep, count: usize) -> Result<WindowRows, EngError> {
        let rows = step.last_window.borrow().clone();
        if rows.len() != count {
            return Err(EngError::BadRequest(format!(
                "the fake left {} rows, not {count}",
                rows.len()
            )));
        }
        Ok(rows)
    }

    fn pooled_fake(
        mate_drift: f32,
        batched: bool,
        arms: &[Vec<usize>],
    ) -> Result<PooledParityReport, EngError> {
        let streams: Vec<Vec<u32>> = (0..8).map(|s| hashed_ids(8, 16, s as u32 + 1)).collect();
        let mut step = FakeStep::pooled(mate_drift, batched);
        pooled(
            &mut step,
            &mut fake_feed,
            &mut fake_window_rows,
            &streams,
            4,
            4,
            arms,
            16,
        )
    }

    #[test]
    fn a_pooled_window_without_a_mate_effect_keeps_every_parts_bits() {
        let report =
            pooled_fake(0.0, true, &[vec![0, 1], vec![0, 1, 2, 3], (0..8).collect()]).unwrap();
        assert_eq!(report.arms.len(), 3);
        assert_eq!(
            (report.sessions, report.prefix, report.windows, report.vocab),
            (8, 4, 4, 16)
        );
        for arm in &report.arms {
            assert!(arm.differences.iter().all(Option::is_none));
            assert!(arm.prefix_equal.iter().all(|&equal| equal));
            assert_eq!(arm.row_hashes.len(), 4);
            assert_eq!(arm.differences.len(), arm.sessions.len());
        }
        assert!(report.parts_repeat_equal.iter().all(|&equal| equal));
        assert!(report.repeat_equal);
        assert_eq!(report.rows_stable_across_arms(0), vec![true; 4]);
        assert_eq!(report.rows_stable_across_arms(7), vec![true; 4]);
        // Every arm's window rows are the reference rows at the same positions.
        for arm in &report.arms {
            for (w, window) in arm.row_hashes.iter().enumerate() {
                for (hash, &session) in window.iter().zip(&arm.sessions) {
                    assert_eq!(*hash, report.reference_hashes[session][w]);
                }
            }
        }
    }

    #[test]
    fn a_mate_effect_shows_in_the_wide_arms_and_in_the_rows_across_arms() {
        let report =
            pooled_fake(0.5, true, &[vec![0, 1], vec![0, 1, 2, 3], (0..8).collect()]).unwrap();
        assert!(report.arms[0].differences.iter().all(Option::is_none));
        for arm in &report.arms[1..] {
            for difference in &arm.differences {
                let difference = difference.as_ref().expect("the wide window differs");
                assert_eq!(difference.positions, vec![0, 1, 2, 3]);
                assert_eq!(difference.max_abs, 0.5);
                assert!(difference.greedy_flips.is_empty());
            }
        }
        assert_eq!(report.rows_stable_across_arms(0), vec![false; 4]);
        assert_eq!(report.rows_stable_across_arms(1), vec![false; 4]);
        assert!(report.parts_repeat_equal.iter().all(|&equal| equal));
        assert!(report.repeat_equal);
    }

    #[test]
    fn pooled_refuses_malformed_arms_short_streams_and_a_step_without_a_window() {
        for arms in [
            vec![vec![0]],
            vec![vec![0, 0]],
            vec![vec![0, 8]],
            vec![vec![0, 1], vec![1, 1]],
            vec![],
        ] {
            assert!(pooled_fake(0.0, true, &arms).is_err(), "{arms:?}");
        }
        let streams = [vec![1, 2, 3], hashed_ids(8, 16, 2)];
        let mut step = FakeStep::pooled(0.0, true);
        assert!(
            pooled(
                &mut step,
                &mut fake_feed,
                &mut fake_window_rows,
                &streams,
                4,
                4,
                &[vec![0, 1]],
                16
            )
            .is_err()
        );
        let streams: Vec<Vec<u32>> = (0..2).map(|s| hashed_ids(8, 16, s as u32 + 1)).collect();
        let mut step = FakeStep::pooled(0.0, false);
        let refused = pooled(
            &mut step,
            &mut fake_feed,
            &mut fake_window_rows,
            &streams,
            4,
            4,
            &[vec![0, 1]],
            16,
        )
        .unwrap_err();
        assert!(
            refused.describe().contains("takes no pooled decode window"),
            "{}",
            refused.describe()
        );
        // A window that leaves fewer rows than parts is refused.
        let streams: Vec<Vec<u32>> = (0..2).map(|s| hashed_ids(8, 16, s as u32 + 1)).collect();
        let mut step = FakeStep::pooled(0.0, true);
        let mut short = |_: &FakeStep, count: usize| -> Result<WindowRows, EngError> {
            Ok(vec![vec![0.0; 16]; count - 1])
        };
        let refused = pooled(
            &mut step,
            &mut fake_feed,
            &mut short,
            &streams,
            4,
            4,
            &[vec![0, 1]],
            16,
        )
        .unwrap_err();
        assert!(
            refused
                .describe()
                .contains("a window of 2 parts left 1 rows"),
            "{}",
            refused.describe()
        );
    }
}
