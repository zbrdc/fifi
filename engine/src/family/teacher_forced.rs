//! Teacher-forced scoring of a fixed token stream, shared by the quality legs of every family.
//!
//! A leg prefills the tokens before each window's scored region, feeds each true token, and reads
//! the full logits row of the next position. A row is narrowed to the sampler vocabulary and
//! scored in f64: the true-token log-probability, the greedy argmax (ties to the lower id) and the
//! [`TOP_ROWS`] largest entries go to a per-window KVQ1 sidecar. When a reference run's sidecars
//! are named, a sidecar also holds the divergence of the reference distribution from its own over
//! the reference's stored top rows (no bound on the whole-vocabulary KL, the terms outside being
//! signed) and the reference's mass outside them. `scripts/kld_vs_llamacpp/score.py` pairs the
//! sidecars of two runs.
//!
//! `Run::from_env` (CUDA builds, beside the legs) reads the stream and the windows from the
//! environment: `KVQ_IDS` and `KVQ_IDS_SHA` (the little-endian u32 id stream and its SHA-256),
//! `KVQ_LAYOUT` (the windows), `KVQ_WINDOWS` (`lo:hi`, a range of window indices), `KVQ_OUT`,
//! optionally `KVQ_REF`, and optionally `KVQ_WRITE_ROWS=1` to also emit full `LLR1` `wNN.rows`
//! float32 logit matrices alongside each `KVQ1` sidecar.

use crate::EngError;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
mod run;
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        unused_imports,
        reason = "Metal quality legs consume Run and score_windows"
    )
)]
pub(crate) use run::{Run, Window, score_windows};

/// Rows kept per position in the sidecar.
pub(crate) const TOP_ROWS: usize = 256;
/// Bytes of one position record: true id, log-probability of the true id, argmax id, the top
/// ids and their log-probabilities, the divergence over the reference's top rows, and the
/// reference's tail mass.
const RECORD_BYTES: usize = 4 + 4 + 4 + TOP_ROWS * 8 + 4 + 4;
/// Magic, window index, positions, top rows.
const HEADER_BYTES: usize = 16;
const MAGIC: &[u8; 4] = b"KVQ1";
/// LLR1 header: magic `LLR1`, u32 rows, u32 vocab width, u32 0.
const ROWS_HEADER_BYTES: usize = 16;
const ROWS_MAGIC: &[u8; 4] = b"LLR1";

fn bad(text: impl std::fmt::Display) -> EngError {
    EngError::BadRequest(format!("teacher-forced scoring: {text}"))
}

#[cfg_attr(
    not(any(
        test,
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
pub(crate) fn parse_write_rows_flag(raw: Option<&str>) -> Result<bool, EngError> {
    match raw {
        None | Some("") | Some("0") => Ok(false),
        Some(v) if v.eq_ignore_ascii_case("false") => Ok(false),
        Some("1") => Ok(true),
        Some(v) if v.eq_ignore_ascii_case("true") => Ok(true),
        Some(other) => Err(bad(format!(
            "KVQ_WRITE_ROWS must be 0/1/false/true, got {other:?}"
        ))),
    }
}

/// Parses optional `KVQ_BOS`: unset/empty uses the model's metadata (`None`); `none`/`off`/`false`
/// disables BOS prepending (`Some(None)`); a decimal u32 forces that token id (`Some(Some(id))`).
#[cfg_attr(
    not(any(
        test,
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
pub(crate) fn parse_bos_override(raw: Option<&str>) -> Result<Option<Option<u32>>, EngError> {
    match raw {
        None | Some("") => Ok(None),
        Some(v)
            if v.eq_ignore_ascii_case("none")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false") =>
        {
            Ok(Some(None))
        }
        Some(v) => v.parse::<u32>().map(|id| Some(Some(id))).map_err(|_| {
            bad(format!(
                "KVQ_BOS must be none/off/false or a u32 id, got {v:?}"
            ))
        }),
    }
}

/// Returns the BOS token to prepend at position 0 of a window whose first stream token is
/// `window_first`, suppressing a duplicate BOS if the window already starts with it.
#[cfg_attr(
    not(any(
        test,
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
pub(crate) fn window_prefill_bos(bos: Option<u32>, window_first: u32) -> Option<u32> {
    bos.filter(|&id| id != window_first)
}

/// Streams full float32 logit rows to an atomic `LLR1` `wNN.rows` file compatible with
/// `scripts/kld_vs_llamacpp/scorecard.py` and `build_ref_sidecar.py`.
struct RowsWriter {
    window: usize,
    positions: usize,
    written: usize,
    width: Option<usize>,
    path: PathBuf,
    tmp_path: PathBuf,
    tmp_created: bool,
    buf: Vec<u8>,
    writer: Option<BufWriter<File>>,
}

impl RowsWriter {
    fn new(window: usize, positions: usize, path: PathBuf) -> Self {
        let mut tmp_name = path.as_os_str().to_os_string();
        tmp_name.push(".tmp");
        let tmp_path = PathBuf::from(tmp_name);
        Self {
            window,
            positions,
            written: 0,
            width: None,
            path,
            tmp_path,
            tmp_created: false,
            buf: Vec::new(),
            writer: None,
        }
    }

    fn push(&mut self, row: &[f32]) -> Result<(), EngError> {
        let w = self.window;
        if row.is_empty() {
            return Err(bad(format!("window {w}: empty logits row for LLR1")));
        }
        match self.width {
            Some(expected) if expected != row.len() => {
                return Err(bad(format!(
                    "window {w}: LLR1 row width changed from {expected} to {}",
                    row.len()
                )));
            }
            Some(_) => {}
            None => {
                let positions_u32 = u32::try_from(self.positions)
                    .map_err(|_| bad(format!("window {w}: LLR1 row count overflows u32")))?;
                let width_u32 = u32::try_from(row.len())
                    .map_err(|_| bad(format!("window {w}: LLR1 width overflows u32")))?;
                if let Some(parent) = self.path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| bad(format!("window {w}: LLR1 dir: {e}")))?;
                }
                let file = File::create(&self.tmp_path)
                    .map_err(|e| bad(format!("window {w}: create LLR1: {e}")))?;
                self.tmp_created = true;
                let mut writer = BufWriter::new(file);
                writer
                    .write_all(ROWS_MAGIC)
                    .and_then(|()| writer.write_all(&positions_u32.to_le_bytes()))
                    .and_then(|()| writer.write_all(&width_u32.to_le_bytes()))
                    .and_then(|()| writer.write_all(&0u32.to_le_bytes()))
                    .map_err(|e| bad(format!("window {w}: write LLR1 header: {e}")))?;
                self.width = Some(row.len());
                self.buf.reserve(row.len() * 4);
                self.writer = Some(writer);
            }
        }
        let writer = self.writer.as_mut().expect("LLR1 writer initialized");
        self.buf.clear();
        for &v in row {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        writer
            .write_all(&self.buf)
            .map_err(|e| bad(format!("window {w}: write LLR1 row: {e}")))?;
        self.written += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<(), EngError> {
        let w = self.window;
        if self.written != self.positions {
            return Err(bad(format!(
                "window {w}: LLR1 wrote {} of {} rows",
                self.written, self.positions
            )));
        }
        if let Some(mut writer) = self.writer.take() {
            writer
                .flush()
                .map_err(|e| bad(format!("window {w}: flush LLR1: {e}")))?;
            drop(writer);
            std::fs::rename(&self.tmp_path, &self.path)
                .map_err(|e| bad(format!("window {w}: rename LLR1: {e}")))?;
            self.tmp_created = false;
        }
        Ok(())
    }
}

impl Drop for RowsWriter {
    fn drop(&mut self) {
        let _ = self.writer.take();
        if self.tmp_created {
            let _ = std::fs::remove_file(&self.tmp_path);
            self.tmp_created = false;
        }
    }
}

/// `ln(sum(exp(row)))` in f64, stable at the max. An all-NaN or empty row
/// is a caller bug the runner rejects; this returns -inf / NaN faithfully.
pub(crate) fn log_sum_exp(row: &[f32]) -> f64 {
    let max = row
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    if row.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if !max.is_finite() {
        return f64::from(max);
    }
    let max = f64::from(max);
    max + row
        .iter()
        .map(|&v| (f64::from(v) - max).exp())
        .sum::<f64>()
        .ln()
}

/// The log-probability of `true_id` under the row: `logit - lse`. A `true_id`
/// outside the row is a layout bug, refused loudly.
pub(crate) fn logprob_true(row: &[f32], true_id: u32) -> Result<f64, &'static str> {
    let logit = f64::from(
        row.get(true_id as usize)
            .copied()
            .ok_or("the true token id is outside the logits row")?,
    );
    Ok(logit - log_sum_exp(row))
}

/// The greedy argmax, ties to the lower id, NaN never ranks. An empty row or
/// an all-NaN row is refused (the runner treats it as a device failure).
pub(crate) fn argmax_low_id(row: &[f32]) -> Result<u32, &'static str> {
    let mut best: Option<(u32, f32)> = None;
    for (id, &v) in row.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        match best {
            Some((_, b)) if v <= b => {}
            _ => best = Some((id as u32, v)),
        }
    }
    best.map(|(id, _)| id)
        .ok_or("no finite entry in the logits row")
}

/// The `TOP_ROWS` largest entries of `row`, as ids (ties to the lower id) and their
/// log-probabilities under `lse`.
fn top_rows(row: &[f32], lse: f64) -> (Vec<u32>, Vec<f32>) {
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    let by_value = |a: &u32, b: &u32| {
        row[*b as usize]
            .total_cmp(&row[*a as usize])
            .then_with(|| a.cmp(b))
    };
    order.select_nth_unstable_by(TOP_ROWS, by_value);
    order.truncate(TOP_ROWS);
    order.sort_by(by_value);
    let logprobs = order
        .iter()
        .map(|&i| (f64::from(row[i as usize]) - lse) as f32)
        .collect();
    (order, logprobs)
}

/// The sidecar of one window, filled one scored position at a time.
pub(crate) struct Sidecar {
    window: usize,
    positions: usize,
    scored: usize,
    reference: Option<Vec<u8>>,
    bytes: Vec<u8>,
    rows_writer: Option<RowsWriter>,
    started: Instant,
}

impl Sidecar {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(window: usize, positions: usize, reference: Option<Vec<u8>>) -> Result<Self, EngError> {
        Self::with_rows(window, positions, reference, None)
    }

    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    fn with_rows(
        window: usize,
        positions: usize,
        reference: Option<Vec<u8>>,
        rows_path: Option<PathBuf>,
    ) -> Result<Self, EngError> {
        let length = HEADER_BYTES + positions * RECORD_BYTES;
        let mut bytes = Vec::with_capacity(length);
        bytes.extend_from_slice(MAGIC);
        for word in [window, positions, TOP_ROWS] {
            bytes.extend_from_slice(&(word as u32).to_le_bytes());
        }
        if let Some(reference) = &reference
            && (reference.len() != length || reference[..HEADER_BYTES] != bytes[..])
        {
            return Err(bad(format!(
                "window {window}: the reference sidecar is not one of {positions} positions"
            )));
        }
        let rows_writer = rows_path.map(|path| RowsWriter::new(window, positions, path));
        Ok(Self {
            window,
            positions,
            scored: 0,
            reference,
            bytes,
            rows_writer,
            started: Instant::now(),
        })
    }

    /// Scores the next position from its logits `row`, narrowed to the sampler vocabulary, and
    /// the true id that follows.
    pub(crate) fn push(&mut self, row: &[f32], true_id: u32) -> Result<(), EngError> {
        let (w, index) = (self.window, self.scored);
        if index == self.positions {
            return Err(bad(format!("window {w}: more rows than scored positions")));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(bad(format!(
                "window {w} position {index}: a non-finite logit"
            )));
        }
        let lse = log_sum_exp(row);
        let true_logprob = logprob_true(row, true_id).map_err(bad)? as f32;
        let argmax = argmax_low_id(row).map_err(bad)?;
        let (top_ids, top_logprobs) = top_rows(row, lse);
        let (divergence, tail) = match &self.reference {
            Some(bytes) => {
                let at = HEADER_BYTES + index * RECORD_BYTES;
                let record = &bytes[at..at + RECORD_BYTES];
                let word = |i: usize| <[u8; 4]>::try_from(&record[4 * i..4 * i + 4]).unwrap();
                if u32::from_le_bytes(word(0)) != true_id {
                    return Err(bad(format!(
                        "window {w} position {index}: the reference scored another id"
                    )));
                }
                let (mut kl, mut mass) = (0f64, 0f64);
                for i in 0..TOP_ROWS {
                    let id = u32::from_le_bytes(word(3 + i)) as usize;
                    let lp = f64::from(f32::from_le_bytes(word(3 + TOP_ROWS + i)));
                    let p_ref = lp.exp();
                    let q_lp = f64::from(*row.get(id).ok_or_else(|| {
                        bad(format!("window {w}: a reference id is outside the row"))
                    })?) - lse;
                    kl += p_ref * (lp - q_lp);
                    mass += p_ref;
                }
                (kl as f32, (1.0 - mass) as f32)
            }
            None => (0.0, 0.0),
        };
        if let Some(writer) = &mut self.rows_writer {
            writer.push(row)?;
        }
        let out = &mut self.bytes;
        out.extend_from_slice(&true_id.to_le_bytes());
        out.extend_from_slice(&true_logprob.to_le_bytes());
        out.extend_from_slice(&argmax.to_le_bytes());
        top_ids
            .iter()
            .for_each(|id| out.extend_from_slice(&id.to_le_bytes()));
        top_logprobs
            .iter()
            .for_each(|lp| out.extend_from_slice(&lp.to_le_bytes()));
        out.extend_from_slice(&divergence.to_le_bytes());
        out.extend_from_slice(&tail.to_le_bytes());
        self.scored += 1;
        if index % 256 == 0 {
            println!(
                "kvq window {w} scored {index}/{} [{:.0}s]",
                self.positions,
                self.started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    fn finish(self) -> Result<Vec<u8>, EngError> {
        if self.scored != self.positions {
            return Err(bad(format!(
                "window {}: {} of {} positions scored",
                self.window, self.scored, self.positions
            )));
        }
        if let Some(writer) = self.rows_writer {
            writer.finish()?;
        }
        println!(
            "kvq window {} done [{:.0}s]",
            self.window,
            self.started.elapsed().as_secs_f64()
        );
        Ok(self.bytes)
    }
}

#[cfg(test)]
mod tests;
