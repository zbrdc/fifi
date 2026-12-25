//! Resident tail reductions on Metal (`argmax`, `logit_mask`, `shortlist_stage1_f32` /
//! `shortlist_stage2_f32`, `shortlist_mass_f32`, and `row_score_batch_f32`). `argmax` (8 B),
//! `shortlist` (176 B), and `row_score_batch` (60 B) match CUDA binary layouts. `shortlist_mass`
//! emits 8 `(f32 hi, f32 lo)` double-single partials (64 B, widened to `f64` by `decode_mass_ds`)
//! rather than CUDA's `f64[8]`.

use crate::EngError;
use crate::family::scoring::{CompactRow, TopLogprob};

use super::super::context::Grid;
use super::super::frame::Frame;
use super::super::{DeviceBuffer, DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/tail_reduce.metal");

pub(crate) const SHORTLIST_K: usize = 20;
pub(crate) const SHORTLIST_RESULT_BYTES: usize = 176;
pub(crate) const SHORTLIST_GROUPS: usize = 64;
pub(crate) const SHORTLIST_PARTS_BYTES: usize = SHORTLIST_GROUPS * SHORTLIST_RESULT_BYTES;
pub(crate) const MASS_PARTS: usize = 8;
pub(crate) const MASS_BYTES: usize = MASS_PARTS * 8;
pub(crate) const ARGMAX_GROUPS: usize = 64;
pub(crate) const ARGMAX_PARTS_BYTES: usize = ARGMAX_GROUPS * 16;
pub(crate) const ARGMAX_RESULT_BYTES: usize = 8;
pub(crate) const ROW_SCORE_BYTES: usize = 60;

const ARGMAX_THREADS: usize = 256;
const SHORTLIST_STAGE1_THREADS: usize = 128;
const SCORE_THREADS: usize = 256;
const MASK_THREADS: usize = 256;
const MAX_VOCAB: usize = 1 << 30;
/// Cap on reusable batched-scoring logits scratch (`64 MiB`): allows `64` rows at `vocab=248,320`
/// (`60.625 MiB`), unlocking Metal `MMA64X64` (`48..` rows) on the quantized output head.
const BATCH_LOGITS_BUDGET_BYTES: usize = 64 * 1024 * 1024;

fn decode_argmax_pair(bytes: &[u8; ARGMAX_RESULT_BYTES], n: usize) -> Result<u32, EngError> {
    let id = u32::from_le_bytes(bytes[0..4].try_into().expect("id word"));
    let status = u32::from_le_bytes(bytes[4..8].try_into().expect("status word"));
    if status != 0 {
        return Err(EngError::ModelOutput(
            "metal argmax found a non-finite logit".to_owned(),
        ));
    }
    if id as usize >= n {
        return Err(EngError::Backend {
            operation: "metal_argmax",
            message: format!("metal argmax returned id {id} outside 0..{n}"),
        });
    }
    Ok(id)
}

fn decode_shortlist(
    bytes: &[u8; SHORTLIST_RESULT_BYTES],
    n: usize,
) -> Result<Vec<(u32, f32)>, EngError> {
    let bad = u32::from_le_bytes(bytes[160..164].try_into().expect("bad word"));
    if bad != 0 {
        return Err(EngError::ModelOutput(
            "metal shortlist found a non-finite logit".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(n.min(SHORTLIST_K));
    let mut ended = false;
    for entry in bytes[..n.min(SHORTLIST_K) * 8].as_chunks::<8>().0 {
        let logit = f32::from_le_bytes(entry[0..4].try_into().expect("logit word"));
        let id = u32::from_le_bytes(entry[4..8].try_into().expect("id word"));
        if id == u32::MAX {
            ended = true;
        } else if ended {
            return Err(EngError::Backend {
                operation: "metal_shortlist",
                message: "metal shortlist returned a candidate after an empty slot".to_owned(),
            });
        } else if id as usize >= n || !logit.is_finite() {
            return Err(EngError::Backend {
                operation: "metal_shortlist",
                message: format!("metal shortlist returned invalid entry ({id}, {logit})"),
            });
        } else {
            out.push((id, logit));
        }
    }
    Ok(out)
}

fn decode_mass_ds(bytes: &[u8; MASS_BYTES]) -> f64 {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|pair| {
            let hi = f32::from_le_bytes(pair[0..4].try_into().expect("hi"));
            let lo = f32::from_le_bytes(pair[4..8].try_into().expect("lo"));
            f64::from(hi) + f64::from(lo)
        })
        .sum()
}

fn decode_row_score(bytes: &[u8; ROW_SCORE_BYTES], n: usize) -> Result<CompactRow, EngError> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
    let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("float"));
    let status = word(56);
    if status != 0 {
        return Err(EngError::BadRequest(match status {
            1 => "metal row score found a NaN or positive-infinity logit".to_owned(),
            2 => "metal row score has fewer than two unmasked ids".to_owned(),
            3 => "metal row score selected token is outside the row".to_owned(),
            4 => "metal row score selected a masked token".to_owned(),
            other => format!("metal row score failed with status {other}"),
        }));
    }
    let top_len = word(52) as usize;
    if !(2..=n.min(5)).contains(&top_len) {
        return Err(EngError::BadRequest(
            "metal row score returned an invalid top count".to_owned(),
        ));
    }
    let argmax = word(0);
    let runner_up = word(4);
    let selected_logprob = float(40);
    let entropy = float(44);
    let margin = float(48);
    if argmax as usize >= n || runner_up as usize >= n || argmax == runner_up {
        return Err(EngError::BadRequest(
            "metal row score returned invalid ids".to_owned(),
        ));
    }
    if !selected_logprob.is_finite() || !entropy.is_finite() || !margin.is_finite() {
        return Err(EngError::BadRequest(
            "metal row score returned a non-finite summary".to_owned(),
        ));
    }
    let mut top = Vec::with_capacity(top_len);
    for idx in 0..top_len {
        let token = word(idx * 4);
        let logprob = float(20 + idx * 4);
        if token as usize >= n || !logprob.is_finite() {
            return Err(EngError::BadRequest(
                "metal row score returned an invalid top entry".to_owned(),
            ));
        }
        top.push(TopLogprob {
            token,
            logprob: f64::from(logprob),
        });
    }
    Ok(CompactRow {
        selected_logprob: f64::from(selected_logprob),
        entropy: f64::from(entropy),
        argmax,
        runner_up,
        margin: f64::from(margin),
        top,
    })
}

fn check_vocab(n: usize) -> Result<usize, EngError> {
    if !(1..=MAX_VOCAB).contains(&n) {
        return Err(EngError::BadRequest(format!(
            "metal tail reduction vocabulary must be in 1..={MAX_VOCAB}, got {n}"
        )));
    }
    n.checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("metal tail reduction byte size overflows".to_owned()))
}

fn check_disjoint(a: &DeviceRange<'_>, b: &DeviceRange<'_>, what: &str) -> Result<(), EngError> {
    if overlaps(a, b) {
        return Err(EngError::BadRequest(format!(
            "metal tail reduction {what} buffers must not overlap"
        )));
    }
    Ok(())
}

impl Frame {
    /// Applies packed `u32` grammar `bitmask` in place over the first `n` floats of
    /// `logits`. The function sets disallowed entries to `-INFINITY`, which poisons
    /// `argmax_f32` and `shortlist_f32`. Pass the bitmask directly to
    /// `shortlist_f32` / `shortlist_with_mass_f32` instead, or chain
    /// `logit_mask_f32` only into `row_score_batch_f32`.
    pub(crate) fn logit_mask_f32(
        &mut self,
        logits: DeviceRange<'_>,
        bitmask: DeviceRange<'_>,
        n: usize,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let logit_bytes = check_vocab(n)?;
        let mask_bytes = n.div_ceil(32) * 4;
        require_range(shared, "logits", &logits, logit_bytes, RANGE_ALIGN)?;
        require_range(shared, "bitmask", &bitmask, mask_bytes, RANGE_ALIGN)?;
        check_disjoint(&logits, &bitmask, "logits/bitmask")?;
        let kernel = shared.kernel("logit_mask_f32", SOURCE)?;
        let grid: Grid = [n.div_ceil(MASK_THREADS) * MASK_THREADS, 1, 1];
        self.encode(
            &kernel,
            &[logits.binding(), bitmask.binding()],
            &(n as u32).to_le_bytes(),
            grid,
            [MASK_THREADS, 1, 1],
            1,
        )
    }

    /// Two-stage lowest-id argmax over `n` finite logits, writing an 8-byte pair to `out`.
    pub(crate) fn argmax_f32(
        &mut self,
        logits: DeviceRange<'_>,
        parts: DeviceRange<'_>,
        out: DeviceRange<'_>,
        n: usize,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let logit_bytes = check_vocab(n)?;
        require_range(shared, "logits", &logits, logit_bytes, RANGE_ALIGN)?;
        require_range(
            shared,
            "argmax parts",
            &parts,
            ARGMAX_PARTS_BYTES,
            RANGE_ALIGN,
        )?;
        require_range(shared, "argmax out", &out, ARGMAX_RESULT_BYTES, RANGE_ALIGN)?;
        check_disjoint(&logits, &parts, "logits/parts")?;
        check_disjoint(&logits, &out, "logits/out")?;
        check_disjoint(&parts, &out, "parts/out")?;
        let k1 = shared.kernel("argmax_stage1_f32", SOURCE)?;
        let k2 = shared.kernel("argmax_stage2_f32", SOURCE)?;
        self.encode(
            &k1,
            &[logits.binding(), parts.binding()],
            &(n as u32).to_le_bytes(),
            [ARGMAX_GROUPS * ARGMAX_THREADS, 1, 1],
            [ARGMAX_THREADS, 1, 1],
            1,
        )?;
        self.encode(
            &k2,
            &[parts.binding(), out.binding()],
            &0u32.to_le_bytes(),
            [ARGMAX_GROUPS, 1, 1],
            [ARGMAX_GROUPS, 1, 1],
            1,
        )
    }

    /// Two-stage top-20 shortlist (unmasked or masked) writing a 176-byte record to `out`.
    pub(crate) fn shortlist_f32(
        &mut self,
        logits: DeviceRange<'_>,
        bitmask: DeviceRange<'_>,
        parts: DeviceRange<'_>,
        out: DeviceRange<'_>,
        n: usize,
        masked: bool,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let logit_bytes = check_vocab(n)?;
        require_range(shared, "logits", &logits, logit_bytes, RANGE_ALIGN)?;
        let need_mask = if masked { n.div_ceil(32) * 4 } else { 4 };
        require_range(shared, "bitmask", &bitmask, need_mask, RANGE_ALIGN)?;
        if masked {
            check_disjoint(&logits, &bitmask, "logits/bitmask")?;
            check_disjoint(&bitmask, &parts, "bitmask/parts")?;
            check_disjoint(&bitmask, &out, "bitmask/out")?;
        }
        require_range(
            shared,
            "shortlist parts",
            &parts,
            SHORTLIST_PARTS_BYTES,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "shortlist out",
            &out,
            SHORTLIST_RESULT_BYTES,
            RANGE_ALIGN,
        )?;
        check_disjoint(&logits, &parts, "logits/parts")?;
        check_disjoint(&logits, &out, "logits/out")?;
        check_disjoint(&parts, &out, "parts/out")?;
        let k1 = shared.kernel("shortlist_stage1_f32", SOURCE)?;
        let k2 = shared.kernel("shortlist_stage2_f32", SOURCE)?;
        let mut params = [0u8; 8];
        params[0..4].copy_from_slice(&(n as u32).to_le_bytes());
        params[4..8].copy_from_slice(&u32::from(masked).to_le_bytes());
        self.encode(
            &k1,
            &[logits.binding(), bitmask.binding(), parts.binding()],
            &params,
            [SHORTLIST_GROUPS * SHORTLIST_STAGE1_THREADS, 1, 1],
            [SHORTLIST_STAGE1_THREADS, 1, 1],
            1,
        )?;
        self.encode(
            &k2,
            &[parts.binding(), out.binding()],
            &0u32.to_le_bytes(),
            [SHORTLIST_GROUPS, 1, 1],
            [SHORTLIST_GROUPS, 1, 1],
            1,
        )
    }

    /// Eight double-single softmax-mass partials over `logits` relative to `shortlist`'s top logit.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Metal kernel buffer and scalar parameter list directly"
    )]
    pub(crate) fn shortlist_mass_f32(
        &mut self,
        logits: DeviceRange<'_>,
        bitmask: DeviceRange<'_>,
        shortlist: DeviceRange<'_>,
        out_parts: DeviceRange<'_>,
        n: usize,
        masked: bool,
        inv_temp: f32,
    ) -> Result<(), EngError> {
        if !inv_temp.is_finite() || inv_temp <= 0.0 {
            return Err(EngError::BadRequest(format!(
                "metal shortlist mass needs finite positive inv_temp, got {inv_temp}"
            )));
        }
        let shared = self.shared();
        let logit_bytes = check_vocab(n)?;
        require_range(shared, "logits", &logits, logit_bytes, RANGE_ALIGN)?;
        let need_mask = if masked { n.div_ceil(32) * 4 } else { 4 };
        require_range(shared, "bitmask", &bitmask, need_mask, RANGE_ALIGN)?;
        if masked {
            check_disjoint(&bitmask, &out_parts, "bitmask/mass_out")?;
        }
        require_range(
            shared,
            "shortlist out",
            &shortlist,
            SHORTLIST_RESULT_BYTES,
            RANGE_ALIGN,
        )?;
        require_range(shared, "mass out", &out_parts, MASS_BYTES, RANGE_ALIGN)?;
        check_disjoint(&logits, &out_parts, "logits/mass_out")?;
        check_disjoint(&shortlist, &out_parts, "shortlist/mass_out")?;
        let kernel = shared.kernel("shortlist_mass_f32", SOURCE)?;
        let mut params = [0u8; 12];
        params[0..4].copy_from_slice(&(n as u32).to_le_bytes());
        params[4..8].copy_from_slice(&u32::from(masked).to_le_bytes());
        params[8..12].copy_from_slice(&inv_temp.to_le_bytes());
        self.encode(
            &kernel,
            &[
                logits.binding(),
                bitmask.binding(),
                shortlist.binding(),
                out_parts.binding(),
            ],
            &params,
            [MASS_PARTS * ARGMAX_THREADS, 1, 1],
            [ARGMAX_THREADS, 1, 1],
            1,
        )
    }

    /// Batched compact `60 B/row` log-softmax reduction across `count` rows (`ld >= n`), with
    /// optional fused `softcap` (`Some(cap)` matching `softcap.metal`, and `None` disabling it).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn row_score_batch_f32(
        &mut self,
        rows: DeviceRange<'_>,
        selected: DeviceRange<'_>,
        out: DeviceRange<'_>,
        n: usize,
        ld: usize,
        count: usize,
        softcap: Option<f32>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let _ = check_vocab(n)?;
        if n < 2 || count == 0 || ld < n {
            return Err(EngError::BadRequest(format!(
                "metal row score batch needs n >= 2, count > 0, and ld ({ld}) >= n ({n}), got count={count}"
            )));
        }
        let cap_f32 = match softcap {
            None => 0.0f32,
            Some(cap) if cap.is_finite() && cap > 0.0 => cap,
            Some(cap) => {
                return Err(EngError::BadRequest(format!(
                    "metal row score softcap must be finite and > 0, got {cap}"
                )));
            }
        };
        let n_u32 = u32::try_from(n)
            .map_err(|_| EngError::BadRequest(format!("metal row score n ({n}) exceeds u32")))?;
        let ld_u32 = u32::try_from(ld)
            .map_err(|_| EngError::BadRequest(format!("metal row score ld ({ld}) exceeds u32")))?;
        let count_u32 = u32::try_from(count).map_err(|_| {
            EngError::BadRequest(format!("metal row score count ({count}) exceeds u32"))
        })?;
        let grid_x = count
            .checked_mul(SCORE_THREADS)
            .filter(|&g| g <= u32::MAX as usize)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "metal row score grid ({count} * {SCORE_THREADS}) exceeds u32"
                ))
            })?;
        let row_floats = (count - 1)
            .checked_mul(ld)
            .and_then(|off| off.checked_add(n))
            .ok_or_else(|| {
                EngError::BadRequest("metal row score batch span overflows".to_owned())
            })?;
        let rows_bytes = row_floats.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest("metal row score batch bytes overflow".to_owned())
        })?;
        let sel_bytes = count
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("metal row score selected overflows".to_owned()))?;
        let out_bytes = count
            .checked_mul(ROW_SCORE_BYTES)
            .ok_or_else(|| EngError::BadRequest("metal row score output overflows".to_owned()))?;
        require_range(shared, "rows", &rows, rows_bytes, RANGE_ALIGN)?;
        require_range(shared, "selected", &selected, sel_bytes, RANGE_ALIGN)?;
        require_range(shared, "row_score out", &out, out_bytes, RANGE_ALIGN)?;
        check_disjoint(&rows, &out, "rows/out")?;
        check_disjoint(&selected, &out, "selected/out")?;
        let kernel = shared.kernel("row_score_batch_f32", SOURCE)?;
        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&n_u32.to_le_bytes());
        params[4..8].copy_from_slice(&ld_u32.to_le_bytes());
        params[8..12].copy_from_slice(&count_u32.to_le_bytes());
        params[12..16].copy_from_slice(&cap_f32.to_le_bytes());
        self.encode(
            &kernel,
            &[rows.binding(), selected.binding(), out.binding()],
            &params,
            [grid_x, 1, 1],
            [SCORE_THREADS, 1, 1],
            1,
        )
    }
}

struct BatchScoreScratch {
    logits: DeviceBuffer,
    sel: DeviceBuffer,
    out: DeviceBuffer,
    sel_host: Vec<u8>,
}

/// Reusable device scratch buffers for single-row Metal tail reductions: a `12,604 B` base. The
/// buffers also hold lazily grown `ceil(vocab/32) * 4` B bitmask scratch for masked shortlist
/// (`31,040 B` at `vocab = 248,320`) and lazily grown `<= 64 MiB` batched `row_score_batch`
/// scratch. The buffers allow step runners to chain `argmax`, `shortlist`, `shortlist_mass`,
/// and `row_score_batch` into the same command buffer as the output head.
pub(crate) struct TailScratch {
    argmax_parts: DeviceBuffer,
    argmax_out: DeviceBuffer,
    shortlist_parts: DeviceBuffer,
    shortlist_out: DeviceBuffer,
    mass_out: DeviceBuffer,
    dummy_mask: DeviceBuffer,
    bitmask: Option<DeviceBuffer>,
    bitmask_host: Vec<u8>,
    score_sel: DeviceBuffer,
    score_out: DeviceBuffer,
    score_batch: Option<BatchScoreScratch>,
}

impl TailScratch {
    pub(crate) fn new(ctx: &MetalContext) -> Result<Self, EngError> {
        // Pre-compile every pipeline `TailScratch` encodes so the first decode avoids JIT stutter.
        for entry in [
            "argmax_stage1_f32",
            "argmax_stage2_f32",
            "shortlist_stage1_f32",
            "shortlist_stage2_f32",
            "shortlist_mass_f32",
            "row_score_batch_f32",
        ] {
            ctx.kernel(entry, SOURCE)?;
        }
        Ok(Self {
            argmax_parts: ctx.allocate(ARGMAX_PARTS_BYTES)?,
            argmax_out: ctx.allocate(ARGMAX_RESULT_BYTES)?,
            shortlist_parts: ctx.allocate(SHORTLIST_PARTS_BYTES)?,
            shortlist_out: ctx.allocate(SHORTLIST_RESULT_BYTES)?,
            mass_out: ctx.allocate(MASS_BYTES)?,
            dummy_mask: ctx.allocate(4)?,
            bitmask: None,
            bitmask_host: Vec::new(),
            score_sel: ctx.allocate(4)?,
            score_out: ctx.allocate(ROW_SCORE_BYTES)?,
            score_batch: None,
        })
    }

    pub(crate) fn encode_argmax(
        &self,
        frame: &mut Frame,
        logits: DeviceRange<'_>,
        n: usize,
    ) -> Result<(), EngError> {
        frame.argmax_f32(
            logits,
            self.argmax_parts.range(0, ARGMAX_PARTS_BYTES)?,
            self.argmax_out.range(0, ARGMAX_RESULT_BYTES)?,
            n,
        )
    }

    pub(crate) fn read_argmax(&self, n: usize) -> Result<u32, EngError> {
        let bytes: [u8; ARGMAX_RESULT_BYTES] = self
            .argmax_out
            .read(0, ARGMAX_RESULT_BYTES)?
            .try_into()
            .expect("argmax result size");
        decode_argmax_pair(&bytes, n)
    }

    pub(crate) fn encode_shortlist(
        &self,
        frame: &mut Frame,
        logits: DeviceRange<'_>,
        n: usize,
        with_mass: bool,
        inv_temp: f32,
    ) -> Result<(), EngError> {
        let _ = check_vocab(n)?;
        if with_mass && (!inv_temp.is_finite() || inv_temp <= 0.0) {
            return Err(EngError::BadRequest(format!(
                "metal shortlist mass inv_temp must be finite and > 0, got {inv_temp}"
            )));
        }
        let mask_range = self.dummy_mask.range(0, 4)?;
        let out_range = self.shortlist_out.range(0, SHORTLIST_RESULT_BYTES)?;
        frame.shortlist_f32(
            logits,
            mask_range,
            self.shortlist_parts.range(0, SHORTLIST_PARTS_BYTES)?,
            out_range,
            n,
            false,
        )?;
        if with_mass {
            frame.shortlist_mass_f32(
                logits,
                mask_range,
                out_range,
                self.mass_out.range(0, MASS_BYTES)?,
                n,
                false,
                inv_temp,
            )?;
        }
        Ok(())
    }

    /// Encodes a bitmask-fused top-20 shortlist (plus optional double-single mass) using a lazily
    /// grown scratch bitmask buffer so steady-state masked decode allocates nothing. Callers must
    /// ensure no in-flight frame references `self.bitmask` (same contract as `encode_row_score`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_shortlist_masked(
        &mut self,
        ctx: &MetalContext,
        frame: &mut Frame,
        logits: DeviceRange<'_>,
        words: &[u32],
        n: usize,
        with_mass: bool,
        inv_temp: f32,
    ) -> Result<(), EngError> {
        let _ = check_vocab(n)?;
        if with_mass && (!inv_temp.is_finite() || inv_temp <= 0.0) {
            return Err(EngError::BadRequest(format!(
                "metal shortlist mass inv_temp must be finite and > 0, got {inv_temp}"
            )));
        }
        let mask_words = n.div_ceil(32);
        if words.len() < mask_words {
            return Err(EngError::BadRequest(format!(
                "metal masked shortlist needs {mask_words} bitmask words for vocab {n}, got {}",
                words.len()
            )));
        }
        let mask_bytes = mask_words * 4;
        let needs_alloc = self
            .bitmask
            .as_ref()
            .is_none_or(|buf| buf.bytes() < mask_bytes);
        if needs_alloc {
            self.bitmask = Some(ctx.allocate(mask_bytes)?);
        }
        let buf = self.bitmask.as_ref().expect("allocated bitmask buffer");
        self.bitmask_host.clear();
        self.bitmask_host.reserve(mask_bytes);
        for &w in &words[..mask_words] {
            self.bitmask_host.extend_from_slice(&w.to_le_bytes());
        }
        buf.write(0, &self.bitmask_host)?;
        let mask_range = buf.range(0, mask_bytes)?;
        let out_range = self.shortlist_out.range(0, SHORTLIST_RESULT_BYTES)?;
        frame.shortlist_f32(
            logits,
            mask_range,
            self.shortlist_parts.range(0, SHORTLIST_PARTS_BYTES)?,
            out_range,
            n,
            true,
        )?;
        if with_mass {
            frame.shortlist_mass_f32(
                logits,
                mask_range,
                out_range,
                self.mass_out.range(0, MASS_BYTES)?,
                n,
                true,
                inv_temp,
            )?;
        }
        Ok(())
    }

    pub(crate) fn read_shortlist(&self, n: usize) -> Result<Vec<(u32, f32)>, EngError> {
        let bytes: [u8; SHORTLIST_RESULT_BYTES] = self
            .shortlist_out
            .read(0, SHORTLIST_RESULT_BYTES)?
            .try_into()
            .expect("shortlist result size");
        decode_shortlist(&bytes, n)
    }

    pub(crate) fn read_shortlist_with_mass(
        &self,
        n: usize,
    ) -> Result<(Vec<(u32, f32)>, f64), EngError> {
        let out_bytes: [u8; SHORTLIST_RESULT_BYTES] = self
            .shortlist_out
            .read(0, SHORTLIST_RESULT_BYTES)?
            .try_into()
            .expect("shortlist result size");
        let mass_bytes: [u8; MASS_BYTES] = self
            .mass_out
            .read(0, MASS_BYTES)?
            .try_into()
            .expect("mass result size");
        Ok((
            decode_shortlist(&out_bytes, n)?,
            decode_mass_ds(&mass_bytes),
        ))
    }

    pub(crate) fn encode_row_score(
        &self,
        frame: &mut Frame,
        logits: DeviceRange<'_>,
        selected: u32,
        n: usize,
    ) -> Result<(), EngError> {
        let _ = check_vocab(n)?;
        if n < 2 || selected as usize >= n {
            return Err(EngError::BadRequest(format!(
                "metal row score needs n >= 2 and selected ({selected}) < n ({n})"
            )));
        }
        // Host write requires no in-flight command buffer referencing `score_sel`; callers invoke
        // this only after the previous frame has drained.
        self.score_sel.write(0, &selected.to_le_bytes())?;
        frame.row_score_batch_f32(
            logits,
            self.score_sel.range(0, 4)?,
            self.score_out.range(0, ROW_SCORE_BYTES)?,
            n,
            n,
            1,
            None,
        )
    }

    pub(crate) fn read_row_score(&self, n: usize) -> Result<CompactRow, EngError> {
        let bytes: [u8; ROW_SCORE_BYTES] = self
            .score_out
            .read(0, ROW_SCORE_BYTES)?
            .try_into()
            .expect("row score result size");
        decode_row_score(&bytes, n)
    }

    /// Ensures reusable batched `row_score_batch` scratch fits `tile_cap` rows of `vocab` f32
    /// logits within [`BATCH_LOGITS_BUDGET_BYTES`], returning `tile_cap` (`>= 1`).
    pub(crate) fn ensure_row_score_batch(
        &mut self,
        ctx: &MetalContext,
        vocab: usize,
        max_rows: usize,
    ) -> Result<usize, EngError> {
        let row_bytes = check_vocab(vocab)?;
        if max_rows == 0 {
            return Err(EngError::BadRequest(
                "metal row score batch needs max_rows >= 1".to_owned(),
            ));
        }
        let tile_cap = max_rows.min((BATCH_LOGITS_BUDGET_BYTES / row_bytes).max(1));
        let logits_bytes = tile_cap
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::BadRequest("metal batch logits size overflows".to_owned()))?;
        let sel_bytes = tile_cap.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest("metal batch selected size overflows".to_owned())
        })?;
        let out_bytes = tile_cap
            .checked_mul(ROW_SCORE_BYTES)
            .ok_or_else(|| EngError::BadRequest("metal batch score size overflows".to_owned()))?;
        let reuse = self.score_batch.as_ref().is_some_and(|b| {
            b.logits.bytes() >= logits_bytes
                && b.sel.bytes() >= sel_bytes
                && b.out.bytes() >= out_bytes
        });
        if !reuse {
            // Drop any prior allocation before allocating replacement buffers to avoid 2x peak.
            self.score_batch = None;
            self.score_batch = Some(BatchScoreScratch {
                logits: ctx.allocate(logits_bytes)?,
                sel: ctx.allocate(sel_bytes)?,
                out: ctx.allocate(out_bytes)?,
                sel_host: Vec::with_capacity(sel_bytes),
            });
        }
        Ok(tile_cap)
    }

    pub(crate) fn batch_logits(&self) -> Option<&DeviceBuffer> {
        self.score_batch.as_ref().map(|b| &b.logits)
    }

    /// Encodes `row_score_batch_f32` over `selected.len()` rows already projected into
    /// [`Self::batch_logits`] with row stride `ld`. Callers must ensure no in-flight frame
    /// references the batch scratch buffers before calling.
    pub(crate) fn encode_row_score_batch(
        &mut self,
        frame: &mut Frame,
        selected: &[u32],
        n: usize,
        ld: usize,
        softcap: Option<f32>,
    ) -> Result<(), EngError> {
        let count = selected.len();
        let row_bytes = check_vocab(n)?;
        if count == 0 || n < 2 || ld < n {
            return Err(EngError::BadRequest(format!(
                "metal row score batch needs count >= 1, n >= 2, and ld ({ld}) >= n ({n})"
            )));
        }
        if let Some((row, &id)) = selected
            .iter()
            .enumerate()
            .find(|&(_, &id)| id as usize >= n)
        {
            return Err(EngError::BadRequest(format!(
                "metal row score selected[{row}]={id} is outside 0..{n}"
            )));
        }
        let batch = self.score_batch.as_mut().ok_or_else(|| {
            EngError::BadRequest("metal row score batch scratch not initialized".to_owned())
        })?;
        let need_logits = (count - 1)
            .checked_mul(ld)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| EngError::BadRequest("metal batch logits span overflows".to_owned()))?;
        let sel_bytes = count.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest("metal batch selected span overflows".to_owned())
        })?;
        let out_bytes = count
            .checked_mul(ROW_SCORE_BYTES)
            .ok_or_else(|| EngError::BadRequest("metal batch output span overflows".to_owned()))?;
        if need_logits > batch.logits.bytes()
            || sel_bytes > batch.sel.bytes()
            || out_bytes > batch.out.bytes()
        {
            return Err(EngError::BadRequest(
                "metal row score batch exceeds allocated scratch capacity".to_owned(),
            ));
        }
        batch.sel_host.clear();
        batch.sel_host.reserve(sel_bytes);
        for &id in selected {
            batch.sel_host.extend_from_slice(&id.to_le_bytes());
        }
        batch.sel.write(0, &batch.sel_host)?;
        frame.row_score_batch_f32(
            batch.logits.range(0, need_logits)?,
            batch.sel.range(0, sel_bytes)?,
            batch.out.range(0, out_bytes)?,
            n,
            ld,
            count,
            softcap,
        )
    }

    pub(crate) fn read_row_score_batch(
        &self,
        count: usize,
        n: usize,
    ) -> Result<Vec<CompactRow>, EngError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let batch = self.score_batch.as_ref().ok_or_else(|| {
            EngError::BadRequest("metal row score batch scratch not initialized".to_owned())
        })?;
        let out_bytes = count
            .checked_mul(ROW_SCORE_BYTES)
            .ok_or_else(|| EngError::BadRequest("metal batch output span overflows".to_owned()))?;
        let raw = batch.out.read(0, out_bytes)?;
        raw.as_chunks::<ROW_SCORE_BYTES>()
            .0
            .iter()
            .map(|slot| decode_row_score(slot, n))
            .collect()
    }
}

impl MetalContext {
    /// Runs lowest-id argmax over `n` finite logits and returns the selected id (`8 B` result read).
    pub(crate) fn argmax_f32(&self, logits: DeviceRange<'_>, n: usize) -> Result<u32, EngError> {
        let parts = self.allocate(ARGMAX_PARTS_BYTES)?;
        let out = self.allocate(ARGMAX_RESULT_BYTES)?;
        let mut frame = self.frame();
        frame.argmax_f32(
            logits,
            parts.range(0, parts.bytes())?,
            out.range(0, out.bytes())?,
            n,
        )?;
        frame.drain()?;
        let bytes: [u8; ARGMAX_RESULT_BYTES] = out
            .read(0, ARGMAX_RESULT_BYTES)?
            .try_into()
            .expect("argmax result size");
        decode_argmax_pair(&bytes, n)
    }

    /// Runs top-20 shortlist (optional grammar `bitmask`) and returns ranked `(id, logit)` pairs.
    pub(crate) fn shortlist_f32(
        &self,
        logits: DeviceRange<'_>,
        bitmask: Option<DeviceRange<'_>>,
        n: usize,
    ) -> Result<Vec<(u32, f32)>, EngError> {
        let dummy = if bitmask.is_none() {
            Some(self.allocate(4)?)
        } else {
            None
        };
        let mask_range = match bitmask {
            Some(r) => r,
            None => {
                let d = dummy.as_ref().expect("dummy");
                d.range(0, d.bytes())?
            }
        };
        let parts = self.allocate(SHORTLIST_PARTS_BYTES)?;
        let out = self.allocate(SHORTLIST_RESULT_BYTES)?;
        let mut frame = self.frame();
        frame.shortlist_f32(
            logits,
            mask_range,
            parts.range(0, parts.bytes())?,
            out.range(0, out.bytes())?,
            n,
            bitmask.is_some(),
        )?;
        frame.drain()?;
        let bytes: [u8; SHORTLIST_RESULT_BYTES] = out
            .read(0, SHORTLIST_RESULT_BYTES)?
            .try_into()
            .expect("shortlist result size");
        decode_shortlist(&bytes, n)
    }

    /// Runs top-20 shortlist plus 8 double-single softmax-mass partials (`240 B` logical output).
    pub(crate) fn shortlist_with_mass_f32(
        &self,
        logits: DeviceRange<'_>,
        bitmask: Option<DeviceRange<'_>>,
        n: usize,
        inv_temp: f32,
    ) -> Result<(Vec<(u32, f32)>, f64), EngError> {
        let _ = check_vocab(n)?;
        if !inv_temp.is_finite() || inv_temp <= 0.0 {
            return Err(EngError::BadRequest(format!(
                "metal shortlist mass inv_temp must be finite and > 0, got {inv_temp}"
            )));
        }
        let dummy = if bitmask.is_none() {
            Some(self.allocate(4)?)
        } else {
            None
        };
        let mask_range = match bitmask {
            Some(r) => r,
            None => {
                let d = dummy.as_ref().expect("dummy");
                d.range(0, d.bytes())?
            }
        };
        let parts = self.allocate(SHORTLIST_PARTS_BYTES)?;
        let out = self.allocate(SHORTLIST_RESULT_BYTES)?;
        let mass = self.allocate(MASS_BYTES)?;
        let mut frame = self.frame();
        let out_range = out.range(0, out.bytes())?;
        frame.shortlist_f32(
            logits,
            mask_range,
            parts.range(0, parts.bytes())?,
            out_range,
            n,
            bitmask.is_some(),
        )?;
        frame.shortlist_mass_f32(
            logits,
            mask_range,
            out_range,
            mass.range(0, mass.bytes())?,
            n,
            bitmask.is_some(),
            inv_temp,
        )?;
        frame.drain()?;
        let out_bytes: [u8; SHORTLIST_RESULT_BYTES] = out
            .read(0, SHORTLIST_RESULT_BYTES)?
            .try_into()
            .expect("shortlist result size");
        let mass_bytes: [u8; MASS_BYTES] = mass
            .read(0, MASS_BYTES)?
            .try_into()
            .expect("mass result size");
        Ok((
            decode_shortlist(&out_bytes, n)?,
            decode_mass_ds(&mass_bytes),
        ))
    }

    /// Runs batched compact `60 B/row` log-softmax scoring over `count` rows (`ld >= n`).
    pub(crate) fn row_score_batch_f32(
        &self,
        rows: DeviceRange<'_>,
        selected: &[u32],
        n: usize,
        ld: usize,
    ) -> Result<Vec<CompactRow>, EngError> {
        self.row_score_batch_f32_capped(rows, selected, n, ld, None)
    }

    pub(crate) fn row_score_batch_f32_capped(
        &self,
        rows: DeviceRange<'_>,
        selected: &[u32],
        n: usize,
        ld: usize,
        softcap: Option<f32>,
    ) -> Result<Vec<CompactRow>, EngError> {
        let count = selected.len();
        let _ = check_vocab(n)?;
        if n < 2 || ld < n {
            return Err(EngError::BadRequest(format!(
                "metal row score batch needs n >= 2 and ld ({ld}) >= n ({n})"
            )));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        if let Some((row, &id)) = selected
            .iter()
            .enumerate()
            .find(|&(_, &id)| id as usize >= n)
        {
            return Err(EngError::BadRequest(format!(
                "metal row score selected[{row}]={id} is outside 0..{n}"
            )));
        }
        let sel_bytes: Vec<u8> = selected.iter().flat_map(|id| id.to_le_bytes()).collect();
        let d_sel = self.upload(&sel_bytes)?;
        let d_out = self.allocate(count * ROW_SCORE_BYTES)?;
        let mut frame = self.frame();
        frame.row_score_batch_f32(
            rows,
            d_sel.range(0, d_sel.bytes())?,
            d_out.range(0, d_out.bytes())?,
            n,
            ld,
            count,
            softcap,
        )?;
        frame.drain()?;
        let raw = d_out.read(0, count * ROW_SCORE_BYTES)?;
        raw.as_chunks::<ROW_SCORE_BYTES>()
            .0
            .iter()
            .map(|slot| decode_row_score(slot, n))
            .collect()
    }
}
