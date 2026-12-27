//! Block selection for QSA sparse attention on Metal.
//!
//! Mirrors the CUDA `qsa_select` contract across both unsigned (negative and NaN clamp to `+0`)
//! and signed (exact `f32::total_cmp` order) modes. Every validation rule returns `BadRequest`
//! before any native call so invalid arguments never latch the Metal backend terminal.

#![allow(
    dead_code,
    reason = "wired into shared Metal QSA attention in a follow-up slice"
)]

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/qsa_select.metal");

const THREADS: usize = 256;
const MAX_M: usize = 32_768;
const MAX_RATIO: usize = 64;
const MAX_CAP_BLOCKS: usize = 1 << 24;
const WORD_BYTES: usize = 4;

const FLAG_HAS_POS: u32 = 1;
const FLAG_HAS_STATUS: u32 = 2;

/// Status bit OR-ed into `status` for a negative position or capacity overflow.
pub(crate) const QSA_SELECT_STATUS_INVALID_STEP_STATE: i32 = 4;

/// Geometry of one QSA block-selection dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaSelectShape {
    pub(crate) m: usize,
    pub(crate) ratio: usize,
    pub(crate) cap_blocks: usize,
    pub(crate) budget_blocks: usize,
}

/// Arguments of one QSA block-selection dispatch.
pub(crate) struct QsaSelectCall<'b> {
    pub(crate) shape: QsaSelectShape,
    pub(crate) pos0: i32,
    pub(crate) scores: DeviceRange<'b>,
    pub(crate) blocks: DeviceRange<'b>,
    pub(crate) pos: Option<DeviceRange<'b>>,
    pub(crate) status: Option<DeviceRange<'b>>,
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("metal qsa_select: {what}"))
}

fn mul(a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b).ok_or_else(|| bad("a size overflows"))
}

fn check_grid(grid: Grid) -> Result<(), EngError> {
    let total = grid[0]
        .checked_mul(grid[1])
        .and_then(|v| v.checked_mul(grid[2]))
        .ok_or_else(|| bad("dispatch grid overflows"))?;
    if total > u32::MAX as usize {
        return Err(bad("dispatch grid exceeds u32::MAX threads"));
    }
    Ok(())
}

fn pack_params(shape: QsaSelectShape, pos0: i32, flags: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&(shape.ratio as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(shape.cap_blocks as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(shape.budget_blocks as u32).to_le_bytes());
    out[12..16].copy_from_slice(&pos0.to_le_bytes());
    out[16..20].copy_from_slice(&(shape.m as u32).to_le_bytes());
    out[20..24].copy_from_slice(&flags.to_le_bytes());
    out
}

fn check_written_disjoint(
    written: &[&DeviceRange<'_>],
    reads: &[&DeviceRange<'_>],
) -> Result<(), EngError> {
    for (i, w) in written.iter().enumerate() {
        for prev in &written[..i] {
            if overlaps(w, prev) {
                return Err(bad("two written ranges overlap"));
            }
        }
        for r in reads {
            if overlaps(w, r) {
                return Err(bad("a written range overlaps a read range"));
            }
        }
    }
    Ok(())
}

fn validate(shared: &Shared, call: &QsaSelectCall<'_>) -> Result<Grid, EngError> {
    let s = call.shape;
    if !(1..=MAX_M).contains(&s.m)
        || !(1..=MAX_RATIO).contains(&s.ratio)
        || !(1..=MAX_CAP_BLOCKS).contains(&s.cap_blocks)
        || !(1..=s.cap_blocks).contains(&s.budget_blocks)
    {
        return Err(bad("shape dimensions are out of bounds"));
    }
    let grid: Grid = [THREADS, s.m, 1];
    check_grid(grid)?;
    let scores_bytes = mul(mul(s.m, s.cap_blocks)?, WORD_BYTES)?;
    let blocks_bytes = mul(mul(s.m, s.budget_blocks)?, WORD_BYTES)?;
    require_range(shared, "scores", &call.scores, scores_bytes, RANGE_ALIGN)?;
    require_range(shared, "blocks", &call.blocks, blocks_bytes, RANGE_ALIGN)?;
    let mut written = vec![&call.blocks];
    let mut reads = vec![&call.scores];
    if let Some(pos) = call.pos.as_ref() {
        require_range(shared, "pos", pos, WORD_BYTES, RANGE_ALIGN)?;
        reads.push(pos);
    }
    if let Some(status) = call.status.as_ref() {
        require_range(shared, "status", status, WORD_BYTES, RANGE_ALIGN)?;
        written.push(status);
    }
    check_written_disjoint(&written, &reads)?;
    Ok(grid)
}

impl MetalContext {
    /// Runs unsigned QSA block selection (negative and NaN scores clamp to `+0`).
    pub(crate) fn qsa_select(&self, call: QsaSelectCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.qsa_select(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs signed QSA block selection (exact `f32::total_cmp` ordering).
    pub(crate) fn qsa_select_signed(&self, call: QsaSelectCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.qsa_select_signed(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes unsigned QSA block selection into the frame.
    pub(crate) fn qsa_select(&mut self, call: QsaSelectCall<'_>) -> Result<(), EngError> {
        self.encode_qsa_select(call, "qsa_select")
    }

    /// Encodes signed QSA block selection into the frame.
    pub(crate) fn qsa_select_signed(&mut self, call: QsaSelectCall<'_>) -> Result<(), EngError> {
        self.encode_qsa_select(call, "qsa_select_signed")
    }

    fn encode_qsa_select(
        &mut self,
        call: QsaSelectCall<'_>,
        name: &'static str,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let grid = validate(shared, &call)?;
        let kernel = shared.kernel(name, SOURCE)?;
        let mut flags = 0u32;
        if call.pos.is_some() {
            flags |= FLAG_HAS_POS;
        }
        if call.status.is_some() {
            flags |= FLAG_HAS_STATUS;
        }
        let pos_binding = match call.pos.as_ref() {
            Some(pos) => pos.binding(),
            None => call.scores.binding(),
        };
        let status_binding = match call.status.as_ref() {
            Some(status) => status.binding(),
            None => call.blocks.binding(),
        };
        let bound = [
            call.scores.binding(),
            call.blocks.binding(),
            pos_binding,
            status_binding,
        ];
        let params = pack_params(call.shape, call.pos0, flags);
        self.encode(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1)
    }
}
