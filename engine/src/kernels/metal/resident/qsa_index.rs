//! Block indexer and scorer for QSA sparse attention on Metal.
//!
//! Mirrors the CUDA `qsa_index` contract across `F32` and `Int8G32` key storage. Every validation
//! rule returns `BadRequest` before any native call so invalid arguments never latch the Metal
//! backend terminal.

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

const SOURCE: &str = include_str!("../native/qsa_index.metal");

const THREADS: usize = 256;
const SCORE_WARPS: usize = THREADS / 32;
const MAX_SCORE_BLOCKS: usize = 1024;
const MAX_M: usize = 32_768;
pub(crate) const MAX_HEADS: usize = 64;
pub(crate) const MAX_DIM: usize = 1024;
pub(crate) const MAX_QUERY_FLOATS: usize = 8192;
pub(crate) const MAX_RATIO: usize = 64;
pub(crate) const MAX_CAP_BLOCKS: usize = 1 << 24;
const WORD_BYTES: usize = 4;

const FLAG_HAS_POS: u32 = 1;
const FLAG_HAS_STATUS: u32 = 2;
const FLAG_HAS_INV_FREQ: u32 = 4;

/// Status bit OR-ed into `status` for a negative position or capacity overflow.
pub(crate) const QSA_INDEX_STATUS_INVALID_STEP_STATE: i32 = 4;

/// Device storage representation of the pooled QSA indexer keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum QsaIndexKeyFormat {
    #[default]
    F32,
    Int8G32,
}

impl QsaIndexKeyFormat {
    /// Bytes per stored pooled key block of width `dim` (multiple of 32).
    pub(crate) const fn block_bytes(self, dim: usize) -> usize {
        match self {
            Self::F32 => dim * WORD_BYTES,
            Self::Int8G32 => dim + (dim / 32) * 2,
        }
    }
}

/// Shared geometry of QSA indexer and scorer calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaIndexDims {
    pub(crate) heads: usize,
    pub(crate) dim: usize,
    pub(crate) ratio: usize,
    pub(crate) cap_blocks: usize,
}

/// Projection row layout for `qsa_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaIndexRows {
    pub(crate) m: usize,
    pub(crate) ld: usize,
    pub(crate) col_off: usize,
}

/// RoPE and RMS norm constants for `qsa_index`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QsaIndexRope {
    pub(crate) rotary_dim: usize,
    pub(crate) theta: f32,
    pub(crate) eps: f32,
}

/// Arguments of one QSA indexer dispatch sequence (`query`, `key`, `ring`).
pub(crate) struct QsaIndexCall<'b> {
    pub(crate) dims: QsaIndexDims,
    pub(crate) rows: QsaIndexRows,
    pub(crate) rope: QsaIndexRope,
    pub(crate) pos0: i32,
    pub(crate) format: QsaIndexKeyFormat,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) q_norm: DeviceRange<'b>,
    pub(crate) k_norm: DeviceRange<'b>,
    pub(crate) queries: DeviceRange<'b>,
    pub(crate) ring: DeviceRange<'b>,
    pub(crate) keys: DeviceRange<'b>,
    pub(crate) pos: Option<DeviceRange<'b>>,
    pub(crate) status: Option<DeviceRange<'b>>,
    pub(crate) inv_freq: Option<DeviceRange<'b>>,
}

/// Arguments of one QSA scorer dispatch.
pub(crate) struct QsaScoreCall<'b> {
    pub(crate) dims: QsaIndexDims,
    pub(crate) m: usize,
    pub(crate) pos0: i32,
    pub(crate) format: QsaIndexKeyFormat,
    pub(crate) queries: DeviceRange<'b>,
    pub(crate) keys: DeviceRange<'b>,
    pub(crate) scores: DeviceRange<'b>,
    pub(crate) pos: Option<DeviceRange<'b>>,
    pub(crate) status: Option<DeviceRange<'b>>,
}

struct IndexGrids {
    query: Grid,
    key: Grid,
    ring: Grid,
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("metal qsa_index: {what}"))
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

fn check_dims(dims: QsaIndexDims, m: usize) -> Result<(), EngError> {
    let ok = (1..=MAX_M).contains(&m)
        && (1..=MAX_HEADS).contains(&dims.heads)
        && (32..=MAX_DIM).contains(&dims.dim)
        && dims.dim.is_multiple_of(32)
        && dims.heads * dims.dim <= MAX_QUERY_FLOATS
        && (1..=MAX_RATIO).contains(&dims.ratio)
        && (1..=MAX_CAP_BLOCKS).contains(&dims.cap_blocks);
    if !ok {
        return Err(bad("dimensions are out of bounds"));
    }
    Ok(())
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

fn pack_index_params(
    dims: QsaIndexDims,
    rows: QsaIndexRows,
    rope: QsaIndexRope,
    pos0: i32,
    flags: u32,
) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..4].copy_from_slice(&(rows.m as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(rows.ld as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(rows.col_off as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(dims.heads as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(dims.dim as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(rope.rotary_dim as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(dims.ratio as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(dims.cap_blocks as u32).to_le_bytes());
    out[32..36].copy_from_slice(&pos0.to_le_bytes());
    out[36..40].copy_from_slice(&flags.to_le_bytes());
    out[40..44].copy_from_slice(&rope.theta.to_le_bytes());
    out[44..48].copy_from_slice(&rope.eps.to_le_bytes());
    out
}

fn pack_score_params(dims: QsaIndexDims, m: usize, pos0: i32, flags: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&(dims.heads as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(dims.dim as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(dims.ratio as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(dims.cap_blocks as u32).to_le_bytes());
    out[16..20].copy_from_slice(&pos0.to_le_bytes());
    out[20..24].copy_from_slice(&(m as u32).to_le_bytes());
    out[24..28].copy_from_slice(&flags.to_le_bytes());
    out
}

fn validate_index(shared: &Shared, call: &QsaIndexCall<'_>) -> Result<IndexGrids, EngError> {
    let dims = call.dims;
    let rows = call.rows;
    let rope = call.rope;
    check_dims(dims, rows.m)?;
    let rope_ok = (2..=dims.dim).contains(&rope.rotary_dim)
        && rope.rotary_dim.is_multiple_of(2)
        && rope.theta.is_finite()
        && rope.theta > 0.0
        && rope.eps.is_finite()
        && rope.eps >= 0.0;
    if !rope_ok {
        return Err(bad("rope or norm parameters are invalid"));
    }
    let row = (dims.heads + 1)
        .checked_mul(dims.dim)
        .and_then(|v| v.checked_add(rows.col_off))
        .ok_or_else(|| bad("projection row overflows"))?;
    if rows.ld < row || u32::try_from(rows.ld).is_err() {
        return Err(bad("projection ld is too narrow"));
    }
    let grids = IndexGrids {
        query: [THREADS, dims.heads, rows.m],
        key: [THREADS, rows.m / dims.ratio + 1, 1],
        ring: [THREADS, 1, 1],
    };
    check_grid(grids.query)?;
    check_grid(grids.key)?;
    check_grid(grids.ring)?;

    let proj_floats = (rows.m - 1)
        .checked_mul(rows.ld)
        .and_then(|v| v.checked_add(row))
        .ok_or_else(|| bad("projection size overflows"))?;
    let proj_bytes = mul(proj_floats, WORD_BYTES)?;
    let norm_bytes = mul(dims.dim, WORD_BYTES)?;
    let queries_bytes = mul(mul(mul(rows.m, dims.heads)?, dims.dim)?, WORD_BYTES)?;
    let ring_bytes = mul(mul(dims.ratio, dims.dim)?, WORD_BYTES)?;
    let keys_bytes = mul(dims.cap_blocks, call.format.block_bytes(dims.dim))?;

    require_range(shared, "proj", &call.proj, proj_bytes, RANGE_ALIGN)?;
    require_range(shared, "q_norm", &call.q_norm, norm_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_norm", &call.k_norm, norm_bytes, RANGE_ALIGN)?;
    require_range(shared, "queries", &call.queries, queries_bytes, RANGE_ALIGN)?;
    require_range(shared, "ring", &call.ring, ring_bytes, RANGE_ALIGN)?;
    require_range(shared, "keys", &call.keys, keys_bytes, RANGE_ALIGN)?;

    let mut written = vec![&call.queries, &call.ring, &call.keys];
    let mut reads = vec![&call.proj, &call.q_norm, &call.k_norm];
    if let Some(pos) = call.pos.as_ref() {
        require_range(shared, "pos", pos, WORD_BYTES, RANGE_ALIGN)?;
        reads.push(pos);
    }
    if let Some(status) = call.status.as_ref() {
        require_range(shared, "status", status, WORD_BYTES, RANGE_ALIGN)?;
        written.push(status);
    }
    if let Some(inv_freq) = call.inv_freq.as_ref() {
        let need = mul(rope.rotary_dim / 2, WORD_BYTES)?;
        require_range(shared, "inv_freq", inv_freq, need, RANGE_ALIGN)?;
        reads.push(inv_freq);
    }
    check_written_disjoint(&written, &reads)?;
    Ok(grids)
}

fn validate_score(shared: &Shared, call: &QsaScoreCall<'_>) -> Result<(Grid, usize), EngError> {
    let dims = call.dims;
    check_dims(dims, call.m)?;
    let grid_x = dims.cap_blocks.div_ceil(SCORE_WARPS).min(MAX_SCORE_BLOCKS);
    let grid: Grid = [THREADS, grid_x, call.m];
    check_grid(grid)?;
    let q_bytes = mul(mul(mul(call.m, dims.heads)?, dims.dim)?, WORD_BYTES)?;
    let keys_bytes = mul(dims.cap_blocks, call.format.block_bytes(dims.dim))?;
    let scores_bytes = mul(mul(call.m, dims.cap_blocks)?, WORD_BYTES)?;
    let tg_bytes = mul(mul(dims.heads, dims.dim)?, WORD_BYTES)?;

    require_range(shared, "queries", &call.queries, q_bytes, RANGE_ALIGN)?;
    require_range(shared, "keys", &call.keys, keys_bytes, RANGE_ALIGN)?;
    require_range(shared, "scores", &call.scores, scores_bytes, RANGE_ALIGN)?;
    let mut written = vec![&call.scores];
    let mut reads = vec![&call.queries, &call.keys];
    if let Some(pos) = call.pos.as_ref() {
        require_range(shared, "pos", pos, WORD_BYTES, RANGE_ALIGN)?;
        reads.push(pos);
    }
    if let Some(status) = call.status.as_ref() {
        require_range(shared, "status", status, WORD_BYTES, RANGE_ALIGN)?;
        written.push(status);
    }
    check_written_disjoint(&written, &reads)?;
    Ok((grid, tg_bytes))
}

impl MetalContext {
    /// Runs `query`, `key`, and `ring` in a single drained frame.
    pub(crate) fn qsa_index(&self, call: QsaIndexCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.qsa_index(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `qsa_score` in a single drained frame.
    pub(crate) fn qsa_score(&self, call: QsaScoreCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.qsa_score(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes `qsa_query`, `qsa_key` (or `qsa_key_int8g32`), and `qsa_ring` into the frame.
    pub(crate) fn qsa_index(&mut self, call: QsaIndexCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let grids = validate_index(shared, &call)?;
        let query_k = shared.kernel("qsa_query", SOURCE)?;
        let key_name = match call.format {
            QsaIndexKeyFormat::F32 => "qsa_key",
            QsaIndexKeyFormat::Int8G32 => "qsa_key_int8g32",
        };
        let key_k = shared.kernel(key_name, SOURCE)?;
        let ring_k = shared.kernel("qsa_ring", SOURCE)?;
        let mut flags = 0u32;
        if call.pos.is_some() {
            flags |= FLAG_HAS_POS;
        }
        if call.status.is_some() {
            flags |= FLAG_HAS_STATUS;
        }
        if call.inv_freq.is_some() {
            flags |= FLAG_HAS_INV_FREQ;
        }
        let pos_binding = match call.pos.as_ref() {
            Some(pos) => pos.binding(),
            None => call.proj.binding(),
        };
        let status_binding = match call.status.as_ref() {
            Some(status) => status.binding(),
            None => call.queries.binding(),
        };
        let inv_freq_binding = match call.inv_freq.as_ref() {
            Some(inv) => inv.binding(),
            None => call.q_norm.binding(),
        };
        let bound = [
            call.proj.binding(),
            call.q_norm.binding(),
            call.k_norm.binding(),
            call.queries.binding(),
            call.ring.binding(),
            call.keys.binding(),
            pos_binding,
            status_binding,
            inv_freq_binding,
        ];
        let params = pack_index_params(call.dims, call.rows, call.rope, call.pos0, flags);
        self.encode(&query_k, &bound, &params, grids.query, [THREADS, 1, 1], 1)?;
        self.encode(&key_k, &bound, &params, grids.key, [THREADS, 1, 1], 1)?;
        self.encode(&ring_k, &bound, &params, grids.ring, [THREADS, 1, 1], 1)
    }

    /// Encodes `qsa_score` (or `qsa_score_int8g32`) with dynamic threadgroup query staging.
    pub(crate) fn qsa_score(&mut self, call: QsaScoreCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (grid, tg_bytes) = validate_score(shared, &call)?;
        let name = match call.format {
            QsaIndexKeyFormat::F32 => "qsa_score",
            QsaIndexKeyFormat::Int8G32 => "qsa_score_int8g32",
        };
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
            None => call.queries.binding(),
        };
        let status_binding = match call.status.as_ref() {
            Some(status) => status.binding(),
            None => call.scores.binding(),
        };
        let bound = [
            call.queries.binding(),
            call.keys.binding(),
            call.scores.binding(),
            pos_binding,
            status_binding,
        ];
        let params = pack_score_params(call.dims, call.m, call.pos0, flags);
        self.encode_with_threadgroup(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1, tg_bytes)
    }
}
