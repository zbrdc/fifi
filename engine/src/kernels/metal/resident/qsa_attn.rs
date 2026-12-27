//! Sparse decode/prefill attention for QSA on Metal.
//!
//! Mirrors the CUDA `qsa_attn` contract across both FP16 and F32 KV caches. Every validation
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

const SOURCE: &str = include_str!("../native/qsa_attn.metal");

/// Fixed head dimension of QSA sparse attention.
pub(crate) const QSA_ATTN_HEAD: usize = 256;
/// Floats per split in the scratch buffer: max, sum, and `256` partial values.
pub(crate) const QSA_ATTN_PART_STRIDE: usize = QSA_ATTN_HEAD + 2;
/// Status bit OR-ed into `status` on invalid position or out-of-range chosen block.
pub(crate) const QSA_ATTN_STATUS_INVALID_STEP_STATE: i32 = 4;

const MAX_M: usize = 32_768;
pub(crate) const MAX_KV_HEADS: usize = 64;
pub(crate) const MAX_GROUP: usize = 32;
pub(crate) const MAX_ROWS: usize = (1 << 30) - 1;
pub(crate) const MAX_RATIO: usize = 64;
pub(crate) const MAX_BUDGET: usize = 1 << 24;
pub(crate) const MAX_SPLITS: usize = 128;
const MAX_WARPS_PER_TG: usize = 8;

const WIDE_ALIGN: usize = 16;
const WORD_BYTES: usize = 4;
const HALF_BYTES: usize = 2;
const FLAG_HAS_POS: u32 = 1;
const FLAG_HAS_STATUS: u32 = 2;

/// Geometry of one QSA sparse-attention call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaAttnShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) rows: usize,
    pub(crate) ratio: usize,
    pub(crate) budget_blocks: usize,
    pub(crate) max_splits: usize,
}

/// Arguments of one QSA sparse-attention dispatch pair (`split` + `combine`).
pub(crate) struct QsaAttnCall<'b> {
    pub(crate) shape: QsaAttnShape,
    pub(crate) ld: usize,
    pub(crate) scale: f32,
    pub(crate) pos0: i32,
    pub(crate) kv_f32: bool,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) chosen: DeviceRange<'b>,
    pub(crate) pos: Option<DeviceRange<'b>>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) status: Option<DeviceRange<'b>>,
}

struct AttnPlan {
    split_grid: Grid,
    split_tg: Grid,
    combine_grid: Grid,
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("metal qsa_attn: {what}"))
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

fn pack_params(shape: QsaAttnShape, ld: usize, pos0: i32, scale: f32, flags: u32) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..4].copy_from_slice(&(ld as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(shape.n_head as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(shape.n_kv_head as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(shape.rows as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(shape.ratio as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(shape.budget_blocks as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(shape.max_splits as u32).to_le_bytes());
    out[28..32].copy_from_slice(&pos0.to_le_bytes());
    out[32..36].copy_from_slice(&(shape.m as u32).to_le_bytes());
    out[36..40].copy_from_slice(&flags.to_le_bytes());
    out[40..44].copy_from_slice(&scale.to_le_bytes());
    out
}

fn validate(shared: &Shared, call: &QsaAttnCall<'_>) -> Result<AttnPlan, EngError> {
    let s = call.shape;
    let dims_ok = (1..=MAX_M).contains(&s.m)
        && (1..=MAX_KV_HEADS).contains(&s.n_kv_head)
        && s.n_head >= s.n_kv_head
        && s.n_head.is_multiple_of(s.n_kv_head)
        && s.n_head / s.n_kv_head <= MAX_GROUP
        && (1..=MAX_ROWS).contains(&s.rows)
        && (1..=MAX_RATIO).contains(&s.ratio)
        && (1..=MAX_BUDGET).contains(&s.budget_blocks)
        && (1..=MAX_SPLITS).contains(&s.max_splits);
    if !dims_ok || !call.scale.is_finite() {
        return Err(bad("dimensions or scale are out of bounds"));
    }
    let gate_cols = mul(s.n_head, 2 * QSA_ATTN_HEAD)?;
    if call.ld < gate_cols || u32::try_from(call.ld).is_err() {
        return Err(bad("projection ld is too narrow"));
    }
    let group = s.n_head / s.n_kv_head;
    let split_threads = group.min(MAX_WARPS_PER_TG) * 32;
    let plan = AttnPlan {
        split_grid: [split_threads, mul(s.n_kv_head, s.max_splits)?, s.m],
        split_tg: [split_threads, 1, 1],
        combine_grid: [QSA_ATTN_HEAD, s.n_head, s.m],
    };
    check_grid(plan.split_grid)?;
    check_grid(plan.combine_grid)?;

    let elem_bytes = if call.kv_f32 { WORD_BYTES } else { HALF_BYTES };
    let q_bytes = mul(mul(mul(s.m, s.n_head)?, QSA_ATTN_HEAD)?, WORD_BYTES)?;
    let proj_floats = (s.m - 1)
        .checked_mul(call.ld)
        .and_then(|v| v.checked_add(gate_cols))
        .ok_or_else(|| bad("projection size overflows"))?;
    let proj_bytes = mul(proj_floats, WORD_BYTES)?;
    let cache_bytes = mul(mul(mul(s.rows, s.n_kv_head)?, QSA_ATTN_HEAD)?, elem_bytes)?;
    let chosen_bytes = mul(mul(s.m, s.budget_blocks)?, WORD_BYTES)?;
    let part_bytes = mul(
        mul(
            mul(mul(s.m, s.n_head)?, s.max_splits)?,
            QSA_ATTN_PART_STRIDE,
        )?,
        WORD_BYTES,
    )?;

    require_range(shared, "q", &call.q, q_bytes, WIDE_ALIGN)?;
    require_range(shared, "proj", &call.proj, proj_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_cache", &call.k_cache, cache_bytes, WIDE_ALIGN)?;
    require_range(shared, "v_cache", &call.v_cache, cache_bytes, WIDE_ALIGN)?;
    require_range(shared, "chosen", &call.chosen, chosen_bytes, RANGE_ALIGN)?;
    require_range(shared, "part", &call.part, part_bytes, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, q_bytes, RANGE_ALIGN)?;

    let mut written = vec![&call.part, &call.out];
    let mut reads = vec![
        &call.q,
        &call.proj,
        &call.k_cache,
        &call.v_cache,
        &call.chosen,
    ];
    if let Some(pos) = call.pos.as_ref() {
        require_range(shared, "pos", pos, WORD_BYTES, RANGE_ALIGN)?;
        reads.push(pos);
    }
    if let Some(status) = call.status.as_ref() {
        require_range(shared, "status", status, WORD_BYTES, RANGE_ALIGN)?;
        written.push(status);
    }
    check_written_disjoint(&written, &reads)?;
    Ok(plan)
}

impl MetalContext {
    /// Runs `split` and `combine` in a single drained frame.
    pub(crate) fn qsa_attn(&self, call: QsaAttnCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.qsa_attn(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes `qsa_attn_split_{f16,f32}` followed by `qsa_attn_combine` into the frame.
    pub(crate) fn qsa_attn(&mut self, call: QsaAttnCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = validate(shared, &call)?;
        let split_name = if call.kv_f32 {
            "qsa_attn_split_f32"
        } else {
            "qsa_attn_split_f16"
        };
        let split_k = shared.kernel(split_name, SOURCE)?;
        let combine_k = shared.kernel("qsa_attn_combine", SOURCE)?;
        let mut flags = 0u32;
        if call.pos.is_some() {
            flags |= FLAG_HAS_POS;
        }
        if call.status.is_some() {
            flags |= FLAG_HAS_STATUS;
        }
        let pos_binding = match call.pos.as_ref() {
            Some(pos) => pos.binding(),
            None => call.chosen.binding(),
        };
        let status_binding = match call.status.as_ref() {
            Some(status) => status.binding(),
            None => call.out.binding(),
        };
        let params = pack_params(call.shape, call.ld, call.pos0, call.scale, flags);
        let split_b = [
            call.q.binding(),
            call.k_cache.binding(),
            call.v_cache.binding(),
            call.chosen.binding(),
            pos_binding,
            call.part.binding(),
        ];
        self.encode(
            &split_k,
            &split_b,
            &params,
            plan.split_grid,
            plan.split_tg,
            1,
        )?;
        let combine_b = [
            call.proj.binding(),
            call.chosen.binding(),
            pos_binding,
            call.part.binding(),
            call.out.binding(),
            status_binding,
        ];
        self.encode(
            &combine_k,
            &combine_b,
            &params,
            plan.combine_grid,
            [QSA_ATTN_HEAD, 1, 1],
            1,
        )
    }
}
