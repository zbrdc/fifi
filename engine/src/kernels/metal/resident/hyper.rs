//! Hyper-connection (four-branch gated residual) Metal dispatches.
//!
//! Mirrors the CUDA `hyper` contract across `F16`, `Bf16`, and `Q80AndF16` weights.
//! Every validation rule returns `BadRequest` before any native call so invalid arguments never
//! latch the Metal backend terminal.

#![allow(
    dead_code,
    reason = "wired into shared Metal Site::Gated in a follow-up slice"
)]

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/hyper.metal");

const NORM_THREADS: usize = 256;
const DOWN_THREADS: usize = 128;
const UP_WARPS: usize = 8;
const UP_THREADS: usize = UP_WARPS * 32;
const APPLY_THREADS: usize = 256;

const HYPER_MAX_M: usize = 32_768;
const HYPER_MAX_BRANCHES: usize = 16;
const HYPER_MAX_HIDDEN: usize = 65_536;
const HYPER_MAX_WIDTH: usize = 1 << 18;
const HYPER_MAX_RANK: usize = 4_096;
const HYPER_Q80_BLOCK: usize = 32;

const F32_BYTES: usize = 4;
const HALF_BYTES: usize = 2;
const Q80_BYTES: usize = 34;

/// Weight encoding of one hyper-connection site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HyperDtype {
    F16,
    Bf16,
    /// GGUF Q8_0 matrices for `down` and `up` with F16 `norm` and `inject` vectors.
    Q80AndF16,
}

/// Geometry of a hyper-connection read or apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HyperShape {
    pub(crate) m: usize,
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) rank: usize,
}

/// Dense weights of one hyper-connection site.
pub(crate) struct HyperWeights<'b> {
    pub(crate) dtype: HyperDtype,
    pub(crate) norm: DeviceRange<'b>,
    pub(crate) down: DeviceRange<'b>,
    pub(crate) up: DeviceRange<'b>,
    pub(crate) inject: Option<DeviceRange<'b>>,
}

/// Caller scratch ranges for one hyper-connection read.
pub(crate) struct HyperScratch<'b> {
    pub(crate) normed: DeviceRange<'b>,
    pub(crate) low: DeviceRange<'b>,
    pub(crate) mix: DeviceRange<'b>,
}

/// Arguments of one hyper-connection read dispatch sequence.
pub(crate) struct HyperReadCall<'b> {
    pub(crate) shape: HyperShape,
    pub(crate) eps: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) weights: HyperWeights<'b>,
    pub(crate) scratch: HyperScratch<'b>,
    pub(crate) mixed: DeviceRange<'b>,
    pub(crate) gate: Option<DeviceRange<'b>>,
}

/// Arguments of one in-place hyper-connection apply.
pub(crate) struct HyperApplyCall<'b> {
    pub(crate) shape: HyperShape,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) block: DeviceRange<'b>,
}

/// Arguments of one out-of-place stream-mixing hyper-connection apply.
pub(crate) struct HyperMixApplyCall<'b> {
    pub(crate) shape: HyperShape,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) mix: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) block: DeviceRange<'b>,
}

/// Required byte sizes of each range in a hyper-connection read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HyperReadBytes {
    pub(crate) x: usize,
    pub(crate) norm_w: usize,
    pub(crate) down: usize,
    pub(crate) up: usize,
    pub(crate) inject: usize,
    pub(crate) normed: usize,
    pub(crate) low: usize,
    pub(crate) mix: usize,
    pub(crate) mixed: usize,
    pub(crate) gate: usize,
}

struct ReadKernels {
    norm: &'static str,
    down: &'static str,
    inject: &'static str,
    up_combine: &'static str,
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("metal hyper: {what}"))
}

fn mul(a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b).ok_or_else(|| bad("a size overflows"))
}

fn pack_u32_4(a: u32, b: u32, c: u32, d: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a.to_le_bytes());
    out[4..8].copy_from_slice(&b.to_le_bytes());
    out[8..12].copy_from_slice(&c.to_le_bytes());
    out[12..16].copy_from_slice(&d.to_le_bytes());
    out
}

fn kernels_for(dtype: HyperDtype) -> ReadKernels {
    match dtype {
        HyperDtype::F16 => ReadKernels {
            norm: "hyper_norm_f16",
            down: "hyper_down_f16",
            inject: "hyper_inject_f16",
            up_combine: "hyper_up_combine_f16",
        },
        HyperDtype::Bf16 => ReadKernels {
            norm: "hyper_norm_bf16",
            down: "hyper_down_bf16",
            inject: "hyper_inject_bf16",
            up_combine: "hyper_up_combine_bf16",
        },
        HyperDtype::Q80AndF16 => ReadKernels {
            norm: "hyper_norm_f16",
            down: "hyper_down_q80",
            inject: "hyper_inject_f16",
            up_combine: "hyper_up_combine_q80",
        },
    }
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

fn check_dims(shape: HyperShape) -> Result<usize, EngError> {
    let valid_m = (1..=HYPER_MAX_M).contains(&shape.m);
    let valid_b = (1..=HYPER_MAX_BRANCHES).contains(&shape.branches);
    let valid_h = (1..=HYPER_MAX_HIDDEN).contains(&shape.hidden);
    if !valid_m || !valid_b || !valid_h {
        return Err(bad("shape dimensions are out of bounds"));
    }
    let width = mul(shape.branches, shape.hidden)?;
    if width > HYPER_MAX_WIDTH {
        return Err(bad("width exceeds maximum"));
    }
    Ok(width)
}

/// Returns the required byte size of each range for `shape` with `dtype` weights.
pub(crate) fn read_bytes(shape: HyperShape, dtype: HyperDtype) -> Result<HyperReadBytes, EngError> {
    let width = check_dims(shape)?;
    if !(1..=HYPER_MAX_RANK).contains(&shape.rank) {
        return Err(bad("rank must be in 1..=4096"));
    }
    if dtype == HyperDtype::Q80AndF16
        && (!width.is_multiple_of(HYPER_Q80_BLOCK) || !shape.rank.is_multiple_of(HYPER_Q80_BLOCK))
    {
        return Err(bad("Q80AndF16 requires width and rank multiples of 32"));
    }
    let matrix = match dtype {
        HyperDtype::F16 | HyperDtype::Bf16 => mul(mul(shape.rank, width)?, HALF_BYTES)?,
        HyperDtype::Q80AndF16 => mul(mul(shape.rank, width / HYPER_Q80_BLOCK)?, Q80_BYTES)?,
    };
    let mw = mul(shape.m, width)?;
    Ok(HyperReadBytes {
        x: mul(mw, F32_BYTES)?,
        norm_w: mul(width, HALF_BYTES)?,
        down: matrix,
        up: matrix,
        inject: mul(mul(shape.branches, width)?, HALF_BYTES)?,
        normed: mul(mw, F32_BYTES)?,
        low: mul(mul(shape.m, shape.rank)?, F32_BYTES)?,
        mix: mul(mw, F32_BYTES)?,
        mixed: mul(mul(shape.m, shape.hidden)?, F32_BYTES)?,
        gate: mul(mul(shape.m, shape.branches)?, F32_BYTES)?,
    })
}

/// Returns required byte sizes for `shape` assuming F16 weights.
pub(crate) fn hyper_read_bytes(shape: HyperShape) -> Result<HyperReadBytes, EngError> {
    read_bytes(shape, HyperDtype::F16)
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

fn validate_read(shared: &Shared, call: &HyperReadCall<'_>) -> Result<usize, EngError> {
    if !call.eps.is_finite() || call.eps < 0.0 {
        return Err(bad("eps must be finite and non-negative"));
    }
    if call.weights.inject.is_some() != call.gate.is_some() {
        return Err(bad("inject and gate must both be present or both absent"));
    }
    let s = call.shape;
    let need = read_bytes(s, call.weights.dtype)?;
    let width = s.branches * s.hidden;
    check_grid([NORM_THREADS, s.branches, s.m])?;
    check_grid([DOWN_THREADS, s.rank, s.m])?;
    if call.weights.inject.is_some() {
        check_grid([DOWN_THREADS, s.branches, s.m])?;
    }
    check_grid([UP_THREADS, s.hidden.div_ceil(UP_WARPS), s.m])?;
    require_range(shared, "x", &call.x, need.x, RANGE_ALIGN)?;
    require_range(shared, "norm", &call.weights.norm, need.norm_w, RANGE_ALIGN)?;
    require_range(shared, "down", &call.weights.down, need.down, RANGE_ALIGN)?;
    require_range(shared, "up", &call.weights.up, need.up, RANGE_ALIGN)?;
    require_range(
        shared,
        "normed",
        &call.scratch.normed,
        need.normed,
        RANGE_ALIGN,
    )?;
    require_range(shared, "low", &call.scratch.low, need.low, RANGE_ALIGN)?;
    require_range(shared, "mix", &call.scratch.mix, need.mix, RANGE_ALIGN)?;
    require_range(shared, "mixed", &call.mixed, need.mixed, RANGE_ALIGN)?;
    let mut written = vec![
        &call.scratch.normed,
        &call.scratch.low,
        &call.scratch.mix,
        &call.mixed,
    ];
    let mut reads = vec![
        &call.x,
        &call.weights.norm,
        &call.weights.down,
        &call.weights.up,
    ];
    if let (Some(inject), Some(gate)) = (call.weights.inject.as_ref(), call.gate.as_ref()) {
        require_range(shared, "inject", inject, need.inject, RANGE_ALIGN)?;
        require_range(shared, "gate", gate, need.gate, RANGE_ALIGN)?;
        reads.push(inject);
        written.push(gate);
    }
    check_written_disjoint(&written, &reads)?;
    Ok(width)
}

fn validate_apply(shared: &Shared, call: &HyperApplyCall<'_>) -> Result<usize, EngError> {
    let width = check_dims(call.shape)?;
    check_grid([
        width.div_ceil(APPLY_THREADS) * APPLY_THREADS,
        call.shape.m,
        1,
    ])?;
    let x_bytes = mul(mul(call.shape.m, width)?, F32_BYTES)?;
    let gate_bytes = mul(mul(call.shape.m, call.shape.branches)?, F32_BYTES)?;
    let block_bytes = mul(mul(call.shape.m, call.shape.hidden)?, F32_BYTES)?;
    require_range(shared, "x", &call.x, x_bytes, RANGE_ALIGN)?;
    require_range(shared, "gate", &call.gate, gate_bytes, RANGE_ALIGN)?;
    require_range(shared, "block", &call.block, block_bytes, RANGE_ALIGN)?;
    check_written_disjoint(&[&call.x], &[&call.gate, &call.block])?;
    Ok(width)
}

fn validate_mix_apply(shared: &Shared, call: &HyperMixApplyCall<'_>) -> Result<usize, EngError> {
    let width = check_dims(call.shape)?;
    check_grid([
        width.div_ceil(APPLY_THREADS) * APPLY_THREADS,
        call.shape.m,
        1,
    ])?;
    let x_bytes = mul(mul(call.shape.m, width)?, F32_BYTES)?;
    let bb = mul(call.shape.branches, call.shape.branches)?;
    let mix_bytes = mul(mul(call.shape.m, bb)?, F32_BYTES)?;
    let gate_bytes = mul(mul(call.shape.m, call.shape.branches)?, F32_BYTES)?;
    let block_bytes = mul(mul(call.shape.m, call.shape.hidden)?, F32_BYTES)?;
    require_range(shared, "x", &call.x, x_bytes, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, x_bytes, RANGE_ALIGN)?;
    require_range(shared, "mix", &call.mix, mix_bytes, RANGE_ALIGN)?;
    require_range(shared, "gate", &call.gate, gate_bytes, RANGE_ALIGN)?;
    require_range(shared, "block", &call.block, block_bytes, RANGE_ALIGN)?;
    check_written_disjoint(&[&call.out], &[&call.x, &call.mix, &call.gate, &call.block])?;
    Ok(width)
}

impl MetalContext {
    /// Runs a hyper-connection read in a single drained frame.
    pub(crate) fn hyper_read(&self, call: HyperReadCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hyper_read(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs an in-place hyper-connection apply in a single drained frame.
    pub(crate) fn hyper_apply(&self, call: HyperApplyCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hyper_apply(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs an out-of-place stream-mixing hyper-connection apply in a single drained frame.
    pub(crate) fn hyper_mix_apply(&self, call: HyperMixApplyCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hyper_mix_apply(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes the norm, down, optional inject, and up-combine kernels into the frame.
    pub(crate) fn hyper_read(&mut self, call: HyperReadCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let width = validate_read(shared, &call)?;
        let names = kernels_for(call.weights.dtype);
        let norm_k = shared.kernel(names.norm, SOURCE)?;
        let down_k = shared.kernel(names.down, SOURCE)?;
        let inject_k = match call.weights.inject {
            Some(_) => Some(shared.kernel(names.inject, SOURCE)?),
            None => None,
        };
        let up_k = shared.kernel(names.up_combine, SOURCE)?;

        let s = call.shape;
        let norm_p = pack_u32_4(
            call.eps.to_bits(),
            s.m as u32,
            s.branches as u32,
            s.hidden as u32,
        );
        let norm_b = [
            call.x.binding(),
            call.weights.norm.binding(),
            call.scratch.normed.binding(),
        ];
        self.encode(
            &norm_k,
            &norm_b,
            &norm_p,
            [NORM_THREADS, s.branches, s.m],
            [NORM_THREADS, 1, 1],
            1,
        )?;

        let down_p = pack_u32_4(s.m as u32, s.branches as u32, width as u32, s.rank as u32);
        let down_b = [
            call.scratch.normed.binding(),
            call.weights.down.binding(),
            call.scratch.low.binding(),
        ];
        self.encode(
            &down_k,
            &down_b,
            &down_p,
            [DOWN_THREADS, s.rank, s.m],
            [DOWN_THREADS, 1, 1],
            1,
        )?;

        if let (Some(k), Some(inject), Some(gate)) = (inject_k, call.weights.inject, call.gate) {
            let inj_p = pack_u32_4(
                s.m as u32,
                s.branches as u32,
                width as u32,
                s.branches as u32,
            );
            let inj_b = [
                call.scratch.normed.binding(),
                inject.binding(),
                gate.binding(),
            ];
            self.encode(
                &k,
                &inj_b,
                &inj_p,
                [DOWN_THREADS, s.branches, s.m],
                [DOWN_THREADS, 1, 1],
                1,
            )?;
        }

        let up_p = pack_u32_4(
            s.m as u32,
            s.branches as u32,
            s.hidden as u32,
            s.rank as u32,
        );
        let up_b = [
            call.scratch.low.binding(),
            call.weights.up.binding(),
            call.scratch.normed.binding(),
            call.scratch.mix.binding(),
            call.mixed.binding(),
        ];
        let up_grid: Grid = [UP_THREADS, s.hidden.div_ceil(UP_WARPS), s.m];
        self.encode(&up_k, &up_b, &up_p, up_grid, [UP_THREADS, 1, 1], 1)
    }

    /// Encodes one in-place hyper-connection apply into the frame.
    pub(crate) fn hyper_apply(&mut self, call: HyperApplyCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let width = validate_apply(shared, &call)?;
        let kernel = shared.kernel("hyper_apply", SOURCE)?;
        let s = call.shape;
        let params = pack_u32_4(s.m as u32, s.branches as u32, s.hidden as u32, 0);
        let bound = [call.x.binding(), call.gate.binding(), call.block.binding()];
        let grid: Grid = [width.div_ceil(APPLY_THREADS) * APPLY_THREADS, s.m, 1];
        self.encode(&kernel, &bound, &params, grid, [APPLY_THREADS, 1, 1], 1)
    }

    /// Encodes one out-of-place stream-mixing hyper-connection apply into the frame.
    pub(crate) fn hyper_mix_apply(&mut self, call: HyperMixApplyCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let width = validate_mix_apply(shared, &call)?;
        let kernel = shared.kernel("hyper_mix_apply", SOURCE)?;
        let s = call.shape;
        let params = pack_u32_4(s.m as u32, s.branches as u32, s.hidden as u32, 0);
        let bound = [
            call.x.binding(),
            call.out.binding(),
            call.mix.binding(),
            call.gate.binding(),
            call.block.binding(),
        ];
        let grid: Grid = [width.div_ceil(APPLY_THREADS) * APPLY_THREADS, s.m, 1];
        self.encode(&kernel, &bound, &params, grid, [APPLY_THREADS, 1, 1], 1)
    }
}
