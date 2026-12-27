//! Per-layer-embedding Metal dispatches matching the CUDA `ple_block` contract.
//!
//! Provides IQ4_NL row decode, gated RMS normalization against the residual stream, and causal
//! convolution with an in-place ring. Every validation rule returns `BadRequest` before any
//! native call so the Metal backend never latches terminal on invalid arguments.

#![allow(
    dead_code,
    reason = "wired into shared Metal step::input_rows in a follow-up slice"
)]

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/ple_block.metal");
const ROWS_KERNEL: &str = "ple_rows";
const GATE_KERNEL: &str = "ple_gate";
const CONV_KERNEL: &str = "ple_conv";

const THREADS: usize = 256;
const IQ4_BLOCK_BYTES: usize = 18;
const IQ4_BLOCK_VALUES: usize = 32;
const F32_BYTES: usize = 4;

/// Decodes `rows` rows of `head_dim` IQ4_NL values into `out`, scaled by `scale`.
#[derive(Clone, Copy)]
pub(crate) struct PleRowsCall<'b> {
    pub(crate) out: DeviceRange<'b>,
    pub(crate) raw: DeviceRange<'b>,
    pub(crate) scale: f32,
    pub(crate) rows: usize,
    pub(crate) head_dim: usize,
}

/// Applies the PLE gate for one token across `branches` branches of `hidden` values.
#[derive(Clone, Copy)]
pub(crate) struct PleGateCall<'b> {
    pub(crate) keys: DeviceRange<'b>,
    pub(crate) hyper: DeviceRange<'b>,
    pub(crate) value: DeviceRange<'b>,
    pub(crate) norm_key: DeviceRange<'b>,
    pub(crate) norm_query: DeviceRange<'b>,
    pub(crate) norm_conv: DeviceRange<'b>,
    pub(crate) gated: DeviceRange<'b>,
    pub(crate) normed: DeviceRange<'b>,
    pub(crate) eps: f32,
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
}

/// Advances the PLE causal convolution for one token over `width` channels.
/// Updates `ring` in place.
#[derive(Clone, Copy)]
pub(crate) struct PleConvCall<'b> {
    pub(crate) gated: DeviceRange<'b>,
    pub(crate) normed: DeviceRange<'b>,
    pub(crate) conv: DeviceRange<'b>,
    pub(crate) ring: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) width: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) ngram: usize,
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("ple block: {what}"))
}

fn product(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(|| bad("a size overflows"))
}

fn all_apart(ranges: &[&DeviceRange<'_>]) -> Result<(), EngError> {
    for (i, a) in ranges.iter().enumerate() {
        for b in &ranges[..i] {
            if overlaps(a, b) {
                return Err(bad("output or ring range overlaps another range"));
            }
        }
    }
    Ok(())
}

fn pack_u32_3(a: u32, b: u32, c: u32) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&a.to_le_bytes());
    out[4..8].copy_from_slice(&b.to_le_bytes());
    out[8..12].copy_from_slice(&c.to_le_bytes());
    out
}

fn pack_f32_u32_2(a: f32, b: u32, c: u32) -> [u8; 12] {
    pack_u32_3(a.to_bits(), b, c)
}

fn plan_rows(
    shared: &Shared,
    call: &PleRowsCall<'_>,
) -> Result<([Binding; 2], [u8; 12]), EngError> {
    if !call.head_dim.is_multiple_of(IQ4_BLOCK_VALUES)
        || !(32..=8192).contains(&call.head_dim)
        || !(1..=65_536).contains(&call.rows)
        || !call.scale.is_finite()
    {
        return Err(bad(
            "rows need a head size of 32 to 8192 in whole blocks, 1 to 65536 rows, and a finite scale",
        ));
    }
    let out_bytes = product(&[call.rows, call.head_dim, F32_BYTES])?;
    let raw_bytes = product(&[call.rows, call.head_dim / IQ4_BLOCK_VALUES, IQ4_BLOCK_BYTES])?;
    require_range(shared, "out", &call.out, out_bytes, RANGE_ALIGN)?;
    require_range(shared, "raw", &call.raw, raw_bytes, RANGE_ALIGN)?;
    if overlaps(&call.out, &call.raw) {
        return Err(bad("out overlaps raw"));
    }
    Ok((
        [call.out.binding(), call.raw.binding()],
        pack_f32_u32_2(call.scale, call.rows as u32, call.head_dim as u32),
    ))
}

fn plan_gate(
    shared: &Shared,
    call: &PleGateCall<'_>,
) -> Result<([Binding; 8], [u8; 12]), EngError> {
    if !(1..=64).contains(&call.branches)
        || !(1..=(1 << 20)).contains(&call.hidden)
        || !call.eps.is_finite()
        || call.eps < 0.0
    {
        return Err(bad(
            "the gate needs 1 to 64 branches, a hidden size of 1 to 2^20, and a finite non-negative epsilon",
        ));
    }
    let width_bytes = product(&[call.branches, call.hidden, F32_BYTES])?;
    let value_bytes = product(&[call.hidden, F32_BYTES])?;
    for (name, range) in [
        ("keys", &call.keys),
        ("hyper", &call.hyper),
        ("norm_key", &call.norm_key),
        ("norm_query", &call.norm_query),
        ("norm_conv", &call.norm_conv),
        ("gated", &call.gated),
        ("normed", &call.normed),
    ] {
        require_range(shared, name, range, width_bytes, RANGE_ALIGN)?;
    }
    require_range(shared, "value", &call.value, value_bytes, RANGE_ALIGN)?;
    let reads = [
        &call.keys,
        &call.hyper,
        &call.value,
        &call.norm_key,
        &call.norm_query,
        &call.norm_conv,
    ];
    for written in [&call.gated, &call.normed] {
        for read in reads {
            if overlaps(written, read) {
                return Err(bad("gated or normed overlaps a read range"));
            }
        }
    }
    if overlaps(&call.gated, &call.normed) {
        return Err(bad("gated overlaps normed"));
    }
    let bound = [
        call.keys.binding(),
        call.hyper.binding(),
        call.value.binding(),
        call.norm_key.binding(),
        call.norm_query.binding(),
        call.norm_conv.binding(),
        call.gated.binding(),
        call.normed.binding(),
    ];
    Ok((
        bound,
        pack_f32_u32_2(call.eps, call.branches as u32, call.hidden as u32),
    ))
}

fn plan_conv(
    shared: &Shared,
    call: &PleConvCall<'_>,
) -> Result<([Binding; 5], [u8; 12]), EngError> {
    if !(1..=(1 << 22)).contains(&call.width)
        || !(2..=16).contains(&call.conv_kernel)
        || !(1..=16).contains(&call.ngram)
    {
        return Err(bad(
            "the convolution needs 1 to 2^22 channels, a kernel of 2 to 16, and an n-gram of 1 to 16",
        ));
    }
    let width_bytes = product(&[call.width, F32_BYTES])?;
    let conv_bytes = product(&[call.width, call.conv_kernel, F32_BYTES])?;
    let ring_bytes = product(&[call.width, call.conv_kernel - 1, call.ngram, F32_BYTES])?;
    require_range(shared, "gated", &call.gated, width_bytes, RANGE_ALIGN)?;
    require_range(shared, "normed", &call.normed, width_bytes, RANGE_ALIGN)?;
    require_range(shared, "conv", &call.conv, conv_bytes, RANGE_ALIGN)?;
    require_range(shared, "ring", &call.ring, ring_bytes, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, width_bytes, RANGE_ALIGN)?;
    all_apart(&[&call.gated, &call.normed, &call.conv, &call.ring, &call.out])?;
    let bound = [
        call.gated.binding(),
        call.normed.binding(),
        call.conv.binding(),
        call.ring.binding(),
        call.out.binding(),
    ];
    Ok((
        bound,
        pack_u32_3(
            call.width as u32,
            call.conv_kernel as u32,
            call.ngram as u32,
        ),
    ))
}

impl MetalContext {
    /// Decodes IQ4_NL PLE rows in a single drained frame.
    pub(crate) fn ple_rows(&self, call: PleRowsCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.ple_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs the PLE gate in a single drained frame.
    pub(crate) fn ple_gate(&self, call: PleGateCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.ple_gate(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs the PLE causal convolution in a single drained frame.
    pub(crate) fn ple_conv(&self, call: PleConvCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.ple_conv(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes one IQ4_NL PLE row decode dispatch into the frame.
    pub(crate) fn ple_rows(&mut self, call: PleRowsCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bound, params) = plan_rows(shared, &call)?;
        let kernel = shared.kernel(ROWS_KERNEL, SOURCE)?;
        let grid: Grid = [THREADS, call.rows, 1];
        self.encode(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes one PLE gate dispatch into the frame.
    pub(crate) fn ple_gate(&mut self, call: PleGateCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bound, params) = plan_gate(shared, &call)?;
        let kernel = shared.kernel(GATE_KERNEL, SOURCE)?;
        let grid: Grid = [THREADS, call.branches, 1];
        self.encode(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes one PLE causal convolution dispatch into the frame.
    pub(crate) fn ple_conv(&mut self, call: PleConvCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bound, params) = plan_conv(shared, &call)?;
        let kernel = shared.kernel(CONV_KERNEL, SOURCE)?;
        let grid: Grid = [call.width.div_ceil(THREADS) * THREADS, 1, 1];
        self.encode(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1)
    }
}
