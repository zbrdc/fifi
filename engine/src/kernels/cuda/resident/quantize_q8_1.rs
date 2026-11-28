//! The q8_1 quantize of activation rows for the MMVQ matvec kernels: one launch of the engine's
//! own kernel per call (the vendored `quantize_q8_1` until 2026-11-28).
//!
//! [`CudaContext::quantize_q8_1`] queues the kernel on a [`DeviceStream`] and returns when it is
//! queued. It allocates nothing, copies nothing and never synchronizes. The output holds one
//! `block_q8_1` row per input row, padded to [`MATRIX_ROW_PADDING`] (512) values; the kernel
//! writes the zero tail of the padding itself, so a later matvec over the padded width is
//! unaffected by stale bytes beyond the live part (test 9 pins this).
//!
//! The block rule is the engine's own, the writer the fused producers share
//! (`native/resident/q8_1_store.cuh`), in IEEE arithmetic: per 32 values `d = amax/127` and
//! `q = roundf(x/d)` (0 when `amax` is 0), stored as halves, and `s` is the raw f32 SUM OF THE
//! INPUTS reduced by the warp's fixed order (xor offsets 16, 8, 4, 2, 1). The device test asserts
//! the bytes against the host model of that rule.
//!
//! Every refusal is a `BadRequest` and happens before any native call. In order: the backend is
//! usable; `k` is a multiple of 32; `ncols` is in `1..=64`; `x` holds `ncols * k` floats and `y`
//! holds [`q8_1_bytes`] bytes, both 4-byte aligned; `y` overlaps no byte of `x`. A refused call
//! changes nothing.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::quantize_q8_1::{QuantizeRaw, quantize_q8_1_launch};

/// Values per row are padded up to this (the vendored `MATRIX_ROW_PADDING`).
pub(crate) const MATRIX_ROW_PADDING: usize = 512;
/// Maximum rows per launch, matching the native entry's `ncols` guard.
pub(crate) const MAX_ROWS: usize = 64;

pub(crate) struct QuantizeCall<'b> {
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) k: usize,
    pub(crate) ncols: usize,
}

/// Bytes of the `block_q8_1` output of `ncols` rows of `k` values: each row padded to a multiple
/// of [`MATRIX_ROW_PADDING`] values, one 36-byte block per 32 values. Returns `None` on overflow.
pub(crate) fn q8_1_bytes(k: usize, ncols: usize) -> Option<usize> {
    let blocks = k.checked_add(MATRIX_ROW_PADDING - 1)? & !(MATRIX_ROW_PADDING - 1);
    blocks.checked_div(32)?.checked_mul(36)?.checked_mul(ncols)
}

fn quantize_needs(k: usize, ncols: usize) -> Option<(usize, usize)> {
    let x = k.checked_mul(ncols)?.checked_mul(4)?;
    Some((x, q8_1_bytes(k, ncols)?))
}

impl CudaContext {
    pub(crate) fn quantize_q8_1(
        &self,
        stream: &DeviceStream,
        call: QuantizeCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_quantize(&call)?;
        self.launch_on(stream, |stream_raw| quantize_q8_1_launch(stream_raw, &raw))
    }

    /// Quantize an arbitrary positive number of rows as ordered native-size launches.
    /// The whole input and output are checked for overlap before any launch, including
    /// cross-chunk overlap. The original single-launch interface keeps its native row limit.
    #[cfg_attr(not(test), allow(dead_code, reason = "staged for GGUF routed decode"))]
    pub(crate) fn quantize_q8_1_rows(
        &self,
        stream: &DeviceStream,
        call: QuantizeCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        self.raw_range(&call.x)?;
        self.raw_range(&call.y)?;
        if call.k == 0 || !call.k.is_multiple_of(32) || call.ncols == 0 {
            return Err(EngError::BadRequest(
                "invalid CUDA quantize row geometry".into(),
            ));
        }
        let (x_need, y_need) = quantize_needs(call.k, call.ncols)
            .ok_or_else(|| EngError::BadRequest("the CUDA quantize size overflows".into()))?;
        require_fit("x", &call.x, x_need, 4)?;
        require_fit("y", &call.y, y_need, 4)?;
        require_apart(
            &Claim::of("y", &call.y, y_need),
            &Claim::of("x", &call.x, x_need),
        )?;
        let x_row = call
            .k
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("the CUDA quantize size overflows".into()))?;
        let y_row = q8_1_bytes(call.k, 1)
            .ok_or_else(|| EngError::BadRequest("the CUDA quantize size overflows".into()))?;
        let mut plans = Vec::new();
        for first in (0..call.ncols).step_by(MAX_ROWS) {
            let rows = (call.ncols - first).min(MAX_ROWS);
            let chunk = QuantizeCall {
                x: call
                    .x
                    .buffer()
                    .range(call.x.offset() + first * x_row, rows * x_row)?,
                y: call
                    .y
                    .buffer()
                    .range(call.y.offset() + first * y_row, rows * y_row)?,
                k: call.k,
                ncols: rows,
            };
            plans.push(self.plan_quantize(&chunk)?);
        }
        for raw in &plans {
            self.launch_on(stream, |stream_raw| quantize_q8_1_launch(stream_raw, raw))?;
        }
        Ok(())
    }

    pub(super) fn plan_quantize<'b>(
        &self,
        call: &QuantizeCall<'b>,
    ) -> Result<QuantizeRaw<'b>, EngError> {
        let (x_raw, y_raw) = (self.raw_range(&call.x)?, self.raw_range(&call.y)?);
        if call.k == 0 || !call.k.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "the CUDA quantize needs k as a multiple of 32, got {}",
                call.k
            )));
        }
        if !(1..=MAX_ROWS).contains(&call.ncols) {
            return Err(EngError::BadRequest(format!(
                "the CUDA quantize takes 1 to {MAX_ROWS} rows, got {}",
                call.ncols
            )));
        }
        let (x_need, y_need) = quantize_needs(call.k, call.ncols)
            .ok_or_else(|| EngError::BadRequest("the CUDA quantize size overflows".to_owned()))?;
        require_fit("x", &call.x, x_need, 4)?;
        require_fit("y", &call.y, y_need, 4)?;
        require_apart(
            &Claim::of("y", &call.y, y_need),
            &Claim::of("x", &call.x, x_need),
        )?;
        Ok(QuantizeRaw {
            x: x_raw,
            y: y_raw,
            k: call.k,
            ncols: call.ncols,
        })
    }
}

#[cfg(test)]
pub(crate) fn cpu_q8_1(row: &[f32]) -> (Vec<f32>, Vec<f32>) {
    fn f16_round(v: f32) -> f32 {
        let exponent = ((v.abs().to_bits() >> 23) & 0xff) as i32 - 127;
        let ulp = 2f32.powi(exponent.max(-14) - 10);
        (v / ulp).round_ties_even() * ulp
    }
    let mut back = vec![0.0; row.len()];
    let mut scales = Vec::with_capacity(row.len() / 32);
    assert_eq!(
        row.len() % 32,
        0,
        "a q8_1 row is whole 32-value blocks, got {}",
        row.len()
    );
    let (blocks, _) = row.as_chunks::<32>();
    let (outs, _) = back.as_chunks_mut::<32>();
    for (values, out) in blocks.iter().zip(outs) {
        let amax = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let kept = f16_round(d);
        scales.push(kept);
        for (v, o) in values.iter().zip(out) {
            *o = if amax == 0.0 {
                0.0
            } else {
                kept * (v / d).round()
            };
        }
    }
    (back, scales)
}

#[cfg(test)]
mod tests;
