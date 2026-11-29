//! Generalized Apple Neural Engine (ANE) runtime for Metal+ANE co-execution on Apple Silicon.
//!
//! Provides:
//! - [`AneSurface`]: page-aligned `IOSurface` shareable zero-copy with `MetalContext::wrap_iosurface`,
//! - [`AneProgram`]: compiled MIL 1x1 `conv` programs for dense linear and fused SwiGLU MLPs,
//! - [`AneWorker`] / [`AneTicket`]: `Send` async worker overlapping ANE execution with Metal GPU.
#![allow(
    dead_code,
    unused_imports,
    reason = "staged ANE runtime for Metal+ANE co-execution"
)]

mod native;
#[cfg(test)]
mod tests;
mod worker;

use std::ffi::c_void;

use half::f16;

use crate::EngError;

pub(crate) use worker::{AneTicket, AneWorker};

/// Minimum ANE spatial dimension (`S >= 32`) required by Apple Neural Engine MIL compilation.
pub(crate) const MIN_ANE_SPATIAL: usize = 32;

/// Returns `true` when Apple Neural Engine private classes and required selectors are available.
pub(crate) fn ane_available() -> bool {
    native::is_available()
}

/// Page-aligned `IOSurface` storing channel-major FP16 `[1, channels, 1, spatial]` data.
///
/// Can be bound directly into Metal via `MetalContext::wrap_iosurface` with zero copy.
pub(crate) struct AneSurface {
    raw: native::RawSurface,
    channels: usize,
    spatial: usize,
}

impl AneSurface {
    pub(crate) fn new(channels: usize, spatial: usize) -> Result<Self, EngError> {
        if channels == 0 || spatial < MIN_ANE_SPATIAL {
            return Err(EngError::BadRequest(format!(
                "invalid ANE surface dims: channels={channels} spatial={spatial} (min {MIN_ANE_SPATIAL})"
            )));
        }
        let bytes = channels
            .checked_mul(spatial)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| EngError::BadRequest("ANE surface byte size overflows".to_owned()))?;
        let raw = native::RawSurface::new(bytes)?;
        Ok(Self {
            raw,
            channels,
            spatial,
        })
    }

    pub(crate) fn channels(&self) -> usize {
        self.channels
    }

    pub(crate) fn spatial(&self) -> usize {
        self.spatial
    }

    pub(crate) fn alloc_bytes(&self) -> usize {
        self.raw.alloc_bytes()
    }

    /// Raw `IOSurfaceRef` pointer for zero-copy binding into `MetalContext::wrap_iosurface`.
    pub(crate) fn iosurface_ptr(&self) -> *mut c_void {
        self.raw.raw_ptr()
    }

    /// Host-writes row-major `[rows, channels]` f32 data into channel-major `[channels, spatial]` FP16.
    pub(crate) fn write_f32_rows(&self, src: &[f32], rows: usize) -> Result<(), EngError> {
        self.raw
            .write_f32_to_f16(src, rows, self.channels, self.spatial)
    }

    /// Host-reads channel-major `[channels, spatial]` FP16 data into row-major `[rows, channels]` f32.
    pub(crate) fn read_f32_rows(&self, dst: &mut [f32], rows: usize) -> Result<(), EngError> {
        self.raw
            .read_f16_to_f32(dst, rows, self.channels, self.spatial)
    }
}

/// Compiled, loaded Apple Neural Engine MIL program.
pub(crate) struct AneProgram {
    raw: native::RawProgram,
    in_dim: usize,
    out_dim: usize,
    spatial: usize,
}

impl AneProgram {
    /// Compiles a dense linear projection `y = x @ W^T` (`W` row-major `[out_dim, in_dim]` FP16).
    pub(crate) fn linear_f16(
        in_dim: usize,
        out_dim: usize,
        spatial: usize,
        weight_f16: &[u16],
    ) -> Result<Self, EngError> {
        if in_dim == 0 || out_dim == 0 || spatial < MIN_ANE_SPATIAL {
            return Err(EngError::BadRequest(format!(
                "invalid ANE linear shape: in={in_dim} out={out_dim} spatial={spatial}"
            )));
        }
        let raw = native::RawProgram::linear_f16(in_dim, out_dim, spatial, weight_f16)?;
        Ok(Self {
            raw,
            in_dim,
            out_dim,
            spatial,
        })
    }

    /// Compiles a dense linear projection from f32 row-major `[out_dim, in_dim]` weights.
    pub(crate) fn linear_f32(
        in_dim: usize,
        out_dim: usize,
        spatial: usize,
        weight_f32: &[f32],
    ) -> Result<Self, EngError> {
        let w16: Vec<u16> = weight_f32
            .iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        Self::linear_f16(in_dim, out_dim, spatial, &w16)
    }

    /// Compiles a fused SwiGLU MLP `down(silu(gate(x)) * up(x))` with optional Qwen3.6 scalar
    /// gate `sigmoid(x @ w_scale)` in ONE ANE evaluation.
    pub(crate) fn swiglu_mlp_f16(
        hidden: usize,
        inter: usize,
        spatial: usize,
        w_gate_f16: &[u16],
        w_up_f16: &[u16],
        w_down_f16: &[u16],
        w_scale_f16: Option<&[u16]>,
    ) -> Result<Self, EngError> {
        if hidden == 0 || inter == 0 || spatial < MIN_ANE_SPATIAL {
            return Err(EngError::BadRequest(format!(
                "invalid ANE SwiGLU shape: hidden={hidden} inter={inter} spatial={spatial}"
            )));
        }
        let raw = native::RawProgram::swiglu_mlp_f16(
            hidden,
            inter,
            spatial,
            w_gate_f16,
            w_up_f16,
            w_down_f16,
            w_scale_f16,
        )?;
        Ok(Self {
            raw,
            in_dim: hidden,
            out_dim: hidden,
            spatial,
        })
    }

    /// Compiles a fused SwiGLU MLP from f32 row-major weights.
    pub(crate) fn swiglu_mlp_f32(
        hidden: usize,
        inter: usize,
        spatial: usize,
        w_gate_f32: &[f32],
        w_up_f32: &[f32],
        w_down_f32: &[f32],
        w_scale_f32: Option<&[f32]>,
    ) -> Result<Self, EngError> {
        let to_f16 =
            |s: &[f32]| -> Vec<u16> { s.iter().map(|&v| f16::from_f32(v).to_bits()).collect() };
        let wg = to_f16(w_gate_f32);
        let wu = to_f16(w_up_f32);
        let wd = to_f16(w_down_f32);
        let ws = w_scale_f32.map(to_f16);
        Self::swiglu_mlp_f16(hidden, inter, spatial, &wg, &wu, &wd, ws.as_deref())
    }

    pub(crate) fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub(crate) fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub(crate) fn spatial(&self) -> usize {
        self.spatial
    }

    /// Synchronously evaluates the compiled program over `(input, output)` surfaces, returning
    /// ANE hardware elapsed nanoseconds.
    pub(crate) fn eval_sync(
        &self,
        input: &AneSurface,
        output: &AneSurface,
    ) -> Result<u64, EngError> {
        if input.channels() != self.in_dim
            || input.spatial() != self.spatial
            || output.channels() != self.out_dim
            || output.spatial() != self.spatial
        {
            return Err(EngError::BadRequest(format!(
                "ANE surface dims mismatch: expected in=({},{}) out=({},{}), got in=({},{}) out=({},{})",
                self.in_dim,
                self.spatial,
                self.out_dim,
                self.spatial,
                input.channels(),
                input.spatial(),
                output.channels(),
                output.spatial()
            )));
        }
        self.raw.eval(&input.raw, &output.raw)
    }
}
