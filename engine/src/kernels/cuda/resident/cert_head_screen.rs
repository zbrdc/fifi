//! Lossless certified quantized greedy head screening on an explicit [`DeviceStream`].
//!
//! [`CudaContext::cert_head_screen`] screens every vocabulary row at `int8` weight bandwidth using
//! precomputed per-row `f64` quantization residual bounds (`err_l2`, `err_linf`). The function
//! computes sound `[lower, upper]` logit intervals and the global maximum lower bound in `f64`. The
//! function compacts all rows with `upper >= best_lb` into `cand_ids` while recording the full
//! surviving count in `cand_count`.
//!
//! Launch-only: allocates nothing, copies nothing, and never synchronizes. Every refusal is a
//! `BadRequest` raised before any native call.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the resident decode step")
)]

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::cert_head_screen::{
    self as raw, CertHeadScreenRaw, cert_head_screen_launch,
};

/// Byte footprint of the device screening state written by [`CudaContext::cert_head_screen`].
pub(crate) const STATE_BYTES: usize = raw::STATE_BYTES;

/// Byte offsets and extents of a single packed scratch allocation for
/// [`CudaContext::cert_head_screen`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CertHeadScreenScratch {
    pub(crate) bounds_offset: usize,
    pub(crate) bounds_bytes: usize,
    pub(crate) state_offset: usize,
    pub(crate) state_bytes: usize,
    pub(crate) cand_ids_offset: usize,
    pub(crate) cand_ids_bytes: usize,
    pub(crate) cand_count_offset: usize,
    pub(crate) cand_count_bytes: usize,
    pub(crate) total_bytes: usize,
}

impl CertHeadScreenScratch {
    /// Computes overflow-checked offsets and sizes for a packed scratch buffer holding
    /// `bounds_out`, `state`, `cand_ids`, and `cand_count` with all required alignments.
    pub(crate) fn for_shape(vocab: usize, max_candidates: usize) -> Result<Self, EngError> {
        check_vocab_and_candidates(vocab, max_candidates)?;
        let bounds_bytes = vocab
            .checked_mul(2 * size_of::<f64>())
            .ok_or_else(|| bad("bounds_out byte size overflows"))?;
        let state_offset = bounds_bytes;
        let state_bytes = STATE_BYTES;
        let cand_ids_offset = state_offset
            .checked_add(state_bytes)
            .ok_or_else(|| bad("scratch layout overflows"))?;
        let cand_ids_bytes = max_candidates
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| bad("cand_ids byte size overflows"))?;
        let cand_count_offset = cand_ids_offset
            .checked_add(cand_ids_bytes)
            .ok_or_else(|| bad("scratch layout overflows"))?;
        let cand_count_bytes = size_of::<u32>();
        let total_bytes = cand_count_offset
            .checked_add(cand_count_bytes)
            .ok_or_else(|| bad("scratch total byte size overflows"))?;
        Ok(Self {
            bounds_offset: 0,
            bounds_bytes,
            state_offset,
            state_bytes,
            cand_ids_offset,
            cand_ids_bytes,
            cand_count_offset,
            cand_count_bytes,
            total_bytes,
        })
    }

    /// Total bytes required for a single packed scratch allocation for `(vocab, max_candidates)`.
    pub(crate) fn bytes_for(vocab: usize, max_candidates: usize) -> Result<usize, EngError> {
        Ok(Self::for_shape(vocab, max_candidates)?.total_bytes)
    }
}

/// Decoded contents of the 32-byte device state written by [`CudaContext::cert_head_screen`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CertHeadScreenState {
    pub(crate) best_lb: f64,
    pub(crate) x_l2: f64,
    pub(crate) x_l1: f64,
    pub(crate) non_finite: bool,
}

impl CertHeadScreenState {
    /// Decodes a 32-byte little-endian readback of the device state buffer.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, EngError> {
        if bytes.len() != STATE_BYTES {
            return Err(bad(&format!(
                "state readback must be {STATE_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let best_lb_bits = u64::from_le_bytes(bytes[0..8].try_into().expect("8-byte slice"));
        let x_l2 = f64::from_le_bytes(bytes[8..16].try_into().expect("8-byte slice"));
        let x_l1 = f64::from_le_bytes(bytes[16..24].try_into().expect("8-byte slice"));
        let non_finite = u32::from_le_bytes(bytes[24..28].try_into().expect("4-byte slice")) != 0;
        Ok(Self {
            best_lb: ordered_bits_to_f64(best_lb_bits),
            x_l2,
            x_l1,
            non_finite,
        })
    }
}

/// Arguments of one [`CudaContext::cert_head_screen`] launch.
pub(crate) struct CertHeadScreenCall<'b> {
    /// Row-major symmetric int8 weights, `[vocab * hidden]` bytes (read).
    pub(crate) w_q: DeviceRange<'b>,
    /// Per-row `f32` quantization scales, `[vocab]` floats, 4-byte aligned (read).
    pub(crate) row_scale: DeviceRange<'b>,
    /// Per-row sound `f64` L2 residual bounds, `[vocab]` doubles, 8-byte aligned (read).
    pub(crate) err_l2: DeviceRange<'b>,
    /// Per-row sound `f64` L-infinity residual bounds, `[vocab]` doubles, 8-byte aligned (read).
    pub(crate) err_linf: DeviceRange<'b>,
    /// Hidden activation vector, `[hidden]` `f32` values, 4-byte aligned (read).
    pub(crate) x: DeviceRange<'b>,
    /// Scratch storing `[lower[v], upper[v]]` per row, `[vocab * 2]` `f64`, 8-byte aligned (written).
    pub(crate) bounds_out: DeviceRange<'b>,
    /// Device screening state (`STATE_BYTES` bytes), 8-byte aligned (written and initialized on
    /// the device).
    pub(crate) state: DeviceRange<'b>,
    /// Compacted surviving vocabulary ids, `[max_candidates]` `u32`, 4-byte aligned (written).
    pub(crate) cand_ids: DeviceRange<'b>,
    /// Total surviving candidate count (even a count `> max_candidates`), `[1]` `u32`, 4-byte
    /// aligned (written).
    pub(crate) cand_count: DeviceRange<'b>,
    pub(crate) vocab: usize,
    pub(crate) hidden: usize,
    pub(crate) max_candidates: usize,
}

impl CudaContext {
    /// Queues the certified quantized greedy head screening stages on `stream`.
    pub(crate) fn cert_head_screen(
        &self,
        stream: &DeviceStream,
        call: CertHeadScreenCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw_call = self.plan_cert_head_screen(&call)?;
        self.launch_on(stream, |stream_raw| {
            cert_head_screen_launch(stream_raw, &raw_call)
        })
    }

    fn plan_cert_head_screen<'b>(
        &self,
        call: &CertHeadScreenCall<'b>,
    ) -> Result<CertHeadScreenRaw<'b>, EngError> {
        check_vocab_and_candidates(call.vocab, call.max_candidates)?;
        if !(1..=raw::MAX_HIDDEN).contains(&call.hidden) {
            return Err(bad(&format!(
                "hidden must be in 1..={}, got {}",
                raw::MAX_HIDDEN,
                call.hidden
            )));
        }

        let w_q_bytes = call
            .vocab
            .checked_mul(call.hidden)
            .ok_or_else(|| bad("w_q byte size overflows"))?;
        let scale_bytes = call
            .vocab
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| bad("row_scale byte size overflows"))?;
        let err_bytes = call
            .vocab
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| bad("residual bound byte size overflows"))?;
        let x_bytes = call
            .hidden
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| bad("x byte size overflows"))?;
        let scratch = CertHeadScreenScratch::for_shape(call.vocab, call.max_candidates)?;

        require_fit("cert_head_screen w_q", &call.w_q, w_q_bytes, 1)?;
        require_fit(
            "cert_head_screen row_scale",
            &call.row_scale,
            scale_bytes,
            4,
        )?;
        require_fit("cert_head_screen err_l2", &call.err_l2, err_bytes, 8)?;
        require_fit("cert_head_screen err_linf", &call.err_linf, err_bytes, 8)?;
        require_fit("cert_head_screen x", &call.x, x_bytes, 4)?;
        require_fit(
            "cert_head_screen bounds_out",
            &call.bounds_out,
            scratch.bounds_bytes,
            8,
        )?;
        require_fit(
            "cert_head_screen state",
            &call.state,
            scratch.state_bytes,
            8,
        )?;
        require_fit(
            "cert_head_screen cand_ids",
            &call.cand_ids,
            scratch.cand_ids_bytes,
            4,
        )?;
        require_fit(
            "cert_head_screen cand_count",
            &call.cand_count,
            scratch.cand_count_bytes,
            4,
        )?;

        let outputs = [
            Claim::of(
                "cert_head_screen bounds_out",
                &call.bounds_out,
                scratch.bounds_bytes,
            ),
            Claim::of("cert_head_screen state", &call.state, scratch.state_bytes),
            Claim::of(
                "cert_head_screen cand_ids",
                &call.cand_ids,
                scratch.cand_ids_bytes,
            ),
            Claim::of(
                "cert_head_screen cand_count",
                &call.cand_count,
                scratch.cand_count_bytes,
            ),
        ];
        let inputs = [
            Claim::of("cert_head_screen w_q", &call.w_q, w_q_bytes),
            Claim::of("cert_head_screen row_scale", &call.row_scale, scale_bytes),
            Claim::of("cert_head_screen err_l2", &call.err_l2, err_bytes),
            Claim::of("cert_head_screen err_linf", &call.err_linf, err_bytes),
            Claim::of("cert_head_screen x", &call.x, x_bytes),
        ];

        for (i, out) in outputs.iter().enumerate() {
            for other_out in &outputs[i + 1..] {
                require_apart(out, other_out)?;
            }
            for inp in &inputs {
                require_apart(out, inp)?;
            }
        }

        Ok(CertHeadScreenRaw {
            w_q: self.raw_range(&call.w_q)?,
            row_scale: self.raw_range(&call.row_scale)?,
            err_l2: self.raw_range(&call.err_l2)?,
            err_linf: self.raw_range(&call.err_linf)?,
            x: self.raw_range(&call.x)?,
            bounds_out: self.raw_range(&call.bounds_out)?,
            state: self.raw_range(&call.state)?,
            cand_ids: self.raw_range(&call.cand_ids)?,
            cand_count: self.raw_range(&call.cand_count)?,
            vocab: call.vocab,
            hidden: call.hidden,
            max_candidates: call.max_candidates,
        })
    }
}

fn check_vocab_and_candidates(vocab: usize, max_candidates: usize) -> Result<(), EngError> {
    if !(1..=raw::MAX_VOCAB).contains(&vocab) {
        return Err(bad(&format!(
            "vocab must be in 1..={}, got {vocab}",
            raw::MAX_VOCAB
        )));
    }
    if !(1..=raw::MAX_VOCAB).contains(&max_candidates) {
        return Err(bad(&format!(
            "max_candidates must be in 1..={}, got {max_candidates}",
            raw::MAX_VOCAB
        )));
    }
    Ok(())
}

fn ordered_bits_to_f64(ordered: u64) -> f64 {
    let bits = if (ordered & 0x8000_0000_0000_0000) != 0 {
        ordered ^ 0x8000_0000_0000_0000
    } else {
        !ordered
    };
    f64::from_bits(bits)
}

fn bad(detail: &str) -> EngError {
    EngError::BadRequest(format!("cert_head_screen: {detail}"))
}

#[cfg(test)]
mod tests;
