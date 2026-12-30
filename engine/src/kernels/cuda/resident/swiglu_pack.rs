//! Safe launch wrapper of the SwiGLU + fp16 pack of one expert. From the f32 gate and up rows `gu`,
//! it produces the fp16 matmul input `xf = fp16(silu(gate) * up)`. The layout is the one
//! [`CudaContext::pack`] writes (fragment order for `m <= 16`, row-major above). An optional padded
//! width `k_pad >= n_ff` has a tail that is exactly zero.
//!
//! [`CudaContext::swiglu_pack`] and [`CudaContext::swiglu_pack_padded`] queue their work on a
//! [`DeviceStream`] and return. They allocate nothing, copy nothing, and never synchronize. A fault
//! in the queued work surfaces at the next synchronize of the stream and latches the backend there.
//! The caller owns the order: `gu` must hold its data before the call, and the matmul queued behind
//! it reads `xf`.
//!
//! What a call queues, in order. For `n_ff < k_pad`, it queues two 2-D memsets that zero columns
//! `n_ff..k_pad` of both halves of every row of `gu`. Then it queues the kernel with
//! `n_ff = k_pad`, so `silu(0) * 0 = +0` fills the tail of `xf`. The kernel itself writes the zero
//! tail entry of a fragment-order `xf`.
//!
//! Layout of `gu`: f32 `[m][2 * k_pad]`, 4-byte aligned. Row `t` holds the gate in columns
//! `0..k_pad` (live `0..n_ff`). It holds the up values in columns `k_pad..2 * k_pad` (live
//! `k_pad..k_pad + n_ff`). For `m = 1`, the gate and up matmuls write the two halves as two
//! `MatmulIo.y` ranges of one buffer. `m > 1` is a capability of this entry that the resident step
//! does not call (the matmul wrapper writes `ldy = rows`). **The call overwrites the tails of `gu`
//! with zeros**. The call reads the live columns without modifying them.
//!
//! `xf` is `native::xf_bytes(m, k_pad)` bytes (1,048,592 for `m <= 16`), 16-byte aligned. For
//! `m <= 16`, the kernel writes the data lanes of the `m` rows and the zero tail entry that the
//! padding lanes read. The kernel leaves untouched the bytes that no consumer reads. Above 16 rows,
//! the kernel writes the buffer in full. `gu` and `xf` must not overlap.
//!
//! Numerics: the fp16 result equals the round to nearest even of the float64 `silu(gate) * up`. For
//! a reference within 2^-20 (relative) of the rounding midpoint, it equals either that value or the
//! adjacent value. The kernel uses the fast `__expf`. This statement is a measured domain, not an
//! analytic bound. It covers any finite `up` for `|gate| <= 12`, and `up` of sd up to 100 for
//! `12 < |gate| <= 219`. An expf probe found 15 misses at `up` sd 10^4 in `|gate|` [-30, -12].
//! Those misses are recorded as the measured edge of the domain, not tuned away.
//!
//! Every argument is checked here, before any native call. Shape rules carry the tag
//! `swiglu_pack: <rule>`. Sizes and alignment come from `require_fit`, and overlap comes from
//! `require_apart`. On a latched context, a bad argument still answers `BadRequest` and a good one
//! answers the latch error (`launch_on` checks the terminal flag itself).
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the resident decode step")
)]

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
use crate::kernels::cuda::native::resident::swiglu_pack::{
    SwigluInts, SwigluRaw, swiglu_pack_launch,
};
use crate::kernels::cuda::native::xf_bytes;
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

pub(crate) const MAX_TOKENS: c_int = 32_768;
pub(crate) const MAX_WIDTH: c_int = 32_768;
/// `k_pad` is a multiple of this (the vendored kernel packs blocks of 256 columns).
const WIDTH_QUANTUM: c_int = 256;

pub(crate) struct SwigluPackCall<'b> {
    pub(crate) gu: DeviceRange<'b>,
    pub(crate) xf: DeviceRange<'b>,
    pub(crate) m: usize,
    pub(crate) n_ff: usize,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("swiglu_pack: {tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

/// The range is tested on the converted integer, so the conversion is what refuses a value
/// above `i32::MAX`.
fn ranged(tag: &str, value: usize, low: c_int, high: c_int) -> Result<c_int, EngError> {
    let int = to_int(tag, value)?;
    if !(low..=high).contains(&int) {
        return Err(rule(tag, &format!("{tag} is {value}, not {low} to {high}")));
    }
    Ok(int)
}

/// Checks every shape rule and converts the integers once, so that no conversion can fail inside
/// the launch closure. Each refusal carries the tag `swiglu_pack: <rule>`.
pub(in crate::kernels::cuda) fn check_shape(
    m: usize,
    n_ff: usize,
    k_pad: usize,
) -> Result<SwigluInts, EngError> {
    let m = ranged("m", m, 1, MAX_TOKENS)?;
    let k_pad = ranged("k_pad", k_pad, WIDTH_QUANTUM, MAX_WIDTH)?;
    if k_pad % WIDTH_QUANTUM != 0 {
        return Err(rule(
            "k_pad",
            &format!("k_pad is {k_pad}, not a multiple of {WIDTH_QUANTUM}"),
        ));
    }
    let n_ff = ranged("n_ff", n_ff, 1, k_pad)?;
    Ok(SwigluInts { m, n_ff, k_pad })
}

pub(crate) fn gu_bytes(m: usize, k_pad: usize) -> Option<usize> {
    m.checked_mul(2)?.checked_mul(k_pad)?.checked_mul(4)
}

impl CudaContext {
    pub(crate) fn swiglu_pack(
        &self,
        stream: &DeviceStream,
        call: SwigluPackCall<'_>,
    ) -> Result<(), EngError> {
        let k_pad = call.n_ff;
        self.launch(stream, call, k_pad)
    }

    pub(crate) fn swiglu_pack_padded(
        &self,
        stream: &DeviceStream,
        call: SwigluPackCall<'_>,
        k_pad: usize,
    ) -> Result<(), EngError> {
        self.launch(stream, call, k_pad)
    }

    fn launch(
        &self,
        stream: &DeviceStream,
        call: SwigluPackCall<'_>,
        k_pad: usize,
    ) -> Result<(), EngError> {
        let ints = check_shape(call.m, call.n_ff, k_pad)?;
        let gu_need = gu_bytes(call.m, k_pad).ok_or_else(|| rule("gu", "size overflows"))?;
        let xf_need = xf_bytes(call.m, k_pad).ok_or_else(|| rule("xf", "size overflows"))?;
        require_fit("gu", &call.gu, gu_need, 4)?;
        require_fit("xf", &call.xf, xf_need, 16)?;
        require_apart(
            &Claim::of("gu", &call.gu, gu_need),
            &Claim::of("xf", &call.xf, xf_need),
        )?;
        let gu = self.raw_range(&call.gu)?;
        let xf = self.raw_range(&call.xf)?;
        self.launch_on(stream, move |raw| {
            swiglu_pack_launch(raw, SwigluRaw { gu, xf, ints })
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
