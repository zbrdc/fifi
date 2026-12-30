//! Safe launch wrapper of the fused residual add, RMSNorm, and fp16 pack. It optionally computes
//! `h += delta` in place. Then it computes `norm = h * rsqrt(mean(h^2) + eps) * weight`, rounded to
//! nearest even, into the matmul input `xf`. On request, it also writes the f32 row `norm_out`
//! that `xf` rounds.
//!
//! [`CudaContext::add_norm_pack`] queues one kernel on a [`DeviceStream`] and returns. The call
//! allocates nothing, copies nothing, and never synchronizes. A fault in the queued work surfaces
//! at the next synchronize of the stream and latches the backend there. The caller owns the order.
//! The writer of `delta` must be queued on the same stream before this call. Also, `delta` must not
//! share bytes with `h`.
//!
//! Layouts: `h`, `delta`, and `norm_out` are f32 `[m][n]`, token-major. `weight` is f32 `[n]`. `xf`
//! uses the layout `pack` writes. For `m <= 16`, it is the fixed-size fragment-order buffer of
//! 1,048,592 bytes. In that buffer, the kernel writes the data lanes of the `m` rows and the zero
//! tail entry that padding lanes read. It leaves bytes that no consumer reads untouched. Above
//! that size, it is fp16 `[m][n]` row-major. `norm_out` must be 16-byte aligned because the router
//! reads it as its input row.
//!
//! Numerics: the f32 sum of squares runs in a fixed order (no atomics), so a launch is
//! deterministic. The claimed domain is finite inputs with `|h| <= 2^40`. Outside that domain, a
//! row whose sum of squares overflows f32 gives `rstd = 0`. That overflow produces finite zeros in
//! `norm_out` and `xf`, not NaN, and nothing flags it. A non-finite input gives a non-finite
//! output, which the router and the argmax flag.
//!
//! This wrapper checks every argument before any native call and before `launch_on`. The order is:
//! the terminal flag, the shape and `eps`, size and alignment (`require_fit`), disjointness
//! (`require_apart`), and `raw_range` for each range. Thus on a latched context, every call answers
//! the latch error. The native entry never sees a bad argument (it would latch the backend).

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_fit};
use crate::kernels::cuda::native::resident::add_norm_pack::{
    AddNormInts, AddNormRaw, add_norm_pack_launch,
};
use crate::kernels::cuda::native::xf_bytes;
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

pub(crate) const MAX_TOKENS: usize = 32_768;
pub(crate) const MAX_WIDTH: usize = 32_768;
pub(crate) const NORM_WIDTH_UNIT: usize = 256;
const MAX_TOKENS_C: c_int = MAX_TOKENS as c_int;
const MAX_WIDTH_C: c_int = MAX_WIDTH as c_int;
const UNIT_C: c_int = NORM_WIDTH_UNIT as c_int;

/// One fused add, norm and pack call. All ranges are device ranges of this context.
///
/// - `h`: f32 `[m][n]`, 4-byte aligned. The kernel reads it and writes `h + delta` in place for a
///   given `delta`. It is the new residual.
/// - `delta`: `None`, or f32 `[m][n]`, 4-byte aligned, read only. It may share bytes with `weight`
///   and with nothing else.
/// - `weight`: f32 `[n]`, 4-byte aligned, read only.
/// - `xf`: [`xf_bytes`]`(m, n)` bytes (1,048,592 for `m <= 16`, `m * n * 2` above), 16-byte
///   aligned. The kernel writes the data lanes of the `m` rows and the zero tail entry (`m <= 16`),
///   or the whole buffer above.
/// - `norm_out`: `None`, or f32 `[m][n]`, 16-byte aligned. It holds the value that `xf` rounds.
/// - `eps`: finite and above 0 (GGUF `layer_norm_rms_epsilon`).
pub(crate) struct AddNormCall<'b> {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) eps: f32,
    pub(crate) h: DeviceRange<'b>,
    pub(crate) delta: Option<DeviceRange<'b>>,
    pub(crate) weight: DeviceRange<'b>,
    pub(crate) xf: DeviceRange<'b>,
    pub(crate) norm_out: Option<DeviceRange<'b>>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("add_norm_pack: {tag}: {detail}"))
}

fn ranged(tag: &str, value: usize, low: c_int, high: c_int) -> Result<c_int, EngError> {
    let refused = || rule(tag, &format!("{tag} is {value}, not {low} to {high}"));
    let int = c_int::try_from(value).map_err(|_| refused())?;
    if (low..=high).contains(&int) {
        Ok(int)
    } else {
        Err(refused())
    }
}

/// Checks `m` and `n` and converts them once, so that no conversion can fail inside the launch
/// closure.
pub(in crate::kernels::cuda) fn check_shape(m: usize, n: usize) -> Result<AddNormInts, EngError> {
    let m = ranged("m", m, 1, MAX_TOKENS_C)?;
    let n = ranged("n", n, UNIT_C, MAX_WIDTH_C)?;
    if n % UNIT_C != 0 {
        return Err(rule(
            "n",
            &format!("n is {n}, not a multiple of {NORM_WIDTH_UNIT}"),
        ));
    }
    Ok(AddNormInts { m, n })
}

pub(crate) fn check_eps(eps: f32) -> Result<(), EngError> {
    if eps.is_finite() && eps > 0.0 {
        Ok(())
    } else {
        Err(rule("eps", "eps is not finite and above 0"))
    }
}

pub(crate) fn row_bytes(m: usize, n: usize) -> Option<usize> {
    m.checked_mul(n)?.checked_mul(size_of::<f32>())
}

/// The bytes each range must hold. Built only for a shape that passed [`check_shape`].
struct Sizes {
    row: usize,
    weight: usize,
    xf: usize,
}

fn sizes(m: usize, n: usize) -> Result<Sizes, EngError> {
    let overflow = || rule("shape", "the buffer sizes overflow");
    Ok(Sizes {
        row: row_bytes(m, n).ok_or_else(overflow)?,
        weight: n.checked_mul(size_of::<f32>()).ok_or_else(overflow)?,
        xf: xf_bytes(m, n).ok_or_else(overflow)?,
    })
}

fn check_fit(call: &AddNormCall<'_>, need: &Sizes) -> Result<(), EngError> {
    require_fit("h", &call.h, need.row, 4)?;
    if let Some(delta) = &call.delta {
        require_fit("delta", delta, need.row, 4)?;
    }
    require_fit("weight", &call.weight, need.weight, 4)?;
    require_fit("xf", &call.xf, need.xf, 16)?;
    if let Some(out) = &call.norm_out {
        require_fit("norm_out", out, need.row, 16)?;
    }
    Ok(())
}

/// Checks disjointness of the touched extents. The written ranges (`h`, `xf`, `norm_out`) must be
/// disjoint pairwise (3 pairs). Each written range must also be disjoint from the read ranges
/// (`delta`, `weight`, up to 6 pairs). `delta` and `weight` may overlap each other. `h` counts
/// as written even without `delta`, as in the shim.
fn check_apart(call: &AddNormCall<'_>, need: &Sizes) -> Result<(), EngError> {
    let mut written = vec![
        Claim::of("h", &call.h, need.row),
        Claim::of("xf", &call.xf, need.xf),
    ];
    written.extend(
        call.norm_out
            .as_ref()
            .map(|out| Claim::of("norm_out", out, need.row)),
    );
    let mut read = vec![Claim::of("weight", &call.weight, need.weight)];
    read.extend(
        call.delta
            .as_ref()
            .map(|delta| Claim::of("delta", delta, need.row)),
    );
    Claim::require_written_apart(&written, &read)
}

impl CudaContext {
    /// Queues the fused residual add, RMSNorm, and fp16 pack of `call` on `stream`. For a given
    /// `delta`, the kernel computes `h += delta` in place. For a given `norm_out`, it writes the
    /// f32 normalised row there. It writes the fp16 matmul input into `xf`. For `m <= 16`, it
    /// uses fragment order. In that order, the kernel writes the zero tail entry that padding
    /// lanes read and leaves unread bytes untouched. Above that size, the buffer is row-major
    /// and fully written. The call returns after queuing the work. The outputs are valid
    /// after the stream drains.
    ///
    /// The caller owns the order: queue the writer of `delta` on `stream` before this call, and
    /// never pass the same bytes as `delta` and `h`. A finite row whose sum of squares overflows
    /// f32 gives zeros, not NaN (see the module doc).
    ///
    /// Returns the latch error on a terminal backend. On a usable backend, it returns `BadRequest`
    /// before any native call, leaving the backend unchanged, for invalid inputs. It refuses a
    /// stream or buffer of another context, or a shape or `eps` the kernel refuses. It also refuses
    /// a short or misaligned range, or a written range that overlaps another range of the call.
    pub(crate) fn add_norm_pack(
        &self,
        stream: &DeviceStream,
        call: AddNormCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape(call.m, call.n)?;
        check_eps(call.eps)?;
        let need = sizes(call.m, call.n)?;
        check_fit(&call, &need)?;
        check_apart(&call, &need)?;
        let h = self.raw_range(&call.h)?;
        let weight = self.raw_range(&call.weight)?;
        let xf = self.raw_range(&call.xf)?;
        let delta = call.delta.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let norm_out = call
            .norm_out
            .as_ref()
            .map(|r| self.raw_range(r))
            .transpose()?;
        let eps = call.eps;
        self.launch_on(stream, move |raw| {
            add_norm_pack_launch(
                raw,
                AddNormRaw {
                    h,
                    weight,
                    xf,
                    delta,
                    norm_out,
                    ints,
                    eps,
                },
            )
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
