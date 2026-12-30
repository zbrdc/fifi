//! The DeltaNet causal conv step of the resident decode: kernel 4, depthwise, over the first
//! `channels` columns of each projection row.
//!
//! The kernel is the vendored `conv_silu_k` (xavier-qwen). This module adds a launch shim, this
//! wrapper, and its tests. The ggml comparison of `conv_silu_k` found no shape match. Our own
//! kernel is the prefill variant `conv_silu_rows_k`, selected by `FIFI_GDN_CONV_PREFILL` (see
//! [`prefill_rows`]) for launches of many rows. It writes the same bytes as `conv_silu_k`.
//!
//! [`CudaContext::gdn_conv`] queues one kernel on a [`DeviceStream`] and returns immediately. It
//! allocates nothing, copies nothing, and never synchronizes. A fault in the queued work surfaces
//! at the next synchronize of the stream. Per channel `c` and token `t`, let `x = proj[t][c]`
//! and let `(s0, s1, s2)` be the three previous inputs, oldest first. The kernel computes
//! `out[t][c] = silu(w[c][0]*s0 + w[c][1]*s1 + w[c][2]*s2 + w[c][3]*x)`, then shifts the window by
//! one. Tap 0 multiplies the oldest input, as in the GGUF tensor `ssm_conv1d.weight`.
//!
//! State layout. The state is planar f32 `[3][channels]` on the device, row 0 the oldest input.
//! ggml keeps the same ring as `[channel][tap]`, the transpose of this layout: a state import or
//! export (tag `qwen36-gguf-xq-1` keeps the device order) must transpose it. The state is read and
//! written in place.
//!
//! Sequence entry. The state must be zero at sequence entry (llama.cpp initializes from zeros).
//! This wrapper is launch-only and does not zero the state. The caller zeroes it with a `write_at`
//! or a memset on the stream.
//!
//! The caller guarantees three things. First, the state is zero at sequence entry. Second, an
//! earlier launch on the same stream wrote the `proj` rows before this call. Third, `w` matches the
//! GGUF upload layout, f32 `[channels][4]`. The kernel reads no position, length, slot, or status
//! word, so the call takes no `StepParams` range.
//!
//! Every refusal is a `BadRequest` before any native call. The reason is that any native status
//! other than an allocation failure latches the backend terminal. The checks run in this order.
//! First, the backend is usable. Second, `m`, `channels`, and `ld` fit within their limits,
//! and `ld >= channels`. Third, each range holds its used bytes with the required alignment
//! (`proj`, `state`, and `out` at 4, `weights` at 16). Fourth, `state` (read and written) overlaps
//! no other range. Fifth, `out` overlaps neither `proj` nor `weights` (`proj` and `weights` are
//! read only and may share bytes). Sixth, the four ranges belong to this context. A refused call
//! changes nothing.

use std::ffi::OsStr;
use std::sync::OnceLock;

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
use crate::kernels::cuda::gdn_mutants::{
    CONV_ACCEPTS_EIGHT, CONV_NO_TRIM, MIN_ROWS_ONE, ONE_IS_SIXTEEN, ROUTE_IGNORED, mutated,
};
use crate::kernels::cuda::native::resident::gdn_conv::{
    GDN_CONV_MAX_CHANNELS, GDN_CONV_MAX_LD, GDN_CONV_MAX_M, GDN_CONV_ROWS_PER_THREAD, GdnConvRaw,
    gdn_conv_launch, gdn_conv_rows_launch,
};
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

const FLOAT: usize = size_of::<f32>();

/// Geometry of one conv launch: `m` tokens, `channels` conv channels, and `ld` floats between
/// projection rows. Here `ld >= channels`, and the kernel reads the first `channels` columns of
/// each row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConvShape {
    pub(crate) m: usize,
    pub(crate) channels: usize,
    pub(crate) ld: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConvBytes {
    pub(crate) proj: usize,
    pub(crate) weights: usize,
    pub(crate) state: usize,
    pub(crate) out: usize,
}

/// The four device ranges of one conv launch and its geometry. `proj` is f32 `[m][ld]`, `weights`
/// f32 `[channels][4]` (16-byte aligned), `state` f32 `[3][channels]` (read and written) and `out`
/// f32 `[m][channels]`.
pub(crate) struct ConvCall<'b> {
    pub(crate) shape: ConvShape,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) weights: DeviceRange<'b>,
    pub(crate) state: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

pub(crate) fn conv_bytes(shape: ConvShape) -> Result<ConvBytes, EngError> {
    let overflow = || EngError::BadRequest(format!("the CUDA conv shape {shape:?} overflows"));
    let reach = shape
        .m
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(shape.ld))
        .and_then(|floats| floats.checked_add(shape.channels))
        .ok_or_else(overflow)?;
    Ok(ConvBytes {
        proj: reach.checked_mul(FLOAT).ok_or_else(overflow)?,
        weights: shape.channels.checked_mul(4 * FLOAT).ok_or_else(overflow)?,
        state: shape.channels.checked_mul(3 * FLOAT).ok_or_else(overflow)?,
        out: shape
            .m
            .checked_mul(shape.channels)
            .and_then(|floats| floats.checked_mul(FLOAT))
            .ok_or_else(overflow)?,
    })
}

#[cfg(test)]
thread_local! {
    /// Prefill-kernel launches this thread has queued: lets a test see which kernel a call chose.
    static ROWS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Fewest rows of a launch that the switch sends to the prefill kernel. Below this threshold, the
/// original kernel's 32 CTAs (8,192 channels) are no worse. A decode launch (1 row) or a K-row
/// check window never changes kernel.
pub(crate) const PREFILL_MIN_ROWS: usize = 64;
/// Rows per thread of `FIFI_GDN_CONV_PREFILL` for an unset variable or `1`.
pub(crate) const PREFILL_DEFAULT_ROWS: usize = 32;

/// The value of `FIFI_GDN_CONV_PREFILL`: unset or `1` selects [`PREFILL_DEFAULT_ROWS`] rows per
/// thread, and `16`, `32`, or `64` selects that many (surrounding spaces ignored) for launches
/// of at least [`PREFILL_MIN_ROWS`] rows. `0` and every other explicit value, including empty
/// and non-UTF-8, disable the prefill kernel and keep the original kernel.
pub(crate) fn parse_prefill_setting(value: Option<&OsStr>) -> Option<usize> {
    let Some(value) = value else {
        return Some(PREFILL_DEFAULT_ROWS);
    };
    let text = value.to_str()?;
    let text = if mutated(CONV_NO_TRIM) {
        text
    } else {
        text.trim()
    };
    match text {
        "1" => Some(if mutated(ONE_IS_SIXTEEN) {
            16
        } else {
            PREFILL_DEFAULT_ROWS
        }),
        "8" if mutated(CONV_ACCEPTS_EIGHT) => Some(8),
        "16" => Some(16),
        "32" => Some(32),
        "64" => Some(64),
        _ => None,
    }
}

/// The setting of this process, read once: restart to change. The first read logs what was parsed.
pub(crate) fn prefill_setting() -> Option<usize> {
    static SETTING: OnceLock<Option<usize>> = OnceLock::new();
    *SETTING.get_or_init(|| {
        let raw = std::env::var_os("FIFI_GDN_CONV_PREFILL");
        let parsed = parse_prefill_setting(raw.as_deref());
        crate::kernels::cuda::gdn_switch::note("FIFI_GDN_CONV_PREFILL", raw.as_deref(), parsed);
        parsed
    })
}

/// Rows per thread of the prefill kernel for a launch of `m` rows under `setting`, or `None` for
/// the original kernel.
pub(crate) fn prefill_rows(setting: Option<usize>, m: usize) -> Option<usize> {
    let min = if mutated(MIN_ROWS_ONE) {
        1
    } else {
        PREFILL_MIN_ROWS
    };
    setting.filter(|_| m >= min)
}

fn check_shape(shape: ConvShape) -> Result<(), EngError> {
    let ConvShape { m, channels, ld } = shape;
    if !(1..=GDN_CONV_MAX_M).contains(&m) {
        return Err(EngError::BadRequest(format!(
            "the CUDA conv launch takes 1 to {GDN_CONV_MAX_M} tokens, got {m}"
        )));
    }
    if !(1..=GDN_CONV_MAX_CHANNELS).contains(&channels) {
        return Err(EngError::BadRequest(format!(
            "the CUDA conv launch takes 1 to {GDN_CONV_MAX_CHANNELS} channels, got {channels}"
        )));
    }
    if !(channels..=GDN_CONV_MAX_LD).contains(&ld) {
        return Err(EngError::BadRequest(format!(
            "the CUDA conv launch takes ld from {channels} (the channels) to {GDN_CONV_MAX_LD}, got {ld}"
        )));
    }
    Ok(())
}

impl CudaContext {
    /// Queues one conv step of `call.shape.m` tokens on `stream`: reads the first `channels`
    /// columns of each `proj` row, writes `silu(conv)` to `out` and advances `state` in place.
    ///
    /// Returns `BadRequest` for a stream or buffer from another adapter, or a shape outside limits.
    /// It does the same for a short or misaligned range, or a `state` or `out` overlapping another
    /// range. The state must be zero at sequence entry. The caller zeroes it.
    ///
    /// A launch of at least [`PREFILL_MIN_ROWS`] rows runs on the prefill kernel by default with
    /// [`PREFILL_DEFAULT_ROWS`] rows/thread. Set `FIFI_GDN_CONV_PREFILL=0` to disable,
    /// or `16`/`32`/`64` to select rows/thread. Launches below [`PREFILL_MIN_ROWS`] always run
    /// `conv_silu_k`. Both write the same bytes.
    pub(crate) fn gdn_conv(
        &self,
        stream: &DeviceStream,
        call: ConvCall<'_>,
    ) -> Result<(), EngError> {
        self.gdn_conv_with(stream, call, prefill_setting())
    }

    /// [`Self::gdn_conv`] under an explicit switch value (the parsed `FIFI_GDN_CONV_PREFILL`).
    fn gdn_conv_with(
        &self,
        stream: &DeviceStream,
        call: ConvCall<'_>,
        setting: Option<usize>,
    ) -> Result<(), EngError> {
        let setting = if mutated(ROUTE_IGNORED) {
            None
        } else {
            setting
        };
        match prefill_rows(setting, call.shape.m) {
            Some(rows) => self.gdn_conv_rows(stream, call, rows),
            None => self.gdn_conv_original(stream, call),
        }
    }

    /// [`Self::gdn_conv`] on the vendored `conv_silu_k`, whatever `FIFI_GDN_CONV_PREFILL` says.
    fn gdn_conv_original(&self, stream: &DeviceStream, call: ConvCall<'_>) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_gdn_conv(&call)?;
        self.launch_on(stream, move |stream_raw| gdn_conv_launch(stream_raw, raw))
    }

    /// Runs [`Self::gdn_conv`] on the prefill kernel `conv_silu_rows_k` for any `m`, with
    /// `rows_per_thread` rows per thread (16, 32, or 64). Any other value returns `BadRequest`. The
    /// checks, refusals, and bytes written match the plain call.
    pub(crate) fn gdn_conv_rows(
        &self,
        stream: &DeviceStream,
        call: ConvCall<'_>,
        rows_per_thread: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !GDN_CONV_ROWS_PER_THREAD.contains(&rows_per_thread) {
            return Err(EngError::BadRequest(format!(
                "the CUDA conv prefill kernel takes {GDN_CONV_ROWS_PER_THREAD:?} rows per thread, got {rows_per_thread}"
            )));
        }
        let raw = self.plan_gdn_conv(&call)?;
        #[cfg(test)]
        ROWS_CALLS.with(|calls| calls.set(calls.get() + 1));
        self.launch_on(stream, move |stream_raw| {
            gdn_conv_rows_launch(stream_raw, raw, rows_per_thread)
        })
    }

    fn plan_gdn_conv<'b>(&self, call: &ConvCall<'b>) -> Result<GdnConvRaw<'b>, EngError> {
        let shape = call.shape;
        check_shape(shape)?;
        let need = conv_bytes(shape)?;
        require_fit("proj", &call.proj, need.proj, 4)?;
        require_fit("weights", &call.weights, need.weights, 16)?;
        require_fit("state", &call.state, need.state, 4)?;
        require_fit("out", &call.out, need.out, 4)?;
        let state = Claim::of("state", &call.state, need.state);
        let out = Claim::of("out", &call.out, need.out);
        let proj = Claim::of("proj", &call.proj, need.proj);
        let weights = Claim::of("weights", &call.weights, need.weights);
        require_apart(&state, &out)?;
        require_apart(&state, &proj)?;
        require_apart(&state, &weights)?;
        require_apart(&out, &proj)?;
        require_apart(&out, &weights)?;
        Ok(GdnConvRaw {
            proj: self.raw_range(&call.proj)?,
            w: self.raw_range(&call.weights)?,
            state: self.raw_range(&call.state)?,
            out: self.raw_range(&call.out)?,
            m: shape.m,
            channels: shape.channels,
            ld: shape.ld,
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod prefill_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod tests;
