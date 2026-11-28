//! DeltaNet causal depthwise 1-D convolution (kernel 4) with SiLU activation on Metal.
//!
//! Matches CUDA's `resident/gdn_conv.rs` contract: `proj` is f32 `[m][ld]` (`ld >= channels`),
//! `weights` is f32 `[channels][4]` (tap 0 oldest), `state` is planar f32 `[3][channels]` (row 0
//! oldest, updated in place), and `out` is f32 `[m][channels]`.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/gdn_conv.metal");
const KERNEL: &str = "gdn_conv";
const THREADGROUP: usize = 256;

const MAX_M: usize = 32_768;
const MAX_CHANNELS: usize = 1 << 20;
const MAX_LD: usize = 1 << 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnConvShape {
    pub(crate) m: usize,
    pub(crate) channels: usize,
    pub(crate) ld: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct GdnConvCall<'b> {
    pub(crate) shape: GdnConvShape,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) weights: DeviceRange<'b>,
    pub(crate) state: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnConvParams {
    m: u32,
    channels: u32,
    ld: u32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<GdnConvParams>() == 16);

impl GdnConvParams {
    fn bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (slot, word) in [self.m, self.channels, self.ld, self.pad]
            .into_iter()
            .enumerate()
        {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

struct ConvPlan {
    bindings: [Binding; 4],
    params: GdnConvParams,
    channels: usize,
}

impl MetalContext {
    pub(crate) fn gdn_conv(&self, call: GdnConvCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gdn_conv(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn gdn_conv(&mut self, call: GdnConvCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_gdn_conv(shared, &call)?;
        let kernel = shared.kernel(KERNEL, SOURCE)?;
        let grid: Grid = [plan.channels.div_ceil(THREADGROUP) * THREADGROUP, 1, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [THREADGROUP, 1, 1],
            1,
        )
    }
}

fn plan_gdn_conv(shared: &Shared, call: &GdnConvCall<'_>) -> Result<ConvPlan, EngError> {
    let GdnConvShape { m, channels, ld } = call.shape;
    if !(1..=MAX_M).contains(&m)
        || !(1..=MAX_CHANNELS).contains(&channels)
        || ld < channels
        || ld > MAX_LD
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gdn_conv geometry: {:?}",
            call.shape
        )));
    }
    let proj_need = (m - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(channels))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal gdn_conv proj size overflows".to_owned()))?;
    let w_need = channels
        .checked_mul(4 * 4)
        .ok_or_else(|| EngError::BadRequest("Metal gdn_conv weights size overflows".to_owned()))?;
    let state_need = channels
        .checked_mul(3 * 4)
        .ok_or_else(|| EngError::BadRequest("Metal gdn_conv state size overflows".to_owned()))?;
    let out_need = m
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal gdn_conv out size overflows".to_owned()))?;

    require_range(shared, "proj", &call.proj, proj_need, RANGE_ALIGN)?;
    require_range(shared, "weights", &call.weights, w_need, RANGE_ALIGN)?;
    require_range(shared, "state", &call.state, state_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;

    if overlaps(&call.state, &call.proj)
        || overlaps(&call.state, &call.weights)
        || overlaps(&call.state, &call.out)
        || overlaps(&call.out, &call.proj)
        || overlaps(&call.out, &call.weights)
    {
        return Err(EngError::BadRequest(
            "Metal gdn_conv state or out overlaps another range".to_owned(),
        ));
    }

    Ok(ConvPlan {
        bindings: [
            call.proj.binding(),
            call.weights.binding(),
            call.state.binding(),
            call.out.binding(),
        ],
        params: GdnConvParams {
            m: m as u32,
            channels: channels as u32,
            ld: ld as u32,
            pad: 0,
        },
        channels,
    })
}
