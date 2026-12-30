//! Gated DeltaNet recurrence kernel on Metal (single-token decode and sequential multi-token scan).
//!
//! Matches CUDA's `resident/gdn_delta.rs` state layout (`f32 [n_v_heads][128 key i][128 value j]`,
//! `j` fastest) and math: L2-normalized q (`* 1/sqrt(128)`) and k, `decay = exp(softplus(alpha +
//! dt_bias) * a)`, `beta = sigmoid(beta_logit)`, in-place state decay + delta correction +
//! rank-one update + query readout + gated RMSNorm (`* silu(z)` or `* sigmoid(z)`).

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, checked_byte_len, overlaps, require_range, write_words};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/gdn_delta.metal");
const KERNEL: &str = "gdn_delta";
const KERNEL_TILED: &str = "gdn_delta_tiled";
const KERNEL_NORM_GATE: &str = "gdn_norm_gate";
const KERNEL_CHANNELS_TILED: &str = "gdn_delta_channels_tiled";
const KERNEL_NORM_GATE_CHANNELS: &str = "gdn_norm_gate_channels";

pub(crate) fn gdn_tiled_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_METAL_GDN_TILED").as_deref() != Ok("0"))
}

pub(crate) const GDN_HEAD_DIM: usize = 128;
pub(crate) const GDN_EPS: f32 = 1.0e-6_f32;
const MAX_M: usize = 32_768;
const MAX_K_HEADS: usize = 64;
const MAX_V_HEADS: usize = 128;
const MAX_CONV_LD: usize = 1 << 20;
const MAX_LD: usize = 1 << 22;
const FLAG_GROUPED: u32 = 1 << 0;
const FLAG_SIGMOID_GATE: u32 = 1 << 1;
const FLAG_ADD_EPS_L2: u32 = 1 << 2;

/// L2 normalization rule for queries and keys in channel-decay GDN.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GdnDeltaL2 {
    #[default]
    Ggml,
    AddEps,
}

/// Geometry and math mode for per-channel decay Gated DeltaNet calls.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnDeltaChannelShape {
    pub(crate) m: usize,
    pub(crate) n_k_heads: usize,
    pub(crate) n_v_heads: usize,
    pub(crate) conv_ld: usize,
    pub(crate) ld: usize,
    pub(crate) z_off: usize,
    pub(crate) beta_off: usize,
    pub(crate) grouped_key_heads: bool,
    pub(crate) l2: GdnDeltaL2,
    pub(crate) gate: GdnDeltaGate,
}

/// Arguments for a per-channel decay Gated DeltaNet dispatch.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct GdnDeltaChannelCall<'b> {
    pub(crate) shape: GdnDeltaChannelShape,
    pub(crate) eps: f32,
    pub(crate) norm_eps: f32,
    pub(crate) conv: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) decay: DeviceRange<'b>,
    pub(crate) norm_w: DeviceRange<'b>,
    pub(crate) state: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Output gate activation applied after per-head RMS normalization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GdnDeltaGate {
    #[default]
    Silu,
    Sigmoid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnDeltaShape {
    pub(crate) m: usize,
    pub(crate) n_k_heads: usize,
    pub(crate) n_v_heads: usize,
    pub(crate) conv_ld: usize,
    pub(crate) ld: usize,
    pub(crate) z_off: usize,
    pub(crate) beta_off: usize,
    pub(crate) alpha_off: usize,
    pub(crate) grouped_key_heads: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct GdnDeltaWeights<'b> {
    pub(crate) a: DeviceRange<'b>,
    pub(crate) dt_bias: DeviceRange<'b>,
    pub(crate) norm_w: DeviceRange<'b>,
}

#[derive(Clone, Copy)]
pub(crate) struct GdnDeltaCall<'b> {
    pub(crate) shape: GdnDeltaShape,
    pub(crate) eps: f32,
    pub(crate) conv: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) weights: GdnDeltaWeights<'b>,
    pub(crate) state: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnDeltaParams {
    m: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    conv_ld: u32,
    ld: u32,
    z_off: u32,
    beta_off: u32,
    alpha_off: u32,
    flags: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(std::mem::size_of::<GdnDeltaParams>() == 48);

impl GdnDeltaParams {
    fn bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let words = [
            self.m,
            self.n_k_heads,
            self.n_v_heads,
            self.conv_ld,
            self.ld,
            self.z_off,
            self.beta_off,
            self.alpha_off,
            self.flags,
            self.eps.to_bits(),
            self.pad0,
            self.pad1,
        ];
        for (slot, word) in words.into_iter().enumerate() {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

struct DeltaPlan {
    bindings: [Binding; 7],
    params: GdnDeltaParams,
    n_v_heads: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnDeltaChannelParams {
    m: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    conv_ld: u32,
    ld: u32,
    z_off: u32,
    beta_off: u32,
    flags: u32,
    eps: f32,
    norm_eps: f32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(std::mem::size_of::<GdnDeltaChannelParams>() == 48);

impl GdnDeltaChannelParams {
    fn bytes(self) -> [u8; 48] {
        write_words(&[
            self.m,
            self.n_k_heads,
            self.n_v_heads,
            self.conv_ld,
            self.ld,
            self.z_off,
            self.beta_off,
            self.flags,
            self.eps.to_bits(),
            self.norm_eps.to_bits(),
            self.pad0,
            self.pad1,
        ])
    }
}

struct DeltaChannelPlan {
    bindings: [Binding; 5],
    norm_bindings: [Binding; 3],
    params: GdnDeltaChannelParams,
    n_v_heads: usize,
}

impl MetalContext {
    pub(crate) fn gdn_delta(&self, call: GdnDeltaCall<'_>) -> Result<(), EngError> {
        self.gdn_delta_with_gate(call, GdnDeltaGate::Silu)
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "called by MetalContext::gdn_delta and unit tests; Metal::gdn_delta_heads uses Frame::gdn_delta_with_gate"
        )
    )]
    pub(crate) fn gdn_delta_with_gate(
        &self,
        call: GdnDeltaCall<'_>,
        gate: GdnDeltaGate,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gdn_delta_with_gate(call, gate)?;
        frame.drain().map(|_| ())
    }

    /// Runs one per-channel decay Gated DeltaNet dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn gdn_delta_channels(&self, call: GdnDeltaChannelCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gdn_delta_channels(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn gdn_delta(&mut self, call: GdnDeltaCall<'_>) -> Result<(), EngError> {
        self.gdn_delta_with_gate(call, GdnDeltaGate::Silu)
    }

    pub(crate) fn gdn_delta_with_gate(
        &mut self,
        call: GdnDeltaCall<'_>,
        gate: GdnDeltaGate,
    ) -> Result<(), EngError> {
        self.encode_gdn_delta(call, gate, gdn_tiled_enabled())
    }

    /// Encodes per-channel decay Gated DeltaNet recurrence followed by gated RMSNorm.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn gdn_delta_channels(
        &mut self,
        call: GdnDeltaChannelCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_gdn_delta_channels(shared, &call)?;
        let param_bytes = plan.params.bytes();
        let k_tiled = shared.kernel(KERNEL_CHANNELS_TILED, SOURCE)?;
        let k_norm = shared.kernel(KERNEL_NORM_GATE_CHANNELS, SOURCE)?;
        let grid_tiled: Grid = [plan.n_v_heads * 4 * 256, 1, 1];
        self.encode(
            &k_tiled,
            &plan.bindings,
            &param_bytes,
            grid_tiled,
            [256, 1, 1],
            1,
        )?;
        let grid_norm: Grid = [plan.n_v_heads * GDN_HEAD_DIM, plan.params.m as usize, 1];
        self.encode(
            &k_norm,
            &plan.norm_bindings,
            &param_bytes,
            grid_norm,
            [GDN_HEAD_DIM, 1, 1],
            1,
        )
    }

    fn encode_gdn_delta(
        &mut self,
        call: GdnDeltaCall<'_>,
        gate: GdnDeltaGate,
        tiled: bool,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_gdn_delta(shared, &call, gate)?;
        let param_bytes = plan.params.bytes();
        if tiled {
            let k_tiled = shared.kernel(KERNEL_TILED, SOURCE)?;
            let k_norm = shared.kernel(KERNEL_NORM_GATE, SOURCE)?;
            // 4 TGs per value head x 256 threads/TG (32 value lanes x 8 key stripes).
            let grid_tiled: Grid = [plan.n_v_heads * 4 * 256, 1, 1];
            self.encode(
                &k_tiled,
                &plan.bindings,
                &param_bytes,
                grid_tiled,
                [256, 1, 1],
                1,
            )?;
            let norm_bindings = [plan.bindings[1], plan.bindings[4], plan.bindings[6]];
            let grid_norm: Grid = [plan.n_v_heads * GDN_HEAD_DIM, plan.params.m as usize, 1];
            self.encode(
                &k_norm,
                &norm_bindings,
                &param_bytes,
                grid_norm,
                [GDN_HEAD_DIM, 1, 1],
                1,
            )
        } else {
            let kernel = shared.kernel(KERNEL, SOURCE)?;
            let grid: Grid = [plan.n_v_heads * GDN_HEAD_DIM, 1, 1];
            self.encode(
                &kernel,
                &plan.bindings,
                &param_bytes,
                grid,
                [GDN_HEAD_DIM, 1, 1],
                1,
            )
        }
    }
}

fn plan_gdn_delta(
    shared: &Shared,
    call: &GdnDeltaCall<'_>,
    gate: GdnDeltaGate,
) -> Result<DeltaPlan, EngError> {
    let s = call.shape;
    if !(1..=MAX_M).contains(&s.m)
        || !(1..=MAX_K_HEADS).contains(&s.n_k_heads)
        || !(1..=MAX_V_HEADS).contains(&s.n_v_heads)
        || !s.n_v_heads.is_multiple_of(s.n_k_heads)
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gdn_delta geometry or eps: {s:?}, eps={}",
            call.eps
        )));
    }
    let conv_cols = (2 * s.n_k_heads + s.n_v_heads) * GDN_HEAD_DIM;
    let z_end = s
        .z_off
        .checked_add(s.n_v_heads * GDN_HEAD_DIM)
        .ok_or_else(|| EngError::BadRequest("Metal gdn_delta z_off overflows".to_owned()))?;
    let beta_end = s
        .beta_off
        .checked_add(s.n_v_heads)
        .ok_or_else(|| EngError::BadRequest("Metal gdn_delta beta_off overflows".to_owned()))?;
    let alpha_end = s
        .alpha_off
        .checked_add(s.n_v_heads)
        .ok_or_else(|| EngError::BadRequest("Metal gdn_delta alpha_off overflows".to_owned()))?;
    let proj_end = z_end.max(beta_end).max(alpha_end);
    if s.conv_ld < conv_cols || s.conv_ld > MAX_CONV_LD || s.ld < proj_end || s.ld > MAX_LD {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gdn_delta strides: conv_ld={} (need >= {conv_cols}), ld={} (need >= {proj_end})",
            s.conv_ld, s.ld
        )));
    }

    let conv_need = (s.m - 1)
        .checked_mul(s.conv_ld)
        .and_then(|v| v.checked_add(conv_cols))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal gdn_delta conv size overflows".to_owned()))?;
    let proj_need = (s.m - 1)
        .checked_mul(s.ld)
        .and_then(|v| v.checked_add(proj_end))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal gdn_delta proj size overflows".to_owned()))?;
    let state_need = s
        .n_v_heads
        .checked_mul(GDN_HEAD_DIM * GDN_HEAD_DIM * 4)
        .ok_or_else(|| EngError::BadRequest("Metal gdn_delta state size overflows".to_owned()))?;
    let out_need =
        s.m.checked_mul(s.n_v_heads * GDN_HEAD_DIM * 4)
            .ok_or_else(|| EngError::BadRequest("Metal gdn_delta out size overflows".to_owned()))?;

    require_range(shared, "conv", &call.conv, conv_need, RANGE_ALIGN)?;
    require_range(shared, "proj", &call.proj, proj_need, RANGE_ALIGN)?;
    require_range(shared, "a", &call.weights.a, s.n_v_heads * 4, RANGE_ALIGN)?;
    require_range(
        shared,
        "dt_bias",
        &call.weights.dt_bias,
        s.n_v_heads * 4,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "norm_w",
        &call.weights.norm_w,
        GDN_HEAD_DIM * 4,
        RANGE_ALIGN,
    )?;
    require_range(shared, "state", &call.state, state_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;

    let inputs = [
        call.conv,
        call.proj,
        call.weights.a,
        call.weights.dt_bias,
        call.weights.norm_w,
    ];
    if overlaps(&call.state, &call.out) {
        return Err(EngError::BadRequest(
            "Metal gdn_delta state overlaps out".to_owned(),
        ));
    }
    for inp in &inputs {
        if overlaps(&call.state, inp) || overlaps(&call.out, inp) {
            return Err(EngError::BadRequest(
                "Metal gdn_delta state or out overlaps an input range".to_owned(),
            ));
        }
    }

    Ok(DeltaPlan {
        bindings: [
            call.conv.binding(),
            call.proj.binding(),
            call.weights.a.binding(),
            call.weights.dt_bias.binding(),
            call.weights.norm_w.binding(),
            call.state.binding(),
            call.out.binding(),
        ],
        params: GdnDeltaParams {
            m: s.m as u32,
            n_k_heads: s.n_k_heads as u32,
            n_v_heads: s.n_v_heads as u32,
            conv_ld: s.conv_ld as u32,
            ld: s.ld as u32,
            z_off: s.z_off as u32,
            beta_off: s.beta_off as u32,
            alpha_off: s.alpha_off as u32,
            flags: (u32::from(s.grouped_key_heads) * FLAG_GROUPED)
                | (u32::from(gate == GdnDeltaGate::Sigmoid) * FLAG_SIGMOID_GATE),
            eps: call.eps,
            pad0: 0,
            pad1: 0,
        },
        n_v_heads: s.n_v_heads,
    })
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
fn plan_gdn_delta_channels(
    shared: &Shared,
    call: &GdnDeltaChannelCall<'_>,
) -> Result<DeltaChannelPlan, EngError> {
    let s = call.shape;
    if !(1..=MAX_M).contains(&s.m)
        || !(1..=MAX_K_HEADS).contains(&s.n_k_heads)
        || !(1..=MAX_V_HEADS).contains(&s.n_v_heads)
        || !s.n_v_heads.is_multiple_of(s.n_k_heads)
        || !call.eps.is_finite()
        || call.eps <= 0.0
        || !call.norm_eps.is_finite()
        || call.norm_eps <= 0.0
        || call.norm_eps > 1.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gdn_delta_channels geometry or eps: {s:?}, eps={}, norm_eps={}",
            call.eps, call.norm_eps
        )));
    }
    let conv_cols = (2 * s.n_k_heads + s.n_v_heads) * GDN_HEAD_DIM;
    let z_end = s
        .z_off
        .checked_add(s.n_v_heads * GDN_HEAD_DIM)
        .ok_or_else(|| {
            EngError::BadRequest("Metal gdn_delta_channels z_off overflows".to_owned())
        })?;
    let beta_end = s.beta_off.checked_add(s.n_v_heads).ok_or_else(|| {
        EngError::BadRequest("Metal gdn_delta_channels beta_off overflows".to_owned())
    })?;
    let proj_end = z_end.max(beta_end);
    if s.conv_ld < conv_cols || s.conv_ld > MAX_CONV_LD || s.ld < proj_end || s.ld > MAX_LD {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gdn_delta_channels strides: conv_ld={} (need >= {conv_cols}), ld={} (need >= {proj_end})",
            s.conv_ld, s.ld
        )));
    }
    let conv_elems = (s.m - 1)
        .checked_mul(s.conv_ld)
        .and_then(|v| v.checked_add(conv_cols))
        .ok_or_else(|| {
            EngError::BadRequest("Metal gdn_delta_channels conv size overflows".to_owned())
        })?;
    let proj_elems = (s.m - 1)
        .checked_mul(s.ld)
        .and_then(|v| v.checked_add(proj_end))
        .ok_or_else(|| {
            EngError::BadRequest("Metal gdn_delta_channels proj size overflows".to_owned())
        })?;
    let conv_need = checked_byte_len("gdn_delta_channels conv", &[conv_elems, 4])?;
    let proj_need = checked_byte_len("gdn_delta_channels proj", &[proj_elems, 4])?;
    let decay_need = checked_byte_len(
        "gdn_delta_channels decay",
        &[s.m, s.n_v_heads, GDN_HEAD_DIM, 4],
    )?;
    let norm_w_need = checked_byte_len("gdn_delta_channels norm_w", &[GDN_HEAD_DIM, 4])?;
    let state_need = checked_byte_len(
        "gdn_delta_channels state",
        &[s.n_v_heads, GDN_HEAD_DIM, GDN_HEAD_DIM, 4],
    )?;
    let out_need = checked_byte_len(
        "gdn_delta_channels out",
        &[s.m, s.n_v_heads, GDN_HEAD_DIM, 4],
    )?;

    require_range(shared, "conv", &call.conv, conv_need, RANGE_ALIGN)?;
    require_range(shared, "proj", &call.proj, proj_need, RANGE_ALIGN)?;
    require_range(shared, "decay", &call.decay, decay_need, RANGE_ALIGN)?;
    require_range(shared, "norm_w", &call.norm_w, norm_w_need, RANGE_ALIGN)?;
    require_range(shared, "state", &call.state, state_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;

    let inputs = [call.conv, call.proj, call.decay, call.norm_w];
    if overlaps(&call.state, &call.out) {
        return Err(EngError::BadRequest(
            "Metal gdn_delta_channels state overlaps out".to_owned(),
        ));
    }
    for inp in &inputs {
        if overlaps(&call.state, inp) || overlaps(&call.out, inp) {
            return Err(EngError::BadRequest(
                "Metal gdn_delta_channels state or out overlaps an input range".to_owned(),
            ));
        }
    }

    let to_u32 = |name: &str, v: usize| -> Result<u32, EngError> {
        u32::try_from(v).map_err(|_| {
            EngError::BadRequest(format!(
                "Metal gdn_delta_channels {name}={v} exceeds u32::MAX"
            ))
        })
    };
    let flags = (u32::from(s.grouped_key_heads) * FLAG_GROUPED)
        | (u32::from(s.gate == GdnDeltaGate::Sigmoid) * FLAG_SIGMOID_GATE)
        | (u32::from(s.l2 == GdnDeltaL2::AddEps) * FLAG_ADD_EPS_L2);

    Ok(DeltaChannelPlan {
        bindings: [
            call.conv.binding(),
            call.proj.binding(),
            call.decay.binding(),
            call.state.binding(),
            call.out.binding(),
        ],
        norm_bindings: [
            call.proj.binding(),
            call.norm_w.binding(),
            call.out.binding(),
        ],
        params: GdnDeltaChannelParams {
            m: to_u32("m", s.m)?,
            n_k_heads: to_u32("n_k_heads", s.n_k_heads)?,
            n_v_heads: to_u32("n_v_heads", s.n_v_heads)?,
            conv_ld: to_u32("conv_ld", s.conv_ld)?,
            ld: to_u32("ld", s.ld)?,
            z_off: to_u32("z_off", s.z_off)?,
            beta_off: to_u32("beta_off", s.beta_off)?,
            flags,
            eps: call.eps,
            norm_eps: call.norm_eps,
            pad0: 0,
            pad1: 0,
        },
        n_v_heads: s.n_v_heads,
    })
}
