//! Rotary attention preparation on Metal: optional per-head RMSNorm of Q and K, NEOX RoPE over
//! the first `n_rot` dimensions at device position `*pos + t`, f32 Q output, and fp16 K/V cache
//! append in linear (`SlotMode::Position`) or sliding-window (`SlotMode::Ring`) layout.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/attn_prep.metal");
const KERNEL: &str = "attn_prep";

pub(crate) const ATTN_PREP_MAX_TOKENS: usize = 65_535;
pub(crate) const ATTN_PREP_MAX_HEADS: usize = 256;
pub(crate) const ATTN_PREP_MAX_KV_HEADS: usize = 64;
pub(crate) const ATTN_PREP_MAX_ROWS: usize = (1 << 30) - 1;
pub(crate) const ATTN_STATUS_INVALID_STEP_STATE: i32 = 4;

const FLAG_GATE: u32 = 1 << 0;
const FLAG_Q_NORM: u32 = 1 << 1;
const FLAG_K_NORM: u32 = 1 << 2;
const FLAG_INV_FREQ: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotMode {
    Position,
    Ring(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnPrepShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) n_rot: usize,
    pub(crate) has_gate: bool,
    pub(crate) slot: SlotMode,
    pub(crate) rows: usize,
    pub(crate) ld: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RopeParams {
    pub(crate) eps: f32,
    pub(crate) rope_base: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct AttnPrepCall<'b> {
    pub(crate) shape: AttnPrepShape,
    pub(crate) rope: RopeParams,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) q_norm: Option<DeviceRange<'b>>,
    pub(crate) k_norm: Option<DeviceRange<'b>>,
    pub(crate) inv_freq: Option<DeviceRange<'b>>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) pos: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPrepParams {
    m: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    n_rot: u32,
    ld: u32,
    rows: u32,
    ring: u32,
    flags: u32,
    eps: f32,
    rope_base: f32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<AttnPrepParams>() == 48);

impl AttnPrepParams {
    fn bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let words = [
            self.m,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.n_rot,
            self.ld,
            self.rows,
            self.ring,
            self.flags,
            self.eps.to_bits(),
            self.rope_base.to_bits(),
            self.pad,
        ];
        for (slot, word) in words.into_iter().enumerate() {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

struct PrepPlan {
    bindings: [Binding; 9],
    params: AttnPrepParams,
    head_slots: usize,
    m: usize,
    head_dim: usize,
}

impl MetalContext {
    pub(crate) fn attn_prep(&self, call: AttnPrepCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_prep(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn attn_prep(&mut self, call: AttnPrepCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_attn_prep(shared, &call)?;
        let kernel = shared.kernel(KERNEL, SOURCE)?;
        let grid: Grid = [plan.head_slots * plan.head_dim, plan.m, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [plan.head_dim, 1, 1],
            1,
        )
    }
}

fn plan_attn_prep(shared: &Shared, call: &AttnPrepCall<'_>) -> Result<PrepPlan, EngError> {
    let s = call.shape;
    if !matches!(s.head_dim, 64 | 128 | 256) {
        return Err(EngError::BadRequest(format!(
            "Metal attn_prep requires head_dim in {{64, 128, 256}}, got {}",
            s.head_dim
        )));
    }
    if !(1..=ATTN_PREP_MAX_TOKENS).contains(&s.m)
        || !(1..=ATTN_PREP_MAX_HEADS).contains(&s.n_head)
        || !(1..=ATTN_PREP_MAX_KV_HEADS).contains(&s.n_kv_head)
        || !s.n_head.is_multiple_of(s.n_kv_head)
        || s.n_rot == 0
        || s.n_rot > s.head_dim
        || !s.n_rot.is_multiple_of(2)
        || !(1..=ATTN_PREP_MAX_ROWS).contains(&s.rows)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal attn_prep geometry: {s:?}"
        )));
    }
    let ring = match s.slot {
        SlotMode::Position => 0u32,
        SlotMode::Ring(r) => {
            if r == 0 || r as usize > s.rows {
                return Err(EngError::BadRequest(format!(
                    "Metal attn_prep ring {r} must be in 1..={}",
                    s.rows
                )));
            }
            r
        }
    };
    if !call.rope.eps.is_finite()
        || call.rope.eps <= 0.0
        || !call.rope.rope_base.is_finite()
        || call.rope.rope_base <= 1.0
    {
        return Err(EngError::BadRequest(
            "Metal attn_prep requires finite eps > 0 and rope_base > 1".to_owned(),
        ));
    }
    let q_stride = if s.has_gate {
        2 * s.head_dim
    } else {
        s.head_dim
    };
    let row_w = s
        .n_head
        .checked_mul(q_stride)
        .and_then(|v| v.checked_add(s.n_kv_head.checked_mul(2 * s.head_dim)?))
        .ok_or_else(|| EngError::BadRequest("Metal attn_prep row width overflows".to_owned()))?;
    if s.ld < row_w {
        return Err(EngError::BadRequest(format!(
            "Metal attn_prep ld {} is below row width {row_w}",
            s.ld
        )));
    }
    let proj_need = (s.m - 1)
        .checked_mul(s.ld)
        .and_then(|v| v.checked_add(row_w))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal attn_prep proj size overflows".to_owned()))?;
    let cache_need = s
        .rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::BadRequest("Metal attn_prep cache size overflows".to_owned()))?;
    let q_need =
        s.m.checked_mul(s.n_head)
            .and_then(|v| v.checked_mul(s.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("Metal attn_prep q size overflows".to_owned()))?;

    require_range(shared, "proj", &call.proj, proj_need, RANGE_ALIGN)?;
    require_range(shared, "k_cache", &call.k_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "v_cache", &call.v_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "q", &call.q, q_need, RANGE_ALIGN)?;
    require_range(shared, "pos", &call.pos, 4, RANGE_ALIGN)?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let mut flags = u32::from(s.has_gate) * FLAG_GATE;
    let q_norm_range = match call.q_norm {
        Some(r) => {
            require_range(shared, "q_norm", &r, s.head_dim * 4, RANGE_ALIGN)?;
            flags |= FLAG_Q_NORM;
            r
        }
        None => call.proj,
    };
    let k_norm_range = match call.k_norm {
        Some(r) => {
            require_range(shared, "k_norm", &r, s.head_dim * 4, RANGE_ALIGN)?;
            flags |= FLAG_K_NORM;
            r
        }
        None => call.proj,
    };
    let inv_freq_range = match call.inv_freq {
        Some(r) => {
            require_range(shared, "inv_freq", &r, (s.n_rot / 2) * 4, RANGE_ALIGN)?;
            flags |= FLAG_INV_FREQ;
            r
        }
        None => call.proj,
    };

    let outputs = [call.k_cache, call.v_cache, call.q, call.status];
    let inputs = [call.proj, call.pos];
    for (i, a) in outputs.iter().enumerate() {
        for b in &outputs[i + 1..] {
            if overlaps(a, b) {
                return Err(EngError::BadRequest(
                    "Metal attn_prep output ranges overlap".to_owned(),
                ));
            }
        }
        for inp in &inputs {
            if overlaps(a, inp) {
                return Err(EngError::BadRequest(
                    "Metal attn_prep output range overlaps input".to_owned(),
                ));
            }
        }
        for opt in [call.q_norm, call.k_norm, call.inv_freq]
            .into_iter()
            .flatten()
        {
            if overlaps(a, &opt) {
                return Err(EngError::BadRequest(
                    "Metal attn_prep output range overlaps norm or inv_freq".to_owned(),
                ));
            }
        }
    }

    Ok(PrepPlan {
        bindings: [
            call.proj.binding(),
            q_norm_range.binding(),
            k_norm_range.binding(),
            inv_freq_range.binding(),
            call.pos.binding(),
            call.k_cache.binding(),
            call.v_cache.binding(),
            call.q.binding(),
            call.status.binding(),
        ],
        params: AttnPrepParams {
            m: s.m as u32,
            n_head: s.n_head as u32,
            n_kv_head: s.n_kv_head as u32,
            head_dim: s.head_dim as u32,
            n_rot: s.n_rot as u32,
            ld: s.ld as u32,
            rows: s.rows as u32,
            ring,
            flags,
            eps: call.rope.eps,
            rope_base: call.rope.rope_base,
            pad: 0,
        },
        head_slots: s.n_head + 2 * s.n_kv_head,
        m: s.m,
        head_dim: s.head_dim,
    })
}
