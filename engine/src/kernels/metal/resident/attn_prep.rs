//! Rotary attention preparation on Metal: optional per-head RMSNorm of Q and K, and NEOX RoPE over
//! the first `n_rot` dimensions at device position `*pos + t`. The preparation outputs f32 Q
//! and appends fp16 K/V to the cache in linear (`SlotMode::Position`) or sliding-window
//! (`SlotMode::Ring`) layout.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{MetalKvFormat, RANGE_ALIGN, kv_head_bytes, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/attn_prep.metal");
const KERNEL: &str = "attn_prep";
const KERNEL_Q8: &str = "attn_prep_q8";

pub(crate) const ATTN_PREP_MAX_TOKENS: usize = 65_535;
pub(crate) const ATTN_PREP_MAX_HEADS: usize = 256;
pub(crate) const ATTN_PREP_MAX_KV_HEADS: usize = 64;
pub(crate) const ATTN_PREP_MAX_ROWS: usize = (1 << 30) - 1;
pub(crate) const ATTN_STATUS_INVALID_STEP_STATE: i32 = 4;

const FLAG_GATE: u32 = 1 << 0;
const FLAG_Q_NORM: u32 = 1 << 1;
const FLAG_K_NORM: u32 = 1 << 2;
const FLAG_INV_FREQ: u32 = 1 << 3;
const FLAG_IMM_POS: u32 = 1 << 4;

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

/// Chunk variant of [`AttnPrepCall`] taking an immediate starting position `p0` instead of device
/// `pos`/`status` words.
#[derive(Clone, Copy)]
pub(crate) struct AttnPrepChunkCall<'b> {
    pub(crate) shape: AttnPrepShape,
    pub(crate) rope: RopeParams,
    pub(crate) p0: usize,
    pub(crate) proj: DeviceRange<'b>,
    pub(crate) q_norm: Option<DeviceRange<'b>>,
    pub(crate) k_norm: Option<DeviceRange<'b>>,
    pub(crate) inv_freq: Option<DeviceRange<'b>>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) q: DeviceRange<'b>,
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
    imm_pos: i32,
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
            self.imm_pos as u32,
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

enum PosSource<'b> {
    Device {
        pos: DeviceRange<'b>,
        status: DeviceRange<'b>,
    },
    Immediate(usize),
}

impl MetalContext {
    pub(crate) fn attn_prep(&self, call: AttnPrepCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_prep(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_prep_q8(&self, call: AttnPrepCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_prep_q8(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_prep_chunk(&self, call: AttnPrepChunkCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_prep_chunk(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_prep_chunk_q8(&self, call: AttnPrepChunkCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_prep_chunk_q8(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn attn_prep(&mut self, call: AttnPrepCall<'_>) -> Result<(), EngError> {
        self.attn_prep_with_format(call, MetalKvFormat::F16)
    }

    pub(crate) fn attn_prep_q8(&mut self, call: AttnPrepCall<'_>) -> Result<(), EngError> {
        self.attn_prep_with_format(call, MetalKvFormat::Int8G32)
    }

    fn attn_prep_with_format(
        &mut self,
        call: AttnPrepCall<'_>,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_attn_prep(
            shared,
            call.shape,
            call.rope,
            kv_format,
            call.proj,
            call.q_norm,
            call.k_norm,
            call.inv_freq,
            call.k_cache,
            call.v_cache,
            call.q,
            PosSource::Device {
                pos: call.pos,
                status: call.status,
            },
        )?;
        self.encode_attn_prep(plan, kv_format)
    }

    pub(crate) fn attn_prep_chunk(&mut self, call: AttnPrepChunkCall<'_>) -> Result<(), EngError> {
        self.attn_prep_chunk_with_format(call, MetalKvFormat::F16)
    }

    pub(crate) fn attn_prep_chunk_q8(
        &mut self,
        call: AttnPrepChunkCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prep_chunk_with_format(call, MetalKvFormat::Int8G32)
    }

    fn attn_prep_chunk_with_format(
        &mut self,
        call: AttnPrepChunkCall<'_>,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_attn_prep(
            shared,
            call.shape,
            call.rope,
            kv_format,
            call.proj,
            call.q_norm,
            call.k_norm,
            call.inv_freq,
            call.k_cache,
            call.v_cache,
            call.q,
            PosSource::Immediate(call.p0),
        )?;
        self.encode_attn_prep(plan, kv_format)
    }

    fn encode_attn_prep(
        &mut self,
        plan: PrepPlan,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let name = match kv_format {
            MetalKvFormat::F16 => KERNEL,
            MetalKvFormat::Int8G32 => KERNEL_Q8,
        };
        let kernel = self.shared().kernel(name, SOURCE)?;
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

fn validate_attn_prep_geometry(
    s: AttnPrepShape,
    rope: RopeParams,
) -> Result<(u32, usize), EngError> {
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
    let row_w = validate_rope_and_row_width(s, rope)?;
    Ok((ring, row_w))
}

fn validate_rope_and_row_width(s: AttnPrepShape, rope: RopeParams) -> Result<usize, EngError> {
    if !rope.eps.is_finite()
        || rope.eps <= 0.0
        || !rope.rope_base.is_finite()
        || rope.rope_base <= 1.0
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
    Ok(row_w)
}

fn require_optional_range<'a>(
    shared: &Shared,
    label: &str,
    opt: Option<DeviceRange<'a>>,
    bytes: usize,
    fallback: DeviceRange<'a>,
    flag: u32,
    flags: &mut u32,
) -> Result<DeviceRange<'a>, EngError> {
    let Some(range) = opt else {
        return Ok(fallback);
    };
    require_range(shared, label, &range, bytes, RANGE_ALIGN)?;
    *flags |= flag;
    Ok(range)
}

fn check_disjoint_ranges(
    outputs: &[DeviceRange<'_>],
    inputs: &[DeviceRange<'_>],
    opts: [Option<DeviceRange<'_>>; 3],
    prefix: &str,
    input_label: &str,
) -> Result<(), EngError> {
    for (i, a) in outputs.iter().enumerate() {
        if outputs[i + 1..].iter().any(|b| overlaps(a, b)) {
            return Err(EngError::BadRequest(format!(
                "{prefix} output ranges overlap"
            )));
        }
        if inputs.iter().any(|inp| overlaps(a, inp)) {
            return Err(EngError::BadRequest(format!(
                "{prefix} output range overlaps {input_label}"
            )));
        }
        if opts.into_iter().flatten().any(|opt| overlaps(a, &opt)) {
            return Err(EngError::BadRequest(format!(
                "{prefix} output range overlaps norm or inv_freq"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn plan_attn_prep(
    shared: &Shared,
    s: AttnPrepShape,
    rope: RopeParams,
    kv_format: MetalKvFormat,
    proj: DeviceRange<'_>,
    q_norm: Option<DeviceRange<'_>>,
    k_norm: Option<DeviceRange<'_>>,
    inv_freq: Option<DeviceRange<'_>>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    q: DeviceRange<'_>,
    pos_source: PosSource<'_>,
) -> Result<PrepPlan, EngError> {
    let (ring, row_w) = validate_attn_prep_geometry(s, rope)?;
    let proj_need = (s.m - 1)
        .checked_mul(s.ld)
        .and_then(|v| v.checked_add(row_w))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal attn_prep proj size overflows".to_owned()))?;
    let head_bytes = kv_head_bytes(s.head_dim, kv_format);
    let cache_need = s
        .rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(head_bytes))
        .ok_or_else(|| EngError::BadRequest("Metal attn_prep cache size overflows".to_owned()))?;
    let q_need =
        s.m.checked_mul(s.n_head)
            .and_then(|v| v.checked_mul(s.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("Metal attn_prep q size overflows".to_owned()))?;

    require_range(shared, "proj", &proj, proj_need, RANGE_ALIGN)?;
    require_range(shared, "k_cache", &k_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "v_cache", &v_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "q", &q, q_need, RANGE_ALIGN)?;

    let mut flags = u32::from(s.has_gate) * FLAG_GATE;
    let q_norm_range = require_optional_range(
        shared,
        "q_norm",
        q_norm,
        s.head_dim * 4,
        proj,
        FLAG_Q_NORM,
        &mut flags,
    )?;
    let k_norm_range = require_optional_range(
        shared,
        "k_norm",
        k_norm,
        s.head_dim * 4,
        proj,
        FLAG_K_NORM,
        &mut flags,
    )?;
    let inv_freq_range = require_optional_range(
        shared,
        "inv_freq",
        inv_freq.filter(|_| s.n_rot > 0),
        (s.n_rot / 2) * 4,
        proj,
        FLAG_INV_FREQ,
        &mut flags,
    )?;

    let opts = [q_norm, k_norm, inv_freq];
    let (pos_binding, status_binding, imm_pos) = match pos_source {
        PosSource::Device { pos, status } => {
            require_range(shared, "pos", &pos, 4, RANGE_ALIGN)?;
            require_range(shared, "status", &status, 4, RANGE_ALIGN)?;
            check_disjoint_ranges(
                &[k_cache, v_cache, q, status],
                &[proj, pos],
                opts,
                "Metal attn_prep",
                "input",
            )?;
            (pos.binding(), status.binding(), 0i32)
        }
        PosSource::Immediate(p0) => {
            let p0_i32 = i32::try_from(p0).map_err(|_| {
                EngError::BadRequest(format!("Metal attn_prep_chunk p0 {p0} exceeds i32::MAX"))
            })?;
            let valid = if ring == 0 {
                p0.checked_add(s.m).is_some_and(|end| end <= s.rows)
            } else {
                p0 < (1usize << 30)
            };
            if !valid {
                return Err(EngError::BadRequest(format!(
                    "Metal attn_prep_chunk p0 {p0} with m={} exceeds rows={}",
                    s.m, s.rows
                )));
            }
            check_disjoint_ranges(
                &[k_cache, v_cache, q],
                &[proj],
                opts,
                "Metal attn_prep_chunk",
                "proj",
            )?;
            flags |= FLAG_IMM_POS;
            (proj.binding(), q.binding(), p0_i32)
        }
    };

    Ok(PrepPlan {
        bindings: [
            proj.binding(),
            q_norm_range.binding(),
            k_norm_range.binding(),
            inv_freq_range.binding(),
            pos_binding,
            k_cache.binding(),
            v_cache.binding(),
            q.binding(),
            status_binding,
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
            eps: rope.eps,
            rope_base: rope.rope_base,
            imm_pos,
        },
        head_slots: s.n_head + 2 * s.n_kv_head,
        m: s.m,
        head_dim: s.head_dim,
    })
}
