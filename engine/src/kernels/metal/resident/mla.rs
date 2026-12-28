//! Absorbed Multi-Head Latent Attention (MLA) kernels on Metal.
//!
//! This module mirrors the five core CUDA `resident/block_ops.rs` MLA dispatches:
//! `mla_kv_prep`, `mla_q_absorb`, `mla_attn`, `mla_reduce`, and `mla_project`.
//! The tail of each cached latent row (`kv[rank..rank + rope]`) is strictly NoPE.
//! Every validation check returns `BadRequest` before any native call.

#[cfg(test)]
mod tests;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, checked_byte_len, overlaps, require_range, write_words};

const SOURCE: &str = include_str!("../native/mla.metal");
const KERNEL_KV_PREP: &str = "mla_kv_prep";
const KERNEL_Q_ABSORB: &str = "mla_q_absorb";
const KERNEL_ATTN: &str = "mla_attn";
const KERNEL_REDUCE: &str = "mla_reduce";
const KERNEL_PROJECT: &str = "mla_project";

pub(crate) const MLA_RANK: usize = 512;
pub(crate) const MLA_ROPE: usize = 64;
pub(crate) const MLA_GROUP: usize = 8;
pub(crate) const MLA_TILE: usize = 16;
pub(crate) const MLA_PART_STRIDE: usize = MLA_RANK + 4;

const MAX_TOKENS: usize = 65_536;
const MAX_HEADS: usize = 256;
const MAX_NOPE: usize = 512;
const MAX_ROPE: usize = 512;
const MAX_PREP_RANK: usize = 4_096;
const MAX_PROJ_RANK: usize = 1_024;
const MAX_V_DIM: usize = 1_024;
const MAX_SPLITS: usize = 128;
const F32_BYTES: usize = 4;
const F16_BYTES: usize = 2;

/// Returns the byte length of the split partial buffer for `n`, `heads`, and `splits`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
pub(crate) fn mla_part_bytes(n: usize, heads: usize, splits: usize) -> Result<usize, EngError> {
    if !heads.is_multiple_of(MLA_GROUP) {
        return Err(EngError::BadRequest(format!(
            "Metal mla_part_bytes heads={heads} must be a multiple of {MLA_GROUP}"
        )));
    }
    checked_byte_len(
        "mla part",
        &[
            n,
            heads / MLA_GROUP,
            splits,
            MLA_GROUP,
            MLA_PART_STRIDE,
            F32_BYTES,
        ],
    )
}

/// Arguments for `mla_kv_prep`: RMSNorm on `kv[:rank]` times `w`, NoPE copy on `kv[rank:]`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct MlaKvPrepCall<'b> {
    pub(crate) n: usize,
    pub(crate) rank: usize,
    pub(crate) rope: usize,
    pub(crate) pos0: usize,
    pub(crate) cells: usize,
    pub(crate) eps: f32,
    pub(crate) kv: DeviceRange<'b>,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) cache: DeviceRange<'b>,
}

/// Arguments for `mla_q_absorb`: `qeff[t][h] = [wk_b[h] . q_nope | q_rope]`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct MlaQAbsorbCall<'b> {
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) nope: usize,
    pub(crate) rope: usize,
    pub(crate) rank: usize,
    pub(crate) qb: DeviceRange<'b>,
    pub(crate) wk_b: DeviceRange<'b>,
    pub(crate) qeff: DeviceRange<'b>,
}

/// Arguments for `mla_attn`: split-KV partial softmax attention over the `f16` latent cache.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct MlaAttnCall<'b> {
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) rank: usize,
    pub(crate) rope: usize,
    pub(crate) pos0: usize,
    pub(crate) splits: usize,
    pub(crate) keys_per_split: usize,
    pub(crate) scale: f32,
    pub(crate) qeff: DeviceRange<'b>,
    pub(crate) cache: DeviceRange<'b>,
    pub(crate) part: DeviceRange<'b>,
}

/// Arguments for `mla_reduce`: combines split partials into attended latent rows.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct MlaReduceCall<'b> {
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) rank: usize,
    pub(crate) splits: usize,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) mix: DeviceRange<'b>,
}

/// Arguments for `mla_project`: `out[t][h][r] = wv_b[h][r] . mix[t][h]`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct MlaProjectCall<'b> {
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) rank: usize,
    pub(crate) v: usize,
    pub(crate) mix: DeviceRange<'b>,
    pub(crate) wv_b: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaKvPrepParams {
    n: u32,
    rank: u32,
    rope: u32,
    pos0: u32,
    eps: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaQAbsorbParams {
    n: u32,
    heads: u32,
    nope: u32,
    rope: u32,
    rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaAttnParams {
    n: u32,
    heads: u32,
    pos0: u32,
    splits: u32,
    keys_per_split: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaReduceParams {
    n: u32,
    heads: u32,
    rank: u32,
    splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaProjectParams {
    n: u32,
    heads: u32,
    rank: u32,
    v: u32,
}

const _: () = assert!(std::mem::size_of::<MlaKvPrepParams>() == 24);
const _: () = assert!(std::mem::size_of::<MlaQAbsorbParams>() == 20);
const _: () = assert!(std::mem::size_of::<MlaAttnParams>() == 24);
const _: () = assert!(std::mem::size_of::<MlaReduceParams>() == 16);
const _: () = assert!(std::mem::size_of::<MlaProjectParams>() == 16);

fn to_u32(op: &str, name: &str, v: usize) -> Result<u32, EngError> {
    u32::try_from(v).map_err(|_| EngError::BadRequest(format!("Metal {op} {name}={v} exceeds u32")))
}

fn check_disjoint(
    op: &str,
    a_name: &str,
    a: &DeviceRange<'_>,
    b_name: &str,
    b: &DeviceRange<'_>,
) -> Result<(), EngError> {
    if overlaps(a, b) {
        return Err(EngError::BadRequest(format!(
            "Metal {op} {a_name} overlaps {b_name}"
        )));
    }
    Ok(())
}

impl MetalContext {
    /// Runs `mla_kv_prep` and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_kv_prep(&self, call: MlaKvPrepCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.mla_kv_prep(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `mla_q_absorb` and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_q_absorb(&self, call: MlaQAbsorbCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.mla_q_absorb(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `mla_attn` and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_attn(&self, call: MlaAttnCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.mla_attn(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `mla_reduce` and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_reduce(&self, call: MlaReduceCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.mla_reduce(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `mla_project` and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_project(&self, call: MlaProjectCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.mla_project(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes `mla_kv_prep` into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_kv_prep(&mut self, call: MlaKvPrepCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_mla_kv_prep(shared, &call)?;
        let kernel = shared.kernel(KERNEL_KV_PREP, SOURCE)?;
        let grid: Grid = [256, call.n, 1];
        self.encode(&kernel, &bindings, &params, grid, [256, 1, 1], 1)
    }

    /// Encodes `mla_q_absorb` into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_q_absorb(&mut self, call: MlaQAbsorbCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_mla_q_absorb(shared, &call)?;
        let kernel = shared.kernel(KERNEL_Q_ABSORB, SOURCE)?;
        let grid: Grid = [128, call.n, call.heads];
        self.encode(&kernel, &bindings, &params, grid, [128, 1, 1], 1)
    }

    /// Encodes `mla_attn` into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_attn(&mut self, call: MlaAttnCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_mla_attn(shared, &call)?;
        let kernel = shared.kernel(KERNEL_ATTN, SOURCE)?;
        let groups = call.heads / MLA_GROUP;
        let grid: Grid = [groups * 256, call.n, call.splits];
        self.encode(&kernel, &bindings, &params, grid, [256, 1, 1], 1)
    }

    /// Encodes `mla_reduce` into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_reduce(&mut self, call: MlaReduceCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_mla_reduce(shared, &call)?;
        let kernel = shared.kernel(KERNEL_REDUCE, SOURCE)?;
        let grid: Grid = [128, call.n, call.heads];
        self.encode(&kernel, &bindings, &params, grid, [128, 1, 1], 1)
    }

    /// Encodes `mla_project` into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn mla_project(&mut self, call: MlaProjectCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_mla_project(shared, &call)?;
        let kernel = shared.kernel(KERNEL_PROJECT, SOURCE)?;
        let grid: Grid = [128, call.n, call.heads];
        self.encode(&kernel, &bindings, &params, grid, [128, 1, 1], 1)
    }
}

fn plan_mla_kv_prep(
    shared: &Shared,
    call: &MlaKvPrepCall<'_>,
) -> Result<([Binding; 3], [u8; 24]), EngError> {
    let end = call
        .pos0
        .checked_add(call.n)
        .ok_or_else(|| EngError::BadRequest("Metal mla_kv_prep pos0 + n overflows".into()))?;
    if !(1..=MAX_TOKENS).contains(&call.n)
        || !(1..=MAX_PREP_RANK).contains(&call.rank)
        || call.rope > MAX_ROPE
        || end > call.cells
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal mla_kv_prep geometry or eps: n={}, rank={}, rope={}, pos0={}, cells={}, eps={}",
            call.n, call.rank, call.rope, call.pos0, call.cells, call.eps
        )));
    }
    let width = call
        .rank
        .checked_add(call.rope)
        .ok_or_else(|| EngError::BadRequest("Metal mla_kv_prep width overflows".into()))?;
    let kv_need = checked_byte_len("mla_kv_prep kv", &[call.n, width, F32_BYTES])?;
    let w_need = checked_byte_len("mla_kv_prep w", &[call.rank, F32_BYTES])?;
    let cache_need = checked_byte_len("mla_kv_prep cache", &[call.cells, width, F16_BYTES])?;
    require_range(shared, "kv", &call.kv, kv_need, RANGE_ALIGN)?;
    require_range(shared, "w", &call.w, w_need, RANGE_ALIGN)?;
    require_range(shared, "cache", &call.cache, cache_need, RANGE_ALIGN)?;
    check_disjoint("mla_kv_prep", "cache", &call.cache, "kv", &call.kv)?;
    check_disjoint("mla_kv_prep", "cache", &call.cache, "w", &call.w)?;
    let p = MlaKvPrepParams {
        n: to_u32("mla_kv_prep", "n", call.n)?,
        rank: to_u32("mla_kv_prep", "rank", call.rank)?,
        rope: to_u32("mla_kv_prep", "rope", call.rope)?,
        pos0: to_u32("mla_kv_prep", "pos0", call.pos0)?,
        eps: call.eps,
        pad0: 0,
    };
    let _ = to_u32("mla_kv_prep", "pos0 + n", end)?;
    let bytes = write_words(&[p.n, p.rank, p.rope, p.pos0, p.eps.to_bits(), p.pad0]);
    Ok((
        [call.kv.binding(), call.w.binding(), call.cache.binding()],
        bytes,
    ))
}

fn plan_mla_q_absorb(
    shared: &Shared,
    call: &MlaQAbsorbCall<'_>,
) -> Result<([Binding; 3], [u8; 20]), EngError> {
    if !(1..=MAX_TOKENS).contains(&call.n)
        || !(1..=MAX_HEADS).contains(&call.heads)
        || !(1..=MAX_NOPE).contains(&call.nope)
        || call.rope > MAX_ROPE
        || !(1..=MAX_PREP_RANK).contains(&call.rank)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal mla_q_absorb geometry: n={}, heads={}, nope={}, rope={}, rank={}",
            call.n, call.heads, call.nope, call.rope, call.rank
        )));
    }
    let q_width = call
        .nope
        .checked_add(call.rope)
        .ok_or_else(|| EngError::BadRequest("Metal mla_q_absorb q_width overflows".into()))?;
    let eff_width = call
        .rank
        .checked_add(call.rope)
        .ok_or_else(|| EngError::BadRequest("Metal mla_q_absorb eff_width overflows".into()))?;
    let qb_need = checked_byte_len("mla_q_absorb qb", &[call.n, call.heads, q_width, F32_BYTES])?;
    let wk_need = checked_byte_len(
        "mla_q_absorb wk_b",
        &[call.heads, call.rank, call.nope, F32_BYTES],
    )?;
    let qeff_need = checked_byte_len(
        "mla_q_absorb qeff",
        &[call.n, call.heads, eff_width, F32_BYTES],
    )?;
    require_range(shared, "qb", &call.qb, qb_need, RANGE_ALIGN)?;
    require_range(shared, "wk_b", &call.wk_b, wk_need, RANGE_ALIGN)?;
    require_range(shared, "qeff", &call.qeff, qeff_need, RANGE_ALIGN)?;
    check_disjoint("mla_q_absorb", "qeff", &call.qeff, "qb", &call.qb)?;
    check_disjoint("mla_q_absorb", "qeff", &call.qeff, "wk_b", &call.wk_b)?;
    let p = MlaQAbsorbParams {
        n: to_u32("mla_q_absorb", "n", call.n)?,
        heads: to_u32("mla_q_absorb", "heads", call.heads)?,
        nope: to_u32("mla_q_absorb", "nope", call.nope)?,
        rope: to_u32("mla_q_absorb", "rope", call.rope)?,
        rank: to_u32("mla_q_absorb", "rank", call.rank)?,
    };
    let bytes = write_words(&[p.n, p.heads, p.nope, p.rope, p.rank]);
    Ok((
        [call.qb.binding(), call.wk_b.binding(), call.qeff.binding()],
        bytes,
    ))
}

fn plan_mla_attn(
    shared: &Shared,
    call: &MlaAttnCall<'_>,
) -> Result<([Binding; 3], [u8; 24]), EngError> {
    let end = call
        .pos0
        .checked_add(call.n)
        .ok_or_else(|| EngError::BadRequest("Metal mla_attn pos0 + n overflows".into()))?;
    let covered = call
        .splits
        .checked_mul(call.keys_per_split)
        .ok_or_else(|| {
            EngError::BadRequest("Metal mla_attn splits * keys_per_split overflows".into())
        })?;
    if !(1..=MAX_TOKENS).contains(&call.n)
        || !(MLA_GROUP..=MAX_HEADS).contains(&call.heads)
        || !call.heads.is_multiple_of(MLA_GROUP)
        || call.rank != MLA_RANK
        || call.rope != MLA_ROPE
        || !(1..=MAX_SPLITS).contains(&call.splits)
        || call.keys_per_split < MLA_TILE
        || !call.keys_per_split.is_multiple_of(MLA_TILE)
        || covered < end
        || !call.scale.is_finite()
        || call.scale <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal mla_attn geometry or scale: n={}, heads={}, rank={}, rope={}, pos0={}, splits={}, keys_per_split={}, scale={}",
            call.n,
            call.heads,
            call.rank,
            call.rope,
            call.pos0,
            call.splits,
            call.keys_per_split,
            call.scale
        )));
    }
    let width = call.rank + call.rope;
    let qeff_need = checked_byte_len("mla_attn qeff", &[call.n, call.heads, width, F32_BYTES])?;
    let cache_need = checked_byte_len("mla_attn cache", &[end, width, F16_BYTES])?;
    let part_need = mla_part_bytes(call.n, call.heads, call.splits)?;
    require_range(shared, "qeff", &call.qeff, qeff_need, RANGE_ALIGN)?;
    require_range(shared, "cache", &call.cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "part", &call.part, part_need, RANGE_ALIGN)?;
    check_disjoint("mla_attn", "part", &call.part, "qeff", &call.qeff)?;
    check_disjoint("mla_attn", "part", &call.part, "cache", &call.cache)?;
    let p = MlaAttnParams {
        n: to_u32("mla_attn", "n", call.n)?,
        heads: to_u32("mla_attn", "heads", call.heads)?,
        pos0: to_u32("mla_attn", "pos0", call.pos0)?,
        splits: to_u32("mla_attn", "splits", call.splits)?,
        keys_per_split: to_u32("mla_attn", "keys_per_split", call.keys_per_split)?,
        scale: call.scale,
    };
    let _ = to_u32("mla_attn", "pos0 + n", end)?;
    let _ = to_u32("mla_attn", "splits * keys_per_split", covered)?;
    let bytes = write_words(&[
        p.n,
        p.heads,
        p.pos0,
        p.splits,
        p.keys_per_split,
        p.scale.to_bits(),
    ]);
    Ok((
        [
            call.qeff.binding(),
            call.cache.binding(),
            call.part.binding(),
        ],
        bytes,
    ))
}

fn plan_mla_reduce(
    shared: &Shared,
    call: &MlaReduceCall<'_>,
) -> Result<([Binding; 2], [u8; 16]), EngError> {
    if !(1..=MAX_TOKENS).contains(&call.n)
        || !(MLA_GROUP..=MAX_HEADS).contains(&call.heads)
        || !call.heads.is_multiple_of(MLA_GROUP)
        || call.rank != MLA_RANK
        || !(1..=MAX_SPLITS).contains(&call.splits)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal mla_reduce geometry: n={}, heads={}, rank={}, splits={}",
            call.n, call.heads, call.rank, call.splits
        )));
    }
    let part_need = mla_part_bytes(call.n, call.heads, call.splits)?;
    let mix_need = checked_byte_len(
        "mla_reduce mix",
        &[call.n, call.heads, call.rank, F32_BYTES],
    )?;
    require_range(shared, "part", &call.part, part_need, RANGE_ALIGN)?;
    require_range(shared, "mix", &call.mix, mix_need, RANGE_ALIGN)?;
    check_disjoint("mla_reduce", "mix", &call.mix, "part", &call.part)?;
    let p = MlaReduceParams {
        n: to_u32("mla_reduce", "n", call.n)?,
        heads: to_u32("mla_reduce", "heads", call.heads)?,
        rank: to_u32("mla_reduce", "rank", call.rank)?,
        splits: to_u32("mla_reduce", "splits", call.splits)?,
    };
    let bytes = write_words(&[p.n, p.heads, p.rank, p.splits]);
    Ok(([call.part.binding(), call.mix.binding()], bytes))
}

fn plan_mla_project(
    shared: &Shared,
    call: &MlaProjectCall<'_>,
) -> Result<([Binding; 3], [u8; 16]), EngError> {
    if !(1..=MAX_TOKENS).contains(&call.n)
        || !(1..=MAX_HEADS).contains(&call.heads)
        || !(1..=MAX_PROJ_RANK).contains(&call.rank)
        || !(1..=MAX_V_DIM).contains(&call.v)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal mla_project geometry: n={}, heads={}, rank={}, v={}",
            call.n, call.heads, call.rank, call.v
        )));
    }
    let mix_need = checked_byte_len(
        "mla_project mix",
        &[call.n, call.heads, call.rank, F32_BYTES],
    )?;
    let wv_need = checked_byte_len(
        "mla_project wv_b",
        &[call.heads, call.v, call.rank, F32_BYTES],
    )?;
    let out_need = checked_byte_len("mla_project out", &[call.n, call.heads, call.v, F32_BYTES])?;
    require_range(shared, "mix", &call.mix, mix_need, RANGE_ALIGN)?;
    require_range(shared, "wv_b", &call.wv_b, wv_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;
    check_disjoint("mla_project", "out", &call.out, "mix", &call.mix)?;
    check_disjoint("mla_project", "out", &call.out, "wv_b", &call.wv_b)?;
    let p = MlaProjectParams {
        n: to_u32("mla_project", "n", call.n)?,
        heads: to_u32("mla_project", "heads", call.heads)?,
        rank: to_u32("mla_project", "rank", call.rank)?,
        v: to_u32("mla_project", "v", call.v)?,
    };
    let bytes = write_words(&[p.n, p.heads, p.rank, p.v]);
    Ok((
        [call.mix.binding(), call.wv_b.binding(), call.out.binding()],
        bytes,
    ))
}
