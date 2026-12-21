//! Safe launch wrapper of the attention preparation of one full-attention layer: per-head
//! RMSNorm of q and k, NEOX rope over the first `n_rot` dimensions at the position `*pos + t`
//! read from the device, the f32 `q` output, and the append of the normed and rotated k and the
//! unchanged v to the fp16 KV cache at the same rows.
//!
//! [`CudaContext::attn_prep`] queues one kernel on a [`DeviceStream`] and returns. The call
//! allocates nothing, copies nothing and never synchronizes; a fault in the queued work surfaces
//! at the next synchronize of the stream and latches the backend there.
//!
//! The device `pos` word (`StepParams.pos`) is authoritative. The kernel reads only that word:
//! token `t` goes to row `*pos + t` of both caches. The host value `admit_pos` is advisory: it is
//! used for the admission check [`ensure_rows`] and for nothing else, and it never reaches the
//! kernel. The caller owns the host mirror of the word and runs the admission check per replay
//! window; in a captured graph `admit_pos` is checked once, at capture. If the host value and
//! the word disagree in range, the kernel writes the row the word names. A word outside
//! `0..=rows - m` is refused on the device: no KV row is written, every `q` element is NaN and
//! mask 4 is OR-ed into the status word (`StepParams.status`), so the host may see status bits 1,
//! 2 and 4 in any combination (precedence 4, 1, 2).
//!
//! Layouts: `proj` is f32 `[m][ld]`; per q head `[q 256 | gate 256]`, then `n_kv_head` k heads of
//! 256, then `n_kv_head` v heads of 256. The gate half is not read here: the decode attention reads
//! head `h`'s gate from the same row at column `h * 512 + 256 + d`. `q` is f32 `[m][n_head][256]`,
//! normed times weight, then rotated, not scaled. The caches are fp16 `[rows][n_kv_head][256]`,
//! rounded to nearest even.
//!
//! Head size 128 or 256 with an output gate and a linear cache (`SlotMode::Position`) run. Mellum
//! (no gate, a ring on 21 layers) needs a new kernel behind this API, and is refused as
//! `BadRequest` before any native call. Every 256 in the layouts below is the head size.
//!
//! Every argument is checked here, before any native call: the rules mirror `valid_attn_prep` of
//! `attn_prep.cu`, so the native entry cannot return `INVALID_ARGUMENT` (which would latch the
//! backend). The ranges are converted with `raw_range` first, then the shape rules (tag
//! `attn_prep: <rule>`), then the admission check, then `require_fit` and `require_apart`; on a
//! latched context a call with a bad range or argument still answers `BadRequest`, and a call
//! with good arguments answers the latch error (`launch_on` checks the terminal flag itself).
//!
//! RoPE accuracy: the kernel computes the angle in f32. The tests hold it to the class RP1: f32
//! RoPE angle, checked against an f64 reference only up to about position 1,150.
//!
//! [`CudaContext::attn_prep_rows`] is the f32 rows entry of the same kernel, the Int8G32 KV
//! handoff: the same math stores the post-rope k and the unchanged v as f32 at
//! `[t][n_kv_head][256]` of `k_rows`/`v_rows`, indexed by the token `t` instead of the position,
//! and no fp16 cache byte is written. The device `pos` word is bounded by the Int8G32 plane cell
//! count (`shape.rows`), the poison rule is the same (no row, NaN `q`, mask 4), and `m` is at most
//! the decode bound of `kv8_append` (16): chunk prefill under Int8G32 uses the chunk entry of
//! `prefill/attn_prep_chunk.rs`, not this one. The step op list wires it.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
use crate::kernels::cuda::native::resident::attn_prep::{
    AttnInts, AttnPrepRaw, SLOT_RING, attn_prep_launch,
};
use crate::kernels::cuda::native::resident::{
    AttnPrepRowsRaw, attn_prep_f32_cache_launch, attn_prep_rows_launch,
};
use crate::kernels::cuda::resident::step_params::ensure_rows;
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

/// The head size the kernel was written for, and the widest of the two it runs.
pub(crate) const HEAD_DIM: usize = 256;
/// The head sizes the kernel runs: one thread per head dimension.
pub(crate) const HEAD_DIMS: [usize; 2] = [128, HEAD_DIM];
/// The most tokens one call takes (the grid's y extent).
pub(crate) const MAX_TOKENS: usize = 65_535;
pub(crate) const MAX_N_HEAD: usize = 256;
pub(crate) const MAX_N_KV_HEAD: usize = 64;
pub(crate) const MAX_ROWS: usize = (1 << 30) - 1;
const fn norm_bytes(head_dim: usize) -> usize {
    head_dim * 4
}

/// Where row `*pos + t` of the cache lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotMode {
    /// The row is the position (a linear cache).
    Position,
    /// The row is the position modulo the ring length (sliding window).
    Ring(u32),
}

/// Geometry of one call: `m` tokens, `n_head` query heads over `n_kv_head` kv heads, the head
/// size, the rotated dimensions `n_rot` (a power of two in `2..=256`), whether the projection
/// row carries an output gate, the slot mode, the cache length `rows` and the row length `ld` of
/// the projection.
#[derive(Debug, Clone, Copy)]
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

/// The scalars of the norm and the rope: `eps` finite and above 0 (GGUF
/// `layer_norm_rms_epsilon`), `rope_base` finite and above 1 (GGUF `rope.freq_base`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RopeParams {
    pub(crate) eps: f32,
    pub(crate) rope_base: f32,
}

/// One attention preparation call. All ranges are device ranges of this context.
///
/// - `admit_pos`: the host's advisory position of token 0, used only for the admission check
///   `ensure_rows(admit_pos, m, rows)`; the kernel never sees it.
/// - `proj`: f32 `[m][ld]`, 4-byte aligned, see the module doc for the row layout.
/// - `norms`: the per-head RMSNorm weights of the query and key heads, f32 `head_dim` each,
///   4-byte aligned; they may alias each other. `None` for a layer whose heads are not
///   normalized: q and k go to the rope as they are.
/// - `k_cache`, `v_cache`: fp16 `[rows][n_kv_head][256]`, 16-byte aligned; row `*pos + t` is
///   written.
/// - `q`: f32 `[m][n_head][256]`, 16-byte aligned; NaN on a refused launch.
/// - `pos`: one device `i32` (`StepParams.pos`), 4-byte aligned; read only.
/// - `status`: one device `i32` (`StepParams.status`), 4-byte aligned; receives mask 4 on a
///   refused launch and is untouched by a valid one.
pub(crate) struct AttnPrepCall<'b> {
    pub(crate) shape: AttnPrepShape,
    pub(crate) rope: RopeParams,
    pub(crate) admit_pos: usize,
    pub(crate) proj: DeviceRange<'b>,
    /// The per-head RMSNorm weights of the query and key heads, or `None` for a layer whose
    /// heads are not normalized.
    pub(crate) norms: Option<(DeviceRange<'b>, DeviceRange<'b>)>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) pos: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    /// The YaRN inverse-frequency table (n_rot/2 f32), or `None` to derive the
    /// frequencies from `rope_base` (every family before SenseNova-Loop).
    pub(crate) inv_freq: Option<DeviceRange<'b>>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("attn_prep: {tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

fn ranged(tag: &str, value: usize, low: usize, high: usize) -> Result<c_int, EngError> {
    if !(low..=high).contains(&value) {
        return Err(rule(tag, &format!("{tag} is {value}, not {low} to {high}")));
    }
    to_int(tag, value)
}

/// Floats in one projection row with explicit gate presence: when `has_gate` is true, each q
/// head has `[q | gate]` (`2 * head_dim`); when false, `[q]` (`head_dim`).
pub(crate) fn row_width_for(
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    has_gate: bool,
) -> usize {
    let q_stride = if has_gate {
        head_dim.saturating_mul(2)
    } else {
        head_dim
    };
    let kv_pair = head_dim.saturating_mul(2);
    n_head
        .saturating_mul(q_stride)
        .saturating_add(n_kv_head.saturating_mul(kv_pair))
}

/// Floats in one gated projection row: per q head `[q | gate]` of `head_dim` each, then the k
/// heads, then the v heads. Saturates instead of overflowing, so it is total.
#[cfg(test)]
pub(crate) fn row_width(n_head: usize, n_kv_head: usize, head_dim: usize) -> usize {
    row_width_for(n_head, n_kv_head, head_dim, true)
}

/// Bytes `proj` must hold: `m` rows of stride `ld`, the last one `row_w` long.
pub(crate) fn proj_bytes(m: usize, ld: usize, row_w: usize) -> usize {
    m.saturating_sub(1)
        .saturating_mul(ld)
        .saturating_add(row_w)
        .saturating_mul(4)
}

pub(crate) fn cache_bytes(rows: usize, n_kv_head: usize, head_dim: usize) -> usize {
    rows.saturating_mul(n_kv_head)
        .saturating_mul(head_dim)
        .saturating_mul(2)
}

pub(crate) fn q_bytes(m: usize, n_head: usize, head_dim: usize) -> usize {
    m.saturating_mul(n_head)
        .saturating_mul(head_dim)
        .saturating_mul(4)
}

/// The most tokens one rows call takes: the decode bound of `kv8_append`.
pub(crate) const MAX_DECODE_ROWS: usize = 16;

pub(crate) fn rows_bytes(m: usize, n_kv_head: usize, head_dim: usize) -> usize {
    m.saturating_mul(n_kv_head)
        .saturating_mul(head_dim)
        .saturating_mul(4)
}

fn check_configuration(shape: &AttnPrepShape) -> Result<(c_int, c_int), EngError> {
    if !HEAD_DIMS.contains(&shape.head_dim) {
        return Err(rule(
            "head_dim",
            &format!("head_dim is {}, not one of {HEAD_DIMS:?}", shape.head_dim),
        ));
    }
    match shape.slot {
        SlotMode::Position => Ok((0, 0)),
        SlotMode::Ring(ring) => {
            if ring == 0 || usize::try_from(ring).is_ok_and(|r| r > shape.rows) {
                return Err(rule(
                    "slot_ring",
                    &format!("ring {ring} must be in 1..={}", shape.rows),
                ));
            }
            Ok((
                SLOT_RING,
                to_int("slot_ring", usize::try_from(ring).unwrap_or(usize::MAX))?,
            ))
        }
    }
}

/// Checks every shape rule and converts the integers once, so that no conversion can fail inside
/// the launch closure.
pub(in crate::kernels::cuda) fn check_shape(shape: &AttnPrepShape) -> Result<AttnInts, EngError> {
    let n_head = ranged("n_head", shape.n_head, 1, MAX_N_HEAD)?;
    let n_kv_head = ranged("n_kv_head", shape.n_kv_head, 1, MAX_N_KV_HEAD)?;
    let m = ranged("m", shape.m, 1, MAX_TOKENS)?;
    let rows = ranged("rows", shape.rows, shape.m, MAX_ROWS)?;
    let (slot_mode, slot_ring) = check_configuration(shape)?;
    let n_rot = if shape.n_rot == 0 {
        0
    } else {
        if !shape.n_rot.is_power_of_two() {
            return Err(rule(
                "n_rot",
                &format!("n_rot is {}, not 0 or a power of two", shape.n_rot),
            ));
        }
        ranged("n_rot", shape.n_rot, 2, shape.head_dim)?
    };
    let row_w = row_width_for(
        shape.n_head,
        shape.n_kv_head,
        shape.head_dim,
        shape.has_gate,
    );
    if shape.ld < row_w {
        return Err(rule(
            "ld",
            &format!("ld is {}, below the row width {row_w}", shape.ld),
        ));
    }
    let ld = to_int("ld", shape.ld)?;
    let head_dim = to_int("head_dim", shape.head_dim)?;
    Ok(AttnInts {
        m,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        rows,
        ld,
        has_gate: c_int::from(shape.has_gate),
        slot_mode,
        slot_ring,
    })
}

pub(crate) fn check_rope(rope: &RopeParams) -> Result<(), EngError> {
    if !(rope.eps.is_finite() && rope.eps > 0.0) {
        return Err(rule("eps", "eps is not finite and above 0"));
    }
    if !(rope.rope_base.is_finite() && rope.rope_base > 1.0) {
        return Err(rule("rope_base", "rope_base is not finite and above 1"));
    }
    Ok(())
}

/// Only valid after [`check_shape`], so the sizes cannot overflow.
fn check_fit(call: &AttnPrepCall<'_>) -> Result<(), EngError> {
    let shape = &call.shape;
    let row_w = row_width_for(
        shape.n_head,
        shape.n_kv_head,
        shape.head_dim,
        shape.has_gate,
    );
    let cache = cache_bytes(shape.rows, shape.n_kv_head, shape.head_dim);
    require_fit("proj", &call.proj, proj_bytes(shape.m, shape.ld, row_w), 4)?;
    if let Some((q_norm, k_norm)) = &call.norms {
        require_fit("q_norm", q_norm, norm_bytes(shape.head_dim), 4)?;
        require_fit("k_norm", k_norm, norm_bytes(shape.head_dim), 4)?;
    }
    require_fit(
        "q",
        &call.q,
        q_bytes(shape.m, shape.n_head, shape.head_dim),
        16,
    )?;
    require_fit("k_cache", &call.k_cache, cache, 16)?;
    require_fit("v_cache", &call.v_cache, cache, 16)?;
    require_fit("pos", &call.pos, 4, 4)?;
    require_fit("status", &call.status, 4, 4)?;
    if let Some(inv_freq) = &call.inv_freq {
        require_fit("inv_freq", inv_freq, shape.n_rot / 2 * 4, 4)?;
    }
    Ok(())
}

/// Disjointness of the touched extents: the four written ranges (`q`, both caches, `status`)
/// pairwise (6 pairs), each against the read ranges (the projection row and the position word,
/// plus the two norms of a layer that has them) and, when given, against the rope table
/// (4 pairs). The read ranges may overlap each other. The claims on `pos` and `status` are
/// their 4 bytes, not the whole `StepParams` block.
fn check_apart(call: &AttnPrepCall<'_>) -> Result<(), EngError> {
    let shape = &call.shape;
    let row_w = row_width_for(
        shape.n_head,
        shape.n_kv_head,
        shape.head_dim,
        shape.has_gate,
    );
    let cache = cache_bytes(shape.rows, shape.n_kv_head, shape.head_dim);
    let written = [
        Claim::of("q", &call.q, q_bytes(shape.m, shape.n_head, shape.head_dim)),
        Claim::of("k_cache", &call.k_cache, cache),
        Claim::of("v_cache", &call.v_cache, cache),
        Claim::of("status", &call.status, 4),
    ];
    let mut read = vec![
        Claim::of("proj", &call.proj, proj_bytes(shape.m, shape.ld, row_w)),
        Claim::of("pos", &call.pos, 4),
    ];
    if let Some((q_norm, k_norm)) = &call.norms {
        read.push(Claim::of("q_norm", q_norm, norm_bytes(shape.head_dim)));
        read.push(Claim::of("k_norm", k_norm, norm_bytes(shape.head_dim)));
    }
    for (i, claim) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(claim, other)?;
        }
    }
    if let Some(inv_freq) = &call.inv_freq {
        let table = Claim::of("inv_freq", inv_freq, shape.n_rot / 2 * 4);
        for claim in &written {
            require_apart(claim, &table)?;
        }
    }
    Ok(())
}

// ---- The f32 rows entry (the Int8G32 KV handoff) ---------------------------------------------

/// One rows attention preparation call: as [`AttnPrepCall`] with the f32 rows buffers in place of
/// the fp16 caches. Token `t` goes to `[t]` of `k_rows`/`v_rows` (f32 `[m][n_kv_head][256]`,
/// 16-byte aligned), indexed by the token; `shape.rows` is the Int8G32 plane cell count that
/// bounds the pos word, and `shape.m` is at most [`MAX_DECODE_ROWS`].
pub(crate) struct AttnPrepRowsCall<'b> {
    pub(crate) shape: AttnPrepShape,
    pub(crate) rope: RopeParams,
    pub(crate) admit_pos: usize,
    pub(crate) proj: DeviceRange<'b>,
    /// The per-head RMSNorm weights of the query and key heads, or `None` for a layer whose
    /// heads are not normalized.
    pub(crate) norms: Option<(DeviceRange<'b>, DeviceRange<'b>)>,
    pub(crate) k_rows: DeviceRange<'b>,
    pub(crate) v_rows: DeviceRange<'b>,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) pos: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    /// The YaRN inverse-frequency table (n_rot/2 f32), or `None` to derive the
    /// frequencies from `rope_base` (every family before SenseNova-Loop).
    pub(crate) inv_freq: Option<DeviceRange<'b>>,
}

fn rows_rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("attn_prep_rows: {tag}: {detail}"))
}

fn rows_to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rows_rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

fn rows_ranged(tag: &str, value: usize, low: usize, high: usize) -> Result<c_int, EngError> {
    if !(low..=high).contains(&value) {
        return Err(rows_rule(
            tag,
            &format!("{tag} is {value}, not {low} to {high}"),
        ));
    }
    rows_to_int(tag, value)
}

/// Checks every shape rule of the rows entry and converts the integers once: the configuration
/// rules are [`check_shape`]'s, `m` is bounded by the decode bound [`MAX_DECODE_ROWS`] and `rows`
/// is the plane cell count.
fn check_rows_shape(shape: &AttnPrepShape) -> Result<AttnInts, EngError> {
    if !HEAD_DIMS.contains(&shape.head_dim) {
        return Err(rows_rule(
            "head_dim",
            &format!("head_dim is {}, not one of {HEAD_DIMS:?}", shape.head_dim),
        ));
    }
    if shape.slot != SlotMode::Position {
        return Err(rows_rule(
            "slot_ring",
            "only SlotMode::Position runs in the rows handoff",
        ));
    }
    let n_head = rows_ranged("n_head", shape.n_head, 1, MAX_N_HEAD)?;
    let n_kv_head = rows_ranged("n_kv_head", shape.n_kv_head, 1, MAX_N_KV_HEAD)?;
    let m = rows_ranged("m", shape.m, 1, MAX_DECODE_ROWS)?;
    let n_rot = if shape.n_rot == 0 {
        0
    } else {
        if !shape.n_rot.is_power_of_two() {
            return Err(rows_rule(
                "n_rot",
                &format!("n_rot is {}, not 0 or a power of two", shape.n_rot),
            ));
        }
        rows_ranged("n_rot", shape.n_rot, 2, shape.head_dim)?
    };
    let rows = rows_ranged("rows", shape.rows, shape.m, MAX_ROWS)?;
    let row_w = row_width_for(
        shape.n_head,
        shape.n_kv_head,
        shape.head_dim,
        shape.has_gate,
    );
    if shape.ld < row_w {
        return Err(rows_rule(
            "ld",
            &format!("ld is {}, below the row width {row_w}", shape.ld),
        ));
    }
    let ld = rows_to_int("ld", shape.ld)?;
    let head_dim = rows_to_int("head_dim", shape.head_dim)?;
    Ok(AttnInts {
        m,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        rows,
        ld,
        has_gate: c_int::from(shape.has_gate),
        slot_mode: 0,
        slot_ring: 0,
    })
}

fn check_rows_fit_for(call: &AttnPrepRowsCall<'_>, cache_rows: usize) -> Result<(), EngError> {
    let shape = &call.shape;
    let row_w = row_width_for(
        shape.n_head,
        shape.n_kv_head,
        shape.head_dim,
        shape.has_gate,
    );
    require_fit("proj", &call.proj, proj_bytes(shape.m, shape.ld, row_w), 4)?;
    if let Some((q_norm, k_norm)) = &call.norms {
        require_fit("q_norm", q_norm, norm_bytes(shape.head_dim), 4)?;
        require_fit("k_norm", k_norm, norm_bytes(shape.head_dim), 4)?;
    }
    require_fit(
        "q",
        &call.q,
        q_bytes(shape.m, shape.n_head, shape.head_dim),
        16,
    )?;
    require_fit(
        "k_rows",
        &call.k_rows,
        rows_bytes(cache_rows, shape.n_kv_head, shape.head_dim),
        16,
    )?;
    require_fit(
        "v_rows",
        &call.v_rows,
        rows_bytes(cache_rows, shape.n_kv_head, shape.head_dim),
        16,
    )?;
    require_fit("pos", &call.pos, 4, 4)?;
    require_fit("status", &call.status, 4, 4)?;
    if let Some(inv_freq) = &call.inv_freq {
        require_fit("inv_freq", inv_freq, shape.n_rot / 2 * 4, 4)?;
    }
    Ok(())
}

fn check_rows_apart_for(call: &AttnPrepRowsCall<'_>, cache_rows: usize) -> Result<(), EngError> {
    let shape = &call.shape;
    let row_w = row_width_for(
        shape.n_head,
        shape.n_kv_head,
        shape.head_dim,
        shape.has_gate,
    );
    let rows = rows_bytes(cache_rows, shape.n_kv_head, shape.head_dim);
    let written = [
        Claim::of("q", &call.q, q_bytes(shape.m, shape.n_head, shape.head_dim)),
        Claim::of("k_rows", &call.k_rows, rows),
        Claim::of("v_rows", &call.v_rows, rows),
        Claim::of("status", &call.status, 4),
    ];
    let mut read = vec![
        Claim::of("proj", &call.proj, proj_bytes(shape.m, shape.ld, row_w)),
        Claim::of("pos", &call.pos, 4),
    ];
    if let Some((q_norm, k_norm)) = &call.norms {
        read.push(Claim::of("q_norm", q_norm, norm_bytes(shape.head_dim)));
        read.push(Claim::of("k_norm", k_norm, norm_bytes(shape.head_dim)));
    }
    for (i, claim) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(claim, other)?;
        }
    }
    if let Some(inv_freq) = &call.inv_freq {
        let table = Claim::of("inv_freq", inv_freq, shape.n_rot / 2 * 4);
        for claim in &written {
            require_apart(claim, &table)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// Queues the attention preparation of `call` on `stream`: RMSNorm and rope of every q and k
    /// head at position `*pos + t`, the `q` output, and the append of the k and v rows to the
    /// caches. Returns when the kernel is queued; the outputs are valid after the stream drained.
    ///
    /// The device word `*pos` is authoritative and the kernel reads only it; `admit_pos` is the
    /// host's advisory value for the admission check. A word outside `0..=rows - m` makes the
    /// launch write NaN to `q`, no KV row, and OR mask 4 into the status word. Mellum
    /// configurations (no gate, a ring) are refused.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a buffer
    /// or stream of another context, a freed buffer, a shape, rope scalar or configuration the
    /// kernel refuses, an `admit_pos` that does not leave `m` rows, a range that is too short or
    /// misaligned, and a written range that overlaps another range of the call.
    pub(crate) fn attn_prep(
        &self,
        stream: &DeviceStream,
        call: AttnPrepCall<'_>,
    ) -> Result<(), EngError> {
        let proj = self.raw_range(&call.proj)?;
        let norms = match &call.norms {
            Some((q_norm, k_norm)) => Some((self.raw_range(q_norm)?, self.raw_range(k_norm)?)),
            None => None,
        };
        let k_cache = self.raw_range(&call.k_cache)?;
        let v_cache = self.raw_range(&call.v_cache)?;
        let q = self.raw_range(&call.q)?;
        let pos = self.raw_range(&call.pos)?;
        let status = self.raw_range(&call.status)?;
        let ints = check_shape(&call.shape)?;
        check_rope(&call.rope)?;
        let row_bound = match call.shape.slot {
            SlotMode::Position => call.shape.rows,
            SlotMode::Ring(_) => MAX_ROWS,
        };
        ensure_rows(call.admit_pos, call.shape.m, row_bound)?;
        check_fit(&call)?;
        check_apart(&call)?;
        let inv_freq = call
            .inv_freq
            .as_ref()
            .map(|range| self.raw_range(range))
            .transpose()?;
        let RopeParams { eps, rope_base } = call.rope;
        self.launch_on(stream, move |raw| {
            attn_prep_launch(
                raw,
                AttnPrepRaw {
                    proj,
                    norms,
                    k_cache,
                    v_cache,
                    q,
                    pos,
                    status,
                    ints,
                    eps,
                    rope_base,
                    inv_freq,
                },
            )
        })
    }

    /// Queues the f32 rows attention preparation of `call` on `stream` (the Int8G32 KV handoff):
    /// the same RMSNorm and rope math as [`Self::attn_prep`], but the post-rope k and the unchanged
    /// v go to f32 rows `[t]` of `k_rows`/`v_rows`, indexed by the token, and no cache byte is
    /// written. Returns when the kernel is queued; the outputs are valid after the stream drained.
    ///
    /// The device word `*pos` is authoritative; a word outside `0..=rows - m` (with `rows` the
    /// plane cell count) writes no row, NaNs every `q` element and ORs mask 4 into the status
    /// word. `m` is at most [`MAX_DECODE_ROWS`]; the step op list is its caller.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a buffer
    /// or stream of another context, a freed buffer, a shape, rope scalar or configuration the
    /// kernel refuses, an `admit_pos` that does not leave `m` rows, a range that is too short or
    /// misaligned, and a written range that overlaps another range of the call.
    pub(crate) fn attn_prep_rows(
        &self,
        stream: &DeviceStream,
        call: AttnPrepRowsCall<'_>,
    ) -> Result<(), EngError> {
        let proj = self.raw_range(&call.proj)?;
        let norms = match &call.norms {
            Some((q_norm, k_norm)) => Some((self.raw_range(q_norm)?, self.raw_range(k_norm)?)),
            None => None,
        };
        let k_rows = self.raw_range(&call.k_rows)?;
        let v_rows = self.raw_range(&call.v_rows)?;
        let q = self.raw_range(&call.q)?;
        let pos = self.raw_range(&call.pos)?;
        let status = self.raw_range(&call.status)?;
        let ints = check_rows_shape(&call.shape)?;
        check_rope(&call.rope)?;
        ensure_rows(call.admit_pos, call.shape.m, call.shape.rows)?;
        check_rows_fit_for(&call, call.shape.m)?;
        check_rows_apart_for(&call, call.shape.m)?;
        let inv_freq = call
            .inv_freq
            .as_ref()
            .map(|range| self.raw_range(range))
            .transpose()?;
        let RopeParams { eps, rope_base } = call.rope;
        self.launch_on(stream, move |raw| {
            attn_prep_rows_launch(
                raw,
                AttnPrepRowsRaw {
                    proj,
                    norms,
                    k_rows,
                    v_rows,
                    q,
                    pos,
                    status,
                    ints,
                    eps,
                    rope_base,
                    inv_freq,
                },
            )
        })
    }

    /// Queues the device-indexed f32 cache twin of [`Self::attn_prep_rows`]: `k_rows`/`v_rows`
    /// hold the full `shape.rows` f32 cache and are written at `[*pos + t]`, keeping CUDA graph
    /// capture position-independent. Reuses `check_rows_shape`, so shape errors carry the
    /// `attn_prep_rows:` prefix.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared device-indexed f32 cache entry adopted by Flash-Next graph capture"
        )
    )]
    pub(crate) fn attn_prep_f32_cache(
        &self,
        stream: &DeviceStream,
        call: AttnPrepRowsCall<'_>,
    ) -> Result<(), EngError> {
        let proj = self.raw_range(&call.proj)?;
        let norms = match &call.norms {
            Some((q_norm, k_norm)) => Some((self.raw_range(q_norm)?, self.raw_range(k_norm)?)),
            None => None,
        };
        let k_rows = self.raw_range(&call.k_rows)?;
        let v_rows = self.raw_range(&call.v_rows)?;
        let q = self.raw_range(&call.q)?;
        let pos = self.raw_range(&call.pos)?;
        let status = self.raw_range(&call.status)?;
        let ints = check_rows_shape(&call.shape)?;
        check_rope(&call.rope)?;
        ensure_rows(call.admit_pos, call.shape.m, call.shape.rows)?;
        check_rows_fit_for(&call, call.shape.rows)?;
        check_rows_apart_for(&call, call.shape.rows)?;
        let inv_freq = call
            .inv_freq
            .as_ref()
            .map(|range| self.raw_range(range))
            .transpose()?;
        let RopeParams { eps, rope_base } = call.rope;
        self.launch_on(stream, move |raw| {
            attn_prep_f32_cache_launch(
                raw,
                AttnPrepRowsRaw {
                    proj,
                    norms,
                    k_rows,
                    v_rows,
                    q,
                    pos,
                    status,
                    ints,
                    eps,
                    rope_base,
                    inv_freq,
                },
            )
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
