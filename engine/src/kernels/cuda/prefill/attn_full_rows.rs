//! Safe launch wrapper of `attn_full_rows`, the full-mask attention over f32 rows. The inputs
//! are token rows `t`, query heads `h` of `n_head` and lanes `d` of `head_dim`. The kernel
//! computes `out[t][h][d] = sigmoid(gate[t][h][d]) * sum_j p[j] * v[j][kh][d]` over all `m`
//! keys `j`. Here `p` is the softmax of `scale * q[t][h] . k[j][kh]` and `kh = h / (n_head /
//! n_kv_head)`. A call without a gate uses a gate factor of 1. The kernel masks
//! no key: a row attends to every row of the chunk, itself included. The softmax runs online,
//! so the rounding differs from a two-pass softmax by a few ulp. The kernel uses IEEE `expf`
//! and division.
//!
//! [`CudaContext::attn_full_rows`] queues one kernel on a [`DeviceStream`] and returns. The
//! call allocates nothing and copies nothing. A fault in the queued work surfaces at the
//! next synchronize of the stream and latches the backend there.
//!
//! This wrapper checks every argument before any native call and refuses a bad one as
//! `BadRequest`. The rules mirror `valid_shape` in `attn_full_rows.cu`, so the native entry
//! cannot return `INVALID_ARGUMENT`, which would latch the backend. Shape rules carry the tag
//! `attn_full_rows: <rule>`. `require_fit` and `require_apart` refuse a short range, a
//! misaligned range and an overlap with their own texts.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::prefill::attn_full_rows::{
    AttnFullRowsInts, AttnFullRowsRaw, attn_full_rows_launch,
};

/// The most rows of one call: 8 x the 4,096-row chunk cap.
pub(crate) const MAX_ROWS: usize = 32_768;
pub(crate) const MAX_HEADS: usize = 64;
pub(crate) const MAX_KV_HEADS: usize = 16;
/// The query heads per kv head that the kernel instantiates.
pub(crate) const GROUPS: [usize; 5] = [1, 2, 4, 8, 16];
/// The head dimensions that the kernel instantiates.
pub(crate) const HEAD_DIMS: [usize; 2] = [128, 256];
/// Every offset and leading dimension is a multiple of this.
pub(crate) const QUAD: usize = 4;

/// Geometry of one call over `m` rows. A `q` row holds `n_head` query heads and a `k` or `v`
/// row holds `n_kv_head` kv heads. Each head is `head_dim` lanes wide. Its first lane sits at
/// the row's offset.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnFullRowsShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) q_off: usize,
    pub(crate) gate_off: usize,
    /// The distance between the gates of two heads in a gate row.
    pub(crate) gate_step: usize,
    pub(crate) k_off: usize,
    pub(crate) v_off: usize,
    pub(crate) out_off: usize,
    pub(crate) ld_q: usize,
    pub(crate) ld_gate: usize,
    pub(crate) ld_k: usize,
    pub(crate) ld_v: usize,
    pub(crate) ld_out: usize,
}

/// One call. Every range is a device range of this context, f32, 16-byte aligned.
///
/// - `q`: `[m][ld_q]`, read only: head `h` at columns `q_off + h * head_dim .. + head_dim`.
/// - `gate`: `None`, or `[m][ld_gate]`, read only: head `h` at `gate_off + h * gate_step`, a
///   row of `n_head` gates `gate_step` apart (a packed `[q | gate]` projection row takes
///   `head_dim` and `2 * head_dim`).
/// - `k`, `v`: `[m][ld_k]`, `[m][ld_v]`, read only: kv head `kh` at `k_off + kh * head_dim`
///   and `v_off + kh * head_dim`.
/// - `out`: `[m][ld_out]`: the kernel writes columns `out_off .. out_off + n_head * head_dim`
///   and no other byte. Its extent shares no byte with a `q`, `gate`, `k` or `v` extent.
pub(crate) struct AttnFullRowsCall<'b> {
    pub(crate) shape: AttnFullRowsShape,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) gate: Option<DeviceRange<'b>>,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Bytes of the five extents a call touches.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct AttnFullRowsNeeds {
    pub(crate) q: usize,
    pub(crate) gate: usize,
    pub(crate) k: usize,
    pub(crate) v: usize,
    pub(crate) out: usize,
}

/// The extents the wrapper checks a call against: `(m - 1) * ld + off + width` floats for
/// each of `q`, `gate`, `k`, `v` and `out`, the heads `head_dim` wide and the gates ending at
/// `gate_off + (n_head - 1) * gate_step + head_dim`. `None` for zero rows or on overflow.
/// Pure: no context, no device.
pub(crate) fn attn_full_rows_needs(shape: &AttnFullRowsShape) -> Option<AttnFullRowsNeeds> {
    let before = shape.m.checked_sub(1)?;
    let extent = |ld: usize, off: usize, width: usize| {
        before
            .checked_mul(ld)?
            .checked_add(off)?
            .checked_add(width)?
            .checked_mul(4)
    };
    let heads = |heads: usize| heads.checked_mul(shape.head_dim);
    Some(AttnFullRowsNeeds {
        q: extent(shape.ld_q, shape.q_off, heads(shape.n_head)?)?,
        gate: extent(shape.ld_gate, shape.gate_off, gate_width(shape)?)?,
        k: extent(shape.ld_k, shape.k_off, heads(shape.n_kv_head)?)?,
        v: extent(shape.ld_v, shape.v_off, heads(shape.n_kv_head)?)?,
        out: extent(shape.ld_out, shape.out_off, heads(shape.n_head)?)?,
    })
}

/// Floats from the first gate to the end of the last one.
fn gate_width(shape: &AttnFullRowsShape) -> Option<usize> {
    shape
        .n_head
        .checked_sub(1)?
        .checked_mul(shape.gate_step)?
        .checked_add(shape.head_dim)
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("attn_full_rows: {tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

fn require_quad(tag: &str, value: usize) -> Result<(), EngError> {
    if value.is_multiple_of(QUAD) {
        return Ok(());
    }
    Err(rule(
        tag,
        &format!("{tag} is {value}, not a multiple of {QUAD}"),
    ))
}

/// A leading dimension is a multiple of 4 and covers `width` columns from `off`.
fn require_rows_fit(tag: &str, ld: usize, off: usize, width: usize) -> Result<(), EngError> {
    require_quad(tag, ld)?;
    let end = off
        .checked_add(width)
        .ok_or_else(|| rule(tag, "off + width overflows"))?;
    if ld >= end {
        return Ok(());
    }
    Err(rule(
        tag,
        &format!("{tag} is {ld}, below off + width {end}"),
    ))
}

/// Checks every shape rule of `valid_shape` in `attn_full_rows.cu`, in the order of the tags
/// below, and converts the integers once. No conversion can fail inside the launch closure.
pub(in crate::kernels::cuda) fn check_shape(
    shape: &AttnFullRowsShape,
) -> Result<AttnFullRowsInts, EngError> {
    if !(1..=MAX_ROWS).contains(&shape.m) {
        let detail = format!("m is {}, not 1 to {MAX_ROWS}", shape.m);
        return Err(rule("m", &detail));
    }
    if !(1..=MAX_HEADS).contains(&shape.n_head) {
        let detail = format!("n_head is {}, not 1 to {MAX_HEADS}", shape.n_head);
        return Err(rule("n_head", &detail));
    }
    if !(1..=MAX_KV_HEADS).contains(&shape.n_kv_head) {
        let detail = format!("n_kv_head is {}, not 1 to {MAX_KV_HEADS}", shape.n_kv_head);
        return Err(rule("n_kv_head", &detail));
    }
    let group = shape.n_head / shape.n_kv_head;
    if !shape.n_head.is_multiple_of(shape.n_kv_head) || !GROUPS.contains(&group) {
        let detail = format!(
            "n_head {} over n_kv_head {} gives {group}, not one of {}",
            shape.n_head,
            shape.n_kv_head,
            GROUPS.map(|g| g.to_string()).join(", ")
        );
        return Err(rule("n_kv_head", &detail));
    }
    if !HEAD_DIMS.contains(&shape.head_dim) {
        let detail = format!("head_dim is {}, not 128 or 256", shape.head_dim);
        return Err(rule("head_dim", &detail));
    }
    require_quad("q_off", shape.q_off)?;
    require_quad("gate_off", shape.gate_off)?;
    require_quad("gate_step", shape.gate_step)?;
    require_quad("k_off", shape.k_off)?;
    require_quad("v_off", shape.v_off)?;
    require_quad("out_off", shape.out_off)?;
    let width = |heads: usize| {
        heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("size", "heads * head_dim overflows"))
    };
    require_rows_fit("ld_q", shape.ld_q, shape.q_off, width(shape.n_head)?)?;
    let gate = gate_width(shape)
        .ok_or_else(|| rule("size", "(n_head - 1) * gate_step + head_dim overflows"))?;
    require_rows_fit("ld_gate", shape.ld_gate, shape.gate_off, gate)?;
    require_rows_fit("ld_k", shape.ld_k, shape.k_off, width(shape.n_kv_head)?)?;
    require_rows_fit("ld_v", shape.ld_v, shape.v_off, width(shape.n_kv_head)?)?;
    require_rows_fit("ld_out", shape.ld_out, shape.out_off, width(shape.n_head)?)?;
    Ok(AttnFullRowsInts {
        m: to_int("m", shape.m)?,
        n_head: to_int("n_head", shape.n_head)?,
        n_kv_head: to_int("n_kv_head", shape.n_kv_head)?,
        head_dim: to_int("head_dim", shape.head_dim)?,
        q_off: to_int("q_off", shape.q_off)?,
        gate_off: to_int("gate_off", shape.gate_off)?,
        gate_step: to_int("gate_step", shape.gate_step)?,
        k_off: to_int("k_off", shape.k_off)?,
        v_off: to_int("v_off", shape.v_off)?,
        out_off: to_int("out_off", shape.out_off)?,
        ld_q: to_int("ld_q", shape.ld_q)?,
        ld_gate: to_int("ld_gate", shape.ld_gate)?,
        ld_k: to_int("ld_k", shape.ld_k)?,
        ld_v: to_int("ld_v", shape.ld_v)?,
        ld_out: to_int("ld_out", shape.ld_out)?,
    })
}

impl CudaContext {
    /// Queues the full-mask attention of `call` on `stream` and returns without a synchronize.
    /// The module documentation states the computation. `out` holds the result after the
    /// stream drains.
    ///
    /// The method returns `BadRequest` before any native call and leaves the backend unchanged
    /// for a buffer or stream of another context. It also returns `BadRequest` for a shape or
    /// `scale` that the kernel refuses. It returns `BadRequest` for a range that is too short
    /// or not 16-byte aligned, and for an `out` extent that overlaps an input extent.
    pub(crate) fn attn_full_rows(
        &self,
        stream: &DeviceStream,
        call: AttnFullRowsCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let q = self.raw_range(&call.q)?;
        let gate = call
            .gate
            .as_ref()
            .map(|gate| self.raw_range(gate))
            .transpose()?;
        let k = self.raw_range(&call.k)?;
        let v = self.raw_range(&call.v)?;
        let out = self.raw_range(&call.out)?;
        let ints = check_shape(&call.shape)?;
        if !call.scale.is_finite() {
            return Err(rule("scale", "scale is not finite"));
        }
        // Unreachable after check_shape on a 64-bit target (every factor is below 2^31); a
        // typed refusal rather than a panic.
        let need = attn_full_rows_needs(&call.shape)
            .ok_or_else(|| rule("size", "the extents overflow usize"))?;
        require_fit("q", &call.q, need.q, 16)?;
        if let Some(gate) = &call.gate {
            require_fit("gate", gate, need.gate, 16)?;
        }
        require_fit("k", &call.k, need.k, 16)?;
        require_fit("v", &call.v, need.v, 16)?;
        require_fit("out", &call.out, need.out, 16)?;
        let written = Claim::of("out", &call.out, need.out);
        require_apart(&written, &Claim::of("q", &call.q, need.q))?;
        if let Some(gate) = &call.gate {
            require_apart(&written, &Claim::of("gate", gate, need.gate))?;
        }
        require_apart(&written, &Claim::of("k", &call.k, need.k))?;
        require_apart(&written, &Claim::of("v", &call.v, need.v))?;
        self.launch_on(stream, move |raw| {
            attn_full_rows_launch(
                raw,
                AttnFullRowsRaw {
                    q,
                    gate,
                    k,
                    v,
                    out,
                    ints,
                    scale: call.scale,
                },
            )
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
