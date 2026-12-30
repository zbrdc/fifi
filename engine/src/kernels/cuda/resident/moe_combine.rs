//! The MoE combine of the resident decode step, executed in one launch. It sums the residual, the
//! picks in pick order, and the optional gated shared term.
//!
//! The combine is a small separate kernel, not fused into the expert kernel. It sums the picks in a
//! fixed order in registers. Thus the result does not depend on scheduling.
//!
//! [`CudaContext::moe_combine`] queues one kernel on a [`DeviceStream`] and returns. It allocates
//! nothing, copies nothing, and never synchronizes. A fault in the queued work surfaces at the next
//! synchronize of the stream. The caller owns the order. `down`, `weights`, the shared pair,
//! and `res` must hold their data before the caller queues the call (via an event or the same
//! stream). The caller reads `out` only behind the stream.
//!
//! For every token `t` and column `j`, the kernel rounds each operation alone (no fused
//! multiply-add) in four steps. First, `s = w[t][0] * down[t][0][j]`. The initial sum is the
//! first product, so a `-0` stays `-0` as in ggml. Second, `s = s + w[t][i] * down[t][i][j]` for
//! `i = 1 .. top_k - 1`. Third, with a shared pair present,
//! `s = s + shared_gate[t] * shared[t][j]`. Fourth, `out[t][j] = res[t][j] + s`. This matches the
//! association of the pinned llama.cpp graph, `res + (S + g * shared)`, with `S` as the
//! pick-order sum.
//!
//! The combine applies the weights and the gate exactly as the router wrote them. The router
//! already applied the softmax, the renormalization, and the sigmoid of the shared gate. For a
//! family with an expert-weights scale, the router also applied that scale. The combine applies
//! no second sigmoid, no softmax, and no renormalization. It tests no weight for zero
//! and clamps nothing.
//!
//! IEEE propagation preserves NaN. A faulty router row has ids -1, weights 0, and gate 0.
//! `matmul_expert` writes NaN to every `down` row of a bad id. Because `0 * NaN` is NaN, the whole
//! output row is NaN. The limit is that the combine trusts the NaN of `matmul_expert`. A faulty row
//! whose `down` rows are finite (from a caller that skipped `matmul_expert`) gives `res`.
//!
//! In place: [`CombineOut::InPlace`] writes `res`. Each thread reads and writes only its own four
//! columns, so the result equals the out-of-place one byte for byte.
//!
//! Every refusal is a `BadRequest` and happens before any native call, because a native rejection
//! latches the backend terminal. The rules run in this order. First, the backend is usable. Second,
//! the stream and every range belong to this context. Third, the shape passes [`check_shape`].
//! Fourth, each range holds what the call uses and has its required alignment. Fifth, the range
//! that the call writes overlaps no input. The native entry and the C entry repeat these checks. A
//! refused call changes nothing.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::moe_combine::{CombineRaw, moe_combine_launch};

const MAX_TOKENS: usize = 4096;
const MAX_N: usize = 65536;
const MAX_TOP_K: usize = 32;
const MAX_LD_DOWN: usize = 1 << 26;

/// Qwen3.6 is `m` 1, `n` 2048 (the hidden size), `top_k` 8 and `ld_down` 2048.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CombineShape {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) top_k: usize,
    /// Floats from the first element of one `down` row to the next.
    pub(crate) ld_down: usize,
}

pub(crate) struct SharedTerm<'b> {
    /// f32 `[m]`, 4-byte aligned: the router's `shared_gate`, already a sigmoid, used as given.
    pub(crate) gate: DeviceRange<'b>,
    /// f32 `[m][n]`, 16-byte aligned: the shared expert's down output.
    pub(crate) row: DeviceRange<'b>,
}

pub(crate) enum CombineOut<'b> {
    InPlace,
    /// Into this f32 `[m][n]` range, 16-byte aligned.
    To(DeviceRange<'b>),
}

pub(crate) struct CombineCall<'b> {
    pub(crate) shape: CombineShape,
    /// f32 `[m][n]`, 16-byte aligned: the residual stream.
    pub(crate) res: DeviceRange<'b>,
    /// f32 rows `t * top_k + i` of `n` values at a stride of `ld_down` floats, 16-byte aligned:
    /// the `y` rows of `top_k` `matmul_expert` calls in pick (rank) order.
    pub(crate) down: DeviceRange<'b>,
    /// f32 `[m][top_k]`, 4-byte aligned, rank order: the router's `weights`, used as given.
    pub(crate) weights: DeviceRange<'b>,
    /// The gated shared term, or `None` for a model without a shared expert.
    pub(crate) shared: Option<SharedTerm<'b>>,
    pub(crate) out: CombineOut<'b>,
}

struct Need {
    rows: usize,
    down: usize,
    weights: usize,
    gate: usize,
}

fn overflow() -> EngError {
    EngError::BadRequest("the CUDA combine sizes overflow".to_owned())
}

fn product(factors: &[usize]) -> Result<usize, EngError> {
    super::super::checked_product(factors, overflow)
}

/// The bytes of `res`, of `out`, and of the shared row: `4 * m * n`. Returns `BadRequest` on
/// product overflow.
pub(crate) fn combine_row_bytes(shape: &CombineShape) -> Result<usize, EngError> {
    product(&[shape.m, shape.n, 4])
}

/// The bytes of `down`: `4 * ((m * top_k - 1) * ld_down + n)`, the last row without its stride
/// padding. Returns `BadRequest` on product overflow or for `m * top_k` equal to 0.
pub(crate) fn combine_down_bytes(shape: &CombineShape) -> Result<usize, EngError> {
    let last_row = product(&[shape.m, shape.top_k])?
        .checked_sub(1)
        .ok_or_else(overflow)?;
    product(&[last_row, shape.ld_down])?
        .checked_add(shape.n)
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(overflow)
}

fn needs(shape: &CombineShape) -> Result<Need, EngError> {
    Ok(Need {
        rows: combine_row_bytes(shape)?,
        down: combine_down_bytes(shape)?,
        weights: product(&[shape.m, shape.top_k, 4])?,
        gate: product(&[shape.m, 4])?,
    })
}

/// Pure: no device is needed.
pub(crate) fn check_shape(shape: &CombineShape) -> Result<(), EngError> {
    let CombineShape {
        m,
        n,
        top_k,
        ld_down,
    } = *shape;
    let inside = (1..=MAX_TOKENS).contains(&m)
        && (4..=MAX_N).contains(&n)
        && n.is_multiple_of(4)
        && (1..=MAX_TOP_K).contains(&top_k)
        && (n..=MAX_LD_DOWN).contains(&ld_down)
        && ld_down.is_multiple_of(4);
    if inside {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the CUDA combine takes m 1 to {MAX_TOKENS}, n a multiple of 4 from 4 to {MAX_N}, top_k 1 \
         to {MAX_TOP_K} and ld_down a multiple of 4 from n to {MAX_LD_DOWN}; got m {m}, n {n}, \
         top_k {top_k}, ld_down {ld_down}"
    )))
}

fn check_fit(call: &CombineCall<'_>, need: &Need) -> Result<(), EngError> {
    require_fit("res", &call.res, need.rows, 16)?;
    require_fit("down", &call.down, need.down, 16)?;
    require_fit("weights", &call.weights, need.weights, 4)?;
    if let Some(shared) = &call.shared {
        require_fit("shared_gate", &shared.gate, need.gate, 4)?;
        require_fit("shared", &shared.row, need.rows, 16)?;
    }
    if let CombineOut::To(out) = &call.out {
        require_fit("out", out, need.rows, 16)?;
    }
    Ok(())
}

fn check_apart(call: &CombineCall<'_>, need: &Need) -> Result<(), EngError> {
    let res = Claim::of("res", &call.res, need.rows);
    let mut inputs = vec![
        Claim::of("down", &call.down, need.down),
        Claim::of("weights", &call.weights, need.weights),
    ];
    if let Some(shared) = &call.shared {
        inputs.push(Claim::of("shared_gate", &shared.gate, need.gate));
        inputs.push(Claim::of("shared", &shared.row, need.rows));
    }
    let written = match &call.out {
        CombineOut::To(out) => {
            let written = Claim::of("out", out, need.rows);
            require_apart(&written, &res)?;
            written
        }
        CombineOut::InPlace => res,
    };
    inputs
        .iter()
        .try_for_each(|input| require_apart(&written, input))
}

fn to_int(name: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value)
        .map_err(|_| EngError::BadRequest(format!("the CUDA combine {name} exceeds i32")))
}

impl CudaContext {
    /// Queues `out = res + ((w_0 d_0 + ... + w_(k-1) d_(k-1)) + g * shared)` on `stream`, with
    /// the weights and the gate as given. See the module doc for the sequence and the NaN rule.
    pub(crate) fn moe_combine(
        &self,
        stream: &DeviceStream,
        call: CombineCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_combine(&call)?;
        self.launch_on(stream, |stream_raw| moe_combine_launch(stream_raw, &raw))
    }

    fn plan_combine<'b>(&self, call: &CombineCall<'b>) -> Result<CombineRaw<'b>, EngError> {
        let raw = |range: &DeviceRange<'b>| self.raw_range(range);
        let res = raw(&call.res)?;
        let out = match &call.out {
            CombineOut::To(out) => raw(out)?,
            CombineOut::InPlace => res,
        };
        let (down, weights) = (raw(&call.down)?, raw(&call.weights)?);
        let (shared_gate, shared) = match &call.shared {
            Some(term) => (Some(raw(&term.gate)?), Some(raw(&term.row)?)),
            None => (None, None),
        };
        check_shape(&call.shape)?;
        let need = needs(&call.shape)?;
        check_fit(call, &need)?;
        check_apart(call, &need)?;
        let CombineShape {
            m,
            n,
            top_k,
            ld_down,
        } = call.shape;
        Ok(CombineRaw {
            res,
            down,
            weights,
            shared_gate,
            shared,
            out,
            m: to_int("m", m)?,
            n: to_int("n", n)?,
            top_k: to_int("top_k", top_k)?,
            ld_down: to_int("ld_down", ld_down)?,
        })
    }
}

#[cfg(test)]
mod tests;
