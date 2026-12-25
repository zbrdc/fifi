//! The MoE combine of a resident decode step on Metal: residual plus pick-ordered weighted expert
//! outputs plus optional gated shared-expert output in one dispatch.
//!
//! Mirrors CUDA's `resident/moe_combine.rs`: exact pick order `0..top_k`, starting from
//! `w[t][0] * down[t][0]`, then, for a present shared term, `+ shared_gate[t] * shared[t]`, then
//! `+ res[t]`. Every refusal happens before any native dispatch and leaves every buffer intact.

#[cfg(test)]
mod tests;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/moe_combine.metal");
const KERNEL: &str = "moe_combine";

const THREADS: usize = 128;
const LOAD_ALIGN: usize = 16;
const MAX_TOKENS: usize = 4096;
const MAX_N: usize = 65536;
const MAX_TOP_K: usize = 32;
const MAX_LD_DOWN: usize = 1 << 26;
const FLAG_HAS_SHARED: u32 = 1;

/// Shape of one MoE combine dispatch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CombineShape {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) top_k: usize,
    /// Floats from the start of one `down` row to the next.
    pub(crate) ld_down: usize,
}

/// Optional gated shared-expert contribution.
pub(crate) struct SharedTerm<'b> {
    /// f32 `[m]`, 4-byte aligned: router `shared_gate` (already sigmoided).
    pub(crate) gate: DeviceRange<'b>,
    /// f32 `[m][n]`, 16-byte aligned: shared expert output rows.
    pub(crate) row: DeviceRange<'b>,
}

/// Output destination of [`CombineCall`].
pub(crate) enum CombineOut<'b> {
    InPlace,
    To(DeviceRange<'b>),
}

/// Ranges and shape of one MoE combine dispatch.
pub(crate) struct CombineCall<'b> {
    pub(crate) shape: CombineShape,
    pub(crate) res: DeviceRange<'b>,
    pub(crate) down: DeviceRange<'b>,
    pub(crate) weights: DeviceRange<'b>,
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
    EngError::BadRequest("the Metal combine sizes overflow".to_owned())
}

fn product(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, factor| acc.checked_mul(*factor))
        .ok_or_else(overflow)
}

/// Bytes of `res`, `out` and `shared.row`: `4 * m * n`.
pub(crate) fn combine_row_bytes(shape: &CombineShape) -> Result<usize, EngError> {
    product(&[shape.m, shape.n, 4])
}

/// Bytes of `down`: `4 * ((m * top_k - 1) * ld_down + n)`.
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

/// Validates shape bounds purely on host values.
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
        "the Metal combine takes m 1 to {MAX_TOKENS}, n a multiple of 4 from 4 to {MAX_N}, top_k 1 \
         to {MAX_TOP_K} and ld_down a multiple of 4 from n to {MAX_LD_DOWN}; got m {m}, n {n}, \
         top_k {top_k}, ld_down {ld_down}"
    )))
}

fn check_apart(
    a_name: &str,
    a: &DeviceRange<'_>,
    b_name: &str,
    b: &DeviceRange<'_>,
) -> Result<(), EngError> {
    if overlaps(a, b) {
        return Err(EngError::BadRequest(format!(
            "the Metal combine {a_name} range overlaps the {b_name} range"
        )));
    }
    Ok(())
}

impl MetalContext {
    /// One MoE combine: a frame of one dispatch, drained.
    pub(crate) fn moe_combine(&self, call: CombineCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.moe_combine(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes one MoE combine dispatch into the open command buffer of the frame.
    pub(crate) fn moe_combine(&mut self, call: CombineCall<'_>) -> Result<(), EngError> {
        check_shape(&call.shape)?;
        let need = needs(&call.shape)?;
        let shared = self.shared();
        require_range(shared, "res", &call.res, need.rows, LOAD_ALIGN)?;
        require_range(shared, "down", &call.down, need.down, LOAD_ALIGN)?;
        require_range(shared, "weights", &call.weights, need.weights, RANGE_ALIGN)?;
        if let Some(term) = &call.shared {
            require_range(shared, "shared_gate", &term.gate, need.gate, RANGE_ALIGN)?;
            require_range(shared, "shared", &term.row, need.rows, LOAD_ALIGN)?;
        }
        let (out_range, in_place) = match call.out {
            CombineOut::InPlace => (call.res, true),
            CombineOut::To(out) => {
                require_range(shared, "out", &out, need.rows, LOAD_ALIGN)?;
                (
                    out,
                    out.address() == call.res.address() && out.bytes() == call.res.bytes(),
                )
            }
        };
        if !in_place {
            check_apart("out", &out_range, "res", &call.res)?;
        }
        check_apart("out", &out_range, "down", &call.down)?;
        check_apart("out", &out_range, "weights", &call.weights)?;
        if let Some(term) = &call.shared {
            check_apart("out", &out_range, "shared_gate", &term.gate)?;
            check_apart("out", &out_range, "shared", &term.row)?;
        }

        let (flags, gate_binding, shared_binding) = match &call.shared {
            Some(term) => (FLAG_HAS_SHARED, term.gate.binding(), term.row.binding()),
            None => (0u32, call.weights.binding(), call.res.binding()),
        };
        let bound: [Binding; 6] = [
            call.res.binding(),
            call.down.binding(),
            call.weights.binding(),
            gate_binding,
            shared_binding,
            out_range.binding(),
        ];
        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&(call.shape.n as u32).to_le_bytes());
        params[4..8].copy_from_slice(&(call.shape.top_k as u32).to_le_bytes());
        params[8..12].copy_from_slice(&(call.shape.ld_down as u32).to_le_bytes());
        params[12..16].copy_from_slice(&flags.to_le_bytes());
        let kernel = shared.kernel(KERNEL, SOURCE)?;
        let quads = call.shape.n / 4;
        let grid_x = quads.div_ceil(THREADS) * THREADS;
        let grid: Grid = [grid_x, call.shape.m, 1];
        self.encode(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1)
    }
}
