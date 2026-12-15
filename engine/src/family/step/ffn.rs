//! The gated feed-forward block of a chunk: `down(act(gate(x), up(x)))`.
//!
//! The gate and up projections read the same rows, the activation joins them, and the down
//! projection reads the result. The activation is the model's; the projections are the shared
//! ones, so the row count picks their kernels.

use crate::EngError;
use crate::family::step::rows::{DefaultDevice, Device, Out, Rows, StepIo};

/// How the gate and the up rows join.
#[derive(Clone, Copy)]
pub(crate) enum Join {
    /// `silu(gate) * up`. The gate and up rows share one buffer, the up values at their own
    /// column offset of each row.
    Swiglu,
    /// The SiTU activation with its two slopes.
    Situ { beta: f32, linear_beta: f32 },
    /// `gelu_tanh(gate) * up`. The gate and up rows sit in their own buffers.
    GeluTanh,
}

pub(crate) struct Weights<'w, D: Device = DefaultDevice> {
    pub(crate) gate: &'w D::Weight,
    pub(crate) up: &'w D::Weight,
    pub(crate) down: &'w D::Weight,
}

impl<D: Device> Clone for Weights<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Weights<'_, D> {}

impl<'w, D: Device> Weights<'w, D> {
    /// The three tensors of a block by name.
    pub(crate) fn named(
        io: &StepIo<'w, D>,
        gate: &str,
        up: &str,
        down: &str,
    ) -> Result<Self, EngError> {
        Ok(Self {
            gate: io.native(gate)?,
            up: io.native(up)?,
            down: io.native(down)?,
        })
    }
}

/// The scratch of one block: where the gate and up rows land, and the joined rows the down
/// projection reads (q8_1 always on CUDA, f32 when the batched or dense product reads them).
pub(crate) struct Scratch<'a, D: Device = DefaultDevice> {
    pub(crate) gate: Out<'a, D>,
    pub(crate) up: Out<'a, D>,
    pub(crate) act: Rows<'a, D>,
}

impl<D: Device> Clone for Scratch<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Scratch<'_, D> {}

impl<'a, D: Device> Scratch<'a, D> {
    /// The gate and up rows of `n` rows of `width` values back to back in their own buffers.
    pub(crate) fn packed(
        gate: &'a D::Buffer,
        up: &'a D::Buffer,
        (n, width): (usize, usize),
        act: Rows<'a, D>,
    ) -> Result<Self, EngError> {
        Ok(Self {
            gate: Out::packed(gate, n, width)?,
            up: Out::packed(up, n, width)?,
            act,
        })
    }
}

/// Runs the block over `n` rows of `x` into `out`, rows back to back.
pub(crate) fn gated<D: Device>(
    io: &StepIo<'_, D>,
    weights: Weights<'_, D>,
    join: Join,
    x: Rows<'_, D>,
    n: usize,
    scratch: Scratch<'_, D>,
    out: &D::Buffer,
) -> Result<(), EngError> {
    let reads_q8 = io.reads_q8(weights.down, scratch.act, n);
    if matches!(join, Join::Swiglu)
        && D::try_swiglu_project(io, weights.gate, weights.up, x, n, scratch.act, reads_q8)?
    {
        return io.project(weights.down, scratch.act, out, n);
    }
    let width = D::weight_rows(weights.gate);
    io.project_into(weights.gate, x, n, scratch.gate)?;
    io.project_into(weights.up, x, n, scratch.up)?;
    joined(io, join, (n, width), scratch, reads_q8)?;
    io.project(weights.down, scratch.act, out, n)
}

/// Joins `n` gate and up rows of `width` values into the joined rows of `scratch`. `q8_rows` says
/// whether a reader needs the q8_1 rows of a swiglu (the SiTU kernel always writes them).
pub(crate) fn joined<D: Device>(
    io: &StepIo<'_, D>,
    join: Join,
    (n, width): (usize, usize),
    scratch: Scratch<'_, D>,
    q8_rows: bool,
) -> Result<(), EngError> {
    match join {
        Join::Swiglu => D::swiglu_join(io, n, width, scratch, q8_rows),
        Join::Situ { beta, linear_beta } => D::situ_join(io, n, width, beta, linear_beta, scratch),
        Join::GeluTanh => D::gelu_tanh_join(io, n, width, scratch, q8_rows),
    }
}
