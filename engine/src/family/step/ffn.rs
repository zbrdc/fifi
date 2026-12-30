//! The gated feed-forward block of a chunk: `down(act(gate(x), up(x)))`.
//!
//! The gate and up projections read the same rows, the activation joins them, and the down
//! projection reads the result. The activation belongs to the model. The projections are the shared
//! ones, so the row count picks their kernels.

use crate::EngError;
use crate::family::step::rows::{DefaultDevice, Device, Out, Rows, StepIo};

/// How the gate and the up rows join.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Join {
    /// `silu(gate) * up`. The gate and up rows share one buffer, the up values at their own
    /// column offset of each row.
    Swiglu,
    /// The SiTU activation with its two slopes.
    Situ { beta: f32, linear_beta: f32 },
    /// `gelu_tanh(gate) * up`. The gate and up rows sit in their own buffers.
    GeluTanh,
    /// Ungated tanh-clamped squared ReLU. A `clamp <= 0.0` value runs unclamped `relu2`. The
    /// activation propagates NaN. Used through [`ungated`] and `ExpertActivation::ClampedRelu2`.
    #[allow(
        dead_code,
        reason = "shared ungated ClampedRelu2 activation wired by Slice 2C"
    )]
    ClampedRelu2 { clamp: f32 },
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

/// The scratch of one block holds where the gate and up rows land and the joined rows that the down
/// projection reads. On CUDA, they always include q8_1. For a batched or dense product that reads
/// them, they also include f32.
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

/// Runs an ungated `down(clamped_relu2(up(x)))` block over `n` rows of `x` into `out`.
/// `up_buf` and `act.f32` must be distinct buffers (`BlockOp::clamped_relu2` checks disjointness).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ungated<D: Device>(
    io: &StepIo<'_, D>,
    up: &D::Weight,
    down: &D::Weight,
    x: Rows<'_, D>,
    n: usize,
    clamp: f32,
    up_buf: &D::Buffer,
    act: Rows<'_, D>,
    out: &D::Buffer,
) -> Result<(), EngError> {
    let width = D::weight_rows(up);
    if n == 0 || width == 0 || !clamp.is_finite() || act.f32.is_none() {
        return Err(EngError::BadRequest(format!(
            "{}: ungated ClampedRelu2 requires n >= 1, width >= 1, finite clamp, and f32 act buffer",
            io.family
        )));
    }
    let reads_q8 = io.reads_q8(down, act, n);
    io.project_into(up, x, n, Out::packed(up_buf, n, width)?)?;
    D::clamped_relu2_act(io, n, width, clamp, up_buf, act, reads_q8)?;
    io.project(down, act, out, n)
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
        Join::ClampedRelu2 { .. } => Err(EngError::BadRequest(format!(
            "{}: ClampedRelu2 is ungated; call ffn::ungated",
            io.family
        ))),
    }
}
