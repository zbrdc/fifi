//! The output head of a step: the final norm of one hidden row, the projection onto the
//! vocabulary and the logit cap.

use super::rows::{DefaultDevice, Device, Norm, Rows, StepIo, q8};
use crate::EngError;

/// The vocabulary matrix of a head.
pub(crate) enum HeadWeight<'a, D: Device = DefaultDevice> {
    /// A block-quantized or native-step matrix, read by the step's projections.
    Native(&'a D::Weight),
    /// A BF16, F16 or F32 matrix of `rows` vocabulary entries by `cols`, read by the dense
    /// matvec on the f32 row.
    #[cfg_attr(
        feature = "native-cuda",
        expect(dead_code, reason = "Inkling's head is its first reader")
    )]
    Dense {
        codes: D::Range<'a>,
        dtype: D::DenseDtype,
        rows: usize,
        cols: usize,
    },
}

impl<D: Device> Clone for HeadWeight<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for HeadWeight<'_, D> {}

impl<D: Device> HeadWeight<'_, D> {
    fn dims(&self) -> (usize, usize) {
        match self {
            Self::Native(w) => (D::weight_rows(w), D::weight_k(w)),
            Self::Dense { rows, cols, .. } => (*rows, *cols),
        }
    }
}

/// The weights of the head and the rows it works in.
pub(crate) struct Head<'a, D: Device = DefaultDevice> {
    /// The final norm. `None`: the model hands the head a row it normed itself, which a dense
    /// matrix reads as it is.
    pub(crate) norm: Option<D::Range<'a>>,
    pub(crate) eps: f32,
    pub(crate) weight: HeadWeight<'a, D>,
    /// `cap * tanh(logit / cap)` on every logit, on the device after the projection.
    pub(crate) softcap: Option<f32>,
    /// The normed row, and its q8_1 row.
    pub(crate) normed: Rows<'a, D>,
    /// One float per vocabulary entry.
    pub(crate) logits: &'a D::Buffer,
}

impl<D: Device> Clone for Head<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Head<'_, D> {}

impl<D: Device> Head<'_, D> {
    /// Queues the standard `output_norm.weight` + native `output.weight` head of one `StepIo`
    /// row into `core.logits` using `core`'s normed scratch.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn native_step<'b>(
        io: &StepIo<'b, D>,
        core: &'b super::scratch::Core<D::Buffer>,
        eps: f32,
        x: D::Range<'b>,
    ) -> Result<(), EngError> {
        Head {
            norm: Some(io.raw("output_norm.weight")?),
            eps,
            weight: HeadWeight::Native(io.native("output.weight")?),
            softcap: None,
            normed: Rows::both(&core.normed_q8, &core.normed),
            logits: &core.logits,
        }
        .logits(io, x)
    }

    /// The logits of the hidden row `x`, queued on the step's stream.
    pub(crate) fn logits(&self, io: &StepIo<'_, D>, x: D::Range<'_>) -> Result<(), EngError> {
        let refuse = |what: &str| Err(EngError::BadRequest(format!("{}: {what}", io.family)));
        let (vocab, d) = self.weight.dims();
        match (self.norm, self.weight) {
            (Some(weight), HeadWeight::Native(w)) => {
                let Some(normed) = self.normed.f32 else {
                    return refuse("the head needs f32 rows for its norm");
                };
                let norm = Norm {
                    d,
                    eps: self.eps,
                    x,
                    delta: None,
                    weight: D::range_slice(weight, 0, d * 4)?,
                };
                io.norm(
                    1,
                    norm,
                    D::buffer_range(normed, 0, d * 4)?,
                    D::buffer_range(self.normed.q8, 0, q8(d, 1))?,
                )?;
                io.project(w, self.normed, self.logits, 1)?;
            }
            (None, HeadWeight::Native(_)) => {
                return refuse("a block-quantized head reads the q8_1 row of its own norm");
            }
            (
                Some(weight),
                HeadWeight::Dense {
                    codes,
                    dtype,
                    rows,
                    cols,
                },
            ) => {
                let Some(normed) = self.normed.f32 else {
                    return refuse("the head needs f32 rows for its norm");
                };
                let norm = Norm {
                    d,
                    eps: self.eps,
                    x,
                    delta: None,
                    weight: D::range_slice(weight, 0, d * 4)?,
                };
                io.norm(
                    1,
                    norm,
                    D::buffer_range(normed, 0, d * 4)?,
                    D::buffer_range(self.normed.q8, 0, q8(d, 1))?,
                )?;
                let input = D::buffer_range(normed, 0, d * 4)?;
                D::dense_head(io, codes, dtype, rows, cols, input, self.logits)?;
            }
            (
                None,
                HeadWeight::Dense {
                    codes,
                    dtype,
                    rows,
                    cols,
                },
            ) => {
                let input = D::range_slice(x, 0, d * 4)?;
                D::dense_head(io, codes, dtype, rows, cols, input, self.logits)?;
            }
        }
        match self.softcap {
            Some(cap) => {
                let logits = D::buffer_range(self.logits, 0, vocab * 4)?;
                D::softcap_in_place(io, logits, vocab, cap)
            }
            None => Ok(()),
        }
    }
}
