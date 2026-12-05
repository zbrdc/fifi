//! [`DeviceStep`] over a step that runs embedding rows.
//!
//! A [`RowsStep`] runs f32 embedding rows through its layers and launches its output head; an
//! [`Embedding`] turns token ids into those rows on the host. [`RowsDeviceStep`] is the shared
//! [`ChunkStep`] over the two, so the walk bounds every feed, cuts its chunks and reads every
//! chunk's status word, and the [`DeviceStep`] the shared stepper drives: one decode through the
//! output head, and the prefix state through the `keep` contract.

use std::cell::Cell;
use std::rc::Rc;

use crate::EngError;
use crate::family::session::Kept;
use crate::family::step::keep;
use crate::family::step::scratch::Core;
use crate::family::step::state::State;
use crate::family::step::stepper::{DeviceStep, ShortlistIo};
use crate::family::step::tail::read_logits_row;
use crate::family::step::walk::{self, ChunkStep, HeadRows};
use crate::kernels::cuda::{CudaContext, DeviceStream};
use crate::weights::{GgufType, GgufWeights, dequantize};

/// The embedding rows a step feeds.
pub(crate) trait Embedding {
    /// The token ids the table holds.
    fn vocab(&self) -> usize;
    /// Appends the rows of `tokens`, `hidden` values each, or refuses an id outside the table.
    fn extend_rows(&self, tokens: &[u32], rows: &mut Vec<f32>) -> Result<(), EngError>;
}

/// An embedding table of a weights file in its stored type; a row dequantizes as it is read.
/// shortcut: the table stays in host memory and feeds the walk row by row; upgrade to a
/// resident device table, with greedy picks on the device, when the serving starter lands.
pub(crate) struct FileEmbedding {
    ty: GgufType,
    /// Bytes of one row: whole blocks of the type.
    row_bytes: usize,
    vocab: usize,
    bytes: Vec<u8>,
}

impl FileEmbedding {
    /// The tensor `name` of `weights`: `[vocab, hidden]`, every row whole blocks of its type.
    pub(crate) fn load(
        weights: &GgufWeights,
        name: &str,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self, EngError> {
        let dims_ok = weights
            .header()
            .tensor(name)
            .is_some_and(|tensor| tensor.dims() == [hidden as u64, vocab as u64]);
        if !dims_ok {
            return Err(EngError::BadRequest(format!(
                "the embedding tensor {name} is not [{hidden}, {vocab}]"
            )));
        }
        let (ty, bytes) = weights.read_tensor(name)?;
        let (elems, block) = (ty.block_elems() as usize, ty.block_bytes() as usize);
        let mismatch = || {
            EngError::BadRequest(format!(
                "{name}: {vocab} rows of {hidden} {ty:?} values do not match the tensor's {} bytes",
                bytes.len()
            ))
        };
        let row_bytes =
            (elems != 0 && hidden.is_multiple_of(elems)).then(|| hidden / elems * block);
        if !row_bytes
            .and_then(|row| vocab.checked_mul(row))
            .is_some_and(|len| len == bytes.len())
        {
            return Err(mismatch());
        }
        let row_bytes = row_bytes.ok_or_else(mismatch)?;
        Ok(Self {
            ty,
            row_bytes,
            vocab,
            bytes,
        })
    }
}

impl Embedding for FileEmbedding {
    fn vocab(&self) -> usize {
        self.vocab
    }

    fn extend_rows(&self, tokens: &[u32], rows: &mut Vec<f32>) -> Result<(), EngError> {
        for token in tokens {
            let at = *token as usize * self.row_bytes;
            let row = self.bytes.get(at..at + self.row_bytes).ok_or_else(|| {
                EngError::BadRequest(format!("token {token} is outside the embedding table"))
            })?;
            rows.extend(dequantize(self.ty, row)?);
        }
        Ok(())
    }
}

/// A step over f32 embedding rows.
pub(crate) trait RowsStep {
    /// Operation label attached to backend and sampling errors.
    const OPERATION: &'static str;

    fn family(&self) -> &'static str;
    /// The most rows of one chunk.
    fn chunk_rows(&self) -> usize;
    fn hidden(&self) -> usize;
    fn vocab(&self) -> usize;
    /// Runs 1..=`chunk_rows` rows of `hidden` values, whose first row sits at `pos0`, through
    /// every layer without the output head. The step refuses a span past `state().rows()`: a
    /// decoded row reaches it without the walk's check.
    fn run(&mut self, rows: &[f32], pos0: usize) -> Result<(), EngError>;
    /// Launches the output head of the chunk just run; the logits of its row `row` land in
    /// `core().logits`.
    fn head_row(&self, row: usize) -> Result<(), EngError>;
    /// The status word of the chunk just run, once its kernels finished.
    fn check_status(&self) -> Result<(), EngError> {
        Ok(())
    }
    fn ctx(&self) -> &Rc<CudaContext>;
    fn stream(&self) -> &DeviceStream;
    fn core(&self) -> &Core;
    /// The position-addressed cache: its rows bound a feed, the `keep` contract rewinds it.
    fn state(&self) -> &State;
}

/// [`DeviceStep`] over an [`RowsStep`] and the embedding table `E` at the token ids.
pub(crate) struct RowsDeviceStep<S, E> {
    pub(crate) step: S,
    embedding: E,
    /// Rows of the chunk in flight.
    rows: Cell<usize>,
}

impl<S: RowsStep, E: Embedding> RowsDeviceStep<S, E> {
    pub(crate) fn new(step: S, embedding: E) -> Result<Self, EngError> {
        if embedding.vocab() != step.vocab() {
            return Err(EngError::BadRequest(format!(
                "{}: the embedding holds {} tokens and the step a vocabulary of {}",
                step.family(),
                embedding.vocab(),
                step.vocab()
            )));
        }
        Ok(Self {
            step,
            embedding,
            rows: Cell::new(0),
        })
    }

    /// The kept-prefix bytes of the state and the residual plane in use. A reset brings both
    /// back to what they were before the step; a member without a kept-prefix buffer always
    /// reads 0 bytes.
    #[cfg(test)]
    pub(crate) fn counts(&self) -> (u64, usize) {
        (keep::bytes(self.step.state()), self.step.core().cur.get())
    }

    fn embedding_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut rows = Vec::new();
        self.embedding.extend_rows(tokens, &mut rows)?;
        let hidden = self.step.hidden();
        if rows.len() != tokens.len() * hidden {
            return Err(EngError::Backend {
                operation: S::OPERATION,
                message: format!(
                    "{}: the embedding returned {} values for {} rows of {hidden}",
                    self.step.family(),
                    rows.len(),
                    tokens.len()
                ),
            });
        }
        Ok(rows)
    }
}

impl<S: RowsStep, E: Embedding> ChunkStep for RowsDeviceStep<S, E> {
    fn family(&self) -> &'static str {
        self.step.family()
    }

    fn chunk_rows(&self) -> usize {
        self.step.chunk_rows()
    }

    fn cells(&self) -> usize {
        self.step.state().rows()
    }

    fn vocab(&self) -> usize {
        self.step.vocab()
    }

    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        let rows = self.embedding_rows(tokens)?;
        self.rows.set(tokens.len());
        self.step.run(&rows, pos0)
    }

    fn check_status(&self) -> Result<(), EngError> {
        self.step.check_status()
    }

    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        walk::check_head_row(self.step.family(), row, self.rows.get())?;
        self.step.head_row(row)?;
        self.step.stream().synchronize()?;
        read_logits_row(self.step.stream(), &self.step.core().logits, self.vocab())
    }

    fn drain(&self) -> Result<(), EngError> {
        self.step.stream().synchronize()
    }
}

impl<S: RowsStep, E: Embedding> DeviceStep for RowsDeviceStep<S, E> {
    const OPERATION: &'static str = S::OPERATION;

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        walk::feed(self, tokens, pos, HeadRows::None)?;
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        self.run_chunk(&[token], pos)?;
        self.check_status()?;
        self.step.head_row(0)
    }

    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        Some(
            self.step
                .core()
                .shortlist_io(self.step.ctx(), self.step.stream(), self.vocab()),
        )
    }

    /// Greedy picks run through the logits row.
    fn takes_tokens(&self) -> bool {
        false
    }

    fn decode_token(&mut self, _token: u32, _pos: usize, _vocab: usize) -> Result<u32, EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this step samples from its logits row",
            self.step.family()
        )))
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.step.state().reset(self.step.stream())?;
        self.step.core().cur.set(0);
        self.step.stream().synchronize()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        keep::reset_running(self.step.state(), self.step.stream())?;
        self.step.core().cur.set(0);
        Ok(())
    }

    fn kept_bytes(&self) -> u64 {
        keep::bytes(self.step.state())
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        keep::keep(self.step.state(), self.step.stream(), rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        keep::put_back(self.step.state(), self.step.stream(), kept)?;
        self.step.core().cur.set(0);
        Ok(())
    }

    fn step_state(&self) -> Option<(&State, &DeviceStream)> {
        Some((self.step.state(), self.step.stream()))
    }

    /// An imported state starts a new chunk: the plane and the row count begin at zero.
    fn after_state_import(&mut self) {
        self.step.core().cur.set(0);
        self.rows.set(0);
    }
}
