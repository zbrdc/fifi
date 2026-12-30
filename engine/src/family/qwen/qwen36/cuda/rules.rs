//! What the executor needs to know about the model beyond the step: the end-of-sequence ids and
//! the width of the vocabulary the sampler draws from. They become the `Limits` of the shared
//! `DecodeSession` (`family/session.rs`). Pure host values.
//!
//! The ids are shared (`Arc<[u32]>`), so a `decode` call can hold them while it borrows the step
//! mutably, without copying the list.

use super::{dims::StepOptions, resources::check_stage1_options};
use crate::EngError;
use std::sync::Arc;
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QwenRules {
    pub(crate) eos: Arc<[u32]>,
    pub(crate) sampler_vocab: usize,
}

impl QwenRules {
    /// An id the sampler can never draw is not an end-of-sequence id.
    pub(crate) fn new(
        eos: Vec<u32>,
        sampler_vocab: usize,
        head_vocab: usize,
    ) -> Result<Self, EngError> {
        if !(1..=head_vocab).contains(&sampler_vocab) {
            return Err(EngError::Checkpoint(format!(
                "sampler vocabulary {sampler_vocab} is outside 1..={head_vocab}, the width of the model head"
            )));
        }
        if eos.is_empty() {
            return Err(EngError::Checkpoint(
                "the end-of-sequence set is empty: a session needs at least one eos id".to_owned(),
            ));
        }
        for (index, &id) in eos.iter().enumerate() {
            if usize::try_from(id).is_ok_and(|id| id >= sampler_vocab) {
                return Err(EngError::Checkpoint(format!(
                    "end-of-sequence id {id} (index {index}) is outside the sampler vocabulary 0..{sampler_vocab}"
                )));
            }
            if eos[..index].contains(&id) {
                return Err(EngError::Checkpoint(format!(
                    "end-of-sequence id {id} appears more than once"
                )));
            }
        }
        Ok(Self {
            eos: eos.into(),
            sampler_vocab,
        })
    }
}

/// The head tensor is padded to `head_rows` rows. The sampler draws from `sampler_vocab` ids,
/// and the rows above that count are padding.
pub(super) fn check_vocab(head_rows: usize, sampler_vocab: usize) -> Result<(), EngError> {
    if head_rows < sampler_vocab {
        return Err(EngError::Checkpoint(format!(
            "the model head has {head_rows} rows but the sampler vocabulary is {sampler_vocab}"
        )));
    }
    Ok(())
}

/// Every sampler-facing call of a step takes `sampler_vocab`, never the padded `head_rows` of the
/// model head. A padding id (`sampler_vocab..head_rows`) must never be decided or sampled. Thus the
/// device argmax runs over the first `sampler_vocab` values of the logits row. The step also judges
/// the result pair against the same width. [`validate_step_inputs`] runs [`check_vocab`] before any
/// allocation. That check guarantees that `head_rows` is at least `sampler_vocab`, so the padding
/// range above is never empty or wrapped. The signature keeps the head argument because both call
/// sites name the head width that check_vocab checked them against.
pub(super) fn sampler_width(_head_rows: usize, sampler_vocab: usize) -> usize {
    sampler_vocab
}

/// This struct holds the two sampler widths that the step wires in, named per call site. One field
/// is the `n` of the device argmax ([`StepWidths::argmax_n`]). The other field is the width
/// that the step judges the result pair against ([`StepWidths::verdict`]). Both fields equal the
/// sampler vocabulary. Two fields keep the two sites separately named, so a mutant of one does not
/// hide behind the other.
#[derive(Debug)]
pub(super) struct StepWidths {
    pub(super) argmax_n: usize,
    pub(super) verdict: usize,
}

/// Refuses a token id outside the sampler vocabulary before any device write. The embedding table
/// is padded to `head_rows` rows, and its own guard refuses only ids at or above the table.
/// Thus an id in `sampler_vocab..head_rows` (a padding row inside the table) would embed and run.
/// The argmax can never choose such an id, so this function refuses the host input here instead.
/// `sampler_width` is the width the step wires in (`StepWidths`), never the padded head width.
pub(super) fn check_token_id(token: u32, sampler_width: usize) -> Result<(), EngError> {
    if usize::try_from(token).is_ok_and(|token| token >= sampler_width) {
        return Err(EngError::BadRequest(format!(
            "token id {token} is outside the sampler vocabulary 0..{sampler_width}"
        )));
    }
    Ok(())
}

/// Collects every refusal `QwenResidentStep::new` makes before it touches the context, in one pure
/// seam. It checks the session options ([`check_stage1_options`]) and the head width
/// ([`check_vocab`]), and then returns the widths the step wires in. The step itself needs a
/// `CudaContext` and cannot run on the CPU, so tests check these refusals here instead.
pub(super) fn validate_step_inputs(
    options: &StepOptions,
    head_rows: usize,
    rules: &QwenRules,
) -> Result<StepWidths, EngError> {
    check_stage1_options(options)?;
    check_vocab(head_rows, rules.sampler_vocab)?;
    Ok(StepWidths {
        argmax_n: sampler_width(head_rows, rules.sampler_vocab),
        verdict: sampler_width(head_rows, rules.sampler_vocab),
    })
}
