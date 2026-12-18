//! Shared scoring adapter for a family stack that already owns a host logits row.
//!
//! The adapter is only the [`TokenStepper`] seam: feeding, one-token logits, position, and
//! reset. The reductions, request validation, cancellation, and prompt/continuation walk stay
//! in `family::executor` and `family::scoring`; no family-specific score math lives here.

use crate::{
    EngError,
    family::{
        nemotron::nemotron35::exec::{NemotronStack, WeightSource},
        session::TokenStepper,
    },
};

/// One prepared serial session over a [`NemotronStack`].
pub(crate) struct StackScoreStep<'a, S: WeightSource>(pub(crate) &'a mut NemotronStack<S>);

impl<S: WeightSource> TokenStepper for StackScoreStep<'_, S> {
    const OPERATION: &'static str = "nemotron35_score";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.0.prefill(&[token])
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.0.step_for_decode(token, true)?;
        self.0
            .logits()
            .map(<[f32]>::to_vec)
            .ok_or_else(|| EngError::Backend {
                operation: Self::OPERATION,
                message: "the stack produced no host logits row".to_owned(),
            })
    }

    fn supports_compact_scoring(&self) -> bool {
        self.0.supports_compact_scoring()
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
        self.0.step_for_compact(token, selected, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.0.state().position() as usize
    }

    fn reset(&mut self) -> Result<(), EngError> {
        NemotronStack::reset(self.0);
        Ok(())
    }
}
