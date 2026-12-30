//! On-device packed-bitmask logit masking for grammar and structured-output constraints.
//!
//! [`CudaContext::logit_mask`] queues one kernel on a [`DeviceStream`] that masks `rows` rows of
//! `vocab` f32 logits in place. The kernel uses `rows * ceil(vocab / 32)` packed `u32` bitmask
//! words matching [`crate::tokenizer::lazy_grammar::LogitBitmask`]. That layout stores
//! `bit = col & 31` of word `col >> 5`. Bit `1` keeps the logit bits untouched, and bit `0` writes
//! `-inf`. The call allocates nothing, copies nothing, and never synchronizes, so it is safe inside
//! CUDA graph capture.
//!
//! Every refusal is a `BadRequest` before any native call. The requirements are a usable backend,
//! `rows >= 1`, `vocab >= 1`, and byte sizes that do not overflow. `logits` must hold
//! `rows * vocab` f32 values at 4-byte alignment. `bitmask` must hold `rows * ceil(vocab / 32)` u32
//! words at 4-byte alignment. The written `logits` extent must share no byte with the read
//! `bitmask` extent.

use std::mem::size_of;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::logit_mask::{LogitMaskRaw, logit_mask_launch};

/// Arguments for one on-device packed-bitmask logit mask launch.
pub(crate) struct LogitMaskCall<'a> {
    /// `rows * vocab` f32 logits, 4-byte aligned, modified in place.
    pub(crate) logits: DeviceRange<'a>,
    /// `rows * ceil(vocab / 32)` u32 words, 4-byte aligned, read only, disjoint from `logits`.
    pub(crate) bitmask: DeviceRange<'a>,
    /// Number of logit rows (`1` for decode, `1 + k` for speculative verify).
    pub(crate) rows: usize,
    /// Vocabulary width per row (`>= 1`).
    pub(crate) vocab: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LogitMaskGeometry {
    pub(crate) mask_words: usize,
    pub(crate) logits_bytes: usize,
    pub(crate) mask_bytes: usize,
}

/// Verifies that dimensions are positive and computes exact word and byte counts for `rows` rows of
/// `vocab` logits.
pub(crate) fn plan_geometry(rows: usize, vocab: usize) -> Result<LogitMaskGeometry, EngError> {
    if rows == 0 {
        return Err(EngError::BadRequest(
            "the CUDA logit mask needs rows >= 1, got 0".to_owned(),
        ));
    }
    if vocab == 0 {
        return Err(EngError::BadRequest(
            "the CUDA logit mask needs vocab >= 1, got 0".to_owned(),
        ));
    }
    let mask_words = vocab.div_ceil(32);
    let logits_bytes = rows
        .checked_mul(vocab)
        .and_then(|elements| elements.checked_mul(size_of::<f32>()))
        .ok_or_else(|| {
            EngError::BadRequest("the CUDA logit mask logits size overflows".to_owned())
        })?;
    let mask_bytes = rows
        .checked_mul(mask_words)
        .and_then(|words| words.checked_mul(size_of::<u32>()))
        .ok_or_else(|| {
            EngError::BadRequest("the CUDA logit mask bitmask size overflows".to_owned())
        })?;
    Ok(LogitMaskGeometry {
        mask_words,
        logits_bytes,
        mask_bytes,
    })
}

impl CudaContext {
    /// Queues the packed-bitmask logit masking kernel on `stream`.
    pub(crate) fn logit_mask(
        &self,
        stream: &DeviceStream,
        call: LogitMaskCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_logit_mask(&call)?;
        self.launch_on(stream, |stream_raw| logit_mask_launch(stream_raw, &raw))
    }

    fn plan_logit_mask<'a>(&self, call: &LogitMaskCall<'a>) -> Result<LogitMaskRaw<'a>, EngError> {
        let logits_raw = self.raw_range(&call.logits)?;
        let bitmask_raw = self.raw_range(&call.bitmask)?;
        let geom = plan_geometry(call.rows, call.vocab)?;
        require_fit("logit mask logits", &call.logits, geom.logits_bytes, 4)?;
        require_fit("logit mask bitmask", &call.bitmask, geom.mask_bytes, 4)?;
        require_apart(
            &Claim::of("logit mask logits", &call.logits, geom.logits_bytes),
            &Claim::of("logit mask bitmask", &call.bitmask, geom.mask_bytes),
        )?;
        Ok(LogitMaskRaw {
            logits: logits_raw,
            bitmask: bitmask_raw,
            rows: call.rows,
            vocab: call.vocab,
            mask_words: geom.mask_words,
        })
    }
}

#[cfg(test)]
mod tests;
