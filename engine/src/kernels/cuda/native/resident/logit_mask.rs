//! Raw FFI to `inference_cuda_resident_logit_mask` of `native/resident/logit_mask.cu`
//! (declared in `native/resident/logit_mask.h`). Child of `native::resident`.
//!
//! Safety invariants this module relies on:
//! - `RawRange::new` proved each range lies inside its live device allocation. This module
//!   re-proves that `logits` holds `rows * vocab` f32 values at 4-byte alignment. It also re-proves
//!   that `bitmask` holds `rows * mask_words` u32 words at 4-byte alignment with
//!   `mask_words == vocab.div_ceil(32)`. This module also re-proves that the written `logits` span
//!   shares no byte with the read `bitmask` span. The C entry repeats the null, dimension,
//!   overflow, alignment, and disjointness checks on the addresses.
//! - Launch-only: a fault in queued work surfaces at the next synchronize. Allocations stay valid
//!   until then because `inference_cuda_free` synchronizes the device first.
//! - Every call runs under the process dispatch guard on the thread that owns the context. No raw
//!   pointer and no unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::size_of;

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

unsafe extern "C" {
    #[link_name = "inference_cuda_resident_logit_mask"]
    fn logit_mask_raw(
        stream: *mut c_void,
        logits: *mut f32,
        bitmask: *const u32,
        rows: usize,
        vocab: usize,
        mask_words: usize,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct LogitMaskRaw<'a> {
    pub(in crate::kernels::cuda) logits: RawRange<'a>,
    pub(in crate::kernels::cuda) bitmask: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) vocab: usize,
    pub(in crate::kernels::cuda) mask_words: usize,
}

fn check_logit_mask(call: &LogitMaskRaw<'_>) -> Result<(), DeviceFailure> {
    if call.rows == 0 || call.vocab == 0 || call.mask_words != call.vocab.div_ceil(32) {
        return Err(invalid_argument());
    }
    let logits_bytes = call
        .rows
        .checked_mul(call.vocab)
        .and_then(|elements| elements.checked_mul(size_of::<f32>()))
        .ok_or_else(invalid_argument)?;
    let mask_bytes = call
        .rows
        .checked_mul(call.mask_words)
        .and_then(|words| words.checked_mul(size_of::<u32>()))
        .ok_or_else(invalid_argument)?;
    let sized = call.logits.bytes() >= logits_bytes && call.bitmask.bytes() >= mask_bytes;
    let aligned = call.logits.offset().is_multiple_of(4) && call.bitmask.offset().is_multiple_of(4);
    let apart = Span::of(&call.logits, logits_bytes).apart(&Span::of(&call.bitmask, mask_bytes));
    if !(sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

pub(in crate::kernels::cuda) fn logit_mask_launch(
    stream: &RawStream,
    call: &LogitMaskRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_logit_mask(call)?;
    let mut stage = STAGE_NONE;
    // SAFETY: `check_logit_mask` proved `rows >= 1`, `vocab >= 1`, `mask_words == vocab.div_ceil(32)`,
    // both ranges in bounds, 4-byte aligned, sized for their full extents, and disjoint; the C
    // entry repeats those checks on the addresses. Allocations outlive queued work because
    // `inference_cuda_free` synchronizes first, and `stream` is live for this launch-only call.
    let status = unsafe {
        logit_mask_raw(
            stream.as_ptr(),
            call.logits.address().cast::<f32>(),
            call.bitmask.address().cast_const().cast::<u32>(),
            call.rows,
            call.vocab,
            call.mask_words,
            &mut stage,
        )
    };
    checked(status, stage)
}
