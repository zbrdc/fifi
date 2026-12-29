//! Keeping the running state of a step.
//!
//! A cache plane is addressed by position: a sequence that returns to an earlier position
//! writes over the later rows, so the plane needs no copy. The rings and the records of the
//! delta-rule visits hold the whole sequence up to the last token and cannot be cut back. A
//! copy of them at a position, with the cache rows below that position left where they are, is
//! the state of the step at that position.
//!
//! The copies are of whole buffers, in the order of [`State::running`], and run behind the work
//! queued on the step's stream. Every write-back and every reset advances the step's
//! session-state epoch (contract 4, `family::execution_identity.rs`).

use super::state::{State, StateTransition};
use crate::EngError;
use crate::family::session::Kept;
use crate::kernels::cuda::DeviceStream;

/// The bytes of one kept state.
pub(crate) fn bytes(state: &State) -> u64 {
    state.running().map(|buffer| buffer.bytes() as u64).sum()
}

/// The running state after `rows` positions, read back once the work queued on `stream` ran.
pub(crate) fn keep(state: &State, stream: &DeviceStream, rows: usize) -> Result<Kept, EngError> {
    if rows > state.rows() {
        return Err(EngError::BadRequest(format!(
            "a kept step state at {rows} rows exceeds the step capacity of {}",
            state.rows()
        )));
    }
    let mut parts = Vec::new();
    for buffer in state.running() {
        let mut part = crate::alloc_zeroed_bytes("kept step state", buffer.bytes())?;
        buffer.read_at(stream, 0, &mut part)?;
        parts.push(part);
    }
    Ok(Kept { rows, parts })
}

/// Validates `rows` and running-buffer byte lengths without mutating `state` or its epoch.
pub(crate) fn validate_parts(
    state: &State,
    rows: usize,
    parts: &[Vec<u8>],
) -> Result<(), EngError> {
    if rows > state.rows() {
        return Err(EngError::BadRequest(format!(
            "a kept step state at {rows} rows exceeds the step capacity of {}",
            state.rows()
        )));
    }
    let sizes = state.running().map(|buffer| buffer.bytes());
    if !sizes.eq(parts.iter().map(Vec::len)) {
        return Err(EngError::BadRequest(
            "a kept step state has another shape than the step".to_owned(),
        ));
    }
    Ok(())
}

/// Writes validated running-state `parts` back onto `state`. A write failure mid-way zeros the
/// running state so a cold fallback never reads partial bytes.
pub(crate) fn put_back_parts(
    state: &State,
    stream: &DeviceStream,
    rows: usize,
    parts: &[Vec<u8>],
) -> Result<(), EngError> {
    validate_parts(state, rows, parts)?;
    // Contract 4: the gate passes at write start, after the two checks above refused a stale or
    // misshapen snapshot without touching the state. A write-back that fails part-way zeros the
    // running state, and that reset records its own transition.
    state.lifecycle(StateTransition::Rewind);
    let result = state
        .running()
        .zip(parts)
        .try_for_each(|(buffer, part)| buffer.write_at_enqueue(stream, 0, part));
    if result.is_err() {
        let _ = reset_running(state, stream);
    }
    result
}

/// Validated base and optional n-gram PLE state ready to write back onto a device step.
pub(crate) struct PreparedPutBack<'a> {
    base_parts: &'a [Vec<u8>],
    ngram: Option<(Vec<u32>, Vec<u8>)>,
}

/// Byte size of one kept state including an optional n-gram PLE trailer.
pub(crate) fn bytes_with_ngram(
    state: &State,
    ngram: Option<&super::input_rows::LoopStepNgramRuntime>,
) -> u64 {
    bytes(state)
        .saturating_add(ngram.map_or(0, super::input_rows::LoopStepNgramRuntime::kept_bytes))
}

/// Captures the running state plus an optional n-gram PLE trailer after `rows` positions.
pub(crate) fn keep_with_ngram(
    state: &State,
    stream: &DeviceStream,
    rows: usize,
    ngram: Option<&super::input_rows::LoopStepNgramRuntime>,
) -> Result<Kept, EngError> {
    let mut kept = keep(state, stream, rows)?;
    if let Some(ng) = ngram {
        kept.parts.push(ng.keep(stream)?);
    }
    Ok(kept)
}

/// Validates base buffers and an optional n-gram PLE trailer before mutating step state.
pub(crate) fn prepare_put_back<'a>(
    state: &State,
    kept: &'a Kept,
    ngram: Option<&super::input_rows::LoopStepNgramRuntime>,
    family: &str,
) -> Result<PreparedPutBack<'a>, EngError> {
    let Some(ng) = ngram else {
        validate_parts(state, kept.rows, &kept.parts)?;
        return Ok(PreparedPutBack {
            base_parts: &kept.parts,
            ngram: None,
        });
    };
    let Some((ng_part, base_parts)) = kept.parts.split_last() else {
        return Err(EngError::BadRequest(format!(
            "{family}: kept state is missing its n-gram PLE trailer"
        )));
    };
    validate_parts(state, kept.rows, base_parts)?;
    Ok(PreparedPutBack {
        base_parts,
        ngram: Some(ng.unpack_kept(ng_part)?),
    })
}

/// Writes a prepared state back to `state` and an optional n-gram PLE runtime.
pub(crate) fn write_put_back(
    state: &State,
    stream: &DeviceStream,
    rows: usize,
    prepared: PreparedPutBack<'_>,
    ngram: Option<&super::input_rows::LoopStepNgramRuntime>,
) -> Result<(), EngError> {
    put_back_parts(state, stream, rows, prepared.base_parts)?;
    if let (Some(ng), Some((history, ring_bytes))) = (ngram, prepared.ngram) {
        ng.put_back_unpacked(stream, history, &ring_bytes)?;
    }
    Ok(())
}

/// Writes a kept state back. One of another shape or depth is refused before the first write.
/// Copies enqueue directly from the host's pageable `Vec<u8>` (consumed before return, no host
/// staging allocation); if a write fails mid-way, the running state is zeroed again so a fallback
/// cold start never sees partial bytes.
pub(crate) fn put_back(state: &State, stream: &DeviceStream, kept: &Kept) -> Result<(), EngError> {
    put_back_parts(state, stream, kept.rows, &kept.parts)
}

/// Queues the zeros of a new sequence for the running state alone. The cache planes keep their
/// rows: a step reads no row at or above its position.
pub(crate) fn reset_running(state: &State, stream: &DeviceStream) -> Result<(), EngError> {
    // Contract 4: at write start, so a zeroing that fails part-way still leaves a state no
    // checkpoint of its origin can be equated with.
    state.lifecycle(StateTransition::ResetRunning);
    state
        .running()
        .try_for_each(|buffer| buffer.zero_at(stream, 0, buffer.bytes()))
}

/// Whether the host has room for one more kept step state of `bytes` now.
pub(crate) fn admit(bytes: usize) -> Result<(), EngError> {
    const WHAT: &str = "a kept step state";
    crate::family::host_store::admit_entry(
        WHAT,
        bytes,
        crate::family::mem::HostFacts::read(WHAT, WHAT),
    )
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::family::kv_format::KvRowShape;
    use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
    use crate::family::step::scratch::{OnDevice, Zeroed};
    use crate::kernels::cuda::{CudaContext, device_present};

    fn layout() -> StepStateLayout {
        StepStateLayout::builder(512)
            .recurrent(4, 64, 128)
            .attention_uniform(
                10,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .finalize()
            .expect("test layout")
    }

    #[test]
    fn a_step_starts_at_epoch_zero_and_each_write_back_and_reset_advances_it() {
        if !device_present("cuda_step_keep_write_back_and_reset_advance_the_session_state_epoch") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let state = State::from_layout(&Zeroed(OnDevice(&ctx)), &layout()).expect("state");
        assert_eq!(state.epoch(), 0, "a new step starts at epoch 0");
        let misshapen = Kept {
            rows: 3,
            parts: vec![vec![0u8; 7]],
        };
        assert!(
            put_back(&state, &stream, &misshapen).is_err(),
            "a kept state of another shape is refused"
        );
        assert_eq!(
            (state.epoch(), state.last_transition()),
            (0, None),
            "a refused write-back touches neither the state nor the epoch"
        );
        let kept = keep(&state, &stream, 3).expect("kept");
        put_back(&state, &stream, &kept).expect("put back");
        assert_eq!(state.epoch(), 1, "a write-back advances the epoch");
        assert_eq!(state.last_transition(), Some(StateTransition::Rewind));
        reset_running(&state, &stream).expect("reset");
        assert_eq!(state.epoch(), 2, "a reset advances the epoch");
        assert_eq!(state.last_transition(), Some(StateTransition::ResetRunning));
    }
}
