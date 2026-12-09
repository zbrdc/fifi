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

use super::layout::PoisonChecksum;
use super::state::{State, StateTransition};
use crate::EngError;
use crate::family::session::Kept;
use crate::kernels::cuda::DeviceStream;

/// A kept running state paired with its deterministic SHA-256 content checksum.
#[allow(
    dead_code,
    reason = "checksummed keep/restore wrapper for families adopting verified state snapshots"
)]
pub(crate) struct VerifiedKept {
    pub(crate) kept: Kept,
    pub(crate) checksum: PoisonChecksum,
}

/// Captures the running state after `rows` positions and records its content checksum.
#[allow(
    dead_code,
    reason = "checksummed keep helper for families adopting verified state snapshots"
)]
pub(crate) fn keep_verified(
    state: &State,
    stream: &DeviceStream,
    rows: usize,
) -> Result<VerifiedKept, EngError> {
    let kept = keep(state, stream, rows)?;
    let checksum = PoisonChecksum::compute_kept(&kept);
    Ok(VerifiedKept { kept, checksum })
}

/// Checks a [`VerifiedKept`] payload against its recorded checksum without touching device memory.
#[allow(
    dead_code,
    reason = "checksum verification helper for families adopting verified state snapshots"
)]
pub(crate) fn verify_kept(verified: &VerifiedKept) -> Result<(), EngError> {
    verified.checksum.verify_kept(&verified.kept)
}

/// Verifies the checksum of `verified` before enqueueing any device write, then writes the kept
/// state back. A corrupted or truncated payload is refused with zero device mutation.
#[allow(
    dead_code,
    reason = "checksummed restore helper for families adopting verified state snapshots"
)]
pub(crate) fn put_back_verified(
    state: &State,
    stream: &DeviceStream,
    verified: &VerifiedKept,
) -> Result<(), EngError> {
    verify_kept(verified)?;
    put_back(state, stream, &verified.kept)
}

/// The bytes of one kept state.
pub(crate) fn bytes(state: &State) -> u64 {
    state.running().map(|buffer| buffer.bytes() as u64).sum()
}

/// The running state after `rows` positions, read back once the work queued on `stream` ran.
pub(crate) fn keep(state: &State, stream: &DeviceStream, rows: usize) -> Result<Kept, EngError> {
    let mut parts = Vec::new();
    for buffer in state.running() {
        let mut part = Vec::new();
        part.try_reserve_exact(buffer.bytes()).map_err(|_| {
            EngError::MemoryPlan(format!(
                "the host cannot hold a kept step state of {} bytes",
                buffer.bytes()
            ))
        })?;
        part.resize(buffer.bytes(), 0);
        buffer.read_at(stream, 0, &mut part)?;
        parts.push(part);
    }
    Ok(Kept { rows, parts })
}

/// Writes a kept state back. One of another shape or depth is refused before the first write.
/// Copies enqueue directly from the host's pageable `Vec<u8>` (consumed before return, no host
/// staging allocation); if a write fails mid-way, the running state is zeroed again so a fallback
/// cold start never sees partial bytes.
pub(crate) fn put_back(state: &State, stream: &DeviceStream, kept: &Kept) -> Result<(), EngError> {
    if kept.rows > state.rows() {
        return Err(EngError::BadRequest(format!(
            "a kept step state at {} rows exceeds the step capacity of {}",
            kept.rows,
            state.rows()
        )));
    }
    let sizes = state.running().map(|buffer| buffer.bytes());
    if !sizes.eq(kept.parts.iter().map(Vec::len)) {
        return Err(EngError::BadRequest(
            "a kept step state has another shape than the step".to_owned(),
        ));
    }
    // Contract 4: the gate passes at write start, after the two checks above refused a stale or
    // misshapen snapshot without touching the state. A write-back that fails part-way zeros the
    // running state, and that reset records its own transition.
    state.lifecycle(StateTransition::Rewind);
    let result = state
        .running()
        .zip(&kept.parts)
        .try_for_each(|(buffer, part)| buffer.write_at_enqueue(stream, 0, part));
    if result.is_err() {
        let _ = reset_running(state, stream);
    }
    result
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
