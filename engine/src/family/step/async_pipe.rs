//! Bounded two-round in-flight decode pipeline and deferred resource release.
//!
//! Overlaps device execution of round `r + 1` with host post-processing of round `r`:
//!
//! - At most [`MAX_IN_FLIGHT_ROUNDS`] (2) rounds may be queued simultaneously.
//! - Each queued round records the speculative/optimistic starting position `assumed_pos` and
//!   token count `nextn` it expected from prior rounds.
//! - When the oldest round commits `accepted_tokens <= nextn`, its position overshoot
//!   `overshoot = nextn - accepted_tokens` shifts the effective starting position of the already
//!   queued next round (`corrected_pos = next_assumed_pos - overshoot`), keeping device `seqlen_k`
//!   identical to synchronous one-round execution.
//! - If the oldest round hits EOS or a stop condition while round `r + 1` is already in flight,
//!   round `r + 1` is marked `NoOp`: its eventual completion emits zero tokens, leaves the
//!   committed position unchanged, and blocks further round submissions until [`InFlightPipeline::flush_all`].
//! - Per-round metadata/resources `M` (for example device buffers or completion events) are
//!   deferred by one completion step before returning in `ready_to_release`, ensuring no handle
//!   is freed while still referenced by an in-flight graph.

use std::collections::VecDeque;

use crate::EngError;

/// Maximum number of rounds permitted in flight simultaneously.
pub(crate) const MAX_IN_FLIGHT_ROUNDS: usize = 2;

/// Immutable launch identity of one queued decode round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoundKey {
    /// Monotonically increasing identifier assigned when the round is queued.
    pub(crate) round_id: u64,
    /// Optimistic starting position assumed when this round was queued.
    pub(crate) assumed_pos: usize,
    /// Number of tokens evaluated by this round (`>= 1`).
    pub(crate) nextn: usize,
}

/// Disposition of a completed in-flight round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoundOutcome {
    /// Round committed `accepted_tokens` tokens to the output stream.
    Committed {
        accepted_tokens: usize,
        hit_stop: bool,
    },
    /// Round was cancelled after an earlier stop or explicit abort; outputs are discarded.
    NoOp,
}

/// Result returned when the oldest in-flight round finishes on the device.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RoundCommit<M> {
    /// Original identity of the completed round.
    pub(crate) key: RoundKey,
    /// Effective starting position of this round after any preceding overshoot correction.
    pub(crate) effective_pos: usize,
    /// Committed sequence position after applying this round (`effective_pos + emitted_tokens`
    /// when committed; unchanged on [`RoundOutcome::NoOp`]).
    pub(crate) committed_pos: usize,
    /// Tokens emitted by this round (`0` on [`RoundOutcome::NoOp`]).
    pub(crate) emitted_tokens: usize,
    /// Exact device position overshoot (`nextn - accepted_tokens`, or `0` on `NoOp`).
    pub(crate) overshoot: usize,
    /// Adjusted effective position for the still-in-flight next round, when one is active.
    pub(crate) next_corrected_pos: Option<usize>,
    /// Whether the round committed or became a discarded no-op.
    pub(crate) outcome: RoundOutcome,
    /// Resource metadata deferred from the prior completed round, now safe to release.
    pub(crate) ready_to_release: Option<M>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotMode {
    Active,
    NoOp,
}

#[derive(Debug)]
struct InFlightSlot<M> {
    key: RoundKey,
    effective_pos: usize,
    mode: SlotMode,
    metadata: M,
}

/// Bounded two-round in-flight decode pipeline with one-step deferred release of `M`.
#[derive(Debug)]
pub(crate) struct InFlightPipeline<M> {
    next_round_id: u64,
    committed_pos: usize,
    stopped: bool,
    in_flight: VecDeque<InFlightSlot<M>>,
    deferred_release: VecDeque<M>,
}

impl<M> Default for InFlightPipeline<M> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<M> InFlightPipeline<M> {
    /// Creates an empty pipeline starting at `initial_pos`.
    pub(crate) fn new(initial_pos: usize) -> Self {
        Self {
            next_round_id: 0,
            committed_pos: initial_pos,
            stopped: false,
            in_flight: VecDeque::with_capacity(MAX_IN_FLIGHT_ROUNDS),
            deferred_release: VecDeque::new(),
        }
    }

    /// Queues a new decode round with optimistic starting position `assumed_pos`, token count
    /// `nextn`, and per-round deferred resource handle `metadata`.
    ///
    /// Refuses if `nextn == 0`, if the pipeline already has [`MAX_IN_FLIGHT_ROUNDS`] rounds in
    /// flight, or if the pipeline was stopped/aborted and has not yet been flushed via
    /// [`Self::flush_all`].
    pub(crate) fn begin_round(
        &mut self,
        assumed_pos: usize,
        nextn: usize,
        metadata: M,
    ) -> Result<RoundKey, EngError> {
        if nextn == 0 {
            return Err(EngError::BadRequest(
                "async pipeline: nextn must be at least 1".to_owned(),
            ));
        }
        if self.stopped {
            return Err(EngError::BadRequest(
                "async pipeline: stopped or aborted pipeline requires flush_all before beginning a new round".to_owned(),
            ));
        }
        if self.in_flight.len() >= MAX_IN_FLIGHT_ROUNDS {
            return Err(EngError::BadRequest(format!(
                "async pipeline: already at maximum depth {MAX_IN_FLIGHT_ROUNDS}"
            )));
        }

        let key = RoundKey {
            round_id: self.next_round_id,
            assumed_pos,
            nextn,
        };
        self.next_round_id = self.next_round_id.wrapping_add(1);
        self.in_flight.push_back(InFlightSlot {
            key,
            effective_pos: assumed_pos,
            mode: SlotMode::Active,
            metadata,
        });
        Ok(key)
    }

    /// Completes the oldest in-flight round, applies overshoot correction to any queued successor,
    /// suppresses the successor to `NoOp` on stop, and defers release of this round's metadata by
    /// one step.
    pub(crate) fn complete_oldest(
        &mut self,
        accepted_tokens: usize,
        hit_eos_or_stop: bool,
    ) -> Result<RoundCommit<M>, EngError> {
        let Some(front) = self.in_flight.front() else {
            return Err(EngError::BadRequest(
                "async pipeline: no in-flight round to complete".to_owned(),
            ));
        };

        if front.mode == SlotMode::Active {
            if accepted_tokens > front.key.nextn {
                return Err(EngError::BadRequest(format!(
                    "async pipeline: accepted_tokens ({accepted_tokens}) exceeds round nextn ({})",
                    front.key.nextn
                )));
            }
            let overshoot = front.key.nextn - accepted_tokens;
            if let Some(next) = self.in_flight.get(1)
                && next.mode == SlotMode::Active
                && !hit_eos_or_stop
                && next.effective_pos < overshoot
            {
                return Err(EngError::BadRequest(format!(
                    "async pipeline: overshoot ({overshoot}) exceeds next round effective_pos ({})",
                    next.effective_pos
                )));
            }
            if front.effective_pos.checked_add(accepted_tokens).is_none() {
                return Err(EngError::BadRequest(
                    "async pipeline: committed position overflows usize".to_owned(),
                ));
            }
        }

        let slot = self
            .in_flight
            .pop_front()
            .expect("front checked immediately above");
        let ready_to_release = self.deferred_release.pop_front();
        self.deferred_release.push_back(slot.metadata);

        if slot.mode == SlotMode::NoOp {
            return Ok(RoundCommit {
                key: slot.key,
                effective_pos: slot.effective_pos,
                committed_pos: self.committed_pos,
                emitted_tokens: 0,
                overshoot: 0,
                next_corrected_pos: None,
                outcome: RoundOutcome::NoOp,
                ready_to_release,
            });
        }

        let overshoot = slot.key.nextn.saturating_sub(accepted_tokens);
        self.committed_pos = slot.effective_pos + accepted_tokens;

        let next_corrected_pos = if hit_eos_or_stop {
            self.stopped = true;
            for trailing in &mut self.in_flight {
                trailing.mode = SlotMode::NoOp;
            }
            None
        } else if let Some(next) = self.in_flight.front_mut() {
            if next.mode == SlotMode::Active {
                next.effective_pos -= overshoot;
                Some(next.effective_pos)
            } else {
                None
            }
        } else {
            None
        };

        Ok(RoundCommit {
            key: slot.key,
            effective_pos: slot.effective_pos,
            committed_pos: self.committed_pos,
            emitted_tokens: accepted_tokens,
            overshoot,
            next_corrected_pos,
            outcome: RoundOutcome::Committed {
                accepted_tokens,
                hit_stop: hit_eos_or_stop,
            },
            ready_to_release,
        })
    }

    /// Marks every currently in-flight round as `NoOp` and blocks new rounds until
    /// [`Self::flush_all`].
    pub(crate) fn abort_active(&mut self) {
        self.stopped = true;
        for slot in &mut self.in_flight {
            slot.mode = SlotMode::NoOp;
        }
    }

    /// Drains all deferred releases (and any uncompleted in-flight metadata) in FIFO order and
    /// clears the stopped state so the pipeline is clean for a prefill step or session reset.
    pub(crate) fn flush_all(&mut self) -> Vec<M> {
        let mut released = Vec::with_capacity(self.deferred_release.len() + self.in_flight.len());
        released.extend(self.deferred_release.drain(..));
        released.extend(self.in_flight.drain(..).map(|slot| slot.metadata));
        self.stopped = false;
        released
    }

    pub(crate) fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    pub(crate) fn deferred_release_len(&self) -> usize {
        self.deferred_release.len()
    }

    pub(crate) fn committed_pos(&self) -> usize {
        self.committed_pos
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn next_round_id(&self) -> u64 {
        self.next_round_id
    }

    /// Effective starting position of the oldest in-flight round, if any.
    pub(crate) fn peek_oldest_effective_pos(&self) -> Option<usize> {
        self.in_flight.front().map(|slot| slot.effective_pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct StepEvent {
        nextn: usize,
        accepted: usize,
        hit_stop: bool,
    }

    /// Reference synchronous 1-round execution returning `(final_pos, committed_log)` where each
    /// entry is `(start_pos, emitted_tokens, hit_stop)`.
    fn run_sync(initial_pos: usize, events: &[StepEvent]) -> (usize, Vec<(usize, usize, bool)>) {
        let mut pos = initial_pos;
        let mut log = Vec::new();
        for ev in events {
            log.push((pos, ev.accepted, ev.hit_stop));
            pos += ev.accepted;
            if ev.hit_stop {
                break;
            }
        }
        (pos, log)
    }

    /// Runs the same event stream through the 2-round in-flight pipeline, queueing round `r + 1`
    /// optimistically before round `r` completes, and verifying deferred release invariants.
    fn run_async_two_in_flight(
        initial_pos: usize,
        events: &[StepEvent],
    ) -> (usize, Vec<(usize, usize, bool)>, Vec<u64>) {
        let mut pipe: InFlightPipeline<u64> = InFlightPipeline::new(initial_pos);
        let mut log = Vec::new();
        let mut released_ids = Vec::new();
        let mut queued_events: VecDeque<StepEvent> = VecDeque::new();

        let mut next_idx = 0usize;
        let mut next_assumed_pos = initial_pos;

        // Prime up to 2 rounds in flight.
        while next_idx < events.len() && pipe.in_flight_len() < MAX_IN_FLIGHT_ROUNDS {
            let ev = events[next_idx];
            let key = pipe
                .begin_round(next_assumed_pos, ev.nextn, next_idx as u64)
                .unwrap();
            assert_eq!(key.round_id, next_idx as u64);
            queued_events.push_back(ev);
            next_assumed_pos += ev.nextn;
            next_idx += 1;
        }

        while let Some(ev) = queued_events.pop_front() {
            let commit = pipe.complete_oldest(ev.accepted, ev.hit_stop).unwrap();
            if let Some(rel) = commit.ready_to_release {
                // Metadata must never be released on the same round it was completed.
                assert_ne!(rel, commit.key.round_id);
                released_ids.push(rel);
            }
            match commit.outcome {
                RoundOutcome::Committed {
                    accepted_tokens,
                    hit_stop,
                } => {
                    log.push((commit.effective_pos, accepted_tokens, hit_stop));
                    if !hit_stop {
                        if let Some(corrected) = commit.next_corrected_pos {
                            let next_n = queued_events.front().map_or(0, |e| e.nextn);
                            next_assumed_pos = corrected + next_n;
                        } else {
                            next_assumed_pos = commit.committed_pos;
                        }
                        if next_idx < events.len() {
                            let next_ev = events[next_idx];
                            pipe.begin_round(next_assumed_pos, next_ev.nextn, next_idx as u64)
                                .unwrap();
                            queued_events.push_back(next_ev);
                            next_idx += 1;
                        }
                    }
                }
                RoundOutcome::NoOp => {
                    assert_eq!(commit.emitted_tokens, 0);
                    assert_eq!(commit.overshoot, 0);
                    assert_eq!(commit.next_corrected_pos, None);
                }
            }
        }

        released_ids.extend(pipe.flush_all());
        assert_eq!(pipe.in_flight_len(), 0);
        assert_eq!(pipe.deferred_release_len(), 0);
        assert!(!pipe.is_stopped());

        (pipe.committed_pos(), log, released_ids)
    }

    #[test]
    fn async_two_in_flight_matches_sync_across_random_accept_and_stop_streams() {
        let mut rng = Rng(0xD00D_F00D_1234);

        for trial in 0..100 {
            let initial_pos = rng.gen_range(64);
            let len = 1 + rng.gen_range(32);
            let mut events = Vec::with_capacity(len);
            for step in 0..len {
                let nextn = 1 + rng.gen_range(5);
                // Cover full accepts, partial accepts, and zero accepts.
                let accepted = match rng.gen_range(4) {
                    0 => 0,
                    1 => nextn,
                    _ => rng.gen_range(nextn + 1),
                };
                let hit_stop = step > 0 && rng.gen_range(12) == 0;
                events.push(StepEvent {
                    nextn,
                    accepted,
                    hit_stop,
                });
            }

            let (sync_pos, sync_log) = run_sync(initial_pos, &events);
            let (async_pos, async_log, released) = run_async_two_in_flight(initial_pos, &events);

            assert_eq!(async_pos, sync_pos, "trial {trial} final position mismatch");
            assert_eq!(async_log, sync_log, "trial {trial} commit trace mismatch");
            // Every queued round's metadata must be released in exact FIFO order without loss.
            let expected_released: Vec<u64> = (0..released.len() as u64).collect();
            assert_eq!(released, expected_released, "trial {trial} release order");
        }
    }

    #[test]
    fn early_eos_turns_inflight_successor_into_zero_token_noop_and_blocks_new_rounds() {
        let mut pipe = InFlightPipeline::new(10);
        let r0 = pipe.begin_round(10, 4, "buf-0").unwrap();
        let r1 = pipe.begin_round(14, 4, "buf-1").unwrap();
        assert_eq!(r0.round_id, 0);
        assert_eq!(r1.round_id, 1);

        // Depth limit enforced at 2.
        assert!(pipe.begin_round(18, 4, "buf-2").is_err());

        // Round 0 accepts 2 tokens and hits EOS while Round 1 is already in flight.
        let c0 = pipe.complete_oldest(2, true).unwrap();
        assert_eq!(
            c0.outcome,
            RoundOutcome::Committed {
                accepted_tokens: 2,
                hit_stop: true
            }
        );
        assert_eq!(c0.emitted_tokens, 2);
        assert_eq!(c0.overshoot, 2);
        assert_eq!(c0.committed_pos, 12);
        assert_eq!(c0.next_corrected_pos, None);
        // Deferred by one step: buf-0 must not be released yet while r1 is still in flight.
        assert_eq!(c0.ready_to_release, None);
        assert!(pipe.is_stopped());

        // Stopped pipeline refuses new submissions even though depth dropped to 1.
        assert!(pipe.begin_round(12, 4, "buf-2").is_err());

        // Round 1 finishes on the device with arbitrary outputs; it must become a NoOp.
        let c1 = pipe.complete_oldest(4, false).unwrap();
        assert_eq!(c1.outcome, RoundOutcome::NoOp);
        assert_eq!(c1.emitted_tokens, 0);
        assert_eq!(c1.overshoot, 0);
        assert_eq!(c1.committed_pos, 12);
        assert_eq!(c1.ready_to_release, Some("buf-0"));

        // Still stopped until flush_all drains remaining deferred metadata.
        assert!(pipe.begin_round(12, 1, "buf-2").is_err());
        assert_eq!(pipe.flush_all(), vec!["buf-1"]);
        assert!(!pipe.is_stopped());

        // Cleanly reusable after flush_all.
        let r2 = pipe.begin_round(12, 1, "buf-2").unwrap();
        assert_eq!(r2.round_id, 2);
    }

    #[test]
    fn abort_active_drains_inflight_as_noops_and_preserves_deferred_release_order() {
        let mut pipe = InFlightPipeline::new(20);
        pipe.begin_round(20, 3, 100u32).unwrap();
        pipe.begin_round(23, 3, 101u32).unwrap();

        // Complete round 0 normally -> 100 enters deferred queue.
        let c0 = pipe.complete_oldest(2, false).unwrap();
        assert_eq!(c0.committed_pos, 22);
        assert_eq!(c0.next_corrected_pos, Some(22));
        assert_eq!(c0.ready_to_release, None);
        assert_eq!(pipe.peek_oldest_effective_pos(), Some(22));

        // Queue round 2 at corrected position + nextn = 22 + 3 = 25.
        pipe.begin_round(25, 3, 102u32).unwrap();

        // Abort mid-flight with rounds 1 and 2 active.
        pipe.abort_active();
        assert!(pipe.is_stopped());
        assert!(pipe.begin_round(28, 3, 103u32).is_err());

        let c1 = pipe.complete_oldest(3, false).unwrap();
        assert_eq!(c1.outcome, RoundOutcome::NoOp);
        assert_eq!(c1.committed_pos, 22);
        assert_eq!(c1.ready_to_release, Some(100));

        let c2 = pipe.complete_oldest(1, true).unwrap();
        assert_eq!(c2.outcome, RoundOutcome::NoOp);
        assert_eq!(c2.committed_pos, 22);
        assert_eq!(c2.ready_to_release, Some(101));

        assert_eq!(pipe.flush_all(), vec![102]);
        assert_eq!(pipe.committed_pos(), 22);
        assert_eq!(pipe.next_round_id(), 3);
    }

    #[test]
    fn flush_all_drains_deferred_and_uncompleted_inflight_in_fifo_order() {
        let mut pipe = InFlightPipeline::new(0);
        pipe.begin_round(0, 2, 1u32).unwrap();
        pipe.begin_round(2, 2, 2u32).unwrap();
        let c0 = pipe.complete_oldest(2, false).unwrap();
        assert_eq!(c0.ready_to_release, None);
        pipe.begin_round(4, 2, 3u32).unwrap();

        pipe.abort_active();
        // Immediate flush after external device sync releases deferred (1) then in-flight (2, 3).
        assert_eq!(pipe.flush_all(), vec![1, 2, 3]);
        assert_eq!(pipe.in_flight_len(), 0);
        assert_eq!(pipe.deferred_release_len(), 0);
        assert!(!pipe.is_stopped());
    }

    #[test]
    fn pipeline_refuses_invalid_inputs_without_corrupting_state() {
        let mut pipe: InFlightPipeline<u32> = InFlightPipeline::new(0);
        assert!(pipe.begin_round(0, 0, 1).is_err());
        assert!(pipe.complete_oldest(0, false).is_err());

        pipe.begin_round(0, 2, 10).unwrap();
        // Accepting more than nextn is rejected without popping the round.
        assert!(pipe.complete_oldest(3, false).is_err());
        assert_eq!(pipe.in_flight_len(), 1);

        // Overshoot exceeding next round's assumed_pos is rejected without mutating state.
        pipe.begin_round(0, 2, 11).unwrap();
        assert!(pipe.complete_oldest(0, false).is_err());
        assert_eq!(pipe.in_flight_len(), 2);

        // Valid completion still succeeds cleanly.
        let c0 = pipe.complete_oldest(2, false).unwrap();
        assert_eq!(c0.committed_pos, 2);
        assert_eq!(c0.next_corrected_pos, Some(0));
    }
}
