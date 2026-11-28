//! Shared 3-slot recurrent-state rollback ring and sliding-window attention slack invariants.
//!
//! Recurrent layers (linear attention, state-space recurrences, convolution tails) mutate their
//! state in place across rows. A 3-slot ring (`committed`, `in_flight`, `rollback`) isolates
//! speculative verification from the committed state:
//!
//! * `begin_verify` assigns `in_flight` as the speculative write slot without touching
//!   `committed`;
//! * full accept (`accepted_rows == total_rows`) swaps `committed` to `in_flight` in zero copies
//!   (`replay_rows == 0`) and rotates the third slot into `in_flight`;
//! * partial accept (`0 < accepted_rows < total_rows`) emits a `ReplayPlan` to replay only the
//!   `accepted_rows` committed rows from `committed` into `rollback`, advancing `committed` to
//!   `rollback` while keeping the third slot disjoint for the next verify;
//! * zero accept (`accepted_rows == 0`) leaves `committed` untouched (`replay_rows == 0`).

use super::config::MAX_DRAFT_ROWS;
use crate::EngError;

/// Number of state slots managed by the rollback ring.
pub(crate) const RING_SLOTS: usize = 3;

/// One row staged for bounded recurrent replay after a partial verification accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReplayRow {
    /// Absolute sequence position of this row.
    pub(crate) position: usize,
    /// Input token fed at this row.
    pub(crate) token: u32,
}

/// State transition instructions returned by `RecurrentRollbackRing::commit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReplayPlan {
    /// Source slot holding the clean pre-window recurrent state.
    pub(crate) from_slot: usize,
    /// Destination slot that becomes the new committed recurrent state.
    pub(crate) to_slot: usize,
    /// Number of accepted rows to replay from `from_slot` into `to_slot` (`0` for no replay).
    pub(crate) replay_rows: usize,
}

impl ReplayPlan {
    /// True when no recurrent replay is required (full accept swap or zero accept).
    pub(crate) fn is_noop(&self) -> bool {
        self.replay_rows == 0
    }
}

/// Counters tracking rollback ring transitions across verification rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RollbackStats {
    pub(crate) verifies: u64,
    pub(crate) full_accepts: u64,
    pub(crate) partial_replays: u64,
    pub(crate) zero_accepts: u64,
    pub(crate) total_replayed_rows: u64,
}

/// 3-slot recurrent-state rollback ring with bounded per-row replay metadata.
#[derive(Clone, Debug)]
pub(crate) struct RecurrentRollbackRing {
    committed: usize,
    in_flight: usize,
    rollback: usize,
    max_replay_rows: usize,
    active_verify_rows: Option<usize>,
    staged_rows: Vec<ReplayRow>,
    last_replay: Vec<ReplayRow>,
    stats: RollbackStats,
}

impl Default for RecurrentRollbackRing {
    fn default() -> Self {
        Self {
            committed: 0,
            in_flight: 1,
            rollback: 2,
            max_replay_rows: MAX_DRAFT_ROWS as usize,
            active_verify_rows: None,
            staged_rows: Vec::new(),
            last_replay: Vec::new(),
            stats: RollbackStats::default(),
        }
    }
}

impl RecurrentRollbackRing {
    /// Creates a 3-slot rollback ring bounded to at most `max_replay_rows` rows per verify window.
    pub(crate) fn new(max_replay_rows: usize) -> Result<Self, EngError> {
        if max_replay_rows == 0 {
            return Err(EngError::BadRequest(
                "rollback ring max_replay_rows must be at least 1".into(),
            ));
        }
        Ok(Self {
            max_replay_rows,
            staged_rows: Vec::with_capacity(max_replay_rows),
            last_replay: Vec::with_capacity(max_replay_rows),
            ..Self::default()
        })
    }

    /// Slot currently holding the committed recurrent state.
    pub(crate) fn committed_slot(&self) -> usize {
        self.committed
    }

    /// Slot reserved for the current or next speculative verify pass.
    pub(crate) fn in_flight_slot(&self) -> usize {
        self.in_flight
    }

    /// Third slot reserved for partial-accept replay or prior-round backup.
    pub(crate) fn rollback_slot(&self) -> usize {
        self.rollback
    }

    /// Current `(committed, in_flight, rollback)` slot assignment, always a permutation of `0..3`.
    pub(crate) fn slots(&self) -> [usize; RING_SLOTS] {
        [self.committed, self.in_flight, self.rollback]
    }

    /// True while a verification window is open between `begin_verify` and `commit`/`abort_verify`.
    pub(crate) fn has_in_flight(&self) -> bool {
        self.active_verify_rows.is_some()
    }

    /// Bounded per-row metadata for the most recent partial-accept replay (empty on no-op commit).
    pub(crate) fn last_replay_rows(&self) -> &[ReplayRow] {
        &self.last_replay
    }

    /// Cumulative rollback statistics.
    pub(crate) fn stats(&self) -> RollbackStats {
        self.stats
    }

    /// Opens a verification window of `k_rows` rows and returns the target write slot without
    /// modifying the committed slot.
    pub(crate) fn begin_verify(&mut self, k_rows: usize) -> Result<usize, EngError> {
        if k_rows == 0 || k_rows > self.max_replay_rows {
            return Err(EngError::BadRequest(format!(
                "rollback ring verify rows {k_rows} must be in 1..={}",
                self.max_replay_rows
            )));
        }
        if self.active_verify_rows.is_some() {
            return Err(EngError::BadRequest(
                "rollback ring already has an in-flight verify window".into(),
            ));
        }
        self.active_verify_rows = Some(k_rows);
        self.staged_rows.clear();
        Ok(self.in_flight)
    }

    /// Opens a verification window and records bounded per-row replay metadata for `tokens`
    /// starting at `base_pos`.
    pub(crate) fn begin_verify_rows(
        &mut self,
        base_pos: usize,
        tokens: &[u32],
    ) -> Result<usize, EngError> {
        let slot = self.begin_verify(tokens.len())?;
        self.staged_rows
            .extend(tokens.iter().enumerate().map(|(offset, &token)| ReplayRow {
                position: base_pos + offset,
                token,
            }));
        Ok(slot)
    }

    /// Commits `accepted_rows` of `total_rows` verified rows and returns the resulting `ReplayPlan`.
    pub(crate) fn commit(
        &mut self,
        accepted_rows: usize,
        total_rows: usize,
    ) -> Result<ReplayPlan, EngError> {
        if total_rows == 0 || total_rows > self.max_replay_rows {
            return Err(EngError::BadRequest(format!(
                "rollback ring total_rows {total_rows} must be in 1..={}",
                self.max_replay_rows
            )));
        }
        if accepted_rows > total_rows {
            return Err(EngError::BadRequest(format!(
                "rollback ring accepted_rows {accepted_rows} exceeds total_rows {total_rows}"
            )));
        }
        if let Some(expected) = self.active_verify_rows
            && expected != total_rows
        {
            return Err(EngError::BadRequest(format!(
                "rollback ring commit total_rows {total_rows} does not match begun {expected}"
            )));
        }
        self.active_verify_rows = None;
        self.stats.verifies += 1;
        self.last_replay.clear();

        if accepted_rows == total_rows {
            // Full accept: zero-copy pointer swap (`committed = in_flight`), rotate third slot.
            let new_committed = self.in_flight;
            let old_committed = self.committed;
            self.committed = new_committed;
            self.in_flight = self.rollback;
            self.rollback = old_committed;
            self.staged_rows.clear();
            self.stats.full_accepts += 1;
            return Ok(ReplayPlan {
                from_slot: new_committed,
                to_slot: new_committed,
                replay_rows: 0,
            });
        }

        if accepted_rows == 0 {
            // Zero accept: committed stays untouched; swap non-committed slots for next verify.
            std::mem::swap(&mut self.in_flight, &mut self.rollback);
            self.staged_rows.clear();
            self.stats.zero_accepts += 1;
            return Ok(ReplayPlan {
                from_slot: self.committed,
                to_slot: self.committed,
                replay_rows: 0,
            });
        }

        // Partial accept: replay only `accepted_rows` from `committed` into `rollback`, then
        // promote `rollback` to `committed` while keeping the third slot disjoint for next verify.
        let from_slot = self.committed;
        let to_slot = self.rollback;
        let next_in_flight = self.in_flight;
        self.committed = to_slot;
        self.in_flight = next_in_flight;
        self.rollback = from_slot;
        if self.staged_rows.len() >= accepted_rows {
            self.last_replay
                .extend_from_slice(&self.staged_rows[..accepted_rows]);
        }
        self.staged_rows.clear();
        self.stats.partial_replays += 1;
        self.stats.total_replayed_rows += accepted_rows as u64;
        Ok(ReplayPlan {
            from_slot,
            to_slot,
            replay_rows: accepted_rows,
        })
    }

    /// Cancels an in-flight verification window without modifying the committed slot.
    pub(crate) fn abort_verify(&mut self) {
        if self.active_verify_rows.take().is_some() {
            std::mem::swap(&mut self.in_flight, &mut self.rollback);
            self.staged_rows.clear();
        }
    }

    /// Resets the ring to its initial slot layout and clears staged metadata.
    pub(crate) fn reset(&mut self) {
        self.committed = 0;
        self.in_flight = 1;
        self.rollback = 2;
        self.active_verify_rows = None;
        self.staged_rows.clear();
        self.last_replay.clear();
    }
}

/// Sliding-window attention ring sizing and speculative slack invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SwaRingSpec {
    /// Logical sliding attention window length in tokens.
    pub(crate) window: usize,
    /// Extra ring slack slots preserving pre-verify entries during speculative rollback.
    pub(crate) slack: usize,
}

impl SwaRingSpec {
    /// Builds a spec with the minimal legal slack `max_drafts + 1`.
    pub(crate) fn new(window: usize, max_drafts: usize) -> Result<Self, EngError> {
        let slack = max_drafts
            .checked_add(1)
            .ok_or_else(|| EngError::BadRequest("SWA slack overflow".into()))?;
        Self::with_slack(window, slack, max_drafts)
    }

    /// Builds a spec with explicit `slack`, enforcing `window > 0` and `slack >= max_drafts + 1`.
    pub(crate) fn with_slack(
        window: usize,
        slack: usize,
        max_drafts: usize,
    ) -> Result<Self, EngError> {
        if window == 0 {
            return Err(EngError::BadRequest(
                "SWA window length must be at least 1".into(),
            ));
        }
        let min_slack = max_drafts
            .checked_add(1)
            .ok_or_else(|| EngError::BadRequest("SWA slack overflow".into()))?;
        if slack < min_slack {
            return Err(EngError::BadRequest(format!(
                "SWA slack {slack} must be at least max_drafts + 1 ({min_slack})"
            )));
        }
        Ok(Self { window, slack })
    }

    /// Minimum physical ring capacity `window + slack` required to avoid rollback aliasing.
    pub(crate) fn min_ring_capacity(&self) -> usize {
        self.window.saturating_add(self.slack)
    }

    /// Validates that `ring_capacity >= window + slack` and `slack >= max_drafts + 1`.
    pub(crate) fn validate_capacity(
        &self,
        ring_capacity: usize,
        max_drafts: usize,
    ) -> Result<(), EngError> {
        if self.window == 0 {
            return Err(EngError::BadRequest(
                "SWA window length must be at least 1".into(),
            ));
        }
        let min_slack = max_drafts
            .checked_add(1)
            .ok_or_else(|| EngError::BadRequest("SWA slack overflow".into()))?;
        if self.slack < min_slack {
            return Err(EngError::BadRequest(format!(
                "SWA slack {} must be at least max_drafts + 1 ({min_slack})",
                self.slack
            )));
        }
        let required = self.min_ring_capacity();
        if ring_capacity < required {
            return Err(EngError::BadRequest(format!(
                "SWA ring capacity {ring_capacity} must be at least window + slack ({required})"
            )));
        }
        Ok(())
    }

    /// Maximum reusable prefix length for a prompt of `prompt_len` tokens:
    /// `prompt_len.saturating_sub(window + slack)`.
    pub(crate) fn prefix_hit_cap(&self, prompt_len: usize) -> usize {
        prompt_len.saturating_sub(self.min_ring_capacity())
    }

    /// Physical ring slot index for absolute position `abs_pos`.
    pub(crate) fn ring_slot(&self, ring_capacity: usize, abs_pos: usize) -> usize {
        debug_assert!(ring_capacity >= self.min_ring_capacity());
        abs_pos % ring_capacity
    }

    /// Whether a speculative verify window of `rows` (`1 + drafts`) fits within this ring's
    /// rollback slack without overwriting the preserved sliding-window tail.
    ///
    /// A verify window commits at least one row (the pending token) and discards at most
    /// `rows - 1` draft rows, so `rows` is admitted when `window > 0`, `rows >= 1`, and
    /// `rows - 1 <= slack`.
    pub(crate) fn allows_verify_window(&self, rows: usize) -> bool {
        self.window > 0 && rows > 0 && rows - 1 <= self.slack
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_permutation(ring: &RecurrentRollbackRing) {
        let mut slots = ring.slots();
        slots.sort_unstable();
        assert_eq!(slots, [0, 1, 2], "slots must stay a permutation of 0..3");
    }

    #[test]
    fn full_accept_is_zero_copy_swap_with_zero_replay() {
        let mut ring = RecurrentRollbackRing::new(8).unwrap();
        assert_eq!(ring.slots(), [0, 1, 2]);

        let write_slot = ring.begin_verify_rows(10, &[100, 101, 102, 103]).unwrap();
        assert_eq!(write_slot, 1);
        assert_eq!(
            ring.committed_slot(),
            0,
            "begin_verify must not clobber committed"
        );
        assert!(ring.has_in_flight());

        let plan = ring.commit(4, 4).unwrap();
        assert_eq!(
            plan,
            ReplayPlan {
                from_slot: 1,
                to_slot: 1,
                replay_rows: 0,
            }
        );
        assert!(plan.is_noop());
        assert_eq!(ring.committed_slot(), 1);
        assert_eq!(
            ring.in_flight_slot(),
            2,
            "next verify uses fresh third slot"
        );
        assert_eq!(ring.rollback_slot(), 0);
        assert!(ring.last_replay_rows().is_empty());
        assert_valid_permutation(&ring);
    }

    #[test]
    fn partial_accept_replays_only_accepted_rows_into_rollback_slot() {
        let mut ring = RecurrentRollbackRing::new(8).unwrap();
        let write_slot = ring.begin_verify_rows(20, &[5, 6, 7, 8, 9]).unwrap();
        assert_eq!(write_slot, 1);

        let plan = ring.commit(2, 5).unwrap();
        assert_eq!(
            plan,
            ReplayPlan {
                from_slot: 0,
                to_slot: 2,
                replay_rows: 2,
            }
        );
        assert!(!plan.is_noop());
        assert_eq!(ring.committed_slot(), 2);
        assert_eq!(ring.rollback_slot(), 0);
        assert_eq!(ring.in_flight_slot(), 1);
        assert_eq!(
            ring.last_replay_rows(),
            &[
                ReplayRow {
                    position: 20,
                    token: 5
                },
                ReplayRow {
                    position: 21,
                    token: 6
                },
            ]
        );
        assert_valid_permutation(&ring);
    }

    #[test]
    fn zero_accept_keeps_committed_slot_untouched() {
        let mut ring = RecurrentRollbackRing::new(8).unwrap();
        let write_slot = ring.begin_verify(4).unwrap();
        assert_eq!(write_slot, 1);

        let plan = ring.commit(0, 4).unwrap();
        assert_eq!(
            plan,
            ReplayPlan {
                from_slot: 0,
                to_slot: 0,
                replay_rows: 0,
            }
        );
        assert!(plan.is_noop());
        assert_eq!(ring.committed_slot(), 0);
        assert_eq!(ring.in_flight_slot(), 2);
        assert_eq!(ring.rollback_slot(), 1);
        assert_valid_permutation(&ring);
    }

    #[test]
    fn consecutive_rounds_preserve_two_in_flight_disjointness() {
        let mut ring = RecurrentRollbackRing::new(16).unwrap();
        let sequence = [
            (4usize, 4usize), // full accept
            (4, 2),           // partial accept
            (4, 0),           // zero accept
            (5, 5),           // full accept
            (5, 1),           // partial accept
            (3, 3),           // full accept
            (6, 4),           // partial accept
        ];
        for (round, &(total, accepted)) in sequence.iter().enumerate() {
            let committed_before = ring.committed_slot();
            let write_slot = ring.begin_verify(total).unwrap();
            assert_ne!(write_slot, committed_before, "round {round}");
            let plan = ring.commit(accepted, total).unwrap();
            assert_valid_permutation(&ring);
            if accepted == total {
                assert_eq!(plan.replay_rows, 0);
                assert_eq!(ring.committed_slot(), write_slot);
                // Next round's write slot must not overwrite the previous committed slot.
                assert_ne!(ring.in_flight_slot(), committed_before);
            } else if accepted == 0 {
                assert_eq!(plan.replay_rows, 0);
                assert_eq!(ring.committed_slot(), committed_before);
                assert_ne!(ring.in_flight_slot(), write_slot);
            } else {
                assert_eq!(plan.from_slot, committed_before);
                assert_eq!(plan.to_slot, ring.committed_slot());
                assert_eq!(plan.replay_rows, accepted);
                // Next write slot is disjoint from both replay source and destination.
                assert_ne!(ring.in_flight_slot(), plan.from_slot);
                assert_ne!(ring.in_flight_slot(), plan.to_slot);
            }
        }
        let stats = ring.stats();
        assert_eq!(stats.verifies, 7);
        assert_eq!(stats.full_accepts, 3);
        assert_eq!(stats.partial_replays, 3);
        assert_eq!(stats.zero_accepts, 1);
        assert_eq!(stats.total_replayed_rows, 7);

        // Abort and reset keep invariants intact.
        let _ = ring.begin_verify(3).unwrap();
        ring.abort_verify();
        assert!(!ring.has_in_flight());
        assert_valid_permutation(&ring);
        ring.reset();
        assert_eq!(ring.slots(), [0, 1, 2]);
    }

    #[test]
    fn rollback_ring_rejects_invalid_calls() {
        assert!(RecurrentRollbackRing::new(0).is_err());
        let mut ring = RecurrentRollbackRing::new(4).unwrap();
        assert!(ring.begin_verify(0).is_err());
        assert!(ring.begin_verify(5).is_err());
        assert!(ring.begin_verify(3).is_ok());
        assert!(ring.begin_verify(2).is_err(), "overlapping verify rejected");
        assert!(ring.commit(4, 3).is_err(), "accepted > total rejected");
        assert!(ring.commit(2, 4).is_err(), "mismatched total rejected");
        assert!(ring.commit(2, 3).is_ok());
    }

    #[test]
    fn swa_ring_spec_enforces_slack_capacity_and_prefix_hit_cap() {
        assert!(SwaRingSpec::new(0, 4).is_err());
        assert!(
            SwaRingSpec::with_slack(128, 4, 4).is_err(),
            "slack must be >= max_drafts + 1"
        );

        let spec = SwaRingSpec::new(128, 7).unwrap();
        assert_eq!(spec.window, 128);
        assert_eq!(spec.slack, 8);
        assert_eq!(spec.min_ring_capacity(), 136);

        assert!(spec.validate_capacity(135, 7).is_err());
        assert!(spec.validate_capacity(136, 7).is_ok());
        assert!(
            spec.validate_capacity(136, 8).is_err(),
            "slack 8 too small for max_drafts 8"
        );

        assert_eq!(spec.prefix_hit_cap(100), 0);
        assert_eq!(spec.prefix_hit_cap(136), 0);
        assert_eq!(spec.prefix_hit_cap(200), 64);
        assert_eq!(spec.ring_slot(136, 200), 64);
        assert!(!spec.allows_verify_window(0));
        assert!(spec.allows_verify_window(1));
        assert!(spec.allows_verify_window(9));
        assert!(!spec.allows_verify_window(10));
    }
}
