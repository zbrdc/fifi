//! Sliding-window attention ring sizing and speculative slack invariants.
//!
//! Recurrent speculative rollback uses [`RunningCheckpoints`](crate::family::step::state::RunningCheckpoints)
//! on CUDA for DeltaNet and Mamba-2 layers and host `keep`/`put_back`/`feed_rows` replay otherwise.

use crate::EngError;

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

    /// Ensures that `ring_capacity >= window + slack` and `slack >= max_drafts + 1`.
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
    /// `rows - 1` draft rows. This method admits `rows` for `window > 0`, `rows >= 1`, and
    /// `rows - 1 <= slack`.
    pub(crate) fn allows_verify_window(&self, rows: usize) -> bool {
        self.window > 0 && rows > 0 && rows - 1 <= self.slack
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
