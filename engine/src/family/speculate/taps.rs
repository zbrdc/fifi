//! Shared committed target-feature tap recorder for model-conditioned drafters.
//!
//! DSpark and DFlash2 drafters condition on hidden-state taps exported at specific target visits
//! (e.g. `[2, 7, 12, 17, 22]` for Raon-1, `[4, 28, 52, 55, 1000]` for SenseNova-Loop where `1000`
//! denotes the post-final-norm hidden state). [`FeatureTapBuffer`] records multi-row chunks,
//! concatenates the tapped visit vectors per token position in the exact order requested by the
//! drafter, truncates cleanly on speculative rollback or prefix restore, and advances a lineage
//! token whenever committed positions are rewritten.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared tap buffer staged for cross-family DFlash/DSpark step integration"
    )
)]

use std::sync::Arc;

use super::driver::{DraftOutput, TargetConditioning};
use crate::EngError;

/// Sentinel visit index used by SenseNova-Loop DFlash2 checkpoints to request the post-final-norm
/// hidden state after the last trunk visit.
pub(crate) const FINAL_NORM_TAP_SENTINEL: usize = 1000;

/// Tap schedule declared by a model-conditioned drafter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TargetTapSpec {
    /// Ordered visit indices (or [`FINAL_NORM_TAP_SENTINEL`]) to capture and concatenate.
    pub(crate) visits: Vec<usize>,
    /// Width of each captured visit row (e.g. `hidden` for plain models, `streams * hidden` for
    /// multi-stream hyper-connection targets).
    pub(crate) per_tap_width: usize,
    /// Number of trunk visits in the target model (used to distinguish real visits from sentinels).
    pub(crate) trunk_visits: usize,
}

impl TargetTapSpec {
    pub(crate) fn new(
        visits: Vec<usize>,
        per_tap_width: usize,
        trunk_visits: usize,
    ) -> Result<Self, EngError> {
        if visits.is_empty() || per_tap_width == 0 || trunk_visits == 0 {
            return Err(EngError::BadRequest(
                "target tap spec requires non-empty visits, width, and trunk_visits".into(),
            ));
        }
        for &v in &visits {
            if v >= trunk_visits && v != FINAL_NORM_TAP_SENTINEL {
                return Err(EngError::BadRequest(format!(
                    "target tap visit {v} exceeds trunk visits ({trunk_visits}) and is not final-norm sentinel"
                )));
            }
        }
        Ok(Self {
            visits,
            per_tap_width,
            trunk_visits,
        })
    }

    /// Concatenated feature width per token position (`visits.len() * per_tap_width`).
    pub(crate) fn total_width(&self) -> usize {
        self.visits.len() * self.per_tap_width
    }

    /// True if `visit` is requested by this tap schedule.
    pub(crate) fn wants_visit(&self, visit: usize) -> bool {
        self.visits.contains(&visit)
    }

    /// True if the post-final-norm sentinel tap is requested.
    pub(crate) fn wants_final_norm(&self) -> bool {
        self.visits.contains(&FINAL_NORM_TAP_SENTINEL)
    }
}

/// Position-aligned buffer of committed target feature vectors plus an in-flight chunk staging area.
pub(crate) struct FeatureTapBuffer {
    spec: TargetTapSpec,
    committed: Vec<Arc<[f32]>>,
    staging: Vec<Vec<f32>>,
    staging_mask: Vec<bool>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    lineage: Arc<()>,
}

impl FeatureTapBuffer {
    pub(crate) fn new(spec: TargetTapSpec) -> Self {
        let num_taps = spec.visits.len();
        Self {
            spec,
            committed: Vec::new(),
            staging: Vec::new(),
            staging_mask: vec![false; num_taps],
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: Arc::new(()),
        }
    }

    pub(crate) fn spec(&self) -> &TargetTapSpec {
        &self.spec
    }

    pub(crate) fn len(&self) -> usize {
        self.committed.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.committed.is_empty()
    }

    pub(crate) fn features(&self) -> &[Arc<[f32]>] {
        &self.committed
    }

    /// Clears all committed and staged features and bumps the conditioning lineage.
    pub(crate) fn reset(&mut self) {
        self.committed.clear();
        self.staging.clear();
        self.staging_mask.fill(false);
        self.bump_lineage();
    }

    /// Truncates committed features to `committed_rows`, bumping lineage if any row was dropped.
    pub(crate) fn truncate(&mut self, committed_rows: usize) {
        self.staging.clear();
        self.staging_mask.fill(false);
        if committed_rows < self.committed.len() {
            self.committed.truncate(committed_rows);
            self.bump_lineage();
        }
    }

    /// Begins capturing a chunk of `rows` consecutive positions.
    pub(crate) fn begin_chunk(&mut self, rows: usize) {
        let total = self.spec.total_width();
        self.staging.clear();
        self.staging.resize_with(rows, || vec![0.0f32; total]);
        self.staging_mask.fill(false);
    }

    /// Records the hidden rows (`rows * per_tap_width`) captured at `visit` (or
    /// [`FINAL_NORM_TAP_SENTINEL`]) into the active staging chunk.
    pub(crate) fn record_tap(&mut self, visit: usize, flat_rows: &[f32]) -> Result<(), EngError> {
        let n_rows = self.staging.len();
        let w = self.spec.per_tap_width;
        if flat_rows.len() != n_rows * w {
            return Err(EngError::BadRequest(format!(
                "tap at visit {visit} has {} floats, expected {} ({n_rows}x{w})",
                flat_rows.len(),
                n_rows * w
            )));
        }
        for (slot, &wanted) in self.spec.visits.iter().enumerate() {
            if wanted == visit {
                let off = slot * w;
                for (r, dst) in self.staging.iter_mut().enumerate() {
                    dst[off..off + w].copy_from_slice(&flat_rows[r * w..(r + 1) * w]);
                }
                self.staging_mask[slot] = true;
            }
        }
        Ok(())
    }

    /// Commits the first `keep_rows` staged rows (or all staged rows when `keep_rows == staging.len()`)
    /// into the committed buffer. Verifies every required tap slot was recorded.
    pub(crate) fn finish_chunk(&mut self, keep_rows: usize) -> Result<(), EngError> {
        if keep_rows > self.staging.len() {
            return Err(EngError::BadRequest(format!(
                "cannot commit {keep_rows} tap rows from {} staged",
                self.staging.len()
            )));
        }
        if keep_rows > 0 && self.staging_mask.iter().any(|&seen| !seen) {
            return Err(EngError::BadRequest(
                "incomplete target feature tap capture before chunk commit".into(),
            ));
        }
        for row in self.staging.drain(..keep_rows) {
            self.committed.push(Arc::from(row));
        }
        self.staging.clear();
        self.staging_mask.fill(false);
        Ok(())
    }

    /// Borrows the committed features as [`TargetConditioning`] for a drafter call.
    pub(crate) fn as_conditioning<'a>(
        &'a self,
        output: &'a dyn DraftOutput,
    ) -> TargetConditioning<'a> {
        TargetConditioning {
            features: &self.committed,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: &self.lineage,
            output,
        }
    }

    fn bump_lineage(&mut self) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.lineage = Arc::new(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concatenates_taps_and_handles_final_norm_sentinel_and_rollback() {
        let spec = TargetTapSpec::new(vec![1, 3, FINAL_NORM_TAP_SENTINEL], 2, 4).expect("spec");
        assert_eq!(spec.total_width(), 6);
        assert!(spec.wants_visit(1));
        assert!(!spec.wants_visit(2));
        assert!(spec.wants_final_norm());

        let mut buf = FeatureTapBuffer::new(spec);
        buf.begin_chunk(2);
        buf.record_tap(1, &[1.0, 2.0, 10.0, 20.0]).expect("tap 1");
        buf.record_tap(3, &[3.0, 4.0, 30.0, 40.0]).expect("tap 3");
        buf.record_tap(FINAL_NORM_TAP_SENTINEL, &[5.0, 6.0, 50.0, 60.0])
            .expect("tap final");
        buf.finish_chunk(2).expect("finish");

        assert_eq!(buf.len(), 2);
        assert_eq!(&*buf.features()[0], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(&*buf.features()[1], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

        // Rollback drops uncommitted tail cleanly.
        buf.truncate(1);
        assert_eq!(buf.len(), 1);
        assert_eq!(&*buf.features()[0], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn refuses_incomplete_tap_capture_and_out_of_range_visits() {
        assert!(TargetTapSpec::new(vec![5], 4, 4).is_err());
        let spec = TargetTapSpec::new(vec![0, 2], 2, 4).expect("spec");
        let mut buf = FeatureTapBuffer::new(spec);
        buf.begin_chunk(1);
        buf.record_tap(0, &[1.0, 2.0]).expect("tap 0");
        // Missing visit 2 must fail closed.
        assert!(buf.finish_chunk(1).is_err());
    }
}
