//! Shared committed target-feature tap recorder for model-conditioned drafters.
//!
//! DSpark and DFlash2 drafters condition on hidden-state taps exported at specific target visits.
//! Examples are `[2, 7, 12, 17, 22]` for Raon-1 and `[4, 28, 52, 55, 1000]` for SenseNova-Loop.
//! Here `1000` denotes the post-final-norm hidden state. [`FeatureTapBuffer`] records multi-row
//! chunks and concatenates the tapped visit vectors per token position in the exact order requested
//! by the drafter. It truncates cleanly on speculative rollback or prefix restore. It also advances
//! a lineage token on any rewrite of committed positions.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared tap buffer staged for cross-family DFlash/DSpark step integration"
    )
)]

use std::cell::RefCell;
use std::sync::Arc;

use super::driver::{DraftOutput, TargetConditioning};
use crate::EngError;
use crate::family::project::Projector;
use crate::family::project::gguf::{GgufMatrix, GgufProjector};
use crate::weights::GgufWeights;

/// Bounded host-RAM embedding row cache capacity (`4,096 * 4096 * 4 B = 64 MiB` max, `0 B` VRAM).
const HOST_EMBED_CACHE_ROWS: usize = 4096;

/// Target embedding provider used by tapped verify backends.
/// Returns host rows of `token_embd.weight` and optionally exposes a [`DraftOutput`].
pub(crate) trait TargetEmbedding {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError>;

    /// Returns the draft output behind this embedding, or `None` for embedding-only providers.
    fn draft_output(&self) -> Option<&dyn DraftOutput> {
        None
    }
}

/// Rows of a target `token_embd.weight` read from GGUF through a bounded host cache (`0 B` VRAM).
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "used by CUDA CudaHeadOutput and token-only arms")
)]
pub(crate) struct GgufEmbedding {
    embd: GgufMatrix,
    projector: RefCell<GgufProjector>,
}

#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "used by CUDA CudaHeadOutput and token-only arms")
)]
impl GgufEmbedding {
    pub(crate) fn new(
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self, EngError> {
        let embd = GgufMatrix::new(file.header(), "token_embd.weight", vocab, hidden)?;
        Ok(Self {
            embd,
            projector: RefCell::new(
                GgufProjector::new(Arc::clone(file)).with_row_cache(HOST_EMBED_CACHE_ROWS),
            ),
        })
    }

    pub(crate) fn rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        self.projector.borrow_mut().rows(&self.embd, tokens)
    }

    pub(crate) fn pin_row(&self, token: u32) -> Result<(), EngError> {
        self.projector.borrow_mut().pin_row(&self.embd, token)
    }

    pub(crate) fn cache_stats(&self) -> (u64, u64) {
        self.projector.borrow().row_cache_stats()
    }
}

impl TargetEmbedding for GgufEmbedding {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        self.rows(tokens)
    }
}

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

    /// Reports whether this tap schedule includes `visit`.
    pub(crate) fn wants_visit(&self, visit: usize) -> bool {
        self.visits.contains(&visit)
    }

    /// Reports whether this tap schedule includes the post-final-norm sentinel tap.
    pub(crate) fn wants_final_norm(&self) -> bool {
        self.visits.contains(&FINAL_NORM_TAP_SENTINEL)
    }
}

/// Compact, position-aligned snapshot of [`FeatureTapBuffer`]'s retained trailing window.
///
/// `tail_start` represents prefix rows outside the retained tail. On restore, the buffer
/// reconstructs those rows with its shared empty placeholder. The retained tail rows share
/// immutable `Arc<[f32]>` storage. This storage uses zero memcpy and zero GPU VRAM overhead.
#[derive(Clone, Debug)]
pub(crate) struct TapSnapshot {
    total_rows: usize,
    tail_start: usize,
    row_width: usize,
    tail_rows: Vec<Arc<[f32]>>,
    bytes: u64,
}

impl TapSnapshot {
    pub(crate) fn total_rows(&self) -> usize {
        self.total_rows
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    #[cfg(test)]
    pub(crate) fn retained_rows(&self) -> usize {
        self.tail_rows.iter().filter(|row| !row.is_empty()).count()
    }
}

/// Position-aligned buffer of committed target feature vectors plus an in-flight chunk staging area.
///
/// With [`Self::with_retain_tail`], the buffer replaces committed positions older than the trailing
/// `retain_tail` window with a shared empty `Arc<[f32]>` placeholder. Host RAM thus stays
/// O(`retain_tail`) even on 128K-token contexts, and exact position indexing stays intact.
pub(crate) struct FeatureTapBuffer {
    spec: TargetTapSpec,
    committed: Vec<Arc<[f32]>>,
    staging: Vec<Vec<f32>>,
    staging_mask: Vec<bool>,
    retain_tail: Option<usize>,
    prefill_skip_until: usize,
    empty_row: Arc<[f32]>,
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
            retain_tail: None,
            prefill_skip_until: 0,
            empty_row: Arc::from(Vec::<f32>::new()),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: Arc::new(()),
        }
    }

    /// Creates a tap buffer that retains full feature vectors only for the trailing `retain_tail`
    /// positions (older positions keep position-aligned empty placeholders).
    pub(crate) fn with_retain_tail(spec: TargetTapSpec, retain_tail: usize) -> Self {
        let mut buf = Self::new(spec);
        buf.retain_tail = Some(retain_tail.max(1));
        buf
    }

    pub(crate) fn retain_tail(&self) -> Option<usize> {
        self.retain_tail
    }

    /// Sets the exclusive prefix position ceiling below which prefill chunks may skip D2H tap
    /// capture because they fall strictly outside the drafter's sliding window.
    pub(crate) fn set_prefill_skip_until(&mut self, pos: usize) {
        self.prefill_skip_until = pos;
    }

    pub(crate) fn prefill_skip_until(&self) -> usize {
        self.prefill_skip_until
    }

    /// Advances committed length by `rows` skipped prefix positions without allocating feature data.
    pub(crate) fn push_skipped(&mut self, rows: usize) {
        self.staging.clear();
        self.staging_mask.fill(false);
        self.committed.reserve(rows);
        for _ in 0..rows {
            self.committed.push(Arc::clone(&self.empty_row));
        }
        self.prune_retained();
    }

    fn prune_retained(&mut self) {
        let Some(keep) = self.retain_tail else {
            return;
        };
        let cutoff = self.committed.len().saturating_sub(keep);
        for slot in &mut self.committed[..cutoff] {
            if !slot.is_empty() {
                *slot = Arc::clone(&self.empty_row);
            }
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
    /// The rows of the chunk in flight (one concatenated tap vector per row), read by the device
    /// tests before the chunk is committed.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged tap rows are inspected by the device tests"
        )
    )]
    pub(crate) fn staged(&self) -> &[Vec<f32>] {
        &self.staging
    }

    /// Clears all committed and staged features and bumps the conditioning lineage.
    pub(crate) fn reset(&mut self) {
        self.committed.clear();
        self.staging.clear();
        self.staging_mask.fill(false);
        self.bump_lineage();
    }

    /// Truncates committed features to `committed_rows` and bumps lineage on any dropped row.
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

    /// Commits the first `keep_rows` staged rows into the committed buffer. Passing
    /// `keep_rows == staging.len()` commits all staged rows. Verifies that the staging chunk
    /// recorded every required tap slot.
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
        self.prune_retained();
        Ok(())
    }

    /// Host-memory byte footprint of the non-empty trailing feature rows currently retained.
    pub(crate) fn snapshot_bytes(&self) -> u64 {
        let non_empty = self.committed.iter().filter(|row| !row.is_empty()).count();
        (non_empty as u64)
            .saturating_mul(self.spec.total_width() as u64)
            .saturating_mul(std::mem::size_of::<f32>() as u64)
    }

    /// Captures a compact snapshot of the retained trailing window for prefix reuse.
    pub(crate) fn snapshot(&self) -> TapSnapshot {
        let total_rows = self.committed.len();
        let tail_start = self
            .committed
            .iter()
            .position(|row| !row.is_empty())
            .unwrap_or(total_rows);
        let tail_rows: Vec<Arc<[f32]>> = self.committed[tail_start..]
            .iter()
            .map(Arc::clone)
            .collect();
        let non_empty = tail_rows.iter().filter(|row| !row.is_empty()).count();
        let row_width = self.spec.total_width();
        let bytes = (non_empty as u64)
            .saturating_mul(row_width as u64)
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        TapSnapshot {
            total_rows,
            tail_start,
            row_width,
            tail_rows,
            bytes,
        }
    }

    /// Restores a previously captured [`TapSnapshot`], validating feature width before mutating
    /// and advancing conditioning lineage so the drafter re-syncs cleanly from the restored tail.
    pub(crate) fn restore_snapshot(&mut self, snapshot: &TapSnapshot) -> Result<(), EngError> {
        let expected = self.spec.total_width();
        if snapshot.row_width != expected {
            return Err(EngError::BadRequest(format!(
                "tap snapshot row width {} does not match tap spec width {expected}",
                snapshot.row_width
            )));
        }
        if snapshot.tail_start.saturating_add(snapshot.tail_rows.len()) != snapshot.total_rows {
            return Err(EngError::BadRequest(format!(
                "tap snapshot bounds mismatch: tail_start={} + tail_rows={} != total_rows={}",
                snapshot.tail_start,
                snapshot.tail_rows.len(),
                snapshot.total_rows
            )));
        }
        for row in &snapshot.tail_rows {
            if !row.is_empty() && row.len() != expected {
                return Err(EngError::BadRequest(format!(
                    "tap snapshot row has {} floats, expected {expected}",
                    row.len()
                )));
            }
        }
        self.staging.clear();
        self.staging_mask.fill(false);
        self.committed.clear();
        self.committed.reserve(snapshot.total_rows);
        for _ in 0..snapshot.tail_start {
            self.committed.push(Arc::clone(&self.empty_row));
        }
        for row in &snapshot.tail_rows {
            self.committed.push(Arc::clone(row));
        }
        self.prune_retained();
        self.bump_lineage();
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
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_taps: None,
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

    #[test]
    fn tail_retention_skips_prefix_and_prunes_old_rows_losslessly() {
        let spec = TargetTapSpec::new(vec![0, 2], 2, 4).expect("spec");
        let mut buf = FeatureTapBuffer::with_retain_tail(spec, 3);
        assert_eq!(buf.retain_tail(), Some(3));
        buf.push_skipped(4);
        assert_eq!(buf.len(), 4);
        assert!(buf.features().iter().all(|r| r.is_empty()));

        for step in 0..4usize {
            let v = step as f32 + 1.0;
            buf.begin_chunk(1);
            buf.record_tap(0, &[v, v + 0.1]).expect("tap 0");
            buf.record_tap(2, &[v + 0.2, v + 0.3]).expect("tap 2");
            buf.finish_chunk(1).expect("commit");
        }
        // Total length is 8; positions 0..5 are pruned to empty, trailing 3 (5, 6, 7) stay intact.
        assert_eq!(buf.len(), 8);
        assert!(buf.features()[..5].iter().all(|r| r.is_empty()));
        assert_eq!(&*buf.features()[5], &[2.0, 2.1, 2.2, 2.3]);
        assert_eq!(&*buf.features()[6], &[3.0, 3.1, 3.2, 3.3]);
        assert_eq!(&*buf.features()[7], &[4.0, 4.1, 4.2, 4.3]);

        // Truncate drops uncommitted tail cleanly.
        buf.truncate(7);
        assert_eq!(buf.len(), 7);
        assert_eq!(&*buf.features()[6], &[3.0, 3.1, 3.2, 3.3]);
    }

    #[test]
    fn snapshot_and_restore_preserves_trailing_window_and_continues_cleanly() {
        let spec = TargetTapSpec::new(vec![0, 2], 2, 4).expect("spec");
        let mut buf = FeatureTapBuffer::with_retain_tail(spec.clone(), 3);
        buf.push_skipped(4);
        for step in 0..4usize {
            let v = step as f32 + 1.0;
            buf.begin_chunk(1);
            buf.record_tap(0, &[v, v + 0.1]).expect("tap 0");
            buf.record_tap(2, &[v + 0.2, v + 0.3]).expect("tap 2");
            buf.finish_chunk(1).expect("commit");
        }
        let expected_bytes = (3 * 4 * std::mem::size_of::<f32>()) as u64;
        assert_eq!(buf.snapshot_bytes(), expected_bytes);
        let snap = buf.snapshot();
        assert_eq!(snap.total_rows(), 8);
        assert_eq!(snap.retained_rows(), 3);
        assert_eq!(snap.bytes(), expected_bytes);

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let lineage_before = Arc::clone(&buf.lineage);

        buf.reset();
        assert!(buf.is_empty());
        buf.restore_snapshot(&snap).expect("restore");
        assert_eq!(buf.len(), 8);
        assert!(buf.features()[..5].iter().all(|r| r.is_empty()));
        assert_eq!(&*buf.features()[5], &[2.0, 2.1, 2.2, 2.3]);
        assert_eq!(&*buf.features()[6], &[3.0, 3.1, 3.2, 3.3]);
        assert_eq!(&*buf.features()[7], &[4.0, 4.1, 4.2, 4.3]);

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        assert!(!Arc::ptr_eq(&lineage_before, &buf.lineage));

        // Subsequent delta chunks append and prune past the retained tail identically to cold.
        buf.begin_chunk(1);
        buf.record_tap(0, &[5.0, 5.1]).expect("tap 0");
        buf.record_tap(2, &[5.2, 5.3]).expect("tap 2");
        buf.finish_chunk(1).expect("commit");
        assert_eq!(buf.len(), 9);
        assert!(buf.features()[..6].iter().all(|r| r.is_empty()));
        assert_eq!(&*buf.features()[6], &[3.0, 3.1, 3.2, 3.3]);
        assert_eq!(&*buf.features()[8], &[5.0, 5.1, 5.2, 5.3]);

        // Width mismatch fails closed without mutating existing buffer contents.
        let other = TargetTapSpec::new(vec![0, 1, 2], 2, 4).expect("other spec");
        let mut wrong = FeatureTapBuffer::with_retain_tail(other, 3);
        assert!(wrong.restore_snapshot(&snap).is_err());
        assert!(wrong.is_empty());
    }
}
