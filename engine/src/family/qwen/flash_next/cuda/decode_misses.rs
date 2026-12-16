//! Decode miss counters per layer and per closed decode step for tiered Flash-Next execution.

use std::sync::{Mutex, atomic::AtomicU64, atomic::Ordering};

/// The rung's decode miss mix: one observation per layer of a decode step (the layer's
/// `NO_PLACE` count — records the layer reads through the pool; a layer with no miss is a real
/// zero), one step closed when the next position arrives. A step's observations stay `PENDING`
/// until it closes, so a step aborted by an error or a cancel is dropped whole. The decode thread
/// is the only writer; the turn boundary and reset read on the same engine thread.
pub(in super::super) struct DecodeMisses {
    layers: usize,
    /// Index = misses of one (step, layer) batch; length experts + 1.
    per_layer: Vec<AtomicU64>,
    /// Index = total misses of one closed step; length layers * experts + 1.
    per_step: Vec<AtomicU64>,
    steps: AtomicU64,
    /// The open step's per-layer misses, by layer index.
    pending: Mutex<Option<PendingStep>>,
}

struct PendingStep {
    pos: u64,
    misses: Vec<u32>,
    /// Which layers reported for this step: a discard keeps the step only when every layer did
    /// (see [`DecodeMisses::discard_open`]).
    seen: Vec<bool>,
    /// The last layer observed: the same position run again (a rollback or a retry) restarts at a
    /// layer at or before this one, which closes the first run as its own step.
    last_layer: usize,
}

impl DecodeMisses {
    pub(in super::super) fn new(layers: usize, experts: usize) -> Self {
        Self {
            layers,
            per_layer: (0..=experts).map(|_| 0u64.into()).collect(),
            per_step: (0..=layers.saturating_mul(experts))
                .map(|_| 0u64.into())
                .collect(),
            steps: 0u64.into(),
            pending: Mutex::new(None),
        }
    }

    /// One layer of the decode step at `pos`: `misses` records read through the pool. The next
    /// position closes the previous step, and so does a layer at or before the last one seen — the
    /// same position run again (a rollback, a retry) never merges into the first run.
    pub(in super::super) fn observe(&self, pos: u64, layer: usize, misses: usize) {
        let mut pending = self.pending.lock().expect("the decode miss pending");
        let restart = match pending.as_ref() {
            Some(step) => step.pos != pos || layer <= step.last_layer,
            None => false,
        };
        if restart && let Some(closed) = pending.take() {
            self.commit(&closed);
        }
        if pending.is_none() {
            *pending = Some(PendingStep {
                pos,
                misses: vec![0; self.layers],
                seen: vec![false; self.layers],
                last_layer: 0,
            });
        }
        let step = pending.as_mut().expect("a pending step just opened");
        step.misses[layer] = misses as u32;
        step.seen[layer] = true;
        step.last_layer = layer;
    }

    /// Ends an aborted step: only a step that is really half-observed drops — one whose every layer
    /// reported counts, because the cancel arrived after its last layer, not during it.
    pub(in super::super) fn discard_open(&self) {
        let mut pending = self.pending.lock().expect("the decode miss pending");
        if let Some(step) = pending.take()
            && step.seen.iter().all(|&saw| saw)
        {
            self.commit(&step);
        }
    }

    /// Zeroes everything for a device reset: the open step and the bins, so a turn that ended
    /// without another decode call (no finish line ever printed) leaves nothing for the next turn's
    /// line.
    pub(in super::super) fn reset(&self) {
        *self.pending.lock().expect("the decode miss pending") = None;
        for bin in &self.per_layer {
            bin.store(0, Ordering::Relaxed);
        }
        for bin in &self.per_step {
            bin.store(0, Ordering::Relaxed);
        }
        self.steps.store(0, Ordering::Relaxed);
    }

    /// The one-line report for the turn boundary, as a take: the open step closes into the bins,
    /// the bins format, and then the counters zero for the next turn — each turn's line reports only
    /// its own steps. `None` when decode never read through the rung.
    pub(in super::super) fn line(&self, pool_depth: usize) -> Option<String> {
        let mut pending = self.pending.lock().expect("the decode miss pending");
        if let Some(step) = pending.take() {
            self.commit(&step);
        }
        drop(pending);
        let per_layer: Vec<u64> = self
            .per_layer
            .iter()
            .map(|b| b.swap(0, Ordering::Relaxed))
            .collect();
        let per_step: Vec<u64> = self
            .per_step
            .iter()
            .map(|b| b.swap(0, Ordering::Relaxed))
            .collect();
        let steps = self.steps.swap(0, Ordering::Relaxed);
        let layer_stats = MiniStats::of(&per_layer)?;
        let step_stats = MiniStats::of(&per_step)?;
        let total_records: u64 = per_step
            .iter()
            .enumerate()
            .map(|(n, count)| n as u64 * count)
            .sum();
        let step_word = if steps == 1 { "step" } else { "steps" };
        Some(format!(
            "disk rung decode: {steps} {step_word}, misses per layer min {} / median {} / max {}, \
             per step min {} / median {} / max {}, pool depth {pool_depth}, miss records {total_records}",
            layer_stats.min,
            layer_stats.median,
            layer_stats.max,
            step_stats.min,
            step_stats.median,
            step_stats.max,
        ))
    }

    fn commit(&self, step: &PendingStep) {
        let mut total = 0usize;
        for &misses in &step.misses {
            self.per_layer[misses as usize].fetch_add(1, Ordering::Relaxed);
            total += misses as usize;
        }
        self.per_step[total].fetch_add(1, Ordering::Relaxed);
        self.steps.fetch_add(1, Ordering::Relaxed);
    }
}

/// Min, exact lower median, and max read off histogram bins.
struct MiniStats {
    min: u64,
    median: u64,
    max: u64,
}

impl MiniStats {
    fn of(bins: &[u64]) -> Option<Self> {
        let count: u64 = bins.iter().sum();
        if count == 0 {
            return None;
        }
        let min = bins.iter().enumerate().find(|&(_, &hits)| hits > 0)?.0 as u64;
        let max = bins
            .iter()
            .enumerate()
            .rev()
            .find(|&(_, &hits)| hits > 0)?
            .0 as u64;
        // The lower median: the smallest value whose cumulative count reaches half the
        // observations, exact from the bins.
        let target = count.div_ceil(2);
        let mut seen = 0u64;
        let median = bins
            .iter()
            .enumerate()
            .find(|&(_, &hits)| {
                seen += hits;
                seen >= target
            })
            .map(|(value, _)| value as u64)?;
        Some(Self { min, median, max })
    }
}

#[cfg(test)]
mod tests {
    use super::DecodeMisses;

    #[test]
    fn the_decode_miss_counter_bins_the_production_call_pattern() {
        let misses = DecodeMisses::new(3, 8);
        misses.observe(7, 0, 0);
        misses.observe(7, 1, 3);
        misses.observe(7, 2, 3);
        misses.observe(8, 0, 2);
        misses.observe(8, 1, 1);
        misses.observe(8, 2, 0);
        let line = misses.line(4).expect("the line");
        assert!(
            line.contains("2 steps, misses per layer min 0 / median 1 / max 3"),
            "{line}"
        );
        assert!(
            line.contains("per step min 3 / median 3 / max 6, pool depth 4"),
            "{line}"
        );
    }

    #[test]
    fn a_rerun_of_one_position_counts_as_two_steps() {
        let misses = DecodeMisses::new(3, 8);
        misses.observe(4, 0, 1);
        misses.observe(4, 1, 2);
        misses.observe(4, 2, 3);
        misses.observe(4, 0, 3);
        misses.observe(4, 1, 0);
        misses.observe(4, 2, 0);
        let line = misses.line(4).expect("the line");
        assert!(line.contains("2 steps"), "{line}");
        assert!(line.contains("per step min 3 / median 3 / max 6"), "{line}");
    }

    #[test]
    fn an_aborted_decode_step_drops_whole() {
        let misses = DecodeMisses::new(2, 8);
        misses.observe(1, 0, 4);
        misses.discard_open();
        misses.observe(2, 0, 2);
        misses.observe(2, 1, 2);
        let line = misses.line(4).expect("the line");
        assert!(
            line.contains("1 step, misses per layer min 2 / median 2 / max 2"),
            "{line}"
        );
        assert!(line.contains("per step min 4 / median 4 / max 4"), "{line}");
    }

    #[test]
    fn a_rung_decode_never_used_prints_no_line() {
        assert!(DecodeMisses::new(2, 8).line(4).is_none());
    }

    #[test]
    fn a_discarded_fully_observed_step_still_counts() {
        let misses = DecodeMisses::new(2, 8);
        misses.observe(1, 0, 4);
        misses.observe(1, 1, 1);
        misses.discard_open();
        let line = misses.line(4).expect("the line");
        assert!(line.contains("1 step"), "{line}");
        assert!(
            line.contains("misses per layer min 1 / median 1 / max 4"),
            "{line}"
        );
    }

    #[test]
    fn a_reset_zeroes_a_turn_that_never_printed() {
        let misses = DecodeMisses::new(2, 8);
        misses.observe(1, 0, 4);
        misses.observe(1, 1, 1);
        misses.observe(2, 0, 2);
        misses.reset();
        assert!(misses.line(4).is_none());
        misses.observe(3, 0, 1);
        misses.observe(3, 1, 1);
        let line = misses.line(4).expect("the line");
        assert!(line.contains("1 step"), "{line}");
        assert!(
            line.contains("misses per layer min 1 / median 1 / max 1"),
            "{line}"
        );
    }
}
