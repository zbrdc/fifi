//! Cost-curve-aware variable-length verification and exact multi-lane draft-row planning.
//!
//! Each speculative verification step feeds `1 + k` rows for a sequence (its pending token plus `k`
//! drafts). It commits an expected `1 + sum_{j=1..=k} reach[j - 1]` tokens. Here `reach[j]` is the
//! cumulative probability that the first `j + 1` drafts all stand. This module takes a measured
//! verification step cost curve `T(rows)` with optional graph-capture penalties for unheld row
//! layouts. It chooses:
//!
//! * single-lane adaptive draft depth `choose_depth`. It falls back to `k = 0` (plain one-row
//!   decode) for low acceptance that makes drafting slower than solo decode.
//! * multi-lane draft counts `plan_rows` and `choose_rows` via exact Dinkelbach fractional
//!   programming over dynamic programming. This globally maximizes expected committed tokens per
//!   millisecond under the window row cap and held-layout preferences.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Rolling observation capacity per bucket and estimator window.
const MEDIAN_WINDOW: usize = 16;
/// Minimum positive step cost in milliseconds to avoid division by zero.
const MIN_STEP_MS: f64 = 1e-6;
/// Relative convergence tolerance for Dinkelbach fractional iterations.
const DINKELBACH_EPS: f64 = 1e-12;
/// Maximum Dinkelbach iterations (converges in a few steps in practice).
const MAX_DINKELBACH_ITERS: usize = 64;
/// Tie-breaking tolerance for comparing objective values.
const TIE_EPS: f64 = 1e-12;

/// Fixed-capacity rolling sample window with outlier-resistant median readout.
///
/// [`Self::push_filtered`] requires two consecutive samples above `1.5×` the current median
/// before accepting a jump. Thus one-shot CUDA graph capture or JIT spikes on a newly warmed bucket
/// cannot poison the steady-state estimate. Real regime shifts still converge in two steps.
#[derive(Clone, Debug)]
struct RollingMedian {
    samples: VecDeque<f64>,
    capacity: usize,
    pending_spike: Option<f64>,
}

impl RollingMedian {
    fn new(capacity: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(capacity),
            capacity: capacity.max(1),
            pending_spike: None,
        }
    }

    fn seeded(value: f64) -> Self {
        let mut window = Self::new(MEDIAN_WINDOW);
        window.push(value);
        window
    }

    fn push(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(value);
    }

    /// Pushes `value` with two-sample confirmation for upward spikes (`> 1.5×` current median).
    /// Returns `true` after admitting `value` to the rolling window. Returns `false`
    /// after deferring it as an unconfirmed single-step outlier (e.g. first CUDA graph capture).
    fn push_filtered(&mut self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        if let Some(med) = self.median()
            && med > 0.0
            && value > 1.5 * med
        {
            if let Some(prev) = self.pending_spike.take() {
                self.push(prev);
                self.push(value);
                return true;
            }
            self.pending_spike = Some(value);
            return false;
        }
        self.pending_spike = None;
        self.push(value);
        true
    }

    fn median(&self) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            Some(sorted[mid])
        } else {
            Some(0.5 * (sorted[mid - 1] + sorted[mid]))
        }
    }
}

/// Online prediction calibration error of the verification cost model.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CalibrationError {
    pub(crate) samples: u64,
    pub(crate) mean_abs_error_ms: f64,
    pub(crate) mean_rel_error: f64,
    pub(crate) max_abs_error_ms: f64,
}

impl CalibrationError {
    fn observe(&mut self, predicted_ms: f64, observed_ms: f64) {
        if !predicted_ms.is_finite() || !observed_ms.is_finite() || observed_ms <= 0.0 {
            return;
        }
        let abs_err = (predicted_ms - observed_ms).abs();
        let rel_err = abs_err / observed_ms.max(MIN_STEP_MS);
        let n = self.samples as f64;
        self.samples += 1;
        let next_n = self.samples as f64;
        self.mean_abs_error_ms = (self.mean_abs_error_ms * n + abs_err) / next_n;
        self.mean_rel_error = (self.mean_rel_error * n + rel_err) / next_n;
        if abs_err > self.max_abs_error_ms {
            self.max_abs_error_ms = abs_err;
        }
    }
}

/// One sequence's draft offer for a verification step.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LaneOffer {
    /// Cumulative reach curve: `reach[j]` is `P(first j + 1 drafts all stand)`.
    /// Always non-increasing and bounded in `[0.0, 1.0]`.
    reach: Vec<f64>,
    /// Cost in milliseconds of producing the draft chain for `k > 0` drafts.
    pub(crate) draft_call_cost_ms: f64,
    /// With this flag set, `avail() > 0`, and room under the row cap, reserves at least one
    /// draft row.
    pub(crate) explore: bool,
}

impl LaneOffer {
    /// Builds an offer from per-position conditional acceptance probabilities `p_j`.
    pub(crate) fn from_confidences(
        confidences: &[f64],
        draft_call_cost_ms: f64,
        explore: bool,
    ) -> Self {
        let mut reach = Vec::with_capacity(confidences.len());
        let mut product = 1.0;
        for &p in confidences {
            let p = if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            product *= p;
            reach.push(product);
        }
        Self {
            reach,
            draft_call_cost_ms: sanitize_nonneg(draft_call_cost_ms),
            explore,
        }
    }

    /// Builds an offer with a geometric reach curve `r^(j + 1)` from an EMA acceptance rate `r`.
    pub(crate) fn from_ema(
        avail: usize,
        ema_accept_rate: f64,
        draft_call_cost_ms: f64,
        explore: bool,
    ) -> Self {
        let rate = if ema_accept_rate.is_finite() {
            ema_accept_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut reach = Vec::with_capacity(avail);
        let mut product = 1.0;
        for _ in 0..avail {
            product *= rate;
            reach.push(product);
        }
        Self {
            reach,
            draft_call_cost_ms: sanitize_nonneg(draft_call_cost_ms),
            explore,
        }
    }

    /// Builds an offer directly from a cumulative reach curve, clamping to a valid monotonic
    /// prefix in `[0.0, 1.0]`.
    pub(crate) fn from_reach(mut reach: Vec<f64>, draft_call_cost_ms: f64, explore: bool) -> Self {
        let mut bound = 1.0;
        for prob in &mut reach {
            let clamped = if prob.is_finite() {
                prob.clamp(0.0, bound)
            } else {
                0.0
            };
            *prob = clamped;
            bound = clamped;
        }
        Self {
            reach,
            draft_call_cost_ms: sanitize_nonneg(draft_call_cost_ms),
            explore,
        }
    }

    /// Available drafts for this lane.
    pub(crate) fn avail(&self) -> usize {
        self.reach.len()
    }

    /// Cumulative reach curve `reach[j] = P(first j + 1 drafts all stand)`.
    pub(crate) fn reach(&self) -> &[f64] {
        &self.reach
    }

    /// Expected committed tokens `E[accepted_tokens + 1]` for verifying `k` drafts.
    pub(crate) fn expected_tokens(&self, k: usize) -> f64 {
        1.0 + self.reach.iter().take(k).sum::<f64>()
    }

    /// Draft-chain call cost paid for selecting `k` drafts (`0.0` for plain solo decode).
    pub(crate) fn draft_cost(&self, k: usize) -> f64 {
        if k == 0 { 0.0 } else { self.draft_call_cost_ms }
    }

    /// True for a non-increasing reach curve bounded in `[0.0, 1.0]`.
    pub(crate) fn has_monotonic_prefix(&self) -> bool {
        let mut prev = 1.0;
        for &p in &self.reach {
            if !p.is_finite() || p < 0.0 || p > prev {
                return false;
            }
            prev = p;
        }
        true
    }
}

/// Result of single-lane adaptive depth selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DepthChoice {
    /// Draft count `k` (`0` means plain one-row decode).
    pub(crate) drafts: usize,
    /// Total rows fed to the target (`1 + drafts`).
    pub(crate) rows: usize,
    /// Expected committed tokens `E[accepted_tokens + 1]`.
    pub(crate) expected_tokens: f64,
    /// Predicted total step latency in milliseconds (verify + draft + any capture penalty).
    pub(crate) predicted_ms: f64,
    /// Expected throughput in committed tokens per millisecond.
    pub(crate) tokens_per_ms: f64,
}

/// Result of multi-lane exact row planning.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RowPlan {
    /// Selected draft count `k_i` for each lane.
    pub(crate) drafts: Vec<usize>,
    /// Total rows across all lanes (`sum_i (1 + k_i)`).
    pub(crate) total_rows: usize,
    /// Sum of expected committed tokens across all lanes.
    pub(crate) expected_tokens: f64,
    /// Predicted total step latency in milliseconds.
    pub(crate) predicted_ms: f64,
    /// Objective value `expected_tokens / predicted_ms`.
    pub(crate) tokens_per_ms: f64,
    /// True for a `total_rows` matching a held layout (zero capture penalty).
    pub(crate) used_held_layout: bool,
}

/// Execution mode of a target verification step, separating one-time CUDA Graph capture and eager
/// warmup from steady-state CUDA Graph replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum VerifyStepKind {
    /// Non-graphed eager execution (first warm step before capture, or eager fallback).
    EagerWarm,
    /// First-time CUDA Graph capture + launch for a newly seen layout.
    Capture,
    /// Steady-state CUDA Graph replay (or non-CUDA steady-state backend step).
    #[default]
    Replay,
}

/// Measured verification step cost curve with online median estimators and graph-capture penalty.
#[derive(Clone, Debug)]
pub(crate) struct VerifyCostModel {
    /// Steady-state (replayed) measured forward step times keyed by total row count.
    buckets: BTreeMap<usize, RollingMedian>,
    /// Eager warmup / fallback forward step times used only for row counts without replay data.
    eager_buckets: BTreeMap<usize, RollingMedian>,
    /// Prior single-row forward latency in milliseconds before observing row bucket 1.
    prior_base_ms: f64,
    /// Prior marginal forward slope in milliseconds per extra row.
    prior_slope_ms_per_row: f64,
    /// Online rolling median of observed steady-state marginal forward slopes `(t(r) - t(1)) / (r - 1)`.
    slope_window: RollingMedian,
    /// Online rolling median of eager marginal forward slopes used before replay data exists.
    eager_slope_window: RollingMedian,
    /// Prior sampler overhead in milliseconds per verification step.
    prior_sampler_ms: f64,
    /// Online rolling median of observed sampler overhead.
    sampler_window: RollingMedian,
    /// Configured one-shot or amortized penalty in milliseconds for launching an unheld graph layout.
    capture_ms: f64,
    /// Online rolling median of measured incremental capture overhead (`capture_ms - steady_ms`).
    capture_overhead_window: RollingMedian,
    /// Total observed graph capture events and cumulative capture wall time in milliseconds.
    capture_count: u64,
    capture_total_ms: f64,
    /// Total row counts that already have a captured graph layout.
    held_layouts: BTreeSet<usize>,
    /// Running prediction calibration error against measured step latencies.
    calibration: CalibrationError,
}

impl VerifyCostModel {
    /// Creates a cost model from prior single-row latency, per-row slope, and sampler overhead.
    pub(crate) fn new(base_step_ms: f64, slope_ms_per_row: f64, sampler_overhead_ms: f64) -> Self {
        let base = sanitize_positive(base_step_ms, 1.0);
        let slope = sanitize_nonneg(slope_ms_per_row);
        let sampler = sanitize_nonneg(sampler_overhead_ms);
        Self {
            buckets: BTreeMap::new(),
            eager_buckets: BTreeMap::new(),
            prior_base_ms: base,
            prior_slope_ms_per_row: slope,
            slope_window: RollingMedian::new(MEDIAN_WINDOW),
            eager_slope_window: RollingMedian::new(MEDIAN_WINDOW),
            prior_sampler_ms: sampler,
            sampler_window: RollingMedian::new(MEDIAN_WINDOW),
            capture_ms: 0.0,
            capture_overhead_window: RollingMedian::new(MEDIAN_WINDOW),
            capture_count: 0,
            capture_total_ms: 0.0,
            held_layouts: BTreeSet::new(),
            calibration: CalibrationError::default(),
        }
    }

    /// Creates a cost model seeded with measured `(rows, forward_ms)` bucket baselines.
    pub(crate) fn with_buckets(
        buckets: impl IntoIterator<Item = (usize, f64)>,
        slope_ms_per_row: f64,
        sampler_overhead_ms: f64,
    ) -> Self {
        let mut map = BTreeMap::new();
        for (rows, ms) in buckets {
            if rows > 0 && ms.is_finite() && ms > 0.0 {
                map.insert(rows, RollingMedian::seeded(ms));
            }
        }
        let base = map
            .get(&1)
            .and_then(RollingMedian::median)
            .unwrap_or_else(|| {
                map.iter()
                    .next()
                    .and_then(|(&r, w)| w.median().map(|m| (m / r as f64).max(MIN_STEP_MS)))
                    .unwrap_or(1.0)
            });
        let mut model = Self::new(base, slope_ms_per_row, sampler_overhead_ms);
        model.buckets = map;
        model
    }

    /// Configures the graph-capture penalty in milliseconds for unheld row layouts.
    pub(crate) fn with_capture_penalty_ms(mut self, capture_ms: f64) -> Self {
        self.capture_ms = sanitize_nonneg(capture_ms);
        self
    }

    /// Updates the graph-capture penalty in milliseconds for unheld layouts.
    pub(crate) fn set_capture_penalty_ms(&mut self, capture_ms: f64) {
        self.capture_ms = sanitize_nonneg(capture_ms);
    }

    /// Current graph-capture penalty in milliseconds for unheld layouts.
    pub(crate) fn capture_penalty_ms(&self) -> f64 {
        self.capture_ms
    }

    /// Marks `rows` as a held (already captured) graph layout.
    pub(crate) fn mark_layout_held(&mut self, rows: usize) {
        if rows > 0 {
            self.held_layouts.insert(rows);
        }
    }

    /// True for `rows` with at least one measured forward step observation (replay
    /// or eager fallback).
    pub(crate) fn has_bucket(&self, rows: usize) -> bool {
        self.buckets.contains_key(&rows) || self.eager_buckets.contains_key(&rows)
    }

    /// True for `rows` with at least one steady-state replayed forward observation.
    pub(crate) fn has_replay_bucket(&self, rows: usize) -> bool {
        self.buckets.contains_key(&rows)
    }

    /// Number of observed CUDA Graph capture events.
    pub(crate) fn capture_count(&self) -> u64 {
        self.capture_count
    }

    /// Cumulative wall-clock time spent in CUDA Graph capture steps in milliseconds.
    pub(crate) fn capture_total_ms(&self) -> f64 {
        self.capture_total_ms
    }

    /// Effective one-shot capture overhead in milliseconds. Uses the explicit configured penalty,
    /// or the online median of observed incremental capture overhead with no penalty set.
    pub(crate) fn effective_capture_overhead_ms(&self) -> f64 {
        if self.capture_ms > 0.0 {
            self.capture_ms
        } else {
            self.capture_overhead_window.median().unwrap_or(0.0)
        }
    }

    /// True for `rows` in the tracked held-layout set.
    pub(crate) fn is_layout_held(&self, rows: usize) -> bool {
        self.held_layouts.contains(&rows)
    }

    /// Tracked held row layouts in ascending order.
    pub(crate) fn held_layouts(&self) -> Vec<usize> {
        self.held_layouts.iter().copied().collect()
    }

    /// Records one measured forward step time classified by execution mode:
    ///
    /// - [`VerifyStepKind::Replay`] updates steady-state replay buckets and marks `rows` held,
    ///   superseding any earlier eager warmup fallback for `rows`.
    /// - [`VerifyStepKind::Capture`] records capture overhead separately and marks `rows` held
    ///   without contaminating steady-state replay buckets or the slope estimator.
    /// - [`VerifyStepKind::EagerWarm`] updates an isolated eager fallback bucket only for `rows`
    ///   with no steady-state replay observations yet.
    pub(crate) fn record_step_kind(&mut self, rows: usize, forward_ms: f64, kind: VerifyStepKind) {
        if rows == 0 || !forward_ms.is_finite() || forward_ms <= 0.0 {
            return;
        }
        match kind {
            VerifyStepKind::Replay => {
                self.held_layouts.insert(rows);
                self.eager_buckets.remove(&rows);
                self.record_step(rows, forward_ms);
            }
            VerifyStepKind::Capture => {
                self.held_layouts.insert(rows);
                self.capture_count = self.capture_count.saturating_add(1);
                self.capture_total_ms += forward_ms;
                let steady_est = self.forward_ms(rows);
                let overhead = (forward_ms - steady_est).max(0.0);
                self.capture_overhead_window.push(overhead);
            }
            VerifyStepKind::EagerWarm => {
                if self.buckets.contains_key(&rows) {
                    return;
                }
                let admitted = self
                    .eager_buckets
                    .entry(rows)
                    .or_insert_with(|| RollingMedian::new(MEDIAN_WINDOW))
                    .push_filtered(forward_ms);
                if !admitted {
                    return;
                }
                if rows > 1 {
                    let base = self.base_forward_ms();
                    let slope = ((forward_ms - base) / (rows - 1) as f64).max(0.0);
                    self.eager_slope_window.push(slope);
                } else if let Some((&other_rows, other_window)) =
                    self.eager_buckets.range(2..).next()
                    && let Some(other_ms) = other_window.median()
                {
                    let slope = ((other_ms - forward_ms) / (other_rows - 1) as f64).max(0.0);
                    self.eager_slope_window.push(slope);
                }
            }
        }
    }

    /// Records one measured steady-state forward step time for `rows` total rows.
    ///
    /// Updates the calibration error tracker against the pre-update prediction, then updates the
    /// per-bucket rolling median and the online median forward-slope estimator.
    pub(crate) fn record_step(&mut self, rows: usize, forward_ms: f64) {
        if rows == 0 || !forward_ms.is_finite() || forward_ms <= 0.0 {
            return;
        }
        let predicted = self.forward_ms(rows);
        self.calibration.observe(predicted, forward_ms);

        let admitted = self
            .buckets
            .entry(rows)
            .or_insert_with(|| RollingMedian::new(MEDIAN_WINDOW))
            .push_filtered(forward_ms);
        if !admitted {
            return;
        }

        if rows > 1 {
            let base = self.base_forward_ms();
            let slope = ((forward_ms - base) / (rows - 1) as f64).max(0.0);
            self.slope_window.push(slope);
        } else if let Some((&other_rows, other_window)) = self.buckets.range(2..).next()
            && let Some(other_ms) = other_window.median()
        {
            let slope = ((other_ms - forward_ms) / (other_rows - 1) as f64).max(0.0);
            self.slope_window.push(slope);
        }
    }

    /// Records one measured sampler overhead observation in milliseconds.
    pub(crate) fn record_sampler_overhead(&mut self, overhead_ms: f64) {
        if overhead_ms.is_finite() && overhead_ms >= 0.0 {
            self.sampler_window.push(overhead_ms);
        }
    }

    /// Current online median forward slope in milliseconds per extra row.
    pub(crate) fn slope_ms_per_row(&self) -> f64 {
        self.slope_window
            .median()
            .or_else(|| self.eager_slope_window.median())
            .unwrap_or(self.prior_slope_ms_per_row)
    }

    /// Current online median sampler overhead in milliseconds.
    pub(crate) fn sampler_overhead_ms(&self) -> f64 {
        self.sampler_window
            .median()
            .unwrap_or(self.prior_sampler_ms)
    }

    /// Online prediction calibration error statistics.
    pub(crate) fn calibration_error(&self) -> CalibrationError {
        self.calibration
    }

    fn base_forward_ms(&self) -> f64 {
        self.buckets
            .get(&1)
            .and_then(RollingMedian::median)
            .or_else(|| self.eager_buckets.get(&1).and_then(RollingMedian::median))
            .unwrap_or(self.prior_base_ms)
    }

    fn bucket_median(&self, rows: usize) -> Option<f64> {
        self.buckets
            .get(&rows)
            .and_then(RollingMedian::median)
            .or_else(|| {
                self.eager_buckets
                    .get(&rows)
                    .and_then(RollingMedian::median)
            })
    }

    fn nearest_lower(&self, rows: usize) -> Option<(usize, f64)> {
        let replay = self
            .buckets
            .range(..rows)
            .next_back()
            .and_then(|(&r, w)| w.median().map(|m| (r, m)));
        let eager = self
            .eager_buckets
            .range(..rows)
            .next_back()
            .and_then(|(&r, w)| w.median().map(|m| (r, m)));
        match (replay, eager) {
            (Some(a), Some(b)) => Some(if a.0 >= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn nearest_upper(&self, rows: usize) -> Option<(usize, f64)> {
        let replay = self
            .buckets
            .range((rows + 1)..)
            .next()
            .and_then(|(&r, w)| w.median().map(|m| (r, m)));
        let eager = self
            .eager_buckets
            .range((rows + 1)..)
            .next()
            .and_then(|(&r, w)| w.median().map(|m| (r, m)));
        match (replay, eager) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Predicted forward latency `T_fwd(rows)` in milliseconds (excluding sampler and capture).
    pub(crate) fn forward_ms(&self, rows: usize) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        if let Some(exact) = self.bucket_median(rows) {
            return exact.max(MIN_STEP_MS);
        }
        let lower = self.nearest_lower(rows);
        let upper = self.nearest_upper(rows);
        let slope = self.slope_ms_per_row();
        let ms = match (lower, upper) {
            (Some((r0, t0)), Some((r1, t1))) => {
                let frac = (rows - r0) as f64 / (r1 - r0) as f64;
                t0 + frac * (t1 - t0)
            }
            (Some((r0, t0)), None) => t0 + slope * (rows - r0) as f64,
            (None, Some((r1, t1))) => {
                let base = self.base_forward_ms();
                if rows == 1 {
                    base
                } else if r1 > 1 {
                    let frac = (rows - 1) as f64 / (r1 - 1) as f64;
                    base + frac * (t1 - base)
                } else {
                    t1
                }
            }
            (None, None) => self.prior_base_ms + slope * (rows - 1) as f64,
        };
        ms.max(MIN_STEP_MS)
    }

    /// Predicted verification step cost `T(rows)` in milliseconds, including sampler overhead
    /// and the graph-capture penalty for `!held_layout`.
    pub(crate) fn step_cost_ms(&self, rows: usize, held_layout: bool) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        let base = self.forward_ms(rows) + self.sampler_overhead_ms();
        let penalty = if held_layout { 0.0 } else { self.capture_ms };
        (base + penalty).max(MIN_STEP_MS)
    }

    /// Chooses single-lane adaptive draft depth `k in 0..=offer.avail().min(max_drafts)`
    /// maximizing steady-state `E[accepted_tokens + 1] / (T(1 + k) + draft_cost(k))`.
    ///
    /// Automatically returns `k = 0` (plain 1-row step) for low acceptance that makes drafting
    /// slower than solo decode. With `offer.explore` set and `avail.min(max_drafts) >= 1`, probes
    /// with at least `k = 1`.
    pub(crate) fn choose_depth(&self, offer: &LaneOffer, max_drafts: usize) -> DepthChoice {
        self.choose_depth_for_horizon(offer, max_drafts, usize::MAX)
    }

    /// Like [`Self::choose_depth`], also amortizing one-time graph capture overhead over
    /// `remaining_tokens` for unheld row layouts to evaluate short requests.
    pub(crate) fn choose_depth_for_horizon(
        &self,
        offer: &LaneOffer,
        max_drafts: usize,
        remaining_tokens: usize,
    ) -> DepthChoice {
        let cap = offer.avail().min(max_drafts);
        let min_k = usize::from(offer.explore && cap >= 1);
        let capture_overhead = self.effective_capture_overhead_ms();
        let mut best: Option<DepthChoice> = None;
        for k in min_k..=cap {
            let rows = 1 + k;
            let expected_tokens = offer.expected_tokens(k);
            let amortized_capture = if remaining_tokens < usize::MAX
                && capture_overhead > 0.0
                && !self.is_layout_held(rows)
            {
                let est_steps = (remaining_tokens as f64 / expected_tokens.max(1.0)).max(1.0);
                capture_overhead / est_steps
            } else {
                0.0
            };
            let predicted_ms =
                self.step_cost_ms(rows, true) + offer.draft_cost(k) + amortized_capture;
            let tokens_per_ms = expected_tokens / predicted_ms;
            let candidate = DepthChoice {
                drafts: k,
                rows,
                expected_tokens,
                predicted_ms,
                tokens_per_ms,
            };
            let better = match best {
                None => true,
                Some(prev) => candidate.tokens_per_ms > prev.tokens_per_ms + TIE_EPS,
            };
            if better {
                best = Some(candidate);
            }
        }
        best.unwrap_or(DepthChoice {
            drafts: 0,
            rows: 1,
            expected_tokens: 1.0,
            predicted_ms: self.step_cost_ms(1, true),
            tokens_per_ms: 1.0 / self.step_cost_ms(1, true),
        })
    }

    /// Exact multi-lane draft-row planner using Dinkelbach fractional programming over dynamic
    /// programming against the steady-state cost curve `T(rows)`.
    pub(crate) fn plan_rows(&self, lanes: &[LaneOffer], row_cap: usize) -> RowPlan {
        self.solve_dinkelbach(lanes, row_cap, |_| true)
    }

    /// Exact multi-lane draft-row planner selecting among held (zero capture penalty) and unheld
    /// (penalized by `capture_ms`) row layouts, preferring held layouts on ties.
    pub(crate) fn choose_rows(
        &self,
        lanes: &[LaneOffer],
        row_cap: usize,
        held_layouts: &[usize],
    ) -> RowPlan {
        self.solve_dinkelbach(lanes, row_cap, |rows| held_layouts.contains(&rows))
    }

    fn solve_dinkelbach(
        &self,
        lanes: &[LaneOffer],
        row_cap: usize,
        is_held: impl Fn(usize) -> bool,
    ) -> RowPlan {
        let n = lanes.len();
        if n == 0 {
            return RowPlan {
                drafts: Vec::new(),
                total_rows: 0,
                expected_tokens: 0.0,
                predicted_ms: 0.0,
                tokens_per_ms: 0.0,
                used_held_layout: true,
            };
        }
        if row_cap < n {
            let total_rows = n;
            let held = is_held(total_rows);
            let expected_tokens = n as f64;
            let predicted_ms = self.step_cost_ms(total_rows, held);
            return RowPlan {
                drafts: vec![0; n],
                total_rows,
                expected_tokens,
                predicted_ms,
                tokens_per_ms: expected_tokens / predicted_ms,
                used_held_layout: held,
            };
        }

        // Honor explore bits while remaining feasible under `row_cap`.
        let mut extra_budget = row_cap - n;
        let mut min_ks = vec![0usize; n];
        for (i, lane) in lanes.iter().enumerate() {
            if lane.explore && lane.avail() > 0 && extra_budget > 0 {
                min_ks[i] = 1;
                extra_budget -= 1;
            }
        }

        // Seed lambda from the minimum-row feasible plan.
        let mut best_plan = self.evaluate_plan(lanes, min_ks.clone(), &is_held);
        let mut lambda = best_plan.tokens_per_ms;

        for _ in 0..MAX_DINKELBACH_ITERS {
            let Some((drafts, total_rows, _obj)) =
                self.dp_for_lambda(lanes, &min_ks, row_cap, lambda, &is_held)
            else {
                break;
            };
            let plan = self.evaluate_plan(lanes, drafts, &is_held);
            let residual = plan.expected_tokens - lambda * plan.predicted_ms;
            let better_ratio = plan.tokens_per_ms > best_plan.tokens_per_ms + TIE_EPS;
            let tie_better = (plan.tokens_per_ms - best_plan.tokens_per_ms).abs() <= TIE_EPS
                && prefer_layout(
                    plan.used_held_layout,
                    plan.total_rows,
                    best_plan.used_held_layout,
                    best_plan.total_rows,
                );
            if better_ratio || tie_better {
                best_plan = plan.clone();
            }
            if residual <= DINKELBACH_EPS * plan.predicted_ms {
                break;
            }
            if plan.tokens_per_ms <= lambda + DINKELBACH_EPS {
                break;
            }
            lambda = plan.tokens_per_ms;
            let _ = total_rows;
        }
        best_plan
    }

    fn evaluate_plan(
        &self,
        lanes: &[LaneOffer],
        drafts: Vec<usize>,
        is_held: &impl Fn(usize) -> bool,
    ) -> RowPlan {
        let mut total_rows = 0usize;
        let mut expected_tokens = 0.0;
        let mut draft_ms = 0.0;
        for (lane, &k) in lanes.iter().zip(&drafts) {
            total_rows += 1 + k;
            expected_tokens += lane.expected_tokens(k);
            draft_ms += lane.draft_cost(k);
        }
        let held = is_held(total_rows);
        let predicted_ms = self.step_cost_ms(total_rows, held) + draft_ms;
        RowPlan {
            drafts,
            total_rows,
            expected_tokens,
            predicted_ms,
            tokens_per_ms: expected_tokens / predicted_ms,
            used_held_layout: held,
        }
    }

    /// Exact DP maximizing `sum_i (E_i(k_i) - lambda * draft_cost_i(k_i)) - lambda * T(sum(1 + k_i))`.
    fn dp_for_lambda(
        &self,
        lanes: &[LaneOffer],
        min_ks: &[usize],
        row_cap: usize,
        lambda: f64,
        is_held: &impl Fn(usize) -> bool,
    ) -> Option<(Vec<usize>, usize, f64)> {
        let n = lanes.len();
        let width = row_cap + 1;
        let mut prev = vec![f64::NEG_INFINITY; width];
        prev[0] = 0.0;
        let mut choices = vec![vec![0usize; width]; n];

        for (i, lane) in lanes.iter().enumerate() {
            let mut next = vec![f64::NEG_INFINITY; width];
            let min_k = min_ks[i];
            let max_k = lane.avail().min(row_cap.saturating_sub(1));
            for r in 1..=row_cap {
                let mut best_val = f64::NEG_INFINITY;
                let mut best_k = min_k;
                for k in min_k..=max_k {
                    let cost_rows = 1 + k;
                    if cost_rows > r {
                        break;
                    }
                    let prior = prev[r - cost_rows];
                    if !prior.is_finite() {
                        continue;
                    }
                    let gain = lane.expected_tokens(k) - lambda * lane.draft_cost(k);
                    let cand = prior + gain;
                    if cand > best_val + TIE_EPS {
                        best_val = cand;
                        best_k = k;
                    }
                }
                if best_val.is_finite() {
                    next[r] = best_val;
                    choices[i][r] = best_k;
                }
            }
            prev = next;
        }

        let mut best_r: Option<usize> = None;
        let mut best_obj = f64::NEG_INFINITY;
        let mut best_held = false;
        for (r, &dp_val) in prev.iter().enumerate().take(row_cap + 1).skip(n) {
            if !dp_val.is_finite() {
                continue;
            }
            let held = is_held(r);
            let obj = dp_val - lambda * self.step_cost_ms(r, held);
            let take = match best_r {
                None => true,
                Some(prev_r) => {
                    if obj > best_obj + TIE_EPS {
                        true
                    } else if (obj - best_obj).abs() <= TIE_EPS {
                        prefer_layout(held, r, best_held, prev_r)
                    } else {
                        false
                    }
                }
            };
            if take {
                best_r = Some(r);
                best_obj = obj;
                best_held = held;
            }
        }

        let total_rows = best_r?;
        let mut drafts = vec![0usize; n];
        let mut rem = total_rows;
        for i in (0..n).rev() {
            let k = choices[i][rem];
            drafts[i] = k;
            rem -= 1 + k;
        }
        debug_assert_eq!(rem, 0);
        Some((drafts, total_rows, best_obj))
    }
}

fn prefer_layout(cand_held: bool, cand_rows: usize, best_held: bool, best_rows: usize) -> bool {
    match (cand_held, best_held) {
        (true, false) => true,
        (false, true) => false,
        _ => cand_rows < best_rows,
    }
}

fn sanitize_nonneg(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn sanitize_positive(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exhaustive brute-force enumerator over all feasible multi-lane draft tuples.
    fn brute_force_best(
        model: &VerifyCostModel,
        lanes: &[LaneOffer],
        row_cap: usize,
        held_layouts: Option<&[usize]>,
    ) -> RowPlan {
        let n = lanes.len();
        let mut extra = row_cap.saturating_sub(n);
        let mut min_ks = vec![0usize; n];
        for (i, lane) in lanes.iter().enumerate() {
            if lane.explore && lane.avail() > 0 && extra > 0 {
                min_ks[i] = 1;
                extra -= 1;
            }
        }
        let mut current = vec![0usize; n];
        let mut best: Option<RowPlan> = None;

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            idx: usize,
            used_rows: usize,
            row_cap: usize,
            model: &VerifyCostModel,
            lanes: &[LaneOffer],
            min_ks: &[usize],
            held_layouts: Option<&[usize]>,
            current: &mut [usize],
            best: &mut Option<RowPlan>,
        ) {
            if idx == lanes.len() {
                let mut expected_tokens = 0.0;
                let mut draft_ms = 0.0;
                for (lane, &k) in lanes.iter().zip(current.iter()) {
                    expected_tokens += lane.expected_tokens(k);
                    draft_ms += lane.draft_cost(k);
                }
                let held = held_layouts.is_none_or(|list| list.contains(&used_rows));
                let predicted_ms = model.step_cost_ms(used_rows, held) + draft_ms;
                let tokens_per_ms = expected_tokens / predicted_ms;
                let cand = RowPlan {
                    drafts: current.to_vec(),
                    total_rows: used_rows,
                    expected_tokens,
                    predicted_ms,
                    tokens_per_ms,
                    used_held_layout: held,
                };
                let replace = match best {
                    None => true,
                    Some(prev) => {
                        if cand.tokens_per_ms > prev.tokens_per_ms + TIE_EPS {
                            true
                        } else if (cand.tokens_per_ms - prev.tokens_per_ms).abs() <= TIE_EPS {
                            prefer_layout(
                                cand.used_held_layout,
                                cand.total_rows,
                                prev.used_held_layout,
                                prev.total_rows,
                            )
                        } else {
                            false
                        }
                    }
                };
                if replace {
                    *best = Some(cand);
                }
                return;
            }
            let remaining_lanes = lanes.len() - idx - 1;
            let max_for_lane = lanes[idx]
                .avail()
                .min(row_cap.saturating_sub(used_rows + remaining_lanes + 1));
            for k in min_ks[idx]..=max_for_lane {
                current[idx] = k;
                dfs(
                    idx + 1,
                    used_rows + 1 + k,
                    row_cap,
                    model,
                    lanes,
                    min_ks,
                    held_layouts,
                    current,
                    best,
                );
            }
        }

        dfs(
            0,
            0,
            row_cap,
            model,
            lanes,
            &min_ks,
            held_layouts,
            &mut current,
            &mut best,
        );
        best.expect("feasible plan exists")
    }

    #[test]
    fn plan_rows_matches_brute_force_global_optimum_on_nonconvex_curves() {
        // Non-convex bucketed cost curve with jumps at tile boundaries (rows 4 and 8).
        let model = VerifyCostModel::with_buckets(
            [
                (1, 10.0),
                (2, 10.4),
                (4, 11.2),
                (5, 14.5),
                (8, 16.0),
                (9, 22.0),
            ],
            1.8,
            0.35,
        );
        let lanes = vec![
            LaneOffer::from_confidences(&[0.92, 0.85, 0.70, 0.45, 0.20], 0.4, false),
            LaneOffer::from_ema(4, 0.65, 0.3, false),
            LaneOffer::from_confidences(&[0.30, 0.10, 0.05], 0.5, false),
            LaneOffer::from_ema(3, 0.88, 0.2, false),
        ];

        for row_cap in 4..=14 {
            let plan = model.plan_rows(&lanes, row_cap);
            let brute = brute_force_best(&model, &lanes, row_cap, None);
            assert!(
                (plan.tokens_per_ms - brute.tokens_per_ms).abs() < 1e-9,
                "row_cap={row_cap}: planner={plan:?} brute={brute:?}"
            );
            assert_eq!(plan.total_rows, brute.total_rows, "row_cap={row_cap}");
        }
    }

    #[test]
    fn choose_rows_matches_brute_force_with_capture_penalties_and_explore() {
        let model = VerifyCostModel::with_buckets(
            [(1, 8.0), (2, 8.5), (4, 9.6), (6, 11.5), (8, 14.0)],
            1.2,
            0.2,
        )
        .with_capture_penalty_ms(2.5);
        let lanes = vec![
            LaneOffer::from_confidences(&[0.95, 0.90, 0.80, 0.50], 0.3, false),
            LaneOffer::from_ema(4, 0.15, 0.2, true), // explore lane forced to k >= 1
            LaneOffer::from_ema(3, 0.75, 0.25, false),
        ];
        let held = [4, 6, 8];

        for row_cap in 4..=12 {
            let plan = model.choose_rows(&lanes, row_cap, &held);
            let brute = brute_force_best(&model, &lanes, row_cap, Some(&held));
            assert!(
                (plan.tokens_per_ms - brute.tokens_per_ms).abs() < 1e-9,
                "row_cap={row_cap}: planner={plan:?} brute={brute:?}"
            );
            assert_eq!(plan.used_held_layout, brute.used_held_layout);
            assert!(
                plan.drafts[1] >= 1,
                "explore bit must reserve at least one draft when row_cap allows"
            );
        }
    }

    #[test]
    fn single_lane_low_acceptance_falls_back_to_solo_decode() {
        let model = VerifyCostModel::new(10.0, 2.0, 0.2);
        // With 10ms base and 2ms/row slope, k=1 takes 12.2ms vs 10.2ms (+19.6% latency),
        // so acceptance < 0.196 is slower than solo decode.
        let weak = LaneOffer::from_ema(6, 0.10, 0.5, false);
        let choice = model.choose_depth(&weak, 6);
        assert_eq!(choice.drafts, 0);
        assert_eq!(choice.rows, 1);

        // High acceptance chooses multiple drafts and matches 1-lane plan_rows.
        let strong = LaneOffer::from_confidences(&[0.95, 0.90, 0.85, 0.30, 0.05], 0.3, false);
        let depth = model.choose_depth(&strong, 5);
        let plan = model.plan_rows(&[strong], 6);
        assert!(depth.drafts >= 2, "{depth:?}");
        assert_eq!(depth.drafts, plan.drafts[0]);
        assert!((depth.tokens_per_ms - plan.tokens_per_ms).abs() < 1e-12);
    }

    #[test]
    fn held_layout_is_preferred_when_capture_cost_exceeds_marginal_gain() {
        let base_model = VerifyCostModel::with_buckets([(1, 10.0), (2, 10.3), (5, 12.0)], 0.6, 0.2);
        let lanes = vec![LaneOffer::from_confidences(
            &[0.85, 0.60, 0.50, 0.45],
            0.2,
            false,
        )];

        // Steady state prefers deeper unheld layout (5 rows).
        let steady = base_model.plan_rows(&lanes, 5);
        assert!(steady.total_rows > 2, "{steady:?}");

        // Large capture penalty forces choosing the held 2-row layout.
        let penalized = base_model.clone().with_capture_penalty_ms(8.0);
        let chosen = penalized.choose_rows(&lanes, 5, &[2]);
        assert_eq!(chosen.total_rows, 2);
        assert!(chosen.used_held_layout);

        // Small capture penalty allows paying to capture the faster deeper layout.
        let cheap_capture = base_model.with_capture_penalty_ms(0.05);
        let chosen_unheld = cheap_capture.choose_rows(&lanes, 5, &[2]);
        assert!(chosen_unheld.total_rows > 2, "{chosen_unheld:?}");
        assert!(!chosen_unheld.used_held_layout);
    }

    #[test]
    fn monotonic_prefix_and_online_calibration_tracking() {
        let clamped = LaneOffer::from_reach(vec![0.8, 0.95, 0.5, -0.2, f64::NAN], 0.1, false);
        assert!(clamped.has_monotonic_prefix());
        assert_eq!(clamped.reach(), &[0.8, 0.8, 0.5, 0.0, 0.0]);
        assert!((clamped.expected_tokens(0) - 1.0).abs() < 1e-12);
        assert!((clamped.expected_tokens(2) - 2.6).abs() < 1e-12);
        assert!((clamped.expected_tokens(5) - 3.1).abs() < 1e-12);

        // Online median estimators resist isolated latency spikes and track calibration error.
        let mut model = VerifyCostModel::new(10.0, 2.0, 0.5);
        model.mark_layout_held(1);
        model.mark_layout_held(4);
        assert!(model.is_layout_held(4));
        assert_eq!(model.held_layouts(), vec![1, 4]);

        for _ in 0..8 {
            model.record_step(1, 10.0);
            model.record_step(4, 13.0); // true slope = 1.0 ms/row
            model.record_sampler_overhead(0.25);
        }
        // Inject one huge outlier spike in both forward time and sampler overhead.
        model.record_step(4, 99.0);
        model.record_sampler_overhead(15.0);

        assert!(
            (model.slope_ms_per_row() - 1.0).abs() < 1e-9,
            "median slope must ignore outlier: {}",
            model.slope_ms_per_row()
        );
        assert!(
            (model.sampler_overhead_ms() - 0.25).abs() < 1e-9,
            "median sampler overhead must ignore outlier: {}",
            model.sampler_overhead_ms()
        );
        assert!(
            (model.forward_ms(4) - 13.0).abs() < 1e-9,
            "bucket median must ignore outlier"
        );
        let cal = model.calibration_error();
        assert_eq!(cal.samples, 17);
        assert!(cal.mean_abs_error_ms > 0.0);
        assert!(cal.max_abs_error_ms >= 80.0);
    }

    #[test]
    fn capture_spike_on_second_sample_does_not_poison_bucket_or_slope() {
        let mut model = VerifyCostModel::new(10.0, 0.35, 0.0);
        model.record_step(1, 16.0);
        // Sample 1 (warm eager) + sample 2 (CUDA graph capture spike) + sample 3 (graphed replay).
        model.record_step(4, 30.0);
        model.record_step(4, 68.0);
        assert!(
            (model.forward_ms(4) - 30.0).abs() < 1e-9,
            "single capture spike must not distort bucket: {}",
            model.forward_ms(4)
        );
        assert!(
            (model.slope_ms_per_row() - (14.0 / 3.0)).abs() < 1e-9,
            "single capture spike must not distort slope: {}",
            model.slope_ms_per_row()
        );
        model.record_step(4, 28.0);
        assert!(
            (model.forward_ms(4) - 29.0).abs() < 1e-9,
            "follow-up steady sample averages cleanly with warm sample: {}",
            model.forward_ms(4)
        );
        // A genuine permanent shift (two consecutive high samples) is admitted.
        model.record_step(4, 55.0);
        model.record_step(4, 57.0);
        assert!(
            model.forward_ms(4) > 40.0,
            "confirmed regime shift must be admitted: {}",
            model.forward_ms(4)
        );
        // A genuine latency decrease is admitted immediately without waiting for confirmation.
        let before_drop = model.forward_ms(4);
        model.record_step(4, 20.0);
        assert!(
            model.forward_ms(4) < before_drop,
            "latency decrease must take effect immediately: before={before_drop}, after={}",
            model.forward_ms(4)
        );
        // New CUDA graph shapes capturing for the first time do not contaminate other buckets or
        // the shared slope estimator.
        let stable_slope = model.slope_ms_per_row();
        let stable_r4 = model.forward_ms(4);
        model.record_step(3, 25.0);
        model.record_step(3, 72.0); // one-shot capture spike on new shape m=3
        model.record_step(5, 34.0);
        model.record_step(5, 85.0); // one-shot capture spike on new shape m=5
        assert!(
            (model.forward_ms(3) - 25.0).abs() < 1e-9,
            "m=3 capture spike must not distort m=3: {}",
            model.forward_ms(3)
        );
        assert!(
            (model.forward_ms(5) - 34.0).abs() < 1e-9,
            "m=5 capture spike must not distort m=5: {}",
            model.forward_ms(5)
        );
        assert!(
            (model.forward_ms(4) - stable_r4).abs() < 1e-9,
            "new shape capture spikes must not contaminate m=4"
        );
        assert!(
            model.slope_ms_per_row() <= stable_slope + 1.0,
            "new shape capture spikes must not blow up slope: before={stable_slope}, after={}",
            model.slope_ms_per_row()
        );
    }

    #[test]
    fn step_kind_separates_eager_capture_and_replay_and_amortizes_short_horizon() {
        let mut model = VerifyCostModel::new(10.0, 2.0, 0.0);
        // 1. Eager warmup seeds fallback buckets without creating replay buckets.
        model.record_step_kind(1, 16.5, VerifyStepKind::EagerWarm);
        model.record_step_kind(4, 31.0, VerifyStepKind::EagerWarm);
        assert!(model.has_bucket(1));
        assert!(!model.has_replay_bucket(1));
        assert!((model.forward_ms(4) - 31.0).abs() < 1e-9);

        // 2. Capture records capture overhead separately, marks layout held, and never
        // contaminates steady-state replay or eager buckets.
        model.record_step_kind(4, 71.0, VerifyStepKind::Capture);
        assert_eq!(model.capture_count(), 1);
        assert!((model.capture_total_ms() - 71.0).abs() < 1e-9);
        assert!((model.effective_capture_overhead_ms() - 40.0).abs() < 1e-9);
        assert!(model.is_layout_held(4));
        assert!((model.forward_ms(4) - 31.0).abs() < 1e-9);

        // 3. Steady-state Replay supersedes the eager fallback and ignores subsequent EagerWarm.
        model.record_step_kind(1, 15.5, VerifyStepKind::Replay);
        model.record_step_kind(4, 27.5, VerifyStepKind::Replay);
        model.record_step_kind(4, 42.0, VerifyStepKind::EagerWarm);
        assert!(model.has_replay_bucket(1));
        assert!(model.has_replay_bucket(4));
        assert!((model.forward_ms(1) - 15.5).abs() < 1e-9);
        assert!((model.forward_ms(4) - 27.5).abs() < 1e-9);

        // 4. Short-horizon decision prefers an already-held layout (rows=4, k=3) over capturing a
        // brand-new layout (rows=5, k=4) whose 40ms one-time capture cannot amortize in 6 tokens.
        model.record_step_kind(5, 30.0, VerifyStepKind::EagerWarm);
        let offer = LaneOffer::from_reach(vec![0.95, 0.90, 0.85, 0.80], 5.0, false);
        let short_choice = model.choose_depth_for_horizon(&offer, 4, 6);
        let long_choice = model.choose_depth_for_horizon(&offer, 4, 256);
        assert_eq!(
            short_choice.drafts, 3,
            "short horizon must prefer held layout k=3 over unheld k=4"
        );
        assert_eq!(
            long_choice.drafts, 4,
            "long horizon must amortize capture and choose deeper k=4"
        );
    }
}
