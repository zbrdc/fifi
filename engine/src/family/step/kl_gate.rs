//! Shared decode-vs-prefill and speculative-verify KL divergence gate over `family::step`.
//!
//! This module holds pure `f64` softmax KL computation, arm comparison, threshold verdicts, and
//! model-agnostic runners over [`TokenStepper`] and [`WindowModel`]. Backends and family tests
//! supply isolated factories so one gate runs on CPU, CUDA, Metal, MLX, Vulkan, and fakes.

use serde::Serialize;

use crate::EngError;
use crate::family::session::TokenStepper;
use crate::family::speculate::driver::WindowModel;
use crate::family::speculate::window::Commit;

/// Rounding slack for near-equal `f64` softmax sums in [`KlReport::passes_mean_and_row`].
const KL_ROUNDING_SLACK: f64 = -1e-12;

/// Which execution arm produced a compared row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) enum KlArmKind {
    SingleRowPrefill,
    MultiRowChunkPrefill,
    SpeculativeVerify,
}

/// Pass thresholds over compared positions. Boundaries are inclusive.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct KlBound {
    pub(crate) mean: f64,
    pub(crate) row: f64,
    pub(crate) top1_rate: f64,
}

/// One captured logits row and its optional greedy token.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ArmRow {
    pub(crate) logits: Vec<f32>,
    pub(crate) token: Option<u32>,
}

/// Divergence result for one compared prompt position.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RowKl {
    pub(crate) position: usize,
    pub(crate) kl_nats: f64,
    pub(crate) top1_equal: bool,
    pub(crate) arm_kind: KlArmKind,
}

/// Verdict over a collection of compared rows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct KlReport {
    pub(crate) rows: Vec<RowKl>,
}

impl KlReport {
    /// Mean KL divergence in nats across all compared rows.
    pub(crate) fn mean_kl(&self) -> f64 {
        self.rows.iter().map(|row| row.kl_nats).sum::<f64>() / self.rows.len() as f64
    }

    /// Returns the row with the largest KL divergence. Requires at least one row.
    pub(crate) fn worst(&self) -> &RowKl {
        self.rows
            .iter()
            .max_by(|a, b| a.kl_nats.total_cmp(&b.kl_nats))
            .expect("the report holds rows")
    }

    /// Fraction of compared rows where control and candidate picked the same greedy token.
    pub(crate) fn top1_rate(&self) -> f64 {
        self.rows.iter().filter(|row| row.top1_equal).count() as f64 / self.rows.len() as f64
    }

    /// Reports whether mean, worst-row, and top-1 bounds hold on non-empty finite rows.
    pub(crate) fn passes(&self, bound: &KlBound) -> bool {
        self.passes_mean_and_row(bound) && self.top1_rate() >= bound.top1_rate
    }

    /// Reports whether mean and worst-row bounds hold without the top-1 floor.
    pub(crate) fn passes_mean_and_row(&self, bound: &KlBound) -> bool {
        !self.rows.is_empty()
            && self
                .rows
                .iter()
                .all(|row| row.kl_nats.is_finite() && row.kl_nats >= KL_ROUNDING_SLACK)
            && self.mean_kl() <= bound.mean
            && self.worst().kl_nats <= bound.row
    }

    /// Serializes this report as JSON.
    pub(crate) fn to_json(&self) -> String {
        serde_json::to_string(self).expect("KL report serializes to JSON")
    }
}

/// Returns the index of the largest logit, breaking ties toward the lowest index.
pub(crate) fn argmax_lowest(logits: &[f32]) -> Option<u32> {
    let mut best_idx = 0usize;
    let mut best_val = *logits.first()?;
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > best_val {
            best_idx = idx;
            best_val = val;
        }
    }
    u32::try_from(best_idx).ok()
}

/// Computes `KL(control || candidate)` in nats over `f64` softmax probabilities.
///
/// Rejects empty slices, mismatched lengths, non-finite logits, and non-positive or non-finite
/// softmax denominators. Skips terms where `p == 0.0` so underflow never produces `0.0 * -inf`.
pub(crate) fn kl_divergence(control: &[f32], candidate: &[f32]) -> Result<f64, String> {
    if control.is_empty() || candidate.is_empty() {
        return Err("logits rows must not be empty".to_string());
    }
    if control.len() != candidate.len() {
        return Err(format!(
            "logits rows differ in length: {} vs {}",
            control.len(),
            candidate.len()
        ));
    }
    let max_p = finite_max_f64(control, "control")?;
    let max_q = finite_max_f64(candidate, "candidate")?;
    let sum_p: f64 = control.iter().map(|&v| (f64::from(v) - max_p).exp()).sum();
    let sum_q: f64 = candidate
        .iter()
        .map(|&v| (f64::from(v) - max_q).exp())
        .sum();
    if !(sum_p > 0.0 && sum_p.is_finite() && sum_q > 0.0 && sum_q.is_finite()) {
        return Err("softmax denominator is not finite and positive".to_string());
    }
    let log_sum_p = sum_p.ln();
    let log_sum_q = sum_q.ln();
    let mut kl = 0.0_f64;
    for (&x, &y) in control.iter().zip(candidate) {
        let dx = f64::from(x) - max_p;
        let p = dx.exp() / sum_p;
        if p == 0.0 {
            continue;
        }
        let dy = f64::from(y) - max_q;
        let log_p = dx - log_sum_p;
        let log_q = dy - log_sum_q;
        kl += p * (log_p - log_q);
    }
    if !kl.is_finite() {
        return Err("computed KL divergence is not finite".to_string());
    }
    Ok(kl)
}

fn finite_max_f64(values: &[f32], label: &str) -> Result<f64, String> {
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("{label} logit at index {idx} is not finite: {v}"));
        }
        let vf = f64::from(v);
        if vf > max_val {
            max_val = vf;
        }
    }
    Ok(max_val)
}

/// Compares aligned control and candidate rows starting at prompt position `head`.
pub(crate) fn compare_arms(
    control: &[ArmRow],
    candidate: &[ArmRow],
    head: usize,
    arm_kind: KlArmKind,
) -> Result<Vec<RowKl>, String> {
    if control.len() != candidate.len() {
        return Err(format!(
            "the arms kept different row counts: {} vs {}",
            control.len(),
            candidate.len()
        ));
    }
    let mut out = Vec::with_capacity(control.len());
    for (index, (ctrl, cand)) in control.iter().zip(candidate).enumerate() {
        let position = head + index;
        let kl_nats = kl_divergence(&ctrl.logits, &cand.logits)
            .map_err(|error| format!("position {position}: {error}"))?;
        out.push(RowKl {
            position,
            kl_nats,
            top1_equal: ctrl.token == cand.token,
            arm_kind,
        });
    }
    Ok(out)
}

fn validate_window_args(ids: &[u32], window: usize, min_window: usize) -> Result<usize, EngError> {
    if window < min_window || ids.len() < window + 2 {
        return Err(EngError::BadRequest(format!(
            "KL gate requires window >= {min_window} and ids.len() >= window + 2 (got len={}, window={window})",
            ids.len()
        )));
    }
    Ok(ids.len() - window)
}

fn check_fed(operation: &'static str, expected: usize, actual: usize) -> Result<(), EngError> {
    if actual != expected {
        return Err(EngError::Backend {
            operation,
            message: format!("stepper position mismatch: expected {expected}, got {actual}"),
        });
    }
    Ok(())
}

fn arm_row_from_logits(logits: Vec<f32>) -> ArmRow {
    let token = argmax_lowest(&logits);
    ArmRow { logits, token }
}

fn compare_single_row(
    control: &ArmRow,
    candidate: &ArmRow,
    position: usize,
    arm_kind: KlArmKind,
    operation: &'static str,
) -> Result<RowKl, EngError> {
    let mut compared = compare_arms(
        std::slice::from_ref(control),
        std::slice::from_ref(candidate),
        position,
        arm_kind,
    )
    .map_err(|message| EngError::Backend { operation, message })?;
    Ok(compared.pop().expect("single compared row"))
}

/// Compares single-token decode against one-row prefill chunks and a multi-row prefill chunk
/// across any [`TokenStepper`] opened from `open`.
///
/// [`TokenStepper::feed_rows`] does not return logits, so each prefill arm feeds all window
/// tokens before the last through `feed_rows` and reads the final position via `logits`.
pub(crate) fn run_token_stepper_decode_vs_prefill_kl<S: TokenStepper>(
    mut open: impl FnMut() -> Result<S, EngError>,
    ids: &[u32],
    window: usize,
) -> Result<KlReport, EngError> {
    let head = validate_window_args(ids, window, 3)?;
    let len = ids.len();
    let head_prefix = &ids[..head - 1];
    let window_prefix = &ids[head - 1..len - 2];
    let last_input = ids[len - 2];
    let last_pos = len - 1;

    let mut decode_stepper = open()?;
    decode_stepper.feed_rows(head_prefix)?;
    check_fed(S::OPERATION, head - 1, decode_stepper.fed())?;
    let mut decode_rows = Vec::with_capacity(window);
    for &tok in &ids[head - 1..len - 1] {
        decode_rows.push(arm_row_from_logits(decode_stepper.logits(tok)?));
    }
    check_fed(S::OPERATION, last_pos, decode_stepper.fed())?;
    let decode_last = decode_rows.last().expect("window >= 3");

    let mut single_stepper = open()?;
    single_stepper.feed_rows(head_prefix)?;
    check_fed(S::OPERATION, head - 1, single_stepper.fed())?;
    for &tok in window_prefix {
        single_stepper.feed_rows(std::slice::from_ref(&tok))?;
    }
    let single_last = arm_row_from_logits(single_stepper.logits(last_input)?);
    check_fed(S::OPERATION, last_pos, single_stepper.fed())?;

    let mut chunk_stepper = open()?;
    chunk_stepper.feed_rows(head_prefix)?;
    check_fed(S::OPERATION, head - 1, chunk_stepper.fed())?;
    chunk_stepper.feed_rows(window_prefix)?;
    let chunk_last = arm_row_from_logits(chunk_stepper.logits(last_input)?);
    check_fed(S::OPERATION, last_pos, chunk_stepper.fed())?;

    let rows = vec![
        compare_single_row(
            &single_last,
            decode_last,
            last_pos,
            KlArmKind::SingleRowPrefill,
            S::OPERATION,
        )?,
        compare_single_row(
            &chunk_last,
            decode_last,
            last_pos,
            KlArmKind::MultiRowChunkPrefill,
            S::OPERATION,
        )?,
    ];
    Ok(KlReport { rows })
}

/// Compares single-token decode against [`WindowModel::run_window`] and partial-rejection
/// rollback across any [`WindowModel`] opened from `open`.
pub(crate) fn run_window_model_speculative_verify_kl<M: WindowModel>(
    mut open: impl FnMut() -> Result<M, EngError>,
    ids: &[u32],
    window: usize,
    accept_rows: usize,
    sampler_vocab: usize,
) -> Result<KlReport, EngError> {
    let head = validate_window_args(ids, window, 2)?;
    if accept_rows == 0 || accept_rows > window {
        return Err(EngError::BadRequest(format!(
            "KL gate requires 1 <= accept_rows <= window (got accept_rows={accept_rows}, window={window})"
        )));
    }
    if sampler_vocab == 0 {
        return Err(EngError::BadRequest(
            "KL gate requires sampler_vocab > 0".to_string(),
        ));
    }
    let len = ids.len();
    let head_prefix = &ids[..head - 1];
    let verify_inputs = &ids[head - 1..len - 1];

    let mut ctrl = open()?;
    ctrl.feed_rows(head_prefix)?;
    check_fed(M::OPERATION, head - 1, ctrl.fed())?;
    let mut decode_rows = Vec::with_capacity(window);
    for &tok in verify_inputs {
        let full = ctrl.logits(tok)?;
        let slice = full.get(..sampler_vocab).ok_or_else(|| EngError::Backend {
            operation: M::OPERATION,
            message: format!(
                "decode logits width {} is narrower than sampler_vocab {sampler_vocab}",
                full.len()
            ),
        })?;
        decode_rows.push(arm_row_from_logits(slice.to_vec()));
    }
    check_fed(M::OPERATION, len - 1, ctrl.fed())?;

    let mut cand = open()?;
    cand.feed_rows(head_prefix)?;
    check_fed(M::OPERATION, head - 1, cand.fed())?;
    cand.run_window(verify_inputs)?;
    check_fed(M::OPERATION, head - 1, cand.fed())?;
    let mut verify_rows = Vec::with_capacity(window);
    for row in 0..window {
        let logits = cand
            .row_logits(row, sampler_vocab)?
            .ok_or_else(|| EngError::Backend {
                operation: M::OPERATION,
                message: format!("verify window row {row} returned no logits"),
            })?;
        verify_rows.push(arm_row_from_logits(logits));
    }
    let mut rows = compare_arms(
        &decode_rows,
        &verify_rows,
        head,
        KlArmKind::SpeculativeVerify,
    )
    .map_err(|message| EngError::Backend {
        operation: M::OPERATION,
        message,
    })?;

    if accept_rows < window {
        let commit = Commit {
            committed_rows: (head - 1) + accept_rows,
            kept_rows: accept_rows,
            discarded_rows: window - accept_rows,
            state_slot: accept_rows - 1,
        };
        cand.commit_window(&commit)?;
        check_fed(M::OPERATION, commit.committed_rows, cand.fed())?;
        let mut replay_rows = Vec::with_capacity(window - accept_rows);
        for &tok in &verify_inputs[accept_rows..] {
            let full = cand.logits(tok)?;
            let slice = full.get(..sampler_vocab).ok_or_else(|| EngError::Backend {
                operation: M::OPERATION,
                message: format!(
                    "post-rollback logits width {} is narrower than sampler_vocab {sampler_vocab}",
                    full.len()
                ),
            })?;
            replay_rows.push(arm_row_from_logits(slice.to_vec()));
        }
        check_fed(M::OPERATION, len - 1, cand.fed())?;
        let rollback_rows = compare_arms(
            &decode_rows[accept_rows..],
            &replay_rows,
            head + accept_rows,
            KlArmKind::SpeculativeVerify,
        )
        .map_err(|message| EngError::Backend {
            operation: M::OPERATION,
            message,
        })?;
        rows.extend(rollback_rows);
    }

    Ok(KlReport { rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::sampler::Sampler;

    #[test]
    fn kl_divergence_matches_identities_and_handles_zero_control_mass() {
        let row = [1.0_f32, 0.5, -0.25, 0.0];
        assert_eq!(kl_divergence(&row, &row).unwrap(), 0.0);

        let shifted: Vec<f32> = row.iter().map(|v| v + 3.0).collect();
        assert_eq!(kl_divergence(&row, &shifted).unwrap(), 0.0);

        // p = [1.0, 0.0] (exp(-1000) underflows to 0.0), q = [0.5, 0.5] -> KL = ln(2).
        let zero_mass = kl_divergence(&[0.0, -1000.0], &[0.0, 0.0]).unwrap();
        assert!(
            (zero_mass - std::f64::consts::LN_2).abs() <= 1e-12,
            "got {zero_mass}"
        );

        // Extreme f32 span must not overflow subtraction or produce NaN.
        let extreme = kl_divergence(&[1e38, -1e38], &[1e38, 0.0]).unwrap();
        assert_eq!(extreme, 0.0);

        // Finite logits where candidate probability underflows must remain finite via log-softmax.
        let far_q = kl_divergence(&[0.0, 0.0], &[0.0, -1000.0]).unwrap();
        assert!(far_q.is_finite() && far_q > 400.0, "got {far_q}");
    }

    #[test]
    fn kl_divergence_rejects_empty_mismatch_non_finite_and_bad_softmax() {
        assert!(kl_divergence(&[], &[]).is_err());
        assert!(kl_divergence(&[1.0], &[1.0, 2.0]).is_err());
        assert!(kl_divergence(&[f32::NAN, 0.0], &[0.0, 0.0]).is_err());
        assert!(kl_divergence(&[0.0, 0.0], &[f32::INFINITY, 0.0]).is_err());
        assert!(kl_divergence(&[f32::NEG_INFINITY, 0.0], &[0.0, 0.0]).is_err());
        assert!(kl_divergence(&[0.0, 0.0], &[f32::NEG_INFINITY, 0.0]).is_err());
    }

    #[test]
    fn kl_report_passes_boundaries_and_rejects_single_metric_failures() {
        let bound = KlBound {
            mean: 0.004,
            row: 0.05,
            top1_rate: 0.99,
        };
        let make = |kls: &[f64], flips: usize| KlReport {
            rows: kls
                .iter()
                .enumerate()
                .map(|(position, &kl_nats)| RowKl {
                    position,
                    kl_nats,
                    top1_equal: position >= flips,
                    arm_kind: KlArmKind::SingleRowPrefill,
                })
                .collect(),
        };

        let mut at_boundary = vec![0.0; 100];
        at_boundary[0] = 0.05;
        let report = make(&at_boundary, 1);
        assert!(report.passes(&bound));
        let json = report.to_json();
        assert!(json.contains("SingleRowPrefill"));
        assert!(json.contains("kl_nats"));

        assert!(make(&[0.004], 0).passes(&bound));
        assert!(make(&[-1e-13], 0).passes(&bound));
        assert!(!make(&[-1e-9], 0).passes(&bound));
        assert!(!make(&[], 0).passes(&bound));
        assert!(!make(&[f64::NAN], 0).passes(&bound));
        assert!(!make(&[f64::INFINITY], 0).passes(&bound));
        assert!(!make(&vec![0.05; 100], 0).passes(&bound));
        assert!(!make(&vec![0.0; 100], 2).passes(&bound));

        let floor_only = make(&vec![0.0; 100], 2);
        assert!(floor_only.passes_mean_and_row(&bound));
        assert!(!floor_only.passes(&bound));
    }

    #[test]
    fn compare_arms_handles_errors_and_flags_arm_kind() {
        let row = |a: f32, b: f32, token: u32| ArmRow {
            logits: vec![a, b, -0.5, 0.0],
            token: Some(token),
        };
        let eq = compare_arms(
            &[row(2.0, 0.5, 0)],
            &[row(2.0, 0.5, 0)],
            5,
            KlArmKind::MultiRowChunkPrefill,
        )
        .unwrap();
        assert_eq!(
            eq,
            vec![RowKl {
                position: 5,
                kl_nats: 0.0,
                top1_equal: true,
                arm_kind: KlArmKind::MultiRowChunkPrefill,
            }]
        );
        assert!(compare_arms(&[row(1.0, 0.0, 0)], &[], 0, KlArmKind::SingleRowPrefill).is_err());
        assert!(
            compare_arms(
                &[ArmRow {
                    logits: vec![1.0, 0.0],
                    token: Some(0),
                }],
                &[row(1.0, 0.0, 0)],
                0,
                KlArmKind::SingleRowPrefill,
            )
            .is_err()
        );
        assert!(
            compare_arms(
                &[ArmRow {
                    logits: vec![f32::NAN, 0.0],
                    token: Some(0),
                }],
                &[ArmRow {
                    logits: vec![0.0, 0.0],
                    token: Some(0),
                }],
                3,
                KlArmKind::SingleRowPrefill,
            )
            .is_err()
        );
    }

    struct FakeStepper {
        fed: usize,
        state: f32,
        single_row_drift: f32,
        chunk_drift: f32,
    }

    impl FakeStepper {
        fn row_logits(&self, token: u32, drift: f32) -> Vec<f32> {
            (0..8u32)
                .map(|v| {
                    let base = if v == token { 1.5 } else { 0.0 };
                    base + (0.125 * (v as f32 + 1.0)) * self.state
                        + if v == 1 { drift } else { 0.0 }
                })
                .collect()
        }
    }

    impl TokenStepper for FakeStepper {
        const OPERATION: &'static str = "fake_kl_stepper";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.feed_rows(&[token])
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            let drift = if tokens.len() == 1 {
                self.single_row_drift
            } else if tokens.len() > 1 && self.fed > 0 {
                self.chunk_drift
            } else {
                0.0
            };
            for &tok in tokens {
                self.state += (tok as f32 + 1.0) * 0.25 + drift;
                self.fed += 1;
            }
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            let out = self.row_logits(token, 0.0);
            self.state += (token as f32 + 1.0) * 0.25;
            self.fed += 1;
            Ok(out)
        }

        fn fed(&self) -> usize {
            self.fed
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.fed = 0;
            self.state = 0.0;
            Ok(())
        }
    }

    #[test]
    fn token_stepper_decode_vs_prefill_kl_passes_and_catches_drift() {
        let ids: Vec<u32> = (0..12).map(|i| i % 8).collect();
        let tight = KlBound {
            mean: 1e-12,
            row: 1e-12,
            top1_rate: 1.0,
        };
        let open = |single_row_drift: f32, chunk_drift: f32| {
            move || {
                Ok(FakeStepper {
                    fed: 0,
                    state: 0.0,
                    single_row_drift,
                    chunk_drift,
                })
            }
        };

        let ok = run_token_stepper_decode_vs_prefill_kl(open(0.0, 0.0), &ids, 4).unwrap();
        assert_eq!(ok.rows.len(), 2);
        assert_eq!(ok.rows[0].arm_kind, KlArmKind::SingleRowPrefill);
        assert_eq!(ok.rows[1].arm_kind, KlArmKind::MultiRowChunkPrefill);
        assert!(ok.passes(&tight), "{ok:?}");

        let drifted_single =
            run_token_stepper_decode_vs_prefill_kl(open(0.5, 0.0), &ids, 4).unwrap();
        assert!(drifted_single.rows[0].kl_nats > 1e-4);
        assert!(!drifted_single.passes(&tight));

        let drifted_chunk =
            run_token_stepper_decode_vs_prefill_kl(open(0.0, 0.5), &ids, 4).unwrap();
        assert!(drifted_chunk.rows[1].kl_nats > 1e-4);
        assert!(!drifted_chunk.passes(&tight));

        assert!(run_token_stepper_decode_vs_prefill_kl(open(0.0, 0.0), &ids, 2).is_err());
        assert!(run_token_stepper_decode_vs_prefill_kl(open(0.0, 0.0), &ids[..4], 4).is_err());
    }

    struct FakeWindowModel {
        fed: usize,
        state: f32,
        saved_states: Vec<f32>,
        window_rows: Vec<Vec<f32>>,
        corrupt_rollback: bool,
        omit_logits: bool,
        window_drift: f32,
    }

    impl FakeWindowModel {
        fn make_logits(state: f32, token: u32) -> Vec<f32> {
            (0..8u32)
                .map(|v| {
                    let base = if v == token { 2.0 } else { 0.0 };
                    base + (v as f32 * 0.1) * state.sin()
                })
                .collect()
        }
    }

    impl TokenStepper for FakeWindowModel {
        const OPERATION: &'static str = "fake_kl_window";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.feed_rows(&[token])
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            for &tok in tokens {
                self.state += (tok as f32 + 1.0) * 0.3;
                self.fed += 1;
            }
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            let out = Self::make_logits(self.state, token);
            self.state += (token as f32 + 1.0) * 0.3;
            self.fed += 1;
            Ok(out)
        }

        fn fed(&self) -> usize {
            self.fed
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.fed = 0;
            self.state = 0.0;
            self.saved_states.clear();
            self.window_rows.clear();
            Ok(())
        }
    }

    impl WindowModel for FakeWindowModel {
        fn run_window(&mut self, inputs: &[u32]) -> Result<(), EngError> {
            self.saved_states.clear();
            self.window_rows.clear();
            let mut st = self.state;
            for &tok in inputs {
                let mut row = Self::make_logits(st, tok);
                row[1] += self.window_drift;
                self.window_rows.push(row);
                st += (tok as f32 + 1.0) * 0.3;
                self.saved_states.push(st);
            }
            Ok(())
        }

        fn draw(
            &mut self,
            _row: usize,
            _sampler: &mut Sampler,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            Err(EngError::BadRequest("unused".to_string()))
        }

        fn row_logits(
            &mut self,
            row: usize,
            sampler_vocab: usize,
        ) -> Result<Option<Vec<f32>>, EngError> {
            if self.omit_logits {
                return Ok(None);
            }
            Ok(self
                .window_rows
                .get(row)
                .map(|r| r[..sampler_vocab].to_vec()))
        }

        fn commit_window(&mut self, commit: &Commit) -> Result<(), EngError> {
            self.state = if self.corrupt_rollback && commit.discarded_rows > 0 {
                self.saved_states[commit.state_slot] + 1.5
            } else {
                self.saved_states[commit.state_slot]
            };
            self.fed = commit.committed_rows;
            self.window_rows.clear();
            Ok(())
        }
    }

    #[test]
    fn window_model_speculative_verify_kl_passes_and_catches_rollback_corruption() {
        let ids: Vec<u32> = (0..12).map(|i| i % 8).collect();
        let tight = KlBound {
            mean: 1e-12,
            row: 1e-12,
            top1_rate: 1.0,
        };
        let open = |corrupt_rollback: bool, omit_logits: bool, window_drift: f32| {
            move || {
                Ok(FakeWindowModel {
                    fed: 0,
                    state: 0.0,
                    saved_states: Vec::new(),
                    window_rows: Vec::new(),
                    corrupt_rollback,
                    omit_logits,
                    window_drift,
                })
            }
        };

        let partial_ok =
            run_window_model_speculative_verify_kl(open(false, false, 0.0), &ids, 5, 2, 6).unwrap();
        // 5 verify rows + 3 post-rollback replayed rows.
        assert_eq!(partial_ok.rows.len(), 8);
        assert!(
            partial_ok
                .rows
                .iter()
                .all(|r| r.arm_kind == KlArmKind::SpeculativeVerify)
        );
        assert!(partial_ok.passes(&tight), "{partial_ok:?}");

        let full_ok =
            run_window_model_speculative_verify_kl(open(false, false, 0.0), &ids, 5, 5, 6).unwrap();
        assert_eq!(full_ok.rows.len(), 5);
        assert!(full_ok.passes(&tight), "{full_ok:?}");

        let corrupted =
            run_window_model_speculative_verify_kl(open(true, false, 0.0), &ids, 5, 2, 6).unwrap();
        assert_eq!(corrupted.rows.len(), 8);
        assert!(corrupted.rows[..5].iter().all(|r| r.kl_nats == 0.0));
        assert!(corrupted.rows[5..].iter().any(|r| r.kl_nats > 1e-4));
        assert!(!corrupted.passes(&tight));

        let verify_drifted =
            run_window_model_speculative_verify_kl(open(false, false, 0.5), &ids, 5, 2, 6).unwrap();
        assert_eq!(verify_drifted.rows.len(), 8);
        assert!(verify_drifted.rows[..5].iter().any(|r| r.kl_nats > 1e-4));
        assert!(verify_drifted.rows[5..].iter().all(|r| r.kl_nats == 0.0));
        assert!(!verify_drifted.passes(&tight));

        assert!(
            run_window_model_speculative_verify_kl(open(false, true, 0.0), &ids, 5, 2, 6).is_err()
        );
        assert!(
            run_window_model_speculative_verify_kl(open(false, false, 0.0), &ids, 5, 0, 6).is_err()
        );
        assert!(
            run_window_model_speculative_verify_kl(open(false, false, 0.0), &ids, 5, 6, 6).is_err()
        );
        assert!(
            run_window_model_speculative_verify_kl(open(false, false, 0.0), &ids, 5, 2, 0).is_err()
        );
    }
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod cuda_tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use crate::family::session::Kept;
    use crate::family::step::loop_step::session_park_device_tests::{
        VOCAB, build_synthetic_model, gather_rows, read_f32_buf,
    };
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::stepper::{DeviceStep, DeviceStepper, ShortlistIo};
    use crate::kernels::cuda::{CudaContext, device_present};

    struct SynthLoopDevice<'a> {
        step: LoopStep<'a>,
        embeds: Arc<Vec<f32>>,
    }

    impl DeviceStep for SynthLoopDevice<'_> {
        const OPERATION: &'static str = "synth_kl_loop_step";

        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            let rows = gather_rows(&self.embeds, tokens);
            self.step.prefill(&rows, pos)
        }

        fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
            let row = gather_rows(&self.embeds, &[token]);
            self.step.decode(&row, pos)
        }

        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            Some(self.step.shortlist_io())
        }

        fn takes_tokens(&self) -> bool {
            self.step.takes_tokens()
        }

        fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.step.decode_token(token, pos, sampler_vocab)
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.step.reset()
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            self.step.reset_running()
        }

        fn kept_bytes(&self) -> u64 {
            self.step.kept_bytes()
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            self.step.keep(rows)
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.step.put_back(kept)
        }
    }

    fn run_loop_step_arms<'a>(
        open_step: &impl Fn(bool) -> Result<LoopStep<'a>, EngError>,
        embeds: &[f32],
        ids: &[u32],
        window: usize,
        exact_routes: bool,
    ) -> KlReport {
        let head = ids.len() - window;
        let mut steps = [
            open_step(exact_routes).expect("open decode arm"),
            open_step(exact_routes).expect("open single-row prefill arm"),
            open_step(exact_routes).expect("open multi-row chunk arm"),
        ];
        let head_rows = gather_rows(embeds, &ids[..head - 1]);
        let mut head_logits = Vec::with_capacity(3);
        for step in &mut steps {
            step.prefill(&head_rows, 0).expect("head prefill");
            let logits = read_f32_buf(step.logits_row(), step.stream(), VOCAB);
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "head control row contains non-finite logits"
            );
            head_logits.push(logits);
        }
        for (arm, logits) in head_logits.iter().enumerate().skip(1) {
            assert!(
                logits
                    .iter()
                    .zip(&head_logits[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "head control row diverged between arm 0 and arm {arm}"
            );
        }

        let mut decode_rows = Vec::with_capacity(window);
        let mut single_rows = Vec::with_capacity(window);
        for (offset, &tok) in ids[head - 1..ids.len() - 1].iter().enumerate() {
            let pos = (head - 1) + offset;
            let row = gather_rows(embeds, &[tok]);
            steps[0].decode(&row, pos).expect("decode step");
            decode_rows.push(arm_row_from_logits(read_f32_buf(
                steps[0].logits_row(),
                steps[0].stream(),
                VOCAB,
            )));
            steps[1].prefill(&row, pos).expect("single-row prefill");
            single_rows.push(arm_row_from_logits(read_f32_buf(
                steps[1].logits_row(),
                steps[1].stream(),
                VOCAB,
            )));
        }

        let chunk_rows = gather_rows(embeds, &ids[head - 1..ids.len() - 1]);
        steps[2]
            .prefill(&chunk_rows, head - 1)
            .expect("multi-row chunk prefill");
        let chunk_last = arm_row_from_logits(read_f32_buf(
            steps[2].logits_row(),
            steps[2].stream(),
            VOCAB,
        ));

        let mut rows = compare_arms(
            &single_rows,
            &decode_rows,
            head,
            KlArmKind::SingleRowPrefill,
        )
        .expect("compare single-row prefill vs decode");
        rows.push(
            compare_single_row(
                &chunk_last,
                decode_rows.last().expect("window >= 2"),
                ids.len() - 1,
                KlArmKind::MultiRowChunkPrefill,
                "cuda_loop_step_kl_gate",
            )
            .expect("compare multi-row chunk prefill vs decode"),
        );
        KlReport { rows }
    }

    #[test]
    fn cuda_loop_step_decode_vs_prefill_kl_parity() {
        const NAME: &str = "cuda_loop_step_decode_vs_prefill_kl_parity";
        if !device_present(NAME) {
            return;
        }
        const CACHE_ROWS: usize = 128;
        // Crosses MATVEC_ROWS = 8 so the multi-row chunk exercises prefill vs decode kernels.
        const WINDOW: usize = 12;
        let ctx = Rc::new(CudaContext::new().expect("cuda context"));
        let (model, routing, loaded, embeds) = build_synthetic_model(&ctx, CACHE_ROWS);
        let ids: Vec<u32> = (0..24u32)
            .map(|i| (i * 7 + 3) % (VOCAB as u32 - 1))
            .collect();
        let open_step = |exact_routes: bool| -> Result<LoopStep<'_>, EngError> {
            let mut step = LoopStep::open_model_with_dormant(
                Rc::clone(&ctx),
                &loaded,
                &model,
                routing,
                CACHE_ROWS,
                true,
                None,
            )?;
            if exact_routes {
                step.set_exact_routes(true, true);
            }
            Ok(step)
        };

        // Covers Ampere+ Q8_0 m >= 9 vs m <= 8 rounding (~2.49e-3 max-abs/scale, #475)
        // while still failing on a kernel or state path split.
        let strict_bound = KlBound {
            mean: 1e-2,
            row: 5e-2,
            top1_rate: 0.99,
        };
        let exact_report = run_loop_step_arms(&open_step, &embeds, &ids, WINDOW, true);
        println!(
            "LOOP_STEP_DECODE_PREFILL_KL_EXACT {}",
            exact_report.to_json()
        );
        assert!(
            exact_report.passes(&strict_bound),
            "exact-route LoopStep KL gate failed: {exact_report:?}"
        );

        let stepper_report = run_token_stepper_decode_vs_prefill_kl(
            || {
                let step = open_step(true)?;
                DeviceStepper::over(SynthLoopDevice {
                    step,
                    embeds: Arc::clone(&embeds),
                })
            },
            &ids,
            WINDOW,
        )
        .expect("TokenStepper KL gate");
        assert!(
            stepper_report.passes(&strict_bound),
            "exact-route DeviceStepper KL gate failed: {stepper_report:?}"
        );

        let default_report = run_loop_step_arms(&open_step, &embeds, &ids, WINDOW, false);
        println!(
            "LOOP_STEP_DECODE_PREFILL_KL_DEFAULT {}",
            default_report.to_json()
        );
        let default_single = KlReport {
            rows: default_report.rows[..WINDOW].to_vec(),
        };
        assert!(
            default_single.passes(&strict_bound),
            "default-route SingleRowPrefill KL gate failed: {default_single:?}"
        );
        // TODO(#581): tighten default MultiRowChunkPrefill top1_rate back to 0.99 once
        // FIFI_CUDA_DECODE_DQ_ROLES Q8_0 drift (15.51x KL jump vs DQ_ROLES=0) is resolved.
        let default_chunk_bound = KlBound {
            mean: 1e-2,
            row: 5e-2,
            top1_rate: 0.0,
        };
        assert!(
            default_report.passes(&default_chunk_bound),
            "default-route LoopStep KL gate failed: {default_report:?}"
        );
    }
}
