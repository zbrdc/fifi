//! Document-level paired statistics for two evaluation runs.
//!
//! Every comparison is paired on the corpus document id: the same document, the same scored
//! bytes, two runs. The unit of resampling is the document, never the token, so a long document
//! cannot dominate the interval. All randomness is a seeded deterministic generator, so a
//! comparison is reproducible from its seed and draw count.
//!
//! - The bootstrap resamples document deltas with replacement and reports percentile intervals.
//! - The sign test is the exact two-sided binomial test on wins and losses.
//! - The permutation test flips the sign of every document delta at random; its p-value is the
//!   share of flipped means at least as extreme as the observed one.
//! - [`holm`] adjusts a family of p-values for multiple comparisons.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::metrics::DocumentMetrics;
use super::{EvalError, EvalResult};

/// A small deterministic generator (SplitMix64). No global state, no dependency.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform value in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The percentile bootstrap of a mean document delta.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bootstrap {
    pub draws: usize,
    pub seed: u64,
    pub mean: f64,
    pub standard_error: f64,
    pub ci90: (f64, f64),
    pub ci95: (f64, f64),
    /// The share of bootstrap means below zero: the probability that the candidate improved.
    pub probability_improvement: f64,
}

/// The exact two-sided sign test.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignTest {
    /// Documents where the candidate is better (a negative delta).
    pub wins: usize,
    /// Documents where the candidate is worse (a positive delta).
    pub losses: usize,
    pub ties: usize,
    pub p_two_sided: f64,
}

/// One paired comparison of a candidate run against a reference run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedComparison {
    pub metric: String,
    pub documents: usize,
    pub reference_mean: f64,
    pub candidate_mean: f64,
    /// Mean of `candidate - reference`; negative is an improvement for a lower-is-better metric.
    pub mean_delta: f64,
    /// `mean_delta / |reference_mean|`, when the reference mean is not zero.
    pub relative_delta: Option<f64>,
    pub standard_error: f64,
    pub bootstrap: Bootstrap,
    pub sign_test: SignTest,
    pub permutation_p_two_sided: f64,
    /// Holm-adjusted p-value across the family this comparison belongs to, set by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holm_p: Option<f64>,
}

/// A paired document delta.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DocumentDelta {
    pub document_id: String,
    pub domain: String,
    pub reference: f64,
    pub candidate: f64,
    pub delta: f64,
}

/// Pairs two runs on document id and checks that every pair scored identical document bytes.
/// `metric` selects the compared field: `bpb` (the default) or `bpb_scored`.
pub fn paired_deltas(
    reference: &[DocumentMetrics],
    candidate: &[DocumentMetrics],
    metric: &str,
) -> EvalResult<Vec<DocumentDelta>> {
    if reference.len() != candidate.len() {
        return Err(EvalError(format!(
            "the reference scored {} documents and the candidate {}",
            reference.len(),
            candidate.len()
        )));
    }
    let value = |document: &DocumentMetrics| -> EvalResult<f64> {
        match metric {
            "bpb" => Ok(document.bpb),
            "bpb_scored" => document.bpb_scored.ok_or_else(|| {
                EvalError(format!(
                    "document {} has no scored-byte denominator",
                    document.document_id
                ))
            }),
            "mean_nll_nats" => Ok(document.mean_nll_nats),
            "perplexity" => Ok(document.perplexity),
            other => Err(EvalError(format!(
                "unknown paired metric '{other}'; expected bpb, bpb_scored, mean_nll_nats or perplexity"
            ))),
        }
    };
    let mut by_id: std::collections::BTreeMap<&str, &DocumentMetrics> =
        std::collections::BTreeMap::new();
    for document in reference {
        if by_id
            .insert(document.document_id.as_str(), document)
            .is_some()
        {
            return Err(EvalError(format!(
                "the reference scored document {} twice",
                document.document_id
            )));
        }
    }
    let mut out = Vec::with_capacity(candidate.len());
    let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for document in candidate {
        if !seen.insert(document.document_id.as_str()) {
            return Err(EvalError(format!(
                "the candidate scored document {} twice",
                document.document_id
            )));
        }
        let other = by_id.get(document.document_id.as_str()).ok_or_else(|| {
            EvalError(format!(
                "the candidate scored document {} which the reference did not",
                document.document_id
            ))
        })?;
        if other.domain != document.domain || other.split != document.split {
            return Err(EvalError(format!(
                "document {} changed domain or split between runs",
                document.document_id
            )));
        }
        if other.document_bytes != document.document_bytes {
            return Err(EvalError(format!(
                "document {} scored {} bytes in the reference and {} in the candidate; the comparison needs identical scored document bytes",
                document.document_id, other.document_bytes, document.document_bytes
            )));
        }
        let reference_value = value(other)?;
        let candidate_value = value(document)?;
        out.push(DocumentDelta {
            document_id: document.document_id.clone(),
            domain: document.domain.clone(),
            reference: reference_value,
            candidate: candidate_value,
            delta: candidate_value - reference_value,
        });
    }
    Ok(out)
}

/// Resamples the document deltas and returns the percentile bootstrap of their mean.
/// The effective scoring coverage of two paired runs: every document must have
/// been scored over the same bytes and tokens on both sides.
///
/// Matching denominator strings or policy fields do not establish this; the
/// per-document counts do. A document present on one side only, a duplicated id
/// within one run, or any difference in scored bytes, scored tokens or document
/// bytes is refused, naming the document.
pub fn check_scoring_coverage(
    reference: &[DocumentMetrics],
    candidate: &[DocumentMetrics],
) -> EvalResult<()> {
    fn index(documents: &[DocumentMetrics]) -> EvalResult<BTreeMap<&str, &DocumentMetrics>> {
        let mut index = BTreeMap::new();
        for document in documents {
            if index
                .insert(document.document_id.as_str(), document)
                .is_some()
            {
                return Err(EvalError(format!(
                    "document {} appears more than once in one run",
                    document.document_id
                )));
            }
        }
        Ok(index)
    }
    let left = index(reference)?;
    let right = index(candidate)?;
    for (id, document) in &left {
        let Some(other) = right.get(id) else {
            return Err(EvalError(format!(
                "document {id} was scored by the reference but not by the candidate"
            )));
        };
        if document.scored_bytes != other.scored_bytes
            || document.scored_tokens != other.scored_tokens
            || document.document_bytes != other.document_bytes
        {
            return Err(EvalError(format!(
                "document {id} was scored over {} of {} bytes in {} scored tokens by the reference and {} of {} bytes in {} scored tokens by the candidate; the effective scoring coverage differs",
                document.scored_bytes,
                document.document_bytes,
                document.scored_tokens,
                other.scored_bytes,
                other.document_bytes,
                other.scored_tokens
            )));
        }
    }
    for id in right.keys() {
        if !left.contains_key(id) {
            return Err(EvalError(format!(
                "document {id} was scored by the candidate but not by the reference"
            )));
        }
    }
    Ok(())
}

pub fn bootstrap(deltas: &[f64], draws: usize, seed: u64) -> EvalResult<Bootstrap> {
    if deltas.is_empty() {
        return Err(EvalError(
            "a bootstrap needs at least one delta".to_string(),
        ));
    }
    if draws == 0 {
        return Err(EvalError("a bootstrap needs at least one draw".to_string()));
    }
    let count = deltas.len();
    let mean = deltas.iter().sum::<f64>() / count as f64;
    let variance = if count > 1 {
        deltas
            .iter()
            .map(|delta| (delta - mean).powi(2))
            .sum::<f64>()
            / (count - 1) as f64
    } else {
        0.0
    };
    let mut random = SplitMix64::new(seed);
    let mut means = Vec::with_capacity(draws);
    for _ in 0..draws {
        let mut sum = 0.0;
        for _ in 0..count {
            let index = (random.next_u64() % count as u64) as usize;
            sum += deltas[index];
        }
        means.push(sum / count as f64);
    }
    means.sort_by(f64::total_cmp);
    let quantile = |fraction: f64| -> f64 {
        let position = fraction * (means.len() - 1) as f64;
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        let weight = position - lower as f64;
        means[lower] * (1.0 - weight) + means[upper] * weight
    };
    let improvements = means.iter().filter(|value| **value < 0.0).count();
    Ok(Bootstrap {
        draws,
        seed,
        mean,
        standard_error: (variance / count as f64).sqrt(),
        ci90: (quantile(0.05), quantile(0.95)),
        ci95: (quantile(0.025), quantile(0.975)),
        probability_improvement: improvements as f64 / draws as f64,
    })
}

/// The exact two-sided sign test.
pub fn sign_test(deltas: &[f64]) -> SignTest {
    let wins = deltas.iter().filter(|delta| **delta < 0.0).count();
    let losses = deltas.iter().filter(|delta| **delta > 0.0).count();
    let ties = deltas.len() - wins - losses;
    SignTest {
        wins,
        losses,
        ties,
        p_two_sided: binomial_two_sided(wins, losses),
    }
}

/// `2 * P(X <= min(wins, losses))` for `X ~ Binomial(wins + losses, 1/2)`, computed in log
/// space so large counts do not overflow.
fn binomial_two_sided(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    if n == 0 {
        return 1.0;
    }
    let k = wins.min(losses);
    let log_half = 0.5_f64.ln();
    let mut log_choose = 0.0_f64;
    let mut total = 0.0_f64;
    for i in 0..=k {
        if i > 0 {
            log_choose += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        total += (log_choose + (n as f64) * log_half).exp();
    }
    (2.0 * total).min(1.0)
}

/// The sign-flip permutation p-value of the mean delta, two-sided.
pub fn permutation_p(deltas: &[f64], draws: usize, seed: u64) -> EvalResult<f64> {
    if deltas.is_empty() {
        return Err(EvalError(
            "a permutation test needs at least one delta".to_string(),
        ));
    }
    if draws == 0 {
        return Err(EvalError(
            "a permutation test needs at least one draw".to_string(),
        ));
    }
    let count = deltas.len();
    let observed = (deltas.iter().sum::<f64>() / count as f64).abs();
    let mut random = SplitMix64::new(seed ^ 0x5dee_ce66_d1ce_4e5b);
    let mut at_least = 0usize;
    for _ in 0..draws {
        let mut sum = 0.0;
        for &delta in deltas {
            if random.next_u64() & 1 == 0 {
                sum -= delta;
            } else {
                sum += delta;
            }
        }
        if (sum / count as f64).abs() >= observed {
            at_least += 1;
        }
    }
    Ok((at_least as f64 + 1.0) / (draws as f64 + 1.0))
}

/// Compares a candidate run against a reference run on document-paired metrics.
pub fn compare(
    reference: &[DocumentMetrics],
    candidate: &[DocumentMetrics],
    metric: &str,
    draws: usize,
    seed: u64,
) -> EvalResult<PairedComparison> {
    let deltas = paired_deltas(reference, candidate, metric)?;
    let values: Vec<f64> = deltas.iter().map(|delta| delta.delta).collect();
    let reference_mean =
        deltas.iter().map(|delta| delta.reference).sum::<f64>() / deltas.len() as f64;
    let candidate_mean =
        deltas.iter().map(|delta| delta.candidate).sum::<f64>() / deltas.len() as f64;
    let mean_delta = values.iter().sum::<f64>() / values.len() as f64;
    let bootstrap = bootstrap(&values, draws, seed)?;
    Ok(PairedComparison {
        metric: metric.to_string(),
        documents: deltas.len(),
        reference_mean,
        candidate_mean,
        mean_delta,
        relative_delta: (reference_mean != 0.0).then(|| mean_delta / reference_mean.abs()),
        standard_error: bootstrap.standard_error,
        bootstrap,
        sign_test: sign_test(&values),
        permutation_p_two_sided: permutation_p(&values, draws, seed)?,
        holm_p: None,
    })
}

/// Holm step-down adjusted p-values, in the order of the input.
pub fn holm(p_values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..p_values.len()).collect();
    order.sort_by(|a, b| p_values[*a].total_cmp(&p_values[*b]).then_with(|| a.cmp(b)));
    let mut adjusted = vec![0.0; p_values.len()];
    let mut running = 0.0_f64;
    for (rank, index) in order.iter().enumerate() {
        let value = (p_values.len() - rank) as f64 * p_values[*index];
        running = running.max(value);
        adjusted[*index] = running.min(1.0);
    }
    adjusted
}

/// Applies Holm correction to a family of comparisons in place.
pub fn apply_holm(comparisons: &mut [PairedComparison]) {
    let p_values: Vec<f64> = comparisons
        .iter()
        .map(|comparison| comparison.permutation_p_two_sided)
        .collect();
    for (comparison, adjusted) in comparisons.iter_mut().zip(holm(&p_values)) {
        comparison.holm_p = Some(adjusted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(id: &str, bpb: f64, bytes: u64) -> DocumentMetrics {
        DocumentMetrics::new(
            id,
            "code",
            "qualification",
            Some("en".to_string()),
            bytes,
            bytes - 1,
            bytes,
            bytes - 1,
            bpb * bytes as f64,
            None,
            1,
        )
        .expect("document")
    }

    /// The effective coverage check compares the scored bytes and tokens per
    /// document, not the denominator label: matching labels with different
    /// scored sets are refused, and so is a document present on one side only.
    #[test]
    fn the_coverage_check_refuses_unequal_scored_sets_and_one_sided_documents() {
        let reference = vec![document("a", 0.5, 100), document("b", 0.7, 100)];
        let candidate = vec![document("a", 0.5, 100), document("b", 0.7, 100)];
        check_scoring_coverage(&reference, &candidate).expect("equal coverage");

        let unequal_bytes = vec![document("a", 0.5, 100), document("b", 0.7, 101)];
        let error = check_scoring_coverage(&reference, &unequal_bytes)
            .expect_err("a different scored byte count must refuse");
        assert!(error.to_string().contains("document b"), "{error}");

        let same_bytes_fewer_tokens = DocumentMetrics::new(
            "b",
            "code",
            "qualification",
            Some("en".to_string()),
            100,
            98,
            100,
            99,
            7.0,
            None,
            1,
        )
        .expect("document");
        let fewer_tokens = vec![document("a", 0.5, 100), same_bytes_fewer_tokens];
        assert!(
            check_scoring_coverage(&reference, &fewer_tokens).is_err(),
            "a different scored token count must refuse"
        );

        let one_sided = vec![document("a", 0.5, 100)];
        assert!(check_scoring_coverage(&reference, &one_sided).is_err());
        assert!(check_scoring_coverage(&one_sided, &reference).is_err());

        let duplicated = vec![document("a", 0.5, 100), document("a", 0.5, 100)];
        assert!(check_scoring_coverage(&duplicated, &reference).is_err());
    }

    #[test]
    fn identical_runs_have_a_zero_delta_and_unit_p_values() {
        let reference = vec![document("a", 0.5, 100), document("b", 0.7, 100)];
        let comparison = compare(&reference, &reference, "bpb", 200, 7).expect("compare");
        assert_eq!(comparison.documents, 2);
        assert!((comparison.mean_delta).abs() < 1e-15);
        assert!((comparison.reference_mean - 0.6).abs() < 1e-12);
        assert_eq!(comparison.sign_test.wins, 0);
        assert_eq!(comparison.sign_test.losses, 0);
        assert_eq!(comparison.sign_test.ties, 2);
        assert!((comparison.sign_test.p_two_sided - 1.0).abs() < 1e-12);
        assert!((comparison.permutation_p_two_sided - 1.0).abs() < 1e-12);
        assert!((comparison.bootstrap.ci95.0).abs() < 1e-12);
    }

    #[test]
    fn a_consistent_improvement_is_detected() {
        let reference: Vec<DocumentMetrics> = (0..40)
            .map(|index| document(&format!("d{index}"), 1.0, 100))
            .collect();
        let candidate: Vec<DocumentMetrics> = (0..40)
            .map(|index| document(&format!("d{index}"), 0.8, 100))
            .collect();
        let comparison = compare(&reference, &candidate, "bpb", 2_000, 11).expect("compare");
        assert!((comparison.mean_delta + 0.2).abs() < 1e-12);
        assert!(
            comparison.bootstrap.ci95.1 < 0.0,
            "{:?}",
            comparison.bootstrap.ci95
        );
        assert!((comparison.bootstrap.probability_improvement - 1.0).abs() < 1e-12);
        assert_eq!(comparison.sign_test.wins, 40);
        assert!(comparison.sign_test.p_two_sided < 1e-10);
        assert!(comparison.permutation_p_two_sided < 0.01);
    }

    #[test]
    fn the_generator_and_bootstrap_are_deterministic() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let deltas = [0.1, -0.2, 0.3, -0.4, 0.05];
        let first = bootstrap(&deltas, 500, 3).expect("bootstrap");
        let second = bootstrap(&deltas, 500, 3).expect("bootstrap");
        assert_eq!(first, second);
        assert_ne!(
            first.ci95,
            bootstrap(&deltas, 500, 4).expect("bootstrap").ci95
        );
    }

    #[test]
    fn mismatched_documents_and_bytes_are_refused() {
        let reference = vec![document("a", 0.5, 100), document("b", 0.5, 100)];
        let missing = vec![document("a", 0.5, 100)];
        assert!(compare(&reference, &missing, "bpb", 10, 1).is_err());
        let changed = vec![document("a", 0.5, 101), document("b", 0.5, 100)];
        assert!(compare(&reference, &changed, "bpb", 10, 1).is_err());
        let duplicated = vec![document("a", 0.5, 100), document("a", 0.5, 100)];
        assert!(compare(&reference, &duplicated, "bpb", 10, 1).is_err());
    }

    #[test]
    fn the_sign_test_is_exact_on_small_counts() {
        // 5 wins, 0 losses: p = 2 * (1/2)^5 = 0.0625.
        let deltas = [-1.0; 5];
        let test = sign_test(&deltas);
        assert!((test.p_two_sided - 0.0625).abs() < 1e-12);
        // 3 wins, 3 losses: p = 1.
        let deltas = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        assert!((sign_test(&deltas).p_two_sided - 1.0).abs() < 1e-12);
        // 3 wins, 2 losses: 2 * (1 + 5 + 10) / 32 = 1.
        let deltas = [-1.0, -1.0, -1.0, 1.0, 1.0];
        assert!((sign_test(&deltas).p_two_sided - 1.0).abs() < 1e-12);
        // 5 wins, 2 losses: 2 * (1 + 7 + 21) / 128 = 0.453125.
        let deltas = [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0];
        assert!((sign_test(&deltas).p_two_sided - 0.453_125).abs() < 1e-12);
        // 10 wins, 3 losses: 2 * (1 + 13 + 78 + 286) / 8192 = 0.09228515625.
        let mut deltas = vec![-1.0; 10];
        deltas.extend([1.0; 3]);
        assert!((sign_test(&deltas).p_two_sided - 0.092_285_156_25).abs() < 1e-12);
    }

    #[test]
    fn holm_adjusts_a_family_in_input_order() {
        let adjusted = holm(&[0.01, 0.04, 0.03]);
        assert!((adjusted[0] - 0.03).abs() < 1e-12);
        assert!((adjusted[1] - 0.06).abs() < 1e-12);
        assert!((adjusted[2] - 0.06).abs() < 1e-12);
    }

    #[test]
    fn apply_holm_sets_every_adjusted_value() {
        let reference = vec![document("a", 1.0, 100)];
        let candidate = vec![document("a", 0.9, 100)];
        let mut comparisons = vec![
            compare(&reference, &candidate, "bpb", 10, 1).expect("compare"),
            compare(&reference, &candidate, "bpb", 10, 1).expect("compare"),
        ];
        apply_holm(&mut comparisons);
        assert!(
            comparisons
                .iter()
                .all(|comparison| comparison.holm_p.is_some())
        );
    }
}
