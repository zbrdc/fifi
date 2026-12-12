//! Per-domain scorecards and quality/performance/memory/energy Pareto frontiers.
//!
//! A scorecard is the equal-weight domain summary of one run, labelled with the run identity.
//! A Pareto point adds serving cost to quality: bpb (lower is better), tokens per second
//! (higher is better), peak VRAM bytes (lower is better) and energy per token (lower is better).
//! The frontier keeps every point that no other point dominates on the objectives both report.
//! A point with a missing objective is kept apart from the frontier and counted, never silently
//! treated as good or bad on the missing axis.

use serde::{Deserialize, Serialize};

use super::EvalResult;
use super::metrics::{CorpusSummary, DocumentMetrics};

/// The scorecard of one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
    /// The model label recorded by the run.
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_version: Option<String>,
    pub summary: CorpusSummary,
}

impl Scorecard {
    /// Builds a scorecard from a run's documents.
    pub fn new(
        model: impl Into<String>,
        run_id: Option<String>,
        corpus_id: Option<String>,
        corpus_version: Option<String>,
        documents: &[DocumentMetrics],
    ) -> EvalResult<Self> {
        let summary = super::metrics::summarize(documents)?;
        Ok(Self {
            model: model.into(),
            run_id,
            corpus_id,
            corpus_version,
            summary,
        })
    }

    /// Renders the scorecard as a Markdown table, one row per domain plus the overall row.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "# Scorecard: {}\n\nCorpus: {} {}\n\nOverall bpb: {:.6} (equal domain weight), pooled bpb: {:.6}, perplexity: {:.4}\n\n",
            self.model,
            self.corpus_id.as_deref().unwrap_or("-"),
            self.corpus_version.as_deref().unwrap_or("-"),
            self.summary.overall_bpb,
            self.summary.pooled_bpb,
            self.summary.overall_perplexity
        ));
        out.push_str("| Domain | Documents | Mean bpb | Mean NLL (nats) | Perplexity | Pooled bpb | Bits | Bytes |\n");
        out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for domain in &self.summary.domain_summaries {
            out.push_str(&format!(
                "| {} | {} | {:.6} | {:.6} | {:.4} | {:.6} | {:.1} | {} |\n",
                domain.domain,
                domain.documents,
                domain.mean_bpb,
                domain.mean_nll_nats,
                domain.perplexity,
                domain.pooled_bpb,
                domain.bits,
                domain.document_bytes
            ));
        }
        out.push_str(&format!(
            "| **Overall** | {} | {:.6} | {:.6} | {:.4} | {:.6} | {:.1} | {} |\n",
            self.summary.documents,
            self.summary.overall_bpb,
            self.summary.overall_mean_nll_nats,
            self.summary.overall_perplexity,
            self.summary.pooled_bpb,
            self.summary.bits,
            self.summary.document_bytes
        ));
        out
    }
}

/// One point of a quality/cost trade-off.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub label: String,
    /// Bits per byte; lower is better.
    pub quality_bpb: f64,
    /// Scored tokens per second; higher is better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_second: Option<f64>,
    /// Peak device memory in bytes; lower is better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_bytes: Option<u64>,
    /// Joules per scored token; lower is better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_joules_per_token: Option<f64>,
}

/// The result of a Pareto analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParetoResult {
    /// Indices of the frontier points, in input order.
    pub frontier: Vec<usize>,
    /// Indices of points excluded because an objective is missing.
    pub ineligible: Vec<usize>,
}

/// Returns the indices of the points that no other fully-specified point dominates.
///
/// A point dominates another when it is at least as good on every shared objective and strictly
/// better on at least one. Points with a missing objective are ineligible: comparing them on the
/// remaining axes would invent a ranking on the missing axis.
pub fn pareto_frontier(points: &[ParetoPoint]) -> ParetoResult {
    let complete = |point: &ParetoPoint| {
        point.tokens_per_second.is_some()
            && point.peak_memory_bytes.is_some()
            && point.energy_joules_per_token.is_some()
    };
    let mut frontier = Vec::new();
    let mut ineligible = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if !complete(point) {
            ineligible.push(index);
            continue;
        }
        let dominated = points.iter().enumerate().any(|(other_index, other)| {
            other_index != index
                && complete(other)
                && other.quality_bpb <= point.quality_bpb
                && other.tokens_per_second.unwrap_or(f64::NAN)
                    >= point.tokens_per_second.unwrap_or(f64::NAN)
                && other.peak_memory_bytes.unwrap_or(u64::MAX)
                    <= point.peak_memory_bytes.unwrap_or(u64::MAX)
                && other.energy_joules_per_token.unwrap_or(f64::INFINITY)
                    <= point.energy_joules_per_token.unwrap_or(f64::INFINITY)
                && (other.quality_bpb < point.quality_bpb
                    || other.tokens_per_second.unwrap_or(f64::NAN)
                        > point.tokens_per_second.unwrap_or(f64::NAN)
                    || other.peak_memory_bytes.unwrap_or(u64::MAX)
                        < point.peak_memory_bytes.unwrap_or(u64::MAX)
                    || other.energy_joules_per_token.unwrap_or(f64::INFINITY)
                        < point.energy_joules_per_token.unwrap_or(f64::INFINITY))
        });
        if !dominated {
            frontier.push(index);
        }
    }
    ParetoResult {
        frontier,
        ineligible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(domain: &str, bpb: f64, bytes: u64) -> DocumentMetrics {
        DocumentMetrics::new(
            format!("{domain}-doc"),
            domain,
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

    #[test]
    fn a_scorecard_reports_every_domain_and_the_overall_row() {
        let documents = vec![
            document("code", 0.4, 100),
            document("code", 0.6, 100),
            document("prose", 0.8, 100),
        ];
        let scorecard = Scorecard::new(
            "model-a",
            Some("run-1".to_string()),
            Some("corpus".to_string()),
            Some("1.0.0".to_string()),
            &documents,
        )
        .expect("scorecard");
        assert_eq!(scorecard.summary.domain_summaries.len(), 2);
        assert!((scorecard.summary.overall_bpb - 0.65).abs() < 1e-12);
        let markdown = scorecard.to_markdown();
        assert!(markdown.contains("| code |"));
        assert!(markdown.contains("| prose |"));
        assert!(markdown.contains("**Overall**"));
        assert!(markdown.contains("0.650000"));
    }

    #[test]
    fn the_frontier_keeps_only_undominated_points() {
        let points = vec![
            ParetoPoint {
                label: "fast".to_string(),
                quality_bpb: 0.8,
                tokens_per_second: Some(100.0),
                peak_memory_bytes: Some(1_000),
                energy_joules_per_token: Some(0.01),
            },
            ParetoPoint {
                label: "good".to_string(),
                quality_bpb: 0.5,
                tokens_per_second: Some(40.0),
                peak_memory_bytes: Some(1_000),
                energy_joules_per_token: Some(0.02),
            },
            ParetoPoint {
                label: "dominated".to_string(),
                quality_bpb: 0.9,
                tokens_per_second: Some(50.0),
                peak_memory_bytes: Some(2_000),
                energy_joules_per_token: Some(0.03),
            },
            ParetoPoint {
                label: "missing".to_string(),
                quality_bpb: 0.1,
                tokens_per_second: Some(200.0),
                peak_memory_bytes: None,
                energy_joules_per_token: Some(0.01),
            },
        ];
        let result = pareto_frontier(&points);
        assert_eq!(result.frontier, vec![0, 1]);
        assert_eq!(result.ineligible, vec![3]);
    }

    #[test]
    fn a_scorecard_needs_documents() {
        assert!(Scorecard::new("model", None, None, None, &[]).is_err());
    }
}
