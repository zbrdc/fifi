//! Bits-per-byte, negative log-likelihood and perplexity for one scored document, and the
//! equal-weight aggregation the corpus report uses.
//!
//! Definitions, fixed here so every caller agrees:
//!
//! - `bits = nll_nats / ln 2`, where `nll_nats` is the sum of `-log p(token)` over the scored
//!   tokens under the raw model distribution (no sampling transform).
//! - `bpb = bits / document_bytes`. `document_bytes` is the UTF-8 length of the document text,
//!   identical for every tokenizer. The first token of a document has no preceding row and is
//!   not scored; its bytes stay in the denominator. The resulting bias is at most the first
//!   token's byte length and shrinks with document length; documents shorter than the corpus
//!   minimum are refused by the corpus policy rather than silently biased.
//! - `bpb_scored = bits / scored_bytes`, the denominator restricted to the bytes the scored
//!   tokens emit. It is reported for transparency and is not used for cross-model ranking,
//!   because the scored prefix depends on the tokenizer.
//! - `mean_nll_nats = nll_nats / scored_tokens` and `perplexity = exp(mean_nll_nats)` are
//!   tokenizer-dependent and are never compared across models with different vocabularies.
//!
//! Domain and corpus summaries weight every document equally. The overall score is the
//! equal-weight mean of the domain scores, matching the pretraining-validation convention:
//! a domain with longer documents must not dominate the corpus score. Pooled figures
//! (`total bits / total bytes`) are reported beside the equal-weight ones as diagnostics.

use serde::{Deserialize, Serialize};

use super::{EvalError, EvalResult};

/// `ln 2`: the conversion between nats and bits.
pub const LN2: f64 = std::f64::consts::LN_2;

/// The quality measures of one scored document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DocumentMetrics {
    /// The stable corpus document id.
    pub document_id: String,
    pub domain: String,
    pub split: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Every token of the document, including the unscored first token and any carry prompt.
    pub tokens: u64,
    /// Tokens that received a log-probability.
    pub scored_tokens: u64,
    /// The UTF-8 byte denominator of `bpb`: the whole document text under the default
    /// `full_document` policy, the scored bytes under `scored_tokens`.
    pub document_bytes: u64,
    /// UTF-8 bytes emitted by the scored tokens.
    pub scored_bytes: u64,
    /// `nll_nats / ln 2`.
    pub bits: f64,
    /// `bits / document_bytes`.
    pub bpb: f64,
    /// `bits / scored_bytes`.
    pub bpb_scored: Option<f64>,
    /// `nll_nats / scored_tokens`, in nats.
    pub mean_nll_nats: f64,
    /// `exp(mean_nll_nats)`.
    pub perplexity: f64,
    /// Mean full-vocabulary entropy over the scored tokens, in nats, when the engine reported it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_nats: Option<f64>,
    /// How many scoring requests the document needed (one per context window).
    pub chunks: u32,
}

impl DocumentMetrics {
    /// Builds and validates the measures of one document. `bits` is the summed negative
    /// log-likelihood in bits and `entropy_nats` the token-weighted mean entropy over the scored
    /// tokens; `entropy_nats` is weighted by the scored tokens of each chunk by the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        document_id: impl Into<String>,
        domain: impl Into<String>,
        split: impl Into<String>,
        language: Option<String>,
        tokens: u64,
        scored_tokens: u64,
        document_bytes: u64,
        scored_bytes: u64,
        bits: f64,
        entropy_nats: Option<f64>,
        chunks: u32,
    ) -> EvalResult<Self> {
        let document_id = document_id.into();
        let domain = domain.into();
        let split = split.into();
        if document_id.is_empty() || domain.is_empty() || split.is_empty() {
            return Err(EvalError(
                "document id, domain and split must not be empty".to_string(),
            ));
        }
        if document_bytes == 0 {
            return Err(EvalError(format!(
                "document {document_id}: the document has no UTF-8 bytes"
            )));
        }
        if scored_tokens == 0 {
            return Err(EvalError(format!(
                "document {document_id}: no token was scored"
            )));
        }
        if scored_tokens >= tokens {
            return Err(EvalError(format!(
                "document {document_id}: {scored_tokens} scored tokens of {tokens} leaves no unscored context token"
            )));
        }
        if scored_bytes == 0 || scored_bytes > document_bytes {
            return Err(EvalError(format!(
                "document {document_id}: {scored_bytes} scored bytes outside 1..={document_bytes}"
            )));
        }
        if !bits.is_finite() || bits < 0.0 {
            return Err(EvalError(format!(
                "document {document_id}: bits must be a finite non-negative number, got {bits}"
            )));
        }
        if let Some(entropy) = entropy_nats
            && !entropy.is_finite()
        {
            return Err(EvalError(format!(
                "document {document_id}: entropy must be finite, got {entropy}"
            )));
        }
        if chunks == 0 {
            return Err(EvalError(format!(
                "document {document_id}: chunks must be at least one"
            )));
        }
        let bits_per_token = bits * LN2 / scored_tokens as f64;
        Ok(Self {
            document_id,
            domain,
            split,
            language,
            tokens,
            scored_tokens,
            document_bytes,
            scored_bytes,
            bits,
            bpb: bits / document_bytes as f64,
            bpb_scored: Some(bits / scored_bytes as f64),
            mean_nll_nats: bits_per_token,
            perplexity: bits_per_token.exp(),
            entropy_nats,
            chunks,
        })
    }

    /// Builds the measures from a summed negative log-likelihood in nats.
    #[allow(clippy::too_many_arguments)]
    pub fn from_nll(
        document_id: impl Into<String>,
        domain: impl Into<String>,
        split: impl Into<String>,
        language: Option<String>,
        tokens: u64,
        scored_tokens: u64,
        document_bytes: u64,
        scored_bytes: u64,
        nll_nats: f64,
        entropy_nats: Option<f64>,
        chunks: u32,
    ) -> EvalResult<Self> {
        Self::new(
            document_id,
            domain,
            split,
            language,
            tokens,
            scored_tokens,
            document_bytes,
            scored_bytes,
            nll_nats / LN2,
            entropy_nats,
            chunks,
        )
    }
}

/// The equal-weight summary of one domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainSummary {
    pub domain: String,
    pub documents: usize,
    /// Mean of the document `bpb` values: every document has the same weight.
    pub mean_bpb: f64,
    /// Mean of the document `bpb_scored` values, present when every document has one.
    pub mean_bpb_scored: Option<f64>,
    /// Mean of the document mean negative log-likelihoods, in nats.
    pub mean_nll_nats: f64,
    /// `exp(mean_nll_nats)` over the document-equal mean.
    pub perplexity: f64,
    /// Total bits over total document bytes; a token-weighted diagnostic, not the domain score.
    pub pooled_bpb: f64,
    /// Total bits over total scored bytes; a diagnostic.
    pub pooled_bpb_scored: Option<f64>,
    /// `exp(total nll_nats / total scored_tokens)`; a token-weighted diagnostic.
    pub pooled_perplexity: f64,
    pub tokens: u64,
    pub scored_tokens: u64,
    pub document_bytes: u64,
    pub scored_bytes: u64,
    pub bits: f64,
}

/// The equal-weight summary of a corpus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusSummary {
    /// Equal-weight mean of the domain `mean_bpb` values.
    pub overall_bpb: f64,
    pub overall_bpb_scored: Option<f64>,
    pub overall_mean_nll_nats: f64,
    pub overall_perplexity: f64,
    /// Total bits over total document bytes; a pooled diagnostic.
    pub pooled_bpb: f64,
    pub pooled_bpb_scored: Option<f64>,
    pub pooled_perplexity: f64,
    pub documents: usize,
    pub domains: usize,
    pub tokens: u64,
    pub scored_tokens: u64,
    pub document_bytes: u64,
    pub scored_bytes: u64,
    pub bits: f64,
    pub domain_summaries: Vec<DomainSummary>,
}

/// Summarizes documents with equal document weight inside each domain and equal domain weight
/// in the overall score. Domains are sorted by name, so the summary is deterministic.
pub fn summarize(documents: &[DocumentMetrics]) -> EvalResult<CorpusSummary> {
    if documents.is_empty() {
        return Err(EvalError("the corpus run scored no documents".to_string()));
    }
    let mut by_domain: std::collections::BTreeMap<&str, Vec<&DocumentMetrics>> =
        std::collections::BTreeMap::new();
    for document in documents {
        by_domain
            .entry(&document.domain)
            .or_default()
            .push(document);
    }
    let domain_summaries: Vec<DomainSummary> = by_domain
        .values()
        .map(|documents| summarize_domain(documents))
        .collect::<EvalResult<_>>()?;
    let documents_count: usize = domain_summaries.iter().map(|domain| domain.documents).sum();
    let tokens: u64 = domain_summaries.iter().map(|domain| domain.tokens).sum();
    let scored_tokens: u64 = domain_summaries
        .iter()
        .map(|domain| domain.scored_tokens)
        .sum();
    let document_bytes: u64 = domain_summaries
        .iter()
        .map(|domain| domain.document_bytes)
        .sum();
    let scored_bytes: u64 = domain_summaries
        .iter()
        .map(|domain| domain.scored_bytes)
        .sum();
    let bits: f64 = domain_summaries.iter().map(|domain| domain.bits).sum();
    let domains = domain_summaries.len() as f64;
    let overall_bpb = domain_summaries
        .iter()
        .map(|domain| domain.mean_bpb)
        .sum::<f64>()
        / domains;
    let overall_bpb_scored = if domain_summaries
        .iter()
        .all(|domain| domain.mean_bpb_scored.is_some())
    {
        Some(
            domain_summaries
                .iter()
                .map(|domain| domain.mean_bpb_scored.unwrap_or(f64::NAN))
                .sum::<f64>()
                / domains,
        )
    } else {
        None
    };
    let overall_mean_nll_nats = domain_summaries
        .iter()
        .map(|domain| domain.mean_nll_nats)
        .sum::<f64>()
        / domains;
    Ok(CorpusSummary {
        overall_bpb,
        overall_bpb_scored,
        overall_mean_nll_nats,
        overall_perplexity: overall_mean_nll_nats.exp(),
        pooled_bpb: bits / document_bytes as f64,
        pooled_bpb_scored: (scored_bytes > 0).then(|| bits / scored_bytes as f64),
        pooled_perplexity: (bits * LN2 / (scored_tokens as f64)).exp(),
        documents: documents_count,
        domains: domain_summaries.len(),
        tokens,
        scored_tokens,
        document_bytes,
        scored_bytes,
        bits,
        domain_summaries,
    })
}

/// Summarizes one domain's documents with equal document weight.
pub fn summarize_domain(documents: &[&DocumentMetrics]) -> EvalResult<DomainSummary> {
    if documents.is_empty() {
        return Err(EvalError(
            "a domain summary needs at least one document".to_string(),
        ));
    }
    let count = documents.len() as f64;
    let domain = documents[0].domain.clone();
    if let Some(other) = documents.iter().find(|document| document.domain != domain) {
        return Err(EvalError(format!(
            "domain summary mixed {} with {}",
            domain, other.domain
        )));
    }
    let mean = |values: Vec<f64>| values.iter().sum::<f64>() / count;
    let tokens: u64 = documents.iter().map(|document| document.tokens).sum();
    let scored_tokens: u64 = documents
        .iter()
        .map(|document| document.scored_tokens)
        .sum();
    let document_bytes: u64 = documents
        .iter()
        .map(|document| document.document_bytes)
        .sum();
    let scored_bytes: u64 = documents.iter().map(|document| document.scored_bytes).sum();
    let bits: f64 = documents.iter().map(|document| document.bits).sum();
    let mean_bpb_scored = if documents
        .iter()
        .all(|document| document.bpb_scored.is_some())
    {
        Some(mean(
            documents
                .iter()
                .map(|document| document.bpb_scored.unwrap_or(f64::NAN))
                .collect(),
        ))
    } else {
        None
    };
    let mean_nll_nats = mean(
        documents
            .iter()
            .map(|document| document.mean_nll_nats)
            .collect(),
    );
    Ok(DomainSummary {
        domain,
        documents: documents.len(),
        mean_bpb: mean(documents.iter().map(|document| document.bpb).collect()),
        mean_bpb_scored,
        mean_nll_nats,
        perplexity: mean_nll_nats.exp(),
        pooled_bpb: bits / document_bytes as f64,
        pooled_bpb_scored: (scored_bytes > 0).then(|| bits / scored_bytes as f64),
        pooled_perplexity: (bits * LN2 / (scored_tokens as f64)).exp(),
        tokens,
        scored_tokens,
        document_bytes,
        scored_bytes,
        bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(
        id: &str,
        domain: &str,
        bits: f64,
        document_bytes: u64,
        scored_bytes: u64,
        tokens: u64,
        scored_tokens: u64,
    ) -> DocumentMetrics {
        DocumentMetrics::new(
            id,
            domain,
            "qualification",
            Some("en".to_string()),
            tokens,
            scored_tokens,
            document_bytes,
            scored_bytes,
            bits,
            Some(1.0),
            1,
        )
        .expect("document")
    }

    #[test]
    fn bits_per_byte_uses_the_whole_document_denominator() {
        let document = document("d", "code", 8.0, 16, 15, 10, 9);
        assert!((document.bpb - 0.5).abs() < 1e-12);
        assert!((document.bpb_scored.unwrap() - 8.0 / 15.0).abs() < 1e-12);
        assert!((document.mean_nll_nats - 8.0 * LN2 / 9.0).abs() < 1e-12);
        assert!((document.perplexity - (8.0 * LN2 / 9.0).exp()).abs() < 1e-12);
    }

    #[test]
    fn an_impossible_measure_is_refused() {
        assert!(
            DocumentMetrics::new("d", "code", "q", None, 10, 10, 10, 10, 1.0, None, 1).is_err()
        );
        assert!(DocumentMetrics::new("d", "code", "q", None, 10, 0, 10, 10, 1.0, None, 1).is_err());
        assert!(DocumentMetrics::new("d", "code", "q", None, 10, 9, 10, 11, 1.0, None, 1).is_err());
        assert!(DocumentMetrics::new("d", "code", "q", None, 10, 9, 10, 0, 1.0, None, 1).is_err());
        assert!(
            DocumentMetrics::new("d", "code", "q", None, 10, 9, 10, 10, -1.0, None, 1).is_err()
        );
        assert!(
            DocumentMetrics::new("d", "code", "q", None, 10, 9, 10, 10, f64::NAN, None, 1).is_err()
        );
        assert!(DocumentMetrics::new("d", "code", "q", None, 10, 9, 10, 10, 1.0, None, 0).is_err());
    }

    #[test]
    fn domains_are_document_weighted_and_the_corpus_is_domain_weighted() {
        // Domain "a": two documents of 1 byte each, 1 bit each -> mean bpb 1.0.
        let a1 = document("a1", "a", 1.0, 1, 1, 2, 1);
        let a2 = document("a2", "a", 3.0, 1, 1, 2, 1);
        // Domain "b": one document of 1000 bytes, 500 bits -> bpb 0.5.
        let b1 = document("b1", "b", 500.0, 1000, 999, 1000, 999);
        let summary = summarize(&[a1, a2, b1]).expect("summary");
        assert_eq!(summary.domain_summaries.len(), 2);
        let a = &summary.domain_summaries[0];
        let b = &summary.domain_summaries[1];
        assert_eq!(a.domain, "a");
        assert!((a.mean_bpb - 2.0).abs() < 1e-12);
        assert!((b.mean_bpb - 0.5).abs() < 1e-12);
        // Equal domain weight: (2.0 + 0.5) / 2 = 1.25, not the pooled 504/1002.
        assert!((summary.overall_bpb - 1.25).abs() < 1e-12);
        assert!((summary.pooled_bpb - 504.0 / 1002.0).abs() < 1e-12);
        assert_eq!(summary.documents, 3);
    }

    #[test]
    fn a_mixed_domain_summary_is_refused() {
        let a = document("a1", "a", 1.0, 1, 1, 2, 1);
        let b = document("b1", "b", 1.0, 1, 1, 2, 1);
        assert!(summarize_domain(&[&a, &b]).is_err());
    }

    #[test]
    fn an_empty_corpus_is_refused() {
        assert!(summarize(&[]).is_err());
    }
}
