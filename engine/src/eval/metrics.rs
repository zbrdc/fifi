//! Bits-per-byte, negative log-likelihood and perplexity for one scored document, and the
//! equal-weight aggregation the corpus report uses.
//!
//! Definitions, fixed here so every caller agrees:
//!
//! - `bits = nll_nats / ln 2`, where `nll_nats` is the sum of `-log p(token)` over the scored
//!   tokens under the raw model distribution (no sampling transform).
//! - `bpb = bits / document_bytes`. `document_bytes` is the UTF-8 length of the document text,
//!   identical for every tokenizer. The first token of a document has no preceding row and is
//!   not scored. Its bytes stay in the denominator. The resulting bias is at most the first
//!   token's byte length and shrinks with document length. Documents shorter than the corpus
//!   minimum are refused by the corpus policy rather than silently biased.
//! - `bpb_scored = bits / scored_bytes`, the denominator restricted to the bytes the scored
//!   tokens emit. It is reported for transparency and is not used for cross-model ranking,
//!   because the scored prefix depends on the tokenizer.
//! - `mean_nll_nats = nll_nats / scored_tokens` and `perplexity = exp(mean_nll_nats)` are
//!   tokenizer-dependent and are never compared across models with different vocabularies.
//!
//! Non-finite aggregates are refused, never published: an overflowing perplexity
//! would otherwise serialize as a JSON `null` and read as a missing value.
//!
//! Domain and corpus summaries weight every document equally. The overall score is the
//! equal-weight mean of the domain scores. The equal-weight mean matches the
//! pretraining-validation convention: a domain with longer documents must not dominate the
//! corpus score. Pooled figures (`total bits / total bytes`) are reported beside the
//! equal-weight ones as diagnostics.

use serde::{Deserialize, Serialize};

use super::types::{EvalError, EvalResult};

#[cfg(test)]
pub(crate) mod projection;

/// `ln 2`: the conversion between nats and bits.
pub const LN2: f64 = std::f64::consts::LN_2;

/// The exact UTF-8 byte span `[start_byte, end_byte)` of the corpus document that was scored.
///
/// Under full-document scoring (`plan_chunks`), every token after the single unscored first
/// token is scored through the end of the document. Therefore `start_byte` is the UTF-8 byte
/// length of the unscored first token, `end_byte == document_bytes`, and `end_byte - start_byte == scored_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSpan {
    pub start_byte: u64,
    pub end_byte: u64,
}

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
    /// Under full-document scoring, this field holds the exact UTF-8 byte span `[start_byte, end_byte)`
    /// of the source document that was scored. Cross-tokenizer comparisons require the span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_span: Option<SourceSpan>,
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
    /// This field holds the mean full-vocabulary entropy over the scored tokens, in nats, for a
    /// case in which the engine reported it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_nats: Option<f64>,
    /// How many scoring requests the document needed (one per context window).
    pub chunks: u32,
}

impl DocumentMetrics {
    /// Builds and validates the measures of one document. `bits` is the summed negative
    /// log-likelihood in bits and `entropy_nats` the token-weighted mean entropy over the scored
    /// tokens. `entropy_nats` is weighted by the scored tokens of each chunk by the caller.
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
            source_span: None,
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

    /// Attaches and validates the scored UTF-8 source byte span `[start_byte, end_byte)`.
    pub fn with_source_span(mut self, span: SourceSpan) -> EvalResult<Self> {
        if span.start_byte >= span.end_byte || span.end_byte > self.document_bytes {
            return Err(EvalError(format!(
                "document {}: invalid source span [{}..{}) for {}-byte document",
                self.document_id, span.start_byte, span.end_byte, self.document_bytes
            )));
        }
        if span.end_byte - span.start_byte != self.scored_bytes {
            return Err(EvalError(format!(
                "document {}: source span [{}..{}) covers {} bytes, not {} scored bytes",
                self.document_id,
                span.start_byte,
                span.end_byte,
                span.end_byte - span.start_byte,
                self.scored_bytes
            )));
        }
        self.source_span = Some(span);
        Ok(self)
    }
}

/// The equal-weight summary of one domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainSummary {
    pub domain: String,
    pub documents: usize,
    /// Mean of the document `bpb` values: every document has the same weight.
    pub mean_bpb: f64,
    /// This field holds the mean of the document `bpb_scored` values, for a
    /// corpus in which every document has one.
    pub mean_bpb_scored: Option<f64>,
    /// Mean of the document mean negative log-likelihoods, in nats.
    pub mean_nll_nats: f64,
    /// `exp(mean_nll_nats)` over the document-equal mean.
    pub perplexity: f64,
    /// This field holds the total bits over total document bytes. It is a token-weighted
    /// diagnostic, not the domain score.
    pub pooled_bpb: f64,
    /// This field holds the total bits over total scored bytes. It is a
    /// diagnostic.
    pub pooled_bpb_scored: Option<f64>,
    /// This field holds `exp(total nll_nats / total scored_tokens)`. It is a
    /// token-weighted diagnostic.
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
    /// This field holds the total bits over total document bytes. It is a
    /// pooled diagnostic.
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
    let overall_perplexity = overall_mean_nll_nats.exp();
    let pooled_perplexity = (bits * LN2 / (scored_tokens as f64)).exp();
    if !overall_perplexity.is_finite() || !pooled_perplexity.is_finite() {
        return Err(EvalError(format!(
            "the corpus aggregate perplexity is not finite (macro mean NLL {overall_mean_nll_nats} nats); the run is refused instead of publishing a null"
        )));
    }
    Ok(CorpusSummary {
        overall_bpb,
        overall_bpb_scored,
        overall_mean_nll_nats,
        overall_perplexity,
        pooled_bpb: bits / document_bytes as f64,
        pooled_bpb_scored: (scored_bytes > 0).then(|| bits / scored_bytes as f64),
        pooled_perplexity,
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
    let perplexity = mean_nll_nats.exp();
    let pooled_perplexity = (bits * LN2 / (scored_tokens as f64)).exp();
    if !perplexity.is_finite() || !pooled_perplexity.is_finite() {
        return Err(EvalError(format!(
            "domain {domain}: the aggregate perplexity is not finite (mean NLL {mean_nll_nats} nats over {scored_tokens} scored tokens); the run is refused instead of publishing a null"
        )));
    }
    Ok(DomainSummary {
        domain,
        documents: documents.len(),
        mean_bpb: mean(documents.iter().map(|document| document.bpb).collect()),
        mean_bpb_scored,
        mean_nll_nats,
        perplexity,
        pooled_bpb: bits / document_bytes as f64,
        pooled_bpb_scored: (scored_bytes > 0).then(|| bits / scored_bytes as f64),
        pooled_perplexity,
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

/// This module holds generated aggregation-conservation properties. The shared
/// property harness has not landed on canonical main. The generator, reference
/// model and predicate below are prepared to move into it unchanged. The
/// reference uses deliberately different formulations. The formulations are
/// pooled BPB as a byte-weighted mean of document BPBs, macro BPB by explicit
/// nested accumulation, and pooled perplexity through `exp2`.
#[cfg(test)]
mod aggregation_property_tests {
    use super::*;

    struct Input {
        nll_nats: f64,
        document_bytes: u64,
        scored_bytes: u64,
        tokens: u64,
        scored_tokens: u64,
        domain: &'static str,
    }

    /// Deterministic generated inputs: 1-6 domains, 1-8 documents each, with
    /// valid denominator and token relations.
    fn generated_inputs(seed: u64) -> Vec<Input> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let domains = [
            "general_text",
            "mathematics",
            "private_code",
            "multilingual",
            "structured_data",
            "long_context",
        ];
        let domain_count = 1 + (next() % domains.len() as u64) as usize;
        let mut inputs = Vec::new();
        for domain in &domains[..domain_count] {
            let documents = 1 + (next() % 8) as usize;
            for _ in 0..documents {
                let scored_tokens = 1 + next() % 400;
                let tokens = scored_tokens + 1 + next() % 5;
                let document_bytes = 20 + next() % 20_000;
                let scored_bytes = 1 + next() % document_bytes;
                // Realistic per-token NLL (0.01..=12 nats) scaled by the scored
                // count, so generated aggregates stay finite; the explicit
                // overflow refusal has its own regression below.
                let mean_nll = 0.01 + (next() % 1_200) as f64 / 100.0;
                let nll_nats = mean_nll * scored_tokens as f64;
                inputs.push(Input {
                    nll_nats,
                    document_bytes,
                    scored_bytes,
                    tokens,
                    scored_tokens,
                    domain,
                });
            }
        }
        inputs
    }

    /// One deterministic document from a seed, used by the shared-harness campaign
    /// to grow a corpus one operation at a time.
    fn generated_input(seed: u64) -> Input {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        macro_rules! next {
            () => {{
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            }};
        }
        let domains = [
            "general_text",
            "mathematics",
            "private_code",
            "multilingual",
            "structured_data",
            "long_context",
        ];
        let domain = domains[(next!() % domains.len() as u64) as usize];
        let scored_tokens = 1 + next!() % 400;
        let tokens = scored_tokens + 1 + next!() % 5;
        let document_bytes = 20 + next!() % 20_000;
        let scored_bytes = 1 + next!() % document_bytes;
        let mean_nll = 0.01 + (next!() % 1_200) as f64 / 100.0;
        let nll_nats = mean_nll * scored_tokens as f64;
        Input {
            nll_nats,
            document_bytes,
            scored_bytes,
            tokens,
            scored_tokens,
            domain,
        }
    }

    /// The independent reference, computed from the raw inputs.
    struct Reference {
        macro_bpb: f64,
        macro_bpb_scored: f64,
        macro_mean_nll_nats: f64,
        pooled_bpb: f64,
        pooled_bpb_scored: f64,
        pooled_perplexity: f64,
        bits: f64,
        documents: usize,
        tokens: u64,
        scored_tokens: u64,
        document_bytes: u64,
        scored_bytes: u64,
    }

    fn reference(inputs: &[Input]) -> Reference {
        let bits = |input: &Input| input.nll_nats / LN2;
        let document_bpb = |input: &Input| bits(input) / input.document_bytes as f64;
        let document_bpb_scored = |input: &Input| bits(input) / input.scored_bytes as f64;
        let mut by_domain: std::collections::BTreeMap<&str, Vec<&Input>> =
            std::collections::BTreeMap::new();
        for input in inputs {
            by_domain.entry(input.domain).or_default().push(input);
        }
        let domain_means: Vec<(f64, f64, f64)> = by_domain
            .values()
            .map(|documents| {
                let count = documents.len() as f64;
                (
                    documents.iter().map(|d| document_bpb(d)).sum::<f64>() / count,
                    documents
                        .iter()
                        .map(|d| document_bpb_scored(d))
                        .sum::<f64>()
                        / count,
                    documents
                        .iter()
                        .map(|d| d.nll_nats / d.scored_tokens as f64)
                        .sum::<f64>()
                        / count,
                )
            })
            .collect();
        let domains = domain_means.len() as f64;
        let total_bits: f64 = inputs.iter().map(bits).sum();
        let total_document_bytes: u64 = inputs.iter().map(|d| d.document_bytes).sum::<u64>();
        let total_scored_bytes: u64 = inputs.iter().map(|d| d.scored_bytes).sum::<u64>();
        let pooled_numerator: f64 = inputs
            .iter()
            .map(|d| document_bpb(d) * d.document_bytes as f64)
            .sum();
        let pooled_scored_numerator: f64 = inputs
            .iter()
            .map(|d| document_bpb_scored(d) * d.scored_bytes as f64)
            .sum();
        let total_scored_tokens: u64 = inputs.iter().map(|d| d.scored_tokens).sum::<u64>();
        Reference {
            macro_bpb: domain_means.iter().map(|m| m.0).sum::<f64>() / domains,
            macro_bpb_scored: domain_means.iter().map(|m| m.1).sum::<f64>() / domains,
            macro_mean_nll_nats: domain_means.iter().map(|m| m.2).sum::<f64>() / domains,
            pooled_bpb: pooled_numerator / total_document_bytes as f64,
            pooled_bpb_scored: pooled_scored_numerator / total_scored_bytes as f64,
            pooled_perplexity: 2f64.powf(total_bits / total_scored_tokens as f64),
            bits: total_bits,
            documents: inputs.len(),
            tokens: inputs.iter().map(|d| d.tokens).sum::<u64>(),
            scored_tokens: total_scored_tokens,
            document_bytes: total_document_bytes,
            scored_bytes: total_scored_bytes,
        }
    }

    fn close(left: f64, right: f64) -> bool {
        // Exact equality first: an overflowing perplexity is infinite on both
        // sides, and `inf - inf` would be NaN.
        left == right || (left - right).abs() <= 1e-12 * left.abs().max(right.abs()).max(1.0)
    }

    /// The aggregation invariant, shared by the generated property and its
    /// negative controls: unique documents, per-document conservation, corpus
    /// conservation against the independent reference, and domain sums that
    /// reconstruct the corpus totals.
    fn check_aggregate(
        summary: &CorpusSummary,
        documents: &[DocumentMetrics],
        inputs: &[Input],
    ) -> Result<(), String> {
        let mut ids = std::collections::BTreeSet::new();
        for document in documents {
            if !ids.insert(&document.document_id) {
                return Err(format!("duplicate document {}", document.document_id));
            }
            let expected_bits = document.mean_nll_nats * document.scored_tokens as f64 / LN2;
            if !close(expected_bits, document.bits) {
                return Err(format!(
                    "document {} loses token contributions between bits and mean NLL",
                    document.document_id
                ));
            }
            if !close(document.bits / document.document_bytes as f64, document.bpb) {
                return Err(format!(
                    "document {} computes bpb with the wrong denominator",
                    document.document_id
                ));
            }
            if let Some(scored) = document.bpb_scored
                && !close(document.bits / document.scored_bytes as f64, scored)
            {
                return Err(format!(
                    "document {} computes bpb_scored with the wrong denominator",
                    document.document_id
                ));
            }
        }
        let expected = reference(inputs);
        if !close(summary.overall_bpb, expected.macro_bpb) {
            return Err("the corpus macro BPB does not match the reference".to_string());
        }
        if !close(
            summary.overall_bpb_scored.unwrap_or(f64::NAN),
            expected.macro_bpb_scored,
        ) {
            return Err("the scored macro BPB does not match the reference".to_string());
        }
        if !close(summary.pooled_bpb, expected.pooled_bpb) {
            return Err("the pooled BPB does not match the byte-weighted reference".to_string());
        }
        if !close(
            summary.pooled_bpb_scored.unwrap_or(f64::NAN),
            expected.pooled_bpb_scored,
        ) {
            return Err("the pooled scored BPB does not match the reference".to_string());
        }
        if !close(summary.pooled_perplexity, expected.pooled_perplexity) {
            return Err("the pooled perplexity does not match exp2 of the pooled BPB".to_string());
        }
        if !close(
            summary.overall_perplexity,
            expected.macro_mean_nll_nats.exp(),
        ) {
            return Err("the corpus perplexity does not match the macro mean NLL".to_string());
        }
        if !close(summary.bits, expected.bits) {
            return Err("the corpus bits do not match the sum of document bits".to_string());
        }
        if summary.documents != expected.documents
            || summary.tokens != expected.tokens
            || summary.scored_tokens != expected.scored_tokens
            || summary.document_bytes != expected.document_bytes
            || summary.scored_bytes != expected.scored_bytes
        {
            return Err("the corpus counts do not match the generated inputs".to_string());
        }
        if summary.documents
            != summary
                .domain_summaries
                .iter()
                .map(|d| d.documents)
                .sum::<usize>()
        {
            return Err("an omitted or duplicated domain changed the document count".to_string());
        }
        if !close(
            summary.bits,
            summary.domain_summaries.iter().map(|d| d.bits).sum::<f64>(),
        ) {
            return Err("the domain bits do not reconstruct the corpus bits".to_string());
        }
        if summary.tokens
            != summary
                .domain_summaries
                .iter()
                .map(|d| d.tokens)
                .sum::<u64>()
            || summary.scored_tokens
                != summary
                    .domain_summaries
                    .iter()
                    .map(|d| d.scored_tokens)
                    .sum::<u64>()
            || summary.document_bytes
                != summary
                    .domain_summaries
                    .iter()
                    .map(|d| d.document_bytes)
                    .sum::<u64>()
            || summary.scored_bytes
                != summary
                    .domain_summaries
                    .iter()
                    .map(|d| d.scored_bytes)
                    .sum::<u64>()
        {
            return Err("the domain counts do not reconstruct the corpus counts".to_string());
        }
        Ok(())
    }

    fn build(seed: u64) -> (Vec<Input>, Vec<DocumentMetrics>) {
        let inputs = generated_inputs(seed);
        let documents: Vec<DocumentMetrics> = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                DocumentMetrics::from_nll(
                    format!("doc-{index:04}"),
                    input.domain,
                    "development",
                    None,
                    input.tokens,
                    input.scored_tokens,
                    input.document_bytes,
                    input.scored_bytes,
                    input.nll_nats,
                    None,
                    1,
                )
                .expect("a generated document")
            })
            .collect();
        (inputs, documents)
    }

    #[test]
    fn generated_aggregates_conserve_against_the_reference() {
        for seed in 0..64u64 {
            let (inputs, documents) = build(seed);
            let summary = summarize(&documents).expect("a corpus summary");
            check_aggregate(&summary, &documents, &inputs)
                .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        }
    }

    /// An overflowing perplexity is refused explicitly, never published as a
    /// JSON null. This is a production guard, not a predicate artefact: the
    /// shared-harness campaign first surfaced the infinity case.
    #[test]
    fn an_overflowing_perplexity_is_refused_instead_of_published_as_null() {
        let input = Input {
            nll_nats: 1.0e6,
            document_bytes: 100,
            scored_bytes: 90,
            tokens: 2,
            scored_tokens: 1,
            domain: "general_text",
        };
        let document = DocumentMetrics::from_nll(
            "overflow",
            input.domain,
            "development",
            None,
            input.tokens,
            input.scored_tokens,
            input.document_bytes,
            input.scored_bytes,
            input.nll_nats,
            None,
            1,
        )
        .expect("the document itself is finite");
        let domain_error = summarize_domain(&[&document])
            .expect_err("an overflowing domain perplexity must be refused");
        assert!(
            domain_error.to_string().contains("not finite"),
            "{domain_error}"
        );
        let corpus_error =
            summarize(&[document]).expect_err("an overflowing corpus perplexity must be refused");
        assert!(
            corpus_error.to_string().contains("not finite"),
            "{corpus_error}"
        );
    }

    /// Negative controls: the same predicate must reject a wrong pooled
    /// denominator, a duplicate document, an omitted token contribution and an
    /// omitted domain, proving the generated property is not vacuous.
    #[test]
    fn the_aggregate_predicate_rejects_denominator_duplicate_and_omission_defects() {
        let (inputs, documents) = build(7);
        let summary = summarize(&documents).expect("a corpus summary");
        check_aggregate(&summary, &documents, &inputs)
            .expect("the production aggregate is consistent");

        let mut wrong_denominator = summary.clone();
        let pooled = wrong_denominator.pooled_bpb;
        wrong_denominator.pooled_bpb = wrong_denominator.pooled_bpb_scored.unwrap();
        wrong_denominator.pooled_bpb_scored = Some(pooled);
        assert!(
            check_aggregate(&wrong_denominator, &documents, &inputs).is_err(),
            "a wrong pooled denominator must be rejected"
        );

        let mut duplicated = documents.clone();
        duplicated.push(documents[0].clone());
        let duplicated_summary = summarize(&duplicated).expect("a summary with a duplicate");
        assert!(
            check_aggregate(&duplicated_summary, &duplicated, &inputs).is_err(),
            "a duplicate document must be rejected"
        );

        let mut omitted = documents.clone();
        let dropped_share = (omitted[0].scored_tokens - 1) as f64 / omitted[0].scored_tokens as f64;
        omitted[0].bits *= dropped_share;
        omitted[0].bpb = omitted[0].bits / omitted[0].document_bytes as f64;
        omitted[0].bpb_scored = Some(omitted[0].bits / omitted[0].scored_bytes as f64);
        let omitted_summary = summarize(&omitted).expect("a summary with an omitted token");
        assert!(
            check_aggregate(&omitted_summary, &omitted, &inputs).is_err(),
            "an omitted token contribution must be rejected"
        );

        let mut dropped_domain = summary.clone();
        dropped_domain.domain_summaries.remove(0);
        assert!(
            check_aggregate(&dropped_domain, &documents, &inputs).is_err(),
            "an omitted domain must be rejected"
        );
    }
    /// The same invariant driven through the shared property harness: a
    /// `SequenceModel` whose operations add one generated document at a time,
    /// checked after every operation, with rotating seeds, ddmin reduction on
    /// failure and a `PropertyRun` receipt.
    #[test]
    fn aggregation_conservation_shared_property_campaign() {
        use crate::property::model::{SequenceModel, run_sequence};
        use crate::property::report::{
            PropertyRun, bounded_cases, replay_hint, rotating_seed, stable_seed, started,
        };
        use crate::property::shrink::ddmin;

        #[derive(Default)]
        struct AggregationModel {
            inputs: Vec<Input>,
            documents: Vec<DocumentMetrics>,
        }

        impl SequenceModel for AggregationModel {
            type Op = u64;

            fn apply(&mut self, op: &u64) -> Result<(), String> {
                let input = generated_input(*op);
                let document = DocumentMetrics::from_nll(
                    format!("doc-{}", self.documents.len()),
                    input.domain,
                    "development",
                    None,
                    input.tokens,
                    input.scored_tokens,
                    input.document_bytes,
                    input.scored_bytes,
                    input.nll_nats,
                    None,
                    1,
                )
                .map_err(|error| error.to_string())?;
                self.inputs.push(input);
                self.documents.push(document);
                Ok(())
            }

            fn check(&self) -> Result<(), String> {
                let summary = summarize(&self.documents).map_err(|error| error.to_string())?;
                check_aggregate(&summary, &self.documents, &self.inputs)
            }
        }

        let seed = stable_seed("eval.aggregation.conservation");
        let cases = bounded_cases();
        let started = started();
        let mut documents_added = 0u64;
        for case in 0..cases {
            let mut model = AggregationModel::default();
            let ops: Vec<u64> = (0..8)
                .map(|index| {
                    rotating_seed("eval.aggregation.conservation", u64::from(case) * 8 + index)
                })
                .collect();
            if let Err(failure) = run_sequence(&mut model, &ops) {
                let minimized = ddmin(&ops, |sequence| {
                    let mut fresh = AggregationModel::default();
                    run_sequence(&mut fresh, sequence).is_err()
                });
                panic!(
                    "{failure}; minimized {:?} (attempts {}); {}",
                    minimized.value,
                    minimized.attempts,
                    replay_hint("eval.aggregation.conservation", seed, &minimized.value)
                );
            }
            documents_added += model.documents.len() as u64;
        }
        PropertyRun::new(
            "eval.aggregation.conservation",
            seed,
            cases,
            started.elapsed(),
            vec![("documents", documents_added)],
        )
        .finish();
    }
}
