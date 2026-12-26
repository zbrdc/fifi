//! Shared model-quality evaluation.
//!
//! One evaluation vocabulary for every model family and backend, so a quality claim means the
//! same thing wherever it is made:
//!
//! - [`metrics`] turns a scored document into bits-per-byte, negative log-likelihood
//!   and perplexity, and aggregates documents into equal-weight domain and corpus summaries.
//! - [`corpus`] reads and verifies versioned corpus manifests, document digests, split isolation
//!   and 13-token-shingle decontamination.
//! - [`stats`] makes document-level paired comparisons: paired bootstrap intervals, exact sign
//!   tests, sign-flip permutation p-values and Holm correction.
//! - [`scorecard`] builds per-domain scorecards and quality/performance/memory/energy Pareto
//!   frontiers.
//! - [`provenance`] records and verifies the identity of one evaluation run: model and tokenizer
//!   hashes, corpus version, engine commit, hardware, configuration and numerical policy.
//! - [`resume`] persists per-document results and shard identity atomically for resumable
//!   and cancellation-safe evaluation.
//!
//! The primary cross-tokenizer measure is bits per byte (bpb): `(-sum log2 p(token)) /
//! UTF-8 bytes of the scored text`.
//! The byte count is a property of the text, not of the tokenizer, so two models with different
//! vocabularies are compared on identical scored bytes. Per-token negative log-likelihood and
//! perplexity are reported beside it. They depend on the tokenizer and are never used for a
//! cross-model ranking.

pub mod corpus;
pub mod metrics;
pub mod provenance;
pub mod resume;
pub mod scorecard;
pub mod sharding;
pub mod stats;

pub use corpus::{
    CorpusManifest, DocumentRecord, containment, decontamination_report, load_corpus,
    record_digest, shingles, verify_corpus,
};
pub use metrics::{CorpusSummary, DocumentMetrics, LN2, SourceSpan, summarize};
pub use provenance::{
    ComparisonMode, CorpusRef, EngineRef, ModelRef, RunRecord, RunResults, ScoringPolicy, ShardRef,
    TokenizerRef, check_comparison_compatibility, evaluate_parity_gate,
    numerical_policy_from_system_engine, placement_policy_from_system_engine,
    representation_policy_of,
};
pub use resume::{
    DOCUMENTS_DIR, RunState, STATE_FILE, SelectionRef, StoredDocument, load_completed, read_json,
    same_corpus, same_policy, validate_state, write_json_atomic,
};
pub use scorecard::{
    GpuSample, ParetoPoint, RunPerformance, Scorecard, integrate_gpu_samples, pareto_frontier,
    parse_nvidia_smi_csv_line, summarize_latencies_ms,
};
pub use sharding::select_shard;
pub use stats::{bootstrap, compare, holm, paired_deltas, sign_test};

/// An evaluation error. The message is the complete, actionable statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError(pub String);

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvalError {}

impl From<std::io::Error> for EvalError {
    fn from(error: std::io::Error) -> Self {
        Self(format!("i/o error: {error}"))
    }
}

pub type EvalResult<T> = Result<T, EvalError>;

/// The schema version of every record this module writes.
pub const SCHEMA_VERSION: u32 = 1;

#[cfg(test)]
mod tests {
    #[test]
    fn an_error_displays_its_message() {
        let error = super::EvalError("corpus digest mismatch".to_string());
        assert_eq!(error.to_string(), "corpus digest mismatch");
    }
}
