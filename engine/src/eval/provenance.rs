//! The identity and provenance of one evaluation run.
//!
//! A measurement is only reproducible when the run names everything that could change it: the
//! exact corpus version and digest, the split, the model and tokenizer hashes, the engine
//! commit, the hardware, the configuration, the numerical policy and the scoring policy. The
//! record is written beside the per-document results and verified before a comparison accepts
//! two runs as matched.
//!
//! Fields the collector cannot know are left `None` rather than filled with a guess; `verify`
//! refuses a record that is missing a required field, so an incomplete run cannot be compared as
//! if it were complete.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{EvalError, EvalResult, SCHEMA_VERSION};

/// The corpus a run scored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusRef {
    pub corpus_id: String,
    pub version: String,
    /// SHA-256 of the corpus document records, from the manifest.
    pub documents_digest: String,
    pub split: String,
    /// Documents in the scored selection. Informational: the digest, not this
    /// count, is the corpus identity, so shards of one corpus may differ here.
    pub documents: u64,
}

/// The model a run scored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelRef {
    /// The model name the server reports.
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// SHA-256 of the model weights file, when the collector hashed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

/// The tokenizer a run scored with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenizerRef {
    /// SHA-256 of the tokenizer file, when the collector hashed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<u64>,
}

/// The engine a run scored with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EngineRef {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirty: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// How the documents were scored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoringPolicy {
    /// `raw`, `path_prefixed` or `repo_pack`: the representation of the scored document.
    pub representation: String,
    /// `full_document` or `scored_tokens`: the byte denominator of bpb.
    pub denominator: String,
    /// The context window of one scoring request.
    pub window_tokens: u32,
    /// Context tokens carried into a later window and masked from the loss.
    pub carry_tokens: u32,
    /// The `top_n` report size requested from the engine. Zero requests no report.
    pub top_n: u32,
    pub include_prompt_logprobs: bool,
    pub split: String,
    pub concurrency: u32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// One deterministic shard of an evaluation run.
///
/// Sharding partitions the selected documents by their sorted id, so a shard is reproducible
/// from the corpus alone and independent jobs on compatible devices can be merged later.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardRef {
    /// Zero-based index of this shard.
    pub index: u32,
    /// Total number of shards the selection was partitioned into.
    pub count: u32,
}

/// One evaluation run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub schema_version: u32,
    pub run_id: String,
    pub created_at: String,
    pub corpus: CorpusRef,
    pub model: ModelRef,
    pub tokenizer: TokenizerRef,
    pub engine: EngineRef,
    /// The hardware the run measured, as the server's `/v1/system` host block reports it.
    pub hardware: serde_json::Value,
    /// The engine configuration the server reported, verbatim.
    pub config: serde_json::Value,
    /// The numerical policy: precision, KV dtype, quantization and any execution switches.
    pub numerical_policy: serde_json::Value,
    pub scoring_policy: ScoringPolicy,
    /// The shard this run scored, when the selection was partitioned across jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard: Option<ShardRef>,
    /// The environment the collector can name without secrets.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub environment: BTreeMap<String, String>,
}

impl RunRecord {
    /// SHA-256 over the canonical JSON of the record.
    pub fn digest(&self) -> String {
        let canonical = serde_json::to_string(self).expect("a run record serializes");
        format!("{:x}", Sha256::digest(canonical.as_bytes()))
    }

    /// Refuses a record that is missing a field a comparison or a report needs.
    pub fn verify(&self) -> EvalResult<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(EvalError(format!(
                "run {} has schema_version {}, not {SCHEMA_VERSION}",
                self.run_id, self.schema_version
            )));
        }
        if self.run_id.trim().is_empty() {
            return Err(EvalError("the run id must not be empty".to_string()));
        }
        if self.corpus.corpus_id.trim().is_empty() || self.corpus.version.trim().is_empty() {
            return Err(EvalError(format!(
                "run {} does not name its corpus id and version",
                self.run_id
            )));
        }
        if self.corpus.documents_digest.len() != 64 {
            return Err(EvalError(format!(
                "run {} does not carry the corpus documents digest",
                self.run_id
            )));
        }
        if self.corpus.split.trim().is_empty() {
            return Err(EvalError(format!(
                "run {} does not name the scored split",
                self.run_id
            )));
        }
        if self.model.name.trim().is_empty() {
            return Err(EvalError(format!(
                "run {} does not name the model",
                self.run_id
            )));
        }
        if self
            .model
            .sha256
            .as_deref()
            .is_none_or(|hash| hash.len() != 64)
        {
            return Err(EvalError(format!(
                "run {} does not carry the model weights hash",
                self.run_id
            )));
        }
        if self
            .tokenizer
            .sha256
            .as_deref()
            .is_none_or(|hash| hash.len() != 64)
        {
            return Err(EvalError(format!(
                "run {} does not carry the tokenizer hash",
                self.run_id
            )));
        }
        if self
            .engine
            .commit
            .as_deref()
            .is_none_or(|commit| commit.len() < 7)
        {
            return Err(EvalError(format!(
                "run {} does not carry the engine commit",
                self.run_id
            )));
        }
        if self.hardware.is_null() {
            return Err(EvalError(format!(
                "run {} does not record the hardware",
                self.run_id
            )));
        }
        if self.config.is_null() {
            return Err(EvalError(format!(
                "run {} does not record the engine configuration",
                self.run_id
            )));
        }
        if self.numerical_policy.is_null() {
            return Err(EvalError(format!(
                "run {} does not record the numerical policy",
                self.run_id
            )));
        }
        Ok(())
    }
}

/// A run record with its per-document results.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunResults {
    pub run: RunRecord,
    pub documents: Vec<super::metrics::DocumentMetrics>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> RunRecord {
        RunRecord {
            schema_version: SCHEMA_VERSION,
            run_id: "run-1".to_string(),
            created_at: "2026-12-11T00:00:00Z".to_string(),
            corpus: CorpusRef {
                corpus_id: "corpus".to_string(),
                version: "1.0.0".to_string(),
                documents_digest: "a".repeat(64),
                split: "qualification".to_string(),
                documents: 2,
            },
            model: ModelRef {
                name: "model-a".to_string(),
                family: Some("qwen3_6".to_string()),
                sha256: Some("b".repeat(64)),
                path: Some("/models/a.gguf".to_string()),
                bytes: Some(1_000),
            },
            tokenizer: TokenizerRef {
                sha256: Some("c".repeat(64)),
                path: Some("/models/tokenizer.json".to_string()),
                vocab_size: Some(248_077),
            },
            engine: EngineRef {
                commit: Some("ed623dea5c".to_string()),
                dirty: Some(false),
                version: Some("0.1.0".to_string()),
            },
            hardware: serde_json::json!({"cpu_threads": 16}),
            config: serde_json::json!({"context_limit": 32768}),
            numerical_policy: serde_json::json!({"activation_dtype": "f32", "kv_dtype": "q8"}),
            scoring_policy: ScoringPolicy {
                representation: "raw".to_string(),
                denominator: "full_document".to_string(),
                window_tokens: 8192,
                carry_tokens: 1024,
                top_n: 0,
                include_prompt_logprobs: false,
                split: "qualification".to_string(),
                concurrency: 1,
                note: String::new(),
            },
            shard: None,
            environment: BTreeMap::new(),
        }
    }

    #[test]
    fn a_complete_record_verifies_and_digests_deterministically() {
        let record = record();
        record.verify().expect("verify");
        assert_eq!(record.digest(), record.clone().digest());
        let mut changed = record.clone();
        changed.run_id = "run-2".to_string();
        assert_ne!(record.digest(), changed.digest());
    }

    #[test]
    fn every_missing_required_field_is_refused() {
        let mut missing_model_hash = record();
        missing_model_hash.model.sha256 = None;
        assert!(missing_model_hash.verify().is_err());
        let mut missing_tokenizer_hash = record();
        missing_tokenizer_hash.tokenizer.sha256 = None;
        assert!(missing_tokenizer_hash.verify().is_err());
        let mut missing_commit = record();
        missing_commit.engine.commit = None;
        assert!(missing_commit.verify().is_err());
        let mut missing_hardware = record();
        missing_hardware.hardware = serde_json::Value::Null;
        assert!(missing_hardware.verify().is_err());
        let mut missing_config = record();
        missing_config.config = serde_json::Value::Null;
        assert!(missing_config.verify().is_err());
        let mut missing_policy = record();
        missing_policy.numerical_policy = serde_json::Value::Null;
        assert!(missing_policy.verify().is_err());
    }
}
