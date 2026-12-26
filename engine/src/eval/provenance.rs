//! The identity and provenance of one evaluation run.
//!
//! A measurement is only reproducible with a run that names everything that could change it.
//! Such a run names:
//! - the exact corpus version and digest,
//! - the split,
//! - the model and tokenizer hashes,
//! - the engine commit,
//! - the hardware,
//! - the configuration,
//! - the numerical policy,
//! - and the scoring policy.
//!
//! The record is written beside the per-document results and verified before a comparison
//! accepts two runs as matched.
//!
//! Fields the collector cannot know are left `None` rather than filled with a guess. `verify`
//! refuses a record that is missing a required field, so an incomplete run cannot be compared as
//! though it were complete.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::types::{EvalError, EvalResult, SCHEMA_VERSION};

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
    /// This is the SHA-256 of the model weights file. The value is present for
    /// a collector that hashed it.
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
    /// This is the SHA-256 of the tokenizer file. The value is present for a
    /// collector that hashed it.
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
/// Sharding partitions the selected documents by their sorted id. A shard is therefore
/// reproducible from the corpus alone, and independent jobs on compatible devices can be
/// merged later.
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
    /// This is the physical placement, storage, restoration and execution policy (GPU vs
    /// host-backed KV, RAM/NVMe restore, prefix reuse, progressive KV, CoW, graph capture,
    /// context capacity). The policy is kept separate from `numerical_policy`, so
    /// storage/placement effects can be qualified independently from quantization effects.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub placement_policy: serde_json::Value,
    pub scoring_policy: ScoringPolicy,
    /// This is the shard this run scored. The value is present for a selection
    /// that was partitioned across jobs.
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

/// The declared comparison mode of the governed comparison entry point.
///
/// - `SameModel` (`same-model`): strict engine/kernel comparison on the same checkpoint, same
///   tokenizer, and identical `numerical_policy`. Any undeclared precision or KV-cache difference
///   is refused.
/// - `SameRepresentation` (`same-representation`): declared placement/storage/restoration
///   comparison on the same checkpoint, same tokenizer, and identical precision/KV
///   representation. This mode refuses any quantization/precision drift while allowing
///   `placement_policy` and `context_limit` to differ. Examples:
///   - GPU-resident vs host-backed KV.
///   - Uninterrupted vs RAM/NVMe-restored.
///   - Shared vs independent prefix.
///   - Progressive KV growth/contraction.
///   - CoW concurrent.
///   - Graph vs eager.
///   - Different context-capacity placement tiers.
/// - `CrossPrecision` (`cross-precision`): declared precision comparison on the same checkpoint
///   and tokenizer. Examples are Hadamard INT8 vs FP16 KV cache, or FP32 vs FP16 activations. This
///   mode requires explicit non-empty `numerical_policy` on both runs and exact same-tokenizer
///   coverage.
/// - `CrossModel` (`cross-model`): declared comparison across different checkpoints
///   or quantization files. Token-denominated metrics and `bpb_scored` are refused across different
///   tokenizers.
///
/// There is no default mode: an undeclared comparison is not valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonMode {
    SameModel,
    SameRepresentation,
    CrossPrecision,
    CrossModel,
}

impl ComparisonMode {
    /// Parses the `--mode` value. There is no default.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "same-model" => Ok(Self::SameModel),
            "same-representation" => Ok(Self::SameRepresentation),
            "cross-precision" => Ok(Self::CrossPrecision),
            "cross-model" => Ok(Self::CrossModel),
            other => Err(format!(
                "--mode must be same-model, same-representation, cross-precision, or cross-model, got '{other}'; an undeclared comparison is not a valid default"
            )),
        }
    }

    /// The wire name of the mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SameModel => "same-model",
            Self::SameRepresentation => "same-representation",
            Self::CrossPrecision => "cross-precision",
            Self::CrossModel => "cross-model",
        }
    }
}

/// Projects a `numerical_policy` object onto its numerical-representation keys (precision,
/// weight/activation/accumulation/KV/recurrent representation and transforms), excluding
/// capacity/placement fields (`context_limit`). For that reason, storage/placement
/// comparisons can enforce exact representation equality across different context limits or
/// residency tiers.
pub fn representation_policy_of(
    numerical_policy: &serde_json::Value,
) -> serde_json::Map<String, serde_json::Value> {
    let mut repr = serde_json::Map::new();
    if let Some(obj) = numerical_policy.as_object() {
        for (key, value) in obj {
            if key != "context_limit" {
                repr.insert(key.clone(), value.clone());
            }
        }
    }
    repr
}

/// Validates and enforces `numerical_policy` compatibility for the declared comparison mode.
fn check_numerical_policy_compatibility(
    reference: &RunResults,
    candidate: &RunResults,
    mode: ComparisonMode,
) -> Result<(), String> {
    let ref_obj = reference
        .run
        .numerical_policy
        .as_object()
        .filter(|obj| !obj.is_empty())
        .ok_or_else(|| {
            "the reference run must record a non-empty numerical_policy object".to_string()
        })?;
    let cand_obj = candidate
        .run
        .numerical_policy
        .as_object()
        .filter(|obj| !obj.is_empty())
        .ok_or_else(|| {
            "the candidate run must record a non-empty numerical_policy object".to_string()
        })?;
    if matches!(mode, ComparisonMode::SameModel) && ref_obj != cand_obj {
        let mut keys: Vec<&str> = ref_obj
            .keys()
            .chain(cand_obj.keys())
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let differing: Vec<&str> = keys
            .into_iter()
            .filter(|key| ref_obj.get(*key) != cand_obj.get(*key))
            .collect();
        return Err(format!(
            "a same-model comparison requires matching numerical_policy (differs on: {}); declare --mode cross-precision to compare precision or KV-cache configurations on the same checkpoint",
            differing.join(", ")
        ));
    }
    if matches!(mode, ComparisonMode::SameRepresentation) {
        let ref_repr = representation_policy_of(&reference.run.numerical_policy);
        let cand_repr = representation_policy_of(&candidate.run.numerical_policy);
        if ref_repr.is_empty() || cand_repr.is_empty() {
            return Err(
                "a same-representation placement comparison requires both runs to record at least one non-empty precision or KV-representation key in numerical_policy (beyond context_limit)"
                    .to_string(),
            );
        }
        if ref_repr != cand_repr {
            let mut keys: Vec<&str> = ref_repr
                .keys()
                .chain(cand_repr.keys())
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            keys.dedup();
            let differing: Vec<&str> = keys
                .into_iter()
                .filter(|key| ref_repr.get(*key) != cand_repr.get(*key))
                .collect();
            return Err(format!(
                "a same-representation placement comparison requires matching precision and KV representation (differs on: {}); declare --mode cross-precision to compare different quantization or KV formats",
                differing.join(", ")
            ));
        }
    }
    Ok(())
}

/// Exact-parity and absolute-tolerance summary over paired per-document deltas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    pub exact_parity_required: bool,
    pub max_abs_limit: Option<f64>,
    pub max_abs_delta: f64,
    pub worst_document_id: Option<String>,
    pub exact_docs: usize,
    pub total_docs: usize,
    pub exact_match: bool,
    pub pass: bool,
}

/// Evaluates exact restoration/placement parity (`delta == 0.0`) or a bounded absolute per-document
/// tolerance (`|delta| <= max_abs_limit`) over matched paired document deltas.
pub fn evaluate_parity_gate(
    deltas: &[super::stats::DocumentDelta],
    exact_parity: bool,
    max_abs_limit: Option<f64>,
) -> Result<ParityReport, String> {
    if deltas.is_empty() {
        return Err("cannot evaluate a parity gate over zero documents".to_string());
    }
    if let Some(limit) = max_abs_limit
        && (!limit.is_finite() || limit < 0.0)
    {
        return Err(format!(
            "--max-abs-delta must be a finite non-negative number, got {limit}"
        ));
    }
    let mut max_abs_delta = 0.0f64;
    let mut worst_document_id: Option<String> = None;
    let mut exact_docs = 0usize;
    let mut non_finite = false;
    for item in deltas {
        if !item.delta.is_finite() {
            non_finite = true;
            max_abs_delta = f64::INFINITY;
            worst_document_id = Some(item.document_id.clone());
            continue;
        }
        let abs = item.delta.abs();
        if abs == 0.0 {
            exact_docs += 1;
        }
        if abs > max_abs_delta || (worst_document_id.is_none() && abs == 0.0) {
            max_abs_delta = abs;
            worst_document_id = Some(item.document_id.clone());
        }
    }
    let total_docs = deltas.len();
    let exact_match = !non_finite && exact_docs == total_docs;
    let effective_limit = match (exact_parity, max_abs_limit) {
        (true, Some(limit)) => Some(limit.min(0.0)),
        (true, None) => Some(0.0),
        (false, limit) => limit,
    };
    let pass = !non_finite
        && match effective_limit {
            Some(limit) => max_abs_delta <= limit,
            None => true,
        };
    Ok(ParityReport {
        exact_parity_required: exact_parity,
        max_abs_limit,
        max_abs_delta,
        worst_document_id,
        exact_docs,
        total_docs,
        exact_match,
        pass,
    })
}

fn require_same_model_and_tokenizer(
    reference: &RunResults,
    candidate: &RunResults,
    mode: ComparisonMode,
) -> Result<(), String> {
    let label = mode.as_str();
    let (Some(left), Some(right)) = (
        reference.run.model.sha256.as_deref(),
        candidate.run.model.sha256.as_deref(),
    ) else {
        return Err(format!(
            "a {label} comparison requires both runs to record the model sha256; it is missing on one side"
        ));
    };
    if left != right {
        return Err(format!(
            "a {label} comparison requires the same model: the reference model is {left} and the candidate model is {right}"
        ));
    }
    let (Some(left), Some(right)) = (
        reference.run.tokenizer.sha256.as_deref(),
        candidate.run.tokenizer.sha256.as_deref(),
    ) else {
        return Err(format!(
            "a {label} comparison requires both runs to record the tokenizer sha256; it is missing on one side"
        ));
    };
    if left != right {
        return Err(format!(
            "a {label} comparison requires the same tokenizer: the reference tokenizer is {left} and the candidate tokenizer is {right}"
        ));
    }
    Ok(())
}

/// Whether the paired metric is denominated in tokens rather than bytes.
fn is_token_denominated(metric: &str) -> bool {
    matches!(metric, "mean_nll_nats" | "perplexity")
}

/// The compatibility boundary of the governed comparison entry point.
///
/// Every validation here is a refusal, not a repair. Two runs are comparable only
/// where both scored the same corpus with the same scoring policy over the same
/// effective per-document coverage. Their declared mode must also state what
/// may differ. The policy's numeric fields and `include_prompt_logprobs`
/// determine which bytes are scored, so they are compared and not merely
/// reported.
pub fn check_comparison_compatibility(
    reference: &RunResults,
    candidate: &RunResults,
    metric: &str,
    mode: ComparisonMode,
) -> Result<(), String> {
    let matched = [
        (
            "corpus id",
            reference.run.corpus.corpus_id.clone(),
            candidate.run.corpus.corpus_id.clone(),
        ),
        (
            "corpus version",
            reference.run.corpus.version.clone(),
            candidate.run.corpus.version.clone(),
        ),
        (
            "corpus documents digest",
            reference.run.corpus.documents_digest.clone(),
            candidate.run.corpus.documents_digest.clone(),
        ),
        (
            "split",
            reference.run.corpus.split.clone(),
            candidate.run.corpus.split.clone(),
        ),
        (
            "representation",
            reference.run.scoring_policy.representation.clone(),
            candidate.run.scoring_policy.representation.clone(),
        ),
        (
            "denominator",
            reference.run.scoring_policy.denominator.clone(),
            candidate.run.scoring_policy.denominator.clone(),
        ),
    ];
    for (name, left, right) in matched {
        if left != right {
            return Err(format!(
                "the runs are not matched: the {name} is '{left}' in the reference and '{right}' in the candidate"
            ));
        }
    }
    let policy = [
        (
            "window_tokens",
            reference.run.scoring_policy.window_tokens,
            candidate.run.scoring_policy.window_tokens,
        ),
        (
            "carry_tokens",
            reference.run.scoring_policy.carry_tokens,
            candidate.run.scoring_policy.carry_tokens,
        ),
        (
            "top_n",
            reference.run.scoring_policy.top_n,
            candidate.run.scoring_policy.top_n,
        ),
    ];
    for (name, left, right) in policy {
        if left != right {
            return Err(format!(
                "the runs are not matched: the scoring policy {name} is {left} in the reference and {right} in the candidate; these fields determine which bytes are scored"
            ));
        }
    }
    if reference.run.scoring_policy.include_prompt_logprobs
        != candidate.run.scoring_policy.include_prompt_logprobs
    {
        return Err(
            "the runs are not matched: include_prompt_logprobs differs between the reference and the candidate; it changes which tokens are scored"
                .to_string(),
        );
    }
    check_numerical_policy_compatibility(reference, candidate, mode)?;
    let coverage_mode = match mode {
        ComparisonMode::SameModel
        | ComparisonMode::SameRepresentation
        | ComparisonMode::CrossPrecision => {
            require_same_model_and_tokenizer(reference, candidate, mode)?;
            super::stats::CoverageMode::SameTokenizer
        }
        ComparisonMode::CrossModel => {
            let same_tokenizer = match (
                reference.run.tokenizer.sha256.as_deref(),
                candidate.run.tokenizer.sha256.as_deref(),
            ) {
                (Some(left), Some(right)) => left == right,
                _ => false,
            };
            if same_tokenizer {
                super::stats::CoverageMode::SameTokenizer
            } else {
                if is_token_denominated(metric) {
                    return Err(format!(
                        "the metric '{metric}' is denominated in tokens and the runs do not share a tokenizer; a token-denominated comparison across tokenizers is not defined — compare full-document bpb or declare a same-model comparison over one tokenizer"
                    ));
                }
                if metric == "bpb_scored" {
                    return Err(
                        "the metric 'bpb_scored' uses scored_bytes, which depends on each tokenizer's unscored first token; cross-tokenizer ranking requires full-document 'bpb'"
                            .to_string(),
                    );
                }
                if reference.run.scoring_policy.denominator != "full_document" {
                    return Err(format!(
                        "a cross-tokenizer comparison requires denominator 'full_document' (got '{}'), because 'scored_tokens' makes the byte denominator tokenizer-dependent",
                        reference.run.scoring_policy.denominator
                    ));
                }
                super::stats::CoverageMode::CrossTokenizer {
                    raw_representation: reference.run.scoring_policy.representation == "raw",
                }
            }
        }
    };
    super::stats::check_scoring_coverage(&reference.documents, &candidate.documents, coverage_mode)
        .map_err(|error| error.to_string())
}

fn is_numerical_policy_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "compile"
            | "weight_format"
            | "kv_dtype"
            | "kv_format"
            | "kv_transform"
            | "kv_mode"
            | "kv_quant"
            | "kv_precision"
            | "kv_hadamard"
            | "activation_dtype"
            | "accumulation_dtype"
            | "residual_dtype"
            | "recurrent_dtype"
            | "precision"
            | "quantization"
            | "hadamard"
            | "fifi_step_kv_format"
            | "fifi_kv_hadamard"
            | "loop_passes"
            | "recurrent_depth"
    ) {
        return true;
    }
    if lower.ends_with("_dtype")
        || lower.ends_with("_precision")
        || lower.ends_with("_quant")
        || lower.ends_with("_quantization")
        || lower.ends_with("_transform")
        || lower.ends_with("_hadamard")
    {
        return true;
    }
    lower.split('_').any(|token| {
        matches!(
            token,
            "fp16"
                | "bf16"
                | "f16"
                | "fp8"
                | "mxfp8"
                | "fp4"
                | "nvfp4"
                | "mxfp4"
                | "q8"
                | "q4"
                | "int8"
                | "int4"
        )
    })
}

/// Extracts a run's resolved numerical policy from an engine row returned by `GET /v1/system`.
///
/// Consumes the authoritative `/v1/system` `settings` array (`Vec<EffectiveSetting>` with
/// `{key, value, origin}` rows, skipping `ignored_on_this_backend` entries) without duplicating
/// the server schema, while retaining support for map-shaped `settings` payloads.
pub fn numerical_policy_from_system_engine(engine: &serde_json::Value) -> serde_json::Value {
    let mut policy = serde_json::Map::new();
    match engine.get("settings") {
        Some(serde_json::Value::Array(rows)) => {
            for row in rows {
                if row.get("origin").and_then(serde_json::Value::as_str)
                    == Some("ignored_on_this_backend")
                {
                    continue;
                }
                if let (Some(key), Some(value)) = (
                    row.get("key").and_then(serde_json::Value::as_str),
                    row.get("value"),
                ) && !value.is_null()
                    && is_numerical_policy_key(key)
                {
                    policy.insert(key.to_string(), value.clone());
                }
            }
        }
        Some(serde_json::Value::Object(settings)) => {
            for (key, value) in settings {
                if !value.is_null() && is_numerical_policy_key(key) {
                    policy.insert(key.clone(), value.clone());
                }
            }
        }
        _ => {}
    }
    if let Some(context_limit) = engine.get("context_limit")
        && !context_limit.is_null()
    {
        policy.insert("context_limit".to_string(), context_limit.clone());
    }
    if let Some(kv_dtypes) = engine.pointer("/capabilities/kv_dtypes")
        && !kv_dtypes.is_null()
    {
        policy.insert("kv_dtypes".to_string(), kv_dtypes.clone());
    }
    for key in ["kv_format", "kv_transform"] {
        if !policy.contains_key(key)
            && let Some(value) = engine.get(key)
            && !value.is_null()
        {
            policy.insert(key.to_string(), value.clone());
        }
    }
    serde_json::Value::Object(policy)
}

fn is_placement_policy_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    if is_numerical_policy_key(&lower) {
        return false;
    }
    if matches!(
        lower.as_str(),
        "capture"
            | "prefix_reuse"
            | "prefix_store_entries"
            | "kv_disk_tier"
            | "kv_cache"
            | "session_park"
            | "progressive_kv"
            | "host_kv"
            | "cow"
            | "graph_capture"
            | "cuda_graph"
            | "context_limit"
    ) {
        return true;
    }
    lower.starts_with("honeycomb")
        || lower.starts_with("residency")
        || lower.starts_with("sero")
        || lower.starts_with("kv_tier")
        || lower.starts_with("kv_park")
        || lower.starts_with("kv_restore")
        || lower.starts_with("kv_offload")
        || lower.starts_with("prefix_")
        || lower.starts_with("placement")
        || lower.ends_with("_residency")
        || lower.ends_with("_placement")
        || lower.ends_with("_graph")
        || lower.ends_with("_tier")
}

/// Extracts a run's physical placement, storage, restoration and execution-mode policy from an
/// engine row returned by `GET /v1/system`, separate from [`numerical_policy_from_system_engine`].
pub fn placement_policy_from_system_engine(
    engine: &serde_json::Value,
    declared_scenario: Option<&str>,
) -> Result<serde_json::Value, String> {
    let mut policy = serde_json::Map::new();
    match engine.get("settings") {
        Some(serde_json::Value::Array(rows)) => {
            for row in rows {
                if row.get("origin").and_then(serde_json::Value::as_str)
                    == Some("ignored_on_this_backend")
                {
                    continue;
                }
                if let (Some(key), Some(value)) = (
                    row.get("key").and_then(serde_json::Value::as_str),
                    row.get("value"),
                ) && !value.is_null()
                    && is_placement_policy_key(key)
                {
                    policy.insert(key.to_string(), value.clone());
                }
            }
        }
        Some(serde_json::Value::Object(settings)) => {
            for (key, value) in settings {
                if !value.is_null() && is_placement_policy_key(key) {
                    policy.insert(key.clone(), value.clone());
                }
            }
        }
        _ => {}
    }
    if let Some(context_limit) = engine.get("context_limit")
        && !context_limit.is_null()
    {
        policy.insert("context_limit".to_string(), context_limit.clone());
    }
    if let Some(prefix_reuse) = engine.pointer("/capabilities/prefix_reuse")
        && !prefix_reuse.is_null()
    {
        policy.insert("prefix_reuse".to_string(), prefix_reuse.clone());
    }
    if let Some(scenario) = declared_scenario {
        let trimmed = scenario.trim();
        if trimmed.is_empty() {
            return Err("--placement-scenario must not be empty".to_string());
        }
        policy.insert(
            "scenario".to_string(),
            serde_json::Value::String(trimmed.to_string()),
        );
    }
    Ok(serde_json::Value::Object(policy))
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
            placement_policy: serde_json::json!({"prefix_reuse": false, "context_limit": 32768}),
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

    use crate::eval::metrics::{DocumentMetrics, SourceSpan};

    fn results(record: RunRecord) -> RunResults {
        RunResults {
            run: record,
            documents: vec![
                DocumentMetrics::from_nll(
                    "doc-1",
                    "general_text",
                    "qualification",
                    None,
                    21,
                    20,
                    120,
                    110,
                    10.0,
                    None,
                    1,
                )
                .expect("document")
                .with_source_span(SourceSpan {
                    start_byte: 10,
                    end_byte: 120,
                })
                .expect("span"),
                DocumentMetrics::from_nll(
                    "doc-2",
                    "general_text",
                    "qualification",
                    None,
                    31,
                    30,
                    220,
                    210,
                    20.0,
                    None,
                    1,
                )
                .expect("document")
                .with_source_span(SourceSpan {
                    start_byte: 10,
                    end_byte: 220,
                })
                .expect("span"),
            ],
        }
    }

    /// The mode is declared and has no default: an undeclared comparison is
    /// not a valid comparison.
    #[test]
    fn comparison_modes_are_declared_and_have_no_default() {
        assert_eq!(
            ComparisonMode::parse("same-model").expect("mode"),
            ComparisonMode::SameModel
        );
        assert_eq!(
            ComparisonMode::parse("cross-precision").expect("mode"),
            ComparisonMode::CrossPrecision
        );
        assert_eq!(
            ComparisonMode::parse("cross-model").expect("mode"),
            ComparisonMode::CrossModel
        );
        let error = ComparisonMode::parse("auto").expect_err("there is no default mode");
        assert!(error.contains("undeclared"), "{error}");
        assert!(ComparisonMode::parse("").is_err());
    }

    /// Undeclared numerical-policy differences (e.g., KV dtype or activation dtype)
    /// are refused in `same-model` mode and require explicit `cross-precision` mode
    /// on the same checkpoint and tokenizer; empty or non-object policies are refused.
    #[test]
    fn numerical_policy_differences_require_declared_precision_mode() {
        let reference = results(record());
        let mut hadamard_kv = results(record());
        hadamard_kv.run.numerical_policy =
            serde_json::json!({"activation_dtype": "f32", "kv_dtype": "int8_hadamard"});

        let error = check_comparison_compatibility(
            &reference,
            &hadamard_kv,
            "bpb",
            ComparisonMode::SameModel,
        )
        .expect_err("undeclared numerical_policy diff must refuse in same-model mode");
        assert!(error.contains("kv_dtype"), "{error}");
        assert!(error.contains("cross-precision"), "{error}");

        // Declared cross-precision comparison on identical checkpoint and tokenizer succeeds
        // for all metrics (same tokenizer -> exact coverage).
        for metric in ["bpb", "bpb_scored", "mean_nll_nats", "perplexity"] {
            check_comparison_compatibility(
                &reference,
                &hadamard_kv,
                metric,
                ComparisonMode::CrossPrecision,
            )
            .expect("declared cross-precision comparison must succeed");
        }
        // A/A control with matching numerical_policy also succeeds in cross-precision mode.
        check_comparison_compatibility(
            &reference,
            &results(record()),
            "bpb",
            ComparisonMode::CrossPrecision,
        )
        .expect("matching numerical_policy A/A control must succeed");

        // cross-precision still requires identical model and tokenizer sha256.
        let mut other_model = hadamard_kv.clone();
        other_model.run.model.sha256 = Some("d".repeat(64));
        assert!(
            check_comparison_compatibility(
                &reference,
                &other_model,
                "bpb",
                ComparisonMode::CrossPrecision,
            )
            .is_err(),
            "cross-precision must refuse a different model checkpoint"
        );
        let mut other_tokenizer = hadamard_kv.clone();
        other_tokenizer.run.tokenizer.sha256 = Some("e".repeat(64));
        assert!(
            check_comparison_compatibility(
                &reference,
                &other_tokenizer,
                "bpb",
                ComparisonMode::CrossPrecision,
            )
            .is_err(),
            "cross-precision must refuse a different tokenizer"
        );

        // Empty or non-object numerical_policy must refuse across every mode.
        for bad_policy in [serde_json::json!({}), serde_json::json!("fp16")] {
            let mut bad = results(record());
            bad.run.numerical_policy = bad_policy;
            for mode in [
                ComparisonMode::SameModel,
                ComparisonMode::CrossPrecision,
                ComparisonMode::CrossModel,
            ] {
                assert!(
                    check_comparison_compatibility(&reference, &bad, "bpb", mode).is_err(),
                    "empty or non-object numerical_policy must refuse in {mode:?}"
                );
            }
        }
    }

    /// A same-model comparison is the strict mode: model and tokenizer identity
    /// are enforced, and a missing identity cannot establish it.
    #[test]
    fn a_same_model_comparison_requires_model_and_tokenizer_identity() {
        let reference = results(record());
        let candidate = results(record());
        check_comparison_compatibility(&reference, &candidate, "bpb", ComparisonMode::SameModel)
            .expect("the same model and tokenizer compare");

        let mut other_model = results(record());
        other_model.run.model.sha256 = Some("d".repeat(64));
        let error = check_comparison_compatibility(
            &reference,
            &other_model,
            "bpb",
            ComparisonMode::SameModel,
        )
        .expect_err("a different model must refuse");
        assert!(error.contains("same model"), "{error}");

        let mut other_tokenizer = results(record());
        other_tokenizer.run.tokenizer.sha256 = Some("e".repeat(64));
        assert!(
            check_comparison_compatibility(
                &reference,
                &other_tokenizer,
                "bpb",
                ComparisonMode::SameModel
            )
            .is_err(),
            "a different tokenizer must refuse"
        );

        let mut unknown_model = results(record());
        unknown_model.run.model.sha256 = None;
        assert!(
            check_comparison_compatibility(
                &reference,
                &unknown_model,
                "bpb",
                ComparisonMode::SameModel
            )
            .is_err(),
            "a missing model identity must refuse"
        );
    }

    /// A cross-model comparison across different tokenizers refuses token-denominated
    /// metrics and tokenizer-dependent scored-byte metrics, and accepts full-document
    /// `bpb` even when `scored_tokens` and unscored first-token `scored_bytes` differ.
    #[test]
    fn a_cross_model_comparison_refuses_token_metrics_across_tokenizers() {
        let reference = results(record());
        let mut other = results(record());
        other.run.model.sha256 = Some("d".repeat(64));
        other.run.tokenizer.sha256 = Some("e".repeat(64));
        // Real cross-tokenizer behavior: different token counts and first-token byte lengths,
        // same full-document UTF-8 bytes (120 and 220), raw representation (tokens - scored == 1).
        other.documents = vec![
            DocumentMetrics::from_nll(
                "doc-1",
                "general_text",
                "qualification",
                None,
                18,
                17,
                120,
                114,
                9.5,
                None,
                1,
            )
            .expect("doc-1")
            .with_source_span(SourceSpan {
                start_byte: 6,
                end_byte: 120,
            })
            .expect("span-1"),
            DocumentMetrics::from_nll(
                "doc-2",
                "general_text",
                "qualification",
                None,
                39,
                38,
                220,
                215,
                19.0,
                None,
                1,
            )
            .expect("doc-2")
            .with_source_span(SourceSpan {
                start_byte: 5,
                end_byte: 220,
            })
            .expect("span-2"),
        ];
        for metric in ["perplexity", "mean_nll_nats"] {
            let error = check_comparison_compatibility(
                &reference,
                &other,
                metric,
                ComparisonMode::CrossModel,
            )
            .expect_err("a token metric across tokenizers must refuse");
            assert!(error.contains("token"), "{metric}: {error}");
        }
        let error = check_comparison_compatibility(
            &reference,
            &other,
            "bpb_scored",
            ComparisonMode::CrossModel,
        )
        .expect_err("bpb_scored across tokenizers must refuse");
        assert!(error.contains("bpb_scored"), "{error}");

        let mut scored_denom_ref = reference.clone();
        let mut scored_denom_other = other.clone();
        scored_denom_ref.run.scoring_policy.denominator = "scored_tokens".to_string();
        scored_denom_other.run.scoring_policy.denominator = "scored_tokens".to_string();
        let error = check_comparison_compatibility(
            &scored_denom_ref,
            &scored_denom_other,
            "bpb",
            ComparisonMode::CrossModel,
        )
        .expect_err("scored_tokens denominator across tokenizers must refuse");
        assert!(error.contains("full_document"), "{error}");

        check_comparison_compatibility(&reference, &other, "bpb", ComparisonMode::CrossModel)
            .expect("full-document bpb across tokenizers is legal despite different token counts");

        // Cross-model with the SAME tokenizer keeps strict token and scored-byte equality.
        let mut same_tok_other = other.clone();
        same_tok_other.run.tokenizer.sha256 = reference.run.tokenizer.sha256.clone();
        assert!(
            check_comparison_compatibility(
                &reference,
                &same_tok_other,
                "bpb",
                ComparisonMode::CrossModel,
            )
            .is_err(),
            "cross-model with identical tokenizer must still enforce identical scored tokens/bytes"
        );
    }

    /// Every policy field that determines which bytes are scored is compared,
    /// not merely reported.
    #[test]
    fn the_comparison_gate_enforces_every_scoring_policy_field() {
        let mutate = |field: &str| -> RunResults {
            let mut candidate = results(record());
            match field {
                "window_tokens" => candidate.run.scoring_policy.window_tokens = 4096,
                "carry_tokens" => candidate.run.scoring_policy.carry_tokens = 0,
                "top_n" => candidate.run.scoring_policy.top_n = 5,
                "include_prompt_logprobs" => {
                    candidate.run.scoring_policy.include_prompt_logprobs = true
                }
                _ => unreachable!(),
            }
            candidate
        };
        for field in [
            "window_tokens",
            "carry_tokens",
            "top_n",
            "include_prompt_logprobs",
        ] {
            let reference = results(record());
            let candidate = mutate(field);
            let error = check_comparison_compatibility(
                &reference,
                &candidate,
                "bpb",
                ComparisonMode::CrossModel,
            )
            .expect_err("a differing policy field must refuse");
            assert!(error.contains(field), "{field}: {error}");
        }
    }

    /// The effective per-document coverage is compared: a different scored byte
    /// count is refused even when every denominator label matches.
    #[test]
    fn the_comparison_gate_compares_effective_per_document_coverage() {
        let reference = results(record());
        let mut candidate = results(record());
        candidate.documents[1].scored_bytes -= 1;
        let error = check_comparison_compatibility(
            &reference,
            &candidate,
            "bpb",
            ComparisonMode::SameModel,
        )
        .expect_err("a different scored byte count must refuse");
        assert!(error.contains("coverage"), "{error}");
    }

    /// An incompatible provenance field is refused at the boundary.
    #[test]
    fn an_incompatible_provenance_field_is_refused() {
        let reference = results(record());
        let mut candidate = results(record());
        candidate.run.corpus.documents_digest = "f".repeat(64);
        let error = check_comparison_compatibility(
            &reference,
            &candidate,
            "bpb",
            ComparisonMode::SameModel,
        )
        .expect_err("a different corpus digest must refuse");
        assert!(error.contains("corpus documents digest"), "{error}");
    }

    /// Canonical shared property campaign over the production comparison boundary:
    /// `SequenceModel` builds paired runs across same-model, cross-model same-tokenizer,
    /// and cross-model cross-tokenizer modes and checks positive compatibility, paired
    /// comparison deltas, and negative controls after every step, with rotating seeds,
    /// `ddmin` shrinking on failure, and a `PropertyRun` receipt.
    #[test]
    fn comparison_compatibility_shared_property_campaign() {
        use crate::property::model::{SequenceModel, run_sequence};
        use crate::property::report::{
            PropertyRun, bounded_cases, replay_hint, rotating_seed, stable_seed, started,
        };
        use crate::property::shrink::ddmin;

        #[derive(Clone, Debug)]
        struct DocOp {
            doc_bytes: u64,
            ref_tokens: u64,
            ref_first_token_bytes: u64,
            cand_tokens: u64,
            cand_first_token_bytes: u64,
            ref_nll: f64,
            cand_nll: f64,
        }

        fn make_op(raw: u64) -> DocOp {
            let mut s = raw ^ 0x9e37_79b9_7f4a_7c15;
            let mut next = || -> u64 {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            };
            let doc_bytes = 256 + (next() % 4096);
            let ref_tokens = 20 + (next() % 400);
            let cand_tokens = 20 + (next() % 400);
            let ref_first_token_bytes = 1 + (next() % 12);
            let cand_first_token_bytes = 1 + (next() % 12);
            let ref_nll = 5.0 + (next() % 2000) as f64 * 0.05;
            let cand_nll = 5.0 + (next() % 2000) as f64 * 0.05;
            DocOp {
                doc_bytes,
                ref_tokens,
                ref_first_token_bytes,
                cand_tokens,
                cand_first_token_bytes,
                ref_nll,
                cand_nll,
            }
        }

        struct ComparisonModel {
            ref_run: RunResults,
            same_model_cand: RunResults,
            cross_precision_cand: RunResults,
            cross_tok_cand: RunResults,
        }

        impl ComparisonModel {
            fn new() -> Self {
                let base = record();
                let mut cross_prec = base.clone();
                cross_prec.numerical_policy =
                    serde_json::json!({"activation_dtype": "f32", "kv_dtype": "int8_hadamard"});
                let mut cross = base.clone();
                cross.model.sha256 = Some("d".repeat(64));
                cross.tokenizer.sha256 = Some("e".repeat(64));
                Self {
                    ref_run: RunResults {
                        run: base.clone(),
                        documents: Vec::new(),
                    },
                    same_model_cand: RunResults {
                        run: base,
                        documents: Vec::new(),
                    },
                    cross_precision_cand: RunResults {
                        run: cross_prec,
                        documents: Vec::new(),
                    },
                    cross_tok_cand: RunResults {
                        run: cross,
                        documents: Vec::new(),
                    },
                }
            }
        }

        impl SequenceModel for ComparisonModel {
            type Op = u64;

            fn apply(&mut self, op: &u64) -> Result<(), String> {
                let d = make_op(*op);
                let id = format!("doc-{:04}", self.ref_run.documents.len());
                let ref_doc = DocumentMetrics::from_nll(
                    &id,
                    "general_text",
                    "qualification",
                    None,
                    d.ref_tokens,
                    d.ref_tokens - 1,
                    d.doc_bytes,
                    d.doc_bytes - d.ref_first_token_bytes,
                    d.ref_nll,
                    None,
                    1,
                )
                .and_then(|doc| {
                    doc.with_source_span(SourceSpan {
                        start_byte: d.ref_first_token_bytes,
                        end_byte: d.doc_bytes,
                    })
                })
                .map_err(|e| e.to_string())?;
                let same_doc = DocumentMetrics::from_nll(
                    &id,
                    "general_text",
                    "qualification",
                    None,
                    d.ref_tokens,
                    d.ref_tokens - 1,
                    d.doc_bytes,
                    d.doc_bytes - d.ref_first_token_bytes,
                    d.cand_nll,
                    None,
                    1,
                )
                .and_then(|doc| {
                    doc.with_source_span(SourceSpan {
                        start_byte: d.ref_first_token_bytes,
                        end_byte: d.doc_bytes,
                    })
                })
                .map_err(|e| e.to_string())?;
                let cross_doc = DocumentMetrics::from_nll(
                    &id,
                    "general_text",
                    "qualification",
                    None,
                    d.cand_tokens,
                    d.cand_tokens - 1,
                    d.doc_bytes,
                    d.doc_bytes - d.cand_first_token_bytes,
                    d.cand_nll,
                    None,
                    1,
                )
                .and_then(|doc| {
                    doc.with_source_span(SourceSpan {
                        start_byte: d.cand_first_token_bytes,
                        end_byte: d.doc_bytes,
                    })
                })
                .map_err(|e| e.to_string())?;
                self.ref_run.documents.push(ref_doc);
                self.same_model_cand.documents.push(same_doc.clone());
                self.cross_precision_cand.documents.push(same_doc);
                self.cross_tok_cand.documents.push(cross_doc);
                Ok(())
            }

            fn check(&self) -> Result<(), String> {
                // Positive: same-model succeeds on all metrics when numerical_policy matches,
                // and declared cross-precision succeeds on all metrics when numerical_policy differs.
                for metric in ["bpb", "bpb_scored", "mean_nll_nats", "perplexity"] {
                    check_comparison_compatibility(
                        &self.ref_run,
                        &self.same_model_cand,
                        metric,
                        ComparisonMode::SameModel,
                    )?;
                    check_comparison_compatibility(
                        &self.ref_run,
                        &self.cross_precision_cand,
                        metric,
                        ComparisonMode::CrossPrecision,
                    )?;
                }
                // Negative control: undeclared numerical_policy difference must refuse in SameModel.
                if check_comparison_compatibility(
                    &self.ref_run,
                    &self.cross_precision_cand,
                    "bpb",
                    ComparisonMode::SameModel,
                )
                .is_ok()
                {
                    return Err(
                        "negative control failed: undeclared numerical_policy diff was accepted in SameModel"
                            .to_string(),
                    );
                }
                // Negative control: empty numerical_policy must refuse.
                let mut empty_policy = self.same_model_cand.clone();
                empty_policy.run.numerical_policy = serde_json::json!({});
                if check_comparison_compatibility(
                    &self.ref_run,
                    &empty_policy,
                    "bpb",
                    ComparisonMode::CrossPrecision,
                )
                .is_ok()
                {
                    return Err(
                        "negative control failed: empty numerical_policy was accepted".to_string(),
                    );
                }
                // Positive: cross-tokenizer succeeds on full-document bpb despite differing
                // scored_tokens and unscored first-token scored_bytes, and paired deltas match
                // independent mean_delta oracle.
                check_comparison_compatibility(
                    &self.ref_run,
                    &self.cross_tok_cand,
                    "bpb",
                    ComparisonMode::CrossModel,
                )?;
                let cmp = super::super::stats::compare(
                    &self.ref_run.documents,
                    &self.cross_tok_cand.documents,
                    "bpb",
                    32,
                    7,
                )
                .map_err(|e| e.to_string())?;
                let expected_mean_delta: f64 = self
                    .ref_run
                    .documents
                    .iter()
                    .zip(&self.cross_tok_cand.documents)
                    .map(|(r, c)| c.bpb - r.bpb)
                    .sum::<f64>()
                    / self.ref_run.documents.len() as f64;
                if (cmp.mean_delta - expected_mean_delta).abs() > 1e-12 {
                    return Err(format!(
                        "mean_delta mismatch: got {}, expected {expected_mean_delta}",
                        cmp.mean_delta
                    ));
                }
                // Negative controls:
                // 1. Cross-tokenizer token & scored-byte metrics must refuse.
                for bad_metric in ["mean_nll_nats", "perplexity", "bpb_scored"] {
                    if check_comparison_compatibility(
                        &self.ref_run,
                        &self.cross_tok_cand,
                        bad_metric,
                        ComparisonMode::CrossModel,
                    )
                    .is_ok()
                    {
                        return Err(format!(
                            "negative control failed: cross-tokenizer {bad_metric} was accepted"
                        ));
                    }
                }
                // 2. Dropped token under raw representation must refuse in cross-tokenizer mode.
                let mut dropped = self.cross_tok_cand.clone();
                dropped.documents[0].scored_tokens -= 1;
                if check_comparison_compatibility(
                    &self.ref_run,
                    &dropped,
                    "bpb",
                    ComparisonMode::CrossModel,
                )
                .is_ok()
                {
                    return Err(
                        "negative control failed: dropped raw token was accepted".to_string()
                    );
                }
                // 3. Duplicate document id must refuse.
                let mut dup = self.cross_tok_cand.clone();
                dup.documents.push(dup.documents[0].clone());
                if check_comparison_compatibility(
                    &self.ref_run,
                    &dup,
                    "bpb",
                    ComparisonMode::CrossModel,
                )
                .is_ok()
                {
                    return Err("negative control failed: duplicate id was accepted".to_string());
                }
                // 4. Non-finite bpb must refuse.
                let mut nan_run = self.cross_tok_cand.clone();
                nan_run.documents[0].bpb = f64::NAN;
                if check_comparison_compatibility(
                    &self.ref_run,
                    &nan_run,
                    "bpb",
                    ComparisonMode::CrossModel,
                )
                .is_ok()
                {
                    return Err("negative control failed: non-finite bpb was accepted".to_string());
                }
                // 5. Missing or tail-truncated source_span must refuse in cross-tokenizer mode.
                let mut missing_span = self.cross_tok_cand.clone();
                missing_span.documents[0].source_span = None;
                if check_comparison_compatibility(
                    &self.ref_run,
                    &missing_span,
                    "bpb",
                    ComparisonMode::CrossModel,
                )
                .is_ok()
                {
                    return Err(
                        "negative control failed: missing source_span was accepted".to_string()
                    );
                }
                let mut truncated = self.cross_tok_cand.clone();
                let doc0 = &mut truncated.documents[0];
                let old_span = doc0.source_span.expect("span");
                if doc0.scored_bytes > 10 {
                    doc0.scored_bytes -= 10;
                    doc0.source_span = Some(SourceSpan {
                        start_byte: old_span.start_byte,
                        end_byte: old_span.end_byte - 10,
                    });
                    if check_comparison_compatibility(
                        &self.ref_run,
                        &truncated,
                        "bpb",
                        ComparisonMode::CrossModel,
                    )
                    .is_ok()
                    {
                        return Err(
                            "negative control failed: tail-truncated source_span was accepted"
                                .to_string(),
                        );
                    }
                }
                Ok(())
            }
        }

        let seed = stable_seed("eval.comparison.compatibility");
        let cases = bounded_cases();
        let started = started();
        let mut checks_run = 0u64;
        for case in 0..cases {
            let mut model = ComparisonModel::new();
            let ops: Vec<u64> = (0..6)
                .map(|index| {
                    rotating_seed("eval.comparison.compatibility", u64::from(case) * 6 + index)
                })
                .collect();
            if let Err(failure) = run_sequence(&mut model, &ops) {
                let minimized = ddmin(&ops, |sequence| {
                    let mut fresh = ComparisonModel::new();
                    run_sequence(&mut fresh, sequence).is_err()
                });
                panic!(
                    "{failure}; minimized {:?} (attempts {}); {}",
                    minimized.value,
                    minimized.attempts,
                    replay_hint("eval.comparison.compatibility", seed, &minimized.value)
                );
            }
            checks_run += model.ref_run.documents.len() as u64;
        }
        PropertyRun::new(
            "eval.comparison.compatibility",
            seed,
            cases,
            started.elapsed(),
            vec![("documents", checks_run)],
        )
        .finish();
    }

    #[test]
    fn numerical_policy_extracts_v1_system_effective_setting_rows_and_enforces_comparison_modes() {
        use crate::capability::effective::{EffectiveSetting, Origin};

        let make_engine = |kv_dtype: &str, kv_transform: &str, program_limit_origin: Origin| {
            let rows = vec![
                EffectiveSetting {
                    key: "weight_format",
                    value: "gguf".to_string(),
                    origin: Origin::ConfigFile,
                },
                EffectiveSetting {
                    key: "kv_dtype",
                    value: kv_dtype.to_string(),
                    origin: Origin::ConfigFile,
                },
                EffectiveSetting {
                    key: "kv_transform",
                    value: kv_transform.to_string(),
                    origin: Origin::Derived,
                },
                EffectiveSetting {
                    key: "activation_dtype",
                    value: "bf16".to_string(),
                    origin: Origin::Default,
                },
                EffectiveSetting {
                    key: "compile",
                    value: "false".to_string(),
                    origin: Origin::Default,
                },
                EffectiveSetting {
                    key: "compile_program_limit",
                    value: "8".to_string(),
                    origin: program_limit_origin,
                },
                EffectiveSetting {
                    key: "mlx_capacity_kv",
                    value: "auto".to_string(),
                    origin: Origin::Default,
                },
                EffectiveSetting {
                    key: "mlx_compact_kv",
                    value: "true".to_string(),
                    origin: Origin::Default,
                },
                EffectiveSetting {
                    key: "mlx_request_kv",
                    value: "true".to_string(),
                    origin: Origin::Default,
                },
                EffectiveSetting {
                    key: "prefill_chunk",
                    value: "1024".to_string(),
                    origin: Origin::Default,
                },
                EffectiveSetting {
                    key: "max_seqs",
                    value: "1".to_string(),
                    origin: Origin::ConfigFile,
                },
            ];
            serde_json::json!({
                "id": "q36",
                "model": "qwen3_6_35b_a3b",
                "context_limit": 8192,
                "settings": serde_json::to_value(rows).expect("serialize EffectiveSetting rows"),
                "capabilities": {
                    "kv_dtypes": ["f32", "bf16", "q8"],
                },
            })
        };

        let f16_policy = numerical_policy_from_system_engine(&make_engine(
            "f32",
            "none",
            Origin::IgnoredOnThisBackend,
        ));
        let q8_plain_policy =
            numerical_policy_from_system_engine(&make_engine("q8", "none", Origin::Default));
        let q8_hadamard_policy = numerical_policy_from_system_engine(&make_engine(
            "q8",
            "fwht256/sm64v1",
            Origin::Default,
        ));

        assert_eq!(f16_policy["weight_format"], serde_json::json!("gguf"));
        assert_eq!(f16_policy["kv_dtype"], serde_json::json!("f32"));
        assert_eq!(f16_policy["kv_transform"], serde_json::json!("none"));
        assert_eq!(f16_policy["activation_dtype"], serde_json::json!("bf16"));
        assert_eq!(f16_policy["compile"], serde_json::json!("false"));
        assert_eq!(f16_policy["context_limit"], serde_json::json!(8192));
        assert_eq!(
            f16_policy["kv_dtypes"],
            serde_json::json!(["f32", "bf16", "q8"])
        );
        // Non-numerical cache/allocation/LRU switches must be excluded even with Origin::Default.
        for excluded in [
            "compile_program_limit",
            "mlx_capacity_kv",
            "mlx_compact_kv",
            "mlx_request_kv",
            "prefill_chunk",
            "max_seqs",
        ] {
            assert!(
                q8_plain_policy.get(excluded).is_none(),
                "{excluded} must be excluded from numerical_policy"
            );
        }

        let make_run = |id: &str, policy: serde_json::Value| {
            let mut r = record();
            r.run_id = id.to_string();
            r.numerical_policy = policy;
            results(r)
        };
        let f16_run = make_run("f16", f16_policy);
        let q8_plain_run = make_run("q8-plain", q8_plain_policy);
        let q8_hadamard_run = make_run("q8-hadamard", q8_hadamard_policy);

        // Real /v1/system kv_dtype difference must be refused under same-model and allowed under cross-precision.
        let err = check_comparison_compatibility(
            &f16_run,
            &q8_plain_run,
            "bpb",
            ComparisonMode::SameModel,
        )
        .expect_err("f16 vs q8 must fail same-model");
        assert!(err.contains("kv_dtype"), "{err}");
        check_comparison_compatibility(
            &f16_run,
            &q8_plain_run,
            "bpb",
            ComparisonMode::CrossPrecision,
        )
        .expect("f16 vs q8 allowed under cross-precision");

        // KV transform difference (plain vs Hadamard) must also be refused under same-model.
        let err = check_comparison_compatibility(
            &q8_plain_run,
            &q8_hadamard_run,
            "bpb",
            ComparisonMode::SameModel,
        )
        .expect_err("plain vs hadamard must fail same-model");
        assert!(err.contains("kv_transform"), "{err}");
        check_comparison_compatibility(
            &q8_plain_run,
            &q8_hadamard_run,
            "bpb",
            ComparisonMode::CrossPrecision,
        )
        .expect("plain vs hadamard allowed under cross-precision");

        // Legacy object-shaped settings remain supported and still exclude non-numerical keys and nulls.
        let legacy = numerical_policy_from_system_engine(&serde_json::json!({
            "context_limit": 4096,
            "settings": {
                "kv_dtype": "q8",
                "kv_cache": true,
                "kv_disk": "/tmp/kv",
                "log_format": "json",
                "weight_prefetch_bytes": 4096,
                "fp8_enabled": true,
                "null_dtype": null,
                "unrelated": true
            }
        }));
        assert_eq!(legacy["kv_dtype"], serde_json::json!("q8"));
        assert_eq!(legacy["fp8_enabled"], serde_json::json!(true));
        for excluded in [
            "kv_cache",
            "kv_disk",
            "log_format",
            "weight_prefetch_bytes",
            "null_dtype",
            "unrelated",
        ] {
            assert!(
                legacy.get(excluded).is_none(),
                "legacy {excluded} must be excluded from numerical_policy"
            );
        }
    }

    #[test]
    fn placement_policy_separates_storage_residency_and_execution_from_quantization() {
        let engine = serde_json::json!({
            "context_limit": 131_072,
            "capabilities": {
                "prefix_reuse": true,
                "kv_dtypes": ["q8"]
            },
            "settings": [
                {"key": "kv_format", "value": "int8_g32", "origin": "default"},
                {"key": "kv_transform", "value": "hadamard", "origin": "environment"},
                {"key": "score_head_precision", "value": "gemm_q", "origin": "default"},
                {"key": "progressive_kv", "value": true, "origin": "default"},
                {"key": "host_kv", "value": "active", "origin": "environment"},
                {"key": "honeycomb.session_park", "value": "auto", "origin": "default"},
                {"key": "kv_disk_tier", "value": "nvme", "origin": "environment"},
                {"key": "cow", "value": true, "origin": "default"},
                {"key": "capture", "value": "on", "origin": "default"},
                {"key": "prefix_store_entries", "value": 8, "origin": "config_file"},
                {"key": "kv_offload_host_bytes", "value": 4_294_967_296u64, "origin": "config_file"},
                {"key": "cuda_graph", "value": "captured", "origin": "default"},
                {"key": "sero_replay", "value": "ignored", "origin": "ignored_on_this_backend"}
            ]
        });
        let num = numerical_policy_from_system_engine(&engine);
        let place = placement_policy_from_system_engine(&engine, Some("nvme_restored"))
            .expect("placement policy");
        assert_eq!(num["kv_format"], serde_json::json!("int8_g32"));
        assert_eq!(num["kv_transform"], serde_json::json!("hadamard"));
        assert_eq!(num["score_head_precision"], serde_json::json!("gemm_q"));
        assert!(num.get("host_kv").is_none());
        assert!(num.get("kv_disk_tier").is_none());
        assert!(num.get("cuda_graph").is_none());
        assert!(num.get("capture").is_none());

        assert_eq!(place["context_limit"], serde_json::json!(131_072));
        assert_eq!(place["prefix_reuse"], serde_json::json!(true));
        assert_eq!(place["progressive_kv"], serde_json::json!(true));
        assert_eq!(place["host_kv"], serde_json::json!("active"));
        assert_eq!(place["honeycomb.session_park"], serde_json::json!("auto"));
        assert_eq!(place["kv_disk_tier"], serde_json::json!("nvme"));
        assert_eq!(place["cow"], serde_json::json!(true));
        assert_eq!(place["capture"], serde_json::json!("on"));
        assert_eq!(place["prefix_store_entries"], serde_json::json!(8));
        assert_eq!(
            place["kv_offload_host_bytes"],
            serde_json::json!(4_294_967_296u64)
        );
        assert_eq!(place["cuda_graph"], serde_json::json!("captured"));
        assert_eq!(place["scenario"], serde_json::json!("nvme_restored"));
        assert!(place.get("sero_replay").is_none());
        assert!(place.get("kv_format").is_none());
        assert!(place.get("kv_transform").is_none());
        assert!(place.get("score_head_precision").is_none());

        assert!(placement_policy_from_system_engine(&engine, Some("   ")).is_err());
    }

    #[test]
    fn same_representation_allows_placement_changes_and_refuses_precision_drift() {
        let doc = |id: &str, bpb: f64| super::super::metrics::DocumentMetrics {
            document_id: id.to_string(),
            domain: "private_code".to_string(),
            split: "qualification".to_string(),
            language: Some("en".to_string()),
            tokens: 100,
            scored_tokens: 99,
            document_bytes: 400,
            scored_bytes: 396,
            source_span: None,
            bits: bpb * 400.0,
            bpb,
            bpb_scored: Some(bpb),
            mean_nll_nats: bpb * 400.0 * std::f64::consts::LN_2 / 99.0,
            perplexity: 2.0,
            entropy_nats: None,
            chunks: 1,
        };
        let mut gpu_rec = record();
        gpu_rec.numerical_policy = serde_json::json!({
            "kv_format": "fp16",
            "kv_transform": "none",
            "score_head_precision": "gemm_q",
            "context_limit": 32_768
        });
        gpu_rec.placement_policy = serde_json::json!({
            "scenario": "gpu_resident",
            "prefix_reuse": false,
            "context_limit": 32_768
        });

        let mut nvme_rec = gpu_rec.clone();
        nvme_rec.run_id = "run-nvme".to_string();
        nvme_rec.numerical_policy["context_limit"] = serde_json::json!(131_072);
        nvme_rec.placement_policy = serde_json::json!({
            "scenario": "nvme_restored",
            "prefix_reuse": true,
            "kv_disk_tier": "nvme",
            "context_limit": 131_072
        });

        let gpu_run = RunResults {
            run: gpu_rec,
            documents: vec![doc("d1", 1.25), doc("d2", 0.90)],
        };
        let nvme_run = RunResults {
            run: nvme_rec,
            documents: vec![doc("d1", 1.25), doc("d2", 0.90)],
        };
        // Strict same-model refuses differing context_limit inside numerical_policy, whereas
        // same-representation allows differing placement_policy / context_limit when all
        // precision and KV-representation fields match.
        assert!(
            check_comparison_compatibility(&gpu_run, &nvme_run, "bpb", ComparisonMode::SameModel)
                .is_err()
        );
        check_comparison_compatibility(
            &gpu_run,
            &nvme_run,
            "bpb",
            ComparisonMode::SameRepresentation,
        )
        .expect("identical KV representation with differing placement must pass");

        // Any KV-representation or transform drift MUST be refused under same-representation.
        let mut compressed_run = nvme_run.clone();
        compressed_run.run.numerical_policy["kv_format"] = serde_json::json!("int8_g32");
        compressed_run.run.numerical_policy["kv_transform"] = serde_json::json!("hadamard");
        let err = check_comparison_compatibility(
            &gpu_run,
            &compressed_run,
            "bpb",
            ComparisonMode::SameRepresentation,
        )
        .expect_err("KV format drift must be refused under same-representation");
        assert!(
            err.contains("kv_format") && err.contains("kv_transform"),
            "{err}"
        );

        // Exact restoration parity gate passes on 0.0 delta and fails closed on 1e-9 drift.
        let exact_deltas =
            super::super::stats::paired_deltas(&gpu_run.documents, &nvme_run.documents, "bpb")
                .expect("paired deltas");
        let exact_report = evaluate_parity_gate(&exact_deltas, true, None).expect("exact parity");
        assert!(exact_report.pass && exact_report.exact_match && exact_report.max_abs_delta == 0.0);

        let mut drifted = nvme_run.clone();
        drifted.documents[1].bpb += 1e-9;
        let drifted_deltas =
            super::super::stats::paired_deltas(&gpu_run.documents, &drifted.documents, "bpb")
                .expect("paired deltas");
        let fail_exact = evaluate_parity_gate(&drifted_deltas, true, None).expect("report");
        assert!(!fail_exact.pass && !fail_exact.exact_match);
        assert_eq!(fail_exact.worst_document_id.as_deref(), Some("d2"));
        let pass_tol = evaluate_parity_gate(&drifted_deltas, false, Some(1e-6)).expect("tol");
        assert!(pass_tol.pass);
        assert!(evaluate_parity_gate(&drifted_deltas, false, Some(-1e-6)).is_err());
        assert!(evaluate_parity_gate(&[], true, None).is_err());
        assert!(evaluate_parity_gate(&[], false, Some(1e-6)).is_err());

        // context_limit-only numerical_policy carries zero precision/KV-representation keys and
        // MUST be refused under same-representation rather than vacuously passing.
        let mut ctx_only_ref = gpu_run.clone();
        ctx_only_ref.run.numerical_policy = serde_json::json!({"context_limit": 32_768});
        let mut ctx_only_cand = nvme_run.clone();
        ctx_only_cand.run.numerical_policy = serde_json::json!({"context_limit": 131_072});
        let ctx_only_err = check_comparison_compatibility(
            &ctx_only_ref,
            &ctx_only_cand,
            "bpb",
            ComparisonMode::SameRepresentation,
        )
        .expect_err(
            "context_limit-only numerical_policy must fail closed under same-representation",
        );
        assert!(
            ctx_only_err.contains("precision or KV-representation"),
            "{ctx_only_err}"
        );

        // Legacy RunRecord JSON without placement_policy deserializes cleanly.
        let mut legacy_json = serde_json::to_value(record()).expect("serialize");
        legacy_json
            .as_object_mut()
            .unwrap()
            .remove("placement_policy");
        let decoded: RunRecord = serde_json::from_value(legacy_json).expect("legacy deserialize");
        assert!(decoded.placement_policy.is_null());
    }

    #[test]
    fn numerical_policy_from_served_effective_captures_loop_passes_and_refuses_same_model_mismatch()
    {
        use crate::capability::effective::{Origin, ServedEffectiveInput, served_effective};
        let make_engine = |passes: usize, origin: Origin| {
            let rows = served_effective(&ServedEffectiveInput {
                backend: "cuda",
                backend_origin: Origin::Derived,
                weight_format: "gguf",
                weight_format_origin: Origin::Derived,
                checkpoint: Some("raon-1-mini-preview-Q4_K_M.gguf".to_string()),
                context_limit: 8192,
                context_limit_origin: Origin::ConfigFile,
                kv_dtype: None,
                kv_transform: None,
                activation_dtype: None,
                accumulation_dtype: None,
                loop_passes: Some((passes, origin)),
                prefix_reuse: true,
                prefix_reuse_origin: Origin::Default,
                kv_disk: false,
                kv_disk_origin: Origin::Default,
            });
            serde_json::json!({
                "context_limit": 8192,
                "settings": serde_json::to_value(rows).expect("serialize served_effective"),
                "capabilities": { "kv_dtypes": [] },
            })
        };
        let p1_policy = numerical_policy_from_system_engine(&make_engine(1, Origin::Default));
        let p2_policy = numerical_policy_from_system_engine(&make_engine(2, Origin::Environment));
        assert_eq!(p1_policy["loop_passes"], serde_json::json!("1"));
        assert_eq!(p2_policy["loop_passes"], serde_json::json!("2"));
        let make_run = |id: &str, policy: serde_json::Value| {
            let mut r = record();
            r.run_id = id.to_string();
            r.numerical_policy = policy;
            results(r)
        };
        let p1 = make_run("raon1-p1", p1_policy);
        let p2 = make_run("raon1-p2", p2_policy);
        let err = check_comparison_compatibility(&p1, &p2, "bpb", ComparisonMode::SameModel)
            .expect_err("same-model comparison must refuse differing loop_passes");
        assert!(err.contains("loop_passes"), "unexpected error: {err}");
        check_comparison_compatibility(&p1, &p2, "bpb", ComparisonMode::CrossPrecision)
            .expect("cross-precision comparison permits differing loop_passes");
    }
}
