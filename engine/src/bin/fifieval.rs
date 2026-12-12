//! `fifieval`: shared model-quality evaluation.
//!
//! The commands are thin wrappers over `fifi::eval`; every measurement goes through the
//! engine's production `POST /v1/score` path, so admission, session accounting, cancellation
//! and the device-resident compact row reduction are the serving ones, not a second evaluator.
//!
//!   fifieval selftest
//!   fifieval corpus verify DIR [--json]
//!   fifieval corpus decontaminate TARGET_DIR --against DIR [--width N] [--threshold T]
//!   fifieval run --base-url URL --model NAME --corpus DIR --out DIR [options]
//!   fifieval compare REF_DIR CAND_DIR --out FILE [--draws N] [--seed N]
//!                          [--metric bpb] [--margin X] [--alpha A]
//!   fifieval scorecard RUN_DIR... --out FILE [--markdown FILE]
//!   fifieval pareto POINTS_JSON --out FILE
//!   fifieval hash FILE...
//!
//! `run` writes `run.json` (provenance), `documents.jsonl` (per-document measures) and
//! `summary.json` (equal-weight domain and corpus summary). `compare` requires identical corpus
//! id, version, document digest, split, representation and denominator, and exits nonzero when
//! the requested non-inferiority gate fails.

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use fifi::eval::corpus::{self, DocumentRecord};
use fifi::eval::metrics::{self, DocumentMetrics};
use fifi::eval::provenance::{
    CorpusRef, EngineRef, ModelRef, RunRecord, RunResults, ScoringPolicy, TokenizerRef,
};
use fifi::eval::scorecard::{self, ParetoPoint, Scorecard};
use fifi::eval::stats;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const DEFAULT_DRAWS: usize = 10_000;
const DEFAULT_SEED: u64 = 20_261_211;
const RUN_FILE: &str = "run.json";
const DOCUMENTS_FILE: &str = "documents.jsonl";
const SUMMARY_FILE: &str = "summary.json";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("fifieval: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        return Err(usage());
    };
    match command.as_str() {
        "selftest" => selftest(),
        "corpus" => corpus_command(&args[1..]),
        "run" => run_command(&args[1..]),
        "compare" => compare_command(&args[1..]),
        "scorecard" => scorecard_command(&args[1..]),
        "pareto" => pareto_command(&args[1..]),
        "hash" => hash_command(&args[1..]),
        "--help" | "help" | "-h" => {
            print!("{}", usage_text());
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{}", usage_text())),
    }
}

fn usage() -> String {
    usage_text().to_string()
}

fn usage_text() -> &'static str {
    "usage:
  fifieval selftest
  fifieval corpus verify DIR [--json]
  fifieval corpus decontaminate TARGET_DIR --against DIR [--width N] [--threshold T]
  fifieval run --base-url URL --model NAME --corpus DIR --out DIR
             [--split qualification] [--domains a,b] [--limit N]
             [--window-tokens N] [--carry-tokens N] [--top-n N]
             [--representation raw|path_prefixed|repo_pack] [--pack-documents N]
             [--denominator full_document|scored_tokens]
             [--engine ID] [--api-key-env NAME] [--api-key KEY]
             [--model-file PATH] [--tokenizer-file PATH]
             [--model-sha256 HASH] [--tokenizer-sha256 HASH] [--engine-commit HASH]
             [--run-id ID] [--concurrency N] [--note TEXT] [--verbose]
  fifieval compare REF_DIR CAND_DIR --out FILE [--draws N] [--seed N]
             [--metric bpb|bpb_scored|mean_nll_nats|perplexity]
             [--margin X] [--alpha A]
  fifieval scorecard RUN_DIR... --out FILE [--markdown FILE]
  fifieval pareto POINTS_JSON --out FILE
  fifieval hash FILE...
"
}

struct Parsed {
    positional: Vec<String>,
    flags: BTreeMap<String, String>,
    switches: std::collections::BTreeSet<String>,
}

fn parse(args: &[String], flags: &[&str], switches: &[&str]) -> Result<Parsed, String> {
    let mut parsed = Parsed {
        positional: Vec::new(),
        flags: BTreeMap::new(),
        switches: std::collections::BTreeSet::new(),
    };
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if let Some(name) = arg.strip_prefix("--") {
            if switches.contains(&name) {
                parsed.switches.insert(name.to_string());
                index += 1;
                continue;
            }
            if flags.contains(&name) {
                let value = args
                    .get(index + 1)
                    .ok_or_else(|| format!("--{name} requires a value"))?;
                parsed.flags.insert(name.to_string(), value.clone());
                index += 2;
                continue;
            }
            return Err(format!("unknown flag --{name}"));
        }
        parsed.positional.push(arg.clone());
        index += 1;
    }
    Ok(parsed)
}

fn required<'a>(parsed: &'a Parsed, name: &str) -> Result<&'a str, String> {
    parsed
        .flags
        .get(name)
        .map(String::as_str)
        .ok_or_else(|| format!("--{name} is required"))
}

fn optional_number<T: std::str::FromStr>(
    parsed: &Parsed,
    name: &str,
    default: T,
) -> Result<T, String> {
    match parsed.flags.get(name) {
        Some(value) => value
            .parse::<T>()
            .map_err(|_| format!("--{name} must be a number, got {value}")),
        None => Ok(default),
    }
}

fn positional_dir(parsed: &Parsed, index: usize) -> Result<PathBuf, String> {
    parsed
        .positional
        .get(index)
        .map(PathBuf::from)
        .ok_or_else(|| format!("expected a directory at position {index}"))
}

fn positional_file(parsed: &Parsed, index: usize) -> Result<PathBuf, String> {
    parsed
        .positional
        .get(index)
        .map(PathBuf::from)
        .ok_or_else(|| format!("expected a file at position {index}"))
}

fn corpus_command(args: &[String]) -> Result<(), String> {
    let Some(sub) = args.first() else {
        return Err(
            "usage: fifieval corpus verify DIR | decontaminate TARGET_DIR --against DIR"
                .to_string(),
        );
    };
    match sub.as_str() {
        "verify" => {
            let parsed = parse(&args[1..], &[], &["json"])?;
            let dir = positional_dir(&parsed, 0)?;
            let verification = corpus::verify_corpus(&dir).map_err(|error| error.to_string())?;
            if parsed.switches.contains("json") {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&verification)
                        .map_err(|error| error.to_string())?
                );
            } else {
                println!(
                    "corpus {} version {}: {} documents, {} bytes, digest {}",
                    verification.corpus_id,
                    verification.version,
                    verification.documents,
                    verification.total_bytes,
                    verification.documents_digest
                );
                let mut splits: Vec<(&String, &u64)> = verification.splits.iter().collect();
                splits.sort();
                for (split, count) in splits {
                    println!("  split {split}: {count} documents");
                }
                let mut domains: Vec<(&String, &u64)> = verification.domains.iter().collect();
                domains.sort();
                for (domain, count) in domains {
                    println!("  domain {domain}: {count} documents");
                }
                println!(
                    "  split isolation: {} pairs, max containment {:.4}, threshold {:.2}, {} violations",
                    verification.contamination.pairs_checked,
                    verification.contamination.max_containment,
                    verification.contamination.threshold,
                    verification.contamination.violations.len()
                );
            }
            Ok(())
        }
        "decontaminate" => {
            let parsed = parse(&args[1..], &["against", "width", "threshold", "out"], &[])?;
            let target_dir = positional_dir(&parsed, 0)?;
            let against = required(&parsed, "against")?;
            let against_dir = PathBuf::from(against);
            let width = optional_number(&parsed, "width", 13u32)?;
            let threshold = optional_number(&parsed, "threshold", 0.30f64)?;
            let (target_manifest, targets) =
                corpus::load_corpus(&target_dir).map_err(|error| error.to_string())?;
            let (_, against_records) =
                corpus::load_corpus(&against_dir).map_err(|error| error.to_string())?;
            let report =
                corpus::decontamination_report(&targets, &against_records, width, threshold);
            let value = json!({
                "target_corpus": target_manifest.corpus_id,
                "target_version": target_manifest.version,
                "target_documents": targets.len(),
                "against_documents": against_records.len(),
                "report": report,
            });
            if let Some(out) = parsed.flags.get("out") {
                write_json(Path::new(out), &value)?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&value).map_err(|error| error.to_string())?
            );
            if !report.violations.is_empty() {
                return Err(format!(
                    "{} target documents exceed the {:.2} containment threshold",
                    report.violations.len(),
                    threshold
                ));
            }
            Ok(())
        }
        other => Err(format!("unknown corpus subcommand '{other}'")),
    }
}

#[derive(Clone)]
struct Client {
    agent: ureq::Agent,
    base: String,
    key: Option<String>,
}

impl Client {
    fn new(base: &str, key: Option<String>) -> Self {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_global(Some(Duration::from_secs(3_600)))
            .user_agent(concat!("fifieval/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        Self {
            agent,
            base: base.trim_end_matches('/').to_string(),
            key,
        }
    }

    fn get(&self, path: &str) -> Result<Value, String> {
        let mut request = self.agent.get(&format!("{}{path}", self.base));
        if let Some(key) = &self.key {
            request = request.header("authorization", format!("Bearer {key}"));
        }
        let response = request
            .call()
            .map_err(|error| format!("GET {path}: {error}"))?;
        let body = response.into_body().into_reader();
        let mut text = String::new();
        body.take(64 << 20)
            .read_to_string(&mut text)
            .map_err(|error| format!("GET {path}: cannot read the body: {error}"))?;
        serde_json::from_str(&text).map_err(|error| format!("GET {path}: not JSON: {error}"))
    }

    fn post(&self, path: &str, value: &Value) -> Result<Value, String> {
        let mut request = self
            .agent
            .post(&format!("{}{path}", self.base))
            .header("content-type", "application/json");
        if let Some(key) = &self.key {
            request = request.header("authorization", format!("Bearer {key}"));
        }
        let body = serde_json::to_string(value)
            .map_err(|error| format!("POST {path}: cannot serialize the request: {error}"))?;
        let response = request
            .send(body)
            .map_err(|error| format!("POST {path}: {error}"))?;
        let body = response.into_body().into_reader();
        let mut text = String::new();
        body.take(256 << 20)
            .read_to_string(&mut text)
            .map_err(|error| format!("POST {path}: cannot read the body: {error}"))?;
        serde_json::from_str(&text).map_err(|error| format!("POST {path}: not JSON: {error}"))
    }

    fn encode(&self, model: &str, text: &str) -> Result<Vec<u32>, String> {
        let reply = self.post("/v1/token/encode", &json!({"model": model, "text": text}))?;
        let ids = reply["tokens"]
            .as_array()
            .ok_or_else(|| "the encode reply has no tokens array".to_string())?;
        ids.iter()
            .enumerate()
            .map(|(index, id)| {
                id.as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| format!("tokens[{index}] is not a token id"))
            })
            .collect()
    }

    fn score(
        &self,
        model: &str,
        prompt: &[u32],
        continuation: &[u32],
        top_n: usize,
    ) -> Result<ScoreReply, String> {
        let reply = self.post(
            "/v1/score",
            &json!({
                "model": model,
                "prompt_tokens": prompt,
                "continuation_tokens": continuation,
                "top_n": top_n,
                "include_prompt_logprobs": false,
            }),
        )?;
        parse_score_reply(&reply, continuation)
    }
}

struct ScoreReply {
    bits: f64,
    continuation_bytes: u64,
    scored_tokens: u64,
    entropy_nats: Option<f64>,
    readback_bytes: u64,
    synchronizations: u64,
}

fn parse_score_reply(reply: &Value, continuation: &[u32]) -> Result<ScoreReply, String> {
    if let Some(error) = reply.get("error") {
        return Err(format!("score refused: {error}"));
    }
    let bits = reply["bits"]
        .as_f64()
        .ok_or_else(|| "the score reply has no bits".to_string())?;
    let continuation_bytes = reply["continuation_bytes"]
        .as_u64()
        .ok_or_else(|| "the score reply has no continuation_bytes".to_string())?;
    let scored_tokens = reply["continuation_tokens"]
        .as_u64()
        .ok_or_else(|| "the score reply has no continuation_tokens".to_string())?;
    if scored_tokens != continuation.len() as u64 {
        return Err(format!(
            "the engine scored {scored_tokens} tokens for a {}-token continuation",
            continuation.len()
        ));
    }
    let records = reply["continuation"]
        .as_array()
        .ok_or_else(|| "the score reply has no continuation array".to_string())?;
    if records.len() != continuation.len() {
        return Err(format!(
            "the reply holds {} token records for a {}-token continuation",
            records.len(),
            continuation.len()
        ));
    }
    let mut byte_sum = 0u64;
    for (index, (record, &token)) in records.iter().zip(continuation).enumerate() {
        if record["token"].as_u64() != Some(token as u64) {
            return Err(format!("token record {index} is for another token id"));
        }
        byte_sum += record["bytes"]
            .as_u64()
            .ok_or_else(|| format!("token record {index} has no byte length"))?;
    }
    if byte_sum != continuation_bytes {
        return Err(format!(
            "the token byte lengths sum to {byte_sum}, the reply says {continuation_bytes}"
        ));
    }
    let entropy_nats = reply["entropy"].as_f64();
    // The compact device row path reads a fixed report per scored row; the server logs the
    // exact figure. Record the contract here so the transport cost is visible in every run.
    let readback_bytes = continuation.len() as u64 * 60;
    let synchronizations = continuation.len() as u64;
    Ok(ScoreReply {
        bits,
        continuation_bytes,
        scored_tokens,
        entropy_nats,
        readback_bytes,
        synchronizations,
    })
}

struct RunOptions {
    base_url: String,
    model: String,
    corpus: PathBuf,
    out: PathBuf,
    split: String,
    domains: Option<Vec<String>>,
    limit: Option<usize>,
    window_tokens: usize,
    carry_tokens: usize,
    top_n: usize,
    representation: String,
    pack_documents: usize,
    denominator: String,
    engine: Option<String>,
    api_key: Option<String>,
    model_file: Option<PathBuf>,
    tokenizer_file: Option<PathBuf>,
    model_sha256: Option<String>,
    tokenizer_sha256: Option<String>,
    engine_commit: Option<String>,
    run_id: Option<String>,
    concurrency: usize,
    note: String,
    verbose: bool,
}

fn run_command(args: &[String]) -> Result<(), String> {
    let parsed = parse(
        args,
        &[
            "base-url",
            "model",
            "corpus",
            "out",
            "split",
            "domains",
            "limit",
            "window-tokens",
            "carry-tokens",
            "top-n",
            "representation",
            "pack-documents",
            "denominator",
            "engine",
            "api-key-env",
            "api-key",
            "model-file",
            "tokenizer-file",
            "model-sha256",
            "tokenizer-sha256",
            "engine-commit",
            "run-id",
            "concurrency",
            "note",
        ],
        &["verbose"],
    )?;
    let api_key_env = parsed
        .flags
        .get("api-key-env")
        .cloned()
        .unwrap_or_else(|| "ENGINESRV_API_KEY".to_string());
    let api_key = match parsed.flags.get("api-key") {
        Some(key) => Some(key.clone()),
        None => std::env::var(&api_key_env)
            .ok()
            .filter(|key| !key.is_empty()),
    };
    let options = RunOptions {
        base_url: required(&parsed, "base-url")?.to_string(),
        model: required(&parsed, "model")?.to_string(),
        corpus: PathBuf::from(required(&parsed, "corpus")?),
        out: PathBuf::from(required(&parsed, "out")?),
        split: parsed
            .flags
            .get("split")
            .cloned()
            .unwrap_or_else(|| "qualification".to_string()),
        domains: parsed.flags.get("domains").map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|domain| !domain.is_empty())
                .map(str::to_string)
                .collect()
        }),
        limit: parsed
            .flags
            .get("limit")
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|_| "--limit must be a number".to_string())?,
        window_tokens: optional_number(&parsed, "window-tokens", 8_192usize)?,
        carry_tokens: optional_number(&parsed, "carry-tokens", 1_024usize)?,
        top_n: optional_number(&parsed, "top-n", 0usize)?,
        representation: parsed
            .flags
            .get("representation")
            .cloned()
            .unwrap_or_else(|| "raw".to_string()),
        pack_documents: optional_number(&parsed, "pack-documents", 3usize)?,
        denominator: parsed
            .flags
            .get("denominator")
            .cloned()
            .unwrap_or_else(|| "full_document".to_string()),
        engine: parsed.flags.get("engine").cloned(),
        api_key,
        model_file: parsed.flags.get("model-file").map(PathBuf::from),
        tokenizer_file: parsed.flags.get("tokenizer-file").map(PathBuf::from),
        model_sha256: parsed.flags.get("model-sha256").cloned(),
        tokenizer_sha256: parsed.flags.get("tokenizer-sha256").cloned(),
        engine_commit: parsed.flags.get("engine-commit").cloned(),
        run_id: parsed.flags.get("run-id").cloned(),
        concurrency: optional_number(&parsed, "concurrency", 1usize)?,
        note: parsed.flags.get("note").cloned().unwrap_or_default(),
        verbose: parsed.switches.contains("verbose"),
    };
    validate_run_options(&options)?;
    run_evaluation(&options)
}

fn validate_run_options(options: &RunOptions) -> Result<(), String> {
    if !matches!(
        options.representation.as_str(),
        "raw" | "path_prefixed" | "repo_pack"
    ) {
        return Err(format!(
            "--representation must be raw, path_prefixed or repo_pack, got {}",
            options.representation
        ));
    }
    if !matches!(
        options.denominator.as_str(),
        "full_document" | "scored_tokens"
    ) {
        return Err(format!(
            "--denominator must be full_document or scored_tokens, got {}",
            options.denominator
        ));
    }
    if options.window_tokens < 64 {
        return Err("--window-tokens must be at least 64".to_string());
    }
    if options.carry_tokens == 0 || options.carry_tokens >= options.window_tokens {
        return Err("--carry-tokens must be between 1 and window-tokens - 1".to_string());
    }
    if options.top_n > 5 {
        return Err(
            "--top-n must be at most 5 to keep scoring on the compact device row path".to_string(),
        );
    }
    if options.concurrency == 0 || options.concurrency > 8 {
        return Err("--concurrency must be between 1 and 8".to_string());
    }
    if options.pack_documents == 0 && options.representation == "repo_pack" {
        return Err("--pack-documents must be at least one for repo_pack".to_string());
    }
    Ok(())
}

fn run_evaluation(options: &RunOptions) -> Result<(), String> {
    let (manifest, records) =
        corpus::load_corpus(&options.corpus).map_err(|error| error.to_string())?;
    corpus::verify_corpus(&options.corpus).map_err(|error| error.to_string())?;
    let client = Client::new(&options.base_url, options.api_key.clone());
    let system = client.get("/v1/system")?;
    let engine = select_engine(&system, options)?;
    let model = engine["model"]
        .as_str()
        .ok_or_else(|| "the engine reports no model name".to_string())?
        .to_string();
    if model != options.model {
        return Err(format!(
            "the server serves model '{model}', the run asked for '{}'",
            options.model
        ));
    }
    let context_limit = engine["context_limit"]
        .as_u64()
        .ok_or_else(|| "the engine reports no context limit".to_string())?;
    let window = options
        .window_tokens
        .min(usize::try_from(context_limit.saturating_sub(1)).unwrap_or(usize::MAX));
    if window < 64 {
        return Err(format!(
            "the engine context limit {context_limit} leaves no usable scoring window"
        ));
    }
    let mut selected: Vec<&DocumentRecord> = records
        .iter()
        .filter(|record| record.split == options.split)
        .filter(|record| {
            options
                .domains
                .as_ref()
                .is_none_or(|domains| domains.contains(&record.domain))
        })
        .collect();
    if let Some(limit) = options.limit {
        selected.truncate(limit);
    }
    if selected.is_empty() {
        return Err(format!(
            "the corpus has no documents in split '{}' after the domain filter",
            options.split
        ));
    }
    if options.verbose {
        eprintln!(
            "fifieval: scoring {} documents of {} on {model}, window {window}, representation {}",
            selected.len(),
            options.split,
            options.representation
        );
    }
    let model_sha256 = match (&options.model_sha256, &options.model_file) {
        (Some(hash), _) => Some(hash.clone()),
        (None, Some(path)) => Some(hash_file(path)?),
        (None, None) => None,
    };
    let tokenizer_sha256 = match (&options.tokenizer_sha256, &options.tokenizer_file) {
        (Some(hash), _) => Some(hash.clone()),
        (None, Some(path)) => Some(hash_file(path)?),
        (None, None) => None,
    };
    let engine_commit = system
        .pointer("/execution_identity/build/commit")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| options.engine_commit.clone());
    let vocabulary = engine
        .pointer("/settings/vocab_size")
        .and_then(Value::as_u64);
    let mut environment = BTreeMap::new();
    for name in [
        "FIFI_EVAL_BACKENDS",
        "FIFI_EVAL_CONTAINER",
        "FIFI_EVAL_HOST",
        "CUDA_VISIBLE_DEVICES",
    ] {
        if let Ok(value) = std::env::var(name)
            && !value.is_empty()
        {
            environment.insert(name.to_string(), value);
        }
    }
    let run_id = options.run_id.clone().unwrap_or_else(|| {
        format!(
            "{}-{}-{}-{}",
            manifest.corpus_id,
            manifest.version,
            options.split,
            iso8601_now()
        )
    });
    let scoring_policy = ScoringPolicy {
        representation: options.representation.clone(),
        denominator: options.denominator.clone(),
        window_tokens: window as u32,
        carry_tokens: options.carry_tokens as u32,
        top_n: options.top_n as u32,
        include_prompt_logprobs: false,
        split: options.split.clone(),
        concurrency: options.concurrency as u32,
        note: if options.note.is_empty() {
            "compact device row path; contract: 60 bytes and one synchronization per scored token"
                .to_string()
        } else {
            options.note.clone()
        },
    };
    let run_record = RunRecord {
        schema_version: fifi::eval::SCHEMA_VERSION,
        run_id: run_id.clone(),
        created_at: iso8601_now(),
        corpus: CorpusRef {
            corpus_id: manifest.corpus_id.clone(),
            version: manifest.version.clone(),
            documents_digest: manifest.documents_digest.clone(),
            split: options.split.clone(),
            documents: selected.len() as u64,
        },
        model: ModelRef {
            name: model.clone(),
            family: engine["family"].as_str().map(str::to_string),
            sha256: model_sha256,
            path: options
                .model_file
                .as_ref()
                .map(|path| path.display().to_string()),
            bytes: options
                .model_file
                .as_ref()
                .and_then(|path| std::fs::metadata(path).ok())
                .map(|metadata| metadata.len()),
        },
        tokenizer: TokenizerRef {
            sha256: tokenizer_sha256,
            path: options
                .tokenizer_file
                .as_ref()
                .map(|path| path.display().to_string()),
            vocab_size: vocabulary,
        },
        engine: EngineRef {
            commit: engine_commit,
            dirty: system
                .pointer("/execution_identity/build/dirty")
                .and_then(Value::as_bool),
            version: system["version"].as_str().map(str::to_string),
        },
        hardware: hardware_of(&system),
        config: engine.clone(),
        numerical_policy: numerical_policy_of(engine),
        scoring_policy,
        environment,
    };
    run_record.verify().map_err(|error| error.to_string())?;
    let (results, readback_bytes, synchronizations) =
        score_documents(&client, &model, &selected, options, window)?;
    let summary = metrics::summarize(&results).map_err(|error| error.to_string())?;
    write_run(&options.out, &run_record, &results, &summary)?;
    if summary.scored_tokens == 0 {
        return Err("the run scored no tokens".to_string());
    }
    let transport = json!({
        "scored_tokens": summary.scored_tokens,
        "readback_bytes": readback_bytes,
        "synchronizations": synchronizations,
        "readback_bytes_per_scored_token": readback_bytes as f64 / summary.scored_tokens as f64,
        "synchronizations_per_scored_token": synchronizations as f64 / summary.scored_tokens as f64,
        "source": "compact-path contract: one fixed 60-byte report and one synchronization per scored token; not a device measurement",
        "policy": "compact device row path; one fixed report per scored token",
    });
    write_json(&options.out.join("transport.json"), &transport)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "run_id": run_record.run_id,
            "run_dir": options.out.display().to_string(),
            "model": model,
            "documents": summary.documents,
            "overall_bpb": summary.overall_bpb,
            "pooled_bpb": summary.pooled_bpb,
            "overall_perplexity": summary.overall_perplexity,
            "bits": summary.bits,
            "document_bytes": summary.document_bytes,
            "scored_bytes": summary.scored_bytes,
            "readback_bytes": readback_bytes,
            "synchronizations": synchronizations,
            "run_sha256": run_record.digest(),
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}

fn select_engine<'a>(system: &'a Value, options: &RunOptions) -> Result<&'a Value, String> {
    let engines = system["engines"]
        .as_array()
        .ok_or_else(|| "the server reports no engines".to_string())?;
    if let Some(id) = &options.engine {
        let engine = engines
            .iter()
            .find(|engine| engine["id"].as_str() == Some(id))
            .ok_or_else(|| format!("no engine with id '{id}'"))?;
        if engine["state"].as_str() != Some("ready") {
            return Err(format!(
                "engine '{id}' is {} rather than ready",
                engine["state"].as_str().unwrap_or("in an unknown state")
            ));
        }
        if engine["capabilities"]["token_scoring"].as_bool() != Some(true) {
            return Err(format!("engine '{id}' does not advertise token scoring"));
        }
        return Ok(engine);
    }
    engines
        .iter()
        .find(|engine| {
            engine["state"].as_str() == Some("ready")
                && engine["model"].as_str() == Some(options.model.as_str())
        })
        .or_else(|| {
            engines.iter().find(|engine| {
                engine["state"].as_str() == Some("ready")
                    && engine["capabilities"]["token_scoring"].as_bool() == Some(true)
            })
        })
        .ok_or_else(|| {
            format!(
                "no ready engine with token scoring; engines: {}",
                engines
                    .iter()
                    .map(|engine| {
                        format!(
                            "{}({})",
                            engine["id"].as_str().unwrap_or("-"),
                            engine["state"].as_str().unwrap_or("-")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

fn hardware_of(system: &Value) -> Value {
    let mut hardware = serde_json::Map::new();
    if let Some(host) = system.get("host") {
        hardware.insert("host".to_string(), host.clone());
    }
    if let Some(identity) = system.pointer("/execution_identity/hardware") {
        hardware.insert("devices".to_string(), identity.clone());
    }
    if let Some(backends) = system.get("backends_compiled") {
        hardware.insert("backends_compiled".to_string(), backends.clone());
    }
    Value::Object(hardware)
}

fn numerical_policy_of(engine: &Value) -> Value {
    let mut policy = serde_json::Map::new();
    if let Some(settings) = engine.get("settings").and_then(Value::as_object) {
        for (key, value) in settings {
            let lower = key.to_lowercase();
            if [
                "dtype",
                "quant",
                "precision",
                "activation",
                "kv",
                "fp16",
                "bf16",
                "f16",
                "q8",
                "q4",
                "compile",
            ]
            .iter()
            .any(|needle| lower.contains(needle))
            {
                policy.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(context_limit) = engine.get("context_limit") {
        policy.insert("context_limit".to_string(), context_limit.clone());
    }
    if let Some(kv_dtypes) = engine.pointer("/capabilities/kv_dtypes") {
        policy.insert("kv_dtypes".to_string(), kv_dtypes.clone());
    }
    Value::Object(policy)
}

struct ScoredDocument {
    metrics: DocumentMetrics,
    readback_bytes: u64,
    synchronizations: u64,
}

fn score_documents(
    client: &Client,
    model: &str,
    selected: &[&DocumentRecord],
    options: &RunOptions,
    window: usize,
) -> Result<(Vec<DocumentMetrics>, u64, u64), String> {
    let total = selected.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<Option<DocumentMetrics>>> =
        std::sync::Mutex::new(vec![None; total]);
    let readback = std::sync::atomic::AtomicU64::new(0);
    let synchronizations = std::sync::atomic::AtomicU64::new(0);
    let errors: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..options.concurrency {
            let client = client.clone();
            let results = &results;
            let errors = &errors;
            let next = &next;
            let readback = &readback;
            let synchronizations = &synchronizations;
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if index >= total {
                        break;
                    }
                    match score_document(&client, model, selected, index, options, window) {
                        Ok(scored) => {
                            results.lock().expect("result lock")[index] = Some(scored.metrics);
                            readback.fetch_add(
                                scored.readback_bytes,
                                std::sync::atomic::Ordering::SeqCst,
                            );
                            synchronizations.fetch_add(
                                scored.synchronizations,
                                std::sync::atomic::Ordering::SeqCst,
                            );
                            if options.verbose {
                                eprintln!(
                                    "fifieval: scored {} ({}/{total})",
                                    selected[index].id,
                                    index + 1
                                );
                            }
                        }
                        Err(error) => errors.lock().expect("error lock").push(error),
                    }
                }
            });
        }
    });
    let mut errors = errors.into_inner().expect("error lock");
    if !errors.is_empty() {
        errors.sort();
        return Err(format!(
            "{} of {total} documents failed; first: {}",
            errors.len(),
            errors[0]
        ));
    }
    let results = results.into_inner().expect("result lock");
    let mut out = Vec::with_capacity(total);
    for result in results {
        out.push(result.ok_or_else(|| "a scored document went missing".to_string())?);
    }
    Ok((
        out,
        readback.load(std::sync::atomic::Ordering::SeqCst),
        synchronizations.load(std::sync::atomic::Ordering::SeqCst),
    ))
}

#[allow(clippy::too_many_arguments)]
fn score_document(
    client: &Client,
    model: &str,
    selected: &[&DocumentRecord],
    index: usize,
    options: &RunOptions,
    window: usize,
) -> Result<ScoredDocument, String> {
    let record = selected[index];
    let document_ids = client.encode(model, &record.text)?;
    if document_ids.len() < 2 {
        return Err(format!(
            "document {} tokenizes to {} tokens; at least two are needed",
            record.id,
            document_ids.len()
        ));
    }
    let prefix_ids = match options.representation.as_str() {
        "raw" => Vec::new(),
        "path_prefixed" => {
            let header = format!("{}\n", record.source);
            client.encode(model, &header)?
        }
        "repo_pack" => {
            let neighbors: Vec<&DocumentRecord> = selected[..index]
                .iter()
                .rev()
                .take(options.pack_documents)
                .copied()
                .collect();
            if neighbors.is_empty() {
                Vec::new()
            } else {
                let mut text = String::new();
                for neighbor in neighbors.into_iter().rev() {
                    text.push_str(&neighbor.text);
                    text.push_str("\n\n");
                }
                client.encode(model, &text)?
            }
        }
        other => return Err(format!("unknown representation {other}")),
    };
    let prefix_len = prefix_ids.len();
    let (prefix_used, prefix_truncated) = truncate_prefix(prefix_ids, window);
    let chunks = plan_chunks(&document_ids, &prefix_used, window, options.carry_tokens);
    let mut bits = 0.0;
    let mut scored_bytes = 0u64;
    let mut scored_tokens = 0u64;
    let mut entropy_weighted = 0.0;
    let mut readback_bytes = 0u64;
    let mut synchronizations = 0u64;
    for (prompt, continuation) in &chunks {
        if continuation.is_empty() {
            continue;
        }
        let reply = client.score(model, prompt, continuation, options.top_n)?;
        bits += reply.bits;
        scored_bytes += reply.continuation_bytes;
        scored_tokens += reply.scored_tokens;
        readback_bytes += reply.readback_bytes;
        synchronizations += reply.synchronizations;
        if let Some(entropy) = reply.entropy_nats {
            entropy_weighted += entropy * reply.scored_tokens as f64;
        }
    }
    if scored_tokens == 0 {
        return Err(format!("document {} scored no tokens", record.id));
    }
    let tokens = (prefix_len + document_ids.len()) as u64;
    let entropy_nats = (entropy_weighted != 0.0).then(|| entropy_weighted / scored_tokens as f64);
    let denominator_bytes = match options.denominator.as_str() {
        "scored_tokens" => scored_bytes,
        _ => record.bytes(),
    };
    if prefix_truncated && options.verbose {
        eprintln!(
            "fifieval: document {} had its masked prefix truncated to the window budget",
            record.id
        );
    }
    let metrics = DocumentMetrics::from_nll(
        &record.id,
        &record.domain,
        &record.split,
        record.language.clone(),
        tokens,
        scored_tokens,
        denominator_bytes,
        scored_bytes,
        bits * metrics::LN2,
        entropy_nats,
        chunks.len() as u32,
    )
    .map_err(|error| error.to_string())?;
    Ok(ScoredDocument {
        metrics,
        readback_bytes,
        synchronizations,
    })
}

fn truncate_prefix(prefix: Vec<u32>, window: usize) -> (Vec<u32>, bool) {
    let budget = (window / 2).max(1);
    if prefix.len() <= budget {
        (prefix, false)
    } else {
        (prefix[prefix.len() - budget..].to_vec(), true)
    }
}

fn plan_chunks(
    document_ids: &[u32],
    prefix: &[u32],
    window: usize,
    carry: usize,
) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut chunks = Vec::new();
    let mut history: Vec<u32> = prefix.to_vec();
    history.push(document_ids[0]);
    let mut position = 1;
    while position < document_ids.len() {
        let prompt_len = history.len().min(carry).max(1).min(window - 1);
        let prompt = history[history.len() - prompt_len..].to_vec();
        let capacity = window.saturating_sub(prompt.len()).max(1);
        let end = (position + capacity).min(document_ids.len());
        let continuation = document_ids[position..end].to_vec();
        history.extend_from_slice(&continuation);
        position = end;
        chunks.push((prompt, continuation));
    }
    if chunks.is_empty() {
        chunks.push((history, Vec::new()));
    }
    chunks
}

fn write_run(
    out: &Path,
    record: &RunRecord,
    documents: &[DocumentMetrics],
    summary: &metrics::CorpusSummary,
) -> Result<(), String> {
    std::fs::create_dir_all(out)
        .map_err(|error| format!("cannot create {}: {error}", out.display()))?;
    write_json(
        &out.join(RUN_FILE),
        &serde_json::to_value(record).map_err(|error| error.to_string())?,
    )?;
    let documents_path = out.join(DOCUMENTS_FILE);
    let file = std::fs::File::create(&documents_path)
        .map_err(|error| format!("cannot create {}: {error}", documents_path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    for document in documents {
        let line = serde_json::to_string(document).map_err(|error| error.to_string())?;
        writeln!(writer, "{line}").map_err(|error| error.to_string())?;
    }
    std::io::Write::flush(&mut writer).map_err(|error| error.to_string())?;
    write_json(
        &out.join(SUMMARY_FILE),
        &serde_json::to_value(summary).map_err(|error| error.to_string())?,
    )?;
    let scorecard = Scorecard::new(
        record.model.name.clone(),
        Some(record.run_id.clone()),
        Some(record.corpus.corpus_id.clone()),
        Some(record.corpus.version.clone()),
        documents,
    )
    .map_err(|error| error.to_string())?;
    std::fs::write(out.join("scorecard.md"), scorecard.to_markdown())
        .map_err(|error| format!("cannot write the scorecard: {error}"))?;
    Ok(())
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|error| error.to_string())?;
    std::fs::write(path, text + "\n")
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
}

fn compare_command(args: &[String]) -> Result<(), String> {
    let parsed = parse(
        args,
        &["out", "draws", "seed", "metric", "margin", "alpha"],
        &[],
    )?;
    let reference_dir = positional_dir(&parsed, 0)?;
    let candidate_dir = positional_dir(&parsed, 1)?;
    let out = PathBuf::from(required(&parsed, "out")?);
    let draws = optional_number(&parsed, "draws", DEFAULT_DRAWS)?;
    let seed = optional_number(&parsed, "seed", DEFAULT_SEED)?;
    let metric = parsed
        .flags
        .get("metric")
        .cloned()
        .unwrap_or_else(|| "bpb".to_string());
    let margin = match parsed.flags.get("margin") {
        Some(value) => value
            .parse::<f64>()
            .map_err(|_| format!("--margin must be a number, got {value}"))?,
        None => f64::NAN,
    };
    let alpha = optional_number(&parsed, "alpha", 0.05f64)?;
    let reference = load_run(&reference_dir)?;
    let candidate = load_run(&candidate_dir)?;
    reference.run.verify().map_err(|error| error.to_string())?;
    candidate.run.verify().map_err(|error| error.to_string())?;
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
    let policy_matches = reference.run.scoring_policy.window_tokens
        == candidate.run.scoring_policy.window_tokens
        && reference.run.scoring_policy.carry_tokens == candidate.run.scoring_policy.carry_tokens
        && reference.run.scoring_policy.top_n == candidate.run.scoring_policy.top_n;
    let deltas = stats::paired_deltas(&reference.documents, &candidate.documents, &metric)
        .map_err(|error| error.to_string())?;
    let comparison = stats::compare(
        &reference.documents,
        &candidate.documents,
        &metric,
        draws,
        seed,
    )
    .map_err(|error| error.to_string())?;
    let gate = if margin.is_nan() {
        None
    } else {
        let upper = if (alpha - 0.05).abs() < 1e-12 {
            comparison.bootstrap.ci95.1
        } else if (alpha - 0.10).abs() < 1e-12 {
            comparison.bootstrap.ci90.1
        } else {
            return Err("--alpha must be 0.05 or 0.10 for the interval bound".to_string());
        };
        Some(json!({
            "margin": margin,
            "alpha": alpha,
            "upper_bound": upper,
            "pass": upper <= margin,
            "superior": upper < 0.0,
        }))
    };
    let value = json!({
        "reference": {
            "run_id": reference.run.run_id,
            "model": reference.run.model.name,
            "run_sha256": reference.run.digest(),
        },
        "candidate": {
            "run_id": candidate.run.run_id,
            "model": candidate.run.model.name,
            "run_sha256": candidate.run.digest(),
        },
        "metric": metric,
        "draws": draws,
        "seed": seed,
        "policy_match": policy_matches,
        "reference_scoring_policy": reference.run.scoring_policy,
        "candidate_scoring_policy": candidate.run.scoring_policy,
        "documents": comparison.documents,
        "reference_mean": comparison.reference_mean,
        "candidate_mean": comparison.candidate_mean,
        "mean_delta": comparison.mean_delta,
        "relative_delta": comparison.relative_delta,
        "standard_error": comparison.standard_error,
        "ci90": comparison.bootstrap.ci90,
        "ci95": comparison.bootstrap.ci95,
        "probability_improvement": comparison.bootstrap.probability_improvement,
        "sign_test": comparison.sign_test,
        "permutation_p_two_sided": comparison.permutation_p_two_sided,
        "gate": gate,
        "deltas": deltas,
    });
    write_json(&out, &value)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&value).map_err(|error| error.to_string())?
    );
    if let Some(gate) = &gate
        && gate["pass"].as_bool() == Some(false)
    {
        return Err(format!(
            "the non-inferiority gate failed: the upper bound {:.6} exceeds the margin {margin:.6}",
            gate["upper_bound"].as_f64().unwrap_or(f64::NAN)
        ));
    }
    Ok(())
}

fn load_run(dir: &Path) -> Result<RunResults, String> {
    let run_path = dir.join(RUN_FILE);
    let run: RunRecord = serde_json::from_slice(
        &std::fs::read(&run_path)
            .map_err(|error| format!("cannot read {}: {error}", run_path.display()))?,
    )
    .map_err(|error| format!("{} is not a run record: {error}", run_path.display()))?;
    let documents_path = dir.join(DOCUMENTS_FILE);
    let file = std::fs::File::open(&documents_path)
        .map_err(|error| format!("cannot open {}: {error}", documents_path.display()))?;
    let reader = std::io::BufReader::new(file);
    let mut documents = Vec::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let document: DocumentMetrics = serde_json::from_str(&line).map_err(|error| {
            format!(
                "{} line {}: not a document measure: {error}",
                documents_path.display(),
                index + 1
            )
        })?;
        documents.push(document);
    }
    Ok(RunResults { run, documents })
}

fn scorecard_command(args: &[String]) -> Result<(), String> {
    let parsed = parse(args, &["out", "markdown"], &[])?;
    if parsed.positional.is_empty() {
        return Err(
            "usage: fifieval scorecard RUN_DIR... --out FILE [--markdown FILE]".to_string(),
        );
    }
    let out = PathBuf::from(required(&parsed, "out")?);
    let mut scorecards = Vec::new();
    let mut markdown = String::new();
    for dir in &parsed.positional {
        let results = load_run(Path::new(dir))?;
        results.run.verify().map_err(|error| error.to_string())?;
        let scorecard = Scorecard::new(
            results.run.model.name.clone(),
            Some(results.run.run_id.clone()),
            Some(results.run.corpus.corpus_id.clone()),
            Some(results.run.corpus.version.clone()),
            &results.documents,
        )
        .map_err(|error| error.to_string())?;
        markdown.push_str(&scorecard.to_markdown());
        markdown.push('\n');
        scorecards.push(scorecard);
    }
    let value = serde_json::to_value(&scorecards).map_err(|error| error.to_string())?;
    write_json(&out, &value)?;
    if let Some(path) = parsed.flags.get("markdown") {
        std::fs::write(path, markdown).map_err(|error| format!("cannot write {path}: {error}"))?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&value).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn pareto_command(args: &[String]) -> Result<(), String> {
    let parsed = parse(args, &["out"], &[])?;
    let input = positional_file(&parsed, 0)?;
    let out = PathBuf::from(required(&parsed, "out")?);
    let value: Value = serde_json::from_slice(
        &std::fs::read(&input)
            .map_err(|error| format!("cannot read {}: {error}", input.display()))?,
    )
    .map_err(|error| format!("{} is not JSON: {error}", input.display()))?;
    let points: Vec<ParetoPoint> = if let Some(points) = value.get("points") {
        serde_json::from_value(points.clone()).map_err(|error| error.to_string())?
    } else {
        serde_json::from_value(value).map_err(|error| error.to_string())?
    };
    let result = scorecard::pareto_frontier(&points);
    let output = json!({
        "points": points,
        "frontier": result.frontier,
        "ineligible": result.ineligible,
    });
    write_json(&out, &output)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&output).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn hash_command(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: fifieval hash FILE...".to_string());
    }
    let mut rows = Vec::new();
    for path in args {
        let path = Path::new(path);
        let sha256 = hash_file(path)?;
        let bytes = std::fs::metadata(path)
            .map_err(|error| format!("cannot stat {}: {error}", path.display()))?
            .len();
        rows.push(json!({
            "path": path.display().to_string(),
            "sha256": sha256,
            "bytes": bytes,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&Value::Array(rows)).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn hash_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn iso8601_now() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let (year, month, day) = civil_from_days(seconds.div_euclid(86_400));
    let time = seconds.rem_euclid(86_400);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        time / 3_600,
        (time % 3_600) / 60,
        time % 60
    )
}

/// Howard Hinnant's civil-from-days algorithm.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_prime + 2) / 5 + 1) as u32;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

fn selftest() -> Result<(), String> {
    let mut checks = 0usize;
    let mut check = |condition: bool, name: &str| -> Result<(), String> {
        checks += 1;
        if condition {
            Ok(())
        } else {
            Err(format!("selftest failed: {name}"))
        }
    };
    let document = DocumentMetrics::new(
        "doc",
        "code",
        "qualification",
        Some("en".to_string()),
        10,
        9,
        16,
        15,
        8.0,
        Some(1.0),
        1,
    )
    .map_err(|error| error.to_string())?;
    check(
        (document.bpb - 0.5).abs() < 1e-12,
        "bpb is bits over document bytes",
    )?;
    check(
        (document.perplexity - (8.0 * metrics::LN2 / 9.0).exp()).abs() < 1e-12,
        "perplexity",
    )?;
    let summary =
        metrics::summarize(std::slice::from_ref(&document)).map_err(|error| error.to_string())?;
    check((summary.overall_bpb - 0.5).abs() < 1e-12, "corpus summary")?;
    let a = corpus::shingles("a b c d", 2);
    let b = corpus::shingles("a b c d e", 2);
    check(
        a.len() == 3 && (corpus::containment(&a, &b) - 1.0).abs() < 1e-12,
        "shingles",
    )?;
    let boot = stats::bootstrap(&[0.1, -0.2, 0.3], 100, 1).map_err(|error| error.to_string())?;
    let again = stats::bootstrap(&[0.1, -0.2, 0.3], 100, 1).map_err(|error| error.to_string())?;
    check(boot == again, "bootstrap determinism")?;
    check(
        (stats::sign_test(&[-1.0; 5]).p_two_sided - 0.0625).abs() < 1e-12,
        "sign test",
    )?;
    check(
        (stats::holm(&[0.01, 0.04, 0.03])[0] - 0.03).abs() < 1e-12,
        "holm",
    )?;
    let points = vec![
        ParetoPoint {
            label: "a".to_string(),
            quality_bpb: 0.5,
            tokens_per_second: Some(10.0),
            peak_memory_bytes: Some(100),
            energy_joules_per_token: Some(0.1),
        },
        ParetoPoint {
            label: "b".to_string(),
            quality_bpb: 0.6,
            tokens_per_second: Some(5.0),
            peak_memory_bytes: Some(200),
            energy_joules_per_token: Some(0.2),
        },
    ];
    check(
        scorecard::pareto_frontier(&points).frontier == vec![0],
        "pareto frontier",
    )?;
    let record = DocumentRecord {
        id: "a".to_string(),
        domain: "code".to_string(),
        language: None,
        split: "qualification".to_string(),
        source: "test".to_string(),
        license: None,
        date: None,
        notes: None,
        text: "hello".to_string(),
    };
    check(corpus::record_digest(&record).len() == 64, "record digest")?;
    println!("selftest: ok ({checks} checks)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{plan_chunks, truncate_prefix};

    #[test]
    fn the_prefix_truncation_keeps_the_last_half_window_and_reports_it() {
        let prefix: Vec<u32> = (0..10).collect();
        let (kept, truncated) = truncate_prefix(prefix, 8);
        assert_eq!(kept, vec![6, 7, 8, 9]);
        assert!(truncated);
        let (kept, truncated) = truncate_prefix(vec![1, 2], 8);
        assert_eq!(kept, vec![1, 2]);
        assert!(!truncated);
    }

    #[test]
    fn chunks_carry_context_and_score_every_document_token_once() {
        let document: Vec<u32> = (0..10).collect();
        let chunks = plan_chunks(&document, &[100], 4, 2);
        let scored: Vec<u32> = chunks
            .iter()
            .flat_map(|(_, continuation)| continuation.iter().copied())
            .collect();
        assert_eq!(scored, (1..10).collect::<Vec<u32>>());
        for (prompt, continuation) in &chunks {
            assert!(
                prompt.len() + continuation.len() <= 4,
                "chunk {:?} {:?} exceeds the window",
                prompt,
                continuation
            );
            assert!(!continuation.is_empty());
        }
        // Every prompt after the first is the tail of the previous chunk: the context overlap
        // is real, and no document token is scored twice.
        for pair in chunks.windows(2) {
            let (previous, next) = (&pair[0], &pair[1]);
            assert!(
                previous.1.ends_with(&next.0),
                "carry {:?} is not the tail of {:?}",
                next.0,
                previous.1
            );
        }
    }

    #[test]
    fn the_selftest_passes() {
        super::selftest().expect("selftest");
    }

    #[test]
    fn the_civil_date_conversion_matches_known_dates() {
        assert_eq!(super::civil_from_days(0), (1970, 1, 1));
        assert_eq!(super::civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(super::civil_from_days(20_819), (2027, 1, 1));
    }

    #[test]
    fn the_committed_seed_corpus_verifies() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qualification/model-eval/corpora/beam2-style-v1");
        let verification =
            fifi::eval::corpus::verify_corpus(&dir).expect("the committed seed corpus verifies");
        assert!(
            verification.documents >= 200,
            "{} documents",
            verification.documents
        );
        assert!(verification.contamination.violations.is_empty());
        assert_eq!(verification.corpus_id, "fifi-beam2-style");
    }
}
