//! Resumable, atomic per-document state persistence for shared evaluation.
//!
//! Every scored document is written atomically under `documents/<id>.json` beside a `state.json`
//! identity manifest. Interrupted or cancelled runs resume from committed documents without
//! rescoring completed items, refuse any configuration or selection drift, and refuse duplicate
//! or out-of-selection stored documents.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::metrics::DocumentMetrics;
use super::provenance::{CorpusRef, ScoringPolicy, ShardRef};

/// One atomically persisted document result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredDocument {
    pub metrics: DocumentMetrics,
    pub readback_bytes: u64,
    pub synchronizations: u64,
}

/// The document selection a run resolved, kept so a resume or a merge can prove that the same
/// documents were scored under the same configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionRef {
    pub split: String,
    pub domains: Option<Vec<String>>,
    pub limit: Option<usize>,
}

/// The resume state of one run shard.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunState {
    pub schema_version: u32,
    pub run_id: String,
    pub corpus: CorpusRef,
    pub model_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub engine_commit: Option<String>,
    pub policy: ScoringPolicy,
    pub shard: Option<ShardRef>,
    pub selection: SelectionRef,
    pub selected_ids: Vec<String>,
}

pub const STATE_FILE: &str = "state.json";
pub const DOCUMENTS_DIR: &str = "documents";

/// The corpus identity: id, version, digest and split. The document count is
/// informational and may differ between shards of one corpus.
pub fn same_corpus(a: &CorpusRef, b: &CorpusRef) -> bool {
    a.corpus_id == b.corpus_id
        && a.version == b.version
        && a.documents_digest == b.documents_digest
        && a.split == b.split
}

pub fn same_policy(a: &ScoringPolicy, b: &ScoringPolicy) -> bool {
    a.representation == b.representation
        && a.denominator == b.denominator
        && a.window_tokens == b.window_tokens
        && a.carry_tokens == b.carry_tokens
        && a.top_n == b.top_n
        && a.include_prompt_logprobs == b.include_prompt_logprobs
        && a.split == b.split
        && a.concurrency == b.concurrency
}

pub fn validate_state(previous: &RunState, current: &RunState) -> Result<(), String> {
    let checks = [
        (
            "schema_version",
            previous.schema_version == current.schema_version,
        ),
        ("corpus", same_corpus(&previous.corpus, &current.corpus)),
        (
            "model_sha256",
            previous.model_sha256 == current.model_sha256,
        ),
        (
            "tokenizer_sha256",
            previous.tokenizer_sha256 == current.tokenizer_sha256,
        ),
        (
            "engine_commit",
            previous.engine_commit == current.engine_commit,
        ),
        (
            "scoring_policy",
            same_policy(&previous.policy, &current.policy),
        ),
        ("shard", previous.shard == current.shard),
        ("selection", previous.selection == current.selection),
        (
            "selected_documents",
            previous.selected_ids == current.selected_ids,
        ),
    ];
    for (field, same) in checks {
        if !same {
            return Err(format!(
                "resume refused: {field} differs from the state stored in this directory"
            ));
        }
    }
    Ok(())
}

pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("{} is not valid JSON: {error}", path.display()))
}

/// Atomically writes pretty-printed JSON to `path` via `<stem>.json.tmp` and rename.
///
/// Assumes at most one concurrent writer per target `path` (e.g. one worker per document id).
pub fn write_json_atomic(path: &Path, value: &Value) -> Result<(), String> {
    let temporary = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(value).map_err(|error| error.to_string())?;
    std::fs::write(&temporary, text + "\n")
        .map_err(|error| format!("cannot write {}: {error}", temporary.display()))?;
    std::fs::rename(&temporary, path)
        .map_err(|error| format!("cannot replace {}: {error}", path.display()))
}

pub fn load_completed(
    out: &Path,
    allowed: &HashSet<String>,
) -> Result<BTreeMap<String, StoredDocument>, String> {
    let mut completed = BTreeMap::new();
    let entries = match std::fs::read_dir(out.join(DOCUMENTS_DIR)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(completed),
        Err(error) => {
            return Err(format!(
                "cannot list {}: {error}",
                out.join(DOCUMENTS_DIR).display()
            ));
        }
    };
    for entry in entries {
        let entry = entry.map_err(|error| format!("cannot list a stored document: {error}"))?;
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let document: StoredDocument = read_json(&path)?;
        let id = document.metrics.document_id.clone();
        if !allowed.contains(&id) {
            return Err(format!(
                "stored document {id} is outside the selection this run resolved"
            ));
        }
        if completed.insert(id.clone(), document).is_some() {
            return Err(format!("duplicate stored document {id}"));
        }
    }
    Ok(completed)
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use crate::eval::SCHEMA_VERSION;
    use crate::eval::metrics::{DocumentMetrics, SourceSpan, summarize};
    use crate::property::model::{SequenceModel, run_sequence};
    use crate::property::report::{
        PropertyRun, bounded_cases, replay_hint, rotating_seed, stable_seed, started,
    };
    use crate::property::shrink::ddmin;

    #[derive(Clone, Debug)]
    enum Op {
        CommitNext { doc_pick: usize },
        CancelWithPartialTmp { doc_pick: usize },
        ResumeAndCheck,
        NegativeMutateState { field_idx: usize },
        FinalizeAll,
    }

    fn base_policy() -> ScoringPolicy {
        ScoringPolicy {
            representation: "raw".to_string(),
            denominator: "full_document".to_string(),
            window_tokens: 8192,
            carry_tokens: 1024,
            top_n: 0,
            include_prompt_logprobs: false,
            split: "qualification".to_string(),
            concurrency: 1,
            note: String::new(),
        }
    }

    fn make_state(ids: &[String], shard: Option<ShardRef>) -> RunState {
        RunState {
            schema_version: SCHEMA_VERSION,
            run_id: "prop-resume-run".to_string(),
            corpus: CorpusRef {
                corpus_id: "prop-corpus".to_string(),
                version: "1.0.0".to_string(),
                documents_digest: "a".repeat(64),
                split: "qualification".to_string(),
                documents: ids.len() as u64,
            },
            model_sha256: Some("b".repeat(64)),
            tokenizer_sha256: Some("c".repeat(64)),
            engine_commit: Some("0c3cd78824".to_string()),
            policy: base_policy(),
            shard,
            selection: SelectionRef {
                split: "qualification".to_string(),
                domains: None,
                limit: None,
            },
            selected_ids: ids.to_vec(),
        }
    }

    fn oracle_doc(id: &str, idx: usize) -> StoredDocument {
        let domain = match idx % 3 {
            0 => "general_text",
            1 => "private_code",
            _ => "mathematics",
        };
        let doc_bytes = 80 + (idx as u64) * 17;
        let scored_bytes = doc_bytes - 4;
        let tokens = 20 + (idx as u64) * 3;
        let nll = 6.5 + (idx as f64) * 1.125;
        let metrics = DocumentMetrics::from_nll(
            id,
            domain,
            "qualification",
            Some("en".to_string()),
            tokens,
            tokens - 1,
            doc_bytes,
            scored_bytes,
            nll,
            Some(1.2),
            1,
        )
        .expect("valid metrics")
        .with_source_span(SourceSpan {
            start_byte: 4,
            end_byte: doc_bytes,
        })
        .expect("valid span");
        StoredDocument {
            metrics,
            readback_bytes: (tokens - 1) * 60,
            synchronizations: tokens - 1,
        }
    }

    struct ResumeModel {
        dir: tempfile::TempDir,
        ids: Vec<String>,
        allowed: HashSet<String>,
        state: RunState,
        oracle: BTreeMap<String, StoredDocument>,
        committed: BTreeMap<String, StoredDocument>,
        ops_checked: u64,
    }

    impl ResumeModel {
        fn new(seed: u64) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let count = 3 + (seed as usize % 6);
            let ids: Vec<String> = (0..count).map(|i| format!("doc-{i:02}")).collect();
            let allowed: HashSet<String> = ids.iter().cloned().collect();
            let state = make_state(&ids, Some(ShardRef { index: 0, count: 2 }));
            std::fs::create_dir_all(dir.path().join(DOCUMENTS_DIR)).expect("documents dir");
            write_json_atomic(
                &dir.path().join(STATE_FILE),
                &serde_json::to_value(&state).expect("state json"),
            )
            .expect("write state");
            let oracle: BTreeMap<String, StoredDocument> = ids
                .iter()
                .enumerate()
                .map(|(i, id)| (id.clone(), oracle_doc(id, i)))
                .collect();
            Self {
                dir,
                ids,
                allowed,
                state,
                oracle,
                committed: BTreeMap::new(),
                ops_checked: 0,
            }
        }

        fn doc_path(&self, id: &str) -> std::path::PathBuf {
            self.dir
                .path()
                .join(DOCUMENTS_DIR)
                .join(format!("{id}.json"))
        }

        fn check_invariants(&self) -> Result<(), String> {
            let loaded_state: RunState = read_json(&self.dir.path().join(STATE_FILE))?;
            validate_state(&loaded_state, &self.state)?;
            let loaded = load_completed(self.dir.path(), &self.allowed)?;
            if loaded.len() != self.committed.len() {
                return Err(format!(
                    "loaded {} completed docs, model expected {}",
                    loaded.len(),
                    self.committed.len()
                ));
            }
            for (id, expected) in &self.committed {
                let actual = loaded
                    .get(id)
                    .ok_or_else(|| format!("missing committed doc {id}"))?;
                if actual.readback_bytes != expected.readback_bytes
                    || actual.synchronizations != expected.synchronizations
                    || actual.metrics.bits.to_bits() != expected.metrics.bits.to_bits()
                    || actual.metrics.document_bytes != expected.metrics.document_bytes
                {
                    return Err(format!("committed doc {id} drifted on disk"));
                }
            }
            Ok(())
        }
    }

    impl SequenceModel for ResumeModel {
        type Op = Op;

        fn apply(&mut self, op: &Self::Op) -> Result<(), String> {
            self.ops_checked += 1;
            match *op {
                Op::CommitNext { doc_pick } => {
                    let pending: Vec<String> = self
                        .ids
                        .iter()
                        .filter(|id| !self.committed.contains_key(*id))
                        .cloned()
                        .collect();
                    if pending.is_empty() {
                        return Ok(());
                    }
                    let id = &pending[doc_pick % pending.len()];
                    let doc = self.oracle[id].clone();
                    let path = self.doc_path(id);
                    write_json_atomic(&path, &serde_json::to_value(&doc).unwrap())?;
                    if path.with_extension("json.tmp").exists() {
                        return Err(format!("leftover .json.tmp after atomic write of {id}"));
                    }
                    self.committed.insert(id.clone(), doc);
                    Ok(())
                }
                Op::CancelWithPartialTmp { doc_pick } => {
                    // Simulate an interrupted write leaving truncated JSON in a .json.tmp file.
                    let id = &self.ids[doc_pick % self.ids.len()];
                    let tmp = self.doc_path(id).with_extension("json.tmp");
                    std::fs::write(&tmp, "{\"metrics\": {\"document_id\": \"truncated")
                        .map_err(|e| format!("write partial tmp: {e}"))?;
                    Ok(())
                }
                Op::ResumeAndCheck => {
                    let loaded_state: RunState = read_json(&self.dir.path().join(STATE_FILE))?;
                    let mut resumed_state = self.state.clone();
                    resumed_state.run_id = format!("resumed-{}", self.ops_checked);
                    resumed_state.corpus.documents = 999;
                    resumed_state.policy.note = "resumed note".to_string();
                    validate_state(&loaded_state, &resumed_state)?;
                    let loaded = load_completed(self.dir.path(), &self.allowed)?;
                    let expected_pending: Vec<&String> = self
                        .ids
                        .iter()
                        .filter(|id| !self.committed.contains_key(*id))
                        .collect();
                    let actual_pending: Vec<&String> = self
                        .ids
                        .iter()
                        .filter(|id| !loaded.contains_key(*id))
                        .collect();
                    if expected_pending != actual_pending {
                        return Err(format!(
                            "resume pending set mismatch: expected {expected_pending:?}, got {actual_pending:?}"
                        ));
                    }
                    Ok(())
                }
                Op::NegativeMutateState { field_idx } => {
                    let mut bad = self.state.clone();
                    let expected_tag = match field_idx % 9 {
                        0 => {
                            bad.schema_version += 1;
                            "schema_version"
                        }
                        1 => {
                            bad.corpus.documents_digest = "f".repeat(64);
                            "corpus"
                        }
                        2 => {
                            bad.model_sha256 = Some("0".repeat(64));
                            "model_sha256"
                        }
                        3 => {
                            bad.tokenizer_sha256 = Some("0".repeat(64));
                            "tokenizer_sha256"
                        }
                        4 => {
                            bad.engine_commit = Some("deadbeef00".to_string());
                            "engine_commit"
                        }
                        5 => {
                            bad.policy.denominator = "scored_tokens".to_string();
                            "scoring_policy"
                        }
                        6 => {
                            bad.shard = Some(ShardRef { index: 1, count: 2 });
                            "shard"
                        }
                        7 => {
                            bad.selection.limit = Some(1);
                            "selection"
                        }
                        _ => {
                            bad.selected_ids.push("doc-extra".to_string());
                            "selected_documents"
                        }
                    };
                    match validate_state(&self.state, &bad) {
                        Ok(()) => Err(format!(
                            "negative control failed: mutated {expected_tag} was accepted"
                        )),
                        Err(msg) if msg.contains(expected_tag) => Ok(()),
                        Err(msg) => Err(format!(
                            "mutated {expected_tag} failed with unexpected error: {msg}"
                        )),
                    }
                }
                Op::FinalizeAll => {
                    for id in &self.ids {
                        if !self.committed.contains_key(id) {
                            let doc = self.oracle[id].clone();
                            let path = self.doc_path(id);
                            write_json_atomic(&path, &serde_json::to_value(&doc).unwrap())?;
                            self.committed.insert(id.clone(), doc);
                        }
                    }
                    let loaded = load_completed(self.dir.path(), &self.allowed)?;
                    let resumed_docs: Vec<DocumentMetrics> =
                        loaded.values().map(|d| d.metrics.clone()).collect();
                    let oracle_docs: Vec<DocumentMetrics> =
                        self.oracle.values().map(|d| d.metrics.clone()).collect();
                    let resumed_summary = summarize(&resumed_docs).map_err(|e| e.to_string())?;
                    let oracle_summary = summarize(&oracle_docs).map_err(|e| e.to_string())?;
                    if resumed_summary.overall_bpb.to_bits() != oracle_summary.overall_bpb.to_bits()
                        || resumed_summary.pooled_bpb.to_bits()
                            != oracle_summary.pooled_bpb.to_bits()
                        || resumed_summary.documents != oracle_summary.documents
                    {
                        return Err(
                            "resumed final summary diverged from uninterrupted oracle".to_string()
                        );
                    }
                    Ok(())
                }
            }
        }

        fn check(&self) -> Result<(), String> {
            self.check_invariants()
        }
    }

    fn generated_ops(seed: u64) -> Vec<Op> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let len = 6 + (next() as usize % 8);
        let mut ops = Vec::with_capacity(len + 1);
        for _ in 0..len {
            let pick = next() as usize;
            let op = match pick % 4 {
                0 => Op::CommitNext {
                    doc_pick: next() as usize,
                },
                1 => Op::CancelWithPartialTmp {
                    doc_pick: next() as usize,
                },
                2 => Op::ResumeAndCheck,
                _ => Op::NegativeMutateState {
                    field_idx: next() as usize,
                },
            };
            ops.push(op);
        }
        ops.push(Op::FinalizeAll);
        ops
    }

    #[test]
    fn resume_and_cancellation_property_campaign() {
        let seed = stable_seed("eval.resume.and_cancellation");
        let cases = bounded_cases();
        let started = started();
        let mut total_ops = 0u64;
        for case in 0..cases {
            let case_seed = rotating_seed("eval.resume.and_cancellation", u64::from(case));
            let ops = generated_ops(case_seed);
            let mut model = ResumeModel::new(case_seed);
            if let Err(failure) = run_sequence(&mut model, &ops) {
                let minimized = ddmin(&ops, |seq| {
                    let mut fresh = ResumeModel::new(case_seed);
                    run_sequence(&mut fresh, seq).is_err()
                });
                panic!(
                    "case {case} (seed {case_seed}): {failure}; minimized {:?} (attempts {}); {}",
                    minimized.value,
                    minimized.attempts,
                    replay_hint("eval.resume.and_cancellation", seed, &minimized.value)
                );
            }
            total_ops += model.ops_checked;
        }
        PropertyRun::new(
            "eval.resume.and_cancellation",
            seed,
            cases,
            started.elapsed(),
            vec![("ops", total_ops)],
        )
        .finish();
    }

    #[test]
    fn load_completed_negative_controls_refuse_outsiders_duplicates_and_corrupt_json() {
        let allowed = HashSet::from(["doc-00".to_string()]);

        // Out-of-selection document refused.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join(DOCUMENTS_DIR)).unwrap();
        write_json_atomic(
            &dir.path().join(DOCUMENTS_DIR).join("doc-00.json"),
            &serde_json::to_value(oracle_doc("doc-outside", 0)).unwrap(),
        )
        .unwrap();
        assert!(
            load_completed(dir.path(), &allowed)
                .expect_err("outsider must fail")
                .contains("outside the selection")
        );

        // Duplicate document id across two files refused.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join(DOCUMENTS_DIR)).unwrap();
        let doc = serde_json::to_value(oracle_doc("doc-00", 0)).unwrap();
        write_json_atomic(&dir.path().join(DOCUMENTS_DIR).join("a.json"), &doc).unwrap();
        write_json_atomic(&dir.path().join(DOCUMENTS_DIR).join("b.json"), &doc).unwrap();
        assert!(
            load_completed(dir.path(), &allowed)
                .expect_err("duplicate must fail")
                .contains("duplicate stored document")
        );

        // Corrupt committed .json refused (whereas .json.tmp is ignored).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join(DOCUMENTS_DIR)).unwrap();
        std::fs::write(
            dir.path().join(DOCUMENTS_DIR).join("doc-00.json"),
            "{broken",
        )
        .unwrap();
        assert!(
            load_completed(dir.path(), &allowed)
                .expect_err("corrupt committed json must fail")
                .contains("not valid JSON")
        );
    }
}
