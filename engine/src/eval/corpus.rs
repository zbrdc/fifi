//! Versioned evaluation corpora: manifests, document digests, split isolation and
//! decontamination.
//!
//! A corpus directory holds `manifest.json` and `documents.jsonl`. Every document carries its
//! domain, language, split, source, license and text. The manifest carries the corpus id and
//! version, the split and decontamination policies, per-domain counts and byte totals, and a
//! digest over every document record. `verify` recomputes all of it and fails closed.
//!
//! Decontamination follows the pretraining-validation convention. A document is contaminated
//! under one condition. More than a threshold of its distinct 13-token shingles appear in a
//! document of another split (or in an external corpus). Shingles are taken over lowercase
//! whitespace-separated tokens of the normalized text. That is a deterministic proxy for
//! tokenizer-specific token shingles. It needs no tokenizer, so one corpus can be
//! decontaminated against another before any model is chosen, and the method is recorded in the
//! manifest.
//!
//! The check is exact set containment, not an approximation. It is intended for corpora of
//! hundreds to a few thousand documents. A web-scale corpus needs a MinHash index and is out of
//! scope for this module.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::types::{EvalError, EvalResult, SCHEMA_VERSION};

/// The name of the manifest file in a corpus directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The name of the document file in a corpus directory.
pub const DOCUMENTS_FILE: &str = "documents.jsonl";
/// The domain tag of the manifest schema.
const DIGEST_TAG: &[u8] = b"fifi-eval-corpus-documents-v1";

/// One document of a corpus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DocumentRecord {
    /// This is a stable id, unique inside the corpus. The id is stable across corpus versions
    /// for an unchanged document.
    pub id: String,
    pub domain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// `qualification` for the independent holdout, `development` for the tuning split.
    pub split: String,
    /// Where the document came from: a path, URL or collection name.
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// This field holds the document's own date (publication or commit date) in
    /// ISO 8601, for a date that is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// The exact UTF-8 text. The corpus digest and every byte count are computed over it.
    pub text: String,
}

impl DocumentRecord {
    /// The SHA-256 of the document's text bytes.
    pub fn text_sha256(&self) -> String {
        sha256_hex(self.text.as_bytes())
    }

    /// The UTF-8 byte length of the text.
    pub fn bytes(&self) -> u64 {
        self.text.len() as u64
    }
}

/// How the corpus is split and which split is the independent holdout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitPolicy {
    /// The independent holdout, never used for tuning. Default name: `qualification`.
    pub holdout: String,
    /// The tuning split. Default name: `development`.
    pub development: String,
    /// The deterministic assignment rule, stated in words.
    pub assignment: String,
    /// Documents shorter than this are excluded, so the unscored first token stays a bounded
    /// share of the byte denominator.
    pub minimum_document_bytes: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// The decontamination rule the corpus was built under.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecontaminationPolicy {
    /// The shingle width in tokens. Thirteen is the pretraining-validation convention.
    pub shingle_tokens: u32,
    /// A document is contaminated above this containment of its distinct shingles.
    pub containment_threshold: f64,
    /// How text is normalized before shingling.
    pub normalization: String,
    /// Whether the corpus was decontaminated against its own splits and the declared external
    /// corpora at build time.
    pub applied: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// The declared facts of one domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainSpec {
    pub domain: String,
    pub documents: u64,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// The document representation the domain scores: `raw`, `path_prefixed` or `repo_pack`.
    pub representation: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// The manifest of a corpus directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusManifest {
    pub schema_version: u32,
    /// Stable corpus identity, e.g. `fifi-beam2-style`.
    pub corpus_id: String,
    /// Semantic version of the corpus contents.
    pub version: String,
    pub created_at: String,
    pub description: String,
    /// The collection cutoff: documents must be dated after it where the domain requires it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff: Option<String>,
    pub split_policy: SplitPolicy,
    pub decontamination: DecontaminationPolicy,
    pub domains: Vec<DomainSpec>,
    pub document_count: u64,
    pub total_bytes: u64,
    /// SHA-256 over every document record, in file order.
    pub documents_digest: String,
}

/// The result of a check of a corpus directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusVerification {
    pub corpus_id: String,
    pub version: String,
    pub documents: u64,
    pub total_bytes: u64,
    pub documents_digest: String,
    pub splits: HashMap<String, u64>,
    pub domains: HashMap<String, u64>,
    pub contamination: ContaminationReport,
}

/// A contamination finding: `document_id` shares more than the threshold of its shingles with
/// `other_document_id`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContaminationViolation {
    pub document_id: String,
    pub split: String,
    pub other_document_id: String,
    pub other_split: String,
    pub containment: f64,
}

/// The contamination findings of one corpus or corpus pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContaminationReport {
    pub shingle_tokens: u32,
    pub threshold: f64,
    /// The largest containment found, including findings below the threshold.
    pub max_containment: f64,
    pub pairs_checked: u64,
    pub violations: Vec<ContaminationViolation>,
}

impl ContaminationReport {
    /// The report of an empty comparison.
    pub fn empty(shingle_tokens: u32, threshold: f64) -> Self {
        Self {
            shingle_tokens,
            threshold,
            max_containment: 0.0,
            pairs_checked: 0,
            violations: Vec::new(),
        }
    }
}

/// Lowercase hexadecimal SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn hash_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// The digest of one document record: its identity, domain, split and exact text bytes.
pub fn record_digest(record: &DocumentRecord) -> String {
    let mut hasher = Sha256::new();
    hash_field(&mut hasher, record.id.as_bytes());
    hash_field(&mut hasher, record.domain.as_bytes());
    hash_field(&mut hasher, record.split.as_bytes());
    hash_field(&mut hasher, record.text.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// The digest of every document record, in order. A reordered corpus is a different corpus.
pub fn documents_digest(records: &[DocumentRecord]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(DIGEST_TAG);
    hasher.update((records.len() as u64).to_le_bytes());
    for record in records {
        hasher.update(hex_decode(&record_digest(record)));
    }
    format!("{:x}", hasher.finalize())
}

fn hex_decode(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (index, byte) in out.iter_mut().enumerate() {
        let position = index * 2;
        *byte = u8::from_str_radix(&hex[position..position + 2], 16).expect("digest hex");
    }
    out
}

/// Reads a corpus directory.
pub fn load_corpus(dir: &Path) -> EvalResult<(CorpusManifest, Vec<DocumentRecord>)> {
    let manifest_path = dir.join(MANIFEST_FILE);
    let documents_path = dir.join(DOCUMENTS_FILE);
    let manifest_bytes = std::fs::read(&manifest_path)
        .map_err(|error| EvalError(format!("cannot read {}: {error}", manifest_path.display())))?;
    let manifest: CorpusManifest = serde_json::from_slice(&manifest_bytes).map_err(|error| {
        EvalError(format!(
            "{} is not a corpus manifest: {error}",
            manifest_path.display()
        ))
    })?;
    let file = std::fs::File::open(&documents_path)
        .map_err(|error| EvalError(format!("cannot open {}: {error}", documents_path.display())))?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    for (index, line) in reader.lines().enumerate() {
        let line =
            line.map_err(|error| EvalError(format!("{}: {error}", documents_path.display())))?;
        if line.trim().is_empty() {
            continue;
        }
        let record: DocumentRecord = serde_json::from_str(&line).map_err(|error| {
            EvalError(format!(
                "{} line {}: not a document record: {error}",
                documents_path.display(),
                index + 1
            ))
        })?;
        records.push(record);
    }
    Ok((manifest, records))
}

/// The distinct normalized token shingles of a text, as 64-bit hashes.
pub fn shingles(text: &str, width: u32) -> HashSet<u64> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let width = width.max(1) as usize;
    let mut out = HashSet::with_capacity(tokens.len().saturating_sub(width - 1));
    if tokens.len() < width {
        return out;
    }
    for window in tokens.windows(width) {
        out.insert(shingle_hash(window));
    }
    out
}

/// FNV-1a over the token, then a polynomial combination of the window.
fn shingle_hash(window: &[&str]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for token in window {
        let mut token_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in token.bytes() {
            token_hash ^= byte as u64;
            token_hash = token_hash.wrapping_mul(0x1000_0000_01b3);
        }
        hash = hash.wrapping_mul(1_000_003).wrapping_add(token_hash);
    }
    hash
}

/// `|a intersect b| / |a|`: the share of `a`'s distinct shingles that appear in `b`.
pub fn containment(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    a.iter().filter(|shingle| b.contains(*shingle)).count() as f64 / a.len() as f64
}

/// The largest containment of each target document against any document of `against`.
pub fn decontamination_report(
    targets: &[DocumentRecord],
    against: &[DocumentRecord],
    shingle_tokens: u32,
    threshold: f64,
) -> ContaminationReport {
    let target_sets: Vec<HashSet<u64>> = targets
        .iter()
        .map(|record| shingles(&record.text, shingle_tokens))
        .collect();
    let against_sets: Vec<HashSet<u64>> = against
        .iter()
        .map(|record| shingles(&record.text, shingle_tokens))
        .collect();
    let mut report = ContaminationReport::empty(shingle_tokens, threshold);
    for (target_index, target) in targets.iter().enumerate() {
        for (other_index, other) in against.iter().enumerate() {
            if target.id == other.id && target.source == other.source {
                continue;
            }
            let value = containment(&target_sets[target_index], &against_sets[other_index]);
            report.pairs_checked += 1;
            report.max_containment = report.max_containment.max(value);
            if value > threshold {
                report.violations.push(ContaminationViolation {
                    document_id: target.id.clone(),
                    split: target.split.clone(),
                    other_document_id: other.id.clone(),
                    other_split: other.split.clone(),
                    containment: value,
                });
            }
        }
    }
    report.violations.sort_by(|a, b| {
        b.containment
            .total_cmp(&a.containment)
            .then_with(|| a.document_id.cmp(&b.document_id))
    });
    report
}

struct CorpusTotals {
    total_bytes: u64,
    splits: HashMap<String, u64>,
    domains: HashMap<String, u64>,
    domain_bytes: HashMap<String, u64>,
}

/// Checks manifest metadata, document digest, and document count, then returns the digest.
fn verify_corpus_manifest_header(
    manifest: &CorpusManifest,
    records: &[DocumentRecord],
) -> EvalResult<String> {
    if manifest.schema_version != SCHEMA_VERSION {
        return Err(EvalError(format!(
            "manifest schema_version {} is not {SCHEMA_VERSION}",
            manifest.schema_version
        )));
    }
    if manifest.corpus_id.trim().is_empty() || manifest.version.trim().is_empty() {
        return Err(EvalError(
            "corpus_id and version must not be empty".to_string(),
        ));
    }
    let digest = documents_digest(records);
    if digest != manifest.documents_digest {
        return Err(EvalError(format!(
            "documents_digest is {}, the manifest says {}",
            digest, manifest.documents_digest
        )));
    }
    if records.len() as u64 != manifest.document_count {
        return Err(EvalError(format!(
            "the corpus holds {} documents, the manifest says {}",
            records.len(),
            manifest.document_count
        )));
    }
    Ok(digest)
}

/// Checks each document against the split policy and collects byte and count totals.
fn collect_corpus_totals(
    records: &[DocumentRecord],
    policy: &SplitPolicy,
) -> EvalResult<CorpusTotals> {
    let mut seen_ids: HashSet<&str> = HashSet::new();
    let mut total_bytes = 0u64;
    let mut splits: HashMap<String, u64> = HashMap::new();
    let mut domains: HashMap<String, u64> = HashMap::new();
    let mut domain_bytes: HashMap<String, u64> = HashMap::new();
    for record in records {
        if record.id.trim().is_empty() {
            return Err(EvalError("a document has an empty id".to_string()));
        }
        if !seen_ids.insert(record.id.as_str()) {
            return Err(EvalError(format!(
                "document id {} appears more than once in the corpus",
                record.id
            )));
        }
        if record.domain.trim().is_empty() {
            return Err(EvalError(format!("document {} has no domain", record.id)));
        }
        if record.text.is_empty() {
            return Err(EvalError(format!("document {} has no text", record.id)));
        }
        if (record.text.len() as u64) < policy.minimum_document_bytes {
            return Err(EvalError(format!(
                "document {} is {} bytes, below the {}-byte minimum",
                record.id,
                record.text.len(),
                policy.minimum_document_bytes
            )));
        }
        if record.split != policy.holdout && record.split != policy.development {
            return Err(EvalError(format!(
                "document {} is in split {}, which the split policy does not declare",
                record.id, record.split
            )));
        }
        total_bytes += record.bytes();
        *splits.entry(record.split.clone()).or_default() += 1;
        *domains.entry(record.domain.clone()).or_default() += 1;
        *domain_bytes.entry(record.domain.clone()).or_default() += record.bytes();
    }
    Ok(CorpusTotals {
        total_bytes,
        splits,
        domains,
        domain_bytes,
    })
}

/// Checks that manifest domain specs match observed counts and cover every observed domain.
fn verify_domain_totals(manifest: &CorpusManifest, totals: &CorpusTotals) -> EvalResult<()> {
    let mut declared_domains: HashSet<&str> = HashSet::new();
    for spec in &manifest.domains {
        if !declared_domains.insert(spec.domain.as_str()) {
            return Err(EvalError(format!(
                "domain {} is declared twice",
                spec.domain
            )));
        }
        let documents = totals.domains.get(&spec.domain).copied().unwrap_or(0);
        if documents != spec.documents {
            return Err(EvalError(format!(
                "domain {} holds {documents} documents, the manifest says {}",
                spec.domain, spec.documents
            )));
        }
        let bytes = totals.domain_bytes.get(&spec.domain).copied().unwrap_or(0);
        if bytes != spec.bytes {
            return Err(EvalError(format!(
                "domain {} holds {bytes} bytes, the manifest says {}",
                spec.domain, spec.bytes
            )));
        }
    }
    for domain in totals.domains.keys() {
        if !declared_domains.contains(domain.as_str()) {
            return Err(EvalError(format!(
                "domain {domain} has documents but no manifest entry"
            )));
        }
    }
    Ok(())
}

/// Verifies every manifest fact of a corpus directory and the split isolation of its documents.
pub fn verify_corpus(dir: &Path) -> EvalResult<CorpusVerification> {
    let (manifest, records) = load_corpus(dir)?;
    let digest = verify_corpus_manifest_header(&manifest, &records)?;
    let totals = collect_corpus_totals(&records, &manifest.split_policy)?;
    if totals.total_bytes != manifest.total_bytes {
        return Err(EvalError(format!(
            "the corpus holds {} bytes, the manifest says {}",
            totals.total_bytes, manifest.total_bytes
        )));
    }
    verify_domain_totals(&manifest, &totals)?;
    let contamination = split_contamination(&records, &manifest);
    if !contamination.violations.is_empty() {
        return Err(EvalError(format!(
            "split isolation failed: {} document pairs exceed the {:?} containment threshold",
            contamination.violations.len(),
            manifest.decontamination.containment_threshold
        )));
    }
    Ok(CorpusVerification {
        corpus_id: manifest.corpus_id,
        version: manifest.version,
        documents: records.len() as u64,
        total_bytes: totals.total_bytes,
        documents_digest: digest,
        splits: totals.splits,
        domains: totals.domains,
        contamination,
    })
}

/// The exact split-isolation report of one corpus: every pair of documents from different
/// splits, measured by the manifest's shingle width and threshold.
pub fn split_contamination(
    records: &[DocumentRecord],
    manifest: &CorpusManifest,
) -> ContaminationReport {
    let width = manifest.decontamination.shingle_tokens;
    let threshold = manifest.decontamination.containment_threshold;
    let sets: Vec<HashSet<u64>> = records
        .iter()
        .map(|record| shingles(&record.text, width))
        .collect();
    let mut index: HashMap<u64, Vec<usize>> = HashMap::new();
    for (document, set) in sets.iter().enumerate() {
        for &shingle in set {
            index.entry(shingle).or_default().push(document);
        }
    }
    let mut report = ContaminationReport::empty(width, threshold);
    for (document, set) in sets.iter().enumerate() {
        let mut hits: HashMap<usize, u32> = HashMap::new();
        for &shingle in set {
            if let Some(others) = index.get(&shingle) {
                for &other in others {
                    if other != document && records[other].split != records[document].split {
                        *hits.entry(other).or_default() += 1;
                    }
                }
            }
        }
        for (other, hit) in hits {
            let value = hit as f64 / set.len() as f64;
            report.pairs_checked += 1;
            report.max_containment = report.max_containment.max(value);
            if value > threshold {
                report.violations.push(ContaminationViolation {
                    document_id: records[document].id.clone(),
                    split: records[document].split.clone(),
                    other_document_id: records[other].id.clone(),
                    other_split: records[other].split.clone(),
                    containment: value,
                });
            }
        }
    }
    report.violations.sort_by(|a, b| {
        b.containment
            .total_cmp(&a.containment)
            .then_with(|| a.document_id.cmp(&b.document_id))
    });
    report
}

/// Writes a corpus directory. The manifest's counts, byte totals and digest are recomputed
/// from the records, so a caller cannot declare a fact the documents do not support.
pub fn write_corpus(
    dir: &Path,
    manifest: &CorpusManifest,
    records: &[DocumentRecord],
) -> EvalResult<()> {
    std::fs::create_dir_all(dir)?;
    let digest = documents_digest(records);
    let mut domains: std::collections::BTreeMap<String, (u64, u64)> =
        std::collections::BTreeMap::new();
    let mut total_bytes = 0u64;
    for record in records {
        let entry = domains.entry(record.domain.clone()).or_default();
        entry.0 += 1;
        entry.1 += record.bytes();
        total_bytes += record.bytes();
    }
    let mut manifest = manifest.clone();
    manifest.schema_version = SCHEMA_VERSION;
    manifest.document_count = records.len() as u64;
    manifest.total_bytes = total_bytes;
    manifest.documents_digest = digest;
    let mut specs: std::collections::BTreeMap<String, DomainSpec> = manifest
        .domains
        .drain(..)
        .map(|spec| (spec.domain.clone(), spec))
        .collect();
    for record in records {
        let spec = specs
            .entry(record.domain.clone())
            .or_insert_with(|| DomainSpec {
                domain: record.domain.clone(),
                documents: 0,
                bytes: 0,
                languages: Vec::new(),
                source: String::new(),
                license: record.license.clone(),
                representation: "raw".to_string(),
                note: String::new(),
            });
        spec.documents += 1;
        spec.bytes += record.bytes();
        if let Some(language) = &record.language
            && !spec.languages.contains(language)
        {
            spec.languages.push(language.clone());
        }
    }
    for spec in specs.values_mut() {
        spec.languages.sort();
    }
    manifest.domains = specs.into_values().collect();
    let manifest_path = dir.join(MANIFEST_FILE);
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|error| EvalError(format!("cannot serialize the manifest: {error}")))?;
    std::fs::write(&manifest_path, json + "\n")?;
    let documents_path = dir.join(DOCUMENTS_FILE);
    let file = std::fs::File::create(&documents_path)?;
    let mut writer = std::io::BufWriter::new(file);
    for record in records {
        let line = serde_json::to_string(record)
            .map_err(|error| EvalError(format!("cannot serialize a document: {error}")))?;
        writeln!(writer, "{line}")?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str, domain: &str, split: &str, text: &str) -> DocumentRecord {
        DocumentRecord {
            id: id.to_string(),
            domain: domain.to_string(),
            language: Some("en".to_string()),
            split: split.to_string(),
            source: "test".to_string(),
            license: None,
            date: None,
            notes: None,
            text: text.to_string(),
        }
    }

    fn manifest(_records: &[DocumentRecord]) -> CorpusManifest {
        CorpusManifest {
            schema_version: SCHEMA_VERSION,
            corpus_id: "test-corpus".to_string(),
            version: "1.0.0".to_string(),
            created_at: "2026-12-11T00:00:00Z".to_string(),
            description: "test".to_string(),
            cutoff: None,
            split_policy: SplitPolicy {
                holdout: "qualification".to_string(),
                development: "development".to_string(),
                assignment: "test".to_string(),
                minimum_document_bytes: 1,
                note: String::new(),
            },
            decontamination: DecontaminationPolicy {
                shingle_tokens: 3,
                containment_threshold: 0.30,
                normalization: "test".to_string(),
                applied: true,
                note: String::new(),
            },
            domains: Vec::new(),
            document_count: 0,
            total_bytes: 0,
            documents_digest: String::new(),
        }
    }

    fn write_and_verify(records: &[DocumentRecord]) -> EvalResult<CorpusVerification> {
        let dir = tempfile::tempdir().expect("tempdir");
        write_corpus(dir.path(), &manifest(records), records)?;
        verify_corpus(dir.path())
    }

    #[test]
    fn a_clean_corpus_verifies_and_counts_its_splits() {
        let records = vec![
            record("a", "code", "qualification", "alpha beta gamma delta"),
            record("b", "code", "development", "one two three four"),
            record("c", "prose", "qualification", "the quick brown fox jumps"),
        ];
        let verified = write_and_verify(&records).expect("verify");
        assert_eq!(verified.documents, 3);
        assert_eq!(
            verified.total_bytes,
            records.iter().map(|r| r.bytes()).sum::<u64>()
        );
        assert_eq!(verified.splits["qualification"], 2);
        assert_eq!(verified.splits["development"], 1);
        assert_eq!(verified.domains["code"], 2);
        assert!(verified.contamination.violations.is_empty());
    }

    #[test]
    fn a_document_leaked_across_splits_is_a_violation() {
        let shared = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu";
        let records = vec![
            record("holdout", "code", "qualification", shared),
            record("dev", "code", "development", shared),
        ];
        let error = write_and_verify(&records).expect_err("must fail");
        assert!(
            error.to_string().contains("split isolation failed"),
            "{error}"
        );
    }

    /// The corpus-level guarantee: two records sharing an id are refused at the
    /// source, before any selection or merge could treat them as one document.
    #[test]
    fn a_duplicate_document_id_is_refused_at_the_source() {
        let records = vec![
            record(
                "doc-0001",
                "general_text",
                "development",
                "alpha beta gamma",
            ),
            record(
                "doc-0001",
                "general_text",
                "development",
                "delta epsilon zeta",
            ),
        ];
        let error = write_and_verify(&records).expect_err("a duplicate id must refuse");
        assert!(error.to_string().contains("doc-0001"), "{error}");
        assert!(error.to_string().contains("more than once"), "{error}");
    }

    #[test]
    fn a_digest_changes_with_the_text_and_the_order() {
        let a = record("a", "code", "qualification", "alpha beta");
        let b = record("b", "code", "qualification", "alpha beta");
        let c = record("c", "code", "qualification", "alpha bet");
        assert_eq!(
            documents_digest(&[a.clone(), b.clone()]),
            documents_digest(&[a.clone(), b.clone()])
        );
        assert_ne!(
            documents_digest(&[a.clone(), b.clone()]),
            documents_digest(&[b.clone(), a.clone()])
        );
        assert_ne!(
            documents_digest(&[a.clone(), b.clone()]),
            documents_digest(&[a.clone(), c.clone()])
        );
        assert_eq!(record_digest(&a), record_digest(&a.clone()));
    }

    #[test]
    fn shingles_are_distinct_and_containment_is_directed() {
        let a = shingles("a b c d", 2);
        assert_eq!(a.len(), 3);
        let b = shingles("a b c d e", 2);
        assert!((containment(&a, &b) - 1.0).abs() < 1e-12);
        assert!((containment(&b, &a) - 3.0 / 4.0).abs() < 1e-12);
        assert_eq!(containment(&HashSet::new(), &b), 0.0);
    }

    #[test]
    fn decontamination_reports_the_worst_pair() {
        let targets = vec![record("eval", "code", "qualification", "a b c d e f g h")];
        let against = vec![
            record("train-1", "code", "development", "a b c d e f g h"),
            record("train-2", "code", "development", "x y z"),
        ];
        let report = decontamination_report(&targets, &against, 3, 0.30);
        assert_eq!(report.violations.len(), 1);
        assert!((report.max_containment - 1.0).abs() < 1e-12);
        assert_eq!(report.violations[0].other_document_id, "train-1");
    }

    #[test]
    fn a_tampered_manifest_is_refused() {
        let records = vec![record("a", "code", "qualification", "alpha beta gamma")];
        let dir = tempfile::tempdir().expect("tempdir");
        write_corpus(dir.path(), &manifest(&records), &records).expect("write");
        let path = dir.path().join(MANIFEST_FILE);
        let text = std::fs::read_to_string(&path).expect("read");
        std::fs::write(
            &path,
            text.replace("\"document_count\": 1", "\"document_count\": 2"),
        )
        .expect("write");
        assert!(verify_corpus(dir.path()).is_err());
    }
}
