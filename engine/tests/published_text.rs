//! Published text describes behavior in plain words.
//!
//! The source tree is published as open source. Readers outside the project cannot resolve
//! internal planning labels, such as numbered decision records, work-item codes, team names or
//! message references, so this test rejects them in the files that ship. Vendored sources are
//! skipped because their bytes are pinned. State the behavior, the reason and the constraint
//! instead, and keep the provenance in the commit message.
//!
//! The examples below assemble their labels from pieces, so this file itself carries none.

use std::fs;
use std::path::{Path, PathBuf};

/// Files and directories that may ship, relative to the repository root. A path the
/// publisher withholds is filtered out of this list by [`shipped`], so the gate reads the
/// same authority the publisher strips with.
const ROOTS: &[&str] = &[
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "doc",
    "api",
    "web/index.html",
    "web/src",
    "engine",
    "docs",
    "qualification",
    ".github",
];

/// What the publisher withholds, as the publisher's own module states it.
struct Shipped {
    internal_only: Vec<String>,
    public_doc_files: Vec<String>,
}

/// The publisher's withheld-path list, read from the one module that defines it so this
/// gate and the publisher cannot drift on what ships. `None` when the module or `python3`
/// is unavailable: the gate then scans every root, which is the stricter direction.
fn shipped() -> Option<&'static Shipped> {
    static SHIPPED: std::sync::OnceLock<Option<Shipped>> = std::sync::OnceLock::new();
    SHIPPED.get_or_init(read_shipped).as_ref()
}

fn read_shipped() -> Option<Shipped> {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qualification/publisher");
    if !package.join("internal_only.py").is_file() {
        return None;
    }
    let program = concat!(
        "import json, sys; sys.path.insert(0, sys.argv[1]); import internal_only; ",
        "print(json.dumps({\"internal_only\": list(internal_only.INTERNAL_ONLY), ",
        "\"public_doc_files\": list(internal_only.PUBLIC_DOC_FILES)}))"
    );
    let output = std::process::Command::new("python3")
        .arg("-I")
        .arg("-c")
        .arg(program)
        .arg(&package)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let list = |key: &str| -> Option<Vec<String>> {
        value
            .get(key)?
            .as_array()?
            .iter()
            .map(|entry| entry.as_str().map(str::to_owned))
            .collect::<Option<Vec<String>>>()
    };
    Some(Shipped {
        internal_only: list("internal_only")?,
        public_doc_files: list("public_doc_files")?,
    })
}

/// Whether a tracked path ships, by the publisher's rule: a path under `doc/` ships only
/// when the reviewed document allowlist names it, and every other withheld entry matches by
/// equality or as a directory prefix.
fn is_shipped(relative: &str, shipped: &Shipped) -> bool {
    if relative.starts_with("doc/") {
        return shipped.public_doc_files.iter().any(|file| file == relative);
    }
    !shipped.internal_only.iter().any(|entry| {
        relative == entry || (entry.ends_with('/') && relative.starts_with(entry.as_str()))
    })
}

/// Directory names that hold build output, installed packages or pinned third-party bytes.
const SKIPPED_DIRS: &[&str] = &["target", "vendor", "node_modules", "dist", ".test-dist"];

/// Text formats whose prose a reader sees.
const EXTENSIONS: &[&str] = &[
    "rs", "c", "cc", "cpp", "h", "hpp", "cu", "cuh", "m", "mm", "metal", "md", "ts", "js", "html",
    "css", "py", "sh", "toml", "yaml", "yml", "json",
];

/// Hyphenated uppercase words that are ordinary public vocabulary. Loaded from
/// the shared policy file so the sanitizer and this gate read one authority
/// and cannot drift. When the repository has no development tooling
/// directory (the file lives there), this gate skips with one printed line;
/// where the directory is present the file must exist and parse, or the
/// gate fails closed.
fn allowed_tags() -> &'static [String] {
    static ALLOWED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    ALLOWED.get_or_init(|| read_policy_tags(&shared_policy_path()))
}

fn shared_policy_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/sanitize_policy.json")
}

/// Fails closed: a missing or malformed policy panics this gate, never skips.
fn read_policy_tags(path: &Path) -> Vec<String> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("shared policy unreadable at {}: {error}", path.display()));
    let policy: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("shared policy must be valid JSON: {error}"));
    policy["allowed_tags"]
        .as_array()
        .expect("policy allowed_tags must be an array")
        .iter()
        .map(|entry| {
            entry["tag"]
                .as_str()
                .expect("every policy entry names a tag")
                .to_string()
        })
        .collect()
}

/// The shared classification fixtures: the hyphenated tokens and lines both scanners
/// (this gate and the publisher sanitizer) must classify the same way, and the lines
/// where they differ by design (`embedded_code_lines`: this gate reports the code,
/// the sanitizer reports nothing).
struct Classification {
    arithmetic: Vec<String>,
    code: Vec<String>,
    arithmetic_lines: Vec<String>,
    code_lines: Vec<(String, Vec<String>)>,
    embedded_code_lines: Vec<(String, Vec<String>)>,
}

/// Fails closed like the allowlist: the fixtures are a contract, not an optional extra.
fn read_classification(path: &Path) -> Classification {
    let policy: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(path).unwrap_or_else(|error| {
            panic!("shared policy unreadable at {}: {error}", path.display())
        }))
        .unwrap_or_else(|error| panic!("shared policy must be valid JSON: {error}"));
    let block = &policy["classification"];
    let strings = |key: &str| -> Vec<String> {
        block[key]
            .as_array()
            .unwrap_or_else(|| panic!("policy classification.{key} must be an array"))
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .unwrap_or_else(|| {
                        panic!("policy classification.{key} entries must be strings")
                    })
                    .to_string()
            })
            .collect()
    };
    let lines = |key: &str| -> Vec<(String, Vec<String>)> {
        block[key]
            .as_array()
            .unwrap_or_else(|| panic!("policy classification.{key} must be an array"))
            .iter()
            .map(|case| {
                let line = case["line"]
                    .as_str()
                    .unwrap_or_else(|| panic!("every {key} entry names a line"))
                    .to_string();
                let codes = case["codes"]
                    .as_array()
                    .unwrap_or_else(|| panic!("every {key} entry lists codes"))
                    .iter()
                    .map(|code| {
                        code.as_str()
                            .unwrap_or_else(|| panic!("{key} codes must be strings"))
                            .to_string()
                    })
                    .collect();
                (line, codes)
            })
            .collect()
    };
    Classification {
        arithmetic: strings("arithmetic"),
        code: strings("code"),
        arithmetic_lines: strings("arithmetic_lines"),
        code_lines: lines("code_lines"),
        embedded_code_lines: lines("embedded_code_lines"),
    }
}

/// Tells whether the text after a phrase starts the number or code that makes it a reference.
type Follows = fn(&str) -> bool;

/// Phrases that introduce an internal reference when a number or a code follows them.
const NUMBERED_PHRASES: &[(&str, Follows)] = &[
    ("decision ", starts_with_four_digits),
    ("packet ", starts_with_code),
    ("packets ", starts_with_code),
    ("lane ", is_single_capital),
    ("addendum ", starts_with_digit),
    ("fix ", is_capital_then_digit),
];

/// Phrases that are internal on their own: hosts, host paths, tools, rulings, the unpublished
/// planning directory, and disclaimers about copied code.
const PLAIN_PHRASES: &[&str] = &[
    concat!("kub", "dan"),
    "user decision",
    "user's decision",
    "the baton",
    concat!("ledger", "/"),
    concat!("/media/", "dan"),
    concat!("/home/", "dan"),
    concat!("/users/", "dan"),
    concat!("fifi/", "scrch"),
    concat!("fifi/", "ledger"),
    concat!("fifi/", "knowledge"),
    concat!("fifi/", "wrktr"),
    concat!("dan", "lap"),
    "no code copied",
    "no code taken",
    "no other code is copied",
];

/// Host names that are too short to match inside other words.
const HOST_WORDS: &[&str] = &[concat!("pi", "nu")];

#[test]
fn published_files_carry_no_internal_plan_labels() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    // The allowlist lives in the development tooling directory, which the
    // public source does not carry. Without it every hyphenated word would
    // flag, so the whole gate skips there - unless FIFI_TEST_REQUIRE_DATA=1
    // demands the real run.
    if !root.join("scripts").is_dir() {
        assert!(
            std::env::var("FIFI_TEST_REQUIRE_DATA").as_deref() != Ok("1"),
            "FIFI_TEST_REQUIRE_DATA=1 but the tooling directory is absent: the published-text gate cannot run"
        );
        eprintln!("skipping: no development tooling directory");
        return;
    }
    let files = published_files(&root);
    let mut findings = Vec::new();
    for file in &files {
        let Ok(text) = fs::read_to_string(file) else {
            continue;
        };
        let name = file
            .strip_prefix(&root)
            .unwrap_or(file)
            .display()
            .to_string();
        let scan = scan_of(&name);
        for (index, line) in text.lines().enumerate() {
            for label in labels_for(scan, line) {
                findings.push(format!("{name}:{}: {label}", index + 1));
            }
        }
    }
    assert!(
        findings.is_empty(),
        "internal plan labels in published files; describe the behavior in plain words \
         and keep the provenance in the commit message:\n{}",
        findings.join("\n")
    );
}

/// The shipped text files under the roots: the files Git tracks, plus new files it does not
/// ignore, minus every path the publisher withholds. Ignored local files, such as the
/// unpublished planning directories, are not shipped either.
/// Reading the list needs `git` on `PATH`, and the test fails clearly without it.
fn published_files(root: &Path) -> Vec<PathBuf> {
    let output = std::process::Command::new("git")
        .current_dir(root)
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
        ])
        .args(ROOTS)
        .output()
        .expect("published_text needs git on PATH to list the shipped files");
    assert!(
        output.status.success(),
        "git ls-files failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut files = Vec::new();
    for entry in output
        .stdout
        .split(|byte| *byte == 0)
        .filter(|entry| !entry.is_empty())
    {
        let Ok(relative) = std::str::from_utf8(entry) else {
            continue;
        };
        if let Some(shipped) = shipped()
            && !is_shipped(relative, shipped)
        {
            continue;
        }
        let path = Path::new(relative);
        let skipped = path.components().any(|part| {
            part.as_os_str()
                .to_str()
                .is_some_and(|name| SKIPPED_DIRS.contains(&name))
        });
        // This file lists the phrases it looks for.
        // The pinned/ publisher snapshots carry the live hook bytes verbatim:
        // frozen, like vendored sources, so their regex and fixtures are not prose.
        let pinned_archive = relative.starts_with("qualification/publisher/pinned/");
        if !skipped
            && !pinned_archive
            && has_text_extension(path)
            && !path.ends_with("tests/published_text.rs")
        {
            files.push(root.join(path));
        }
    }
    files
}

fn has_text_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| EXTENSIONS.contains(&extension))
}

/// What a file is checked for.
#[derive(Clone, Copy)]
enum Scan {
    /// Everything: plan labels, work-item codes, hosts and tools.
    Prose,
    /// Decision records, whose numbered decision and addendum references are the content.
    Records,
    /// Recorded data, which carries its own codes; only host details are rejected.
    Data,
}

fn scan_of(name: &str) -> Scan {
    if name.starts_with("docs/decisions/") {
        Scan::Records
    } else if name.ends_with(".json") {
        Scan::Data
    } else {
        Scan::Prose
    }
}

fn labels_for(scan: Scan, line: &str) -> Vec<String> {
    match scan {
        Scan::Prose => labels(line),
        Scan::Data => host_labels(line),
        Scan::Records => labels(line)
            .into_iter()
            .filter(|label| !label.starts_with("decision ") && !label.starts_with("addendum "))
            .collect(),
    }
}

/// The host paths, host names and internal tools named on one line.
fn host_labels(line: &str) -> Vec<String> {
    // JSON escapes a slash as `\/`, and Windows paths use `\`; read both as `/`.
    let lower = line
        .to_ascii_lowercase()
        .replace("\\/", "/")
        .replace('\\', "/");
    let mut found = Vec::new();
    for phrase in PLAIN_PHRASES {
        if lower.contains(phrase) {
            found.push((*phrase).to_string());
        }
    }
    for host in HOST_WORDS {
        for (start, _) in lower.match_indices(host) {
            if word_starts_at(&lower, start) && word_ends_at(&lower, start + host.len()) {
                found.push((*host).to_string());
            }
        }
    }
    found
}

fn labels(line: &str) -> Vec<String> {
    let lower = line.to_ascii_lowercase();
    let mut found = Vec::new();
    for (phrase, follows) in NUMBERED_PHRASES {
        for (start, _) in lower.match_indices(phrase) {
            let rest = &line[start + phrase.len()..];
            if word_starts_at(&lower, start) && follows(rest) {
                found.push(format!("{phrase}{}", first_word(rest)));
            }
        }
    }
    found.extend(host_labels(line));
    // The split ends a word at an underscore, so a code inside a snake_case file name is
    // reported on its own; the sanitizer reports nothing for the same line. The policy's
    // embedded_code_lines fixtures hold both readings.
    let words = line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'));
    for word in words.map(|word| word.trim_matches('-')) {
        if is_tag(word) && !allowed_tags().iter().any(|allowed| allowed == word) {
            found.push(word.to_string());
        }
    }
    found
}

/// A work-item code: a code-shaped word that is not arithmetic index notation.
fn is_tag(word: &str) -> bool {
    tag_shaped(word) && !is_arithmetic(word)
}

/// The code shape: an uppercase head, then hyphenated parts that are numbers with an
/// optional trailing letter, uppercase words, single lowercase letters, or a lowercase letter
/// followed by such a number. A code carries a digit or a one-letter part, which keeps
/// capitalized emphasis out.
fn tag_shaped(word: &str) -> bool {
    let mut parts = word.split('-');
    let Some(head) = parts.next() else {
        return false;
    };
    let head_ok = head.starts_with(|c: char| c.is_ascii_uppercase())
        && head
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
    let tail: Vec<&str> = parts.collect();
    let shaped = head_ok && !tail.is_empty() && tail.iter().all(|part| is_tag_part(part));
    let coded = word.chars().any(|c| c.is_ascii_digit()) || tail.iter().any(|part| part.len() == 1);
    shaped && coded
}

/// Arithmetic index notation such as N-1 or the range 0..K-1: a single capital letter, then
/// digits only. The policy's shared classification fixtures pin this reading in both scanners.
fn is_arithmetic(word: &str) -> bool {
    let mut parts = word.split('-');
    parts.next().is_some_and(|head| head.len() == 1)
        && parts.all(|part| part.chars().all(|c| c.is_ascii_digit()))
}

fn is_tag_part(part: &str) -> bool {
    let bytes = part.as_bytes();
    let upper = !part.is_empty()
        && part
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
    let letter = bytes.len() == 1 && bytes[0].is_ascii_lowercase();
    let lettered = bytes.len() >= 2 && bytes[0].is_ascii_lowercase() && is_numbered(&part[1..]);
    upper || letter || is_numbered(part) || lettered
}

/// Digits, then at most one lowercase letter.
fn is_numbered(part: &str) -> bool {
    let digits = part.trim_end_matches(|c: char| c.is_ascii_lowercase());
    !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit())
        && part.len() - digits.len() <= 1
}

fn word_starts_at(text: &str, index: usize) -> bool {
    text[..index]
        .chars()
        .next_back()
        .is_none_or(|c| !c.is_ascii_alphanumeric())
}

fn word_ends_at(text: &str, index: usize) -> bool {
    text[index..]
        .chars()
        .next()
        .is_none_or(|c| !c.is_ascii_alphanumeric())
}

fn first_word(text: &str) -> &str {
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .unwrap_or(text.len());
    &text[..end]
}

fn starts_with_four_digits(text: &str) -> bool {
    let digits = text.chars().take_while(char::is_ascii_digit).count();
    digits == 4
}

fn starts_with_code(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_uppercase() || c.is_ascii_digit())
}

fn is_single_capital(text: &str) -> bool {
    let mut chars = text.chars();
    let first = chars.next().is_some_and(|c| c.is_ascii_uppercase());
    first && chars.next().is_none_or(|c| !c.is_ascii_alphanumeric())
}

fn is_capital_then_digit(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c.is_ascii_uppercase())
        && chars.next().is_some_and(|c| c.is_ascii_digit())
}

fn starts_with_digit(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_digit())
}

#[test]
fn the_label_rules_match_codes_and_skip_ordinary_words() {
    // The rules are read against the shared policy, which the public
    // source does not carry; skip there, fail closed under
    // FIFI_TEST_REQUIRE_DATA=1.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    if !root.join("scripts").is_dir() {
        assert!(
            std::env::var("FIFI_TEST_REQUIRE_DATA").as_deref() != Ok("1"),
            "FIFI_TEST_REQUIRE_DATA=1 but the tooling directory is absent: the label rules cannot run"
        );
        eprintln!("skipping: no development tooling directory");
        return;
    }
    assert_eq!(
        // KV8-B is shared-policy ordinary vocabulary: detected shape, skipped.
        labels(concat!("see AB", "-7c and KV8", "-B")),
        [concat!("AB", "-7c")]
    );
    assert_eq!(labels(concat!("KV", "-v1 rows")), [concat!("KV", "-v1")]);
    assert_eq!(
        labels(concat!("the decision ", "1234 path")),
        [concat!("decision ", "1234")]
    );
    assert_eq!(
        labels(concat!("run by lane", " Q today")),
        [concat!("lane", " Q")]
    );
    assert_eq!(
        labels(concat!("the fix", " L3 store")),
        [concat!("fix", " L3")]
    );
    assert_eq!(
        labels(concat!("see ledger", "/plans")),
        [concat!("ledger", "/")]
    );
    assert_eq!(
        labels(concat!("weights in /home/", "dan/models")),
        [concat!("/home/", "dan")]
    );
    assert_eq!(
        labels(concat!("built on pi", "nu today")),
        [concat!("pi", "nu")]
    );
    assert!(labels(concat!("a s", "pin", "up of the pool")).is_empty());
    let record = concat!("see decision ", "0035 and the pi", "nu host");
    assert_eq!(labels_for(Scan::Records, record), [concat!("pi", "nu")]);
    assert!(labels_for(Scan::Data, concat!("task P0A", "-01")).is_empty());
    let escaped = concat!(r#"{"path": "\/home\/"#, r#"dan\/x"}"#);
    assert_eq!(labels_for(Scan::Data, escaped), [concat!("/home/", "dan")]);
    assert_eq!(
        labels_for(Scan::Data, concat!(r"C:\Users\", r"dan\x")),
        [concat!("/users/", "dan")]
    );
    assert_eq!(labels("ideas only, no code copied"), ["no code copied"]);
    assert!(labels("UTF-8 text, SHA-256 pins, Qwen3.6-35B-A3B, x-api-key").is_empty());
    assert!(
        labels("a decision tree, the lane width, Content-Type, sm_86, a fix for it").is_empty()
    );
    assert!(labels(concat!("PER-LAYER growth over C", "-1 rows")).is_empty());
}

#[test]
fn both_scanners_classify_the_shared_fixtures_alike() {
    // This gate's half of the contract: every shared fixture classifies as the policy's
    // classification block says. The publisher suite asserts the sanitizer's half against
    // the same fixtures (test_policy_and_gate.py).
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    if !root.join("scripts").is_dir() {
        assert!(
            std::env::var("FIFI_TEST_REQUIRE_DATA").as_deref() != Ok("1"),
            "FIFI_TEST_REQUIRE_DATA=1 but the tooling directory is absent: the classification fixtures cannot run"
        );
        eprintln!("skipping: no development tooling directory");
        return;
    }
    let fixtures = read_classification(&shared_policy_path());
    let allowed = allowed_tags();
    for token in &fixtures.arithmetic {
        assert!(
            tag_shaped(token) && is_arithmetic(token),
            "{token}: an arithmetic fixture must be code-shaped, so the exception is what accepts it"
        );
        assert!(
            labels(token).is_empty(),
            "{token}: arithmetic index notation is not a label"
        );
    }
    for token in &fixtures.code {
        assert!(
            tag_shaped(token) && !is_arithmetic(token),
            "{token}: a code fixture must be code-shaped and not arithmetic"
        );
        assert!(
            !allowed.contains(token),
            "{token}: a code fixture may never be allowlisted"
        );
        assert_eq!(
            labels(token),
            std::slice::from_ref(token),
            "{token}: a work-item code is a label"
        );
    }
    for line in &fixtures.arithmetic_lines {
        assert!(
            labels(line).is_empty(),
            "{line}: arithmetic notation in context is not a label"
        );
    }
    for (line, codes) in &fixtures.code_lines {
        assert_eq!(
            &labels(line),
            codes,
            "{line}: the code fixtures in context are labels"
        );
    }
    for (line, codes) in &fixtures.embedded_code_lines {
        assert_eq!(
            &labels(line),
            codes,
            "{line}: a code that ends before an underscore is a label of this gate; the sanitizer reports nothing for the same line"
        );
    }
}

#[test]
fn a_missing_or_malformed_policy_fails_closed() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let missing = dir.path().join("no-such-policy.json");
    let result = std::panic::catch_unwind(|| read_policy_tags(&missing));
    assert!(result.is_err(), "a missing policy must panic, not skip");

    let malformed = dir.path().join("bad-policy.json");
    fs::write(&malformed, "{ not json").unwrap();
    let result = std::panic::catch_unwind(|| read_policy_tags(&malformed));
    assert!(result.is_err(), "a malformed policy must panic, not skip");
}

#[test]
fn withheld_paths_are_not_published_files() {
    // The publisher's withheld-path list lives in the development tooling
    // directory, which the public tree does not carry: skip there, fail
    // closed under FIFI_TEST_REQUIRE_DATA=1.
    if shipped().is_none() {
        assert!(
            std::env::var("FIFI_TEST_REQUIRE_DATA").as_deref() != Ok("1"),
            "FIFI_TEST_REQUIRE_DATA=1 but the publisher's withheld-path list is unreadable"
        );
        eprintln!("skipping: the publisher's withheld-path list is unreadable");
        return;
    }
    let repo = tempfile::tempdir().expect("temporary repository");
    let root = repo.path();
    let git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(root)
            .args(args)
            .status()
            .expect("git");
        assert!(status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    for (path, text) in [
        ("README.md", "shipped"),
        ("docs/plan.md", "internal"),
        ("qualification/q.md", "internal"),
        ("doc/getting-started.md", "public"),
        ("doc/ledger-contracts-audit.md", "private"),
        (
            "engine/src/family/flash_next/cuda/testdata/quality-corpus/c.json",
            "{}",
        ),
    ] {
        let file = root.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, text).unwrap();
    }
    git(&["add", "-A"]);
    let names: Vec<String> = published_files(root)
        .iter()
        .map(|file| file.strip_prefix(root).unwrap().display().to_string())
        .collect();
    assert_eq!(names, ["README.md", "doc/getting-started.md"]);
}

#[test]
fn ignored_local_files_are_not_published_files() {
    // The check shells out to git: the public CI image is the one host
    // without the binary, so skip there - unless FIFI_TEST_REQUIRE_DATA=1
    // demands the real run.
    if std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_err()
    {
        assert!(
            std::env::var("FIFI_TEST_REQUIRE_DATA").as_deref() != Ok("1"),
            "FIFI_TEST_REQUIRE_DATA=1 but no git binary is in PATH: the ignored-files check cannot run"
        );
        eprintln!("skipping: no git binary in PATH");
        return;
    }
    let repo = tempfile::tempdir().expect("temporary repository");
    let root = repo.path();
    let git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(root)
            .args(args)
            .status()
            .expect("git");
        assert!(status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    fs::write(root.join(".gitignore"), "/docs/\n").unwrap();
    fs::create_dir(root.join("docs")).unwrap();
    fs::write(root.join("docs/local.md"), "ignored").unwrap();
    fs::write(root.join("README.md"), "shipped").unwrap();
    let names: Vec<String> = published_files(root)
        .iter()
        .map(|file| file.strip_prefix(root).unwrap().display().to_string())
        .collect();
    assert_eq!(names, ["README.md"]);
}
