//! This module provides spell-check reporting of prompt text, backed by `spellbook` (Hunspell
//! `.aff`/`.dic` dictionaries). The reporting is off without an engine's `spell_check`
//! configuration key that names a `.dic` file. With such a key, `POST /v1/spell-check` reports
//! the suspected misspellings of a text, or of the USER-role content of chat messages. Each
//! suspected misspelling carries the dictionary's nearest words. The engine never changes a
//! prompt: what a client sends is what the chat template renders and the tokenizer encodes.
//! Whether to apply a suggestion is the client's decision, made where the user is. The user is in
//! a composer or harness that shows the list, or asks the model for a context-aware fix. The
//! request log keeps no prompt text, so the route is the only place a client learns what was
//! flagged.
//!
//! # Policy
//!
//! The policy is deliberately narrow, because a false alarm wastes the user's attention and a
//! wrong suggestion can mislead them. A letter run is reported only under all of these
//! conditions:
//!
//! - has at least [`MIN_WORD_LEN`] letters and at most [`MAX_WORD_LEN`] characters,
//! - is lowercase or has one leading capital (acronyms, ALL CAPS and CamelCase are never
//!   reported),
//! - sits between whitespace, prose quotes, brackets or Markdown emphasis and punctuation (runs
//!   glued to `_`, `-` or digits are never reported),
//! - lies outside code and outside any token holding a path, a domain, a file name or a URL (see
//!   [`non_prose_ranges`]),
//! - is not an elision or a name with a one-letter prefix (`O'Brien`, `l'addition`),
//! - is unknown to the dictionary, both as written and without a trailing possessive.
//!
//! A dictionary cannot tell a typo from a domain term it does not know: with `en_US`, `numpy` is
//! reported next to `lumpy` and `nicht` next to `niche`. Use a dictionary that matches the
//! prompt's language and add domain terms to a custom `.dic`.
//!
//! # Bounds
//!
//! Every request is served under one [`ScanLimits`]: at most [`DEFAULT_MAX_ISSUES`] issues, at
//! most [`DEFAULT_MAX_BYTES`] bytes of text examined, and at most [`DEFAULT_MAX_SEARCHES`]
//! suggestion searches. The bounds are shared across every message of the request. A suggestion
//! search costs milliseconds per unknown word, so an unbounded list on a long prompt runs for
//! seconds. After a bound is reached, the scan stops and the report says which bound it was.
//! Suggestions are memoized for the duration of one request, so a word that repeats costs one
//! search. Nothing is kept between requests.
//!
//! # Ownership
//!
//! A dictionary is immutable and shared. Every engine whose word list has the same file name and
//! the same bytes reads one instance. The engines that name it hold that instance. After the
//! last of them goes, the instance is released. The registry keeps only weak references, so it
//! never owns a dictionary no engine holds. The bytes are host memory of the server process,
//! outside the device and host admission ledgers. A word list is neither a device allocation nor
//! an engine load window.
//!
//! # Word lists
//!
//! A language dictionary does not know a deployment's names: with `en_US`, `fifi`, `gguf` and
//! `prefill` are reported beside `recieve`. An engine's `spell_check_terms` names word lists that
//! are layered onto its dictionary before anything is checked. Every line of every list becomes a
//! word the dictionary knows, so a word the report never carries. A line is one run of
//! [`MIN_WORD_LEN`] to [`MAX_WORD_LEN`] lowercase letters, and the loader refuses anything else,
//! naming the file and the line. A term the policy could never report (`exl3`, `.gguf`,
//! `PyTorch`) or a flag that means something else to another dictionary is a mistake. An operator
//! wants to hear about that mistake rather than believe the word is covered. The shipped lists
//! are in `engine/dictionaries/`, with the rule for a new line in the README beside them.
//!
//! # Encodings
//!
//! The `.aff` `SET` line names the encoding of both files. UTF-8 and Latin-1 are supported, in
//! whatever spelling and case the `SET` line uses. Any other declared encoding is refused with a
//! diagnostic that names it, because the bytes cannot be read as the dictionary intends. Without
//! a `SET` line, valid UTF-8 is read as UTF-8 and anything else as Latin-1, the historical
//! default.

use sha2::{Digest, Sha256};
use spellbook::Dictionary;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// This is the length of the shortest letter run reported. Three letters covers the most common
/// English typos (`teh`, `adn`, `hte`) at the cost of flagging short domain terms a dictionary
/// does not know. On technical prose most of the added reports are abbreviations such as `env`,
/// `ctx` or `tok`. The shipped word lists carry those a prompt to this engine meets.
pub const MIN_WORD_LEN: usize = 3;
/// This is the length, in characters, of the longest run reported. A longer run is an
/// identifier, a hash or a base64 blob, not a word. Reporting a longer run would let one
/// issue carry an unbounded amount of text.
pub const MAX_WORD_LEN: usize = 64;
/// The nearest words reported per issue.
pub const MAX_SUGGESTIONS: usize = 3;

/// The issues one request reports before the scan stops.
pub const DEFAULT_MAX_ISSUES: usize = 1_000;
/// The bytes of text one request examines before the scan stops.
pub const DEFAULT_MAX_BYTES: usize = 1 << 20;
/// The suggestion searches one request pays for, across all of its messages.
pub const DEFAULT_MAX_SEARCHES: usize = 32;

/// One suspected misspelling: a letter run the dictionary does not know.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SpellingIssue {
    /// This field holds the position of the message whose content holds the word. The
    /// value is `None` for a bare text.
    pub index: Option<usize>,
    /// Byte offset of the run's first byte in the text it was found in.
    pub start: usize,
    /// Byte offset just past the run.
    pub end: usize,
    /// The run as written.
    pub word: String,
    /// This field holds the dictionary's nearest words, best first. The field is empty because
    /// no word is near, the request's search budget is spent, or the caller asked for
    /// detection only.
    pub suggestions: Vec<String>,
}

/// The bound that stopped a scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    /// The request reached its issue bound.
    IssueLimit,
    /// The request reached its byte bound.
    ByteLimit,
}

/// The bounds one request is served under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanLimits {
    /// Issues reported before the scan stops.
    pub max_issues: usize,
    /// Bytes of text examined before the scan stops.
    pub max_bytes: usize,
    /// Suggestion searches paid for before an issue is reported without suggestions.
    pub max_searches: usize,
}

impl ScanLimits {
    /// The bounds the route serves every request under.
    pub const fn request() -> Self {
        Self {
            max_issues: DEFAULT_MAX_ISSUES,
            max_bytes: DEFAULT_MAX_BYTES,
            max_searches: DEFAULT_MAX_SEARCHES,
        }
    }
}

/// What one request's scan found.
#[derive(Debug)]
pub struct ScanReport {
    /// The issues, in the order the text was scanned.
    pub issues: Vec<SpellingIssue>,
    /// This field holds the bound that stopped the scan, for a scan stopped by
    /// a bound.
    pub truncation: Option<Truncation>,
    /// The suggestion searches the request paid for.
    pub searches: usize,
}

/// The word lists the engine ships, embedded so that an installed binary carries them whatever
/// its working directory, in the order they are layered. Each is a UTF-8 word list (one term per
/// line, see [`add_terms`]) maintained under `engine/dictionaries/`, where the README states the
/// rule for a new line.
pub const SHIPPED_WORD_LISTS: [(&str, &str); 3] = [
    (
        "inference.dic",
        include_str!("../../dictionaries/inference.dic"),
    ),
    (
        "file-extensions.dic",
        include_str!("../../dictionaries/file-extensions.dic"),
    ),
    (
        "computing.dic",
        include_str!("../../dictionaries/computing.dic"),
    ),
];

/// This enum determines which word lists an engine layers onto its `spell_check` dictionary.
/// An engine whose entry omits `spell_check_terms` gets the shipped lists. An explicit list,
/// empty or not, is read from its files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum WordLists {
    /// The lists the engine ships, in [`SHIPPED_WORD_LISTS`] order.
    #[default]
    Shipped,
    /// This variant holds the configured files, in the configured order. An
    /// empty list layers nothing.
    Files(Vec<PathBuf>),
}

impl WordLists {
    /// The selection an engine's configuration asks for: omitted is [`WordLists::Shipped`], an
    /// explicit list is its files.
    pub fn from_config(spell_check_terms: Option<Vec<PathBuf>>) -> Self {
        match spell_check_terms {
            None => Self::Shipped,
            Some(files) => Self::Files(files),
        }
    }

    /// What a client or a log sees before anything loads: the shipped names, or the configured
    /// files' names in order (an empty list is "none").
    pub fn names(&self) -> Vec<String> {
        match self {
            Self::Shipped => SHIPPED_WORD_LISTS
                .iter()
                .map(|(name, _)| (*name).to_string())
                .collect(),
            Self::Files(files) => files.iter().map(|path| file_name(path)).collect(),
        }
    }
}

/// This struct holds the reason a dictionary, or one of its word lists, could not be loaded. The
/// engine starts and serves without the spell check. The reason reaches two readers: `reason`
/// carries file names but no host path, for `GET /v1/system`, and `detail` carries the paths, for
/// the operator's stderr.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError {
    /// The failure as a client may read it: file names, never directories.
    pub reason: String,
    /// The failure with every path, for stderr.
    pub detail: String,
}

impl LoadError {
    /// A failure of the file at `path`: the same sentence with the file name and with the path.
    fn of_file(what: &str, path: &Path, suffix: impl fmt::Display) -> Self {
        Self {
            reason: format!("{what} {} {suffix}", file_name(path)),
            detail: format!("{what} {} {suffix}", path.display()),
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.detail.fmt(f)
    }
}

impl std::error::Error for LoadError {}

/// An immutable dictionary, shared by every engine that names the same word list.
#[derive(Debug)]
pub struct SpellChecker {
    dictionary: Dictionary,
    /// The file name of the word list, the identifier a client sees. The directory it sits in is
    /// the operator's business and never leaves the process.
    name: String,
    /// This field holds the file names of the word lists layered onto the dictionary, in the
    /// order they were read. A client sees these as it sees `name`, never the directories.
    word_lists: Vec<String>,
    /// This field holds the SHA-256 of the `.dic` bytes, then the `.aff` bytes, then the bytes
    /// of every word list in order. Therefore a client can record which words produced the
    /// suggestions it acted on.
    sha256: [u8; 32],
}

impl SpellChecker {
    /// Loads the Hunspell word list at `dic`. Existing `.aff` rules beside it (same stem)
    /// apply. Without them the file is a bare word list. Every term of every word list in
    /// `word_lists` is then added to the dictionary (see [`add_terms`]). An unreadable file, an
    /// unsupported encoding, a malformed dictionary or a line that is not a term is a load
    /// failure. The failure names the file and the reason.
    pub fn load(dic: &Path, word_lists: &WordLists) -> Result<Self, LoadError> {
        let words = std::fs::read(dic).map_err(|error| {
            LoadError::of_file(
                "spell check dictionary",
                dic,
                format_args!("is unreadable: {error}"),
            )
        })?;
        let affix_path = dic.with_extension("aff");
        let affix = match std::fs::read(&affix_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(error) => {
                return Err(LoadError::of_file(
                    "spell check affix file",
                    &affix_path,
                    format_args!("is unreadable: {error}"),
                ));
            }
        };
        let encoding = match declared_encoding(&affix)
            .map_err(|reason| LoadError::of_file("spell check affix file", &affix_path, reason))?
        {
            Some(encoding) => encoding,
            None if std::str::from_utf8(&words).is_ok() && std::str::from_utf8(&affix).is_ok() => {
                Encoding::Utf8
            }
            None => Encoding::Latin1,
        };
        let mut dictionary = Dictionary::new(
            &decode(&affix, encoding, &affix_path)?,
            &decode(&words, encoding, dic)?,
        )
        .map_err(|error| {
            LoadError::of_file(
                "spell check dictionary",
                dic,
                format_args!("failed to parse: {error}"),
            )
        })?;
        let mut hasher = Sha256::new();
        hasher.update(&words);
        hasher.update(&affix);
        let mut lists = Vec::new();
        match word_lists {
            WordLists::Shipped => {
                for (name, text) in SHIPPED_WORD_LISTS {
                    add_terms(&mut dictionary, text, name)?;
                    hasher.update(text.as_bytes());
                    lists.push(name.to_string());
                }
            }
            WordLists::Files(files) => {
                for file in files {
                    let bytes = read_word_list(file)?;
                    let text = std::str::from_utf8(&bytes).map_err(|error| {
                        LoadError::of_file(
                            "spell check word list",
                            file,
                            format_args!(
                                "is not valid UTF-8 at byte {}: {error}",
                                error.valid_up_to()
                            ),
                        )
                    })?;
                    add_terms(&mut dictionary, text, &file.display().to_string())?;
                    hasher.update(&bytes);
                    lists.push(file_name(file));
                }
            }
        }
        Ok(Self {
            dictionary,
            name: file_name(dic),
            word_lists: lists,
            sha256: hasher.finalize().into(),
        })
    }

    /// The file name of the word list this checker loaded.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the file names of the word lists layered onto the dictionary, in load order.
    /// The result is empty for an engine that asked for none.
    pub fn word_lists(&self) -> &[String] {
        &self.word_lists
    }

    /// The identity of the loaded dictionary, affix and word list bytes.
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    /// The identity of the loaded bytes as 64 lowercase hex digits.
    pub fn sha256_hex(&self) -> String {
        self.sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Starts a scan of one request under `limits`.
    pub fn scan(&self, limits: ScanLimits, with_suggestions: bool) -> Scanner<'_> {
        Scanner {
            checker: self,
            limits,
            with_suggestions,
            searches_left: limits.max_searches,
            memo: HashMap::new(),
            issues: Vec::new(),
            truncation: None,
            consumed: 0,
        }
    }
}

/// The identity a shared dictionary is registered under: the file name a client sees and the
/// digest of the bytes that were loaded.
type RegistryKey = (String, [u8; 32]);

/// The dictionaries this process has loaded, by identity, so engines that name the same word list
/// share one immutable instance. A weak reference keeps the registry from owning a dictionary no
/// engine holds.
type Registry = HashMap<RegistryKey, Weak<SpellChecker>>;

static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();

/// Returns the shared dictionary for `dic` with `word_lists` layered onto it. The result is the
/// instance this process already holds for the same dictionary, word lists and file names, or a
/// new one. Loading reads the files. Sharing is decided by content, so an engine that names the
/// shipped lists and one that names the same files share one instance.
pub fn shared(dic: &Path, word_lists: &WordLists) -> Result<Arc<SpellChecker>, LoadError> {
    let loaded = Arc::new(SpellChecker::load(dic, word_lists)?);
    let key = (loaded.name().to_string(), loaded.sha256());
    let registry = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut held = registry.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(existing) = held.get(&key).and_then(Weak::upgrade) {
        return Ok(existing);
    }
    held.retain(|_, weak| weak.strong_count() > 0);
    held.insert(key, Arc::downgrade(&loaded));
    Ok(loaded)
}

/// The file name of `path` as a client sees it: never the directory.
fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The bytes of the word list at `path`, or a load failure that names the file.
fn read_word_list(path: &Path) -> Result<Vec<u8>, LoadError> {
    std::fs::read(path).map_err(|error| {
        LoadError::of_file(
            "spell check word list",
            path,
            format_args!("is unreadable: {error}"),
        )
    })
}

/// Adds every term of `text`, the contents of the word list `label` names, to `dictionary`. A
/// term is one run of [`MIN_WORD_LEN`] to [`MAX_WORD_LEN`] lowercase letters. A blank line is
/// skipped and any other line is refused, naming the list and the line. The policy could never
/// report what a refused line describes. The operator needs to hear that rather than believe the
/// word is covered. A term carries no flag. The letters after a slash mean different things to
/// different dictionaries, and the run the policy reports has no slash anyway.
fn add_terms(dictionary: &mut Dictionary, text: &str, label: &str) -> Result<(), LoadError> {
    for (index, line) in text.lines().enumerate() {
        let term = line.trim();
        if term.is_empty() {
            continue;
        }
        let refused = |reason: String| LoadError {
            reason: format!(
                "spell check word list {} line {} refuses `{term}`: {reason}",
                Path::new(label)
                    .file_name()
                    .map(|name| name.to_string_lossy())
                    .unwrap_or_else(|| label.into()),
                index + 1
            ),
            detail: format!(
                "spell check word list {label} line {} refuses `{term}`: {reason}",
                index + 1
            ),
        };
        if let Some(ch) = term.chars().find(|ch| !ch.is_alphabetic()) {
            return Err(refused(format!(
                "a term is one run of letters and `{ch}` is not one; a digit, a dot, a slash, a \
                 hyphen or a space ends the run the policy reports, so this word needs no entry"
            )));
        }
        if term.chars().any(char::is_uppercase) {
            return Err(refused(
                "write it in lowercase: a lowercase term also covers the capitalized form, and a \
                 word with another capital letter is never reported"
                    .to_string(),
            ));
        }
        let letters = term.chars().count();
        if letters < MIN_WORD_LEN {
            return Err(refused(format!(
                "the policy never reports a run shorter than {MIN_WORD_LEN} letters"
            )));
        }
        if letters > MAX_WORD_LEN {
            return Err(refused(format!(
                "the policy never reports a run longer than {MAX_WORD_LEN} characters"
            )));
        }
        dictionary
            .add(term)
            .map_err(|error| refused(format!("the dictionary refused it: {error}")))?;
    }
    Ok(())
}

/// The encodings a dictionary may declare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Utf8,
    Latin1,
}

/// Returns the encoding the `.aff` `SET` line declares, or `None` for a line that declares
/// none. An encoding this module cannot read is refused here as the reason. The caller names
/// the file.
fn declared_encoding(affix: &[u8]) -> Result<Option<Encoding>, String> {
    for line in affix.split(|byte| *byte == b'\n') {
        let Some(rest) = line.strip_prefix(b"SET ") else {
            continue;
        };
        let declared = String::from_utf8_lossy(rest).trim().to_string();
        // Word lists spell the same encoding several ways and in any case, so the letters and
        // digits alone decide; the diagnostic still names what the file declared.
        let name: String = declared
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|letter| letter.to_ascii_uppercase())
            .collect();
        return match name.as_str() {
            "UTF8" => Ok(Some(Encoding::Utf8)),
            "ISO88591" | "LATIN1" => Ok(Some(Encoding::Latin1)),
            _ => Err(format!(
                "declares the unsupported encoding {declared}; supported encodings are UTF-8 \
                 and Latin-1"
            )),
        };
    }
    Ok(None)
}

/// The bytes as text in `encoding`. A UTF-8 file that is not valid UTF-8 is refused, naming the
/// file and the byte where the first invalid sequence starts.
fn decode(bytes: &[u8], encoding: Encoding, path: &Path) -> Result<String, LoadError> {
    match encoding {
        Encoding::Utf8 => std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|error| {
                LoadError::of_file(
                    "spell check file",
                    path,
                    format_args!(
                        "is not valid UTF-8 at byte {}: {error}",
                        error.valid_up_to()
                    ),
                )
            }),
        Encoding::Latin1 => Ok(bytes.iter().map(|byte| *byte as char).collect()),
    }
}

/// This struct is one request's scan. It holds the bounds it is served under, the suggestion
/// budget it has left, the words it already searched, what it has found so far.
pub struct Scanner<'a> {
    checker: &'a SpellChecker,
    limits: ScanLimits,
    with_suggestions: bool,
    searches_left: usize,
    memo: HashMap<String, Vec<String>>,
    issues: Vec<SpellingIssue>,
    truncation: Option<Truncation>,
    consumed: usize,
}

impl Scanner<'_> {
    /// The result is true once a bound has stopped the scan. Further text is
    /// not examined.
    pub fn is_truncated(&self) -> bool {
        self.truncation.is_some()
    }

    /// Scans `text`, whose issues carry `index`, and appends what it finds. The text is read,
    /// never changed. A scan that has reached a bound examines nothing.
    pub fn scan(&mut self, index: Option<usize>, text: &str) {
        if self.is_truncated() {
            return;
        }
        let excluded = non_prose_ranges(text);
        let mut skip = excluded.iter().peekable();
        let base = self.consumed;
        for (start, word, before, after) in word_runs(text) {
            if base + start > self.limits.max_bytes {
                self.stop(Truncation::ByteLimit, base + start);
                return;
            }
            // Runs arrive in order and so do the merged ranges: step past the ones that end
            // before this run, then test the first that may hold it.
            while skip.next_if(|&&(_, to)| to <= start).is_some() {}
            if skip.peek().is_some_and(|&&(from, _)| from <= start) {
                continue;
            }
            let Some(candidate) = Candidate::new(word, before, after) else {
                continue;
            };
            if self.checker.knows(&candidate) {
                continue;
            }
            if self.issues.len() >= self.limits.max_issues {
                self.stop(Truncation::IssueLimit, base + start);
                return;
            }
            let suggestions = self.suggestions_for(&candidate);
            self.issues.push(SpellingIssue {
                index,
                start,
                end: start + word.len(),
                word: word.to_string(),
                suggestions,
            });
        }
        self.consumed = base + text.len();
    }

    /// The report of everything scanned so far.
    pub fn finish(self) -> ScanReport {
        ScanReport {
            searches: self.limits.max_searches - self.searches_left,
            issues: self.issues,
            truncation: self.truncation,
        }
    }

    fn stop(&mut self, truncation: Truncation, consumed: usize) {
        self.truncation = Some(truncation);
        self.consumed = consumed;
    }

    /// Returns the nearest words of `candidate`, searched at most once per request per stem. A
    /// request that asked for detection only, or whose budget is spent, gets none. A stem
    /// already searched keeps its result, and each run gets it with its own suffix.
    fn suggestions_for(&mut self, candidate: &Candidate<'_>) -> Vec<String> {
        if !self.with_suggestions {
            return Vec::new();
        }
        let stems = match self.memo.get(&candidate.lookup_stem) {
            Some(known) => known.clone(),
            None => {
                if self.searches_left == 0 {
                    return Vec::new();
                }
                self.searches_left -= 1;
                let mut offered = Vec::new();
                self.checker
                    .dictionary
                    .suggester()
                    .with_ngram_suggestions(false)
                    .suggest(&candidate.lookup_stem, &mut offered);
                offered
                    .retain(|offer| offer != &candidate.lookup_stem && !offer.contains([' ', '-']));
                offered.truncate(MAX_SUGGESTIONS);
                self.memo
                    .insert(candidate.lookup_stem.clone(), offered.clone());
                offered
            }
        };
        stems
            .into_iter()
            .map(|stem| format!("{stem}{}", candidate.suffix))
            .collect()
    }
}

impl SpellChecker {
    /// The result is true for a run that the dictionary knows as written or without its
    /// trailing possessive.
    fn knows(&self, candidate: &Candidate<'_>) -> bool {
        self.dictionary.check(&candidate.lookup_word)
            || (candidate.lookup_stem != candidate.lookup_word
                && self.dictionary.check(&candidate.lookup_stem))
    }
}

/// A run the policy admits, with the forms the dictionary is asked about.
struct Candidate<'a> {
    /// The run as written with a straight apostrophe, the form a dictionary stores.
    lookup_word: String,
    /// The run without a trailing possessive, with a straight apostrophe.
    lookup_stem: String,
    /// This field holds the possessive suffix to put back on a suggestion. The field
    /// is empty for a run that has none.
    suffix: &'a str,
}

impl<'a> Candidate<'a> {
    /// Returns a candidate for the run `word` that the policy admits, between
    /// `before` and `after`.
    fn new(word: &'a str, before: Option<char>, after: Option<char>) -> Option<Self> {
        if !opens(before) || !closes(after) {
            return None;
        }
        let letters = word.chars().filter(|ch| ch.is_alphabetic()).count();
        if letters < MIN_WORD_LEN || word.chars().count() > MAX_WORD_LEN {
            return None;
        }
        // One leading capital is a word; a capital anywhere else is an acronym or CamelCase.
        if word.chars().skip(1).any(char::is_uppercase) {
            return None;
        }
        // A one-letter prefix before an apostrophe is an elision or a name (`O'Brien`,
        // `l'addition`), which a dictionary cannot judge.
        if let Some(position) = word.find(['\'', '\u{2019}'])
            && word[..position]
                .chars()
                .filter(|ch| ch.is_alphabetic())
                .count()
                < 2
        {
            return None;
        }
        let (stem, suffix) = split_possessive(word);
        Some(Self {
            lookup_word: straight_apostrophes(word),
            lookup_stem: straight_apostrophes(stem),
            suffix,
        })
    }
}

/// The run without a trailing `'s` or `’s`, and that suffix.
fn split_possessive(word: &str) -> (&str, &str) {
    for suffix in ["'s", "\u{2019}s", "'S", "\u{2019}S"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && !stem.is_empty()
        {
            return (stem, &word[word.len() - suffix.len()..]);
        }
    }
    (word, "")
}

/// The word with a typographic apostrophe replaced by the straight one a dictionary stores.
fn straight_apostrophes(word: &str) -> String {
    if word.contains('\u{2019}') {
        word.replace('\u{2019}', "'")
    } else {
        word.to_string()
    }
}

/// The non-prose byte ranges of `text` are fenced code blocks, inline code spans, and
/// whitespace-delimited tokens holding a path, domain, file name or URL. Such a token has a `.`,
/// `/` or `\` followed by more token text (`name.ext`, `host.tld`, `a/b`, `https://x.y/z`). A
/// fence is a run of three or more backticks, and an inline code span has one or two backticks.
/// A sentence-final period is not a separator: `wrold.` is a word, `wrold.rs` is a file. An
/// unclosed fence or span runs to the end of the text, as a renderer would show it. The ranges
/// are sorted and non-overlapping.
fn non_prose_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let (mut fence, mut inline) = (None, None);
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        if ch != '`' {
            continue;
        }
        let mut run = 1;
        while matches!(chars.peek(), Some(&(_, '`'))) {
            chars.next();
            run += 1;
        }
        if run >= 3 {
            match fence.take() {
                Some(from) => ranges.push((from, index + run)),
                None => fence = Some(index),
            }
        } else if let Some(from) = inline.take() {
            ranges.push((from, index + run));
        } else {
            inline = Some(index);
        }
    }
    if let Some(from) = fence {
        ranges.push((from, text.len()));
    }
    if let Some(from) = inline {
        ranges.push((from, text.len()));
    }

    let (mut start, mut path_like, mut previous) = (None, false, None);
    for (index, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(from) = start.take()
                && path_like
            {
                ranges.push((from, index));
            }
            path_like = false;
            previous = None;
            continue;
        }
        start.get_or_insert(index);
        if matches!(previous, Some('.' | '/' | '\\')) && ch.is_alphanumeric() {
            path_like = true;
        }
        previous = Some(ch);
    }
    if let Some(from) = start
        && path_like
    {
        ranges.push((from, text.len()));
    }

    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match merged.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => merged.push((from, to)),
        }
    }
    merged
}

/// Every maximal word run of `text` with its byte offset and the characters before and after it
/// (`None` at either end). A run is letters, and an apostrophe between two letters joins them, so
/// `wrold's` and `don't` are one run each. An apostrophe at either end of a run is punctuation.
fn word_runs(text: &str) -> impl Iterator<Item = (usize, &str, Option<char>, Option<char>)> {
    let mut chars = text.char_indices().peekable();
    let mut before = None;
    std::iter::from_fn(move || {
        let mut start: Option<(usize, Option<char>)> = None;
        let mut after_letter = false;
        while let Some((index, ch)) = chars.next() {
            if ch.is_alphabetic() {
                start.get_or_insert((index, before));
                after_letter = true;
                before = Some(ch);
                continue;
            }
            if matches!(ch, '\'' | '\u{2019}')
                && after_letter
                && chars.peek().is_some_and(|&(_, next)| next.is_alphabetic())
            {
                // An apostrophe between two letters belongs to the word.
                before = Some(ch);
                continue;
            }
            if let Some((from, preceded_by)) = start.take() {
                before = Some(ch);
                return Some((from, &text[from..index], preceded_by, Some(ch)));
            }
            after_letter = false;
            before = Some(ch);
        }
        start
            .take()
            .map(|(from, preceded_by)| (from, &text[from..], preceded_by, None))
    })
}

/// A run may start at the text start, after whitespace, or after an opening quote, bracket or
/// Markdown emphasis. The segment after a `.`, `/` or `_` never starts a run.
fn opens(before: Option<char>) -> bool {
    match before {
        None | Some('"') | Some('\'') | Some('(') | Some('[') | Some('“') | Some('‘')
        | Some('*') => true,
        Some(c) => c.is_whitespace(),
    }
}

/// A run may end at the text end, before whitespace, or before closing punctuation, `.` and `,`
/// included. A sentence-final typo is a typo, and so is the stem before a `.` in `name.ext`. Runs
/// glued to `_`, `-` or a digit are parts of identifiers and paths, not words.
fn closes(after: Option<char>) -> bool {
    match after {
        None | Some('.') | Some(',') | Some(';') | Some(':') | Some('!') | Some('?')
        | Some('"') | Some('\'') | Some(')') | Some(']') | Some('”') | Some('’') | Some('…')
        | Some('*') => true,
        Some(c) => c.is_whitespace(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// An explicit empty `spell_check_terms`: the dictionary alone.
    const NO_LISTS: WordLists = WordLists::Files(Vec::new());

    const AFF: &str = "SET ISO-8859-1\nTRY esianrtolcdugmphbyfvkwzESIANRTOLCDUGMPHBYFVKWZ'\n";
    const DIC: &str = "6\nhello\nworld\nthe\nreceive\nKubernetes\ndon't\n";

    fn write(dir: &Path, stem: &str, dic: &[u8], affix: Option<&[u8]>) -> std::path::PathBuf {
        let path = dir.join(format!("{stem}.dic"));
        std::fs::write(&path, dic).expect("write dic");
        if let Some(affix) = affix {
            std::fs::write(dir.join(format!("{stem}.aff")), affix).expect("write aff");
        }
        path
    }

    fn checker() -> SpellChecker {
        let dir = tempfile::tempdir().expect("tempdir");
        SpellChecker::load(
            &write(dir.path(), "test", DIC.as_bytes(), Some(AFF.as_bytes())),
            &NO_LISTS,
        )
        .expect("load")
    }

    fn reported<'a>(checker: &SpellChecker, text: &'a str) -> Vec<(usize, &'a str, Vec<String>)> {
        let mut scanner = checker.scan(ScanLimits::request(), true);
        scanner.scan(None, text);
        scanner
            .finish()
            .issues
            .into_iter()
            .map(|issue| {
                let run = &text[issue.start..issue.end];
                assert_eq!(run, issue.word, "the offsets bound the reported run");
                (issue.start, run, issue.suggestions)
            })
            .collect()
    }

    /// Every guard below uses a typo the dictionary WOULD flag in plain prose, so the policy
    /// (not a missing candidate) is what keeps it out.
    #[test]
    fn a_misspelled_prose_word_is_reported_with_its_byte_range_and_suggestions() {
        let checker = checker();
        assert_eq!(
            reported(&checker, "I recieve it"),
            vec![(2, "recieve", vec!["receive".to_string()])]
        );
        assert_eq!(
            reported(&checker, "Recieve it"),
            vec![(0, "Recieve", vec!["Receive".to_string()])],
            "the suggestion keeps the word's casing"
        );
        assert_eq!(
            reported(&checker, "🙂 wrold."),
            vec![(5, "wrold", vec!["world".to_string()])],
            "offsets are bytes, not characters"
        );
        assert_eq!(
            reported(&checker, "hello, world"),
            vec![],
            "known words stay quiet"
        );
        assert_eq!(
            reported(&checker, "(wrold)")[0].2,
            vec!["world"],
            "brackets are prose punctuation"
        );
    }

    #[test]
    fn the_policy_leaves_everything_but_prose_words_alone() {
        let checker = checker();
        for quiet in [
            "te",                          // shorter than MIN_WORD_LEN
            "WROLD GPU",                   // acronyms
            "WRold hello",                 // CamelCase
            "kUberntes",                   // CamelCase, unknown too
            "recieve_var = 1",             // identifier suffix
            "_recieve",                    // identifier prefix
            "recieve-again",               // hyphenated compound
            "x-recieve",                   // hyphen prefix
            "recieve4",                    // digit-adjacent
            "4recieve",                    // digit-adjacent
            "hello.wrold",                 // the segment after a `.` is a path part
            "_wrold_",                     // underscore emphasis is an identifier shape
            "O'Brien",                     // a one-letter prefix is a name
            "don't",                       // known with its apostrophe
            &"w".repeat(MAX_WORD_LEN + 1), // longer than a word
        ] {
            assert!(
                reported(&checker, quiet).is_empty(),
                "{quiet:?} must stay quiet"
            );
        }
        assert_eq!(
            reported(&checker, "wrold."),
            vec![(0, "wrold", vec!["world".to_string()])],
            "a sentence-final period is prose"
        );
    }

    /// Short typos, Markdown emphasis and possessives are prose.
    #[test]
    fn short_typos_emphasis_and_possessives_are_reported() {
        let checker = checker();
        assert_eq!(
            reported(&checker, "teh the adn"),
            vec![(0, "teh", vec!["the".to_string()]), (8, "adn", vec![])],
            "three-letter typos are reported, with the nearest word when one is near"
        );
        assert_eq!(
            reported(&checker, "**wrold** the *recieve*"),
            vec![
                (2, "wrold", vec!["world".to_string()]),
                (15, "recieve", vec!["receive".to_string()]),
            ],
            "Markdown emphasis is prose punctuation"
        );
        assert_eq!(
            reported(&checker, "wrold's"),
            vec![(0, "wrold's", vec!["world's".to_string()])],
            "a possessive is one run, and its suggestion keeps the suffix"
        );
        assert_eq!(
            reported(&checker, "wrold’s"),
            vec![(0, "wrold’s", vec!["world’s".to_string()])],
            "a typographic apostrophe is read as the straight one, and the suggestion keeps \
             the apostrophe as written"
        );
    }

    /// Code, file names, domains, URLs and paths are never reported, while quoted prose still
    /// is: every `recieve`/`wrold` below would be reported in plain prose.
    #[test]
    fn code_files_domains_urls_and_paths_are_never_reported() {
        let checker = checker();
        for quiet in [
            "wrold.rs",
            "recieve.info",
            "https://recieve.example.com/wrold?q=1",
            "www.recieve.org",
            "etc/recieve/wrold.conf",
            "the `recieve --wrold` the",
            "```rust\nlet wrold = recieve();\n```\n",
            "```\nfix wrold here\n~~~ not a fence\n```",
            "the ```fence keeps wrold and recieve hello",
            "```a``` ```b``` the `c` the `d` the ``e`f``",
            "recieve_var = 1",
            "recieve-again",
            "C:\\Users\\recieve\\wrold.txt",
        ] {
            assert!(
                reported(&checker, quiet).is_empty(),
                "{quiet:?} must stay quiet"
            );
        }
        assert_eq!(
            reported(
                &checker,
                "I recieve.\n```\nlet wrold = 1;\n```\nThe wrold hello."
            ),
            vec![
                (2, "recieve", vec!["receive".to_string()]),
                (38, "wrold", vec!["world".to_string()]),
            ],
            "prose before and after a fenced block is still prose"
        );
        assert_eq!(
            reported(&checker, "hello 'wrold' the \"recieve\""),
            vec![
                (7, "wrold", vec!["world".to_string()]),
                (19, "recieve", vec!["receive".to_string()]),
            ],
            "a quoted word is prose in quotes, with the quotes out of the range"
        );
    }

    #[test]
    fn an_unknown_word_is_reported_with_or_without_a_near_candidate() {
        let checker = checker();
        assert_eq!(
            reported(&checker, "kuberntes"),
            vec![(0, "kuberntes", vec![])],
            "no near word: still reported, for a client that asks the model"
        );
        let mut offered = Vec::new();
        checker
            .dictionary
            .suggester()
            .with_ngram_suggestions(false)
            .suggest("helloworld", &mut offered);
        assert!(
            offered.iter().any(|s| s.contains(' ') || s.contains('-')),
            "spellbook offers a split: {offered:?}"
        );
        assert_eq!(
            reported(&checker, "helloworld"),
            vec![(0, "helloworld", vec![])],
            "a split is never a suggestion"
        );
    }

    #[test]
    fn suggestions_stay_bounded() {
        let dir = tempfile::tempdir().expect("tempdir");
        let checker = SpellChecker::load(
            &write(
                dir.path(),
                "many",
                b"5\nhello\nworld\nthe\nreceive\nwrold\n",
                Some(AFF.as_bytes()),
            ),
            &NO_LISTS,
        )
        .expect("load");
        let issues = reported(&checker, "wrolds");
        assert_eq!(issues.len(), 1);
        assert!(
            !issues[0].2.is_empty() && issues[0].2.len() <= MAX_SUGGESTIONS,
            "{issues:?}"
        );
    }

    /// The bounds are the request's, not one scan's: two texts scanned by one scanner share the
    /// search budget, the issue bound and the byte bound.
    #[test]
    fn one_scanner_shares_its_bounds_across_texts() {
        let checker = checker();
        let limits = ScanLimits {
            max_issues: 3,
            max_bytes: 1 << 20,
            max_searches: 2,
        };
        let mut scanner = checker.scan(limits, true);
        scanner.scan(Some(0), "wrold recieve ");
        scanner.scan(Some(1), "wrold recieve ");
        let report = scanner.finish();
        assert_eq!(report.searches, 2, "two searches for the whole request");
        assert_eq!(report.issues.len(), 3, "the issue bound is the request's");
        assert_eq!(report.truncation, Some(Truncation::IssueLimit));
        assert_eq!(report.issues[0].index, Some(0));
        assert_eq!(report.issues[2].index, Some(1));
        assert!(
            report
                .issues
                .iter()
                .all(|issue| !issue.suggestions.is_empty()),
            "the budget is spent, and the repeated words come from this request's memo"
        );
    }

    /// A word searched once keeps its suggestions for every later occurrence, without another
    /// search and without a cache that outlives the request.
    #[test]
    fn suggestions_are_memoized_within_one_scan() {
        let checker = checker();
        let mut scanner = checker.scan(ScanLimits::request(), true);
        scanner.scan(None, "wrold wrold wrold recieve");
        let report = scanner.finish();
        assert_eq!(report.searches, 2, "one search per distinct word");
        assert_eq!(report.issues.len(), 4);
        assert!(
            report
                .issues
                .iter()
                .all(|issue| !issue.suggestions.is_empty()),
            "{report:?}"
        );
    }

    #[test]
    fn the_byte_bound_stops_the_scan_and_says_so() {
        let checker = checker();
        let limits = ScanLimits {
            max_issues: 1_000,
            max_bytes: 11,
            max_searches: 0,
        };
        let mut scanner = checker.scan(limits, false);
        scanner.scan(None, "wrold wrold wrold wrold");
        assert!(scanner.is_truncated());
        // A truncated scanner examines nothing further.
        scanner.scan(None, "wrold");
        let report = scanner.finish();
        assert_eq!(report.truncation, Some(Truncation::ByteLimit));
        assert_eq!(report.issues.len(), 2, "only the words inside the bound");
    }

    #[test]
    fn detection_only_finds_every_word_without_a_search() {
        let checker = checker();
        let mut scanner = checker.scan(ScanLimits::request(), false);
        scanner.scan(None, &"wrold ".repeat(40));
        let report = scanner.finish();
        assert_eq!(report.issues.len(), 40);
        assert_eq!(report.searches, 0);
        assert!(
            report
                .issues
                .iter()
                .all(|issue| issue.suggestions.is_empty())
        );
    }

    #[test]
    fn a_word_list_without_affix_rules_loads_and_checks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let checker =
            SpellChecker::load(&write(dir.path(), "bare", DIC.as_bytes(), None), &NO_LISTS)
                .expect("load");
        assert_eq!(
            reported(&checker, "hello wrold"),
            vec![(6, "wrold", vec!["world".to_string()])]
        );
    }

    #[test]
    fn a_missing_or_malformed_dictionary_is_a_load_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = SpellChecker::load(&dir.path().join("absent.dic"), &NO_LISTS);
        assert!(missing.is_err(), "{missing:?}");
        std::fs::write(dir.path().join("bad.dic"), "not a count\nhello\n").expect("write dic");
        assert!(SpellChecker::load(&dir.path().join("bad.dic"), &NO_LISTS).is_err());
    }

    /// The identity a client sees is the file name and the digest of the bytes that were read.
    #[test]
    fn the_name_is_the_file_name_and_the_digest_covers_the_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(dir.path(), "test", DIC.as_bytes(), Some(AFF.as_bytes()));
        let checker = SpellChecker::load(&path, &NO_LISTS).expect("load");
        assert_eq!(checker.name(), "test.dic");
        let mut hasher = Sha256::new();
        hasher.update(DIC.as_bytes());
        hasher.update(AFF.as_bytes());
        let expected: [u8; 32] = hasher.finalize().into();
        assert_eq!(checker.sha256(), expected);
        assert_eq!(checker.sha256_hex().len(), 64);
        assert!(checker.sha256_hex().chars().all(|c| c.is_ascii_hexdigit()));
    }

    /// Latin-1 is read as declared, in any spelling; an encoding this module cannot read is
    /// refused by name; UTF-8 bytes that are not UTF-8 are refused rather than guessed.
    #[test]
    fn dictionary_encodings_are_read_or_refused_by_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        // `café` in Latin-1: the byte 0xE9 is not valid UTF-8.
        let latin1 = b"2\ncaf\xe9\nworld\n";
        let path = write(dir.path(), "l1", latin1, Some(b"SET ISO-8859-1\nTRY abc\n"));
        let checker = SpellChecker::load(&path, &NO_LISTS).expect("load Latin-1");
        assert_eq!(checker.name(), "l1.dic");
        let mut scanner = checker.scan(ScanLimits::request(), true);
        scanner.scan(None, "café wrold");
        let issues = scanner.finish().issues;
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert_eq!(issues[0].word, "wrold");
        // The digest covers the bytes on disk, not the decoded text.
        let mut hasher = Sha256::new();
        hasher.update(latin1);
        hasher.update(b"SET ISO-8859-1\nTRY abc\n");
        let expected: [u8; 32] = hasher.finalize().into();
        assert_eq!(checker.sha256(), expected);

        let refused = write(
            dir.path(),
            "other",
            b"2\nhello\nworld\n",
            Some(b"SET cp1251\n"),
        );
        let error = SpellChecker::load(&refused, &NO_LISTS).expect_err("an unreadable encoding");
        let message = format!("{error:?}");
        assert!(message.contains("cp1251"), "{message}");
        assert!(message.contains("UTF-8"), "{message}");

        // The name is assembled from pieces so that this file carries no code-shaped word.
        let unhyphenated = format!("SET ISO{}1\n", "8859-");
        assert!(matches!(
            declared_encoding(unhyphenated.as_bytes()),
            Ok(Some(Encoding::Latin1))
        ));
        assert!(matches!(
            declared_encoding(b"SET utf-8\n"),
            Ok(Some(Encoding::Utf8))
        ));

        let invalid = write(dir.path(), "broken", latin1, Some(b"SET UTF-8\n"));
        let error = SpellChecker::load(&invalid, &NO_LISTS).expect_err("invalid UTF-8");
        assert!(
            format!("{error:?}").contains("not valid UTF-8"),
            "{error:?}"
        );

        // Without a `SET` line, bytes that are not UTF-8 are read as Latin-1.
        let undeclared = write(dir.path(), "undeclared", latin1, None);
        assert!(SpellChecker::load(&undeclared, &NO_LISTS).is_ok());
    }

    /// Engines that name the same word list share one immutable instance; different bytes do
    /// not share.
    #[test]
    fn the_same_dictionary_is_shared_and_different_bytes_are_not() {
        let dir = tempfile::tempdir().expect("tempdir");
        let first = write(dir.path(), "one", DIC.as_bytes(), Some(AFF.as_bytes()));
        let renamed = dir.path().join("one-copy.dic");
        std::fs::copy(&first, &renamed).expect("copy");
        let other = write(dir.path(), "two", b"2\nhello\nworld\n", None);

        let a = shared(&first, &NO_LISTS).expect("load");
        let b = shared(&first, &NO_LISTS).expect("load again");
        assert!(Arc::ptr_eq(&a, &b), "the same word list is one instance");
        // A copy under another name is another identity, because the name is what a client sees.
        let c = shared(&renamed, &NO_LISTS).expect("load the copy");
        assert!(!Arc::ptr_eq(&a, &c));
        let d = shared(&other, &NO_LISTS).expect("load other bytes");
        assert!(!Arc::ptr_eq(&a, &d));
        assert_eq!(a.name(), "one.dic");
        assert_eq!(c.name(), "one-copy.dic");
        assert_eq!(d.name(), "two.dic");
    }

    /// The shipped word lists, as the engine reads them.
    const INFERENCE_TERMS: &str = include_str!("../../dictionaries/inference.dic");
    const EXTENSION_TERMS: &str = include_str!("../../dictionaries/file-extensions.dic");
    const COMPUTING_TERMS: &str = include_str!("../../dictionaries/computing.dic");

    /// Misspellings that must stay reported whatever a word list adds: a term that hides one of
    /// these is a mistake, and the last one is a misspelling that occurs in real documentation.
    const MISSPELLINGS: &[&str] = &[
        "teh",
        "adn",
        "hte",
        "recieve",
        "recieved",
        "seperate",
        "definately",
        "occured",
        "wich",
        "thier",
        "untill",
        "adress",
        "beleive",
        "calender",
        "concious",
        "embarass",
        "existance",
        "independant",
        "knowlege",
        "neccessary",
        "occurence",
        "persue",
        "rythm",
        "suprise",
        "writting",
        "heterogenous",
        "wrold",
    ];

    /// A word list layered onto the dictionary: every term is known, lowercase or capitalized,
    /// a typo stays reported with its suggestion, the name stays the dictionary's, the word list
    /// is named, and the identity covers the word list's bytes.
    #[test]
    fn a_word_list_makes_its_terms_known_and_leaves_typos_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "layered", DIC.as_bytes(), Some(AFF.as_bytes()));
        let list = dir.path().join("terms.dic");
        let terms = "fifi\ngguf\n\r\n\n";
        std::fs::write(&list, terms).expect("write terms");
        let plain = SpellChecker::load(&dic, &NO_LISTS).expect("load");
        let layered =
            SpellChecker::load(&dic, &WordLists::Files(vec![list.clone()])).expect("load");

        let text = "fifi Fifi gguf wrold";
        let words = |checker: &SpellChecker| {
            reported(checker, text)
                .into_iter()
                .map(|(start, word, _)| (start, word))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            words(&plain),
            vec![(0, "fifi"), (5, "Fifi"), (10, "gguf"), (15, "wrold")],
            "without the word list every name is unknown"
        );
        assert_eq!(
            reported(&layered, text),
            vec![(15, "wrold", vec!["world".to_string()])],
            "the word list covers its terms and nothing else"
        );

        assert_eq!(
            layered.name(),
            "layered.dic",
            "the dictionary keeps its name"
        );
        assert_eq!(layered.word_lists(), ["terms.dic"]);
        assert_ne!(plain.sha256(), layered.sha256());
        let mut expected = Sha256::new();
        expected.update(DIC.as_bytes());
        expected.update(AFF.as_bytes());
        expected.update(terms.as_bytes());
        assert_eq!(
            layered.sha256_hex(),
            expected
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            "the identity is the dictionary, the affix rules and then every word list"
        );
    }

    /// Every line that is not a term is refused with its file and line number, and nothing loads:
    /// the operator needs to hear that the word is not covered, not believe it is.
    #[test]
    fn a_word_list_line_that_is_not_a_term_is_refused_with_its_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "strict", DIC.as_bytes(), Some(AFF.as_bytes()));
        let list = dir.path().join("terms.dic");
        let cases = [
            ("PyTorch", "write it in lowercase"),
            ("FIFI", "write it in lowercase"),
            ("exl3", "one run of letters"),
            (".gguf", "one run of letters"),
            ("fifi/S", "one run of letters"),
            ("two words", "one run of letters"),
            ("top-k", "one run of letters"),
            ("kv", "shorter than 3 letters"),
        ];
        for (line, reason) in cases {
            std::fs::write(&list, format!("fifi\n{line}\n")).expect("write terms");
            let error = SpellChecker::load(&dic, &WordLists::Files(vec![list.clone()]))
                .expect_err("a line that is not a term is refused");
            let message = error.to_string();
            assert!(
                message.contains("terms.dic line 2 refuses"),
                "{line}: {message}"
            );
            assert!(message.contains(reason), "{line}: {message} lacks {reason}");
        }
        std::fs::write(&list, "w".repeat(MAX_WORD_LEN + 1)).expect("write terms");
        let error =
            SpellChecker::load(&dic, &WordLists::Files(vec![list.clone()])).expect_err("too long");
        assert!(
            error
                .to_string()
                .contains(&format!("longer than {MAX_WORD_LEN}")),
            "{error}"
        );
    }

    /// A word list that cannot be read, or that is not UTF-8, fails the load and names the file.
    #[test]
    fn an_unreadable_or_non_utf8_word_list_is_a_load_failure_naming_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "lists", DIC.as_bytes(), Some(AFF.as_bytes()));
        let absent = dir.path().join("absent-terms.dic");
        let error =
            SpellChecker::load(&dic, &WordLists::Files(vec![absent.clone()])).expect_err("absent");
        assert!(error.to_string().contains("absent-terms.dic"), "{error}");
        let latin = dir.path().join("latin-terms.dic");
        std::fs::write(&latin, b"fifi\ncaf\xe9\n").expect("write terms");
        let error =
            SpellChecker::load(&dic, &WordLists::Files(vec![latin.clone()])).expect_err("bytes");
        assert!(
            error
                .to_string()
                .contains("latin-terms.dic is not valid UTF-8 at byte 8"),
            "{error}"
        );
    }

    /// Engines that name the same dictionary and the same word lists share one instance; other
    /// word lists, or none, are another identity.
    #[test]
    fn the_same_word_lists_share_one_instance_and_other_ones_do_not() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "one", DIC.as_bytes(), Some(AFF.as_bytes()));
        let first = write(dir.path(), "terms", b"fifi\n", None);
        let second = write(dir.path(), "more-terms", b"gguf\n", None);

        let a = shared(&dic, &WordLists::Files(vec![first.clone()])).expect("load");
        let b = shared(&dic, &WordLists::Files(vec![first.clone()])).expect("load again");
        assert!(Arc::ptr_eq(&a, &b), "the same word lists are one instance");
        let bare = shared(&dic, &NO_LISTS).expect("load bare");
        assert!(!Arc::ptr_eq(&a, &bare), "no word list is another identity");
        let other = shared(&dic, &WordLists::Files(vec![first.clone(), second.clone()]))
            .expect("load both");
        assert!(
            !Arc::ptr_eq(&a, &other),
            "more word lists are another identity"
        );
        let reversed = shared(&dic, &WordLists::Files(vec![second, first])).expect("load reversed");
        assert!(
            !Arc::ptr_eq(&other, &reversed),
            "the order is part of the identity"
        );
        assert_eq!(other.word_lists(), ["terms.dic", "more-terms.dic"]);
        assert!(bare.word_lists().is_empty(), "the dictionary alone");
    }

    /// The shipped lists follow their format: one lowercase term per line, sorted, unique,
    /// within the policy's lengths, and no term in two lists.
    #[test]
    fn the_shipped_word_lists_follow_their_format() {
        let shipped = [
            ("inference.dic", INFERENCE_TERMS, 100),
            ("file-extensions.dic", EXTENSION_TERMS, 50),
            ("computing.dic", COMPUTING_TERMS, 300),
        ];
        let mut seen: HashMap<&str, &str> = HashMap::new();
        for (name, text, floor) in shipped {
            assert!(text.ends_with('\n'), "{name} ends with a newline");
            let terms: Vec<&str> = text.lines().collect();
            assert!(terms.len() >= floor, "{name} holds {} terms", terms.len());
            assert!(
                terms.windows(2).all(|pair| pair[0] < pair[1]),
                "{name} is sorted and has no duplicate"
            );
            for term in terms {
                assert!(
                    term.chars().all(|letter| letter.is_ascii_lowercase()),
                    "{name}: {term:?} is not lowercase letters"
                );
                assert!(
                    (MIN_WORD_LEN..=MAX_WORD_LEN).contains(&term.chars().count()),
                    "{name}: {term:?} is outside the lengths the policy reports"
                );
                if let Some(other) = seen.insert(term, name) {
                    panic!("{term:?} is in {other} and {name}");
                }
            }
        }
        assert!(
            !seen.contains_key("gemma"),
            "a term en_US knows needs no line"
        );
    }

    /// Layered onto a dictionary, the shipped lists accept names from each of them while every
    /// common misspelling stays reported.
    #[test]
    fn the_shipped_word_lists_cover_names_and_keep_misspellings_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "shipped", DIC.as_bytes(), Some(AFF.as_bytes()));
        let checker = SpellChecker::load(&dic, &WordLists::Shipped).expect("load");
        assert_eq!(
            checker.word_lists(),
            ["inference.dic", "file-extensions.dic", "computing.dic"]
        );
        for quiet in [
            "fifi, Fifi gguf safetensors",
            "the prefill logits the tokenizer",
            "the gitignore csv the yaml",
            "cuda env ctx the worktree",
            "the fifisrv linux vram cpu",
        ] {
            assert!(
                reported(&checker, quiet).is_empty(),
                "{quiet:?} must stay quiet"
            );
        }
        for misspelling in MISSPELLINGS {
            assert_eq!(
                reported(&checker, misspelling).len(),
                1,
                "{misspelling} must stay reported"
            );
        }
    }

    /// An omitted `spell_check_terms` selects the shipped lists; an explicit list, empty or
    /// not, selects its files. What a client sees is the same in both forms.
    #[test]
    fn the_selection_is_the_shipped_lists_unless_the_entry_names_files() {
        assert_eq!(WordLists::from_config(None), WordLists::Shipped);
        assert_eq!(
            WordLists::Shipped.names(),
            ["inference.dic", "file-extensions.dic", "computing.dic"]
        );
        let files = WordLists::from_config(Some(Vec::new()));
        assert_eq!(files, WordLists::Files(Vec::new()));
        assert_eq!(files.names(), Vec::<String>::new());
        let named = WordLists::from_config(Some(vec![
            PathBuf::from("/dictionaries/terms.dic"),
            PathBuf::from("more-terms.dic"),
        ]));
        assert_eq!(
            named.names(),
            ["terms.dic", "more-terms.dic"],
            "file names only"
        );
    }

    /// The embedded lists and the same files read from the repository are one identity: the
    /// same digest, the same names, and one shared instance. A binary and a checkout agree.
    #[test]
    fn the_embedded_shipped_lists_and_the_repository_files_are_one_identity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "identity", DIC.as_bytes(), Some(AFF.as_bytes()));
        let dictionaries = Path::new(env!("CARGO_MANIFEST_DIR")).join("dictionaries");
        let files: Vec<PathBuf> = SHIPPED_WORD_LISTS
            .iter()
            .map(|(name, _)| dictionaries.join(name))
            .collect();
        let embedded = SpellChecker::load(&dic, &WordLists::Shipped).expect("load embedded");
        let from_files =
            SpellChecker::load(&dic, &WordLists::Files(files.clone())).expect("load from files");
        assert_eq!(embedded.word_lists(), from_files.word_lists());
        assert_eq!(embedded.sha256_hex(), from_files.sha256_hex());
        // The repository files are the embedded bytes, line for line.
        for (name, text) in SHIPPED_WORD_LISTS {
            let on_disk = std::fs::read_to_string(dictionaries.join(name)).expect("read list");
            assert_eq!(text, on_disk, "{name} differs from the embedded copy");
        }
        let a = shared(&dic, &WordLists::Shipped).expect("share embedded");
        let b = shared(&dic, &WordLists::Files(files)).expect("share files");
        assert!(Arc::ptr_eq(&a, &b), "one registry, one instance");
    }

    /// A load failure reaches two readers: the reason a client sees names files, never a
    /// directory; the detail on stderr carries the path.
    #[test]
    fn a_load_failure_names_the_file_without_the_host_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dic = write(dir.path(), "reasons", DIC.as_bytes(), Some(AFF.as_bytes()));
        let list = dir.path().join("terms.dic");
        std::fs::write(&list, "PyTorch\n").expect("write terms");
        let error =
            SpellChecker::load(&dic, &WordLists::Files(vec![list.clone()])).expect_err("refused");
        assert!(
            error
                .reason
                .contains("word list terms.dic line 1 refuses `PyTorch`"),
            "{}",
            error.reason
        );
        assert!(
            !error
                .reason
                .contains(dir.path().to_str().expect("utf-8 path"))
        );
        assert!(
            error
                .detail
                .contains(dir.path().to_str().expect("utf-8 path"))
        );
        assert_eq!(error.to_string(), error.detail, "Display is the detail");
        let absent = dir.path().join("absent-terms.dic");
        let error = SpellChecker::load(&dic, &WordLists::Files(vec![absent])).expect_err("absent");
        assert!(
            error
                .reason
                .starts_with("spell check word list absent-terms.dic is unreadable")
        );
        assert!(!error.reason.contains('/'), "{}", error.reason);
    }

    /// Resident bytes of this process, Linux only.
    fn resident_kib() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|line| line.starts_with("VmRSS:"))?;
        line.split_whitespace().nth(1)?.parse().ok()
    }

    /// What the shipped lists cost on the real `en_US`: the load overhead (minimum of five
    /// loads each way, so the lists' share is the difference), the memory per instance
    /// (resident bytes over four held instances each way, minus four bare ones), the scan
    /// latency on a thousand words each way, and the registry hit. Printed for the record;
    /// the assertions are only the loose bounds the feature promises. Skipped without `en_US`.
    #[test]
    fn the_shipped_lists_cost_little_to_load_hold_and_scan() {
        let path = Path::new("/usr/share/hunspell/en_US.dic");
        if !path.exists() {
            println!("no /usr/share/hunspell/en_US.dic on this host; skipped");
            return;
        }
        let shortest_load = |lists: &WordLists| {
            (0..5)
                .map(|_| {
                    let started = Instant::now();
                    let checker = SpellChecker::load(path, lists).expect("load");
                    let elapsed = started.elapsed();
                    std::hint::black_box(&checker);
                    elapsed
                })
                .min()
                .expect("five loads")
        };
        let bare = shortest_load(&NO_LISTS);
        let with = shortest_load(&WordLists::Shipped);
        println!(
            "en_US load, minimum of five: bare {bare:?}; with the shipped lists {with:?}; the lists add {:?}",
            with.saturating_sub(bare)
        );
        assert!(bare < Duration::from_secs(10), "en_US load {bare:?}");
        assert!(
            with < Duration::from_secs(10),
            "en_US load with lists {with:?}"
        );

        let held = |lists: &WordLists| -> Vec<SpellChecker> {
            (0..4)
                .map(|_| SpellChecker::load(path, lists).expect("load"))
                .collect()
        };
        if let (Some(start), Some(bare_held), Some(with_held)) = (
            resident_kib(),
            {
                let instances = held(&NO_LISTS);
                let resident = resident_kib();
                std::hint::black_box(&instances);
                resident
            },
            {
                let instances = held(&WordLists::Shipped);
                let resident = resident_kib();
                std::hint::black_box(&instances);
                resident
            },
        ) {
            let bare_each = bare_held.saturating_sub(start) / 4;
            let with_each = with_held.saturating_sub(start) / 4;
            println!(
                "resident per held instance: bare {bare_each} KiB; with the shipped lists {with_each} KiB; the lists add {} KiB",
                with_each.saturating_sub(bare_each)
            );
        } else {
            println!("no /proc/self/status; memory not measured on this host");
        }

        let text = "fifi gguf prefill wrold ".repeat(250);
        let shortest_scan = |checker: &SpellChecker| {
            (0..5)
                .map(|_| {
                    let started = Instant::now();
                    let mut scanner = checker.scan(ScanLimits::request(), false);
                    scanner.scan(None, &text);
                    let report = scanner.finish();
                    let elapsed = started.elapsed();
                    (elapsed, report.issues.len())
                })
                .min_by_key(|(elapsed, _)| *elapsed)
                .expect("five scans")
        };
        let bare_checker = SpellChecker::load(path, &NO_LISTS).expect("load");
        let with_checker = SpellChecker::load(path, &WordLists::Shipped).expect("load");
        let (bare_scan, bare_issues) = shortest_scan(&bare_checker);
        let (with_scan, with_issues) = shortest_scan(&with_checker);
        println!(
            "scan of 1000 words, minimum of five: bare {bare_scan:?} ({bare_issues} issues); with the shipped lists {with_scan:?} ({with_issues} issues)"
        );
        assert_eq!(bare_issues, 1_000, "every word unknown without the lists");
        assert_eq!(with_issues, 250, "only the misspellings with the lists");

        let started = Instant::now();
        let again = shared(path, &WordLists::Shipped).expect("share");
        println!("registry hit: {:?}", started.elapsed());
        drop(again);
    }

    /// The independent holdout: technical prose, ordinary English and programming discussion
    /// with the real `en_US`, then deliberately misspelled technical and English words. The
    /// shipped lists must remove the false positives on correctly spelled technical prose and
    /// keep every misspelling reported. The host needs `en_US`; otherwise the test is skipped.
    #[test]
    fn the_holdout_loses_its_false_positives_and_keeps_its_misspellings() {
        let path = Path::new("/usr/share/hunspell/en_US.dic");
        if !path.exists() {
            println!("no /usr/share/hunspell/en_US.dic on this host; skipped");
            return;
        }
        const HOLDOUT: &str = include_str!("testdata/spellcheck_holdout.txt");
        let mut sections: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut current = "";
        for line in HOLDOUT.lines() {
            if let Some(name) = line.strip_prefix("# ") {
                current = name;
                sections.entry(name).or_default();
            } else if !line.trim().is_empty() {
                sections.get_mut(current).expect("a section").push(line);
            }
        }
        let bare = SpellChecker::load(path, &NO_LISTS).expect("load en_US");
        let shipped = SpellChecker::load(path, &WordLists::Shipped).expect("load with lists");
        let sentences = |name: &str| sections[name].join("\n");
        let reported_words = |checker: &SpellChecker, text: &str| -> Vec<String> {
            let mut scanner = checker.scan(ScanLimits::request(), false);
            scanner.scan(None, text);
            scanner
                .finish()
                .issues
                .into_iter()
                .map(|issue| issue.word)
                .collect()
        };
        let mut before = Vec::new();
        let mut after = Vec::new();
        for section in ["technical", "english", "programming"] {
            let text = sentences(section);
            let false_positives = reported_words(&bare, &text);
            before.extend(false_positives.iter().cloned());
            println!("{section}: bare en_US reports {false_positives:?}");
            let remaining = reported_words(&shipped, &text);
            after.extend(remaining.iter().cloned());
            assert!(
                remaining.is_empty(),
                "{section}: the shipped lists must know every correctly spelled word, but report {remaining:?}"
            );
        }
        println!(
            "holdout false positives: {} distinct before the lists ({} occurrences), {} after",
            before
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            before.len(),
            after.len()
        );
        assert!(
            before
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                >= 20,
            "the holdout must show the problem it measures: {before:?}"
        );
        for section in ["misspelled-technical", "misspelled-english"] {
            let words = sections[section]
                .iter()
                .map(|line| line.trim())
                .collect::<Vec<_>>();
            assert!(words.len() >= 12, "{section}: {words:?}");
            for word in &words {
                let with_lists = reported_words(&shipped, word);
                assert_eq!(
                    with_lists,
                    [word.to_string()],
                    "{section}: {word} must stay reported with the shipped lists"
                );
                let without = reported_words(&bare, word);
                assert_eq!(
                    without,
                    [word.to_string()],
                    "{section}: {word} is a misspelling"
                );
            }
            println!("{section}: {} words, every one reported", words.len());
        }
        let heterogenous = reported_words(&shipped, "heterogenous");
        assert_eq!(heterogenous, ["heterogenous".to_string()]);
    }

    /// The real `en_US` word list, when the host has one: load cost, detection cost, and the
    /// policy on prose and technical vocabulary.
    #[test]
    fn the_real_dictionary_loads_and_reports() {
        let path = Path::new("/usr/share/hunspell/en_US.dic");
        if !path.exists() {
            println!("no /usr/share/hunspell/en_US.dic on this host; skipped");
            return;
        }
        let started = Instant::now();
        let bare = SpellChecker::load(path, &NO_LISTS).expect("load en_US");
        println!("en_US load {:?}", started.elapsed());
        assert_eq!(bare.name(), "en_US.dic");
        // The shipped lists as an engine gets them when `spell_check_terms` is omitted.
        let started = Instant::now();
        let checker = SpellChecker::load(path, &WordLists::Shipped)
            .expect("load en_US with the shipped lists");
        println!("en_US load with the shipped lists {:?}", started.elapsed());
        assert_eq!(checker.word_lists().len(), 3);
        let technical = "fifi uses gguf, numpy, prefill, tokenizer, lifecycle, cuda and env.";
        assert_eq!(
            reported(&bare, technical)
                .into_iter()
                .map(|(_, word, _)| word)
                .collect::<Vec<_>>(),
            [
                "fifi",
                "gguf",
                "numpy",
                "prefill",
                "tokenizer",
                "lifecycle",
                "cuda",
                "env"
            ],
            "without the word lists en_US reports every technical name"
        );
        assert!(
            reported(&checker, technical).is_empty(),
            "with the shipped lists the technical names are known"
        );

        let mut scanner = checker.scan(ScanLimits::request(), true);
        scanner.scan(
            None,
            "The wrold is recieved, and numpy is not in the dictionary.",
        );
        let report = scanner.finish();
        let words: Vec<&str> = report
            .issues
            .iter()
            .map(|issue| issue.word.as_str())
            .collect();
        assert!(words.contains(&"wrold"), "{words:?}");
        assert!(words.contains(&"recieved"), "{words:?}");
        assert!(!words.contains(&"world"), "{words:?}");
        assert!(!words.contains(&"dictionary"), "{words:?}");
        let wrold = report
            .issues
            .iter()
            .find(|issue| issue.word == "wrold")
            .expect("wrold");
        assert!(
            wrold.suggestions.contains(&"world".to_string()),
            "{wrold:?}"
        );

        let started = Instant::now();
        let mut scanner = checker.scan(ScanLimits::request(), false);
        scanner.scan(None, &"wrold ".repeat(1_000));
        let report = scanner.finish();
        println!(
            "1000 unknown words, detection only: {:?}",
            started.elapsed()
        );
        assert_eq!(report.issues.len(), 1_000);
    }
}
