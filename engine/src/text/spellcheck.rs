//! Spell-check reporting of prompt text, backed by `spellbook` (Hunspell `.aff`/`.dic`
//! dictionaries). Off unless an engine's `spell_check` configuration key names a `.dic` file;
//! then `POST /v1/spell-check` reports the suspected misspellings of a text, or of the USER-role
//! content of chat messages, each with the dictionary's nearest words. The engine never changes a
//! prompt: what a client sends is what the chat template renders and the tokenizer encodes.
//! Whether to apply a suggestion is the client's decision, made where the user is: a composer or
//! harness that shows the list, or asks the model for a context-aware fix. The request log keeps
//! no prompt text, so the route is the only place a client learns what was flagged.
//!
//! # Policy
//!
//! The policy is deliberately narrow, because a false alarm wastes the user's attention and a
//! wrong suggestion can mislead them. A letter run is reported only when it
//!
//! - has at least [`MIN_WORD_LEN`] letters and at most [`MAX_WORD_LEN`] characters,
//! - is lowercase or has one leading capital (acronyms, ALL CAPS and CamelCase are never
//!   reported),
//! - sits between whitespace, prose quotes, brackets or Markdown emphasis and punctuation (runs
//!   glued to `_`, `-` or digits are never reported),
//! - lies outside code and outside any token holding a path, a domain, a file name or a URL (see
//!   [`non_prose_ranges`]),
//! - is not an elision or a name with a one-letter prefix (`O'Brien`, `l'addition`), and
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
//! suggestion searches, shared across every message of the request. A suggestion search costs
//! milliseconds per unknown word, so an unbounded list on a long prompt runs for seconds. When a
//! bound is reached the scan stops and the report says which bound it was. Suggestions are
//! memoized for the duration of one request, so a word that repeats costs one search; nothing is
//! kept between requests.
//!
//! # Ownership
//!
//! A dictionary is immutable and shared: every engine whose word list has the same file name and
//! the same bytes reads one instance, held by the engines that name it and released when the
//! last of them goes. The registry keeps only weak references, so it never owns a dictionary no
//! engine holds. The bytes are host memory of the server process, outside the device and host
//! admission ledgers: a word list is neither a device allocation nor an engine load window.
//!
//! # Encodings
//!
//! The `.aff` `SET` line names the encoding of both files. UTF-8 and Latin-1 are supported, in
//! whatever spelling and case the `SET` line uses; any other declared encoding is refused with a
//! diagnostic that names it, because the bytes cannot be read as the dictionary intends. Without
//! a `SET` line, valid UTF-8 is read as UTF-8 and anything else as Latin-1, the historical
//! default.

use crate::EngError;
use sha2::{Digest, Sha256};
use spellbook::Dictionary;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The shortest letter run reported. Three letters covers the most common English typos (`teh`,
/// `adn`, `hte`) at the cost of flagging short domain terms a dictionary does not know: on
/// technical prose most of the added reports are abbreviations such as `env`, `ctx` or `tok`. A
/// custom `.dic` carrying a deployment's abbreviations removes them.
pub const MIN_WORD_LEN: usize = 3;
/// The longest run reported, in characters. A longer run is an identifier, a hash or a base64
/// blob, not a word, and reporting it would let one issue carry an unbounded amount of text.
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
    /// The position of the message whose content holds the word; `None` for a bare text.
    pub index: Option<usize>,
    /// Byte offset of the run's first byte in the text it was found in.
    pub start: usize,
    /// Byte offset just past the run.
    pub end: usize,
    /// The run as written.
    pub word: String,
    /// The dictionary's nearest words, best first; empty when none is near, when the request's
    /// search budget is spent, or when the caller asked for detection only.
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
    /// The bound that stopped the scan, if one did.
    pub truncation: Option<Truncation>,
    /// The suggestion searches the request paid for.
    pub searches: usize,
}

/// An immutable dictionary, shared by every engine that names the same word list.
#[derive(Debug)]
pub struct SpellChecker {
    dictionary: Dictionary,
    /// The file name of the word list, the identifier a client sees. The directory it sits in is
    /// the operator's business and never leaves the process.
    name: String,
    /// SHA-256 of the `.dic` bytes followed by the `.aff` bytes, so a client can record which
    /// dictionary produced the suggestions it acted on.
    sha256: [u8; 32],
}

impl SpellChecker {
    /// Loads the Hunspell word list at `dic`. The `.aff` rules beside it (same stem) apply when
    /// present; without them the file is a bare word list. An unreadable file, an unsupported
    /// encoding or a malformed dictionary is a load failure that names the file and the reason.
    pub fn load(dic: &Path) -> Result<Self, EngError> {
        let words = std::fs::read(dic).map_err(|error| {
            EngError::Checkpoint(format!(
                "spell check dictionary {} is unreadable: {error}",
                dic.display()
            ))
        })?;
        let affix_path = dic.with_extension("aff");
        let affix = match std::fs::read(&affix_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(error) => {
                return Err(EngError::Checkpoint(format!(
                    "spell check affix file {} is unreadable: {error}",
                    affix_path.display()
                )));
            }
        };
        let encoding = match declared_encoding(&affix)? {
            Some(encoding) => encoding,
            None if std::str::from_utf8(&words).is_ok() && std::str::from_utf8(&affix).is_ok() => {
                Encoding::Utf8
            }
            None => Encoding::Latin1,
        };
        let dictionary = Dictionary::new(
            &decode(&affix, encoding, &affix_path)?,
            &decode(&words, encoding, dic)?,
        )
        .map_err(|error| {
            EngError::Checkpoint(format!(
                "spell check dictionary {} failed to parse: {error}",
                dic.display()
            ))
        })?;
        let mut hasher = Sha256::new();
        hasher.update(&words);
        hasher.update(&affix);
        Ok(Self {
            dictionary,
            name: dic
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            sha256: hasher.finalize().into(),
        })
    }

    /// The file name of the word list this checker loaded.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The identity of the loaded dictionary and affix bytes.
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

/// The shared dictionary for `dic`: the instance this process already holds for the same bytes
/// and file name, or a new one. Loading reads the files; sharing is decided by content.
pub fn shared(dic: &Path) -> Result<Arc<SpellChecker>, EngError> {
    let loaded = Arc::new(SpellChecker::load(dic)?);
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

/// One request's scan: the bounds it is served under, the suggestion budget it has left, the
/// words it already searched, and what it has found so far.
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
    /// True once a bound has stopped the scan; further text is not examined.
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

    /// The nearest words of `candidate`, searched at most once per request per stem. A request
    /// that asked for detection only, or whose budget is spent, gets none; a stem already
    /// searched keeps its result, and each run gets it with its own suffix.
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
    /// True when the dictionary knows the run as written or without its trailing possessive.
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
    /// The possessive suffix to put back on a suggestion, empty when the run has none.
    suffix: &'a str,
}

impl<'a> Candidate<'a> {
    /// The run `word`, between `before` and `after`, when the policy admits it.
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

/// The encodings a dictionary may declare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Utf8,
    Latin1,
}

/// The encoding the `.aff` `SET` line declares, or `None` when it declares none. An encoding
/// this module cannot read is refused here, naming it.
fn declared_encoding(affix: &[u8]) -> Result<Option<Encoding>, EngError> {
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
            _ => Err(EngError::Checkpoint(format!(
                "spell check dictionary declares the unsupported encoding {declared}; \
                 supported encodings are UTF-8 and Latin-1"
            ))),
        };
    }
    Ok(None)
}

/// The bytes as text in `encoding`. A UTF-8 file that is not valid UTF-8 is refused, naming the
/// file and the byte where the first invalid sequence starts.
fn decode(bytes: &[u8], encoding: Encoding, path: &Path) -> Result<String, EngError> {
    match encoding {
        Encoding::Utf8 => std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "spell check file {} is not valid UTF-8 at byte {}: {error}",
                    path.display(),
                    error.valid_up_to()
                ))
            }),
        Encoding::Latin1 => Ok(bytes.iter().map(|byte| *byte as char).collect()),
    }
}

/// The byte ranges of `text` that are never prose: fenced code blocks (three or more backticks),
/// inline code spans (one or two backticks), and whitespace-delimited tokens holding a path, a
/// domain, a file name or a URL: a `.`, `/` or `\` followed by more token text (`name.ext`,
/// `host.tld`, `a/b`, `https://x.y/z`). A sentence-final period is not a separator: `wrold.` is a
/// word, `wrold.rs` is a file. An unclosed fence or span runs to the end of the text, as a
/// renderer would show it. Sorted and non-overlapping.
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
/// Markdown emphasis; the segment after a `.`, `/` or `_` never is.
fn opens(before: Option<char>) -> bool {
    match before {
        None | Some('"') | Some('\'') | Some('(') | Some('[') | Some('“') | Some('‘')
        | Some('*') => true,
        Some(c) => c.is_whitespace(),
    }
}

/// A run may end at the text end, before whitespace, or before closing punctuation, `.` and `,`
/// included: a sentence-final typo is a typo, and so is the stem before a `.` in `name.ext`. Runs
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
    use std::time::Instant;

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
        SpellChecker::load(&write(
            dir.path(),
            "test",
            DIC.as_bytes(),
            Some(AFF.as_bytes()),
        ))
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
        let checker = SpellChecker::load(&write(
            dir.path(),
            "many",
            b"5\nhello\nworld\nthe\nreceive\nwrold\n",
            Some(AFF.as_bytes()),
        ))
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
            SpellChecker::load(&write(dir.path(), "bare", DIC.as_bytes(), None)).expect("load");
        assert_eq!(
            reported(&checker, "hello wrold"),
            vec![(6, "wrold", vec!["world".to_string()])]
        );
    }

    #[test]
    fn a_missing_or_malformed_dictionary_is_a_load_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = SpellChecker::load(&dir.path().join("absent.dic"));
        assert!(
            matches!(missing, Err(EngError::Checkpoint(_))),
            "{missing:?}"
        );
        std::fs::write(dir.path().join("bad.dic"), "not a count\nhello\n").expect("write dic");
        assert!(SpellChecker::load(&dir.path().join("bad.dic")).is_err());
    }

    /// The identity a client sees is the file name and the digest of the bytes that were read.
    #[test]
    fn the_name_is_the_file_name_and_the_digest_covers_the_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(dir.path(), "test", DIC.as_bytes(), Some(AFF.as_bytes()));
        let checker = SpellChecker::load(&path).expect("load");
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
        let checker = SpellChecker::load(&path).expect("load Latin-1");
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
        let error = SpellChecker::load(&refused).expect_err("an unreadable encoding");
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
        let error = SpellChecker::load(&invalid).expect_err("invalid UTF-8");
        assert!(
            format!("{error:?}").contains("not valid UTF-8"),
            "{error:?}"
        );

        // Without a `SET` line, bytes that are not UTF-8 are read as Latin-1.
        let undeclared = write(dir.path(), "undeclared", latin1, None);
        assert!(SpellChecker::load(&undeclared).is_ok());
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

        let a = shared(&first).expect("load");
        let b = shared(&first).expect("load again");
        assert!(Arc::ptr_eq(&a, &b), "the same word list is one instance");
        // A copy under another name is another identity, because the name is what a client sees.
        let c = shared(&renamed).expect("load the copy");
        assert!(!Arc::ptr_eq(&a, &c));
        let d = shared(&other).expect("load other bytes");
        assert!(!Arc::ptr_eq(&a, &d));
        assert_eq!(a.name(), "one.dic");
        assert_eq!(c.name(), "one-copy.dic");
        assert_eq!(d.name(), "two.dic");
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
        let checker = SpellChecker::load(path).expect("load en_US");
        println!("en_US load {:?}", started.elapsed());
        assert_eq!(checker.name(), "en_US.dic");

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
