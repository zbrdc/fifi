//! Spell checking of prompt text, backed by `spellbook` (Hunspell `.aff`/`.dic`
//! dictionaries). Off unless an engine's `spell_check` config key names a `.dic`
//! file; then `POST /v1/spell-check` reports the suspected misspellings of a
//! text, or of the USER-role content of chat messages, each with the
//! dictionary's nearest words. The engine never changes a prompt: what a client
//! sends is what the chat template renders and the tokenizer encodes. Whether
//! to apply a suggestion is the client's decision, made where the user is: a
//! composer or harness that shows the list, or asks the model for a
//! context-aware fix. The request log keeps no prompt text, so the route is
//! the only place a client learns what was flagged.
//!
//! The policy is deliberately narrow, because a false alarm wastes the user's
//! attention and a wrong suggestion can mislead them. A letter run is reported
//! only when it has at least `MIN_WORD_LEN` letters, is lowercase or has one
//! leading capital (acronyms and CamelCase are never reported), sits between
//! whitespace or prose quotes and punctuation (runs glued to `_`, `-` or
//! digits are never reported), lies outside code and outside any token that
//! holds a path, a domain, a file name or a URL (see [`non_prose_ranges`]),
//! and is unknown to the dictionary. Suggestions
//! are the suggester's nearest words, at most `MAX_SUGGESTIONS`, without ngram
//! similarity (slow and far from the word) and without a candidate that splits
//! the run in two on a space or a hyphen; a reported run may have no
//! suggestion at all: every issue past the first `MAX_SUGGESTED`, and every
//! issue of a caller that asks for detection only (a lookup per word; a
//! suggestion search costs about 15 ms per unknown word on en_US). A dictionary
//! cannot tell a typo from a domain term it does not know: with en_US, `numpy`
//! is reported next to `lumpy` and `nicht` next to `niche`. Use a dictionary
//! that matches the prompt's language and add domain terms to a custom `.dic`.

use crate::EngError;
use sha2::{Digest, Sha256};
use spellbook::Dictionary;
use std::path::{Path, PathBuf};

const MIN_WORD_LEN: usize = 4;
const MAX_SUGGESTIONS: usize = 3;
/// Issues per request that get a suggestion search; the rest are reported
/// with none. Measured on en_US, a search costs about 15 ms per unknown word,
/// so an unbounded list on a long prompt runs for seconds.
const MAX_SUGGESTED: usize = 32;

/// One suspected misspelling: a letter run the dictionary does not know.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SpellingIssue {
    /// Byte offset of the run's first byte in the text it was found in.
    pub start: usize,
    /// Byte offset just past the run.
    pub end: usize,
    /// The run as written.
    pub word: String,
    /// The dictionary's nearest words, best first; empty when none is near.
    pub suggestions: Vec<String>,
}

#[derive(Debug)]
pub struct SpellChecker {
    dictionary: Dictionary,
    path: PathBuf,
    /// SHA-256 of the `.dic` bytes followed by the `.aff` bytes, so a client
    /// can record which dictionary produced the suggestions it acted on.
    sha256: [u8; 32],
}

impl SpellChecker {
    /// Loads the Hunspell word list at `dic`. The `.aff` rules beside it
    /// (same stem) apply when present; without them the file is a bare word
    /// list. An unreadable or malformed dictionary is a load failure.
    pub fn load(dic: &Path) -> Result<Self, EngError> {
        let words = std::fs::read_to_string(dic).map_err(|error| {
            EngError::Checkpoint(format!(
                "spell check dictionary {} is unreadable: {error}",
                dic.display()
            ))
        })?;
        let affix_path = dic.with_extension("aff");
        let affix = match std::fs::read_to_string(&affix_path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(error) => {
                return Err(EngError::Checkpoint(format!(
                    "spell check affix file {} is unreadable: {error}",
                    affix_path.display()
                )));
            }
        };
        let dictionary = Dictionary::new(&affix, &words).map_err(|error| {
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
            path: dic.to_path_buf(),
            sha256: hasher.finalize().into(),
        })
    }

    /// The word list the checker loaded, as the engine's `spell_check` key named it.
    pub fn dictionary(&self) -> &Path {
        &self.path
    }

    /// The identity of the loaded dictionary and affix bytes.
    pub fn dictionary_sha256(&self) -> [u8; 32] {
        self.sha256
    }

    /// The suspected misspellings of `text`, in text order, under the policy
    /// above. The text is read, never changed. With `with_suggestions`, the
    /// first `MAX_SUGGESTED` issues carry the dictionary's nearest words; the
    /// rest, and every issue without it, carry none. Detection alone is a
    /// dictionary lookup per word; the suggestion search is the cost.
    pub fn issues(&self, text: &str, with_suggestions: bool) -> Vec<SpellingIssue> {
        let excluded = non_prose_ranges(text);
        let mut skip = excluded.iter().peekable();
        let mut suggestions = Vec::new();
        let mut issues = Vec::new();
        let mut suggested = 0;
        for (start, word, before, after) in letter_runs(text) {
            // Runs arrive in order and so do the merged ranges: step past the
            // ones that end before this run, then test the first that may hold it.
            while skip.next_if(|&&(_, to)| to <= start).is_some() {}
            if skip.peek().is_some_and(|&&(from, _)| from <= start) {
                continue;
            }
            if word.chars().count() < MIN_WORD_LEN
                || !opens(before)
                || !closes(after)
                || word.chars().skip(1).any(char::is_uppercase)
                || self.dictionary.check(word)
            {
                continue;
            }
            suggestions.clear();
            if with_suggestions && suggested < MAX_SUGGESTED {
                suggested += 1;
                self.dictionary
                    .suggester()
                    .with_ngram_suggestions(false)
                    .suggest(word, &mut suggestions);
                suggestions.retain(|s| s != word && !s.contains([' ', '-']));
                suggestions.truncate(MAX_SUGGESTIONS);
            }
            issues.push(SpellingIssue {
                start,
                end: start + word.len(),
                word: word.to_string(),
                suggestions: suggestions.clone(),
            });
        }
        issues
    }
}

/// The byte ranges of `text` that are never prose: fenced code blocks
/// (three or more backticks), inline code spans (one or two backticks), and
/// whitespace-delimited tokens holding a path, a domain, a file name or a
/// URL: a `.`, `/` or `\` followed by more token text (`name.ext`,
/// `host.tld`, `a/b`, `https://x.y/z`). A sentence-final period is not a
/// separator: `wrold.` is a word, `wrold.rs` is a file. An unclosed fence or
/// span runs to the end of the text, as a renderer would show it. Sorted and
/// non-overlapping.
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

/// Every maximal letter run of `text` with its byte offset and the
/// characters before and after it (`None` at either end).
fn letter_runs(text: &str) -> impl Iterator<Item = (usize, &str, Option<char>, Option<char>)> {
    let mut run: Option<(usize, Option<char>)> = None;
    let mut before = None;
    let mut chars = text.char_indices();
    std::iter::from_fn(move || {
        for (index, ch) in chars.by_ref() {
            if ch.is_alphabetic() {
                if run.is_none() {
                    run = Some((index, before));
                }
            } else if let Some((start, preceded_by)) = run.take() {
                before = Some(ch);
                return Some((start, &text[start..index], preceded_by, Some(ch)));
            }
            before = Some(ch);
        }
        run.take()
            .map(|(start, preceded_by)| (start, &text[start..], preceded_by, None))
    })
}

/// A run may start at the text start, after whitespace, or after an
/// opening quote or bracket; the segment after a `.`, `/` or `_` never is.
fn opens(before: Option<char>) -> bool {
    match before {
        None | Some('"') | Some('\'') | Some('(') | Some('[') | Some('“') | Some('‘') => true,
        Some(c) => c.is_whitespace(),
    }
}

/// A run may end at the text end, before whitespace, or before closing
/// punctuation, `.` and `,` included: a sentence-final typo is a typo, and
/// so is the stem before a `.` in `name.ext`. Runs glued to `_`, `-` or a
/// digit are parts of identifiers and paths, not words.
fn closes(after: Option<char>) -> bool {
    match after {
        None | Some('.') | Some(',') | Some(';') | Some(':') | Some('!') | Some('?')
        | Some('"') | Some('\'') | Some(')') | Some(']') | Some('”') | Some('’') | Some('…') => {
            true
        }
        Some(c) => c.is_whitespace(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AFF: &str = "SET ISO8859-1\nTRY esianrtolcdugmphbyfvkwzESIANRTOLCDUGMPHBYFVKWZ'\n";
    const DIC: &str = "5\nhello\nworld\nthe\nreceive\nKubernetes\n";

    fn checker() -> SpellChecker {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("test.dic"), DIC).expect("write dic");
        std::fs::write(dir.path().join("test.aff"), AFF).expect("write aff");
        SpellChecker::load(&dir.path().join("test.dic")).expect("load")
    }

    fn reported<'a>(checker: &SpellChecker, text: &'a str) -> Vec<(usize, &'a str, Vec<String>)> {
        checker
            .issues(text, true)
            .into_iter()
            .map(|issue| {
                let run = &text[issue.start..issue.end];
                assert_eq!(run, issue.word, "the offsets bound the reported run");
                (issue.start, run, issue.suggestions)
            })
            .collect()
    }

    /// Every guard below uses a typo the dictionary WOULD flag in plain
    /// prose, so the policy (not a missing candidate) is what keeps it out.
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
            checker.issues("hello, world", true),
            vec![],
            "known words stay quiet"
        );
        assert_eq!(
            checker.issues("(wrold)", true)[0].suggestions,
            vec!["world"]
        );
    }

    #[test]
    fn the_policy_leaves_everything_but_prose_words_alone() {
        let checker = checker();
        for quiet in [
            "teh",             // shorter than MIN_WORD_LEN
            "WROLD and GPU",   // acronyms
            "WRold hello",     // CamelCase
            "kUberntes",       // CamelCase, unknown too
            "recieve_var = 1", // identifier suffix
            "_recieve",        // identifier prefix
            "recieve-again",   // hyphenated compound
            "x-recieve",       // hyphen prefix
            "recieve4",        // digit-adjacent
            "4recieve",        // digit-adjacent
            "hello.wrold",     // the segment after a `.` is a path part
        ] {
            assert!(
                checker.issues(quiet, true).is_empty(),
                "{quiet:?} must stay quiet"
            );
        }
        // A sentence-final period is prose; a file, domain or path token is not
        // (the next test).
        assert_eq!(
            reported(&checker, "wrold."),
            vec![(0, "wrold", vec!["world".to_string()])]
        );
        assert_eq!(
            reported(&checker, "(wrold.)"),
            vec![(1, "wrold", vec!["world".to_string()])]
        );
    }

    /// Code, file names, domains, URLs and paths are never reported, while
    /// quoted prose still is: every `recieve`/`wrold` below would be
    /// reported in plain prose.
    #[test]
    fn code_files_domains_urls_and_paths_are_never_reported() {
        let checker = checker();
        for quiet in [
            "wrold.rs",
            "recieve.info",
            "https://recieve.example.com/wrold?q=1",
            "www.recieve.org",
            "etc/recieve/wrold.conf",
            "run `recieve --wrold` now",
            "```rust\nlet wrold = recieve();\n```\n",
            "```\nfix wrold here\n~~~ not a fence\n```",
            "the ```fence keeps wrold and recieve hello",
            "```a``` ```b``` the `c` and `d` and ``e`f``",
            "recieve_var = 1",
            "recieve-again",
            "C:\\Users\\recieve\\wrold.txt",
        ] {
            assert!(
                checker.issues(quiet, true).is_empty(),
                "{quiet:?} must stay quiet"
            );
        }
        // Prose before and after a fenced block is still prose.
        assert_eq!(
            reported(
                &checker,
                "I recieve.\n```\nlet wrold = 1;\n```\nThe wrold hello."
            ),
            vec![
                (2, "recieve", vec!["receive".to_string()]),
                (38, "wrold", vec!["world".to_string()]),
            ]
        );
        // A quoted word is prose in quotes: reported, with the quotes kept
        // out of the range.
        assert_eq!(
            reported(&checker, "hello 'wrold' and the \"recieve\""),
            vec![
                (7, "wrold", vec!["world".to_string()]),
                (23, "recieve", vec!["receive".to_string()]),
            ]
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
        // spellbook offers `helloworld -> hello world` and `hello-world` on its
        // own; a split is never a suggestion, so the run is reported with nothing.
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
            vec![(0, "helloworld", vec![])]
        );
    }

    #[test]
    fn suggestions_flow_and_stay_bounded() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("many.dic"),
            "5\nhello\nworld\nthe\nreceive\nwrold\n",
        )
        .expect("write dic");
        std::fs::write(dir.path().join("many.aff"), AFF).expect("write aff");
        // `wrold` is a word here, so `wrolds` (unknown) has several one-edit neighbours.
        let checker = SpellChecker::load(&dir.path().join("many.dic")).expect("load");
        let issues = checker.issues("wrolds", true);
        assert_eq!(issues.len(), 1);
        assert!(
            !issues[0].suggestions.is_empty() && issues[0].suggestions.len() <= MAX_SUGGESTIONS,
            "{issues:?}"
        );
    }

    /// Detection is a lookup per word; the suggestion search is the cost, so
    /// only the first `MAX_SUGGESTED` issues carry suggestions, and a caller
    /// that asks for none gets the same issues with empty lists.
    #[test]
    fn only_the_first_max_suggested_issues_carry_suggestions() {
        let checker = checker();
        let text = "wrold ".repeat(MAX_SUGGESTED + 8);
        let issues = checker.issues(&text, true);
        assert_eq!(issues.len(), MAX_SUGGESTED + 8);
        assert_eq!(
            issues[MAX_SUGGESTED - 1].suggestions,
            vec!["world".to_string()]
        );
        assert_eq!(issues[MAX_SUGGESTED].suggestions, Vec::<String>::new());
        let detected = checker.issues(&text, false);
        assert_eq!(
            detected.len(),
            issues.len(),
            "detection alone finds every word"
        );
        assert!(
            detected.iter().all(|issue| issue.suggestions.is_empty()),
            "no suggestion search was run"
        );
        assert_eq!(
            detected[0].start, issues[0].start,
            "the detection-only report is otherwise the same"
        );
    }

    #[test]
    fn a_word_list_without_affix_rules_loads_and_checks() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("bare.dic"), DIC).expect("write dic");
        let checker = SpellChecker::load(&dir.path().join("bare.dic")).expect("load");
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
}
