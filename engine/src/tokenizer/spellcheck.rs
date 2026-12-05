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
//! whitespace or prose quotes and punctuation (runs glued to `_`, `-`, `/` or
//! digits are never reported), and is unknown to the dictionary. Suggestions
//! are the suggester's nearest words, at most `MAX_SUGGESTIONS`, without ngram
//! similarity (slow and far from the word) and without a candidate that splits
//! the run in two on a space or a hyphen; a reported run may have no
//! suggestion at all. A dictionary
//! cannot tell a typo from a domain term it does not know: with en_US, `numpy`
//! is reported next to `lumpy` and `nicht` next to `niche`. Use a dictionary
//! that matches the prompt's language and add domain terms to a custom `.dic`.

use crate::EngError;
use spellbook::Dictionary;
use std::path::Path;

const MIN_WORD_LEN: usize = 4;
const MAX_SUGGESTIONS: usize = 3;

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
        Ok(Self { dictionary })
    }

    /// The suspected misspellings of `text`, in text order, under the policy
    /// above. The text is read, never changed.
    pub fn issues(&self, text: &str) -> Vec<SpellingIssue> {
        let mut suggestions = Vec::new();
        let mut issues = Vec::new();
        for (start, word, before, after) in letter_runs(text) {
            if word.chars().count() < MIN_WORD_LEN
                || !opens(before)
                || !closes(after)
                || word.chars().skip(1).any(char::is_uppercase)
                || self.dictionary.check(word)
            {
                continue;
            }
            self.dictionary
                .suggester()
                .with_ngram_suggestions(false)
                .suggest(word, &mut suggestions);
            suggestions.retain(|s| s != word && !s.contains([' ', '-']));
            suggestions.truncate(MAX_SUGGESTIONS);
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
            .issues(text)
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
            checker.issues("hello, world"),
            vec![],
            "known words stay quiet"
        );
        assert_eq!(checker.issues("(wrold)")[0].suggestions, vec!["world"]);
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
                checker.issues(quiet).is_empty(),
                "{quiet:?} must stay quiet"
            );
        }
        // The stem before a `.` is a word; the segment after it is not.
        assert_eq!(
            reported(&checker, "wrold.rs"),
            vec![(0, "wrold", vec!["world".to_string()])]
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
        let issues = checker.issues("wrolds");
        assert_eq!(issues.len(), 1);
        assert!(
            !issues[0].suggestions.is_empty() && issues[0].suggestions.len() <= MAX_SUGGESTIONS,
            "{issues:?}"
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
