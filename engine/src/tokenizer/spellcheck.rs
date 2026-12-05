//! Spell checking of prompt text before tokenization, backed by `spellbook`
//! (Hunspell `.aff`/`.dic` dictionaries). Off unless an engine's
//! `spell_check` config key names a `.dic` file; then the USER-role content
//! of every prompt and every raw `/v1/completions` prompt is corrected
//! before the chat template renders it. System, developer, assistant and
//! tool content is never touched.
//!
//! The policy is deliberately narrow, because a wrong guess rewrites what
//! the user wrote. A letter run is corrected only when it has at least
//! `MIN_WORD_LEN` letters, is lowercase or has one leading capital
//! (acronyms and CamelCase are never touched), sits between whitespace or
//! prose quotes and punctuation (runs glued to `_`, `-`, `/` or digits are
//! never touched), is unknown to the dictionary, and the suggester's first
//! edit-distance candidate replaces it; a candidate that splits the run
//! into two words is refused. Ngram similarity is off: it is slow and
//! guesses far from the word. This still replaces ANY unknown such word
//! that has a one-edit neighbour in the dictionary (`numpy` -> `lumpy`,
//! `async` -> `sync` with en_US), including the stem before a `.` in
//! `name.ext`: use a dictionary that matches the prompt's language and add
//! domain terms to a custom `.dic`.
//!
//! shortcut: every message is re-scanned on every request and the first
//! suggestion is taken with no edit-distance cap, upgrade to a per-word
//! cache or a distance cap if a long-context deployment turns this on and
//! the scan shows up in TTFT or in corrections it did not want.

use super::{PromptMessage, Role};
use crate::EngError;
use spellbook::Dictionary;
use std::borrow::Cow;
use std::path::Path;

const MIN_WORD_LEN: usize = 4;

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

    /// The messages with their user-role content corrected, and the number
    /// of words replaced. The borrowed input when nothing changes.
    pub fn correct_messages<'a>(
        &self,
        msgs: &'a [PromptMessage],
    ) -> (Cow<'a, [PromptMessage]>, usize) {
        let mut out: Option<Vec<PromptMessage>> = None;
        let mut replaced = 0;
        for (index, message) in msgs.iter().enumerate() {
            if !matches!(message.role, Role::User) {
                continue;
            }
            let Some(content) = message.content.as_deref() else {
                continue;
            };
            let (corrected, count) = self.correct_text(content);
            let Cow::Owned(corrected) = corrected else {
                continue;
            };
            out.get_or_insert_with(|| msgs.to_vec())[index].content = Some(corrected);
            replaced += count;
        }
        match out {
            Some(out) => (Cow::Owned(out), replaced),
            None => (Cow::Borrowed(msgs), 0),
        }
    }

    /// The text with misspelled words corrected, and the number of words
    /// replaced. The borrowed input when nothing changes.
    pub fn correct_text<'a>(&self, text: &'a str) -> (Cow<'a, str>, usize) {
        let mut suggestions = Vec::new();
        let mut out: Option<String> = None;
        let mut copied = 0;
        let mut replaced = 0;
        for (start, word, before, after) in letter_runs(text) {
            let Some(fixed) = self.correction(word, before, after, &mut suggestions) else {
                continue;
            };
            let out = out.get_or_insert_with(|| String::with_capacity(text.len()));
            out.push_str(&text[copied..start]);
            out.push_str(&fixed);
            copied = start + word.len();
            replaced += 1;
        }
        match out {
            Some(mut out) => {
                out.push_str(&text[copied..]);
                (Cow::Owned(out), replaced)
            }
            None => (Cow::Borrowed(text), 0),
        }
    }

    /// The replacement for one letter run, or `None` when the policy
    /// leaves it alone.
    fn correction(
        &self,
        word: &str,
        before: Option<char>,
        after: Option<char>,
        suggestions: &mut Vec<String>,
    ) -> Option<String> {
        if word.chars().count() < MIN_WORD_LEN
            || !opens(before)
            || !closes(after)
            || word.chars().skip(1).any(char::is_uppercase)
            || self.dictionary.check(word)
        {
            return None;
        }
        self.dictionary
            .suggester()
            .with_ngram_suggestions(false)
            .suggest(word, suggestions);
        let first = suggestions.first()?;
        (first != word && !first.contains(' ')).then(|| first.clone())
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

    fn fixed(checker: &SpellChecker, text: &str) -> String {
        checker.correct_text(text).0.into_owned()
    }

    /// Every guard below uses a typo the dictionary WOULD correct in plain
    /// prose, so the policy (not a missing candidate) is what protects it.
    #[test]
    fn a_misspelled_prose_word_takes_the_first_suggestion_in_its_casing() {
        let checker = checker();
        assert_eq!(fixed(&checker, "I recieve it"), "I receive it");
        assert_eq!(fixed(&checker, "Recieve it"), "Receive it");
        assert_eq!(fixed(&checker, "hello wrold."), "hello world.");
        assert_eq!(fixed(&checker, "(wrold)"), "(world)");
        assert_eq!(
            fixed(&checker, "\u{201c}wrold\u{201d}"),
            "\u{201c}world\u{201d}"
        );
        assert_eq!(fixed(&checker, "wrold's"), "world's");
        assert_eq!(fixed(&checker, "recieve.info"), "receive.info");
        // The stem before a `.` is a candidate; the segment after it is not.
        assert_eq!(fixed(&checker, "wrold.rs"), "world.rs");
        assert_eq!(fixed(&checker, "info.wrold"), "info.wrold");
        assert_eq!(
            fixed(&checker, "hello, world"),
            "hello, world",
            "known words stay"
        );
        let (corrected, count) = checker.correct_text("hello wrold again");
        assert_eq!((&*corrected, count), ("hello world again", 1));
        let (untouched, count) = checker.correct_text("hello world");
        assert!(
            matches!(untouched, Cow::Borrowed(_)),
            "nothing to do borrows"
        );
        assert_eq!(count, 0);
    }

    #[test]
    fn the_policy_leaves_everything_but_prose_words_alone() {
        let checker = checker();
        for untouched in [
            "teh",             // shorter than MIN_WORD_LEN
            "WROLD and GPU",   // acronyms
            "WRold node",      // CamelCase
            "kUberntes",       // CamelCase, unknown too
            "recieve_var = 1", // identifier suffix
            "_recieve",        // identifier prefix
            "recieve-again",   // hyphenated compound
            "x-recieve",       // hyphen prefix
            "recieve4",        // digit-adjacent
            "4recieve",        // digit-adjacent
            "kuberntes",       // unknown with no near candidate stays
        ] {
            let (corrected, count) = checker.correct_text(untouched);
            assert_eq!(corrected, untouched, "{untouched:?} must stay as written");
            assert_eq!(count, 0, "{untouched:?}");
        }
    }

    #[test]
    fn a_suggestion_that_splits_the_word_in_two_is_refused() {
        let checker = checker();
        // spellbook offers the split on its own; the policy is what refuses it.
        let mut offered = Vec::new();
        checker
            .dictionary
            .suggester()
            .with_ngram_suggestions(false)
            .suggest("helloworld", &mut offered);
        assert!(
            offered.iter().any(|s| s.contains(' ')),
            "spellbook offers a two-word split: {offered:?}"
        );
        assert_eq!(fixed(&checker, "helloworld"), "helloworld");
    }

    #[test]
    fn only_user_content_is_corrected_and_only_when_needed() {
        let checker = checker();
        let message = |role: Role, content: &str| PromptMessage {
            role,
            content: Some(content.to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        };
        let msgs = vec![
            message(Role::System, "You are helpful. recieve"),
            message(Role::Assistant, "recieve"),
            message(Role::User, "please recieve this"),
        ];
        let (corrected, count) = checker.correct_messages(&msgs);
        assert_eq!(count, 1);
        assert_eq!(
            corrected[0].content.as_deref(),
            Some("You are helpful. recieve")
        );
        assert_eq!(corrected[1].content.as_deref(), Some("recieve"));
        assert_eq!(corrected[2].content.as_deref(), Some("please receive this"));
        let (untouched, count) = checker.correct_messages(&msgs[..2]);
        assert!(
            matches!(untouched, Cow::Borrowed(_)),
            "nothing to do borrows"
        );
        assert_eq!(count, 0);
    }

    #[test]
    fn a_word_list_without_affix_rules_loads_and_checks() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("bare.dic"), DIC).expect("write dic");
        let checker = SpellChecker::load(&dir.path().join("bare.dic")).expect("load");
        assert_eq!(fixed(&checker, "hello wrold"), "hello world");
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
