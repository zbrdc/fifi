# Spell-check word lists

Word lists the server layers onto a Hunspell dictionary, so that correctly spelled technical
names are not reported as misspellings. A language dictionary cannot tell a typo from a name it
does not know: with `en_US`, `fifi`, `gguf` and `prefill` are reported beside `recieve`.

## Files

| File | Holds | A new line belongs when |
| --- | --- | --- |
| `inference.dic` | Model families, serving engines and runtimes, model and quantization formats, and the vocabulary of inference (`prefill`, `logits`, `tokenizer`). | A user of this engine writes the word when talking about models and serving. |
| `file-extensions.dic` | File extensions and dotfile names written without the dot (`json`, `yaml`, `gitignore`). | The word is an extension or a dotfile name as written without its dot. |
| `computing.dic` | Computing vocabulary, abbreviations, tools and platforms outside inference (`env`, `ctx`, `cuda`, `worktree`). | It is a computing term that the `en_US` dictionary does not know. |

## Configure

`spell_check` names the dictionary. With `spell_check` set, an entry that omits
`spell_check_terms` gets the three lists below: the binary embeds them, so a server installed
outside a checkout knows `fifi`, `gguf`, `prefill`, `json` and `yaml` with no file to find.
`"spell_check_terms": []` loads the dictionary alone, and a non-empty list loads those files
instead of the shipped ones:

```json
"spell_check": "/usr/share/hunspell/en_US.dic",
"spell_check_terms": ["dictionaries/inference.dic"]
```

Paths resolve like every other configured path, from the working directory the server starts
in. A word list that cannot be read, or that holds a line that is not a term, turns the spell
check off for that engine: the path is on stderr, and `GET /v1/system` shows `spell_check` as
`off: <reason>` with the file name and the line. Inference never stops over a word list.

## Format

- One term per line: lowercase letters (ASCII in these files; the loader accepts any lowercase
  letters, since the policy reports them too), 3 to 64 characters, sorted, with no comments and
  no blank lines.
- Write a term in lowercase. A lowercase term also covers the capitalized form (`Fifi`). A word
  with any other capital letter is never reported, so `PyTorch` needs no line.
- A term carries no flags after a slash. Flag letters mean different things to different
  dictionaries, and the loader refuses such a line. A term carries no inflection, so a plural or
  a verb form that occurs in prose gets its own line (`logits`, `prefills`).
- A term is one run of letters. A digit, a dot, a hyphen, an underscore or a slash ends the run
  or makes it an identifier, and the policy never reports such a run: `exl3`, `.gguf`, `top-k`,
  `my_var` and `model.gguf` need no line.

## What stays out

- Misspellings and variant spellings. A misspelling in a word list hides real typos, and a
  British spelling belongs to an `en_GB` dictionary, not here.
- General English the dictionary lacks (`roadmap`, `enablement`): the language dictionary is the
  place to extend.
- Internal names: work-item codes, host names, and component names that are plain English.

## Checking

The unit tests of `engine/src/text/spellcheck.rs` read these files: every line follows the
format, no term is in two files, the embedded copies equal these files, a sample from each
file is accepted, and a list of common misspellings stays reported. A holdout
(`engine/src/text/testdata/spellcheck_holdout.txt`: technical prose, ordinary English,
programming discussion, and deliberately misspelled technical and English words) must report
nothing on the correct prose and everything on the misspellings. To see what the spell check reports on a text, send the text to
`POST /v1/spell-check` with `"suggestions": false`.
