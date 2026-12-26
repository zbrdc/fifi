//! Official Tekken v15 assets converted into the shared HF tokenizer bundle.
//!
//! `tekken.json` is authoritative. The adapter converts its canonical byte BPE
//! vocabulary, special-token table, and pattern into the standard `tokenizer.json`
//! representation consumed by the shared `tokenizers` implementation. It never
//! runs its own BPE loop for serving.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::Value;

use super::{Tokenizer, TokenizerBundle, TokenizerParts, protocol::ChatProtocol};
use crate::{EngError, checkpoint_json::UniqueValue};

const TEKKEN_JSON_MAX_BYTES: u64 = 64 << 20;

/// The GGUF `tokenizer.ggml.pre` name the official Tekken v15 pattern corresponds to.
pub(crate) const GGUF_PRE: &str = "tekken-num3";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialMode<'a> {
    /// Recognize every declared special token in the input.
    All,
    /// Recognize only these declared special tokens. Reject all others.
    Allowed(&'a [&'a str]),
    /// Treat special-token spelling as ordinary text.
    None,
    /// Reject every declared special-token spelling in the input.
    Disallowed,
}

#[derive(Debug)]
pub struct TekkenTokenizer {
    pattern: String,
    vocab_size: u32,
    special_count: u32,
    special: BTreeMap<String, u32>,
    /// Token texts in id order, used only to compare a GGUF's embedded metadata with the
    /// official asset. The shared HF tokenizer remains the encoding engine.
    expected_tokens: Vec<String>,
    /// Derived byte-BPE merges, used only for the same compatibility comparison.
    expected_merges: Vec<String>,
    reasoning_default: String,
    reasoning_values: BTreeSet<String>,
    tokenizer_json: Vec<u8>,
    tokenizer_config_json: Vec<u8>,
    generation_config_json: Vec<u8>,
}

impl TekkenTokenizer {
    /// Parses and validates the pinned Tekken v15 document and builds the
    /// standard HF tokenizer JSON bytes from it.
    pub fn from_json(bytes: &[u8]) -> Result<Self, EngError> {
        let root = serde_json::from_slice::<UniqueValue>(bytes)
            .map_err(|e| bad(format!("Tekken JSON: {e}")))?
            .0;
        let config = object(root.get("config"), "config")?;
        let version = string(config.get("version"), "config.version")?;
        if version != "v15" {
            return Err(bad(format!(
                "unsupported Tekken version {version:?}; expected v15"
            )));
        }
        let pattern = string(config.get("pattern"), "config.pattern")?.to_owned();
        let declared = integer(config.get("num_vocab_tokens"), "config.num_vocab_tokens")?;
        let default_vocab = integer(
            config.get("default_vocab_size"),
            "config.default_vocab_size",
        )?;
        let default_special = integer(
            config.get("default_num_special_tokens"),
            "config.default_num_special_tokens",
        )?;
        if declared != default_vocab {
            return Err(bad("Tekken num_vocab_tokens and default_vocab_size differ"));
        }
        let vocab = parse_tekken_vocab(&root)?;
        let special = parse_tekken_special_tokens(&root, declared)?;
        let regular_count = u64::try_from(vocab.tokens.len())
            .map_err(|_| bad("Tekken regular vocabulary exceeds u64"))?;
        let special_count = u64::try_from(special.raw_count)
            .map_err(|_| bad("Tekken special vocabulary exceeds u64"))?;
        if regular_count.checked_add(special_count) != Some(declared)
            || special_count != default_special
        {
            return Err(bad(format!(
                "Tekken vocabulary counts do not match declared {declared} tokens"
            )));
        }
        if regular_count > u32::MAX as u64 || declared > u32::MAX as u64 {
            return Err(bad("Tekken vocabulary exceeds u32 token IDs"));
        }
        let special_count_u32 =
            u32::try_from(special_count).map_err(|_| bad("special vocabulary exceeds u32"))?;
        let token_count =
            usize::try_from(declared).map_err(|_| bad("Tekken vocabulary exceeds host limits"))?;
        let mut expected_tokens = vec![String::new(); token_count];
        for (id, text) in &special.by_id {
            expected_tokens[*id as usize] = text.clone();
        }
        let (reasoning_default, reasoning_values) = parse_tekken_reasoning(&root)?;
        if vocab.tokens.len() < 256
            || !(0..256).all(|byte| {
                vocab
                    .tokens
                    .get(byte)
                    .is_some_and(|token| token.as_slice() == [byte as u8])
            })
        {
            return Err(bad(
                "Tekken regular vocabulary must start with the 256 single-byte tokens",
            ));
        }
        let artifacts = build_tekken_hf_artifacts(
            &pattern,
            &vocab,
            &special,
            special_count_u32,
            &mut expected_tokens,
        )?;
        Ok(Self {
            pattern,
            vocab_size: u32::try_from(declared)
                .map_err(|_| bad("Tekken vocabulary exceeds u32"))?,
            special_count: special_count_u32,
            special: special.by_text,
            expected_tokens,
            expected_merges: artifacts.expected_merges,
            reasoning_default,
            reasoning_values,
            tokenizer_json: artifacts.tokenizer_json,
            tokenizer_config_json: artifacts.tokenizer_config_json,
            generation_config_json: artifacts.generation_config_json,
        })
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }
    pub fn pattern(&self) -> &str {
        &self.pattern
    }
    pub fn reasoning_default(&self) -> &str {
        &self.reasoning_default
    }
    pub fn supports_reasoning_effort(&self, effort: &str) -> bool {
        self.reasoning_values.contains(effort)
    }
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special.get(text).copied()
    }
    pub fn special_count(&self) -> u32 {
        self.special_count
    }
    pub(crate) fn expected_tokens(&self) -> &[String] {
        &self.expected_tokens
    }
    pub(crate) fn expected_merges(&self) -> &[String] {
        &self.expected_merges
    }

    /// The shared HF tokenizer parsed from the generated standard JSON.
    pub fn tokenizer(&self) -> Result<Tokenizer, EngError> {
        Tokenizer::from_bytes(&self.tokenizer_json)
    }

    /// The four tokenizer files' bytes for `template`.
    pub fn parts(&self, template: &str) -> TokenizerParts {
        TokenizerParts {
            tokenizer_json: self.tokenizer_json.clone(),
            tokenizer_config_json: self.tokenizer_config_json.clone(),
            chat_template: template.as_bytes().to_vec(),
            generation_config_json: Some(self.generation_config_json.clone()),
        }
    }

    /// Encodes through the shared HF tokenizer. Special-token policy is applied
    /// at the adapter boundary. The BPE itself stays in `tokenizers`.
    pub fn encode(&self, text: &str, special_mode: SpecialMode<'_>) -> Result<Vec<u32>, EngError> {
        let tokenizer = self.tokenizer()?;
        let mut allowed: BTreeSet<&str> = BTreeSet::new();
        match special_mode {
            SpecialMode::All => return tokenizer.encode(text),
            SpecialMode::Allowed(tokens) => {
                for token in tokens {
                    if !self.special.contains_key(*token) {
                        return Err(EngError::BadRequest(format!(
                            "NemoChonk Tekken: unknown allowed special token {token:?}"
                        )));
                    }
                    allowed.insert(*token);
                }
            }
            SpecialMode::None | SpecialMode::Disallowed => {}
        }
        let reject_unlisted = matches!(
            special_mode,
            SpecialMode::Disallowed | SpecialMode::Allowed(_)
        );
        if reject_unlisted
            && let Some(token) = self
                .special
                .keys()
                .find(|token| text.contains(token.as_str()) && !allowed.contains(token.as_str()))
        {
            return Err(EngError::BadRequest(format!(
                "NemoChonk Tekken: disallowed special token {token:?}"
            )));
        }
        if matches!(special_mode, SpecialMode::None | SpecialMode::Disallowed) {
            return tokenizer.encode_ordinary(text);
        }
        let mut ids = Vec::new();
        let mut ordinary_start = 0usize;
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let matched = allowed
                .iter()
                .filter(|token| rest.starts_with(**token))
                .max_by_key(|token| token.len());
            let Some(token) = matched else {
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| bad("invalid UTF-8 boundary"))?;
                cursor += ch.len_utf8();
                continue;
            };
            ids.extend(tokenizer.encode_ordinary(&text[ordinary_start..cursor])?);
            ids.push(
                *self
                    .special
                    .get(*token)
                    .ok_or_else(|| bad("internal special-token lookup failed"))?,
            );
            cursor += token.len();
            ordinary_start = cursor;
        }
        ids.extend(tokenizer.encode_ordinary(&text[ordinary_start..])?);
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, EngError> {
        self.tokenizer()?.decode_with_skip(ids, skip_special_tokens)
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, EngError> {
        Ok(self.decode(ids, false)?.into_bytes())
    }
}

fn byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut assigned = [false; 256];
    for range in [33u8..=126, 161..=172, 174..=255] {
        for byte in range {
            table[usize::from(byte)] = char::from_u32(u32::from(byte)).expect("unicode scalar");
            assigned[usize::from(byte)] = true;
        }
    }
    let mut next = 256u32;
    for byte in 0..=255u8 {
        if !assigned[usize::from(byte)] {
            table[usize::from(byte)] = char::from_u32(next).expect("unicode scalar");
            next += 1;
        }
    }
    table
}

fn byte_level_string(bytes: &[u8], table: &[char; 256]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &byte in bytes {
        out.push(table[usize::from(byte)]);
    }
    out
}

fn build_merges(
    vocab: &[Vec<u8>],
    ranks: &HashMap<Vec<u8>, u32>,
    table: &[char; 256],
) -> Result<Vec<String>, EngError> {
    let mut merges = Vec::new();
    for (rank, token) in vocab.iter().enumerate().skip(256) {
        let mut local = Vec::new();
        for split in 1..token.len() {
            let (left, right) = (&token[..split], &token[split..]);
            if let (Some(&left_rank), Some(&right_rank)) = (ranks.get(left), ranks.get(right)) {
                let merged = ranks
                    .get(token)
                    .copied()
                    .ok_or_else(|| bad(format!("vocab rank {rank} is not indexed")))?;
                local.push((left_rank, right_rank, merged, left, right));
            }
        }
        if local.is_empty() {
            return Err(bad(format!(
                "vocab rank {rank} has no split into two existing tokens"
            )));
        }
        local.sort_by_key(|&(left, right, merged, _, _)| (left, right, merged));
        for (_, _, _, left, right) in local {
            merges.push(format!(
                "{} {}",
                byte_level_string(left, table),
                byte_level_string(right, table)
            ));
        }
    }
    Ok(merges)
}

fn serialize(value: &Value) -> Result<Vec<u8>, EngError> {
    serde_json::to_vec(value).map_err(|e| bad(format!("Tekken JSON serialization: {e}")))
}

/// Reads and validates the official Tekken v15 `tekken.json` in `dir`.
fn load_official_tekken(dir: &Path) -> Result<(std::path::PathBuf, TekkenTokenizer), EngError> {
    let dir = if dir.is_file() {
        dir.parent().unwrap_or(dir)
    } else {
        dir
    };
    crate::storage_guard::require_local(dir, "model tokenizer")?;
    let path = dir.join("tekken.json");
    let metadata = std::fs::metadata(&path).map_err(|e| {
        bad(format!(
            "official tekken.json is required in {} (pass its directory as tokenizer_dir; GGUF tokenizer metadata is compatibility metadata only): {e}",
            dir.display()
        ))
    })?;
    if metadata.len() > TEKKEN_JSON_MAX_BYTES {
        return Err(EngError::MemoryPlan(format!(
            "tekken.json is {} bytes, limit is {TEKKEN_JSON_MAX_BYTES}",
            metadata.len()
        )));
    }
    let bytes = std::fs::read(&path).map_err(|e| bad(format!("read tekken.json: {e}")))?;
    let tekken = TekkenTokenizer::from_json(&bytes)?;
    Ok((path, tekken))
}

/// Loads the official Tekken assets in `dir` into the shared tokenizer bundle
/// with the canonical Mistral v15 template and protocol validation.
pub(crate) fn bundle_from_tekken_dir_with_template(
    dir: &Path,
    protocol: ChatProtocol,
    template: &str,
) -> Result<TokenizerBundle, EngError> {
    let (path, tekken) = load_official_tekken(dir)?;
    let note = format!(
        "tokenizer: built from the official Tekken v15 assets of {} ({} tokens)",
        path.display(),
        tekken.vocab_size()
    );
    TokenizerBundle::from_parts_for(
        tekken.parts(template),
        Some(tekken.vocab_size()),
        vec![note],
        protocol,
    )
}

/// Builds the shared tokenizer bundle from the official Tekken v15 asset for a
/// GGUF checkpoint. The embedded GGUF tokenizer metadata is compared with the
/// official asset, and any discrepancy is refused, never silently preferred.
pub(crate) fn bundle_from_tekken_for_gguf(
    gguf: &Path,
    tokenizer_dir: &Path,
    protocol: ChatProtocol,
    template: &str,
) -> Result<TokenizerBundle, EngError> {
    let (path, tekken) = load_official_tekken(tokenizer_dir)?;
    let gguf_tokenizer = crate::tokenizer::gguf::GgufTokenizer::read_alone(gguf)?;
    let comparison = gguf_tokenizer.check_against_tekken(&tekken)?;
    let notes = vec![
        format!(
            "tokenizer: built from the official Tekken v15 assets of {} ({} tokens); {comparison}",
            path.display(),
            tekken.vocab_size()
        ),
        format!(
            "chat template: using the canonical {} protocol template",
            protocol.name
        ),
    ];
    TokenizerBundle::from_parts_for(
        tekken.parts(template),
        Some(tekken.vocab_size()),
        notes,
        protocol,
    )
}

struct TekkenVocab {
    tokens: Vec<Vec<u8>>,
    ranks: HashMap<Vec<u8>, u32>,
}

struct TekkenSpecialTokens {
    by_text: BTreeMap<String, u32>,
    by_id: BTreeMap<u32, String>,
    raw_count: usize,
}

struct TekkenHfArtifacts {
    expected_merges: Vec<String>,
    tokenizer_json: Vec<u8>,
    tokenizer_config_json: Vec<u8>,
    generation_config_json: Vec<u8>,
}

fn parse_tekken_vocab(root: &Value) -> Result<TekkenVocab, EngError> {
    let rows = array(root.get("vocab"), "vocab")?;
    let mut vocab: Vec<Option<Vec<u8>>> = vec![None; rows.len()];
    let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
    for row in rows {
        let row = object(Some(row), "vocab entry")?;
        let rank = usize::try_from(integer(row.get("rank"), "vocab.rank")?)
            .map_err(|_| bad("vocab rank exceeds host limits"))?;
        let rank_id = u32::try_from(rank).map_err(|_| bad("vocab rank exceeds u32"))?;
        let encoded = string(row.get("token_bytes"), "vocab.token_bytes")?;
        let bytes = BASE64
            .decode(encoded)
            .map_err(|e| bad(format!("vocab rank {rank} base64: {e}")))?;
        if bytes.is_empty() || rank >= rows.len() || vocab[rank].is_some() {
            return Err(bad(format!("invalid or duplicate vocab rank {rank}")));
        }
        if ranks.insert(bytes.clone(), rank_id).is_some() {
            return Err(bad(format!("duplicate vocab byte string at rank {rank}")));
        }
        vocab[rank] = Some(bytes);
    }
    let tokens = vocab
        .into_iter()
        .enumerate()
        .map(|(rank, value)| value.ok_or_else(|| bad(format!("vocab rank {rank} is missing"))))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TekkenVocab { tokens, ranks })
}

fn parse_tekken_special_tokens(
    root: &Value,
    declared: u64,
) -> Result<TekkenSpecialTokens, EngError> {
    let special_rows = array(root.get("special_tokens"), "special_tokens")?;
    let mut by_text = BTreeMap::new();
    let mut by_id = BTreeMap::new();
    let mut special_ranks = BTreeSet::new();
    for row in special_rows {
        let row = object(Some(row), "special token entry")?;
        let rank = integer(row.get("rank"), "special_tokens.rank")?;
        let text = string(row.get("token_str"), "special_tokens.token_str")?.to_owned();
        if text.is_empty() || !special_ranks.insert(rank) || by_text.contains_key(&text) {
            return Err(bad(format!(
                "duplicate or empty special token at rank {rank}"
            )));
        }
        let id = u32::try_from(rank).map_err(|_| bad("special token ID exceeds u32"))?;
        if u64::from(id) >= declared || by_id.insert(id, text.clone()).is_some() {
            return Err(bad(format!("special token ID collision at rank {rank}")));
        }
        by_text.insert(text, id);
    }
    if special_ranks
        .iter()
        .copied()
        .ne(0..u64::try_from(special_rows.len())
            .map_err(|_| bad("special vocabulary exceeds u64"))?)
    {
        return Err(bad("special token ranks are not contiguous from zero"));
    }
    Ok(TekkenSpecialTokens {
        by_text,
        by_id,
        raw_count: special_rows.len(),
    })
}

fn parse_tekken_reasoning(root: &Value) -> Result<(String, BTreeSet<String>), EngError> {
    let builder = object(root.get("model_settings_builder"), "model_settings_builder")?;
    let reasoning = object(builder.get("reasoning_effort"), "reasoning_effort")?;
    let reasoning_default =
        string(reasoning.get("default"), "reasoning_effort.default")?.to_owned();
    let values = array(reasoning.get("values"), "reasoning_effort.values")?;
    let reasoning_values = values
        .iter()
        .map(|v| string(Some(v), "reasoning effort value").map(str::to_owned))
        .collect::<Result<BTreeSet<_>, _>>()?;
    if !reasoning_values.contains(&reasoning_default) {
        return Err(bad(
            "default reasoning effort is not in its declared values",
        ));
    }
    Ok((reasoning_default, reasoning_values))
}

fn build_tekken_hf_artifacts(
    pattern: &str,
    vocab: &TekkenVocab,
    special: &TekkenSpecialTokens,
    special_count_u32: u32,
    expected_tokens: &mut [String],
) -> Result<TekkenHfArtifacts, EngError> {
    let table = byte_to_unicode();
    let mut vocab_json = serde_json::Map::with_capacity(vocab.tokens.len() + special.by_id.len());
    for (id, text) in &special.by_id {
        if vocab_json.insert(text.clone(), Value::from(*id)).is_some() {
            return Err(bad(format!("duplicate tokenizer vocabulary key {text:?}")));
        }
    }
    for (rank, token) in vocab.tokens.iter().enumerate() {
        let key = byte_level_string(token, &table);
        let id = special_count_u32
            .checked_add(u32::try_from(rank).map_err(|_| bad("regular token ID exceeds u32"))?)
            .ok_or_else(|| bad("regular token ID overflows u32"))?;
        expected_tokens[special_count_u32 as usize + rank] = key.clone();
        if vocab_json.insert(key, Value::from(id)).is_some() {
            return Err(bad(format!(
                "duplicate tokenizer vocabulary key at rank {rank}"
            )));
        }
    }
    let merges = build_merges(&vocab.tokens, &vocab.ranks, &table)?;
    let expected_merges = merges.clone();
    let added: Vec<Value> = special
        .by_id
        .iter()
        .map(|(id, text)| {
            serde_json::json!({
                "id": id,
                "content": text,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    let byte_level = serde_json::json!({
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": false,
    });
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": false,
                },
                byte_level.clone(),
            ],
        },
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": Value::Object(vocab_json),
            "merges": merges,
        },
    });
    let tokenizer_json = serialize(&tokenizer)?;
    let mut config = serde_json::Map::new();
    config.insert("add_bos_token".into(), Value::Bool(false));
    for (key, text) in [
        ("eos_token", "</s>"),
        ("bos_token", "<s>"),
        ("unk_token", "<unk>"),
        ("pad_token", "<pad>"),
    ] {
        if let Some(id) = special.by_text.get(text) {
            config.insert(key.into(), Value::String(text.to_owned()));
            let _ = id;
        }
    }
    if !config.contains_key("eos_token") {
        return Err(bad("Tekken special tokens lack the eos token </s>"));
    }
    let tokenizer_config_json = serialize(&Value::Object(config))?;
    let eos_id = *special
        .by_text
        .get("</s>")
        .ok_or_else(|| bad("Tekken special tokens lack the eos token </s>"))?;
    let generation_config_json = serialize(&serde_json::json!({
        "eos_token_id": [eos_id],
    }))?;
    Ok(TekkenHfArtifacts {
        expected_merges,
        tokenizer_json,
        tokenizer_config_json,
        generation_config_json,
    })
}

fn bad(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("NemoChonk Tekken: {}", message.into()))
}
fn object<'a>(
    value: Option<&'a Value>,
    what: &str,
) -> Result<&'a serde_json::Map<String, Value>, EngError> {
    value
        .and_then(Value::as_object)
        .ok_or_else(|| bad(format!("{what} must be an object")))
}
fn array<'a>(value: Option<&'a Value>, what: &str) -> Result<&'a Vec<Value>, EngError> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("{what} must be an array")))
}
fn string<'a>(value: Option<&'a Value>, what: &str) -> Result<&'a str, EngError> {
    value
        .and_then(Value::as_str)
        .ok_or_else(|| bad(format!("{what} must be a string")))
}
fn integer(value: Option<&Value>, what: &str) -> Result<u64, EngError> {
    value
        .and_then(Value::as_u64)
        .ok_or_else(|| bad(format!("{what} must be a nonnegative integer")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tiny_tekken() -> Vec<u8> {
        let mut vocab: Vec<Value> = (0..=255)
            .map(|rank| {
                json!({
                    "rank": rank, "token_bytes": BASE64.encode([rank as u8]), "token_str": ""
                })
            })
            .collect();
        for (rank, bytes) in [
            (256, &b"he"[..]),
            (257, b"ll"),
            (258, b"hell"),
            (259, b"hello"),
        ] {
            vocab.push(json!({"rank": rank, "token_bytes": BASE64.encode(bytes), "token_str": ""}));
        }
        serde_json::to_vec(&json!({
            "config": {"pattern": r"[A-Za-z]+|[^A-Za-z\s]+|\s+", "num_vocab_tokens": 262,
                "default_vocab_size": 262, "default_num_special_tokens": 2, "version": "v15"},
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "[INST]", "is_control": true},
                {"rank": 1, "token_str": "</s>", "is_control": true}
            ],
            "model_settings_builder": {"reasoning_effort": {"type": "enum", "accepts_none": true,
                "default": "high", "values": ["low", "high", "max"]}}
        }))
        .unwrap()
    }

    #[test]
    fn rejects_duplicate_ranks_and_bad_special_ids() {
        let mut value: Value = serde_json::from_slice(&tiny_tekken()).unwrap();
        value["vocab"][1]["rank"] = json!(0);
        assert!(TekkenTokenizer::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value: Value = serde_json::from_slice(&tiny_tekken()).unwrap();
        value["special_tokens"][1]["rank"] = json!(0);
        assert!(TekkenTokenizer::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn rejects_malformed_vocab_and_special_arrays() {
        let bad = |label: &str, mutate: fn(&mut Value)| {
            let mut value: Value = serde_json::from_slice(&tiny_tekken()).unwrap();
            mutate(&mut value);
            let error = TekkenTokenizer::from_json(&serde_json::to_vec(&value).unwrap())
                .expect_err(label)
                .describe();
            assert!(!error.is_empty(), "{label}");
        };
        bad("vocab object", |v| v["vocab"] = json!({}));
        bad("vocab entry type", |v| v["vocab"][0] = json!(7));
        bad("rank type", |v| v["vocab"][0]["rank"] = json!("0"));
        bad("rank out of range", |v| v["vocab"][0]["rank"] = json!(9999));
        bad("token_bytes type", |v| {
            v["vocab"][0]["token_bytes"] = json!(1)
        });
        bad("token_bytes base64", |v| {
            v["vocab"][0]["token_bytes"] = json!("***")
        });
        bad("special_tokens type", |v| v["special_tokens"] = json!({}));
        bad("special token_str type", |v| {
            v["special_tokens"][0]["token_str"] = json!(1)
        });
        bad("special rank gap", |v| {
            v["special_tokens"][1]["rank"] = json!(2)
        });
        bad("reasoning values type", |v| {
            v["model_settings_builder"]["reasoning_effort"]["values"] = json!("high")
        });
        bad("reasoning value type", |v| {
            v["model_settings_builder"]["reasoning_effort"]["values"] = json!([1])
        });
        bad("missing merge split", |v| {
            v["vocab"][259]["token_bytes"] = json!(BASE64.encode(b"helloX"))
        });
    }

    #[test]
    fn tiny_encoder_uses_the_shared_hf_tokenizer_and_shifted_ids() {
        let tokenizer = TekkenTokenizer::from_json(&tiny_tekken()).unwrap();
        assert_eq!(tokenizer.vocab_size(), 262);
        assert_eq!(tokenizer.special_id("[INST]"), Some(0));
        assert_eq!(tokenizer.special_id("</s>"), Some(1));
        assert_eq!(
            tokenizer.encode("hello", SpecialMode::None).unwrap(),
            vec![261]
        );
        assert_eq!(
            tokenizer.encode("[INST]hello", SpecialMode::All).unwrap(),
            vec![0, 261]
        );
        assert_eq!(
            tokenizer.encode("[INST]hello", SpecialMode::None).unwrap(),
            vec![93, 75, 80, 85, 86, 95, 261]
        );
        assert_eq!(
            tokenizer.decode_bytes(&[0, 261, 1]).unwrap(),
            b"[INST]hello</s>"
        );
        assert_eq!(tokenizer.decode(&[0, 261, 1], true).unwrap(), "hello");
        assert_eq!(tokenizer.reasoning_default(), "high");
        assert!(tokenizer.supports_reasoning_effort("max"));
        assert!(!tokenizer.supports_reasoning_effort("medium"));
    }

    #[test]
    fn special_policy_rejects_unlisted_and_unknown_tokens() {
        let tokenizer = TekkenTokenizer::from_json(&tiny_tekken()).unwrap();
        assert!(
            tokenizer
                .encode("[INST]hello", SpecialMode::Disallowed)
                .is_err()
        );
        assert!(
            tokenizer
                .encode("x[INST]hello", SpecialMode::Allowed(&["</s>"]))
                .is_err()
        );
        assert!(
            tokenizer
                .encode("hello", SpecialMode::Allowed(&["[UNKNOWN]"]))
                .is_err()
        );
        assert_eq!(
            tokenizer
                .encode("hello[INST]", SpecialMode::Allowed(&["[INST]"]))
                .unwrap(),
            vec![261, 0]
        );
    }

    #[test]
    fn official_tekken_assets_match_shifted_official_ids_and_round_trip() {
        let Some(root) = crate::test_paths::or_skip("NEMOCHONK_REFERENCE_DIR") else {
            return;
        };
        let Some(bytes) = crate::family::nemochonk::pinned_bytes(&root.join("tekken.json")) else {
            return;
        };
        let tekken = TekkenTokenizer::from_json(&bytes).unwrap();
        let tokenizer = tekken.tokenizer().unwrap();
        assert_eq!(tekken.vocab_size(), 262_144);
        assert_eq!(tekken.special_id("<s>"), Some(1));
        assert_eq!(tekken.special_id("</s>"), Some(2));
        assert_eq!(tekken.special_id("[INST]"), Some(3));
        assert_eq!(tekken.special_id("[/INST]"), Some(4));
        assert_eq!(tekken.special_id("[THINK]"), Some(34));
        assert_eq!(tekken.special_id("[/THINK]"), Some(35));
        for (text, ids) in [
            ("hello", vec![35_909]),
            ("Hello, world!", vec![21_424, 1_044, 7_451, 1_033]),
            ("[INST]Hello[/INST]", vec![3, 21_424, 4]),
            ("abc", vec![36_296]),
            ("1234567890", vec![1_049, 16_557, 28_299, 22_756]),
            ("🙂", vec![9_895, 1_153, 1_130]),
        ] {
            assert_eq!(tokenizer.encode(text).unwrap(), ids, "encode {text:?}");
            assert_eq!(
                tokenizer.decode_with_skip(&ids, false).unwrap(),
                text,
                "decode {text:?}"
            );
        }
        // The full official Tekken tokenizer must validate against the
        // canonical chat protocol through the shared bundle path.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tekken.json"), &bytes).unwrap();
        let bundle = bundle_from_tekken_dir_with_template(
            dir.path(),
            super::super::protocol::ChatProtocol::GENERIC,
            "{{ messages[0]['content'] }}",
        )
        .unwrap();
        assert_eq!(bundle.vocab_size(), 262_144);
    }

    fn kv_string(key: &str, value: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
        out
    }

    fn kv_u32(key: &str, value: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    fn kv_string_array(key: &str, values: &[String]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
        }
        out
    }

    fn tekken_gguf(tokens: &[String], merges: &[String], eos: u32, pre: &str) -> Vec<u8> {
        let kvs = vec![
            kv_string("general.architecture", "nemochonk"),
            kv_string("tokenizer.ggml.model", "gpt2"),
            kv_string("tokenizer.ggml.pre", pre),
            kv_string_array("tokenizer.ggml.tokens", tokens),
            kv_string_array("tokenizer.ggml.merges", merges),
            kv_u32("tokenizer.ggml.eos_token_id", eos),
            kv_string("tokenizer.chat_template", "{{ messages[0]['content'] }}"),
        ];
        crate::tokenizer::gguf::tests::gguf_file(&kvs)
    }

    fn bundle_error(gguf: &Path, dir: &Path) -> String {
        match bundle_from_tekken_for_gguf(
            gguf,
            dir,
            super::super::protocol::ChatProtocol::GENERIC,
            "{{ messages[0]['content'] }}",
        ) {
            Ok(_) => panic!("must refuse"),
            Err(error) => error.describe(),
        }
    }

    #[test]
    fn gguf_serving_requires_the_official_tekken_asset_and_refuses_discrepancies() {
        let tekken = TekkenTokenizer::from_json(&tiny_tekken()).unwrap();
        let tokens = tekken.expected_tokens().to_vec();
        let merges = tekken.expected_merges().to_vec();
        let eos = tekken.special_id("</s>").unwrap();
        let dir = tempfile::tempdir().unwrap();
        let write_gguf = |name: &str, bytes: Vec<u8>| {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        std::fs::write(dir.path().join("tekken.json"), tiny_tekken()).unwrap();
        let good = write_gguf("good.gguf", tekken_gguf(&tokens, &merges, eos, GGUF_PRE));
        let bundle = bundle_from_tekken_for_gguf(
            &good,
            dir.path(),
            super::super::protocol::ChatProtocol::GENERIC,
            "{{ messages[0]['content'] }}",
        )
        .unwrap();
        assert_eq!(bundle.vocab_size(), 262);
        assert!(
            bundle
                .load_notes()
                .iter()
                .any(|note| note.contains("matches GGUF tokenizer metadata"))
        );
        // A GGUF file path as tokenizer_dir resolves to its directory.
        assert!(
            bundle_from_tekken_for_gguf(
                &good,
                &good,
                super::super::protocol::ChatProtocol::GENERIC,
                "{{ messages[0]['content'] }}",
            )
            .is_ok()
        );

        let empty = tempfile::tempdir().unwrap();
        let missing = bundle_error(&good, empty.path());
        assert!(
            missing.contains("official tekken.json is required"),
            "{missing}"
        );
        assert!(missing.contains("compatibility metadata only"), "{missing}");

        let mut changed = tokens.clone();
        changed[3] = "not-the-official-token".to_string();
        let bad_tokens = write_gguf(
            "bad-tokens.gguf",
            tekken_gguf(&changed, &merges, eos, GGUF_PRE),
        );
        let error = bundle_error(&bad_tokens, dir.path());
        assert!(
            error.contains("tokenizer.ggml.tokens differs from the official tekken.json"),
            "{error}"
        );
        assert!(error.contains("first difference at index 3"), "{error}");

        let mut changed = tokens.clone();
        changed.pop();
        let short_tokens = write_gguf(
            "short-tokens.gguf",
            tekken_gguf(&changed, &merges, eos, GGUF_PRE),
        );
        let error = bundle_error(&short_tokens, dir.path());
        assert!(
            error.contains("GGUF has 261 entries, official has 262"),
            "{error}"
        );

        let mut changed = merges.clone();
        changed[0] = "not the official merge".to_string();
        let bad_merges = write_gguf(
            "bad-merges.gguf",
            tekken_gguf(&tokens, &changed, eos, GGUF_PRE),
        );
        let error = bundle_error(&bad_merges, dir.path());
        assert!(
            error.contains("tokenizer.ggml.merges differs from the official tekken.json"),
            "{error}"
        );
        assert!(error.contains("first difference at index 0"), "{error}");

        let bad_eos = write_gguf(
            "bad-eos.gguf",
            tekken_gguf(&tokens, &merges, eos + 1, GGUF_PRE),
        );
        let error = bundle_error(&bad_eos, dir.path());
        assert!(error.contains("tokenizer.ggml.eos_token_id="), "{error}");
        assert!(error.contains("official tekken.json"), "{error}");

        let bad_pre = write_gguf(
            "bad-pre.gguf",
            tekken_gguf(&tokens, &merges, eos, "tekken-num2"),
        );
        let error = bundle_error(&bad_pre, dir.path());
        assert!(error.contains("not the official Tekken v15"), "{error}");
        assert!(error.contains("tekken-num3"), "{error}");
    }
}
