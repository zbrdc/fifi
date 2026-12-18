//! Official Tekken v15 assets converted into the shared HF tokenizer bundle.
//!
//! `tekken.json` is authoritative. The adapter converts its canonical byte BPE
//! vocabulary, special-token table, and pattern into the standard `tokenizer.json`
//! representation consumed by the shared `tokenizers` implementation; it never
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialMode<'a> {
    /// Recognize every declared special token in the input.
    All,
    /// Recognize only these declared special tokens; reject all others.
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
        let vocab = vocab
            .into_iter()
            .enumerate()
            .map(|(rank, value)| value.ok_or_else(|| bad(format!("vocab rank {rank} is missing"))))
            .collect::<Result<Vec<_>, _>>()?;
        let special_rows = array(root.get("special_tokens"), "special_tokens")?;
        let mut special = BTreeMap::new();
        let mut special_by_id = BTreeMap::new();
        let mut special_ranks = BTreeSet::new();
        for row in special_rows {
            let row = object(Some(row), "special token entry")?;
            let rank = integer(row.get("rank"), "special_tokens.rank")?;
            let text = string(row.get("token_str"), "special_tokens.token_str")?.to_owned();
            if text.is_empty() || !special_ranks.insert(rank) || special.contains_key(&text) {
                return Err(bad(format!(
                    "duplicate or empty special token at rank {rank}"
                )));
            }
            let id = u32::try_from(rank).map_err(|_| bad("special token ID exceeds u32"))?;
            if u64::from(id) >= declared || special_by_id.insert(id, text.clone()).is_some() {
                return Err(bad(format!("special token ID collision at rank {rank}")));
            }
            special.insert(text, id);
        }
        if special_ranks
            .iter()
            .copied()
            .ne(0..u64::try_from(special_rows.len())
                .map_err(|_| bad("special vocabulary exceeds u64"))?)
        {
            return Err(bad("special token ranks are not contiguous from zero"));
        }
        let regular_count =
            u64::try_from(vocab.len()).map_err(|_| bad("Tekken regular vocabulary exceeds u64"))?;
        let special_count = u64::try_from(special_rows.len())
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
        if vocab.len() < 256
            || !(0..256).all(|byte| {
                vocab
                    .get(byte)
                    .is_some_and(|token| token.as_slice() == [byte as u8])
            })
        {
            return Err(bad(
                "Tekken regular vocabulary must start with the 256 single-byte tokens",
            ));
        }
        let table = byte_to_unicode();
        let mut vocab_json = serde_json::Map::with_capacity(vocab.len() + special_by_id.len());
        for (id, text) in &special_by_id {
            if vocab_json.insert(text.clone(), Value::from(*id)).is_some() {
                return Err(bad(format!("duplicate tokenizer vocabulary key {text:?}")));
            }
        }
        for (rank, token) in vocab.iter().enumerate() {
            let key = byte_level_string(token, &table);
            let id = special_count_u32
                .checked_add(u32::try_from(rank).map_err(|_| bad("regular token ID exceeds u32"))?)
                .ok_or_else(|| bad("regular token ID overflows u32"))?;
            if vocab_json.insert(key, Value::from(id)).is_some() {
                return Err(bad(format!(
                    "duplicate tokenizer vocabulary key at rank {rank}"
                )));
            }
        }
        let merges = build_merges(&vocab, &ranks, &table)?;
        let added: Vec<Value> = special_by_id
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
            if let Some(id) = special.get(text) {
                config.insert(key.into(), Value::String(text.to_owned()));
                let _ = id;
            }
        }
        if !config.contains_key("eos_token") {
            return Err(bad("Tekken special tokens lack the eos token </s>"));
        }
        let tokenizer_config_json = serialize(&Value::Object(config))?;
        let eos_id = *special
            .get("</s>")
            .ok_or_else(|| bad("Tekken special tokens lack the eos token </s>"))?;
        let generation_config_json = serialize(&serde_json::json!({
            "eos_token_id": [eos_id],
        }))?;
        Ok(Self {
            pattern,
            vocab_size: u32::try_from(declared)
                .map_err(|_| bad("Tekken vocabulary exceeds u32"))?,
            special_count: special_count_u32,
            special,
            reasoning_default,
            reasoning_values,
            tokenizer_json,
            tokenizer_config_json,
            generation_config_json,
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

    /// Encodes through the shared HF tokenizer. Special-token policy is
    /// applied at the adapter boundary; the BPE itself stays in `tokenizers`.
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

/// Loads the official Tekken assets in `dir` into the shared tokenizer bundle
/// with the canonical Mistral v15 template and protocol validation.
pub(crate) fn bundle_from_tekken_dir_with_template(
    dir: &Path,
    protocol: ChatProtocol,
    template: &str,
) -> Result<TokenizerBundle, EngError> {
    crate::storage_guard::require_local(dir, "model tokenizer")?;
    let path = dir.join("tekken.json");
    let metadata =
        std::fs::metadata(&path).map_err(|e| bad(format!("read tekken.json metadata: {e}")))?;
    if metadata.len() > TEKKEN_JSON_MAX_BYTES {
        return Err(EngError::MemoryPlan(format!(
            "tekken.json is {} bytes, limit is {TEKKEN_JSON_MAX_BYTES}",
            metadata.len()
        )));
    }
    let bytes = std::fs::read(&path).map_err(|e| bad(format!("read tekken.json: {e}")))?;
    let tekken = TekkenTokenizer::from_json(&bytes)?;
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
}
