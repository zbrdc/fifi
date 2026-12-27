use crate::EngError;
use std::sync::{Arc, OnceLock};

/// Byte (start, end) offsets per token, as reported by an encode.
pub type ByteOffsets = Vec<(usize, usize)>;

/// Node inside a flat byte trie covering all non-special vocabulary tokens.
#[derive(Clone, Copy, Debug)]
pub struct VocabTrieNode {
    pub child_start: u32,
    pub child_len: u16,
    pub token_start: u32,
    pub token_len: u32,
}

/// Incremental UTF-8 validator tracking expected continuation bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Utf8Step {
    Ready,
    Cont1,
    Cont2LowA0,  // lead E0: next 0xA0..=0xBF then Cont1
    Cont2High9F, // lead ED: next 0x80..=0x9F then Cont1
    Cont2Any,    // next 0x80..=0xBF then Cont1
    Cont3Low90,  // lead F0: next 0x90..=0xBF then Cont2Any
    Cont3High8F, // lead F4: next 0x80..=0x8F then Cont2Any
    Cont3Any,    // next 0x80..=0xBF then Cont2Any
}

impl Utf8Step {
    pub(crate) fn is_ready(self) -> bool {
        self == Self::Ready
    }

    pub(crate) fn feed(self, byte: u8) -> Option<Self> {
        match self {
            Self::Ready => match byte {
                0x00..=0x7F => Some(Self::Ready),
                0xC2..=0xDF => Some(Self::Cont1),
                0xE0 => Some(Self::Cont2LowA0),
                0xE1..=0xEC | 0xEE..=0xEF => Some(Self::Cont2Any),
                0xED => Some(Self::Cont2High9F),
                0xF0 => Some(Self::Cont3Low90),
                0xF1..=0xF3 => Some(Self::Cont3Any),
                0xF4 => Some(Self::Cont3High8F),
                _ => None,
            },
            Self::Cont1 => (0x80..=0xBF).contains(&byte).then_some(Self::Ready),
            Self::Cont2LowA0 => (0xA0..=0xBF).contains(&byte).then_some(Self::Cont1),
            Self::Cont2High9F => (0x80..=0x9F).contains(&byte).then_some(Self::Cont1),
            Self::Cont2Any => (0x80..=0xBF).contains(&byte).then_some(Self::Cont1),
            Self::Cont3Low90 => (0x90..=0xBF).contains(&byte).then_some(Self::Cont2Any),
            Self::Cont3High8F => (0x80..=0x8F).contains(&byte).then_some(Self::Cont2Any),
            Self::Cont3Any => (0x80..=0xBF).contains(&byte).then_some(Self::Cont2Any),
        }
    }
}

/// Returns whether `piece` is accepted byte-by-byte starting from [`Utf8Step::Ready`].
/// Valid incomplete trailing UTF-8 prefixes return `true` because the next token may finish them.
pub(crate) fn is_valid_utf8_prefix(piece: &[u8]) -> bool {
    let mut step = Utf8Step::Ready;
    for &byte in piece {
        let Some(next) = step.feed(byte) else {
            return false;
        };
        step = next;
    }
    true
}

/// Precomputed word-packed bitmasks and residual token list partitioned by a single delimiter byte.
#[derive(Debug)]
pub(crate) struct DelimiterPartition {
    pub(crate) safe_all_words: Vec<u32>,
    pub(crate) safe_utf8_words: Vec<u32>,
    pub(crate) residual_tokens: Vec<u32>,
}

/// Precomputed byte representations and trie of a tokenizer's vocabulary.
#[derive(Debug)]
pub struct VocabPieces {
    pub bytes: Vec<Vec<u8>>,
    pub is_special: Vec<bool>,
    pub special_tokens: Vec<(u32, Vec<u8>)>,
    pub trie_nodes: Vec<VocabTrieNode>,
    pub trie_edges: Vec<(u8, u32)>,
    pub trie_terminals: Vec<u32>,
    /// Word-packed bitmask (`vocab.div_ceil(32)`) of non-special tokens containing only valid
    /// UTF-8 JSON string characters with no `"`, `\`, or control byte `< 0x20`.
    pub plain_json_string_words: Vec<u32>,
    /// Non-special, non-empty token IDs whose bit in `plain_json_string_words` is `0`.
    pub(crate) non_plain_json_tokens: Vec<u32>,
    /// Word-packed bitmask (`vocab.div_ceil(32)`) of non-special, non-empty tokens passing
    /// [`is_valid_utf8_prefix`].
    pub(crate) valid_utf8_prefix_words: Vec<u32>,
    /// Word-packed bitmask (`vocab.div_ceil(32)`) of non-special, non-empty tokens containing no
    /// ASCII whitespace, `<`, or `>`.
    pub(crate) plain_xml_key_words: Vec<u32>,
    /// Non-special, non-empty token IDs containing `>` with no ASCII whitespace or `<` before it.
    pub(crate) xml_key_gt_tokens: Vec<u32>,
    delimiter_partitions: Box<[OnceLock<Arc<DelimiterPartition>>; 256]>,
}

pub struct Tokenizer {
    inner: Arc<tokenizers::Tokenizer>,
    vocab_size: u32,
    /// Boundary-derivation eligibility, computed once at load: no truncation
    /// and no padding. A null-or-zero BPE `dropout` (deterministic encoding). A
    /// load-time BEHAVIORAL probe of the deserialized tokenizer: the loaded
    /// post-processor leaves a synthetic encoding's ids untouched at
    /// add_special_tokens=false. Independently encoding chunks at the seams the
    /// warm path actually cuts concatenates to the whole-string encoding. At
    /// such a seam the right chunk starts with a plain added token. Every added
    /// token matches without contextual or text-altering flags
    /// (lstrip/rstrip/single_word/normalized all false). Under these conditions
    /// the added-token split is byte-faithful. No matching rule can alter text
    /// outside a token's exact span, so independently encoding the chunks
    /// reproduces the whole-string encoding. Any violation makes the bundle
    /// fall back to the three-pass boundary everywhere.
    boundary_eligible: bool,
    vocab_pieces: OnceLock<Arc<VocabPieces>>,
    /// The same tokenizer without its added vocabulary, built on first use: it encodes marked
    /// message data as ordinary text (`HistoryPolicy::data_ordinary`). `None` for a twin that
    /// could not be built, in which case marked data encodes as it did before.
    ordinary: OnceLock<Option<Arc<tokenizers::Tokenizer>>>,
}

/// A synthetic encoding with distinct ids, used to observe the loaded
/// post-processor's id rewriting DIRECTLY. Any insert, drop, duplication, or
/// reorder shows up as a difference in ids at add_special_tokens=false. That holds
/// regardless of vocabulary coverage, which finite probe strings can never
/// guarantee (Sol9's vacuous-vocab duplication bypass).
// Soundness of this observation depends on the CLOSED five-variant
// post-processor set of tokenizers 0.23.2 (Bert/Roberta/ByteLevel/
// Template/Sequence): none of them reads ids or token content at
// add_special_tokens=false. A crate upgrade must re-audit this.
fn synthetic_encoding() -> tokenizers::Encoding {
    const N: usize = 6;
    tokenizers::Encoding::new(
        (0..N as u32).collect(),
        vec![0; N],
        (0..N).map(|i| format!("x{i}")).collect(),
        vec![None; N],
        (0..N).map(|i| (i, i + 1)).collect(),
        vec![0; N],
        vec![1; N],
        vec![],
        Default::default(),
    )
}

/// The load-time behavioral probe backing `boundary_eligible`:
///
/// 1. The loaded post-processor must leave a synthetic encoding's ids untouched
///    at add_special_tokens=false (byte-faithful concat requires an
///    id-preserving post-processor). ByteLevel/Bert only trim offsets and add
///    specials only on request, so they pass.
/// 2. At the seams the warm path ACTUALLY cuts, independently encoding the
///    parts at add_special_tokens=false must concatenate to the whole-string
///    encoding. At these seams the right-hand chunk starts with a plain added
///    token (template turn boundary). Plain-text seams are deliberately NOT
///    probed. SentencePiece-style normalizers prepend a marker to any
///    standalone encode, so they would be wrongly excluded even though the warm
///    seam itself is exact.
/// 3. Encoding must be deterministic run-to-run (stochastic models).
///
/// Returns false on any mismatch — the tokenizer then always takes the
/// full three-pass path (still correct, never warm).
fn warm_concatenation_probe(inner: &tokenizers::Tokenizer) -> bool {
    use tokenizers::PostProcessor as _;
    let post_processor_ok = match inner.get_post_processor() {
        None => true,
        Some(pp) => match pp.process(synthetic_encoding(), None, false) {
            Ok(enc) => enc.get_ids() == [0, 1, 2, 3, 4, 5],
            Err(_) => false,
        },
    };
    // Every plain special added token, sorted by id for determinism
    // (the decoder map iterates in hash order).
    let mut plain_specials: Vec<(u32, String)> = inner
        .get_added_vocabulary()
        .get_added_tokens_decoder()
        .iter()
        .filter(|(_, t)| {
            t.special
                && !t.lstrip
                && !t.rstrip
                && !t.single_word
                && !t.normalized
                && !t.content.is_empty()
        })
        .map(|(id, t)| (*id, t.content.clone()))
        .collect();
    plain_specials.sort_by_key(|(id, _)| *id);
    let ids = |text: &str| -> Option<Vec<u32>> {
        inner.encode(text, false).ok().map(|e| e.get_ids().to_vec())
    };
    let seams_ok = plain_specials.iter().all(|(_, content)| {
        let whole = format!("alpha{content}beta");
        let head = "alpha".to_string();
        let tail = format!("{content}beta");
        match (ids(&whole), ids(&head), ids(&tail)) {
            (Some(w), Some(l), Some(r)) => [l, r].concat() == w,
            _ => false,
        }
    });
    // Run-to-run determinism: a stochastic model (dropout, seeded
    // samplers) re-rolls and eventually disagrees with itself. Low-rate
    // stochasticity can slip this, which is why the dropout field
    // itself is also checked at load.
    let deterministic = ids("alpha beta")
        .zip(ids("alpha beta"))
        .is_some_and(|(a, b)| a == b);
    post_processor_ok && seams_ok && deterministic
}

impl Tokenizer {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, EngError> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes).map_err(|error| {
            EngError::Checkpoint(format!("tokenizer.json parse failed: {error}"))
        })?;
        // `get_vocab_size(true)` builds the whole vocabulary map on each call.
        // The size is fixed after parsing, so the wrapper queries it once.
        let vocab_size = u32::try_from(inner.get_vocab_size(true)).map_err(|_| {
            EngError::Checkpoint("tokenizer vocabulary size does not fit in u32".to_string())
        })?;
        // The one extra parse: a deterministic check for BPE dropout,
        // which the behavioral probe below cannot catch reliably at low
        // dropout rates (a 0.001 dropout agrees with itself ~92% of the
        // time, so only the JSON field is certain).
        let raw = serde_json::from_slice::<serde_json::Value>(bytes).ok();
        // A BPE `dropout` makes encoding stochastic: identical bytes can
        // tokenize differently on every call, so no derived boundary and
        // no warm reuse may engage.
        let deterministic = raw.as_ref().is_some_and(|v| {
            v.get("model")
                .and_then(|m| m.get("dropout"))
                .and_then(|d| d.as_f64())
                .is_none_or(|d| d == 0.0)
        });
        // BEHAVIORAL post-processor/stochasticity gate (COO 01a17c64,
        // after Sol8's mistag bypass): the warm path's exactness rests on
        // chunk concatenation — encoding pieces independently at
        // add_special_tokens=false and concatenating must reproduce the
        // whole-string encoding. Structural inspection of the raw JSON
        // is unreliable (PostProcessorWrapper is untagged, so the
        // "type" tag does not name the deserialized variant), so we
        // verify the property itself on the DESERIALIZED tokenizer at
        // load: a duplicating post-processor doubles every part's ids
        // and breaks the concat equality; a prefix insert or stochastic
        // model breaks it or the run-to-run determinism check. Costs a
        // handful of tiny encodes once at load.
        // A malformed template can make tokenizers PANIC inside encode
        // (e.g. Sequence B in a single-input template indexes past the
        // encoding pair). The probe runs under catch_unwind, and a panic
        // here REJECTS THE LOAD: such a tokenizer would panic again on
        // every request encode, ineligible or not, so returning it
        // (Sol9 MEDIUM) would hand out a known-crashing encoder.
        let concatenation_holds =
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                warm_concatenation_probe(&inner)
            })) {
                Ok(v) => v,
                Err(payload) => {
                    let reason = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    return Err(EngError::Checkpoint(format!(
                        "tokenizer panics on encode during the warm probe ({reason}) — \
                     malformed post-processor?"
                    )));
                }
            };
        let added_flags_ok = inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .values()
            .all(|token| !token.lstrip && !token.rstrip && !token.single_word && !token.normalized);
        // One line at load whenever warm turns are refused, so a
        // silently-ineligible tokenizer is diagnosable from the log.
        if !deterministic
            || !concatenation_holds
            || inner.get_truncation().is_some()
            || inner.get_padding().is_some()
            || !added_flags_ok
        {
            let mut reasons: Vec<&str> = Vec::new();
            if !deterministic {
                reasons.push("stochastic model (dropout)");
            }
            if inner.get_truncation().is_some() {
                reasons.push("truncation");
            }
            if inner.get_padding().is_some() {
                reasons.push("padding");
            }
            if !concatenation_holds {
                reasons.push("behavioral probe (post-processor, seam, or determinism)");
            }
            if !added_flags_ok {
                reasons.push("contextual added-token flags");
            }
            eprintln!(
                "fifi: warm turns and the derived boundary disabled: {}",
                reasons.join(", ")
            );
        }
        let boundary_eligible = deterministic
            && concatenation_holds
            && inner.get_truncation().is_none()
            && inner.get_padding().is_none()
            && added_flags_ok;
        Ok(Self {
            inner: Arc::new(inner),
            vocab_size,
            boundary_eligible,
            vocab_pieces: OnceLock::new(),
            ordinary: OnceLock::new(),
        })
    }

    /// The exact text of every added token, for a protocol whose data is ordinary.
    pub(crate) fn added_token_texts(&self) -> Vec<String> {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .values()
            .map(|token| token.content.clone())
            .collect()
    }

    /// Encodes `text` with no token recognized as added: special-looking substrings stay
    /// ordinary pieces. Falls back to [`Self::encode`] for an unavailable ordinary twin.
    pub(crate) fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, EngError> {
        match self.ordinary().as_ref() {
            Some(ordinary) => ordinary
                .encode(text, false)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| EngError::Checkpoint(format!("ordinary encode failed: {error}"))),
            None => self.encode(text),
        }
    }

    /// [`Self::encode_ordinary`] with byte offsets, like [`Self::encode_with_offsets`].
    pub(crate) fn encode_ordinary_with_offsets(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, ByteOffsets), EngError> {
        let Some(ordinary) = self.ordinary().as_ref() else {
            return self.encode_with_offsets(text);
        };
        ordinary
            .encode(text, false)
            .map(|encoding| (encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()))
            .map_err(|error| EngError::Checkpoint(format!("ordinary encode failed: {error}")))
    }

    fn ordinary(&self) -> &Option<Arc<tokenizers::Tokenizer>> {
        self.ordinary.get_or_init(|| {
            let json = self.inner.to_string(false).ok()?;
            let mut value: serde_json::Value = serde_json::from_str(&json).ok()?;
            value.as_object_mut()?.insert(
                "added_tokens".to_string(),
                serde_json::Value::Array(Vec::new()),
            );
            let bytes = serde_json::to_vec(&value).ok()?;
            tokenizers::Tokenizer::from_bytes(&bytes).ok().map(Arc::new)
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EngError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| EngError::Checkpoint(format!("prompt encode failed: {error}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, EngError> {
        self.decode_with_skip(ids, true)
    }

    pub(crate) fn decode_with_skip(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, EngError> {
        if ids.iter().any(|&id| id >= self.vocab_size) {
            return Err(EngError::Checkpoint(
                "token id outside tokenizer vocab".to_string(),
            ));
        }
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|error| EngError::Checkpoint(format!("token decode failed: {error}")))
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Whether an id belongs to the added-token vocabulary (special markers
    /// and other exact-text tokens). Lookup by reference via the vocabulary
    /// (the Tokenizer-level accessor clones the whole map).
    pub fn is_added_token_id(&self, id: u32) -> bool {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .contains_key(&id)
    }

    /// Returns whether `id` is an added token marked `special: true` (skipped
    /// by `decode(..., true)` except where the active chat protocol preserves
    /// it).
    pub(crate) fn is_special_token_id(&self, id: u32) -> bool {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .get(&id)
            .is_some_and(|token| token.special)
    }

    /// Returns whether any added token's exact text sits at the start of
    /// `text`. Under boundary eligibility (all matching flags false) an added
    /// first token REQUIRES such a prefix. Therefore a negative answer lets
    /// callers skip the suffix encode on the fallback path.
    pub(crate) fn any_added_text_starts(&self, text: &str) -> bool {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .values()
            .any(|token| text.starts_with(token.content.as_str()))
    }

    /// True for `text` ending with a proper nonempty prefix of some added token
    /// — the warm-encoder's junction guard. An added token whose text SPANS a
    /// head/delta seam starts inside the head and ends in the delta. Such a
    /// token would match in a full encode but not in the pieces, so such a head
    /// must not be reused.
    pub(crate) fn ends_inside_added_token(&self, text: &str) -> bool {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .values()
            .any(|token| {
                // Proper nonempty prefixes only (a full added token at
                // the end is a complete split point, not a spanning
                // risk), cut at char boundaries of the token's own text.
                token
                    .content
                    .char_indices()
                    .skip(1)
                    .map(|(end, _)| &token.content[..end])
                    .any(|prefix| text.ends_with(prefix))
            })
    }

    /// Encode with byte offsets, so callers can verify that a token starts
    /// at an exact byte position in the input.
    pub(crate) fn encode_with_offsets(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, ByteOffsets), EngError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| EngError::Checkpoint(format!("prompt encode failed: {error}")))?;
        Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()))
    }

    pub fn boundary_eligible(&self) -> bool {
        self.boundary_eligible
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Returns cached decoded byte pieces, special tokens, and a compact prefix trie covering
    /// the tokenizer vocabulary (`0..vocab_size`), computing them once on first use.
    pub fn vocab_pieces(&self) -> Arc<VocabPieces> {
        Arc::clone(
            self.vocab_pieces
                .get_or_init(|| Arc::new(VocabPieces::build(&self.inner, self.vocab_size))),
        )
    }

    /// Returns the string that OpenAI `logprobs` output shows for `id`, and its raw byte
    /// sequence.
    pub fn token_logprob_piece(&self, id: u32) -> (String, Vec<u8>) {
        let pieces = self.vocab_pieces();
        let idx = id as usize;
        if let Some(raw) = pieces.bytes.get(idx)
            && !raw.is_empty()
        {
            let text = String::from_utf8_lossy(raw).into_owned();
            return (text, raw.clone());
        }
        if let Some((_, special)) = pieces.special_tokens.iter().find(|(sid, _)| *sid == id) {
            let text = String::from_utf8_lossy(special).into_owned();
            return (text, special.clone());
        }
        if let Some(tok) = self.inner.id_to_token(id) {
            let bytes = tok.as_bytes().to_vec();
            return (tok, bytes);
        }
        (String::new(), Vec::new())
    }

    pub(super) fn shared(&self) -> Arc<tokenizers::Tokenizer> {
        Arc::clone(&self.inner)
    }

    #[cfg(test)]
    pub(super) fn raw(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }
}

impl VocabPieces {
    fn empty_delimiter_partitions() -> Box<[OnceLock<Arc<DelimiterPartition>>; 256]> {
        Box::new(std::array::from_fn(|_| OnceLock::new()))
    }

    fn record_piece_flags(
        idx: usize,
        piece: &[u8],
        plain_json_string_words: &mut [u32],
        non_plain_json_tokens: &mut Vec<u32>,
        valid_utf8_prefix_words: &mut [u32],
        plain_xml_key_words: &mut [u32],
        xml_key_gt_tokens: &mut Vec<u32>,
    ) {
        if piece.is_empty() {
            return;
        }
        let word = idx / 32;
        let bit = 1u32 << (idx % 32);
        if is_plain_safe_json_string(piece) {
            plain_json_string_words[word] |= bit;
        } else {
            non_plain_json_tokens.push(idx as u32);
        }
        if is_valid_utf8_prefix(piece) {
            valid_utf8_prefix_words[word] |= bit;
        }
        if is_plain_xml_key(piece) {
            plain_xml_key_words[word] |= bit;
        } else if is_xml_key_gt_residual(piece) {
            xml_key_gt_tokens.push(idx as u32);
        }
    }

    /// Appends all non-special token IDs whose byte piece starts with `prefix`.
    pub(crate) fn collect_prefix_tokens(&self, prefix: &[u8], out: &mut Vec<u32>) {
        if prefix.is_empty() || self.trie_nodes.is_empty() {
            return;
        }
        let mut node_idx = 0u32;
        for &byte in prefix {
            let node = &self.trie_nodes[node_idx as usize];
            let start = node.child_start as usize;
            let end = start + node.child_len as usize;
            let Ok(pos) = self.trie_edges[start..end].binary_search_by_key(&byte, |&(b, _)| b)
            else {
                return;
            };
            node_idx = self.trie_edges[start + pos].1;
        }
        let mut stack = vec![node_idx];
        while let Some(cur) = stack.pop() {
            let node = &self.trie_nodes[cur as usize];
            if node.token_len > 0 && cur != 0 {
                let start = node.token_start as usize;
                let end = start + node.token_len as usize;
                out.extend_from_slice(&self.trie_terminals[start..end]);
            }
            let edge_start = node.child_start as usize;
            let edge_end = edge_start + node.child_len as usize;
            for &(_, next) in &self.trie_edges[edge_start..edge_end] {
                stack.push(next);
            }
        }
    }

    /// Returns the lazily cached vocabulary partition for `delimiter`.
    pub(crate) fn delimiter_partition(&self, delimiter: u8) -> &Arc<DelimiterPartition> {
        self.delimiter_partitions[delimiter as usize].get_or_init(|| {
            let word_len = self.bytes.len().div_ceil(32);
            let mut safe_all_words = vec![0u32; word_len];
            let mut safe_utf8_words = vec![0u32; word_len];
            let mut residual_tokens = Vec::new();
            for (idx, piece) in self.bytes.iter().enumerate() {
                if self.is_special[idx] || piece.is_empty() {
                    continue;
                }
                if piece.contains(&delimiter) {
                    residual_tokens.push(idx as u32);
                    continue;
                }
                let word = idx / 32;
                let bit = 1u32 << (idx % 32);
                safe_all_words[word] |= bit;
                if (self.valid_utf8_prefix_words[word] & bit) != 0 {
                    safe_utf8_words[word] |= bit;
                }
            }
            Arc::new(DelimiterPartition {
                safe_all_words,
                safe_utf8_words,
                residual_tokens,
            })
        })
    }

    #[cfg(test)]
    pub(crate) fn from_test_pieces(
        raw_pieces: &[&[u8]],
        special_ids: &[(u32, &[u8])],
    ) -> Arc<Self> {
        let vocab = raw_pieces.len();
        let mut bytes: Vec<Vec<u8>> = raw_pieces.iter().map(|p| p.to_vec()).collect();
        let mut is_special = vec![false; vocab];
        let mut special_tokens = Vec::new();
        for &(id, content) in special_ids {
            if let Some(slot) = is_special.get_mut(id as usize) {
                *slot = true;
                bytes[id as usize].clear();
                special_tokens.push((id, content.to_vec()));
            }
        }
        let word_len = vocab.div_ceil(32);
        let mut plain_json_string_words = vec![0u32; word_len];
        let mut non_plain_json_tokens = Vec::new();
        let mut valid_utf8_prefix_words = vec![0u32; word_len];
        let mut plain_xml_key_words = vec![0u32; word_len];
        let mut xml_key_gt_tokens = Vec::new();
        for (idx, piece) in bytes.iter().enumerate() {
            if !is_special[idx] {
                Self::record_piece_flags(
                    idx,
                    piece,
                    &mut plain_json_string_words,
                    &mut non_plain_json_tokens,
                    &mut valid_utf8_prefix_words,
                    &mut plain_xml_key_words,
                    &mut xml_key_gt_tokens,
                );
            }
        }
        let (trie_nodes, trie_edges, trie_terminals) = build_vocab_trie(&bytes, &is_special);
        Arc::new(Self {
            bytes,
            is_special,
            special_tokens,
            trie_nodes,
            trie_edges,
            trie_terminals,
            plain_json_string_words,
            non_plain_json_tokens,
            valid_utf8_prefix_words,
            plain_xml_key_words,
            xml_key_gt_tokens,
            delimiter_partitions: Self::empty_delimiter_partitions(),
        })
    }

    fn build(tok: &tokenizers::Tokenizer, vocab_size: u32) -> Self {
        let vocab = vocab_size as usize;
        let added = tok.get_added_tokens_decoder();
        let decoder = tok.get_decoder();
        let has_byte_level = decoder_has_byte_level(decoder);
        let has_metaspace = decoder_has_metaspace(decoder);
        let metaspace_anchor = if has_metaspace {
            find_metaspace_anchor(tok, vocab_size)
        } else {
            None
        };

        let word_len = vocab.div_ceil(32);
        let mut bytes = vec![Vec::new(); vocab];
        let mut is_special = vec![false; vocab];
        let mut special_tokens = Vec::new();
        let mut plain_json_string_words = vec![0u32; word_len];
        let mut non_plain_json_tokens = Vec::new();
        let mut valid_utf8_prefix_words = vec![0u32; word_len];
        let mut plain_xml_key_words = vec![0u32; word_len];
        let mut xml_key_gt_tokens = Vec::new();

        for id in 0..vocab_size {
            let idx = id as usize;
            if let Some(added_tok) = added.get(&id) {
                if added_tok.special {
                    is_special[idx] = true;
                    special_tokens.push((id, added_tok.content.as_bytes().to_vec()));
                    continue;
                }
                bytes[idx] = added_tok.content.as_bytes().to_vec();
            } else if let Some(raw_tok) = tok.id_to_token(id) {
                if let Some(piece) = decode_regular_piece(
                    tok,
                    id,
                    &raw_tok,
                    has_byte_level,
                    metaspace_anchor.as_ref(),
                ) {
                    bytes[idx] = piece;
                }
            } else {
                is_special[idx] = true;
                continue;
            }

            Self::record_piece_flags(
                idx,
                &bytes[idx],
                &mut plain_json_string_words,
                &mut non_plain_json_tokens,
                &mut valid_utf8_prefix_words,
                &mut plain_xml_key_words,
                &mut xml_key_gt_tokens,
            );
        }

        let (trie_nodes, trie_edges, trie_terminals) = build_vocab_trie(&bytes, &is_special);
        Self {
            bytes,
            is_special,
            special_tokens,
            trie_nodes,
            trie_edges,
            trie_terminals,
            plain_json_string_words,
            non_plain_json_tokens,
            valid_utf8_prefix_words,
            plain_xml_key_words,
            xml_key_gt_tokens,
            delimiter_partitions: Self::empty_delimiter_partitions(),
        }
    }
}

fn decode_regular_piece(
    tok: &tokenizers::Tokenizer,
    id: u32,
    raw_tok: &str,
    has_byte_level: bool,
    metaspace_anchor: Option<&(u32, String)>,
) -> Option<Vec<u8>> {
    if let Some(byte) = parse_byte_fallback(raw_tok) {
        return Some(vec![byte]);
    }
    if has_byte_level && let Some(raw_bytes) = decode_gpt2_byte_level(raw_tok) {
        return Some(raw_bytes);
    }
    let decoded = tok.decode(&[id], false).ok()?;
    if decoded.contains('\u{FFFD}') && raw_tok != "\u{FFFD}" {
        return None;
    }
    if raw_tok.contains('▁')
        && !decoded.starts_with(' ')
        && let Some((anchor_id, anchor_str)) = metaspace_anchor
        && let Ok(pair) = tok.decode(&[*anchor_id, id], false)
        && let Some(tail) = pair.strip_prefix(anchor_str.as_str())
        && tail.starts_with(' ')
    {
        return Some(tail.as_bytes().to_vec());
    }
    Some(decoded.into_bytes())
}

fn decoder_has_byte_level(decoder: Option<&tokenizers::DecoderWrapper>) -> bool {
    match decoder {
        Some(tokenizers::DecoderWrapper::ByteLevel(_)) => true,
        Some(tokenizers::DecoderWrapper::Sequence(seq)) => seq
            .get_decoders()
            .iter()
            .any(|inner| decoder_has_byte_level(Some(inner))),
        _ => false,
    }
}

fn decoder_has_metaspace(decoder: Option<&tokenizers::DecoderWrapper>) -> bool {
    match decoder {
        Some(tokenizers::DecoderWrapper::Metaspace(_)) => true,
        Some(tokenizers::DecoderWrapper::Sequence(seq)) => seq
            .get_decoders()
            .iter()
            .any(|inner| decoder_has_metaspace(Some(inner))),
        _ => false,
    }
}

fn find_metaspace_anchor(tok: &tokenizers::Tokenizer, vocab_size: u32) -> Option<(u32, String)> {
    let added = tok.get_added_tokens_decoder();
    for id in 0..vocab_size.min(4096) {
        if added.contains_key(&id) {
            continue;
        }
        let Some(raw) = tok.id_to_token(id) else {
            continue;
        };
        if raw.len() == 1
            && raw.as_bytes()[0].is_ascii_alphanumeric()
            && let Ok(decoded) = tok.decode(&[id], false)
            && !decoded.is_empty()
            && !decoded.contains('\u{FFFD}')
        {
            return Some((id, decoded));
        }
    }
    None
}

fn parse_byte_fallback(raw: &str) -> Option<u8> {
    let hex = raw.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() == 2 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn decode_gpt2_byte_level(raw: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        out.push(gpt2_unicode_to_byte(ch)?);
    }
    Some(out)
}

fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let code = ch as u32;
    if (33..=126).contains(&code) || (161..=172).contains(&code) || (174..=255).contains(&code) {
        return Some(code as u8);
    }
    if !(256..324).contains(&code) {
        return None;
    }
    let idx = code - 256;
    let byte = if idx <= 32 {
        idx
    } else if idx <= 66 {
        127 + (idx - 33)
    } else {
        173
    };
    Some(byte as u8)
}

fn is_plain_safe_json_string(piece: &[u8]) -> bool {
    std::str::from_utf8(piece).is_ok()
        && piece.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
}

fn is_plain_xml_key(piece: &[u8]) -> bool {
    piece
        .iter()
        .all(|&b| !b.is_ascii_whitespace() && b != b'<' && b != b'>')
}

fn is_xml_key_gt_residual(piece: &[u8]) -> bool {
    let Some(pos) = piece.iter().position(|&b| b == b'>') else {
        return false;
    };
    piece[..pos]
        .iter()
        .all(|&b| !b.is_ascii_whitespace() && b != b'<')
}

struct BuildTrieNode {
    children: Vec<(u8, usize)>,
    terminals: Vec<u32>,
}

fn build_vocab_trie(
    bytes: &[Vec<u8>],
    is_special: &[bool],
) -> (Vec<VocabTrieNode>, Vec<(u8, u32)>, Vec<u32>) {
    let mut nodes = vec![BuildTrieNode {
        children: Vec::new(),
        terminals: Vec::new(),
    }];

    for (id, piece) in bytes.iter().enumerate() {
        if is_special[id] || piece.is_empty() {
            continue;
        }
        let mut cur = 0usize;
        for &byte in piece {
            let next = match nodes[cur].children.binary_search_by_key(&byte, |(b, _)| *b) {
                Ok(pos) => nodes[cur].children[pos].1,
                Err(pos) => {
                    let next_idx = nodes.len();
                    nodes.push(BuildTrieNode {
                        children: Vec::new(),
                        terminals: Vec::new(),
                    });
                    nodes[cur].children.insert(pos, (byte, next_idx));
                    next_idx
                }
            };
            cur = next;
        }
        nodes[cur].terminals.push(id as u32);
    }

    let mut flat_nodes = Vec::with_capacity(nodes.len());
    let mut flat_edges = Vec::new();
    let mut flat_terminals = Vec::new();
    for node in nodes {
        let child_start = flat_edges.len() as u32;
        let child_len = node.children.len() as u16;
        for (byte, target) in node.children {
            flat_edges.push((byte, target as u32));
        }
        let token_start = flat_terminals.len() as u32;
        let token_len = node.terminals.len() as u32;
        flat_terminals.extend_from_slice(&node.terminals);
        flat_nodes.push(VocabTrieNode {
            child_start,
            child_len,
            token_start,
            token_len,
        });
    }
    (flat_nodes, flat_edges, flat_terminals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_prefix_accepts_valid_and_partial_and_rejects_invalid_sequences() {
        let valid: &[&[u8]] = &[
            b"",
            b"hello",
            "é".as_bytes(),
            "€".as_bytes(),
            "😀".as_bytes(),
            "aé€😀b".as_bytes(),
            &[0xC3],
            &[0xE2],
            &[0xE2, 0x82],
            &[0xF0],
            &[0xF0, 0x9F],
            &[0xF0, 0x9F, 0x98],
            b"hi\xE2\x82",
        ];
        for piece in valid {
            assert!(
                is_valid_utf8_prefix(piece),
                "expected valid prefix: {piece:?}"
            );
        }
        let invalid: &[&[u8]] = &[
            &[0x80],
            &[0xC0, 0xAF],
            &[0xC1, 0xBF],
            &[0xE0, 0x9F, 0x80],
            &[0xED, 0xA0, 0x80],
            &[0xF0, 0x8F, 0x80, 0x80],
            &[0xF4, 0x90, 0x80, 0x80],
            &[0xFF],
            b"ok\xFFbad",
        ];
        for piece in invalid {
            assert!(
                !is_valid_utf8_prefix(piece),
                "expected invalid prefix: {piece:?}"
            );
        }
    }

    #[test]
    fn delimiter_partition_matches_piece_scan_and_excludes_special_and_empty() {
        let raw: &[&[u8]] = &[
            b"",
            b"plain",
            b"hi\xE2\x82",
            b"bad\xFF",
            b"a<b",
            b"</think>",
            b"[open",
            b"close}",
            b"special_slot",
        ];
        let pieces = VocabPieces::from_test_pieces(raw, &[(8, b"<|eos|>")]);
        for delim in *b"<[}" {
            let part = pieces.delimiter_partition(delim);
            for (idx, piece) in raw.iter().enumerate() {
                let word = idx / 32;
                let bit = 1u32 << (idx % 32);
                let in_safe_all = (part.safe_all_words[word] & bit) != 0;
                let in_safe_utf8 = (part.safe_utf8_words[word] & bit) != 0;
                let in_residual = part.residual_tokens.contains(&(idx as u32));
                if idx == 8 || piece.is_empty() {
                    assert!(!in_safe_all && !in_safe_utf8 && !in_residual);
                } else if piece.contains(&delim) {
                    assert!(!in_safe_all && !in_safe_utf8 && in_residual);
                } else {
                    assert!(in_safe_all && !in_residual);
                    assert_eq!(in_safe_utf8, is_valid_utf8_prefix(piece));
                }
            }
        }
    }

    #[test]
    fn xml_key_flags_and_collect_prefix_tokens_match_piece_scan() {
        let raw: &[&[u8]] = &[
            b"",
            b"path",
            b"path>\n",
            b"path>bad",
            b"bad path>",
            b"bad<>",
            b"\xFF",
            b"\xFF>",
            b"\xC2\xA0",
            b"\xC2\xA0>",
            b"parameter>",
            b"parameter>x",
            b"special_slot",
            b">",
        ];
        let pieces = VocabPieces::from_test_pieces(raw, &[(12, b"<|eos|>")]);
        for (idx, piece) in raw.iter().enumerate() {
            let word = idx / 32;
            let bit = 1u32 << (idx % 32);
            let in_plain = (pieces.plain_xml_key_words[word] & bit) != 0;
            let in_gt = pieces.xml_key_gt_tokens.contains(&(idx as u32));
            if idx == 12 || piece.is_empty() {
                assert!(!in_plain && !in_gt);
            } else {
                assert_eq!(in_plain, is_plain_xml_key(piece));
                assert_eq!(in_gt, is_xml_key_gt_residual(piece));
            }
        }
        let mut out = Vec::new();
        pieces.collect_prefix_tokens(b"", &mut out);
        assert!(out.is_empty());
        pieces.collect_prefix_tokens(b"parameter>", &mut out);
        out.sort_unstable();
        assert_eq!(out, vec![10, 11]);
        out.clear();
        pieces.collect_prefix_tokens(b"absent>", &mut out);
        assert!(out.is_empty());
        out.clear();
        pieces.collect_prefix_tokens(b"path>", &mut out);
        out.sort_unstable();
        assert_eq!(out, vec![2, 3]);
    }
}
