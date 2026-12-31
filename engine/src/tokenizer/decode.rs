use super::encode::Tokenizer;
use super::protocol::{CallGrammar, ChatProtocol, PreservedMarkers, ReasoningFraming};
use super::toolcall::{Start, active_markers, mistral_call_end};
use crate::EngError;
use std::sync::Arc;

pub struct IncrementalDecoder {
    tokenizer: Arc<tokenizers::Tokenizer>,
    vocab_size: u32,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    preserved: PreservedMarkers,
    skip_special_tokens: bool,
    calls: CallRegion,
}

impl IncrementalDecoder {
    pub fn new(tok: &Tokenizer) -> Self {
        Self::with_preserved(tok, PreservedMarkers::default())
    }

    pub(crate) fn with_preserved(tok: &Tokenizer, preserved: PreservedMarkers) -> Self {
        Self {
            tokenizer: tok.shared(),
            vocab_size: tok.vocab_size(),
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            preserved,
            skip_special_tokens: true,
            calls: CallRegion::none(),
        }
    }

    /// Follows the protocol's framing, so a special token that falls inside a tool call is
    /// written as text instead of being dropped. `start` is where the generation begins, as for
    /// the reply parser.
    pub(crate) fn with_chat_parsing(mut self, protocol: ChatProtocol, start: Start) -> Self {
        self.calls = CallRegion::new(protocol, start);
        self
    }

    /// Creates a decoder that emits the literal UTF-8 text of special tokens rather than skipping
    /// them. Used by `/v1/score` byte accounting so literal special-token strings inside scored
    /// documents (such as chat markers in source code) retain their true UTF-8 byte lengths.
    pub fn including_special_tokens(tok: &Tokenizer) -> Self {
        Self {
            skip_special_tokens: false,
            ..Self::new(tok)
        }
    }

    pub fn push(&mut self, id: u32) -> Result<String, EngError> {
        if id >= self.vocab_size {
            return Err(EngError::Checkpoint(
                "token id outside tokenizer vocab".to_string(),
            ));
        }
        let text = if let Some(marker) = self.preserved.lookup(id) {
            let mut tail = self.finish()?;
            tail.push_str(marker);
            tail
        } else if self.calls.in_call && self.is_suppressed_special(id) {
            // A call the model chose on its own runs without a grammar. The token's own text is
            // written, so the call holds the text the model emitted: the same as if the token
            // had been spelled with ordinary tokens. Text that breaks the call syntax makes the
            // parser reject the call.
            let literal = self.literal_text(id)?;
            let mut tail = self.finish()?;
            tail.push_str(&literal);
            tail
        } else {
            let chunk = tokenizers::step_decode_stream(
                &self.tokenizer,
                vec![id],
                self.skip_special_tokens,
                &mut self.ids,
                &mut self.prefix,
                &mut self.prefix_index,
            )
            .map_err(|error| EngError::Checkpoint(format!("incremental decode failed: {error}")))?;
            chunk.unwrap_or_default()
        };
        self.calls.feed(&text);
        Ok(text)
    }

    /// Whether `decode(..., true)` drops this token: an added token marked `special`.
    fn is_suppressed_special(&self, id: u32) -> bool {
        self.skip_special_tokens
            && self
                .tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .get(&id)
                .is_some_and(|token| token.special)
    }

    /// The token's own UTF-8 text, as a decoder that keeps special tokens writes it.
    fn literal_text(&self, id: u32) -> Result<String, EngError> {
        self.tokenizer
            .decode(&[id], false)
            .map_err(|error| EngError::Checkpoint(format!("incremental decode failed: {error}")))
    }

    #[cfg(test)]
    pub(super) fn tokenizer_addr(&self) -> *const tokenizers::Tokenizer {
        Arc::as_ptr(&self.tokenizer)
    }

    /// Drains the text held back at a token boundary and resets the decoder.
    ///
    /// An incomplete trailing byte sequence becomes U+FFFD, as in the
    /// reference `errors="replace"` decode. A decode failure, or text that no
    /// longer extends the text already sent, returns `Checkpoint`: the stream
    /// never repeats sent text.
    pub fn finish(&mut self) -> Result<String, EngError> {
        // Take the state first, so every path below leaves the decoder reset.
        let ids = std::mem::take(&mut self.ids);
        let prefix = std::mem::take(&mut self.prefix);
        self.prefix_index = 0;
        let text = self
            .tokenizer
            .decode(&ids, self.skip_special_tokens)
            .map_err(|error| EngError::Checkpoint(format!("incremental decode failed: {error}")))?;
        text.strip_prefix(prefix.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                EngError::Checkpoint(
                    "incremental decode no longer extends the text already sent (prefix mismatch)"
                        .to_string(),
                )
            })
    }
}

/// Where the emitted text stands in the chat protocol's framing, as far as tool calls go. It
/// applies the marker rules of [`super::toolcall::ToolCallParser`], so "inside a call" means the
/// same here as it does there.
struct CallRegion {
    framing: Option<ReasoningFraming>,
    calls: CallGrammar,
    mistral: bool,
    /// The length of the longest marker the framing and the call grammar can match.
    longest: usize,
    reasoning: bool,
    in_call: bool,
    /// The bytes after the last match that can still begin a marker: a marker can be split
    /// across two pushes.
    tail: String,
    /// The text of an open Mistral call since its open marker.
    body: String,
}

impl CallRegion {
    fn none() -> Self {
        Self {
            framing: None,
            calls: CallGrammar::Disabled,
            mistral: false,
            longest: 0,
            reasoning: false,
            in_call: false,
            tail: String::new(),
            body: String::new(),
        }
    }

    fn new(protocol: ChatProtocol, start: Start) -> Self {
        Self {
            framing: Some(protocol.framing),
            calls: protocol.calls,
            mistral: matches!(protocol.calls, CallGrammar::MistralArgs),
            longest: longest_marker(protocol.framing, protocol.calls),
            reasoning: start == Start::Reasoning,
            in_call: false,
            tail: String::new(),
            body: String::new(),
        }
    }

    fn feed(&mut self, text: &str) {
        let Some(framing) = self.framing else {
            return;
        };
        if text.is_empty() {
            return;
        }
        let mut window = std::mem::take(&mut self.tail);
        window.push_str(text);
        let mut pos = 0;
        while pos < window.len() {
            if self.in_call && self.mistral {
                // Mistral has no close marker: the parser ends the call at the balanced argument
                // object, and the text after it is content or the next call.
                let Some(rest) = self.take_mistral_rest(&window[pos..]) else {
                    self.tail.clear();
                    return;
                };
                window = rest;
                pos = 0;
                continue;
            }
            let Some((at, marker)) = self.next_marker(framing, &window, pos) else {
                break;
            };
            pos += at + marker.len();
            self.apply(framing, marker);
        }
        self.keep_tail(&window, pos);
    }

    /// Appends `text` to the open Mistral call. `Some` holds the text after the call once the balanced argument object has arrived.
    fn take_mistral_rest(&mut self, text: &str) -> Option<String> {
        self.body.push_str(text);
        let end = mistral_call_end(&self.body)?;
        let rest = self.body.split_off(end);
        self.body.clear();
        self.in_call = false;
        Some(rest)
    }

    /// The earliest marker at `pos`: the close marker of an open call, else the earliest active marker of the framing.
    fn next_marker(
        &self,
        framing: ReasoningFraming,
        window: &str,
        pos: usize,
    ) -> Option<(usize, &'static str)> {
        if self.in_call {
            let marker = self.calls.close_marker()?;
            return window[pos..].find(marker).map(|at| (at, marker));
        }
        active_markers(framing, self.calls, self.reasoning)
            .as_slice()
            .iter()
            .filter_map(|marker| window[pos..].find(marker).map(|at| (at, *marker)))
            .min_by_key(|(at, _)| *at)
    }

    /// Applies a marker found outside an open call: it opens a call or toggles a delimited reasoning block.
    fn apply(&mut self, framing: ReasoningFraming, marker: &str) {
        if self.in_call {
            self.in_call = false;
        } else if self.calls.open_marker() == Some(marker) {
            self.in_call = true;
            self.reasoning = false;
        } else if let ReasoningFraming::Delimited { open, close, .. } = framing {
            if marker == open {
                self.reasoning = true;
            } else if marker == close {
                self.reasoning = false;
            }
        }
    }

    /// Keeps the unconsumed text that a later feed can still extend, at most `longest - 1` bytes on a character boundary.
    fn keep_tail(&mut self, window: &str, pos: usize) {
        let keep = self.longest.saturating_sub(1);
        let mut start = pos.max(window.len().saturating_sub(keep));
        while start > pos && !window.is_char_boundary(start) {
            start -= 1;
        }
        self.tail = window[start..].to_string();
    }
}

/// The length of the longest marker the framing and the call grammar can match.
fn longest_marker(framing: ReasoningFraming, calls: CallGrammar) -> usize {
    let longest_active = |reasoning| {
        active_markers(framing, calls, reasoning)
            .as_slice()
            .iter()
            .map(|marker| marker.len())
            .max()
            .unwrap_or(0)
    };
    longest_active(true)
        .max(longest_active(false))
        .max(calls.close_marker().map_or(0, str::len))
}
