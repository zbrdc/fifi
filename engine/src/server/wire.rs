//! JSON shapes of the replies. The types are hand-written.
//!
//! Each type matches a schema of `api/openapi.yaml`, and the tests check the match.

use crate::family::sampler::TokenLogprob;
use crate::sched::worker::EngineState;
use crate::tokenizer::Tokenizer;
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinishReason {
    /// End of sequence or a stop-sequence match.
    Stop,
    /// The `max_tokens` limit or the context limit.
    Length,
    ToolCalls,
}

impl FinishReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

/// The `Usage` schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    reused_tokens: u32,
}

impl Usage {
    pub(crate) fn new(prompt_tokens: u32, completion_tokens: u32, reused_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            reused_tokens,
        }
    }

    pub(crate) fn reused_tokens(&self) -> u32 {
        self.reused_tokens
    }

    pub(crate) fn prompt_tokens(&self) -> u32 {
        self.prompt_tokens
    }

    pub(crate) fn completion_tokens(&self) -> u32 {
        self.completion_tokens
    }
}

pub(crate) const CACHE_USAGE_VAR: &str = "ENGINESRV_CACHE_USAGE";

/// The shipped default: the split is ON. A summary of the redone Claude
/// Code receipts is in this slice's flip commit message. Every value other than the
/// exact 1/true/on
/// — empty and non-Unicode included — still forces the legacy shapes.
pub(crate) const CACHE_USAGE_DEFAULT: bool = true;

/// Whether the cache usage fields are enabled: the exact values
/// `1`, `true`, or `on` enable (the family/session.rs shadow-switch
/// matcher); the exact value `0` and every other setting disable, so
/// ENGINESRV_CACHE_USAGE=0 forces the legacy shapes even though the
/// shipped default is on.
pub(crate) fn cache_fields_enabled(value: &str) -> bool {
    matches!(value, "1" | "true" | "on")
}

/// Whether the cache usage fields are on: the on default, or the switch
/// when it is set — a compose file whose `${VAR}` interpolates to empty
/// silently yields legacy, not the default. The environment is read once
/// per process (`OnceLock`, the same convention as `shadow_block_lcp_enabled`
/// in family/session.rs) so a request cannot observe the switch flipping
/// mid-run.
pub(crate) fn cache_fields_on() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(CACHE_USAGE_VAR) {
        Ok(value) => cache_fields_enabled(&value),
        // NotUnicode is a set (if broken) variable, not an unset one:
        // it forces legacy like every other non-matching value, so the
        // default flip changes no explicit setting.
        Err(std::env::VarError::NotUnicode(_)) => false,
        Err(std::env::VarError::NotPresent) => CACHE_USAGE_DEFAULT,
    })
}

/// The chat usage JSON: the flat fields always, plus the OpenAI-style
/// cached-token details when the switch enables them. Readers that sum only
/// `prompt_tokens` see the whole prompt either way (OpenAI semantics
/// include cached tokens in `prompt_tokens`).
pub(crate) fn usage_json_with(usage: &Usage, cache_fields: bool) -> serde_json::Value {
    let flat = json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "reused_tokens": usage.reused_tokens,
    });
    if !cache_fields {
        return flat;
    }
    let mut value = flat;
    // The same clamp as the Anthropic path: a fabricated over-report
    // cannot put cached_tokens above the whole prompt.
    value["prompt_tokens_details"] =
        json!({"cached_tokens": usage.reused_tokens.min(usage.prompt_tokens)});
    value
}

impl Serialize for Usage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        usage_json_with(self, cache_fields_on()).serialize(serializer)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunction,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ToolCallFunction {
    name: String,
    arguments: String,
}

impl ToolCall {
    /// `arguments` is a JSON object as text.
    pub(crate) fn new(id: String, name: String, arguments: String) -> Self {
        Self {
            id,
            kind: "function",
            function: ToolCallFunction { name, arguments },
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ReplyParts {
    /// The answer text, without think blocks and tool call markup.
    pub(crate) content: String,
    /// The text of the think blocks, without the tags.
    pub(crate) reasoning: String,
    pub(crate) tool_calls: Vec<ToolCall>,
}

#[derive(Serialize)]
struct ResponseMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCall>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct TopLogprobEntry {
    pub(crate) token: String,
    pub(crate) logprob: f32,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct ContentLogprob {
    pub(crate) token: String,
    pub(crate) logprob: f32,
    pub(crate) bytes: Vec<u8>,
    pub(crate) top_logprobs: Vec<TopLogprobEntry>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct ChatLogprobs {
    pub(crate) content: Vec<ContentLogprob>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct CompletionLogprobs {
    pub(crate) text_offset: Vec<usize>,
    pub(crate) token_logprobs: Vec<f32>,
    pub(crate) top_logprobs: Vec<BTreeMap<String, f32>>,
    pub(crate) tokens: Vec<String>,
}

pub(crate) fn format_chat_logprobs(
    tokenizer: &Tokenizer,
    eos_ids: &[u32],
    entries: &[TokenLogprob],
) -> ChatLogprobs {
    let mut content = Vec::with_capacity(entries.len());
    for entry in entries {
        if eos_ids.contains(&entry.token_id) {
            continue;
        }
        let (token, bytes) = tokenizer.token_logprob_piece(entry.token_id);
        let mut top_logprobs = Vec::with_capacity(entry.top_logprobs.len());
        for &(alt_id, alt_lp) in &entry.top_logprobs {
            let (alt_tok, alt_bytes) = tokenizer.token_logprob_piece(alt_id);
            top_logprobs.push(TopLogprobEntry {
                token: alt_tok,
                logprob: alt_lp,
                bytes: alt_bytes,
            });
        }
        content.push(ContentLogprob {
            token,
            logprob: entry.logprob,
            bytes,
            top_logprobs,
        });
    }
    ChatLogprobs { content }
}

pub(crate) fn format_completion_logprobs(
    tokenizer: &Tokenizer,
    eos_ids: &[u32],
    entries: &[TokenLogprob],
    offset: &mut usize,
) -> CompletionLogprobs {
    let mut text_offset = Vec::with_capacity(entries.len());
    let mut token_logprobs = Vec::with_capacity(entries.len());
    let mut top_logprobs = Vec::with_capacity(entries.len());
    let mut tokens = Vec::with_capacity(entries.len());
    for entry in entries {
        if eos_ids.contains(&entry.token_id) {
            continue;
        }
        let (token, _) = tokenizer.token_logprob_piece(entry.token_id);
        text_offset.push(*offset);
        *offset += token.len();
        token_logprobs.push(entry.logprob);
        let mut alt_map = BTreeMap::new();
        for &(alt_id, alt_lp) in &entry.top_logprobs {
            let (alt_tok, _) = tokenizer.token_logprob_piece(alt_id);
            alt_map.insert(alt_tok, alt_lp);
        }
        top_logprobs.push(alt_map);
        tokens.push(token);
    }
    CompletionLogprobs {
        text_offset,
        token_logprobs,
        top_logprobs,
        tokens,
    }
}

#[derive(Serialize)]
struct Choice {
    index: u32,
    message: ResponseMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChatLogprobs>,
    finish_reason: &'static str,
}

pub(crate) struct ChatChoiceSpec {
    pub(crate) index: u32,
    pub(crate) parts: ReplyParts,
    pub(crate) finish: FinishReason,
    pub(crate) logprobs: Option<ChatLogprobs>,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    engine: String,
    choices: Vec<Choice>,
    usage: Usage,
}

impl ChatCompletion {
    #[cfg(test)]
    pub(crate) fn new(
        head: &ReplyHead,
        parts: ReplyParts,
        finish: FinishReason,
        usage: Usage,
    ) -> Self {
        Self::from_choices(
            head,
            vec![ChatChoiceSpec {
                index: 0,
                parts,
                finish,
                logprobs: None,
            }],
            usage,
        )
    }

    pub(crate) fn from_choices(
        head: &ReplyHead,
        choices: Vec<ChatChoiceSpec>,
        usage: Usage,
    ) -> Self {
        let choices = choices
            .into_iter()
            .map(|c| {
                let content = if c.parts.content.is_empty() && !c.parts.tool_calls.is_empty() {
                    None
                } else {
                    Some(c.parts.content)
                };
                Choice {
                    index: c.index,
                    message: ResponseMessage {
                        role: "assistant",
                        content,
                        reasoning_content: (!c.parts.reasoning.is_empty())
                            .then_some(c.parts.reasoning),
                        tool_calls: c.parts.tool_calls,
                    },
                    logprobs: c.logprobs,
                    finish_reason: c.finish.as_str(),
                }
            })
            .collect();
        Self {
            id: head.id.clone(),
            object: "chat.completion",
            created: head.created,
            model: head.model.clone(),
            engine: head.engine.clone(),
            choices,
            usage,
        }
    }
}

/// The fields that every reply and every chunk of one request share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReplyHead {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) engine: String,
}

impl ReplyHead {
    /// The prefix of the tool call ids of this reply. It derives from the completion id.
    /// The tool-call parser appends the index of each call to it.
    pub(crate) fn call_prefix(&self) -> String {
        format!("call_{}_", self.id.trim_start_matches("chatcmpl-"))
    }
}

#[derive(Serialize)]
struct ToolCallDelta {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    function: ToolCallFunctionDelta,
}

#[derive(Serialize)]
struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,
}

#[derive(Default, Serialize)]
struct ChoiceDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCallDelta>,
}

#[derive(Serialize)]
struct ChunkChoice {
    index: u32,
    delta: ChoiceDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChatLogprobs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
}

/// The `ChatCompletionChunk` schema.
#[derive(Serialize)]
pub(crate) struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    engine: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

impl ChatCompletionChunk {
    #[cfg(test)]
    pub(crate) fn role(head: &ReplyHead) -> Self {
        Self::role_at(head, 0)
    }

    pub(crate) fn role_at(head: &ReplyHead, index: u32) -> Self {
        Self::build(
            head,
            index,
            ChoiceDelta {
                role: Some("assistant"),
                content: Some(String::new()),
                ..ChoiceDelta::default()
            },
            None,
            None,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn content(head: &ReplyHead, text: String) -> Self {
        Self::content_with(head, 0, text, None)
    }

    pub(crate) fn content_with(
        head: &ReplyHead,
        index: u32,
        text: String,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        Self::build(
            head,
            index,
            ChoiceDelta {
                content: Some(text),
                ..ChoiceDelta::default()
            },
            logprobs,
            None,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn reasoning(head: &ReplyHead, text: String) -> Self {
        Self::reasoning_with(head, 0, text, None)
    }

    pub(crate) fn reasoning_with(
        head: &ReplyHead,
        index: u32,
        text: String,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        Self::build(
            head,
            index,
            ChoiceDelta {
                reasoning_content: Some(text),
                ..ChoiceDelta::default()
            },
            logprobs,
            None,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn tool_call_start(head: &ReplyHead, index: u32, id: String, name: String) -> Self {
        Self::tool_call_start_at(head, 0, index, id, name)
    }

    pub(crate) fn tool_call_start_at(
        head: &ReplyHead,
        choice_index: u32,
        index: u32,
        id: String,
        name: String,
    ) -> Self {
        Self::tool_call_at(
            head,
            choice_index,
            ToolCallDelta {
                index,
                id: Some(id),
                kind: Some("function"),
                function: ToolCallFunctionDelta {
                    name: Some(name),
                    arguments: Some(String::new()),
                },
            },
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn tool_call_arguments(head: &ReplyHead, index: u32, arguments: String) -> Self {
        Self::tool_call_arguments_at(head, 0, index, arguments, None)
    }

    pub(crate) fn tool_call_arguments_at(
        head: &ReplyHead,
        choice_index: u32,
        index: u32,
        arguments: String,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        Self::tool_call_at(
            head,
            choice_index,
            ToolCallDelta {
                index,
                id: None,
                kind: None,
                function: ToolCallFunctionDelta {
                    name: None,
                    arguments: Some(arguments),
                },
            },
            logprobs,
        )
    }

    #[cfg(test)]
    pub(crate) fn last(head: &ReplyHead, finish: FinishReason, usage: Usage) -> Self {
        Self::last_with(head, 0, finish, Some(usage), None)
    }

    pub(crate) fn last_with(
        head: &ReplyHead,
        index: u32,
        finish: FinishReason,
        usage: Option<Usage>,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        Self::build(
            head,
            index,
            ChoiceDelta::default(),
            logprobs,
            Some(finish.as_str()),
            usage,
        )
    }

    pub(crate) fn usage_chunk(head: &ReplyHead, usage: Usage) -> Self {
        Self {
            id: head.id.clone(),
            object: "chat.completion.chunk",
            created: head.created,
            model: head.model.clone(),
            engine: head.engine.clone(),
            choices: Vec::new(),
            usage: Some(usage),
        }
    }

    fn tool_call_at(
        head: &ReplyHead,
        choice_index: u32,
        call: ToolCallDelta,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        Self::build(
            head,
            choice_index,
            ChoiceDelta {
                tool_calls: vec![call],
                ..ChoiceDelta::default()
            },
            logprobs,
            None,
            None,
        )
    }

    fn build(
        head: &ReplyHead,
        index: u32,
        delta: ChoiceDelta,
        logprobs: Option<ChatLogprobs>,
        finish_reason: Option<&'static str>,
        usage: Option<Usage>,
    ) -> Self {
        Self {
            id: head.id.clone(),
            object: "chat.completion.chunk",
            created: head.created,
            model: head.model.clone(),
            engine: head.engine.clone(),
            choices: vec![ChunkChoice {
                index,
                delta,
                logprobs,
                finish_reason,
            }],
            usage,
        }
    }
}

pub(crate) struct TextChoiceSpec {
    pub(crate) index: u32,
    pub(crate) text: String,
    pub(crate) logprobs: Option<CompletionLogprobs>,
    pub(crate) finish: Option<FinishReason>,
}

#[derive(Serialize)]
struct TextChoice {
    index: u32,
    text: String,
    logprobs: Option<CompletionLogprobs>,
    finish_reason: Option<&'static str>,
}

/// The reply of `POST /v1/completions`, and its stream chunks: both have the `text_completion`
/// shape. A chunk has no usage, except the last one.
#[derive(Serialize)]
pub(crate) struct Completion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    engine: String,
    choices: Vec<TextChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

impl Completion {
    pub(crate) fn from_choices(
        head: &ReplyHead,
        choices: Vec<TextChoiceSpec>,
        usage: Usage,
    ) -> Self {
        Self {
            id: head.id.clone(),
            object: "text_completion",
            created: head.created,
            model: head.model.clone(),
            engine: head.engine.clone(),
            choices: choices
                .into_iter()
                .map(|c| TextChoice {
                    index: c.index,
                    text: c.text,
                    logprobs: c.logprobs,
                    finish_reason: c.finish.map(FinishReason::as_str),
                })
                .collect(),
            usage: Some(usage),
        }
    }

    pub(crate) fn chunk_with(
        head: &ReplyHead,
        index: u32,
        text: String,
        logprobs: Option<CompletionLogprobs>,
    ) -> Self {
        Self::build(head, index, text, logprobs, None, None)
    }

    pub(crate) fn last_with(
        head: &ReplyHead,
        index: u32,
        finish: FinishReason,
        usage: Option<Usage>,
        logprobs: Option<CompletionLogprobs>,
    ) -> Self {
        Self::build(
            head,
            index,
            String::new(),
            logprobs,
            Some(finish.as_str()),
            usage,
        )
    }

    fn build(
        head: &ReplyHead,
        index: u32,
        text: String,
        logprobs: Option<CompletionLogprobs>,
        finish_reason: Option<&'static str>,
        usage: Option<Usage>,
    ) -> Self {
        Self {
            id: head.id.clone(),
            object: "text_completion",
            created: head.created,
            model: head.model.clone(),
            engine: head.engine.clone(),
            choices: vec![TextChoice {
                index,
                text,
                logprobs,
                finish_reason,
            }],
            usage,
        }
    }
}

/// The `EngineError` schema: why an engine is in state `error` or
/// `native-failed`. This travels only on the authenticated models
/// surface; inference error responses keep their opaque form
/// (`server::error::BACKEND_MESSAGE`), and the public `/ready` route
/// still names states without causes. The text is engine-generated
/// (paths, byte counts, backend statuses): it never carries request
/// content or credentials, which no load path receives.
#[derive(Serialize)]
pub(crate) struct EngineErrorInfo {
    /// The stable code shared with HTTP error responses
    /// (`EngError::code`), or `internal_error` for panics.
    pub(crate) code: &'static str,
    /// Where it failed: `load`, `admission`, `configuration`, `runtime`,
    /// `internal`, or a backend operation name.
    pub(crate) stage: String,
    pub(crate) message: String,
    /// `after_correction`: fix the named cause, then start again (this
    /// build has no in-place engine restart). `unknown`: no evidence
    /// retrying helps.
    pub(crate) retry: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) suggestion: Option<&'static str>,
}

/// The `Engine` schema.
#[derive(Serialize)]
pub(crate) struct EngineInfo {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) state: &'static str,
    /// The phase the engine's start code last announced — present only
    /// while `state` is `loading`; a ready or failed engine has no
    /// stage. The names come from the family's own start phases (for
    /// example `loading weights`); there is no percentage and no
    /// invented sequence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) load_stage: Option<&'static str>,
    /// Present only when a failure has been recorded for this engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<EngineErrorInfo>,
}

#[derive(Serialize)]
pub(crate) struct Model {
    pub(crate) id: String,
    object: &'static str,
    pub(crate) created: u64,
    owned_by: &'static str,
    pub(crate) engines: Vec<EngineInfo>,
}

impl Model {
    pub(crate) fn new(id: String, created: u64, engines: Vec<EngineInfo>) -> Self {
        Self {
            id,
            object: "model",
            created,
            owned_by: "local",
            engines,
        }
    }
}

#[derive(Serialize)]
pub(crate) struct ModelList {
    object: &'static str,
    pub(crate) data: Vec<Model>,
}

impl ModelList {
    pub(crate) fn new(data: Vec<Model>) -> Self {
        Self {
            object: "list",
            data,
        }
    }
}

/// The names follow `server.md`.
pub(crate) fn state_name(state: EngineState) -> &'static str {
    match state {
        EngineState::Loading => "loading",
        EngineState::Ready => "ready",
        EngineState::Busy => "busy",
        EngineState::Error => "error",
        EngineState::Stopped => "stopped",
        EngineState::NativeFailed => "native-failed",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ChatCompletion, ChatCompletionChunk, EngineErrorInfo, EngineInfo, FinishReason, Model,
        ModelList, ReplyHead, ReplyParts, ToolCall, Usage, cache_fields_enabled, state_name,
        usage_json_with,
    };
    use crate::sched::worker::EngineState;
    use crate::server::contract::{assert_pointer, assert_schema};
    use crate::server::testkit;
    use serde_json::{Value, json, to_value};

    fn head() -> ReplyHead {
        ReplyHead {
            id: "chatcmpl-0000000000000001".to_string(),
            created: 1_790_000_000,
            model: "fake-model".to_string(),
            engine: "e1".to_string(),
        }
    }

    fn value<T: serde::Serialize>(item: &T) -> Value {
        to_value(item).expect("serialize")
    }

    fn text_parts(text: &str) -> ReplyParts {
        ReplyParts {
            content: text.to_string(),
            ..ReplyParts::default()
        }
    }

    fn call() -> ToolCall {
        ToolCall::new(
            "call_1".to_string(),
            "add".to_string(),
            "{\"a\":1}".to_string(),
        )
    }

    #[test]
    fn the_tool_call_prefix_derives_from_the_completion_id() {
        assert_eq!(head().call_prefix(), "call_0000000000000001_");
    }

    /// R4 pin: with the cache fields on (the on default, or the switch), the chat
    /// usage carries prompt_tokens_details.cached_tokens = reused and
    /// keeps the flat fields unchanged.
    #[test]
    fn the_usage_carries_cached_tokens_when_the_cache_fields_are_on() {
        let usage = usage_json_with(&Usage::new(21, 7, 14), true);
        assert_eq!(
            usage,
            json!({
                "prompt_tokens": 21,
                "completion_tokens": 7,
                "total_tokens": 28,
                "reused_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 14},
            })
        );
    }

    /// R7 pin: with the switch forcing legacy (any value but the exact
    /// 1/true/on, `0` included) the usage keeps
    /// today's exact bytes — no details key at all (to_string, not Value
    /// equality — object order is part of the pin).
    #[test]
    fn the_usage_drops_the_details_when_the_cache_fields_are_off() {
        assert_eq!(
            usage_json_with(&Usage::new(21, 7, 14), false).to_string(),
            r#"{"prompt_tokens":21,"completion_tokens":7,"total_tokens":28,"reused_tokens":14}"#,
        );
    }

    #[test]
    fn the_cache_fields_enable_only_on_the_exact_values() {
        assert!(cache_fields_enabled("1"));
        assert!(cache_fields_enabled("true"));
        assert!(cache_fields_enabled("on"));
        assert!(!cache_fields_enabled(""));
        assert!(!cache_fields_enabled("0"));
        assert!(!cache_fields_enabled("yes"));
        assert!(!cache_fields_enabled("TRUE"));
    }

    #[test]
    fn usage_totals_prompt_and_completion_tokens() {
        let usage = usage_json_with(&Usage::new(7, 5, 2), true);
        assert_eq!(
            usage,
            json!({
                "prompt_tokens": 7,
                "completion_tokens": 5,
                "total_tokens": 12,
                "reused_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 2},
            })
        );
        assert_schema("Usage", &usage);
    }

    /// The chat clamp, pinned: reused ABOVE prompt (a hostile or buggy
    /// counter) reports cached_tokens == prompt, never the raw reused
    /// value — removing the `.min()` fails this test alone.
    #[test]
    fn cached_tokens_never_exceed_the_prompt() {
        let usage = usage_json_with(&Usage::new(5, 1, 9), true);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 5);
        assert_eq!(usage["reused_tokens"], 9);
        assert_schema("Usage", &usage);
    }

    /// Wiring (child env): an unset variable leaves the switch at the
    /// shipped default — the split shapes a deploy sees without the
    /// variable. The check runs in a fresh child with the variable
    /// REMOVED, so an ambient setting in this test process cannot mask
    /// the default; the child prints a sentinel and the parent also
    /// requires the runner's own `1 passed` line, so a child that runs
    /// zero tests cannot pass (decoder.rs re-exec pattern). The literal
    /// name assert at the top of this test, before the child branch, is
    /// the misspelling tripwire.
    #[test]
    fn the_switch_default_and_zero_run_in_fresh_children() {
        assert_eq!(super::CACHE_USAGE_VAR, "ENGINESRV_CACHE_USAGE");
        const CHILD: &str = "ENGINESRV_TEST_CACHE_USAGE_CHILD";
        if let Some(mode) = std::env::var_os(CHILD) {
            if mode == "zero" {
                assert!(
                    !super::cache_fields_on(),
                    "ENGINESRV_CACHE_USAGE=0 must force the legacy shapes"
                );
                println!("child-zero-off-ok");
                return;
            }
            if mode == "nonunicode" {
                assert!(
                    !super::cache_fields_on(),
                    "a non-Unicode variable value is a set variable: it must force the legacy shapes, not fall to the on default"
                );
                println!("child-nonunicode-off-ok");
                return;
            }
            // The default child asserts the shipped state via
            // cache_fields_on() AND the constant itself: an accidental
            // constant flip without the matching literal update fails here.
            assert!(
                super::cache_fields_on() && super::CACHE_USAGE_DEFAULT,
                "unset switch and the constant must both be the shipped on default"
            );
            println!("child-default-on-ok");
            return;
        }
        let tail = module_path!().split_once("::").unwrap().1;
        testkit::child_env_check(
            &format!(
                "{}::the_switch_default_and_zero_run_in_fresh_children",
                tail
            ),
            (CHILD, "1"),
            None,
            "child-default-on-ok",
        );
        testkit::child_env_check(
            &format!(
                "{}::the_switch_default_and_zero_run_in_fresh_children",
                tail
            ),
            (CHILD, "zero"),
            Some("0"),
            "child-zero-off-ok",
        );
        // Only a Unix child can carry a non-UTF-8 environment value, so
        // the non-Unicode arm is honestly Unix-only; other platforms
        // cover the empty value in the battery test below.
        #[cfg(unix)]
        testkit::child_env_check_raw(
            &format!(
                "{}::the_switch_default_and_zero_run_in_fresh_children",
                tail
            ),
            (CHILD, "nonunicode"),
            {
                use std::os::unix::ffi::OsStrExt;
                std::ffi::OsStr::from_bytes(b"\xff\xfe")
            },
            "child-nonunicode-off-ok",
        );
    }

    /// The value battery: every exact enable value turns the fields on,
    /// every other setting — empty, padded, case variants, garbage —
    /// forces legacy through the REAL environment, so a parser change
    /// like treating an empty value as unset (falling to the on
    /// default) fails here.
    #[test]
    fn only_the_exact_enable_values_turn_the_fields_on_in_children() {
        const CHILD: &str = "ENGINESRV_TEST_CACHE_USAGE_BATTERY_CHILD";
        if let Some(mode) = std::env::var_os(CHILD) {
            let expect_on = match mode.to_str() {
                Some("e1" | "etrue" | "eon") => true,
                Some("eempty" | "eTRUE" | "epad1" | "efalse" | "eoff" | "epad0" | "eyes") => false,
                Some(_) => unreachable!("unknown battery mode"),
                None => unreachable!("non-Unicode battery mode"),
            };
            assert_eq!(
                super::cache_fields_on(),
                expect_on,
                "ENGINESRV_CACHE_USAGE must be exactly 1/true/on to enable"
            );
            println!("child-battery-ok");
            return;
        }
        let tail = module_path!().split_once("::").unwrap().1;
        let selector = format!(
            "{}::only_the_exact_enable_values_turn_the_fields_on_in_children",
            tail
        );
        for mode in [
            "e1", "etrue", "eon", "eempty", "eTRUE", "epad1", "efalse", "eoff", "epad0", "eyes",
        ] {
            let value = match mode {
                "e1" => "1",
                "etrue" => "true",
                "eon" => "on",
                "eempty" => "",
                "eTRUE" => "TRUE",
                "epad1" => " 1 ",
                "efalse" => "false",
                "eoff" => "off",
                "epad0" => " 0 ",
                "eyes" => "yes",
                _ => unreachable!(),
            };
            testkit::child_env_check(&selector, (CHILD, mode), Some(value), "child-battery-ok");
        }
    }

    /// The switch's byte effect through the real environment, in fresh
    /// children — chat-path serialization both ways. OFF sets the exact
    /// 0 value; ON sets the exact enable value (the unset default is
    /// the ON shape, pinned by the default test). Each child prints a
    /// sentinel; each parent requires `1 passed`.
    #[test]
    fn the_switch_shapes_the_chat_usage_bytes_through_the_environment() {
        const CHILD: &str = "ENGINESRV_TEST_CACHE_USAGE_SHAPES_CHILD";
        if let Some(mode) = std::env::var_os(CHILD) {
            let bytes = serde_json::to_string(&Usage::new(21, 5, 14)).unwrap();
            if mode == "off" {
                assert_eq!(
                    bytes,
                    r#"{"prompt_tokens":21,"completion_tokens":5,"total_tokens":26,"reused_tokens":14}"#,
                    "ENGINESRV_CACHE_USAGE=0 must serialize the legacy flat bytes"
                );
            } else {
                assert_eq!(
                    bytes,
                    r#"{"prompt_tokens":21,"completion_tokens":5,"total_tokens":26,"reused_tokens":14,"prompt_tokens_details":{"cached_tokens":14}}"#,
                    "enabled environment must serialize the details bytes"
                );
            }
            println!("child-shapes-{mode:?}-ok");
            return;
        }
        for (mode, cache) in [("off", "0"), ("on", "1")] {
            // "0"/"1" explicit, never env_remove: these children pin the
            // OFF and ON shapes, not the default, so flipping the shipped
            // default cannot break them (the fresh-env default child is
            // the only flip tripwire).
            testkit::child_env_check(
                &format!(
                    "{}::the_switch_shapes_the_chat_usage_bytes_through_the_environment",
                    module_path!().split_once("::").unwrap().1
                ),
                (CHILD, mode),
                Some(cache),
                &format!("child-shapes-\"{mode}\"-ok"),
            );
        }
    }

    #[test]
    fn usage_total_saturates_instead_of_wrapping() {
        let usage = value(&Usage::new(u32::MAX, 1, 0));
        assert_eq!(usage["total_tokens"], u32::MAX);
    }

    #[test]
    fn a_completion_matches_the_contract_and_carries_the_text() {
        let completion = ChatCompletion::new(
            &head(),
            text_parts("hello"),
            FinishReason::Length,
            Usage::new(3, 1, 0),
        );
        let body = value(&completion);
        assert_schema("ChatCompletion", &body);
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["engine"], "e1");
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(body["choices"][0]["message"]["content"], "hello");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["total_tokens"], 4);
        let message = &body["choices"][0]["message"];
        assert!(message.get("reasoning_content").is_none(), "{message}");
        assert!(message.get("tool_calls").is_none(), "{message}");
    }

    #[test]
    fn a_completion_carries_the_reasoning_apart_from_the_content() {
        let parts = ReplyParts {
            content: "42".to_string(),
            reasoning: "think first".to_string(),
            tool_calls: Vec::new(),
        };
        let completion =
            ChatCompletion::new(&head(), parts, FinishReason::Stop, Usage::new(1, 1, 0));
        let body = value(&completion);
        assert_schema("ChatCompletion", &body);
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"], "42");
        assert_eq!(message["reasoning_content"], "think first");
    }

    #[test]
    fn a_completion_with_tool_calls_has_null_content_and_the_calls() {
        let parts = ReplyParts {
            content: String::new(),
            reasoning: String::new(),
            tool_calls: vec![call()],
        };
        let completion =
            ChatCompletion::new(&head(), parts, FinishReason::ToolCalls, Usage::new(1, 1, 0));
        let body = value(&completion);
        assert_schema("ChatCompletion", &body);
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], Value::Null);
        assert_eq!(
            choice["message"]["tool_calls"],
            json!([{"id": "call_1", "type": "function",
                    "function": {"name": "add", "arguments": "{\"a\":1}"}}])
        );
    }

    #[test]
    fn text_before_a_tool_call_stays_in_the_content() {
        let parts = ReplyParts {
            content: "Let me add.".to_string(),
            reasoning: String::new(),
            tool_calls: vec![call()],
        };
        let completion =
            ChatCompletion::new(&head(), parts, FinishReason::ToolCalls, Usage::new(1, 1, 0));
        assert_eq!(
            value(&completion)["choices"][0]["message"]["content"],
            "Let me add."
        );
    }

    #[test]
    fn the_role_chunk_carries_the_role_and_empty_content() {
        let chunk = value(&ChatCompletionChunk::role(&head()));
        assert_schema("ChatCompletionChunk", &chunk);
        assert_eq!(
            chunk["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["id"], "chatcmpl-0000000000000001");
    }

    #[test]
    fn content_and_reasoning_chunks_omit_the_role_and_use_their_own_field() {
        let content = value(&ChatCompletionChunk::content(&head(), "llo".to_string()));
        let reasoning = value(&ChatCompletionChunk::reasoning(&head(), "hmm".to_string()));
        assert_schema("ChatCompletionChunk", &content);
        assert_schema("ChatCompletionChunk", &reasoning);
        assert_eq!(content["choices"][0]["delta"], json!({"content": "llo"}));
        assert_eq!(
            reasoning["choices"][0]["delta"],
            json!({"reasoning_content": "hmm"})
        );
    }

    #[test]
    fn a_text_chunk_has_neither_finish_reason_nor_usage() {
        let chunk = value(&ChatCompletionChunk::content(&head(), "x".to_string()));
        assert!(
            chunk["choices"][0].get("finish_reason").is_none(),
            "{chunk}"
        );
        assert!(chunk.get("usage").is_none(), "{chunk}");
    }

    #[test]
    fn a_tool_call_streams_as_a_start_entry_and_an_arguments_entry() {
        let start = value(&ChatCompletionChunk::tool_call_start(
            &head(),
            0,
            "call_1".to_string(),
            "add".to_string(),
        ));
        let arguments = value(&ChatCompletionChunk::tool_call_arguments(
            &head(),
            0,
            "{\"a\":1}".to_string(),
        ));
        assert_schema("ChatCompletionChunk", &start);
        assert_schema("ChatCompletionChunk", &arguments);
        assert_eq!(
            start["choices"][0]["delta"]["tool_calls"],
            json!([{"index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "add", "arguments": ""}}])
        );
        assert_eq!(
            arguments["choices"][0]["delta"]["tool_calls"],
            json!([{"index": 0, "function": {"arguments": "{\"a\":1}"}}])
        );
    }

    #[test]
    fn the_last_chunk_has_an_empty_delta_the_finish_reason_and_the_usage() {
        let chunk = value(&ChatCompletionChunk::last(
            &head(),
            FinishReason::ToolCalls,
            Usage::new(3, 2, 0),
        ));
        assert_schema("ChatCompletionChunk", &chunk);
        assert_eq!(chunk["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(chunk["choices"][0]["delta"], json!({}));
        assert_eq!(chunk["usage"]["completion_tokens"], 2);
        assert_eq!(chunk["usage"]["total_tokens"], 5);
    }

    #[test]
    fn a_loading_engine_carries_its_stage_and_ready_ones_do_not() {
        let loading = vec![EngineInfo {
            id: "e1".to_string(),
            model: "fake-model".to_string(),
            state: state_name(EngineState::Loading),
            load_stage: Some("loading weights"),
            error: None,
        }];
        let body = serde_json::to_value(ModelList::new(vec![Model::new(
            "fake-model".to_string(),
            1,
            loading,
        )]))
        .expect("serialize");
        assert_eq!(
            body["data"][0]["engines"][0]["load_stage"],
            "loading weights"
        );
        assert_schema("Engine", &body["data"][0]["engines"][0]);

        let ready = vec![EngineInfo {
            id: "e1".to_string(),
            model: "fake-model".to_string(),
            state: state_name(EngineState::Ready),
            load_stage: None,
            error: None,
        }];
        let body = serde_json::to_value(ModelList::new(vec![Model::new(
            "fake-model".to_string(),
            1,
            ready,
        )]))
        .expect("serialize");
        assert!(
            body["data"][0]["engines"][0].get("load_stage").is_none(),
            "a ready engine has no stage: {body}"
        );
        assert_schema("Engine", &body["data"][0]["engines"][0]);
    }

    #[test]
    fn a_failed_engine_matches_the_engine_error_schema() {
        let engines = vec![EngineInfo {
            id: "e1".to_string(),
            model: "fake-model".to_string(),
            state: state_name(EngineState::Error),
            load_stage: None,
            error: Some(EngineErrorInfo {
                code: "memory_plan",
                stage: "admission".to_string(),
                message: "engine load failed: needs 100 bytes".to_string(),
                retry: "after_correction",
                suggestion: Some("free memory or lower the context"),
            }),
        }];
        let list = ModelList::new(vec![Model::new(
            "fake-model".to_string(),
            1_790_000_000,
            engines,
        )]);
        let body = value(&list);
        assert_pointer(
            "/paths/~1v1~1models/get/responses/200/content/application~1json/schema",
            &body,
        );
        assert_eq!(
            body["data"][0]["engines"][0]["error"]["code"],
            "memory_plan"
        );
    }

    #[test]
    fn the_model_list_matches_the_models_response_schema() {
        let engines = vec![EngineInfo {
            id: "e1".to_string(),
            model: "fake-model".to_string(),
            state: state_name(EngineState::Ready),
            load_stage: None,
            error: None,
        }];
        let list = ModelList::new(vec![Model::new(
            "fake-model".to_string(),
            1_790_000_000,
            engines,
        )]);
        let body = value(&list);
        assert_pointer(
            "/paths/~1v1~1models/get/responses/200/content/application~1json/schema",
            &body,
        );
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"][0]["object"], "model");
        assert_eq!(body["data"][0]["owned_by"], "local");
        assert_eq!(body["data"][0]["engines"][0]["state"], "ready");
    }

    #[test]
    fn every_engine_state_has_a_name_that_the_contract_accepts() {
        let rows = [
            (EngineState::Loading, "loading"),
            (EngineState::Ready, "ready"),
            (EngineState::Busy, "busy"),
            (EngineState::Error, "error"),
            (EngineState::Stopped, "stopped"),
            (EngineState::NativeFailed, "native-failed"),
        ];
        for (state, name) in rows {
            assert_eq!(state_name(state), name);
            assert_schema("Engine", &json!({"id": "e1", "model": "m", "state": name}));
        }
    }
}
