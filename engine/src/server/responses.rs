//! Stateless OpenAI Responses API handler: `POST /v1/responses`.
//!
//! Contract: `api/openapi.yaml` (`POST /v1/responses`).
//! Only stateless requests (`store: false` or omitted, no `previous_response_id`) are served.
//! Requests are normalized into [`ChatInput`] and dispatched through the shared `chat::submit`
//! pipeline so tokenization, prefix reuse, scheduling, and sampling stay unified across routes.

use super::auth::TenantId;
use super::chat;
use super::error::ServerError;
use super::messages::{ParsedToolChoice, bad, optional_string, required_string};
use super::pieces::Piece;
use super::reply::{RunningJob, Step, collect_pieces};
use super::state::AppState;
use super::validate::{
    ChatInput, RequestedSampling, build_tool_constraint, json_object, logit_bias_field,
    penalty_field, seed_field,
};
use super::wire::{FinishReason, ReplyHead, Usage, cache_fields_on};
use crate::EngError;
use crate::family::sampler::{SamplingDefaults, SamplingParams};
use crate::tokenizer::{
    OutputConstraintKind, PromptMessage, ReasoningEffort, Role, ThinkingControl, ToolCallSpec,
    ToolSpec, validate_output_constraint,
};
use axum::Extension;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde_json::{Map, Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

/// Default output cap when `max_output_tokens` is omitted.
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 2_048;

pub(crate) async fn responses(
    State(state): State<Arc<AppState>>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    let tenant = TenantId::from_extension(tenant);
    match reply(&state, &tenant, body).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn reply(state: &AppState, tenant: &TenantId, body: Body) -> Result<Response, ServerError> {
    let bytes = chat::read_body(body).await?;
    let input = parse_responses(&bytes)?;
    let stream = input.stream;
    let mut submitted =
        chat::submit_for_tenant(state, input, "POST", "/v1/responses", tenant).await?;
    if stream {
        return Ok(sse_respond(
            submitted.head,
            submitted.running,
            state.keep_alive(),
        ));
    }
    let (pieces, finish, usage) = match collect_pieces(&mut submitted.running).await {
        Ok(done) => done,
        Err(error) => {
            return Ok(error.into_response_with_usage(&submitted.running.partial_usage()));
        }
    };
    let response = build_response_object(&submitted.head, &pieces, finish, usage);
    Ok(Json(response).into_response())
}

/// Parses and validates a stateless `POST /v1/responses` JSON request body into a [`ChatInput`].
pub(crate) fn parse_responses(body: &[u8]) -> Result<ChatInput, ServerError> {
    let object = &json_object(body)?;

    // Enforce stateless-only contract explicitly before any further work.
    match object.get("store") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => {}
        Some(Value::Bool(true)) => {
            return Err(bad(
                "store: true is not supported; only stateless (store: false) requests are supported",
            ));
        }
        Some(_) => return Err(bad("store must be a boolean")),
    }
    match object.get("previous_response_id") {
        None | Some(Value::Null) => {}
        Some(_) => {
            return Err(bad(
                "previous_response_id is not supported; only stateless (store: false) requests are supported",
            ));
        }
    }

    let model = nullable_string(object, "model", "")?;
    let engine = nullable_string(object, "x-engine", "")?;
    let session = nullable_string(object, "x-session", "")?;
    let instructions = nullable_string(object, "instructions", "")?;

    let mut messages = parse_input(object.get("input"))?;
    fold_instructions_and_leading_system(&mut messages, instructions);
    if messages.is_empty() {
        return Err(bad("input must produce at least one message"));
    }

    let mut tools = parse_response_tools(object.get("tools"))?;
    let tool_choice = parse_response_tool_choice(object.get("tool_choice"))?;
    if tool_choice == ParsedToolChoice::None {
        tools.clear();
    }
    let tool_constraint = build_tool_constraint(&tool_choice, &tools)?;
    let text_constraint = parse_response_text_format(object.get("text"))?;
    let constraint = match (text_constraint, tool_constraint) {
        (Some(_), Some(_)) => {
            return Err(bad(
                "text.format json constraints cannot be combined with forced tool_choice",
            ));
        }
        (Some(c), None) | (None, Some(c)) => {
            validate_output_constraint(&c).map_err(|err| bad(err.0))?;
            Some(c)
        }
        (None, None) => None,
    };

    let seed = seed_field(object.get("seed"))?;
    let presence_penalty = penalty_field(object, "presence_penalty")?;
    let frequency_penalty = penalty_field(object, "frequency_penalty")?;
    let logit_bias = logit_bias_field(object)?;
    let sampling = RequestedSampling {
        temperature: nullable_number(object, "temperature")?,
        top_p: nullable_number(object, "top_p")?,
        top_k: nullable_count(object, "top_k", 0)?,
        presence_penalty,
        frequency_penalty,
        min_p: nullable_number(object, "min_p")?,
        typical_p: nullable_number(object, "typical_p")?,
        repetition_penalty: nullable_number(object, "repetition_penalty")?,
        logit_bias,
        seed,
        logprobs_top_k: None,
    };
    SamplingParams::from_request(
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        &SamplingDefaults::CONTRACT,
    )?
    .with_penalties(
        sampling.presence_penalty.unwrap_or(0.0),
        sampling.frequency_penalty.unwrap_or(0.0),
    )?
    .with_extensions(
        sampling.min_p.unwrap_or(0.0),
        sampling.typical_p.unwrap_or(1.0),
        sampling.repetition_penalty.unwrap_or(1.0),
    )?;
    let thinking = parse_reasoning(object.get("reasoning"))?;

    let (max_tokens, max_tokens_source) = match nullable_count(object, "max_output_tokens", 1)? {
        Some(limit) => (
            u32::try_from(limit).unwrap_or(u32::MAX),
            "max_output_tokens",
        ),
        None => (DEFAULT_MAX_OUTPUT_TOKENS, "default"),
    };

    let stream = nullable_flag(object, "stream")?;
    let stops = nullable_stops(object.get("stop"))?;
    let min_tokens = nullable_count(object, "min_tokens", 0)?.unwrap_or(0);
    let min_tokens = u32::try_from(min_tokens).unwrap_or(u32::MAX);
    if min_tokens > max_tokens {
        return Err(bad("min_tokens must not exceed max_output_tokens"));
    }

    Ok(ChatInput {
        model,
        engine,
        session,
        messages,
        tools,
        thinking,
        stops,
        sampling,
        max_tokens,
        min_tokens,
        max_tokens_source,
        stream,
        stream_include_usage: true,
        n: 1,
        constraint,
        sample_trace: false,
    })
}

fn nullable_string(
    object: &Map<String, Value>,
    field: &str,
    at: &str,
) -> Result<Option<String>, ServerError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(bad(format!("{at}{field} must be a string"))),
    }
}

fn nullable_number(object: &Map<String, Value>, field: &str) -> Result<Option<f64>, ServerError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => Ok(num.as_f64()),
        Some(_) => Err(bad(format!("{field} must be a number"))),
    }
}

fn nullable_count(
    object: &Map<String, Value>,
    field: &str,
    minimum: u64,
) -> Result<Option<u64>, ServerError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => match num.as_u64() {
            Some(found) if found >= minimum => Ok(Some(found)),
            _ => Err(bad(format!(
                "{field} must be an integer of at least {minimum}"
            ))),
        },
        Some(_) => Err(bad(format!(
            "{field} must be an integer of at least {minimum}"
        ))),
    }
}

fn nullable_flag(object: &Map<String, Value>, field: &str) -> Result<bool, ServerError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(v)) => Ok(*v),
        Some(_) => Err(bad(format!("{field} must be a boolean"))),
    }
}

fn nullable_stops(value: Option<&Value>) -> Result<Vec<String>, ServerError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad(format!("stop[{index}] must be a string")))
            })
            .collect(),
        Some(_) => Err(bad("stop must be an array of strings")),
    }
}

fn parse_reasoning(value: Option<&Value>) -> Result<ThinkingControl, ServerError> {
    let Some(value) = value else {
        return Ok(ThinkingControl::DEFAULT);
    };
    if value.is_null() {
        return Ok(ThinkingControl::DEFAULT);
    }
    let object = value
        .as_object()
        .ok_or_else(|| bad("reasoning must be an object"))?;
    if let Some(summary) = nullable_string(object, "summary", "reasoning.")?
        && !matches!(summary.as_str(), "auto" | "concise" | "detailed")
    {
        return Err(bad("reasoning.summary must be auto, concise, or detailed"));
    }
    match nullable_string(object, "effort", "reasoning.")?.as_deref() {
        None => Ok(ThinkingControl::DEFAULT),
        Some(raw) => ReasoningEffort::parse(raw)
            .map(ThinkingControl::with_effort)
            .ok_or_else(|| {
                bad("reasoning.effort must be none, minimal, low, medium, high, or xhigh")
            }),
    }
}

fn parse_input(value: Option<&Value>) -> Result<Vec<PromptMessage>, ServerError> {
    let value = value.ok_or_else(|| bad("input is required"))?;
    match value {
        Value::String(text) => Ok(vec![PromptMessage {
            role: Role::User,
            content: Some(text.clone()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }]),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(bad("input must not be empty"));
            }
            parse_input_items(items)
        }
        _ => Err(bad("input must be a string or an array of input items")),
    }
}

fn flush_pending_reasoning(messages: &mut Vec<PromptMessage>, pending: &mut Option<String>) {
    if let Some(reasoning) = pending.take()
        && !reasoning.is_empty()
    {
        messages.push(PromptMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: Some(reasoning),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        });
    }
}

fn parse_input_items(items: &[Value]) -> Result<Vec<PromptMessage>, ServerError> {
    let mut messages: Vec<PromptMessage> = Vec::new();
    let mut pending_reasoning: Option<String> = None;

    for (index, item) in items.iter().enumerate() {
        let at = format!("input[{index}].");
        let object = item
            .as_object()
            .ok_or_else(|| bad(format!("input[{index}] must be an object")))?;
        let item_type = match optional_string(object, "type", &at)? {
            Some(kind) => kind,
            None if object.contains_key("role") => "message".to_string(),
            None => return Err(bad(format!("{at}type is required"))),
        };
        match item_type.as_str() {
            "message" => {
                let role = match required_string(object, "role", &at)?.as_str() {
                    "system" => Role::System,
                    "developer" => Role::Developer,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    _ => {
                        return Err(bad(format!(
                            "{at}role must be system, developer, user, or assistant"
                        )));
                    }
                };
                let content = parse_message_content(object.get("content"), &at)?;
                if !matches!(role, Role::Assistant) {
                    flush_pending_reasoning(&mut messages, &mut pending_reasoning);
                }
                let reasoning_content = if matches!(role, Role::Assistant) {
                    let direct = nullable_string(object, "reasoning_content", &at)?;
                    match (pending_reasoning.take(), direct) {
                        (Some(mut a), Some(b)) => {
                            if !b.is_empty() {
                                a.push_str(&b);
                            }
                            Some(a)
                        }
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    }
                } else {
                    None
                };
                messages.push(PromptMessage {
                    role,
                    content: Some(content),
                    reasoning_content,
                    name: nullable_string(object, "name", &at)?,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                });
            }
            "reasoning" => {
                let text = extract_reasoning_text(object, &at)?;
                if !text.is_empty() {
                    match &mut pending_reasoning {
                        Some(existing) => existing.push_str(&text),
                        None => pending_reasoning = Some(text),
                    }
                }
            }
            "function_call" => {
                let call_id = match nullable_string(object, "call_id", &at)? {
                    Some(id) => id,
                    None => required_string(object, "id", &at)
                        .map_err(|_| bad(format!("{at}call_id is required")))?,
                };
                let name = required_string(object, "name", &at)?;
                let arguments = required_string(object, "arguments", &at)?;
                let call = ToolCallSpec {
                    id: call_id,
                    name,
                    arguments,
                };
                // Merge consecutive assistant reasoning + message + function_call items into one
                // assistant turn so the rendered prompt stays prefix-stable across tool loops.
                if let Some(last) = messages
                    .last_mut()
                    .filter(|msg| matches!(msg.role, Role::Assistant))
                {
                    if let Some(reasoning) = pending_reasoning.take() {
                        match &mut last.reasoning_content {
                            Some(existing) => existing.push_str(&reasoning),
                            None => last.reasoning_content = Some(reasoning),
                        }
                    }
                    last.tool_calls.push(call);
                } else {
                    messages.push(PromptMessage {
                        role: Role::Assistant,
                        content: None,
                        reasoning_content: pending_reasoning.take(),
                        name: None,
                        tool_call_id: None,
                        tool_calls: vec![call],
                    });
                }
            }
            "function_call_output" => {
                flush_pending_reasoning(&mut messages, &mut pending_reasoning);
                let call_id = required_string(object, "call_id", &at)?;
                let output = match object.get("output") {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Array(parts)) => join_text_parts(parts, &format!("{at}output"))?,
                    None => return Err(bad(format!("{at}output is required"))),
                    Some(_) => {
                        return Err(bad(format!("{at}output must be a string or an array")));
                    }
                };
                messages.push(PromptMessage {
                    role: Role::Tool,
                    content: Some(output),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: Some(call_id),
                    tool_calls: Vec::new(),
                });
            }
            other => {
                return Err(bad(format!(
                    "{at}type must be message, reasoning, function_call, or function_call_output, not {other}"
                )));
            }
        }
    }

    flush_pending_reasoning(&mut messages, &mut pending_reasoning);
    Ok(messages)
}

fn parse_message_content(value: Option<&Value>, at: &str) -> Result<String, ServerError> {
    match value {
        None | Some(Value::Null) => Err(bad(format!("{at}content is required"))),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => join_text_parts(parts, &format!("{at}content")),
        Some(_) => Err(bad(format!("{at}content must be a string or an array"))),
    }
}

fn join_text_parts(parts: &[Value], field_path: &str) -> Result<String, ServerError> {
    let mut joined = String::new();
    for (idx, part) in parts.iter().enumerate() {
        let part_at = format!("{field_path}[{idx}].");
        let object = part
            .as_object()
            .ok_or_else(|| bad(format!("{field_path}[{idx}] must be an object")))?;
        match optional_string(object, "type", &part_at)?.as_deref() {
            Some("input_text" | "output_text" | "text") => {
                let text = required_string(object, "text", &part_at)?;
                joined.push_str(&text);
            }
            Some("refusal") => {
                let refusal = required_string(object, "refusal", &part_at)?;
                joined.push_str(&refusal);
            }
            Some(other) => {
                return Err(bad(format!(
                    "{part_at}type must be input_text, output_text, text, or refusal, not {other}"
                )));
            }
            None => return Err(bad(format!("{part_at}type is required"))),
        }
    }
    Ok(joined)
}

fn extract_reasoning_text(object: &Map<String, Value>, at: &str) -> Result<String, ServerError> {
    if let Some(content) = object.get("content").filter(|v| !v.is_null()) {
        return match content {
            Value::String(text) => Ok(text.clone()),
            Value::Array(parts) => join_reasoning_parts(parts, &format!("{at}content")),
            _ => Err(bad(format!("{at}content must be a string or an array"))),
        };
    }
    if let Some(summary) = object.get("summary").filter(|v| !v.is_null()) {
        return match summary {
            Value::String(text) => Ok(text.clone()),
            Value::Array(parts) => join_reasoning_parts(parts, &format!("{at}summary")),
            _ => Err(bad(format!("{at}summary must be a string or an array"))),
        };
    }
    if let Some(text) = nullable_string(object, "text", at)? {
        return Ok(text);
    }
    Ok(String::new())
}

fn join_reasoning_parts(parts: &[Value], field_path: &str) -> Result<String, ServerError> {
    let mut out = String::new();
    for (idx, part) in parts.iter().enumerate() {
        let part_at = format!("{field_path}[{idx}].");
        let object = part
            .as_object()
            .ok_or_else(|| bad(format!("{field_path}[{idx}] must be an object")))?;
        match optional_string(object, "type", &part_at)?.as_deref() {
            Some("reasoning_text" | "summary_text" | "text") => {
                let text = required_string(object, "text", &part_at)?;
                out.push_str(&text);
            }
            Some(other) => {
                return Err(bad(format!(
                    "{part_at}type must be reasoning_text, summary_text, or text, not {other}"
                )));
            }
            None => return Err(bad(format!("{part_at}type is required"))),
        }
    }
    Ok(out)
}

/// Folds `instructions` ahead of conversation messages as a leading system instruction, merging
/// any consecutive leading `system` / `developer` messages into that leading system turn so chat
/// templates that only accept a single leading system message preserve every instruction without
/// demoting developer prompts.
fn fold_instructions_and_leading_system(
    messages: &mut Vec<PromptMessage>,
    instructions: Option<String>,
) {
    let leading_sys_count = messages
        .iter()
        .take_while(|msg| matches!(msg.role, Role::System | Role::Developer))
        .count();

    if let Some(inst) = instructions {
        let mut sections: Vec<String> = Vec::new();
        if !inst.is_empty() {
            sections.push(inst);
        }
        for msg in messages.drain(..leading_sys_count) {
            if let Some(text) = msg.content
                && !text.is_empty()
            {
                sections.push(text);
            }
        }
        messages.insert(
            0,
            PromptMessage {
                role: Role::System,
                content: Some(sections.join("\n\n")),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        );
    } else if leading_sys_count > 1 {
        let first_role = messages[0].role;
        let sections: Vec<String> = messages
            .drain(..leading_sys_count)
            .filter_map(|msg| msg.content.filter(|text| !text.is_empty()))
            .collect();
        messages.insert(
            0,
            PromptMessage {
                role: first_role,
                content: Some(sections.join("\n\n")),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        );
    }
}

/// Parses Responses API tool definitions (`function`, `custom`, and `namespace` tools) into
/// template-ready [`ToolSpec`] entries.
fn parse_response_tools(value: Option<&Value>) -> Result<Vec<ToolSpec>, ServerError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items = value
        .as_array()
        .ok_or_else(|| bad("tools must be an array"))?;
    let mut specs = Vec::new();
    for (index, item) in items.iter().enumerate() {
        parse_one_tool(item, &format!("tools[{index}]"), None, &mut specs)?;
    }
    Ok(specs)
}

fn parse_one_tool(
    item: &Value,
    at_item: &str,
    namespace: Option<&str>,
    out: &mut Vec<ToolSpec>,
) -> Result<(), ServerError> {
    let at = format!("{at_item}.");
    let object = item
        .as_object()
        .ok_or_else(|| bad(format!("{at_item} must be an object")))?;
    let kind = required_string(object, "type", &at)?;
    match kind.as_str() {
        "function" => {
            // Support both Responses flat function shape and nested Chat Completions shape.
            let (fn_obj, fn_at) = match object.get("function") {
                Some(Value::Object(nested)) => (nested, format!("{at}function.")),
                Some(_) => return Err(bad(format!("{at}function must be an object"))),
                None => (object, at.clone()),
            };
            let raw_name = required_string(fn_obj, "name", &fn_at)?;
            let name = match namespace {
                Some(ns) => format!("{ns}.{raw_name}"),
                None => raw_name,
            };
            let description = nullable_string(fn_obj, "description", &fn_at)?;
            let parameters = match fn_obj.get("parameters") {
                None | Some(Value::Null) => None,
                Some(Value::Object(_)) => fn_obj.get("parameters").cloned(),
                Some(_) => return Err(bad(format!("{fn_at}parameters must be an object"))),
            };
            let strict = match fn_obj.get("strict") {
                None | Some(Value::Null) => None,
                Some(Value::Bool(b)) => Some(*b),
                Some(_) => return Err(bad(format!("{fn_at}strict must be a boolean"))),
            };
            out.push(build_function_tool_spec(
                name,
                description,
                parameters,
                strict,
            ));
        }
        "custom" => {
            let raw_name = required_string(object, "name", &at)?;
            let name = match namespace {
                Some(ns) => format!("{ns}.{raw_name}"),
                None => raw_name,
            };
            let description = nullable_string(object, "description", &at)?;
            if let Some(format_val) = object.get("format")
                && !format_val.is_null()
                && !format_val.is_object()
            {
                return Err(bad(format!("{at}format must be an object")));
            }
            let parameters = match object.get("parameters") {
                None | Some(Value::Null) => Some(json!({
                    "type": "object",
                    "properties": {
                        "input": { "type": "string" }
                    },
                    "required": ["input"]
                })),
                Some(Value::Object(_)) => object.get("parameters").cloned(),
                Some(_) => return Err(bad(format!("{at}parameters must be an object"))),
            };
            out.push(build_function_tool_spec(
                name,
                description,
                parameters,
                None,
            ));
        }
        "namespace" => {
            if namespace.is_some() {
                return Err(bad(format!(
                    "{at}type nested namespace tools are not supported"
                )));
            }
            let ns_name = required_string(object, "name", &at)?;
            if ns_name.is_empty() {
                return Err(bad(format!("{at}name must not be empty")));
            }
            let nested = object
                .get("tools")
                .and_then(Value::as_array)
                .ok_or_else(|| bad(format!("{at}tools must be an array")))?;
            if nested.is_empty() {
                return Err(bad(format!("{at}tools must not be empty")));
            }
            for (child_idx, child) in nested.iter().enumerate() {
                parse_one_tool(
                    child,
                    &format!("{at}tools[{child_idx}]"),
                    Some(&ns_name),
                    out,
                )?;
            }
        }
        other => {
            return Err(bad(format!(
                "{at}type must be function, custom, or namespace, not {other}"
            )));
        }
    }
    Ok(())
}

fn build_function_tool_spec(
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
) -> ToolSpec {
    let mut fn_map = Map::new();
    fn_map.insert("name".to_string(), Value::String(name));
    if let Some(desc) = description {
        fn_map.insert("description".to_string(), Value::String(desc));
    }
    if let Some(params) = parameters {
        fn_map.insert("parameters".to_string(), params);
    }
    if let Some(strict) = strict {
        fn_map.insert("strict".to_string(), Value::Bool(strict));
    }
    ToolSpec(json!({
        "type": "function",
        "function": Value::Object(fn_map),
    }))
}

fn parse_response_tool_choice(value: Option<&Value>) -> Result<ParsedToolChoice, ServerError> {
    match value {
        None | Some(Value::Null) => Ok(ParsedToolChoice::Auto),
        Some(Value::String(choice)) => match choice.as_str() {
            "none" => Ok(ParsedToolChoice::None),
            "auto" => Ok(ParsedToolChoice::Auto),
            "required" => Ok(ParsedToolChoice::Required),
            _ => Err(bad(
                "tool_choice must be none, auto, required, or a function object",
            )),
        },
        Some(Value::Object(obj)) => {
            if required_string(obj, "type", "tool_choice.")? != "function" {
                return Err(bad("tool_choice.type must be function"));
            }
            if let Some(func) = obj.get("function") {
                let func_obj = func
                    .as_object()
                    .ok_or_else(|| bad("tool_choice.function must be an object"))?;
                let name = required_string(func_obj, "name", "tool_choice.function.")?;
                return Ok(ParsedToolChoice::Named(name));
            }
            let name = required_string(obj, "name", "tool_choice.")?;
            Ok(ParsedToolChoice::Named(name))
        }
        Some(_) => Err(bad(
            "tool_choice must be none, auto, required, or a function object",
        )),
    }
}

fn parse_response_text_format(
    value: Option<&Value>,
) -> Result<Option<OutputConstraintKind>, ServerError> {
    let Some(text) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let text_obj = text
        .as_object()
        .ok_or_else(|| bad("text must be an object"))?;
    let Some(fmt_val) = text_obj.get("format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let fmt = fmt_val
        .as_object()
        .ok_or_else(|| bad("text.format must be an object"))?;
    match optional_string(fmt, "type", "text.format.")?.as_deref() {
        None => Err(bad("text.format.type is required")),
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(OutputConstraintKind::JsonObject)),
        Some("json_schema") => {
            let name = required_string(fmt, "name", "text.format.")?;
            let schema = fmt
                .get("schema")
                .and_then(Value::as_object)
                .map(|_| fmt.get("schema").unwrap().clone())
                .ok_or_else(|| bad("text.format.schema must be an object"))?;
            Ok(Some(OutputConstraintKind::JsonSchema {
                name: Some(name),
                schema,
            }))
        }
        Some(_) => Err(bad(
            "text.format.type must be text, json_object, or json_schema",
        )),
    }
}

fn id_suffix(head: &ReplyHead) -> &str {
    head.id.trim_start_matches("chatcmpl-")
}

fn response_id(head: &ReplyHead) -> String {
    format!("resp_{}", id_suffix(head))
}

fn item_id(prefix: &str, head: &ReplyHead, output_index: usize) -> String {
    format!("{prefix}_{}_{output_index}", id_suffix(head))
}

fn responses_usage_json(usage: &Usage, include_details: bool) -> Value {
    let mut obj = json!({
        "input_tokens": usage.prompt_tokens(),
        "output_tokens": usage.completion_tokens(),
        "total_tokens": usage.prompt_tokens().saturating_add(usage.completion_tokens()),
    });
    if include_details {
        obj["input_tokens_details"] = json!({
            "cached_tokens": usage.reused_tokens().min(usage.prompt_tokens()),
        });
    }
    obj
}

fn status_and_incomplete(finish: FinishReason) -> (&'static str, Value) {
    match finish {
        FinishReason::Length => ("incomplete", json!({"reason": "max_output_tokens"})),
        FinishReason::Stop | FinishReason::ToolCalls => ("completed", Value::Null),
    }
}

enum OutItem {
    Reasoning(String),
    Message(String),
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
}

fn build_response_object(
    head: &ReplyHead,
    pieces: &[Piece],
    finish: FinishReason,
    usage: Usage,
) -> Value {
    let mut items: Vec<OutItem> = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Reasoning(text) => match items.last_mut() {
                Some(OutItem::Reasoning(held)) => held.push_str(text),
                _ => items.push(OutItem::Reasoning(text.clone())),
            },
            Piece::Content(text) => match items.last_mut() {
                Some(OutItem::Message(held)) => held.push_str(text),
                _ => items.push(OutItem::Message(text.clone())),
            },
            Piece::Call(call) => items.push(OutItem::FunctionCall {
                call_id: call.id.clone(),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
            }),
        }
    }
    if items.is_empty() {
        items.push(OutItem::Message(String::new()));
    }
    let output: Vec<Value> = items
        .into_iter()
        .enumerate()
        .map(|(idx, item)| match item {
            OutItem::Reasoning(text) => reasoning_item_json(head, idx, &text, "completed"),
            OutItem::Message(text) => message_item_json(head, idx, &text, "completed"),
            OutItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => function_call_item_json(head, idx, &call_id, &name, &arguments, "completed"),
        })
        .collect();
    let (status, incomplete_details) = status_and_incomplete(finish);
    response_envelope(
        head,
        status,
        output,
        Some(responses_usage_json(&usage, cache_fields_on())),
        incomplete_details,
    )
}

fn response_envelope(
    head: &ReplyHead,
    status: &'static str,
    output: Vec<Value>,
    usage: Option<Value>,
    incomplete_details: Value,
) -> Value {
    let mut body = json!({
        "id": response_id(head),
        "object": "response",
        "created_at": head.created,
        "status": status,
        "model": head.model,
        "engine": head.engine,
        "store": false,
        "output": output,
        "incomplete_details": incomplete_details,
    });
    if let Some(usage) = usage {
        body["usage"] = usage;
    }
    body
}

fn reasoning_item_json(head: &ReplyHead, output_index: usize, text: &str, status: &str) -> Value {
    if status == "in_progress" {
        json!({
            "id": item_id("rs", head, output_index),
            "type": "reasoning",
            "status": status,
            "summary": [],
            "content": [],
        })
    } else {
        json!({
            "id": item_id("rs", head, output_index),
            "type": "reasoning",
            "status": status,
            "summary": [{"type": "summary_text", "text": text}],
            "content": [{"type": "reasoning_text", "text": text}],
        })
    }
}

fn message_item_json(head: &ReplyHead, output_index: usize, text: &str, status: &str) -> Value {
    let content = if status == "in_progress" {
        json!([])
    } else {
        json!([{"type": "output_text", "text": text, "annotations": []}])
    };
    json!({
        "id": item_id("msg", head, output_index),
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": content,
    })
}

fn function_call_item_json(
    head: &ReplyHead,
    output_index: usize,
    call_id: &str,
    name: &str,
    arguments: &str,
    status: &str,
) -> Value {
    json!({
        "id": item_id("fc", head, output_index),
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    })
}

// --- Streaming SSE implementation ---

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamPhase {
    Init,
    Running,
    Finished,
}

enum OpenItem {
    None,
    Reasoning {
        output_index: usize,
        id: String,
        text: String,
    },
    Message {
        output_index: usize,
        id: String,
        text: String,
    },
}

struct ResponsesStream {
    head: ReplyHead,
    running: RunningJob,
    phase: StreamPhase,
    seq: u64,
    next_output_index: usize,
    open: OpenItem,
    completed_output: Vec<Value>,
}

impl ResponsesStream {
    fn next_seq(&mut self) -> u64 {
        let current = self.seq;
        self.seq = self.seq.saturating_add(1);
        current
    }

    fn named_event(&mut self, name: &'static str, mut payload: Value) -> Event {
        let seq = self.next_seq();
        if let Some(map) = payload.as_object_mut() {
            map.insert("type".to_string(), Value::String(name.to_string()));
            map.insert("sequence_number".to_string(), json!(seq));
        }
        Event::default()
            .event(name)
            .json_data(&payload)
            .unwrap_or_else(|error| {
                error_event(
                    &ServerError::Eng(EngError::Backend {
                        operation: "serialize",
                        message: error.to_string(),
                    }),
                    None,
                )
            })
    }

    fn close_open_item(&mut self, events: &mut Vec<Event>) {
        match std::mem::replace(&mut self.open, OpenItem::None) {
            OpenItem::None => {}
            OpenItem::Reasoning {
                output_index,
                id,
                text,
            } => {
                events.push(self.named_event(
                    "response.reasoning_text.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                ));
                events.push(self.named_event(
                    "response.content_part.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": text},
                    }),
                ));
                let done_item = reasoning_item_json(&self.head, output_index, &text, "completed");
                events.push(self.named_event(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": done_item,
                    }),
                ));
                self.completed_output.push(done_item);
            }
            OpenItem::Message {
                output_index,
                id,
                text,
            } => {
                events.push(self.named_event(
                    "response.output_text.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                ));
                events.push(self.named_event(
                    "response.content_part.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": text, "annotations": []},
                    }),
                ));
                let done_item = message_item_json(&self.head, output_index, &text, "completed");
                events.push(self.named_event(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": done_item,
                    }),
                ));
                self.completed_output.push(done_item);
            }
        }
    }

    fn push_pieces(&mut self, pieces: Vec<Piece>, events: &mut Vec<Event>) {
        for piece in pieces {
            match piece {
                Piece::Reasoning(delta) => {
                    if !matches!(self.open, OpenItem::Reasoning { .. }) {
                        self.close_open_item(events);
                        let output_index = self.next_output_index;
                        self.next_output_index += 1;
                        let id = item_id("rs", &self.head, output_index);
                        let item = reasoning_item_json(&self.head, output_index, "", "in_progress");
                        events.push(self.named_event(
                            "response.output_item.added",
                            json!({"output_index": output_index, "item": item}),
                        ));
                        events.push(self.named_event(
                            "response.content_part.added",
                            json!({
                                "item_id": id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": {"type": "reasoning_text", "text": ""},
                            }),
                        ));
                        self.open = OpenItem::Reasoning {
                            output_index,
                            id,
                            text: String::new(),
                        };
                    }
                    let (id, output_index) = match &mut self.open {
                        OpenItem::Reasoning {
                            output_index,
                            id,
                            text,
                        } => {
                            text.push_str(&delta);
                            (id.clone(), *output_index)
                        }
                        _ => unreachable!(),
                    };
                    events.push(self.named_event(
                        "response.reasoning_text.delta",
                        json!({
                            "item_id": id,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": delta,
                        }),
                    ));
                }
                Piece::Content(delta) => {
                    if !matches!(self.open, OpenItem::Message { .. }) {
                        self.close_open_item(events);
                        let output_index = self.next_output_index;
                        self.next_output_index += 1;
                        let id = item_id("msg", &self.head, output_index);
                        let item = message_item_json(&self.head, output_index, "", "in_progress");
                        events.push(self.named_event(
                            "response.output_item.added",
                            json!({"output_index": output_index, "item": item}),
                        ));
                        events.push(self.named_event(
                            "response.content_part.added",
                            json!({
                                "item_id": id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            }),
                        ));
                        self.open = OpenItem::Message {
                            output_index,
                            id,
                            text: String::new(),
                        };
                    }
                    let (id, output_index) = match &mut self.open {
                        OpenItem::Message {
                            output_index,
                            id,
                            text,
                        } => {
                            text.push_str(&delta);
                            (id.clone(), *output_index)
                        }
                        _ => unreachable!(),
                    };
                    events.push(self.named_event(
                        "response.output_text.delta",
                        json!({
                            "item_id": id,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": delta,
                        }),
                    ));
                }
                Piece::Call(call) => {
                    self.close_open_item(events);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let id = item_id("fc", &self.head, output_index);
                    let added_item = function_call_item_json(
                        &self.head,
                        output_index,
                        &call.id,
                        &call.name,
                        "",
                        "in_progress",
                    );
                    events.push(self.named_event(
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": added_item}),
                    ));
                    events.push(self.named_event(
                        "response.function_call_arguments.delta",
                        json!({
                            "item_id": id,
                            "output_index": output_index,
                            "delta": call.arguments,
                        }),
                    ));
                    events.push(self.named_event(
                        "response.function_call_arguments.done",
                        json!({
                            "item_id": id,
                            "output_index": output_index,
                            "arguments": call.arguments,
                        }),
                    ));
                    let done_item = function_call_item_json(
                        &self.head,
                        output_index,
                        &call.id,
                        &call.name,
                        &call.arguments,
                        "completed",
                    );
                    events.push(self.named_event(
                        "response.output_item.done",
                        json!({"output_index": output_index, "item": done_item}),
                    ));
                    self.completed_output.push(done_item);
                }
            }
        }
    }
}

fn sse_respond(head: ReplyHead, running: RunningJob, keep_alive: Duration) -> Response {
    let state = ResponsesStream {
        head,
        running,
        phase: StreamPhase::Init,
        seq: 0,
        next_output_index: 0,
        open: OpenItem::None,
        completed_output: Vec::new(),
    };
    let events = futures::stream::unfold(state, advance_stream)
        .flat_map(|events| futures::stream::iter(events.into_iter().map(Ok::<Event, Infallible>)));
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(keep_alive).text("keep-alive"))
        .into_response()
}

async fn advance_stream(mut state: ResponsesStream) -> Option<(Vec<Event>, ResponsesStream)> {
    let events = match state.phase {
        StreamPhase::Finished => return None,
        StreamPhase::Init => {
            state.phase = StreamPhase::Running;
            let initial =
                response_envelope(&state.head, "in_progress", Vec::new(), None, Value::Null);
            let created = state.named_event("response.created", json!({"response": initial}));
            let in_progress =
                state.named_event("response.in_progress", json!({"response": initial}));
            vec![created, in_progress]
        }
        StreamPhase::Running => match state.running.next().await {
            Ok(Step::Pieces(pieces)) => {
                let mut events = Vec::new();
                state.push_pieces(pieces, &mut events);
                events
            }
            Ok(Step::Done {
                pieces,
                finish,
                usage,
            }) => {
                state.phase = StreamPhase::Finished;
                let mut events = Vec::new();
                state.push_pieces(pieces, &mut events);
                state.close_open_item(&mut events);
                let (status, incomplete_details) = status_and_incomplete(finish);
                let final_response = response_envelope(
                    &state.head,
                    status,
                    std::mem::take(&mut state.completed_output),
                    Some(responses_usage_json(&usage, cache_fields_on())),
                    incomplete_details,
                );
                let terminal = if finish == FinishReason::Length {
                    "response.incomplete"
                } else {
                    "response.completed"
                };
                events.push(state.named_event(terminal, json!({"response": final_response})));
                events
            }
            Ok(Step::Aborted) => {
                state.phase = StreamPhase::Finished;
                Vec::new()
            }
            Err(error) => {
                state.phase = StreamPhase::Finished;
                vec![error_event(&error, Some(state.running.partial_usage()))]
            }
        },
    };
    Some((events, state))
}

fn error_event(error: &ServerError, usage: Option<Usage>) -> Event {
    error.log();
    let body = match usage {
        Some(usage) => error.body_with_usage(&usage),
        None => error.body(),
    };
    Event::default().event("error").data(body.to_string())
}

#[cfg(test)]
mod tests {
    use super::parse_responses;
    use crate::sched::worker::{Engine, EngineState};
    use crate::server::contract::{assert_pointer, assert_schema};
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use crate::tokenizer::{ReasoningEffort, Role, ThinkingControl};
    use axum::Router;
    use axum::http::{StatusCode, header};
    use serde_json::{Value, json};
    use std::sync::Arc;

    const RESPONSE_SCHEMA_PTR: &str =
        "/paths/~1v1~1responses/post/responses/200/content/application~1json/schema";

    const CALL: &str = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>";

    fn app(engine: &Engine, context_limit: u32) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", engine, context_limit);
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    #[tokio::test]
    async fn a_text_format_constraint_is_refused_when_the_engine_does_not_enforce_constraints() {
        let engine = testkit::engine(testkit::script("ok"));
        let app = app(&engine, 4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "input": "hi",
                "store": false,
                "text": {"format": {"type": "json_object"}}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.to_string()
                .contains("does not enforce output constraints"),
            "{body}"
        );
        assert_eq!(engine.handle().state(), EngineState::Ready);
    }

    async fn post(app: &Router, body: &Value) -> (StatusCode, Value) {
        let (status, _headers, bytes) =
            testkit::send(app, testkit::post_json("/v1/responses", body)).await;
        (status, testkit::json_of(&bytes))
    }

    #[tokio::test]
    async fn plain_string_input_returns_stateless_response_object() {
        let engine = testkit::engine(testkit::script("Hello there!"));
        let body = json!({
            "model": "model-a",
            "input": "hi",
            "store": false,
            "max_output_tokens": 64,
            "temperature": 0.0,
            "seed": 42
        });
        let (status, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_pointer(RESPONSE_SCHEMA_PTR, &reply);
        assert!(reply["id"].as_str().expect("id").starts_with("resp_"));
        assert_eq!(reply["object"], "response");
        assert_eq!(reply["status"], "completed");
        assert_eq!(reply["store"], false);
        assert_eq!(reply["model"], "model-a");
        assert_eq!(reply["output"][0]["type"], "message");
        assert_eq!(reply["output"][0]["role"], "assistant");
        assert_eq!(reply["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(reply["output"][0]["content"][0]["text"], "Hello there!");
        let input_tok = reply["usage"]["input_tokens"]
            .as_u64()
            .expect("input_tokens");
        let output_tok = reply["usage"]["output_tokens"]
            .as_u64()
            .expect("output_tokens");
        let total_tok = reply["usage"]["total_tokens"]
            .as_u64()
            .expect("total_tokens");
        assert!(input_tok > 0);
        assert_eq!(output_tok, 13); // "Hello there!" (12) + EOS
        assert_eq!(total_tok, input_tok + output_tok);
    }

    #[tokio::test]
    async fn structured_multiturn_folds_instructions_developer_and_roundtrips_reasoning() {
        // Verify parser structure directly first: instructions + developer fold into one leading
        // System message, reasoning attaches to the following assistant turn, and function_call +
        // function_call_output convert cleanly.
        let req = json!({
            "model": "model-a",
            "instructions": "Top instructions.",
            "reasoning": {"effort": "high", "summary": "auto"},
            "tools": [
                {
                    "type": "function",
                    "name": "add",
                    "description": "Add two numbers",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
                    }
                },
                {
                    "type": "custom",
                    "name": "shell_eval",
                    "description": "Custom tool"
                },
                {
                    "type": "namespace",
                    "name": "fs",
                    "tools": [
                        {"type": "function", "name": "read", "description": "Read a file"}
                    ]
                }
            ],
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev rules."}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Compute 1+2"}]},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "need to call add"}]},
                {"type": "function_call", "call_id": "call_1", "name": "add", "arguments": "{\"a\":1,\"b\":2}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "3"},
                {"type": "message", "role": "user", "content": "Thanks!"}
            ]
        });
        let parsed = parse_responses(req.to_string().as_bytes()).expect("valid structured input");
        assert_eq!(
            parsed.thinking,
            ThinkingControl::with_effort(ReasoningEffort::High)
        );
        assert_eq!(parsed.tools.len(), 3);
        assert_eq!(parsed.tools[0].0["function"]["name"], "add");
        assert_eq!(parsed.tools[1].0["function"]["name"], "shell_eval");
        assert_eq!(parsed.tools[2].0["function"]["name"], "fs.read");

        assert_eq!(parsed.messages.len(), 5);
        assert!(matches!(parsed.messages[0].role, Role::System));
        assert_eq!(
            parsed.messages[0].content.as_deref(),
            Some("Top instructions.\n\nDev rules.")
        );
        assert!(matches!(parsed.messages[1].role, Role::User));
        assert!(matches!(parsed.messages[2].role, Role::Assistant));
        assert_eq!(
            parsed.messages[2].reasoning_content.as_deref(),
            Some("need to call add")
        );
        assert_eq!(parsed.messages[2].tool_calls.len(), 1);
        assert_eq!(parsed.messages[2].tool_calls[0].id, "call_1");
        assert!(matches!(parsed.messages[3].role, Role::Tool));
        assert_eq!(parsed.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(parsed.messages[3].content.as_deref(), Some("3"));
        assert!(matches!(parsed.messages[4].role, Role::User));

        // Verify the folded system prompt reaches the engine through the HTTP route.
        let (engine, seen) = testkit::probe_engine();
        let (status, reply) = post(
            &app(&engine, 4_096),
            &json!({
                "model": "model-a",
                "instructions": "Be brief.",
                "input": [
                    {"type": "message", "role": "developer", "content": "No fluff."},
                    {"type": "message", "role": "user", "content": "hi"}
                ],
                "max_output_tokens": 1
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let mut expected = vec![257];
        expected.extend(testkit::ids("system\nBe brief.\n\nNo fluff."));
        expected.push(256);
        expected.extend(testkit::ids("\n"));
        expected.push(257);
        expected.extend(testkit::ids("user\nhi"));
        expected.push(256);
        expected.extend(testkit::ids("\n"));
        expected.push(257);
        expected.extend(testkit::ids("assistant\n"));
        assert_eq!(*seen.lock().expect("prompt lock"), expected);
    }

    #[tokio::test]
    async fn min_tokens_is_bounded_by_max_output_tokens() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine, 4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "input": "hi",
                "max_output_tokens": 4,
                "min_tokens": 5
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let msg = body["error"]["message"].as_str().expect("message");
        assert!(msg.contains("min_tokens"), "{msg}");
    }

    #[tokio::test]
    async fn store_true_and_previous_response_id_are_refused_with_400() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine, 4_096);

        let (status, body) = post(
            &app,
            &json!({"model": "model-a", "input": "hi", "store": true}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "bad_request");
        let msg = body["error"]["message"].as_str().expect("message");
        assert!(
            msg.contains("stateless") && msg.contains("store: false"),
            "{msg}"
        );

        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "input": "hi",
                "previous_response_id": "resp_123"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "bad_request");
        let msg = body["error"]["message"].as_str().expect("message");
        assert!(
            msg.contains("previous_response_id") && msg.contains("stateless"),
            "{msg}"
        );
    }

    #[tokio::test]
    async fn non_streaming_splits_reasoning_message_and_function_call_items() {
        let script_text = format!("<think>plan</think>Adding.{CALL}");
        let engine = testkit::engine(testkit::script(&script_text));
        let body = json!({
            "model": "model-a",
            "input": "Add 1 and 2",
            "tools": [{
                "type": "function",
                "name": "add",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}
                }
            }]
        });
        let (status, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_pointer(RESPONSE_SCHEMA_PTR, &reply);
        let output = reply["output"].as_array().expect("output array");
        assert_eq!(output.len(), 3, "{output:?}");
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[0]["content"][0]["text"], "plan");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["content"][0]["text"], "Adding.");
        assert_eq!(output[2]["type"], "function_call");
        assert_eq!(output[2]["name"], "add");
        assert_eq!(output[2]["arguments"], "{\"a\":1,\"b\":2}");
    }

    #[tokio::test]
    async fn streaming_sse_emits_standard_responses_event_order() {
        let engine = testkit::engine(testkit::script("<think>ok</think>Hi!"));
        let body = json!({
            "model": "model-a",
            "input": "greet me",
            "stream": true
        });
        let (status, headers, bytes) = testkit::send(
            &app(&engine, 4_096),
            testkit::post_json("/v1/responses", &body),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "text/event-stream");
        let events = testkit::sse_events(&bytes);
        let names: Vec<&str> = events
            .iter()
            .map(|ev| ev.name.as_deref().expect("named responses SSE event"))
            .collect();
        assert_eq!(
            names,
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        // Sequence numbers must be strictly 0..N and final payload must match ResponsesObject schema.
        for (expected_seq, ev) in events.iter().enumerate() {
            let payload: Value = serde_json::from_str(&ev.data).expect("event json");
            assert_eq!(payload["type"], ev.name.as_deref().unwrap());
            assert_eq!(payload["sequence_number"], expected_seq as u64);
        }
        let completed: Value = serde_json::from_str(&events.last().unwrap().data).unwrap();
        assert_pointer(RESPONSE_SCHEMA_PTR, &completed["response"]);
        assert_eq!(completed["response"]["status"], "completed");
        assert_eq!(
            completed["response"]["output"][0]["content"][0]["text"],
            "ok"
        );
        assert_eq!(
            completed["response"]["output"][1]["content"][0]["text"],
            "Hi!"
        );
    }

    #[tokio::test]
    async fn responses_route_enforces_bearer_auth() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine, 4_096);
        let req = testkit::post_bytes("/v1/responses", None, br#"{"input":"hi"}"#.to_vec());
        let (status, _headers, bytes) = testkit::send(&app, req).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let body = testkit::json_of(&bytes);
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "unauthorized");

        let wrong = testkit::post_bytes(
            "/v1/responses",
            Some("sk-wrong"),
            br#"{"input":"hi"}"#.to_vec(),
        );
        let (status, _headers, _bytes) = testkit::send(&app, wrong).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn responses_honors_seed_and_constrained_json_and_tool_choice() {
        let target_json = br#"{"x":9}"#;
        let target_call = b"<tool_call>\n<function=add>\n<parameter=a>\n9\n</parameter>\n</function>\n</tool_call>";
        let engine = testkit::logit_engine(258, |_pos, hist| {
            let mut logits = vec![-20.0f32; 258];
            logits[b'Z' as usize] = 30.0;
            logits[b'a' as usize] = 2.0;
            logits[b'b' as usize] = 1.9;
            let emitted: Vec<u8> = hist.iter().filter_map(|&t| u8::try_from(t).ok()).collect();
            for seq in [&target_json[..], &target_call[..]] {
                if let Some(k) = (1..=seq.len())
                    .rev()
                    .find(|&k| emitted.ends_with(&seq[..k]))
                {
                    if let Some(&nb) = seq.get(k) {
                        logits[nb as usize] = 40.0;
                    } else {
                        logits[testkit::EOS as usize] = 40.0;
                    }
                }
            }
            logits[b'{' as usize] = 5.0;
            logits[b'<' as usize] = 5.0;
            logits
        });
        let router = app(&engine, 4_096);

        let seeded = json!({
            "model": "model-a",
            "input": "hi",
            "temperature": 0.8,
            "max_output_tokens": 4,
            "seed": 777
        });
        let (s1, r1) = post(&router, &seeded).await;
        let (s2, r2) = post(&router, &seeded).await;
        assert_eq!(s1, StatusCode::OK, "{r1}");
        assert_eq!(s2, StatusCode::OK, "{r2}");
        assert_eq!(
            r1["output"][0]["content"][0]["text"],
            r2["output"][0]["content"][0]["text"]
        );

        let fmt_req = json!({
            "model": "model-a",
            "input": "hi",
            "temperature": 0.0,
            "max_output_tokens": 16,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "out",
                    "schema": {
                        "type": "object",
                        "properties": { "x": { "const": 9 } },
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }
            }
        });
        let (sf, rf) = post(&router, &fmt_req).await;
        assert_eq!(sf, StatusCode::OK, "{rf}");
        assert_eq!(rf["output"][0]["content"][0]["text"], r#"{"x":9}"#);

        let tool_req = json!({
            "model": "model-a",
            "input": "hi",
            "temperature": 0.0,
            "max_output_tokens": 96,
            "tools": [{
                "type": "function",
                "name": "add",
                "parameters": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }],
            "tool_choice": "required"
        });
        let (st, rt) = post(&router, &tool_req).await;
        assert_eq!(st, StatusCode::OK, "{rt}");
        assert_eq!(rt["output"][0]["type"], "function_call");
        assert_eq!(rt["output"][0]["name"], "add");
        assert_eq!(rt["output"][0]["arguments"], r#"{"a":9}"#);
    }
}
