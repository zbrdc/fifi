//! Pure Anthropic Messages prompt conversion: turns a request body's `messages`, `system`, and
//! `tools` fields into engine [`PromptMessage`] and [`ToolSpec`] values.
//!
//! No HTTP types, error wrappers, or global logging live here. Callers map returned error text to
//! their own error type and handle unknown message field names through the callback.

use super::{PromptMessage, Role, ToolCallSpec, ToolSpec};
use serde_json::{Map, Value, json};

const MESSAGE_FIELDS: &[&str] = &["role", "content"];
const IMAGE_NOTE: &str = "[image omitted: this model reads text only]";
const DOCUMENT_NOTE: &str = "[document omitted: this model reads text only]";

/// Converts the `messages`, optional `system`, and optional `tools` members of an Anthropic
/// Messages JSON object into engine prompt messages and tool specifications.
pub(crate) fn parse_prompt_inputs(
    body: &Map<String, Value>,
    on_unknown_field: &mut dyn FnMut(&str),
) -> Result<(Vec<PromptMessage>, Vec<ToolSpec>), String> {
    let mut messages = anthropic_messages(body.get("messages"), on_unknown_field)?;
    if let Some(system) = body.get("system").filter(|system| !system.is_null()) {
        let content = system_content(system, "system")?;
        messages.insert(
            0,
            PromptMessage {
                role: Role::System,
                content: Some(content),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        );
    }
    let tools = anthropic_tools(body.get("tools"))?;
    Ok((messages, tools))
}

fn optional_string(
    object: &Map<String, Value>,
    field: &str,
    at: &str,
) -> Result<Option<String>, String> {
    match object.get(field) {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("{at}{field} must be a string")),
    }
}

fn required_string(object: &Map<String, Value>, field: &str, at: &str) -> Result<String, String> {
    optional_string(object, field, at)?.ok_or_else(|| format!("{at}{field} is required"))
}

fn anthropic_messages(
    value: Option<&Value>,
    on_unknown_field: &mut dyn FnMut(&str),
) -> Result<Vec<PromptMessage>, String> {
    let items = value
        .and_then(Value::as_array)
        .ok_or_else(|| "messages must be a non-empty array".to_string())?;
    if items.is_empty() {
        return Err("messages must be a non-empty array".to_string());
    }
    let mut messages = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let at = format!("messages[{index}]");
        let object = item
            .as_object()
            .ok_or_else(|| format!("{at} must be an object"))?;
        for key in object.keys() {
            if !MESSAGE_FIELDS.contains(&key.as_str()) {
                on_unknown_field(key);
            }
        }
        let role = required_string(object, "role", &format!("{at}."))?;
        let content = object
            .get("content")
            .filter(|content| !content.is_null())
            .ok_or_else(|| format!("{at}.content is required"))?;
        match role.as_str() {
            "user" => {
                let mut added = user_messages(content, &at)?;
                if added.is_empty() {
                    return Err(format!("{at}.content must hold at least one block"));
                }
                messages.append(&mut added);
            }
            "assistant" => messages.push(assistant_message(content, &at)?),
            "system" => messages.push(PromptMessage {
                role: Role::System,
                content: Some(system_content(content, &at)?),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }),
            other => {
                return Err(format!(
                    "{at}.role must be user, assistant, or system, not {other}"
                ));
            }
        }
    }
    Ok(messages)
}

/// System content: a string, or an array of text blocks. Plain string
/// items are accepted as an extension and lift to text blocks here, so the
/// shared walker stays strict for every other content kind.
/// `cache_control` is accepted and ignored on every block.
fn system_content(value: &Value, at: &str) -> Result<String, String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Array(items) => {
            let blocks: Vec<Value> = items
                .iter()
                .map(|item| match item {
                    Value::String(text) => json!({"type": "text", "text": text}),
                    other => other.clone(),
                })
                .collect();
            text_blocks(&blocks, at)
        }
        _ => Err(format!("{at} must be a string or an array of text blocks")),
    }
}

/// An empty block holds nothing. It never joins the list, so joining
/// cannot manufacture content from separators.
fn push_text(texts: &mut Vec<String>, text: String) {
    if !text.is_empty() {
        texts.push(text);
    }
}

/// Joins text blocks with a blank line, as the conformance list requires. Media blocks become
/// notes. Nothing else exists in system content.
fn text_blocks(blocks: &[Value], at: &str) -> Result<String, String> {
    let mut texts = Vec::new();
    for block in blocks {
        let object = block
            .as_object()
            .ok_or_else(|| format!("{at} blocks must be objects"))?;
        match optional_string(object, "type", &format!("{at}."))?.as_deref() {
            Some("text") => {
                let text = required_string(object, "text", &format!("{at}."))?;
                push_text(&mut texts, text);
            }
            Some("image") => push_text(&mut texts, IMAGE_NOTE.to_string()),
            Some("document") => {
                push_text(&mut texts, document_note(object, at)?);
            }
            Some(other) => return Err(format!("{at} has an unsupported block type {other}")),
            None => return Err(format!("{at} blocks need a type")),
        }
    }
    Ok(texts.join("\n\n"))
}

fn document_note(object: &Map<String, Value>, at: &str) -> Result<String, String> {
    let source = object
        .get("source")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{at} document source must be an object"))?;
    if optional_string(source, "type", &format!("{at} document source."))?.as_deref()
        == Some("text")
    {
        return required_string(source, "data", &format!("{at} document source."));
    }
    Ok(DOCUMENT_NOTE.to_string())
}

/// User content: a string, or an array of text, image, document, and `tool_result`
/// blocks. A `tool_result` becomes its own message in the chat vocabulary, in order.
fn user_messages(content: &Value, at: &str) -> Result<Vec<PromptMessage>, String> {
    let blocks = match content {
        Value::String(text) => {
            if text.is_empty() {
                return Err(format!("{at}.content must not be empty"));
            }
            return Ok(vec![plain_message(Role::User, text.clone())]);
        }
        Value::Array(blocks) => blocks,
        _ => {
            return Err(format!(
                "{at}.content must be a string or an array of blocks"
            ));
        }
    };
    let mut messages = Vec::new();
    let mut texts = Vec::new();
    for block in blocks {
        let object = block
            .as_object()
            .ok_or_else(|| format!("{at} blocks must be objects"))?;
        let block_at = format!("{at}.");
        match optional_string(object, "type", &block_at)?.as_deref() {
            Some("text") => {
                let text = required_string(object, "text", &block_at)?;
                push_text(&mut texts, text);
            }
            Some("image") => push_text(&mut texts, IMAGE_NOTE.to_string()),
            Some("document") => {
                push_text(&mut texts, document_note(object, at)?);
            }
            Some("tool_result") => {
                if !texts.is_empty() {
                    messages.push(plain_message(Role::User, texts.join("\n\n")));
                    texts.clear();
                }
                messages.push(tool_result_message(object, at)?);
            }
            Some(other) => return Err(format!("{at} has an unsupported block type {other}")),
            None => return Err(format!("{at} blocks need a type")),
        }
    }
    if !texts.is_empty() {
        messages.push(plain_message(Role::User, texts.join("\n\n")));
    }
    Ok(messages)
}

fn tool_result_message(object: &Map<String, Value>, at: &str) -> Result<PromptMessage, String> {
    let tool_use_id = required_string(object, "tool_use_id", &format!("{at}."))?;
    let content = match object.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => text_blocks(blocks, &format!("{at}.content"))?,
        Some(_) => {
            return Err(format!(
                "{at}.tool_result content must be a string or an array of blocks"
            ));
        }
    };
    let content = match object.get("is_error") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => content,
        Some(Value::Bool(true)) => format!("Error: {content}"),
        Some(_) => return Err(format!("{at}.is_error must be a boolean")),
    };
    Ok(PromptMessage {
        role: Role::Tool,
        content: Some(content),
        reasoning_content: None,
        name: None,
        tool_call_id: Some(tool_use_id),
        tool_calls: Vec::new(),
    })
}

/// Assistant content: a string, or an array of text, `thinking`, and `tool_use` blocks. Thinking
/// blocks ride as `reasoning_content`. The serving template decides which turns replay them. A
/// template without `think_replay` never sees the field (the route gate drops it before the
/// render). The Qwen grammar strips it at the template as a second layer
/// (`ENGINESRV_THINK_REPLAY=0` rolls the replay default back to the old bytes).
fn assistant_message(content: &Value, at: &str) -> Result<PromptMessage, String> {
    let blocks = match content {
        Value::String(text) => {
            if text.is_empty() {
                return Err(format!("{at}.content must not be empty"));
            }
            return Ok(plain_message(Role::Assistant, text.clone()));
        }
        Value::Array(blocks) => blocks,
        _ => {
            return Err(format!(
                "{at}.content must be a string or an array of blocks"
            ));
        }
    };
    let mut texts = Vec::new();
    let mut thinking = String::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        let object = block
            .as_object()
            .ok_or_else(|| format!("{at} blocks must be objects"))?;
        let block_at = format!("{at}.");
        match optional_string(object, "type", &block_at)?.as_deref() {
            Some("text") => {
                let text = required_string(object, "text", &block_at)?;
                push_text(&mut texts, text);
            }
            Some("thinking" | "redacted_thinking") => {
                // A missing or non-string thinking field is simply absent —
                // the pre-replay contract ignored such blocks without
                // reading them, and flags off must reject nothing new.
                let text = object.get("thinking").and_then(Value::as_str);
                if let Some(text) = text
                    && !text.is_empty()
                {
                    if !thinking.is_empty() {
                        // Foreign clients may fold several thinking blocks;
                        // the engine emits one, so a paragraph break keeps
                        // their boundaries readable.
                        thinking.push_str("\n\n");
                    }
                    thinking.push_str(text);
                }
            }
            Some("tool_use") => {
                let id = required_string(object, "id", &block_at)?;
                let name = required_string(object, "name", &block_at)?;
                let input = match object.get("input") {
                    None | Some(Value::Null) => "{}".to_string(),
                    Some(value @ Value::Object(_)) => value.to_string(),
                    Some(_) => return Err(format!("{at}.tool_use input must be an object")),
                };
                tool_calls.push(ToolCallSpec {
                    id,
                    name,
                    arguments: input,
                });
            }
            Some(other) => return Err(format!("{at} has an unsupported block type {other}")),
            None => return Err(format!("{at} blocks need a type")),
        }
    }
    // Empty text blocks never join the list, so an array can hold nothing
    // usable (an empty array, only empty text). That is no assistant turn at
    // all, so it is rejected instead of sending a message with neither
    // content nor tool calls.
    if tool_calls.is_empty() && texts.is_empty() {
        return Err(format!(
            "{at}.content must hold at least one text or tool_use block"
        ));
    }
    Ok(PromptMessage {
        role: Role::Assistant,
        content: if texts.is_empty() {
            None
        } else {
            Some(texts.join("\n\n"))
        },
        reasoning_content: (!thinking.is_empty()).then_some(thinking),
        name: None,
        tool_call_id: None,
        tool_calls,
    })
}

fn plain_message(role: Role, content: String) -> PromptMessage {
    PromptMessage {
        role,
        content: Some(content),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

/// Anthropic tools wrap into the chat template shape: `input_schema` becomes `function.parameters`,
/// and the description rides along for a client that sent one.
fn anthropic_tools(value: Option<&Value>) -> Result<Vec<ToolSpec>, String> {
    // Anthropic clients send explicit nulls for omitted optional fields.
    let value = value.filter(|value| !value.is_null());
    let Some(items) = value else {
        return Ok(Vec::new());
    };
    let array = items
        .as_array()
        .ok_or_else(|| "tools must be an array".to_string())?;
    let mut tools = Vec::new();
    for item in array {
        let object = item
            .as_object()
            .ok_or_else(|| "tools entries must be objects".to_string())?;
        let name = required_string(object, "name", "tools.")?;
        let schema = object
            .get("input_schema")
            .and_then(Value::as_object)
            .ok_or_else(|| "tools.input_schema must be an object".to_string())?;
        let mut function = Map::new();
        function.insert("name".into(), json!(name));
        let description = match object.get("description") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(_) => return Err("tools.description must be a string".to_string()),
        };
        if let Some(description) = description {
            function.insert("description".into(), json!(description));
        }
        function.insert("parameters".into(), Value::Object(schema.clone()));
        tools.push(ToolSpec(json!({
            "type": "function",
            "function": function,
        })));
    }
    Ok(tools)
}
