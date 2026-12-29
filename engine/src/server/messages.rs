//! Message and tool validation for chat requests.
//!
//! Contract: `ChatMessage`, `ToolCall`, `Tool`, and `ToolChoice` in `api/openapi.yaml`, and the
//! section "Tool requests and message roles" of the server design.
//! Every failure is a `BadRequest` that names the field.
//!
//! `name` is not a member of `ChatMessage`, and the contract permits extra members.

use super::error::ServerError;
use crate::EngError;
use crate::family::media_input::{
    MediaCapability, MediaContentPart, MediaLimits, parse_multimodal_parts,
};
use crate::tokenizer::{PromptMessage, Role, ToolCallSpec, ToolSpec};
use serde_json::{Map, Value};

/// Parsed chat message preserving structured multimodal parts alongside its text projection.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "wired into multimodal chat request validation in follow-up slice"
    )
)]
#[derive(Clone, Debug)]
pub(crate) struct ParsedMultimodalMessage {
    pub(crate) prompt: PromptMessage,
    pub(crate) media_parts: Vec<MediaContentPart>,
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "wired into multimodal chat request validation in follow-up slice"
    )
)]
impl ParsedMultimodalMessage {
    /// Returns true for a message with at least one image or video part.
    pub(crate) fn has_media(&self) -> bool {
        self.media_parts
            .iter()
            .any(|part| !matches!(part, MediaContentPart::Text(_)))
    }
}

pub(super) fn bad(message: impl Into<String>) -> ServerError {
    ServerError::Eng(EngError::BadRequest(message.into()))
}

pub(super) fn optional_string(
    object: &Map<String, Value>,
    field: &str,
    at: &str,
) -> Result<Option<String>, ServerError> {
    match object.get(field) {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(bad(format!("{at}{field} must be a string"))),
    }
}

pub(super) fn required_string(
    object: &Map<String, Value>,
    field: &str,
    at: &str,
) -> Result<String, ServerError> {
    optional_string(object, field, at)?.ok_or_else(|| bad(format!("{at}{field} is required")))
}

fn parse_message_array(value: Option<&Value>) -> Result<&[Value], ServerError> {
    let items = value
        .ok_or_else(|| bad("messages is required"))?
        .as_array()
        .ok_or_else(|| bad("messages must be an array"))?;
    if items.is_empty() {
        return Err(bad("messages must not be empty"));
    }
    Ok(items)
}

fn parse_role(object: &Map<String, Value>, at: &str) -> Result<Role, ServerError> {
    match required_string(object, "role", at)?.as_str() {
        "system" => Ok(Role::System),
        "developer" => Ok(Role::Developer),
        "user" => Ok(Role::User),
        "assistant" => Ok(Role::Assistant),
        "tool" => Ok(Role::Tool),
        _ => Err(bad(format!(
            "{at}role must be system, developer, user, assistant, or tool"
        ))),
    }
}

fn validate_role_content(
    role: Role,
    content: Option<&str>,
    tool_call_id: Option<&str>,
    object: &Map<String, Value>,
    at: &str,
) -> Result<(), ServerError> {
    match role {
        Role::Tool => {
            if tool_call_id.is_none() {
                return Err(bad(format!(
                    "{at}tool_call_id is required for a tool message"
                )));
            }
            if content.is_none() {
                return Err(bad(format!("{at}content is required for a tool message")));
            }
        }
        Role::System | Role::Developer | Role::User => {
            if content.is_none() {
                return Err(bad(format!("{at}content is required")));
            }
        }
        Role::Assistant => {
            if content.is_none() && !object.contains_key("tool_calls") {
                return Err(bad(format!(
                    "{at}content is required unless tool_calls is present"
                )));
            }
        }
    }
    Ok(())
}

fn build_prompt_message(
    object: &Map<String, Value>,
    role: Role,
    content: Option<String>,
    tool_call_id: Option<String>,
    tool_calls: Vec<ToolCallSpec>,
) -> PromptMessage {
    PromptMessage {
        role,
        content,
        reasoning_content: object
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_string),
        name: object
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string),
        tool_call_id,
        tool_calls,
    }
}

pub(super) fn parse_messages(value: Option<&Value>) -> Result<Vec<PromptMessage>, ServerError> {
    parse_message_array(value)?
        .iter()
        .enumerate()
        .map(|(index, item)| parse_message(index, item))
        .collect()
}

/// Parses chat messages with multimodal content gated by `capability` and `limits`.
///
/// Leaves `parse_messages` unchanged for the text-only OpenAPI request schema.
/// Rejects image and video parts for non-user roles and unsupported capabilities.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "wired into multimodal chat request validation in follow-up slice"
    )
)]
pub(crate) fn parse_messages_with_media(
    value: Option<&Value>,
    capability: MediaCapability,
    limits: &MediaLimits,
) -> Result<Vec<ParsedMultimodalMessage>, ServerError> {
    limits.validate().map_err(ServerError::Eng)?;
    parse_message_array(value)?
        .iter()
        .enumerate()
        .map(|(index, item)| parse_message_with_media(index, item, capability, limits))
        .collect()
}

fn parse_message(index: usize, item: &Value) -> Result<PromptMessage, ServerError> {
    let at = format!("messages[{index}].");
    let object = item
        .as_object()
        .ok_or_else(|| bad(format!("messages[{index}] must be an object")))?;
    let role = parse_role(object, &at)?;
    let content = match object.get("content") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Array(parts)) => Some(join_parts(parts, &at)?),
        Some(_) => return Err(bad(format!("{at}content must be a string or an array"))),
    };
    let tool_calls = parse_tool_calls(object.get("tool_calls"), &at)?;
    let tool_call_id = optional_string(object, "tool_call_id", &at)?;
    validate_role_content(
        role,
        content.as_deref(),
        tool_call_id.as_deref(),
        object,
        &at,
    )?;
    Ok(build_prompt_message(
        object,
        role,
        content,
        tool_call_id,
        tool_calls,
    ))
}

fn reject_non_user_media_parts(parts: &[Value], at: &str) -> Result<(), ServerError> {
    for part in parts {
        if matches!(
            part.as_object()
                .and_then(|o| o.get("type"))
                .and_then(Value::as_str),
            Some("image_url" | "video_frames")
        ) {
            return Err(bad(format!(
                "{at}content: image and video parts are only supported for user messages"
            )));
        }
    }
    Ok(())
}

fn parse_content_with_media(
    object: &Map<String, Value>,
    role: Role,
    at: &str,
    capability: MediaCapability,
    limits: &MediaLimits,
) -> Result<(Option<String>, Vec<MediaContentPart>), ServerError> {
    match object.get("content") {
        None | Some(Value::Null) => Ok((None, Vec::new())),
        Some(Value::String(text)) => Ok((Some(text.clone()), Vec::new())),
        Some(Value::Array(parts)) => {
            if !matches!(role, Role::User) {
                reject_non_user_media_parts(parts, at)?;
            }
            let media_parts =
                parse_multimodal_parts(parts, capability, limits).map_err(|err| match err {
                    EngError::BadRequest(msg) => bad(format!("{at}{msg}")),
                    other => ServerError::Eng(other),
                })?;
            let has_non_text = media_parts
                .iter()
                .any(|part| !matches!(part, MediaContentPart::Text(_)));
            if !matches!(role, Role::User) && has_non_text {
                return Err(bad(format!(
                    "{at}content: image and video parts are only supported for user messages"
                )));
            }
            let mut joined = String::new();
            for part in &media_parts {
                if let MediaContentPart::Text(piece) = part {
                    joined.push_str(piece);
                }
            }
            Ok((Some(joined), media_parts))
        }
        Some(_) => Err(bad(format!("{at}content must be a string or an array"))),
    }
}

fn parse_message_with_media(
    index: usize,
    item: &Value,
    capability: MediaCapability,
    limits: &MediaLimits,
) -> Result<ParsedMultimodalMessage, ServerError> {
    let at = format!("messages[{index}].");
    let object = item
        .as_object()
        .ok_or_else(|| bad(format!("messages[{index}] must be an object")))?;
    let role = parse_role(object, &at)?;
    let (content, media_parts) = parse_content_with_media(object, role, &at, capability, limits)?;
    let tool_calls = parse_tool_calls(object.get("tool_calls"), &at)?;
    let tool_call_id = optional_string(object, "tool_call_id", &at)?;
    validate_role_content(
        role,
        content.as_deref(),
        tool_call_id.as_deref(),
        object,
        &at,
    )?;
    Ok(ParsedMultimodalMessage {
        prompt: build_prompt_message(object, role, content, tool_call_id, tool_calls),
        media_parts,
    })
}

fn join_parts(parts: &[Value], at: &str) -> Result<String, ServerError> {
    let mut joined = String::new();
    for (part_index, part) in parts.iter().enumerate() {
        let object = part
            .as_object()
            .ok_or_else(|| bad(format!("{at}content[{part_index}] must be an object")))?;
        match object.get("type").and_then(Value::as_str) {
            Some("text") => {}
            _ => return Err(bad(format!("{at}content[{part_index}].type must be text"))),
        }
        match object.get("text") {
            Some(Value::String(piece)) => joined.push_str(piece),
            _ => {
                return Err(bad(format!(
                    "{at}content[{part_index}].text must be a string"
                )));
            }
        }
    }
    Ok(joined)
}

fn parse_tool_calls(value: Option<&Value>, at: &str) -> Result<Vec<ToolCallSpec>, ServerError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| bad(format!("{at}tool_calls must be an array")))?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let call_at = format!("{at}tool_calls[{index}].");
            let object = item
                .as_object()
                .ok_or_else(|| bad(format!("{at}tool_calls[{index}] must be an object")))?;
            if required_string(object, "type", &call_at)? != "function" {
                return Err(bad(format!("{call_at}type must be function")));
            }
            let function = object
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| bad(format!("{call_at}function must be an object")))?;
            let function_at = format!("{call_at}function.");
            Ok(ToolCallSpec {
                id: required_string(object, "id", &call_at)?,
                name: required_string(function, "name", &function_at)?,
                arguments: required_string(function, "arguments", &function_at)?,
            })
        })
        .collect()
}

/// Each element passes to the template unchanged.
pub(super) fn parse_tools(value: Option<&Value>) -> Result<Vec<ToolSpec>, ServerError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| bad("tools must be an array"))?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let at = format!("tools[{index}].");
            let object = item
                .as_object()
                .ok_or_else(|| bad(format!("tools[{index}] must be an object")))?;
            if required_string(object, "type", &at)? != "function" {
                return Err(bad(format!("{at}type must be function")));
            }
            let function = object
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| bad(format!("{at}function must be an object")))?;
            required_string(function, "name", &format!("{at}function."))?;
            if function
                .get("description")
                .is_some_and(|description| !description.is_string())
            {
                return Err(bad(format!("{at}function.description must be a string")));
            }
            if function
                .get("parameters")
                .is_some_and(|parameters| !parameters.is_object())
            {
                return Err(bad(format!("{at}function.parameters must be an object")));
            }
            if function
                .get("strict")
                .is_some_and(|strict| !strict.is_boolean())
            {
                return Err(bad(format!("{at}function.strict must be a boolean")));
            }
            Ok(ToolSpec(item.clone()))
        })
        .collect()
}

/// Returns true for a `none` choice, which disables the tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ParsedToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

pub(super) fn parse_tool_choice_mode(
    value: Option<&Value>,
) -> Result<ParsedToolChoice, ServerError> {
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
        Some(Value::Object(object)) => {
            if required_string(object, "type", "tool_choice.")? != "function" {
                return Err(bad("tool_choice.type must be function"));
            }
            let function = object
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| bad("tool_choice.function must be an object"))?;
            let name = required_string(function, "name", "tool_choice.function.")?;
            Ok(ParsedToolChoice::Named(name))
        }
        Some(_) => Err(bad(
            "tool_choice must be none, auto, required, or a function object",
        )),
    }
}

pub(super) fn parse_tool_choice(value: Option<&Value>) -> Result<bool, ServerError> {
    match parse_tool_choice_mode(value)? {
        ParsedToolChoice::None => Ok(true),
        ParsedToolChoice::Auto | ParsedToolChoice::Required | ParsedToolChoice::Named(_) => {
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_messages, parse_messages_with_media, parse_tool_choice, parse_tools};
    use crate::EngError;
    use crate::family::media_input::{MediaCapability, MediaContentPart, MediaLimits};
    use crate::server::contract::matches_schema;
    use crate::server::error::ServerError;
    use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
    use serde_json::{Value, json};

    fn messages(value: Value) -> Result<Vec<crate::tokenizer::PromptMessage>, ServerError> {
        parse_messages(Some(&value))
    }

    fn message_of(error: ServerError) -> String {
        match error {
            ServerError::Eng(EngError::BadRequest(message)) => message,
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    fn rejected(value: Value) -> String {
        message_of(messages(value).expect_err("must be rejected"))
    }

    fn text_part(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    #[test]
    fn the_four_roles_convert_in_order() {
        let converted = messages(json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": "t", "tool_call_id": "c1"}
        ]))
        .expect("valid messages");
        let roles: Vec<String> = converted.iter().map(|m| format!("{:?}", m.role)).collect();
        assert_eq!(roles, ["System", "User", "Assistant", "Tool"]);
        assert_eq!(converted[0].content.as_deref(), Some("s"));
        assert_eq!(converted[3].tool_call_id.as_deref(), Some("c1"));
    }

    #[test]
    fn the_name_member_reaches_the_template_input() {
        let converted = messages(json!([{"role": "user", "content": "u", "name": "dan"}]))
            .expect("valid messages");
        assert_eq!(converted[0].name.as_deref(), Some("dan"));
    }

    #[test]
    fn a_name_that_is_not_a_string_is_ignored() {
        let converted = messages(json!([{"role": "user", "content": "u", "name": 5}]))
            .expect("the contract permits extra members");
        assert!(converted[0].name.is_none());
    }

    #[test]
    fn a_tool_call_id_that_is_not_a_string_names_the_field() {
        let message = rejected(json!([{"role": "user", "content": "u", "tool_call_id": 5}]));
        assert!(message.contains("messages[0].tool_call_id"), "{message}");
    }

    #[test]
    fn tool_calls_that_are_not_an_array_name_the_field() {
        let message = rejected(json!([{"role": "assistant", "content": "a", "tool_calls": "x"}]));
        assert!(message.contains("messages[0].tool_calls"), "{message}");
    }

    #[test]
    fn the_converter_accepts_exactly_the_messages_the_schema_accepts() {
        let call =
            json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}});
        let cases = [
            json!({"role": "system", "content": "s"}),
            json!({"role": "developer", "content": "d"}),
            json!({"role": "developer", "content": [text_part("d")]}),
            json!({"role": "developer"}),
            json!({"role": "user", "content": "u", "name": "dan", "x-extra": 1}),
            json!({"role": "user", "content": "u", "name": 5}),
            json!({"role": "assistant", "content": "a"}),
            json!({"role": "assistant", "content": null, "tool_calls": [call]}),
            json!({"role": "assistant", "content": null, "tool_calls": []}),
            json!({"role": "tool", "content": "42", "tool_call_id": "c"}),
            json!({"role": "user"}),
            json!({"role": "user", "content": null}),
            json!({"role": "user", "content": [{"type": "text", "text": "x"}]}),
            json!({"role": "user", "content": []}),
            json!({"role": "user", "content": [text_part("a"), text_part("b"), {"x-extra": 1}]}),
            json!({"role": "system", "content": [text_part("s")]}),
            json!({"role": "assistant", "content": [text_part("a")], "tool_calls": [call]}),
            json!({"role": "tool", "content": [text_part("42")], "tool_call_id": "c"}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u"}}]}),
            json!({"role": "user", "content": [{"type": "text"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": 5}]}),
            json!({"role": "user", "content": ["x"]}),
            json!({"role": "assistant", "content": null}),
            json!({"role": "assistant"}),
            json!({"role": "tool", "content": "42"}),
            json!({"role": "tool", "tool_call_id": "c"}),
            json!({"role": "user", "content": "u", "tool_call_id": 5}),
            json!({"role": "assistant", "content": "a", "tool_calls": "x"}),
            json!({"role": "robot", "content": "x"}),
            json!({"content": "x"}),
        ];
        for case in cases {
            assert_eq!(
                messages(json!([case])).is_ok(),
                matches_schema("ChatMessage", &case),
                "converter and ChatMessage schema disagree on {case}"
            );
        }
    }

    #[test]
    fn a_missing_empty_or_mistyped_message_list_is_rejected() {
        assert!(message_of(parse_messages(None).expect_err("missing")).contains("messages"));
        assert!(rejected(json!([])).contains("not be empty"));
        assert!(rejected(json!("hi")).contains("array"));
        assert!(rejected(json!(["hi"])).contains("messages[0]"));
    }

    #[test]
    fn an_unknown_role_names_the_field() {
        let message =
            rejected(json!([{"role": "user", "content": "u"}, {"role": "robot", "content": "x"}]));
        assert!(message.contains("messages[1].role"), "{message}");
    }

    #[test]
    fn a_capitalized_developer_role_is_rejected() {
        let message = rejected(json!([{"role": "Developer", "content": "d"}]));
        assert!(message.contains("messages[0].role"), "{message}");
    }

    #[test]
    fn a_developer_message_preserves_its_role() {
        let converted = messages(json!([
            {"role": "developer", "content": "be brief"},
            {"role": "user", "content": "hi"}
        ]))
        .expect("valid messages");
        assert_eq!(format!("{:?}", converted[0].role), "Developer");
        assert_eq!(converted[0].content.as_deref(), Some("be brief"));
        let unknown = rejected(json!([
            {"role": "developer", "content": [text_part("brief")]},
            {"role": "robot", "content": "x"}
        ]));
        assert!(
            unknown.contains("role must be system, developer, user, assistant, or tool"),
            "{unknown}"
        );
    }

    #[test]
    fn a_missing_role_names_the_field() {
        let message = rejected(json!([{"content": "x"}]));
        assert!(message.contains("messages[0].role"), "{message}");
    }

    #[test]
    fn string_content_reaches_the_template_unchanged() {
        let converted =
            messages(json!([{"role": "user", "content": "plain text"}])).expect("valid messages");
        assert_eq!(converted[0].content.as_deref(), Some("plain text"));
    }

    #[test]
    fn text_parts_are_concatenated_in_order_with_no_separator() {
        let converted = messages(json!([{
            "role": "user",
            "content": [
                text_part("You "),
                text_part("add."),
                text_part(" Now.")
            ]
        }]))
        .expect("valid messages");
        assert_eq!(converted[0].content.as_deref(), Some("You add. Now."));
    }

    #[test]
    fn an_empty_content_array_gives_an_empty_string() {
        let converted = messages(json!([{"role": "user", "content": []}])).expect("valid messages");
        assert_eq!(converted[0].content.as_deref(), Some(""));
    }

    #[test]
    fn an_assistant_message_can_mix_array_content_and_tool_calls() {
        let converted = messages(json!([{
            "role": "assistant",
            "content": [text_part("Let me "), text_part("check.")],
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "add", "arguments": "{\"a\":1}"}
            }]
        }]))
        .expect("valid messages");
        assert_eq!(converted[0].content.as_deref(), Some("Let me check."));
        assert_eq!(converted[0].tool_calls[0].name, "add");
        assert_eq!(converted[0].tool_calls[0].id, "call_1");
    }

    #[test]
    fn a_tool_message_can_carry_array_content() {
        let converted = messages(json!([{
            "role": "tool",
            "content": [text_part("sum is "), text_part("3")],
            "tool_call_id": "call_1"
        }]))
        .expect("valid messages");
        assert_eq!(format!("{:?}", converted[0].role), "Tool");
        assert_eq!(converted[0].content.as_deref(), Some("sum is 3"));
    }

    #[test]
    fn a_tool_message_with_array_content_needs_a_tool_call_id() {
        let message = rejected(json!([{"role": "tool", "content": [text_part("42")]}]));
        assert_eq!(
            message,
            "messages[0].tool_call_id is required for a tool message"
        );
    }

    #[test]
    fn a_developer_message_with_array_content_preserves_its_role() {
        let converted = messages(json!([{
            "role": "developer",
            "content": [text_part("be "), text_part("brief")]
        }]))
        .expect("valid messages");
        assert_eq!(format!("{:?}", converted[0].role), "Developer");
        assert_eq!(converted[0].content.as_deref(), Some("be brief"));
    }

    #[test]
    fn an_unsupported_part_type_names_the_message_and_part_index() {
        let message = rejected(json!([
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
            ]}
        ]));
        assert_eq!(message, "messages[1].content[0].type must be text");
    }

    #[test]
    fn a_long_unsupported_part_type_is_not_echoed_in_the_error() {
        let long_type = "x".repeat(100_000);
        let message =
            rejected(json!([{"role": "user", "content": [{"type": long_type, "text": "t"}]}]));
        assert!(
            message.len() < 200,
            "error message is {} bytes: {message}",
            message.len()
        );
        assert!(message.contains("messages[0].content[0]"), "{message}");
    }

    #[test]
    fn a_null_or_numeric_part_type_gives_the_must_be_text_message() {
        let null_type = rejected(json!([
            {"role": "user", "content": [{"type": null, "text": "t"}]}
        ]));
        assert_eq!(null_type, "messages[0].content[0].type must be text");
        let numeric_type = rejected(json!([
            {"role": "user", "content": [{"type": 5, "text": "t"}]}
        ]));
        assert_eq!(numeric_type, "messages[0].content[0].type must be text");
    }

    #[test]
    fn a_text_part_without_a_string_text_is_rejected() {
        let wrong_type = rejected(json!([
            {"role": "user", "content": [text_part("ok"), {"type": "text", "text": 5}]}
        ]));
        assert!(
            wrong_type.contains("messages[0].content[1].text"),
            "{wrong_type}"
        );
        let missing = rejected(json!([{"role": "user", "content": [{"type": "text"}]}]));
        assert!(missing.contains("messages[0].content[0].text"), "{missing}");
    }

    #[test]
    fn a_part_that_is_not_an_object_is_rejected() {
        let message = rejected(json!([{"role": "user", "content": ["plain text"]}]));
        assert!(
            message.contains("messages[0].content[0] must be an object"),
            "{message}"
        );
    }

    #[test]
    fn system_and_user_content_must_be_present_and_not_null() {
        let missing = rejected(json!([{"role": "user"}]));
        assert!(missing.contains("messages[0].content"), "{missing}");
        let null = rejected(json!([{"role": "system", "content": null}]));
        assert!(null.contains("messages[0].content"), "{null}");
        let number = rejected(json!([{"role": "user", "content": 5}]));
        assert!(number.contains("messages[0].content"), "{number}");
    }

    #[test]
    fn tool_message_without_tool_call_id_rejected() {
        let message = rejected(json!([{"role": "tool", "content": "42"}]));
        assert!(message.contains("tool_call_id"), "{message}");
    }

    #[test]
    fn a_tool_message_needs_string_content() {
        let message = rejected(json!([{"role": "tool", "tool_call_id": "c1"}]));
        assert!(message.contains("messages[0].content"), "{message}");
    }

    #[test]
    fn assistant_message_without_content_and_tool_calls_rejected() {
        let message = rejected(json!([{"role": "assistant", "content": null}]));
        assert!(message.contains("messages[0].content"), "{message}");
        let absent = rejected(json!([{"role": "assistant"}]));
        assert!(absent.contains("tool_calls"), "{absent}");
    }

    #[test]
    fn an_assistant_message_with_tool_calls_may_have_null_content() {
        let converted = messages(json!([{
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "add", "arguments": "{\"a\":1}"}
            }]
        }]))
        .expect("valid messages");
        assert_eq!(format!("{:?}", converted[0].role), "Assistant");
        assert!(converted[0].content.is_none());
        let call = &converted[0].tool_calls[0];
        assert_eq!(call.id, "call_1");
        assert_eq!(call.name, "add");
        assert_eq!(call.arguments, "{\"a\":1}");
    }

    #[test]
    fn a_tool_call_names_its_broken_member() {
        let call = |function: Value, kind: &str| json!([{"role": "assistant", "tool_calls": [{"id": "c", "type": kind, "function": function}]}]);
        let kind = rejected(call(json!({"name": "f", "arguments": "{}"}), "plugin"));
        assert!(kind.contains("messages[0].tool_calls[0].type"), "{kind}");
        let name = rejected(call(json!({"arguments": "{}"}), "function"));
        assert!(
            name.contains("messages[0].tool_calls[0].function.name"),
            "{name}"
        );
        let arguments = rejected(call(
            json!({"name": "f", "arguments": {"a": 1}}),
            "function",
        ));
        assert!(
            arguments.contains("messages[0].tool_calls[0].function.arguments"),
            "{arguments}"
        );
        let id = rejected(
            json!([{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]}]),
        );
        assert!(id.contains("messages[0].tool_calls[0].id"), "{id}");
    }

    #[test]
    fn tools_pass_to_the_template_exactly_as_sent() {
        let sent = json!([{
            "type": "function",
            "function": {"name": "add", "parameters": {"z": 1, "a": 2}, "strict": true},
            "x-extra": true
        }]);
        let tools = parse_tools(Some(&sent)).expect("valid tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(
            serde_json::to_string(&tools[0].0).expect("serialize"),
            serde_json::to_string(&sent[0]).expect("serialize"),
            "key order or content changed"
        );
        assert!(parse_tools(None).expect("absent").is_empty());
    }

    #[test]
    fn a_broken_tool_names_its_member() {
        let kind = parse_tools(Some(
            &json!([{"type": "plugin", "function": {"name": "f"}}]),
        ))
        .expect_err("kind");
        assert!(message_of(kind).contains("tools[0].type"));
        let name =
            parse_tools(Some(&json!([{"type": "function", "function": {}}]))).expect_err("name");
        assert!(message_of(name).contains("tools[0].function.name"));
        let shape = parse_tools(Some(&json!({"type": "function"}))).expect_err("shape");
        assert!(message_of(shape).contains("tools must be an array"));
    }

    #[test]
    fn a_tool_description_must_be_a_string() {
        let tool = |description: Value| json!([{"type": "function", "function": {"name": "f", "description": description}}]);
        assert!(parse_tools(Some(&tool(json!("adds")))).is_ok());
        let error = parse_tools(Some(&tool(json!([])))).expect_err("description");
        assert!(message_of(error).contains("tools[0].function.description"));
    }

    #[test]
    fn tool_parameters_must_be_an_object() {
        let tool = |parameters: Value| json!([{"type": "function", "function": {"name": "f", "parameters": parameters}}]);
        assert!(parse_tools(Some(&tool(json!({"type": "object"})))).is_ok());
        let error = parse_tools(Some(&tool(json!(5)))).expect_err("parameters");
        assert!(message_of(error).contains("tools[0].function.parameters"));
    }

    #[test]
    fn a_tool_strict_flag_must_be_a_boolean() {
        let tool = |strict: Value| json!([{"type": "function", "function": {"name": "f", "strict": strict}}]);
        assert!(parse_tools(Some(&tool(json!(false)))).is_ok());
        let error = parse_tools(Some(&tool(json!("yes")))).expect_err("strict");
        assert!(message_of(error).contains("tools[0].function.strict"));
    }

    #[test]
    fn tool_choice_none_disables_the_tools_and_other_valid_values_keep_them() {
        assert!(parse_tool_choice(Some(&json!("none"))).expect("none"));
        assert!(!parse_tool_choice(Some(&json!("auto"))).expect("auto"));
        assert!(!parse_tool_choice(Some(&json!("required"))).expect("required"));
        assert!(!parse_tool_choice(None).expect("absent"));
        let named = json!({"type": "function", "function": {"name": "add"}});
        assert!(!parse_tool_choice(Some(&named)).expect("named"));
    }

    #[test]
    fn an_invalid_tool_choice_is_rejected() {
        for bad in [
            json!("sometimes"),
            json!(3),
            json!({"type": "plugin", "function": {"name": "f"}}),
            json!({"type": "function"}),
            json!({"type": "function", "function": {}}),
        ] {
            let error = parse_tool_choice(Some(&bad)).expect_err("must be rejected");
            assert!(message_of(error).contains("tool_choice"), "{bad}");
        }
    }

    fn ppm_data_uri(pixels: [u8; 3]) -> String {
        let mut ppm = b"P6\n1 1\n255\n".to_vec();
        ppm.extend_from_slice(&pixels);
        format!(
            "data:image/x-portable-pixmap;base64,{}",
            BASE64_STD.encode(&ppm)
        )
    }

    #[test]
    fn parse_messages_with_media_rejects_media_on_text_only_capability() {
        let uri = ppm_data_uri([1, 2, 3]);
        let image_msg = json!([{"role": "user", "content": [
            text_part("look"),
            {"type": "image_url", "image_url": {"url": uri}}
        ]}]);
        let image_err = message_of(
            parse_messages_with_media(
                Some(&image_msg),
                MediaCapability::TEXT_ONLY,
                &MediaLimits::DEFAULT,
            )
            .expect_err("text-only rejects image_url"),
        );
        assert!(image_err.contains("messages[0].content[1]"), "{image_err}");
        assert!(image_err.contains("does not accept image"), "{image_err}");

        let video_msg = json!([{"role": "user", "content": [
            {"type": "video_frames", "video_frames": [uri]}
        ]}]);
        let video_err = message_of(
            parse_messages_with_media(
                Some(&video_msg),
                MediaCapability::TEXT_ONLY,
                &MediaLimits::DEFAULT,
            )
            .expect_err("text-only rejects video_frames"),
        );
        assert!(video_err.contains("messages[0].content[0]"), "{video_err}");
        assert!(video_err.contains("does not accept video"), "{video_err}");
    }

    #[test]
    fn parse_messages_with_media_handles_image_only_and_rejects_video_or_remote() {
        let uri = ppm_data_uri([10, 20, 30]);
        let mixed = json!([
            {"role": "user", "content": [
                text_part("See "),
                {"type": "image_url", "image_url": {"url": uri}},
                text_part("now.")
            ]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}}
            ]}
        ]);
        let parsed = parse_messages_with_media(
            Some(&mixed),
            MediaCapability::IMAGE_ONLY,
            &MediaLimits::DEFAULT,
        )
        .expect("image-only accepts inline ppm");
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].has_media());
        assert_eq!(parsed[0].prompt.content.as_deref(), Some("See now."));
        assert_eq!(parsed[0].media_parts.len(), 3);
        assert!(matches!(
            &parsed[0].media_parts[1],
            MediaContentPart::Image(_)
        ));
        assert!(parsed[1].has_media());
        assert_eq!(parsed[1].prompt.content.as_deref(), Some(""));

        let video_msg = json!([{"role": "user", "content": [
            {"type": "video_frames", "video_frames": [uri]}
        ]}]);
        let video_err = message_of(
            parse_messages_with_media(
                Some(&video_msg),
                MediaCapability::IMAGE_ONLY,
                &MediaLimits::DEFAULT,
            )
            .expect_err("image-only rejects video_frames"),
        );
        assert!(video_err.contains("does not accept video"), "{video_err}");

        for remote in ["https://example.com/a.png", "file:///etc/passwd"] {
            let msg = json!([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": remote}}
            ]}]);
            let err = message_of(
                parse_messages_with_media(
                    Some(&msg),
                    MediaCapability::IMAGE_ONLY,
                    &MediaLimits::DEFAULT,
                )
                .expect_err("remote URI rejected"),
            );
            assert!(err.contains("messages[0]."), "{err}");
            assert!(err.contains("refused"), "{err}");
        }
    }

    #[test]
    fn parse_messages_with_media_handles_video_frames_and_enforces_limits() {
        let uri_a = ppm_data_uri([1, 2, 3]);
        let uri_b = ppm_data_uri([4, 5, 6]);
        let msg = json!([{"role": "user", "content": [
            text_part("clip"),
            {"type": "video_frames", "video_frames": [uri_a, uri_b]}
        ]}]);
        let parsed = parse_messages_with_media(
            Some(&msg),
            MediaCapability::IMAGE_AND_VIDEO,
            &MediaLimits::DEFAULT,
        )
        .expect("image+video accepts video_frames");
        assert!(parsed[0].has_media());
        assert_eq!(parsed[0].prompt.content.as_deref(), Some("clip"));
        assert!(matches!(
            &parsed[0].media_parts[1],
            MediaContentPart::VideoFrames(frames) if frames.len() == 2
        ));

        let one_frame = MediaLimits {
            max_frames: 1,
            ..MediaLimits::DEFAULT
        };
        let frame_err = message_of(
            parse_messages_with_media(Some(&msg), MediaCapability::IMAGE_AND_VIDEO, &one_frame)
                .expect_err("max_frames exceeded"),
        );
        assert!(frame_err.contains("exceeds limit 1"), "{frame_err}");

        let tiny_bytes = MediaLimits {
            max_encoded_bytes: 4,
            ..MediaLimits::DEFAULT
        };
        let byte_err = message_of(
            parse_messages_with_media(Some(&msg), MediaCapability::IMAGE_AND_VIDEO, &tiny_bytes)
                .expect_err("max_encoded_bytes exceeded"),
        );
        assert!(byte_err.contains("exceeds limit 4 bytes"), "{byte_err}");
    }

    #[test]
    fn parse_messages_with_media_restricts_media_to_user_role() {
        let uri = ppm_data_uri([9, 8, 7]);
        let text_only_roles = json!([
            {"role": "system", "content": [text_part("s")]},
            {"role": "developer", "content": [text_part("d")]},
            {"role": "assistant", "content": [text_part("a")]},
            {"role": "tool", "content": [text_part("t")], "tool_call_id": "c1"}
        ]);
        let ok = parse_messages_with_media(
            Some(&text_only_roles),
            MediaCapability::IMAGE_AND_VIDEO,
            &MediaLimits::DEFAULT,
        )
        .expect("non-user text arrays allowed");
        assert!(ok.iter().all(|m| !m.has_media()));

        let image_part = json!({"type": "image_url", "image_url": {"url": uri}});
        let video_part = json!({"type": "video_frames", "video_frames": [uri]});
        let cases = [
            json!([{"role": "system", "content": [image_part.clone()]}]),
            json!([{"role": "developer", "content": [image_part.clone()]}]),
            json!([{"role": "assistant", "content": [image_part.clone()]}]),
            json!([{"role": "tool", "content": [video_part], "tool_call_id": "c1"}]),
        ];
        for case in cases {
            let err = message_of(
                parse_messages_with_media(
                    Some(&case),
                    MediaCapability::IMAGE_AND_VIDEO,
                    &MediaLimits::DEFAULT,
                )
                .expect_err("non-user media must be rejected"),
            );
            assert!(err.contains("only supported for user messages"), "{err}");
        }

        let bad_payload_cases = [
            json!([{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]),
            json!([{"role": "system", "content": [{"type": "video_frames", "video_frames": "not-an-array"}]}]),
        ];
        let tiny_limits = MediaLimits {
            max_encoded_bytes: 1,
            ..MediaLimits::DEFAULT
        };
        for case in bad_payload_cases {
            let err = message_of(
                parse_messages_with_media(
                    Some(&case),
                    MediaCapability::IMAGE_AND_VIDEO,
                    &tiny_limits,
                )
                .expect_err("non-user media must fail before URI or limit validation"),
            );
            assert!(err.contains("only supported for user messages"), "{err}");
        }
    }

    #[test]
    fn parse_messages_with_media_preserves_role_and_tool_validation() {
        let cap = MediaCapability::IMAGE_AND_VIDEO;
        let lim = &MediaLimits::DEFAULT;
        assert!(
            message_of(parse_messages_with_media(None, cap, lim).expect_err("missing"))
                .contains("messages is required")
        );
        assert!(
            message_of(parse_messages_with_media(Some(&json!([])), cap, lim).expect_err("empty"))
                .contains("not be empty")
        );
        assert!(
            message_of(
                parse_messages_with_media(Some(&json!("hi")), cap, lim).expect_err("mistyped")
            )
            .contains("array")
        );
        assert!(
            message_of(
                parse_messages_with_media(
                    Some(&json!([{"role": "robot", "content": "x"}])),
                    cap,
                    lim
                )
                .expect_err("bad role")
            )
            .contains("messages[0].role")
        );
        assert!(
            message_of(
                parse_messages_with_media(
                    Some(&json!([{"role": "tool", "content": "42"}])),
                    cap,
                    lim
                )
                .expect_err("missing tool_call_id")
            )
            .contains("tool_call_id")
        );
        let assistant = parse_messages_with_media(
            Some(&json!([{
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "add", "arguments": "{\"a\":1}"}
                }]
            }])),
            cap,
            lim,
        )
        .expect("assistant tool_calls with null content allowed");
        assert!(assistant[0].prompt.content.is_none());
        assert!(!assistant[0].has_media());
        assert_eq!(assistant[0].prompt.tool_calls[0].name, "add");

        let zero_limit = MediaLimits {
            max_frames: 0,
            ..MediaLimits::DEFAULT
        };
        assert!(
            parse_messages_with_media(
                Some(&json!([{"role": "user", "content": "hi"}])),
                cap,
                &zero_limit
            )
            .is_err()
        );
    }
}
