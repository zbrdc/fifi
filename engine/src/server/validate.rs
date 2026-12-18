//! Validation of one chat completion request body.
//!
//! Contract: `ChatRequest` in `api/openapi.yaml`. The check covers the schema and the bounds.
//! Every failure is a `BadRequest` that names the field. Fields that the contract does not
//! define pass without a check, because the request schema permits extra client fields.

use super::error::ServerError;
use super::messages::{
    ParsedToolChoice, bad, optional_string, parse_messages, parse_tool_choice_mode, parse_tools,
    required_string,
};
use crate::EngError;
use crate::family::sampler::{
    MAX_CHAT_TOP_LOGPROBS, MAX_COMPLETION_LOGPROBS, MAX_LOGIT_BIAS, MAX_PENALTY, MIN_LOGIT_BIAS,
    MIN_PENALTY, SamplingDefaults, SamplingParams,
};
use crate::tokenizer::{
    OutputConstraintKind, PromptMessage, ReasoningEffort, ThinkingControl, ThinkingMode, ToolSpec,
    validate_output_constraint,
};
use serde_json::{Map, Value};

/// Sentinel for an omitted output-token cap. Admission clamps it to the
/// engine's remaining context; `max_tokens_source` stays `default`.
pub(super) const UNBOUNDED_TOKENS: u32 = u32::MAX;

/// Maximum independent choices generated per request (`n`).
pub(crate) const MAX_CHOICES: u32 = 8;

/// Maximum number of token entries in `logit_bias`.
const MAX_LOGIT_BIAS_ENTRIES: usize = 300;

/// The sampling fields of one request before the engine defaults apply: `None` means the request
/// omitted the field, and the values have passed the contract bounds check. The chat handler
/// resolves them against the defaults of the engine that serves the request.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RequestedSampling {
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<u64>,
    pub(crate) presence_penalty: Option<f64>,
    pub(crate) frequency_penalty: Option<f64>,
    pub(crate) min_p: Option<f64>,
    pub(crate) typical_p: Option<f64>,
    pub(crate) repetition_penalty: Option<f64>,
    pub(crate) logit_bias: Vec<(u32, f32)>,
    pub(crate) seed: Option<u64>,
    pub(crate) logprobs_top_k: Option<u8>,
}

impl RequestedSampling {
    /// The request's fields over `defaults`, then the penalties and the extensions; an
    /// absent field takes the engine default or the neutral value. `repetition_penalty` is the
    /// one extension with an engine default: the file's value under
    /// `FIFI_SAMPLING_FILE_EXTENSIONS=1`, else the neutral 1.0.
    pub(crate) fn resolve(&self, defaults: &SamplingDefaults) -> Result<SamplingParams, EngError> {
        SamplingParams::from_request(self.temperature, self.top_p, self.top_k, defaults)?
            .with_penalties(
                self.presence_penalty.unwrap_or(0.0),
                self.frequency_penalty.unwrap_or(0.0),
            )?
            .with_extensions(
                self.min_p.unwrap_or(0.0),
                self.typical_p.unwrap_or(1.0),
                self.repetition_penalty
                    .unwrap_or(defaults.repetition_penalty),
            )
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ChatInput {
    pub(crate) model: Option<String>,
    pub(crate) engine: Option<String>,
    pub(crate) session: Option<String>,
    pub(crate) messages: Vec<PromptMessage>,
    pub(crate) tools: Vec<ToolSpec>,
    pub(crate) thinking: ThinkingControl,
    pub(crate) stops: Vec<String>,
    pub(crate) sampling: RequestedSampling,
    pub(crate) max_tokens: u32,
    /// The minimum number of non-EOS tokens before EOS may end the reply.
    pub(crate) min_tokens: u32,
    /// Which request field set `max_tokens` (`max_completion_tokens`,
    /// `max_tokens`, or `default`), recorded on the request line.
    pub(crate) max_tokens_source: &'static str,
    pub(crate) stream: bool,
    pub(crate) stream_include_usage: bool,
    pub(crate) n: u32,
    pub(crate) constraint: Option<OutputConstraintKind>,
    /// Arms sampler-trace capture for this reply (`x-sample-trace`). The
    /// server refuses the field with 400 unless its `sample_trace` setting
    /// permits capture — see `submit`.
    pub(crate) sample_trace: bool,
}

/// Parses a request body as one JSON object. The caller has already checked the size cap.
pub(super) fn json_object(body: &[u8]) -> Result<Map<String, Value>, ServerError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|error| bad(format!("request body is not valid JSON: {error}")))?;
    match value {
        Value::Object(object) => Ok(object),
        _ => Err(bad("request body must be a JSON object")),
    }
}

/// Parses and validates a request body. The caller has already checked the size cap.
pub(crate) fn parse_chat(body: &[u8]) -> Result<ChatInput, ServerError> {
    let object = &json_object(body)?;
    let messages = parse_messages(object.get("messages"))?;
    let mut tools = parse_tools(object.get("tools"))?;
    let choice = parse_tool_choice_mode(object.get("tool_choice"))?;
    if choice == ParsedToolChoice::None {
        tools.clear();
    }
    let constraint = resolve_output_constraint(object, &tools, &choice)?;
    let sampling = requested_chat_sampling(object)?;
    let (max_tokens, max_tokens_source) = chat_output_cap(object)?;
    let min_tokens = count(object, "min_tokens", 0)?.unwrap_or(0);
    let min_tokens = u32::try_from(min_tokens).unwrap_or(u32::MAX);
    if min_tokens > max_tokens {
        return Err(bad("min_tokens must not exceed max_tokens"));
    }
    Ok(ChatInput {
        model: optional_string(object, "model", "")?,
        engine: optional_string(object, "x-engine", "")?,
        session: optional_string(object, "x-session", "")?,
        messages,
        tools,
        thinking: thinking(object)?,
        stops: stops(object)?,
        sampling,
        max_tokens,
        min_tokens,
        max_tokens_source,
        stream: flag(object, "stream")?,
        stream_include_usage: stream_include_usage_field(object)?,
        n: n_field(object)?,
        constraint,
        // A boolean extension field, absent meaning false: `flag` gives the
        // same 400 on a non-boolean value as every other boolean field.
        sample_trace: flag(object, "x-sample-trace")?,
    })
}

/// Reads `temperature`, `top_p`, `top_k`, and checks bounds against contract defaults.
pub(super) fn requested_sampling(
    object: &Map<String, Value>,
) -> Result<RequestedSampling, ServerError> {
    let sampling = RequestedSampling {
        temperature: number(object, "temperature")?,
        top_p: number(object, "top_p")?,
        top_k: count(object, "top_k", 0)?,
        presence_penalty: penalty_field(object, "presence_penalty")?,
        frequency_penalty: penalty_field(object, "frequency_penalty")?,
        min_p: number(object, "min_p")?,
        typical_p: number(object, "typical_p")?,
        repetition_penalty: number(object, "repetition_penalty")?,
        logit_bias: logit_bias_field(object)?,
        seed: seed_field(object.get("seed"))?,
        logprobs_top_k: None,
    };
    sampling.resolve(&SamplingDefaults::CONTRACT)?;
    Ok(sampling)
}

pub(super) fn requested_chat_sampling(
    object: &Map<String, Value>,
) -> Result<RequestedSampling, ServerError> {
    let mut sampling = requested_sampling(object)?;
    sampling.logprobs_top_k = chat_logprobs_fields(object)?;
    Ok(sampling)
}

pub(super) fn seed_field(value: Option<&Value>) -> Result<Option<u64>, ServerError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => num
            .as_u64()
            .ok_or_else(|| bad("seed must be a non-negative integer"))
            .map(Some),
        Some(_) => Err(bad("seed must be a non-negative integer")),
    }
}

pub(super) fn penalty_field(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<f64>, ServerError> {
    let val = match object.get(field) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Number(n)) => n
            .as_f64()
            .ok_or_else(|| bad(format!("{field} must be a finite number")))?,
        Some(_) => return Err(bad(format!("{field} must be a number"))),
    };
    if !val.is_finite() || !(MIN_PENALTY..=MAX_PENALTY).contains(&val) {
        return Err(bad(format!(
            "{field} must be between {MIN_PENALTY} and {MAX_PENALTY}"
        )));
    }
    Ok(Some(val))
}

pub(super) fn logit_bias_field(
    object: &Map<String, Value>,
) -> Result<Vec<(u32, f32)>, ServerError> {
    let map = match object.get("logit_bias") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Object(m)) => m,
        Some(_) => return Err(bad("logit_bias must be an object")),
    };
    if map.len() > MAX_LOGIT_BIAS_ENTRIES {
        return Err(bad(format!(
            "logit_bias can specify at most {MAX_LOGIT_BIAS_ENTRIES} entries"
        )));
    }
    let mut out = Vec::with_capacity(map.len());
    for (raw_id, raw_bias) in map {
        if raw_id.is_empty() || !raw_id.bytes().all(|b| b.is_ascii_digit()) {
            return Err(bad(format!(
                "logit_bias key `{raw_id}` must be a non-negative integer token ID"
            )));
        }
        let token_id: u32 = raw_id.parse().map_err(|_| {
            bad(format!(
                "logit_bias key `{raw_id}` exceeds supported 32-bit token IDs"
            ))
        })?;
        let bias = raw_bias
            .as_f64()
            .ok_or_else(|| bad(format!("logit_bias[{raw_id}] must be a number")))?;
        if !bias.is_finite() || !(MIN_LOGIT_BIAS..=MAX_LOGIT_BIAS).contains(&bias) {
            return Err(bad(format!(
                "logit_bias[{raw_id}] must be between {MIN_LOGIT_BIAS} and {MAX_LOGIT_BIAS}"
            )));
        }
        out.push((token_id, bias as f32));
    }
    out.sort_unstable_by_key(|(id, _)| *id);
    Ok(out)
}

pub(super) fn n_field(object: &Map<String, Value>) -> Result<u32, ServerError> {
    match object.get("n") {
        None | Some(Value::Null) => Ok(1),
        Some(Value::Number(num)) => match num.as_u64() {
            Some(v) if (1..=u64::from(MAX_CHOICES)).contains(&v) => Ok(v as u32),
            _ => Err(bad(format!(
                "n must be an integer between 1 and {MAX_CHOICES}"
            ))),
        },
        Some(_) => Err(bad(format!(
            "n must be an integer between 1 and {MAX_CHOICES}"
        ))),
    }
}

pub(super) fn stream_include_usage_field(object: &Map<String, Value>) -> Result<bool, ServerError> {
    let Some(val) = object.get("stream_options").filter(|v| !v.is_null()) else {
        return Ok(true);
    };
    let obj = val
        .as_object()
        .ok_or_else(|| bad("stream_options must be an object"))?;
    for (k, v) in obj {
        if k != "include_usage" {
            return Err(bad(format!("unknown stream_options field `{k}`")));
        }
        if !v.is_null() && !v.is_boolean() {
            return Err(bad("stream_options.include_usage must be a boolean"));
        }
    }
    Ok(obj
        .get("include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(true))
}

pub(super) fn chat_logprobs_fields(object: &Map<String, Value>) -> Result<Option<u8>, ServerError> {
    let logprobs = match object.get("logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad("logprobs must be a boolean")),
    };
    let top_logprobs = match object.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => match n.as_u64() {
            Some(v) if v <= u64::from(MAX_CHAT_TOP_LOGPROBS) => Some(v as u8),
            _ => {
                return Err(bad(format!(
                    "top_logprobs must be an integer between 0 and {MAX_CHAT_TOP_LOGPROBS}"
                )));
            }
        },
        Some(_) => {
            return Err(bad(format!(
                "top_logprobs must be an integer between 0 and {MAX_CHAT_TOP_LOGPROBS}"
            )));
        }
    };
    if top_logprobs.is_some() && !logprobs {
        return Err(bad("top_logprobs requires logprobs to be true"));
    }
    Ok(if logprobs {
        Some(top_logprobs.unwrap_or(0))
    } else {
        None
    })
}

pub(super) fn completion_logprobs_field(
    object: &Map<String, Value>,
) -> Result<Option<u8>, ServerError> {
    match object.get("logprobs") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(v) if v <= u64::from(MAX_COMPLETION_LOGPROBS) => Ok(Some(v as u8)),
            _ => Err(bad(format!(
                "logprobs must be an integer between 0 and {MAX_COMPLETION_LOGPROBS}"
            ))),
        },
        Some(_) => Err(bad(format!(
            "logprobs must be an integer between 0 and {MAX_COMPLETION_LOGPROBS}"
        ))),
    }
}

/// Reads the completions route's output cap and the request field that set it.
/// `max_tokens` is at least 1 and saturates at the `u32` limit; an omitted
/// field returns [`UNBOUNDED_TOKENS`], which admission clamps to the remaining
/// context.
pub(super) fn completion_output_cap(
    object: &Map<String, Value>,
) -> Result<(u32, &'static str), ServerError> {
    Ok(match count(object, "max_tokens", 1)? {
        Some(limit) => (u32::try_from(limit).unwrap_or(u32::MAX), "max_tokens"),
        None => (UNBOUNDED_TOKENS, "default"),
    })
}

/// The chat route's output cap: `max_completion_tokens` (the current OpenAI
/// field) or legacy `max_tokens`, each read with the same bounds as
/// [`completion_output_cap`] and [`UNBOUNDED_TOKENS`] when both are absent, plus
/// the name of the field that set it for the request line. When both are sent,
/// `max_completion_tokens` wins - llama.cpp defines the same precedence:
/// server-schema.h resolves a field's aliases "following the order they
/// were added", and server-schema.cpp adds `max_completion_tokens` to
/// `n_predict` before `max_tokens`, so it is the alias that wins. A null
/// `max_completion_tokens` counts as absent, as llama.cpp treats it
/// (server-schema.cpp:585-588: `has_value` treats a null value as absent so
/// clients can send null to request the server default); a null
/// `max_tokens` keeps its existing refusal.
pub(super) fn chat_output_cap(
    object: &Map<String, Value>,
) -> Result<(u32, &'static str), ServerError> {
    let legacy = count(object, "max_tokens", 1)?;
    let current = match object.get("max_completion_tokens") {
        Some(Value::Null) | None => None,
        Some(_) => count(object, "max_completion_tokens", 1)?,
    };
    Ok(match current {
        Some(limit) => (
            u32::try_from(limit).unwrap_or(u32::MAX),
            "max_completion_tokens",
        ),
        None => match legacy {
            Some(limit) => (u32::try_from(limit).unwrap_or(u32::MAX), "max_tokens"),
            None => (UNBOUNDED_TOKENS, "default"),
        },
    })
}

pub(super) fn resolve_output_constraint(
    object: &Map<String, Value>,
    tools: &[ToolSpec],
    choice: &ParsedToolChoice,
) -> Result<Option<OutputConstraintKind>, ServerError> {
    let format_constraint = match object.get("response_format") {
        None | Some(Value::Null) => None,
        Some(Value::Object(format)) => {
            match optional_string(format, "type", "response_format.")?.as_deref() {
                None => return Err(bad("response_format.type is required")),
                Some("text") => None,
                Some("json_object") => Some(OutputConstraintKind::JsonObject),
                Some("json_schema") => Some(validate_json_schema_format(format)?),
                Some(_) => {
                    return Err(bad(
                        "response_format.type must be text, json_object, or json_schema",
                    ));
                }
            }
        }
        Some(_) => return Err(bad("response_format must be an object")),
    };

    let tool_constraint = build_tool_constraint(choice, tools)?;

    match (format_constraint, tool_constraint) {
        (Some(_), Some(_)) => Err(bad(
            "response_format json constraints cannot be combined with forced tool_choice",
        )),
        (Some(c), None) | (None, Some(c)) => {
            validate_output_constraint(&c).map_err(|err| bad(err.0))?;
            Ok(Some(c))
        }
        (None, None) => Ok(None),
    }
}

pub(super) fn build_tool_constraint(
    choice: &ParsedToolChoice,
    tools: &[ToolSpec],
) -> Result<Option<OutputConstraintKind>, ServerError> {
    match choice {
        ParsedToolChoice::Auto | ParsedToolChoice::None => Ok(None),
        ParsedToolChoice::Required => {
            let kind = OutputConstraintKind::ToolChoiceRequired {
                tools: tools.to_vec(),
            };
            validate_output_constraint(&kind).map_err(|err| bad(err.0))?;
            Ok(Some(kind))
        }
        ParsedToolChoice::Named(name) => {
            let kind = OutputConstraintKind::ToolChoiceNamed {
                name: name.clone(),
                tools: tools.to_vec(),
            };
            validate_output_constraint(&kind).map_err(|err| bad(err.0))?;
            Ok(Some(kind))
        }
    }
}

/// Validates constrained output controls for tokenization/template endpoints (`tokenize.rs`).
pub(super) fn check_constrained_output(object: &Map<String, Value>) -> Result<(), ServerError> {
    let mut tools = parse_tools(object.get("tools"))?;
    let choice = parse_tool_choice_mode(object.get("tool_choice"))?;
    if choice == ParsedToolChoice::None {
        tools.clear();
    }
    resolve_output_constraint(object, &tools, &choice).map(|_| ())
}

pub(super) fn validate_json_schema_format(
    format: &Map<String, Value>,
) -> Result<OutputConstraintKind, ServerError> {
    let js = format
        .get("json_schema")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("response_format.json_schema must be an object"))?;
    let name = required_string(js, "name", "response_format.json_schema.")?;
    if js.get("strict").is_some_and(|strict| !strict.is_boolean()) {
        return Err(bad("response_format.json_schema.strict must be a boolean"));
    }
    let schema = match js.get("schema") {
        Some(Value::Object(_)) => js.get("schema").expect("object").clone(),
        Some(_) => return Err(bad("response_format.json_schema.schema must be an object")),
        None => return Err(bad("response_format.json_schema.schema is required")),
    };
    let kind = OutputConstraintKind::JsonSchema {
        name: Some(name),
        schema,
    };
    validate_output_constraint(&kind).map_err(|err| bad(err.0))?;
    Ok(kind)
}

fn number(object: &Map<String, Value>, field: &str) -> Result<Option<f64>, ServerError> {
    match object.get(field) {
        None => Ok(None),
        Some(Value::Number(number)) => Ok(number.as_f64()),
        Some(_) => Err(bad(format!("{field} must be a number"))),
    }
}

pub(super) fn count(
    object: &Map<String, Value>,
    field: &str,
    minimum: u64,
) -> Result<Option<u64>, ServerError> {
    match object.get(field) {
        None => Ok(None),
        Some(Value::Number(number)) => match number.as_u64() {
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

/// Reads the optional `stream` flag.
pub(super) fn flag(object: &Map<String, Value>, field: &str) -> Result<bool, ServerError> {
    match object.get(field) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(bad(format!("{field} must be a boolean"))),
    }
}

/// Reads `x-thinking` (`default`, `on`, `off`), `chat_template_kwargs: {"enable_thinking": bool}`,
/// and `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`). Contradictions
/// between fields are rejected with `400`.
pub(super) fn thinking(object: &Map<String, Value>) -> Result<ThinkingControl, ServerError> {
    let field = match optional_string(object, "x-thinking", "")?.as_deref() {
        None | Some("default") => None,
        Some("on") => Some(ThinkingMode::On),
        Some("off") => Some(ThinkingMode::Off),
        Some(_) => return Err(bad("x-thinking must be default, on, or off")),
    };
    let alias = enable_thinking(object)?;
    let explicit_mode = match (field, alias) {
        (Some(ThinkingMode::On), Some(ThinkingMode::Off))
        | (Some(ThinkingMode::Off), Some(ThinkingMode::On)) => {
            return Err(bad(
                "x-thinking and chat_template_kwargs.enable_thinking disagree",
            ));
        }
        (Some(a), _) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let effort = parse_reasoning_effort(object)?;
    match (explicit_mode, effort) {
        (Some(ThinkingMode::On), Some(ReasoningEffort::None)) => {
            Err(bad("reasoning_effort none conflicts with thinking enabled"))
        }
        (_, Some(ReasoningEffort::None)) => Ok(ThinkingControl::with_effort(ReasoningEffort::None)),
        (Some(ThinkingMode::Off), Some(_)) => {
            Err(bad("reasoning_effort conflicts with thinking off"))
        }
        (_, Some(level)) => Ok(ThinkingControl::with_effort(level)),
        (Some(mode), None) => Ok(ThinkingControl { mode, effort: None }),
        (None, None) => Ok(ThinkingControl::DEFAULT),
    }
}

fn parse_reasoning_effort(
    object: &Map<String, Value>,
) -> Result<Option<ReasoningEffort>, ServerError> {
    match object.get("reasoning_effort") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => ReasoningEffort::parse(raw).map(Some).ok_or_else(|| {
            bad("reasoning_effort must be none, minimal, low, medium, high, xhigh, or max")
        }),
        Some(_) => Err(bad("reasoning_effort must be a string")),
    }
}

/// Reads the vLLM/SGLang alias `chat_template_kwargs.enable_thinking` (a bool).
/// Other keys are rejected with a clear error: kwargs never reach the chat template.
fn enable_thinking(object: &Map<String, Value>) -> Result<Option<ThinkingMode>, ServerError> {
    let Some(kwargs) = object.get("chat_template_kwargs") else {
        return Ok(None);
    };
    let Value::Object(map) = kwargs else {
        return Err(bad("chat_template_kwargs must be an object"));
    };
    if let Some(key) = map.keys().find(|key| *key != "enable_thinking") {
        return Err(bad(format!(
            "chat_template_kwargs accepts only enable_thinking, not {key}"
        )));
    }
    match map.get("enable_thinking") {
        None => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(ThinkingMode::On)),
        Some(Value::Bool(false)) => Ok(Some(ThinkingMode::Off)),
        Some(_) => Err(bad("enable_thinking must be a boolean")),
    }
}

/// Reads `stop`: an array of strings.
pub(super) fn stops(object: &Map<String, Value>) -> Result<Vec<String>, ServerError> {
    let Some(value) = object.get("stop") else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| bad("stop must be an array of strings"))?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            item.as_str()
                .map(str::to_string)
                .ok_or_else(|| bad(format!("stop[{index}] must be a string")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ChatInput, RequestedSampling, UNBOUNDED_TOKENS, parse_chat};
    use crate::EngError;
    use crate::family::sampler::{SamplingDefaults, SamplingParams};
    use crate::server::error::ServerError;
    use crate::tokenizer::{ReasoningEffort, ThinkingControl};
    use serde_json::{Value, json};

    fn user(text: &str) -> Value {
        json!([{"role": "user", "content": text}])
    }

    fn parse(body: &Value) -> Result<ChatInput, ServerError> {
        parse_chat(body.to_string().as_bytes())
    }

    fn rejected(body: &Value) -> String {
        match parse(body).expect_err("must be rejected") {
            ServerError::Eng(EngError::BadRequest(message)) => message,
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[test]
    fn min_tokens_is_an_integer_at_most_the_output_cap() {
        let ok = parse(&json!({
            "model": "m", "messages": user("hi"), "max_tokens": 8, "min_tokens": 8
        }))
        .expect("valid");
        assert_eq!(ok.min_tokens, 8);
        for (body, message) in [
            (
                json!({"model": "m", "messages": user("hi"), "max_tokens": 8, "min_tokens": 9}),
                "min_tokens must not exceed max_tokens",
            ),
            (
                json!({"model": "m", "messages": user("hi"), "min_tokens": -1}),
                "min_tokens must be an integer of at least 0",
            ),
            (
                json!({"model": "m", "messages": user("hi"), "min_tokens": 1.5}),
                "min_tokens must be an integer of at least 0",
            ),
        ] {
            let error = parse(&body).expect_err("invalid");
            assert!(
                format!("{error:?}").contains(message),
                "{error:?} does not contain {message}"
            );
        }
    }

    #[test]
    fn a_minimal_request_takes_the_contract_defaults() {
        let input = parse(&json!({"model": "m", "messages": user("hi")})).expect("valid");
        assert_eq!(input.model.as_deref(), Some("m"));
        assert_eq!(input.engine, None);
        assert_eq!(input.session, None);
        assert_eq!(input.max_tokens, UNBOUNDED_TOKENS);
        assert!(!input.stream);
        assert_eq!(input.thinking, ThinkingControl::DEFAULT);
        assert!(input.stops.is_empty());
        assert!(input.tools.is_empty());
        assert_eq!(input.sampling.temperature, None);
        assert_eq!(input.sampling.top_p, None);
        assert_eq!(input.sampling.top_k, None);
        assert_eq!(input.messages.len(), 1);
    }

    #[test]
    fn every_defined_field_reaches_the_input() {
        let body = json!({
            "model": "m", "x-engine": "e2", "x-session": "s1",
            "messages": user("hi"), "stream": true, "max_tokens": 16,
            "min_tokens": 4,
            "temperature": 0.25, "top_p": 0.5, "top_k": 40,
            "stop": ["END", "\n\n"], "x-thinking": "on",
            "tools": [{"type": "function", "function": {"name": "add"}}],
            "tool_choice": "auto"
        });
        let input = parse(&body).expect("valid");
        assert_eq!(input.engine.as_deref(), Some("e2"));
        assert_eq!(input.session.as_deref(), Some("s1"));
        assert_eq!(input.max_tokens, 16);
        assert_eq!(input.min_tokens, 4);
        assert!(input.stream);
        assert_eq!(input.stops, ["END", "\n\n"]);
        assert_eq!(input.thinking, ThinkingControl::ON);
        assert_eq!(input.tools.len(), 1);
        assert_eq!(input.sampling.temperature, Some(0.25));
        assert_eq!(input.sampling.top_p, Some(0.5));
        assert_eq!(input.sampling.top_k, Some(40));
        assert_eq!(
            SamplingParams::from_request(
                input.sampling.temperature,
                input.sampling.top_p,
                input.sampling.top_k,
                &SamplingDefaults::CONTRACT
            ),
            SamplingParams::from_request(
                Some(0.25),
                Some(0.5),
                Some(40),
                &SamplingDefaults::CONTRACT
            )
        );
    }

    #[test]
    fn resolve_applies_each_requested_field_in_its_place() {
        let requested = RequestedSampling {
            temperature: Some(0.6),
            top_p: Some(0.8),
            top_k: Some(40),
            presence_penalty: Some(0.3),
            frequency_penalty: Some(0.4),
            min_p: Some(0.1),
            typical_p: Some(0.9),
            repetition_penalty: Some(1.2),
            ..RequestedSampling::default()
        };
        assert_eq!(
            requested.resolve(&SamplingDefaults::CONTRACT),
            SamplingParams::from_request(
                Some(0.6),
                Some(0.8),
                Some(40),
                &SamplingDefaults::CONTRACT
            )
            .and_then(|params| params.with_penalties(0.3, 0.4))
            .and_then(|params| params.with_extensions(0.1, 0.9, 1.2))
        );
        let mut out_of_bounds = requested;
        out_of_bounds.presence_penalty = Some(2.5);
        assert!(out_of_bounds.resolve(&SamplingDefaults::CONTRACT).is_err());
    }

    /// The defaults of a `generation_config.json` read under the extensions policy (raw switch
    /// word `switch`): `do_sample: false` makes them greedy and the file's penalty is the
    /// default of a request that omits the field. The reader takes the raw word, so the resolver
    /// needs no environment.
    fn extension_defaults(switch: Option<&str>) -> SamplingDefaults {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"do_sample": false, "repetition_penalty": 1.1, "top_p": 0.9}"#,
        )
        .expect("write generation_config.json");
        crate::family::sampler::SamplingDefaults::from_model_dir_with(dir.path(), switch)
            .expect("defaults")
            .values
    }

    #[test]
    fn a_request_without_repetition_penalty_inherits_the_file_value_and_a_set_one_wins() {
        let defaults = extension_defaults(Some("1"));
        assert_eq!(defaults.repetition_penalty, 1.1);
        let omitted = RequestedSampling::default()
            .resolve(&defaults)
            .expect("params");
        assert_eq!(omitted.repetition_penalty(), 1.1);
        assert!(
            omitted.has_penalties(),
            "the file's penalty reaches the sampler: {omitted:?}"
        );
        assert!(omitted.is_greedy(), "do_sample false: {omitted:?}");
        let body = json!({
            "model": "m", "messages": user("hi"), "repetition_penalty": 1.3
        });
        let input = parse(&body).expect("valid");
        assert_eq!(input.sampling.repetition_penalty, Some(1.3));
        let set = input.sampling.resolve(&defaults).expect("params");
        assert_eq!(set.repetition_penalty(), 1.3);
        assert!(
            set.is_greedy(),
            "a set penalty leaves the greedy default alone"
        );
        // The neutral value is a set value too: it switches the file's penalty off for this request.
        let neutral = RequestedSampling {
            repetition_penalty: Some(1.0),
            ..RequestedSampling::default()
        }
        .resolve(&defaults)
        .expect("params");
        assert_eq!(neutral.repetition_penalty(), 1.0);
        assert!(!neutral.has_penalties(), "{neutral:?}");
        // Under the default policy the same file is three numbers: no penalty and not greedy.
        for switch in [None, Some("0")] {
            let off = extension_defaults(switch);
            let resolved = RequestedSampling::default().resolve(&off).expect("params");
            assert_eq!(resolved.repetition_penalty(), 1.0, "switch {switch:?}");
            assert!(!resolved.is_greedy(), "switch {switch:?}: {resolved:?}");
        }
    }

    #[test]
    fn a_set_temperature_samples_over_a_do_sample_false_default() {
        let defaults = extension_defaults(Some("1"));
        assert_eq!(defaults.temperature, 0.0);
        let sampled = RequestedSampling {
            temperature: Some(0.5),
            ..RequestedSampling::default()
        }
        .resolve(&defaults)
        .expect("params");
        assert!(!sampled.is_greedy(), "{sampled:?}");
        assert_eq!(sampled.temperature(), 0.5);
        assert_eq!(sampled.top_p(), 0.9, "the file's top_p stays the default");
        assert_eq!(sampled.repetition_penalty(), 1.1);
    }

    #[test]
    fn tool_choice_none_removes_the_tools() {
        let body = json!({
            "model": "m", "messages": user("hi"),
            "tools": [{"type": "function", "function": {"name": "add"}}],
            "tool_choice": "none"
        });
        assert!(parse(&body).expect("valid").tools.is_empty());
    }

    #[test]
    fn a_body_that_is_not_json_or_not_an_object_is_rejected() {
        let error = parse_chat(b"{\"messages\":").expect_err("truncated");
        assert!(matches!(error, ServerError::Eng(EngError::BadRequest(_))));
        assert!(rejected(&json!([1, 2])).contains("JSON object"));
    }

    #[test]
    fn a_body_nested_beyond_the_recursion_limit_is_rejected() {
        let nested = format!("{}1{}", "[".repeat(200), "]".repeat(200));
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}],"tools":{nested}}}"#
        );
        let error = parse_chat(body.as_bytes()).expect_err("too deep");
        match error {
            ServerError::Eng(EngError::BadRequest(message)) => {
                assert!(message.contains("recursion limit"), "{message}");
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[test]
    fn max_tokens_below_1_names_field() {
        for bad in [json!(0), json!(-3), json!(1.5), json!("8"), json!(null)] {
            let message =
                rejected(&json!({"model": "m", "messages": user("hi"), "max_tokens": bad}));
            assert!(message.contains("max_tokens"), "{bad}: {message}");
        }
    }

    #[test]
    fn max_completion_tokens_alone_parses() {
        let body = json!({"model": "m", "messages": user("hi"), "max_completion_tokens": 16});
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, 16);
        assert_eq!(input.max_tokens_source, "max_completion_tokens");
    }

    #[test]
    fn max_tokens_alone_names_itself_as_the_source() {
        let body = json!({"model": "m", "messages": user("hi"), "max_tokens": 12});
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, 12);
        assert_eq!(input.max_tokens_source, "max_tokens");
    }

    #[test]
    fn both_token_fields_equal_uses_max_completion_tokens() {
        let body = json!({"model": "m", "messages": user("hi"), "max_tokens": 16, "max_completion_tokens": 16});
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, 16);
        assert_eq!(input.max_tokens_source, "max_completion_tokens");
    }

    #[test]
    fn both_token_fields_differing_takes_max_completion_tokens() {
        let body = json!({
            "model": "m",
            "messages": user("hi"),
            "max_tokens": 8,
            "max_completion_tokens": 16
        });
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, 16);
        assert_eq!(input.max_tokens_source, "max_completion_tokens");
    }

    #[test]
    fn an_absent_cap_defaults_with_default_as_the_source() {
        let body = json!({"model": "m", "messages": user("hi")});
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, UNBOUNDED_TOKENS);
        assert_eq!(input.max_tokens_source, "default");
    }

    #[test]
    fn a_null_max_completion_tokens_counts_as_absent() {
        let body = json!({"model": "m", "messages": user("hi"), "max_completion_tokens": null});
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, UNBOUNDED_TOKENS);
        assert_eq!(input.max_tokens_source, "default");
    }

    #[test]
    fn a_null_max_completion_tokens_falls_back_to_max_tokens() {
        let body = json!({
            "model": "m",
            "messages": user("hi"),
            "max_tokens": 12,
            "max_completion_tokens": null
        });
        let input = parse(&body).expect("valid");
        assert_eq!(input.max_tokens, 12);
        assert_eq!(input.max_tokens_source, "max_tokens");
    }

    #[test]
    fn both_token_fields_invalid_names_max_tokens_first() {
        let body = json!({
            "model": "m",
            "messages": user("hi"),
            "max_tokens": 0,
            "max_completion_tokens": -1
        });
        let message = rejected(&body);
        assert!(message.contains("max_tokens"), "{message}");
        assert!(
            !message.contains("max_completion_tokens"),
            "the refusal names the first-read field: {message}"
        );
    }

    #[test]
    fn an_invalid_max_tokens_refuses_even_with_a_valid_max_completion_tokens() {
        let body = json!({
            "model": "m",
            "messages": user("hi"),
            "max_tokens": 0,
            "max_completion_tokens": 16
        });
        let message = rejected(&body);
        assert!(message.contains("max_tokens"), "{message}");
    }

    #[test]
    fn an_invalid_max_completion_tokens_refuses_even_with_a_valid_max_tokens() {
        let body = json!({
            "model": "m",
            "messages": user("hi"),
            "max_tokens": 16,
            "max_completion_tokens": 0
        });
        let message = rejected(&body);
        assert!(message.contains("max_completion_tokens"), "{message}");
    }

    #[test]
    fn max_completion_tokens_below_1_names_field() {
        // null is not in the list: it counts as absent, not invalid.
        for bad in [json!(0), json!(-3), json!(1.5), json!("8")] {
            let message = rejected(
                &json!({"model": "m", "messages": user("hi"), "max_completion_tokens": bad}),
            );
            assert!(
                message.contains("max_completion_tokens"),
                "{bad}: {message}"
            );
        }
    }

    #[test]
    fn a_huge_max_completion_tokens_saturates_at_the_u32_limit() {
        let body =
            json!({"model": "m", "messages": user("hi"), "max_completion_tokens": 1_u64 << 40});
        assert_eq!(parse(&body).expect("valid").max_tokens, u32::MAX);
    }

    #[test]
    fn a_huge_max_tokens_saturates_at_the_u32_limit() {
        let body = json!({"model": "m", "messages": user("hi"), "max_tokens": 1_u64 << 40});
        assert_eq!(parse(&body).expect("valid").max_tokens, u32::MAX);
    }

    #[test]
    fn temperature_out_of_range_returns_badrequest() {
        let low = rejected(&json!({"model": "m", "messages": user("hi"), "temperature": -0.1}));
        assert!(low.contains("temperature"), "{low}");
        let high = rejected(&json!({"model": "m", "messages": user("hi"), "temperature": 2.5}));
        assert!(high.contains("temperature"), "{high}");
        let kind = rejected(&json!({"model": "m", "messages": user("hi"), "temperature": "hot"}));
        assert!(kind.contains("temperature"), "{kind}");
    }

    #[test]
    fn top_p_out_of_range_names_the_field() {
        let message = rejected(&json!({"model": "m", "messages": user("hi"), "top_p": 1.5}));
        assert!(message.contains("top_p"), "{message}");
    }

    #[test]
    fn top_k_must_be_a_whole_number_from_zero() {
        for bad in [json!(-1), json!(2.5), json!("4")] {
            let message = rejected(&json!({"model": "m", "messages": user("hi"), "top_k": bad}));
            assert!(message.contains("top_k"), "{bad}: {message}");
        }
        let zero = parse(&json!({"model": "m", "messages": user("hi"), "top_k": 0}));
        assert!(zero.is_ok(), "top_k 0 turns the filter off");
    }

    #[test]
    fn a_null_sampling_field_in_a_request_stays_a_bad_request() {
        // The file loader treats an explicit null as an absent key, but a request field stays
        // checked against the contract: a null is a wrong type and fails with 400.
        for field in ["temperature", "top_p", "top_k"] {
            let body = json!({"model": "m", "messages": user("hi"), field: null});
            let message = rejected(&body);
            assert!(message.contains(field), "{field}: {message}");
        }
    }

    #[test]
    fn stream_stop_and_thinking_check_their_types() {
        let stream = rejected(&json!({"model": "m", "messages": user("hi"), "stream": "yes"}));
        assert!(stream.contains("stream"), "{stream}");
        let stop = rejected(&json!({"model": "m", "messages": user("hi"), "stop": "END"}));
        assert!(stop.contains("stop"), "{stop}");
        let item = rejected(&json!({"model": "m", "messages": user("hi"), "stop": ["a", 3]}));
        assert!(item.contains("stop[1]"), "{item}");
        let mode = rejected(&json!({"model": "m", "messages": user("hi"), "x-thinking": "maybe"}));
        assert!(mode.contains("x-thinking"), "{mode}");
    }

    #[test]
    fn enable_thinking_alias_converts() {
        let on = parse(&json!({
            "model": "m", "messages": user("hi"),
            "chat_template_kwargs": {"enable_thinking": true}
        }));
        assert_eq!(on.expect("valid").thinking, ThinkingControl::ON);
        let off = parse(&json!({
            "model": "m", "messages": user("hi"),
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        assert_eq!(off.expect("valid").thinking, ThinkingControl::OFF);
        let empty = parse(&json!({
            "model": "m", "messages": user("hi"),
            "chat_template_kwargs": {}
        }));
        assert_eq!(empty.expect("valid").thinking, ThinkingControl::DEFAULT);
    }

    #[test]
    fn enable_thinking_agrees_with_x_thinking() {
        let both = parse(&json!({
            "model": "m", "messages": user("hi"),
            "x-thinking": "on",
            "chat_template_kwargs": {"enable_thinking": true}
        }));
        assert_eq!(both.expect("valid").thinking, ThinkingControl::ON);
    }

    #[test]
    fn enable_thinking_conflicts_and_types_are_rejected() {
        let disagree = rejected(&json!({
            "model": "m", "messages": user("hi"),
            "x-thinking": "on",
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        assert!(disagree.contains("disagree"), "{disagree}");
        let not_bool = rejected(&json!({
            "model": "m", "messages": user("hi"),
            "chat_template_kwargs": {"enable_thinking": "true"}
        }));
        assert!(
            not_bool.contains("enable_thinking must be a boolean"),
            "{not_bool}"
        );
        let other_key = rejected(&json!({
            "model": "m", "messages": user("hi"),
            "chat_template_kwargs": {"temperature": 0.5}
        }));
        assert!(other_key.contains("only enable_thinking"), "{other_key}");
        let not_object = rejected(&json!({
            "model": "m", "messages": user("hi"),
            "chat_template_kwargs": true
        }));
        assert!(
            not_object.contains("chat_template_kwargs must be an object"),
            "{not_object}"
        );
    }

    #[test]
    fn thinking_off_and_default_convert() {
        let off = parse(&json!({"model": "m", "messages": user("hi"), "x-thinking": "off"}));
        assert_eq!(off.expect("valid").thinking, ThinkingControl::OFF);
        let default =
            parse(&json!({"model": "m", "messages": user("hi"), "x-thinking": "default"}));
        assert_eq!(default.expect("valid").thinking, ThinkingControl::DEFAULT);
    }

    #[test]
    fn reasoning_effort_parses_and_rejects_contradictions() {
        for (raw, expected) in [
            ("none", ReasoningEffort::None),
            ("minimal", ReasoningEffort::Minimal),
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
            ("xhigh", ReasoningEffort::XHigh),
            ("max", ReasoningEffort::Max),
        ] {
            let parsed =
                parse(&json!({"model": "m", "messages": user("hi"), "reasoning_effort": raw}))
                    .expect(raw);
            assert_eq!(parsed.thinking, ThinkingControl::with_effort(expected));
        }
        let null_effort =
            parse(&json!({"model": "m", "messages": user("hi"), "reasoning_effort": null}))
                .expect("null effort");
        assert_eq!(null_effort.thinking, ThinkingControl::DEFAULT);

        let conflict_off = rejected(&json!({
            "model": "m",
            "messages": user("hi"),
            "x-thinking": "off",
            "reasoning_effort": "high"
        }));
        assert!(conflict_off.contains("conflicts"), "{conflict_off}");

        let conflict_none = rejected(&json!({
            "model": "m",
            "messages": user("hi"),
            "x-thinking": "on",
            "reasoning_effort": "none"
        }));
        assert!(conflict_none.contains("conflicts"), "{conflict_none}");

        let unknown = rejected(&json!({
            "model": "m",
            "messages": user("hi"),
            "reasoning_effort": "turbo"
        }));
        assert!(unknown.contains("reasoning_effort"), "{unknown}");
    }

    #[test]
    fn routing_fields_must_be_strings() {
        for field in ["model", "x-engine", "x-session"] {
            let message = rejected(&json!({"messages": user("hi"), field: 7}));
            assert!(message.contains(field), "{field}: {message}");
        }
    }

    #[test]
    fn fields_outside_the_contract_pass_without_a_check() {
        let body = json!({"model": "m", "messages": user("hi"), "n": 1, "user": "u", "seed": 3});
        assert!(parse(&body).is_ok());
    }

    #[test]
    fn constrained_output_options_parse_cleanly_when_valid() {
        let json_obj = json!({"model": "m", "messages": user("hi"), "response_format": {"type": "json_object"}});
        let parsed = parse(&json_obj).expect("json_object accepted");
        assert_eq!(
            parsed.constraint,
            Some(crate::tokenizer::OutputConstraintKind::JsonObject)
        );

        let json_schema = json!({
            "model": "m", "messages": user("hi"),
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "reply", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, "strict": true}}
        });
        assert!(parse(&json_schema).is_ok());

        let required_tool = json!({
            "model": "m", "messages": user("hi"),
            "tools": [{"type": "function", "function": {"name": "add"}}],
            "tool_choice": "required"
        });
        assert!(parse(&required_tool).is_ok());

        let named_tool = json!({
            "model": "m", "messages": user("hi"),
            "tools": [{"type": "function", "function": {"name": "add"}}],
            "tool_choice": {"type": "function", "function": {"name": "add"}}
        });
        assert!(parse(&named_tool).is_ok());
    }

    #[test]
    fn constrained_output_validation_rejects_invalid_combinations_and_schemas() {
        let cases = [
            (
                json!({"response_format": {"type": "json_schema", "json_schema": {"name": "reply"}}}),
                "schema is required",
            ),
            (
                json!({"response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "bogus"}}}}),
                "unsupported JSON schema type",
            ),
            (
                json!({"response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object", "patternProperties": {}}}}}),
                "unsupported JSON schema keyword",
            ),
            (json!({"tool_choice": "required"}), "at least one tool"),
            (
                json!({"tools": [{"type": "function", "function": {"name": "add"}}], "tool_choice": {"type": "function", "function": {"name": "sub"}}}),
                "unknown tool",
            ),
            (
                json!({
                    "tools": [{"type": "function", "function": {"name": "add"}}],
                    "tool_choice": "required",
                    "response_format": {"type": "json_object"}
                }),
                "cannot be combined",
            ),
        ];
        for (extra, expected) in cases {
            let mut body = json!({"model": "m", "messages": user("hi")});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            let message = rejected(&body);
            assert!(message.contains(expected), "{extra}: {message}");
        }
    }

    #[test]
    fn sampling_extras_and_bounds_are_validated_strictly() {
        let valid = parse(&json!({
            "model": "m", "messages": user("hi"),
            "n": 3, "seed": 42, "presence_penalty": -1.5, "frequency_penalty": 2.0,
            "logit_bias": {"0": -100, "12": 100.0},
            "logprobs": true, "top_logprobs": 5,
            "stream": true, "stream_options": {"include_usage": false}
        }))
        .expect("valid request");
        assert_eq!(valid.n, 3);
        assert_eq!(valid.sampling.seed, Some(42));
        assert_eq!(valid.sampling.presence_penalty, Some(-1.5));
        assert_eq!(valid.sampling.frequency_penalty, Some(2.0));
        assert_eq!(valid.sampling.logit_bias, vec![(0, -100.0), (12, 100.0)]);
        assert_eq!(valid.sampling.logprobs_top_k, Some(5));
        assert!(!valid.stream_include_usage);

        let bad_cases = [
            (json!({"seed": -1}), "seed"),
            (json!({"seed": "42"}), "seed"),
            (json!({"presence_penalty": 2.5}), "presence_penalty"),
            (json!({"frequency_penalty": -2.1}), "frequency_penalty"),
            (json!({"logit_bias": {"abc": 1}}), "logit_bias"),
            (json!({"logit_bias": {"1": 101}}), "logit_bias"),
            (json!({"top_logprobs": 5}), "top_logprobs requires logprobs"),
            (
                json!({"logprobs": true, "top_logprobs": 21}),
                "top_logprobs",
            ),
            (json!({"n": 0}), "n must be"),
            (json!({"n": 9}), "n must be"),
            (json!({"stream_options": "yes"}), "stream_options"),
            (
                json!({"stream_options": {"include_usage": "no"}}),
                "include_usage",
            ),
        ];
        for (extra, expected) in bad_cases {
            let mut body = json!({"model": "m", "messages": user("hi")});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            let message = rejected(&body);
            assert!(message.contains(expected), "{extra}: {message}");
        }
    }

    #[test]
    fn a_malformed_response_format_gets_its_own_message() {
        let cases = [
            (json!("json"), "response_format must be an object"),
            (json!({}), "response_format.type is required"),
            (json!({"type": "xml"}), "response_format.type must be"),
            (
                json!({"type": "json_schema"}),
                "response_format.json_schema must be an object",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"schema": {}}}),
                "json_schema.name",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"name": "n", "schema": 3}}),
                "json_schema.schema",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {}, "strict": "yes"}}),
                "json_schema.strict",
            ),
        ];
        for (format, expected) in cases {
            let message =
                rejected(&json!({"model": "m", "messages": user("hi"), "response_format": format}));
            assert!(message.contains(expected), "{format}: {message}");
            assert!(
                !message.contains("grammar-constrained"),
                "{format}: {message}"
            );
        }
    }

    #[test]
    fn the_contract_schema_agrees_with_the_response_format_rules() {
        use crate::server::contract::matches_schema;
        let schema_format =
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {}}});
        for format in [
            json!({"type": "text"}),
            json!({"type": "json_object"}),
            schema_format,
        ] {
            let body = json!({"model": "m", "messages": user("hi"), "response_format": format});
            assert!(matches_schema("ChatRequest", &body), "{format}");
        }
        for format in [
            json!({"type": "xml"}),
            json!({"type": "json_schema"}),
            json!("json"),
        ] {
            let body = json!({"model": "m", "messages": user("hi"), "response_format": format});
            assert!(!matches_schema("ChatRequest", &body), "{format}");
        }
        let strict = json!([{"type": "function", "function": {"name": "f", "strict": "yes"}}]);
        let body = json!({"model": "m", "messages": user("hi"), "tools": strict});
        assert!(!matches_schema("ChatRequest", &body));
    }

    #[test]
    fn a_message_error_reaches_the_caller_with_its_field_path() {
        let body = json!({"model": "m", "messages": [{"role": "user"}]});
        assert!(rejected(&body).contains("messages[0].content"));
    }
}
