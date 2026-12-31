//! Model-agnostic declarative chat protocol descriptors owned by [`super::TokenizerBundle`].
//!
//! A [`ChatProtocol`] specifies four orthogonal contracts as pure data:
//! - [`ThinkingSchema`]: how [`ThinkingControl`] maps onto chat-template context variables
//!   and which capabilities are advertised on `GET /v1/system`.
//! - [`ReasoningFraming`]: how reasoning and content spans are delimited in rendered suffixes
//!   and decoded token streams.
//! - [`CallGrammar`]: how structured tool invocations are framed and parsed in assistant output.
//! - [`HistoryPolicy`]: how multi-turn message histories and tool calls normalize before rendering.
//!
//! Nothing in `engine/src/tokenizer` names a model family. Concrete family protocol constants live
//! alongside [`crate::family::FamilySpec`] in [`crate::family::chat_protocols`].

use super::{
    ChatTemplate, PromptMessage, Role, Thinking, Tokenizer, ToolCallSpec, toolcall::Start,
};
use crate::EngError;
use serde::Serialize;
use serde_json::{Map, Value, json};

/// Binary thinking mode requested by a client.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThinkingMode {
    #[default]
    Default,
    On,
    Off,
}

/// Graded reasoning effort requested by a client.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "none" => Some(Self::None),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub const fn discriminant(self) -> u8 {
        match self {
            Self::None => 1,
            Self::Minimal => 2,
            Self::Low => 3,
            Self::Medium => 4,
            Self::High => 5,
            Self::XHigh => 6,
            Self::Max => 7,
        }
    }
}

/// Structured thinking intent carried from an HTTP route to [`ChatProtocol`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ThinkingControl {
    pub mode: ThinkingMode,
    pub effort: Option<ReasoningEffort>,
}

impl ThinkingControl {
    pub const DEFAULT: Self = Self {
        mode: ThinkingMode::Default,
        effort: None,
    };
    pub const ON: Self = Self {
        mode: ThinkingMode::On,
        effort: None,
    };
    pub const OFF: Self = Self {
        mode: ThinkingMode::Off,
        effort: None,
    };

    pub const fn with_effort(effort: ReasoningEffort) -> Self {
        let mode = match effort {
            ReasoningEffort::None => ThinkingMode::Off,
            ReasoningEffort::Minimal
            | ReasoningEffort::Low
            | ReasoningEffort::Medium
            | ReasoningEffort::High
            | ReasoningEffort::XHigh
            | ReasoningEffort::Max => ThinkingMode::On,
        };
        Self {
            mode,
            effort: Some(effort),
        }
    }

    pub const fn is_default(self) -> bool {
        matches!(self.mode, ThinkingMode::Default) && self.effort.is_none()
    }

    pub const fn encode_pair(self) -> [u8; 2] {
        let mode = match self.mode {
            ThinkingMode::Default => 0,
            ThinkingMode::On => 1,
            ThinkingMode::Off => 2,
        };
        let effort = match self.effort {
            None => 0,
            Some(level) => level.discriminant(),
        };
        [mode, effort]
    }
}

impl From<Thinking> for ThinkingControl {
    fn from(thinking: Thinking) -> Self {
        match thinking {
            Thinking::Default => Self::DEFAULT,
            Thinking::On => Self::ON,
            Thinking::Off => Self::OFF,
        }
    }
}

/// Authoritative per-engine thinking capability descriptor exposed on `GET /v1/system`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ThinkingCapability {
    pub supported: bool,
    pub toggleable: bool,
    pub default: &'static str,
    pub efforts: &'static [&'static str],
}

impl ThinkingCapability {
    /// Capability descriptor for non-generative engines (such as decision classifiers)
    /// that never emit thinking tokens.
    pub const fn unsupported() -> Self {
        Self {
            supported: false,
            toggleable: false,
            default: "off",
            efforts: &[],
        }
    }
}

/// How [`ThinkingControl`] maps onto chat-template context variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThinkingSchema {
    /// Sets `enable_thinking: bool` for `mode != Default`.
    BooleanFlag { default_on: bool },
    /// Sets `enable_thinking: bool` and optional `reasoning_effort` (`"low"`/`"medium"`/`"xhigh"`).
    FlagAndEffort { default_on: bool },
    /// Sets `enable_thinking: bool` and optional `reasoning_effort`, one of the protocol's own
    /// `efforts` (`"none"` among them, for off), passed to the template by its own name.
    FlagAndNamedEfforts {
        default_on: bool,
        efforts: &'static [&'static str],
    },
    /// Sets `enable_thinking: bool` and optional `medium_effort: bool`.
    FlagAndMediumBool { default_on: bool },
    /// Sets `reasoning_effort` (`"none"`/`"minimal"`/`"low"`/`"medium"`/`"high"`/`"xhigh"`) and
    /// `enable_thinking: bool`. With `default_off` true, `Default` renders `"none"`.
    EffortSpectrum { default_off: bool },
    /// Sets only `reasoning_effort`, one of the protocol's own `efforts`, with no off switch.
    /// `Default` and `ThinkingMode::On` select `default`, and `ThinkingMode::Off` is refused.
    EffortOnly {
        default: &'static str,
        efforts: &'static [&'static str],
    },
    /// Template exposes no thinking toggle, and reasoning is model-controlled.
    ModelControlled,
    /// The checkpoint's own template exposes neither a thinking switch nor a `<think>` marker.
    /// The model cannot think, and strict mode refuses an override.
    Unsupported,
}

pub const STRICT_THINKING_ENV: &str = "ENGINESRV_STRICT_THINKING";

pub fn strict_thinking_enabled() -> bool {
    crate::env_switch::env_allows_default_on(STRICT_THINKING_ENV)
}

impl ThinkingSchema {
    pub const fn capability(self) -> ThinkingCapability {
        match self {
            Self::BooleanFlag { default_on } => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: if default_on { "on" } else { "off" },
                efforts: &["none", "high"],
            },
            Self::FlagAndEffort { default_on } => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: if default_on { "on" } else { "off" },
                efforts: &["none", "low", "medium", "high", "xhigh"],
            },
            Self::FlagAndNamedEfforts {
                default_on,
                efforts,
            } => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: if default_on { "on" } else { "off" },
                efforts,
            },
            Self::FlagAndMediumBool { default_on } => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: if default_on { "on" } else { "off" },
                efforts: &["none", "medium", "high"],
            },
            Self::EffortSpectrum { default_off } => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: if default_off { "off" } else { "on" },
                efforts: &["none", "minimal", "low", "medium", "high", "xhigh"],
            },
            Self::EffortOnly { default, efforts } => ThinkingCapability {
                supported: true,
                toggleable: false,
                default,
                efforts,
            },
            Self::ModelControlled => ThinkingCapability {
                supported: true,
                toggleable: false,
                default: "model",
                efforts: &[],
            },
            Self::Unsupported => ThinkingCapability::unsupported(),
        }
    }

    /// Validates `control` against this schema and inserts template context variables.
    ///
    /// With `strict` true (default, and `ENGINESRV_STRICT_THINKING=0` opts out during migration),
    /// explicitly unsupported toggles or effort levels fail with `EngError::BadRequest` (HTTP 400),
    /// matching [`Self::capability`] 1-to-1.
    pub fn apply_with_strictness(
        self,
        label: &'static str,
        control: ThinkingControl,
        strict: bool,
        context: &mut Map<String, Value>,
    ) -> Result<(), EngError> {
        match self {
            Self::ModelControlled => {
                if !control.is_default() && strict {
                    return Err(EngError::BadRequest(format!(
                        "{label} uses model-controlled thinking and does not accept x-thinking, enable_thinking, or reasoning_effort overrides"
                    )));
                }
                Ok(())
            }
            Self::Unsupported => {
                if !control.is_default() && strict {
                    return Err(EngError::BadRequest(format!(
                        "{label} does not support thinking and does not accept x-thinking, enable_thinking, or reasoning_effort overrides"
                    )));
                }
                Ok(())
            }
            Self::BooleanFlag { .. } => apply_boolean_flag(label, control, strict, context),
            Self::FlagAndEffort { .. } => apply_flag_and_effort(label, control, strict, context),
            Self::FlagAndNamedEfforts { efforts, .. } => {
                apply_flag_and_named_efforts(label, efforts, control, strict, context)
            }
            Self::FlagAndMediumBool { .. } => {
                apply_flag_and_medium_bool(label, control, strict, context)
            }
            Self::EffortOnly { default, efforts } => {
                apply_effort_only(label, default, efforts, control, strict, context)
            }
            Self::EffortSpectrum { default_off } => {
                apply_effort_spectrum(label, default_off, control, strict, context)
            }
        }
    }
}

/// `source` without its `{# ... #}` comments.
///
/// A comment names no variable and renders nothing.
/// A `{#` inside a string literal or a `{% raw %}` block is text, not a comment.
/// The scan then keeps that text, and the caller keeps the constant schema.
fn strip_jinja_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{#") {
        out.push_str(&rest[..start]);
        match rest[start + 2..].find("#}") {
            Some(end) => rest = &rest[start + 2 + end + 2..],
            None => break,
        }
    }
    out.push_str(rest);
    out
}

fn is_thinking_off(control: ThinkingControl) -> bool {
    matches!(control.mode, ThinkingMode::Off) || control.effort == Some(ReasoningEffort::None)
}

fn set_enable_thinking(control: ThinkingControl, context: &mut Map<String, Value>) -> bool {
    if is_thinking_off(control) {
        context.insert("enable_thinking".to_string(), json!(false));
        false
    } else if matches!(control.mode, ThinkingMode::On) || control.effort.is_some() {
        context.insert("enable_thinking".to_string(), json!(true));
        true
    } else {
        false
    }
}

fn apply_boolean_flag(
    label: &'static str,
    control: ThinkingControl,
    strict: bool,
    context: &mut Map<String, Value>,
) -> Result<(), EngError> {
    if let Some(effort) = control.effort
        && !matches!(effort, ReasoningEffort::None | ReasoningEffort::High)
        && strict
    {
        return Err(EngError::BadRequest(format!(
            "{label} supports binary thinking (reasoning_effort none or high), not {}",
            effort.as_str()
        )));
    }
    set_enable_thinking(control, context);
    Ok(())
}

fn apply_flag_and_effort(
    label: &'static str,
    control: ThinkingControl,
    strict: bool,
    context: &mut Map<String, Value>,
) -> Result<(), EngError> {
    if let Some(effort) = control.effort
        && matches!(effort, ReasoningEffort::Minimal | ReasoningEffort::Max)
        && strict
    {
        return Err(EngError::BadRequest(format!(
            "{label} supports reasoning_effort none, low, medium, high, or xhigh, not {}",
            effort.as_str()
        )));
    }
    if set_enable_thinking(control, context)
        && let Some(effort) = control.effort
    {
        let mapped = match effort {
            ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High | ReasoningEffort::XHigh | ReasoningEffort::Max => "xhigh",
            ReasoningEffort::None => unreachable!(),
        };
        context.insert("reasoning_effort".to_string(), json!(mapped));
    }
    Ok(())
}

fn apply_flag_and_named_efforts(
    label: &'static str,
    efforts: &'static [&'static str],
    control: ThinkingControl,
    strict: bool,
    context: &mut Map<String, Value>,
) -> Result<(), EngError> {
    if let Some(effort) = control.effort
        && !efforts.contains(&effort.as_str())
        && strict
    {
        return Err(EngError::BadRequest(format!(
            "{label} supports reasoning_effort {}, not {}",
            efforts.join(", "),
            effort.as_str()
        )));
    }
    if set_enable_thinking(control, context)
        && let Some(effort) = control.effort
    {
        context.insert("reasoning_effort".to_string(), json!(effort.as_str()));
    }
    Ok(())
}

fn apply_flag_and_medium_bool(
    label: &'static str,
    control: ThinkingControl,
    strict: bool,
    context: &mut Map<String, Value>,
) -> Result<(), EngError> {
    if let Some(effort) = control.effort
        && matches!(
            effort,
            ReasoningEffort::Minimal
                | ReasoningEffort::Low
                | ReasoningEffort::XHigh
                | ReasoningEffort::Max
        )
        && strict
    {
        return Err(EngError::BadRequest(format!(
            "{label} supports reasoning_effort none, medium, or high, not {}",
            effort.as_str()
        )));
    }
    if set_enable_thinking(control, context)
        && let Some(effort) = control.effort
    {
        let medium = matches!(
            effort,
            ReasoningEffort::Minimal | ReasoningEffort::Low | ReasoningEffort::Medium
        );
        context.insert("medium_effort".to_string(), json!(medium));
    }
    Ok(())
}

fn apply_effort_only(
    label: &'static str,
    default: &'static str,
    efforts: &'static [&'static str],
    control: ThinkingControl,
    strict: bool,
    context: &mut Map<String, Value>,
) -> Result<(), EngError> {
    if is_thinking_off(control) {
        if strict {
            return Err(EngError::BadRequest(format!(
                "{label} always reasons and does not accept thinking off"
            )));
        }
        context.insert("reasoning_effort".to_string(), json!(default));
        return Ok(());
    }
    if let Some(effort) = control.effort {
        if efforts.contains(&effort.as_str()) {
            context.insert("reasoning_effort".to_string(), json!(effort.as_str()));
        } else if strict {
            return Err(EngError::BadRequest(format!(
                "{label} supports reasoning_effort {}, not {}",
                efforts.join(", "),
                effort.as_str()
            )));
        } else {
            context.insert("reasoning_effort".to_string(), json!(default));
        }
    } else {
        context.insert("reasoning_effort".to_string(), json!(default));
    }
    Ok(())
}

fn apply_effort_spectrum(
    label: &'static str,
    default_off: bool,
    control: ThinkingControl,
    strict: bool,
    context: &mut Map<String, Value>,
) -> Result<(), EngError> {
    if control.effort == Some(ReasoningEffort::Max) && strict {
        return Err(EngError::BadRequest(format!(
            "{label} supports reasoning_effort none, minimal, low, medium, high, or xhigh, not max"
        )));
    }
    match (control.mode, control.effort) {
        (ThinkingMode::Off, _) | (_, Some(ReasoningEffort::None)) => {
            context.insert("reasoning_effort".to_string(), json!("none"));
            context.insert("enable_thinking".to_string(), json!(false));
        }
        (_, Some(effort)) => {
            let mapped = match effort {
                ReasoningEffort::Max => "xhigh",
                other => other.as_str(),
            };
            context.insert("reasoning_effort".to_string(), json!(mapped));
            context.insert("enable_thinking".to_string(), json!(true));
        }
        (ThinkingMode::On, None) => {
            context.insert("reasoning_effort".to_string(), json!("high"));
            context.insert("enable_thinking".to_string(), json!(true));
        }
        (ThinkingMode::Default, None) => {
            if default_off {
                context.insert("reasoning_effort".to_string(), json!("none"));
            }
        }
    }
    Ok(())
}

/// How reasoning spans are delimited in decoded text and generation suffixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReasoningFraming {
    /// Paired open/close tags (`<think>`...`</think>`, `<|channel>thought`...`<channel|>`, etc.).
    /// With `generation_open_suffix` as `Some(s)`, a rendered prompt whose generation suffix ends
    /// with `s` begins decoding in [`Start::Reasoning`].
    Delimited {
        open: &'static str,
        close: &'static str,
        generation_open_suffix: Option<&'static str>,
    },
    /// Section-tagged assistant messages (`<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`),
    /// with an optional role/name header token (`turn_header`, e.g. `"<|message_model|>"`) stripped
    /// before the next section or tool-call opener.
    SectionTagged {
        turn_header: Option<&'static str>,
        thinking: &'static str,
        content: &'static str,
        end: &'static str,
    },
    /// Harmony/ATEM recipient-tagged assistant messages (`<|start|>assistant to=self<|message|>`,
    /// `to=commentary<|message|>`, `to=user<|message|>`, `<|eom|>`, `<|eot|>`). Recipient headers
    /// up to the next marker are harness text and are never emitted. Generation begins inside a
    /// recipient header.
    RecipientTagged {
        turn_header: &'static str,
        thinking: &'static str,
        commentary: &'static str,
        content: &'static str,
        end_of_message: &'static str,
        end_of_turn: &'static str,
    },
}

impl ReasoningFraming {
    pub const fn opens_in_generation_prompt(self) -> bool {
        matches!(
            self,
            Self::Delimited {
                generation_open_suffix: Some(_),
                ..
            }
        )
    }

    pub const fn open_suffix(self) -> Option<&'static str> {
        match self {
            Self::Delimited {
                generation_open_suffix,
                ..
            } => generation_open_suffix,
            Self::SectionTagged { .. } | Self::RecipientTagged { .. } => None,
        }
    }

    /// Model-agnostic closing sequence for transitioning from reasoning into answer/content output.
    pub const fn transition_close_text(self) -> &'static str {
        match self {
            Self::Delimited { close, .. } => close,
            Self::SectionTagged { content, .. } | Self::RecipientTagged { content, .. } => content,
        }
    }

    /// Returns the answer-phase transition sequence: unconstrained `SectionTagged` closes the
    /// thinking section and opens the assistant content header (`{end}{turn_header}{content}`),
    /// while grammar-constrained decoding emits the `ReasoningPreamble::close_marker` form.
    pub fn transition_close_text_for_mode(self, constrained: bool) -> String {
        if constrained {
            return self.transition_close_text().to_string();
        }
        match self {
            Self::Delimited { close, .. } => close.to_string(),
            Self::SectionTagged {
                turn_header: Some(hdr),
                content,
                end,
                ..
            } => format!("{end}{hdr}{content}"),
            Self::SectionTagged {
                turn_header: None,
                content,
                end,
                ..
            } => format!("{end}{content}"),
            Self::RecipientTagged {
                turn_header,
                content,
                end_of_message,
                ..
            } => format!("{end_of_message}{turn_header} {content}"),
        }
    }
}

/// Tool-call wire syntax inside assistant output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallGrammar {
    /// `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
    XmlFunction,
    /// `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`
    XmlArgPairs,
    /// `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>`
    ColonBrace,
    /// `<open>{"name":"NAME","args":{...}}<close>`
    JsonEnvelope {
        open: &'static str,
        close: &'static str,
    },
    /// `[TOOL_CALLS]NAME[ARGS]{...}` with no closing marker. Parallel calls concatenate,
    /// and the final call ends at end of generation.
    MistralArgs,
    /// `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="K">V</atem:parameter></atem:invoke></atem:function_calls>`
    AtemFunction,
    /// Tool-call parsing disabled.
    Disabled,
}

impl CallGrammar {
    pub const fn open_marker(self) -> Option<&'static str> {
        match self {
            Self::XmlFunction | Self::XmlArgPairs => Some("<tool_call>"),
            Self::ColonBrace => Some("<|tool_call>"),
            Self::JsonEnvelope { open, .. } => Some(open),
            Self::MistralArgs => Some("[TOOL_CALLS]"),
            Self::AtemFunction => Some("<atem:function_calls>"),
            Self::Disabled => None,
        }
    }

    pub const fn close_marker(self) -> Option<&'static str> {
        match self {
            Self::XmlFunction | Self::XmlArgPairs => Some("</tool_call>"),
            Self::ColonBrace => Some("<tool_call|>"),
            Self::JsonEnvelope { close, .. } => Some(close),
            Self::AtemFunction => Some("</atem:function_calls>"),
            Self::MistralArgs | Self::Disabled => None,
        }
    }
}

/// Message-history normalization rules owned by [`ChatProtocol`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HistoryPolicy {
    pub developer_as_system: bool,
    pub escape_chatml: bool,
    pub strip_reasoning_unless_replay: bool,
    pub allow_tools: bool,
    pub openai_tool_call_shape: bool,
    /// Message data that contains an added-token string is encoded as ordinary text, never
    /// as a control token. Only the template's own scaffolding yields added tokens. This is
    /// the reference encoder's rule for the models that document it ("data cannot inject").
    /// One model card's documented usage relies on it: a user turn ending in a text
    /// `<think>` prefills the thinking as text. The template marks such data and the bundle
    /// encodes the marked spans ordinarily.
    pub data_ordinary: bool,
}

/// This is the load-time vocabulary and behavioral template contract, validated
/// as a bundle opens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoadVerification {
    pub enabled: bool,
    pub required_tokens: &'static [&'static str],
    pub require_special_markers: bool,
    pub expected_generation_suffix: Option<&'static str>,
    pub thinking_on_marker: Option<&'static str>,
    pub thinking_off_marker: Option<&'static str>,
}

/// Special-token IDs that [`super::IncrementalDecoder`] emits as literal markup instead of
/// skipping under `skip_special_tokens = true`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreservedMarkers {
    entries: Vec<(u32, &'static str)>,
}

impl PreservedMarkers {
    /// Resolves `markers` against `tokenizer`, retaining only IDs marked `special: true`.
    /// Non-special added tokens already decode through normal BPE.
    pub(crate) fn resolve(tokenizer: &Tokenizer, markers: &[&'static str]) -> Self {
        let mut entries = Vec::new();
        for &marker in markers {
            if let Some(id) = tokenizer.token_id(marker)
                && tokenizer.is_special_token_id(id)
                && !entries.iter().any(|(existing, _)| *existing == id)
            {
                entries.push((id, marker));
            }
        }
        Self { entries }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn lookup(&self, id: u32) -> Option<&'static str> {
        self.entries
            .iter()
            .find_map(|&(marker_id, text)| (marker_id == id).then_some(text))
    }
}

/// Complete model-agnostic declarative chat protocol attached to a [`super::TokenizerBundle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChatProtocol {
    pub name: &'static str,
    pub thinking: ThinkingSchema,
    pub framing: ReasoningFraming,
    pub calls: CallGrammar,
    pub history: HistoryPolicy,
    pub preserved_markers: &'static [&'static str],
    pub verification: LoadVerification,
}

impl Default for ChatProtocol {
    fn default() -> Self {
        Self::GENERIC
    }
}

impl ChatProtocol {
    /// Untyped fallback protocol used by `fake` engines and standalone synthetic unit fixtures.
    pub const GENERIC: Self = Self {
        name: "generic",
        thinking: ThinkingSchema::BooleanFlag { default_on: false },
        framing: ReasoningFraming::Delimited {
            open: "<think>",
            close: "</think>",
            generation_open_suffix: Some("<think>\n"),
        },
        calls: CallGrammar::XmlFunction,
        history: HistoryPolicy {
            developer_as_system: true,
            escape_chatml: true,
            strip_reasoning_unless_replay: true,
            allow_tools: true,
            openai_tool_call_shape: false,
            data_ordinary: false,
        },
        preserved_markers: &[],
        verification: LoadVerification {
            enabled: false,
            required_tokens: &[],
            require_special_markers: false,
            expected_generation_suffix: None,
            thinking_on_marker: None,
            thinking_off_marker: None,
        },
    };

    /// This constant is the standard `<think>`/`</think>` + `<tool_call><function=...>`
    /// protocol used as the default standalone parser profile with no bundle involved.
    pub const XML_THINK_DEFAULT: Self = Self {
        name: "xml_think",
        thinking: ThinkingSchema::BooleanFlag { default_on: true },
        framing: ReasoningFraming::Delimited {
            open: "<think>",
            close: "</think>",
            generation_open_suffix: Some("<think>\n"),
        },
        calls: CallGrammar::XmlFunction,
        history: HistoryPolicy {
            developer_as_system: true,
            escape_chatml: true,
            strip_reasoning_unless_replay: true,
            allow_tools: true,
            openai_tool_call_shape: false,
            data_ordinary: false,
        },
        preserved_markers: &["<think>", "</think>", "<tool_call>", "</tool_call>"],
        verification: LoadVerification {
            enabled: false,
            required_tokens: &[],
            require_special_markers: false,
            expected_generation_suffix: None,
            thinking_on_marker: None,
            thinking_off_marker: None,
        },
    };

    pub const fn capability(self) -> ThinkingCapability {
        self.thinking.capability()
    }

    /// Thinking schema for a checkpoint loaded on the generic protocol, decided from its own
    /// chat template. The constant schema claims a toggle the template may not have. Template
    /// code that names `enable_thinking` or `reasoning_effort` keeps it. Code that emits the
    /// `<think>` marker itself is model-controlled. A template with neither cannot think. A
    /// template that does not render the load probe keeps the constant schema.
    pub(crate) fn generic_thinking_for(source: &str, template: &ChatTemplate) -> ThinkingSchema {
        let code = strip_jinja_comments(source);
        if code.contains("enable_thinking") || code.contains("reasoning_effort") {
            return ThinkingSchema::BooleanFlag { default_on: false };
        }
        let ReasoningFraming::Delimited { open, .. } = Self::GENERIC.framing else {
            return ThinkingSchema::BooleanFlag { default_on: false };
        };
        if code.contains(open) {
            return ThinkingSchema::ModelControlled;
        }
        let probe = [PromptMessage {
            role: Role::User,
            content: Some("probe".to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        match template.render_load_probe(&probe, None) {
            Ok(rendered) if rendered.contains(open) => ThinkingSchema::ModelControlled,
            Ok(_) => ThinkingSchema::Unsupported,
            Err(_) => ThinkingSchema::BooleanFlag { default_on: false },
        }
    }

    /// Derives the initial parser state directly from the rendered prompt text.
    ///
    /// For a provided `head` (rendered without generation prompt) that is a byte-prefix of `full`,
    /// only the generation-prompt tail is inspected. Therefore literal markers inside user or
    /// assistant messages can never trigger `Start::Reasoning`.
    pub fn initial_start(self, full: &str, head: Option<&str>) -> Start {
        let Some(open_suffix) = self.framing.open_suffix() else {
            return Start::Content;
        };
        let tail = match head.and_then(|prefix| full.strip_prefix(prefix)) {
            Some(gen_tail) => gen_tail,
            None => trailing_generation_segment(full),
        };
        if ends_with_open_suffix(tail, open_suffix) {
            Start::Reasoning
        } else {
            Start::Content
        }
    }

    /// Returns whether this protocol's framing and tool-call grammar can enforce output
    /// constraints. Recipient-tagged Harmony framing is qualified with the ATEM tool grammar,
    /// and either alone remains refused so the engine capability reports the actual support.
    pub const fn supports_output_constraints(self) -> bool {
        match (self.framing, self.calls) {
            (ReasoningFraming::RecipientTagged { .. }, CallGrammar::AtemFunction) => true,
            (ReasoningFraming::RecipientTagged { .. }, _) => false,
            (_, CallGrammar::AtemFunction) => false,
            _ => true,
        }
    }

    pub fn validate_thinking(self, control: ThinkingControl) -> Result<(), EngError> {
        let mut scratch = Map::new();
        self.thinking.apply_with_strictness(
            self.name,
            control,
            strict_thinking_enabled(),
            &mut scratch,
        )
    }

    pub(crate) fn apply_thinking(
        self,
        control: ThinkingControl,
        context: &mut Map<String, Value>,
    ) -> Result<(), EngError> {
        self.thinking
            .apply_with_strictness(self.name, control, strict_thinking_enabled(), context)
    }

    /// Verifies at load time that `tokenizer` and `template` satisfy this protocol's declarative
    /// vocabulary, thinking, and tool-call rendering contract.
    pub(crate) fn validate_loaded(
        self,
        template: &ChatTemplate,
        tokenizer: &Tokenizer,
    ) -> Result<(), EngError> {
        if !self.verification.enabled {
            return Ok(());
        }
        self.validate_required_tokens(tokenizer)?;

        let probe = [PromptMessage {
            role: Role::User,
            content: Some("probe".to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];

        match self.thinking {
            ThinkingSchema::EffortOnly { efforts, .. } => {
                self.validate_effort_only_probe(template, &probe, efforts)?;
            }
            ThinkingSchema::ModelControlled => {
                self.validate_model_controlled_probe(template, &probe)?;
            }
            ThinkingSchema::Unsupported => {}
            _ => {
                self.validate_toggle_thinking_probe(template, &probe)?;
            }
        }

        if self.history.allow_tools
            && let Some(call_open) = self.calls.open_marker()
        {
            self.validate_tool_call_probe(template, call_open)?;
        }

        Ok(())
    }

    fn validate_required_tokens(self, tokenizer: &Tokenizer) -> Result<(), EngError> {
        let check = self.verification;
        let label = self.name;
        for &token in check.required_tokens {
            let Some(id) = tokenizer.token_id(token) else {
                return Err(EngError::Checkpoint(format!(
                    "{label} protocol requires token {token:?} in the tokenizer vocabulary"
                )));
            };
            if check.require_special_markers && !tokenizer.is_special_token_id(id) {
                return Err(EngError::Checkpoint(format!(
                    "{label} protocol requires {token:?} to be a special token"
                )));
            }
        }
        Ok(())
    }

    fn validate_effort_only_probe(
        self,
        template: &ChatTemplate,
        probe: &[PromptMessage],
        efforts: &[&str],
    ) -> Result<(), EngError> {
        let check = self.verification;
        let label = self.name;
        let probes: Vec<ThinkingControl> = efforts
            .iter()
            .filter_map(|raw| ReasoningEffort::parse(raw))
            .map(ThinkingControl::with_effort)
            .take(2)
            .collect();
        let rendered: Vec<String> = probes
            .iter()
            .map(|&control| {
                template.render(probe, &[], control).map_err(|error| {
                    EngError::Checkpoint(format!(
                        "{label} protocol chat template failed effort load probe: {}",
                        error.describe()
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        if rendered.len() == 2 && rendered[0] == rendered[1] {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol chat template produced identical output for reasoning_effort {} and {}",
                efforts[0], efforts[1]
            )));
        }
        let rendered_default = template
            .render(probe, &[], ThinkingControl::DEFAULT)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed default effort probe: {}",
                    error.describe()
                ))
            })?;
        if let Some(suffix) = check.expected_generation_suffix
            && !rendered_default.ends_with(suffix)
        {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol chat template must end generation prompts with {suffix:?}"
            )));
        }
        Ok(())
    }

    fn validate_model_controlled_probe(
        self,
        template: &ChatTemplate,
        probe: &[PromptMessage],
    ) -> Result<(), EngError> {
        let check = self.verification;
        let label = self.name;
        let on = template
            .render_load_probe(probe, Some(true))
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed load probe: {}",
                    error.describe()
                ))
            })?;
        let off = template
            .render_load_probe(probe, Some(false))
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed load probe: {}",
                    error.describe()
                ))
            })?;
        if on != off {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol declares model-controlled thinking, but its template varies on enable_thinking"
            )));
        }
        if let Some(suffix) = check.expected_generation_suffix
            && !on.ends_with(suffix)
        {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol chat template must end generation prompts with {suffix:?}"
            )));
        }
        Ok(())
    }

    fn validate_toggle_thinking_probe(
        self,
        template: &ChatTemplate,
        probe: &[PromptMessage],
    ) -> Result<(), EngError> {
        let check = self.verification;
        let label = self.name;
        let on = template
            .render(probe, &[], ThinkingControl::ON)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed thinking-on load probe: {}",
                    error.describe()
                ))
            })?;
        let off = template
            .render(probe, &[], ThinkingControl::OFF)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed thinking-off load probe: {}",
                    error.describe()
                ))
            })?;
        if on == off {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol chat template produced identical output for thinking on and off"
            )));
        }
        if let Some(open_suffix) = self.framing.open_suffix()
            && check.thinking_on_marker == Some(open_suffix)
        {
            if !ends_with_open_suffix(&on, open_suffix) || ends_with_open_suffix(&off, open_suffix)
            {
                return Err(EngError::Checkpoint(format!(
                    "{label} protocol chat template does not honor open suffix {open_suffix:?} under thinking toggle"
                )));
            }
        } else if let Some(on_marker) = check.thinking_on_marker {
            if !on.contains(on_marker) {
                return Err(EngError::Checkpoint(format!(
                    "{label} protocol chat template does not emit {on_marker:?} when thinking is on"
                )));
            }
            if check.thinking_off_marker.is_none() && off.contains(on_marker) {
                return Err(EngError::Checkpoint(format!(
                    "{label} protocol chat template still emits {on_marker:?} when thinking is off"
                )));
            }
        }
        if let Some(off_marker) = check.thinking_off_marker
            && !off.contains(off_marker)
        {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol chat template does not emit {off_marker:?} when thinking is off"
            )));
        }
        Ok(())
    }

    fn validate_tool_call_probe(
        self,
        template: &ChatTemplate,
        call_open: &str,
    ) -> Result<(), EngError> {
        let label = self.name;
        let tool_probe = [
            PromptMessage {
                role: Role::User,
                content: Some("probe".to_string()),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            PromptMessage {
                role: Role::Assistant,
                content: None,
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: vec![ToolCallSpec {
                    id: "call_probe0".to_string(),
                    name: "probe_fn".to_string(),
                    arguments: "{}".to_string(),
                }],
            },
        ];
        let rendered = template
            .render_without_generation_prompt(&tool_probe, &[], ThinkingControl::DEFAULT)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed tool-call history probe: {}",
                    error.describe()
                ))
            })?;
        if !rendered.contains(call_open) {
            return Err(EngError::Checkpoint(format!(
                "{label} protocol chat template did not emit expected tool-call opener {call_open:?}"
            )));
        }
        Ok(())
    }
}

/// Fallback with no `head` render available: slices after the final turn-closing delimiter.
/// Literal markers inside message history therefore cannot be mistaken for a generation-prompt
/// suffix.
fn trailing_generation_segment(full: &str) -> &str {
    const TURN_CLOSERS: &[&str] = &[
        "<|im_end|>",
        "<turn|>",
        "<tool_response|>",
        "<|end_message|>",
        "<|observation|>",
    ];
    let cut = TURN_CLOSERS
        .iter()
        .filter_map(|closer| full.rfind(closer).map(|idx| idx + closer.len()))
        .max();
    match cut {
        Some(pos) => &full[pos..],
        None => full,
    }
}

/// Matches `open_suffix` literally. For a suffix that ends with `\n`, this also matches
/// the suffix without its trailing `\n` characters (such as `"<think>"` for `"<think>\n"`).
fn ends_with_open_suffix(text: &str, open_suffix: &str) -> bool {
    if text.ends_with(open_suffix) {
        return true;
    }
    if open_suffix.ends_with('\n') {
        let trimmed = open_suffix.trim_end_matches('\n');
        return !trimmed.is_empty() && text.ends_with(trimmed);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::ThinkingCapability;

    #[test]
    fn unsupported_thinking_capability_reports_off_with_no_efforts() {
        assert_eq!(
            ThinkingCapability::unsupported(),
            ThinkingCapability {
                supported: false,
                toggleable: false,
                default: "off",
                efforts: &[],
            }
        );
    }
}
