//! Declarative chat protocol descriptors owned by [`super::TokenizerBundle`].
//!
//! Each served family binds its [`ProtocolKind`] explicitly at load time. Load validates both the
//! vocabulary markers and the rendered template contract, resolves special markup IDs into
//! [`PreservedMarkers`] for [`super::IncrementalDecoder`], and derives initial [`Start`] states
//! from rendered prompt suffixes without token-tail decoding or output sniffing.

use super::{
    ChatTemplate, PromptMessage, Role, Thinking, Tokenizer, TokenizerBundle, TokenizerPin,
    toolcall::Start,
};
use crate::EngError;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::path::Path;

pub(crate) const INKLING_TEXT: &str = "<|content_text|>";
pub(crate) const INKLING_THINKING: &str = "<|content_thinking|>";
pub(crate) const INKLING_END: &str = "<|end_message|>";

// thinkingmachines/Inkling-2-Mini, revision ed40e7da625f594fc9c4990f5f66be24873c22d7.
const INKLING_PUBLISHER_PIN: TokenizerPin = TokenizerPin {
    tokenizer_json: hex_digest(b"7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
    tokenizer_config_json: hex_digest(
        b"bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
    ),
    chat_template_jinja: hex_digest(
        b"53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    ),
    generation_config_json: hex_digest(
        b"a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
    ),
    vocab_size: 200_058,
};

const fn hex_digest(hex: &[u8; 64]) -> [u8; 32] {
    const fn digit(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("invalid tokenizer digest"),
        }
    }
    let mut digest = [0; 32];
    let mut index = 0;
    while index < digest.len() {
        digest[index] = digit(hex[2 * index]) * 16 + digit(hex[2 * index + 1]);
        index += 1;
    }
    digest
}

/// Loads the pinned publisher Inkling 2 Mini tokenizer and unmodified chat template.
///
/// `default_off` is `false` on `inkling2_mini` (preserving the publisher's `0.9` default) and
/// `true` on `inkling2_loop` (keeping thinking default-off until qualified while supporting
/// explicit `on` / `off` / `reasoning_effort` requests).
pub fn load_inkling_bundle(dir: &Path, default_off: bool) -> Result<TokenizerBundle, EngError> {
    crate::storage_guard::require_local(dir, "Inkling tokenizer")?;
    let bundle = TokenizerBundle::load_for(
        dir,
        &INKLING_PUBLISHER_PIN,
        ProtocolKind::Inkling { default_off },
    )?;
    if !bundle.load_notes().is_empty() {
        return Err(EngError::Checkpoint(
            "Inkling 2 Mini requires the pinned publisher tokenizer bundle".into(),
        ));
    }
    Ok(bundle)
}

/// Explicit protocol profile bound to a [`super::TokenizerBundle`] at load time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProtocolKind {
    /// Untyped or synthetic test bundle (`fake` family and standalone unit fixtures).
    #[default]
    Generic,
    /// Qwen3.6-35B-A3B, Qwen3.8-27B, and SenseNova-Loop-9B.
    Qwen,
    /// Qwen3.8-Flash-Next (Qwen framing + `reasoning_effort` `low`/`medium`/`xhigh`).
    QwenFlashNext,
    /// Nemotron 3.5 Super (Qwen framing + `medium_effort`).
    Nemotron35,
    /// Raon-1-mini-preview (Qwen XML framing with `TYPE_CONTROL` markup tokens in GGUF).
    Raon1,
    /// Flint (model-controlled `<think>`/`</think>` + `<arg_key>`/`<arg_value>` tool calls).
    Flint,
    /// Gemma 4 / Nemotron Bolt E4B (`<|channel>thought\n...<channel|>` + Gemma tool calls).
    Gemma4,
    /// Inkling 2 Mini (`reasoning_effort` + `<|content_thinking|>` / `<|content_text|>`).
    Inkling { default_off: bool },
}

impl ProtocolKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Qwen => "qwen",
            Self::QwenFlashNext => "qwen_flash_next",
            Self::Nemotron35 => "nemotron35",
            Self::Raon1 => "raon1",
            Self::Flint => "flint",
            Self::Gemma4 => "gemma4",
            Self::Inkling { .. } => "inkling",
        }
    }
}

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
            | ReasoningEffort::XHigh => ThinkingMode::On,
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

/// How [`ThinkingControl`] maps onto chat-template context variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingSchema {
    /// Sets `enable_thinking: bool` when `mode != Default`.
    EnableThinking { default_on: bool },
    /// Sets `enable_thinking: bool` and optional `reasoning_effort` (`low`/`medium`/`xhigh`).
    EnableThinkingAndEffort { default_on: bool },
    /// Sets `enable_thinking: bool` and optional `medium_effort: true`.
    EnableThinkingAndMediumFlag { default_on: bool },
    /// Sets `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`).
    InklingEffort { default_off: bool },
    /// Template does not expose a thinking toggle (`Flint`).
    ModelControlled,
}

pub const STRICT_THINKING_ENV: &str = "ENGINESRV_STRICT_THINKING";

pub fn strict_thinking_enabled() -> bool {
    crate::env_switch::env_allows_default_on(STRICT_THINKING_ENV)
}

impl ThinkingSchema {
    /// Validates `control` against this schema and inserts the family's template variables.
    ///
    /// When `strict` is true (default; `ENGINESRV_STRICT_THINKING=0` opts out during migration),
    /// explicitly unsupported toggles or effort levels fail with `EngError::BadRequest` (HTTP 400),
    /// matching [`ChatProtocol::capability`] 1-to-1.
    pub fn apply_with_strictness(
        self,
        kind: ProtocolKind,
        control: ThinkingControl,
        strict: bool,
        context: &mut Map<String, Value>,
    ) -> Result<(), EngError> {
        let label = kind.name();
        match self {
            Self::ModelControlled => {
                if !control.is_default() && strict {
                    return Err(EngError::BadRequest(format!(
                        "{label} uses model-controlled thinking and does not accept x-thinking, enable_thinking, or reasoning_effort overrides"
                    )));
                }
                Ok(())
            }
            Self::EnableThinking { .. } => {
                if let Some(effort) = control.effort
                    && !matches!(effort, ReasoningEffort::None | ReasoningEffort::High)
                    && strict
                {
                    return Err(EngError::BadRequest(format!(
                        "{label} supports binary thinking (reasoning_effort none or high), not {}",
                        effort.as_str()
                    )));
                }
                if matches!(control.mode, ThinkingMode::Off)
                    || control.effort == Some(ReasoningEffort::None)
                {
                    context.insert("enable_thinking".to_string(), json!(false));
                } else if matches!(control.mode, ThinkingMode::On) || control.effort.is_some() {
                    context.insert("enable_thinking".to_string(), json!(true));
                }
                Ok(())
            }
            Self::EnableThinkingAndEffort { .. } => {
                if control.effort == Some(ReasoningEffort::Minimal) && strict {
                    return Err(EngError::BadRequest(format!(
                        "{label} supports reasoning_effort none, low, medium, high, or xhigh, not minimal"
                    )));
                }
                if matches!(control.mode, ThinkingMode::Off)
                    || control.effort == Some(ReasoningEffort::None)
                {
                    context.insert("enable_thinking".to_string(), json!(false));
                } else if matches!(control.mode, ThinkingMode::On) || control.effort.is_some() {
                    context.insert("enable_thinking".to_string(), json!(true));
                    if let Some(effort) = control.effort {
                        let mapped = match effort {
                            ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
                            ReasoningEffort::Medium => "medium",
                            ReasoningEffort::High | ReasoningEffort::XHigh => "xhigh",
                            ReasoningEffort::None => unreachable!(),
                        };
                        context.insert("reasoning_effort".to_string(), json!(mapped));
                    }
                }
                Ok(())
            }
            Self::EnableThinkingAndMediumFlag { .. } => {
                if let Some(effort) = control.effort
                    && matches!(
                        effort,
                        ReasoningEffort::Minimal | ReasoningEffort::Low | ReasoningEffort::XHigh
                    )
                    && strict
                {
                    return Err(EngError::BadRequest(format!(
                        "{label} supports reasoning_effort none, medium, or high, not {}",
                        effort.as_str()
                    )));
                }
                if matches!(control.mode, ThinkingMode::Off)
                    || control.effort == Some(ReasoningEffort::None)
                {
                    context.insert("enable_thinking".to_string(), json!(false));
                } else if matches!(control.mode, ThinkingMode::On) || control.effort.is_some() {
                    context.insert("enable_thinking".to_string(), json!(true));
                    if let Some(effort) = control.effort {
                        let medium = matches!(
                            effort,
                            ReasoningEffort::Minimal
                                | ReasoningEffort::Low
                                | ReasoningEffort::Medium
                        );
                        context.insert("medium_effort".to_string(), json!(medium));
                    }
                }
                Ok(())
            }
            Self::InklingEffort { default_off } => {
                match (control.mode, control.effort) {
                    (ThinkingMode::Off, _) | (_, Some(ReasoningEffort::None)) => {
                        context.insert("reasoning_effort".to_string(), json!("none"));
                        context.insert("enable_thinking".to_string(), json!(false));
                    }
                    (_, Some(effort)) => {
                        context.insert("reasoning_effort".to_string(), json!(effort.as_str()));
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
        }
    }
}

/// How reasoning spans are delimited in decoded text and generation suffixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningFraming {
    /// `<think>` ... `</think>`. `open_in_gen_prompt` is false for Flint.
    ThinkTag { open_in_gen_prompt: bool },
    /// Gemma 4 / Bolt E4B: `<|channel>thought\n` ... `<channel|>`.
    GemmaChannel,
    /// Inkling 2 Mini: `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`.
    InklingSections,
}

impl ReasoningFraming {
    pub const fn opens_in_generation_prompt(self) -> bool {
        match self {
            Self::ThinkTag { open_in_gen_prompt } => open_in_gen_prompt,
            Self::GemmaChannel => true,
            Self::InklingSections => false,
        }
    }

    pub const fn open_suffix(self) -> Option<&'static str> {
        match self {
            Self::ThinkTag {
                open_in_gen_prompt: true,
            } => Some("<think>\n"),
            Self::GemmaChannel => Some("<|channel>thought\n"),
            Self::ThinkTag {
                open_in_gen_prompt: false,
            }
            | Self::InklingSections => None,
        }
    }
}

/// Tool-call wire syntax inside assistant output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallGrammar {
    /// `<tool_call>\n<function=NAME><parameter=K>V</parameter></function>\n</tool_call>`
    QwenXml,
    /// `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`
    FlintArgs,
    /// `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>`
    GemmaCall,
    /// Plain-text serving with no tool-call parser (Inkling text serving).
    None,
}

impl CallGrammar {
    pub const fn open_marker(self) -> Option<&'static str> {
        match self {
            Self::QwenXml | Self::FlintArgs => Some("<tool_call>"),
            Self::GemmaCall => Some("<|tool_call>"),
            Self::None => None,
        }
    }

    pub const fn close_marker(self) -> Option<&'static str> {
        match self {
            Self::QwenXml | Self::FlintArgs => Some("</tool_call>"),
            Self::GemmaCall => Some("<tool_call|>"),
            Self::None => None,
        }
    }
}

/// Message-history normalization rules owned by [`ChatProtocol`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryPolicy {
    pub developer_as_system: bool,
    pub escape_chatml: bool,
    pub strip_reasoning_unless_replay: bool,
    pub allow_tools: bool,
    pub openai_tool_call_shape: bool,
}

/// Authoritative per-engine thinking capability descriptor exposed on `GET /v1/system`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ThinkingCapability {
    pub supported: bool,
    pub toggleable: bool,
    pub default: &'static str,
    pub efforts: &'static [&'static str],
}

/// Special-token IDs that [`super::IncrementalDecoder`] emits as literal markup instead of
/// skipping under `skip_special_tokens = true`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreservedMarkers {
    entries: Vec<(u32, &'static str)>,
}

impl PreservedMarkers {
    /// Resolves `markers` against `tokenizer`, retaining only IDs marked `special: true`.
    /// Non-special added tokens (such as Qwen3.6's `<think>`) already decode through normal BPE.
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

/// Complete declarative chat protocol attached to a [`super::TokenizerBundle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatProtocol {
    pub kind: ProtocolKind,
    pub thinking: ThinkingSchema,
    pub framing: ReasoningFraming,
    pub calls: CallGrammar,
    pub history: HistoryPolicy,
}

const QWEN_MARKERS: &[&str] = &["<think>", "</think>", "<tool_call>", "</tool_call>"];
const FLINT_PRESERVED: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
];
const FLINT_MARKERS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|assistant|>",
];
const GEMMA4_MARKERS: &[&str] = &[
    "<|think|>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<|turn>",
    "<turn|>",
];
const GEMMA4_PRESERVED: &[&str] = &[
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
];
const INKLING_MARKERS: &[&str] = &[INKLING_TEXT, INKLING_THINKING, INKLING_END];

impl ChatProtocol {
    pub const fn for_kind(kind: ProtocolKind) -> Self {
        match kind {
            ProtocolKind::Generic => Self {
                kind,
                thinking: ThinkingSchema::EnableThinking { default_on: false },
                framing: ReasoningFraming::ThinkTag {
                    open_in_gen_prompt: true,
                },
                calls: CallGrammar::QwenXml,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: true,
                    strip_reasoning_unless_replay: true,
                    allow_tools: true,
                    openai_tool_call_shape: false,
                },
            },
            ProtocolKind::Qwen => Self {
                kind,
                thinking: ThinkingSchema::EnableThinking { default_on: true },
                framing: ReasoningFraming::ThinkTag {
                    open_in_gen_prompt: true,
                },
                calls: CallGrammar::QwenXml,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: true,
                    strip_reasoning_unless_replay: true,
                    allow_tools: true,
                    openai_tool_call_shape: false,
                },
            },
            ProtocolKind::QwenFlashNext => Self {
                kind,
                thinking: ThinkingSchema::EnableThinkingAndEffort { default_on: true },
                framing: ReasoningFraming::ThinkTag {
                    open_in_gen_prompt: true,
                },
                calls: CallGrammar::QwenXml,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: true,
                    strip_reasoning_unless_replay: true,
                    allow_tools: true,
                    openai_tool_call_shape: false,
                },
            },
            ProtocolKind::Nemotron35 => Self {
                kind,
                thinking: ThinkingSchema::EnableThinkingAndMediumFlag { default_on: true },
                framing: ReasoningFraming::ThinkTag {
                    open_in_gen_prompt: true,
                },
                calls: CallGrammar::QwenXml,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: true,
                    strip_reasoning_unless_replay: true,
                    allow_tools: true,
                    openai_tool_call_shape: false,
                },
            },
            ProtocolKind::Raon1 => Self {
                kind,
                thinking: ThinkingSchema::EnableThinking { default_on: true },
                framing: ReasoningFraming::ThinkTag {
                    open_in_gen_prompt: true,
                },
                calls: CallGrammar::QwenXml,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: true,
                    strip_reasoning_unless_replay: true,
                    allow_tools: true,
                    openai_tool_call_shape: false,
                },
            },
            ProtocolKind::Flint => Self {
                kind,
                thinking: ThinkingSchema::ModelControlled,
                framing: ReasoningFraming::ThinkTag {
                    open_in_gen_prompt: false,
                },
                calls: CallGrammar::FlintArgs,
                history: HistoryPolicy {
                    developer_as_system: false,
                    escape_chatml: false,
                    strip_reasoning_unless_replay: false,
                    allow_tools: true,
                    openai_tool_call_shape: false,
                },
            },
            ProtocolKind::Gemma4 => Self {
                kind,
                thinking: ThinkingSchema::EnableThinking { default_on: false },
                framing: ReasoningFraming::GemmaChannel,
                calls: CallGrammar::GemmaCall,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: false,
                    strip_reasoning_unless_replay: true,
                    allow_tools: true,
                    openai_tool_call_shape: true,
                },
            },
            ProtocolKind::Inkling { default_off } => Self {
                kind,
                thinking: ThinkingSchema::InklingEffort { default_off },
                framing: ReasoningFraming::InklingSections,
                calls: CallGrammar::None,
                history: HistoryPolicy {
                    developer_as_system: true,
                    escape_chatml: false,
                    strip_reasoning_unless_replay: false,
                    allow_tools: false,
                    openai_tool_call_shape: true,
                },
            },
        }
    }

    pub const fn preserved_marker_candidates(self) -> &'static [&'static str] {
        match self.kind {
            ProtocolKind::Generic => &[],
            ProtocolKind::Qwen
            | ProtocolKind::QwenFlashNext
            | ProtocolKind::Nemotron35
            | ProtocolKind::Raon1 => QWEN_MARKERS,
            ProtocolKind::Flint => FLINT_PRESERVED,
            ProtocolKind::Gemma4 => GEMMA4_PRESERVED,
            ProtocolKind::Inkling { .. } => INKLING_MARKERS,
        }
    }

    pub const fn required_vocab_tokens(self) -> &'static [&'static str] {
        match self.kind {
            ProtocolKind::Generic => &[],
            ProtocolKind::Qwen
            | ProtocolKind::QwenFlashNext
            | ProtocolKind::Nemotron35
            | ProtocolKind::Raon1 => QWEN_MARKERS,
            ProtocolKind::Flint => FLINT_MARKERS,
            ProtocolKind::Gemma4 => GEMMA4_MARKERS,
            ProtocolKind::Inkling { .. } => INKLING_MARKERS,
        }
    }

    pub const fn capability(self) -> ThinkingCapability {
        match self.kind {
            ProtocolKind::Generic => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: "off",
                efforts: &["none", "high"],
            },
            ProtocolKind::Qwen | ProtocolKind::Raon1 => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: "on",
                efforts: &["none", "high"],
            },
            ProtocolKind::QwenFlashNext => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: "on",
                efforts: &["none", "low", "medium", "high", "xhigh"],
            },
            ProtocolKind::Nemotron35 => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: "on",
                efforts: &["none", "medium", "high"],
            },
            ProtocolKind::Flint => ThinkingCapability {
                supported: true,
                toggleable: false,
                default: "model",
                efforts: &[],
            },
            ProtocolKind::Gemma4 => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: "off",
                efforts: &["none", "high"],
            },
            ProtocolKind::Inkling { default_off } => ThinkingCapability {
                supported: true,
                toggleable: true,
                default: if default_off { "off" } else { "on" },
                efforts: &["none", "minimal", "low", "medium", "high", "xhigh"],
            },
        }
    }

    /// Derives the initial parser state directly from the rendered prompt text.
    ///
    /// When `head` (rendered without generation prompt) is provided and is a byte-prefix of `full`,
    /// only the generation-prompt tail is inspected so literal markers inside user or assistant
    /// messages can never trigger `Start::Reasoning`.
    pub fn initial_start(self, full: &str, head: Option<&str>) -> Start {
        let Some(open_suffix) = self.framing.open_suffix() else {
            return Start::Content;
        };
        let tail = match head.and_then(|prefix| full.strip_prefix(prefix)) {
            Some(gen_tail) => gen_tail,
            None => trailing_generation_segment(full),
        };
        if tail.ends_with(open_suffix) {
            Start::Reasoning
        } else {
            Start::Content
        }
    }

    pub fn validate_thinking(self, control: ThinkingControl) -> Result<(), EngError> {
        let mut scratch = Map::new();
        self.thinking.apply_with_strictness(
            self.kind,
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
            .apply_with_strictness(self.kind, control, strict_thinking_enabled(), context)
    }

    /// Verifies at load time that `tokenizer` and `template` satisfy this protocol's contract.
    pub(crate) fn validate_loaded(
        self,
        template: &ChatTemplate,
        tokenizer: &Tokenizer,
    ) -> Result<(), EngError> {
        if self.kind == ProtocolKind::Generic {
            return Ok(());
        }
        let label = self.kind.name();
        for &token in self.required_vocab_tokens() {
            if tokenizer.token_id(token).is_none() {
                return Err(EngError::Checkpoint(format!(
                    "{label} protocol requires token {token:?} in the tokenizer vocabulary"
                )));
            }
        }
        if matches!(self.kind, ProtocolKind::Inkling { .. }) {
            for &marker in INKLING_MARKERS {
                let Some(id) = tokenizer.token_id(marker) else {
                    continue;
                };
                if !tokenizer.is_special_token_id(id) {
                    return Err(EngError::Checkpoint(format!(
                        "inkling protocol requires {marker:?} to be a special token"
                    )));
                }
            }
        }
        let probe = [PromptMessage {
            role: Role::User,
            content: Some("probe".to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        if self.kind == ProtocolKind::Flint {
            let on = template
                .render_load_probe(&probe, Some(true))
                .map_err(|error| {
                    EngError::Checkpoint(format!(
                        "flint protocol chat template failed load probe: {}",
                        error.describe()
                    ))
                })?;
            let off = template
                .render_load_probe(&probe, Some(false))
                .map_err(|error| {
                    EngError::Checkpoint(format!(
                        "flint protocol chat template failed load probe: {}",
                        error.describe()
                    ))
                })?;
            if on != off || !on.ends_with("<|assistant|>") {
                return Err(EngError::Checkpoint(
                    "flint protocol chat template must be model-controlled and end with <|assistant|>"
                        .to_string(),
                ));
            }
            return Ok(());
        }
        let on = template
            .render(&probe, &[], ThinkingControl::ON)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed thinking-on load probe: {}",
                    error.describe()
                ))
            })?;
        let off = template
            .render(&probe, &[], ThinkingControl::OFF)
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "{label} protocol chat template failed thinking-off load probe: {}",
                    error.describe()
                ))
            })?;
        match self.kind {
            ProtocolKind::Generic | ProtocolKind::Flint => {}
            ProtocolKind::Qwen
            | ProtocolKind::QwenFlashNext
            | ProtocolKind::Nemotron35
            | ProtocolKind::Raon1 => {
                if on == off || !on.ends_with("<think>\n") || off.ends_with("<think>\n") {
                    return Err(EngError::Checkpoint(format!(
                        "{label} protocol chat template does not honor enable_thinking with an open <think>\\n generation suffix"
                    )));
                }
            }
            ProtocolKind::Gemma4 => {
                if on == off || !on.contains("<|think|>") || off.contains("<|think|>") {
                    return Err(EngError::Checkpoint(
                        "gemma4 protocol chat template does not inject <|think|> under enable_thinking"
                            .to_string(),
                    ));
                }
            }
            ProtocolKind::Inkling { .. } => {
                if on == off
                    || !on.contains("Thinking effort level:")
                    || !off.contains("Thinking effort level: 0")
                {
                    return Err(EngError::Checkpoint(
                        "inkling protocol chat template does not render Thinking effort level"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Fallback when no `head` render is available: slices after the final turn-closing delimiter so
/// literal markers inside message history cannot be mistaken for a generation-prompt suffix.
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
