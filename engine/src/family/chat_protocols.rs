//! Declarative [`ChatProtocol`] catalog for every model family served by the engine.
//!
//! Mirrors [`super::spec`] (`FamilySpec`) for the chat-protocol layer: `engine/src/tokenizer`
//! owns only model-agnostic mechanisms, while each served family binds a static [`ChatProtocol`]
//! descriptor declared here.

use crate::{
    EngError,
    tokenizer::{
        CallGrammar, ChatProtocol, HistoryPolicy, LoadVerification, ReasoningFraming,
        ThinkingSchema, TokenizerBundle, TokenizerPin,
    },
};
use std::path::Path;

const XML_THINK_TOKENS: &[&str] = &["<think>", "</think>", "<tool_call>", "</tool_call>"];

const FLINT_PRESERVED_TOKENS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
];

const FLINT_REQUIRED_TOKENS: &[&str] = &[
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

const GEMMA4_PRESERVED_TOKENS: &[&str] = &[
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
];

const GEMMA4_REQUIRED_TOKENS: &[&str] = &[
    "<|think|>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<|turn>",
    "<turn|>",
];

const INKLING_SECTION_TOKENS: &[&str] = &[
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
];

/// Qwen3.6-35B-A3B, Qwen3.8-27B, and SenseNova-Loop-9B.
pub const QWEN_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "qwen",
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
    preserved_markers: XML_THINK_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: XML_THINK_TOKENS,
        require_special_markers: false,
        expected_generation_suffix: None,
        thinking_on_marker: Some("<think>\n"),
        thinking_off_marker: None,
    },
};

/// Qwen3.8-Flash-Next (`enable_thinking` + `reasoning_effort` `low`/`medium`/`xhigh`).
pub const FLASH_NEXT_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "qwen_flash_next",
    thinking: ThinkingSchema::FlagAndEffort { default_on: true },
    framing: QWEN_PROTOCOL.framing,
    calls: CallGrammar::XmlFunction,
    history: QWEN_PROTOCOL.history,
    preserved_markers: XML_THINK_TOKENS,
    verification: QWEN_PROTOCOL.verification,
};

/// Qwen4-35B-A3B uses `enable_thinking` + `reasoning_effort` `xhigh`/`high`/`low`, the template's
/// own names. The template's default is `high`. The next shape shares Flash-Next's calls
/// and history except that its data is ordinary. The model card's documented usage has a user turn
/// end in a text `<think>`. That marker must reach the model as text, not as the control token. Its
/// framing is its template's own. The generation prompt ends with `<think>` and no newline,
/// and thinking off renders `<think></think>` with nothing between. The starter binds this protocol
/// from the checkpoint's geometry.
pub const QWEN4_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "qwen4",
    thinking: ThinkingSchema::FlagAndNamedEfforts {
        default_on: true,
        efforts: &["none", "xhigh", "high", "low"],
    },
    framing: ReasoningFraming::Delimited {
        open: "<think>",
        close: "</think>",
        generation_open_suffix: Some("<think>"),
    },
    calls: CallGrammar::XmlFunction,
    history: HistoryPolicy {
        data_ordinary: true,
        ..QWEN_PROTOCOL.history
    },
    preserved_markers: XML_THINK_TOKENS,
    verification: LoadVerification {
        thinking_on_marker: Some("<think>"),
        ..QWEN_PROTOCOL.verification
    },
};

/// Nemotron 3.5 Super (`enable_thinking` + `medium_effort: bool`).
pub const NEMOTRON_35_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "nemotron35",
    thinking: ThinkingSchema::FlagAndMediumBool { default_on: true },
    framing: QWEN_PROTOCOL.framing,
    calls: CallGrammar::XmlFunction,
    history: QWEN_PROTOCOL.history,
    preserved_markers: XML_THINK_TOKENS,
    verification: QWEN_PROTOCOL.verification,
};

/// Raon-1-mini-preview (GGUF `TYPE_CONTROL` markup tokens preserved through `preserved_markers`).
pub const RAON1_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "raon1",
    thinking: ThinkingSchema::BooleanFlag { default_on: true },
    framing: QWEN_PROTOCOL.framing,
    calls: CallGrammar::XmlFunction,
    history: QWEN_PROTOCOL.history,
    preserved_markers: XML_THINK_TOKENS,
    verification: QWEN_PROTOCOL.verification,
};

/// Raon-1 release with 5-level `ffn_effort_steer` presets (`low`, `medium`, `high`, `xhigh`, `max`).
pub const RAON1_EFFORT_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "raon1",
    thinking: ThinkingSchema::FlagAndNamedEfforts {
        default_on: true,
        efforts: &["none", "low", "medium", "high", "xhigh", "max"],
    },
    ..RAON1_PROTOCOL
};

/// Raon-1 release with default 3-level `ffn_effort_steer` presets (`low`, `medium`, `high`).
pub const RAON1_EFFORT_LMH_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "raon1",
    thinking: ThinkingSchema::FlagAndNamedEfforts {
        default_on: true,
        efforts: &["none", "low", "medium", "high"],
    },
    ..RAON1_PROTOCOL
};

/// MiniCPM5-15B-A2.5B: ChatML turns with `<think>` reasoning behind an `enable_thinking`
/// flag that the template answers with `<think>\n` or `<think>\n\n</think>\n\n`. The template
/// writes tool calls as `<function name="N"><param name="k">v</param></function>`, a
/// grammar no parser reads yet, so tool definitions are refused until one does.
/// shortcut: tool calls are not parsed or rendered, wire a `CallGrammar` for the template's form
pub const MINICPM5_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "minicpm5",
    thinking: ThinkingSchema::BooleanFlag { default_on: true },
    framing: QWEN_PROTOCOL.framing,
    calls: CallGrammar::Disabled,
    history: HistoryPolicy {
        allow_tools: false,
        ..QWEN_PROTOCOL.history
    },
    preserved_markers: MINICPM5_PRESERVED_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: MINICPM5_REQUIRED_TOKENS,
        require_special_markers: false,
        expected_generation_suffix: None,
        thinking_on_marker: Some("<think>\n"),
        thinking_off_marker: Some("<think>\n\n</think>\n\n"),
    },
};

const MINICPM5_REQUIRED_TOKENS: &[&str] = &["<think>", "</think>", "<|im_start|>", "<|im_end|>"];

/// The file marks `<think>`/`</think>` as plain added tokens (ids 8 and 9, decode through BPE). It
/// marks the tool-call markup `<function`, `</function>`, `<param`, `</param>` as special (ids
/// 18 to 21). Only the special four resolve as preserved markers.
const MINICPM5_PRESERVED_TOKENS: &[&str] = &[
    "<think>",
    "</think>",
    "<function",
    "</function>",
    "<param",
    "</param>",
];

/// Flint (model-controlled `<think>`/`</think>` + `<arg_key>`/`<arg_value>` tool calls).
pub const FLINT_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "flint",
    thinking: ThinkingSchema::ModelControlled,
    framing: ReasoningFraming::Delimited {
        open: "<think>",
        close: "</think>",
        generation_open_suffix: None,
    },
    calls: CallGrammar::XmlArgPairs,
    history: HistoryPolicy {
        developer_as_system: false,
        escape_chatml: false,
        strip_reasoning_unless_replay: false,
        allow_tools: true,
        openai_tool_call_shape: false,
        data_ordinary: false,
    },
    preserved_markers: FLINT_PRESERVED_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: FLINT_REQUIRED_TOKENS,
        require_special_markers: false,
        expected_generation_suffix: Some("<|assistant|>"),
        thinking_on_marker: None,
        thinking_off_marker: None,
    },
};

/// Gemma 4 / Nemotron Bolt E4B (`<|channel>thought`...`<channel|>` + `call:NAME{...}`).
pub const GEMMA4_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "gemma4",
    thinking: ThinkingSchema::BooleanFlag { default_on: false },
    framing: ReasoningFraming::Delimited {
        open: "<|channel>thought",
        close: "<channel|>",
        generation_open_suffix: Some("<|channel>thought\n"),
    },
    calls: CallGrammar::ColonBrace,
    history: HistoryPolicy {
        developer_as_system: true,
        escape_chatml: false,
        strip_reasoning_unless_replay: true,
        allow_tools: true,
        openai_tool_call_shape: true,
        data_ordinary: false,
    },
    preserved_markers: GEMMA4_PRESERVED_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: GEMMA4_REQUIRED_TOKENS,
        require_special_markers: false,
        expected_generation_suffix: None,
        thinking_on_marker: Some("<|think|>"),
        thinking_off_marker: None,
    },
};

const fn inkling_protocol(default_off: bool) -> ChatProtocol {
    ChatProtocol {
        name: "inkling",
        thinking: ThinkingSchema::EffortSpectrum { default_off },
        framing: ReasoningFraming::SectionTagged {
            turn_header: Some("<|message_model|>"),
            thinking: "<|content_thinking|>",
            content: "<|content_text|>",
            end: "<|end_message|>",
        },
        calls: CallGrammar::JsonEnvelope {
            open: "<|content_invoke_tool_json|>",
            close: "<|end_message|>",
        },
        history: HistoryPolicy {
            developer_as_system: true,
            escape_chatml: false,
            strip_reasoning_unless_replay: false,
            allow_tools: true,
            openai_tool_call_shape: true,
            data_ordinary: false,
        },
        preserved_markers: INKLING_SECTION_TOKENS,
        verification: LoadVerification {
            enabled: true,
            required_tokens: INKLING_SECTION_TOKENS,
            require_special_markers: true,
            expected_generation_suffix: None,
            thinking_on_marker: Some("Thinking effort level: 0.9"),
            thinking_off_marker: Some("Thinking effort level: 0"),
        },
    }
}

/// Inkling 2 Mini (`inkling2_mini`: publisher default effort `0.9` on `Default`).
pub const INKLING_MINI_PROTOCOL: ChatProtocol = inkling_protocol(false);

/// Inkling 2 Loop (`inkling2_loop`: thinking default-off until qualified, explicit toggles/efforts active).
pub const INKLING_LOOP_PROTOCOL: ChatProtocol = inkling_protocol(true);

/// Mellum 2.1 (`mellum2_1`): ChatML `<think>`/`</think>`. It uses model-emitted `<think>` with
/// `enable_thinking` on, empty `<think>\n\n</think>\n\n` with that flag off,
/// and JSON `<tool_call>`.
pub const MELLUM_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "mellum",
    thinking: ThinkingSchema::BooleanFlag { default_on: true },
    framing: ReasoningFraming::Delimited {
        open: "<think>",
        close: "</think>",
        generation_open_suffix: None,
    },
    calls: CallGrammar::JsonEnvelope {
        open: "<tool_call>",
        close: "</tool_call>",
    },
    history: HistoryPolicy {
        developer_as_system: true,
        escape_chatml: true,
        strip_reasoning_unless_replay: true,
        allow_tools: true,
        openai_tool_call_shape: false,
        data_ordinary: false,
    },
    preserved_markers: XML_THINK_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: XML_THINK_TOKENS,
        require_special_markers: false,
        expected_generation_suffix: None,
        thinking_on_marker: None,
        thinking_off_marker: Some("<think>\n\n</think>\n\n"),
    },
};

/// Canonical Mistral v15 chat template for NemoChonk. The GGUF header's stub is refused in favor of
/// this renderer. This renderer mirrors `mistral_common` v15 and the pinned checkpoint's
/// `tekken.json` `model_settings_builder`. Those settings are `reasoning_effort`
/// `low`/`high`/`max`, default `high`, and `accepts_none` for an omitted setting. The official
/// checkpoint README table `Low / High / Max (default: High)` corroborates them. The vLLM fork
/// README's default-`low` note and a local `none`/`high` template are not authoritative and are
/// not used.
pub const NEMOCHONK_TEMPLATE: &str = include_str!("nemochonk/chat_template.jinja");

const NEMOCHONK_PRESERVED_TOKENS: &[&str] = &["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"];

const NEMOCHONK_REQUIRED_TOKENS: &[&str] = &[
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[THINK]",
    "[/THINK]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
];

/// NemoChonk Nano (`reasoning_effort` `low`/`high`/`max`, default `high`, always reasoning). This
/// protocol is pinned to the official checkpoint `tekken.json` `model_settings_builder`. It uses
/// Mistral v15 tool syntax `[TOOL_CALLS]name[ARGS]{...}` with no call ids in history.
pub const NEMOCHONK_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "nemochonk",
    thinking: ThinkingSchema::EffortOnly {
        default: "high",
        efforts: &["low", "high", "max"],
    },
    framing: ReasoningFraming::Delimited {
        open: "[THINK]",
        close: "[/THINK]",
        generation_open_suffix: None,
    },
    calls: CallGrammar::MistralArgs,
    history: HistoryPolicy {
        developer_as_system: true,
        escape_chatml: false,
        strip_reasoning_unless_replay: false,
        allow_tools: true,
        openai_tool_call_shape: true,
        data_ordinary: false,
    },
    preserved_markers: NEMOCHONK_PRESERVED_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: NEMOCHONK_REQUIRED_TOKENS,
        require_special_markers: true,
        expected_generation_suffix: None,
        thinking_on_marker: Some("[MODEL_SETTINGS]"),
        thinking_off_marker: None,
    },
};

const MUSE_GLIMMER_PRESERVED_TOKENS: &[&str] = &[
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
];

const MUSE_GLIMMER_REQUIRED_TOKENS: &[&str] = MUSE_GLIMMER_PRESERVED_TOKENS;

/// Muse Glimmer 1.0 and 1.5 (`muse_glimmer`: Harmony/ATEM recipient-tagged text messages and
/// ATEM tool calls).
/// Templates always reason using `reasoning_strength` (1.0) or `reasoning_effort` (1.5) in
/// low/medium/high/xhigh with default xhigh, so the schema refuses thinking-off.
/// Vision and video `mmproj` encoders are not yet consumed (#174).
pub const MUSE_GLIMMER_PROTOCOL: ChatProtocol = ChatProtocol {
    name: "muse_glimmer",
    thinking: ThinkingSchema::EffortOnly {
        default: "xhigh",
        efforts: &["low", "medium", "high", "xhigh"],
    },
    framing: ReasoningFraming::RecipientTagged {
        turn_header: "<|start|>assistant",
        thinking: "to=self<|message|>",
        commentary: "to=commentary<|message|>",
        content: "to=user<|message|>",
        end_of_message: "<|eom|>",
        end_of_turn: "<|eot|>",
    },
    calls: CallGrammar::AtemFunction,
    history: HistoryPolicy {
        developer_as_system: true,
        escape_chatml: false,
        strip_reasoning_unless_replay: false,
        allow_tools: true,
        openai_tool_call_shape: true,
        data_ordinary: false,
    },
    preserved_markers: MUSE_GLIMMER_PRESERVED_TOKENS,
    verification: LoadVerification {
        enabled: true,
        required_tokens: MUSE_GLIMMER_REQUIRED_TOKENS,
        require_special_markers: true,
        expected_generation_suffix: Some("<|start|>assistant"),
        thinking_on_marker: None,
        thinking_off_marker: None,
    },
};

/// Resolves the authoritative [`ChatProtocol`] for any canonical `fifisrv` family identifier. For a
/// starter that serves more than one model of its lineage, this is the first of
/// [`protocols_for_family`]. The starter binds the checkpoint's own.
pub fn protocol_for_family(family: &str) -> Option<ChatProtocol> {
    protocols_for_family(family).first().copied()
}

/// Every [`ChatProtocol`] a started engine of `family` may have bound. There is one, except for a
/// starter that serves more than one model of its lineage (the Qwen next shape: Flash-Next
/// and Qwen4). For that starter, the starter binds the protocol of the checkpoint it loaded.
pub fn protocols_for_family(family: &str) -> &'static [ChatProtocol] {
    match family {
        "qwen3_6_35b_a3b" | "qwen3_8_27b_dense" | "sensenova" | "sensenova_decision"
        | "nemotron_h_moe" => &[QWEN_PROTOCOL],
        "qwen3_8_flash_next" => &[FLASH_NEXT_PROTOCOL, QWEN4_PROTOCOL],
        "nemotron35" => &[NEMOTRON_35_PROTOCOL],
        "raon1" => &[
            RAON1_PROTOCOL,
            RAON1_EFFORT_PROTOCOL,
            RAON1_EFFORT_LMH_PROTOCOL,
        ],
        "minicpm5" => &[MINICPM5_PROTOCOL],
        "flint" => &[FLINT_PROTOCOL],
        "gemma4" => &[GEMMA4_PROTOCOL],
        "inkling2_mini" => &[INKLING_MINI_PROTOCOL],
        "inkling2_loop" => &[INKLING_LOOP_PROTOCOL],
        "mellum2_1" => &[MELLUM_PROTOCOL],
        "nemochonk" => &[NEMOCHONK_PROTOCOL],
        "muse_glimmer" => &[MUSE_GLIMMER_PROTOCOL],
        "vulkan_dense" => &[QWEN_PROTOCOL, ChatProtocol::GENERIC],
        "fake" => &[ChatProtocol::GENERIC],
        _ => &[],
    }
}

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

// nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@8a115b9d.
pub const NEMOTRON_35_PIN: TokenizerPin = TokenizerPin {
    tokenizer_json: hex_digest(b"d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299"),
    tokenizer_config_json: hex_digest(
        b"89fa70d31734c0c75ffdcee4114449f8cf8abd64bc233d420b58e25763f91aba",
    ),
    chat_template_jinja: hex_digest(
        b"1369e90b19976f99ce2070eb21ade8fcb4af640f008e14e82af5c5e89a9cc816",
    ),
    generation_config_json: hex_digest(
        b"c67c90fcadf0e7ef78b663eb159664b36a35ffb9dd2523096e226e5c3d1b0e5f",
    ),
    vocab_size: 131_072,
};

// thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7.
pub const INKLING_PUBLISHER_PIN: TokenizerPin = TokenizerPin {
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

/// Loads the pinned Nemotron 3.5 Super tokenizer bundle bound to [`NEMOTRON_35_PROTOCOL`].
pub fn load_nemotron35_tokenizer(dir: &Path) -> Result<TokenizerBundle, EngError> {
    TokenizerBundle::load_for(dir, &NEMOTRON_35_PIN, NEMOTRON_35_PROTOCOL)
}

/// Loads the pinned publisher Inkling 2 Mini tokenizer bundle bound to `protocol`
/// ([`INKLING_MINI_PROTOCOL`] or [`INKLING_LOOP_PROTOCOL`]).
pub fn load_inkling_tokenizer(
    dir: &Path,
    protocol: ChatProtocol,
) -> Result<TokenizerBundle, EngError> {
    crate::storage_guard::require_local(dir, "Inkling tokenizer")?;
    let bundle = TokenizerBundle::load_for(dir, &INKLING_PUBLISHER_PIN, protocol)?;
    if !bundle.load_notes().is_empty() {
        return Err(EngError::Checkpoint(
            "Inkling 2 Mini requires the pinned publisher tokenizer bundle".into(),
        ));
    }
    Ok(bundle)
}
