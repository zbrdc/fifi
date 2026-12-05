//! Tokenizer and chat-template ownership for the engine.

mod bundle;
mod decode;
mod encode;
pub(crate) mod gguf;
pub mod lazy_grammar;
mod output;
pub mod protocol;
mod pyjson;
mod pystr;
mod spellcheck;
mod stop;
mod template;
pub mod toolcall;

pub use bundle::{
    PromptBoundaries, TokenizerBundle, TokenizerIdentity, TokenizerParts, TokenizerPin,
    WarmTurnCache,
};
pub use decode::IncrementalDecoder;
pub use encode::Tokenizer;
pub use lazy_grammar::{
    AllowedTokenSet, ConstraintError, ConstraintMatcher, GrammarPhase, JsonEnvelopeMatcher,
    JsonSchemaMatcher, LazyGrammarConfig, LazyGrammarController, LogitBitmask,
    OutputConstraintKind, ToolCallConstraintMatcher, compile_output_constraint,
    validate_output_constraint,
};
pub use output::{DecodeBatch, DecodeFinish, OutputAssembler, OutputDelta};
pub use protocol::{
    CallGrammar, ChatProtocol, HistoryPolicy, LoadVerification, PreservedMarkers, ReasoningEffort,
    ReasoningFraming, ThinkingCapability, ThinkingControl, ThinkingMode, ThinkingSchema,
};
pub use spellcheck::SpellingIssue;
pub use stop::{StopHit, StopMatcher};
pub use template::ChatTemplate;

#[cfg(test)]
mod boundary_derive_tests;
#[cfg(test)]
pub(crate) mod flint_tests;
#[cfg(test)]
mod parking_stability_tests;
#[cfg(test)]
mod protocol_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod warm_turn_tests;

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Copy, Debug)]
pub enum Thinking {
    Default,
    On,
    Off,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ToolCallSpec {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct PromptMessage {
    pub role: Role,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
}

/// One tool definition, exactly as the client sent it.
///
/// The template receives this JSON value unchanged: key order, nesting, and the
/// OpenAI `{"type": "function", "function": {...}}` wrapper stay as sent.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(transparent)]
pub struct ToolSpec(pub serde_json::Value);
