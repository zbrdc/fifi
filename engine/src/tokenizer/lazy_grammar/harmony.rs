//! Harmony/ATEM recipient-framed constrained output for Muse Glimmer.
//!
//! Muse Glimmer emits recipient-tagged assistant messages (`to=self`, `to=commentary`,
//! `to=<tool>`, `to=user`) with `<|eom|>`/`<|eot|>` ends and ATEM function calls. The shared
//! lazy grammar handles delimiter/section framing. This module adds the recipient framing
//! around the same `JsonEngineState` and schema compiler.

use super::*;
use crate::tokenizer::protocol::{CallGrammar, ChatProtocol, ReasoningFraming};

const ATEM_OUTER_OPEN: &[u8] = b"<atem:function_calls>";
const ATEM_CLOSE_INVOKE: &[u8] = b"</atem:invoke>";
const ATEM_CLOSE_OUTER: &[u8] = b"</atem:function_calls>";
const ATEM_PARAM_OPEN: &[u8] = b"<atem:parameter name=\"";
const ATEM_PARAM_CLOSE: &[u8] = b"</atem:parameter>";

#[derive(Clone, Debug)]
struct HarmonyFraming {
    turn_header: Vec<u8>,
    thinking: Vec<u8>,
    commentary: Vec<u8>,
    content: Vec<u8>,
    end_message: Vec<u8>,
    end_turn: Vec<u8>,
}

impl HarmonyFraming {
    fn from_protocol(protocol: ChatProtocol) -> Option<Self> {
        match protocol.framing {
            ReasoningFraming::RecipientTagged {
                turn_header,
                thinking,
                commentary,
                content,
                end_of_message,
                end_of_turn,
            } => Some(Self {
                turn_header: turn_header.as_bytes().to_vec(),
                thinking: thinking.as_bytes().to_vec(),
                commentary: commentary.as_bytes().to_vec(),
                content: content.as_bytes().to_vec(),
                end_message: end_of_message.as_bytes().to_vec(),
                end_turn: end_of_turn.as_bytes().to_vec(),
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecipientKind {
    Thinking,
    Commentary,
    Content,
    Tool(usize),
}

#[derive(Clone, Debug)]
enum HarmonyTarget {
    Json(Arc<SchemaProgram>),
    Tool(Vec<CompiledTool>),
}

#[derive(Clone, Debug)]
enum HarmonyStage {
    BeforeRecipient { pending: Vec<u8> },
    Preamble { close_matched: usize },
    AfterTurnHeader { pending: Vec<u8> },
    Json { engine: JsonEngineState },
    Atem(Box<AtemState>),
    AwaitEot,
    Done,
}

#[derive(Clone, Debug)]
struct HarmonyMatcher {
    pieces: Arc<VocabPieces>,
    eos_tokens: HashSet<u32>,
    framing: HarmonyFraming,
    target: HarmonyTarget,
    headers: Vec<(RecipientKind, Vec<u8>)>,
    initial: HarmonyStage,
    stage: HarmonyStage,
    checkpoints: Vec<HarmonyStage>,
}

impl HarmonyMatcher {
    fn new(
        kind: &OutputConstraintKind,
        protocol: ChatProtocol,
        pieces: Arc<VocabPieces>,
        eos_tokens: HashSet<u32>,
    ) -> Result<Self, ConstraintError> {
        let framing = HarmonyFraming::from_protocol(protocol)
            .ok_or_else(|| ConstraintError("protocol is not recipient-tagged".to_string()))?;
        let target = match kind {
            OutputConstraintKind::JsonObject => {
                let schema = serde_json::json!({ "type": "object" });
                HarmonyTarget::Json(Arc::new(SchemaProgram::compile(&schema)?))
            }
            OutputConstraintKind::JsonSchema { schema, .. } => {
                HarmonyTarget::Json(Arc::new(SchemaProgram::compile(schema)?))
            }
            OutputConstraintKind::ToolChoiceRequired { tools } => {
                if !matches!(protocol.calls, CallGrammar::AtemFunction) {
                    return Err(ConstraintError(
                        "recipient-framed tool constraints require the ATEM grammar".to_string(),
                    ));
                }
                HarmonyTarget::Tool(super::compile_tools(tools, None)?)
            }
            OutputConstraintKind::ToolChoiceNamed { name, tools } => {
                if !matches!(protocol.calls, CallGrammar::AtemFunction) {
                    return Err(ConstraintError(
                        "recipient-framed tool constraints require the ATEM grammar".to_string(),
                    ));
                }
                HarmonyTarget::Tool(super::compile_tools(tools, Some(name))?)
            }
        };
        let mut headers = vec![
            (RecipientKind::Thinking, framing.thinking.clone()),
            (RecipientKind::Commentary, framing.commentary.clone()),
        ];
        match &target {
            HarmonyTarget::Json(_) => {
                headers.push((RecipientKind::Content, framing.content.clone()));
            }
            HarmonyTarget::Tool(tools) => {
                for (idx, tool) in tools.iter().enumerate() {
                    headers.push((
                        RecipientKind::Tool(idx),
                        format!("to={}<|message|>", tool.name).into_bytes(),
                    ));
                }
            }
        }
        let initial = HarmonyStage::BeforeRecipient {
            pending: Vec::new(),
        };
        Ok(Self {
            pieces,
            eos_tokens,
            framing,
            target,
            headers,
            initial: initial.clone(),
            stage: initial,
            checkpoints: Vec::new(),
        })
    }

    fn recipient_kind(&self, pending: &[u8]) -> Option<RecipientKind> {
        self.headers
            .iter()
            .find(|(_, header)| header.as_slice() == pending)
            .map(|(kind, _)| *kind)
    }

    fn recipient_prefix(&self, pending: &[u8]) -> bool {
        self.headers
            .iter()
            .any(|(_, header)| header.starts_with(pending))
    }

    fn enter_recipient(&self, kind: RecipientKind) -> HarmonyStage {
        match kind {
            RecipientKind::Thinking | RecipientKind::Commentary => {
                HarmonyStage::Preamble { close_matched: 0 }
            }
            RecipientKind::Content => match &self.target {
                HarmonyTarget::Json(program) => HarmonyStage::Json {
                    engine: JsonEngineState::new(Arc::clone(program), ReasoningPreamble::default()),
                },
                HarmonyTarget::Tool(_) => unreachable!("content header is not offered for tools"),
            },
            RecipientKind::Tool(idx) => match &self.target {
                HarmonyTarget::Tool(tools) => {
                    HarmonyStage::Atem(Box::new(AtemState::new(tools[idx].clone())))
                }
                HarmonyTarget::Json(_) => unreachable!("tool header is not offered for JSON"),
            },
        }
    }

    fn step_byte(&self, stage: &HarmonyStage, b: u8) -> Option<HarmonyStage> {
        match stage {
            HarmonyStage::BeforeRecipient { pending } => {
                let mut next = pending.clone();
                if next.is_empty() && is_json_ws(b) {
                    return Some(HarmonyStage::BeforeRecipient { pending: next });
                }
                next.push(b);
                if let Some(kind) = self.recipient_kind(&next) {
                    return Some(self.enter_recipient(kind));
                }
                if self.recipient_prefix(&next) {
                    return Some(HarmonyStage::BeforeRecipient { pending: next });
                }
                None
            }
            HarmonyStage::Preamble { close_matched } => {
                let matched = kmp_advance_byte(&self.framing.end_message, *close_matched, b);
                if matched == self.framing.end_message.len() {
                    Some(HarmonyStage::AfterTurnHeader {
                        pending: Vec::new(),
                    })
                } else {
                    Some(HarmonyStage::Preamble {
                        close_matched: matched,
                    })
                }
            }
            HarmonyStage::AfterTurnHeader { pending } => {
                let mut next = pending.clone();
                if next.is_empty() && is_json_ws(b) {
                    return Some(HarmonyStage::AfterTurnHeader { pending: next });
                }
                next.push(b);
                if next == self.framing.turn_header {
                    Some(HarmonyStage::BeforeRecipient {
                        pending: Vec::new(),
                    })
                } else if self.framing.turn_header.starts_with(&next) {
                    Some(HarmonyStage::AfterTurnHeader { pending: next })
                } else {
                    None
                }
            }
            HarmonyStage::Json { engine } => {
                let mut next = engine.clone();
                if !next.step_one_byte(b) {
                    return None;
                }
                if next.is_complete() {
                    Some(HarmonyStage::AwaitEot)
                } else {
                    Some(HarmonyStage::Json { engine: next })
                }
            }
            HarmonyStage::Atem(state) => {
                let mut next = (**state).clone();
                if !next.step_byte(b) {
                    return None;
                }
                if matches!(next.stage, AtemStage::Complete) {
                    Some(HarmonyStage::AwaitEot)
                } else {
                    Some(HarmonyStage::Atem(Box::new(next)))
                }
            }
            HarmonyStage::AwaitEot => is_json_ws(b).then_some(HarmonyStage::AwaitEot),
            HarmonyStage::Done => None,
        }
    }

    fn step_bytes(&self, stage: &HarmonyStage, bytes: &[u8]) -> Option<HarmonyStage> {
        let mut next = stage.clone();
        for &b in bytes {
            next = self.step_byte(&next, b)?;
        }
        Some(next)
    }

    fn special_allowed(&self, content: &[u8]) -> bool {
        match &self.stage {
            HarmonyStage::Preamble { .. } => content == self.framing.end_message.as_slice(),
            HarmonyStage::BeforeRecipient { .. } | HarmonyStage::AfterTurnHeader { .. } => {
                self.step_bytes(&self.stage, content).is_some()
            }
            HarmonyStage::AwaitEot => content == self.framing.end_turn.as_slice(),
            HarmonyStage::Json { .. } | HarmonyStage::Atem(_) | HarmonyStage::Done => false,
        }
    }

    fn special_content(&self, token_id: u32) -> Option<&[u8]> {
        self.pieces
            .special_tokens
            .iter()
            .find(|(id, _)| *id == token_id)
            .map(|(_, content)| content.as_slice())
    }
}

impl ConstraintMatcher for HarmonyMatcher {
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
        mask.clear();
        let stage = self.stage.clone();
        fill_trie_bitmask(&self.pieces, mask, stage, &mut |st, byte| {
            self.step_byte(st, byte)
        });
        for &(special_id, ref content) in &self.pieces.special_tokens {
            if self.special_allowed(content) {
                mask.set(special_id, true);
            }
        }
        Ok(())
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
        let idx = token_id as usize;
        if idx >= self.pieces.bytes.len() {
            return Err(ConstraintError(format!(
                "token {token_id} out of vocabulary range {}",
                self.pieces.bytes.len()
            )));
        }
        if self.pieces.is_special[idx] {
            let Some(content) = self
                .special_content(token_id)
                .map(|content| content.to_vec())
            else {
                return Err(ConstraintError(format!(
                    "special token {token_id} has no content"
                )));
            };
            if matches!(self.stage, HarmonyStage::AwaitEot) && content == self.framing.end_turn {
                self.stage = HarmonyStage::Done;
                return Ok(true);
            }
            if self.eos_tokens.contains(&token_id) {
                return Err(ConstraintError(format!(
                    "end token {token_id} cannot end the constrained turn"
                )));
            }
            if self.special_allowed(&content)
                && let Some(next) = self.step_bytes(&self.stage, &content)
            {
                self.stage = next;
                return Ok(false);
            }
            return Err(ConstraintError(format!(
                "special token {token_id} disallowed in Harmony output"
            )));
        }
        let piece = &self.pieces.bytes[idx];
        let Some(next) = self.step_bytes(&self.stage, piece) else {
            return Err(ConstraintError(format!(
                "token {token_id} ({:?}) violates the Harmony output constraint",
                String::from_utf8_lossy(piece)
            )));
        };
        self.stage = next;
        Ok(false)
    }

    fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        self.checkpoints.push(self.stage.clone());
        Ok(())
    }

    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            return Err(ConstraintError(format!(
                "Harmony constraint rollback depth {depth} exceeds stack {}",
                self.checkpoints.len()
            )));
        }
        let target = self.checkpoints.len() - depth;
        self.stage = self.checkpoints[target].clone();
        self.checkpoints.truncate(target);
        Ok(())
    }

    fn reset(&mut self) {
        self.stage = self.initial.clone();
    }
}

#[derive(Clone, Debug)]
struct AtemState {
    tool: CompiledTool,
    invoke_open: Vec<u8>,
    seen_props: Vec<bool>,
    seen_extra: BTreeSet<String>,
    stage: AtemStage,
}

#[derive(Clone, Debug)]
enum AtemStage {
    OuterOpen {
        pos: usize,
    },
    InvokeOpen {
        pos: usize,
    },
    Between {
        pending: Vec<u8>,
    },
    Key {
        key_buf: Vec<u8>,
    },
    KeyClose {
        param_idx: Option<usize>,
    },
    StringValue {
        exact: Option<Vec<u8>>,
        matched: usize,
        utf8: Utf8Step,
        close_matched: usize,
    },
    JsonValue {
        engine: JsonEngineState,
        closing: Option<usize>,
    },
    ClosingOuter {
        pos: usize,
    },
    Complete,
}

impl AtemState {
    fn new(tool: CompiledTool) -> Self {
        let seen_props = vec![false; tool.prop_index.len()];
        let invoke_open = format!("<atem:invoke name=\"{}\">", tool.name).into_bytes();
        Self {
            tool,
            invoke_open,
            seen_props,
            seen_extra: BTreeSet::new(),
            stage: AtemStage::OuterOpen { pos: 0 },
        }
    }

    fn all_required_seen(&self) -> bool {
        self.tool.required.iter().all(|required| {
            if let Some(&idx) = self.tool.prop_index.get(required) {
                self.seen_props[idx]
            } else {
                self.seen_extra.contains(required)
            }
        })
    }

    fn can_add_param(&self) -> bool {
        self.seen_props.iter().any(|&seen| !seen) || self.tool.additional != AdditionalProps::Forbid
    }

    fn property_node(&self, index: usize) -> Option<usize> {
        match self
            .tool
            .params_program
            .node(self.tool.params_program.root_node())
        {
            SchemaNode::Object { properties, .. } => properties.get(index).map(|(_, node)| *node),
            _ => None,
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let stage = self.stage.clone();
        match stage {
            AtemStage::OuterOpen { pos } => {
                if pos == 0 && is_json_ws(b) {
                    return true;
                }
                if pos < ATEM_OUTER_OPEN.len() && b == ATEM_OUTER_OPEN[pos] {
                    if pos + 1 == ATEM_OUTER_OPEN.len() {
                        self.stage = AtemStage::InvokeOpen { pos: 0 };
                    } else {
                        self.stage = AtemStage::OuterOpen { pos: pos + 1 };
                    }
                    return true;
                }
                false
            }
            AtemStage::InvokeOpen { pos } => {
                if pos == 0 && is_json_ws(b) {
                    return true;
                }
                if pos < self.invoke_open.len() && b == self.invoke_open[pos] {
                    if pos + 1 == self.invoke_open.len() {
                        self.stage = AtemStage::Between {
                            pending: Vec::new(),
                        };
                    } else {
                        self.stage = AtemStage::InvokeOpen { pos: pos + 1 };
                    }
                    return true;
                }
                false
            }
            AtemStage::Between { mut pending } => {
                if pending.is_empty() && is_json_ws(b) {
                    self.stage = AtemStage::Between { pending };
                    return true;
                }
                pending.push(b);
                let close_ok = self.all_required_seen();
                let param_ok = self.can_add_param();
                if close_ok && pending.as_slice() == ATEM_CLOSE_INVOKE {
                    self.stage = AtemStage::ClosingOuter { pos: 0 };
                    return true;
                }
                if param_ok && pending.as_slice() == ATEM_PARAM_OPEN {
                    self.stage = AtemStage::Key {
                        key_buf: Vec::new(),
                    };
                    return true;
                }
                let close_prefix = close_ok && ATEM_CLOSE_INVOKE.starts_with(&pending);
                let param_prefix = param_ok && ATEM_PARAM_OPEN.starts_with(&pending);
                if close_prefix || param_prefix {
                    self.stage = AtemStage::Between { pending };
                    return true;
                }
                false
            }
            AtemStage::Key { mut key_buf } => {
                if b == b'"' {
                    let Ok(key) = String::from_utf8(key_buf) else {
                        return false;
                    };
                    if key.is_empty() {
                        return false;
                    }
                    if let Some(&idx) = self.tool.prop_index.get(&key) {
                        if self.seen_props[idx] {
                            return false;
                        }
                        self.seen_props[idx] = true;
                        self.stage = AtemStage::KeyClose {
                            param_idx: Some(idx),
                        };
                        return true;
                    }
                    if self.tool.additional != AdditionalProps::Forbid
                        && !self.seen_extra.contains(&key)
                    {
                        self.seen_extra.insert(key);
                        self.stage = AtemStage::KeyClose { param_idx: None };
                        return true;
                    }
                    return false;
                }
                if b < 0x20 || matches!(b, b'<' | b'>' | b'&') || key_buf.len() >= 256 {
                    return false;
                }
                key_buf.push(b);
                if self.tool.additional == AdditionalProps::Forbid
                    && !self.tool.prop_index.iter().any(|(key, &idx)| {
                        !self.seen_props[idx] && key.as_bytes().starts_with(&key_buf)
                    })
                {
                    return false;
                }
                self.stage = AtemStage::Key { key_buf };
                true
            }
            AtemStage::KeyClose { param_idx } => {
                if b != b'>' {
                    return false;
                }
                let node = param_idx.and_then(|idx| self.property_node(idx));
                let is_string = param_idx.is_some_and(|idx| self.tool.param_is_string[idx]);
                if is_string {
                    let exact = node.and_then(|idx| match self.tool.params_program.node(idx) {
                        SchemaNode::String { exact: Some(value) } => {
                            Some(value.as_bytes().to_vec())
                        }
                        _ => None,
                    });
                    self.stage = AtemStage::StringValue {
                        exact,
                        matched: 0,
                        utf8: Utf8Step::Ready,
                        close_matched: 0,
                    };
                } else {
                    let program = match node {
                        Some(root) => Arc::new(SchemaProgram {
                            nodes: self.tool.params_program.nodes.clone(),
                            root,
                        }),
                        None => Arc::new(SchemaProgram {
                            nodes: vec![SchemaNode::Any],
                            root: 0,
                        }),
                    };
                    self.stage = AtemStage::JsonValue {
                        engine: JsonEngineState::new(program, ReasoningPreamble::default()),
                        closing: None,
                    };
                }
                true
            }
            AtemStage::StringValue {
                exact,
                matched,
                utf8,
                close_matched,
            } => self.step_string_value(exact, matched, utf8, close_matched, b),
            AtemStage::JsonValue { engine, closing } => self.step_json_value(engine, closing, b),
            AtemStage::ClosingOuter { pos } => {
                if pos == 0 && is_json_ws(b) {
                    return true;
                }
                if pos < ATEM_CLOSE_OUTER.len() && b == ATEM_CLOSE_OUTER[pos] {
                    if pos + 1 == ATEM_CLOSE_OUTER.len() {
                        self.stage = AtemStage::Complete;
                    } else {
                        self.stage = AtemStage::ClosingOuter { pos: pos + 1 };
                    }
                    return true;
                }
                false
            }
            AtemStage::Complete => false,
        }
    }

    fn step_string_value(
        &mut self,
        exact: Option<Vec<u8>>,
        mut matched: usize,
        mut utf8: Utf8Step,
        mut close_matched: usize,
        b: u8,
    ) -> bool {
        if let Some(target) = exact {
            if matched < target.len() {
                if close_matched == 0 && b == target[matched] {
                    matched += 1;
                    self.stage = AtemStage::StringValue {
                        exact: Some(target),
                        matched,
                        utf8,
                        close_matched,
                    };
                    return true;
                }
                return false;
            }
            if close_matched < ATEM_PARAM_CLOSE.len() && b == ATEM_PARAM_CLOSE[close_matched] {
                close_matched += 1;
                if close_matched == ATEM_PARAM_CLOSE.len() {
                    self.stage = AtemStage::Between {
                        pending: Vec::new(),
                    };
                } else {
                    self.stage = AtemStage::StringValue {
                        exact: Some(target),
                        matched,
                        utf8,
                        close_matched,
                    };
                }
                return true;
            }
            return false;
        }
        let Some(next_utf8) = utf8.feed(b) else {
            return false;
        };
        let next_close = kmp_advance_byte(ATEM_PARAM_CLOSE, close_matched, b);
        if next_close == ATEM_PARAM_CLOSE.len() {
            self.stage = AtemStage::Between {
                pending: Vec::new(),
            };
            return true;
        }
        utf8 = next_utf8;
        close_matched = next_close;
        self.stage = AtemStage::StringValue {
            exact: None,
            matched,
            utf8,
            close_matched,
        };
        true
    }

    fn step_json_value(
        &mut self,
        mut engine: JsonEngineState,
        mut closing: Option<usize>,
        b: u8,
    ) -> bool {
        if let Some(pos) = closing.as_mut() {
            if *pos < ATEM_PARAM_CLOSE.len() && b == ATEM_PARAM_CLOSE[*pos] {
                *pos += 1;
                if *pos == ATEM_PARAM_CLOSE.len() {
                    self.stage = AtemStage::Between {
                        pending: Vec::new(),
                    };
                } else {
                    self.stage = AtemStage::JsonValue { engine, closing };
                }
                return true;
            }
            return false;
        }
        if engine.is_complete() {
            if is_json_ws(b) {
                self.stage = AtemStage::JsonValue { engine, closing };
                return true;
            }
            if b == ATEM_PARAM_CLOSE[0] {
                self.stage = AtemStage::JsonValue {
                    engine,
                    closing: Some(1),
                };
                return true;
            }
            return false;
        }
        if engine.step_one_byte(b) {
            self.stage = AtemStage::JsonValue { engine, closing };
            return true;
        }
        if engine.can_finish_eos() && is_json_ws(b) {
            if super::close_top_level_number_in_engine(&mut engine) {
                self.stage = AtemStage::JsonValue { engine, closing };
                return true;
            }
            return false;
        }
        if engine.can_finish_eos()
            && b == b'<'
            && super::close_top_level_number_in_engine(&mut engine)
        {
            self.stage = AtemStage::JsonValue {
                engine,
                closing: Some(1),
            };
            return true;
        }
        false
    }
}

pub(super) fn compile(
    kind: &OutputConstraintKind,
    protocol: ChatProtocol,
    pieces: Arc<VocabPieces>,
    eos_tokens: HashSet<u32>,
) -> Result<Box<dyn ConstraintMatcher>, ConstraintError> {
    Ok(Box::new(HarmonyMatcher::new(
        kind, protocol, pieces, eos_tokens,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::MUSE_GLIMMER_PROTOCOL;

    const EOS_TOKEN: u32 = 145;

    struct TestVocab {
        pieces: Arc<VocabPieces>,
        special: Vec<(u32, &'static str)>,
    }

    fn vocab() -> TestVocab {
        let mut owned: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let extras: &[&[u8]] = &[
            b"assistant",
            b"to=self",
            b"to=commentary",
            b"to=user",
            b"to=weather",
            b"=user",
            b"<atem:function_calls>",
            b"\n<atem:invoke name=\"weather\">\n",
            b"<atem:parameter name=\"city\">",
            b"</atem:parameter>\n",
            b"</atem:invoke>\n",
            b"</atem:function_calls>",
            b"{\"city\":\"Paris\"}",
            b"payload141",
            b"payload142",
            b"payload143",
            b"payload144",
            b"payload145",
        ];
        for extra in extras {
            owned.push(extra.to_vec());
        }
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let special = vec![
            (141u32, "<|start|>"),
            (142, "<|message|>"),
            (143, "<|eom|>"),
            (144, "<|eot|>"),
            (EOS_TOKEN, "<|end_of_text|>"),
        ];
        let pieces = VocabPieces::from_test_pieces(
            &refs,
            &special
                .iter()
                .map(|(id, text)| (*id, text.as_bytes()))
                .collect::<Vec<_>>(),
        );
        TestVocab { pieces, special }
    }

    fn special_id(vocab: &TestVocab, text: &str) -> u32 {
        vocab
            .special
            .iter()
            .find(|(_, label)| *label == text)
            .map(|(id, _)| *id)
            .expect("special token")
    }

    fn feed(ctrl: &mut LazyGrammarController, _vocab: &TestVocab, text: &str) {
        for piece in text.as_bytes() {
            let token = u32::from(*piece);
            assert!(
                ctrl.next_bitmask().unwrap().unwrap().is_allowed(token),
                "byte {:?} in {:?} masked",
                char::from(*piece),
                text
            );
            ctrl.accept_token(token).unwrap();
        }
    }

    fn feed_token(ctrl: &mut LazyGrammarController, token: u32) {
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(token), "token {token} masked");
        ctrl.accept_token(token).unwrap();
    }

    fn controller(vocab: &TestVocab, kind: OutputConstraintKind) -> LazyGrammarController {
        let eot = special_id(vocab, "<|eot|>");
        let eos_set = HashSet::from([EOS_TOKEN, eot]);
        let matcher = compile(
            &kind,
            MUSE_GLIMMER_PROTOCOL,
            Arc::clone(&vocab.pieces),
            eos_set,
        )
        .unwrap();
        LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.pieces.bytes.len(), EOS_TOKEN, vec![]).with_reenter(false),
            matcher,
        )
    }

    #[test]
    fn json_schema_allows_reasoning_then_recipient_forced_json() {
        let vocab = vocab();
        let mut ctrl = controller(
            &vocab,
            OutputConstraintKind::JsonSchema {
                name: None,
                schema: serde_json::json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }),
            },
        );
        feed(&mut ctrl, &vocab, " ");
        feed(&mut ctrl, &vocab, "to=self");
        feed_token(&mut ctrl, special_id(&vocab, "<|message|>"));
        feed(&mut ctrl, &vocab, "think");
        feed_token(&mut ctrl, special_id(&vocab, "<|eom|>"));
        feed_token(&mut ctrl, special_id(&vocab, "<|start|>"));
        feed(&mut ctrl, &vocab, "assistant ");
        feed(&mut ctrl, &vocab, "to=user");
        feed_token(&mut ctrl, special_id(&vocab, "<|message|>"));
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(
            !mask.is_allowed(u32::from(b't')),
            "content cannot precede recipient"
        );
        feed(&mut ctrl, &vocab, r#"{"city":"Paris"}"#);
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(!mask.is_allowed(EOS_TOKEN), "turn must end with <|eot|>");
        assert!(mask.is_allowed(special_id(&vocab, "<|eot|>")));
        assert!(mask.is_allowed(u32::from(b' ')));
        feed_token(&mut ctrl, special_id(&vocab, "<|eot|>"));
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);
    }

    #[test]
    fn tool_choice_forced_through_atem_for_named_tool() {
        let vocab = vocab();
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }))];
        let mut ctrl = controller(
            &vocab,
            OutputConstraintKind::ToolChoiceNamed {
                name: "weather".to_string(),
                tools,
            },
        );
        feed(&mut ctrl, &vocab, " to=weather");
        feed_token(&mut ctrl, special_id(&vocab, "<|message|>"));
        feed(
            &mut ctrl,
            &vocab,
            "<atem:function_calls>\n<atem:invoke name=\"weather\">\n",
        );
        feed(&mut ctrl, &vocab, "<atem:parameter name=\"city\">");
        feed(
            &mut ctrl,
            &vocab,
            "Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        );
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(special_id(&vocab, "<|eot|>")));
        feed_token(&mut ctrl, special_id(&vocab, "<|eot|>"));
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);
    }

    #[test]
    fn atem_requires_required_parameter_before_closing_invoke() {
        let vocab = vocab();
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }))];
        let mut ctrl = controller(&vocab, OutputConstraintKind::ToolChoiceRequired { tools });
        feed(&mut ctrl, &vocab, " to=weather");
        feed_token(&mut ctrl, special_id(&vocab, "<|message|>"));
        feed(
            &mut ctrl,
            &vocab,
            "<atem:function_calls>\n<atem:invoke name=\"weather\">\n",
        );
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(u32::from(b'<')), "parameter open allowed");
        // `</atem:invoke>` must not complete before the required `city` parameter.
        feed(&mut ctrl, &vocab, "<");
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(!mask.is_allowed(u32::from(b'/')), "close invoke blocked");
        assert!(mask.is_allowed(u32::from(b'a')), "parameter open continues");
    }
}
