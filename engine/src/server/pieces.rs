//! Maps the events of the tool-call and think-block parser to the parts of a reply.
//!
//! Contract: the server design ("Streaming format"). The parser in `tokenizer::toolcall` owns the
//! grammar: the think and call markers, the trimming of sections, and the types of the arguments.
//! It also owns the check of a call body. This module owns only what the reply does with each
//! parser event.

use crate::tokenizer::toolcall::{
    MalformedCall, Start, ToolCall, ToolCallError, ToolCallParser, ToolEvent, ToolSchemas,
    format_colon_brace_value,
};
use crate::tokenizer::{CallGrammar, ChatProtocol, ToolSpec};
use serde_json::Value;

/// The adapter never returns an empty text part.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    Content(String),
    /// Think text, without the tags.
    Reasoning(String),
    /// A completed tool call. Its id is the call prefix followed by its index. The function
    /// can be absent from the request's tool list. A `number` argument written `2` stays `2`.
    Call(ToolCall),
}

pub(crate) struct ReplyParser {
    parser: ToolCallParser,
    calls: CallGrammar,
    allow_calls: bool,
    /// True for a raw completion: `push` returns the text as it came and nothing is parsed.
    raw: bool,
}

impl ReplyParser {
    /// `start` is `Start::Reasoning` for a prompt that ended inside a think block.
    #[cfg(test)]
    pub(crate) fn new(start: Start, tools: &[ToolSpec], call_prefix: &str) -> Self {
        Self::for_protocol(start, tools, call_prefix, ChatProtocol::XML_THINK_DEFAULT)
    }

    pub(crate) fn for_protocol(
        start: Start,
        tools: &[ToolSpec],
        call_prefix: &str,
        protocol: ChatProtocol,
    ) -> Self {
        Self {
            parser: ToolCallParser::for_protocol(
                start,
                ToolSchemas::from_tools(tools),
                call_prefix,
                protocol,
            ),
            calls: protocol.calls,
            allow_calls: !tools.is_empty(),
            raw: false,
        }
    }

    /// Creates the parser of a raw completion. The text of the reply stays content, byte for
    /// byte: no think block or tool call is cut out, and no whitespace is trimmed.
    pub(crate) fn raw() -> Self {
        Self {
            raw: true,
            ..Self::for_protocol(Start::Content, &[], "", ChatProtocol::XML_THINK_DEFAULT)
        }
    }

    pub(crate) fn push(&mut self, text: &str) -> Vec<Piece> {
        if self.raw {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![Piece::Content(text.to_string())]
            };
        }
        let events = self.parser.push(text);
        self.convert(events, false)
    }

    /// `cut_by_length` is true for a reply that the output limit ended.
    pub(crate) fn finish(&mut self, cut_by_length: bool) -> Vec<Piece> {
        if self.raw {
            return Vec::new();
        }
        let events = self.parser.finish();
        self.convert(events, cut_by_length)
    }

    fn convert(&self, events: Vec<ToolEvent>, cut_by_length: bool) -> Vec<Piece> {
        let open_tag = self.calls.open_marker().unwrap_or_default();
        let close_tag = self.calls.close_marker().unwrap_or_default();
        events
            .into_iter()
            .filter_map(|event| match event {
                ToolEvent::Reasoning(text) => Some(Piece::Reasoning(text)),
                ToolEvent::Content(text) => Some(Piece::Content(text)),
                ToolEvent::Call(call) if self.allow_calls => Some(Piece::Call(call)),
                ToolEvent::Call(call) => Some(Piece::Content(call_text(&call, self.calls))),
                ToolEvent::Malformed(MalformedCall {
                    error: ToolCallError::Unterminated,
                    raw,
                }) => (!cut_by_length).then(|| Piece::Content(format!("{open_tag}{raw}"))),
                ToolEvent::Malformed(MalformedCall { raw, .. }) => {
                    Some(Piece::Content(format!("{open_tag}{raw}{close_tag}")))
                }
            })
            .collect()
    }
}

/// Writes a call as text in the form of the chat template. The text can differ from the model
/// output in whitespace, because the parser keeps no raw text of a valid call. The template
/// renders a non-string value with `tojson`. This function writes the compact `serde_json`
/// form, so the separators of non-string values can differ from the template output too.
fn call_text(call: &ToolCall, calls: CallGrammar) -> String {
    match calls {
        CallGrammar::Disabled => String::new(),
        CallGrammar::XmlFunction => {
            let mut text = format!("<tool_call>\n<function={}>\n", call.name);
            if let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(&call.arguments) {
                for (key, value) in arguments {
                    let value = match value {
                        Value::String(value) => value,
                        other => other.to_string(),
                    };
                    text.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
                }
            }
            text.push_str("</function>\n</tool_call>");
            text
        }
        CallGrammar::XmlArgPairs => {
            let mut text = format!("<tool_call>{}", call.name);
            if let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(&call.arguments) {
                for (key, value) in arguments {
                    let value = match value {
                        Value::String(value) => value,
                        other => other.to_string(),
                    };
                    text.push_str(&format!(
                        "<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
                    ));
                }
            }
            text.push_str("</tool_call>");
            text
        }
        CallGrammar::ColonBrace => {
            let mut text = format!("<|tool_call>call:{}{{", call.name);
            if let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(&call.arguments) {
                for (idx, (key, value)) in arguments.iter().enumerate() {
                    if idx > 0 {
                        text.push(',');
                    }
                    text.push_str(key);
                    text.push(':');
                    text.push_str(&format_colon_brace_value(value));
                }
            }
            text.push_str("}<tool_call|>");
            text
        }
        CallGrammar::JsonEnvelope { open, close } => {
            let name_json =
                serde_json::to_string(&call.name).unwrap_or_else(|_| format!("\"{}\"", call.name));
            format!(
                "{open}{{\"name\":{name_json},\"args\":{}}}{close}",
                call.arguments
            )
        }
        CallGrammar::MistralArgs => {
            format!("[TOOL_CALLS]{}[ARGS]{}", call.name, call.arguments)
        }
        CallGrammar::AtemFunction => {
            let mut text = format!(
                "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                call.name
            );
            if let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(&call.arguments) {
                for (key, value) in arguments {
                    let value = match value {
                        Value::String(value) => value,
                        other => other.to_string(),
                    };
                    text.push_str(&format!(
                        "<atem:parameter name=\"{key}\">{value}</atem:parameter>\n"
                    ));
                }
            }
            text.push_str("</atem:invoke>\n</atem:function_calls>");
            text
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Piece, ReplyParser};
    use crate::tokenizer::ToolSpec;
    use crate::tokenizer::toolcall::{Start, ToolCall};
    use serde_json::{Value, json};

    const PREFIX: &str = "call_0000000000000001_";

    fn tools() -> Vec<ToolSpec> {
        vec![ToolSpec(json!({"type": "function", "function": {
            "name": "add",
            "parameters": {"type": "object", "properties": {
                "a": {"type": "integer"}, "b": {"type": "number"},
                "note": {"type": "string"}}}}}))]
    }

    fn run(start: Start, tools: &[ToolSpec], pushes: &[&str], cut_by_length: bool) -> Vec<Piece> {
        let mut parser = ReplyParser::new(start, tools, PREFIX);
        let mut pieces = Vec::new();
        for text in pushes {
            pieces.extend(parser.push(text));
        }
        pieces.extend(parser.finish(cut_by_length));
        let mut joined: Vec<Piece> = Vec::new();
        for piece in pieces {
            match (joined.last_mut(), piece) {
                (Some(Piece::Content(last)), Piece::Content(text)) => last.push_str(&text),
                (Some(Piece::Reasoning(last)), Piece::Reasoning(text)) => last.push_str(&text),
                (_, piece) => joined.push(piece),
            }
        }
        joined
    }

    fn content(text: &str) -> Piece {
        Piece::Content(text.to_string())
    }

    fn reasoning(text: &str) -> Piece {
        Piece::Reasoning(text.to_string())
    }

    fn call(index: u32, name: &str, arguments: Value) -> Piece {
        Piece::Call(ToolCall {
            id: format!("{PREFIX}{index}"),
            name: name.to_string(),
            arguments: arguments.to_string(),
        })
    }

    const ADD: &str = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2.5\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn a_raw_parser_keeps_markers_and_whitespace_as_content() {
        let mut parser = ReplyParser::raw();
        let text = "  <think>a</think> <tool_call>\nx</tool_call>\n";
        let mut pieces = parser.push(&text[..9]);
        pieces.extend(parser.push(""));
        pieces.extend(parser.push(&text[9..]));
        pieces.extend(parser.finish(false));
        let joined: String = pieces
            .into_iter()
            .map(|piece| match piece {
                Piece::Content(text) => text,
                other => panic!("a raw parser produced {other:?}"),
            })
            .collect();
        assert_eq!(joined, text);
    }

    #[test]
    fn plain_text_passes_through_as_content() {
        let pieces = run(Start::Content, &tools(), &["Hello ", "world."], false);
        assert_eq!(pieces, vec![content("Hello world.")]);
    }

    #[test]
    fn a_reply_that_starts_inside_a_think_block_ends_it_at_the_close_marker() {
        let pieces = run(Start::Reasoning, &tools(), &["hmm</think>ok"], false);
        assert_eq!(pieces, vec![reasoning("hmm"), content("ok")]);
    }

    #[test]
    fn a_think_block_in_the_text_goes_to_the_reasoning_without_its_tags() {
        let pieces = run(
            Start::Content,
            &tools(),
            &["<think>hmm</think>answer"],
            false,
        );
        assert_eq!(pieces, vec![reasoning("hmm"), content("answer")]);
    }

    #[test]
    fn a_complete_call_becomes_a_call_with_a_prefixed_id_and_typed_arguments() {
        let pieces = run(Start::Content, &tools(), &[ADD], false);
        assert_eq!(pieces, vec![call(0, "add", json!({"a": 1, "b": 2.5}))]);
    }

    #[test]
    fn the_tools_of_the_request_type_the_arguments() {
        let body = "<tool_call>\n<function=add>\n<parameter=a>\n7\n</parameter>\n<parameter=note>\n42\n</parameter>\n</function>\n</tool_call>";
        let pieces = run(Start::Content, &tools(), &[body], false);
        assert_eq!(pieces, vec![call(0, "add", json!({"a": 7, "note": "42"}))]);
    }

    #[test]
    fn call_ids_count_up_in_the_order_of_the_calls() {
        let text = format!("{ADD}{ADD}");
        let pieces = run(Start::Content, &tools(), &[&text], false);
        assert_eq!(
            pieces,
            vec![
                call(0, "add", json!({"a": 1, "b": 2.5})),
                call(1, "add", json!({"a": 1, "b": 2.5}))
            ]
        );
    }

    #[test]
    fn a_call_split_over_many_pushes_is_sent_once_and_only_when_complete() {
        let mut parser = ReplyParser::new(Start::Content, &tools(), PREFIX);
        let mut seen = Vec::new();
        for chunk in ADD.as_bytes().chunks(7) {
            seen.push(parser.push(std::str::from_utf8(chunk).expect("ascii")));
        }
        let last = seen.pop().expect("chunks");
        assert!(
            seen.iter().all(Vec::is_empty),
            "a call leaked early: {seen:?}"
        );
        assert_eq!(last, vec![call(0, "add", json!({"a": 1, "b": 2.5}))]);
        assert_eq!(parser.finish(false), Vec::new());
    }

    #[test]
    fn text_around_a_call_stays_in_order_without_the_edge_whitespace() {
        let text = format!("Adding. {ADD} Then more.");
        let pieces = run(Start::Content, &tools(), &[&text], false);
        assert_eq!(
            pieces,
            vec![
                content("Adding."),
                call(0, "add", json!({"a": 1, "b": 2.5})),
                content("Then more.")
            ]
        );
    }

    #[test]
    fn a_partial_marker_waits_for_the_next_text() {
        let mut parser = ReplyParser::new(Start::Content, &tools(), PREFIX);
        assert_eq!(parser.push("a<"), vec![content("a")]);
        assert_eq!(parser.push("b"), vec![content("<b")]);
    }

    #[test]
    fn a_partial_marker_at_the_end_is_released_by_finish() {
        let pieces = run(Start::Content, &tools(), &["ok <thi"], false);
        assert_eq!(pieces, vec![content("ok <thi")]);
    }

    #[test]
    fn a_malformed_call_stays_in_the_content_with_its_exact_body() {
        let broken = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n</tool_call>";
        let pieces = run(Start::Content, &tools(), &[broken], false);
        assert_eq!(pieces, vec![content(broken)]);
    }

    #[test]
    fn a_terminated_malformed_call_stays_in_the_content_at_the_length_limit() {
        let broken = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n</tool_call>";
        let pieces = run(Start::Content, &tools(), &[broken], true);
        assert_eq!(pieces, vec![content(broken)]);
    }

    #[test]
    fn a_call_left_open_at_another_end_stays_in_the_content() {
        let open = "<tool_call>\n<function=add>\n<parameter=a>\n1";
        let pieces = run(Start::Content, &tools(), &[open], false);
        assert_eq!(pieces, vec![content(open)]);
    }

    #[test]
    fn a_call_left_open_at_the_length_limit_is_dropped() {
        let open = "text <tool_call>\n<function=add>\n<parameter=a>\n1";
        let pieces = run(Start::Content, &tools(), &[open], true);
        assert_eq!(pieces, vec![content("text")]);
    }

    #[test]
    fn a_request_without_tools_keeps_a_call_as_content() {
        let pieces = run(Start::Content, &[], &[ADD], false);
        assert_eq!(pieces, vec![content(ADD)]);
    }

    #[test]
    fn a_call_kept_as_content_writes_string_arguments_unquoted() {
        let body = "<tool_call>\n<function=add>\n<parameter=note>\nhi there\n</parameter>\n</function>\n</tool_call>";
        let pieces = run(Start::Content, &[], &[body], false);
        assert_eq!(pieces, vec![content(body)]);
    }

    #[test]
    fn a_call_kept_as_content_writes_other_values_in_compact_json() {
        let flags = vec![ToolSpec(json!({"type": "function", "function": {
            "name": "set",
            "parameters": {"type": "object", "properties": {
                "on": {"type": "boolean"}, "opts": {"type": "object"}}}}}))];
        let body = "<tool_call>\n<function=set>\n<parameter=on>\ntrue\n</parameter>\n<parameter=opts>\n{ \"k\" : [1, 2] }\n</parameter>\n</function>\n</tool_call>";
        let pieces = run(Start::Content, &flags, &[body], false);
        assert_eq!(
            pieces,
            vec![call(0, "set", json!({"on": true, "opts": {"k": [1, 2]}}))]
        );
        let pieces = run(Start::Content, &[], &[body], false);
        let written = "<tool_call>\n<function=set>\n<parameter=on>\ntrue\n</parameter>\n<parameter=opts>\n{\"k\":[1,2]}\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(pieces, vec![content(written)]);
    }

    #[test]
    fn a_tool_call_inside_a_think_block_is_reasoning_text() {
        let text = format!("<think>{ADD}</think>done");
        let pieces = run(Start::Content, &tools(), &[&text], false);
        assert_eq!(pieces, vec![reasoning(ADD), content("done")]);
    }

    #[test]
    fn gemma4_reply_parser_extracts_thought_and_calls_or_reformats_when_tools_absent() {
        let proto = crate::family::GEMMA4_PROTOCOL;
        let wire = concat!(
            "<|channel>thought\nLet me add.\n<channel|>",
            "Computing.\n",
            "<|tool_call>call:add{a:1,b:2.5,note:<|\"|>sum: {1+2.5}<|\"|>}<tool_call|>",
        );
        let mut with_tools = ReplyParser::for_protocol(Start::Content, &tools(), PREFIX, proto);
        let mut out = with_tools.push(wire);
        out.extend(with_tools.finish(false));
        assert_eq!(
            out,
            vec![
                reasoning("Let me add."),
                content("Computing."),
                call(0, "add", json!({"a": 1, "b": 2.5, "note": "sum: {1+2.5}"})),
            ]
        );

        // Without tools in the request, a valid Gemma call reconstructs its Gemma wire form.
        let mut without_tools = ReplyParser::for_protocol(Start::Content, &[], PREFIX, proto);
        let mut text_out = without_tools.push(wire);
        text_out.extend(without_tools.finish(false));
        assert_eq!(
            text_out,
            vec![
                reasoning("Let me add."),
                content("Computing."),
                content(
                    "<|tool_call>call:add{a:1,b:2.5,note:<|\"|>sum: {1+2.5}<|\"|>}<tool_call|>"
                ),
            ]
        );

        // Malformed and unterminated Gemma calls preserve `<|tool_call>` / `<tool_call|>` tags.
        let mut broken = ReplyParser::for_protocol(Start::Content, &tools(), PREFIX, proto);
        let mut broken_out = broken.push("<|tool_call>not_a_call<tool_call|>");
        broken_out.extend(broken.finish(false));
        assert_eq!(
            broken_out,
            vec![content("<|tool_call>not_a_call<tool_call|>")]
        );

        let mut cut = ReplyParser::for_protocol(Start::Content, &tools(), PREFIX, proto);
        let mut cut_out = cut.push("ok <|tool_call>call:add{a:1");
        cut_out.extend(cut.finish(true));
        assert_eq!(cut_out, vec![content("ok")]);
    }
}
