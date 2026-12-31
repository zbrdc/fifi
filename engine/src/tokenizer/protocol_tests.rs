//! Protocol validation, frozen token-ID parity, preserved-marker decoding, `Start` derivation,
//! streaming chunk equivalence, and model-agnostic architectural boundary tests for
//! [`super::protocol::ChatProtocol`].

use super::{
    ChatProtocol, ChatTemplate, HistoryPolicy, IncrementalDecoder, PromptMessage, ReasoningEffort,
    Role, Thinking, ThinkingCapability, ThinkingControl, ThinkingMode, ThinkingSchema,
    TokenizerBundle, TokenizerParts, ToolCallSpec, ToolSpec, WarmTurnCache,
    toolcall::{
        MalformedCall, ParsedOutput, Start, ToolCall, ToolCallError, ToolCallParser, ToolSchemas,
        parse_complete_for_protocol,
    },
};
use crate::{
    EngError,
    family::{
        FLASH_NEXT_PROTOCOL, FLINT_PROTOCOL, GEMMA4_PROTOCOL, INKLING_LOOP_PROTOCOL,
        INKLING_MINI_PROTOCOL, MINICPM5_PROTOCOL, MUSE_GLIMMER_PROTOCOL, NEMOCHONK_PROTOCOL,
        NEMOCHONK_TEMPLATE, NEMOTRON_35_PROTOCOL, QWEN_PROTOCOL, QWEN4_PROTOCOL, RAON1_PROTOCOL,
        chat_protocols::{load_inkling_tokenizer, load_nemotron35_tokenizer},
        protocol_for_family,
    },
};
use serde_json::json;
use std::path::Path;

const QWEN_TEMPLATE: &str = include_str!("../../testdata/chat_template.jinja");
const FLINT_TEMPLATE: &str = include_str!("../../testdata/flint/tokenizer/chat_template.jinja");
const GEMMA4_TEMPLATE: &str = include_str!("../../testdata/gemma4/chat_template.jinja");
const INKLING_SYNTHETIC_TEMPLATE: &str = concat!(
    "{%- set effort = reasoning_effort if reasoning_effort is defined else 'high' -%}",
    "{%- set num = '0' if effort == 'none' else ('0.9' if effort == 'high' else effort) -%}",
    "{%- if tools -%}<|message_system|>tool_declare<|content_xml|>{{ tools | tojson }}<|end_message|>{%- endif -%}",
    "<|message_system|><|content_text|>Thinking effort level: {{ num }}<|end_message|>",
    "{%- for m in messages -%}",
    "{%- if m.role == 'assistant' and m.tool_calls -%}",
    "{%- for tc in m.tool_calls -%}",
    "<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>{\"name\":{{ tc.function.name | tojson }},\"args\":{{ tc.function.arguments | tojson }}}<|end_message|>",
    "{%- endfor -%}",
    "{%- else -%}",
    "<|message_user|><|content_text|>{{ m.content }}<|end_message|>",
    "{%- endif -%}",
    "{%- endfor -%}",
);

fn msg(role: Role, content: &str) -> PromptMessage {
    PromptMessage {
        role,
        content: Some(content.to_string()),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

fn gpt2_byte_char(byte: u8) -> char {
    let direct = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if direct {
        char::from(byte)
    } else {
        let mut rank = 0_u32;
        for b in 0..byte {
            if !matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                rank += 1;
            }
        }
        char::from_u32(256 + rank).expect("valid gpt2 unicode scalar")
    }
}

fn build_synthetic_parts(
    extra_tokens: &[(&str, bool)],
    chat_template: &str,
    eos_token: &str,
) -> TokenizerParts {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_string(), json!(0));
    let mut next_id = 1_u32;
    for byte in 0_u8..=255_u8 {
        let key = gpt2_byte_char(byte).to_string();
        if !vocab.contains_key(&key) {
            vocab.insert(key, json!(next_id));
            next_id += 1;
        }
    }
    let mut added_tokens = Vec::new();
    let mut all_added: Vec<(&str, bool)> = vec![
        ("<|im_start|>", true),
        ("<|im_end|>", true),
        ("<|endoftext|>", true),
    ];
    for &(tok, special) in extra_tokens {
        if !all_added.iter().any(|(existing, _)| *existing == tok) {
            all_added.push((tok, special));
        }
    }
    if !all_added.iter().any(|(existing, _)| *existing == eos_token) {
        all_added.push((eos_token, true));
    }
    let mut eos_id = 0_u32;
    for (tok, special) in all_added {
        let id = next_id;
        next_id += 1;
        if tok == eos_token {
            eos_id = id;
        }
        vocab.insert(tok.to_string(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": tok,
            "special": special,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
        }));
    }
    let tokenizer_json = serde_json::to_vec(&json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    }))
    .expect("serialize synthetic tokenizer");
    TokenizerParts {
        tokenizer_json,
        tokenizer_config_json: serde_json::to_vec(&json!({
            "tokenizer_class": "PreTrainedTokenizerFast",
            "eos_token": eos_token,
        }))
        .unwrap(),
        chat_template: chat_template.as_bytes().to_vec(),
        generation_config_json: Some(
            serde_json::to_vec(&json!({
                "eos_token_id": [eos_id],
            }))
            .unwrap(),
        ),
    }
}

fn expect_checkpoint_err(res: Result<TokenizerBundle, EngError>) -> String {
    match res {
        Err(EngError::Checkpoint(msg)) => msg,
        Ok(_) => panic!("expected Checkpoint error, but bundle loaded successfully"),
        Err(other) => panic!("expected Checkpoint error, got {other:?}"),
    }
}

#[test]
fn tokenizer_production_modules_are_model_agnostic_and_every_family_binds_a_protocol() {
    // 1. Every canonical family identifier resolves a declarative `ChatProtocol`.
    for family in [
        "qwen3_6_35b_a3b",
        "qwen3_8_27b_dense",
        "qwen3_8_flash_next",
        "sensenova",
        "nemotron35",
        "raon1",
        "flint",
        "gemma4",
        "inkling2_mini",
        "inkling2_loop",
        "mellum2_1",
        "muse_glimmer",
        "fake",
        "minicpm5",
    ] {
        assert!(
            protocol_for_family(family).is_some(),
            "missing ChatProtocol entry for served family {family}"
        );
    }
    assert!(protocol_for_family("unknown_family").is_none());

    // 2. No per-lineage files (`gemma.rs`, `nemotron.rs`, `inkling2.rs`) or model-specific
    // identifiers exist inside `src/tokenizer/protocol.rs`!
    let tokenizer_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tokenizer");
    for removed in ["gemma.rs", "nemotron.rs", "inkling2.rs"] {
        assert!(
            !tokenizer_dir.join(removed).exists(),
            "per-model file src/tokenizer/{removed} must not exist"
        );
    }
    let protocol_src = std::fs::read_to_string(tokenizer_dir.join("protocol.rs")).unwrap();
    for forbidden in [
        "qwen",
        "flint",
        "gemma",
        "bolt",
        "nemotron",
        "raon",
        "inkling",
        "sensenova",
    ] {
        assert!(
            !protocol_src.to_ascii_lowercase().contains(forbidden),
            "src/tokenizer/protocol.rs must stay model-agnostic (found {forbidden:?})"
        );
    }
}

#[test]
fn load_validation_accepts_valid_bundles_for_every_declared_protocol() {
    let qwen_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    for proto in [
        ChatProtocol::GENERIC,
        QWEN_PROTOCOL,
        FLASH_NEXT_PROTOCOL,
        NEMOTRON_35_PROTOCOL,
    ] {
        let parts = build_synthetic_parts(&qwen_tokens, QWEN_TEMPLATE, "<|im_end|>");
        let bundle = TokenizerBundle::from_parts_for(parts, None, Vec::new(), proto)
            .unwrap_or_else(|e| panic!("{} failed to load: {e:?}", proto.name));
        assert_eq!(bundle.protocol(), proto);
        assert!(
            bundle.preserved_markers().is_empty(),
            "{} non-special markers need no preservation override",
            proto.name
        );
    }

    // Raon-1 marks `<think>`, `</think>`, `<tool_call>`, `</tool_call>` as `special: true`.
    let raon_tokens = [
        ("<think>", true),
        ("</think>", true),
        ("<tool_call>", true),
        ("</tool_call>", true),
    ];
    let raon_parts = build_synthetic_parts(&raon_tokens, QWEN_TEMPLATE, "<|im_end|>");
    let raon = TokenizerBundle::from_parts_for(raon_parts, None, Vec::new(), RAON1_PROTOCOL)
        .expect("raon1 bundle loads");
    assert!(!raon.preserved_markers().is_empty());

    // Flint requires all 9 Flint markup tokens + model-controlled template ending with `<|assistant|>`.
    let flint_tokens = [
        ("<think>", true),
        ("</think>", true),
        ("<tool_call>", true),
        ("</tool_call>", true),
        ("<arg_key>", true),
        ("</arg_key>", true),
        ("<arg_value>", true),
        ("</arg_value>", true),
        ("<|assistant|>", true),
    ];
    let flint_parts = build_synthetic_parts(&flint_tokens, FLINT_TEMPLATE, "<|im_end|>");
    let flint = TokenizerBundle::from_parts_for(flint_parts, None, Vec::new(), FLINT_PROTOCOL)
        .expect("flint bundle loads");
    assert_eq!(flint.protocol(), FLINT_PROTOCOL);

    // Gemma 4 requires channel/tool/turn tokens + `<|think|>` injection on `Thinking::On`.
    let gemma_tokens = [
        ("<|think|>", true),
        ("<|channel>", true),
        ("<channel|>", true),
        ("<|tool_call>", true),
        ("<tool_call|>", true),
        ("<|\"|>", true),
        ("<|turn>", true),
        ("<turn|>", true),
    ];
    let gemma_parts = build_synthetic_parts(&gemma_tokens, GEMMA4_TEMPLATE, "<turn|>");
    let gemma = TokenizerBundle::from_parts_for(gemma_parts, None, Vec::new(), GEMMA4_PROTOCOL)
        .expect("gemma4 bundle loads");
    assert_eq!(gemma.protocol(), GEMMA4_PROTOCOL);
    assert!(!gemma.preserved_markers().is_empty());

    // Inkling requires special section + tool-invoke tokens + Thinking effort level + tool round-trip.
    let inkling_tokens = [
        ("<|message_model|>", true),
        ("<|content_text|>", true),
        ("<|content_thinking|>", true),
        ("<|content_invoke_tool_json|>", true),
        ("<|end_message|>", true),
        ("<|message_system|>", true),
        ("<|message_user|>", true),
        ("<|content_xml|>", true),
        ("<|content_model_end_sampling|>", true),
    ];
    for proto in [INKLING_MINI_PROTOCOL, INKLING_LOOP_PROTOCOL] {
        let inkling_parts = build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|content_model_end_sampling|>",
        );
        let inkling = TokenizerBundle::from_parts_for(inkling_parts, None, Vec::new(), proto)
            .expect("inkling bundle loads");
        assert_eq!(inkling.protocol(), proto);
    }
}

#[test]
fn load_validation_rejects_missing_tokens_and_mismatched_templates() {
    // 1. Missing required vocab tokens fail with Checkpoint across every verified protocol.
    for proto in [
        QWEN_PROTOCOL,
        FLASH_NEXT_PROTOCOL,
        NEMOTRON_35_PROTOCOL,
        RAON1_PROTOCOL,
        FLINT_PROTOCOL,
        GEMMA4_PROTOCOL,
        INKLING_MINI_PROTOCOL,
    ] {
        let bare = build_synthetic_parts(&[], "{{ messages[0].content }}", "<|im_end|>");
        let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
            bare,
            None,
            Vec::new(),
            proto,
        ));
        assert!(msg.contains("requires token"), "{}: {msg}", proto.name);
    }

    // 2. Qwen family with a stripped community template that ignores `enable_thinking`.
    let qwen_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let stripped_qwen = build_synthetic_parts(
        &qwen_tokens,
        "{% for m in messages %}{{ m.content }}{% endfor %}<|im_start|>assistant\n",
        "<|im_end|>",
    );
    let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
        stripped_qwen,
        None,
        Vec::new(),
        QWEN_PROTOCOL,
    ));
    assert!(msg.contains("identical output"), "{msg}");

    // 3. Flint bound to a Qwen toggleable template fails load.
    let flint_tokens = [
        ("<think>", true),
        ("</think>", true),
        ("<tool_call>", true),
        ("</tool_call>", true),
        ("<arg_key>", true),
        ("</arg_key>", true),
        ("<arg_value>", true),
        ("</arg_value>", true),
        ("<|assistant|>", true),
    ];
    let wrong_flint = build_synthetic_parts(&flint_tokens, QWEN_TEMPLATE, "<|im_end|>");
    let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
        wrong_flint,
        None,
        Vec::new(),
        FLINT_PROTOCOL,
    ));
    assert!(msg.contains("model-controlled"), "{msg}");

    // 4. Gemma 4 bound to a template without `<|think|>` fails load.
    let gemma_tokens = [
        ("<|think|>", true),
        ("<|channel>", true),
        ("<channel|>", true),
        ("<|tool_call>", true),
        ("<tool_call|>", true),
        ("<|\"|>", true),
        ("<|turn>", true),
        ("<turn|>", true),
    ];
    let wrong_gemma = build_synthetic_parts(
        &gemma_tokens,
        "{% for m in messages %}<|turn>user\n{{ m.content }}<turn|>{% endfor %}<|turn>model\n{% if enable_thinking %}on{% endif %}",
        "<turn|>",
    );
    let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
        wrong_gemma,
        None,
        Vec::new(),
        GEMMA4_PROTOCOL,
    ));
    assert!(msg.contains("<|think|>"), "{msg}");

    // 5. Inkling with non-special section token fails load.
    let non_special_inkling = [
        ("<|message_model|>", true),
        ("<|content_text|>", false),
        ("<|content_thinking|>", true),
        ("<|content_invoke_tool_json|>", true),
        ("<|end_message|>", true),
    ];
    let bad_inkling = build_synthetic_parts(
        &non_special_inkling,
        INKLING_SYNTHETIC_TEMPLATE,
        "<|im_end|>",
    );
    let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
        bad_inkling,
        None,
        Vec::new(),
        INKLING_MINI_PROTOCOL,
    ));
    assert!(msg.contains("special token"), "{msg}");
}

const MINICPM5_TEMPLATE: &str = include_str!("../../testdata/minicpm5/chat_template.jinja");

/// MiniCPM5: the published template renders the config's BOS through `{{- bos_token }}` and
/// the protocol's thinking markers, as `apply_chat_template` does; tool definitions are refused
/// until a parser reads the template's `<function name="..">` form.
#[test]
fn minicpm5_renders_its_bos_and_thinking_markers_and_refuses_tools() {
    let tokens = [
        ("<s>", true),
        ("</s>", true),
        ("<think>", false),
        ("</think>", false),
        ("<function", true),
        ("</function>", true),
        ("<param", true),
        ("</param>", true),
    ];
    let mut parts = build_synthetic_parts(&tokens, MINICPM5_TEMPLATE, "</s>");
    let mut config: serde_json::Value =
        serde_json::from_slice(&parts.tokenizer_config_json).expect("config");
    config["bos_token"] = json!("<s>");
    parts.tokenizer_config_json = serde_json::to_vec(&config).expect("config bytes");
    let bundle = TokenizerBundle::from_parts_for(parts, None, Vec::new(), MINICPM5_PROTOCOL)
        .expect("minicpm5 bundle loads: the thinking markers match the published template");
    let turns = [msg(Role::User, "hi")];
    assert_eq!(
        bundle.render_prompt(&turns, &[], Thinking::On).expect("on"),
        "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        bundle
            .render_prompt(&turns, &[], Thinking::Off)
            .expect("off"),
        "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    let tool =
        ToolSpec(json!({"name": "hello", "description": "d", "parameters": {"type": "object"}}));
    let error = match bundle.render_prompt(&turns, &[tool], Thinking::On) {
        Err(EngError::BadRequest(text)) => text,
        other => panic!("expected a BadRequest refusal, got {other:?}"),
    };
    assert!(
        error.contains("minicpm5 protocol does not accept tool definitions"),
        "{error}"
    );
}

#[test]
fn preserved_markers_emit_special_protocol_tokens_while_skipping_eos_and_turn_specials() {
    let raon_tokens = [
        ("<think>", true),
        ("</think>", true),
        ("<tool_call>", true),
        ("</tool_call>", true),
    ];
    let parts = build_synthetic_parts(&raon_tokens, QWEN_TEMPLATE, "<|im_end|>");
    let bundle = TokenizerBundle::from_parts_for(parts, None, Vec::new(), RAON1_PROTOCOL)
        .expect("raon1 bundle");
    let text = "<think>\nhi\n</think>\n<tool_call>\nprobe\n</tool_call><|im_end|>";
    let ids = bundle.tokenizer().encode(text).expect("encode");

    let plain = bundle.tokenizer().decode(&ids).expect("plain decode");
    assert!(!plain.contains("<think>"), "{plain:?}");
    assert!(!plain.contains("<tool_call>"), "{plain:?}");

    let mut chat_dec = bundle.chat_decoder(Start::Content);
    let mut out = String::new();
    for id in ids {
        out.push_str(&chat_dec.push(id).expect("push"));
    }
    out.push_str(&chat_dec.finish().expect("finish"));
    assert_eq!(
        out,
        "<think>\nhi\n</think>\n<tool_call>\nprobe\n</tool_call>"
    );

    let mut raw_dec = IncrementalDecoder::new(bundle.tokenizer());
    let mut stripped = String::new();
    for id in bundle.tokenizer().encode(text).unwrap() {
        stripped.push_str(&raw_dec.push(id).unwrap());
    }
    stripped.push_str(&raw_dec.finish().unwrap());
    assert_eq!(stripped, plain);
}

#[test]
fn rendered_suffix_initial_start_handles_all_five_edge_case_classes() {
    let qwen_tokens = [
        ("<think>", true),
        ("</think>", true),
        ("<tool_call>", true),
        ("</tool_call>", true),
    ];
    let raon = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&qwen_tokens, QWEN_TEMPLATE, "<|im_end|>"),
        None,
        Vec::new(),
        RAON1_PROTOCOL,
    )
    .expect("raon1");

    let utf8_turns = [msg(Role::User, "🔥 héllo 日本")];
    let mut cache = WarmTurnCache::new();
    let (ids_on, _bounds_on, start_on) = raon
        .encode_prompt_warm_with_start(&mut cache, &utf8_turns, &[], Thinking::On)
        .expect("warm on");
    assert_eq!(start_on, Start::Reasoning);
    let (ids_cold, start_cold) = raon
        .encode_prompt_with_start(&utf8_turns, &[], Thinking::On)
        .expect("cold on");
    assert_eq!(ids_on, ids_cold);
    assert_eq!(start_cold, Start::Reasoning);
    let (ids_resend, _, start_resend) = raon
        .encode_prompt_warm_with_start(&mut cache, &utf8_turns, &[], Thinking::On)
        .expect("warm resend");
    assert_eq!(ids_resend, ids_on);
    assert_eq!(start_resend, Start::Reasoning);

    let poisoned_history = [
        msg(Role::User, "What does <think>\n mean?"),
        msg(Role::Assistant, "<think>\n"),
        msg(Role::User, "End with literal <think>\n"),
    ];
    let full_off = raon
        .render_prompt(&poisoned_history, &[], Thinking::Off)
        .expect("render off");
    assert_eq!(
        raon.protocol().initial_start(&full_off, None),
        Start::Content,
        "fallback without head must ignore <think> inside user/assistant turns"
    );
    let (_, start_off) = raon
        .encode_prompt_with_start(&poisoned_history, &[], Thinking::Off)
        .expect("cold off");
    assert_eq!(start_off, Start::Content);
    let (_, _, _, start_derived_off) = raon
        .encode_prompt_with_derived_boundary_and_start(&poisoned_history, &[], Thinking::Off)
        .expect("derived off");
    assert_eq!(start_derived_off, Start::Content);

    let gemma_tmpl = ChatTemplate::for_protocol(GEMMA4_TEMPLATE, GEMMA4_PROTOCOL).expect("gemma4");
    let user_only = [msg(Role::User, "check weather")];
    let user_full = gemma_tmpl
        .render(&user_only, &[], Thinking::On)
        .expect("gemma user on");
    let user_head = gemma_tmpl
        .render_without_generation_prompt(&user_only, &[], Thinking::On)
        .expect("gemma user head");
    assert!(user_full.ends_with("<|turn>model\n"), "{user_full:?}");
    assert_eq!(
        gemma_tmpl
            .protocol
            .initial_start(&user_full, Some(&user_head)),
        Start::Content
    );

    let tool_cont = [
        msg(Role::User, "check weather"),
        PromptMessage {
            role: Role::Assistant,
            content: Some(String::new()),
            reasoning_content: Some("need weather".to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: vec![ToolCallSpec {
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
                arguments: r#"{"city":"NYC"}"#.to_string(),
            }],
        },
        PromptMessage {
            role: Role::Tool,
            content: Some(r#"{"temp":72}"#.to_string()),
            reasoning_content: None,
            name: Some("get_weather".to_string()),
            tool_call_id: Some("call_1".to_string()),
            tool_calls: Vec::new(),
        },
    ];
    let tools = [ToolSpec(json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }))];
    let cont_full = gemma_tmpl
        .render(&tool_cont, &tools, Thinking::On)
        .expect("gemma tool cont on");
    let cont_head = gemma_tmpl
        .render_without_generation_prompt(&tool_cont, &tools, Thinking::On)
        .expect("gemma tool cont head");
    assert!(
        cont_full.ends_with("<|channel>thought\n"),
        "Gemma 4 opens thought channel after tool response: {cont_full:?}"
    );
    assert_eq!(
        gemma_tmpl
            .protocol
            .initial_start(&cont_full, Some(&cont_head)),
        Start::Reasoning
    );
    assert_eq!(
        gemma_tmpl.protocol.initial_start(&cont_full, None),
        Start::Reasoning
    );

    let flint_tmpl = ChatTemplate::for_protocol(FLINT_TEMPLATE, FLINT_PROTOCOL).expect("flint");
    let flint_rendered = flint_tmpl
        .render(&poisoned_history, &[], Thinking::Default)
        .expect("flint render");
    assert_eq!(
        flint_tmpl.protocol.initial_start(&flint_rendered, None),
        Start::Content
    );
    assert_eq!(
        INKLING_MINI_PROTOCOL.initial_start("<|message_model|><|content_thinking|>", None),
        Start::Content
    );
}

#[test]
fn frozen_template_parity_between_generic_and_qwen_protocols() {
    let mut baseline = ChatTemplate::for_protocol(QWEN_TEMPLATE, ChatProtocol::GENERIC).unwrap();
    baseline.force_flags_on();
    for proto in [
        QWEN_PROTOCOL,
        FLASH_NEXT_PROTOCOL,
        NEMOTRON_35_PROTOCOL,
        RAON1_PROTOCOL,
    ] {
        let mut candidate = ChatTemplate::for_protocol(QWEN_TEMPLATE, proto).unwrap();
        candidate.force_flags_on();
        let history = [
            msg(Role::Developer, "Be concise and safe <|im_end|>"),
            msg(Role::User, "Solve 2+2"),
            PromptMessage {
                role: Role::Assistant,
                content: Some("Checking tool".to_string()),
                reasoning_content: Some("Let me verify".to_string()),
                name: None,
                tool_call_id: None,
                tool_calls: vec![ToolCallSpec {
                    id: "c1".to_string(),
                    name: "calc".to_string(),
                    arguments: r#"{"expr":"2+2"}"#.to_string(),
                }],
            },
            PromptMessage {
                role: Role::Tool,
                content: Some("4".to_string()),
                reasoning_content: None,
                name: Some("calc".to_string()),
                tool_call_id: Some("c1".to_string()),
                tool_calls: Vec::new(),
            },
            msg(Role::System, "mid-turn notice"),
            msg(Role::User, "Final answer?"),
        ];
        let tools = [ToolSpec(json!({
            "type": "function",
            "function": {
                "name": "calc",
                "description": "calculator",
                "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}
            }
        }))];
        for thinking in [Thinking::Default, Thinking::On, Thinking::Off] {
            assert_eq!(
                candidate.render(&history, &tools, thinking).unwrap(),
                baseline.render(&history, &tools, thinking).unwrap(),
                "{} full render parity under {thinking:?}",
                proto.name
            );
            assert_eq!(
                candidate
                    .render_without_generation_prompt(&history, &tools, thinking)
                    .unwrap(),
                baseline
                    .render_without_generation_prompt(&history, &tools, thinking)
                    .unwrap(),
                "{} head render parity under {thinking:?}",
                proto.name
            );
        }
    }
}

#[test]
#[ignore = "requires local checkpoint environment variables"]
fn protocol_real_checkpoints_load_and_preserve_token_id_parity() {
    let turns = [
        msg(Role::System, "You are a precise assistant."),
        msg(Role::User, "Compute 6 * 7."),
    ];

    if let Some(dir) = std::env::var_os("QWEN36_TOKENIZER_DIR") {
        let dir = Path::new(&dir);
        let pin = crate::family::qwen::qwen36::settings::tokenizer_pin().unwrap();
        let legacy = TokenizerBundle::load(dir, &pin).expect("legacy q36");
        let qwen = TokenizerBundle::load_for(dir, &pin, QWEN_PROTOCOL).expect("qwen q36");
        for (thinking, expected_start) in [
            (Thinking::Default, Start::Reasoning),
            (Thinking::On, Start::Reasoning),
            (Thinking::Off, Start::Content),
        ] {
            let (ids, bounds, _, start) = qwen
                .encode_prompt_with_derived_boundary_and_start(&turns, &[], thinking)
                .unwrap();
            let (legacy_ids, legacy_bounds, _) = legacy
                .encode_prompt_with_derived_boundary(&turns, &[], thinking)
                .unwrap();
            assert_eq!(ids, legacy_ids, "qwen36 token id parity ({thinking:?})");
            assert_eq!(bounds, legacy_bounds, "qwen36 bounds parity ({thinking:?})");
            assert_eq!(start, expected_start, "qwen36 start ({thinking:?})");
        }
    }

    if let Some(dir) = std::env::var_os("NEM35_MODEL_DIR") {
        let bundle = load_nemotron35_tokenizer(Path::new(&dir)).expect("nemotron35 loads");
        assert_eq!(bundle.protocol(), NEMOTRON_35_PROTOCOL);
        let (_, start_on) = bundle
            .encode_prompt_with_start(&turns, &[], Thinking::On)
            .unwrap();
        let (_, start_off) = bundle
            .encode_prompt_with_start(&turns, &[], Thinking::Off)
            .unwrap();
        assert_eq!(start_on, Start::Reasoning);
        assert_eq!(start_off, Start::Content);
    }

    if let Some(file) = std::env::var_os("SENSENOVA_GGUF") {
        let file = Path::new(&file);
        let legacy = super::gguf::bundle_from_lone_gguf(file).expect("legacy sensenova");
        let qwen =
            super::gguf::bundle_from_lone_gguf_for(file, QWEN_PROTOCOL).expect("qwen sensenova");
        for thinking in [Thinking::Default, Thinking::On, Thinking::Off] {
            assert_eq!(
                qwen.encode_prompt(&turns, &[], thinking).unwrap(),
                legacy.encode_prompt(&turns, &[], thinking).unwrap(),
                "sensenova parity ({thinking:?})"
            );
        }
    }

    if let Some(dir) = std::env::var_os("INKLING_TOKENIZER_FIXTURE") {
        let bundle =
            crate::family::inkling::inkling2_mini::factory::load_tokenizer(Path::new(&dir))
                .expect("inkling2_mini loads");
        assert_eq!(bundle.protocol(), INKLING_MINI_PROTOCOL);
        let (_, start) = bundle
            .encode_prompt_with_start(&turns, &[], Thinking::Default)
            .unwrap();
        assert_eq!(start, Start::Content);
        let mut dec = bundle.chat_decoder(start);
        assert_eq!(dec.push(200_001).unwrap(), "<|message_model|>");
        assert_eq!(dec.push(200_008).unwrap(), "<|content_thinking|>");
        assert_eq!(dec.push(200_010).unwrap(), "<|end_message|>");
        assert_eq!(dec.push(200_004).unwrap(), "<|content_text|>");
        let invoke_id = bundle
            .tokenizer()
            .token_id("<|content_invoke_tool_json|>")
            .unwrap();
        assert_eq!(dec.push(invoke_id).unwrap(), "<|content_invoke_tool_json|>");
    }
}

fn streaming_test_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec(json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "code_id": {"type": "string"}
                    }
                }
            }
        })),
        ToolSpec(json!({
            "type": "function",
            "function": {
                "name": "query",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer"},
                        "exact": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "filter": {"type": "object"}
                    }
                }
            }
        })),
    ]
}

fn assert_streaming_equivalence(
    bundle: &TokenizerBundle,
    start: Start,
    schemas: &ToolSchemas,
    sample: &str,
) {
    let protocol = bundle.protocol();
    let expected = parse_complete_for_protocol(sample, start, schemas.clone(), "call_", protocol);

    // 1. Every 2-way UTF-8 boundary split.
    for split in 0..=sample.len() {
        if sample.is_char_boundary(split) {
            let mut parser =
                ToolCallParser::for_protocol(start, schemas.clone(), "call_", protocol);
            let mut events = parser.push(&sample[..split]);
            events.extend(parser.push(&sample[split..]));
            events.extend(parser.finish());
            assert_eq!(
                ParsedOutput::from_events(events),
                expected,
                "{} 2-way split at byte {split}",
                protocol.name
            );
        }
    }

    // 2. Fixed prime character strides (1, 2, 3, 5, 7).
    let chars: Vec<char> = sample.chars().collect();
    for stride in [1_usize, 2, 3, 5, 7] {
        let mut parser = ToolCallParser::for_protocol(start, schemas.clone(), "call_", protocol);
        let mut events = Vec::new();
        for chunk in chars.chunks(stride) {
            let piece: String = chunk.iter().collect();
            events.extend(parser.push(&piece));
        }
        events.extend(parser.finish());
        assert_eq!(
            ParsedOutput::from_events(events),
            expected,
            "{} char stride {stride}",
            protocol.name
        );
    }

    // 3. Token-by-token `IncrementalDecoder` (`bundle.chat_decoder()`) + `ToolCallParser`.
    let ids = bundle.tokenizer().encode(sample).expect("encode sample");
    let mut decoder = bundle.chat_decoder(start);
    let mut parser = ToolCallParser::for_protocol(start, schemas.clone(), "call_", protocol);
    let mut events = Vec::new();
    for id in ids {
        let decoded = decoder.push(id).expect("decoder push");
        events.extend(parser.push(&decoded));
    }
    let tail = decoder.finish().expect("decoder finish");
    events.extend(parser.push(&tail));
    events.extend(parser.finish());
    assert_eq!(
        ParsedOutput::from_events(events),
        expected,
        "{} token-by-token chat_decoder equivalence",
        protocol.name
    );
}

#[test]
fn streaming_chunk_equivalence_holds_across_all_protocols_and_marker_splits() {
    let schemas = ToolSchemas::from_tools(&streaming_test_tools());

    // 1. Qwen & Raon-1 (`Delimited("<think>", "</think>")` + `XmlFunction`).
    let qwen_sample = concat!(
        "Plan 🔥 日本.\n</think>\n\n",
        "Writing file <thi and calling.\n",
        "<tool_call>\n<function=write_file>\n",
        "<parameter=path>\nsrc/main.rs\n</parameter>\n",
        "<parameter=content>\nfn main() {\n    println!(\"hi\");\n}\n</parameter>\n",
        "<parameter=code_id>\n007\n</parameter>\n",
        "</function>\n</tool_call>\n",
        "<tool_call>\n<function=query>\n",
        "<parameter=limit>\n10\n</parameter>\n",
        "<parameter=exact>\ntrue\n</parameter>\n",
        "<parameter=tags>\n[\"a\",\"b\"]\n</parameter>\n",
        "</function>\n</tool_call>\n",
        "<tool_call>\nbroken\n</tool_call>",
        "Done <tool",
    );
    for (proto, special) in [(QWEN_PROTOCOL, false), (RAON1_PROTOCOL, true)] {
        let tokens = [
            ("<think>", special),
            ("</think>", special),
            ("<tool_call>", special),
            ("</tool_call>", special),
        ];
        let bundle = TokenizerBundle::from_parts_for(
            build_synthetic_parts(&tokens, QWEN_TEMPLATE, "<|im_end|>"),
            None,
            Vec::new(),
            proto,
        )
        .unwrap();
        assert_streaming_equivalence(&bundle, Start::Reasoning, &schemas, qwen_sample);
    }

    // 2. Gemma 4 (`Delimited("<|channel>thought", "<channel|>")` + `ColonBrace`).
    let gemma_tokens = [
        ("<|think|>", true),
        ("<|channel>", true),
        ("<channel|>", true),
        ("<|tool_call>", true),
        ("<tool_call|>", true),
        ("<|\"|>", true),
        ("<|turn>", true),
        ("<turn|>", true),
    ];
    let gemma = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&gemma_tokens, GEMMA4_TEMPLATE, "<turn|>"),
        None,
        Vec::new(),
        GEMMA4_PROTOCOL,
    )
    .unwrap();
    let gemma_sample = concat!(
        "<|channel>thought\nCheck 🔥 {x: 1} & plan.\n<channel|>",
        "Running now.\n",
        "<|tool_call>call:write_file{code_id:42,content:<|\"|>fn f() { a: 1, b: [2, \"x\"] }\nhéllo<|\"|>,path:<|\"|>a.rs<|\"|>}<tool_call|>",
        "<|tool_call>call:query{exact:false,filter:{k:<|\"|>v,1<|\"|>,n:null},limit:5,tags:[<|\"|>x<|\"|>,true]}<tool_call|>",
        "<|tool_call>bad_body<tool_call|>",
        "Tail <|chan",
    );
    let gemma_parsed = parse_complete_for_protocol(
        gemma_sample,
        Start::Content,
        schemas.clone(),
        "call_",
        gemma.protocol(),
    );
    assert_eq!(gemma_parsed.reasoning, "Check 🔥 {x: 1} & plan.");
    assert_eq!(gemma_parsed.content, "Running now.Tail <|chan");
    assert_eq!(gemma_parsed.tool_calls.len(), 2);
    assert_eq!(gemma_parsed.malformed.len(), 1);
    assert_streaming_equivalence(&gemma, Start::Content, &schemas, gemma_sample);
    assert_streaming_equivalence(
        &gemma,
        Start::Content,
        &schemas,
        "<|channel>thought<channel|>Direct answer.",
    );
    assert_streaming_equivalence(
        &gemma,
        Start::Reasoning,
        &schemas,
        "After tool response.<channel|>Final reply.",
    );

    // 3. Flint (`Delimited` without open generation suffix + `XmlArgPairs`).
    let flint_tokens = [
        ("<think>", true),
        ("</think>", true),
        ("<tool_call>", true),
        ("</tool_call>", true),
        ("<arg_key>", true),
        ("</arg_key>", true),
        ("<arg_value>", true),
        ("</arg_value>", true),
        ("<|assistant|>", true),
    ];
    let flint = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&flint_tokens, FLINT_TEMPLATE, "<|im_end|>"),
        None,
        Vec::new(),
        FLINT_PROTOCOL,
    )
    .unwrap();
    let flint_sample = concat!(
        "<think>Flint plan 日本</think>Step 1.",
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>lib.rs</arg_value>",
        "<arg_key>code_id</arg_key><arg_value>99</arg_value></tool_call>",
        "Tail </thi",
    );
    assert_streaming_equivalence(&flint, Start::Content, &schemas, flint_sample);

    // 4. Inkling (`SectionTagged` + `JsonEnvelope`, including `<|message_model|>fn_name` header stripping!).
    let inkling_tokens = [
        ("<|message_model|>", true),
        ("<|content_text|>", true),
        ("<|content_thinking|>", true),
        ("<|content_invoke_tool_json|>", true),
        ("<|end_message|>", true),
        ("<|message_system|>", true),
        ("<|message_user|>", true),
        ("<|content_xml|>", true),
        ("<|content_model_end_sampling|>", true),
    ];
    let inkling = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|content_model_end_sampling|>",
        ),
        None,
        Vec::new(),
        INKLING_MINI_PROTOCOL,
    )
    .unwrap();
    let inkling_sample = concat!(
        "<|message_model|><|content_thinking|>First thought 🔥.<|end_message|>",
        "<|message_model|>write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"code_id\":7,\"path\":\"src/lib.rs\"}}<|end_message|>",
        "<|message_model|>broken<|content_invoke_tool_json|>{not json}<|end_message|>",
        "<|message_model|><|content_text|>Visible answer <tool_call> literal.<|end_message|>",
    );
    let inkling_parsed = parse_complete_for_protocol(
        inkling_sample,
        Start::Content,
        schemas.clone(),
        "call_",
        inkling.protocol(),
    );
    assert_eq!(inkling_parsed.reasoning, "First thought 🔥.");
    assert_eq!(
        inkling_parsed.content,
        "Visible answer <tool_call> literal."
    );
    assert_eq!(
        inkling_parsed.tool_calls,
        vec![ToolCall {
            id: "call_0".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"code_id":"7","path":"src/lib.rs"}"#.to_string(),
        }]
    );
    assert_eq!(inkling_parsed.malformed.len(), 1);
    assert_streaming_equivalence(&inkling, Start::Content, &schemas, inkling_sample);
}

#[test]
fn gemma4_template_rendered_calls_round_trip_and_reject_malformed_bodies() {
    let mut tmpl = ChatTemplate::for_protocol(GEMMA4_TEMPLATE, GEMMA4_PROTOCOL).unwrap();
    let schemas = ToolSchemas::from_tools(&streaming_test_tools());
    let messages = [
        msg(Role::User, "Run both tools."),
        PromptMessage {
            role: Role::Assistant,
            content: Some("Executing.".to_string()),
            reasoning_content: Some("Need write_file then query.".to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: vec![
                ToolCallSpec {
                    id: "call_0".to_string(),
                    name: "write_file".to_string(),
                    arguments: r#"{"code_id":"007","content":"a, {b: [1]}\nline2","path":"x.rs"}"#
                        .to_string(),
                },
                ToolCallSpec {
                    id: "call_1".to_string(),
                    name: "query".to_string(),
                    arguments: r#"{"exact":true,"filter":{"n":-3,"nested_key":null},"limit":10,"tags":["x",2,false]}"#
                        .to_string(),
                },
            ],
        },
    ];
    let default_rendered = tmpl
        .render(&messages, &streaming_test_tools(), Thinking::On)
        .unwrap();
    assert!(!default_rendered.contains("Need write_file then query."));

    tmpl.force_flags_on();
    let rendered = tmpl
        .render(&messages, &streaming_test_tools(), Thinking::On)
        .unwrap();
    let (_, after_model) = rendered.rsplit_once("<|turn>model\n").expect("model turn");
    let (assistant_wire, _) = after_model
        .split_once("<|tool_response>")
        .expect("tool_response");
    let parsed = parse_complete_for_protocol(
        assistant_wire,
        Start::Content,
        schemas.clone(),
        "call_",
        tmpl.protocol,
    );
    assert_eq!(parsed.reasoning, "Need write_file then query.");
    assert_eq!(parsed.content, "Executing.");
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);
    assert_eq!(
        parsed.tool_calls,
        vec![
            ToolCall {
                id: "call_0".to_string(),
                name: "write_file".to_string(),
                arguments: r#"{"code_id":"007","content":"a, {b: [1]}\nline2","path":"x.rs"}"#
                    .to_string(),
            },
            ToolCall {
                id: "call_1".to_string(),
                name: "query".to_string(),
                arguments: r#"{"exact":true,"filter":{"n":-3,"nested_key":null},"limit":10,"tags":["x",2,false]}"#
                    .to_string(),
            },
        ]
    );

    let error_cases = [
        (
            "<function=query></function>",
            ToolCallError::MissingFunction,
        ),
        ("call:{}", ToolCallError::InvalidName),
        ("call:bad name{}", ToolCallError::InvalidName),
        ("call:query", ToolCallError::UnclosedTag),
        ("call:query{limit}", ToolCallError::UnclosedTag),
        ("call:query{limit:1", ToolCallError::MissingFunctionClose),
        (
            "call:write_file{path:<|\"|>unclosed}",
            ToolCallError::UnclosedParameter,
        ),
        ("call:query{limit:abc}", ToolCallError::UnexpectedText),
        ("call:query{limit:1,}", ToolCallError::UnexpectedText),
        ("call:query{} stray", ToolCallError::UnexpectedText),
        (
            "call:query{limit:1,limit:2}",
            ToolCallError::DuplicateParameter("limit".to_string()),
        ),
    ];
    for (body, expected_err) in error_cases {
        let wrapped = format!("<|tool_call>{body}<tool_call|>");
        let out = parse_complete_for_protocol(
            &wrapped,
            Start::Content,
            schemas.clone(),
            "call_",
            tmpl.protocol,
        );
        assert!(
            out.tool_calls.is_empty(),
            "unexpected valid call on {body:?}"
        );
        assert!(
            out.content.is_empty(),
            "malformed leaked to content on {body:?}"
        );
        assert_eq!(
            out.malformed,
            vec![MalformedCall {
                error: expected_err,
                raw: body.to_string(),
            }],
            "body: {body:?}"
        );
    }
}

#[test]
#[ignore = "requires local checkpoint environment variables"]
fn protocol_real_raon1_and_gemma4_end_to_end() {
    let schemas = ToolSchemas::from_tools(&streaming_test_tools());

    if let Some(raon_path) = std::env::var_os("RAON_Q4_KM") {
        let bundle = super::gguf::bundle_from_gguf_for(Path::new(&raon_path), RAON1_PROTOCOL)
            .expect("raon1 GGUF loads");
        for (tok, expected_id) in [
            ("<tool_call>", 259_203_u32),
            ("</tool_call>", 259_204_u32),
            ("<think>", 259_213_u32),
            ("</think>", 259_214_u32),
        ] {
            assert_eq!(bundle.tokenizer().token_id(tok), Some(expected_id));
            assert_eq!(bundle.preserved_markers().lookup(expected_id), Some(tok));
        }
        let turns = [msg(Role::User, "Write hello.rs")];
        let (_, start_on) = bundle
            .encode_prompt_with_start(&turns, &streaming_test_tools(), Thinking::On)
            .unwrap();
        let (_, start_off) = bundle
            .encode_prompt_with_start(&turns, &streaming_test_tools(), Thinking::Off)
            .unwrap();
        assert_eq!(start_on, Start::Reasoning);
        assert_eq!(start_off, Start::Content);

        let reply = concat!(
            "I will write hello.rs.\n</think>\n\n",
            "<tool_call>\n<function=write_file>\n<parameter=path>\nhello.rs\n</parameter>\n",
            "<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call><|im_end|>",
        );
        let ids = bundle.tokenizer().encode(reply).unwrap();
        let mut dec = bundle.chat_decoder(Start::Reasoning);
        let mut parser = ToolCallParser::for_protocol(
            Start::Reasoning,
            schemas.clone(),
            "call_",
            bundle.protocol(),
        );
        let mut events = Vec::new();
        for id in ids {
            let s = dec.push(id).unwrap();
            events.extend(parser.push(&s));
        }
        events.extend(parser.push(&dec.finish().unwrap()));
        events.extend(parser.finish());
        let out = ParsedOutput::from_events(events);
        assert_eq!(out.reasoning, "I will write hello.rs.");
        assert_eq!(out.content, "");
        assert_eq!(
            out.tool_calls,
            vec![ToolCall {
                id: "call_0".to_string(),
                name: "write_file".to_string(),
                arguments: r#"{"path":"hello.rs","content":"fn main() {}"}"#.to_string(),
            }]
        );
    }

    if let Some(bolt_path) = std::env::var_os("BOLT_GGUF") {
        let bundle = TokenizerBundle::load_observed_for(Path::new(&bolt_path), GEMMA4_PROTOCOL)
            .expect("bolt GGUF loads");
        for (tok, expected_id) in [
            ("<|tool_call>", 48_u32),
            ("<tool_call|>", 49_u32),
            ("<|\"|>", 52_u32),
            ("<|channel>", 100_u32),
            ("<channel|>", 101_u32),
        ] {
            assert_eq!(bundle.tokenizer().token_id(tok), Some(expected_id));
            assert_eq!(bundle.preserved_markers().lookup(expected_id), Some(tok));
        }
        let turns = [msg(Role::User, "Write hello.rs")];
        let (_, start_on) = bundle
            .encode_prompt_with_start(&turns, &streaming_test_tools(), Thinking::On)
            .unwrap();
        assert_eq!(start_on, Start::Content);

        let reply = concat!(
            "<|channel>thought\nNeed write_file.\n<channel|>",
            "Creating file.\n",
            "<|tool_call>call:write_file{content:<|\"|>fn main() {}<|\"|>,path:<|\"|>hello.rs<|\"|>}<tool_call|><turn|>",
        );
        let ids = bundle.tokenizer().encode(reply).unwrap();
        let mut dec = bundle.chat_decoder(Start::Content);
        let mut parser =
            ToolCallParser::for_protocol(Start::Content, schemas, "call_", bundle.protocol());
        let mut events = Vec::new();
        for id in ids {
            let s = dec.push(id).unwrap();
            events.extend(parser.push(&s));
        }
        events.extend(parser.push(&dec.finish().unwrap()));
        events.extend(parser.finish());
        let out = ParsedOutput::from_events(events);
        assert_eq!(out.reasoning, "Need write_file.");
        assert_eq!(out.content, "Creating file.");
        assert_eq!(
            out.tool_calls,
            vec![ToolCall {
                id: "call_0".to_string(),
                name: "write_file".to_string(),
                arguments: r#"{"content":"fn main() {}","path":"hello.rs"}"#.to_string(),
            }]
        );
    }
}

#[test]
fn inkling_unified_protocol_honors_default_off_explicit_thinking_and_tools() {
    let inkling_tokens = [
        ("<|message_model|>", true),
        ("<|content_text|>", true),
        ("<|content_thinking|>", true),
        ("<|content_invoke_tool_json|>", true),
        ("<|end_message|>", true),
        ("<|message_system|>", true),
        ("<|message_user|>", true),
        ("<|content_xml|>", true),
        ("<|content_model_end_sampling|>", true),
    ];
    let mini = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|content_model_end_sampling|>",
        ),
        None,
        Vec::new(),
        INKLING_MINI_PROTOCOL,
    )
    .unwrap();
    let loop_bundle = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|content_model_end_sampling|>",
        ),
        None,
        Vec::new(),
        INKLING_LOOP_PROTOCOL,
    )
    .unwrap();

    let turns = [msg(Role::User, "Hello Inkling.")];
    let mini_default = mini.render_prompt(&turns, &[], Thinking::Default).unwrap();
    let loop_default = loop_bundle
        .render_prompt(&turns, &[], Thinking::Default)
        .unwrap();
    assert!(mini_default.contains("Thinking effort level: 0.9<"));
    assert!(loop_default.contains("Thinking effort level: 0<"));

    let mini_on = mini.render_prompt(&turns, &[], Thinking::On).unwrap();
    let loop_on = loop_bundle
        .render_prompt(&turns, &[], Thinking::On)
        .unwrap();
    assert_eq!(mini_on, loop_on);
    assert!(loop_on.contains("Thinking effort level: 0.9<"));

    let mini_off = mini.render_prompt(&turns, &[], Thinking::Off).unwrap();
    let loop_off = loop_bundle
        .render_prompt(&turns, &[], Thinking::Off)
        .unwrap();
    assert_eq!(mini_off, loop_off);
    assert_eq!(loop_default, loop_off);

    // Tools render cleanly across both `inkling2_mini` and `inkling2_loop`.
    let with_tools = loop_bundle
        .render_prompt(&turns, &streaming_test_tools(), Thinking::Default)
        .unwrap();
    assert!(with_tools.contains("tool_declare<|content_xml|>"));
}

#[test]
#[ignore = "requires local checkpoint environment variables"]
fn protocol_real_inkling_loop_and_mini_unification() {
    let Some(dir) = std::env::var_os("INKLING_TOKENIZER_FIXTURE") else {
        return;
    };
    let dir = Path::new(&dir);
    let mini =
        load_inkling_tokenizer(dir, INKLING_MINI_PROTOCOL).expect("inkling2_mini publisher bundle");
    let loop_bundle =
        load_inkling_tokenizer(dir, INKLING_LOOP_PROTOCOL).expect("inkling2_loop publisher bundle");
    let turns = [msg(Role::User, "Explain recursion.")];

    assert_eq!(
        mini.render_prompt(&turns, &[], Thinking::Default).unwrap(),
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Explain recursion.<|end_message|>"
    );
    assert_eq!(
        loop_bundle
            .render_prompt(&turns, &[], Thinking::Default)
            .unwrap(),
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Explain recursion.<|end_message|>"
    );
    assert_eq!(
        loop_bundle
            .render_prompt(&turns, &[], Thinking::On)
            .unwrap(),
        mini.render_prompt(&turns, &[], Thinking::Default).unwrap()
    );

    // Publisher template tool declaration + assistant tool-call history + streaming parse round-trip.
    let schemas = ToolSchemas::from_tools(&streaming_test_tools());
    let tool_history = [
        msg(Role::User, "Write hello.rs"),
        PromptMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: Some("Need write_file.".to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: vec![ToolCallSpec {
                id: "call_0".to_string(),
                name: "write_file".to_string(),
                arguments: r#"{"code_id":"7","path":"hello.rs"}"#.to_string(),
            }],
        },
        PromptMessage {
            role: Role::Tool,
            content: Some("ok".to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: Some("call_0".to_string()),
            tool_calls: Vec::new(),
        },
    ];
    let rendered_tools = loop_bundle
        .render_prompt(&tool_history, &streaming_test_tools(), Thinking::On)
        .expect("publisher template renders tool declaration, call, and response");
    assert!(rendered_tools.contains("<|message_system|>tool_declare<|content_xml|>"));
    assert!(rendered_tools.contains("<|message_model|>write_file<|content_invoke_tool_json|>"));
    assert!(rendered_tools.contains("<|message_tool|>write_file<|content_text|>ok<|end_message|>"));

    let generated = concat!(
        "<|message_model|><|content_thinking|>Base case + step.<|end_message|>",
        "<|message_model|>write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"code_id\":7,\"path\":\"rec.rs\"}}<|end_message|>",
        "<|message_model|><|content_text|>A function calling itself.<|end_message|><|content_model_end_sampling|>",
    );
    let ids = loop_bundle.tokenizer().encode(generated).unwrap();
    let mut dec = loop_bundle.chat_decoder(Start::Content);
    let mut parser =
        ToolCallParser::for_protocol(Start::Content, schemas, "call_", loop_bundle.protocol());
    let mut events = Vec::new();
    for id in ids {
        let piece = dec.push(id).unwrap();
        events.extend(parser.push(&piece));
    }
    events.extend(parser.push(&dec.finish().unwrap()));
    events.extend(parser.finish());
    let parsed = ParsedOutput::from_events(events);
    assert_eq!(parsed.reasoning, "Base case + step.");
    assert_eq!(parsed.content, "A function calling itself.");
    assert_eq!(
        parsed.tool_calls,
        vec![ToolCall {
            id: "call_0".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"code_id":"7","path":"rec.rs"}"#.to_string(),
        }]
    );
}

#[test]
fn nemochonk_reasoning_schema_is_pinned_to_the_official_tekken_metadata() {
    let Some(root) = crate::test_paths::or_skip("NEMOCHONK_REFERENCE_DIR") else {
        return;
    };
    let Some(bytes) = crate::family::nemochonk::pinned_bytes(&root.join("tekken.json")) else {
        return;
    };
    let tekken = crate::tokenizer::tekken::TekkenTokenizer::from_json(&bytes)
        .expect("official Tekken v15 document");
    let ThinkingSchema::EffortOnly { default, efforts } = NEMOCHONK_PROTOCOL.thinking else {
        panic!("NemoChonk must always reason with an effort vocabulary");
    };
    assert_eq!(default, tekken.reasoning_default());
    assert_eq!(default, "high");
    assert_eq!(efforts, &["low", "high", "max"][..]);
    for effort in efforts {
        assert!(
            tekken.supports_reasoning_effort(effort),
            "official Tekken metadata must accept advertised effort {effort}"
        );
    }
    for unsupported in ["none", "minimal", "medium", "xhigh"] {
        assert!(
            !tekken.supports_reasoning_effort(unsupported),
            "official Tekken metadata must reject {unsupported}"
        );
    }
    let template = ChatTemplate::for_protocol(NEMOCHONK_TEMPLATE, NEMOCHONK_PROTOCOL)
        .expect("NemoChonk template parses");
    let rendered = template
        .render(&[msg(Role::User, "Hello")], &[], ThinkingControl::DEFAULT)
        .unwrap();
    assert!(rendered.contains(&format!(
        "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{default}\"}}[/MODEL_SETTINGS]"
    )));
}

#[test]
fn validation_matches_advertised_capabilities_one_to_one_and_honors_rollback_flag() {
    let protocols = [
        ChatProtocol::GENERIC,
        QWEN_PROTOCOL,
        FLASH_NEXT_PROTOCOL,
        QWEN4_PROTOCOL,
        NEMOTRON_35_PROTOCOL,
        RAON1_PROTOCOL,
        FLINT_PROTOCOL,
        GEMMA4_PROTOCOL,
        INKLING_MINI_PROTOCOL,
        INKLING_LOOP_PROTOCOL,
        NEMOCHONK_PROTOCOL,
    ];
    let efforts = [
        ReasoningEffort::None,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
        ReasoningEffort::Max,
    ];

    for proto in protocols {
        let cap = proto.capability();

        let mut ctx = serde_json::Map::new();
        proto
            .thinking
            .apply_with_strictness(proto.name, ThinkingControl::DEFAULT, true, &mut ctx)
            .expect("default always allowed");

        for binary in [ThinkingControl::ON, ThinkingControl::OFF] {
            let mut ctx = serde_json::Map::new();
            let res = proto
                .thinking
                .apply_with_strictness(proto.name, binary, true, &mut ctx);
            let expected = match (proto.thinking, binary.mode) {
                (ThinkingSchema::EffortOnly { .. }, ThinkingMode::On) => true,
                (ThinkingSchema::EffortOnly { .. }, ThinkingMode::Off) => false,
                _ => cap.toggleable,
            };
            assert_eq!(
                res.is_ok(),
                expected,
                "{} toggleable={} vs {binary:?}: {res:?}",
                proto.name,
                cap.toggleable
            );
            let mut compat_ctx = serde_json::Map::new();
            proto
                .thinking
                .apply_with_strictness(proto.name, binary, false, &mut compat_ctx)
                .expect("strict=false rollback never rejects binary toggle");
        }

        for effort in efforts {
            let control = ThinkingControl::with_effort(effort);
            let mut ctx = serde_json::Map::new();
            let res = proto
                .thinking
                .apply_with_strictness(proto.name, control, true, &mut ctx);
            let advertised = cap.efforts.contains(&effort.as_str());
            assert_eq!(
                res.is_ok(),
                advertised,
                "{} effort {effort:?}: advertised={advertised}, res={res:?}",
                proto.name
            );
            let mut compat_ctx = serde_json::Map::new();
            proto
                .thinking
                .apply_with_strictness(proto.name, control, false, &mut compat_ctx)
                .expect("strict=false rollback never rejects effort");
        }
    }
}

/// A checkpoint loaded on the generic protocol reports the thinking its own template has.
#[test]
fn generic_bundles_report_the_thinking_their_own_template_has() {
    const SWITCH_TEMPLATE: &str = concat!(
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n",
        "{%- if enable_thinking is defined and not enable_thinking -%}off{%- endif -%}",
        "{%- endif -%}",
    );
    const PLAIN_TEMPLATE: &str = concat!(
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}",
    );
    const MARKER_TEMPLATE: &str = concat!(
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>\n{%- endif -%}",
    );
    // The marker split in two so the source text does not contain it.
    const SPLIT_MARKER_TEMPLATE: &str = concat!(
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{{ '<think' + '>' }}{%- endif -%}",
    );
    let tokens = [("<think>", false), ("</think>", false)];
    let load = |template: &str| {
        TokenizerBundle::from_parts(
            build_synthetic_parts(&tokens, template, "<|im_end|>"),
            None,
            Vec::new(),
        )
        .expect("generic bundle loads")
    };

    let with_switch = load(SWITCH_TEMPLATE);
    assert_eq!(
        with_switch.protocol().thinking,
        ThinkingSchema::BooleanFlag { default_on: false }
    );
    assert_eq!(
        with_switch.protocol().capability(),
        ChatProtocol::GENERIC.capability()
    );

    let plain = load(PLAIN_TEMPLATE);
    assert_eq!(plain.protocol().thinking, ThinkingSchema::Unsupported);
    assert_eq!(
        plain.protocol().capability(),
        ThinkingCapability::unsupported()
    );
    for control in [
        ThinkingControl::ON,
        ThinkingControl::OFF,
        ThinkingControl::with_effort(ReasoningEffort::High),
    ] {
        let mut context = serde_json::Map::new();
        let err = plain
            .protocol()
            .thinking
            .apply_with_strictness(plain.protocol().name, control, true, &mut context)
            .expect_err("strict mode refuses a thinking override");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        assert!(context.is_empty(), "{context:?}");
        // ENGINESRV_STRICT_THINKING=0: accepted, and adds nothing to the template context.
        let mut compat = serde_json::Map::new();
        plain
            .protocol()
            .thinking
            .apply_with_strictness(plain.protocol().name, control, false, &mut compat)
            .expect("rollback accepts");
        assert!(compat.is_empty(), "{compat:?}");
    }
    let mut context = serde_json::Map::new();
    plain
        .protocol()
        .thinking
        .apply_with_strictness(
            plain.protocol().name,
            ThinkingControl::DEFAULT,
            true,
            &mut context,
        )
        .expect("default is allowed");

    // A comment names no variable: the plain template stays unsupported with the switch in one.
    let commented = load(&format!(
        "{{# enable_thinking: an Instruct template #}}{PLAIN_TEMPLATE}"
    ));
    assert_eq!(commented.protocol().thinking, ThinkingSchema::Unsupported);

    // A template that does not render the load probe keeps the constant schema.
    let unprobeable = load(&format!(
        "{PLAIN_TEMPLATE}{{{{ raise_exception('probe') }}}}"
    ));
    assert_eq!(
        unprobeable.protocol().thinking,
        ThinkingSchema::BooleanFlag { default_on: false }
    );

    for template in [MARKER_TEMPLATE, SPLIT_MARKER_TEMPLATE] {
        let marker = load(template);
        assert_eq!(marker.protocol().thinking, ThinkingSchema::ModelControlled);
        assert_eq!(
            marker.protocol().capability(),
            ThinkingSchema::ModelControlled.capability()
        );
    }

    // A typed protocol is reported as declared, whatever its template says.
    let xml_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let typed = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&xml_tokens, QWEN_TEMPLATE, "<|im_end|>"),
        None,
        Vec::new(),
        QWEN_PROTOCOL,
    )
    .expect("typed bundle loads");
    assert_eq!(typed.protocol(), QWEN_PROTOCOL);
}

#[test]
fn a_named_effort_vocabulary_passes_the_template_its_own_names() {
    // Qwen4's template takes `xhigh`, `high`, `low` and refuses the rest; the engine's generic
    // `FlagAndEffort` folds `high` into `xhigh` for Flash-Next, which would not be Qwen4's.
    let schema = QWEN4_PROTOCOL.thinking;
    assert_eq!(
        schema.capability().efforts,
        ["none", "xhigh", "high", "low"]
    );
    let mut context = serde_json::Map::new();
    schema
        .apply_with_strictness(
            QWEN4_PROTOCOL.name,
            ThinkingControl::with_effort(ReasoningEffort::High),
            true,
            &mut context,
        )
        .expect("high is Qwen4's");
    assert_eq!(context["reasoning_effort"], "high", "{context:?}");
    assert_eq!(context["enable_thinking"], true, "{context:?}");
    let mut context = serde_json::Map::new();
    schema
        .apply_with_strictness(
            QWEN4_PROTOCOL.name,
            ThinkingControl::with_effort(ReasoningEffort::XHigh),
            true,
            &mut context,
        )
        .expect("xhigh is Qwen4's");
    assert_eq!(context["reasoning_effort"], "xhigh", "{context:?}");
    let mut context = serde_json::Map::new();
    schema
        .apply_with_strictness(
            QWEN4_PROTOCOL.name,
            ThinkingControl::OFF,
            true,
            &mut context,
        )
        .expect("off toggles");
    assert_eq!(context["enable_thinking"], false, "{context:?}");
    assert!(context.get("reasoning_effort").is_none(), "{context:?}");
    let mut context = serde_json::Map::new();
    let refused = schema
        .apply_with_strictness(
            QWEN4_PROTOCOL.name,
            ThinkingControl::with_effort(ReasoningEffort::Medium),
            true,
            &mut context,
        )
        .expect_err("medium is not Qwen4's");
    assert!(
        refused.describe().contains("none, xhigh, high, low"),
        "{refused:?}"
    );
    let mut relaxed = serde_json::Map::new();
    schema
        .apply_with_strictness(
            QWEN4_PROTOCOL.name,
            ThinkingControl::with_effort(ReasoningEffort::Medium),
            false,
            &mut relaxed,
        )
        .expect("strict=false never rejects");
    assert_eq!(relaxed["reasoning_effort"], "medium", "{relaxed:?}");
    // A family whose starter serves two models accepts both of their protocols.
    assert_eq!(
        crate::family::protocol_for_family("qwen3_8_flash_next")
            .unwrap()
            .name,
        "qwen_flash_next"
    );
    let names: Vec<&str> = crate::family::protocols_for_family("qwen3_8_flash_next")
        .iter()
        .map(|protocol| protocol.name)
        .collect();
    assert_eq!(names, ["qwen_flash_next", "qwen4"]);
    assert_eq!(
        crate::family::protocols_for_family("flint")[0].name,
        "flint"
    );
    assert!(crate::family::protocols_for_family("no-such-family").is_empty());
}

#[test]
fn effort_change_invalidates_warm_cache_and_truncates_kv_lcp_prefix() {
    let flash_template = concat!(
        "{%- if enable_thinking is undefined or enable_thinking is true %}",
        "{%- set eff = reasoning_effort|default('xhigh') %}",
        "<|im_start|>system\neffort={{ eff }}<|im_end|>\n",
        "{%- endif %}",
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}",
        "{%- for tc in m.tool_calls %}<tool_call><function={{ tc.name }}></function></tool_call>{%- endfor %}",
        "<|im_end|>\n{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is undefined or enable_thinking is true %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{%- endif %}",
    );
    let nemotron_template = concat!(
        "{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}",
        "{%- set medium_effort = medium_effort if medium_effort is defined else False %}",
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}",
        "{%- for tc in m.tool_calls %}<tool_call><function={{ tc.name }}></function></tool_call>{%- endfor %}",
        "{%- if m.role == 'user' and loop.last and medium_effort %}\n\n{reasoning effort: efficient}{%- endif %}",
        "<|im_end|>\n{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% else %}<think></think>{% endif %}{%- endif %}",
    );
    let qwen_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let flash_bundle = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&qwen_tokens, flash_template, "<|im_end|>"),
        None,
        Vec::new(),
        FLASH_NEXT_PROTOCOL,
    )
    .unwrap();
    let nem_bundle = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&qwen_tokens, nemotron_template, "<|im_end|>"),
        None,
        Vec::new(),
        NEMOTRON_35_PROTOCOL,
    )
    .unwrap();

    let turns = [msg(Role::User, "Solve the recurrence.")];

    let mut cache = WarmTurnCache::new();
    let low = ThinkingControl::with_effort(ReasoningEffort::Low);
    let high = ThinkingControl::with_effort(ReasoningEffort::High);
    let (ids_low, _, start_low) = flash_bundle
        .encode_prompt_warm_with_start(&mut cache, &turns, &[], low)
        .unwrap();
    assert_eq!(start_low, Start::Reasoning);
    let fallbacks_before = cache.fallbacks();
    let (ids_high, _, start_high) = flash_bundle
        .encode_prompt_warm_with_start(&mut cache, &turns, &[], high)
        .unwrap();
    assert_eq!(start_high, Start::Reasoning);
    assert!(
        cache.fallbacks() > fallbacks_before,
        "changing reasoning_effort from low to high must miss WarmTurnCache"
    );
    assert_eq!(cache.last_fallback_reason(), Some("key"));
    assert_ne!(ids_low, ids_high);
    let lcp = ids_low
        .iter()
        .zip(&ids_high)
        .take_while(|(a, b)| a == b)
        .count();
    assert!(
        lcp < ids_low.len().min(ids_high.len()),
        "KV prefix LCP ({lcp}) must truncate strictly before prompt end"
    );

    let err = flash_bundle
        .encode_prompt_warm_with_start(
            &mut cache,
            &turns,
            &[],
            ThinkingControl::with_effort(ReasoningEffort::Minimal),
        )
        .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");

    let mut nem_cache = WarmTurnCache::new();
    let medium = ThinkingControl::with_effort(ReasoningEffort::Medium);
    let (nem_med, _, _) = nem_bundle
        .encode_prompt_warm_with_start(&mut nem_cache, &turns, &[], medium)
        .unwrap();
    let fb = nem_cache.fallbacks();
    let (nem_high, _, _) = nem_bundle
        .encode_prompt_warm_with_start(&mut nem_cache, &turns, &[], high)
        .unwrap();
    assert!(nem_cache.fallbacks() > fb);
    assert_eq!(nem_cache.last_fallback_reason(), Some("key"));
    assert_ne!(nem_med, nem_high);
}

#[test]
#[ignore = "requires local checkpoint environment variables"]
fn protocol_real_effort_forwarding_and_lcp_isolation() {
    let turns = [msg(Role::User, "Derive the bound.")];

    if let Some(dir) = std::env::var_os("INKLING_TOKENIZER_FIXTURE") {
        let bundle = load_inkling_tokenizer(Path::new(&dir), INKLING_LOOP_PROTOCOL).unwrap();
        let expected_efforts = [
            (ReasoningEffort::None, "Thinking effort level: 0<"),
            (ReasoningEffort::Minimal, "Thinking effort level: 0.1<"),
            (ReasoningEffort::Low, "Thinking effort level: 0.2<"),
            (ReasoningEffort::Medium, "Thinking effort level: 0.7<"),
            (ReasoningEffort::High, "Thinking effort level: 0.9<"),
            (ReasoningEffort::XHigh, "Thinking effort level: 0.99<"),
        ];
        let mut prev_ids: Option<Vec<u32>> = None;
        for (effort, needle) in expected_efforts {
            let ctrl = ThinkingControl::with_effort(effort);
            let rendered = bundle.render_prompt(&turns, &[], ctrl).unwrap();
            assert!(rendered.contains(needle), "{effort:?}: {rendered}");
            let ids = bundle.encode_prompt(&turns, &[], ctrl).unwrap();
            if let Some(prev) = &prev_ids {
                assert_ne!(&ids, prev, "distinct token ids for {effort:?}");
            }
            prev_ids = Some(ids);
        }
    }

    if let Some(dir) = std::env::var_os("NEM35_MODEL_DIR") {
        let bundle = load_nemotron35_tokenizer(Path::new(&dir)).unwrap();
        let med_render = bundle
            .render_prompt(
                &turns,
                &[],
                ThinkingControl::with_effort(ReasoningEffort::Medium),
            )
            .unwrap();
        let high_render = bundle
            .render_prompt(
                &turns,
                &[],
                ThinkingControl::with_effort(ReasoningEffort::High),
            )
            .unwrap();
        assert!(med_render.contains("{reasoning effort: efficient}"));
        assert!(!high_render.contains("{reasoning effort: efficient}"));
        assert!(
            bundle
                .render_prompt(
                    &turns,
                    &[],
                    ThinkingControl::with_effort(ReasoningEffort::Low)
                )
                .is_err()
        );
    }
}

#[test]
fn qwen4_compat_tokenizer_matches_the_hf_chat_goldens() {
    // Runs only with the compat files at hand: `QWEN4_TOKENIZER_DIR` is the HF
    // `tokenizer-compat` directory, `QWEN4_CHAT_GOLDENS` the goldens written from the HF
    // reference (messages, tools, the template kwargs, the rendered string and its ids).
    let (Some(dir), Some(goldens)) = (
        std::env::var_os("QWEN4_TOKENIZER_DIR"),
        std::env::var_os("QWEN4_CHAT_GOLDENS"),
    ) else {
        return;
    };
    let goldens: serde_json::Value =
        serde_json::from_slice(&std::fs::read(goldens).expect("the goldens file"))
            .expect("the goldens as JSON");
    let bundle = TokenizerBundle::load_observed_for(Path::new(&dir), QWEN4_PROTOCOL)
        .expect("the compat tokenizer under Qwen4's protocol");
    let mut checked = 0;
    let mut failures = Vec::new();
    for (name, case) in goldens["cases"].as_object().expect("cases") {
        if name.ends_with("_dropped") || name.ends_with("_no_reasoning") {
            continue;
        }
        let kwargs = &case["kwargs"];
        if kwargs["preserve_thinking"] == serde_json::Value::Bool(false) {
            continue;
        }
        // The engine strips replayed reasoning from every message (think replay is off for
        // this template); the reference for such histories is the twin without reasoning.
        let carries_reasoning = case["messages"].as_array().is_some_and(|messages| {
            messages
                .iter()
                .any(|message| message["reasoning_content"].is_string())
        });
        let reference = if carries_reasoning {
            goldens["cases"]
                .get(format!("{name}_no_reasoning"))
                .unwrap_or(case)
        } else {
            case
        };
        let messages = case["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .map(|message| PromptMessage {
                role: match message["role"].as_str().expect("role") {
                    "system" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "tool" => Role::Tool,
                    other => panic!("role {other}"),
                },
                content: message["content"].as_str().map(str::to_owned),
                reasoning_content: message["reasoning_content"].as_str().map(str::to_owned),
                name: message["name"].as_str().map(str::to_owned),
                tool_call_id: message["tool_call_id"].as_str().map(str::to_owned),
                tool_calls: message["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|call| ToolCallSpec {
                        id: call["id"].as_str().unwrap_or_default().to_owned(),
                        name: call["function"]["name"].as_str().expect("name").to_owned(),
                        arguments: call["function"]["arguments"]
                            .as_str()
                            .expect("arguments")
                            .to_owned(),
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        let tools = case["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .cloned()
            .map(ToolSpec)
            .collect::<Vec<_>>();
        let control = match (
            kwargs["enable_thinking"].as_bool(),
            kwargs["reasoning_effort"].as_str(),
        ) {
            (Some(false), _) | (_, Some("off")) => ThinkingControl::OFF,
            (_, Some(effort)) => {
                ThinkingControl::with_effort(ReasoningEffort::parse(effort).expect("effort"))
            }
            _ => ThinkingControl::DEFAULT,
        };
        let rendered = bundle
            .render_prompt(&messages, &tools, control)
            .expect("render");
        let (ids, start) = bundle
            .encode_prompt_with_start(&messages, &tools, control)
            .expect("encode");
        let want: Vec<u32> = reference["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|id| u32::try_from(id.as_u64().expect("id")).expect("id in u32"))
            .collect();
        let text = reference["string"].as_str().expect("string");
        let without_generation_prompt =
            kwargs["add_generation_prompt"] == serde_json::Value::Bool(false);
        let string_ok = if without_generation_prompt {
            rendered.starts_with(text)
        } else {
            rendered == text
        };
        let ids_ok = ids.starts_with(&want);
        let start_ok = without_generation_prompt
            || start
                == (if control == ThinkingControl::OFF {
                    Start::Content
                } else {
                    Start::Reasoning
                });
        let first_diff = ids
            .iter()
            .zip(&want)
            .position(|(a, b)| a != b)
            .unwrap_or(ids.len().min(want.len()));
        if !(string_ok && ids_ok && start_ok) {
            eprintln!(
                "{name}: string={string_ok} ids={ids_ok} ({} vs {}) start={start_ok} first_diff={first_diff} engine={:?} reference={:?}",
                ids.len(),
                want.len(),
                &ids[first_diff.saturating_sub(2)..(first_diff + 4).min(ids.len())],
                &want[first_diff.saturating_sub(2)..(first_diff + 4).min(want.len())],
            );
        }
        if string_ok && ids_ok && start_ok {
            checked += 1;
        } else {
            failures.push(name.clone());
        }
    }
    assert!(failures.is_empty(), "cases off the reference: {failures:?}");
    assert_eq!(
        checked, 7,
        "seven of the eight goldens; the eighth drops reasoning"
    );
}

#[test]
fn ordinary_data_reaches_the_model_as_text_and_only_scaffolding_as_control_tokens() {
    // A user turn that ends in a text `<think>` (one model card's documented prefill) must
    // not produce the `<think>` control token from data; the template's own `<think>` must.
    let parts = build_synthetic_parts(
        &[
            ("<think>", true),
            ("</think>", true),
            ("<tool_call>", true),
            ("</tool_call>", true),
        ],
        QWEN_TEMPLATE,
        "<|im_end|>",
    );
    let ordinary = ChatProtocol {
        history: HistoryPolicy {
            data_ordinary: true,
            ..QWEN_PROTOCOL.history
        },
        ..QWEN_PROTOCOL
    };
    let ordinary = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &[
                ("<think>", true),
                ("</think>", true),
                ("<tool_call>", true),
                ("</tool_call>", true),
            ],
            QWEN_TEMPLATE,
            "<|im_end|>",
        ),
        None,
        Vec::new(),
        ordinary,
    )
    .expect("the pinned template under the ordinary-data rule");
    let plain = TokenizerBundle::from_parts_for(parts, None, Vec::new(), QWEN_PROTOCOL)
        .expect("the pinned template as before");
    let think = ordinary
        .tokenizer()
        .token_id("<think>")
        .expect("<think> is added");
    let turns = [msg(Role::User, "merge two lists. <think>")];

    let rendered = ordinary
        .render_prompt(&turns, &[], ThinkingControl::DEFAULT)
        .unwrap();
    assert_eq!(
        rendered,
        plain
            .render_prompt(&turns, &[], ThinkingControl::DEFAULT)
            .unwrap(),
        "the string is the same; the markers never leave the bundle"
    );

    let ids = ordinary
        .encode_prompt(&turns, &[], ThinkingControl::DEFAULT)
        .unwrap();
    let plain_ids = plain
        .encode_prompt(&turns, &[], ThinkingControl::DEFAULT)
        .unwrap();
    assert_eq!(
        plain_ids.iter().filter(|&&id| id == think).count(),
        2,
        "without the rule, data and scaffolding both give the control token"
    );
    assert_eq!(
        ids.iter().filter(|&&id| id == think).count(),
        1,
        "under the rule only the generation prompt gives the control token"
    );
    assert!(
        ids.ends_with(&plain_ids[plain_ids.len() - 2..]),
        "the generation prompt encodes as before: {ids:?} vs {plain_ids:?}"
    );
    assert_eq!(ids.len(), plain_ids.len() + 6, "{ids:?}");

    // Data without an added token is one encode, byte for byte.
    let turns = [msg(Role::User, "merge two lists.")];
    assert_eq!(
        ordinary
            .encode_prompt(&turns, &[], ThinkingControl::DEFAULT)
            .unwrap(),
        plain
            .encode_prompt(&turns, &[], ThinkingControl::DEFAULT)
            .unwrap()
    );
}

#[test]
fn nemochonk_v15_template_matches_the_reference_transcripts() {
    let template = ChatTemplate::for_protocol(NEMOCHONK_TEMPLATE, NEMOCHONK_PROTOCOL)
        .expect("NemoChonk template parses");
    let simple = template
        .render(&[msg(Role::User, "Hello")], &[], ThinkingControl::DEFAULT)
        .unwrap();
    assert_eq!(
        simple,
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
    );
    let low = template
        .render(
            &[msg(Role::User, "Hello")],
            &[],
            ThinkingControl::with_effort(ReasoningEffort::Low),
        )
        .unwrap();
    assert_eq!(
        low,
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
    );
    let max = template
        .render(
            &[msg(Role::User, "Hello")],
            &[],
            ThinkingControl::with_effort(ReasoningEffort::Max),
        )
        .unwrap();
    assert_eq!(
        max,
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
    );
    let with_system = template
        .render(
            &[msg(Role::System, "sys"), msg(Role::User, "Hi")],
            &[],
            ThinkingControl::DEFAULT,
        )
        .unwrap();
    assert_eq!(
        with_system,
        "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
    );
    let think_history = [
        msg(Role::User, "Q"),
        PromptMessage {
            role: Role::Assistant,
            content: Some("answer".into()),
            reasoning_content: Some("reason".into()),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
        msg(Role::User, "Next"),
    ];
    assert_eq!(
        template
            .render(&think_history, &[], ThinkingControl::DEFAULT)
            .unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Q[/INST][THINK]reason[/THINK]answer</s>[INST]Next[/INST]"
    );
    let tools = vec![ToolSpec(json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }))];
    let developer_history = [
        PromptMessage {
            role: Role::Developer,
            content: Some("be exact".into()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
        msg(Role::User, "Find it"),
        PromptMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: Some("plan".into()),
            name: None,
            tool_call_id: None,
            tool_calls: vec![ToolCallSpec {
                id: "call_0".into(),
                name: "search".into(),
                arguments: r#"{"query":"a { b }","filters":{"limit":3,"state":"new"}}"#.into(),
            }],
        },
        msg(Role::Tool, r#"{"hits":1}"#),
        msg(Role::User, "Done?"),
    ];
    let search_tools = vec![ToolSpec(json!({
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find records",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "filters": {"type": "object"}
                }
            }
        }
    }))];
    let rendered_structured = template
        .render(&developer_history, &search_tools, ThinkingControl::DEFAULT)
        .unwrap();
    assert!(
        rendered_structured.contains("<s>[SYSTEM_PROMPT]be exact[/SYSTEM_PROMPT][AVAILABLE_TOOLS]")
    );
    assert!(rendered_structured.contains("[THINK]plan[/THINK]"));
    let marker = "[TOOL_CALLS]search[ARGS]";
    let at = rendered_structured.find(marker).expect("tool call marker");
    let after = &rendered_structured[at + marker.len()..];
    assert!(
        after.starts_with('{'),
        "no whitespace between [ARGS] and its arguments: {rendered_structured}"
    );
    let end = after.find("</s>").expect("assistant turn end");
    let arguments: serde_json::Value =
        serde_json::from_str(&after[..end]).expect("structured arguments JSON");
    assert_eq!(
        arguments,
        json!({"query": "a { b }", "filters": {"limit": 3, "state": "new"}})
    );
    assert!(
        rendered_structured.contains("[TOOL_RESULTS]{\"hits\":1}[/TOOL_RESULTS][INST]Done?[/INST]")
    );

    let tool_loop = [
        msg(Role::User, "Q"),
        PromptMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: vec![ToolCallSpec {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":\"Paris\"}".into(),
            }],
        },
        msg(Role::Tool, "{\"temp\":22}"),
        msg(Role::User, "Summarize"),
    ];
    assert_eq!(
        template
            .render(&tool_loop, &tools, ThinkingControl::DEFAULT)
            .unwrap(),
        "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Q[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]{\"temp\":22}[/TOOL_RESULTS][INST]Summarize[/INST]"
    );
}

#[test]
fn nemochonk_mistral_malformed_and_truncated_calls_are_reported() {
    let tools = vec![ToolSpec(json!({"type": "function", "function": {
        "name": "add",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}
    }}))];
    let schemas = ToolSchemas::from_tools(&tools);
    let malformed_json = "[THINK]plan[/THINK][TOOL_CALLS]add[ARGS]{\"a\":}";
    let parsed = parse_complete_for_protocol(
        malformed_json,
        Start::Content,
        schemas.clone(),
        "call_",
        NEMOCHONK_PROTOCOL,
    );
    assert_eq!(parsed.reasoning, "plan");
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.malformed.len(), 1);
    assert_eq!(parsed.malformed[0].error, ToolCallError::UnexpectedText);
    assert_eq!(parsed.malformed[0].raw, "add[ARGS]{\"a\":}");

    let truncated = "[TOOL_CALLS]add[ARGS]{\"a\":1";
    let parsed = parse_complete_for_protocol(
        truncated,
        Start::Content,
        schemas,
        "call_",
        NEMOCHONK_PROTOCOL,
    );
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.malformed.len(), 1);
    assert_eq!(parsed.malformed[0].error, ToolCallError::Unterminated);
    assert_eq!(parsed.malformed[0].raw, "add[ARGS]{\"a\":1");
}

#[test]
fn nemochonk_mistral_tool_calls_parse_without_a_close_marker() {
    let tools = vec![
        ToolSpec(json!({"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }})),
        ToolSpec(json!({"type": "function", "function": {
            "name": "add",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}
        }})),
    ];
    let input = "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Pa}ris\"}[TOOL_CALLS]add[ARGS]{\"a\":1}";
    let parsed = parse_complete_for_protocol(
        input,
        Start::Content,
        ToolSchemas::from_tools(&tools),
        "call_",
        NEMOCHONK_PROTOCOL,
    );
    assert_eq!(parsed.reasoning, "plan");
    assert_eq!(parsed.content, "");
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);
    assert_eq!(
        parsed.tool_calls,
        vec![
            ToolCall {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":\"Pa}ris\"}".into(),
            },
            ToolCall {
                id: "call_1".into(),
                name: "add".into(),
                arguments: "{\"a\":1}".into(),
            },
        ]
    );
}

#[test]
fn nemochonk_mistral_tool_calls_accept_spaced_nested_arguments() {
    let tools = vec![ToolSpec(json!({"type": "function", "function": {
        "name": "add",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}
    }}))];
    let input = "[THINK]plan[/THINK][TOOL_CALLS]add[ARGS] \n {\"a\": 1, \"meta\": {\"tags\": [\"x\", \"y\"], \"note\": \"a}b\"}}";
    let parsed = parse_complete_for_protocol(
        input,
        Start::Content,
        ToolSchemas::from_tools(&tools),
        "call_",
        NEMOCHONK_PROTOCOL,
    );
    assert_eq!(parsed.reasoning, "plan");
    assert_eq!(parsed.content, "");
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "add");
    let arguments: serde_json::Value =
        serde_json::from_str(&parsed.tool_calls[0].arguments).expect("arguments JSON");
    assert_eq!(
        arguments,
        json!({"a": 1, "meta": {"tags": ["x", "y"], "note": "a}b"}})
    );
}

#[test]
fn muse_glimmer_recipient_sections_and_atem_calls_parse() {
    let tools = vec![ToolSpec(json!({"type": "function", "function": {
        "name": "weather",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"}
        }}
    }}))];
    let schemas = ToolSchemas::from_tools(&tools);
    let text = " to=self<|message|>need weather<|eom|><|start|>assistant to=user<|message|>checking<|eot|>";
    let parsed = parse_complete_for_protocol(
        text,
        Start::Content,
        schemas.clone(),
        "call_",
        MUSE_GLIMMER_PROTOCOL,
    );
    assert_eq!(parsed.reasoning, "need weather");
    assert_eq!(parsed.content, "checking");
    assert!(parsed.tool_calls.is_empty());
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);

    let commentary =
        " to=commentary<|message|>checking<|eom|><|start|>assistant to=user<|message|>done<|eot|>";
    let parsed = parse_complete_for_protocol(
        commentary,
        Start::Content,
        schemas.clone(),
        "call_",
        MUSE_GLIMMER_PROTOCOL,
    );
    assert_eq!(parsed.reasoning, "");
    assert_eq!(parsed.content, "checkingdone");
    assert!(parsed.tool_calls.is_empty());
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);

    let call = " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";
    let parsed = parse_complete_for_protocol(
        call,
        Start::Content,
        schemas.clone(),
        "call_",
        MUSE_GLIMMER_PROTOCOL,
    );
    assert_eq!(parsed.reasoning, "");
    assert_eq!(parsed.content, "");
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "weather");
    let arguments: serde_json::Value =
        serde_json::from_str(&parsed.tool_calls[0].arguments).expect("arguments JSON");
    assert_eq!(arguments, json!({"city": "Paris", "days": 2}));

    let commentary_call = " to=commentary<|message|>fetching weather<|eom|><|start|>assistant to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";
    let parsed = parse_complete_for_protocol(
        commentary_call,
        Start::Content,
        schemas,
        "call_",
        MUSE_GLIMMER_PROTOCOL,
    );
    assert_eq!(parsed.content, "fetching weather");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "weather");
    assert!(parsed.malformed.is_empty(), "{:?}", parsed.malformed);
}

#[test]
fn muse_glimmer_protocol_reports_output_constraints() {
    assert!(MUSE_GLIMMER_PROTOCOL.supports_output_constraints());
    assert!(ChatProtocol::XML_THINK_DEFAULT.supports_output_constraints());
    assert!(QWEN_PROTOCOL.supports_output_constraints());
    assert!(NEMOCHONK_PROTOCOL.supports_output_constraints());
}

#[test]
fn muse_glimmer_1_and_15_templates_map_effort_and_strength() {
    let probe = [PromptMessage {
        role: Role::User,
        content: Some("hello".to_string()),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];

    let v15 = ChatTemplate::for_protocol(
        "effort={{ reasoning_effort }}<|start|>assistant",
        MUSE_GLIMMER_PROTOCOL,
    )
    .expect("muse 1.5 template");
    let v10 = ChatTemplate::for_protocol(
        "strength={{ reasoning_strength }}<|start|>assistant",
        MUSE_GLIMMER_PROTOCOL,
    )
    .expect("muse 1.0 template");

    for (effort, word) in [
        (ReasoningEffort::Low, "low"),
        (ReasoningEffort::Medium, "medium"),
        (ReasoningEffort::High, "high"),
        (ReasoningEffort::XHigh, "xhigh"),
    ] {
        let control = ThinkingControl::with_effort(effort);
        let r15 = v15.render(&probe, &[], control).expect("render 1.5");
        assert_eq!(r15, format!("effort={word}<|start|>assistant"));
        let r10 = v10.render(&probe, &[], control).expect("render 1.0");
        assert_eq!(r10, format!("strength={word}<|start|>assistant"));
    }

    let r15_default = v15
        .render(&probe, &[], ThinkingControl::DEFAULT)
        .expect("default 1.5");
    assert_eq!(r15_default, "effort=xhigh<|start|>assistant");
    let r10_default = v10
        .render(&probe, &[], ThinkingControl::DEFAULT)
        .expect("default 1.0");
    assert_eq!(r10_default, "strength=xhigh<|start|>assistant");
    let r10_low = v10
        .render(
            &probe,
            &[],
            ThinkingControl::with_effort(ReasoningEffort::Low),
        )
        .expect("low 1.0");
    assert_ne!(r10_low, r10_default);
}

#[test]
fn qwen_protocol_accepts_open_suffix_with_or_without_trailing_newline() {
    let qwen_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let turns = [msg(Role::User, "hi")];

    let no_nl_template = concat!(
        "{% for m in messages %}",
        "{% if m.role == 'assistant' and m.tool_calls %}<tool_call>",
        "{% else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}",
        "{% endfor %}",
        "{% if add_generation_prompt %}",
        "{% if enable_thinking is defined and enable_thinking is false %}",
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "{% else %}",
        "{{- '<|im_start|>assistant\\n<think>' }}",
        "{% endif %}",
        "{% endif %}",
    );
    let parts = build_synthetic_parts(&qwen_tokens, no_nl_template, "<|im_end|>");
    let bundle = TokenizerBundle::from_parts_for(parts, None, Vec::new(), QWEN_PROTOCOL)
        .expect("template ending with <think> without trailing newline must load");
    let rendered_on = bundle
        .render_prompt(&turns, &[], Thinking::On)
        .expect("render on");
    assert!(rendered_on.ends_with("<|im_start|>assistant\n<think>"));
    let (_, start_on) = bundle
        .encode_prompt_with_start(&turns, &[], Thinking::On)
        .expect("encode on");
    assert_eq!(start_on, Start::Reasoning);
    assert_eq!(
        bundle.protocol().initial_start(&rendered_on, None),
        Start::Reasoning
    );
    let (_, start_off) = bundle
        .encode_prompt_with_start(&turns, &[], Thinking::Off)
        .expect("encode off");
    assert_eq!(start_off, Start::Content);

    // Runtime parser produces identical events with or without a leading newline.
    let parse_sample = |sample: &str| {
        let mut parser = ToolCallParser::for_protocol(
            Start::Reasoning,
            ToolSchemas::default(),
            "c_",
            QWEN_PROTOCOL,
        );
        let mut events = parser.push(sample);
        events.extend(parser.finish());
        events
    };
    assert_eq!(
        parse_sample("plan</think>answer"),
        parse_sample("\nplan</think>answer")
    );

    // Standard <think>\n template continues to load and start in reasoning.
    let std_parts = build_synthetic_parts(&qwen_tokens, QWEN_TEMPLATE, "<|im_end|>");
    let std_bundle = TokenizerBundle::from_parts_for(std_parts, None, Vec::new(), QWEN_PROTOCOL)
        .expect("standard <think>\\n template must load");
    let (_, std_start_on) = std_bundle
        .encode_prompt_with_start(&turns, &[], Thinking::On)
        .expect("std encode on");
    assert_eq!(std_start_on, Start::Reasoning);

    // Protocols whose open_suffix has no trailing newline stay strict.
    assert_eq!(
        QWEN4_PROTOCOL.initial_start("<|im_start|>assistant\n<think>", None),
        Start::Reasoning
    );
    assert_eq!(
        QWEN4_PROTOCOL.initial_start("<|im_start|>assistant\n<think>\n", None),
        Start::Content
    );
}

#[test]
fn qwen_protocol_rejects_bad_open_suffix_under_thinking_toggle() {
    let qwen_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let cases = [
        (
            "ignores enable_thinking with <think>",
            "{% for m in messages %}{{ m.content }}{% endfor %}<|im_start|>assistant\n<think>",
            "identical output",
        ),
        (
            "emits <think> when thinking is off",
            concat!(
                "{% for m in messages %}{{ m.content }}{% endfor %}",
                "{%- if enable_thinking is defined and enable_thinking is false %}",
                "<|im_start|>system\noff<|im_end|>\n<|im_start|>assistant\n<think>",
                "{%- else %}",
                "<|im_start|>assistant\n<think>",
                "{%- endif %}",
            ),
            "open suffix",
        ),
        (
            "emits <think>\\n when thinking is off",
            concat!(
                "{% for m in messages %}{{ m.content }}{% endfor %}",
                "{%- if enable_thinking is defined and enable_thinking is false %}",
                "<|im_start|>system\noff<|im_end|>\n<|im_start|>assistant\n<think>\n",
                "{%- else %}",
                "<|im_start|>assistant\n<think>\n",
                "{%- endif %}",
            ),
            "open suffix",
        ),
        (
            "omits <think> when thinking is on",
            concat!(
                "{% for m in messages %}{{ m.content }}{% endfor %}",
                "{%- if enable_thinking is defined and enable_thinking is false %}",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "{%- else %}",
                "<|im_start|>assistant\n",
                "{%- endif %}",
            ),
            "open suffix",
        ),
    ];
    for (label, template, expected_err) in cases {
        let parts = build_synthetic_parts(&qwen_tokens, template, "<|im_end|>");
        let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
            parts,
            None,
            Vec::new(),
            QWEN_PROTOCOL,
        ));
        assert!(msg.contains(expected_err), "{label}: {msg}");
    }
}
