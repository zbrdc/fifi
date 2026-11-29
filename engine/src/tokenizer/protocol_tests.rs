//! Protocol validation, frozen token-ID parity, preserved-marker decoding, and `Start` derivation
//! tests for [`super::protocol::ChatProtocol`].

use super::{
    ChatProtocol, ChatTemplate, IncrementalDecoder, PromptMessage, ProtocolKind, ReasoningEffort,
    Role, Thinking, ThinkingControl, TokenizerBundle, TokenizerParts, ToolCallSpec, ToolSpec,
    WarmTurnCache, gemma, load_inkling_bundle, nemotron,
    toolcall::{
        MalformedCall, ParsedOutput, Start, ToolCall, ToolCallError, ToolCallParser, ToolSchemas,
        parse_complete_for_protocol,
    },
};
use crate::EngError;
use serde_json::json;
use std::path::Path;

const QWEN_TEMPLATE: &str = include_str!("../../testdata/chat_template.jinja");
const FLINT_TEMPLATE: &str = include_str!("../../testdata/flint/tokenizer/chat_template.jinja");
const GEMMA4_TEMPLATE: &str = include_str!("../../testdata/gemma4/chat_template.jinja");
const INKLING_SYNTHETIC_TEMPLATE: &str = concat!(
    "{%- set effort = reasoning_effort if reasoning_effort is defined else 'high' -%}",
    "{%- set num = '0' if effort == 'none' else ('0.9' if effort == 'high' else effort) -%}",
    "<|message_system|><|content_text|>Thinking effort level: {{ num }}<|end_message|>",
    "{%- for m in messages -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{%- endfor -%}",
    "{%- if add_generation_prompt -%}<|message_model|>{%- endif -%}",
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
fn load_validation_accepts_valid_bundles_for_every_protocol_kind() {
    let qwen_tokens = [
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    for kind in [
        ProtocolKind::Generic,
        ProtocolKind::Qwen,
        ProtocolKind::QwenFlashNext,
        ProtocolKind::Nemotron35,
    ] {
        let parts = build_synthetic_parts(&qwen_tokens, QWEN_TEMPLATE, "<|im_end|>");
        let bundle = TokenizerBundle::from_parts_for(parts, None, Vec::new(), kind)
            .unwrap_or_else(|e| panic!("{kind:?} failed to load: {e:?}"));
        assert_eq!(bundle.protocol().kind, kind);
        assert!(
            bundle.preserved_markers().is_empty(),
            "{kind:?} non-special markers need no preservation override"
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
    let raon = TokenizerBundle::from_parts_for(raon_parts, None, Vec::new(), ProtocolKind::Raon1)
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
    let flint = TokenizerBundle::from_parts_for(flint_parts, None, Vec::new(), ProtocolKind::Flint)
        .expect("flint bundle loads");
    assert_eq!(flint.protocol().kind, ProtocolKind::Flint);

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
    let gemma =
        TokenizerBundle::from_parts_for(gemma_parts, None, Vec::new(), ProtocolKind::Gemma4)
            .expect("gemma4 bundle loads");
    assert_eq!(gemma.protocol().kind, ProtocolKind::Gemma4);
    assert!(!gemma.preserved_markers().is_empty());

    // Inkling requires special section tokens + Thinking effort level render.
    let inkling_tokens = [
        ("<|content_text|>", true),
        ("<|content_thinking|>", true),
        ("<|end_message|>", true),
        ("<|message_system|>", true),
        ("<|message_user|>", true),
        ("<|message_model|>", true),
        ("<|end_of_turn|>", true),
    ];
    for default_off in [false, true] {
        let inkling_parts = build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|end_of_turn|>",
        );
        let inkling = TokenizerBundle::from_parts_for(
            inkling_parts,
            None,
            Vec::new(),
            ProtocolKind::Inkling { default_off },
        )
        .expect("inkling bundle loads");
        assert_eq!(
            inkling.protocol().kind,
            ProtocolKind::Inkling { default_off }
        );
    }
}

#[test]
fn load_validation_rejects_missing_tokens_and_mismatched_templates() {
    // 1. Missing required vocab tokens fail with Checkpoint across every real ProtocolKind.
    for kind in [
        ProtocolKind::Qwen,
        ProtocolKind::QwenFlashNext,
        ProtocolKind::Nemotron35,
        ProtocolKind::Raon1,
        ProtocolKind::Flint,
        ProtocolKind::Gemma4,
        ProtocolKind::Inkling { default_off: false },
    ] {
        let bare = build_synthetic_parts(&[], "{{ messages[0].content }}", "<|im_end|>");
        let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
            bare,
            None,
            Vec::new(),
            kind,
        ));
        assert!(msg.contains("requires token"), "{kind:?}: {msg}");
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
        ProtocolKind::Qwen,
    ));
    assert!(msg.contains("enable_thinking"), "{msg}");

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
        ProtocolKind::Flint,
    ));
    assert!(msg.contains("flint protocol chat template"), "{msg}");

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
        "{% for m in messages %}<|turn>user\n{{ m.content }}<turn|>{% endfor %}<|turn>model\n",
        "<turn|>",
    );
    let msg = expect_checkpoint_err(TokenizerBundle::from_parts_for(
        wrong_gemma,
        None,
        Vec::new(),
        ProtocolKind::Gemma4,
    ));
    assert!(msg.contains("<|think|>"), "{msg}");

    // 5. Inkling with non-special section token fails load.
    let non_special_inkling = [
        ("<|content_text|>", false),
        ("<|content_thinking|>", true),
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
        ProtocolKind::Inkling { default_off: false },
    ));
    assert!(msg.contains("special token"), "{msg}");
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
    let bundle = TokenizerBundle::from_parts_for(parts, None, Vec::new(), ProtocolKind::Raon1)
        .expect("raon1 bundle");
    let text = "<think>\nhi\n</think>\n<tool_call>\nprobe\n</tool_call><|im_end|>";
    let ids = bundle.tokenizer().encode(text).expect("encode");

    // Plain Tokenizer::decode (used by /v1/token/decode) still strips special tokens as documented.
    let plain = bundle.tokenizer().decode(&ids).expect("plain decode");
    assert!(!plain.contains("<think>"), "{plain:?}");
    assert!(!plain.contains("<tool_call>"), "{plain:?}");

    // Chat decoder preserves protocol markers while still skipping `<|im_end|>`.
    let mut chat_dec = bundle.chat_decoder();
    let mut out = String::new();
    for id in ids {
        out.push_str(&chat_dec.push(id).expect("push"));
    }
    out.push_str(&chat_dec.finish().expect("finish"));
    assert_eq!(
        out,
        "<think>\nhi\n</think>\n<tool_call>\nprobe\n</tool_call>"
    );

    // Non-special IncrementalDecoder::new skips specials as before.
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
        ProtocolKind::Raon1,
    )
    .expect("raon1");

    // Edge case 1 & 2: Special-token boundaries (`TYPE_CONTROL` `<think>`) + multi-byte UTF-8
    // ("🔥 héllo 日本") right before the generation prompt.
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
    // Resend hit preserves `Start::Reasoning` from `LastTurn`.
    let (ids_resend, _, start_resend) = raon
        .encode_prompt_warm_with_start(&mut cache, &utf8_turns, &[], Thinking::On)
        .expect("warm resend");
    assert_eq!(ids_resend, ids_on);
    assert_eq!(start_resend, Start::Reasoning);

    // Edge case 3: Literal `<think>\n` inside user or assistant history when `Thinking::Off`
    // must NEVER cause a false-positive `Start::Reasoning` (both with `head` and without `head`).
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

    // Edge case 4: Tool-response continuations on Gemma 4:
    // - User turn with `Thinking::On` ends with `<|turn>model\n` -> `Start::Content` (model emits `<|channel>thought\n`).
    // - Tool response continuation with `Thinking::On` ends with `<tool_response|><|channel>thought\n` -> `Start::Reasoning`!
    let gemma_tmpl =
        ChatTemplate::for_protocol(GEMMA4_TEMPLATE, ProtocolKind::Gemma4).expect("gemma4");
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

    // Edge case 5: Templates opening directly into content (Flint & Inkling) always return Start::Content.
    let flint_tmpl =
        ChatTemplate::for_protocol(FLINT_TEMPLATE, ProtocolKind::Flint).expect("flint");
    let flint_rendered = flint_tmpl
        .render(&poisoned_history, &[], Thinking::Default)
        .expect("flint render");
    assert_eq!(
        flint_tmpl.protocol.initial_start(&flint_rendered, None),
        Start::Content
    );
    let inkling_proto = ChatProtocol::for_kind(ProtocolKind::Inkling { default_off: false });
    assert_eq!(
        inkling_proto.initial_start("<|message_model|><|content_thinking|>", None),
        Start::Content
    );
}

#[test]
fn frozen_template_parity_between_generic_and_qwen_protocols() {
    // Qwen, QwenFlashNext, Nemotron35, and Raon1 must render byte-for-byte identically to the
    // pre-ChatProtocol Qwen baseline across Default/On/Off, tools, developer role, and replay.
    let mut baseline = ChatTemplate::for_protocol(QWEN_TEMPLATE, ProtocolKind::Generic).unwrap();
    baseline.force_flags_on();
    for kind in [
        ProtocolKind::Qwen,
        ProtocolKind::QwenFlashNext,
        ProtocolKind::Nemotron35,
        ProtocolKind::Raon1,
    ] {
        let mut proto = ChatTemplate::for_protocol(QWEN_TEMPLATE, kind).unwrap();
        proto.force_flags_on();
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
                proto.render(&history, &tools, thinking).unwrap(),
                baseline.render(&history, &tools, thinking).unwrap(),
                "{kind:?} full render parity under {thinking:?}"
            );
            assert_eq!(
                proto
                    .render_without_generation_prompt(&history, &tools, thinking)
                    .unwrap(),
                baseline
                    .render_without_generation_prompt(&history, &tools, thinking)
                    .unwrap(),
                "{kind:?} head render parity under {thinking:?}"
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
        let qwen = TokenizerBundle::load_for(dir, &pin, ProtocolKind::Qwen).expect("qwen q36");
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
        let bundle = nemotron::load(Path::new(&dir)).expect("nemotron35 loads");
        assert_eq!(bundle.protocol().kind, ProtocolKind::Nemotron35);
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
        let qwen = super::gguf::bundle_from_lone_gguf_for(file, ProtocolKind::Qwen)
            .expect("qwen sensenova");
        for thinking in [Thinking::Default, Thinking::On, Thinking::Off] {
            assert_eq!(
                qwen.encode_prompt(&turns, &[], thinking).unwrap(),
                legacy.encode_prompt(&turns, &[], thinking).unwrap(),
                "sensenova parity ({thinking:?})"
            );
        }
    }

    if let Some(dir) = std::env::var_os("INKLING_TOKENIZER_FIXTURE") {
        let bundle = crate::family::inkling2_mini::factory::load_tokenizer(Path::new(&dir))
            .expect("inkling2_mini loads");
        assert_eq!(
            bundle.protocol().kind,
            ProtocolKind::Inkling { default_off: false }
        );
        let (_, start) = bundle
            .encode_prompt_with_start(&turns, &[], Thinking::Default)
            .unwrap();
        assert_eq!(start, Start::Content);
        let mut dec = bundle.chat_decoder();
        assert_eq!(dec.push(200_008).unwrap(), "<|content_thinking|>");
        assert_eq!(dec.push(200_010).unwrap(), "<|end_message|>");
        assert_eq!(dec.push(200_004).unwrap(), "<|content_text|>");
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
                "{:?} 2-way split at byte {split}",
                protocol.kind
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
            "{:?} char stride {stride}",
            protocol.kind
        );
    }

    // 3. Token-by-token `IncrementalDecoder` (`bundle.chat_decoder()`) + `ToolCallParser`.
    let ids = bundle.tokenizer().encode(sample).expect("encode sample");
    let mut decoder = bundle.chat_decoder();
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
        "{:?} token-by-token chat_decoder equivalence",
        protocol.kind
    );
}

#[test]
fn streaming_chunk_equivalence_holds_across_all_protocols_and_marker_splits() {
    let schemas = ToolSchemas::from_tools(&streaming_test_tools());

    // 1. Qwen & Raon-1 (`ThinkTag` + `QwenXml`, with non-special and `special: true` markers).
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
    for (kind, special) in [(ProtocolKind::Qwen, false), (ProtocolKind::Raon1, true)] {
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
            kind,
        )
        .unwrap();
        assert_streaming_equivalence(&bundle, Start::Reasoning, &schemas, qwen_sample);
    }

    // 2. Gemma 4 (`GemmaChannel` + `GemmaCall`, including empty thought, quotes/braces/commas/UTF-8
    // inside `<|"|>`, nested objects/arrays, malformed call, and trailing `<|chan` partial marker).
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
        ProtocolKind::Gemma4,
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
    // Empty `<|channel>thought<channel|>` block emits no stray tags into content.
    assert_streaming_equivalence(
        &gemma,
        Start::Content,
        &schemas,
        "<|channel>thought<channel|>Direct answer.",
    );
    // Continuation starting directly inside `Start::Reasoning`.
    assert_streaming_equivalence(
        &gemma,
        Start::Reasoning,
        &schemas,
        "After tool response.<channel|>Final reply.",
    );

    // 3. Flint (`ThinkTag { open_in_gen_prompt: false }` + `FlintArgs`).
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
        ProtocolKind::Flint,
    )
    .unwrap();
    let flint_sample = concat!(
        "<think>Flint plan 日本</think>Step 1.",
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>lib.rs</arg_value>",
        "<arg_key>code_id</arg_key><arg_value>99</arg_value></tool_call>",
        "Tail </thi",
    );
    assert_streaming_equivalence(&flint, Start::Content, &schemas, flint_sample);

    // 4. Inkling (`InklingSections` + `CallGrammar::None`).
    let inkling_tokens = [
        ("<|content_text|>", true),
        ("<|content_thinking|>", true),
        ("<|end_message|>", true),
        ("<|message_system|>", true),
        ("<|message_user|>", true),
        ("<|message_model|>", true),
        ("<|end_of_turn|>", true),
    ];
    let inkling = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|end_of_turn|>",
        ),
        None,
        Vec::new(),
        ProtocolKind::Inkling { default_off: false },
    )
    .unwrap();
    let inkling_sample = concat!(
        "<|content_thinking|>First thought 🔥.<|end_message|>",
        "<|content_text|>Visible answer <tool_call> literal.<|end_message|>",
    );
    assert_streaming_equivalence(&inkling, Start::Content, &schemas, inkling_sample);
}

#[test]
fn gemma4_template_rendered_calls_round_trip_and_reject_malformed_bodies() {
    let mut tmpl = ChatTemplate::for_protocol(GEMMA4_TEMPLATE, ProtocolKind::Gemma4).unwrap();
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
    // Default (`think_replay == false`): resent reasoning stays stripped while calls round-trip.
    let default_rendered = tmpl
        .render(&messages, &streaming_test_tools(), Thinking::On)
        .unwrap();
    assert!(!default_rendered.contains("Need write_file then query."));

    // With replay enabled (`force_flags_on`): both `<|channel>thought` reasoning and `call:` tool
    // calls round-trip back through `ToolCallParser`.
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

    // Malformed Gemma bodies map to explicit ToolCallError variants and never cross-parse Qwen XML.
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
        let bundle = super::gguf::bundle_from_gguf_for(Path::new(&raon_path), ProtocolKind::Raon1)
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
        let mut dec = bundle.chat_decoder();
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
        let bundle = gemma::load_bolt(Path::new(&bolt_path)).expect("bolt GGUF loads");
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
        let mut dec = bundle.chat_decoder();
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
fn inkling_unified_protocol_honors_default_off_and_explicit_thinking() {
    let inkling_tokens = [
        ("<|content_text|>", true),
        ("<|content_thinking|>", true),
        ("<|end_message|>", true),
        ("<|message_system|>", true),
        ("<|message_user|>", true),
        ("<|message_model|>", true),
        ("<|end_of_turn|>", true),
    ];
    let mini = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|end_of_turn|>",
        ),
        None,
        Vec::new(),
        ProtocolKind::Inkling { default_off: false },
    )
    .unwrap();
    let loop_bundle = TokenizerBundle::from_parts_for(
        build_synthetic_parts(
            &inkling_tokens,
            INKLING_SYNTHETIC_TEMPLATE,
            "<|end_of_turn|>",
        ),
        None,
        Vec::new(),
        ProtocolKind::Inkling { default_off: true },
    )
    .unwrap();

    let turns = [msg(Role::User, "Hello Inkling.")];
    // Decision 1A: `inkling2_mini` defaults to 0.9; `inkling2_loop` defaults to 0 (off), while
    // explicit `Thinking::On` and `Thinking::Off` produce identical renders on both backends.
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

    // Tools remain rejected on Inkling experimental text serving with 400 BadRequest.
    let err = loop_bundle
        .render_prompt(&turns, &streaming_test_tools(), Thinking::Default)
        .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
}

#[test]
#[ignore = "requires local checkpoint environment variables"]
fn protocol_real_inkling_loop_and_mini_unification() {
    let Some(dir) = std::env::var_os("INKLING_TOKENIZER_FIXTURE") else {
        return;
    };
    let dir = Path::new(&dir);
    let mini = load_inkling_bundle(dir, false).expect("inkling2_mini publisher bundle");
    let loop_bundle = load_inkling_bundle(dir, true).expect("inkling2_loop publisher bundle");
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

    // Token-by-token section decoding + parsing on `inkling2_loop`.
    let generated = "<|message_model|><|content_thinking|>Base case + step.<|end_message|><|message_model|><|content_text|>A function calling itself.<|end_message|>";
    let ids = loop_bundle.tokenizer().encode(generated).unwrap();
    let mut dec = loop_bundle.chat_decoder();
    let mut parser = ToolCallParser::for_protocol(
        Start::Content,
        ToolSchemas::default(),
        "inkling_",
        loop_bundle.protocol(),
    );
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
}

#[test]
fn validation_matches_advertised_capabilities_one_to_one_and_honors_rollback_flag() {
    let kinds = [
        ProtocolKind::Generic,
        ProtocolKind::Qwen,
        ProtocolKind::QwenFlashNext,
        ProtocolKind::Nemotron35,
        ProtocolKind::Raon1,
        ProtocolKind::Flint,
        ProtocolKind::Gemma4,
        ProtocolKind::Inkling { default_off: false },
        ProtocolKind::Inkling { default_off: true },
    ];
    let efforts = [
        ReasoningEffort::None,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
    ];

    for kind in kinds {
        let proto = ChatProtocol::for_kind(kind);
        let cap = proto.capability();

        // 1. Default (no control requested) is always accepted on every family.
        let mut ctx = serde_json::Map::new();
        proto
            .thinking
            .apply_with_strictness(kind, ThinkingControl::DEFAULT, true, &mut ctx)
            .expect("default always allowed");

        // 2. Binary on/off accepted iff `cap.toggleable` is true.
        for binary in [ThinkingControl::ON, ThinkingControl::OFF] {
            let mut ctx = serde_json::Map::new();
            let res = proto
                .thinking
                .apply_with_strictness(kind, binary, true, &mut ctx);
            assert_eq!(
                res.is_ok(),
                cap.toggleable,
                "{kind:?} toggleable={} vs {binary:?}: {res:?}",
                cap.toggleable
            );
            // Compatibility rollback (`strict = false`) never errors.
            let mut compat_ctx = serde_json::Map::new();
            proto
                .thinking
                .apply_with_strictness(kind, binary, false, &mut compat_ctx)
                .expect("strict=false rollback never rejects binary toggle");
        }

        // 3. Every `ReasoningEffort` accepted iff `cap.efforts.contains(&effort.as_str())`.
        for effort in efforts {
            let control = ThinkingControl::with_effort(effort);
            let mut ctx = serde_json::Map::new();
            let res = proto
                .thinking
                .apply_with_strictness(kind, control, true, &mut ctx);
            let advertised = cap.efforts.contains(&effort.as_str());
            assert_eq!(
                res.is_ok(),
                advertised,
                "{kind:?} effort {effort:?}: advertised={advertised}, res={res:?}"
            );
            let mut compat_ctx = serde_json::Map::new();
            proto
                .thinking
                .apply_with_strictness(kind, control, false, &mut compat_ctx)
                .expect("strict=false rollback never rejects effort");
        }
    }
}

#[test]
fn effort_change_invalidates_warm_cache_and_truncates_kv_lcp_prefix() {
    let flash_template = concat!(
        "{%- if enable_thinking is undefined or enable_thinking is true %}",
        "{%- set eff = reasoning_effort|default('xhigh') %}",
        "<|im_start|>system\neffort={{ eff }}<|im_end|>\n",
        "{%- endif %}",
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is undefined or enable_thinking is true %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{%- endif %}",
    );
    let nemotron_template = concat!(
        "{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}",
        "{%- set medium_effort = medium_effort if medium_effort is defined else False %}",
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}",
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
        ProtocolKind::QwenFlashNext,
    )
    .unwrap();
    let nem_bundle = TokenizerBundle::from_parts_for(
        build_synthetic_parts(&qwen_tokens, nemotron_template, "<|im_end|>"),
        None,
        Vec::new(),
        ProtocolKind::Nemotron35,
    )
    .unwrap();

    let turns = [msg(Role::User, "Solve the recurrence.")];

    // 1. QwenFlashNext: `low` vs `high` invalidates `WarmTurnCache` (`reason="key"`) AND diverges
    // inside the system block so KV PrefixStore LCP cannot reuse across effort changes.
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

    // Unsupported effort (`minimal`) on QwenFlashNext fails immediately even on a warm cache.
    let err = flash_bundle
        .encode_prompt_warm_with_start(
            &mut cache,
            &turns,
            &[],
            ThinkingControl::with_effort(ReasoningEffort::Minimal),
        )
        .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");

    // 2. Nemotron35: `medium` vs `high` invalidates `WarmTurnCache` and diverges at user turn.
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
        let bundle = load_inkling_bundle(Path::new(&dir), true).unwrap();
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
        let bundle = nemotron::load(Path::new(&dir)).unwrap();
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
