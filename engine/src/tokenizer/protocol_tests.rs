//! Protocol validation, frozen token-ID parity, preserved-marker decoding, and `Start` derivation
//! tests for [`super::protocol::ChatProtocol`].

use super::{
    ChatProtocol, ChatTemplate, IncrementalDecoder, PromptMessage, ProtocolKind, Role, Thinking,
    TokenizerBundle, TokenizerParts, ToolCallSpec, ToolSpec, WarmTurnCache, nemotron,
    toolcall::Start,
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

fn build_synthetic_parts(
    extra_tokens: &[(&str, bool)],
    chat_template: &str,
    eos_token: &str,
) -> TokenizerParts {
    let base_vocab = [
        "<unk>", "p", "r", "o", "b", "e", "h", "i", "Ġ", "t", "n", "k", "\n",
    ];
    let mut vocab = serde_json::Map::new();
    for (idx, tok) in base_vocab.iter().enumerate() {
        vocab.insert((*tok).to_string(), json!(idx));
    }
    let mut next_id = base_vocab.len() as u32;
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
    let mut ascii_vocab = vocab;
    for byte in 32_u8..=126_u8 {
        let ch = (byte as char).to_string();
        if !ascii_vocab.contains_key(&ch) {
            ascii_vocab.insert(ch, json!(next_id));
            next_id += 1;
        }
    }
    for extra in ["Ċ", "Ġ", "Ã", "©", "ð", "Ÿ", "”", "¥", "æ", "—", "¥"] {
        if !ascii_vocab.contains_key(extra) {
            ascii_vocab.insert(extra.to_string(), json!(next_id));
            next_id += 1;
        }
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
            "vocab": ascii_vocab,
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
