use super::*;
use crate::family::gemma::gemma4::{config, gguf};
use crate::family::spec::{AttentionKind, GEMMA4_31B_IT};

const CONFIG: &[u8] = include_bytes!("../../../../../testdata/gemma4/google-31b-config.json");

#[test]
fn official_config_matches_the_recipe() {
    config::check_google_31b_config(CONFIG).expect("the pinned Google config");
    let text: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
    let text = &text["text_config"];
    let spec = GEMMA4_31B_IT;
    assert_eq!(
        spec.layers,
        text["num_hidden_layers"].as_u64().unwrap() as u32
    );
    assert_eq!(spec.hidden, text["hidden_size"].as_u64().unwrap() as u32);
    assert_eq!(
        spec.heads_q,
        text["num_attention_heads"].as_u64().unwrap() as u32
    );
    assert_eq!(
        spec.heads_kv,
        text["num_key_value_heads"].as_u64().unwrap() as u32
    );
    assert_eq!(
        spec.global_head_dim,
        text["global_head_dim"].as_u64().unwrap() as u32
    );
    assert_eq!(
        spec.sliding_window,
        text["sliding_window"].as_u64().unwrap() as u32
    );
    assert_eq!(spec.feed_forward.unwrap().intermediate, 21_504);
    assert_eq!(spec.layers_attention[5], AttentionKind::Full);
    assert_eq!(spec.layers_attention[59], AttentionKind::Full);
    assert_eq!(
        spec.layers_attention
            .iter()
            .filter(|&&k| k == AttentionKind::Full)
            .count(),
        10
    );
    assert_eq!(
        spec.global_heads_kv,
        text["num_global_key_value_heads"].as_u64().unwrap() as u32
    );
}

#[test]
fn rejects_a_changed_google_31b_config_by_field() {
    for (field, altered) in [
        ("hidden_size", serde_json::json!(3840)),
        ("num_hidden_layers", 48.into()),
        ("num_global_key_value_heads", 1.into()),
        ("num_key_value_heads", 8.into()),
        ("attention_k_eq_v", false.into()),
        ("hidden_activation", "silu".into()),
        ("sliding_window", 512.into()),
    ] {
        let mut root: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
        root["text_config"][field] = altered;
        let error =
            config::check_google_31b_config(&serde_json::to_vec(&root).unwrap()).unwrap_err();
        assert!(format!("{error:?}").contains(field), "{field}: {error:?}");
    }
}

fn google_31b_kvs(exclude: &[&str]) -> Vec<Kv> {
    let heads: Vec<i32> = (0..60)
        .map(|layer| if layer % 6 == 5 { 4 } else { 16 })
        .collect();
    let pattern: Vec<bool> = (0..60).map(|layer| layer % 6 != 5).collect();
    let kvs = vec![
        kv_string("general.architecture", "gemma4"),
        kv_u32("gemma4.block_count", 60),
        kv_u32("gemma4.context_length", 262_144),
        kv_u32("gemma4.embedding_length", 5376),
        kv_u32("gemma4.feed_forward_length", 21_504),
        kv_u32("gemma4.attention.head_count", 32),
        kv_u32("gemma4.attention.key_length", 512),
        kv_u32("gemma4.attention.key_length_swa", 256),
        kv_u32("gemma4.attention.value_length", 512),
        kv_u32("gemma4.attention.value_length_swa", 256),
        kv_u32("gemma4.attention.sliding_window", 1024),
        kv_u32("gemma4.attention.shared_kv_layers", 0),
        kv_u32("gemma4.embedding_length_per_layer_input", 0),
        kv_u32("gemma4.rope.dimension_count", 512),
        kv_u32("gemma4.rope.dimension_count_swa", 256),
        kv_f32("gemma4.rope.freq_base", 1_000_000.0),
        kv_f32("gemma4.rope.freq_base_swa", 10_000.0),
        kv_f32("gemma4.final_logit_softcapping", 30.0),
        kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
        kv_bool("tokenizer.ggml.add_bos_token", true),
        kv_i32_array("gemma4.attention.head_count_kv", &heads),
        kv_bool_array("gemma4.attention.sliding_window_pattern", &pattern),
    ];
    kvs.into_iter()
        .filter(|kv| !exclude.contains(&kv.key.as_str()))
        .collect()
}

#[test]
#[ignore = "requires a local Google Gemma 4 31B GGUF"]
fn pinned_google_gguf_has_the_checked_text_inventory() {
    let path = std::env::var_os("FIFI_GEMMA4_31B_GGUF").expect("set FIFI_GEMMA4_31B_GGUF");
    let weights = gguf::open_google_31b_weights(std::path::Path::new(&path)).unwrap();
    assert_eq!(weights.header().tensors().len(), 833);
}

fn checked(
    kvs: &[Kv],
    tensors: &[(String, crate::weights::GgufType, Vec<u64>)],
) -> Result<(), crate::EngError> {
    let dir = tempfile::tempdir().expect("scratch GGUF");
    let path = dir.path().join("gemma-4-31b.gguf");
    write_bolt_gguf(kvs, tensors, &path);
    gguf::open_google_31b_weights(&path).map(|_| ())
}

#[test]
fn official_31b_gguf_layout_is_strict_and_disjoint_from_bolt() {
    let tensors: Vec<_> = gguf::google_31b_inventory()
        .into_iter()
        .map(|item| (item.name, item.ty.fixture(), item.dims))
        .collect();
    assert_eq!(tensors.len(), 833);
    checked(&google_31b_kvs(&[]), &tensors).expect("Google 31B header and inventory");
    expect_rejection(
        checked(&google_31b_kvs(&["gemma4.attention.head_count"]), &tensors),
        "gemma4.attention.head_count",
    );
    let mut altered = tensors;
    altered.retain(|(name, _, _)| name != "blk.59.attn_q.weight");
    expect_rejection(
        checked(&google_31b_kvs(&[]), &altered),
        "missing tensor blk.59.attn_q.weight",
    );
    let mut heads = (0..60)
        .map(|layer| if layer % 6 == 5 { 4 } else { 16 })
        .collect::<Vec<_>>();
    heads[5] = 16;
    let kvs: Vec<Kv> = google_31b_kvs(&["gemma4.attention.head_count_kv"])
        .into_iter()
        .chain([kv_i32_array("gemma4.attention.head_count_kv", &heads)])
        .collect();
    expect_rejection(
        checked(
            &kvs,
            &gguf::google_31b_inventory()
                .into_iter()
                .map(|item| (item.name, item.ty.fixture(), item.dims))
                .collect::<Vec<_>>(),
        ),
        "head_count_kv is 16 at layer 5",
    );
}
