//! Inkling 2 Mini Metal selection, format and working-set policy tests.

use crate::EngError;
use crate::family::inkling::inkling2_mini::metal_serve::{
    InklingMetalKvFormat, check_inkling2_mini_metal_backend_with,
    inkling2_mini_metal_working_set_estimate_for, is_qualified_inkling2_mini_safetensors,
    resolve_inkling_metal_disk_tier_default, resolve_inkling_metal_global_kv_format,
    resolve_inkling2_mini_metal_prefix_reuse, resolve_inkling2_mini_metal_selection,
};
use crate::family::step::metal_profile::MetalSelection;
use crate::family::step::metal_serve::check_metal_working_set_admission;

#[test]
fn inkling_metal_backend_gate_refuses_a_non_metal_build() {
    assert!(check_inkling2_mini_metal_backend_with(false).is_err());
    assert!(check_inkling2_mini_metal_backend_with(true).is_ok());
}

#[test]
fn inkling_metal_default_selection_policy_and_rollback() {
    let m4_max = Some(("Apple M4 Max", 31usize << 30));
    let m4_max_28g = Some(("Apple M4 Max", 28usize << 30));
    let m4_max_low_mem = Some(("Apple M4 Max", 27usize << 30));
    let m4_pro = Some(("Apple M4 Pro", 36usize << 30));
    let m4_mini = Some(("Apple M4", 16usize << 30));
    let m3_max = Some(("Apple M3 Max", 36usize << 30));

    // 1. Qualified safetensors + M4 Max >= 28 GiB + context <= 262,144 -> default-on when unset/empty.
    for (label, flag, ctx, dev) in [
        ("unset 1K M4 Max 31G", None, 1_024, m4_max),
        ("empty 32K M4 Max 31G", Some(""), 32_768, m4_max),
        ("unset 64K M4 Max 31G", None, 65_536, m4_max),
        ("unset 128K M4 Max 31G", None, 131_072, m4_max),
        ("unset 256K M4 Max 31G", None, 262_144, m4_max),
        ("unset 256K M4 Max 28G", None, 262_144, m4_max_28g),
    ] {
        let sel = resolve_inkling2_mini_metal_selection(true, flag, true, ctx, dev).expect(label);
        assert_eq!(
            sel,
            MetalSelection::QualifiedProfileDefault("M4 Max"),
            "{label}"
        );
        assert!(sel.use_metal(), "{label}");
    }

    // 2. Explicit FIFI_INKLING2_MINI_METAL=0 rolls back to MLX on all profiles and builds.
    for (native, ctx, dev) in [
        (true, 262_144, m4_max),
        (true, 32_768, m4_max),
        (true, 1_024, m4_max),
        (false, 32_768, None),
    ] {
        let sel = resolve_inkling2_mini_metal_selection(native, Some("0"), true, ctx, dev)
            .expect("rollback");
        assert_eq!(sel, MetalSelection::ExplicitRollback);
        assert!(!sel.use_metal());
    }

    // 3. Explicit FIFI_INKLING2_MINI_METAL=1 opts in on supported native-metal builds (incl. >256K / other SKUs),
    //    and refuses when native-metal is not compiled.
    assert_eq!(
        resolve_inkling2_mini_metal_selection(true, Some("1"), true, 524_288, m4_max)
            .expect("opt-in 512K"),
        MetalSelection::ExplicitOptIn
    );
    assert_eq!(
        resolve_inkling2_mini_metal_selection(true, Some("1"), true, 65_536, m4_mini)
            .expect("opt-in 64K non-M4-Max"),
        MetalSelection::ExplicitOptIn
    );
    assert_eq!(
        resolve_inkling2_mini_metal_selection(true, Some("1"), false, 32_768, m3_max)
            .expect("opt-in explicit"),
        MetalSelection::ExplicitOptIn
    );
    assert!(resolve_inkling2_mini_metal_selection(false, Some("1"), true, 32_768, None).is_err());

    // 4. Invalid env flag is rejected.
    assert!(
        resolve_inkling2_mini_metal_selection(true, Some("yes"), true, 32_768, m4_max).is_err()
    );

    // 5. Guardrails: non-Metal build, context > 262,144, unsupported format/geometry,
    //    working set < 28 GiB, non-M4-Max SKU, or missing device retain existing MLX default.
    for (label, native, qualified_sf, ctx, dev) in [
        ("non-metal build", false, true, 32_768, m4_max),
        ("context 262,145", true, true, 262_145, m4_max),
        ("context 524,288", true, true, 524_288, m4_max),
        (
            "unsupported format or geometry",
            true,
            false,
            32_768,
            m4_max,
        ),
        ("M4 Max < 28 GiB", true, true, 32_768, m4_max_low_mem),
        ("M4 Pro 36 GiB", true, true, 32_768, m4_pro),
        ("M4 16 GiB", true, true, 32_768, m4_mini),
        ("M3 Max 36 GiB", true, true, 32_768, m3_max),
        ("Metal device unavailable", true, true, 32_768, None),
    ] {
        let sel = resolve_inkling2_mini_metal_selection(native, None, qualified_sf, ctx, dev)
            .expect(label);
        assert!(
            matches!(sel, MetalSelection::Unavailable(_)),
            "expected Unavailable for {label}, got {sel:?}"
        );
        assert!(!sel.use_metal(), "{label}");
    }
}

#[test]
fn inkling_metal_format_and_geometry_qualification_check() {
    let base = std::env::temp_dir().join(format!(
        "fifi_inkling_qual_fmt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let valid_cfg = serde_json::json!({
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "sliding_window_size": 1024,
            "sconv_kernel_size": 4,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1152,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "is_varloop": false
            }
        }
    });

    // Qualified safetensors directory passes.
    let ok_dir = base.join("valid_sf");
    std::fs::create_dir_all(&ok_dir).expect("mkdir valid_sf");
    std::fs::write(ok_dir.join("config.json"), valid_cfg.to_string()).expect("write cfg");
    std::fs::write(ok_dir.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
    assert!(is_qualified_inkling2_mini_safetensors(&ok_dir));

    // Direct GGUF file is rejected.
    let gguf_file = base.join("inkling.gguf");
    std::fs::write(&gguf_file, b"GGUF").expect("write gguf");
    assert!(!is_qualified_inkling2_mini_safetensors(&gguf_file));

    // Directory containing a GGUF file is rejected even with valid config.json + shard.
    let gguf_dir = base.join("gguf_dir");
    std::fs::create_dir_all(&gguf_dir).expect("mkdir gguf_dir");
    std::fs::write(gguf_dir.join("config.json"), valid_cfg.to_string()).expect("write cfg");
    std::fs::write(gguf_dir.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
    std::fs::write(gguf_dir.join("model.gguf"), b"GGUF").expect("write gguf");
    assert!(!is_qualified_inkling2_mini_safetensors(&gguf_dir));

    // Missing safetensors shard is rejected.
    let no_shard = base.join("no_shard");
    std::fs::create_dir_all(&no_shard).expect("mkdir no_shard");
    std::fs::write(no_shard.join("config.json"), valid_cfg.to_string()).expect("write cfg");
    assert!(!is_qualified_inkling2_mini_safetensors(&no_shard));

    // Unsupported geometry (head_dim != 128) is rejected.
    let bad_hd = base.join("bad_head_dim");
    std::fs::create_dir_all(&bad_hd).expect("mkdir bad_hd");
    let mut cfg_bad_hd = valid_cfg.clone();
    cfg_bad_hd["text_config"]["head_dim"] = serde_json::json!(64);
    std::fs::write(bad_hd.join("config.json"), cfg_bad_hd.to_string()).expect("write cfg");
    std::fs::write(bad_hd.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
    assert!(!is_qualified_inkling2_mini_safetensors(&bad_hd));

    // Variable-loop architecture (is_varloop = true) is rejected.
    let varloop = base.join("varloop");
    std::fs::create_dir_all(&varloop).expect("mkdir varloop");
    let mut cfg_varloop = valid_cfg.clone();
    cfg_varloop["text_config"]["loop_config"]["is_varloop"] = serde_json::json!(true);
    std::fs::write(varloop.join("config.json"), cfg_varloop.to_string()).expect("write cfg");
    std::fs::write(varloop.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
    assert!(!is_qualified_inkling2_mini_safetensors(&varloop));

    // Wrong model_type is rejected.
    let wrong_type = base.join("wrong_type");
    std::fs::create_dir_all(&wrong_type).expect("mkdir wrong_type");
    let mut cfg_wrong = valid_cfg;
    cfg_wrong["model_type"] = serde_json::json!("qwen35moe");
    std::fs::write(wrong_type.join("config.json"), cfg_wrong.to_string()).expect("write cfg");
    std::fs::write(wrong_type.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
    assert!(!is_qualified_inkling2_mini_safetensors(&wrong_type));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn inkling_metal_kv_format_selection_and_working_set_math() {
    let m4_max_31gib = 31usize << 30;
    let weights = 19_562_897_408usize; // ~18.22 GiB safetensors shard

    // Unset/empty/f16/fp16 stay F16 during qualification.
    for raw in [None, Some(""), Some("f16"), Some("FP16")] {
        assert_eq!(
            resolve_inkling_metal_global_kv_format(raw, 262_144, weights, m4_max_31gib)
                .expect("f16"),
            InklingMetalKvFormat::F16
        );
    }
    // Explicit int8/q8 opts into Int8 global KV.
    for raw in [Some("int8"), Some("Q8")] {
        assert_eq!(
            resolve_inkling_metal_global_kv_format(raw, 65_536, weights, m4_max_31gib)
                .expect("int8"),
            InklingMetalKvFormat::Int8
        );
    }
    // Invalid values fail closed.
    assert!(
        resolve_inkling_metal_global_kv_format(Some("fp8"), 65_536, weights, m4_max_31gib).is_err()
    );

    // `auto` selects F16 through 256K on 31 GiB working set, and steps down to Int8 at 512K.
    assert_eq!(
        resolve_inkling_metal_global_kv_format(Some("auto"), 262_144, weights, m4_max_31gib)
            .expect("auto 256K"),
        InklingMetalKvFormat::F16
    );
    assert_eq!(
        resolve_inkling_metal_global_kv_format(Some("auto"), 524_288, weights, m4_max_31gib)
            .expect("auto 512K"),
        InklingMetalKvFormat::Int8
    );

    // Admission math: 64K/128K/256K F16 fit in 31 GiB; 512K F16 is refused; 512K Int8 fits.
    for ctx in [65_536u32, 131_072, 262_144] {
        let (kv, scratch) =
            inkling2_mini_metal_working_set_estimate_for(ctx, InklingMetalKvFormat::F16);
        check_metal_working_set_admission(
            "inkling2_mini",
            weights,
            kv,
            scratch,
            ctx as usize,
            m4_max_31gib,
        )
        .unwrap_or_else(|e| panic!("F16 ctx={ctx} should fit in 31 GiB: {e:?}"));
    }
    let (kv_512k_f16, scratch) =
        inkling2_mini_metal_working_set_estimate_for(524_288, InklingMetalKvFormat::F16);
    assert!(
        check_metal_working_set_admission(
            "inkling2_mini",
            weights,
            kv_512k_f16,
            scratch,
            524_288,
            m4_max_31gib,
        )
        .is_err(),
        "512K F16 must exceed 31 GiB working set"
    );
    let (kv_512k_int8, scratch_int8) =
        inkling2_mini_metal_working_set_estimate_for(524_288, InklingMetalKvFormat::Int8);
    // 40 * 1024 * 4096 (160 MiB) + 8 * 524288 * 2176 (8.50 GiB)
    assert_eq!(kv_512k_int8, 40 * 1024 * 4096 + 8 * 524_288 * (8 * 136 * 2));
    check_metal_working_set_admission(
        "inkling2_mini",
        weights,
        kv_512k_int8,
        scratch_int8,
        524_288,
        m4_max_31gib,
    )
    .expect("512K Int8 must fit within 31 GiB working set");
}

#[test]
fn inkling_metal_working_set_admission_on_m4_max() {
    // Verify Inkling KV ring sizing matches 40 local (capped at 1024) + 8 global F16 visits.
    let (kv_4k, scratch) =
        inkling2_mini_metal_working_set_estimate_for(4_096, InklingMetalKvFormat::F16);
    let (kv_32k, _) =
        inkling2_mini_metal_working_set_estimate_for(32_768, InklingMetalKvFormat::F16);
    assert_eq!(kv_4k, 288usize << 20);
    assert_eq!(kv_32k, 1_184usize << 20);
    assert_eq!(kv_32k - kv_4k, 896usize << 20);

    let shard_bytes = 19_520_000_000usize; // ~18.18 GiB safetensors shard
    let m4_max_ws = 31usize << 30;
    let mac_16g_ws = 12usize << 30;

    // 4K, 32K, and 256K fit within M4 Max 31 GiB working set; 512K and 16 GiB Mac refuse cleanly.
    check_metal_working_set_admission(
        "inkling2_mini",
        shard_bytes,
        kv_4k,
        scratch,
        4_096,
        m4_max_ws,
    )
    .expect("4K fits M4 Max");
    check_metal_working_set_admission(
        "inkling2_mini",
        shard_bytes,
        kv_32k,
        scratch,
        32_768,
        m4_max_ws,
    )
    .expect("32K fits M4 Max");
    let (kv_256k, _) =
        inkling2_mini_metal_working_set_estimate_for(262_144, InklingMetalKvFormat::F16);
    check_metal_working_set_admission(
        "inkling2_mini",
        shard_bytes,
        kv_256k,
        scratch,
        262_144,
        m4_max_ws,
    )
    .expect("256K fits M4 Max");

    let (kv_512k, _) =
        inkling2_mini_metal_working_set_estimate_for(524_288, InklingMetalKvFormat::F16);
    let err_512k = check_metal_working_set_admission(
        "inkling2_mini",
        shard_bytes,
        kv_512k,
        scratch,
        524_288,
        m4_max_ws,
    )
    .expect_err("512K exceeds M4 Max 31 GiB working set");
    assert!(
        matches!(err_512k, EngError::MemoryPlan(_)),
        "expected MemoryPlan, got {err_512k:?}"
    );

    let err_16g = check_metal_working_set_admission(
        "inkling2_mini",
        shard_bytes,
        kv_4k,
        scratch,
        4_096,
        mac_16g_ws,
    )
    .expect_err("4K exceeds 16 GiB Mac working set");
    assert!(
        matches!(err_16g, EngError::MemoryPlan(_)),
        "expected MemoryPlan, got {err_16g:?}"
    );
}

#[test]
fn inkling_metal_prefix_reuse_policy_table() {
    let m4_max = Some(("Apple M4 Max", 31usize << 30));
    let m4_max_small = Some(("Apple M4 Max", 24usize << 30));
    let m3_max = Some(("Apple M3 Max", 36usize << 30));

    // Qualified M4 Max + <= 256K + env unset/empty -> default-ON when prefix_reuse: true.
    assert!(
        resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, m4_max).unwrap(),
        "qualified M4 Max <= 32K defaults ON"
    );
    assert!(
        resolve_inkling2_mini_metal_prefix_reuse(true, None, 262_144, m4_max).unwrap(),
        "qualified M4 Max <= 256K defaults ON"
    );
    assert!(
        resolve_inkling2_mini_metal_prefix_reuse(true, Some(""), 4_096, m4_max).unwrap(),
        "empty env treated as unset -> default-ON inside qualified envelope"
    );

    // Explicit rollback (env=0) disables even inside qualified envelope.
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(true, Some("0"), 262_144, m4_max).unwrap(),
        "FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0 must disable"
    );

    // Explicit opt-in (env=1) enables whenever Metal is selected (including > 256K or other SKUs).
    assert!(
        resolve_inkling2_mini_metal_prefix_reuse(true, Some("1"), 524_288, m4_max).unwrap(),
        "env=1 opts in above 256K"
    );
    assert!(
        resolve_inkling2_mini_metal_prefix_reuse(true, Some("1"), 32_768, m3_max).unwrap(),
        "env=1 opts in on non-M4-Max SKU"
    );

    // Outside qualified envelope (context > 256K, < 28 GiB working set, or other SKU) + unset -> disabled.
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(true, None, 262_145, m4_max).unwrap(),
        "above 256K context stays opt-in when env unset"
    );
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, m4_max_small).unwrap(),
        "working set < 28 GiB stays opt-in when env unset"
    );
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, m3_max).unwrap(),
        "non-M4-Max SKU stays opt-in when env unset"
    );
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, None).unwrap(),
        "missing Metal profile stays opt-in when env unset"
    );

    // Non-Metal backend (e.g., MLX fallback or non-Metal build) -> always disabled.
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(false, None, 32_768, m4_max).unwrap(),
        "non-Metal backend must not enable Metal prefix reuse"
    );
    assert!(
        !resolve_inkling2_mini_metal_prefix_reuse(false, Some("1"), 32_768, m4_max).unwrap(),
        "non-Metal backend stays disabled even with env=1"
    );

    // Invalid env value fails cleanly with BadRequest.
    let err = resolve_inkling2_mini_metal_prefix_reuse(true, Some("yes"), 32_768, m4_max)
        .expect_err("invalid env value must fail");
    assert!(
        matches!(err, EngError::BadRequest(ref msg) if msg.contains("FIFI_INKLING2_MINI_METAL_PREFIX_REUSE")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn inkling_metal_disk_tier_default_promotes_qualified_m4_max_f16_through_256k() {
    let m4_max = Some(("Apple M4 Max", 31usize << 30));
    let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));
    let m3_max = Some(("Apple M3 Max", 36usize << 30));

    // Qualified M4 Max (>= 28 GiB) + F16 + context <= 256K -> automatic default-on.
    assert!(resolve_inkling_metal_disk_tier_default(
        32_768,
        InklingMetalKvFormat::F16,
        m4_max
    ));
    assert!(resolve_inkling_metal_disk_tier_default(
        65_536,
        InklingMetalKvFormat::F16,
        m4_max
    ));
    assert!(resolve_inkling_metal_disk_tier_default(
        262_144,
        InklingMetalKvFormat::F16,
        m4_max
    ));

    // Int8 global KV, >256K context, low working set, and other SKUs remain explicit opt-in.
    assert!(!resolve_inkling_metal_disk_tier_default(
        65_536,
        InklingMetalKvFormat::Int8,
        m4_max
    ));
    assert!(!resolve_inkling_metal_disk_tier_default(
        524_288,
        InklingMetalKvFormat::Int8,
        m4_max
    ));
    assert!(!resolve_inkling_metal_disk_tier_default(
        262_145,
        InklingMetalKvFormat::F16,
        m4_max
    ));
    assert!(!resolve_inkling_metal_disk_tier_default(
        65_536,
        InklingMetalKvFormat::F16,
        m4_max_low_mem
    ));
    assert!(!resolve_inkling_metal_disk_tier_default(
        65_536,
        InklingMetalKvFormat::F16,
        m3_max
    ));
    assert!(!resolve_inkling_metal_disk_tier_default(
        65_536,
        InklingMetalKvFormat::F16,
        None
    ));
}
