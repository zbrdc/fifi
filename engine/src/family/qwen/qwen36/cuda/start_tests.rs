//! Unit tests of the CUDA serve start: the semantics of the one-engine guard, the ignored-key
//! start lines, the GGUF identity and the session and reserve sizing. The text pins live in
//! `start_pins.rs`; the health pins and the ignored device test live in
//! `start_health_tests.rs`.

use super::dims::{KvMode, StepDims};
use super::pinned::ROTARY_DIM;
use super::start::{
    BuildGuard, CUDA_ENGINE_BUILT, GGUF_BYTES, GGUF_NAME, allow_unpinned_wanted, already_built,
    check_gguf_identity, check_sha256, check_tiered_start, context_tokens, file_sha256,
    ignored_mlx_line, kv_cache_bytes, kv_mode_of, load_options, open_gguf, pinned_gguf,
    select_gguf, select_gguf_noted, serve_kv_mode, sha256_wanted, step_options, tiered_plan_of,
};
use crate::EngError;
use crate::family::QWEN3_6_35B_A3B;
use crate::family::decode_step::state_layout::KvPool;
use crate::family::gguf_model::Inventory;
use crate::family::project::cuda::WeightLayout;
use crate::family::qwen::qwen36::host::HostShape;
use crate::family::qwen::qwen36::settings::{
    Backend, KvDtype, Q36Env, Q36Options, Q36Settings, kv_dtype_name,
};
use std::path::Path;
use std::sync::{Mutex, atomic::Ordering};

/// The guard tests share the process-wide flag: one lock, the flag down at each end.
static GUARD_LOCK: Mutex<()> = Mutex::new(());

fn reset() {
    CUDA_ENGINE_BUILT.store(false, Ordering::Release);
}

fn refusal(result: Result<BuildGuard, EngError>) -> String {
    match result {
        Err(EngError::BadRequest(text)) => text,
        Err(other) => panic!("expected BadRequest, got {other:?}"),
        Ok(_) => panic!("expected the documented refusal, got Ok"),
    }
}

#[test]
fn the_second_cuda_build_is_refused_with_the_documented_text() {
    let _lock = GUARD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    reset();
    let first = BuildGuard::acquire().expect("the first build takes the flag");
    // The refusal is the documented text, pinned as a LITERAL — comparing `already_built()`
    // with itself cannot fail.
    let want = "engine config: the CUDA Q36 backend builds one engine per process: its \
                weights are leaked for the process lifetime and an in-process restart would \
                leak 20 GB again; configure a single qwen3_6_35b_a3b entry and restart the \
                process to reload";
    assert_eq!(already_built(), EngError::BadRequest(want.to_string()));
    assert_eq!(refusal(BuildGuard::acquire()), want);
    drop(first);
    assert!(
        BuildGuard::acquire().is_ok(),
        "an uncommitted drop must release"
    );
    reset();
}

#[test]
fn a_build_that_failed_before_the_leak_releases_the_guard() {
    let _lock = GUARD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    reset();
    {
        // A failure before the first leak drops the guard uncommitted on the way out.
        let _guard = BuildGuard::acquire().expect("the flag is down");
    }
    assert!(
        !CUDA_ENGINE_BUILT.load(Ordering::Acquire),
        "the flag stayed up"
    );
    assert!(BuildGuard::acquire().is_ok(), "the retry was refused");
    reset();
}

#[test]
fn a_failure_after_the_leak_keeps_the_guard_committed() {
    let _lock = GUARD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    reset();
    {
        let mut guard = BuildGuard::acquire().expect("the flag is down");
        guard.commit();
        // The leaks happened: a later step error unwinds `make` and drops the guard
        // COMMITTED.
    }
    assert!(
        CUDA_ENGINE_BUILT.load(Ordering::Acquire),
        "the flag was released"
    );
    assert!(refusal(BuildGuard::acquire()).contains("one engine per process"));
    reset();
}

#[test]
fn ignored_mlx_keys_produce_a_start_line() {
    let options = Q36Options {
        cache_limit_bytes: Some(64),
        session_cap_bytes: Some(1),
        prefill_chunk: Some(8),
        ..Q36Options::default()
    };
    let got = Q36Settings::new(
        Path::new("/m"),
        Path::new("/t"),
        Some(&options),
        &Q36Env::default(),
        Backend::Cuda,
    )
    .unwrap();
    assert_eq!(
        got.ignored_mlx_keys,
        ["cache_limit_bytes", "session_cap_bytes", "prefill_chunk"]
    );
    for (key, line) in [
        (
            "cache_limit_bytes",
            "q36 cuda: cache_limit_bytes is an MLX allocator key and is ignored",
        ),
        (
            "session_cap_bytes",
            "q36 cuda: session_cap_bytes is an MLX session key and is ignored",
        ),
        (
            "prefill_chunk",
            "q36 cuda: prefill_chunk is an MLX chunked-prefill key and is ignored",
        ),
        (
            "prefix_store_entries",
            "q36 cuda: prefix_store_entries is an MLX prefix-store key and is ignored",
        ),
    ] {
        assert_eq!(ignored_mlx_line(key), line);
    }
    // The settings record only the four names; a foreign name still has its line (the pure
    // function is total).
    assert_eq!(
        ignored_mlx_line("capture"),
        "q36 cuda: an unknown key of the object is ignored"
    );
}

#[test]
fn the_gguf_identity_is_checked_by_name_and_size() {
    let dir = tempfile::tempdir().expect("temp dir");
    let gguf = pinned_gguf(dir.path());
    assert_eq!(
        gguf.file_name().expect("name"),
        GGUF_NAME,
        "the name is pinned"
    );
    let text = |result: Result<(), EngError>| match result {
        Err(EngError::Checkpoint(message)) => message,
        other => panic!("expected Checkpoint, got {other:?}"),
    };
    let missing = text(check_gguf_identity(&gguf, false, true));
    assert!(
        missing.contains("is missing") && missing.contains(GGUF_NAME),
        "{missing}"
    );
    // A size off by one, then the pinned size: only the metadata is read (a sparse file, no
    // 20 GB written). The off-size file is served, not refused.
    let file = std::fs::File::create(&gguf).expect("create");
    file.set_len(GGUF_BYTES - 1).expect("truncate");
    assert!(
        check_gguf_identity(&gguf, false, true).is_ok(),
        "another size under the pinned name is served with a warning line"
    );
    file.set_len(GGUF_BYTES).expect("sparse to the pinned size");
    assert!(
        check_gguf_identity(&gguf, false, true).is_ok(),
        "metadata admits the size"
    );
    for (raw, want) in [(None, false), (Some("0"), false), (Some("1"), true)] {
        assert_eq!(sha256_wanted(raw), Ok(want));
    }
    // Every other spelling is a typed refusal naming the variable: only `1` turns the check
    // on, `0` and unset leave it off, and `true`/`yes`/`` cannot promise an unchecked check.
    for raw in ["yes", "true", ""] {
        let text = match sha256_wanted(Some(raw)) {
            Err(EngError::BadRequest(text)) => text,
            other => panic!("raw {raw:?} was accepted: {other:?}"),
        };
        assert!(
            text.contains("Q36_VERIFY_GGUF_SHA256 must be 0 or 1"),
            "{text}"
        );
    }
}

#[test]
fn the_unpinned_admission_selects_one_file_and_leaves_the_open_as_the_gate() {
    // The switch: unset or `1` on, `0` off, every other spelling a typed refusal naming the
    // variable — the same promise shape as the SHA-256 toggle.
    for (raw, want) in [(None, true), (Some("0"), false), (Some("1"), true)] {
        assert_eq!(allow_unpinned_wanted(raw), Ok(want));
    }
    for raw in ["yes", "true", ""] {
        let text = match allow_unpinned_wanted(Some(raw)) {
            Err(EngError::BadRequest(text)) => text,
            other => panic!("raw {raw:?} was accepted: {other:?}"),
        };
        assert!(
            text.contains("Q36_ALLOW_UNPINNED_GGUF must be 0 or 1"),
            "{text}"
        );
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let text = |result: Result<(std::path::PathBuf, bool), EngError>| match result {
        Err(EngError::Checkpoint(message)) => message,
        other => panic!("expected Checkpoint, got {other:?}"),
    };
    // Off, no pinned file: the refusal names the pinned identity and the switch.
    let off = text(select_gguf(dir.path(), false));
    assert!(
        off.contains(GGUF_NAME) && off.contains("Q36_ALLOW_UNPINNED_GGUF"),
        "{off}"
    );
    // On, empty directory: nothing to serve.
    let empty = text(select_gguf(dir.path(), true));
    assert!(empty.contains("no .gguf weights file"), "{empty}");
    // On, one foreign file: admitted, and it is not the pinned identity.
    let foreign = dir.path().join("Qwen3.6-35B-A3B-Q5_K_M.gguf");
    std::fs::write(&foreign, b"").expect("write");
    let (path, pinned) = select_gguf(dir.path(), true).expect("single file serves");
    assert_eq!(path, foreign);
    assert!(!pinned);
    // The pinned file wins whenever it is present, switch or not.
    let pinned_path = dir.path().join(GGUF_NAME);
    std::fs::write(&pinned_path, b"").expect("write");
    for allow in [false, true] {
        let (path, pinned) = select_gguf(dir.path(), allow).expect("pinned file wins");
        assert_eq!(path, pinned_path);
        assert!(pinned);
    }
    // Two candidates: the larger file, the higher precision, is served and the note names both.
    std::fs::remove_file(&pinned_path).expect("remove");
    let second = dir.path().join("Qwen3.6-35B-A3B-Q8_0.gguf");
    std::fs::write(&second, b"larger").expect("write");
    let (path, pinned, note) = select_gguf_noted(dir.path(), true).expect("ranked choice");
    assert_eq!(path, second);
    assert!(!pinned);
    let note = note.expect("a choice is noted");
    assert!(note.contains("Q8_0") && note.contains("Q5_K_M"), "{note}");
    // A path to one file serves that file, in any directory.
    let (path, pinned, note) = select_gguf_noted(&foreign, true).expect("a file path");
    assert_eq!((path, pinned, note), (foreign.clone(), false, None));
    std::fs::remove_file(&second).expect("remove");
    // An unpinned file has no pinned size or digest: the identity check passes it through, and
    // the strict open is the gate — the admission ends at the GGUF parser (prefix `gguf:`),
    // not at the pinned-identity refusal.
    assert!(check_gguf_identity(&foreign, true, false).is_ok());
    let text = match open_gguf(dir.path(), false, true, None) {
        Err(EngError::Checkpoint(message)) => message,
        other => panic!("expected the open to refuse, got {other:?}"),
    };
    assert!(text.starts_with("gguf"), "{text}");
}

#[test]
fn an_explicit_content_pin_checks_unpinned_files_before_model_open() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("alternate.gguf");
    let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    std::fs::write(&path, b"abc").unwrap();
    let checkpoint = |result: Result<_, EngError>| match result {
        Err(EngError::Checkpoint(message)) => message,
        other => panic!("expected Checkpoint, got {other:?}"),
    };
    for verify in [false, true] {
        let matched = checkpoint(open_gguf(dir.path(), verify, true, Some(digest)));
        assert!(
            matched.starts_with("gguf"),
            "a matching pin reaches the parser: {matched}"
        );
    }
    std::fs::write(&path, b"abd").unwrap();
    for verify in [false, true] {
        let changed = checkpoint(open_gguf(dir.path(), verify, true, Some(digest)));
        assert!(
            changed.contains("sha256") && changed.contains(digest),
            "{changed}"
        );
        assert!(changed.contains("does not match"), "{changed}");
    }
    let admission = checkpoint(open_gguf(dir.path(), false, false, Some(digest)));
    assert!(admission.contains("Q36_ALLOW_UNPINNED_GGUF"), "{admission}");
    std::fs::write(dir.path().join(GGUF_NAME), b"abc").unwrap();
    // A pinned name with another size is served with a warning; the content pin still holds.
    let size = checkpoint(open_gguf(dir.path(), false, true, Some(digest)));
    assert!(
        size.starts_with("gguf"),
        "the size alone does not refuse: {size}"
    );
    std::fs::write(dir.path().join(GGUF_NAME), b"abd").unwrap();
    let other = checkpoint(open_gguf(dir.path(), false, true, Some(digest)));
    assert!(
        other.contains("does not match"),
        "the digest still refuses: {other}"
    );
}

#[test]
fn the_file_digest_and_the_mismatch_text_come_from_one_pass() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("tiny");
    std::fs::write(&path, b"abc").expect("write");
    let digest = file_sha256(&path).expect("digest");
    assert_eq!(
        digest,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert!(
        check_sha256(&path, &digest).is_ok(),
        "a matching digest passes"
    );
    let wrong = match check_sha256(&path, &"0".repeat(64)) {
        Err(EngError::Checkpoint(message)) => message,
        other => panic!("expected Checkpoint, got {other:?}"),
    };
    assert!(wrong.contains("does not match the pinned file"), "{wrong}");
}

#[test]
fn the_step_options_follow_the_context_limit_and_the_given_layout_and_mode() {
    // step_options is pure in (limit, layout, kv_mode); make passes the loaded weights' layout
    // and the resolved mode, so the options carry whichever pair they are given, unchanged.
    for layout in [WeightLayout::Tiled, WeightLayout::Native] {
        let options = step_options(32_768, layout, KvMode::Fp16).expect("the serve default");
        assert_eq!(options.context_tokens, 32_768);
        assert_eq!((options.delta_slots, options.forked_experts), (1, false));
        assert_eq!(
            options.tiered, None,
            "tiered is off unless a config key turns it on"
        );
        assert!(matches!(options.kv_mode, KvMode::Fp16));
        assert_eq!(options.layout, layout, "the layout passes through");
    }
    assert!(
        step_options(2, WeightLayout::Tiled, KvMode::Fp16).is_ok(),
        "the smallest limit the Mac arm accepts"
    );
    for limit in [0, 1] {
        let text = match step_options(limit, WeightLayout::Native, KvMode::Fp16) {
            Err(EngError::BadRequest(text)) => text,
            other => panic!("limit {limit} was accepted: {other:?}"),
        };
        assert!(text.contains("context_limit must be at least 2"), "{text}");
        // start() validates through the same function before any device work.
        assert!(
            context_tokens(limit, KvMode::Fp16).is_err(),
            "start refuses limit {limit} too"
        );
    }
    // u32::MAX overflows no pure term (20,480 * 4,294,967,295 < 2^64): the largest limits are
    // refused by the load admission, which names the demand and the free figure.
    let huge =
        step_options(u32::MAX, WeightLayout::Tiled, KvMode::Fp16).expect("no pure term overflows");
    assert_eq!(
        context_tokens(u32::MAX, KvMode::Fp16),
        Ok(huge.context_tokens)
    );
    assert_eq!(
        kv_cache_bytes(huge.context_tokens, KvMode::Fp16),
        Ok(20_480 * 4_294_967_295u64)
    );
    assert!(
        kv_cache_bytes(usize::MAX, KvMode::Fp16).is_err(),
        "an overflowing product is refused"
    );
}

#[test]
fn admission_budgets_the_aligned_resident_kv_planes() {
    let dims = StepDims::new(
        &HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).unwrap(),
        &Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap(),
    )
    .unwrap();
    for mode in [KvMode::Fp16, KvMode::Int8G32] {
        for context in [1, 2048, 2049, 32_768, 262_144] {
            let bytes = kv_cache_bytes(context, mode).unwrap();
            assert_eq!(
                bytes,
                KvPool::new(&dims, mode, context).unwrap().total as u64
            );
        }
    }
    // At 2049 rows each Q8 scale plane needs another 224 bytes (two per layer).
    assert_eq!(
        kv_cache_bytes(2049, KvMode::Int8G32).unwrap(),
        2049 * 10_880 + 4480
    );
}

#[test]
fn the_kv_mode_of_the_config_maps_f32_to_fp16_and_q8_to_int8g32() {
    // Main's "f32" names the CONTROL cache, and on the CUDA arm the control cache is fp16.
    for layout in [WeightLayout::Tiled, WeightLayout::Native] {
        assert_eq!(
            kv_mode_of(settings(&KvDtype::F32).kv, layout).expect("f32"),
            KvMode::Fp16
        );
    }
    assert_eq!(
        kv_mode_of(settings(&KvDtype::Q8).kv, WeightLayout::Native).expect("q8 native"),
        KvMode::Int8G32
    );
    // The serve admission resolves the mode against the layout the load pins (Native), so a
    // q8 config serves Int8G32 and an absent or f32 config serves Fp16.
    assert_eq!(
        serve_kv_mode(&settings(&KvDtype::F32)).expect("absent or f32"),
        KvMode::Fp16
    );
    assert_eq!(
        serve_kv_mode(&settings(&KvDtype::Q8)).expect("q8"),
        KvMode::Int8G32
    );
}

#[test]
fn bf16_kv_is_refused_on_the_cuda_arm() {
    for layout in [WeightLayout::Tiled, WeightLayout::Native] {
        match kv_mode_of(KvDtype::Bf16, layout) {
            Err(EngError::BadRequest(text)) => assert!(text.contains("bf16"), "{text}"),
            other => panic!("a bf16 KV start must be refused on CUDA: {other:?}"),
        }
    }
}

#[test]
fn q8_with_the_tiled_layout_is_refused_by_the_mode_of_the_start() {
    // The typed refusal of the control path (the plan refuses it again, `check_layout_rows`):
    // the guard is the (Q8, Tiled) pair alone — both layouts pass with F32 and Native passes
    // with Q8 (the test above), so this run reaches its OWN guard.
    match kv_mode_of(settings(&KvDtype::Q8).kv, WeightLayout::Tiled) {
        Err(EngError::BadRequest(text)) => {
            assert!(text.contains("Int8G32") && text.contains("Tiled"), "{text}");
        }
        other => panic!("a Tiled q8 start must be refused: {other:?}"),
    }
    let kv = kv_cache_bytes(32_768, KvMode::Int8G32).expect("bytes");
    assert_eq!(
        kv,
        10_880 * 32_768,
        "the q8 admission term follows its mode"
    );
}

fn settings(kv: &KvDtype) -> Q36Settings {
    let entry = serde_json::from_str::<Q36Options>(&format!(
        "{{\"kv_dtype\": \"{}\"}}",
        kv_dtype_name(*kv)
    ))
    .expect("a valid qwen36 object");
    Q36Settings::new(
        std::path::Path::new("/m"),
        std::path::Path::new("/t"),
        Some(&entry),
        &Q36Env::default(),
        Backend::Cuda,
    )
    .expect("the CUDA settings")
}

#[test]
fn the_load_reserve_covers_the_kv_cache() {
    let kv = kv_cache_bytes(32_768, KvMode::Fp16).expect("bytes");
    assert_eq!(kv, 20_480 * 32_768);
    let options = load_options(kv, false);
    // work is 0: the workspace is spent before the admission reads free.
    assert_eq!(
        (
            options.reserve.kv_cache,
            options.reserve.headroom,
            options.reserve.work
        ),
        (671_088_640, 1 << 30, 0)
    );
    assert!(options.drop_page_cache.is_none());
    // The load layout is written outright: it is `Native`, and this one field of
    // `load_options` is the switch.
    assert_eq!(options.layout, WeightLayout::Native);
}

fn cuda_settings(object: &str) -> Q36Settings {
    let options: Q36Options = serde_json::from_str(object).expect("a valid qwen36 object");
    Q36Settings::new(
        Path::new("/m"),
        Path::new("/t"),
        Some(&options),
        &Q36Env::default(),
        Backend::Cuda,
    )
    .expect("valid CUDA settings")
}

#[test]
fn auto_tiered_start_uses_the_space_left_by_the_requested_context() {
    use super::tiered_load::{admit_banks, geometry_of};
    use crate::weights::GgufType;
    let settings = cuda_settings(r#"{"capture":false,"tiered":{"slots":"auto"}}"#);
    let request = tiered_plan_of(&settings).unwrap().slots;
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).unwrap();
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let geometry = geometry_of(&dims, [GgufType::Q4K; 3]);
    let layers = dims.shape.kinds.len();
    let reserve = 1 << 30;
    let after_fixed = 10_u64 << 30;
    let slot_bytes = crate::kernels::cuda::ExpertBank::bytes_for(geometry, geometry.top_k).unwrap()
        / geometry.top_k as u64
        * layers as u64;
    let mut depths = Vec::new();
    for rows in [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144] {
        let free = after_fixed - KvPool::new(&dims, KvMode::Fp16, rows).unwrap().total as u64;
        let slots = admit_banks(
            free,
            geometry,
            layers,
            request,
            shape.moe.experts,
            reserve,
            0,
        )
        .unwrap();
        assert!(slots as u64 * slot_bytes + reserve <= free);
        assert!((slots as u64 + 1) * slot_bytes + reserve > free);
        depths.push(slots);
    }
    assert!(depths.windows(2).all(|pair| pair[1] <= pair[0]));
    assert!(depths.last() < depths.first());
}

#[test]
fn start_without_the_tiered_key_builds_no_bank() {
    let plain = cuda_settings("{}");
    assert_eq!(
        tiered_plan_of(&plain),
        None,
        "tiered is off unless the member is set"
    );
    assert!(check_tiered_start(&plain).is_ok());
    let tiered = cuda_settings(
        r#"{"capture":false, "tiered": {"slots": 40, "threads": 4, "timeout_ms": 2500, "preload": true}}"#,
    );
    let plan = tiered_plan_of(&tiered).expect("the member asks for a plan");
    assert_eq!(
        (plan.slots, plan.threads, plan.timeout_ms),
        (
            crate::family::qwen::qwen36::settings::SlotRequest::Exactly(40),
            4,
            2500
        )
    );
    assert_eq!(
        (plan.swaps_milli, plan.decay_milli),
        (250, 999),
        "the measured defaults"
    );
    assert!(plan.preload, "the member asks for the preload");
    assert!(
        tiered_plan_of(&cuda_settings(
            r#"{"capture":false, "tiered": {"slots": 40}}"#
        ))
        .unwrap()
        .preload,
        "the banks start full unless told otherwise"
    );
    assert!(
        !tiered_plan_of(&cuda_settings(
            r#"{"capture":false, "tiered": {"slots": 40, "preload": false}}"#
        ))
        .unwrap()
        .preload,
        "preload false starts the banks empty"
    );
    assert!(plan.check().is_ok());
    assert!(check_tiered_start(&tiered).is_ok());
}

#[test]
fn start_refuses_capture_with_tiered() {
    // The settings refuse the pair by name; the start checks it again on its own, so a settings
    // value built by hand cannot start a captured tiered engine.
    let mut tiered = cuda_settings(r#"{"capture":false, "tiered": {"slots": 40}}"#);
    tiered.capture = true;
    match check_tiered_start(&tiered) {
        Err(EngError::BadRequest(message)) => {
            assert!(
                message.contains("tiered and capture exclude each other"),
                "{message}"
            );
        }
        other => panic!("tiered with capture must be refused at the start: {other:?}"),
    }
}

#[test]
fn the_card_plan_charges_the_cache_rates_the_pool_lays_out() {
    use crate::family::qwen::qwen36::settings::cuda_kv_per_position;
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    for (kv, mode) in [(KvDtype::F32, KvMode::Fp16), (KvDtype::Q8, KvMode::Int8G32)] {
        assert_eq!(
            cuda_kv_per_position(&QWEN3_6_35B_A3B, kv).unwrap(),
            KvPool::bytes_per_token(&dims, mode).unwrap() as u64,
            "{}",
            kv_dtype_name(kv)
        );
    }
}

/// A directory shaped like an EXL3 pack: a `config.json` and one safetensors shard that holds the
/// `.trellis`, `.suh` and `.svh` tensors of one quantized matrix.
fn exl3_shaped_directory() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen3_5_moe"}"#,
    )
    .expect("config.json");
    let header = r#"{"w.trellis":{"dtype":"I16","shape":[1],"data_offsets":[0,2]},"w.suh":{"dtype":"F16","shape":[1],"data_offsets":[2,4]},"w.svh":{"dtype":"F16","shape":[1],"data_offsets":[4,6]}}"#;
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend_from_slice(header.as_bytes());
    shard.extend_from_slice(&[0u8; 6]);
    std::fs::write(dir.path().join("model-00001.safetensors"), shard).expect("shard");
    dir
}

#[test]
fn an_exl3_pack_given_to_a_cuda_start_is_refused_by_a_message_naming_gguf() {
    use super::super::settings::check_cuda_serves;
    let dir = exl3_shaped_directory();
    let options: Q36Options =
        serde_json::from_str(r#"{"weight_format":"exl3"}"#).expect("a valid qwen36 object");
    let text = Q36Settings::new(
        dir.path(),
        dir.path(),
        Some(&options),
        &Q36Env::default(),
        Backend::Cuda,
    )
    .expect_err("an EXL3 pack")
    .describe();
    assert!(text.contains("GGUF"), "{text}");
    assert!(text.contains("exl3"), "{text}");
    check_cuda_serves(&cuda_settings(r#"{"capture":false}"#)).expect("a GGUF start is served");
}

/// Direct, one engine per process. Same checkpoint, token IDs and cache
/// precision; the single card uses the existing expert banks, the pair
/// uses the existing host-mapped routed weights. Never a managed launch.
#[test]
#[ignore = "requires exclusive coordinated CUDA and the pinned local 35B GGUF"]
fn physical_35b_greedy_reference() {
    use crate::family::executor::GenerationState;
    use crate::kernels::cuda::{device_present, record_device_test_passed};
    use crate::sched::job::{Job, JobEvent};
    use crate::sched::worker::{EngineNote, EngineState};
    use crate::tokenizer::{DecodeFinish, IncrementalDecoder};
    use std::time::{Duration, Instant};

    let test = "physical_35b_greedy_reference";
    assert!(device_present(test));
    assert_eq!(std::env::var("Q36_VERIFY_GGUF_SHA256").as_deref(), Ok("1"));
    assert_eq!(std::env::var("Q36_ALLOW_UNPINNED_GGUF").as_deref(), Ok("0"));
    let dir = std::path::PathBuf::from(std::env::var_os("FIFI_QWEN36_MODEL_DIR").unwrap());
    let cards = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    let json = match cards.split(',').count() {
        1 => {
            r#"{"capture":false,"context_limit":2048,"kv_dtype":"q8","tiered":{"slots":24,"threads":4,"preload":false}}"#
        }
        2 => r#"{"capture":false,"context_limit":2048,"kv_dtype":"q8","cuda_devices":[0,1]}"#,
        _ => panic!("expected one or two cards"),
    };
    let options: Q36Options = serde_json::from_str(json).unwrap();
    let settings = Q36Settings::new(
        &dir,
        &dir,
        Some(&options),
        &Q36Env::default(),
        Backend::Cuda,
    )
    .unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let load = Instant::now();
    let (engine, bundle, served) = super::start::start(
        &settings,
        Some(Box::new(move |note| tx.send(note).unwrap())),
    )
    .unwrap();
    if let EngineNote::Failed(msg) = rx.recv_timeout(Duration::from_secs(300)).unwrap() {
        panic!("full checkpoint load failed: {msg}");
    }
    assert_eq!(served.cuda_devices, settings.cuda_devices);
    assert_eq!(served.context_limit, 2048);
    assert_eq!(serve_kv_mode(&served).unwrap(), KvMode::Int8G32);
    eprintln!(
        "FULL_READY devices={cards} options={json} elapsed_us={}",
        load.elapsed().as_micros()
    );
    // Bracket only submission through Finished. Retain a monotonic duration
    // so external counter sampling can reject discontinuous wall clocks.
    let timestamp = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    let mut short = Vec::new();
    let mut long = Vec::new();
    for case in [
        "first",
        "cancel",
        "resume",
        "long",
        "short_again",
        "long_again",
        "score_short",
        "score_long",
    ] {
        let extended = case.contains("long");
        let reference = if extended { &mut long } else { &mut short };
        let prompt = [1, 2, 3, 4, 5, 6].repeat(if extended { 4 } else { 1 });
        let prompt_len = prompt.len();
        // Do not charge logprob capture to the normal greedy replay.
        let scored = case.starts_with("score_");
        let sampler = crate::family::sampler::Sampler::greedy()
            .with_logprobs(scored.then_some(2))
            .unwrap();
        let generation =
            GenerationState::with_sampler(IncrementalDecoder::new(bundle.tokenizer()), sampler)
                .with_max_tokens(if case == "cancel" { 128 } else { 8 });
        let (job, mut stream) = Job::new(prompt, generation).unwrap();
        let mut tokens = Vec::new();
        let mut finish = None;
        let mut times = Vec::new();
        let start_ns = timestamp();
        let begin = Instant::now();
        engine.handle().try_submit(job).unwrap();
        loop {
            match stream.events.blocking_recv().unwrap() {
                JobEvent::Started => (),
                JobEvent::Batch(batch) => {
                    if !batch.tokens.is_empty() {
                        times.push((batch.tokens.len(), begin.elapsed().as_micros()));
                        tokens.extend(batch.tokens);
                        if case == "cancel" && times.len() == 1 {
                            stream.cancel();
                        }
                    }
                    if batch.finish.is_some() {
                        finish = batch.finish;
                    }
                }
                JobEvent::Finished(usage) => {
                    let elapsed_us = begin.elapsed().as_micros();
                    let end_ns = timestamp();
                    assert_eq!(usage.prompt_tokens as usize, prompt_len);
                    eprintln!(
                        "FULL_OUTPUT case={case} ids={tokens:?} batches_us={times:?} finish={finish:?} elapsed_us={elapsed_us} prompt={prompt_len} start_ns={start_ns} end_ns={end_ns}"
                    );
                    if case == "cancel" {
                        assert_eq!(finish, Some(DecodeFinish::Cancelled));
                        assert!(!tokens.is_empty() && tokens.len() < reference.len());
                        assert!(reference.starts_with(&tokens));
                    } else {
                        assert_eq!(finish, Some(DecodeFinish::Length));
                        assert_eq!((tokens.len(), usage.completion_tokens), (8, 8));
                        if reference.is_empty() {
                            reference.clone_from(&tokens);
                        } else {
                            assert_eq!(reference, &tokens);
                        }
                    }
                    if scored {
                        let rows = stream.drain_logprobs();
                        assert_eq!(rows.len(), tokens.len());
                        for (pos, (row, id)) in rows.iter().zip(&tokens).enumerate() {
                            assert_eq!(row.token_id, *id);
                            let [best, next] = row.top_logprobs.as_slice() else {
                                panic!("expected exactly two log probabilities");
                            };
                            assert_eq!(*best, (*id, row.logprob));
                            assert_ne!(best.0, next.0);
                            assert!(best.1.is_finite() && next.1.is_finite() && best.1 >= next.1);
                            eprintln!(
                                "FULL_TOP2 case={case} pos={pos} best={best:?} next={next:?}"
                            );
                        }
                    }
                    break;
                }
                other => panic!("generation refused: {other:?}"),
            }
        }
    }
    let status = engine.shutdown();
    assert_eq!(status.state, EngineState::Stopped);
    assert_eq!(status.failure, None);
    record_device_test_passed(test);
}
