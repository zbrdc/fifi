//! The registry is a lookup — no starter runs here.

use super::config::EngineConfig;
use super::run::{StartedEngine, family_starter};
use crate::sched::worker::ReadyNote;

/// The registry is a lookup TABLE: two rows with the same name would
/// silently shadow one family with another's starter. The gate-linkage
/// test below covers membership; this pins uniqueness.
#[test]
fn registry_names_are_unique() {
    let names = super::run::family_names();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        names.len(),
        "duplicate registry row would shadow a family's starter"
    );
}

/// An unknown family resolves to nothing here — the config gate owns the
/// rejection text; the registry simply has no entry for it.
#[test]
fn registry_has_no_entry_for_unknown_families() {
    assert!(family_starter("gemma4-someday").is_none());
    assert!(family_starter("").is_none());
}

/// The starter signature is stable enough to name the type: one config, the
/// process-wide prefix_reuse flag and the ready note in, one StartedEngine
/// out.
#[test]
fn starter_signature_takes_config_prefix_reuse_and_ready_note() {
    let f: fn(&EngineConfig, bool, ReadyNote) -> Result<StartedEngine, crate::EngError> =
        family_starter("fake").expect("fake starter");
    let _ = f; // not called: signature pin only
}

/// No other test pins the nemotron35 ROW to the nemotron factory — a
/// wrong row would pass every other test. This drives the starter with a
/// gate-valid config whose `nemotron` options are absent and asserts the
/// factory's OWN refusal (factory.rs:89), so the row provably reaches
/// the nemotron start path and nothing else.
#[test]
fn nemotron35_row_pins_to_the_nemotron_factory_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("fifisrv.json");
    std::fs::write(
        &path,
        r#"{
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [
                {"id": "e1", "model_dir": "m", "tokenizer_dir": "t",
                 "family": "nemotron35"}
            ]
        }"#,
    )
    .expect("write config");
    let config = crate::server::config::Config::from_file(&path)
        .expect("gate accepts nemotron35 without options");
    let entry = &config.engines[0];
    let starter = family_starter(&entry.family).expect("nemotron35 starter");
    match starter(entry, false, None) {
        Err(crate::EngError::BadRequest(message)) => assert_eq!(
            message, "nemotron35 config: this entry needs options",
            "the refusal must be the nemotron factory's own"
        ),
        other => panic!("expected the factory refusal, got Ok: {}", other.is_ok()),
    }
}

/// No other test pins the gemma4 ROW — a wrong row would pass every
/// other test. Drives the starter with a gate-valid config (the model
/// directory does not exist) and asserts the row's own refusal.
#[test]
fn gemma4_row_refuses_without_a_bolt_model() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("fifisrv.json");
    std::fs::write(
        &path,
        r#"{
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [
                {"id": "e1", "model_dir": "m", "tokenizer_dir": "t",
                 "family": "gemma4"}
            ]
        }"#,
    )
    .expect("write config");
    let config =
        crate::server::config::Config::from_file(&path).expect("gate accepts the gemma4 name");
    let entry = &config.engines[0];
    let starter = family_starter(&entry.family).expect("gemma4 starter");
    match starter(entry, false, None) {
        Err(crate::EngError::BadRequest(message)) => {
            #[cfg(feature = "native-cuda")]
            assert!(
                message.starts_with(
                    "gemma4 serves only the Bolt geometry on the native-cuda build; \
                     m is not a file of it:"
                ),
                "the refusal must name the geometry cause, got {message}"
            );
            #[cfg(not(feature = "native-cuda"))]
            assert_eq!(
                message,
                "gemma4 serves only the Nemotron Bolt E4B on the native-cuda build; \
                 this build has no CUDA engine (model directory m)",
                "the refusal must be the gemma4 row's own text"
            );
        }
        other => panic!("expected the gemma4 refusal, got Ok: {}", other.is_ok()),
    }
}

/// The config gate is the list of families a user can name. Every family
/// the gate accepts must resolve through the registry table — a gate entry
/// with no starter would fall through at startup. Covers the Qwen3.8
/// members (flash-next and dense) whatever their literal names.
#[test]
fn every_family_the_config_gate_accepts_resolves_through_the_registry() {
    for family in crate::server::family_registry::family_names() {
        if family == crate::family::spec::QWEN_FAMILY {
            // The lineage alias never reaches a starter: `Config::from_file` rewrites it to
            // the shape of the model its directory holds before anything reads the name.
            continue;
        }
        assert!(
            family_starter(family).is_some(),
            "config gate accepts {family} but the registry has no starter"
        );
    }
}

/// The unknown-family rejection the user sees is the CONFIG GATE's text —
/// pinned byte-identical here so the registry refactor (or any later
/// change) cannot silently alter the startup surface. The registry's own
/// "has no starter in this build" only fires if the gate misses, which
/// the previous test makes impossible for gate-listed families.
#[test]
fn unknown_family_error_text_is_the_config_gate_text() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("fifisrv.json");
    std::fs::write(
        &path,
        r#"{
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [
                {"id": "e1", "model_dir": "m", "tokenizer_dir": "t",
                 "family": "gemma4-someday"}
            ]
        }"#,
    )
    .expect("write config");
    let error = crate::server::config::Config::from_file(&path).expect_err("unknown family");
    let expected = format!(
        "engine e1 has family gemma4-someday, which this build does not support (supported: {})",
        crate::server::family_registry::family_names_joined()
    );
    assert_eq!(
        error.to_string(),
        expected,
        "the gate text must stay byte-identical"
    );
}

/// The raon1 row looks for a GGUF of architecture `raon1` in the model directory before it reads
/// a tokenizer or loads a weight, so a directory holding another model's file reaches the
/// lookup's own refusal that names the file.
#[test]
fn raon1_row_refuses_a_directory_without_a_raon1_gguf() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("other.gguf"),
        crate::tokenizer::gguf::tests::tiny_gguf("llama", "gpt2", "raon"),
    )
    .expect("write");
    let config_path = dir.path().join("fifisrv.json");
    std::fs::write(
        &config_path,
        format!(
            r#"{{
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [
                {{"id": "e1", "model_dir": "{}", "tokenizer_dir": "t",
                 "family": "raon1", "context_limit": 4096}}
            ]
        }}"#,
            dir.path().display()
        ),
    )
    .expect("write config");
    let config = crate::server::config::Config::from_file(&config_path)
        .expect("the gate accepts raon1 with a context limit");
    assert_eq!(config.engines[0].context_limit, Some(4096));
    let entry = &config.engines[0];
    let starter = family_starter(&entry.family).expect("raon1 starter");
    match starter(entry, false, None) {
        Err(crate::EngError::Checkpoint(message)) => assert!(
            message.contains("no .gguf file of architecture raon1")
                && message.contains("other.gguf is llama"),
            "the refusal must be the architecture lookup's own, got {message}"
        ),
        other => panic!("expected the lookup refusal, got Ok: {}", other.is_ok()),
    }
}

/// The `mellum2_1` row accepts `context_limit`, promotes to default-on only on qualified M4 Max
/// through 32K context, and refuses cleanly above 32K or when Metal / opt-in is absent.
#[test]
fn mellum2_1_row_accepts_context_limit_and_enforces_metal_gate() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("fifisrv.json");
    std::fs::write(
        &config_path,
        format!(
            r#"{{
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [
                {{"id": "e1", "model_dir": "{}", "tokenizer_dir": "t",
                 "family": "mellum2_1", "context_limit": 32768}},
                {{"id": "e2", "model_dir": "{}", "tokenizer_dir": "t",
                 "family": "mellum2_1", "context_limit": 65536}}
            ]
        }}"#,
            dir.path().display(),
            dir.path().display()
        ),
    )
    .expect("write config");
    let config = crate::server::config::Config::from_file(&config_path)
        .expect("the gate accepts mellum2_1 with a context limit");
    assert_eq!(config.engines[0].context_limit, Some(32768));
    assert_eq!(config.engines[1].context_limit, Some(65536));
    let starter = family_starter(&config.engines[0].family).expect("mellum2_1 starter");
    if std::env::var("FIFI_MELLUM_METAL").as_deref() != Ok("1") {
        // Above 32K always requires explicit FIFI_MELLUM_METAL=1 even on qualified M4 Max.
        match starter(&config.engines[1], false, None) {
            Err(crate::EngError::BadRequest(message)) => assert!(
                message.contains("FIFI_MELLUM_METAL=1"),
                "expected FIFI_MELLUM_METAL=1 refusal above 32K, got {message}"
            ),
            other => panic!("expected BadRequest refusal, got Ok: {}", other.is_ok()),
        }
    }
}

/// Pins `server::family_registry::FAMILY_METADATA` against `run::FAMILY_STARTERS`,
/// `family::chat_protocols::protocols_for_family`, and runtime launch capabilities so a new
/// family cannot drift across tables silently.
#[test]
fn family_metadata_matches_all_server_and_protocol_tables() {
    use super::family_registry;
    use std::collections::BTreeSet;

    let meta_names: Vec<&str> = family_registry::family_names().collect();

    let meta_unique: BTreeSet<&str> = meta_names.iter().copied().collect();
    assert_eq!(meta_unique.len(), meta_names.len());

    let meta_gguf: BTreeSet<(&str, &str)> = family_registry::gguf_architecture_families().collect();
    let meta_gguf_arches: BTreeSet<&str> = meta_gguf.iter().map(|(arch, _)| *arch).collect();
    assert_eq!(meta_gguf_arches.len(), meta_gguf.len());
    let meta_detect: BTreeSet<(&str, &[&str])> = family_registry::detectable_families().collect();

    let meta_starters: BTreeSet<&str> = meta_names
        .iter()
        .copied()
        .filter(|name| *name != crate::family::QWEN_FAMILY)
        .collect();
    let run_starters: BTreeSet<&str> = super::run::family_names().into_iter().collect();
    assert_eq!(meta_starters, run_starters);

    for name in meta_starters {
        assert!(
            !crate::family::chat_protocols::protocols_for_family(name).is_empty(),
            "missing chat protocol entry for {name}"
        );
    }

    let mut expected_launchable: BTreeSet<&str> = meta_detect.iter().map(|(n, _)| *n).collect();
    expected_launchable.extend(meta_gguf.iter().map(|(_, n)| *n));
    expected_launchable.insert(crate::family::qwen::sensenova::FAMILY);
    expected_launchable.insert(crate::family::qwen::sensenova::decision::FAMILY);
    expected_launchable.insert(crate::family::nemochonk::FAMILY);
    let actual_launchable: BTreeSet<&str> = family_registry::FAMILY_METADATA
        .iter()
        .filter(|e| e.runtime_launchable)
        .map(|e| e.name)
        .collect();
    assert_eq!(actual_launchable, expected_launchable);

    let kv_slots: Vec<(&str, family_registry::KvCacheSlot)> = family_registry::FAMILY_METADATA
        .iter()
        .map(|e| (e.name, e.kv_cache_slot))
        .collect();
    assert_eq!(
        kv_slots,
        vec![
            ("fake", family_registry::KvCacheSlot::None),
            (
                "qwen3_8_flash_next",
                family_registry::KvCacheSlot::TopLevel("flash_next")
            ),
            ("qwen3_6_35b_a3b", family_registry::KvCacheSlot::Qwen36),
            ("qwen3_8_27b_dense", family_registry::KvCacheSlot::Qwen36),
            ("qwen", family_registry::KvCacheSlot::None),
            ("flint", family_registry::KvCacheSlot::TopLevel("flint")),
            (
                "nemotron35",
                family_registry::KvCacheSlot::TopLevel("nemotron35")
            ),
            ("gemma4", family_registry::KvCacheSlot::Gemma4),
            (
                "inkling2_mini",
                family_registry::KvCacheSlot::TopLevel("inkling2_mini")
            ),
            (
                "sensenova",
                family_registry::KvCacheSlot::TopLevel("sensenova")
            ),
            ("sensenova_decision", family_registry::KvCacheSlot::None),
            ("raon1", family_registry::KvCacheSlot::TopLevel("raon1")),
            (
                "inkling2_loop",
                family_registry::KvCacheSlot::TopLevel("inkling2")
            ),
            (
                "mellum2_1",
                family_registry::KvCacheSlot::TopLevel("mellum2_1")
            ),
            (
                "minicpm5",
                family_registry::KvCacheSlot::TopLevel("minicpm5")
            ),
            (
                "muse_glimmer",
                family_registry::KvCacheSlot::TopLevel("muse_glimmer")
            ),
            (
                "nemochonk",
                family_registry::KvCacheSlot::TopLevel("nemochonk")
            ),
            (
                "nemotron_h_moe",
                family_registry::KvCacheSlot::TopLevel("nemotron_h_moe")
            ),
        ]
    );
    assert_eq!(
        family_registry::kv_cache_slot("unknown"),
        family_registry::KvCacheSlot::None
    );

    let preflight_kinds: Vec<(&str, family_registry::PreflightKind)> =
        family_registry::FAMILY_METADATA
            .iter()
            .map(|e| {
                assert_eq!(
                    family_registry::preflight_kind(e.name),
                    e.preflight,
                    "preflight_kind({}) disagreed with FAMILY_METADATA",
                    e.name
                );
                (e.name, e.preflight)
            })
            .collect();
    assert_eq!(
        preflight_kinds,
        vec![
            ("fake", family_registry::PreflightKind::Shallow),
            (
                "qwen3_8_flash_next",
                family_registry::PreflightKind::FlashNext
            ),
            ("qwen3_6_35b_a3b", family_registry::PreflightKind::Qwen36),
            ("qwen3_8_27b_dense", family_registry::PreflightKind::Shallow),
            ("qwen", family_registry::PreflightKind::Shallow),
            ("flint", family_registry::PreflightKind::Flint),
            ("nemotron35", family_registry::PreflightKind::Shallow),
            ("gemma4", family_registry::PreflightKind::Gemma4),
            ("inkling2_mini", family_registry::PreflightKind::Shallow),
            ("sensenova", family_registry::PreflightKind::SenseNova),
            (
                "sensenova_decision",
                family_registry::PreflightKind::SenseNovaDecision
            ),
            ("raon1", family_registry::PreflightKind::Raon1CudaOnly),
            ("inkling2_loop", family_registry::PreflightKind::Inkling2),
            ("mellum2_1", family_registry::PreflightKind::Shallow),
            ("minicpm5", family_registry::PreflightKind::Shallow),
            ("muse_glimmer", family_registry::PreflightKind::MuseGlimmer),
            ("nemochonk", family_registry::PreflightKind::NemoChonk),
            ("nemotron_h_moe", family_registry::PreflightKind::Shallow),
        ]
    );
    assert_eq!(
        family_registry::preflight_kind("unknown"),
        family_registry::PreflightKind::Shallow
    );

    let route_trace_families: Vec<&str> = family_registry::FAMILY_METADATA
        .iter()
        .filter(|e| family_registry::supports_route_trace(e.name))
        .map(|e| e.name)
        .collect();
    assert_eq!(route_trace_families, vec!["qwen3_6_35b_a3b"]);
    assert!(!family_registry::supports_route_trace("unknown"));
}

/// Every concrete family in `FAMILY_METADATA` (excluding the `qwen` alias resolved prior to
/// admission) must have a branch in `admission::plan_runtime_memory_demand_for_budget` rather
/// than falling through to `"unrecognized family"`.
#[test]
fn all_registered_families_have_admission_planners() {
    use super::family_registry;

    let missing_dir = tempfile::tempdir().expect("tempdir");
    for entry in family_registry::FAMILY_METADATA {
        if entry.name == crate::family::QWEN_FAMILY {
            continue;
        }
        let engine = EngineConfig {
            id: entry.name.to_string(),
            model_dir: missing_dir.path().to_path_buf(),
            tokenizer_dir: missing_dir.path().to_path_buf(),
            family: entry.name.to_string(),
            model: Some(entry.name.to_string()),
            context_limit: Some(4096),
            fake: None,
            flash_next: None,
            qwen36: None,
            nemotron: None,
            gemma4: None,
            think_replay: None,
            notice_toolwrap: None,
            spell_check: None,
            spell_check_terms: None,
            prefix_reuse: None,
            kv_cache: None,
            slo: None,
        };
        if let Err(err) = super::admission::plan_runtime_memory_demand(&engine) {
            assert!(
                !err.contains("unrecognized family"),
                "family {} fell through admission dispatch: {err}",
                entry.name
            );
        }
    }
}
