//! The engine factory for `family: "qwen3_8_flash_next"` entries of the `fifisrv` config.
//!
//! The server start-up code (`server/run.rs`) calls it for the entries of this family. Order of
//! checks: the settings (`settings.rs`), then the backend. A build without `native-mlx` on Apple
//! Silicon stops at the backend check with a clear error and never touches a file.

use super::settings::{FlashEnv, FlashOptions, FlashSettings};
use crate::{
    EngError,
    family::QWEN3_8_FLASH_NEXT,
    sched::worker::{Engine, ReadyNote},
    tokenizer::TokenizerBundle,
};
use std::path::Path;

pub(crate) const FAMILY: &str = QWEN3_8_FLASH_NEXT.name;

/// The most tokens of prompt plus completion that the server accepts for this family. This value is
/// `qsa::MAX_POSITIONS` of the resident decoder, matching the model's 262,144 trained positions
/// and `settings::MAX_CUDA_CONTEXT`. As the engine thread opens the executor, `start.rs` compares
/// this limit with `FlashExecutor::context_limit`. Thus a changed decoder limit stops the load
/// instead of misleading the 409 check.
pub(crate) const CONTEXT_LIMIT: u32 = 262_144;

use crate::family::executor::StartedEngine;

/// The engine state is `Loading` until the weights are resident.
pub(crate) fn start_engine(
    model_dir: &Path,
    tokenizer_dir: &Path,
    options: Option<&FlashOptions>,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    start_engine_resolved(
        model_dir,
        tokenizer_dir,
        options,
        &FlashEnv::capture(),
        prefix_reuse,
        None,
        ready_note,
    )
    .map(|(engine, _)| engine)
}

/// Starts one entry. The second element is the entry's resolved settings for a pack. A GGUF
/// checkpoint has none (no manifest, no `config.json`) and answers `None`. Its start plans from its
/// own metadata and takes its own path, so no settings are invented for it.
pub(crate) fn start_engine_resolved(
    model_dir: &Path,
    tokenizer_dir: &Path,
    options: Option<&FlashOptions>,
    env: &FlashEnv,
    prefix_reuse: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, Option<FlashSettings>), EngError> {
    let metal_env = super::metal_serve::read_metal_env()?;
    if metal_env.as_deref().is_some_and(|v| !v.trim().is_empty()) {
        let context_limit = options
            .and_then(|o| o.context)
            .unwrap_or(super::metal_serve::METAL_FLASH_NEXT_DEFAULT_CONTEXT_LIMIT);
        let model = if metal_env.as_deref().map(str::trim) == Some("1")
            && cfg!(all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            )) {
            super::load::gguf::GgufModel::open(model_dir)?
        } else {
            None
        };
        let selection = super::metal_serve::resolve_flash_next_metal_selection(
            metal_env.as_deref(),
            model.is_some(),
            context_limit,
        )?;
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if selection == crate::family::step::metal_profile::MetalSelection::ExplicitOptIn {
            let model = model.ok_or_else(|| {
                EngError::BadRequest(
                    "engine config: FIFI_FLASH_NEXT_METAL=1 requires a qwen4exp GGUF checkpoint"
                        .to_owned(),
                )
            })?;
            let started = super::metal_serve::start_metal_gguf(
                model,
                tokenizer_dir,
                options,
                prefix_reuse,
                kv_cache,
                ready_note,
            )?;
            return Ok((started, None));
        }
        let _ = selection;
    }
    let loop_step_env = super::cuda_loop_step::parse_loop_step_env(env.loop_step_env.as_deref())?;
    if loop_step_env.is_some_and(|v| !v.trim().is_empty()) {
        let wants_on = loop_step_env.map(str::trim) == Some("1");
        let model = if wants_on && cfg!(all(feature = "native-cuda", target_os = "linux")) {
            super::load::gguf::GgufModel::open(model_dir)?
        } else {
            None
        };
        let enabled =
            super::cuda_loop_step::resolve_loop_step_selection(loop_step_env, model.is_some())?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if enabled {
            let model = model.ok_or_else(|| {
                EngError::BadRequest(format!(
                    "engine config: {}=1 requires a qwen4exp GGUF checkpoint",
                    super::cuda_loop_step::LOOP_STEP_ENV
                ))
            })?;
            let started = super::cuda_loop_step::start_qwen4_loop_step(
                model,
                tokenizer_dir,
                options,
                prefix_reuse,
                kv_cache,
                ready_note,
            )?;
            return Ok((started, None));
        }
        let _ = enabled;
    }
    // A directory that starts from a pack keeps the pack's start, whatever GGUF lies beside it,
    // unless `INFERENCE_FLASH_NEXT_GGUF_SERVE` is on: the staged start pins its tokenizer through
    // the same manifest lookup and cannot run without one, so with the switch on a GGUF
    // checkpoint takes that start whether or not a manifest is found. Where a manifest is found
    // the switch is read here, so one that is set and is not an enable word is refused before
    // the directory is opened, a pack's as well as a checkpoint's. Without the switch a GGUF
    // checkpoint alone has no manifest and no `config.json`: it plans from its own metadata and
    // tensor table and takes its own start, without settings of the pack's kind.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    if !(super::settings::pack_start(options, env, model_dir, tokenizer_dir)
        && !env.gguf_serve()?)
        && let Some(model) = super::load::gguf::GgufModel::open(model_dir)?
    {
        use super::load::gguf::start::StartInput;
        // `INFERENCE_FLASH_NEXT_GGUF_SERVE` selects the staged GGUF decode modules; without it
        // the start takes the path behind `FIFI_FLASH_NEXT_GGUF` (`check_opt_in`). A mis-set
        // switch is refused before the card is opened: here where no manifest was found, at the
        // gate otherwise.
        let (engine, bundle, context_limit) = if env.gguf_serve()? {
            super::load::gguf::start::start_staged(
                model,
                StartInput {
                    model_dir,
                    tokenizer_dir,
                    options,
                    env,
                    prefix_reuse,
                    kv_cache,
                    ready_note,
                },
            )?
        } else {
            super::load::gguf::start::start(
                model,
                options,
                env.gguf_opt_in(),
                tokenizer_dir,
                prefix_reuse,
                kv_cache,
                ready_note,
            )?
        };
        return Ok((
            StartedEngine {
                engine,
                bundle,
                context_limit,
            },
            None,
        ));
    }
    let settings = FlashSettings::new(model_dir, tokenizer_dir, options, env)?;
    if settings.manifest_found_in_pack {
        eprintln!(
            "flash-next: using the pack's own manifest {}",
            settings.manifest.display()
        );
    }
    // The CUDA decoder serves the positions its caches hold (the memory plan's choice when the
    // config sets none); the MLX one a fixed limit.
    let (engine, bundle, context_limit) = launch(&settings, prefix_reuse, kv_cache, ready_note)?;
    Ok((
        StartedEngine {
            engine,
            bundle,
            context_limit,
        },
        Some(settings),
    ))
}

pub(crate) fn check_mlx_settings(settings: &FlashSettings) -> Result<(), EngError> {
    if settings.cuda.is_some() {
        return Err(EngError::BadRequest(
            "engine config: cuda_decode needs a build with --features native-cuda on Linux; this build serves Flash-Next on MLX"
                .to_string(),
        ));
    }
    Ok(())
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn launch(
    settings: &FlashSettings,
    prefix_reuse: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_mlx_settings(settings)?;
    let (engine, bundle) = super::start::start(settings, prefix_reuse, kv_cache, ready_note)?;
    Ok((engine, bundle, CONTEXT_LIMIT))
}

/// A CUDA build serves Flash-Next on the card. It refuses an entry that sets `cuda_decode` to
/// false, because the MLX backend is not in this build.
#[cfg(all(
    feature = "native-cuda",
    target_os = "linux",
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))
))]
fn launch(
    settings: &FlashSettings,
    _prefix_reuse: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    if settings.cuda.is_none() {
        let msg = if kv_cache.is_some() {
            "engine config: kv_cache needs flash_next.cuda_decode enabled on CUDA"
        } else {
            "engine config: the Flash-Next CUDA decoder is off; set flash_next.cuda_decode to true to serve on a card (the MLX backend needs --features native-mlx on Apple Silicon)"
        };
        return Err(EngError::BadRequest(msg.to_string()));
    }
    Err(EngError::BadRequest(
        "engine config: Flash-Next EXL3 packs are retired and no longer supported on CUDA (pass --features native-mlx on Apple Silicon for MLX checkpoints)".to_string(),
    ))
}

#[cfg(not(any(
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
)))]
fn launch(
    _settings: &FlashSettings,
    _prefix_reuse: bool,
    _kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    Err(EngError::BadRequest(
        "engine config: this build has no Flash-Next backend; build with --features native-mlx on Apple Silicon"
            .to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::{CONTEXT_LIMIT, FAMILY, FlashEnv, start_engine_resolved};
    use crate::{EngError, family::qwen::flash_next::settings::FlashOptions};
    use std::path::Path;

    fn message<T>(result: Result<T, EngError>) -> String {
        match result {
            Err(EngError::BadRequest(text)) => text,
            Err(other) => panic!("expected BadRequest, got {other:?}"),
            Ok(_) => panic!("expected an error"),
        }
    }

    fn start(options: Option<&FlashOptions>, env: &FlashEnv) -> Result<(), EngError> {
        start_engine_resolved(
            Path::new("/a"),
            Path::new("/a"),
            options,
            env,
            false,
            None,
            None,
        )
        .map(|_| ())
    }

    #[test]
    fn the_family_name_and_the_context_limit_are_the_documented_values() {
        assert_eq!(FAMILY, "qwen3_8_flash_next");
        assert_eq!(CONTEXT_LIMIT, 262_144);
    }

    #[test]
    fn an_entry_with_a_missing_setting_is_refused_before_the_backend() {
        assert_eq!(
            message(start(None, &FlashEnv::default())),
            "engine config: manifest is missing: set the manifest key or \
             FLASH_NEXT_ARTIFACT_MANIFEST, or put download-manifest.json in the model directory \
             (looked for /a/download-manifest.json)"
        );
    }

    #[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn a_complete_entry_in_a_build_without_the_backend_names_the_feature() {
        use std::path::PathBuf;
        let options = FlashOptions {
            manifest: Some(PathBuf::from("/does/not/exist/download-manifest.json")),
            cache_limit_bytes: Some(1024),
            ..FlashOptions::default()
        };
        let text = message(start(Some(&options), &FlashEnv::default()));
        assert!(text.contains("native-mlx"), "{text}");
    }

    /// A directory that starts from a pack keeps the pack's start: the small GGUF beside the
    /// pack's manifest does not switch the directory to the GGUF start.
    #[test]
    fn a_pack_directory_keeps_the_pack_start_beside_a_gguf() {
        use super::super::settings::pack_start;
        let small = super::super::load::gguf::smallmodel::write_small(7);
        let dir = small.dir.path();
        let env = FlashEnv::default();
        assert!(!pack_start(None, &env, dir, dir), "a GGUF alone");
        std::fs::write(dir.join("download-manifest.json"), "{}").expect("the pack's manifest");
        assert!(pack_start(None, &env, dir, dir), "a pack beside the GGUF");
        // Through the factory the pack's start answers (on this build its backend refusal);
        // the GGUF start's own refusal is not what an operator sees.
        let Err(error) = start_engine_resolved(dir, dir, None, &env, false, None, None) else {
            panic!("no backend serves the pack here");
        };
        let text = format!("{error:?}");
        eprintln!("the pack's start answers: {text}");
        assert!(!text.contains("GGUF"), "{text}");
    }

    /// A CUDA build with the switch off names the switch (and the MLX alternative).
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))
    ))]
    #[test]
    fn a_cuda_build_with_the_switch_off_names_cuda_decode() {
        use std::path::PathBuf;
        let options = FlashOptions {
            manifest: Some(PathBuf::from("/does/not/exist/download-manifest.json")),
            cache_limit_bytes: Some(1024),
            cuda_decode: Some(false),
            ..FlashOptions::default()
        };
        let text = message(start(Some(&options), &FlashEnv::default()));
        assert!(text.contains("cuda_decode"), "{text}");
    }

    fn assert_loop_step_opt_in_outcome(result: Result<(), EngError>, has_gguf: bool) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if has_gguf {
            match result {
                Err(EngError::Checkpoint(text)) => {
                    assert!(text.contains("matches no model of the family"), "{text}");
                }
                other => panic!("expected LoopStep qwen4_step_plan Checkpoint, got {other:?}"),
            }
        } else {
            let text = message(result);
            assert!(
                text.contains("FIFI_QWEN4_LOOP_STEP=1") && text.contains("GGUF"),
                "{text}"
            );
        }

        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            let _ = has_gguf;
            let text = message(result);
            assert!(
                text.contains("FIFI_QWEN4_LOOP_STEP=1") && text.contains("native-cuda"),
                "{text}"
            );
        }
    }

    #[test]
    fn loop_step_selector_states_through_start_engine_resolved() {
        let small = super::super::load::gguf::smallmodel::write_small(7);
        let cuda_off = FlashOptions {
            cuda_decode: Some(false),
            ..FlashOptions::default()
        };

        // Unset, empty, whitespace, and explicit rollback stay off and reach the pack check.
        for off in [None, Some(""), Some("   "), Some("0"), Some(" 0 ")] {
            let env = FlashEnv {
                loop_step_env: off.map(Into::into),
                ..FlashEnv::default()
            };
            let text = message(start(None, &env));
            assert!(
                text.starts_with("engine config: manifest is missing"),
                "value {off:?}: {text}"
            );
        }

        // Malformed values fail closed before opening any model or pack manifest.
        for bad in ["yes", "true", "2", "off"] {
            let env = FlashEnv {
                loop_step_env: Some(bad.into()),
                ..FlashEnv::default()
            };
            let text = message(start(None, &env));
            assert!(
                text.contains(super::super::cuda_loop_step::LOOP_STEP_ENV)
                    && text.contains(&format!("{bad:?}")),
                "value {bad:?}: {text}"
            );
        }

        // Explicit opt-in ("1" and whitespace-padded " 1 ") routes to LoopStep.
        for on in ["1", " 1 "] {
            let env = FlashEnv {
                loop_step_env: Some(on.into()),
                ..FlashEnv::default()
            };
            assert_loop_step_opt_in_outcome(start(None, &env), false);
            let res = start_engine_resolved(
                small.dir.path(),
                small.dir.path(),
                Some(&cuda_off),
                &env,
                false,
                None,
                None,
            )
            .map(|_| ());
            assert_loop_step_opt_in_outcome(res, true);
        }
    }

    #[cfg(unix)]
    #[test]
    fn loop_step_selector_rejects_non_utf8_through_start_engine_resolved() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let env = FlashEnv {
            loop_step_env: Some(OsString::from_vec(vec![0xff])),
            ..FlashEnv::default()
        };
        let text = message(start(None, &env));
        assert!(
            text.contains(super::super::cuda_loop_step::LOOP_STEP_ENV)
                && text.contains("not valid UTF-8"),
            "{text}"
        );
    }

    #[test]
    fn loop_step_and_gguf_selectors_interact_through_start_engine_resolved() {
        let small = super::super::load::gguf::smallmodel::write_small(7);
        let dir = small.dir.path();
        let cuda_off = FlashOptions {
            cuda_decode: Some(false),
            ..FlashOptions::default()
        };
        let run = |env: &FlashEnv| {
            start_engine_resolved(dir, dir, Some(&cuda_off), env, false, None, None).map(|_| ())
        };

        // LoopStep=1 takes precedence before gguf_serve or gguf_opt_in are checked.
        let loop_first = FlashEnv {
            loop_step_env: Some("1".into()),
            gguf_serve: Some("yes".into()),
            gguf_start: Some("yes".into()),
            ..FlashEnv::default()
        };
        assert_loop_step_opt_in_outcome(run(&loop_first), true);

        // Malformed LoopStep fails closed before gguf_serve or gguf_opt_in run.
        let bad_loop = FlashEnv {
            loop_step_env: Some("yes".into()),
            gguf_serve: Some("1".into()),
            gguf_start: Some("1".into()),
            ..FlashEnv::default()
        };
        let text = message(run(&bad_loop));
        assert!(
            text.contains(super::super::cuda_loop_step::LOOP_STEP_ENV) && text.contains("\"yes\""),
            "{text}"
        );

        // LoopStep=0 falls through to the GGUF routes.
        let staged = FlashEnv {
            loop_step_env: Some("0".into()),
            gguf_serve: Some("1".into()),
            ..FlashEnv::default()
        };
        let malformed_opt_in = FlashEnv {
            loop_step_env: Some("0".into()),
            gguf_start: Some("yes".into()),
            ..FlashEnv::default()
        };
        let serve_zero = FlashEnv {
            loop_step_env: Some("0".into()),
            gguf_serve: Some("0".into()),
            ..FlashEnv::default()
        };

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            // start_staged::plan emits the shorter cuda_decode refusal.
            assert_eq!(
                message(run(&staged)),
                "engine config: the Flash-Next CUDA decoder is off; set flash_next.cuda_decode to true to serve on a card"
            );
            // Live behavior: gguf_opt_in() treats any value other than "1" as false.
            let opt_in_text = message(run(&malformed_opt_in));
            assert!(
                opt_in_text.contains("cuda_decode") && opt_in_text.contains("MLX"),
                "{opt_in_text}"
            );
            // Live behavior: gguf_serve_text() refuses "0" instead of treating it as disabled.
            let serve_zero_text = message(run(&serve_zero));
            assert!(
                serve_zero_text.contains(super::super::settings::GGUF_SERVE)
                    && serve_zero_text.contains("\"0\""),
                "{serve_zero_text}"
            );
            // Live behavior: pack_start still evaluates gguf_serve() eagerly on a manifest dir.
            let pack = tempfile::tempdir().expect("tempdir");
            std::fs::write(pack.path().join("download-manifest.json"), "{}").expect("manifest");
            let bad_serve = FlashEnv {
                loop_step_env: Some("0".into()),
                gguf_serve: Some("yes".into()),
                ..FlashEnv::default()
            };
            let pack_text = message(
                start_engine_resolved(
                    pack.path(),
                    pack.path(),
                    None,
                    &bad_serve,
                    false,
                    None,
                    None,
                )
                .map(|_| ()),
            );
            assert!(
                pack_text.contains(super::super::settings::GGUF_SERVE)
                    && pack_text.contains("\"yes\""),
                "{pack_text}"
            );
        }

        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        for env in [&staged, &malformed_opt_in, &serve_zero] {
            let text = message(run(env));
            assert!(
                text.starts_with("engine config: manifest is missing"),
                "{text}"
            );
        }
    }
}
