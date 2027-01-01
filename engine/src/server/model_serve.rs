//! `fifisrv serve --model <path>`: the simplified startup.
//!
//! A front end, not a second loader. Discovery reads the directory the way `capability::inspect`
//! already does. The chosen settings go into a normal in-memory `Config` that enters the exact
//! `--config` path, so validation, admission, and serving are the existing ones. The GPU is never
//! probed here. A failed diagnostic CUDA query latches the backend terminal for the rest of the
//! process (`capability::probe`). Thus device feasibility is left to the load-time admission
//! ledger, which is authoritative anyway.
//!
//! Selection rules: the family comes from `config.json`'s `model_type` or a GGUF architecture (only
//! the latter for a named file). An explicit `--family` can also select a supported family. The
//! weight format is `gguf` with a GGUF present (the qualified default — an EXL3-only directory
//! serves `exl3` with its experimental acknowledgement printed, never silently). No experimental
//! feature is armed by this path: every other option is the resolver's own documented default.

use std::path::{Path, PathBuf};

use crate::capability::probe::{CompiledBackends, HardwareFacts};
use crate::capability::{Probe, describe_error, inspect, preflight};
use crate::family::inkling::inkling2_mini;
use crate::family::nemochonk;
use crate::family::qwen::qwen36::{
    factory::{DENSE_FAMILY, FAMILY as Q36_FAMILY},
    settings::Q36Options,
};
use crate::family::qwen::sensenova;
use crate::family::serve_config::{
    EngineConfig, check_nemochonk_tokenizer_path, check_sensenova_tokenizer_path,
    default_tokenizer_dir,
};
use crate::server::config::{Config, StartupError};
#[cfg(test)]
use crate::server::config::{MINICPM5_FAMILY, RAON1_FAMILY};

/// Whether a family's engine entry carries the Qwen3.6 options block (the Qwen3.6 families). Every
/// other family starts from a bare entry.
pub(crate) fn uses_qwen36_options(family: &str) -> bool {
    matches!(family, Q36_FAMILY | DENSE_FAMILY)
}

/// Whether `serve --model` and `POST /v1/engines` accept an explicit `context_limit` for `family`.
pub(crate) fn supports_runtime_context_limit(family: &str) -> bool {
    crate::family::registry::supports_runtime_context_limit(family)
}

/// The `kv_dtype` values accepted by `serve --model` and `POST /v1/engines` for `family`.
pub(crate) fn supported_runtime_kv_dtypes(family: &str) -> &'static [&'static str] {
    crate::family::registry::supported_runtime_kv_dtypes(family)
}

/// Authoritative runtime start capabilities for every family `serve --model` / `POST /v1/engines`
/// can derive, keyed by family name for `GET /v1/system`.
pub(crate) fn runtime_launch_families() -> Vec<(&'static str, bool, &'static [&'static str])> {
    crate::family::registry::runtime_launch_families()
}

/// The listen address of a simplified startup, matching the shipped configurations (loopback).
/// `listen_address` rejects anything else.
const DEFAULT_LISTEN: &str = "127.0.0.1:18791";

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ModelServeArgs {
    pub(crate) model_dir: PathBuf,
    pub(crate) tokenizer_dir: Option<PathBuf>,
    pub(crate) family: Option<String>,
    pub(crate) context_limit: Option<u32>,
    pub(crate) kv_dtype: Option<String>,
    pub(crate) listen: Option<String>,
    pub(crate) web_dir: Option<PathBuf>,
    pub(crate) web_auto: bool,
    pub(crate) print_config: bool,
    pub(crate) slo_mode: Option<String>,
    pub(crate) slo_ttft_ms: Option<f64>,
    pub(crate) slo_tpot_ms: Option<f64>,
    pub(crate) slo_prefill_chunk: Option<usize>,
    pub(crate) slo_adaptive_chunk: bool,
    pub(crate) slo_itl_target_ms: Option<f64>,
}

/// Parse the arguments of the simplified startup (`serve`, with or without `--model`). The flag set
/// is the preflight candidate surface plus the serving address and `--print-config`. Anything else
/// is a usage error, not a guess.
pub(crate) fn parse_args(args: &[String]) -> Result<ModelServeArgs, StartupError> {
    let mut parsed = ModelServeArgs::default();
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        parse_flag(&mut parsed, flag, args, &mut index)?;
        index += 1;
    }
    validate_combined_slo(&parsed)?;
    // Flag values that need no model are refused here, before anything is resolved and long
    // before a hub name could download: a bad `--kv`, `--listen` or `--context` is the user's
    // typo, not a property of the model.
    validate_flag_values(&parsed)?;
    // No `--model` is the default start: `resolve_model_dir` chooses a local model.
    Ok(parsed)
}

fn flag_value(flag: &str, args: &[String], index: usize) -> Result<String, StartupError> {
    args.get(index)
        .cloned()
        .ok_or_else(|| StartupError(format!("serve --model: {flag} needs a value\n{USAGE}")))
}

fn parse_slo_ms_flag(
    flag: &str,
    text: &str,
    min_value: f64,
    inclusive: bool,
) -> Result<f64, StartupError> {
    let ms: f64 = text.parse().map_err(|_| {
        let msg = if inclusive {
            format!("serve --model: {flag} needs a number of ms >= {min_value}, got {text:?}")
        } else {
            format!("serve --model: {flag} needs a positive number of ms, got {text:?}")
        };
        StartupError(msg)
    })?;
    let valid = if inclusive {
        ms.is_finite() && ms >= min_value
    } else {
        ms.is_finite() && ms > min_value
    };
    if !valid {
        let msg = if inclusive {
            format!("serve --model: {flag} must be finite and >= {min_value}, got {text:?}")
        } else {
            format!("serve --model: {flag} must be positive and finite, got {text:?}")
        };
        return Err(StartupError(msg));
    }
    Ok(ms)
}

fn parse_flag(
    parsed: &mut ModelServeArgs,
    flag: &str,
    args: &[String],
    index: &mut usize,
) -> Result<(), StartupError> {
    match flag {
        "--model" => {
            *index += 1;
            parsed.model_dir = PathBuf::from(flag_value("--model", args, *index)?);
        }
        "--tokenizer-dir" => {
            *index += 1;
            parsed.tokenizer_dir =
                Some(PathBuf::from(flag_value("--tokenizer-dir", args, *index)?));
        }
        "--family" => {
            *index += 1;
            parsed.family = Some(flag_value("--family", args, *index)?);
        }
        "--context" => {
            *index += 1;
            let text = flag_value("--context", args, *index)?;
            parsed.context_limit = Some(text.parse().map_err(|_| {
                StartupError(format!(
                    "serve --model: --context needs a token count, got {text:?}"
                ))
            })?);
        }
        "--kv" => {
            *index += 1;
            parsed.kv_dtype = Some(flag_value("--kv", args, *index)?);
        }
        "--listen" => {
            *index += 1;
            parsed.listen = Some(flag_value("--listen", args, *index)?);
        }
        "--web" => parsed.web_auto = true,
        "--web-dir" => {
            *index += 1;
            parsed.web_dir = Some(PathBuf::from(flag_value("--web-dir", args, *index)?));
        }
        "--print-config" => parsed.print_config = true,
        "--slo-ttft-ms" => {
            *index += 1;
            let text = flag_value("--slo-ttft-ms", args, *index)?;
            parsed.slo_ttft_ms = Some(parse_slo_ms_flag("--slo-ttft-ms", &text, 0.0, false)?);
        }
        "--slo-tpot-ms" => {
            *index += 1;
            let text = flag_value("--slo-tpot-ms", args, *index)?;
            parsed.slo_tpot_ms = Some(parse_slo_ms_flag("--slo-tpot-ms", &text, 0.0, false)?);
        }
        "--slo-prefill-chunk" => {
            *index += 1;
            let text = flag_value("--slo-prefill-chunk", args, *index)?;
            let chunk: usize = text.parse().map_err(|_| {
                StartupError(format!(
                    "serve --model: --slo-prefill-chunk needs a positive token count, got {text:?}"
                ))
            })?;
            if chunk == 0 {
                return Err(StartupError(
                    "serve --model: --slo-prefill-chunk must be at least 1".to_string(),
                ));
            }
            parsed.slo_prefill_chunk = Some(chunk);
        }
        "--slo-mode" => {
            *index += 1;
            let text = flag_value("--slo-mode", args, *index)?;
            crate::sched::slo::SloMode::parse(&text)
                .map_err(|reason| StartupError(format!("serve --model: {reason}")))?;
            parsed.slo_mode = Some(text);
        }
        "--slo-adaptive-chunk" => parsed.slo_adaptive_chunk = true,
        "--slo-itl-target-ms" => {
            *index += 1;
            let text = flag_value("--slo-itl-target-ms", args, *index)?;
            parsed.slo_itl_target_ms =
                Some(parse_slo_ms_flag("--slo-itl-target-ms", &text, 10.0, true)?);
            parsed.slo_adaptive_chunk = true;
        }
        other => {
            return Err(StartupError(format!(
                "serve --model: unknown flag {other:?}\n{USAGE}"
            )));
        }
    }
    Ok(())
}

// Validate combined SLO flags up front (e.g., --slo-mode enforce without deadlines).
fn validate_combined_slo(parsed: &ModelServeArgs) -> Result<(), StartupError> {
    if parsed.slo_mode.is_some()
        || parsed.slo_ttft_ms.is_some()
        || parsed.slo_tpot_ms.is_some()
        || parsed.slo_prefill_chunk.is_some()
        || parsed.slo_adaptive_chunk
        || parsed.slo_itl_target_ms.is_some()
    {
        let opts = crate::family::serve_config::SloOptions {
            mode: parsed.slo_mode.clone(),
            ttft_ms: parsed.slo_ttft_ms,
            tpot_ms: parsed.slo_tpot_ms,
            prefill_chunk: parsed.slo_prefill_chunk,
            adaptive_chunk: parsed.slo_adaptive_chunk,
            itl_target_ms: parsed.slo_itl_target_ms,
        };
        opts.try_to_slo_config()
            .map_err(|reason| StartupError(format!("serve --model: {reason}")))?;
    }
    Ok(())
}

/// The argument values whose validity does not depend on the model: the KV format, the listen
/// address and a positive context. The listen address follows the configuration path's own rule.
/// Family-specific support (`--kv` on a family that has no KV option) is refused later, after the
/// family is known.
fn validate_flag_values(args: &ModelServeArgs) -> Result<(), StartupError> {
    if let Some(kv) = args.kv_dtype.as_deref()
        && !matches!(kv, "f32" | "bf16" | "q8")
    {
        return Err(StartupError(format!(
            "serve --model: --kv needs one of f32, bf16, q8, got {kv:?}"
        )));
    }
    if let Some(listen) = args.listen.as_deref() {
        // A simplified start never opts in to a non-loopback listen.
        super::config::listen_address_of(listen, false)?;
    }
    if let Some(context) = args.context_limit
        && context == 0
    {
        return Err(StartupError(
            "serve --model: --context needs a positive token count, got 0".to_string(),
        ));
    }
    Ok(())
}

pub(crate) const USAGE: &str = "usage: fifisrv serve [--model <dir|file.gguf|name|org/repo[:QUANT]>] [--tokenizer-dir <dir>] [--family <name>] [--context <n>] [--kv f32|q8|bf16] [--listen <addr>] [--slo-mode off|observe|enforce|auto] [--slo-ttft-ms <ms>] [--slo-tpot-ms <ms>] [--slo-prefill-chunk <n>] [--slo-adaptive-chunk] [--slo-itl-target-ms <ms>] [--web | --web-dir <dir>] [--print-config]";

/// For `--web`, locates a built `web/dist` directory relative to cwd or the running binary.
fn discover_web_dir() -> Result<PathBuf, StartupError> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("web").join("dist"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("web").join("dist"));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("web"));
        let mut ancestor = dir;
        for _ in 0..4 {
            candidates.push(ancestor.join("web").join("dist"));
            let Some(parent) = ancestor.parent() else {
                break;
            };
            ancestor = parent;
        }
    }
    for candidate in &candidates {
        if candidate.join("index.html").is_file() {
            return Ok(candidate.clone());
        }
    }
    Err(StartupError(
        "serve --web: could not find a built web/dist/index.html; run `npm run build` in web/ or pass `--web-dir <path>`"
            .into(),
    ))
}

fn resolve_web_dir(args: &ModelServeArgs) -> Result<Option<PathBuf>, StartupError> {
    if let Some(dir) = &args.web_dir {
        if dir.as_os_str().is_empty() {
            return Err(StartupError(
                "serve --web-dir: path must not be empty".into(),
            ));
        }
        return Ok(Some(dir.clone()));
    }
    if args.web_auto {
        return Ok(Some(discover_web_dir()?));
    }
    Ok(None)
}

/// What discovery chose: the family, the weight format, and the
/// options that carry them. Every other option stays the resolver's
/// own default — nothing experimental is armed here.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Discovered {
    pub(crate) family: String,
    pub(crate) weight_format: &'static str,
    pub(crate) qwen36: Option<Q36Options>,
    pub(crate) tokenizer_dir: PathBuf,
}

/// Inspect the model path and choose family, format, and options. Pure filesystem evidence. No
/// preflight, no probing.
fn discover(args: &ModelServeArgs) -> Result<Discovered, StartupError> {
    let default_tokenizer = default_tokenizer_dir(&args.model_dir);
    // Discovery does not use tokenizer files. Leave any tokenizer override unread until
    // the family's options have been checked.
    let inspection = inspect::inspect(&args.model_dir, &default_tokenizer)
        .map_err(|error| StartupError(describe_error(&error)))?;

    let has_gguf = !inspection.gguf_files.is_empty();
    let has_safetensors = inspection.safetensors_files > 0;
    if !has_gguf && !has_safetensors {
        return Err(StartupError(format!(
            "serve --model: no .gguf or .safetensors weight files in {}",
            args.model_dir.display()
        )));
    }

    let family = select_family(args, &inspection)?;
    if family == sensenova::FAMILY {
        if let Some(tokenizer) = args.tokenizer_dir.as_deref() {
            check_sensenova_tokenizer_path(&args.model_dir, tokenizer).map_err(|error| {
                StartupError(format!("serve --model: --tokenizer-dir: {error}"))
            })?;
        }
        if !inspection
            .gguf_files
            .iter()
            .any(|file| file.architecture.as_deref() == Some(sensenova::ARCHITECTURE))
        {
            return Err(StartupError(format!(
                "serve --model: {} has no GGUF weights with architecture sensenova_loop",
                args.model_dir.display()
            )));
        }
    }
    if family == sensenova::decision::FAMILY {
        if let Some(tokenizer) = args.tokenizer_dir.as_deref() {
            check_sensenova_tokenizer_path(&args.model_dir, tokenizer).map_err(|error| {
                StartupError(format!("serve --model: --tokenizer-dir: {error}"))
            })?;
        }
        if !inspection
            .gguf_files
            .iter()
            .any(|file| file.decision_type.as_deref() == Some(sensenova::decision::KIND))
        {
            return Err(StartupError(format!(
                "serve --model: {} has no GGUF weights with decision.type={}",
                args.model_dir.display(),
                sensenova::decision::KIND
            )));
        }
    }
    let has_nemochonk_gguf = inspection
        .gguf_files
        .iter()
        .any(|file| file.architecture.as_deref() == Some(nemochonk::ARCHITECTURE));
    if family == nemochonk::FAMILY {
        if let Some(tokenizer) = args.tokenizer_dir.as_deref() {
            check_nemochonk_tokenizer_path(&args.model_dir, tokenizer).map_err(|error| {
                StartupError(format!("serve --model: --tokenizer-dir: {error}"))
            })?;
        }
        if !has_nemochonk_gguf && !inspection.has_nemochonk_checkpoint() {
            return Err(StartupError(format!(
                "serve --model: {} has no GGUF weights with architecture nemochonk and no consolidated safetensors checkpoint",
                args.model_dir.display()
            )));
        }
    }
    refuse_non_qwen36_flags(&family, args)?;
    let weight_format = if family == inkling2_mini::FAMILY {
        if !inspection.has_inkling_safetensors() && inspection.inkling_ggufs().next().is_some() {
            "gguf"
        } else {
            "safetensors"
        }
    } else if family == sensenova::FAMILY || family == sensenova::decision::FAMILY {
        "gguf"
    } else if family == nemochonk::FAMILY {
        if has_nemochonk_gguf {
            "gguf"
        } else {
            "safetensors"
        }
    } else {
        select_weight_format(has_gguf, has_safetensors)
    };

    let qwen36 = uses_qwen36_options(&family).then(|| Q36Options {
        // An MLX pack has no weight format member: the MLX arm reads the safetensors shards as
        // they are.
        weight_format: (weight_format != MLX_WEIGHTS).then(|| weight_format.to_string()),
        context_limit: args.context_limit,
        kv_dtype: args.kv_dtype.clone(),
        ..Q36Options::default()
    });
    let tokenizer_dir = args.tokenizer_dir.clone().unwrap_or_else(|| {
        if family == nemochonk::FAMILY {
            crate::family::gguf_select::directory_of(&args.model_dir)
        } else {
            default_tokenizer
        }
    });
    Ok(Discovered {
        family,
        weight_format,
        qwen36,
        tokenizer_dir,
    })
}

/// A `--model` argument that names an existing path is that path. Anything else shaped like
/// `org/repo` resolves to the hub cache snapshot of its `main` ref. Anything else is left for
/// discovery to reject in its own words.
fn resolve_model_dir(args: &ModelServeArgs) -> Result<ModelServeArgs, StartupError> {
    if args.model_dir.as_os_str().is_empty() {
        return resolve_default_model(
            args,
            &super::local_models::Stores::from_env(),
            &|candidate| vet(candidate).map(|_| ()),
            &mut |line| eprintln!("{line}"),
        );
    }
    let text = args.model_dir.to_string_lossy();
    // A path that exists, or a link that points nowhere: the model check names what is wrong with
    // it (a dangling link) instead of reading its name as a store entry.
    if args.model_dir.exists() || std::fs::symlink_metadata(&args.model_dir).is_ok() {
        return Ok(args.clone());
    }
    // `org/repo` or `org/repo:QUANT`: the hub cache, then the hub itself.
    if let Some(wanted) = super::fetch_name::parse_wanted(&text) {
        return resolve_hub_name(args, &wanted);
    }

    if let Some(snapshot) = super::hf::cached_main_snapshot(&text) {
        eprintln!(
            "model: {text} resolved to the hub cache at {}",
            snapshot.display()
        );
        let mut resolved = args.clone();
        resolved.model_dir = snapshot;
        return Ok(resolved);
    }
    // A plain name: look in the local stores before saying it is not a directory.
    if super::local_models::is_plain_name(&text) {
        let stores = super::local_models::Stores::from_env();
        if let Some(found) = super::local_models::resolve(&text, &stores)? {
            eprintln!(
                "model: {text} resolved to {} in {}",
                found.dir.display(),
                found.store
            );
            let mut resolved = args.clone();
            resolved.model_dir = found.dir;
            return Ok(resolved);
        }
        return Err(StartupError(format!(
            "serve --model: nothing local is named {text} (looked in {}, {} and {}); download it first, for example from the model page of the web console or with `hf download <org/repo>`, or pass the directory",
            stores.models.display(),
            stores.ollama.display(),
            stores.hub.display()
        )));
    }
    Ok(args.clone())
}

/// `serve` with no `--model`: the most recently written model of the local stores that a family
/// serves. Models a family refuses are skipped, each with its reason. With none left, the error
/// says where to get one. The choice and how to name another are printed.
fn resolve_default_model(
    args: &ModelServeArgs,
    stores: &super::local_models::Stores,
    can_start: &dyn Fn(&ModelServeArgs) -> Result<(), StartupError>,
    say: &mut dyn FnMut(&str),
) -> Result<ModelServeArgs, StartupError> {
    let local = super::local_models::all(stores);
    let mut skipped: Vec<String> = Vec::new();
    for model in &local {
        let mut resolved = args.clone();
        resolved.model_dir = model.path.clone();
        match can_start(&resolved) {
            Ok(()) => {
                for line in &skipped {
                    say(line);
                }
                let passed_over = if skipped.is_empty() {
                    String::new()
                } else {
                    format!(
                        ", after passing over {} newer that could not start",
                        skipped.len()
                    )
                };
                say(&format!(
                    "model: no --model given; serving {} from {} (the newest of {} local{passed_over}); name another with --model <name>",
                    model.name,
                    model.store,
                    local.len()
                ));
                return Ok(resolved);
            }
            Err(error) => skipped.push(format!(
                "model: skipping {} ({}): {}",
                model.name,
                model.path.display(),
                error.0.lines().next().unwrap_or_default()
            )),
        }
    }
    let tried = if skipped.is_empty() {
        String::new()
    } else {
        format!("\n{}", skipped.join("\n"))
    };
    Err(StartupError(format!(
        "serve: no --model given and no model is stored locally that this engine serves (looked in {}, {} and {}){tried}\nname one: --model <org/repo> fetches a GGUF repo from the hub, --model <file.gguf> serves a file, or put a model in the models directory",
        stores.models.display(),
        stores.ollama.display(),
        stores.hub.display()
    )))
}

/// A hub repo name that is not a path: one quantization, chosen by the planner. The quantization
/// comes from the repo's cached snapshot, or from the hub for a cache with none that fits.
fn resolve_hub_name(
    args: &ModelServeArgs,
    wanted: &super::fetch_name::Wanted,
) -> Result<ModelServeArgs, StartupError> {
    let mut resolved = args.clone();
    let hub = std::sync::Arc::new(super::hf::HfHub::from_env());
    // The planner reads the machine once, and only when a choice needs it.
    let facts = std::cell::OnceCell::new();
    let measured = || facts.get_or_init(crate::capability::probe::probe);
    // The planner asks this of a stub that holds the real GGUF header before it downloads
    // anything: discovery (is the family one this build serves?) and the non-probing preflight
    // (does this build have a backend for it, and do the checkpoint's own checks pass?). A
    // refusal here costs one ranged header read, not a whole quantization.
    let accepts = |stub: &Path| {
        let mut stub_args = args_for_path(stub);
        if matches!(
            args.family.as_deref(),
            Some(sensenova::FAMILY | nemochonk::FAMILY)
        ) {
            stub_args.family.clone_from(&args.family);
        }
        let discovered = discover(&stub_args)?;
        let report = preflight_report(
            stub,
            &discovered.tokenizer_dir,
            &stub_args,
            &discovered.family,
        )?;
        refuse_unsupported(stub, &report)
    };
    let mut capacity_note = |line: &str| eprintln!("{line}");
    let mut fit = |stub: &Path| planned_fit(stub, measured(), &mut capacity_note);
    resolved.model_dir = super::fetch_name::resolve(
        &hub,
        wanted,
        super::fetch_name::Planner {
            accepts: &accepts,
            fit: &mut fit,
        },
        // `--print-config` prints a configuration; it never retrieves a model artifact. The
        // planner still reads the repo listing and the GGUF header, which is metadata.
        !args.print_config,
        &mut |line| eprintln!("{line}"),
    )?;
    Ok(resolved)
}

fn args_for_path(path: &Path) -> ModelServeArgs {
    ModelServeArgs {
        model_dir: path.to_path_buf(),
        ..ModelServeArgs::default()
    }
}

/// Whether the shared planner plans the stub's weights fully resident on this host's card at the
/// default context: the preflight estimate's own fit. A plan with no estimate is not resident. A
/// preflight that cannot run is an error.
fn planned_fit(
    stub: &Path,
    facts: &HardwareFacts,
    note: &mut dyn FnMut(&str),
) -> Result<super::fetch_name::Fit, StartupError> {
    use super::fetch_name::Fit;
    let report = preflight::preflight(stub, stub, &preflight::Candidate::default(), facts)
        .map_err(|error| StartupError(describe_error(&error)))?;
    // One line per candidate the planner weighs, from the same estimate the fit call reads: what
    // fits, at which context, and how many sequences that context could hold. The sequences are
    // a proposal; load-time admission decides.
    if let Some(estimate) = &report.estimate {
        note(&format!(
            "capacity: {} at context {}; about {} sequence(s) at that context (a proposal; load-time admission decides)",
            match estimate.fit {
                preflight::ResourceFit::Fits => "fits",
                preflight::ResourceFit::DoesNotFit => "does not fit",
                preflight::ResourceFit::Unknown => "fit unknown",
            },
            estimate.context_limit,
            estimate
                .largest_fitting_sequences
                .map(|sequences| sequences.to_string())
                .unwrap_or_else(|| "an unknown number of".to_string()),
        ));
    }
    Ok(match report.estimate {
        Some(estimate) if estimate.fit == preflight::ResourceFit::Fits => Fit::Resident,
        _ => Fit::NotResident,
    })
}

/// A model that a family serves and the preflight passes, before anything is printed.
struct Vetted {
    args: ModelServeArgs,
    discovered: Discovered,
    report: preflight::PreflightReport,
    /// The GGUF SenseNova serves, which is both its weights and its tokenizer. Other families
    /// have none.
    embedded: Option<PathBuf>,
}

/// Discovery and the preflight of a serving process: every check that needs no device. CUDA facts
/// stay deliberately unavailable (the module docs). Host facts are a /proc read the system endpoint
/// already does per request. An unsupported verdict is the error. The non-probing preflight of one
/// model path: the same report `fifisrv check` prints, with the family the discovery named. `vet`
/// runs it after resolution. The hub planner runs it on a header stub before any download. Thus
/// both refuse a model this build cannot serve with the same text.
fn preflight_report(
    model_path: &Path,
    tokenizer_path: &Path,
    args: &ModelServeArgs,
    family: &str,
) -> Result<preflight::PreflightReport, StartupError> {
    let facts = HardwareFacts {
        backends: CompiledBackends::of_this_build(),
        cuda: no_cuda_facts(),
        host: crate::capability::probe::probe_host(),
    };
    let candidate = preflight::Candidate {
        family: Some(family.to_string()),
        context_limit: args.context_limit,
        kv_dtype: args.kv_dtype.clone(),
        prefill_rows: None,
    };
    preflight::preflight(model_path, tokenizer_path, &candidate, &facts)
        .map_err(|error| StartupError(describe_error(&error)))
}

/// The refusal for a report this build cannot serve, in the `serve --model` voice.
fn refuse_unsupported(
    path: &Path,
    report: &preflight::PreflightReport,
) -> Result<(), StartupError> {
    if report.verdict == preflight::Verdict::Unsupported {
        return Err(StartupError(format!(
            "serve --model: this build cannot serve {}:\n{}next: {}",
            path.display(),
            failed_checks(report),
            report.next_step
        )));
    }
    Ok(())
}

fn vet(args: &ModelServeArgs) -> Result<Vetted, StartupError> {
    let discovered = discover(args)?;
    // SenseNova uses the selected GGUF for both weights and tokenizer, even for directory
    // input with external tokenizer files or other GGUF families beside it.
    let embedded = if discovered.family == sensenova::FAMILY {
        Some(
            sensenova::serve::select_gguf(&args.model_dir)
                .map_err(|error| StartupError(describe_error(&error)))?,
        )
    } else if discovered.family == sensenova::decision::FAMILY {
        Some(
            sensenova::decision::select_gguf(&args.model_dir)
                .map_err(|error| StartupError(describe_error(&error)))?,
        )
    } else if discovered.family == nemochonk::FAMILY {
        match nemochonk::serve::select_gguf(&args.model_dir) {
            Ok(file) => Some(file),
            Err(_) if nemochonk::serve::has_checkpoint(&args.model_dir) => None,
            Err(error) => return Err(StartupError(describe_error(&error))),
        }
    } else {
        None
    };
    let model_path = embedded.as_deref().unwrap_or(&args.model_dir);
    let tokenizer_path = if discovered.family == nemochonk::FAMILY {
        &discovered.tokenizer_dir
    } else {
        embedded.as_deref().unwrap_or(&discovered.tokenizer_dir)
    };
    let report = preflight_report(model_path, tokenizer_path, args, &discovered.family)?;
    refuse_unsupported(&args.model_dir, &report)?;
    Ok(Vetted {
        args: args.clone(),
        discovered,
        report,
        embedded,
    })
}

/// Discover the model, run the non-probing preflight, and build the
/// in-memory `Config` for the existing serve path. Prints the chosen
/// configuration and any qualification acknowledgement before the
/// engines start.
pub(crate) fn build_config(args: &ModelServeArgs) -> Result<Config, StartupError> {
    // Resolve `--web` / `--web-dir` up front so a missing frontend build fails before any download.
    let web_dir = resolve_web_dir(args)?;
    // Refused before the resolution: a hub name would download the whole quant first.
    if let Some(family) = args.family.as_deref()
        && matches!(
            family,
            sensenova::FAMILY | sensenova::decision::FAMILY | nemochonk::FAMILY
        )
    {
        refuse_non_qwen36_flags(family, args)?;
    }
    // An `org/repo` id names a hub-cache download (the GUI's model
    // page, or `hf download`); a literal existing path always wins.
    let mut args = resolve_model_dir(args)?;
    args.web_dir = web_dir;
    let Vetted {
        args,
        discovered,
        report,
        embedded,
    } = vet(&args)?;
    match report.verdict {
        preflight::Verdict::Experimental => {
            eprintln!(
                "qualification: EXPERIMENTAL — the quality gates for this configuration have not passed; serving it because serve --model prints this acknowledgement"
            );
            eprint!("{}", warned_checks(&report));
        }
        _ => eprint!("{}", warned_checks(&report)),
    }

    let backend = if discovered.family == nemochonk::FAMILY {
        if discovered.weight_format == "gguf" && nemochonk::serve::cuda_enabled_for_gguf() {
            "cuda"
        } else {
            "cpu"
        }
    } else if discovered.family == sensenova::decision::FAMILY {
        sensenova::decision::planned_serve_backend()
    } else if embedded.is_some() {
        "cpu"
    } else {
        backend_name(crate::family::settings_types::backend_of_build())
    };
    eprintln!(
        "model: {} — family {}, {} weights, backend {backend}",
        args.model_dir.display(),
        discovered.family,
        discovered.weight_format,
    );
    if embedded.is_some() && discovered.family != nemochonk::FAMILY {
        eprintln!(
            "settings: embedded GGUF tokenizer; context and KV settings are set by the family"
        );
    } else if discovered.family == nemochonk::FAMILY {
        eprintln!(
            "settings: official Tekken tokenizer asset {}; context and KV settings are set by the family",
            discovered.tokenizer_dir.join("tekken.json").display()
        );
    } else if discovered.qwen36.is_some() {
        eprintln!(
            "settings: the family defaults for context and KV dtype (override with --context, --kv); memory feasibility is decided at load by the runtime admission ledger — 'fifisrv check {}' prints the full preflight",
            args.model_dir.display()
        );
    }

    let mut config = config_from(&discovered, &args);
    if let Some(file) = embedded {
        config.engines[0].model_dir = file.clone();
        if discovered.family != nemochonk::FAMILY {
            config.engines[0].tokenizer_dir = file;
        }
    }
    Ok(config)
}

/// Assemble the in-memory `Config` — the document a `--config` file
/// would carry, headed for the identical serve path.
fn config_from(discovered: &Discovered, args: &ModelServeArgs) -> Config {
    let inkling = discovered.family == inkling2_mini::FAMILY;
    let simplified = !inkling && uses_qwen36_options(&discovered.family);
    let mut config = bare_config(args, &discovered.family);
    let engine = &mut config.engines[0];
    engine.tokenizer_dir = discovered.tokenizer_dir.clone();
    if simplified {
        engine.id = "q36".to_string();
        engine.qwen36 = discovered.qwen36.clone();
    }
    if inkling {
        engine.id = "inkling".to_string();
        engine.context_limit = args.context_limit;
    }
    config
}

/// The configuration a supervised worker reads for a family that has no simplified startup
/// (Flash-Next): the bare entry a `--config` file carries. In the entry, the family is named rather
/// than detected, and every option is left to its default. `serve --model` still refuses such a
/// family on its own, because a command line has nothing to name it by.
pub(crate) fn bare_config(args: &ModelServeArgs, family: &str) -> Config {
    Config {
        listen: args
            .listen
            .clone()
            .unwrap_or_else(|| DEFAULT_LISTEN.to_string()),
        api_key_env: super::DEFAULT_API_KEY_ENV.to_string(),
        // A simplified start stays loopback-only.
        allow_lan: false,
        tenant_keys_env: Default::default(),
        tenant_namespaces: Default::default(),
        // Unset, so the family default decides (`serve_config::default_prefix_reuse`): the qualified
        // paths - Qwen3.6 and Bolt on CUDA, Qwen3.6 on Apple Silicon MLX when host memory fits -
        // come on by themselves, and every other family stays off. An explicit `false` in a
        // printed configuration is the rollback.
        prefix_reuse: None,
        sample_trace: false,
        supervised_engines: false,
        residency: None,
        web_dir: args.web_dir.clone(),
        engines: vec![EngineConfig {
            id: family.to_string(),
            model_dir: args.model_dir.clone(),
            tokenizer_dir: args
                .tokenizer_dir
                .clone()
                .unwrap_or_else(|| args.model_dir.clone()),
            family: family.to_string(),
            backend: None,
            model: None,
            context_limit: (!uses_qwen36_options(family) && supports_runtime_context_limit(family))
                .then_some(args.context_limit)
                .flatten(),
            think_replay: None,
            notice_toolwrap: None,
            spell_check: None,
            spell_check_terms: None,
            kv_cache: None,
            prefix_reuse: None,
            slo: (args.slo_mode.is_some()
                || args.slo_ttft_ms.is_some()
                || args.slo_tpot_ms.is_some()
                || args.slo_prefill_chunk.is_some()
                || args.slo_adaptive_chunk
                || args.slo_itl_target_ms.is_some())
            .then_some(crate::family::serve_config::SloOptions {
                mode: args.slo_mode.clone(),
                ttft_ms: args.slo_ttft_ms,
                tpot_ms: args.slo_tpot_ms,
                prefill_chunk: args.slo_prefill_chunk,
                adaptive_chunk: args.slo_adaptive_chunk,
                itl_target_ms: args.slo_itl_target_ms,
            }),
            fake: None,
            flash_next: None,
            qwen36: None,
            nemotron: None,
            gemma4: None,
        }],
        raw_engines: Vec::new(),
    }
}

fn insert_slo_json(
    entry: &mut serde_json::Value,
    slo: Option<&crate::family::serve_config::SloOptions>,
) {
    use serde_json::json;
    let Some(slo) = slo else {
        return;
    };
    let mut slo_obj = serde_json::Map::new();
    if let Some(m) = &slo.mode {
        slo_obj.insert("mode".into(), json!(m));
    }
    if let Some(v) = slo.ttft_ms {
        slo_obj.insert("ttft_ms".into(), json!(v));
    }
    if let Some(v) = slo.tpot_ms {
        slo_obj.insert("tpot_ms".into(), json!(v));
    }
    if let Some(v) = slo.prefill_chunk {
        slo_obj.insert("prefill_chunk".into(), json!(v));
    }
    if slo.adaptive_chunk {
        slo_obj.insert("adaptive_chunk".into(), json!(true));
    }
    if let Some(v) = slo.itl_target_ms {
        slo_obj.insert("itl_target_ms".into(), json!(v));
    }
    if !slo_obj.is_empty() {
        entry["slo"] = json!(slo_obj);
    }
}

/// The exact JSON of the built configuration: the same document a
/// `--config` file would carry, so a printed configuration starts
/// identically (`Config::from_file` reads it back).
pub(crate) fn config_json(config: &Config) -> String {
    use serde_json::json;
    let engine = &config.engines[0];
    if !uses_qwen36_options(&engine.family) {
        let mut entry = json!({
            "id": engine.id,
            "family": engine.family,
            "model_dir": engine.model_dir.display().to_string(),
            "tokenizer_dir": engine.tokenizer_dir.display().to_string(),
        });
        if let Some(limit) = engine.context_limit {
            entry["context_limit"] = json!(limit);
        }
        insert_slo_json(&mut entry, engine.slo.as_ref());
        let mut document = json!({
            "listen": config.listen,
            "api_key_env": config.api_key_env,
            "engines": [entry],
        });
        // Unset is omitted rather than printed as null: the file then takes the family's qualified
        // default, and a reader does not have to know that `null` means "not specified".
        if let Some(prefix_reuse) = config.prefix_reuse {
            document["prefix_reuse"] = json!(prefix_reuse);
        }
        if let Some(web_dir) = &config.web_dir {
            document["web_dir"] = json!(web_dir.display().to_string());
        }
        return serde_json::to_string_pretty(&document).expect("the built config is valid JSON");
    }
    let mut q36 = serde_json::Map::new();
    if let Some(options) = &engine.qwen36 {
        if let Some(value) = &options.weight_format {
            q36.insert("weight_format".into(), json!(value));
        }
        if let Some(value) = options.context_limit {
            q36.insert("context_limit".into(), json!(value));
        }
        if let Some(value) = &options.kv_dtype {
            q36.insert("kv_dtype".into(), json!(value));
        }
    }
    let mut entry = json!({
        "id": engine.id,
        "family": engine.family,
        "model_dir": engine.model_dir.display().to_string(),
        "tokenizer_dir": engine.tokenizer_dir.display().to_string(),
    });
    if engine.qwen36.is_some() {
        entry["qwen36"] = json!(q36);
    } else if let Some(context_limit) = engine.context_limit {
        entry["context_limit"] = json!(context_limit);
    }
    insert_slo_json(&mut entry, engine.slo.as_ref());
    let mut document = json!({
        "listen": config.listen,
        "api_key_env": config.api_key_env,
        "engines": [entry],
    });
    // Unset is omitted rather than printed as null: the file then takes the family's qualified
    // default, and a reader does not have to know that `null` means "not specified".
    if let Some(prefix_reuse) = config.prefix_reuse {
        document["prefix_reuse"] = json!(prefix_reuse);
    }
    if let Some(web_dir) = &config.web_dir {
        document["web_dir"] = json!(web_dir.display().to_string());
    }
    serde_json::to_string_pretty(&document).expect("the built config is valid JSON")
}

/// The family `serve --model` would start for this directory, from
/// the same inspection and the same selection: `Err` carries the words
/// the CLI would refuse with. The hub cache listing uses it so its
/// "servable" badge cannot disagree with the loader.
pub(crate) fn servable_family(model_dir: &Path) -> Result<String, String> {
    let inspection =
        inspect::inspect(model_dir, model_dir).map_err(|error| describe_error(&error))?;
    if inspection.gguf_files.is_empty() && inspection.safetensors_files == 0 {
        return Err("no .gguf or .safetensors weight files".to_string());
    }
    select_family(&ModelServeArgs::default(), &inspection).map_err(|error| error.0)
}

/// The Flash-Next family for a directory that holds one of its packs, else `None`. To every other
/// test a pack is a Qwen3.8 snapshot, and `servable_family` finds no family of this build in it.
/// The model type the spec table gives Flash-Next is what names it.
pub(crate) fn flash_next_family(model_dir: &Path) -> Option<&'static str> {
    let inspection = inspect::inspect(model_dir, model_dir).ok()?;
    let spec = crate::family::qwen::identity::by_model_type(&inspection.config_model_types)?;
    (crate::family::qwen::identity::shape_of(spec) == crate::family::qwen::identity::Shape::Next)
        .then_some(crate::family::qwen::identity::Shape::Next.family())
}

/// The memory one engine of a downloaded snapshot needs, including the
/// preflight's closed-form cache and admission terms.
pub(crate) struct TierEstimate {
    pub(crate) vram_bytes: u64,
    pub(crate) ram_bytes: u64,
    pub(crate) disk_bytes: u64,
    pub(crate) basis: String,
}

pub(crate) fn estimate_tiers(model_dir: &Path, family: &str) -> Option<TierEstimate> {
    let facts = HardwareFacts {
        backends: CompiledBackends::of_this_build(),
        cuda: no_cuda_facts(),
        host: crate::capability::probe::probe_host(),
    };
    let candidate = preflight::Candidate {
        family: Some(family.to_string()),
        ..preflight::Candidate::default()
    };
    let report = preflight::preflight(model_dir, model_dir, &candidate, &facts).ok()?;
    let estimate = report.estimate?;
    let (weights, picked) =
        if family == crate::family::qwen::qwen36::factory::FAMILY && facts.backends.cuda {
            (estimate.weight_bytes, "the GGUF selected by preflight")
        } else {
            match crate::family::gguf_select::candidates(model_dir) {
                Ok((_, candidates)) if !candidates.is_empty() => {
                    (candidates[0].bytes, "the largest GGUF quantization on disk")
                }
                _ => (estimate.weight_bytes, "the checkpoint files on disk"),
            }
        };
    let other = estimate.total_bytes.saturating_sub(estimate.weight_bytes);
    Some(TierEstimate {
        vram_bytes: weights + other + estimate.admission_charges_bytes,
        ram_bytes: weights,
        disk_bytes: weights,
        basis: format!(
            "{picked} ({weights} bytes) plus the planner's cache, state and admission terms ({} bytes) at context {}",
            other + estimate.admission_charges_bytes,
            estimate.context_limit
        ),
    })
}

/// The flags only the Qwen3.6 options block carries, refused for every other family. Also
/// called before hub resolution for SenseNova, so an unusable combination fails before a
/// multi-gigabyte download instead of after it.
fn refuse_non_qwen36_flags(family: &str, args: &ModelServeArgs) -> Result<(), StartupError> {
    for (flag, given) in [
        (
            "--kv",
            args.kv_dtype.is_some() && supported_runtime_kv_dtypes(family).is_empty(),
        ),
        (
            "--context",
            args.context_limit.is_some() && !supports_runtime_context_limit(family),
        ),
    ] {
        if given {
            let hint = if matches!(
                family,
                sensenova::FAMILY | sensenova::decision::FAMILY | nemochonk::FAMILY
            ) {
                ""
            } else {
                "; write a --config file"
            };
            return Err(StartupError(format!(
                "serve --model: {flag} is not an option of the {family} family{hint}"
            )));
        }
    }
    Ok(())
}

fn select_family(
    args: &ModelServeArgs,
    inspection: &inspect::ModelInspection,
) -> Result<String, StartupError> {
    if let Some(family) = &args.family {
        if crate::family::registry::is_detectable_family(family)
            || family == sensenova::FAMILY
            || family == sensenova::decision::FAMILY
            || family == nemochonk::FAMILY
            || crate::family::registry::gguf_architecture_families().any(|(_, name)| name == family)
        {
            return Ok(family.clone());
        }
        return Err(StartupError(format!(
            "serve --model: family {family} has no simplified startup yet; write a --config file for it (engine/config/README.md). Detectable families: {}",
            detectable_names()
        )));
    }
    // The explicitly chosen file is authoritative even in a mixed model directory.
    if args.model_dir.is_file() && inspection.inkling_ggufs().next().is_some() {
        return Ok(inkling2_mini::FAMILY.into());
    }
    let mut matches: Vec<&str> = crate::family::registry::detectable_families()
        .filter(|(_, types)| {
            types
                .iter()
                .any(|t| inspection.config_model_types.iter().any(|seen| seen == t))
                || (types.contains(&inkling2_mini::MODEL_TYPE)
                    && inspection.inkling_ggufs().next().is_some())
        })
        .map(|(name, _)| name)
        .collect();
    // A directory with no `config.json` model_type is identified by the architecture its weights
    // file declares.
    if matches.is_empty() {
        matches = crate::family::registry::gguf_architecture_families()
            .filter(|(architecture, _)| {
                inspection
                    .gguf_files
                    .iter()
                    .any(|fact| fact.architecture.as_deref() == Some(*architecture))
            })
            .map(|(_, family)| family)
            .collect();
    }
    if matches.is_empty()
        && inspection
            .gguf_files
            .iter()
            .any(|fact| fact.decision_type.as_deref() == Some(sensenova::decision::KIND))
    {
        matches.push(sensenova::decision::FAMILY);
    }
    if matches.is_empty() && inspection.has_nemochonk_checkpoint() {
        matches.push(nemochonk::FAMILY);
    }
    match matches.pop() {
        Some(name) if matches.is_empty() => Ok(name.to_string()),
        _ => {
            let seen: Vec<&str> = inspection
                .gguf_files
                .iter()
                .filter_map(|fact| fact.architecture.as_deref())
                .collect();
            if inspection.config_model_types.is_empty()
                && seen.is_empty()
                && !inspection.gguf_files.is_empty()
            {
                return Err(StartupError(format!(
                    "serve --model: {} names no general.architecture, so no family can be chosen from it; known architectures: {}; pass --family (detectable families: {}) or write a --config file",
                    inspection.weights_path.display(),
                    crate::server::config::known_gguf_architectures(),
                    detectable_names()
                )));
            }
            if inspection.config_model_types.is_empty() && !seen.is_empty() {
                let why: String = seen
                    .iter()
                    .filter_map(|architecture| {
                        crate::server::config::gguf_architecture_note(architecture)
                    })
                    .map(|note| format!(" ({note})"))
                    .collect();
                return Err(StartupError(format!(
                    "serve --model: no family serves the GGUF architecture {}{why}; known architectures: {}; pass --family or write a --config file",
                    seen.join(", "),
                    crate::server::config::known_gguf_architectures()
                )));
            }
            Err(StartupError(format!(
                "serve --model: cannot identify the family from config.json (model_type {:?}); pass --family. Detectable families: {}",
                inspection.config_model_types,
                detectable_names()
            )))
        }
    }
}

/// The weight kind a build with the MLX backend reports for a directory of safetensors shards
/// and no GGUF file.
const MLX_WEIGHTS: &str = "mlx";

/// Whether this build serves from the MLX backend (Apple Silicon with `native-mlx`).
const MLX_BUILD: bool = cfg!(all(
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
));

fn select_weight_format(has_gguf: bool, has_safetensors: bool) -> &'static str {
    if has_gguf {
        if has_safetensors {
            eprintln!(
                "weights: the directory holds GGUF and safetensors shards; serving the GGUF file (Qwen3.6 on CUDA serves GGUF only)"
            );
        }
        "gguf"
    } else if MLX_BUILD {
        MLX_WEIGHTS
    } else {
        "exl3"
    }
}

fn detectable_names() -> String {
    crate::family::registry::detectable_families()
        .map(|(name, _)| name)
        .chain(std::iter::once(sensenova::FAMILY))
        .chain(std::iter::once(nemochonk::FAMILY))
        .chain(crate::family::registry::gguf_architecture_families().map(|(_, name)| name))
        .collect::<Vec<_>>()
        .join(", ")
}

fn backend_name(backend: crate::family::settings_types::Backend) -> &'static str {
    match backend {
        crate::family::settings_types::Backend::Mlx => "mlx",
        crate::family::settings_types::Backend::Cuda => "cuda",
    }
}

fn no_cuda_facts() -> crate::capability::probe::CudaFacts {
    let reason = "simplified startup does not probe the GPU (a failed diagnostic query latches the CUDA backend); the load-time admission ledger decides";
    crate::capability::probe::CudaFacts {
        device_count: Probe::Unavailable(reason.to_string()),
        first_device_integrated: Probe::Unavailable(reason.to_string()),
        first_device_free_bytes: Probe::Unavailable(reason.to_string()),
        first_device_total_bytes: Probe::Unavailable(reason.to_string()),
    }
}

fn failed_checks(report: &preflight::PreflightReport) -> String {
    report
        .checks
        .iter()
        .filter(|check| check.status == preflight::CheckStatus::Fail)
        .map(|check| format!("  {}: {}\n", check.name, check.detail))
        .collect()
}

fn warned_checks(report: &preflight::PreflightReport) -> String {
    report
        .checks
        .iter()
        .filter(|check| {
            check.status != preflight::CheckStatus::Pass
                && check.status != preflight::CheckStatus::Fail
        })
        .map(|check| format!("note: {}: {}\n", check.name, check.detail))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ModelServeArgs, discover, flash_next_family, parse_args, servable_family};
    use crate::family::qwen::qwen36::settings::Q36Options;
    use crate::server::config::Config;
    use std::path::{Path, PathBuf};

    /// A GGUF v3 file with no metadata and no tensors: the header plus
    /// padding to the aligned data start, which is all `GgufHeader::parse`
    /// needs to accept the file as an inventory fact.
    fn minimal_gguf() -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(32, 0);
        bytes
    }

    fn gguf_arch(arch: &str) -> Vec<u8> {
        let mut bytes = minimal_gguf();
        bytes.truncate(24);
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        let key = b"general.architecture";
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key);
        bytes.extend(8u32.to_le_bytes());
        bytes.extend((arch.len() as u64).to_le_bytes());
        bytes.extend(arch.as_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes
    }

    #[test]
    fn discover_inkling_gguf_text_with_optional_sidecars() {
        let model = tempfile::tempdir().unwrap();
        let tokenizer = tempfile::tempdir().unwrap();
        for (filename, arch) in [
            ("mini.gguf", "inkling2"),
            ("mmproj.gguf", "clip"),
            ("draft.gguf", "dflash"),
        ] {
            std::fs::write(model.path().join(filename), gguf_arch(arch)).unwrap();
        }
        let found = discover(&ModelServeArgs {
            model_dir: model.path().into(),
            tokenizer_dir: Some(tokenizer.path().into()),
            ..ModelServeArgs::default()
        })
        .unwrap();
        assert_eq!(found.family, "inkling2_mini");
        assert_eq!(found.weight_format, "gguf");
        assert_eq!(found.tokenizer_dir, tokenizer.path());
    }

    #[test]
    fn explicit_inkling_gguf_selects_one_file_and_resolves_the_tokenizer() {
        let model = tempfile::tempdir().unwrap();
        let external = tempfile::tempdir().unwrap();
        let fork = model.path().join("fork.gguf");
        let mainline = model.path().join("mainline.gguf_file");
        std::fs::write(&fork, gguf_arch("inkling2")).unwrap();
        std::fs::write(&mainline, gguf_arch("inkling2_loop")).unwrap();
        std::fs::write(model.path().join("malformed-draft.gguf"), b"GGUF-broken").unwrap();
        std::fs::write(
            model.path().join("config.json"),
            r#"{"model_type":"qwen3_5_moe"}"#,
        )
        .unwrap();
        std::fs::write(model.path().join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(external.path().join("chat_template.jinja"), b"template").unwrap();

        for (path, tokenizer_dir, expected_dir, basename, present) in [
            (&fork, None, model.path(), "fork.gguf", "tokenizer.json"),
            (
                &mainline,
                Some(external.path().to_owned()),
                external.path(),
                "mainline.gguf_file",
                "chat_template.jinja",
            ),
        ] {
            let found = discover(&ModelServeArgs {
                model_dir: path.clone(),
                tokenizer_dir,
                ..ModelServeArgs::default()
            })
            .unwrap();
            assert_eq!(found.family, "inkling2_mini");
            assert_eq!(found.weight_format, "gguf");
            assert_eq!(found.tokenizer_dir, expected_dir);

            let report = crate::capability::inspect::inspect(path, &found.tokenizer_dir).unwrap();
            assert_eq!(report.model_dir, *model.path());
            assert_eq!(report.weights_path, *path);
            assert_eq!(report.files.len(), 1);
            assert_eq!(report.gguf_files.len(), 1);
            assert_eq!(report.gguf_files[0].file, basename);
            assert!(report.gguf_errors.is_empty(), "{:?}", report.gguf_errors);
            assert_eq!(report.tokenizer_present, [present]);
        }
        let directory = crate::capability::inspect::inspect(model.path(), model.path()).unwrap();
        assert_eq!(directory.inkling_ggufs().count(), 2);
        assert_eq!(directory.gguf_errors.len(), 1);
    }

    fn copy_tokenizer(dir: &Path) {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/server/testdata/tokenizer");
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ] {
            std::fs::copy(source.join(name), dir.join(name)).expect("tokenizer fixture");
        }
    }

    /// A model directory with the given weights and `config.json`
    /// `model_type`, plus the pinned tokenizer fixture.
    fn model_dir(model_type: Option<&str>, gguf: bool, safetensors: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        if gguf {
            std::fs::write(dir.path().join("model.gguf"), minimal_gguf()).expect("gguf");
        }
        if safetensors {
            std::fs::write(dir.path().join("model-00001.safetensors"), vec![0u8; 16])
                .expect("safetensors");
        }
        if let Some(model_type) = model_type {
            std::fs::write(
                dir.path().join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .expect("config.json");
        }
        copy_tokenizer(dir.path());
        dir
    }

    fn args_for(dir: &Path) -> ModelServeArgs {
        ModelServeArgs {
            model_dir: dir.to_path_buf(),
            ..ModelServeArgs::default()
        }
    }

    #[test]
    fn a_flash_next_pack_is_named_by_its_model_type() {
        let flash = crate::family::spec::QWEN3_8_FLASH_NEXT;
        let qwen4 = crate::family::spec::QWEN4_35B_A3B;
        for model_type in flash.model_types.iter().chain(qwen4.model_types.iter()) {
            let pack = model_dir(Some(model_type), false, true);
            assert_eq!(flash_next_family(pack.path()), Some(flash.name));
            // The listing's special case holds only while serve --model
            // cannot start the pack itself.
            assert!(servable_family(pack.path()).is_err());
        }
        let dense = crate::family::QWEN3_8_27B_DENSE.model_types[0];
        let dense = model_dir(Some(dense), false, true);
        assert_eq!(flash_next_family(dense.path()), None);
        let unnamed = model_dir(None, false, true);
        assert_eq!(flash_next_family(unnamed.path()), None);
        assert_eq!(flash_next_family(Path::new("/nonexistent")), None);
    }

    /// The flag values that need no model are refused while parsing, before anything is resolved
    /// and long before a hub name could download.
    #[test]
    fn flag_values_that_need_no_model_are_refused_while_parsing() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["--model".to_string(), "/m".to_string()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            super::parse_args(&argv)
        };
        for (flag, value, wanted) in [
            ("--kv", "int4", "one of f32, bf16, q8"),
            ("--listen", "0.0.0.0:18791", "loopback"),
            ("--listen", "127.0.0.1:8788", "8788"),
            ("--listen", "not-an-address", "not an address"),
            ("--context", "0", "positive token count"),
        ] {
            let error = parse(&[flag, value]).expect_err("refused");
            assert!(error.0.contains(wanted), "{flag} {value}: {}", error.0);
        }
        // The accepted values still parse.
        for kv in ["f32", "bf16", "q8"] {
            assert!(parse(&["--kv", kv]).is_ok(), "{kv}");
        }
        assert!(parse(&["--listen", "127.0.0.1:18791"]).is_ok());
        assert!(parse(&["--listen", "[::1]:18791"]).is_ok());
        assert!(parse(&["--context", "1"]).is_ok());
    }

    /// The simplified start never opts in to a non-loopback listen, and the configuration it
    /// prints leaves the key out. A printed file then starts under the loopback-only rule.
    #[test]
    fn the_built_configuration_never_opts_in_to_a_non_loopback_listen() {
        for family in ["qwen3_6_35b_a3b", "flint"] {
            let config = super::bare_config(&ModelServeArgs::default(), family);
            assert!(
                !config.allow_lan,
                "{family}: the simplified start stays loopback-only"
            );
            let printed = super::config_json(&config);
            assert!(
                !printed.contains("allow_lan"),
                "{family}: a printed configuration omits the key: {printed}"
            );
        }
    }

    /// The gate the hub planner runs on a header stub before any download is the same one `vet`
    /// runs after resolution: on a build with no backend, a real model directory is refused with
    /// the preflight's own checks and next step.
    #[test]
    fn the_pre_download_gate_refuses_what_this_build_cannot_serve() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        let args = args_for(dir.path());
        let discovered = super::discover(&args).expect("discovery names the family");
        let report = super::preflight_report(
            dir.path(),
            &discovered.tokenizer_dir,
            &args,
            &discovered.family,
        )
        .expect("the preflight runs");
        if cfg!(all(feature = "native-cuda", target_os = "linux"))
            || cfg!(all(
                feature = "native-mlx",
                target_os = "macos",
                target_arch = "aarch64"
            ))
        {
            // A build with a backend serves the fixture, so there is nothing to refuse here.
            return;
        }
        let error = super::refuse_unsupported(dir.path(), &report).expect_err("refused");
        assert!(error.0.contains("this build cannot serve"), "{}", error.0);
        assert!(error.0.contains("next:"), "{}", error.0);
    }

    #[test]
    fn a_sensenova_name_refuses_foreign_flags_before_any_download() {
        let args = ModelServeArgs {
            model_dir: PathBuf::from("sensenova/SenseNova-Loop-9B-GGUF"),
            family: Some("sensenova".into()),
            kv_dtype: Some("q8".into()),
            ..ModelServeArgs::default()
        };
        let error = super::build_config(&args).expect_err("refused before resolution");
        assert!(
            error
                .to_string()
                .contains("--kv is not an option of the sensenova family"),
            "{error}"
        );
    }

    #[test]
    fn parse_args_reads_the_surface_and_refuses_unknowns() {
        let args: Vec<String> = [
            "--model",
            "/m",
            "--family",
            "qwen3_6_35b_a3b",
            "--context",
            "4096",
            "--kv",
            "q8",
            "--listen",
            "127.0.0.1:9000",
            "--tokenizer-dir",
            "/t",
            "--print-config",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = parse_args(&args).expect("parses");
        assert_eq!(parsed.model_dir, PathBuf::from("/m"));
        assert_eq!(parsed.family.as_deref(), Some("qwen3_6_35b_a3b"));
        assert_eq!(parsed.context_limit, Some(4096));
        assert_eq!(parsed.kv_dtype.as_deref(), Some("q8"));
        assert_eq!(parsed.listen.as_deref(), Some("127.0.0.1:9000"));
        assert_eq!(parsed.tokenizer_dir, Some(PathBuf::from("/t")));
        assert!(parsed.print_config);

        let only_model = parse_args(&["--model".to_string(), "/m".to_string()]).expect("parses");
        assert_eq!(
            only_model,
            ModelServeArgs {
                model_dir: PathBuf::from("/m"),
                ..ModelServeArgs::default()
            }
        );

        let unknown = parse_args(&[
            "--model".to_string(),
            "/m".to_string(),
            "--turbo".to_string(),
        ])
        .unwrap_err();
        assert!(unknown.0.contains("unknown flag"), "{}", unknown.0);
        let bad_context = parse_args(&[
            "--model".to_string(),
            "/m".to_string(),
            "--context".to_string(),
            "huge".to_string(),
        ])
        .unwrap_err();
        assert!(bad_context.0.contains("token count"), "{}", bad_context.0);
        let missing_value = parse_args(&["--model".to_string()]).unwrap_err();
        assert!(
            missing_value.0.contains("needs a value"),
            "{}",
            missing_value.0
        );
    }

    fn safetensors_only_format() -> &'static str {
        if super::MLX_BUILD { "mlx" } else { "exl3" }
    }

    #[test]
    fn a_gguf_directory_is_detected_with_the_qualified_default_options() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        let discovered = discover(&args_for(dir.path())).expect("discovers");
        assert_eq!(discovered.family, "qwen3_6_35b_a3b");
        assert_eq!(discovered.weight_format, "gguf");
        // Only the discovered format is set: context and KV stay the
        // resolver's own defaults — nothing experimental is armed.
        assert_eq!(
            discovered.qwen36,
            Some(Q36Options {
                weight_format: Some("gguf".to_string()),
                ..Q36Options::default()
            })
        );
    }

    #[test]
    fn the_dense_model_type_maps_to_the_dense_family() {
        let dir = model_dir(Some("qwen3_5"), false, true);
        let discovered = discover(&args_for(dir.path())).expect("discovers");
        assert_eq!(discovered.family, "qwen3_8_27b_dense");
        assert_eq!(discovered.weight_format, safetensors_only_format());
    }

    #[test]
    fn an_exl3_only_directory_is_detected_as_exl3() {
        let dir = model_dir(Some("qwen3_5_moe"), false, true);
        let discovered = discover(&args_for(dir.path())).expect("discovers");
        assert_eq!(discovered.weight_format, safetensors_only_format());
        // A directory of safetensors shards is an MLX pack on an MLX build, which sets no
        // `weight_format` (the MLX arm refuses `exl3`), and an EXL3 pack elsewhere.
        assert_eq!(
            discovered.qwen36.unwrap().weight_format.as_deref(),
            (!super::MLX_BUILD).then_some("exl3")
        );
    }

    #[test]
    fn an_explicit_family_replaces_missing_evidence() {
        let dir = model_dir(None, true, false);
        let mut args = args_for(dir.path());
        args.family = Some("qwen3_6_35b_a3b".to_string());
        let discovered = discover(&args).expect("discovers");
        assert_eq!(discovered.family, "qwen3_6_35b_a3b");
    }

    #[test]
    fn flags_reach_the_options_verbatim() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        let mut args = args_for(dir.path());
        args.context_limit = Some(8192);
        args.kv_dtype = Some("q8".to_string());
        let discovered = discover(&args).expect("discovers");
        let options = discovered.qwen36.expect("qwen36 options");
        assert_eq!(options.context_limit, Some(8192));
        assert_eq!(options.kv_dtype.as_deref(), Some("q8"));
    }

    #[test]
    fn without_evidence_the_family_is_requested_not_guessed() {
        let dir = model_dir(None, true, false);
        let error = discover(&args_for(dir.path())).unwrap_err();
        assert!(error.0.contains("--family"), "{}", error.0);
        assert!(error.0.contains("qwen3_6_35b_a3b"), "{}", error.0);

        let unknown = model_dir(Some("llama"), true, false);
        let error = discover(&args_for(unknown.path())).unwrap_err();
        assert!(error.0.contains("--family"), "{}", error.0);
        assert!(error.0.contains("llama"), "{}", error.0);
    }

    #[test]
    fn flint_is_named_by_family_and_starts_from_a_bare_entry() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        let mut args = args_for(dir.path());
        args.family = Some("flint".to_string());
        let discovered = discover(&args).expect("flint is a family of the shared table");
        assert_eq!(discovered.family, "flint");
        assert!(!super::uses_qwen36_options(&discovered.family));
        let config = super::config_from(&discovered, &args);
        assert_eq!(config.engines[0].family, "flint");
        assert!(config.engines[0].qwen36.is_none(), "a bare entry");
    }

    #[test]
    fn flint_gguf_simplified_serve_omits_prefix_reuse_and_forwards_context() {
        let dir = directory_of_architecture("flint");
        let mut args = args_for(dir.path());
        args.context_limit = Some(131_072);
        let discovered = discover(&args).expect("flint gguf discovers with --context");
        assert_eq!(discovered.family, "flint");
        let config = super::config_from(&discovered, &args);
        assert_eq!(config.prefix_reuse, None);
        assert_eq!(config.engines[0].prefix_reuse, None);
        assert_eq!(config.engines[0].context_limit, Some(131_072));
        let printed = super::config_json(&config);
        assert!(
            !printed.contains("prefix_reuse"),
            "printed serve config must omit prefix_reuse so family defaults apply: {printed}"
        );
        let file = dir.path().join("printed-flint.json");
        std::fs::write(&file, &printed).expect("write printed config");
        let reread = Config::from_file(&file).expect("valid printed config");
        assert_eq!(reread.prefix_reuse, None);
        assert_eq!(reread.engines[0].context_limit, Some(131_072));
    }

    #[test]
    fn a_directory_without_weights_is_refused() {
        let dir = model_dir(Some("qwen3_5_moe"), false, false);
        let error = discover(&args_for(dir.path())).unwrap_err();
        assert!(error.0.contains("no .gguf or .safetensors"), "{}", error.0);
    }

    #[test]
    fn a_missing_directory_is_reported_by_the_inspection() {
        let args = ModelServeArgs {
            model_dir: PathBuf::from("/nonexistent/fifi-model"),
            ..ModelServeArgs::default()
        };
        let error = discover(&args).unwrap_err();
        assert!(error.0.contains("not a directory"), "{}", error.0);
    }

    // Fails if discovery stops refusing a network-mounted model directory:
    // `discover` calls the inspection, which refuses before it lists the
    // directory. `build_config` runs `discover` first, so its refusal here is
    // the same discovery refusal; the later preflight call is not what this
    // test exercises, and the engine start is covered by the `start_engines`
    // tests.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_model_directory_on_a_network_mount_is_refused_at_discovery() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        let args = args_for(dir.path());
        let error = crate::storage_guard::seam::with_nfs_at(dir.path(), || {
            (
                discover(&args).map(|_| ()).unwrap_err(),
                super::build_config(&args).map(|_| ()).unwrap_err(),
            )
        });
        assert!(
            error.0.0.contains("must be on local storage"),
            "{}",
            error.0.0
        );
        assert!(
            error.1.0.contains("must be on local storage"),
            "{}",
            error.1.0
        );
        assert!(
            discover(&args).is_ok(),
            "the same directory is fine on a local filesystem"
        );
    }

    #[test]
    fn the_printed_config_round_trips_through_the_file_path() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        let mut args = args_for(dir.path());
        args.listen = Some("127.0.0.1:9100".to_string());
        let discovered = discover(&args).expect("discovers");
        let config = super::config_from(&discovered, &args);
        let printed = super::config_json(&config);

        let file = dir.path().join("printed.json");
        std::fs::write(&file, &printed).expect("write printed config");
        let reread = Config::from_file(&file).expect("the printed config is a valid file");
        assert_eq!(reread.listen, "127.0.0.1:9100");
        assert_eq!(reread.api_key_env, "ENGINESRV_API_KEY");
        // Unset: the printed configuration carries no `prefix_reuse` key, so the family's
        // qualified default applies when the file is started.
        assert_eq!(reread.prefix_reuse, None);
        assert!(!printed.contains("prefix_reuse"), "{printed}");
        assert_eq!(reread.engines.len(), 1);
        let engine = &reread.engines[0];
        assert_eq!(engine.family, "qwen3_6_35b_a3b");
        assert_eq!(engine.model_dir, args.model_dir);
        assert_eq!(engine.qwen36, discovered.qwen36);
        // No extra fields can hide in the printed document: from_file
        // runs deny_unknown_fields, so the round-trip above is the
        // proof. The key variable is named (as in every config file);
        // its VALUE lives only in the environment.
        assert!(printed.contains("ENGINESRV_API_KEY"), "{printed}");
    }

    /// What each build does with the two fixture directories. A tokenizer that differs from the
    /// pin only warns, so it decides nothing here: the GGUF directory builds a configuration in a
    /// CUDA build, and the EXL3-only directory is refused by the weight-format check, quoted
    /// verbatim with preflight's own next-step line. Each build picks its own arm below: the CPU
    /// build's backend check, the CUDA build's weight-format check, the MLX build's settings
    /// validators. The green zero-config path is the CUDA build's, exercised by the hardware
    /// lane; the settings the CPU build WOULD resolve are covered by the discovery tests above
    /// and the parity test of `run`.
    #[test]
    fn build_config_refusals_quote_preflight_verbatim() {
        let dir = model_dir(Some("qwen3_5_moe"), true, false);
        if cfg!(all(feature = "native-cuda", target_os = "linux")) {
            // The CUDA loader serves the GGUF whose architecture is Qwen3.6's, and the
            // preflight runs the same selection, so the fixture's architecture-less file is
            // replaced by one of that architecture.
            std::fs::write(
                dir.path().join("model.gguf"),
                crate::tokenizer::gguf::tests::tiny_gguf("qwen35moe", "gpt2", "raon"),
            )
            .expect("gguf");
        }
        let built = super::build_config(&args_for(dir.path()));
        if cfg!(feature = "native-mlx") {
            // A native-mlx build reaches the settings validators before the backend
            // choice and refuses the default-args fixture (no cache limit) — also a
            // verbatim preflight quote, so this arm pins that refusal instead. The
            // fixture holds no weight shard, so the host cannot derive a cache limit.
            let error = built.unwrap_err();
            assert!(error.0.contains("cannot serve"), "{}", error.0);
            assert!(
                error.0.contains("cache_limit_bytes is missing"),
                "{}",
                error.0
            );
            assert!(error.0.contains("next:"), "{}", error.0);
        } else if cfg!(all(feature = "native-cuda", target_os = "linux")) {
            // A Linux native-cuda build picks the CUDA backend. The fixture's tokenizer is not
            // the pinned one, which only warns, so the GGUF directory builds a configuration
            // for the qwen3_6_35b_a3b family with its GGUF weights.
            // (native-cuda is a no-op off Linux, engine/build.rs.)
            let config = built.expect("a GGUF directory builds a configuration");
            let engine = &config.engines[0];
            assert_eq!(engine.family, "qwen3_6_35b_a3b");
            assert_eq!(engine.model_dir, dir.path());
            let options = engine.qwen36.as_ref().expect("qwen36 options");
            assert_eq!(options.weight_format.as_deref(), Some("gguf"));
        } else {
            let error = built.unwrap_err();
            assert!(error.0.contains("cannot serve"), "{}", error.0);
            assert!(error.0.contains("no GPU backend"), "{}", error.0);
            assert!(error.0.contains("next:"), "{}", error.0);
        }

        // The EXL3-only directory: a CUDA build serves GGUF weights only and refuses it with
        // the weight-format check; an MLX build reads the shard as an MLX pack and builds a
        // configuration with no weight format member; the CPU build has no GPU backend.
        let exl3 = model_dir(Some("qwen3_5_moe"), false, true);
        let built = super::build_config(&args_for(exl3.path()));
        if cfg!(feature = "native-mlx") {
            let config = built.expect("an MLX build reads the shard as an MLX pack");
            let engine = &config.engines[0];
            assert_eq!(engine.family, "qwen3_6_35b_a3b");
            assert_eq!(engine.model_dir, exl3.path());
            let options = engine.qwen36.as_ref().expect("qwen36 options");
            assert_eq!(options.weight_format, None);
        } else {
            let error = built.unwrap_err();
            assert!(error.0.contains("cannot serve"), "{}", error.0);
            assert!(error.0.contains("next:"), "{}", error.0);
            if cfg!(all(feature = "native-cuda", target_os = "linux")) {
                assert!(error.0.contains("no .gguf weights file in"), "{}", error.0);
            } else {
                assert!(error.0.contains("no GPU backend"), "{}", error.0);
            }
        }
    }

    /// A directory of one tiny GGUF of the given architecture and nothing else.
    fn directory_of_architecture(architecture: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("model.gguf"),
            crate::tokenizer::gguf::tests::tiny_gguf(architecture, "gpt2", "raon"),
        )
        .expect("write");
        if architecture == crate::family::nemochonk::ARCHITECTURE {
            std::fs::write(dir.path().join("tekken.json"), "{}").expect("write tekken asset");
        }
        dir
    }

    #[test]
    fn every_architecture_of_the_shared_table_identifies_its_family() {
        for (architecture, family) in crate::family::registry::gguf_architecture_families() {
            let dir = directory_of_architecture(architecture);
            let discovered = discover(&args_for(dir.path()))
                .unwrap_or_else(|error| panic!("{architecture}: {}", error.0));
            assert_eq!(discovered.family, family, "{architecture}");
            assert_eq!(discovered.weight_format, "gguf");
        }
    }

    #[test]
    fn nemochonk_resolves_the_official_tekken_asset_directory_for_both_model_forms() {
        let dir = directory_of_architecture("nemochonk");
        let file = dir.path().join("model.gguf");
        let from_dir = discover(&args_for(dir.path())).expect("directory model");
        assert_eq!(from_dir.tokenizer_dir, dir.path());
        let from_file = discover(&args_for(&file)).expect("file model");
        assert_eq!(from_file.tokenizer_dir, dir.path());
        let external = tempfile::tempdir().expect("external tokenizer dir");
        std::fs::write(external.path().join("tekken.json"), "{}").expect("write asset");
        let args = ModelServeArgs {
            tokenizer_dir: Some(external.path().to_path_buf()),
            ..args_for(&file)
        };
        let discovered = discover(&args).expect("explicit official tokenizer dir");
        assert_eq!(discovered.tokenizer_dir, external.path());
        let config = super::config_from(&discovered, &args);
        assert_eq!(config.engines[0].model_dir, file);
        assert_eq!(config.engines[0].tokenizer_dir, external.path());
    }

    #[test]
    fn an_explicit_gguf_discovers_its_own_family_and_reads_side_files_only_from_a_named_directory()
    {
        let dir = directory_of_architecture("qwen35moe");
        let file = dir.path().join("model.gguf");
        std::fs::write(
            dir.path().join("bolt.gguf"),
            crate::tokenizer::gguf::tests::tiny_gguf("gemma4", "gpt2", "raon"),
        )
        .expect("write another architecture");
        std::fs::write(dir.path().join("tokenizer.json"), "{}").expect("write tokenizer");
        let args = args_for(&file);
        let discovered = discover(&args).expect("discover explicit checkpoint");
        assert_eq!(
            discovered.family,
            crate::family::qwen::qwen36::factory::FAMILY
        );
        assert_eq!(
            discovered.tokenizer_dir, file,
            "the header supplies the vocabulary"
        );
        let named = ModelServeArgs {
            tokenizer_dir: Some(dir.path().to_path_buf()),
            ..args_for(&file)
        };
        let discovered = discover(&named).expect("discover with a named directory");
        let config = super::config_from(&discovered, &named);
        assert_eq!(config.engines[0].model_dir, file);
        assert_eq!(config.engines[0].tokenizer_dir, dir.path());
    }

    #[test]
    fn an_architecture_outside_the_table_is_refused_naming_it_and_the_known_ones() {
        // flint, raon1, and nemotron_h_moe are in the shared table now; qwen4exp refuses
        // with its note, which still names it and the known architectures.
        for architecture in ["mamba9", "qwen4exp"] {
            let dir = directory_of_architecture(architecture);
            let error = discover(&args_for(dir.path())).unwrap_err().0;
            assert!(error.contains(architecture), "{error}");
            assert!(error.contains("known architectures: qwen35moe"), "{error}");
        }
    }

    /// The real Qwen3.6 GGUF (`QWEN36_GGUF_FILE`), reached through a symlink in a scratch
    /// directory (never in a model directory): no config.json and no --family, and the
    /// architecture names the family.
    #[test]
    #[ignore = "needs QWEN36_GGUF_FILE, the Qwen3.6 GGUF"]
    fn the_real_qwen36_gguf_alone_in_a_directory_starts_the_qwen36_family() {
        let real = std::env::var("QWEN36_GGUF_FILE").expect("QWEN36_GGUF_FILE names the file");
        let dir = tempfile::tempdir().expect("tempdir");
        std::os::unix::fs::symlink(&real, dir.path().join("model.gguf")).expect("symlink");
        let discovered = discover(&args_for(dir.path())).expect("discovers");
        assert_eq!(
            discovered.family,
            crate::family::qwen::qwen36::factory::FAMILY
        );
        assert_eq!(discovered.weight_format, "gguf");
    }

    #[test]
    fn a_row_outside_the_qwen_families_starts_from_a_bare_entry_that_prints_as_it_starts() {
        for (architecture, family) in crate::family::registry::gguf_architecture_families() {
            if super::uses_qwen36_options(family) {
                continue;
            }
            let dir = directory_of_architecture(architecture);
            let args = args_for(dir.path());
            let discovered = discover(&args).expect("discovers");
            let config = super::config_from(&discovered, &args);
            let engine = &config.engines[0];
            assert_eq!(engine.family, family);
            assert!(engine.qwen36.is_none(), "{architecture}: a bare entry");
            let printed = super::config_json(&config);
            let path = dir.path().join("printed.json");
            std::fs::write(&path, &printed).expect("write");
            let again = Config::from_file(&path)
                .unwrap_or_else(|error| panic!("{architecture}: {}", error.0));
            assert_eq!(again.engines[0].family, family);
            let mut with_flag = args_for(dir.path());
            with_flag.context_limit = Some(4096);
            // Families on the shared planned-context start take --context; others refuse it.
            let accepts_context = matches!(
                family,
                super::RAON1_FAMILY
                    | super::MINICPM5_FAMILY
                    | crate::family::qwen::sensenova::FAMILY
                    | crate::family::nemochonk::FAMILY
                    | crate::family::inkling::inkling2::FAMILY
                    | crate::family::flint::FAMILY
                    | crate::family::muse_glimmer::FAMILY
                    | crate::family::nemotron::nemotron_h_moe::FAMILY
            );
            assert_eq!(
                accepts_context,
                super::supports_runtime_context_limit(family),
                "{architecture}: supports_runtime_context_limit must agree"
            );
            if accepts_context {
                let discovered_with = discover(&with_flag)
                    .unwrap_or_else(|error| panic!("{architecture}: --context: {}", error.0));
                let config_with = super::config_from(&discovered_with, &with_flag);
                assert_eq!(
                    config_with.engines[0].context_limit,
                    Some(4096),
                    "{architecture}: --context propagates into EngineConfig"
                );
            } else {
                let error = discover(&with_flag).unwrap_err().0;
                assert!(error.contains("--context is not an option"), "{error}");
            }
        }
    }

    /// One tiny GGUF of `architecture` at `path`.
    fn write_architecture(path: &Path, architecture: &str) {
        std::fs::write(
            path,
            crate::tokenizer::gguf::tests::tiny_gguf(architecture, "gpt2", "raon"),
        )
        .expect("write");
    }

    #[test]
    fn a_bare_gguf_file_is_identified_by_its_own_architecture_not_its_neighbours() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_architecture(&dir.path().join("a.gguf"), "qwen35moe");
        write_architecture(&dir.path().join("b.gguf"), "gemma4");
        for (name, family) in [
            ("a.gguf", "qwen3_6_35b_a3b"),
            ("b.gguf", crate::family::gemma::gemma4::FAMILY),
        ] {
            let discovered = discover(&args_for(&dir.path().join(name))).expect("discovers");
            assert_eq!(discovered.family, family, "{name}");
            assert_eq!(discovered.weight_format, "gguf");
        }
    }

    #[test]
    fn an_ollama_blob_with_no_extension_is_served_like_any_gguf() {
        let dir = tempfile::tempdir().expect("tempdir");
        let blob = dir.path().join("sha256-0f1e2d3c");
        write_architecture(&blob, "gemma4");
        let discovered = discover(&args_for(&blob)).expect("discovers");
        assert_eq!(discovered.family, crate::family::gemma::gemma4::FAMILY);
    }

    #[test]
    fn the_tokenizer_of_a_bare_file_is_the_file_even_with_a_tokenizer_json_beside_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("m.gguf");
        write_architecture(&file, "gemma4");
        assert_eq!(super::default_tokenizer_dir(&file), file);
        std::fs::write(dir.path().join("tokenizer.json"), "{}").expect("write");
        assert_eq!(super::default_tokenizer_dir(&file), file);
        // A directory is its own tokenizer directory.
        assert_eq!(super::default_tokenizer_dir(dir.path()), dir.path());
    }

    #[test]
    fn a_refused_architecture_is_named_with_its_reason_when_there_is_one() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (architecture, reason) in [
            ("clip", "vision projector"),
            ("dflash", "draft model"),
            ("qwen4exp", "qwen3_8_flash_next"),
            ("qwen4exp", "FIFI_QWEN4_LOOP_STEP=1"),
            ("qwen4exp", "FIFI_FLASH_NEXT_METAL=1"),
            ("qwen4exp", "FIFI_FLASH_NEXT_GGUF=1"),
        ] {
            let file = dir.path().join(format!("{architecture}.gguf"));
            write_architecture(&file, architecture);
            let error = discover(&args_for(&file)).unwrap_err().0;
            assert!(error.contains(reason), "{architecture}: {error}");
        }
    }

    #[test]
    fn a_gguf_that_names_no_architecture_is_refused_saying_so() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("mystery.gguf");
        std::fs::write(&file, minimal_gguf()).expect("write");
        let error = discover(&args_for(&file)).unwrap_err().0;
        assert!(error.contains("names no general.architecture"), "{error}");
    }

    #[test]
    fn two_models_in_one_directory_each_read_only_their_own_header() {
        // Side files beside a lone file may belong to the other model: neither the config.json
        // model_type nor the tokenizer.json of the directory decides for a named file.
        let dir = model_dir(Some("qwen3_5_moe"), false, false);
        write_architecture(&dir.path().join("a.gguf"), "qwen35moe");
        write_architecture(&dir.path().join("b.gguf"), "gemma4");
        let b = dir.path().join("b.gguf");
        let discovered = discover(&args_for(&b)).expect("discovers");
        assert_eq!(discovered.family, crate::family::gemma::gemma4::FAMILY);
        assert_eq!(discovered.tokenizer_dir, b);
        // Naming the directory still uses its files.
        let whole = discover(&args_for(dir.path())).expect("discovers");
        assert_eq!(whole.family, "qwen3_6_35b_a3b");
        assert_eq!(whole.tokenizer_dir, dir.path());
    }

    #[test]
    fn an_experimental_sensenova_file_does_not_change_another_familys_directory() {
        let dir = directory_of_architecture("qwen35moe");
        write_architecture(&dir.path().join("a-sensenova.gguf"), "sensenova_loop");
        assert_eq!(
            discover(&args_for(dir.path())).unwrap().family,
            "qwen3_6_35b_a3b"
        );
    }

    #[test]
    fn a_sensenova_file_uses_only_its_own_weights_and_embedded_tokenizer() {
        let dir = model_dir(Some("qwen3_5_moe"), false, false);
        write_architecture(&dir.path().join("another.gguf"), "qwen35moe");
        let model = dir.path().join("sensenova.gguf");
        std::fs::write(
            &model,
            crate::tokenizer::gguf::tests::tiny_gguf("sensenova_loop", "gpt2", "raon"),
        )
        .expect("write");
        std::fs::write(dir.path().join("generation_config.json"), b"not JSON").unwrap();
        let mut args = args_for(&model);
        assert!(
            discover(&args)
                .unwrap_err()
                .0
                .contains("--family sensenova")
        );
        args.family = Some("sensenova".to_owned());
        let config = super::build_config(&args).expect("preflights the selected file");
        let engine = &config.engines[0];
        assert_eq!(engine.family, "sensenova");
        assert_eq!(engine.model_dir, model);
        assert_eq!(engine.tokenizer_dir, model);
        assert!(engine.qwen36.is_none());

        let mut directory = args_for(dir.path());
        directory.family.clone_from(&args.family);
        let config = super::build_config(&directory).expect("pins the selected SenseNova file");
        assert_eq!(config.engines[0].model_dir, model);
        assert_eq!(config.engines[0].tokenizer_dir, model);
        args.tokenizer_dir = Some(model);
        assert_eq!(
            discover(&args).expect("explicit family").family,
            "sensenova"
        );
        args.tokenizer_dir = Some(dir.path().to_path_buf());
        assert!(
            discover(&args)
                .unwrap_err()
                .0
                .contains("embedded GGUF tokenizer")
        );
        args.tokenizer_dir = None;
        args.context_limit = Some(1024);
        assert_eq!(
            super::build_config(&args)
                .expect("sensenova accepts --context")
                .engines[0]
                .context_limit,
            Some(1024)
        );
        args.context_limit = None;
        args.kv_dtype = Some("q8".to_owned());
        assert!(
            discover(&args)
                .unwrap_err()
                .0
                .contains("--kv is not an option")
        );
        args.kv_dtype = None;
        args.model_dir = dir.path().join("another.gguf");
        assert!(
            discover(&args)
                .unwrap_err()
                .0
                .contains("no GGUF weights with architecture sensenova_loop")
        );
    }

    #[test]
    fn a_relative_path_and_a_symlink_name_the_model_like_its_absolute_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let real = dir.path().join("real").join("sha256-0f1e");
        std::fs::create_dir_all(real.parent().expect("parent")).expect("dirs");
        write_architecture(&real, "gemma4");
        let link = dir.path().join("bolt.gguf");
        std::os::unix::fs::symlink(&real, &link).expect("link");
        let relative = crate::test_paths::relative_to_cwd(&link);
        for path in [&real, &link, &relative] {
            let discovered = discover(&args_for(path)).expect("discovers");
            assert_eq!(
                discovered.family,
                crate::family::gemma::gemma4::FAMILY,
                "{path:?}"
            );
            assert_eq!(discovered.tokenizer_dir, *path, "{path:?}");
        }
    }

    #[test]
    fn a_link_into_a_crowded_directory_takes_its_own_header_and_none_of_the_neighbours() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path().join("store");
        std::fs::create_dir_all(&store).expect("store");
        let real = store.join("sha256-0f1e");
        write_architecture(&real, "gemma4");
        write_architecture(&store.join("other.gguf"), "qwen35moe");
        write_architecture(&store.join("another.gguf"), "qwen35moe");
        std::fs::write(store.join("tokenizer.json"), b"{}").expect("tokenizer");
        let shelf = dir.path().join("shelf");
        std::fs::create_dir_all(&shelf).expect("shelf");
        let link = shelf.join("bolt.gguf");
        std::os::unix::fs::symlink(&real, &link).expect("link");
        let discovered = discover(&args_for(&link)).expect("discovers");
        assert_eq!(discovered.family, crate::family::gemma::gemma4::FAMILY);
        // The side files come from the link's own directory, not the target's.
        assert_eq!(discovered.tokenizer_dir, link);
    }

    #[test]
    fn a_dangling_plain_name_is_named_a_dangling_link_not_a_store_miss() {
        // A relative name resolves against the working directory, so the link goes there under a
        // name no other test uses and is removed on every exit path.
        struct Remove(PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let name = format!("dangling-{}.gguf", std::process::id());
        let _guard = Remove(PathBuf::from(&name));
        std::os::unix::fs::symlink("no-such-target", &name).expect("link");
        let error = super::build_config(&args_for(Path::new(&name)))
            .unwrap_err()
            .0;
        assert!(error.contains("dangling symlink"), "{error}");
        assert!(!error.contains("nothing local is named"), "{error}");
    }

    fn stores_in(root: &Path) -> crate::server::local_models::Stores {
        crate::server::local_models::Stores {
            models: root.join("models"),
            ollama: root.join("ollama"),
            hub: root.join("hub"),
        }
    }

    #[test]
    fn serve_with_no_model_names_none_and_parses() {
        let args =
            parse_args(&["--listen".to_string(), "127.0.0.1:9".to_string()]).expect("parses");
        assert!(args.model_dir.as_os_str().is_empty());
        assert_eq!(parse_args(&[]).expect("parses"), ModelServeArgs::default());
    }

    #[test]
    fn the_default_model_is_the_newest_one_a_family_serves() {
        let root = tempfile::tempdir().expect("tempdir");
        let models = root.path().join("models");
        for name in ["old", "new", "newest"] {
            std::fs::create_dir_all(models.join(name)).expect("dir");
        }
        write_architecture(&models.join("old").join("old.gguf"), "qwen35moe");
        std::thread::sleep(std::time::Duration::from_millis(30));
        write_architecture(&models.join("new").join("new.gguf"), "gemma4");
        std::thread::sleep(std::time::Duration::from_millis(30));
        // The newest file is not a model any family serves: it is skipped, with its reason.
        write_architecture(
            &models.join("newest").join("newest.gguf"),
            "no-such-architecture",
        );
        let mut said = Vec::new();
        let chosen = super::resolve_default_model(
            &ModelServeArgs::default(),
            &stores_in(root.path()),
            &|candidate| discover(candidate).map(|_| ()),
            &mut |line| said.push(line.to_string()),
        )
        .expect("chosen");
        assert_eq!(chosen.model_dir, models.join("new"));
        assert!(
            said.iter().any(|line| line.contains("skipping newest")),
            "{said:?}"
        );
        let last = said.last().expect("a line");
        assert!(
            last.contains("serving new ")
                && last.contains("passing over 1 newer")
                && last.contains("--model <name>"),
            "{last}"
        );
    }

    #[test]
    fn with_nothing_local_the_default_start_says_where_to_get_a_model() {
        let root = tempfile::tempdir().expect("tempdir");
        let error = super::resolve_default_model(
            &ModelServeArgs::default(),
            &stores_in(root.path()),
            &|_| Ok(()),
            &mut |_| {},
        )
        .unwrap_err()
        .0;
        assert!(error.contains("no --model given"), "{error}");
        assert!(error.contains("--model <org/repo>"), "{error}");
    }

    #[test]
    fn a_gguf_only_directory_is_identified_by_its_architecture() {
        let dir = directory_of_architecture("raon1");
        let discovered = discover(&args_for(dir.path())).expect("discovers");
        assert_eq!(discovered.family, "raon1");
        assert_eq!(discovered.weight_format, "gguf");
        let mut args = args_for(dir.path());
        args.family = Some("raon1".to_string());
        assert_eq!(discover(&args).expect("discovers").family, "raon1");
    }

    #[test]
    fn the_raon_configuration_carries_no_qwen_options_and_prints_as_it_starts() {
        let dir = directory_of_architecture("raon1");
        let mut args = args_for(dir.path());
        args.context_limit = Some(16_384);
        let discovered = discover(&args).expect("discovers");
        let config = super::config_from(&discovered, &args);
        let engine = &config.engines[0];
        assert_eq!(engine.family, "raon1");
        assert!(engine.qwen36.is_none());
        assert_eq!(engine.context_limit, Some(16_384));
        let printed = super::config_json(&config);
        let path = dir.path().join("printed.json");
        std::fs::write(&path, &printed).expect("write");
        let again = Config::from_file(&path).expect("the printed document is a valid config");
        assert_eq!(again.engines[0].family, "raon1");
        assert_eq!(again.engines[0].context_limit, Some(16_384));
        assert!(!printed.contains("qwen36"), "{printed}");
    }

    #[test]
    fn the_kv_flag_is_refused_for_raon() {
        let dir = directory_of_architecture("raon1");
        let mut args = args_for(dir.path());
        args.kv_dtype = Some("q8".to_string());
        let error = discover(&args).unwrap_err();
        assert!(error.0.contains("--kv is not an option"), "{}", error.0);
    }

    #[test]
    fn web_flags_are_opt_in_and_propagate_to_printed_config() {
        let bare = parse_args(&[]).expect("default args");
        assert!(!bare.web_auto);
        assert!(bare.web_dir.is_none());

        let auto = parse_args(&["--web".to_string()]).expect("web auto");
        assert!(auto.web_auto);
        assert!(auto.web_dir.is_none());

        let explicit = parse_args(&["--web-dir".to_string(), "web/dist".to_string()])
            .expect("explicit web-dir");
        assert_eq!(explicit.web_dir.as_deref(), Some(Path::new("web/dist")));

        let dir = directory_of_architecture("raon1");
        let mut args = args_for(dir.path());
        args.web_dir = Some(PathBuf::from("web/dist"));
        let discovered = discover(&args).expect("discovers");
        let config = super::config_from(&discovered, &args);
        assert_eq!(config.web_dir.as_deref(), Some(Path::new("web/dist")));
        let printed = super::config_json(&config);
        assert!(printed.contains(r#""web_dir": "web/dist""#), "{printed}");
    }

    #[test]
    fn slo_cli_flags_parse_validate_and_round_trip_printed_config() {
        let parsed = parse_args(&[
            "--slo-mode".to_string(),
            "observe".to_string(),
            "--slo-ttft-ms".to_string(),
            "2000".to_string(),
            "--slo-tpot-ms".to_string(),
            "50".to_string(),
            "--slo-adaptive-chunk".to_string(),
            "--slo-itl-target-ms".to_string(),
            "120".to_string(),
        ])
        .expect("valid observe+adaptive flags");
        assert_eq!(parsed.slo_mode.as_deref(), Some("observe"));
        assert!(parsed.slo_adaptive_chunk);
        assert_eq!(parsed.slo_itl_target_ms, Some(120.0));

        // Contradictory CLI combinations fail up front.
        assert!(parse_args(&["--slo-mode".to_string(), "enforce".to_string()]).is_err());
        assert!(parse_args(&["--slo-mode".to_string(), "auto".to_string()]).is_err());
        assert!(
            parse_args(&[
                "--slo-mode".to_string(),
                "off".to_string(),
                "--slo-adaptive-chunk".to_string(),
            ])
            .is_err()
        );

        let parsed_auto = parse_args(&[
            "--slo-mode".to_string(),
            "auto".to_string(),
            "--slo-ttft-ms".to_string(),
            "2000".to_string(),
            "--slo-adaptive-chunk".to_string(),
        ])
        .expect("valid auto+contract flags");
        assert_eq!(parsed_auto.slo_mode.as_deref(), Some("auto"));
        assert!(parsed_auto.slo_adaptive_chunk);

        // Round-trip through `--print-config` JSON and `Config::from_file`.
        let dir = directory_of_architecture("raon1");
        let mut args = args_for(dir.path());
        args.slo_mode = Some("observe".to_string());
        args.slo_ttft_ms = Some(2_000.0);
        args.slo_adaptive_chunk = true;
        args.slo_itl_target_ms = Some(120.0);
        let discovered = discover(&args).expect("discovers");
        let config = super::config_from(&discovered, &args);
        let printed = super::config_json(&config);
        let path = dir.path().join("printed-slo.json");
        std::fs::write(&path, &printed).expect("write");
        let reloaded = Config::from_file(&path).expect("printed SLO config reloads cleanly");
        let slo = reloaded.engines[0]
            .slo_config()
            .expect("the reloaded config passed the startup gate");
        assert_eq!(slo.mode, crate::sched::slo::SloMode::Observe);
        assert!(slo.adaptive_chunk);
        assert_eq!(slo.ttft_slo_ms, Some(2_000.0));
        assert_eq!(slo.itl_target_ms, Some(120.0));
    }
}
