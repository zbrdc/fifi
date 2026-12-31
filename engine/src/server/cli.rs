//! The diagnostic command line: `doctor`, `check`, and `config validate`.
//!
//! Parsing produces an `Action`. Execution renders the same report structs
//! every other surface will consume, as text or `--json`. The server path is
//! deliberately not here. `server::run_cli` owns argv dispatch and hands
//! anything that is not a serve invocation to `dispatch` below. Therefore
//! `--config` keeps its exact current meaning.

use std::path::PathBuf;

use super::config::PreflightSummary;
use crate::capability::{
    Probe, gib,
    preflight::{Candidate, PreflightReport, Verdict},
    probe::HardwareFacts,
};

pub const USAGE: &str = "\
usage:
  fifisrv --config <path>            serve (same as `serve --config <path>`)
  fifisrv serve [--model <path>]      simplified startup: discover the model,
                    preflight it, and serve the qualified defaults
  fifisrv doctor [--config <path>] [--json | --bundle <file>]
  fifisrv check <model_path> [--tokenizer-dir <dir>] [--family <name>]
                    [--context <tokens>] [--kv <f32|bf16|q8>] [--json]
  fifisrv config validate <path> [--json]
  fifisrv config effective <path> [--json]
  fifisrv decision --model <model.gguf> [--workers N] [--device cpu|cuda]
                    answer the SenseNova-Decision text questions of one JSON request
  fifisrv --check-config <path>      same check as `config validate`, JSON output
  fifisrv --help | --version

serve options (all optional; `fifisrv serve --help` lists them):
  --model <dir|file.gguf|name|org/repo[:QUANT]>   what to serve; omitted picks the
                    most recent local model this build can serve
  --tokenizer-dir <dir>   read tokenizer files from <dir>
  --family <name>         override family detection
  --context <tokens>      context limit
  --kv <f32|bf16|q8>      KV cache format (Qwen3.6 families)
  --listen <addr>         loopback listen address (default 127.0.0.1:18791)
  --web | --web-dir <dir> serve the built web UI from web/dist or <dir>
  --print-config          print the equivalent JSON configuration and exit; never downloads
  --purge-kv-cache        empty the on-disk prefix cache directories before starting
  --slo-mode <off|observe|enforce|auto> --slo-ttft-ms <ms> --slo-tpot-ms <ms>
  --slo-prefill-chunk <tokens> --slo-adaptive-chunk --slo-itl-target-ms <ms>

doctor  Report what this build can serve on this machine: compiled
        backends, CUDA device and free VRAM, host RAM and threads.
        With --config, also validate that configuration file.
        With --bundle <file>, write a sanitized diagnostic support
        bundle instead (one JSON file: platform, hardware, and — with
        --config — per-engine preflights and effective settings, plus
        a manifest of what was collected and a readable summary).
        Home paths become ~, no secrets or prompts are collected, and
        an existing file is never overwritten. Attach it to an issue.
check   Preflight one model directory or GGUF file: compatibility verdict, the
        checks behind it, and a memory estimate against the probed
        free memory. Exit 0 when servable, 1 otherwise.
config validate
        The startup preflight of a configuration file: JSON syntax and
        schema, the listen address rule, the key environment
        variables named by api_key_env and tenant_keys_env (their values
        are never printed), web_dir/index.html, and that every model_dir
        and tokenizer_dir exists. A non-loopback listen needs allow_lan.
        `--json` prints the machine-readable
        summary. Exit 0 when the file would start.
config effective
        Print the resolved configuration with the origin of every
        principal setting (config file, environment, derived,
        default, ignored on this backend). Resolution is the same
        code the server starts with; a file that would not start is
        reported instead. The API key value is never printed.
";

#[derive(Debug, PartialEq)]
pub enum Action {
    Help,
    Version,
    /// Undocumented on purpose: a cat is found, not read about.
    Meow,
    Doctor {
        config: Option<PathBuf>,
        json: bool,
        bundle: Option<PathBuf>,
    },
    Check {
        model_dir: PathBuf,
        tokenizer_dir: Option<PathBuf>,
        candidate: Candidate,
        json: bool,
    },
    ConfigValidate(PathBuf, bool),
    ConfigEffective(PathBuf, bool),
}

/// Parse the diagnostic commands. Returns `None` for argv that is a serve
/// invocation (`serve …`, `--config …`, or anything else). The caller keeps
/// owning those, including their usage errors.
pub fn parse(args: &[String]) -> Option<Result<Action, String>> {
    match args.first().map(String::as_str) {
        Some("--help" | "-h" | "help") => Some(Ok(Action::Help)),
        Some("--version" | "-V" | "version") => Some(Ok(Action::Version)),
        Some("meow") if args.len() == 1 => Some(Ok(Action::Meow)),
        Some("doctor") => Some(parse_doctor(&args[1..])),
        Some("check") => Some(parse_check(&args[1..])),
        Some("config") => Some(match args.get(1).map(String::as_str) {
            Some("validate") => match (args.get(2), args.get(3)) {
                (Some(path), None) => Ok(Action::ConfigValidate(PathBuf::from(path), false)),
                (Some(path), Some(flag)) if flag == "--json" && args.len() == 4 => {
                    Ok(Action::ConfigValidate(PathBuf::from(path), true))
                }
                _ => Err("usage: fifisrv config validate <path> [--json]".to_string()),
            },
            Some("effective") => match (args.get(2), args.get(3)) {
                (Some(path), None) => Ok(Action::ConfigEffective(PathBuf::from(path), false)),
                (Some(path), Some(flag)) if flag == "--json" && args.len() == 4 => {
                    Ok(Action::ConfigEffective(PathBuf::from(path), true))
                }
                _ => Err("usage: fifisrv config effective <path> [--json]".to_string()),
            },
            _ => Err("usage: fifisrv config validate|effective <path>".to_string()),
        }),
        _ => None,
    }
}

fn parse_doctor(rest: &[String]) -> Result<Action, String> {
    let mut config = None;
    let mut json = false;
    let mut bundle = None;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--config" => {
                config = Some(PathBuf::from(
                    it.next()
                        .ok_or("doctor: --config needs a path".to_string())?,
                ))
            }
            "--bundle" => {
                bundle = Some(PathBuf::from(
                    it.next()
                        .ok_or("doctor: --bundle needs a destination path".to_string())?,
                ))
            }
            other => return Err(format!("doctor: unknown argument {other:?}")),
        }
    }
    if json && bundle.is_some() {
        return Err(
            "doctor: --bundle writes a file and --json prints one; pick either".to_string(),
        );
    }
    Ok(Action::Doctor {
        config,
        json,
        bundle,
    })
}

fn parse_check(rest: &[String]) -> Result<Action, String> {
    let mut positional = None;
    let mut tokenizer_dir = None;
    let mut candidate = Candidate::default();
    let mut json = false;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(
                    it.next()
                        .ok_or("check: --tokenizer-dir needs a path".to_string())?,
                ))
            }
            "--family" => {
                candidate.family = Some(
                    it.next()
                        .ok_or("check: --family needs a name".to_string())?
                        .clone(),
                )
            }
            "--context" => {
                let value = it
                    .next()
                    .ok_or("check: --context needs a token count".to_string())?;
                candidate.context_limit = Some(
                    value
                        .parse()
                        .map_err(|_| format!("check: --context {value:?} is not a token count"))?,
                );
            }
            "--kv" => {
                candidate.kv_dtype = Some(
                    it.next()
                        .ok_or("check: --kv needs one of f32, bf16, q8".to_string())?
                        .clone(),
                )
            }
            other if !other.starts_with('-') && positional.is_none() => {
                positional = Some(PathBuf::from(other));
            }
            other => return Err(format!("check: unknown argument {other:?}")),
        }
    }
    match positional {
        Some(model_dir) => Ok(Action::Check {
            model_dir,
            tokenizer_dir,
            candidate,
            json,
        }),
        None => Err("usage: fifisrv check <model_path> [options]".to_string()),
    }
}

/// Run one diagnostic action, printing to stdout. `Err` text is for the
/// caller's `fifisrv: <error>` line and exit 1.
pub fn run(action: &Action) -> Result<(), String> {
    match action {
        Action::Help => {
            print!("{USAGE}");
            Ok(())
        }
        Action::Version => {
            println!("fifisrv {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Action::Meow => {
            println!("{}", crate::cats::any());
            Ok(())
        }
        Action::Doctor {
            config,
            json,
            bundle,
        } => run_doctor(config.as_deref(), *json, bundle.as_deref()),
        Action::Check {
            model_dir,
            tokenizer_dir,
            candidate,
            json,
        } => run_check(model_dir, tokenizer_dir.as_deref(), candidate, *json),
        Action::ConfigEffective(path, json) => run_config_effective(path, *json),
        Action::ConfigValidate(path, json) => run_config_validate(path, *json),
    }
}

fn run_doctor(
    config: Option<&std::path::Path>,
    json: bool,
    bundle: Option<&std::path::Path>,
) -> Result<(), String> {
    // The same explicit switch the server honours: `doctor` is the diagnostics command,
    // so this is where an operator asks for the record.
    crate::family::hardware_capability::print_record_if_requested();
    if let Some(destination) = bundle {
        println!(
            "{}\ninspect the bundle before sharing it: it is one JSON file with a summary",
            write_doctor_bundle(destination, config)?
        );
        return Ok(());
    }
    let facts = crate::capability::probe::probe();
    let validation = config.map(validate_config);
    if json {
        println!(
            "{}",
            format_doctor_json(&facts, config, validation.as_ref())?
        );
    } else {
        print!("{}", render_doctor(&facts));
        if let (Some(path), Some(result)) = (config, &validation) {
            print_doctor_config_result(path, result);
        }
    }
    match validation {
        Some(Err(error)) => Err(format!("config is invalid: {error}")),
        _ => Ok(()),
    }
}

fn format_doctor_json(
    facts: &HardwareFacts,
    config: Option<&std::path::Path>,
    validation: Option<&Result<PreflightSummary, String>>,
) -> Result<String, String> {
    // `to_value` rather than `json!`: a serialization failure is an error line and
    // exit 1, never a panic.
    let hardware = serde_json::to_value(facts).map_err(|error| format!("doctor: {error}"))?;
    let config_json = match validation {
        Some(Ok(summary)) => serde_json::json!({"path": config, "result": summary_lines(summary)}),
        Some(Err(error)) => {
            serde_json::json!({"path": config, "result": vec![format!("INVALID: {error}")]})
        }
        None => serde_json::Value::Null,
    };
    let value = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "hardware": hardware,
        "config": config_json,
    });
    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
}

fn print_doctor_config_result(path: &std::path::Path, result: &Result<PreflightSummary, String>) {
    println!("config {}:", path.display());
    match result {
        Ok(summary) => {
            for line in summary_lines(summary) {
                println!("  {line}");
            }
        }
        Err(error) => println!("  INVALID: {error}"),
    }
}

fn run_check(
    model_dir: &std::path::Path,
    tokenizer_dir: Option<&std::path::Path>,
    candidate: &Candidate,
    json: bool,
) -> Result<(), String> {
    let default_tokenizer = crate::family::serve_config::default_tokenizer_dir(model_dir);
    let tokenizer = tokenizer_dir.unwrap_or(&default_tokenizer);
    let facts = crate::capability::probe::probe();
    let report = crate::capability::preflight::preflight(model_dir, tokenizer, candidate, &facts)
        .map_err(|error| crate::capability::describe_error(&error))?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        print!("{}", render_preflight(&report));
    }
    if report.verdict.servable() {
        Ok(())
    } else {
        Err(format!(
            "check: verdict {} for {}",
            report.verdict.name(),
            report.model_dir.display()
        ))
    }
}

fn run_config_validate(path: &std::path::Path, json: bool) -> Result<(), String> {
    let summary = match validate_config(path) {
        Ok(summary) => summary,
        Err(error) => {
            if json {
                // A machine consumer gets JSON on failure as well: the reasons, in one
                // document, on standard output; the human line still goes to standard error.
                let value = serde_json::json!({
                    "path": path.display().to_string(),
                    "valid": false,
                    "errors": error.split("; ").collect::<Vec<_>>(),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            }
            return Err(format!("config {} is invalid: {error}", path.display()));
        }
    };
    if json {
        println!("{}", summary.format_summary());
    } else {
        println!("config {} is valid:", path.display());
        for line in summary_lines(&summary) {
            println!("  {line}");
        }
    }
    Ok(())
}

fn write_doctor_bundle(
    destination: &std::path::Path,
    config: Option<&std::path::Path>,
) -> Result<String, String> {
    let mut config_note = None;
    let loaded = match config {
        Some(path) => match super::config::Config::from_file(path) {
            Ok(config) => Some(config),
            Err(error) => {
                config_note = Some(format!(
                    "config {} is invalid: {}",
                    crate::capability::bundle::sanitize_path(
                        &path.display().to_string(),
                        &std::env::var("HOME").unwrap_or_default()
                    ),
                    error
                ));
                None
            }
        },
        None => None,
    };
    let engines = loaded
        .as_ref()
        .map(|cfg| cfg.engines.as_slice())
        .unwrap_or(&[]);
    crate::capability::bundle::write_bundle(destination, engines, config_note)
}

/// The startup preflight of one configuration file: the same implementation
/// `fifisrv --check-config` runs, so `config validate`, `doctor --config` and
/// `--check-config` cannot disagree about whether a file would start. It reads no device, binds
/// no port, and never returns or prints a key value.
pub fn validate_config(path: &std::path::Path) -> Result<PreflightSummary, String> {
    validate_config_with(path, |name| std::env::var(name))
}

/// The same check with the environment passed in, so a test can name a key variable without
/// touching the process environment.
pub fn validate_config_with(
    path: &std::path::Path,
    lookup: impl Fn(&str) -> Result<String, std::env::VarError>,
) -> Result<PreflightSummary, String> {
    super::config::preflight_config_errors(path, lookup).map_err(|errors| errors.join("; "))
}

/// The human-readable lines of a preflight summary.
pub fn summary_lines(summary: &PreflightSummary) -> Vec<String> {
    let key = if summary.api_key_required {
        format!("api key required from variable {}", summary.api_key_env)
    } else {
        "api key not required".to_string()
    };
    let mut lines = vec![format!(
        "listen {}, {} engine(s), {key}",
        summary.listen,
        summary.engines.len()
    )];
    if summary.tenant_count > 0 {
        lines.push(format!("{} tenant key variable(s)", summary.tenant_count));
    }
    for engine in &summary.engines {
        lines.push(format!(
            "engine {}: family {}, model {}, model_dir {}",
            engine.id,
            engine.family,
            engine.model,
            engine.model_dir.display()
        ));
    }
    lines
}

/// This function prints the resolved configuration of one file, with origins.
/// Resolution is the factories' own (`Q36Settings::new_for_family` for the
/// Qwen3.6 families), so what prints here is what the server would start with.
/// A file that would refuse to start reports that refusal.
fn run_config_effective(path: &std::path::Path, json: bool) -> Result<(), String> {
    use super::config::Config;
    let config = Config::from_file(path).map_err(|error| error.to_string())?;
    let key_set = config.api_key(|name| std::env::var(name).ok()).is_ok();
    let mut rendered = String::new();
    let mut json_engines = Vec::new();
    rendered.push_str(&format!(
        "listen: {}\napi_key_env: {} ({})\nprefix_reuse: {}\n",
        config.listen_address().map_err(|e| e.to_string())?,
        config.api_key_env,
        if key_set { "set" } else { "NOT SET" },
        match config.prefix_reuse {
            Some(flag) => flag.to_string(),
            None => "unset (per-family default)".to_string(),
        }
    ));
    for engine in &config.engines {
        let is_q36_family = engine.family == crate::family::qwen::qwen36::factory::FAMILY
            || engine.family == crate::family::qwen::qwen36::factory::DENSE_FAMILY;
        let is_flint = engine.family == crate::family::flint::FAMILY;
        let is_flash_mlx = engine.family == crate::family::qwen::flash_next::factory::FAMILY
            && crate::capability::probe::CompiledBackends::of_this_build().mlx;
        if is_flint || is_flash_mlx {
            let rows = if is_flint {
                crate::capability::effective::flint_effective_for_build()
            } else {
                crate::capability::effective::flash_mlx_config_effective(
                    &engine.model_dir,
                    &engine.tokenizer_dir,
                    engine.flash_next.as_ref(),
                )
            }
            .map_err(|error| {
                format!(
                    "engine {} would not start: {}",
                    engine.id,
                    crate::capability::describe_error(&error)
                )
            })?;
            rendered.push_str(&format!(
                "engine {} ({}, model {}):\n",
                engine.id,
                engine.family,
                engine.model_name()
            ));
            for row in &rows {
                rendered.push_str(&format!(
                    "  {:32} {:>16}  ({})\n",
                    row.key,
                    row.value,
                    row.origin.name()
                ));
            }
            let settings =
                if is_flint && !crate::capability::probe::CompiledBackends::of_this_build().mlx {
                    serde_json::json!(
                        rows.iter()
                            .map(|row| serde_json::json!({
                                "key": row.key, "value": row.value, "origin": row.origin.name()
                            }))
                            .collect::<Vec<_>>()
                    )
                } else {
                    serde_json::json!(rows)
                };
            json_engines.push(serde_json::json!({
                "id": engine.id,
                "family": engine.family,
                "settings": settings,
            }));
            continue;
        }
        if engine.family == crate::family::nemotron::nemotron35::factory::FAMILY {
            use crate::capability::effective::{EffectiveSetting, Origin};
            let (value, origin) = match engine
                .nemotron
                .as_ref()
                .map(|options| options.cache_entries())
            {
                Some(Some(count)) => (count.to_string(), Origin::ConfigFile),
                _ => ("fit at load".to_string(), Origin::Default),
            };
            let rows = vec![EffectiveSetting {
                key: "cache_entries",
                value,
                origin,
            }];
            rendered.push_str(&format!(
                "engine {} ({}, model {}):\n",
                engine.id,
                engine.family,
                engine.model_name()
            ));
            for row in &rows {
                rendered.push_str(&format!(
                    "  {:32} {:>16}  ({})\n",
                    row.key,
                    row.value,
                    row.origin.name()
                ));
            }
            json_engines.push(serde_json::json!({
                "id": engine.id,
                "family": engine.family,
                "settings": rows.iter().map(|row| serde_json::json!({
                    "key": row.key, "value": row.value, "origin": row.origin.name()
                })).collect::<Vec<_>>(),
            }));
            continue;
        }
        if !is_q36_family {
            rendered.push_str(&format!(
                "engine {} ({}): per-key origins are unavailable on this backend; model_dir {}\n",
                engine.id,
                engine.family,
                engine.model_dir.display()
            ));
            json_engines.push(serde_json::json!({
                "id": engine.id, "family": engine.family, "settings": [],
            }));
            continue;
        }
        use crate::family::qwen::qwen36::settings::{Q36Env, Q36Settings};
        use crate::family::settings_types::backend_of_build;
        let env = Q36Env::from_process(&engine.model_dir);
        let backend = backend_of_build();
        let spec = if engine.family == crate::family::qwen::qwen36::factory::DENSE_FAMILY {
            crate::family::spec::QWEN3_8_27B_DENSE
        } else {
            crate::family::spec::QWEN3_6_35B_A3B
        };
        let settings = Q36Settings::new_for_family(
            &engine.model_dir,
            &engine.tokenizer_dir,
            engine.qwen36.as_ref(),
            &env,
            backend,
            spec,
        )
        .map_err(|error| {
            format!(
                "engine {} would not start: {}",
                engine.id,
                crate::capability::describe_error(&error)
            )
        })?;
        let prefix_reuse = config
            .prefix_reuse
            .unwrap_or_else(|| crate::family::serve_config::default_prefix_reuse(engine));
        if prefix_reuse {
            settings
                .check_prefix_reuse_cap(true)
                .map_err(|error| crate::capability::describe_error(&error))?;
        }
        let default_options = crate::family::qwen::qwen36::settings::Q36Options::default();
        let rows = crate::capability::effective::q36_effective(
            engine.qwen36.as_ref().unwrap_or(&default_options),
            env.cache_limit.as_deref(),
            backend,
            &settings,
        );
        rendered.push_str(&format!(
            "engine {} ({}, model {}):\n",
            engine.id,
            engine.family,
            engine.model_name()
        ));
        for row in &rows {
            rendered.push_str(&format!(
                "  {:32} {:>16}  ({})\n",
                row.key,
                row.value,
                row.origin.name()
            ));
        }
        json_engines.push(serde_json::json!({
            "id": engine.id, "family": engine.family, "settings": rows,
        }));
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "listen": config.listen_address().map_err(|e| e.to_string())?.to_string(),
                "api_key_env": config.api_key_env,
                "api_key_set": key_set,
                "prefix_reuse": config.prefix_reuse,
                "engines": json_engines,
            }))
            .map_err(|e| e.to_string())?
        );
    } else {
        print!("{rendered}");
    }
    if key_set {
        Ok(())
    } else {
        Err(format!(
            "environment variable {} is not set or is empty",
            config.api_key_env
        ))
    }
}

fn probe_line<T>(label: &str, probe: &Probe<T>, render: impl Fn(&T) -> String) -> String {
    match probe {
        Probe::Measured(value) => format!("{label}: {}", render(value)),
        Probe::Unavailable(reason) => format!("{label}: unavailable ({reason})"),
    }
}

pub fn render_doctor(facts: &HardwareFacts) -> String {
    let mut out = String::new();
    out.push_str(&format!("fifisrv {}\n", env!("CARGO_PKG_VERSION")));
    let backends: Vec<&str> = [
        (facts.backends.cuda, "CUDA"),
        (facts.backends.metal, "Metal (Apple Silicon)"),
        (facts.backends.mlx, "MLX (Apple Silicon)"),
        (facts.backends.vulkan, "Vulkan (dense GGUF, opt-in)"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect();
    out.push_str(&format!(
        "backends compiled in: {}\n",
        if backends.is_empty() {
            "none (fake family only)".to_string()
        } else {
            backends.join(", ")
        }
    ));
    out.push_str(&probe_line(
        "CUDA devices (measured now)",
        &facts.cuda.device_count,
        |n| n.to_string(),
    ));
    out.push('\n');
    out.push_str(&probe_line(
        "device 0 shares memory with host",
        &facts.cuda.first_device_integrated,
        |v| {
            if *v {
                "yes (integrated)".into()
            } else {
                "no".into()
            }
        },
    ));
    out.push('\n');
    out.push_str(&probe_line(
        "device 0 VRAM free (measured now)",
        &facts.cuda.first_device_free_bytes,
        |b| gib(*b),
    ));
    out.push('\n');
    out.push_str(&probe_line(
        "device 0 VRAM total",
        &facts.cuda.first_device_total_bytes,
        |b| gib(*b),
    ));
    out.push('\n');
    out.push_str(&probe_line(
        "host RAM available (measured now)",
        &facts.host.mem_available_bytes,
        |b| gib(*b),
    ));
    out.push('\n');
    out.push_str(&probe_line(
        "host RAM total",
        &facts.host.mem_total_bytes,
        |b| gib(*b),
    ));
    out.push('\n');
    out.push_str(&format!("host CPU threads: {}\n", facts.host.cpu_threads));
    if facts.cuda.device_count.as_ref().is_some_and(|n| *n > 1) {
        out.push_str(
            "note: memory above is device 0 only; a Qwen3.6 engine spans more devices only when its cuda_devices setting names them, under its own placement plan\n",
        );
    }
    out
}

pub fn render_preflight(report: &PreflightReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("model_dir: {}\n", report.model_dir.display()));
    out.push_str(&format!(
        "family: {}\n",
        report.family.as_deref().unwrap_or("(not identified)")
    ));
    out.push_str(&format!(
        "compatibility: {:?} \u{b7} qualification: {:?} \u{b7} resource fit: {:?}\n",
        report.dimensions.compatibility,
        report.dimensions.qualification,
        report.dimensions.resource_fit
    ));
    render_preflight_checks(&mut out, &report.checks);
    render_preflight_decisions(&mut out, &report.decisions);
    if let Some(estimate) = &report.estimate {
        render_preflight_estimate(&mut out, estimate);
    }
    out.push_str(&format!("verdict: {}\n", verdict_label(report.verdict)));
    out.push_str(&format!("next step: {}\n", report.next_step));
    out
}

fn render_preflight_checks(out: &mut String, checks: &[crate::capability::preflight::Check]) {
    use crate::capability::preflight::CheckStatus;
    for check in checks {
        let mark = match check.status {
            CheckStatus::Pass => "PASS",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
            CheckStatus::Info => "INFO",
        };
        out.push_str(&format!("[{mark}] {}: {}\n", check.name, check.detail));
    }
}

fn render_preflight_decisions(
    out: &mut String,
    decisions: &[crate::capability::preflight::PlanDecision],
) {
    for decision in decisions {
        out.push_str(&format!(
            "decision {}: {} (fixed at {}; scope {}, source {}, numerics {})\n",
            decision.name,
            decision.chosen,
            decision.fixed_at.name(),
            decision.scope.name(),
            decision.source.name(),
            decision.numerics.name()
        ));
        if let Some(bytes) = decision.vram_bytes {
            out.push_str(&format!("  vram {bytes} B\n"));
        }
        if let Some(ms) = decision.tuning_ms {
            out.push_str(&format!("  tuning {ms} ms\n"));
        }
        for alternative in &decision.alternatives {
            out.push_str(&format!(
                "  alternative {}: {} — {}\n",
                alternative.option, alternative.verdict, alternative.reason
            ));
        }
    }
}

fn render_preflight_estimate(out: &mut String, estimate: &crate::capability::preflight::Estimate) {
    use crate::capability::preflight::ResourceFit;
    out.push_str(&format!(
        "estimate (derived; workspace and residency policy not included): checkpoint files {} + KV {} ({} B/position x {}) + fixed state {} = {}\n",
        gib(estimate.weight_bytes),
        gib(estimate.kv_bytes),
        estimate.kv_bytes_per_position,
        estimate.context_limit,
        crate::capability::mib(estimate.fixed_state_bytes),
        gib(estimate.total_bytes),
    ));
    if !estimate.admission_charge_terms.is_empty() {
        let terms: Vec<String> = estimate
            .admission_charge_terms
            .iter()
            .map(|(name, bytes)| format!("{name} {}", crate::capability::mib(*bytes)))
            .collect();
        out.push_str(&format!(
            "runtime admission charges (estimate): {} total = {}\n",
            crate::capability::mib(estimate.admission_charges_bytes),
            terms.join(" + ")
        ));
    }
    if let (Some(free), Some(limit)) = (estimate.budget_free_bytes, estimate.budget_limit_bytes) {
        let share = if estimate.budget_limit_is_policy_share {
            format!(
                " ({} permille policy share)",
                crate::memory::MemoryPolicy::default_share().share_permille()
            )
        } else {
            String::new()
        };
        out.push_str(&format!(
            "budget: {} = {} free, admission ceiling {}{}\n",
            estimate.budget_kind,
            gib(free),
            gib(limit),
            share,
        ));
    } else {
        out.push_str(&format!("budget: {}\n", estimate.budget_kind));
    }
    let fit_line = match (estimate.fit, estimate.borderline) {
        (ResourceFit::Fits, _) => "estimated fit: fits the measured budget\n",
        (ResourceFit::DoesNotFit, _) => "estimated fit: exceeds the measured budget\n",
        (ResourceFit::Unknown, true) => {
            "estimated fit: borderline (inside the measurement band); load-time admission decides\n"
        }
        (ResourceFit::Unknown, false) => "estimated fit: unverified (no budget probed)\n",
    };
    out.push_str(fit_line);
    if let Some(sequences) = estimate.largest_fitting_sequences {
        out.push_str(&format!(
            "concurrent sequences at this context (a proposal; admission decides): {sequences}\n"
        ));
    }
    if let Some(fitting) = estimate.largest_fitting_context {
        out.push_str(&format!(
            "largest fitting context (proposal only): {fitting}\n"
        ));
    }
}

fn verdict_label(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Ready => "READY",
        Verdict::ReadyWithAdjustments => "READY WITH ADJUSTMENTS",
        Verdict::ResourceConstrained => "RESOURCE-CONSTRAINED",
        Verdict::Experimental => "EXPERIMENTAL",
        Verdict::Unsupported => "UNSUPPORTED",
    }
}

#[cfg(test)]
mod tests {
    use super::{Action, USAGE, parse, render_doctor, validate_config_with};
    use crate::capability::Probe;
    use crate::capability::probe::{CompiledBackends, CudaFacts, HardwareFacts, HostFacts};
    use std::path::PathBuf;

    /// The facts of a build with no GPU backend: every CUDA value is `Unavailable`, which is the
    /// case every diagnostic output mode has to render.
    fn no_backend_facts() -> HardwareFacts {
        let reason = "the CUDA backend is not compiled into this build".to_string();
        HardwareFacts {
            backends: CompiledBackends {
                cuda: false,
                metal: false,
                mlx: false,
                vulkan: false,
            },
            cuda: CudaFacts {
                device_count: Probe::Unavailable(reason.clone()),
                first_device_integrated: Probe::Unavailable(reason.clone()),
                first_device_free_bytes: Probe::Unavailable(reason.clone()),
                first_device_total_bytes: Probe::Unavailable(reason),
            },
            host: HostFacts {
                mem_total_bytes: Probe::Measured(64 << 30),
                mem_available_bytes: Probe::Measured(32 << 30),
                mem_floor_bytes: None,
                mem_provenance: None,
                cpu_threads: 16,
            },
        }
    }

    /// Every flag a user can type appears in `--help`: the ones the old text left out were the
    /// ones a first-time operator had to find in the documentation.
    #[test]
    fn the_usage_text_names_every_flag() {
        for flag in [
            "--config",
            "--model",
            "--tokenizer-dir",
            "--family",
            "--context",
            "--kv",
            "--listen",
            "--web",
            "--web-dir",
            "--print-config",
            "--purge-kv-cache",
            "--slo-mode",
            "--slo-ttft-ms",
            "--slo-tpot-ms",
            "--slo-prefill-chunk",
            "--slo-adaptive-chunk",
            "--slo-itl-target-ms",
            "--check-config",
            "--bundle",
            "--json",
            "doctor",
            "check",
            "config validate",
            "config effective",
        ] {
            assert!(USAGE.contains(flag), "the usage text omits {flag}");
        }
    }

    /// `config validate`, `doctor --config` and `--check-config` share one implementation, so a
    /// file whose model directory is missing is invalid in all three. The old `config validate`
    /// passed it.
    #[test]
    fn one_validation_refuses_a_missing_model_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fifi.json");
        std::fs::write(
            &path,
            r#"{
                "listen": "127.0.0.1:18791",
                "api_key_env": "FIFI_TEST_VALIDATE_KEY",
                "engines": [{
                    "id": "a",
                    "family": "fake",
                    "model_dir": "/no/such/dir",
                    "tokenizer_dir": "/no/such/dir"
                }]
            }"#,
        )
        .expect("write");
        let lookup = |name: &str| {
            (name == "FIFI_TEST_VALIDATE_KEY")
                .then(|| "k".to_string())
                .ok_or(std::env::VarError::NotPresent)
        };
        let error =
            validate_config_with(&path, lookup).expect_err("the missing directory is invalid");
        assert!(error.contains("does not exist"), "{error}");
        // The same file with the directories present is valid.
        let good = dir.path().join("good.json");
        std::fs::write(
            &good,
            r#"{
                "listen": "127.0.0.1:18791",
                "api_key_env": "FIFI_TEST_VALIDATE_KEY",
                "engines": [{
                    "id": "a",
                    "family": "fake",
                    "model_dir": ".",
                    "tokenizer_dir": "."
                }]
            }"#,
        )
        .expect("write");
        let summary = validate_config_with(&good, lookup).expect("valid");
        assert_eq!(summary.engines.len(), 1);
        assert_eq!(summary.api_key_env, "FIFI_TEST_VALIDATE_KEY");
    }

    #[test]
    fn doctor_json_renders_unavailable_facts_instead_of_panicking() {
        // `doctor --json` builds this document; with a tagged enum it panicked here on every
        // build. The facts of a no-backend build are the case that has no measured CUDA value.
        let facts = no_backend_facts();
        let hardware = serde_json::to_value(&facts).expect("the facts serialize");
        let value = serde_json::json!({
            "version": "0.1.0",
            "hardware": hardware,
            "config": serde_json::Value::Null,
        });
        let text = serde_json::to_string_pretty(&value).expect("the document serializes");
        let parsed: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
        assert_eq!(
            parsed["hardware"]["cuda"]["device_count"],
            serde_json::json!({
                "evidence": "unavailable",
                "reason": "the CUDA backend is not compiled into this build",
            })
        );
        assert_eq!(
            parsed["hardware"]["host"]["mem_total_bytes"],
            serde_json::json!({"evidence": "measured", "value": 64u64 << 30})
        );
        assert_eq!(parsed["hardware"]["backends"]["cuda"], false);
    }

    #[test]
    fn doctor_text_renders_unavailable_facts() {
        let text = render_doctor(&no_backend_facts());
        assert!(
            text.contains("backends compiled in: none (fake family only)"),
            "{text}"
        );
        assert!(
            text.contains("unavailable (the CUDA backend is not compiled into this build)"),
            "{text}"
        );
        assert!(text.contains("host RAM total: 64.00 GiB"), "{text}");
    }

    fn args(text: &[&str]) -> Vec<String> {
        text.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn serve_invocations_are_not_diagnostic_actions() {
        assert!(parse(&args(&["--config", "f.json"])).is_none());
        assert!(parse(&args(&["serve", "--config", "f.json"])).is_none());
        assert!(parse(&args(&[])).is_none());
        assert!(parse(&args(&["--nonsense"])).is_none());
    }

    #[test]
    fn help_and_version_are_actions() {
        assert_eq!(parse(&args(&["--help"])), Some(Ok(Action::Help)));
        assert_eq!(parse(&args(&["--version"])), Some(Ok(Action::Version)));
    }

    #[test]
    fn a_lone_meow_is_an_action() {
        assert_eq!(parse(&args(&["meow"])), Some(Ok(Action::Meow)));
        assert!(parse(&args(&["meow", "--model", "/m"])).is_none());
    }

    #[test]
    fn check_parses_dir_and_overrides() {
        let parsed = parse(&args(&[
            "check",
            "/m",
            "--family",
            "qwen3_6_35b_a3b",
            "--context",
            "131072",
            "--kv",
            "q8",
            "--json",
        ]))
        .expect("action")
        .expect("ok");
        let Action::Check {
            model_dir,
            candidate,
            json,
            ..
        } = parsed
        else {
            panic!("expected check action");
        };
        assert_eq!(model_dir.to_str(), Some("/m"));
        assert_eq!(candidate.family.as_deref(), Some("qwen3_6_35b_a3b"));
        assert_eq!(candidate.context_limit, Some(131_072));
        assert_eq!(candidate.kv_dtype.as_deref(), Some("q8"));
        assert!(json);
    }

    #[test]
    fn check_refuses_missing_dir_and_bad_context() {
        assert!(parse(&args(&["check"])).expect("action").is_err());
        assert!(
            parse(&args(&["check", "/m", "--context", "lots"]))
                .expect("action")
                .is_err()
        );
        assert!(
            parse(&args(&["check", "/m", "--bogus"]))
                .expect("action")
                .is_err()
        );
    }

    #[test]
    fn doctor_and_config_validate_parse() {
        assert_eq!(
            parse(&args(&["doctor", "--json"])),
            Some(Ok(Action::Doctor {
                config: None,
                json: true,
                bundle: None
            }))
        );
        assert_eq!(
            parse(&args(&[
                "doctor", "--bundle", "out.json", "--config", "f.json"
            ])),
            Some(Ok(Action::Doctor {
                config: Some(PathBuf::from("f.json")),
                json: false,
                bundle: Some(PathBuf::from("out.json"))
            }))
        );
        // The two output modes are mutually exclusive: a file that
        // exists cannot be silently skipped for stdout.
        assert_eq!(
            parse(&args(&["doctor", "--bundle", "out.json", "--json"])),
            Some(Err(
                "doctor: --bundle writes a file and --json prints one; pick either".to_string()
            ))
        );
        assert!(matches!(
            parse(&args(&["config", "validate", "f.json"])),
            Some(Ok(Action::ConfigValidate(_, _)))
        ));
        assert!(matches!(
            parse(&args(&["config", "effective", "f.json"])),
            Some(Ok(Action::ConfigEffective(_, false)))
        ));
        assert!(matches!(
            parse(&args(&["config", "effective", "f.json", "--json"])),
            Some(Ok(Action::ConfigEffective(_, true)))
        ));
        assert!(
            parse(&args(&["config", "effective"]))
                .expect("action")
                .is_err()
        );
        assert!(parse(&args(&["config", "validate"])).expect("a").is_err());
        assert!(parse(&args(&["config", "print"])).expect("a").is_err());
    }

    #[test]
    fn render_doctor_names_compiled_metal_backend() {
        let mut facts = no_backend_facts();
        facts.backends.metal = true;
        let out = render_doctor(&facts);
        assert!(
            out.contains("backends compiled in: Metal (Apple Silicon)\n"),
            "{out}"
        );
    }

    #[test]
    fn render_doctor_names_compiled_vulkan_backend() {
        let mut facts = no_backend_facts();
        facts.backends.vulkan = true;
        let out = render_doctor(&facts);
        assert!(
            out.contains("backends compiled in: Vulkan (dense GGUF, opt-in)\n"),
            "{out}"
        );
    }

    #[test]
    fn write_doctor_bundle_records_sanitized_note_for_invalid_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bad_cfg = dir.path().join("bad.json");
        let out_path = dir.path().join("bundle.json");
        std::fs::write(&bad_cfg, "{not valid json").expect("write invalid config");

        let summary = super::write_doctor_bundle(&out_path, Some(&bad_cfg))
            .expect("bundle write succeeds when config is invalid");
        assert!(summary.contains("wrote"), "{summary}");
        assert!(out_path.exists());

        let text = std::fs::read_to_string(&out_path).expect("read bundle");
        let bundle: serde_json::Value =
            serde_json::from_str(&text).expect("bundle output is valid JSON");
        let engines = bundle["manifest"]
            .as_array()
            .expect("manifest array")
            .iter()
            .find(|row| row["name"] == "engines")
            .expect("engines manifest entry");
        assert_eq!(engines["status"], "unavailable");
        let detail = engines["detail"].as_str().expect("engines detail string");
        assert!(detail.contains("is invalid:"), "{detail}");

        let home = std::env::var("HOME").unwrap_or_default();
        let expected_path =
            crate::capability::bundle::sanitize_path(&bad_cfg.display().to_string(), &home);
        assert!(detail.contains(&expected_path), "{detail}");
        let home_trimmed = home.trim_end_matches('/');
        if home_trimmed.len() > 1 && bad_cfg.to_string_lossy().starts_with(home_trimmed) {
            assert!(!detail.contains(home_trimmed), "{detail}");
        }
    }
}
