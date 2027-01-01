//! Startup and shutdown of `fifisrv`.
//!
//! `SIGTERM` or `SIGINT` stops the listener, lets the running requests finish,
//! stops the engine threads, and returns. The caller then exits with code 0.
//!
//! The engines load on their own threads after the listener is bound. For a failed load of every
//! engine (for example a refused CUDA admission), the server stops by itself and returns the
//! engine's own failure. Thus the process exits non-zero with that message on stderr. One live
//! engine keeps the server up.

use std::io::Write as _;

use super::config::{Config, MINICPM5_ARCHITECTURE, RAON1_ARCHITECTURE, StartupError, config_path};
use super::fake;
use super::router::router;
use super::state::{AppState, EngineEntry};
use super::wire::state_name;
use crate::EngError;
use crate::family::flint;
use crate::family::gemma::gemma4;
use crate::family::inkling::inkling2_mini;
use crate::family::minicpm::minicpm5;
use crate::family::muse_glimmer;
use crate::family::nemochonk;
use crate::family::nemotron::nemotron_h_moe;
use crate::family::nemotron::nemotron35::factory as nemotron_factory;
use crate::family::qwen::flash_next::factory;
use crate::family::qwen::qwen36::factory as q36_factory;
use crate::family::qwen::sensenova;
use crate::family::raon::raon1;
use crate::family::sampler::{LoadedDefaults, SamplingDefaults, file_extensions_enabled};
use crate::family::serve_config::{
    EngineConfig, default_prefix_reuse, default_prefix_reuse_reason, flint_is_gguf_checkpoint,
};
use crate::sched::worker::{Engine, EngineNote, ReadyNote, ShutdownReport};
use crate::storage_guard;
use crate::tokenizer::{ChatProtocol, TokenizerBundle};
use axum::serve::ListenerExt;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use tokio::net::TcpListener;

/// Empties the prefix cache directory of every engine of `config` whose family keeps one: the
/// environment's, else the engine's `kv_cache.dir`, else the family's default location. A
/// directory that holds anything besides a cache is refused and left alone. Each directory is
/// emptied once, however many engines name it.
#[cfg(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(
        any(feature = "native-metal", feature = "native-mlx"),
        target_os = "macos",
        target_arch = "aarch64"
    )
))]
fn purge_kv_caches(config: &Config) -> Result<(), StartupError> {
    use crate::family::kv_disk as kv_cache;
    let mut done: Vec<std::path::PathBuf> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for engine in &config.engines {
        let Some((options, family_dir)) = engine.kv_cache_options() else {
            continue;
        };
        let env = kv_cache::KvEnv::from_process().for_family(family_dir);
        let Some(dir) = kv_cache::purge_dir(options, &env).map_err(StartupError)? else {
            eprintln!(
                "kv cache purge: engine {} has no cache directory (set kv_cache.dir)",
                engine.id
            );
            continue;
        };
        if done.contains(&dir) {
            continue;
        }
        let report = kv_cache::purge(&dir).map_err(StartupError)?;
        eprintln!(
            "kv cache purge: engine {}: {} entries, {} B removed from {}",
            engine.id,
            report.entries,
            report.bytes,
            dir.display()
        );
        if report.honeycomb_slabs > 0 {
            eprintln!(
                "kv cache purge: engine {}: {} Honeycomb slabs, {} B removed from {}",
                engine.id,
                report.honeycomb_slabs,
                report.honeycomb_bytes,
                dir.join(kv_cache::HONEYCOMB_PARK_SUBDIR).display()
            );
        }
        // Slabs the purge kept on purpose (#661). Informational: only `errors` fail the command.
        for kept in &report.kept {
            eprintln!("kv cache purge: engine {}: {kept}", engine.id);
        }
        for error in &report.errors {
            eprintln!("kv cache purge: engine {}: {error}", engine.id);
            errors.push(format!("engine {}: {error}", engine.id));
        }
        done.push(dir);
    }
    if !errors.is_empty() {
        return Err(StartupError(errors.join("; ")));
    }
    Ok(())
}

#[cfg(not(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(
        any(feature = "native-metal", feature = "native-mlx"),
        target_os = "macos",
        target_arch = "aarch64"
    )
)))]
fn purge_kv_caches(_config: &Config) -> Result<(), StartupError> {
    eprintln!("kv cache purge: the disk cache belongs to the CUDA build; nothing to purge");
    Ok(())
}

/// `args` are the command-line arguments after the program name.
/// The call returns after a shutdown signal, the end of the running requests
/// and the end of the supervised workers.
///
/// Diagnostic commands (`doctor`, `check`, `config validate`, `--help`, `--version`) are
/// dispatched first and never start the server. See `server::cli`. The probing they do can
/// latch the CUDA backend on failure, which is safe only because they run instead of serving. A
/// leading `serve` is stripped, so `fifisrv serve --config <path>` and `fifisrv --config <path>`
/// are the same invocation.
pub fn run_cli(args: &[String]) -> Result<(), StartupError> {
    // The diagnostic subscriber is installed first, so a start that fails still has levels,
    // timestamps and spans on its lines. It is off unless FIFI_TRACE says on.
    crate::trace::install_from_env();
    if let Some(path) = super::config::parse_check_config_args(args)? {
        let summary = super::config::preflight_config(&path, |name| std::env::var(name))?;
        println!("{}", summary.format_summary());
        return Ok(());
    }
    if let Some(action) = super::cli::parse(args) {
        return action
            .and_then(|action| super::cli::run(&action))
            .map_err(StartupError);
    }
    // A SenseNova-Decision request is one-shot: no listener, no generation.
    if args.first().map(String::as_str) == Some("decision") {
        return sensenova::decision::run(&args[1..])
            .map_err(|error| StartupError(error.describe()));
    }
    // Validate opt-in NVML telemetry flag early before model loading or port binding.
    let _ = crate::capability::nvml::read_nvml_telemetry_env()
        .map_err(|error| StartupError(error.describe()))?;
    // Configure CUDA device scheduling before `build_config` (which can probe CUDA memory
    // for hub model selection) or `start_engines` initializes any primary context.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    crate::kernels::cuda::configure_blocking_sync_from_env()
        .map_err(|error| StartupError(error.describe()))?;
    // `--purge-kv-cache` empties the on-disk prefix cache directory of each Qwen3.6 engine,
    // then the server starts as usual.
    let purge_kv_cache = args.iter().any(|arg| arg == "--purge-kv-cache");
    let without_purge: Vec<String> = args
        .iter()
        .filter(|arg| arg.as_str() != "--purge-kv-cache")
        .cloned()
        .collect();
    let served = without_purge.first().map(String::as_str) == Some("serve");
    let args: &[String] = if served {
        &without_purge[1..]
    } else {
        &without_purge
    };
    let Some((config, simplified, auth_required)) = load_cli_config(args, served)? else {
        return Ok(());
    };
    // One hardware capability record per engine start, computed here - after the arguments and
    // the configuration are known good, so a failed invocation prints no record. It is written
    // only when `FIFI_CAPABILITY_RECORD` asks for it.
    crate::family::hardware_capability::record();
    crate::family::hardware_capability::print_record_if_requested();
    let (address, key) = if auth_required {
        super::loopback_key::listen_and_key(
            &config,
            simplified,
            &super::loopback_key::Host {
                env: &|name| std::env::var(name).ok(),
                key_file: super::loopback_key::key_path(
                    std::env::var_os("XDG_CONFIG_HOME"),
                    std::env::var_os("HOME"),
                ),
                terminal: std::io::IsTerminal::is_terminal(&std::io::stderr()),
            },
            &mut |line| eprintln!("{line}"),
        )?
    } else {
        let address = config.listen_address()?;
        let mut refusals = Vec::new();
        super::config::keyless_refusals(&config, &address, &mut refusals);
        if !refusals.is_empty() {
            return Err(StartupError(refusals.join("; ")));
        }
        eprintln!(
            "api key: not required (set {}=1 to require one)",
            super::auth::REQUIRE_API_KEY_ENV
        );
        (address, String::new())
    };
    if purge_kv_cache {
        purge_kv_caches(&config)?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| StartupError(format!("cannot start the runtime: {error}")))?;
    let listener = runtime
        .block_on(TcpListener::bind(address))
        .map_err(|error| StartupError(format!("cannot listen on {address}: {error}")))?;
    let bound = listener
        .local_addr()
        .map_err(|error| StartupError(format!("cannot read the listen address: {error}")))?;
    // Install signal handlers only after engine loading completes so SIGTERM/SIGINT
    // terminates a slow or stalled startup immediately instead of buffering until serve().
    let (engines, entries, residency) = start_residency_or_engines(&runtime, &config)?;
    let state = build_app_state(&config, &key, bound, entries, residency, auth_required)?;
    attach_nvml_telemetry(&state)?;
    // The handlers exist before the banner, so a signal after the banner always drains the server.
    let shutdown = {
        let _inside_runtime = runtime.enter();
        shutdown_signal()
    };
    // Boot lines for the warm-turn and seeded-retry flips share polarity with request paths.
    let (warm_on, warm_raw) = crate::server::chat::warm_flag_on_with_raw();
    log_env_flip("warm turns", "ENGINESRV_WARM_TURNS", warm_on, warm_raw);
    let (seed_on, seed_raw) =
        crate::env_switch::env_allows_default_on_with_raw("ENGINESRV_SEED_RESENDS");
    log_env_flip(
        "seeded retries",
        "ENGINESRV_SEED_RESENDS",
        seed_on,
        seed_raw,
    );
    // A cat for the human at a terminal; a piped or redirected log never sees one
    // (a launcher that allocates a pty still captures it).
    if std::io::IsTerminal::is_terminal(&std::io::stderr()) {
        eprintln!("{}", crate::cats::AWAKE);
    }
    println!("fifisrv listening on {bound}");
    let served = runtime.block_on(serve(listener, state, shutdown));
    let mut failures = Vec::new();
    for (config, engine) in config.engines.iter().zip(engines) {
        failures.extend(shutdown_failure(&config.id, &engine.shutdown()));
    }
    outcome(served, failures)
}

fn load_cli_config(
    args: &[String],
    served: bool,
) -> Result<Option<(Config, bool, bool)>, StartupError> {
    // The simplified startup is a front end to the same path: it builds
    // a normal in-memory `Config` and everything downstream (key check,
    // listen validation, engine start, serving) is the `--config` path.
    let simplified = !args.iter().any(|arg| arg == "--config")
        && (served || args.first().map(String::as_str) == Some("--model"));
    // The API key requirement, read once. The arguments are settled first, so `--help`,
    // `--print-config` and a usage error answer without it: asking what a flag means must not
    // depend on an unrelated environment value. A start reads it before its configuration is
    // built, so a bad value fails before a download or a device probe.
    let read_auth_required = || super::auth::api_key_required(&|name| std::env::var(name));
    let (config, auth_required) = if simplified {
        // `serve --help` (and `--model <path> --help`) prints the serve flags and stops, before
        // any resolution: asking what a flag means must never start a download.
        if args.iter().any(|arg| arg == "--help" || arg == "-h") {
            println!("{}", crate::server::model_serve::USAGE);
            return Ok(None);
        }
        let parsed = crate::server::model_serve::parse_args(args)?;
        if parsed.print_config {
            let config = crate::server::model_serve::build_config(&parsed)?;
            println!("{}", crate::server::model_serve::config_json(&config));
            return Ok(None);
        }
        let auth_required = read_auth_required()?;
        (
            crate::server::model_serve::build_config(&parsed)?,
            auth_required,
        )
    } else {
        let config = Config::from_file(&config_path(args)?)?;
        let auth_required = read_auth_required()?;
        (config, auth_required)
    };
    Ok(Some((config, simplified, auth_required)))
}

type StartedEngines = (
    Vec<Engine>,
    Vec<EngineEntry>,
    Option<Arc<super::residency::ResidencyManager>>,
);

fn start_residency_or_engines(
    runtime: &tokio::runtime::Runtime,
    config: &Config,
) -> Result<StartedEngines, StartupError> {
    if config.residency.is_some() {
        let manager = Arc::new(super::residency::ResidencyManager::from_config(config)?);
        if let Some(initial) = manager.initial_engine().map(str::to_string) {
            let mgr = Arc::clone(&manager);
            let _lease = runtime
                .block_on(mgr.ensure_resident(&initial))
                .map_err(|refusal| StartupError(refusal.message))?;
        }
        Ok((Vec::new(), Vec::new(), Some(manager)))
    } else {
        let (engines, entries) = start_engines(config)?;
        if !cfg!(test) {
            spawn_stage_reporter(&entries);
        }
        Ok((engines, entries, None))
    }
}

fn build_app_state(
    config: &Config,
    key: &str,
    bound: std::net::SocketAddr,
    entries: Vec<EngineEntry>,
    residency: Option<Arc<super::residency::ResidencyManager>>,
    auth_required: bool,
) -> Result<Arc<AppState>, StartupError> {
    let tenant_keys = if auth_required {
        config.tenant_keys(|name| std::env::var(name).ok())?
    } else {
        Vec::new()
    };
    let mut state = AppState::new(key, entries)
        .with_auth_required(auth_required)
        .with_tenant_keys(tenant_keys)
        .with_tenant_namespaces(config.tenant_namespaces.clone());
    if let Some(manager) = residency {
        state = state.with_residency(manager);
    }
    if !cfg!(test) {
        state.hf().sweep_partials();
    }
    state = state
        .with_sample_trace(config.sample_trace)
        .with_loopback_listener(bound.ip().is_loopback());
    state.set_supervised_engines(config.supervised_engines);
    if let Some(web_dir) = &config.web_dir {
        // Refuse at startup, with the path named, rather than serving a
        // shell that 404s: a configured-but-missing frontend is a
        // configuration error, not a runtime surprise.
        let index = web_dir.join("index.html");
        if !index.is_file() {
            return Err(StartupError(format!(
                "web_dir {} has no index.html; build the frontend first (npm run build in web/)",
                web_dir.display()
            )));
        }
        eprintln!("web UI: serving {} at http://{bound}/", web_dir.display());
        state = state.with_web_dir(web_dir.clone());
    }
    // After every builder: the hub's download events land in the
    // monitor's ring from the first job on.
    state.wire_hub_events();
    // The lifecycle facts the banner prints also belong in the ring `GET /v1/logs` serves, so a
    // client can read what happened without scraping standard error. No key, prompt or request
    // body is recorded here.
    state.record_event(&format!("listening on {bound}"));
    if config.residency.is_none() {
        for engine in &config.engines {
            state.record_event(&format!(
                "engine {} ({}) registered",
                engine.id, engine.family
            ));
        }
    }
    Ok(Arc::new(state))
}

fn attach_nvml_telemetry(state: &Arc<AppState>) -> Result<(), StartupError> {
    let weak = Arc::downgrade(state);
    let has_active_work = Arc::new(move || {
        weak.upgrade().is_some_and(|st| {
            st.entries().into_iter().any(|entry| {
                let snap = entry.handle.metrics_snapshot();
                snap.live > 0 || snap.queued > 0
            })
        })
    });
    if let Some(sampler) = crate::capability::nvml::NvmlSampler::start_from_env(
        state.serving_counters(),
        has_active_work,
    )
    .map_err(|error| StartupError(error.describe()))?
    {
        state.attach_nvml_telemetry(sampler);
    }
    Ok(())
}

fn log_env_flip(label: &str, var: &str, enabled: bool, raw: Result<String, std::env::VarError>) {
    let state = if enabled { "ON" } else { "OFF" };
    match raw {
        Ok(value) => eprintln!("{label}: {state} ({var}={value})"),
        Err(std::env::VarError::NotPresent) => {
            eprintln!("{label}: {state} (default; {var}=0 disables)");
        }
        Err(std::env::VarError::NotUnicode(_)) => {
            eprintln!("{label}: {state} ({var} is not valid UTF-8)");
        }
    }
}

fn outcome(served: Result<(), StartupError>, failures: Vec<String>) -> Result<(), StartupError> {
    served?;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(StartupError(failures.join("; ")))
    }
}

fn shutdown_failure(id: &str, report: &ShutdownReport) -> Option<String> {
    report.failure.as_ref().map(|cause| {
        format!(
            "engine {id} ended in state {}: {cause}",
            state_name(report.state)
        )
    })
}

/// Applies the per-entry replay opt-outs to a freshly built bundle and reports the effective state
/// on stderr. The template's own load line shows the default resolution, before these overrides.
/// Called while the bundle is still uniquely held: an opt-out that cannot be applied is a startup
/// error, never a silent skip.
fn apply_replay_overrides(
    id: &str,
    bundle: &mut Arc<TokenizerBundle>,
    config: &EngineConfig,
) -> Result<(), StartupError> {
    if config.think_replay != Some(false) && config.notice_toolwrap != Some(false) {
        return Ok(());
    }
    match Arc::get_mut(bundle) {
        Some(bundle) => {
            if config.think_replay == Some(false) {
                bundle.disable_replay();
                if !cfg!(test) {
                    eprintln!("engine {id}: think replay off (config)");
                }
            } else {
                bundle.disable_notice_wrap();
                if !cfg!(test) {
                    eprintln!("engine {id}: notice wrap off (config)");
                }
            }
            Ok(())
        }
        None => Err(StartupError(format!(
            "engine {id} failed to start: the replay opt-out could not be applied (the bundle is already shared)"
        ))),
    }
}

/// What an engine's `spell_check` entry resolved to at start.
#[derive(Debug)]
enum SpellCheck {
    /// The entry sets no `spell_check`: nothing loads.
    Off,
    /// The dictionary with its word lists, as the route reports through.
    Loaded(Arc<crate::text::spellcheck::SpellChecker>),
    /// The dictionary or one of its word lists failed to load. The engine starts without the spell
    /// check and the route answers 400. Inference is never withheld over a word list.
    Failed(crate::text::spellcheck::LoadError),
}

impl SpellCheck {
    /// The dictionary the route reports through for a spell check that is on.
    fn checker(&self) -> Option<Arc<crate::text::spellcheck::SpellChecker>> {
        match self {
            SpellCheck::Loaded(checker) => Some(Arc::clone(checker)),
            SpellCheck::Off | SpellCheck::Failed(_) => None,
        }
    }

    /// The effective `spell_check` row: the dictionary's file name, or `off` with the reason a
    /// client may read. The reason holds file names, never a host path. The paths are on stderr.
    fn dictionary_value(&self) -> String {
        match self {
            SpellCheck::Loaded(checker) => checker.name().to_string(),
            SpellCheck::Failed(error) => format!("off: {}", error.reason),
            SpellCheck::Off => "off".to_string(),
        }
    }

    /// The effective `spell_check_terms` row: the word lists the dictionary loaded by file name,
    /// `none` for the dictionary alone, `off` for a spell check that is off.
    fn word_lists_value(&self) -> String {
        match self {
            SpellCheck::Loaded(checker) if checker.word_lists().is_empty() => "none".to_string(),
            SpellCheck::Loaded(checker) => checker.word_lists().join(", "),
            SpellCheck::Failed(_) | SpellCheck::Off => "off".to_string(),
        }
    }
}

/// The spell-check dictionary `POST /v1/spell-check` reports through for this entry. The word lists
/// are the shipped ones for an entry that omits `spell_check_terms`, else the named files. A
/// dictionary that cannot load is an auxiliary failure: the engine starts without it, the route
/// answers 400, and the reason is on stderr.
fn resolve_spell_check(id: &str, config: &EngineConfig) -> SpellCheck {
    let Some(dictionary) = config.spell_check.as_deref() else {
        return SpellCheck::Off;
    };
    let word_lists =
        crate::text::spellcheck::WordLists::from_config(config.spell_check_terms.clone());
    match crate::text::spellcheck::shared(dictionary, &word_lists) {
        Ok(checker) => {
            let lists = checker.word_lists();
            let layered = if lists.is_empty() {
                String::new()
            } else {
                format!(" plus the word lists {}", lists.join(", "))
            };
            eprintln!(
                "engine {id}: spell check on (dictionary {}{layered}; POST /v1/spell-check reports, prompts are never changed)",
                checker.name()
            );
            SpellCheck::Loaded(checker)
        }
        Err(error) => {
            eprintln!(
                "engine {id}: spell check off (POST /v1/spell-check answers 400): {}",
                error.detail
            );
            SpellCheck::Failed(error)
        }
    }
}

/// Renders engine loading stages on stderr while any engine is still loading. The thread writes one
/// line per real stage transition, then one ready line with the elapsed time. The family's own
/// start code announces the stages. Nothing is invented here. Failure lines are NOT printed here:
/// the existing failure log owns them. Thus this thread only ever reports what is true at the
/// moment it polls. It reports a stage only after the engine announced it, and ready only after the
/// state is `Ready`. Exits by itself after every engine has settled.
pub(crate) fn spawn_stage_reporter(entries: &[super::state::EngineEntry]) {
    let watched: Vec<(String, crate::sched::worker::EngineHandle)> = entries
        .iter()
        .map(|entry| (entry.id.clone(), entry.handle.clone()))
        .collect();
    std::thread::Builder::new()
        .name("stage-reporter".to_string())
        .spawn(move || {
            let began = std::time::Instant::now();
            let mut printed: Vec<Option<&'static str>> = vec![None; watched.len()];
            loop {
                let mut any_loading = false;
                for (index, (id, handle)) in watched.iter().enumerate() {
                    let state = handle.state();
                    let stage = handle.load_stage();
                    match state {
                        crate::sched::worker::EngineState::Loading => {
                            any_loading = true;
                            if printed[index] != stage && stage.is_some() {
                                eprintln!("engine {id}: {}...", stage.unwrap_or_default());
                                printed[index] = stage;
                            }
                        }
                        crate::sched::worker::EngineState::Ready => {
                            if printed[index].take().is_some() {
                                eprintln!(
                                    "engine {id}: ready in {:.1} s",
                                    began.elapsed().as_secs_f64()
                                );
                            }
                        }
                        _ => printed[index] = None,
                    }
                }
                if !any_loading {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        })
        .ok();
}

fn load_sampling_defaults(
    config: &EngineConfig,
) -> Result<(LoadedDefaults, std::path::PathBuf), EngError> {
    let directory = if config.family == inkling2_mini::FAMILY {
        // The publisher pin includes generation_config.json in the tokenizer bundle.
        storage_guard::require_local(&config.tokenizer_dir, "Inkling tokenizer")?;
        config.tokenizer_dir.clone()
    } else {
        crate::family::gguf_select::directory_of(&config.model_dir)
    };
    Ok((SamplingDefaults::from_model_dir(&directory)?, directory))
}

/// Starts every engine of the configuration. A failure names the engine. Every entry carries the
/// `prefix_reuse` flag of the configuration file to the chat handler and to the Q36 engine start.
/// The session-cap rule of that engine start reads the flag
/// (`family::qwen::qwen36::settings::check_prefix_reuse_cap`). Every entry also carries the
/// sampling defaults that its `generation_config.json` sets, the flag of whether that file supplied
/// them, and the policy that read it. The start line quotes all three.
fn start_engines(file: &Config) -> Result<(Vec<Engine>, Vec<EngineEntry>), StartupError> {
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    if crate::family::mlx_budget::enabled_with_default(file.engines.iter().any(|entry| {
        entry.family == inkling2_mini::FAMILY
            && inkling2_mini::factory::uses_mlx_backend(&entry.model_dir, entry.context_limit)
    })) && file
        .engines
        .iter()
        .filter(|entry| crate::family::registry::metal_resident_on_mlx(&entry.family))
        .count()
        > 1
    {
        return Err(StartupError(
            "Automatic MLX sizing requires one MLX model per server. Metal reports one shared \
             working set. FIFI_MLX_AUTO_BUDGET=1 or FIFI_MLX_WORKING_SET_MIB activates automatic \
             sizing, and the opt-in Inkling backend uses it by default."
                .into(),
        ));
    }
    let mut engines = Vec::new();
    let mut entries = Vec::new();
    for config in &file.engines {
        let (engine, entry) = start_one(config, file.prefix_reuse)?;
        entries.push(entry);
        engines.push(engine);
    }
    Ok((engines, entries))
}

/// Whether the family's accepted protocols allow the protocol a bundle bound.
///
/// A bundle on the generic protocol takes its thinking schema from its own chat template.
/// The generic constant therefore accepts it by name.
/// Every other protocol must be the constant itself.
fn protocol_is_accepted(accepted: ChatProtocol, bound: ChatProtocol) -> bool {
    accepted == bound || (accepted == ChatProtocol::GENERIC && bound.name == accepted.name)
}

/// Starts one configured engine: the exact body of the boot loop. The body is lifted so the runtime
/// add route (`POST /v1/engines`) starts engines through the same checks and notes as boot — one
/// loader, one evidence trail. `file_prefix_reuse` is the configuration file's flag, the one input
/// the loop body took from the document.
pub(crate) fn start_one(
    config: &crate::family::serve_config::EngineConfig,
    file_prefix_reuse: Option<bool>,
) -> Result<(Engine, EngineEntry), StartupError> {
    check_family_backend(config).map_err(|error| {
        StartupError(format!(
            "engine {} failed to start: {}",
            config.id,
            describe(&error)
        ))
    })?;
    // The registry lookup sits next to the staged check and before any
    // file read: an unstartable family fails fast without touching the
    // model directory.
    let starter = family_starter(&config.family).ok_or_else(|| {
        StartupError(format!(
            "engine {} failed to start: family {} has no starter in this build",
            config.id, config.family
        ))
    })?;
    // Weights must be local; refuse before the first read of the directory.
    storage_guard::require_local(&config.model_dir, "model weights").map_err(|error| {
        StartupError(format!(
            "engine {} failed to start: {}",
            config.id,
            describe(&error)
        ))
    })?;
    let (loaded, defaults_source) = load_engine_defaults(config)?;
    let (prefix_reuse, prefix_reuse_reason) =
        resolve_engine_prefix_reuse(config, file_prefix_reuse)?;
    // The block prefix-match state is process-wide (the env parse) but only
    // matters for engines whose store can cut a rolling Block entry. The
    // engine thread fires this note with the BUILT executor's own
    // capability - cuts and spacing both - when the engine becomes
    // ready, so the line reports the real store - never a factory flag
    // or the process-wide parse - and a wrong default or a stray
    // rollback stays visible before the engine serves its first request.
    let ready_note: ReadyNote = if cfg!(test) {
        None
    } else {
        block_match_note(
            &config.id,
            prefix_reuse,
            // A broken stderr pipe must not turn a Ready engine into a
            // failed one over a log line.
            |line| {
                let _ = writeln!(std::io::stderr().lock(), "{line}");
            },
        )
    };
    let slo = config.slo_config().map_err(|reason| {
        StartupError(format!("engine {} failed to start: {reason}", config.id))
    })?;
    #[cfg(feature = "native-cuda")]
    let score_head_setting = if config.family != "fake" {
        Some(
            crate::family::step::stepper::effective_score_head_setting(true).map_err(|error| {
                StartupError(format!(
                    "engine {} failed to start: {}",
                    config.id,
                    describe(&error)
                ))
            })?,
        )
    } else {
        None
    };
    let StartedEngine {
        engine,
        mut bundle,
        context_limit,
        mut effective,
    } = {
        // From the first admission of this load to the starter's return (or the spawned engine
        // thread's load completion), its host promise is visible to other fifisrv processes
        // (family/mem/host_ledger.rs). Dropping `_load_window` releases only this load's window
        // unless ownership moved into a spawned engine thread.
        let _load_window = crate::family::mem::HostLedger::begin_load();
        let started = starter(config, prefix_reuse, ready_note);
        drop(_load_window);
        started.map_err(|error| {
            StartupError(format!(
                "engine {} failed to start: {}",
                config.id,
                describe(&error)
            ))
        })?
    };
    let accepted = crate::family::protocols_for_family(&config.family);
    if !accepted.is_empty()
        && !accepted
            .iter()
            .any(|protocol| protocol_is_accepted(*protocol, bundle.protocol()))
    {
        let expected = accepted
            .iter()
            .map(|protocol| protocol.name)
            .collect::<Vec<_>>();
        return Err(StartupError(format!(
            "engine {} ({}): starter bound protocol {:?}, expected one of {expected:?}",
            config.id,
            config.family,
            bundle.protocol().name,
        )));
    }
    if slo.any_enabled() {
        engine.configure_slo(slo);
        eprintln!(
            "engine {}: SLO mode={} (ttft_ms={:?}, tpot_ms={:?}, prefill_chunk={:?}, adaptive_chunk={}, itl_target_ms={:?})",
            config.id,
            slo.mode.as_str(),
            slo.ttft_slo_ms,
            slo.tpot_slo_ms,
            slo.prefill_chunk_cap,
            slo.adaptive_chunk,
            slo.itl_target_ms
        );
    }
    // The env rollback (ENGINESRV_THINK_REPLAY=0) resolved inside
    // the template already wins over anything set here.
    apply_replay_overrides(&config.id, &mut bundle, config)?;
    let spell_check = resolve_spell_check(&config.id, config);
    // The label comes from the loader result, not from a second `exists` call, so the file
    // cannot change between the read and the log line.
    eprintln!(
        "{}",
        defaults_line(
            &config.id,
            &defaults_source,
            &loaded.values,
            loaded.from_file,
            loaded.file_extensions
        )
    );
    if config.family == flint::FAMILY {
        eprintln!(
            "flint prefix reuse: {}",
            if prefix_reuse { "on" } else { "off" }
        );
    }
    // The capability as the engine actually started with it, for `GET /v1/system`: the word
    // list's file name, never its directory.
    effective.push(crate::capability::effective::EffectiveSetting {
        key: "spell_check",
        value: spell_check.dictionary_value(),
        origin: if config.spell_check.is_some() {
            crate::capability::effective::Origin::ConfigFile
        } else {
            crate::capability::effective::Origin::Default
        },
    });
    // The word lists the dictionary actually loaded, by file name: the shipped ones when the
    // entry omitted the key (the default), else the named files; `off` with the dictionary.
    effective.push(crate::capability::effective::EffectiveSetting {
        key: "spell_check_terms",
        value: spell_check.word_lists_value(),
        origin: if config.spell_check_terms.is_some() {
            crate::capability::effective::Origin::ConfigFile
        } else {
            crate::capability::effective::Origin::Default
        },
    });
    #[cfg(feature = "native-cuda")]
    if let Some(setting) = score_head_setting {
        effective.push(setting);
    }
    // The instance identity is minted once, here, where the configured id is known.
    engine.handle().name_instance(&config.id);
    let entry = EngineEntry {
        id: config.id.clone(),
        model: config.model_name(),
        handle: engine.handle(),
        bundle,
        context_limit,
        prefix_reuse,
        prefix_reuse_reason,
        warm: std::sync::Arc::new(std::sync::Mutex::new(None)),
        chat_cache: std::sync::Arc::new(super::chat_cache::ChatResponseCache::default()),
        cassettes: std::sync::Arc::new(std::sync::Mutex::new(
            crate::family::step::cassette::CassetteRegistry::new(),
        )),
        defaults: loaded.values,
        defaults_file_extensions: loaded.file_extensions,
        effective,
        model_dir: config.model_dir.clone(),
        family: config.family.clone(),
        spell_check: spell_check.checker(),
    };
    Ok((engine, entry))
}

fn load_engine_defaults(
    config: &crate::family::serve_config::EngineConfig,
) -> Result<(LoadedDefaults, std::path::PathBuf), StartupError> {
    // A Raon-1 directory or GGUF without `generation_config.json` reads sampling defaults
    // from the weights file's header, and the start line names that file directly.
    if let Some((file, values)) = header_defaults(config).map_err(|error| {
        StartupError(format!(
            "engine {} failed to start: {}",
            config.id,
            describe(&error)
        ))
    })? {
        // A GGUF header carries neither extension member, whatever the policy: the record
        // still names the policy of the process, so every engine's start line and
        // `/v1/system` row state it alike.
        Ok((
            LoadedDefaults {
                values,
                from_file: true,
                file_extensions: file_extensions_enabled(),
            },
            file,
        ))
    } else if config.family == sensenova::FAMILY
        || config.family == sensenova::decision::FAMILY
        || config.family == nemochonk::FAMILY
        || config.family == nemotron_h_moe::FAMILY
        || crate::family::gguf_select::is_gguf_file(&config.model_dir)
    {
        Ok((
            SamplingDefaults::of_lone_file(),
            crate::family::gguf_select::directory_of(&config.model_dir)
                .join("generation_config.json"),
        ))
    } else {
        let (loaded, directory) = load_sampling_defaults(config).map_err(|error| {
            StartupError(format!(
                "engine {} failed to start: {}",
                config.id,
                describe(&error)
            ))
        })?;
        Ok((loaded, directory.join("generation_config.json")))
    }
}

fn resolve_engine_prefix_reuse(
    config: &crate::family::serve_config::EngineConfig,
    file_prefix_reuse: Option<bool>,
) -> Result<(bool, String), StartupError> {
    // Resolve the flag once, before anything consumes it: qualified Flint
    // GGUF paths (native-cuda Linux, native-metal Apple Silicon) promote
    // prefix reuse to default-on with fail-closed `FIFI_FLINT_PREFIX_REUSE=0`
    // rollback, while Flint MLX safetensors stays explicit opt-in (`=1`).
    let flint_gguf_qualified = config.family == flint::FAMILY
        && flint_is_gguf_checkpoint(&config.model_dir)
        && cfg!(any(
            all(feature = "native-cuda", target_os = "linux"),
            all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            ),
        ));
    let flint_opt_in = if flint_gguf_qualified {
        flint::prefix_reuse_for_default(true)
    } else {
        config.family == flint::FAMILY && flint::prefix_reuse_entry_enabled()
    };
    let inkling_prefix_allowed = if config.family == inkling2_mini::FAMILY {
        inkling2_mini::factory::prefix_reuse_allowed(&config.model_dir, config.context_limit)
            .map_err(|error| StartupError(format!("engine {}: {}", config.id, describe(&error))))?
    } else {
        false
    };
    let prefix_reuse = if config.family == sensenova::decision::FAMILY {
        false
    } else {
        entry_prefix_reuse_with(
            config,
            file_prefix_reuse,
            flint_opt_in,
            inkling_prefix_allowed,
        )
    };
    // One structured note when neither key is set: what was decided, why, and how to roll it
    // back. A key that is set is the operator's own decision and is not explained here.
    let prefix_reuse_reason = if config.family == sensenova::decision::FAMILY {
        "SenseNova-Decision runs whole-sequence non-causal passes without a prefix cache"
            .to_string()
    } else if file_prefix_reuse.is_none() && config.prefix_reuse.is_none() {
        let (_, mut reason) =
            default_prefix_reuse_reason(config, std::env::var_os("Q36_P2P_PREFIX").as_deref());
        if config.family == flint::FAMILY && !flint_opt_in {
            reason = "Flint keeps prefix reuse opt-in: set FIFI_FLINT_PREFIX_REUSE=1 to enable it"
                .to_string();
        } else if config.family == inkling2_mini::FAMILY && !inkling_prefix_allowed {
            reason =
                "the Inkling Metal prefix envelope is not qualified for this model".to_string();
        }
        eprintln!(
            "engine {}: prefix reuse {}: {reason} (set prefix_reuse in the configuration to override)",
            config.id,
            if prefix_reuse { "on" } else { "off" }
        );
        reason
    } else {
        let source = if config.prefix_reuse.is_some() {
            "this engine's prefix_reuse"
        } else {
            "the file's prefix_reuse"
        };
        format!("set by the configuration ({source})")
    };
    Ok((prefix_reuse, prefix_reuse_reason))
}

/// The start line of one engine: the effective sampling defaults, the file they came from,
/// and whether the extensions policy (`FIFI_SAMPLING_FILE_EXTENSIONS`) governed the read. The line
/// quotes the path of `generation_config.json` and the values in force. Thus a wrong default is
/// visible before the first request, and a receipt shows which policy applied.
fn defaults_line(
    id: &str,
    file: &std::path::Path,
    defaults: &SamplingDefaults,
    from_file: bool,
    file_extensions: bool,
) -> String {
    let values = format!(
        "temperature {}, top_p {}, top_k {}, repetition_penalty {}",
        defaults.temperature, defaults.top_p, defaults.top_k, defaults.repetition_penalty
    );
    let policy = if file_extensions {
        "sampling file extensions on"
    } else {
        "sampling file extensions off"
    };
    if from_file {
        format!(
            "engine {id}: sampling defaults {values} from {}; {policy}",
            file.display()
        )
    } else {
        format!(
            "engine {id}: sampling defaults {values} ({} absent; contract defaults); {policy}",
            file.display()
        )
    }
}

fn check_family_backend(config: &EngineConfig) -> Result<(), EngError> {
    if config.backend.as_deref() == Some("vulkan") {
        if !crate::capability::probe::CompiledBackends::of_this_build().vulkan {
            return Err(EngError::BadRequest(
                "engine config: backend \"vulkan\" requires --features native-vulkan".into(),
            ));
        }
        if config.family != crate::family::step::vulkan_serve::FAMILY {
            return Err(EngError::BadRequest(format!(
                "engine config: backend \"vulkan\" is only supported with family {}",
                crate::family::step::vulkan_serve::FAMILY
            )));
        }
    }
    match config.family.as_str() {
        muse_glimmer::FAMILY => {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            {
                let _ = config;
                Ok(())
            }
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            {
                crate::family::muse_glimmer::metal_serve::check_muse_metal_backend(
                    config.context_limit,
                )
            }
            #[cfg(not(any(
                all(feature = "native-cuda", target_os = "linux"),
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            )))]
            {
                let _ = config;
                Err(EngError::BadRequest(
                    "engine config: Muse Glimmer 1.5 requires --features native-cuda on Linux or --features native-metal on Apple Silicon".into(),
                ))
            }
        }
        flint::FAMILY => {
            if flint_is_gguf_checkpoint(&config.model_dir) {
                check_flint_gguf_backend(config)
            } else {
                flint::factory::check_backend()
            }
        }
        gemma4::FAMILY => gemma4::serve::check_backend(
            &config.model_dir,
            &crate::capability::probe::CompiledBackends::of_this_build(),
        ),
        inkling2_mini::FAMILY => {
            inkling2_mini::factory::check_backend_for_entry(&config.model_dir, config.context_limit)
        }
        crate::family::mellum::FAMILY => {
            crate::family::mellum::check_mellum_backend(config.context_limit).map(|_| ())
        }
        crate::family::step::vulkan_serve::FAMILY => {
            crate::family::step::vulkan_serve::check_vulkan_dense_backend(config.context_limit)
        }
        _ => Ok(()),
    }
}

/// The sampling defaults that the weights file of a family carries in its header, with the file
/// they came from. A Raon-1 entry reads its file. A lone GGUF file reads its own first shard
/// without scanning siblings. Any other GGUF directory without a `generation_config.json` reads the
/// first GGUF that carries a vocabulary. `None` without such a file.
fn header_defaults(
    config: &EngineConfig,
) -> Result<Option<(std::path::PathBuf, SamplingDefaults)>, EngError> {
    let file = if config.family == raon1::serve::FAMILY {
        crate::family::gguf_select::of_architecture(&config.model_dir, RAON1_ARCHITECTURE)?[0]
            .path
            .clone()
    } else if crate::family::gguf_select::is_gguf_file(&config.model_dir) {
        let first = crate::family::gguf_select::first_shard(&config.model_dir);
        match crate::tokenizer::gguf::vocabulary_gguf(&first)? {
            Some(file) => file,
            None => return Ok(None),
        }
    } else if config.model_dir.join("generation_config.json").is_file() {
        return Ok(None);
    } else {
        match crate::tokenizer::gguf::vocabulary_gguf(&config.model_dir)? {
            Some(file) => file,
            None => return Ok(None),
        }
    };
    let values = SamplingDefaults::from_gguf(&file)?;
    Ok(Some((file, values)))
}

/// One family's start result: the uniform shape every factory already produces de facto (engine
/// handle, tokenizer bundle, context limit). The result also holds the resolved per-key
/// configuration rows for a family that composes them. The rows are empty otherwise.
pub(crate) struct StartedEngine {
    pub(crate) engine: Engine,
    pub(crate) bundle: Arc<TokenizerBundle>,
    pub(crate) context_limit: u32,
    pub(crate) effective: Vec<crate::capability::effective::EffectiveSetting>,
}

/// The uniform starter signature: one config entry, the process-wide
/// prefix_reuse flag, and the ready note.
pub(crate) type Starter = fn(&EngineConfig, bool, ReadyNote) -> Result<StartedEngine, EngError>;

fn check_flint_gguf_backend(config: &EngineConfig) -> Result<(), EngError> {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    {
        crate::family::flint::metal_serve::check_flint_backend(config.context_limit).map(|_| ())
    }
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    {
        let _ = config;
        Ok(())
    }
    #[cfg(not(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )))]
    {
        let _ = config;
        Err(EngError::BadRequest(
            "engine config: Flint GGUF requires --features native-cuda on Linux or --features native-metal on Apple Silicon".into(),
        ))
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn load_flint_gguf_bundle(
    gguf_path: &Path,
    tokenizer_dir: &Path,
) -> Result<TokenizerBundle, EngError> {
    if !tokenizer_dir.as_os_str().is_empty() && tokenizer_dir.join("tokenizer.json").is_file() {
        TokenizerBundle::load_for(
            tokenizer_dir,
            &flint::factory::tokenizer_pin(),
            crate::family::FLINT_PROTOCOL,
        )
    } else {
        crate::tokenizer::gguf::bundle_from_lone_gguf_for(gguf_path, crate::family::FLINT_PROTOCOL)
    }
}

/// Builds shared `EffectiveSetting` rows for any serving family without a family-specific
/// effective-settings view, using the exact resolved values and origins known at startup.
#[allow(clippy::too_many_arguments)]
fn shared_served_effective(
    backend: &'static str,
    backend_origin: crate::capability::effective::Origin,
    weight_format: &'static str,
    checkpoint_path: &Path,
    context_limit: u32,
    context_limit_origin: crate::capability::effective::Origin,
    prefix_reuse: bool,
    prefix_reuse_origin: crate::capability::effective::Origin,
    kv_disk: bool,
    loop_passes: Option<(usize, crate::capability::effective::Origin)>,
) -> Vec<crate::capability::effective::EffectiveSetting> {
    use crate::capability::effective::{
        Origin, ServedEffectiveInput, checkpoint_label, served_effective,
    };
    let kv_disk_origin = if kv_disk {
        Origin::ConfigFile
    } else {
        Origin::Default
    };
    served_effective(&ServedEffectiveInput {
        backend,
        backend_origin,
        weight_format,
        weight_format_origin: Origin::Derived,
        checkpoint: checkpoint_label(checkpoint_path),
        context_limit,
        context_limit_origin,
        kv_dtype: None,
        kv_transform: None,
        activation_dtype: None,
        accumulation_dtype: None,
        loop_passes,
        prefix_reuse,
        prefix_reuse_origin,
        kv_disk,
        kv_disk_origin,
    })
}

fn prefix_reuse_origin_of(
    config: &EngineConfig,
    ignored: bool,
) -> crate::capability::effective::Origin {
    use crate::capability::effective::Origin;
    match (config.prefix_reuse.is_some(), ignored) {
        (true, true) => Origin::IgnoredOnThisBackend,
        (true, false) => Origin::ConfigFile,
        (false, _) => Origin::Default,
    }
}

/// Origin for a family whose prefix reuse is gated behind a FIFI_* switch (flint's fail-closed
/// rollback, inkling2_mini Metal's opt-in / hardware envelope). An explicit request that the served
/// decision turns off is IgnoredOnThisBackend, not ConfigFile. `resolved` is the served decision.
fn gated_reuse_origin(
    config: &EngineConfig,
    resolved: bool,
) -> crate::capability::effective::Origin {
    prefix_reuse_origin_of(config, config.prefix_reuse == Some(true) && !resolved)
}

fn context_origin_of(config: &EngineConfig) -> crate::capability::effective::Origin {
    if config.context_limit.is_some() {
        crate::capability::effective::Origin::ConfigFile
    } else {
        crate::capability::effective::Origin::Derived
    }
}

// `prefix_reuse` is read only on the CUDA and Metal builds; host builds never touch it.
#[cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(unused_variables)
)]
fn start_muse_glimmer(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    {
        let files =
            crate::family::gguf_select::of_architecture(&config.model_dir, muse_glimmer::ARCH)?;
        let checkpoint_path = files[0].path.clone();
        let kv_cache = config
            .kv_cache
            .as_ref()
            .map(|opts| opts.checked().map_err(EngError::BadRequest))
            .transpose()?;
        let kv_disk = kv_cache.is_some();
        let (engine, bundle, context_limit) =
            crate::family::muse_glimmer::metal_serve::start_muse_entry(
                &config.model_dir,
                &config.tokenizer_dir,
                config.context_limit,
                prefix_reuse,
                kv_cache,
                ready_note,
            )?;
        let effective = shared_served_effective(
            "metal",
            crate::capability::effective::Origin::Derived,
            "gguf",
            &checkpoint_path,
            context_limit,
            context_origin_of(config),
            prefix_reuse,
            prefix_reuse_origin_of(config, prefix_reuse),
            kv_disk,
            None,
        );
        Ok(StartedEngine {
            engine,
            bundle: Arc::new(bundle),
            context_limit,
            effective,
        })
    }
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    {
        let files =
            crate::family::gguf_select::of_architecture(&config.model_dir, muse_glimmer::ARCH)?;
        let file = files[0].path.clone();
        let bundle = TokenizerBundle::load_observed_for(
            &config.tokenizer_dir,
            crate::family::MUSE_GLIMMER_PROTOCOL,
        )?;
        let eos = bundle.eos_token_ids().to_vec();
        let sampler_vocab = usize::try_from(bundle.vocab_size())
            .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".into()))?;
        let text_identity = *bundle.identity();
        let kv_cache = config
            .kv_cache
            .as_ref()
            .map(|opts| opts.checked().map_err(EngError::BadRequest))
            .transpose()?;
        let kv_disk = kv_cache.is_some();
        let limits = crate::weights::GgufLimits {
            max_header_bytes: 128 << 20,
            max_tensor_bytes: 8 << 30,
        };
        let checkpoint_path = file.clone();
        // 512 rows * hidden 6656 = 3,407,872 values, within row_add's 4,194,304-value launch.
        let geometry = crate::family::step::prefill_geometry::PrefillGeometry {
            piece_rows: 512,
            flag: "",
        };
        let gguf_preview = crate::weights::GgufWeights::open_any_type(&file, limits, None)?;
        let spec = crate::family::muse_glimmer::MuseGlimmerGgufSpec::from_weights(&gguf_preview)?;
        drop(gguf_preview);
        let dflash2 = crate::family::step::spec_host::Dflash2ServeOptions::from_env()?;
        let init_plan_spec = crate::family::step::dormant_exec::StepPlanSpec::from_muse_glimmer(
            &spec,
            geometry.piece_rows.max(16),
            false,
        )?;
        let desc = crate::family::step::loop_step::serve::LoopCardDesc {
            arch: crate::family::muse_glimmer::ARCH,
            family: crate::family::muse_glimmer::FAMILY,
            adapter: "step.muse_glimmer",
            context: spec.context,
            vocab: spec.vocab,
            hidden: spec.hidden,
            gqa_group: spec.heads_q / spec.heads_kv.max(1),
            head_dim: spec.head_dim,
            pos_enc: spec.position_encoding(),
            ready_suffix: format!(
                " softcap={:?} logit_scale={:?}",
                spec.final_logit_softcapping, spec.logit_scale
            ),
            serial_lattice: Some(1),
            init_plan_spec,
            dflash2,
        };
        let spec_for_load = spec.clone();
        let spec_for_step = spec;
        let (engine, context_limit) = crate::family::step::loop_step::serve::start_loop_card(
            file,
            limits,
            ready_note,
            eos,
            sampler_vocab,
            text_identity,
            kv_cache,
            config.context_limit,
            prefix_reuse,
            geometry,
            desc,
            move |ctx, gguf, _file, _piece, slack, requested, keep_free| {
                let model_layers = spec_for_load.layers();
                let all_names = crate::family::step::trunk_recipe::tensors(&model_layers);
                let dense = crate::family::step::recipe::dense_tensors(
                    &model_layers,
                    Some("output.weight"),
                );
                let fuses =
                    crate::family::step::recipe::gate_fuses(&model_layers, spec_for_load.head_dim);
                let kv_per_cell =
                    crate::family::step::loop_step::step::LoopStep::swa_kv_bytes_per_cell_for(
                        &spec_for_load.is_swa,
                        spec_for_load.heads_q,
                        spec_for_load.heads_kv,
                        spec_for_load.head_dim,
                    )?;
                let target_kv = requested.unwrap_or_else(|| spec_for_load.context.min(32_768));
                let swa_layers = spec_for_load.is_swa.iter().filter(|&&swa| swa).count();
                let reserve_bytes = crate::family::step::expert_store::swa_kv_device_reserve(
                    crate::family::muse_glimmer::ARCH,
                    keep_free,
                    swa_layers,
                    spec_for_load.sliding_window,
                    slack,
                    spec_for_load.heads_kv,
                    spec_for_load.head_dim,
                    kv_per_cell,
                    u64::try_from(target_kv).unwrap_or(u64::MAX),
                )?;
                let (mut loaded, _plan) =
                    crate::family::step::expert_store::load_planned_native_dense_uninterleave_qk(
                        crate::family::muse_glimmer::ARCH,
                        ctx,
                        gguf,
                        &model_layers,
                        &all_names,
                        &dense,
                        &fuses,
                        reserve_bytes,
                        &[],
                        spec_for_load.head_dim,
                    )?;
                if let Some(scale) = spec_for_load.logit_scale
                    && (scale - 1.0).abs() > f32::EPSILON
                {
                    loaded.scale_raw_f32(ctx, "output_norm.weight", scale)?;
                }
                Ok((loaded, None))
            },
            move |slack, q8| spec_for_step.step_spec(slack, q8),
        )?;
        let effective = shared_served_effective(
            "cuda",
            crate::capability::effective::Origin::Derived,
            "gguf",
            &checkpoint_path,
            context_limit,
            context_origin_of(config),
            prefix_reuse,
            gated_reuse_origin(config, prefix_reuse),
            kv_disk,
            None,
        );
        Ok(StartedEngine {
            engine,
            bundle: Arc::new(bundle),
            context_limit,
            effective,
        })
    }
    #[cfg(not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )))]
    {
        let _ = ready_note;
        check_family_backend(config)?;
        unreachable!("muse_glimmer backend check must reject unsupported builds");
    }
}

fn start_flint(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    if flint_is_gguf_checkpoint(&config.model_dir) {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        {
            let kv_cache = config
                .kv_cache
                .as_ref()
                .map(|options| options.checked().map_err(EngError::BadRequest))
                .transpose()?;
            let kv_disk = kv_cache.is_some();
            let (engine, bundle, context_limit) =
                crate::family::flint::metal_serve::start_flint_entry(
                    &config.model_dir,
                    &config.tokenizer_dir,
                    config.context_limit,
                    prefix_reuse,
                    kv_cache,
                    ready_note,
                )?;
            let effective = shared_served_effective(
                "metal",
                crate::capability::effective::Origin::Derived,
                "gguf",
                &config.model_dir,
                context_limit,
                context_origin_of(config),
                prefix_reuse,
                gated_reuse_origin(config, prefix_reuse),
                kv_disk,
                None,
            );
            return Ok(StartedEngine {
                engine,
                bundle: Arc::new(bundle),
                context_limit,
                effective,
            });
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            let files = crate::family::gguf_select::of_architecture(
                &config.model_dir,
                flint::recipe::ARCH,
            )?;
            let file = files[0].path.clone();
            let bundle = load_flint_gguf_bundle(&file, &config.tokenizer_dir)?;
            let eos = bundle.eos_token_ids().to_vec();
            let sampler_vocab = usize::try_from(bundle.vocab_size())
                .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".into()))?;
            let text_identity = *bundle.identity();
            let kv_cache = config
                .kv_cache
                .as_ref()
                .map(|opts| opts.checked().map_err(EngError::BadRequest))
                .transpose()?;
            let kv_disk = kv_cache.is_some();
            let limits = crate::weights::GgufLimits {
                max_header_bytes: 128 << 20,
                max_tensor_bytes: 8 << 30,
            };
            let checkpoint_path = file.clone();
            let geometry = crate::family::step::prefill_geometry::PrefillGeometry::default();
            let evict_cfg = crate::family::mem::moe_evict::MoeEvictConfig::from_env()?;
            let gguf_preview = crate::weights::GgufWeights::open_any_type(&file, limits, None)?;
            let flint = crate::family::flint::recipe::FlintGgufSpec::from_weights(&gguf_preview)?;
            drop(gguf_preview);
            let init_plan_spec = crate::family::step::dormant_exec::StepPlanSpec::from_flint(
                &flint,
                geometry.piece_rows.max(16),
                false,
            )?;
            let desc = crate::family::step::loop_step::serve::LoopCardDesc {
                arch: crate::family::flint::recipe::ARCH,
                family: crate::family::flint::FAMILY,
                adapter: "step.flint",
                context: flint.context,
                vocab: flint.vocab,
                hidden: flint.hidden,
                gqa_group: flint.heads_q / flint.heads_kv.max(1),
                head_dim: flint.head_dim,
                pos_enc: flint.position_encoding(),
                ready_suffix: String::new(),
                serial_lattice: None,
                init_plan_spec,
                dflash2: None,
            };
            // The planner probes with `q8_kv` of the plan spec it opens.
            let probe_q8 = desc.init_plan_spec.q8_kv()?;
            let flint_for_load = flint.clone();
            let flint_for_step = flint;
            let (engine, context_limit) = crate::family::step::loop_step::serve::start_loop_card(
                file,
                limits,
                ready_note,
                eos,
                sampler_vocab,
                text_identity,
                kv_cache,
                config.context_limit,
                prefix_reuse,
                geometry,
                desc,
                move |ctx, gguf, path, piece, slack, requested, keep_free| {
                    let model_layers = flint_for_load.layers();
                    let all_names = crate::family::step::trunk_recipe::tensors(&model_layers);
                    let kv_per_cell =
                        crate::family::step::loop_step::step::LoopStep::swa_kv_bytes_per_cell_for(
                            &flint_for_load.is_swa,
                            flint_for_load.heads_q,
                            flint_for_load.heads_kv,
                            flint_for_load.head_dim,
                        )?;
                    // The evict path budgets against the reserve the dense path loads against, so
                    // both demand the same free bytes. A card that cannot keep it beside the
                    // smallest hot bank is refused here rather than by the planner.
                    let full_target_kv = requested.unwrap_or(flint_for_load.context);
                    let target_kv = requested.unwrap_or_else(|| full_target_kv.min(32_768));
                    let reserve_bytes =
                        crate::family::flint::recipe::dormant_flint_startup_gpu_reserve_bytes(
                            &flint_for_load,
                            keep_free,
                            slack,
                            kv_per_cell,
                            full_target_kv,
                            target_kv,
                            piece,
                        )?;
                    if evict_cfg.enabled {
                        use crate::family::step::loop_step::step::LoopStep;
                        let moe_dims = crate::family::step::moe::Dims {
                            hidden: flint_for_load.hidden,
                            inner: flint_for_load.expert_ff,
                            experts: flint_for_load.experts,
                            used: flint_for_load.experts_used,
                            gated_shared: false,
                        };
                        let (loaded, store) =
                            crate::family::step::expert_store::open_evict_store_without_routed_budgeted_swiglu(
                                ctx,
                                gguf,
                                Some(path),
                                &model_layers,
                                flint_for_load.head_dim,
                                moe_dims,
                                piece,
                                kv_per_cell,
                                evict_cfg,
                                reserve_bytes,
                                |weights: &crate::family::project::cuda::CudaWeights| {
                                    // The step planner measures free VRAM while its planning
                                    // probe is alive, so the store must leave that probe's
                                    // device footprint free beside the step floor. Measure it
                                    // with the planner's own probe builder. The probe is
                                    // external-routed because this branch puts the store in place.
                                    let max_ceiling =
                                        requested.map_or(flint_for_load.context, |req| {
                                            req.min(flint_for_load.context)
                                        });
                                    LoopStep::planning_probe_device_footprint(ctx, || {
                                        let (probe, _) = LoopStep::open_planning_probe(
                                            std::rc::Rc::clone(ctx),
                                            crate::family::project::cuda::WeightsBacking::Borrowed(
                                                weights,
                                            ),
                                            &|q8| flint_for_load.step_spec(slack, q8),
                                            probe_q8,
                                            true,
                                            max_ceiling,
                                            piece,
                                        )?;
                                        Ok(probe)
                                    })
                                },
                            )?;
                        Ok((loaded, Some(store)))
                    } else {
                        let dense = crate::family::step::recipe::dense_tensors(
                            &model_layers,
                            Some("output.weight"),
                        );
                        let fuses = crate::family::step::recipe::gate_fuses(
                            &model_layers,
                            flint_for_load.head_dim,
                        );
                        let (loaded, _plan) =
                            crate::family::step::expert_store::load_planned_native_dense(
                                "flint",
                                ctx,
                                gguf,
                                &model_layers,
                                &all_names,
                                &dense,
                                &fuses,
                                reserve_bytes,
                                &["FIFI_HOST_EXPERT_BYTES"],
                            )?;
                        Ok((loaded, None))
                    }
                },
                move |slack, q8| flint_for_step.step_spec(slack, q8),
            )?;
            let effective = shared_served_effective(
                "cuda",
                crate::capability::effective::Origin::Derived,
                "gguf",
                &checkpoint_path,
                context_limit,
                context_origin_of(config),
                prefix_reuse,
                gated_reuse_origin(config, prefix_reuse),
                kv_disk,
                None,
            );
            return Ok(StartedEngine {
                engine,
                bundle: Arc::new(bundle),
                context_limit,
                effective,
            });
        }
        #[cfg(not(any(
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        )))]
        {
            check_flint_gguf_backend(config)?;
            unreachable!("flint GGUF check must reject unsupported builds");
        }
    }
    let _ = prefix_reuse;
    flint::factory::check_backend()?;
    if config.context_limit.is_some() {
        return Err(EngError::BadRequest(
            "engine config: MLX flint checkpoints take no context_limit".into(),
        ));
    }
    if config.kv_cache.is_some() {
        return Err(EngError::BadRequest(
            "engine config: MLX flint checkpoints do not keep an on-disk kv_cache".into(),
        ));
    }
    let started =
        flint::factory::start_engine(&config.model_dir, &config.tokenizer_dir, ready_note)?;
    let effective = crate::capability::effective::flint_effective_for_build()?;
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_inkling(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(crate::family::kv_disk::KvCacheOptions::checked)
        .transpose()
        .map_err(EngError::BadRequest)?;
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    let backend =
        if inkling2_mini::factory::uses_mlx_backend(&config.model_dir, config.context_limit) {
            "mlx"
        } else {
            "metal"
        };
    #[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
    let backend = "metal";
    let (engine, bundle, context_limit, kv_disk_armed) = inkling2_mini::factory::start_engine(
        &config.model_dir,
        &config.tokenizer_dir,
        config.context_limit,
        prefix_reuse,
        kv_cache,
        ready_note,
    )?;
    #[cfg(target_pointer_width = "64")]
    let weight_format = if crate::family::inkling::inkling2::gguf_path(&config.model_dir)?.is_some()
    {
        "gguf"
    } else {
        "safetensors"
    };
    #[cfg(not(target_pointer_width = "64"))]
    let weight_format = "safetensors";
    let effective = shared_served_effective(
        backend,
        crate::capability::effective::Origin::Derived,
        weight_format,
        &config.model_dir,
        context_limit,
        context_origin_of(config),
        prefix_reuse,
        gated_reuse_origin(config, prefix_reuse),
        kv_disk_armed,
        None,
    );
    Ok(StartedEngine {
        engine,
        bundle: Arc::new(bundle),
        context_limit,
        effective,
    })
}

fn start_flash(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    use crate::family::qwen::flash_next::settings::{FlashEnv, FlashOptions};

    let env = FlashEnv::capture();
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(crate::family::kv_disk::KvCacheOptions::checked)
        .transpose()
        .map_err(EngError::BadRequest)?;
    let kv_disk = kv_cache.is_some();
    let (started, settings) = factory::start_engine_resolved(
        &config.model_dir,
        &config.tokenizer_dir,
        config.flash_next.as_ref(),
        &env,
        prefix_reuse,
        kv_cache.as_ref(),
        ready_note,
    )?;
    let effective = match settings.as_ref().filter(|settings| settings.cuda.is_none()) {
        Some(settings) => {
            let mut rows = crate::capability::effective::flash_mlx_effective(
                config
                    .flash_next
                    .as_ref()
                    .unwrap_or(&FlashOptions::default()),
                &env,
                settings,
            );
            #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
            let canonical_on = crate::family::step::state_disk::mlx_canonical_snapshot_flagged();
            #[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
            let canonical_on = false;
            let (mlx_kv_disk, mlx_kv_disk_origin) = if prefix_reuse && canonical_on {
                match crate::family::kv_disk::plan_explicit_origin(kv_cache.as_ref(), "flash_next")
                    .ok()
                    .flatten()
                {
                    Some("config") => (true, crate::capability::effective::Origin::ConfigFile),
                    Some("environment") => {
                        (true, crate::capability::effective::Origin::Environment)
                    }
                    Some(_) => (true, crate::capability::effective::Origin::Default),
                    None => (false, crate::capability::effective::Origin::Default),
                }
            } else {
                (false, crate::capability::effective::Origin::Default)
            };
            crate::capability::effective::append_prefix_and_disk_rows(
                &mut rows,
                prefix_reuse,
                prefix_reuse_origin_of(config, false),
                mlx_kv_disk,
                mlx_kv_disk_origin,
            );
            rows
        }
        None => {
            let context_origin = if config
                .flash_next
                .as_ref()
                .and_then(|opts| opts.context)
                .is_some()
            {
                crate::capability::effective::Origin::ConfigFile
            } else {
                crate::capability::effective::Origin::Derived
            };
            shared_served_effective(
                "cuda",
                crate::capability::effective::Origin::Derived,
                "gguf",
                &config.model_dir,
                started.context_limit,
                context_origin,
                prefix_reuse,
                prefix_reuse_origin_of(config, false),
                kv_disk,
                None,
            )
        }
    };
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_q36(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let (started, settings) = q36_factory::start_engine_for_family(
        &config.family,
        &config.model_dir,
        &config.tokenizer_dir,
        config.qwen36.as_ref(),
        prefix_reuse,
        ready_note,
    )?;
    // One resolution: the rows are the `config effective` view over the
    // factory's own resolved settings, beside the same options and env it
    // read (an environment variable cannot change inside the process), so
    // the server cannot report a configuration it did not start with.
    let default_options = crate::family::qwen::qwen36::settings::Q36Options::default();
    let effective = crate::capability::effective::q36_effective(
        config.qwen36.as_ref().unwrap_or(&default_options),
        std::env::var("Q36_CACHE_LIMIT").ok().as_deref(),
        crate::family::settings_types::backend_of_build(),
        &settings,
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_nemotron(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(crate::family::kv_disk::KvCacheOptions::checked)
        .transpose()
        .map_err(EngError::BadRequest)?;
    let (started, kv_disk) = nemotron_factory::start_engine(
        &config.model_dir,
        &config.tokenizer_dir,
        config.nemotron.as_ref(),
        prefix_reuse,
        kv_cache.as_ref(),
        ready_note,
    )?;
    let backend = match config.nemotron.as_ref().map(|opts| opts.backend.as_str()) {
        Some("cpu_reference") => "cpu_reference",
        _ => "cuda",
    };
    let effective = shared_served_effective(
        backend,
        crate::capability::effective::Origin::ConfigFile,
        "safetensors",
        &config.model_dir,
        started.context_limit,
        crate::capability::effective::Origin::ConfigFile,
        prefix_reuse,
        prefix_reuse_origin_of(config, false),
        kv_disk,
        None,
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_fake(
    config: &EngineConfig,
    _prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let started = fake::start(config, ready_note)?;
    Ok(StartedEngine {
        engine: started.engine,
        bundle: started.bundle,
        context_limit: started.context_limit,
        effective: Vec::new(),
    })
}

/// The Gemma4 row serves a Bolt-geometry weights file on CUDA after the shared checkpoint check.
fn start_gemma4(
    config: &EngineConfig,
    _prefix_reuse: bool,
    _ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    #[cfg(feature = "native-cuda")]
    {
        gemma4::serve::check_checkpoint(&config.model_dir)?;
        let gemma_kv_cache = config
            .gemma4
            .as_ref()
            .and_then(|options| options.kv_cache.as_ref())
            .map(crate::family::kv_disk::KvCacheOptions::checked)
            .transpose()
            .map_err(|message| EngError::BadRequest(format!("engine config: {message}")))?;
        let kv_disk = gemma_kv_cache.is_some();
        let started = gemma4::serve::start_bolt_engine(
            &config.model_dir,
            &config.tokenizer_dir,
            _ready_note,
            config.gemma4.clone().unwrap_or_default().seqs(),
            config
                .gemma4
                .as_ref()
                .and_then(gemma4::Gemma4Options::prompt_rows),
            gemma_kv_cache,
            _prefix_reuse,
        )?;
        let effective = shared_served_effective(
            "cuda",
            crate::capability::effective::Origin::Derived,
            "gguf",
            &config.model_dir,
            started.context_limit,
            context_origin_of(config),
            _prefix_reuse,
            prefix_reuse_origin_of(config, false),
            kv_disk,
            None,
        );
        Ok(StartedEngine {
            engine: started.engine,
            bundle: Arc::new(started.bundle),
            context_limit: started.context_limit,
            effective,
        })
    }
    #[cfg(not(feature = "native-cuda"))]
    Err(gemma4::serve::cuda_required(&config.model_dir))
}

fn start_nemochonk(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(crate::family::kv_disk::KvCacheOptions::checked)
        .transpose()
        .map_err(EngError::BadRequest)?;
    let (started, backend, kv_disk_armed) = nemochonk::serve::start_engine(
        &config.model_dir,
        &config.tokenizer_dir,
        config.context_limit,
        prefix_reuse,
        kv_cache,
        ready_note,
    )?;
    let effective = shared_served_effective(
        backend,
        crate::capability::effective::Origin::Default,
        nemochonk::serve::weight_format(&config.model_dir),
        &config.model_dir,
        started.context_limit,
        context_origin_of(config),
        prefix_reuse,
        gated_reuse_origin(config, prefix_reuse),
        kv_disk_armed,
        None,
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_nemotron_h_moe(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(crate::family::kv_disk::KvCacheOptions::checked)
        .transpose()
        .map_err(EngError::BadRequest)?;
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    {
        let file = nemotron_h_moe::weights::select_gguf(&config.model_dir)?;
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&file, crate::family::QWEN_PROTOCOL)?;
        let eos = bundle.eos_token_ids().to_vec();
        let sampler_vocab = usize::try_from(bundle.vocab_size())
            .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".into()))?;
        let text_identity = *bundle.identity();
        let kv_disk = if prefix_reuse {
            crate::family::kv_disk::plan_explicit_origin(kv_cache.as_ref(), nemotron_h_moe::FAMILY)?
                .is_some()
        } else {
            false
        };
        let (engine, context_limit) = nemotron_h_moe::serve::start_cuda_engine(
            file,
            nemotron_h_moe::weights::LIMITS,
            ready_note,
            eos,
            sampler_vocab,
            text_identity,
            kv_cache,
            config.context_limit,
            prefix_reuse,
            crate::family::step::prefill_geometry::PrefillGeometry {
                piece_rows: 512,
                flag: "",
            },
        )?;
        let effective = shared_served_effective(
            "cuda",
            crate::capability::effective::Origin::Derived,
            "gguf",
            &config.model_dir,
            context_limit,
            context_origin_of(config),
            prefix_reuse,
            prefix_reuse_origin_of(config, prefix_reuse),
            kv_disk,
            None,
        );
        Ok(StartedEngine {
            engine,
            bundle: Arc::new(bundle),
            context_limit,
            effective,
        })
    }
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    {
        let (started, kv_disk) = nemotron_h_moe::serve::start_engine(
            &config.model_dir,
            config.context_limit,
            prefix_reuse,
            kv_cache.as_ref(),
            ready_note,
        )?;
        let effective = shared_served_effective(
            "cpu",
            crate::capability::effective::Origin::Default,
            "gguf",
            &config.model_dir,
            started.context_limit,
            context_origin_of(config),
            prefix_reuse,
            prefix_reuse_origin_of(config, false),
            kv_disk,
            None,
        );
        Ok(StartedEngine {
            engine: started.engine,
            bundle: Arc::new(started.bundle),
            context_limit: started.context_limit,
            effective,
        })
    }
}

fn start_sensenova(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(crate::family::kv_disk::KvCacheOptions::checked)
        .transpose()
        .map_err(EngError::BadRequest)?;
    let ((started, cuda, kv_disk), backend, backend_origin) = {
        let out = sensenova::serve::start_engine(
            &config.model_dir,
            config.context_limit,
            prefix_reuse,
            kv_cache.as_ref(),
            ready_note,
        )?;
        let (backend, backend_origin) = if out.1 {
            ("cuda", crate::capability::effective::Origin::Environment)
        } else {
            ("cpu", crate::capability::effective::Origin::Default)
        };
        (out, backend, backend_origin)
    };
    let effective = shared_served_effective(
        backend,
        backend_origin,
        "gguf",
        &config.model_dir,
        started.context_limit,
        context_origin_of(config),
        cuda && prefix_reuse,
        prefix_reuse_origin_of(config, !cuda),
        kv_disk,
        None,
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_sensenova_decision(
    config: &EngineConfig,
    _prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let (started, backend, env_explicit) =
        sensenova::decision::start_engine(&config.model_dir, ready_note)?;
    eprintln!(
        "sensenova-decision: serving {} on backend {backend}",
        config.model_dir.display()
    );
    let backend_origin = if env_explicit {
        crate::capability::effective::Origin::Environment
    } else {
        crate::capability::effective::Origin::Default
    };
    let effective = shared_served_effective(
        backend,
        backend_origin,
        "gguf",
        &config.model_dir,
        started.context_limit,
        crate::capability::effective::Origin::Derived,
        false,
        prefix_reuse_origin_of(config, config.prefix_reuse == Some(true)),
        false,
        None,
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

/// The Raon-1 row. The weights are one GGUF file of architecture `raon1`. A directory may also hold
/// a draft model, which is skipped. The tokenizer comes from the same file.
fn start_raon1(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let files = crate::family::gguf_select::of_architecture(&config.model_dir, RAON1_ARCHITECTURE)?;
    if files.len() > 1 {
        let others: Vec<String> = files[1..]
            .iter()
            .map(|file| file.path.display().to_string())
            .collect();
        eprintln!(
            "engine {}: serving {}, the largest of {} raon1 files; name one file as model_dir to choose another ({})",
            config.id,
            files[0].path.display(),
            files.len(),
            others.join(", ")
        );
    }
    let file = &files[0].path;
    let protocol = raon1::protocol_for_gguf(file)?;
    let bundle = crate::tokenizer::gguf::bundle_from_gguf_for(file, protocol)?;
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(|opts| opts.checked().map_err(EngError::BadRequest))
        .transpose()?;
    let kv_disk = kv_cache.is_some();
    let (loop_passes, loop_from_env) = raon1::resolved_loop_passes()?;
    let loop_origin = if loop_from_env {
        crate::capability::effective::Origin::Environment
    } else {
        crate::capability::effective::Origin::Default
    };
    let started = raon1::serve::start_raon1_engine(
        file,
        config.context_limit,
        bundle,
        kv_cache,
        prefix_reuse,
        ready_note,
    )?;
    let (backend, backend_origin) = if raon1::serve::raon_metal_active() {
        ("metal", crate::capability::effective::Origin::Environment)
    } else {
        ("cuda", crate::capability::effective::Origin::Derived)
    };
    let effective = shared_served_effective(
        backend,
        backend_origin,
        "gguf",
        file,
        started.context_limit,
        context_origin_of(config),
        prefix_reuse,
        prefix_reuse_origin_of(config, false),
        kv_disk,
        Some((loop_passes, loop_origin)),
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

/// The MiniCPM5 row. The weights are one GGUF file of architecture `minicpm5_moe`. The tokenizer
/// bundle and the chat template come from the same file.
fn start_minicpm5(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let files =
        crate::family::gguf_select::of_architecture(&config.model_dir, MINICPM5_ARCHITECTURE)?;
    if files.len() > 1 {
        let others: Vec<String> = files[1..]
            .iter()
            .map(|file| file.path.display().to_string())
            .collect();
        eprintln!(
            "engine {}: serving {}, the largest of {} minicpm5 files; name one file as model_dir \
             to choose another ({})",
            config.id,
            files[0].path.display(),
            files.len(),
            others.join(", ")
        );
    }
    let file = &files[0].path;
    let bundle =
        crate::tokenizer::gguf::bundle_from_gguf_for(file, crate::family::MINICPM5_PROTOCOL)?;
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(|opts| opts.checked().map_err(EngError::BadRequest))
        .transpose()?;
    let kv_disk = kv_cache.is_some();
    let started = minicpm5::serve::start_minicpm5_engine(
        file,
        config.context_limit,
        bundle,
        kv_cache,
        prefix_reuse,
        ready_note,
    )?;
    let effective = shared_served_effective(
        "cuda",
        crate::capability::effective::Origin::Derived,
        "gguf",
        file,
        started.context_limit,
        context_origin_of(config),
        prefix_reuse,
        prefix_reuse_origin_of(config, false),
        kv_disk,
        None,
    );
    Ok(StartedEngine {
        engine: started.engine,
        bundle: Arc::new(started.bundle),
        context_limit: started.context_limit,
        effective,
    })
}

fn start_inkling2(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    use crate::family::inkling::inkling2;
    let (backend, backend_from_env) = inkling2::TextBackend::from_env()?
        .ok_or_else(|| EngError::BadRequest(inkling2::enable_text_backend()))?;
    #[cfg(target_pointer_width = "64")]
    {
        let env_context = inkling2::env_text_context()?;
        let context = config.context_limit.or(env_context);
        let context_origin = if config.context_limit.is_some() {
            crate::capability::effective::Origin::ConfigFile
        } else if env_context.is_some() {
            crate::capability::effective::Origin::Environment
        } else {
            crate::capability::effective::Origin::Derived
        };
        let kv_cache = config
            .kv_cache
            .as_ref()
            .map(crate::family::kv_disk::KvCacheOptions::checked)
            .transpose()
            .map_err(EngError::BadRequest)?;
        let kv_disk = kv_cache.is_some();
        let (engine, bundle, context_limit) = inkling2::start_engine(
            backend,
            &config.model_dir,
            &config.tokenizer_dir,
            inkling2::TextSettings {
                context,
                prefix_reuse,
                kv_cache,
            },
            ready_note,
        )?;
        let backend_name = match backend {
            inkling2::TextBackend::Cpu => "cpu",
            inkling2::TextBackend::Cuda => "cuda",
        };
        let backend_origin = if backend_from_env {
            crate::capability::effective::Origin::Environment
        } else {
            crate::capability::effective::Origin::Default
        };
        let weight_format = if inkling2::gguf_path(&config.model_dir)?.is_some() {
            "gguf"
        } else {
            "safetensors"
        };
        let effective = shared_served_effective(
            backend_name,
            backend_origin,
            weight_format,
            &config.model_dir,
            context_limit,
            context_origin,
            prefix_reuse,
            prefix_reuse_origin_of(config, false),
            kv_disk,
            None,
        );
        Ok(StartedEngine {
            engine,
            bundle: Arc::new(bundle),
            context_limit,
            effective,
        })
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        let _ = (backend, backend_from_env, config, ready_note, prefix_reuse);
        Err(EngError::BadRequest(
            "Inkling text serving requires a 64-bit build".into(),
        ))
    }
}

fn start_mellum(
    config: &EngineConfig,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let kv_cache = config
        .kv_cache
        .as_ref()
        .map(|options| options.checked().map_err(EngError::BadRequest))
        .transpose()?;
    let kv_disk = kv_cache.is_some();
    let (engine, bundle, context_limit) = crate::family::mellum::serve::start_mellum_entry(
        &config.model_dir,
        &config.tokenizer_dir,
        config.context_limit,
        prefix_reuse,
        kv_cache,
        ready_note,
    )?;
    let effective = shared_served_effective(
        "metal",
        crate::capability::effective::Origin::Derived,
        "gguf",
        &config.model_dir,
        context_limit,
        context_origin_of(config),
        prefix_reuse,
        prefix_reuse_origin_of(config, false),
        kv_disk,
        None,
    );
    Ok(StartedEngine {
        engine,
        bundle: Arc::new(bundle),
        context_limit,
        effective,
    })
}

fn start_vulkan_dense(
    config: &EngineConfig,
    _prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let (engine, bundle, context_limit) =
        crate::family::step::vulkan_serve::start_vulkan_dense_entry(
            &config.model_dir,
            &config.tokenizer_dir,
            config.context_limit,
            ready_note,
        )?;
    let backend_origin = if config.backend.is_some() {
        crate::capability::effective::Origin::ConfigFile
    } else {
        crate::capability::effective::Origin::Default
    };
    let effective = shared_served_effective(
        "vulkan",
        backend_origin,
        "gguf",
        &config.model_dir,
        context_limit,
        context_origin_of(config),
        false,
        prefix_reuse_origin_of(config, true),
        false,
        None,
    );
    Ok(StartedEngine {
        engine,
        bundle: Arc::new(bundle),
        context_limit,
        effective,
    })
}

/// Starter dispatch for recognized families, not a list of usable backends.
/// The config gate owns the unknown-family rejection text.
/// Per-family policy flags live in `crate::family::registry::FAMILY_METADATA`.
const FAMILY_STARTERS: &[(&str, Starter)] = &[
    (flint::FAMILY, start_flint),
    (muse_glimmer::FAMILY, start_muse_glimmer),
    (inkling2_mini::FAMILY, start_inkling),
    (factory::FAMILY, start_flash),
    (q36_factory::FAMILY, start_q36),
    (q36_factory::DENSE_FAMILY, start_q36),
    (nemotron_factory::FAMILY, start_nemotron),
    (nemotron_h_moe::FAMILY, start_nemotron_h_moe),
    (gemma4::FAMILY, start_gemma4),
    (sensenova::FAMILY, start_sensenova),
    (sensenova::decision::FAMILY, start_sensenova_decision),
    (nemochonk::FAMILY, start_nemochonk),
    (raon1::serve::FAMILY, start_raon1),
    (minicpm5::serve::FAMILY, start_minicpm5),
    (crate::family::inkling::inkling2::FAMILY, start_inkling2),
    (crate::family::mellum::FAMILY, start_mellum),
    (
        crate::family::step::vulkan_serve::FAMILY,
        start_vulkan_dense,
    ),
    (fake::FAMILY, start_fake),
];

/// The families whose weights live for the whole process: the Qwen3.6 and Flash-Next starters
/// allocate them once and never free them. For the same reason, their one-engine-per-process guard
/// refuses a second start. Stopping such an engine ends its jobs but returns no memory until the
/// server process restarts.
pub(crate) fn holds_memory_until_restart(family: &str) -> bool {
    crate::family::registry::holds_memory_until_restart(family)
}

/// The per-entry prefix-reuse decision, pure in its inputs so the family exclusion is testable
/// without an engine. The engine's own key wins over the file flag. With both unset, the flag
/// resolves to the family default (on only for the qualified reuse paths, and only on the CUDA
/// build). Either explicit flag overrides for every family. Flint additionally needs the env opt-in
/// (FIFI_FLINT_PREFIX_REUSE, read once at load) because its snapshots are not qualified yet.
#[cfg(test)]
fn entry_prefix_reuse(engine: &EngineConfig, file_flag: Option<bool>, flint_opt_in: bool) -> bool {
    entry_prefix_reuse_with(engine, file_flag, flint_opt_in, false)
}

fn entry_prefix_reuse_with(
    engine: &EngineConfig,
    file_flag: Option<bool>,
    flint_opt_in: bool,
    inkling_metal_opt_in: bool,
) -> bool {
    let flag = engine
        .prefix_reuse
        .or(file_flag)
        .unwrap_or_else(|| default_prefix_reuse(engine));
    flag && (engine.family != inkling2_mini::FAMILY || inkling_metal_opt_in)
        && (engine.family != flint::FAMILY || flint_opt_in)
}

/// The registry's family names, for the uniqueness pin in tests.
#[cfg(test)]
pub(crate) fn family_names() -> Vec<&'static str> {
    FAMILY_STARTERS.iter().map(|(name, _)| *name).collect()
}

pub(crate) fn family_starter(family: &str) -> Option<Starter> {
    FAMILY_STARTERS
        .iter()
        .find(|(name, _)| *name == family)
        .map(|&(_, starter)| starter)
}

/// The startup line for the block prefix-match. The helper only formats. It returns `None` for a
/// config that opted out of `prefix_reuse`. It also returns that value for an engine whose ready
/// note reported that the built executor's store cannot cut a rolling Block entry. The worker plans
/// intermediate save points only for a store with at least two LRU entries. Today that is the MLX
/// Q36-style start with `prefix_reuse` - Qwen3.6 and dense Qwen3.8. Test suppression is the
/// caller's job: the startup site passes no note under `cfg!(test)`. A rolled-back spacing prints
/// the off line so a stray rollback stays visible.
fn block_match_line(
    id: &str,
    prefix_reuse: bool,
    cuts_block: bool,
    spacing: Option<usize>,
) -> Option<String> {
    if !prefix_reuse || !cuts_block {
        return None;
    }
    Some(match spacing {
        Some(spacing) => format!("engine {id}: block prefix-match on (spacing {spacing} tokens)"),
        None => format!("engine {id}: block prefix-match off (rollback)"),
    })
}

/// The one-shot engine note that prints to `sink`. On [`EngineNote::Ready`] it prints
/// [`block_match_line`]: the cuts flag AND the executor's own spacing. Thus the line can never
/// disagree with the executor that will do the cutting. On [`EngineNote::Failed`] it prints the
/// failure line `/ready`'s log builds (`engine {id} failed: {cause}`). Thus a load that fails
/// before anyone polls the server is no longer silent. The sink is a parameter so a test can
/// capture the line. The production sink is stderr, where a broken pipe must not fail the engine.
fn block_match_note<S>(id: &str, prefix_reuse: bool, sink: S) -> ReadyNote
where
    S: FnOnce(&str) + Send + 'static,
{
    let id = id.to_string();
    Some(Box::new(move |note| match note {
        EngineNote::Ready(capability) => {
            if let Some(line) =
                block_match_line(&id, prefix_reuse, capability.cuts_block, capability.spacing)
            {
                sink(&line);
            }
        }
        EngineNote::Failed(cause) => sink(&format!("engine {id} failed: {cause}")),
    }))
}

fn describe(error: &EngError) -> String {
    error.describe()
}

/// How often the boot watch reads the engine states.
const BOOT_WATCH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Resolves for a startup that has failed for good: every engine has left `Loading` and none of
/// them can take a job. It never resolves after any engine is `Ready` or `Busy`. A server with one
/// live engine keeps serving, and `/ready` and `/v1/models` show the failed ones. It also never
/// resolves for a server with no engines. `Config` rejects such a server. The guard is defensive.
/// The watch samples every `BOOT_WATCH_INTERVAL`: an engine that is Ready for less than one sample
/// and then fails natively is not seen as live. That needs a job queued during the load, and the
/// cost is only an early exit of a server that was never useful.
///
/// The engine threads load in the background after the listener is bound. Thus, without this watch,
/// a refused load (for example "cuda admission") leaves a process that is up and never ready.
async fn boot_failed(handles: &[crate::sched::worker::EngineHandle]) {
    use crate::sched::worker::EngineState;
    if handles.is_empty() {
        return std::future::pending().await;
    }
    loop {
        let states: Vec<EngineState> = handles.iter().map(|handle| handle.state()).collect();
        if states
            .iter()
            .any(|state| matches!(state, EngineState::Ready | EngineState::Busy))
        {
            return std::future::pending().await;
        }
        if !states.contains(&EngineState::Loading) {
            return;
        }
        tokio::time::sleep(BOOT_WATCH_INTERVAL).await;
    }
}

/// Resolves once an engine has failed natively and no engine can still serve, in a supervised
/// worker only. Its exit hands the device memory back and the front replaces the worker, which also
/// drops its host-ledger promise. The worker's own stop already refuses to flush a natively failed
/// executor. Without the marker the future never resolves.
async fn terminal_failure(handles: &[crate::sched::worker::EngineHandle], enabled: bool) {
    use crate::sched::worker::EngineState;
    if !enabled {
        return std::future::pending().await;
    }
    loop {
        let states: Vec<EngineState> = handles.iter().map(|handle| handle.state()).collect();
        let failed_natively = states
            .iter()
            .any(|state| matches!(state, EngineState::NativeFailed));
        let can_serve = states.iter().any(|state| {
            matches!(
                state,
                EngineState::Loading | EngineState::Ready | EngineState::Busy
            )
        });
        if failed_natively && !can_serve {
            return;
        }
        tokio::time::sleep(BOOT_WATCH_INTERVAL).await;
    }
}

/// Serves until `shutdown` resolves or every engine has failed to load. In the second case the
/// server drains and returns `Ok`. The caller's engine shutdown reports the recorded causes, so the
/// process exits non-zero with the engine's own message on stderr.
///
/// In the second case the process is already ending with a failure, and the drain is short. No
/// engine can take a job, so every in-flight request fails at once. A SIGTERM that arrives during
/// that drain is absorbed by the installed handler and changes nothing, since the exit is already
/// under way.
///
/// A supervised worker (started by a front with `supervisor::SUPERVISED_ENV`) also ends after a
/// native engine failure that leaves no engine able to serve. It exits the same way, and the
/// front's residency manager replaces it. An operator-run server keeps answering the failure.
pub(crate) async fn serve(
    listener: TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), StartupError> {
    let exit_on_native_failure = std::env::var_os(super::supervisor::SUPERVISED_ENV).is_some();
    serve_with_exit_policy(listener, state, shutdown, exit_on_native_failure).await
}

async fn serve_with_exit_policy(
    listener: TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    exit_on_native_failure: bool,
) -> Result<(), StartupError> {
    let handles: Vec<crate::sched::worker::EngineHandle> = state
        .entries()
        .iter()
        .map(|entry| entry.handle.clone())
        .collect();
    let shutdown = async move {
        tokio::select! {
            () = shutdown => {}
            () = boot_failed(&handles) => {}
            () = terminal_failure(&handles, exit_on_native_failure) => {}
        }
    };
    let listener = listener.tap_io(|stream| {
        if let Err(error) = stream.set_nodelay(true) {
            eprintln!("fifisrv: cannot set TCP_NODELAY on an accepted connection: {error}");
        }
    });
    let served = axum::serve(
        listener,
        router(Arc::clone(&state)).into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
    .map_err(|error| StartupError(format!("server failure: {error}")));
    served?;
    // The supervised workers and residency-managed workers are this server's own processes:
    // a server that stops takes their memory off the card with it after draining checkpoints.
    tokio::task::spawn_blocking(move || {
        state.workers().stop_all();
        if let Some(residency) = state.residency() {
            residency.stop_all();
        }
    })
    .await
    .map_err(|error| StartupError(format!("stopping the supervised workers: {error}")))
}

/// The call needs a running Tokio runtime. A signal that arrives before the first poll is not lost.
/// A second signal after the first asks a waiting disk-cache flush to give up. For a process that
/// cannot install the handlers, the future waits for the interrupt signal alone.
fn shutdown_signal() -> impl Future<Output = ()> + Send + 'static {
    #[cfg(unix)]
    let streams = {
        use tokio::signal::unix::{SignalKind, signal};
        signal(SignalKind::terminate())
            .and_then(|terminate| signal(SignalKind::interrupt()).map(|int| (terminate, int)))
    };
    async move {
        #[cfg(unix)]
        if let Ok((mut terminate, mut interrupt)) = streams {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = interrupt.recv() => {}
            }
            // The first signal starts the graceful stop. A second one, of either kind, tells a
            // stop that is still writing prefixes to disk to give up at once.
            tokio::spawn(async move {
                tokio::select! {
                    _ = terminate.recv() => {}
                    _ = interrupt.recv() => {}
                }
                eprintln!("fifisrv: second stop signal: not waiting for unsaved prefixes");
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                crate::family::kv_disk::request_hurry();
            });
            return;
        }
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use crate::family::hardware_capability::record_requested;

    #[test]
    fn the_capability_record_switch_is_on_only_for_the_enable_words() {
        for value in ["1", "true", "on", " ON ", "True"] {
            assert!(record_requested(Some(value)), "{value:?}");
        }
        for value in ["0", "false", "off", "yes", "", "2"] {
            assert!(!record_requested(Some(value)), "{value:?}");
        }
        assert!(
            !record_requested(None),
            "an absent variable keeps ordinary output"
        );
    }

    #[test]
    fn a_generic_bundle_with_its_own_thinking_schema_passes_the_family_check() {
        use crate::family::QWEN_PROTOCOL;
        use crate::tokenizer::{ChatProtocol, ThinkingSchema};

        for thinking in [ThinkingSchema::Unsupported, ThinkingSchema::ModelControlled] {
            let derived = ChatProtocol {
                thinking,
                ..ChatProtocol::GENERIC
            };
            assert!(super::protocol_is_accepted(ChatProtocol::GENERIC, derived));
            assert!(!super::protocol_is_accepted(QWEN_PROTOCOL, derived));
        }
        assert!(super::protocol_is_accepted(QWEN_PROTOCOL, QWEN_PROTOCOL));
        assert!(!super::protocol_is_accepted(
            ChatProtocol::GENERIC,
            QWEN_PROTOCOL
        ));
    }

    #[test]
    fn inkling_mlx_prefix_reuse_remains_default_off_and_accepts_explicit_opt_in() {
        let mut mini = engine_of(crate::family::inkling::inkling2_mini::FAMILY, None);
        assert!(!crate::family::serve_config::default_prefix_reuse_with(
            &mini, None
        ));
        assert!(!super::entry_prefix_reuse_with(&mini, None, false, true));
        mini.prefix_reuse = Some(true);
        assert!(super::entry_prefix_reuse_with(&mini, None, false, true));
        mini.prefix_reuse = Some(false);
        assert!(!super::entry_prefix_reuse_with(
            &mini,
            Some(true),
            false,
            true
        ));
    }

    #[test]
    fn serve_help_prints_the_flags_and_starts_nothing() {
        // `serve --help` resolves no model, so it cannot download one and cannot fail on a
        // missing one.
        super::run_cli(&["serve".to_string(), "--help".to_string()]).expect("help exits cleanly");
        super::run_cli(&[
            "--model".to_string(),
            "/no/such/model".to_string(),
            "-h".to_string(),
        ])
        .expect("help exits cleanly");
    }

    use super::{
        apply_replay_overrides, block_match_line, block_match_note, defaults_line,
        entry_prefix_reuse, outcome, serve, shutdown_failure, start_engines,
    };
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    use crate::family::qwen::flash_next::factory;
    use crate::family::qwen::flash_next::settings::FlashOptions;
    use crate::family::qwen::qwen36::factory as q36_factory;
    use crate::family::qwen::qwen36::settings::Q36Options;
    use crate::family::sampler::SamplingDefaults;
    use crate::family::serve_config::{EngineConfig, FakeOptions};
    use crate::sched::worker::PrefixCapability;
    use crate::sched::worker::{EngineNote, EngineState, ShutdownReport};
    use crate::server::config::{Config, StartupError};
    use crate::server::state::AppState;
    use crate::server::testkit;
    use std::io::{Read, Write};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::net::TcpListener;

    /// A configuration file with the given engines. The listen address and the key variable are
    /// not used by `start_engines`.
    fn file_with(engines: Vec<EngineConfig>, prefix_reuse: Option<bool>) -> Config {
        Config {
            listen: "127.0.0.1:0".to_string(),
            api_key_env: "UNUSED".to_string(),
            allow_lan: false,
            tenant_keys_env: Default::default(),
            tenant_namespaces: Default::default(),
            prefix_reuse,
            sample_trace: false,
            supervised_engines: false,
            residency: None,
            web_dir: None,
            engines,
            raw_engines: Vec::new(),
        }
    }

    fn engine_config(id: &str, options: Option<FakeOptions>) -> EngineConfig {
        EngineConfig {
            id: id.to_string(),
            model_dir: std::env::temp_dir().join("fake-model-dir"),
            tokenizer_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("src/server/testdata/tokenizer"),
            family: "fake".to_string(),
            backend: None,
            think_replay: None,
            notice_toolwrap: None,
            spell_check: None,
            spell_check_terms: None,
            kv_cache: None,
            prefix_reuse: None,
            slo: None,
            model: Some("demo".to_string()),
            context_limit: Some(512),
            fake: options,
            flash_next: None,
            qwen36: None,
            nemotron: None,
            gemma4: None,
        }
    }

    /// The three outcomes of an entry's spell check, and what `/v1/system` shows for each:
    /// nothing without `spell_check`; the dictionary with the shipped lists when the entry
    /// omits `spell_check_terms`; and `off: <reason>`, naming the file and the line but never
    /// a directory, when a word list is refused.
    #[test]
    fn spell_check_rows_name_the_dictionary_its_lists_or_the_reason_without_paths() {
        use super::{SpellCheck, resolve_spell_check};

        let dir = tempfile::tempdir().expect("tempdir");
        let dic = dir.path().join("test.dic");
        std::fs::write(&dic, "4\nhello\nworld\nthe\nreceive\n").expect("write dic");

        let mut config = engine_config("e", None);
        let off = resolve_spell_check("e", &config);
        assert!(matches!(off, SpellCheck::Off));
        assert_eq!(off.dictionary_value(), "off");
        assert_eq!(off.word_lists_value(), "off");
        assert!(off.checker().is_none());

        config.spell_check = Some(dic.clone());
        let loaded = resolve_spell_check("e", &config);
        assert_eq!(loaded.dictionary_value(), "test.dic");
        assert_eq!(
            loaded.word_lists_value(),
            "inference.dic, file-extensions.dic, computing.dic",
            "an omitted key is the shipped lists"
        );
        let checker = loaded.checker().expect("the route reports through it");
        assert_eq!(checker.word_lists().len(), 3);

        config.spell_check_terms = Some(Vec::new());
        let bare = resolve_spell_check("e", &config);
        assert_eq!(bare.dictionary_value(), "test.dic");
        assert_eq!(bare.word_lists_value(), "none", "an explicit empty list");

        let list = dir.path().join("terms.dic");
        std::fs::write(&list, "PyTorch\n").expect("write terms");
        config.spell_check_terms = Some(vec![list]);
        let failed = resolve_spell_check("e", &config);
        assert_eq!(
            failed.dictionary_value(),
            "off: spell check word list terms.dic line 1 refuses `PyTorch`: write it in lowercase: a lowercase term also covers the capitalized form, and a word with another capital letter is never reported"
        );
        assert_eq!(failed.word_lists_value(), "off");
        assert!(failed.checker().is_none(), "the route answers 400");
        match &failed {
            SpellCheck::Failed(error) => {
                assert!(
                    !error
                        .reason
                        .contains(dir.path().to_str().expect("utf-8 path"))
                );
                assert!(error.detail.starts_with("spell check word list "));
                assert!(
                    error
                        .detail
                        .contains(dir.path().to_str().expect("utf-8 path"))
                );
            }
            _ => panic!("a refused word list is a failure, not a silent dictionary"),
        }
    }

    #[test]
    fn inkling_sampling_defaults_follow_the_pinned_tokenizer_directory() {
        let model = tempfile::tempdir().unwrap();
        let tokenizer = tempfile::tempdir().unwrap();
        std::fs::write(
            model.path().join("generation_config.json"),
            r#"{"temperature":0.25}"#,
        )
        .unwrap();
        std::fs::write(
            tokenizer.path().join("generation_config.json"),
            r#"{"temperature":1.0}"#,
        )
        .unwrap();
        let mut config = engine_config("inkling", None);
        config.model_dir = model.path().to_owned();
        config.tokenizer_dir = tokenizer.path().to_owned();
        config.family = crate::family::inkling::inkling2_mini::FAMILY.into();
        let load = |config: &EngineConfig| {
            super::load_sampling_defaults(config)
                .unwrap()
                .0
                .values
                .temperature
        };
        assert_eq!(load(&config), 1.0);
        config.family = "fake".into();
        assert_eq!(load(&config), 0.25);
    }

    /// A tokenizer dir carrying the PINNED qwen template, so an entry's
    /// bundle resolves replay by the template default and the config
    /// opt-out is distinguishable from the default.
    fn pinned_tokenizer_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let source =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/server/testdata/tokenizer");
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ] {
            std::fs::copy(source.join(name), dir.path().join(name)).expect("copy fixture");
        }
        std::fs::copy(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/chat_template.jinja"),
            dir.path().join("chat_template.jinja"),
        )
        .expect("copy the pinned template");
        dir
    }

    /// A test engine for the resolver: only the fields the resolver reads
    /// (family, qwen36) vary; everything else is inert.
    fn engine_of(family: &str, qwen36: Option<Q36Options>) -> EngineConfig {
        EngineConfig {
            id: "resolver-test".to_string(),
            model_dir: std::env::temp_dir().join("resolver-test"),
            tokenizer_dir: std::env::temp_dir().join("resolver-test"),
            family: family.to_string(),
            backend: None,
            think_replay: None,
            notice_toolwrap: None,
            spell_check: None,
            spell_check_terms: None,
            kv_cache: None,
            prefix_reuse: None,
            slo: None,
            model: None,
            context_limit: None,
            fake: None,
            flash_next: None,
            qwen36,
            nemotron: None,
            gemma4: None,
        }
    }

    #[test]
    fn sensenova_cpu_refuses_explicit_kv_cache() {
        if std::env::var("FIFI_SENSENOVA_CUDA").as_deref() == Ok("1") {
            return;
        }
        let mut engine = engine_of(crate::family::qwen::sensenova::FAMILY, None);
        engine.kv_cache = Some(crate::family::kv_disk::KvCacheOptions {
            dir: Some(std::env::temp_dir().join("sensenova-cpu-kv-test")),
            quota_bytes: Some(1 << 30),
            enabled: Some(true),
        });
        let err = super::start_sensenova(&engine, false, None)
            .err()
            .expect("CPU SenseNova must refuse explicit kv_cache");
        assert!(
            err.describe().contains("SenseNova CPU serving"),
            "{}",
            err.describe()
        );
    }

    /// The pinned unset-key table, by build: on the CUDA build only the three
    /// qualified reuse paths (Flash-Next, Qwen3.6 and the Bolt serve) default on; on every
    /// other build all families default off. Pinned here so a default change
    /// must edit this table, not ride along silently.
    #[test]
    fn the_unset_key_resolves_to_the_pinned_family_table() {
        let q36_options = |tiered: bool| {
            if !tiered {
                return None;
            }
            Some(Q36Options {
                tiered: Some(Default::default()),
                ..Q36Options::default()
            })
        };
        for family in super::family_names() {
            let plain_q36 = q36_options(false);
            let pinned = pinned_default(family, &plain_q36, false);
            let engine = engine_of(
                family,
                if family == q36_factory::FAMILY {
                    plain_q36
                } else {
                    None
                },
            );
            assert_eq!(
                crate::family::serve_config::default_prefix_reuse_with(&engine, None),
                pinned,
                "unset key must match the pinned table for {family} on this build"
            );
            assert_eq!(
                super::entry_prefix_reuse(&engine, None, false),
                pinned,
                "the entry flag must match the pinned table for {family}"
            );
        }
        // The Qwen3.6 containment: tiered experts and the P2P store resolve
        // OFF when the key is omitted, whatever the build.
        let tiered = engine_of(q36_factory::FAMILY, q36_options(true));
        assert!(!crate::family::serve_config::default_prefix_reuse_with(
            &tiered, None
        ));
        assert!(!crate::family::serve_config::default_prefix_reuse_with(
            &engine_of(q36_factory::FAMILY, None),
            Some(std::ffi::OsStr::new("1"))
        ));
        // An explicit flag overrides the family default both ways.
        assert!(!super::entry_prefix_reuse(
            &engine_of(crate::family::flint::FAMILY, None),
            Some(false),
            true
        ));
        assert!(super::entry_prefix_reuse(
            &engine_of(crate::family::flint::FAMILY, None),
            Some(true),
            true
        ));
    }

    /// A build with no backend qualified for prefix reuse names the family, not a backend it
    /// was never asked for: the reason reaches the startup note and `GET /v1/system`, and it
    /// used to name CUDA. Every build but the CUDA Linux build reaches that return, the host
    /// arms among them.
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    #[test]
    fn a_build_without_a_qualified_backend_names_the_family_in_the_reason() {
        for family in [
            crate::family::qwen::flash_next::factory::FAMILY,
            crate::family::flint::FAMILY,
        ] {
            let (reuse, reason) = crate::family::serve_config::default_prefix_reuse_reason(
                &engine_of(family, None),
                None,
            );
            assert!(!reuse, "{family}");
            assert_eq!(
                reason,
                format!("{family} is not qualified for prefix reuse on this build")
            );
        }
    }

    /// The pinned table itself, shared by build so the CUDA branch compiles
    /// (and is pinned) in the container clippy run even where it cannot run.
    fn pinned_default(family: &str, q36: &Option<Q36Options>, p2p: bool) -> bool {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            match family {
                factory::FAMILY
                | crate::family::gemma::gemma4::FAMILY
                | crate::family::inkling::inkling2::FAMILY
                | crate::family::muse_glimmer::FAMILY
                | crate::family::raon::raon1::serve::FAMILY => true,
                q36_factory::FAMILY => {
                    let tiered = q36.as_ref().is_some_and(|o| o.tiered.is_some());
                    !tiered && !p2p
                }
                _ => false,
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            let _ = (family, q36, p2p);
            false
        }
    }

    /// Flint snapshots are not qualified; the config flag alone never
    /// arms them. The env opt-in lifts the family exclusion for the
    /// qualification A/B so both arms run the same ELF. The entry flag
    /// resolves against the engine's kv profile (a q8 engine logs and arms
    /// OFF, not on).
    #[test]
    fn the_engine_key_overrides_the_file_flag_both_ways() {
        let mut on = engine_of(q36_factory::FAMILY, None);
        on.prefix_reuse = Some(true);
        assert!(
            entry_prefix_reuse(&on, Some(false), false),
            "the engine's true beats the file's false"
        );
        let mut off = engine_of(q36_factory::FAMILY, None);
        off.prefix_reuse = Some(false);
        assert!(
            !entry_prefix_reuse(&off, Some(true), false),
            "the engine's false beats the file's true"
        );
        let mut mini = engine_of(crate::family::inkling::inkling2_mini::FAMILY, None);
        mini.prefix_reuse = Some(true);
        assert!(
            !entry_prefix_reuse(&mini, None, false),
            "the family exclusions keep the last word"
        );
    }

    #[test]
    fn flint_prefix_reuse_needs_the_env_opt_in() {
        let flint = &engine_of(crate::family::flint::FAMILY, None);
        let other = &engine_of(q36_factory::FAMILY, None);
        assert!(
            entry_prefix_reuse(other, Some(true), false),
            "other families follow the flag"
        );
        assert!(
            entry_prefix_reuse(other, Some(true), true),
            "the opt-in is a no-op for other families"
        );
        assert!(
            !entry_prefix_reuse(other, Some(false), false),
            "flag off is off everywhere"
        );
        assert!(
            !entry_prefix_reuse(other, Some(false), true),
            "file off wins over the env everywhere"
        );
        assert!(
            !entry_prefix_reuse(flint, Some(true), false),
            "Flint stays off without the env"
        );
        assert!(
            entry_prefix_reuse(flint, Some(true), true),
            "the opt-in arms Flint"
        );
        assert!(
            !entry_prefix_reuse(flint, Some(false), true),
            "file off wins over the env"
        );
        assert!(
            !entry_prefix_reuse(flint, Some(false), false),
            "both off is off"
        );
    }

    #[test]
    fn flint_gguf_prefix_reuse_defaults_on_with_rollback_and_config_opt_out() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf = dir.path().join("flint.gguf");
        std::fs::write(&gguf, b"GGUF\x03\x00\x00\x00").expect("write tiny gguf");
        let mut engine = engine_of(crate::family::flint::FAMILY, None);
        engine.model_dir = gguf;
        let expected_default = cfg!(any(
            all(feature = "native-cuda", target_os = "linux"),
            all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            ),
        ));
        assert_eq!(
            crate::family::serve_config::default_prefix_reuse_with(&engine, None),
            expected_default,
            "Flint GGUF unset-key default must be automatic on CUDA/Metal and off on CPU-only"
        );
        // Unset FIFI_FLINT_PREFIX_REUSE + omitted config key -> automatic on CUDA/Metal.
        let (env_unset_allows, unset_warn) =
            crate::env_switch::eval_rollback_default_on("FIFI_FLINT_PREFIX_REUSE", None);
        assert!(env_unset_allows && unset_warn.is_none());
        assert_eq!(
            entry_prefix_reuse(&engine, None, env_unset_allows),
            expected_default
        );
        // Explicit FIFI_FLINT_PREFIX_REUSE=0 rolls back even when config omits or sets true.
        let (env_zero_allows, zero_warn) = crate::env_switch::eval_rollback_default_on(
            "FIFI_FLINT_PREFIX_REUSE",
            Some(std::ffi::OsStr::new("0")),
        );
        assert!(!env_zero_allows && zero_warn.is_none());
        assert!(!entry_prefix_reuse(&engine, None, env_zero_allows));
        assert!(!entry_prefix_reuse(&engine, Some(true), env_zero_allows));
        // Explicit config opt-out disables even when env is unset.
        assert!(!entry_prefix_reuse(&engine, Some(false), env_unset_allows));
        // Non-GGUF (Flint MLX safetensors directory) remains default-off.
        let non_gguf = engine_of(crate::family::flint::FAMILY, None);
        assert!(!crate::family::serve_config::default_prefix_reuse_with(
            &non_gguf, None
        ));
    }

    #[test]
    fn gated_reuse_origin_reports_a_request_the_served_decision_turns_off() {
        use crate::capability::effective::Origin;
        let mut requested = engine_of(crate::family::flint::FAMILY, None);
        requested.prefix_reuse = Some(true);
        // A request the family gate forces off (rollback / opt-in / envelope) is
        // IgnoredOnThisBackend, not ConfigFile.
        assert_eq!(
            super::gated_reuse_origin(&requested, false),
            Origin::IgnoredOnThisBackend
        );
        // A request the gate honors stays ConfigFile.
        assert_eq!(
            super::gated_reuse_origin(&requested, true),
            Origin::ConfigFile
        );
        // An explicit opt-out is the request itself, not an ignored one.
        let mut opted_out = engine_of(crate::family::flint::FAMILY, None);
        opted_out.prefix_reuse = Some(false);
        assert_eq!(
            super::gated_reuse_origin(&opted_out, false),
            Origin::ConfigFile
        );
        // An unset key is Default whether the gate resolves on or off.
        let unset = engine_of(crate::family::flint::FAMILY, None);
        assert_eq!(super::gated_reuse_origin(&unset, false), Origin::Default);
        assert_eq!(super::gated_reuse_origin(&unset, true), Origin::Default);
    }

    #[test]
    fn inkling_metal_prefix_reuse_precedence_and_rollback() {
        let mini_default = &engine_of(crate::family::inkling::inkling2_mini::FAMILY, None);
        let mut mini_on = engine_of(crate::family::inkling::inkling2_mini::FAMILY, None);
        mini_on.prefix_reuse = Some(true);
        let mut mini_off = engine_of(crate::family::inkling::inkling2_mini::FAMILY, None);
        mini_off.prefix_reuse = Some(false);

        // Unqualified hardware/context or FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0 disables even with prefix_reuse: true.
        assert!(
            !super::entry_prefix_reuse_with(mini_default, Some(true), false, false),
            "Inkling stays off when Metal prefix reuse is disallowed or rolled back"
        );
        assert!(
            !super::entry_prefix_reuse_with(&mini_on, Some(true), false, false),
            "per-engine prefix_reuse: true still honors Metal rollback/envelope gate"
        );
        // Qualified M4 Max <= 32K (or explicit env=1) + prefix_reuse: true -> enabled.
        assert!(
            super::entry_prefix_reuse_with(mini_default, Some(true), false, true),
            "file prefix_reuse: true + qualified Metal envelope arms Inkling prefix reuse"
        );
        assert!(
            super::entry_prefix_reuse_with(&mini_on, Some(false), false, true),
            "per-engine prefix_reuse: true overrides file false when Metal prefix reuse is allowed"
        );
        // prefix_reuse: false (file or per-engine) always disables.
        assert!(
            !super::entry_prefix_reuse_with(mini_default, Some(false), false, true),
            "file prefix_reuse: false disables Inkling prefix reuse"
        );
        assert!(
            !super::entry_prefix_reuse_with(&mini_off, Some(true), false, true),
            "per-engine prefix_reuse: false overrides file true"
        );
        // Unset config key preserves default_prefix_reuse (OFF) even when Metal envelope is qualified.
        assert!(
            !super::entry_prefix_reuse_with(mini_default, None, false, true),
            "unset prefix_reuse config stays default-off"
        );
    }

    /// The per-entry replay opt-out reaches the entry's bundle through
    /// start_engines: the opt-out entry ends with both flags off, and the
    /// wrap-only entry ends with the wrap off at replay's default. The
    /// assertions hold whatever the shell exported (config and env can
    /// only disable); the default-on resolution itself is pinned by the
    /// `resolve_replay_flags` and eligibility pins in
    /// `tokenizer/tests.rs`, and the apply logic by the helper test below
    /// on a forced-on bundle. Deleting the apply call in start_engines
    /// fails the first assertion in any environment.
    #[test]
    fn per_entry_replay_opt_out_reaches_the_bundle() {
        let dir = pinned_tokenizer_dir();
        let mut plain = engine_config("e1", None);
        plain.tokenizer_dir = dir.path().to_path_buf();
        let mut opt_out = engine_config("e2", None);
        opt_out.tokenizer_dir = dir.path().to_path_buf();
        opt_out.think_replay = Some(false);
        let mut wrap_out = engine_config("e3", None);
        wrap_out.tokenizer_dir = dir.path().to_path_buf();
        wrap_out.notice_toolwrap = Some(false);
        let file = file_with(vec![plain, opt_out, wrap_out], Some(false));
        let (_engines, entries) = start_engines(&file).expect("start");
        let by_id = |id: &str| {
            entries
                .iter()
                .find(|entry| entry.id == id)
                .unwrap_or_else(|| panic!("{id} entry"))
        };
        // Env-independent pins: the opt-out entry is off in both flags
        // whatever the shell exported (the config opt-out always disables;
        // the env rollback only ever disables). Which resolution the
        // default entry ended at is not asserted here — see the doc above.
        assert!(
            !by_id("e2").bundle.think_replay(),
            "the entry config disables replay"
        );
        assert!(
            !by_id("e2").bundle.notice_toolwrap(),
            "disabling replay disables the wrap with it"
        );
        assert!(
            !by_id("e3").bundle.notice_toolwrap(),
            "the wrap opt-out disables the wrap"
        );
        assert_eq!(
            by_id("e3").bundle.think_replay(),
            by_id("e1").bundle.think_replay(),
            "the wrap opt-out leaves replay at the default"
        );
    }

    /// The override logic itself, pinned on a bundle whose flags are forced
    /// on: no shell state can flip these asserts.
    #[test]
    fn replay_overrides_apply_and_fail_loud_when_shared() {
        let mut engine = engine_config("e1", None);
        engine.think_replay = Some(false);
        // A uniquely held bundle: the opt-out applies.
        let mut unique = testkit::bundle_with_pinned_template();
        Arc::get_mut(&mut unique)
            .expect("fresh testkit bundle")
            .force_flags_on();
        apply_replay_overrides("e1", &mut unique, &engine).expect("apply");
        assert!(!unique.think_replay(), "replay off");
        assert!(!unique.notice_toolwrap(), "the wrap rides replay off");
        // The wrap opt-out alone: replay stays on.
        let mut engine = engine_config("e1", None);
        engine.notice_toolwrap = Some(false);
        let mut unique = testkit::bundle_with_pinned_template();
        Arc::get_mut(&mut unique)
            .expect("fresh testkit bundle")
            .force_flags_on();
        apply_replay_overrides("e1", &mut unique, &engine).expect("apply");
        assert!(unique.think_replay(), "replay untouched");
        assert!(!unique.notice_toolwrap(), "wrap off");
        // No opt-out: nothing applied.
        let engine = engine_config("e1", None);
        let mut unique = testkit::bundle_with_pinned_template();
        Arc::get_mut(&mut unique)
            .expect("fresh testkit bundle")
            .force_flags_on();
        apply_replay_overrides("e1", &mut unique, &engine).expect("apply");
        assert!(
            unique.think_replay() && unique.notice_toolwrap(),
            "untouched"
        );
        // A shared bundle with an opt-out set: loud startup error, no skip.
        let shared_origin = testkit::bundle_with_pinned_template();
        let mut shared = Arc::clone(&shared_origin);
        let mut engine = engine_config("e1", None);
        engine.think_replay = Some(false);
        let error = apply_replay_overrides("e1", &mut shared, &engine)
            .expect_err("shared bundle must fail loudly");
        assert!(
            error.0.contains("could not be applied"),
            "the error names the failure: {}",
            error.0
        );
    }

    #[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn unsupported_flint_is_recognized_and_refused_before_file_reads() {
        let dir = tempfile::tempdir().expect("temporary config directory");
        let model_dir = dir.path().join("missing-model");
        let tokenizer_dir = dir.path().join("missing-tokenizer");
        let path = dir.path().join("flint.json");
        let text = serde_json::json!({
            "listen": "127.0.0.1:18080",
            "api_key_env": "UNUSED_FLINT_TEST_KEY",
            "engines": [{
                "id": "flint",
                "family": "flint",
                "model_dir": model_dir,
                "tokenizer_dir": tokenizer_dir
            }]
        });
        std::fs::write(&path, text.to_string()).expect("write config");
        let config = Config::from_file(&path).expect("Flint family is recognized");
        assert!(!model_dir.exists());
        assert!(!tokenizer_dir.exists());
        match super::family_starter(&config.engines[0].family).expect("flint starter")(
            &config.engines[0],
            false,
            None,
        ) {
            Err(crate::EngError::BadRequest(message)) => assert_eq!(
                message,
                "engine config: Flint requires --features native-mlx on Apple Silicon"
            ),
            Err(other) => panic!("expected explicit backend refusal, got {other:?}"),
            Ok(_) => panic!("staged Flint must not start a fake or native engine"),
        }

        std::fs::create_dir(&model_dir).expect("model directory");
        std::fs::write(model_dir.join("generation_config.json"), "not JSON")
            .expect("malformed generation config");
        match super::start_engines(&config) {
            Err(error) => assert_eq!(
                error.0,
                "engine flint failed to start: engine config: Flint requires --features native-mlx on Apple Silicon"
            ),
            Ok(_) => panic!("staged Flint must refuse before sampling-default reads"),
        }
    }

    #[cfg(not(feature = "native-cuda"))]
    #[test]
    fn gemma4_without_cuda_refuses_before_sampling_defaults() {
        let dir = tempfile::tempdir().expect("temporary model directory");
        std::fs::write(dir.path().join("generation_config.json"), "not JSON")
            .expect("write malformed sampling defaults");
        let mut config = engine_config("bolt", None);
        config.family = crate::family::gemma::gemma4::FAMILY.into();
        config.model_dir = dir.path().to_path_buf();
        config.context_limit = None;

        let error = start_engines(&file_with(vec![config], None))
            .err()
            .expect("unsupported Bolt must not start");
        assert_eq!(
            error.0,
            format!(
                "engine bolt failed to start: gemma4 serves only the Nemotron Bolt E4B on the \
                 native-cuda build; this build has no CUDA engine (model directory {})",
                dir.path().display()
            )
        );
    }

    // The real startup path on a real network mount: without the guard the
    // fake family would start. Skipped with a note on a host with no network
    // mount.
    #[cfg(target_os = "linux")]
    #[test]
    fn start_engines_refuses_a_live_network_model_directory() {
        let Some(path) = crate::storage_guard::seam::live_network_path() else {
            eprintln!("skipped: no network mount on this host");
            return;
        };
        let mut config = engine_config("live-nfs", None);
        config.model_dir = path;
        let error = start_engines(&file_with(vec![config], Some(false)))
            .err()
            .expect("refused");
        assert!(error.0.contains("must be on local storage"), "{}", error.0);
    }

    // Fails if `start_engines` stops guarding the model directory: the fake
    // family would otherwise start.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_engine_whose_model_directory_is_on_a_network_mount_does_not_start() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = engine_config("nfs-engine", None);
        config.model_dir = dir.path().to_path_buf();
        let file = file_with(vec![config], Some(false));
        let error = crate::storage_guard::seam::with_nfs_at(dir.path(), || {
            start_engines(&file).err().expect("refused")
        });
        assert!(
            error.0.starts_with("engine nfs-engine failed to start: "),
            "{}",
            error.0
        );
        assert!(error.0.contains("must be on local storage"), "{}", error.0);
    }

    #[test]
    fn the_dense_family_dispatches_to_the_selected_factory_before_any_load() {
        let mut config = engine_config("dense", None);
        config.family = "qwen3_8_27b_dense".into();
        config.tokenizer_dir = std::env::temp_dir().join("fake-tokenizer-dir");
        config.context_limit = None;
        config.qwen36 = Some(Q36Options {
            cache_limit_bytes: Some(1024),
            ..Q36Options::default()
        });
        let error =
            super::family_starter(&config.family).expect("dense starter")(&config, false, None)
                .err()
                .expect("refused");
        let text = super::describe(&error);
        if cfg!(all(feature = "native-cuda", target_os = "linux")) {
            assert!(text.contains("qwen3_8_27b_dense requires the native-mlx backend"));
        } else if cfg!(feature = "native-mlx") {
            // A native-mlx build carries the dense factory, so the dispatch witness is
            // the factory's own first refusal: the tokenizer load fires before any
            // model file access, which is the point here.
            assert!(
                text.contains("tokenizer.json is missing from the checkpoint directory"),
                "{text}"
            );
        } else {
            // The dense session cap now derives instead of refusing, so
            // the dispatch witness on this arm is the selected factory's
            // next refusal: this build has no dense backend at all. It
            // fires before any file access, which is the point here.
            assert!(
                text.contains("this build has no qwen3_8_27b_dense backend"),
                "{text}"
            );
        }
    }

    fn exchange(address: std::net::SocketAddr, request: String) -> String {
        let mut socket = std::net::TcpStream::connect(address).expect("connect");
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("timeout");
        socket.write_all(request.as_bytes()).expect("write");
        let mut answer = Vec::new();
        socket.read_to_end(&mut answer).expect("read");
        String::from_utf8_lossy(&answer).to_string()
    }

    fn get(path: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n")
    }

    fn post_stream() -> String {
        let body = r#"{"model":"demo","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            testkit::API_KEY,
            body.len()
        )
    }

    async fn start(
        delay_ms: u64,
    ) -> (
        std::net::SocketAddr,
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<Result<(), crate::server::config::StartupError>>,
        Vec<crate::sched::worker::Engine>,
    ) {
        let options = FakeOptions {
            reply: Some("abcdef".to_string()),
            token_delay_ms: delay_ms,
        };
        let (engines, entries) = start_engines(&file_with(
            vec![engine_config("e1", Some(options))],
            Some(false),
        ))
        .expect("engines");
        let state = Arc::new(AppState::new(testkit::API_KEY, entries));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("address");
        let (stop, wait) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(serve(listener, state, async move {
            let _ = wait.await;
        }));
        (address, stop, task, engines)
    }

    #[test]
    fn a_shutdown_report_with_a_failure_gives_a_line_that_names_the_engine_and_the_state() {
        let report = ShutdownReport {
            state: EngineState::NativeFailed,
            failure: Some("engine thread panicked: boom".to_string()),
        };
        assert_eq!(
            shutdown_failure("e7", &report),
            Some(
                "engine e7 ended in state native-failed: engine thread panicked: boom".to_string()
            )
        );
    }

    #[test]
    fn a_shutdown_report_without_a_failure_gives_no_line() {
        let report = ShutdownReport {
            state: EngineState::Stopped,
            failure: None,
        };
        assert_eq!(shutdown_failure("e7", &report), None);
    }

    #[test]
    fn a_clean_run_succeeds() {
        assert_eq!(outcome(Ok(()), Vec::new()), Ok(()));
    }

    #[test]
    fn engine_failures_make_the_run_fail_and_are_all_reported() {
        let failures = vec!["engine e1 broke".to_string(), "engine e2 broke".to_string()];
        let error = outcome(Ok(()), failures).expect_err("failures");
        assert_eq!(error.to_string(), "engine e1 broke; engine e2 broke");
    }

    #[test]
    fn a_server_error_comes_before_the_engine_failures() {
        let served = Err(StartupError("server failure: closed".to_string()));
        let error = outcome(served, vec!["engine e1 broke".to_string()]).expect_err("error");
        assert_eq!(error.to_string(), "server failure: closed");
    }

    #[test]
    fn the_engines_of_the_file_become_entries_with_their_model_and_limit() {
        let (engines, entries) = start_engines(&file_with(
            vec![engine_config("e1", None), engine_config("e2", None)],
            Some(false),
        ))
        .expect("engines");
        assert_eq!(engines.len(), 2);
        let ids: Vec<&str> = entries.iter().map(|entry| entry.id.as_str()).collect();
        assert_eq!(ids, ["e1", "e2"]);
        assert_eq!(entries[0].model, "demo");
        assert_eq!(entries[0].context_limit, 512);
    }

    #[test]
    fn the_prefix_reuse_flag_of_the_file_reaches_every_entry() {
        for flag in [Some(false), Some(true)] {
            let file = file_with(
                vec![engine_config("e1", None), engine_config("e2", None)],
                flag,
            );
            let (engines, entries) = start_engines(&file).expect("engines");
            let flags: Vec<bool> = entries.iter().map(|entry| entry.prefix_reuse).collect();
            let want = vec![flag.unwrap_or(false); 2];
            assert_eq!(flags, want, "flag {flag:?}");
            for engine in engines {
                engine.shutdown();
            }
        }
    }

    #[cfg(not(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )))]
    #[test]
    fn a_q36_entry_with_prefix_reuse_keeps_the_no_backend_text() {
        // Without a Q36 backend the factory's own refusal names the missing backend. The session
        // cap covers the prefix-reuse cap rule (5,770,117,120 bytes for the default 8-bit cache at
        // the default context limit of 262,144 positions), which the factory checks before the
        // backend.
        let options = Q36Options {
            cache_limit_bytes: Some(1024),
            session_cap_bytes: Some(6_000_000_000),
            ..Q36Options::default()
        };
        let error = start_engines(&file_with(vec![q36_config(Some(options))], Some(true)))
            .err()
            .expect("refused");
        let text = error.to_string();
        assert!(
            text.contains("engine e9 failed to start")
                && text.contains("this build has no Q36 backend"),
            "{text}"
        );
    }

    #[test]
    fn prefix_reuse_is_accepted_for_other_families() {
        let file = file_with(vec![engine_config("e1", None)], Some(true));
        let (engines, entries) = start_engines(&file).expect("engines");
        assert!(entries[0].prefix_reuse);
        for engine in engines {
            engine.shutdown();
        }
    }

    #[test]
    fn a_flash_next_entry_goes_to_the_flash_next_factory_and_its_failure_names_the_engine() {
        let mut flash = engine_config("e8", None);
        flash.family = "qwen3_8_flash_next".to_string();
        flash.context_limit = None;
        flash.flash_next = Some(FlashOptions {
            manifest: Some(PathBuf::from("/does/not/exist/download-manifest.json")),
            cache_limit_bytes: Some(1024),
            ..FlashOptions::default()
        });
        let error = start_engines(&file_with(vec![flash], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        // A build without the backend stops at the feature check; the Mac build stops at the
        // missing manifest file. The fake family would have started.
        assert!(
            text.contains("engine e8 failed to start")
                && (text.contains("native-mlx") || text.contains("download-manifest.json")),
            "{text}"
        );
    }

    fn q36_config(options: Option<Q36Options>) -> EngineConfig {
        let mut q36 = engine_config("e9", None);
        q36.family = "qwen3_6_35b_a3b".to_string();
        q36.context_limit = None;
        q36.tokenizer_dir = PathBuf::from("/does/not/exist");
        q36.qwen36 = options;
        q36
    }

    // The pinned dispatch of the builds whose Q36 settings read the MLX keys: the CUDA arm
    // ignores `prefill_chunk` (until chunked CUDA prefill uses it as the chunk cap), so this
    // error cannot occur on a native-cuda build.
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    #[test]
    fn the_prefix_reuse_flag_of_the_file_reaches_the_q36_session_cap_rule() {
        let options = Q36Options {
            cache_limit_bytes: Some(1024),
            session_cap_bytes: Some(4 << 30),
            ..Q36Options::default()
        };
        // With the flag on, the Q36 engine start applies the session-cap rule and refuses a
        // configured cap of 4 GiB before it reaches the backend (an unset cap is raised to
        // what the saved prefix needs).
        let error = start_engines(&file_with(vec![q36_config(Some(options))], Some(true)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(
            text.contains("engine e9 failed to start")
                && text.contains("at least 5770117120 bytes")
                && text.contains("the cap is 4294967296 bytes")
                && text.contains("raise session_cap_bytes"),
            "{text}"
        );
        // With the flag off, the same entry passes the rule and stops at the backend check.
        let options = Q36Options {
            cache_limit_bytes: Some(1024),
            ..Q36Options::default()
        };
        let error = start_engines(&file_with(vec![q36_config(Some(options))], Some(false)))
            .err()
            .expect("error");
        assert!(
            !error.to_string().contains("raise session_cap_bytes"),
            "{error}"
        );
    }

    #[test]
    fn a_q36_entry_with_a_bad_member_fails_in_the_q36_settings_and_names_the_engine() {
        // The development engine would not read the Q36 members, so this error proves the dispatch.
        // The entry sets its own cache limit, which wins over `Q36_CACHE_LIMIT`, so an inherited
        // value cannot change the error. The missing limit is tested with an injected environment
        // in `family::qwen::qwen36::factory` and with a clean process environment in `server_q36_cli`.
        // `context_limit` is a member that both Q36 arms read and refuse below its minimum of 2,
        // so one test serves every build.
        let options = Q36Options {
            cache_limit_bytes: Some(1024),
            context_limit: Some(1),
            ..Q36Options::default()
        };
        let error = start_engines(&file_with(vec![q36_config(Some(options))], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(
            text.contains("engine e9 failed to start")
                && text.contains("context_limit must be between 2 and 4294967295, found 1"),
            "{text}"
        );
    }

    #[test]
    fn a_q36_entry_with_options_reaches_the_q36_backend_check() {
        let options = Q36Options {
            cache_limit_bytes: Some(1024),
            ..Q36Options::default()
        };
        let error = start_engines(&file_with(vec![q36_config(Some(options))], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(text.contains("engine e9 failed to start"), "{text}");
        // The Mac build reports the missing tokenizer file with the words "is missing", so the
        // check names the cache-limit settings instead.
        assert!(!text.contains("cache_limit_bytes"), "{text}");
        assert!(!text.contains("Q36_CACHE_LIMIT"), "{text}");
        // A build without the backend stops at the feature check. The Mac build and the CUDA
        // build stop at the pinned loader of their Q36 start path, which words a missing file
        // "is missing from the checkpoint directory". The development engine, which an entry
        // reaches when the Q36 arm is skipped, words it "could not be read".
        #[cfg(not(any(
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        )))]
        assert!(text.contains("native-mlx"), "{text}");
        #[cfg(any(
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        ))]
        {
            assert!(
                text.contains("tokenizer.json is missing from the checkpoint directory"),
                "{text}"
            );
            assert!(!text.contains("could not be read"), "{text}");
        }
    }

    #[test]
    fn an_engine_that_cannot_start_stops_startup_and_names_the_engine() {
        let mut broken = engine_config("e7", None);
        broken.tokenizer_dir = PathBuf::from("/nonexistent/tokenizer");
        let error = start_engines(&file_with(vec![broken], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(
            text.contains("e7") && text.contains("tokenizer.json"),
            "{text}"
        );
    }

    fn entry_with_model_dir(text: Option<&str>) -> (tempfile::TempDir, EngineConfig) {
        let dir = tempfile::tempdir().expect("temp dir");
        if let Some(text) = text {
            std::fs::write(dir.path().join("generation_config.json"), text)
                .expect("write generation_config.json");
        }
        let mut config = engine_config("e1", None);
        config.model_dir = dir.path().to_path_buf();
        (dir, config)
    }

    #[test]
    fn a_model_dir_with_generation_config_sets_the_defaults_of_the_entry() {
        let (dir, config) =
            entry_with_model_dir(Some(r#"{"temperature": 1.0, "top_p": 0.95, "top_k": 20}"#));
        let (engines, entries) =
            start_engines(&file_with(vec![config], Some(false))).expect("engines");
        assert_eq!(
            entries[0].defaults,
            SamplingDefaults {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                repetition_penalty: 1.0
            }
        );
        drop(dir);
        for engine in engines {
            engine.shutdown();
        }
    }

    #[test]
    fn a_malformed_generation_config_fails_the_engine_start() {
        let (_dir, config) = entry_with_model_dir(Some("{"));
        let error = start_engines(&file_with(vec![config], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(
            text.contains("engine e1 failed to start")
                && text.contains("generation_config.json parse failed"),
            "{text}"
        );
    }

    #[test]
    fn an_out_of_range_generation_config_value_fails_the_engine_start() {
        let (_dir, config) = entry_with_model_dir(Some(r#"{"temperature": 2.5}"#));
        let error = start_engines(&file_with(vec![config], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(
            text.contains("engine e1 failed to start")
                && text.contains("temperature must be between 0 and 2, found 2.5"),
            "{text}"
        );
    }

    #[test]
    fn the_metal_resident_flag_column_pins_the_mlx_starter_set() {
        // The one-model rule reads this column, so the pinned set is the
        // contract: exactly the MLX families carry the flag. A new family
        // must choose its column deliberately - this test names the choice.
        let metal: Vec<&str> = crate::family::registry::FAMILY_METADATA
            .iter()
            .filter(|entry| entry.metal_resident_on_mlx)
            .map(|entry| entry.name)
            .collect();
        assert_eq!(
            metal,
            vec![
                crate::family::qwen::flash_next::factory::FAMILY,
                crate::family::qwen::qwen36::factory::FAMILY,
                crate::family::qwen::qwen36::factory::DENSE_FAMILY,
                crate::family::flint::FAMILY,
                crate::family::inkling::inkling2_mini::FAMILY,
            ]
        );
    }

    #[test]
    fn an_oversized_generation_config_fails_the_engine_start_and_names_the_path() {
        let dir = tempfile::tempdir().expect("temp dir");
        // One byte over the 1 MiB cap; the engine start must refuse it and name the path.
        std::fs::write(
            dir.path().join("generation_config.json"),
            vec![b'{'; (1 << 20) + 1],
        )
        .expect("write generation_config.json");
        let mut config = engine_config("e1", None);
        config.model_dir = dir.path().to_path_buf();
        let error = start_engines(&file_with(vec![config], Some(false)))
            .err()
            .expect("error");
        let text = error.to_string();
        assert!(
            text.contains("engine e1 failed to start") && text.contains("larger than 1 MiB"),
            "{text}"
        );
        assert!(
            text.contains(dir.path().to_str().expect("utf-8 path")),
            "{text}"
        );
    }

    #[test]
    fn the_start_line_quotes_the_file_the_effective_defaults_and_the_policy() {
        let from_file = defaults_line(
            "q36",
            std::path::Path::new("/m/model/generation_config.json"),
            &SamplingDefaults {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                repetition_penalty: 1.0,
            },
            true,
            false,
        );
        assert_eq!(
            from_file,
            "engine q36: sampling defaults temperature 1, top_p 0.95, top_k 20, \
             repetition_penalty 1 from /m/model/generation_config.json; sampling file extensions off"
        );
        let absent = defaults_line(
            "e1",
            std::path::Path::new("unused/generation_config.json"),
            &SamplingDefaults::CONTRACT,
            false,
            false,
        );
        assert_eq!(
            absent,
            "engine e1: sampling defaults temperature 0.7, top_p 1, top_k 0, repetition_penalty 1 \
             (unused/generation_config.json absent; contract defaults); sampling file extensions off"
        );
        // A receipt shows which policy applied: the same file read under the extensions policy
        // names it, with the greedy default and the file's penalty in the quoted values.
        let extended = defaults_line(
            "e2",
            std::path::Path::new("/m/base/generation_config.json"),
            &SamplingDefaults {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                repetition_penalty: 1.05,
            },
            true,
            true,
        );
        assert_eq!(
            extended,
            "engine e2: sampling defaults temperature 0, top_p 1, top_k 0, repetition_penalty 1.05 \
             from /m/base/generation_config.json; sampling file extensions on"
        );
    }

    #[test]
    fn header_defaults_reads_lone_gguf_without_scanning_siblings() {
        use crate::tokenizer::gguf::tests::tiny_gguf;

        let dir = tempfile::tempdir().expect("tempdir");
        let sibling = dir.path().join("a_sibling.gguf");
        let target = dir.path().join("b_target.gguf");
        // tiny_gguf embeds temp=0.8; write a valid vocab GGUF at both paths so we can distinguish
        // which exact file header_defaults selects.
        let bytes = tiny_gguf("qwen35moe", "gpt2", "qwen2");
        std::fs::write(&sibling, &bytes).expect("write sibling");
        std::fs::write(&target, &bytes).expect("write target");

        let mut cfg = engine_of("qwen3_6_35b_a3b", None);
        cfg.model_dir = target.clone();
        cfg.tokenizer_dir = target.clone();
        let (file, defaults) = super::header_defaults(&cfg)
            .expect("header_defaults")
            .expect("lone gguf yields header defaults");
        assert_eq!(
            file, target,
            "lone GGUF must read its own header, not alphabetically-earlier sibling"
        );
        assert!((defaults.temperature - 0.8).abs() < 1e-6);

        // A directory with generation_config.json lets load_sampling_defaults take precedence.
        cfg.model_dir = dir.path().to_path_buf();
        cfg.tokenizer_dir = dir.path().to_path_buf();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"temperature": 0.6}"#,
        )
        .expect("write generation_config");
        assert!(
            super::header_defaults(&cfg)
                .expect("header_defaults with generation_config")
                .is_none()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_server_answers_over_a_socket_and_stops_on_shutdown() {
        let (address, stop, task, engines) = start(0).await;
        let answer = tokio::task::spawn_blocking(move || exchange(address, get("/health")))
            .await
            .expect("client");
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
        assert!(
            answer.contains(r#"{"status":"ok","inference":{""#),
            "{answer}"
        );
        stop.send(()).expect("signal");
        let finished = tokio::time::timeout(Duration::from_secs(5), task).await;
        assert!(finished.is_ok(), "the server did not stop");
        for engine in engines {
            engine.shutdown();
        }
    }

    /// Serves `entries` with a shutdown future that never fires, so only the boot watch can end it.
    async fn serve_without_signal(
        entries: Vec<crate::server::state::EngineEntry>,
    ) -> tokio::task::JoinHandle<Result<(), StartupError>> {
        let state = Arc::new(AppState::new(testkit::API_KEY, entries));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        tokio::spawn(serve(listener, state, std::future::pending()))
    }

    /// The 2026-11-06 defect: a load refused on the engine thread (for example
    /// "cuda admission") left the listener up and the process never ready. When no
    /// engine can serve, the server now stops by itself, and the shutdown report carries
    /// the cause so the run fails with the engine's own message.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_server_whose_only_engine_failed_to_load_stops_and_reports_the_cause() {
        let broken = testkit::failing_engine();
        let entry = testkit::entry("q36", "model-a", &broken, 4_096);
        let task = serve_without_signal(vec![entry]).await;
        let finished = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the server kept running after its only engine failed to load")
            .expect("task");
        assert!(finished.is_ok(), "{finished:?}");
        let report = broken.shutdown();
        let failure = shutdown_failure("q36", &report).expect("a failure line");
        assert!(failure.contains("fixture load failure"), "{failure}");
        let error = outcome(finished, vec![failure]).expect_err("a non-zero run");
        assert!(
            error.0.contains("engine q36 ended in state error"),
            "{}",
            error.0
        );
    }

    /// The Flint expert-cache refusal of 2026-11-06 ("cuda admission ... Unset the variable ...
    /// or lower context_limit") reaches the process the same way: the run fails and the
    /// message, advice included, is the one on stderr.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_flint_style_admission_refusal_ends_the_run_with_its_advice() {
        let advice = "cuda admission: need 24463141520 bytes, device has 24005443584 free. \
                      Unset the variable FIFI_FLINT_CUDA_EXPERT_CACHE or lower context_limit";
        let refused = testkit::load_refused_engine(crate::EngError::MemoryPlan(advice.to_string()));
        let entry = testkit::entry("flint", "model-a", &refused, 60_096);
        let task = serve_without_signal(vec![entry]).await;
        let served = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the server kept running after the admission refusal")
            .expect("task");
        let report = refused.shutdown();
        assert_eq!(report.state, EngineState::Error);
        let failure = shutdown_failure("flint", &report).expect("a failure line");
        let error = outcome(served, vec![failure]).expect_err("a non-zero run");
        assert!(
            error.0.contains("engine flint ended in state error"),
            "{}",
            error.0
        );
        assert!(error.0.contains("Unset the variable"), "{}", error.0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_server_with_one_live_engine_keeps_serving_when_another_failed() {
        let broken = testkit::failing_engine();
        let live = testkit::engine(testkit::script("hi"));
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &live, 4_096),
        ];
        testkit::wait_for_state(&entries[0].handle, EngineState::Error);
        testkit::wait_for_state(&entries[1].handle, EngineState::Ready);
        let task = serve_without_signal(entries).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            !task.is_finished(),
            "a live engine did not keep the server up"
        );
        task.abort();
        broken.shutdown();
        live.shutdown();
    }

    /// `Busy` counts as live: the watch must not treat a working engine as failed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_busy_engine_keeps_the_server_up_beside_a_failed_one() {
        let broken = testkit::failing_engine();
        let (working, job) = testkit::busy_engine();
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &working, 4_096),
        ];
        testkit::wait_for_state(&entries[0].handle, EngineState::Error);
        assert_eq!(entries[1].handle.state(), EngineState::Busy);
        let task = serve_without_signal(entries).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            !task.is_finished(),
            "a busy engine did not keep the server up"
        );
        task.abort();
        job.cancel();
        broken.shutdown();
        working.shutdown();
    }

    /// The latch: once the watch has seen an engine serve, a later failure of that engine (or of
    /// all of them) is a runtime failure, not a boot failure, and does not stop the server.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_engine_that_fails_after_it_was_ready_does_not_stop_the_server() {
        let failure = crate::EngError::Backend {
            operation: "qmm",
            message: "device lost".to_string(),
        };
        let engine = testkit::refusing_engine(failure);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entries = vec![testkit::entry("e1", "model-a", &engine, 4_096)];
        let task = serve_without_signal(entries).await;
        // Let the watch see Ready (it polls every BOOT_WATCH_INTERVAL).
        tokio::time::sleep(super::BOOT_WATCH_INTERVAL * 4).await;
        let (job, _events) =
            crate::sched::job::Job::new(vec![104], testkit::generation()).expect("job");
        engine.handle().try_submit(job).expect("submit");
        testkit::wait_for_state(&engine.handle(), EngineState::NativeFailed);
        tokio::time::sleep(super::BOOT_WATCH_INTERVAL * 5).await;
        assert!(
            !task.is_finished(),
            "a failure after the engine was ready stopped the server"
        );
        task.abort();
        engine.shutdown();
    }

    /// Serves `entries` as a supervised worker does: a native failure of every engine that
    /// could serve ends the process. `serve` reads the marker from the environment, which the
    /// tests of this module share, so these tests select the policy directly.
    async fn serve_supervised_without_signal(
        entries: Vec<crate::server::state::EngineEntry>,
    ) -> tokio::task::JoinHandle<Result<(), StartupError>> {
        let state = Arc::new(AppState::new(testkit::API_KEY, entries));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        tokio::spawn(super::serve_with_exit_policy(
            listener,
            state,
            std::future::pending(),
            true,
        ))
    }

    /// The supervised counterpart of the latch above. A worker started by a front exits once
    /// its engine has failed natively: the exit hands the device memory back, and the front's
    /// residency manager replaces the worker. The run ends with the engine's own cause.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_supervised_worker_exits_once_its_engine_fails_natively() {
        let failure = crate::EngError::Backend {
            operation: "qmm",
            message: "device lost".to_string(),
        };
        let engine = testkit::refusing_engine(failure);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entries = vec![testkit::entry("e1", "model-a", &engine, 4_096)];
        let task = serve_supervised_without_signal(entries).await;
        tokio::time::sleep(super::BOOT_WATCH_INTERVAL * 4).await;
        let (job, _events) =
            crate::sched::job::Job::new(vec![104], testkit::generation()).expect("job");
        engine.handle().try_submit(job).expect("submit");
        testkit::wait_for_state(&engine.handle(), EngineState::NativeFailed);
        let served = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the supervised worker kept running after its engine failed natively")
            .expect("task");
        assert!(served.is_ok(), "{served:?}");
        let report = engine.shutdown();
        assert_eq!(report.state, EngineState::NativeFailed);
        let failure = shutdown_failure("e1", &report).expect("a failure line");
        assert!(failure.contains("device lost"), "{failure}");
        let error = outcome(served, vec![failure]).expect_err("a non-zero run");
        assert!(
            error.0.contains("engine e1 ended in state native-failed"),
            "{}",
            error.0
        );
    }

    /// Only a worker with no engine left to serve exits: a live one keeps it up, and the
    /// front keeps routing to that engine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_supervised_worker_stays_up_while_another_engine_can_serve() {
        let failure = crate::EngError::Backend {
            operation: "qmm",
            message: "device lost".to_string(),
        };
        let broken = testkit::refusing_engine(failure);
        testkit::wait_for_state(&broken.handle(), EngineState::Ready);
        let (working, job) = testkit::busy_engine();
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &working, 4_096),
        ];
        let task = serve_supervised_without_signal(entries).await;
        tokio::time::sleep(super::BOOT_WATCH_INTERVAL * 4).await;
        let (submitted, _events) =
            crate::sched::job::Job::new(vec![104], testkit::generation()).expect("job");
        broken.handle().try_submit(submitted).expect("submit");
        testkit::wait_for_state(&broken.handle(), EngineState::NativeFailed);
        tokio::time::sleep(super::BOOT_WATCH_INTERVAL * 5).await;
        assert!(
            !task.is_finished(),
            "a live engine did not keep the supervised worker up"
        );
        task.abort();
        job.cancel();
        broken.shutdown();
        working.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_server_keeps_waiting_while_an_engine_is_still_loading() {
        let (loading, gate) = testkit::gated_engine(testkit::script("hi"));
        let entries = vec![testkit::entry("e1", "model-a", &loading, 4_096)];
        let task = serve_without_signal(entries).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            !task.is_finished(),
            "the boot watch gave up on a loading engine"
        );
        task.abort();
        drop(gate);
        loading.shutdown();
    }

    /// Several engines, all refused: the same exit as one engine, and every cause is reported.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_server_whose_engines_all_failed_to_load_stops_and_reports_each_cause() {
        let first = testkit::load_refused_engine(crate::EngError::MemoryPlan(
            "cuda admission: need 2 bytes, device has 1 free".to_string(),
        ));
        let second = testkit::failing_engine();
        let entries = vec![
            testkit::entry("e1", "model-a", &first, 4_096),
            testkit::entry("e2", "model-b", &second, 4_096),
        ];
        testkit::wait_for_state(&entries[0].handle, EngineState::Error);
        testkit::wait_for_state(&entries[1].handle, EngineState::Error);
        let task = serve_without_signal(entries).await;
        let served = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the server kept running after every engine failed to load")
            .expect("task");
        let failures: Vec<String> = [("e1", first.shutdown()), ("e2", second.shutdown())]
            .iter()
            .filter_map(|(id, report)| shutdown_failure(id, report))
            .collect();
        let error = outcome(served, failures).expect_err("a non-zero run");
        assert!(
            error.0.contains("engine e1 ended in state error"),
            "{}",
            error.0
        );
        assert!(
            error.0.contains("cuda admission: need 2 bytes"),
            "{}",
            error.0
        );
        assert!(
            error.0.contains("engine e2 ended in state error"),
            "{}",
            error.0
        );
        assert!(error.0.contains("fixture load failure"), "{}", error.0);
    }

    /// The time bound. A failure the watch sees on its next sample ends the server within one
    /// `BOOT_WATCH_INTERVAL` (100 ms) plus an empty drain; one second leaves room for a loaded host.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_load_failure_that_arrives_while_serving_ends_the_server_within_a_second() {
        let (engine, gate) = testkit::gated_failing_engine();
        let entries = vec![testkit::entry("e1", "model-a", &engine, 4_096)];
        let task = serve_without_signal(entries).await;
        // A fixed wall-clock wait, not a multiple of the interval: a watch whose interval grew
        // would otherwise stretch the wait with it and the bound below would never catch it.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !task.is_finished(),
            "the server stopped while the engine was loading"
        );
        let failed_at = std::time::Instant::now();
        drop(gate);
        let served = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the server kept running after the load failed")
            .expect("task");
        let elapsed = failed_at.elapsed();
        assert!(served.is_ok(), "{served:?}");
        assert!(
            elapsed < Duration::from_secs(1),
            "the exit took {elapsed:?} after the load failed"
        );
        let report = engine.shutdown();
        assert_eq!(report.state, EngineState::Error);
        assert!(
            report.failure.expect("cause").contains("cuda admission"),
            "the cause is lost"
        );
    }

    /// Serves `entries` on a real socket with a shutdown future that never fires; returns the
    /// address with the task.
    async fn serve_at(
        entries: Vec<crate::server::state::EngineEntry>,
    ) -> (
        std::net::SocketAddr,
        tokio::task::JoinHandle<Result<(), StartupError>>,
    ) {
        let state = Arc::new(AppState::new(testkit::API_KEY, entries));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("address");
        (
            address,
            tokio::spawn(serve(listener, state, std::future::pending())),
        )
    }

    /// One blocking HTTP/1.1 GET; returns the whole answer.
    async fn http_get(address: std::net::SocketAddr, path: &str, key: Option<&str>) -> String {
        let auth = key
            .map(|key| format!("Authorization: Bearer {key}\r\n"))
            .unwrap_or_default();
        let request =
            format!("GET {path} HTTP/1.1\r\nHost: test\r\n{auth}Connection: close\r\n\r\n");
        tokio::task::spawn_blocking(move || {
            let mut socket = std::net::TcpStream::connect(address).expect("connect");
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            socket.write_all(request.as_bytes()).expect("write");
            let mut answer = String::new();
            socket.read_to_string(&mut answer).expect("read");
            answer
        })
        .await
        .expect("client")
    }

    /// The server's current design, over real HTTP: `/ready` is 200 as soon as one engine is
    /// ready, even beside a failed one, and `/v1/models` still names the failed engine's state.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ready_answers_200_beside_a_failed_engine_and_models_shows_the_failure() {
        let broken = testkit::failing_engine();
        let live = testkit::engine(testkit::script("hi"));
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &live, 4_096),
        ];
        testkit::wait_for_state(&entries[0].handle, EngineState::Error);
        testkit::wait_for_state(&entries[1].handle, EngineState::Ready);
        let (address, task) = serve_at(entries).await;
        let ready = http_get(address, "/ready", None).await;
        assert!(ready.starts_with("HTTP/1.1 200"), "{ready}");
        assert!(ready.contains(r#""status":"ready""#), "{ready}");
        let models = http_get(address, "/v1/models", Some(testkit::API_KEY)).await;
        assert!(models.starts_with("HTTP/1.1 200"), "{models}");
        assert!(models.contains(r#""state":"error""#), "{models}");
        assert!(models.contains(r#""state":"ready""#), "{models}");
        task.abort();
        broken.shutdown();
        live.shutdown();
    }

    /// While the only engine still loads, `/ready` is 503 and names the state, and the server
    /// stays up; the load then finishes and `/ready` turns 200 with no restart.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ready_is_503_while_loading_then_200_when_the_engine_loads() {
        let (loading, gate) = testkit::gated_engine(testkit::script("hi"));
        let entries = vec![testkit::entry("e1", "model-a", &loading, 4_096)];
        let handle = entries[0].handle.clone();
        let (address, task) = serve_at(entries).await;
        let waiting = http_get(address, "/ready", None).await;
        assert!(waiting.starts_with("HTTP/1.1 503"), "{waiting}");
        assert!(waiting.contains("e1 is loading"), "{waiting}");
        gate.send(()).expect("open the gate");
        testkit::wait_for_state(&handle, EngineState::Ready);
        let ready = http_get(address, "/ready", None).await;
        assert!(ready.starts_with("HTTP/1.1 200"), "{ready}");
        tokio::time::sleep(super::BOOT_WATCH_INTERVAL * 3).await;
        assert!(
            !task.is_finished(),
            "a loaded engine did not keep the server up"
        );
        task.abort();
        loading.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_lets_a_running_stream_finish() {
        let (address, stop, task, engines) = start(30).await;
        let (seen, first_event) = std::sync::mpsc::channel::<()>();
        let client = tokio::task::spawn_blocking(move || {
            let mut socket = std::net::TcpStream::connect(address).expect("connect");
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            socket.write_all(post_stream().as_bytes()).expect("write");
            let mut answer = Vec::new();
            let mut chunk = [0_u8; 256];
            let mut signalled = false;
            loop {
                let count = socket.read(&mut chunk).expect("read");
                if count == 0 {
                    break;
                }
                answer.extend_from_slice(&chunk[..count]);
                if !signalled && String::from_utf8_lossy(&answer).contains("data: {") {
                    signalled = true;
                    seen.send(()).expect("signal the test");
                }
            }
            String::from_utf8_lossy(&answer).to_string()
        });
        tokio::task::spawn_blocking(move || first_event.recv().expect("first event"))
            .await
            .expect("wait");
        stop.send(()).expect("signal");
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(
            !task.is_finished(),
            "the server stopped while a stream was still running"
        );
        let answer = client.await.expect("client");
        assert!(answer.contains("data: [DONE]"), "{answer}");
        let finished = tokio::time::timeout(Duration::from_secs(5), task).await;
        assert!(finished.is_ok(), "the server did not stop");
        for engine in engines {
            engine.shutdown();
        }
    }

    /// The block prefix-match startup line follows the backend capability, not
    /// the family name: only an entry whose engine's ready note reported a
    /// store with two or more entries and whose config kept `prefix_reuse` may
    /// claim the match; a rolled-back spacing prints the off line.
    #[test]
    fn the_block_match_line_follows_the_backend_capability() {
        assert_eq!(
            block_match_line("e", true, true, Some(4_096)).as_deref(),
            Some("engine e: block prefix-match on (spacing 4096 tokens)")
        );
        assert_eq!(
            block_match_line("e", true, true, None).as_deref(),
            Some("engine e: block prefix-match off (rollback)")
        );
        assert_eq!(
            block_match_line("e", true, false, Some(4_096)),
            None,
            "an engine whose store holds fewer than two entries must not claim the match"
        );
        assert_eq!(
            block_match_line("e", false, true, Some(4_096)),
            None,
            "an entry opted out of prefix_reuse prints nothing"
        );
    }

    /// The ready note must go through the same formatter with the executor's
    /// own spacing: a mutant that hard-codes or inverts the capability, or
    /// prints the process-wide spacing instead of the payload's, fails
    /// here, because the capturing sink records exactly what the engine
    /// thread would print.
    #[test]
    fn the_ready_note_prints_the_line_only_for_a_capable_store() {
        let (tx, rx) = std::sync::mpsc::channel();
        let capable = block_match_note("e", true, move |line| {
            let _ = tx.send(line.to_string());
        })
        .expect("the production note exists");
        capable(EngineNote::Ready(PrefixCapability {
            cuts_block: true,
            spacing: Some(4_096),
        }));
        assert_eq!(
            rx.recv().expect("the capable engine prints its line"),
            "engine e: block prefix-match on (spacing 4096 tokens)"
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let incapable = block_match_note("e", true, move |line| {
            let _ = tx.send(line.to_string());
        })
        .expect("the production note exists");
        incapable(EngineNote::Ready(PrefixCapability {
            cuts_block: false,
            spacing: Some(4_096),
        }));
        assert!(
            rx.recv_timeout(Duration::from_millis(100)).is_err(),
            "a store that cannot cut prints nothing"
        );
        // The failure arm prints the exact line /ready's log builds, so a
        // load that fails before anyone polls is no longer silent. The
        // duplicate at the first /ready call is accepted (log_new_failures'
        // `reported` set cannot see this spawn-time print).
        let (tx, rx) = std::sync::mpsc::channel();
        let failed = block_match_note("e", true, move |line| {
            let _ = tx.send(line.to_string());
        })
        .expect("the production note exists");
        failed(EngineNote::Failed("engine load failed: no executor".into()));
        assert_eq!(
            rx.recv().expect("a failed load prints its line"),
            "engine e failed: engine load failed: no executor"
        );
    }

    /// The server retains effective rows from the factory's own resolution;
    /// `config effective` renders an independent resolution. For every
    /// shipped Q36-family config the two surfaces must agree — equal rows
    /// when the build resolves them, the identical refusal otherwise — so
    /// `GET /v1/system` can never report a configuration a start would not
    /// have produced. The injected environment makes the comparison
    /// deterministic; both surfaces receive it.
    #[test]
    fn retained_rows_match_the_config_effective_surface_for_shipped_configs() {
        use crate::capability::effective::q36_effective;
        use crate::family::qwen::qwen36::factory as q36_factory;
        use crate::family::qwen::qwen36::settings::{Q36Env, Q36Settings};

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config");
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
            .expect("the shipped config directory exists")
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        paths.sort();
        let mut checked = 0;
        for path in paths {
            let config = Config::from_file(&path).expect("a shipped config parses");
            for engine in &config.engines {
                let Some(spec) = q36_factory::descriptor(&engine.family) else {
                    continue;
                };
                let env = Q36Env {
                    cache_limit: Some("8589934592".to_string()),
                    ..Q36Env::default()
                };
                let backend = crate::family::settings_types::backend_of_build();
                let render = |settings: &Q36Settings| {
                    q36_effective(
                        engine.qwen36.as_ref().unwrap_or(&Q36Options::default()),
                        env.cache_limit.as_deref(),
                        backend,
                        settings,
                    )
                };
                // The CLI surface: exactly what `config effective` resolves.
                let cli = Q36Settings::new_for_family(
                    &engine.model_dir,
                    &engine.tokenizer_dir,
                    engine.qwen36.as_ref(),
                    &env,
                    backend,
                    spec,
                )
                .map(|settings| render(&settings));
                // The server surface: the factory's own pure builder.
                let server = q36_factory::settings_with_prefix_reuse(
                    &engine.model_dir,
                    &engine.tokenizer_dir,
                    engine.qwen36.as_ref(),
                    &env,
                    backend,
                    false,
                    spec,
                )
                .map(|settings| render(&settings));
                match (cli, server) {
                    (Ok(cli_rows), Ok(server_rows)) => assert_eq!(
                        cli_rows,
                        server_rows,
                        "{}: rows drifted between the CLI and server surfaces",
                        path.display()
                    ),
                    (Err(cli), Err(server)) => assert_eq!(
                        format!("{cli:?}"),
                        format!("{server:?}"),
                        "{}: the surfaces refuse differently",
                        path.display()
                    ),
                    (cli, server) => panic!(
                        "{}: one surface resolved while the other refused: {cli:?} vs {server:?}",
                        path.display()
                    ),
                }
                checked += 1;
            }
        }
        assert!(
            checked >= 3,
            "expected the shipped Q36-family configs, exercised {checked}"
        );
    }
}

#[cfg(test)]
mod residency_tests {
    use super::holds_memory_until_restart;

    #[test]
    fn only_the_process_lifetime_families_hold_memory_after_a_stop() {
        for family in [
            crate::family::qwen::qwen36::factory::FAMILY,
            crate::family::qwen::qwen36::factory::DENSE_FAMILY,
            crate::family::qwen::flash_next::factory::FAMILY,
        ] {
            assert!(holds_memory_until_restart(family), "{family}");
        }
        for family in [
            super::fake::FAMILY,
            crate::family::flint::FAMILY,
            crate::family::gemma::gemma4::FAMILY,
            crate::family::muse_glimmer::FAMILY,
        ] {
            assert!(!holds_memory_until_restart(family), "{family}");
        }
    }
}
