//! The `fifisrv` configuration file and command line.
//!
//! The file carries no key.

use crate::family::flint::FAMILY as FLINT_FAMILY;
use crate::family::gemma::gemma4::{FAMILY as GEMMA4_FAMILY, Gemma4Options};
use crate::family::inkling2::FAMILY as INKLING2_FAMILY;
use crate::family::inkling2_mini::FAMILY as INKLING_FAMILY;
use crate::family::muse_glimmer::FAMILY as MUSE_GLIMMER_FAMILY;
use crate::family::nemochonk::{ARCHITECTURE as NEMOCHONK_ARCH, FAMILY as NEMOCHONK_FAMILY};
use crate::family::qwen::flash_next::{factory::FAMILY as FLASH_FAMILY, settings::FlashOptions};
use crate::family::qwen::sensenova::{ARCHITECTURE as SENSENOVA_ARCH, FAMILY as SENSENOVA_FAMILY};
use crate::family::step::metal_serve::MELLUM_FAMILY;
use crate::family::{
    nemotron::nemotron35::factory::{FAMILY as NEMOTRON_FAMILY, NemotronOptions},
    qwen::qwen36::{
        factory::{DENSE_FAMILY, FAMILY as Q36_FAMILY},
        settings::Q36Options,
    },
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

/// A startup failure. The text names the cause and, where it applies, the file or variable.
#[derive(Debug, PartialEq, Eq)]
pub struct StartupError(pub(crate) String);

impl std::fmt::Display for StartupError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for StartupError {}

/// The family names that this build recognizes, including staged backends.
pub(crate) const FAMILIES: [&str; 16] = [
    FAKE_FAMILY,
    FLASH_FAMILY,
    Q36_FAMILY,
    DENSE_FAMILY,
    crate::family::spec::QWEN_FAMILY,
    FLINT_FAMILY,
    NEMOTRON_FAMILY,
    GEMMA4_FAMILY,
    INKLING_FAMILY,
    SENSENOVA_FAMILY,
    RAON1_FAMILY,
    INKLING2_FAMILY,
    MELLUM_FAMILY,
    MINICPM5_FAMILY,
    crate::family::muse_glimmer::FAMILY,
    NEMOCHONK_FAMILY,
];

const FAKE_FAMILY: &str = super::fake::FAMILY;

/// The `general.architecture` of the Raon-1 weights file.
pub(crate) use crate::family::raon::raon1::serve::FAMILY as RAON1_FAMILY;

pub(crate) const RAON1_ARCHITECTURE: &str = "raon1";

/// The serving family and GGUF architecture of the MiniCPM5 lineage.
pub(crate) use crate::family::minicpm::minicpm5::serve::FAMILY as MINICPM5_FAMILY;
pub(crate) const MINICPM5_ARCHITECTURE: &str = crate::family::minicpm::minicpm5::ARCHITECTURE;

/// The families that a GGUF `general.architecture` identifies, so a model path that holds only
/// the weights file starts with no `config.json` and no `--family`. One line per architecture: a
/// family adds its line once a start from a bare GGUF file serves a chat. The architectures that
/// are left out, and why, are in [`gguf_architecture_note`].
pub(crate) const GGUF_ARCHITECTURE_FAMILIES: &[(&str, &str)] = &[
    ("qwen35moe", crate::family::qwen::qwen36::factory::FAMILY),
    ("gemma4", crate::family::gemma::gemma4::FAMILY),
    (RAON1_ARCHITECTURE, RAON1_FAMILY),
    (MINICPM5_ARCHITECTURE, MINICPM5_FAMILY),
    ("flint", crate::family::flint::FAMILY),
    (
        crate::family::muse_glimmer::ARCH,
        crate::family::muse_glimmer::FAMILY,
    ),
    (NEMOCHONK_ARCH, NEMOCHONK_FAMILY),
];

/// Why a GGUF architecture that is not in [`GGUF_ARCHITECTURE_FAMILIES`] is not served, for the
/// refusal text; an architecture with no line is simply not a family of this engine.
pub(crate) fn gguf_architecture_note(architecture: &str) -> Option<&'static str> {
    Some(match architecture {
        "qwen4exp" => {
            "Flash-Next's loader stops on quantization kernels that do not exist yet (IQ2_S and others)"
        }
        "nemotron_h_moe" => "the Nemotron entry needs an options block: write a --config file",
        SENSENOVA_ARCH => "SenseNova CPU serving is experimental; pass --family sensenova",
        "mellum" => {
            "pass --family mellum2_1 (default-on on qualified M4 Max through 32,768 context, or set FIFI_MELLUM_METAL=1)"
        }
        "dflash" => "a draft model for speculative decoding, not a model to serve on its own",
        "clip" => {
            "a vision projector (mmproj), not a language model: name the model file beside it"
        }
        _ => return None,
    })
}

/// The architectures of [`GGUF_ARCHITECTURE_FAMILIES`], for refusal text.
pub(crate) fn known_gguf_architectures() -> String {
    GGUF_ARCHITECTURE_FAMILIES
        .iter()
        .map(|(architecture, _)| *architecture)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The port of another service on the same Mac. The server never binds it.
const REFUSED_PORT: u16 = 8788;

/// The one listen rule: a parseable loopback address on a port this host does not owe to another
/// service. The configuration path and the early `serve --model` argument check both call it, so
/// a `--listen` value is refused for the same reason a configuration file's `listen` is.
pub(crate) fn listen_address_of(text: &str) -> Result<SocketAddr, StartupError> {
    let address: SocketAddr = text
        .parse()
        .map_err(|error| StartupError(format!("listen {text} is not an address: {error}")))?;
    if !address.ip().is_loopback() {
        return Err(StartupError(format!(
            "listen {text} must be a loopback address (127.0.0.1 or ::1)"
        )));
    }
    if address.port() == REFUSED_PORT {
        return Err(StartupError(format!(
            "listen {text} uses port {REFUSED_PORT}, which belongs to another service"
        )));
    }
    Ok(address)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    pub(crate) listen: String,
    pub(crate) api_key_env: String,
    /// Optional per-tenant API key environment variables (`tenant_id -> ENV_VAR`).
    /// When omitted, the server operates with the single primary `api_key_env` key
    /// under the default tenant identity.
    #[serde(default)]
    pub(crate) tenant_keys_env: BTreeMap<String, String>,
    /// Optional explicit trusted shared-namespace mapping (`tenant_id -> namespace_label`).
    /// When omitted, every tenant uses its own isolated namespace scope. Two tenants explicitly
    /// mapped to the same non-empty label share warm-turn, prefix, and KV cache namespaces.
    #[serde(default)]
    pub(crate) tenant_namespaces: BTreeMap<String, String>,
    /// True when the chat handler marks the last message boundary of each prompt, so that an
    /// engine can save and restore a prefix state. Unset resolves per family at engine
    /// construction: on for the two qualified reuse paths (the Flash-Next CUDA resume and
    /// the Qwen3.6 CUDA serve, both default on since the 2026-11-13 qualification), off for
    /// every other family - the marking would only split their prefill. Set true or false
    /// explicitly to override the default for every engine; false serves every turn as a full
    /// prefill. An engine's own `prefix_reuse` key overrides this value for that entry.
    #[serde(default)]
    pub(crate) prefix_reuse: Option<bool>,
    /// True when requests may arm sampler-trace capture with the
    /// `x-sample-trace` request-body property (boolean, default false).
    /// The default is false: no request is traced, and the field is
    /// refused (400) at submit unless this setting permits it. One value
    /// serves every engine of the process; the trace route and budgets are
    /// `sampler_trace.rs`'s contract.
    #[serde(default)]
    pub(crate) sample_trace: bool,
    /// True when a runtime-added engine of a family that keeps its card memory for the
    /// process lifetime (Qwen3.6 dense/moe, Flash-Next) is served by a supervised
    /// `fifisrv serve --model` worker process instead: stopping that engine ends the
    /// worker and frees its memory, where the in-process start holds it until restart.
    /// The default is false: such an add is refused exactly as before, and every other
    /// family still loads in-process whatever this key says.
    #[serde(default)]
    pub(crate) supervised_engines: bool,
    /// Opt-in dynamic single-GPU model residency policy (default: absent / disabled).
    /// When set, configured engines run in supervised worker processes with at most
    /// `max_resident` models loaded on the GPU simultaneously, draining checkpoints to disk
    /// and verifying VRAM release before loading the next model.
    #[serde(default)]
    pub(crate) residency: Option<ResidencyOptions>,
    /// The built web frontend to serve at `/` (`web/dist` after
    /// `npm run build`). Absent: no frontend routes, as before. The
    /// shell and its hashed assets are public like `/health`; every API
    /// route keeps its authentication.
    pub(crate) web_dir: Option<PathBuf>,
    pub(crate) engines: Vec<EngineConfig>,
    /// Original JSON objects for each entry in `engines`, preserved verbatim from `from_file`
    /// so supervised residency workers start with the exact configured options and LoadIdentity.
    #[serde(skip)]
    pub(crate) raw_engines: Vec<serde_json::Value>,
}

const fn default_residency_drain_timeout_secs() -> u64 {
    120
}

const fn default_residency_load_timeout_secs() -> u64 {
    300
}

const fn default_residency_vram_tolerance_mib() -> u64 {
    256
}

/// Opt-in tri-state resolver for `residency.co_resident_admission` and
/// `FIFI_RESIDENCY_CO_RESIDENT` with strictly opt-in `qualified_default = false` until
/// multi-model co-resident GPU campaigns qualify automatic activation:
/// - `FIFI_RESIDENCY_CO_RESIDENT=1|true|on`: `Ok(true)` (explicit opt-in; pre-spawn
///   `RuntimeMemoryDemand` + `ResourceLedger` admission still strictly enforced).
/// - `FIFI_RESIDENCY_CO_RESIDENT=0|false|off|no`: `Ok(false)` (explicit rollback).
/// - Unrecognized non-empty `FIFI_RESIDENCY_CO_RESIDENT`: `Err` startup validation message.
/// - Unset / empty: `config_override.unwrap_or(false)`.
pub(crate) fn resolve_co_resident_admission_allowed(
    config_override: Option<bool>,
    env_raw: Option<&str>,
) -> Result<bool, String> {
    crate::env_switch::resolve_tri_state_override(
        "FIFI_RESIDENCY_CO_RESIDENT",
        config_override,
        env_raw,
        false,
    )
}

/// Opt-in single-GPU dynamic model residency policy.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResidencyOptions {
    /// Maximum models simultaneously resident on the GPU (`1` single-model swap; `2..=4`
    /// requires explicit opt-in via `co_resident_admission: true` or `FIFI_RESIDENCY_CO_RESIDENT=1`).
    pub(crate) max_resident: usize,
    /// Optional tri-state override for `max_resident > 1` co-resident admission (`None` stays
    /// opt-in off `false`; `true` opts in with loader-derived VRAM + `ResourceLedger` admission;
    /// `false` enforces single-resident mode).
    #[serde(default)]
    pub(crate) co_resident_admission: Option<bool>,
    /// Bounded wait for graceful durability drain and worker exit before forcing termination.
    #[serde(default = "default_residency_drain_timeout_secs")]
    pub(crate) drain_timeout_secs: u64,
    /// Bounded wait for a newly spawned worker to report ready.
    #[serde(default = "default_residency_load_timeout_secs")]
    pub(crate) load_timeout_secs: u64,
    /// Optional configured engine id to pre-load at startup; omitted starts all engines dormant.
    #[serde(default)]
    pub(crate) initial_engine: Option<String>,
    /// Allowed VRAM drift above pre-load baseline after unload verification (MiB).
    #[serde(default = "default_residency_vram_tolerance_mib")]
    pub(crate) vram_tolerance_mib: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EngineConfig {
    pub(crate) id: String,
    pub(crate) model_dir: PathBuf,
    /// Directory or GGUF file holding the tokenizer. May be omitted (or `null`) when
    /// `model_dir` is a `.gguf` file or a directory containing a GGUF with an embedded
    /// vocabulary; an explicit empty string `""` is always refused.
    #[serde(default, deserialize_with = "deserialize_tokenizer_dir")]
    pub(crate) tokenizer_dir: PathBuf,
    pub(crate) family: String,
    pub(crate) model: Option<String>,
    /// Context limit for families that size runtime KV caches dynamically.
    pub(crate) context_limit: Option<u32>,
    pub(crate) fake: Option<FakeOptions>,
    pub(crate) flash_next: Option<FlashOptions>,
    /// Options shared by `qwen3_6_35b_a3b` and `qwen3_8_27b_dense`.
    pub(crate) qwen36: Option<Q36Options>,
    pub(crate) nemotron: Option<NemotronOptions>,
    /// Options of the `gemma4` family: the session count.
    pub(crate) gemma4: Option<Gemma4Options>,
    /// Per-entry opt-out of resent-thinking replay (default: the template's
    /// own resolution — on iff the pinned-template eligibility says so).
    /// The flag can only turn replay off: `false` disables replay and the
    /// notice wrap for this entry only, `true` is rejected, and an absent
    /// flag means the default. `ENGINESRV_THINK_REPLAY=0` forces replay off
    /// in every case, whatever this field says.
    pub(crate) think_replay: Option<bool>,
    /// Per-entry opt-out of the notice wrap alone. Requires replay to stay
    /// on; `false` renders demoted notices plain for this entry only.
    /// Like `think_replay`, the flag can only opt out: `true` is rejected.
    pub(crate) notice_toolwrap: Option<bool>,
    /// Opt-in spell check reporting: the path of a Hunspell `.dic` word list, with
    /// the `.aff` rules beside it (same stem) applied when present.
    /// `POST /v1/spell-check` reports the unknown prose words of a text or of
    /// USER-role message content with the dictionary's nearest words. The engine
    /// never changes a prompt; whether to apply a suggestion is the client's
    /// decision. Absent: the route refuses with 400.
    pub(crate) spell_check: Option<PathBuf>,
    /// Word lists layered onto the engine's `spell_check` dictionary, whose words the dictionary
    /// then knows (`fifi`, `gguf`, `prefill`), so the report never carries them. Omitted: the
    /// word lists the engine ships (`engine/dictionaries/`). `[]`: the dictionary alone. A
    /// non-empty list: those files, each UTF-8 with one term per line. A list without
    /// `spell_check` is refused.
    #[serde(default)]
    pub(crate) spell_check_terms: Option<Vec<PathBuf>>,
    /// This engine's prefix reuse, overriding the file's `prefix_reuse` for this entry
    /// only: `true` marks the prompt boundary so the engine can save and restore a prefix
    /// state, `false` serves every turn as a full prefill. Unset takes the file flag when
    /// it is set, else the family default (`run::default_prefix_reuse`).
    pub(crate) prefix_reuse: Option<bool>,
    /// The on-disk prefix cache of this engine: the one object every family that keeps saved
    /// prefixes in memory takes (`dir`, `quota_bytes`, `enabled`). A family whose options object
    /// also names it (`qwen36.kv_cache`, `gemma4.kv_cache`) is refused when both are set.
    pub(crate) kv_cache: Option<crate::family::kv_disk::KvCacheOptions>,
    /// Opt-in SLO-aware admission control and prefill chunk bounding (default: disabled).
    #[serde(default)]
    pub(crate) slo: Option<SloOptions>,
}

/// Per-engine opt-in SLO admission, observation, and prefill-chunking configuration.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SloOptions {
    pub(crate) mode: Option<String>,
    pub(crate) ttft_ms: Option<f64>,
    pub(crate) tpot_ms: Option<f64>,
    pub(crate) prefill_chunk: Option<usize>,
    #[serde(default)]
    pub(crate) adaptive_chunk: bool,
    pub(crate) itl_target_ms: Option<f64>,
}

impl SloOptions {
    pub(crate) fn try_to_slo_config(&self) -> Result<crate::sched::slo::SloConfig, String> {
        let adaptive_chunk = self.adaptive_chunk || self.itl_target_ms.is_some();
        let mode = match &self.mode {
            Some(raw) => crate::sched::slo::SloMode::parse(raw)?,
            None => {
                if self.ttft_ms.is_some() || self.tpot_ms.is_some() {
                    crate::sched::slo::SloMode::Enforce
                } else if adaptive_chunk {
                    crate::sched::slo::SloMode::Observe
                } else {
                    crate::sched::slo::SloMode::Off
                }
            }
        };
        let cfg = crate::sched::slo::SloConfig {
            mode,
            ttft_slo_ms: self.ttft_ms,
            tpot_slo_ms: self.tpot_ms,
            prefill_chunk_cap: self.prefill_chunk,
            adaptive_chunk,
            itl_target_ms: self.itl_target_ms,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FakeOptions {
    pub(crate) reply: Option<String>,
    #[serde(default)]
    pub(crate) token_delay_ms: u64,
}

/// Rejects an explicit `"tokenizer_dir": ""` while allowing omitted or `null` values to resolve
/// against an embedded-tokenizer GGUF in [`Config::resolve_tokenizer_dirs_collect`].
fn deserialize_tokenizer_dir<'de, D>(deserializer: D) -> Result<PathBuf, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<PathBuf>::deserialize(deserializer)? {
        None => Ok(PathBuf::new()),
        Some(path) if path.as_os_str().is_empty() => {
            Err(serde::de::Error::custom("tokenizer_dir must not be empty"))
        }
        Some(path) => Ok(path),
    }
}

/// Where the tokenizer is read from when `tokenizer_dir` / `--tokenizer-dir` is omitted:
/// for a GGUF file path (`.gguf` or GGUF magic), the first shard itself so its embedded header
/// supplies the vocabulary and chat template without reading unrelated sibling files (except
/// Inkling text checkpoints, which keep sidecars in their parent directory); for a directory,
/// the directory itself.
pub(crate) fn default_tokenizer_dir(model: &Path) -> PathBuf {
    if crate::family::gguf_select::is_gguf_file(model) || crate::family::gguf_select::is_gguf(model)
    {
        let first = crate::family::gguf_select::first_shard(model);
        if crate::capability::inspect::gguf_is_inkling(&first) {
            return crate::family::gguf_select::directory_of(&first);
        }
        first
    } else {
        model.to_path_buf()
    }
}

/// SenseNova always builds the tokenizer from the GGUF it loads. Accept the model path itself
/// (the normal config convention), or the first shard for a file in a split set.
pub(crate) fn check_sensenova_tokenizer_path(
    model: &Path,
    tokenizer: &Path,
) -> Result<(), StartupError> {
    if model == tokenizer || crate::family::gguf_select::first_shard(model) == tokenizer {
        return Ok(());
    }
    Err(StartupError(format!(
        "the {SENSENOVA_FAMILY} family uses the embedded GGUF tokenizer; use the model path (or the first shard of the model) instead of {}",
        tokenizer.display()
    )))
}

/// NemoChonk reads the official Tekken v15 `tekken.json` for both backends. A model path, its
/// first shard, or a GGUF path resolves to its directory; any other tokenizer path must be a
/// directory holding `tekken.json`. GGUF tokenizer metadata is compatibility metadata only.
pub(crate) fn check_nemochonk_tokenizer_path(
    model: &Path,
    tokenizer: &Path,
) -> Result<(), StartupError> {
    let dir = if tokenizer == model
        || tokenizer == crate::family::gguf_select::first_shard(model)
        || crate::family::gguf_select::is_gguf_file(tokenizer)
        || crate::family::gguf_select::is_gguf(tokenizer)
    {
        crate::family::gguf_select::directory_of(tokenizer)
    } else {
        tokenizer.to_path_buf()
    };
    let asset = dir.join("tekken.json");
    if !asset.is_file() {
        return Err(StartupError(format!(
            "the {NEMOCHONK_FAMILY} family requires the official Tekken v15 asset {} (pass its directory as tokenizer_dir; embedded GGUF tokenizer metadata is compatibility metadata only)",
            asset.display()
        )));
    }
    Ok(())
}

impl EngineConfig {
    /// Returns the resolved [`crate::sched::slo::SloConfig`] (disabled when `slo` is omitted).
    /// An invalid `slo` block is an error, never a silent disable: a caller that skips the
    /// startup gate must not serve without the configured admission contract.
    pub(crate) fn slo_config(&self) -> Result<crate::sched::slo::SloConfig, String> {
        match self.slo.as_ref() {
            None => Ok(crate::sched::slo::SloConfig::disabled()),
            Some(options) => options.try_to_slo_config(),
        }
    }

    /// The on-disk prefix cache object of this engine, whichever family's options carry it, and
    /// the subdirectory of the default location that family keeps its cache in. `None` for a
    /// family that has no such cache.
    pub(crate) fn kv_cache_options(
        &self,
    ) -> Option<(
        Option<&crate::family::kv_disk::KvCacheOptions>,
        &'static str,
    )> {
        if self.family == Q36_FAMILY || self.family == DENSE_FAMILY {
            Some((
                self.qwen36
                    .as_ref()
                    .and_then(|options| options.kv_cache.as_ref()),
                "qwen36",
            ))
        } else if self.family == GEMMA4_FAMILY {
            Some((
                self.gemma4
                    .as_ref()
                    .and_then(|options| options.kv_cache.as_ref()),
                "gemma4",
            ))
        } else if self.family == RAON1_FAMILY {
            Some((self.kv_cache.as_ref(), "raon1"))
        } else if self.family == MINICPM5_FAMILY {
            Some((self.kv_cache.as_ref(), "minicpm5"))
        } else if self.family == INKLING2_FAMILY {
            Some((self.kv_cache.as_ref(), "inkling2"))
        } else if self.family == INKLING_FAMILY {
            Some((self.kv_cache.as_ref(), "inkling2_mini"))
        } else if self.family == MELLUM_FAMILY {
            Some((self.kv_cache.as_ref(), "mellum2_1"))
        } else if self.family == FLINT_FAMILY {
            Some((self.kv_cache.as_ref(), "flint"))
        } else if self.family == MUSE_GLIMMER_FAMILY {
            Some((self.kv_cache.as_ref(), "muse_glimmer"))
        } else if self.family == FLASH_FAMILY {
            Some((self.kv_cache.as_ref(), "flash_next"))
        } else if self.family == SENSENOVA_FAMILY {
            Some((self.kv_cache.as_ref(), "sensenova"))
        } else if self.family == NEMOTRON_FAMILY {
            Some((self.kv_cache.as_ref(), "nemotron35"))
        } else {
            None
        }
    }

    pub(crate) fn model_name(&self) -> String {
        self.model.clone().unwrap_or_else(|| self.family.clone())
    }
}

impl Config {
    pub(crate) fn from_file(path: &Path) -> Result<Config, StartupError> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| StartupError(format!("cannot read {}: {error}", path.display())))?;
        let mut config: Config = serde_json::from_str(&text)
            .map_err(|error| StartupError(format!("cannot parse {}: {error}", path.display())))?;
        if let Ok(raw) = serde_json::from_str::<serde_json::Value>(&text)
            && let Some(items) = raw.get("engines").and_then(serde_json::Value::as_array)
        {
            config.raw_engines = items.clone();
        }
        config.resolve_qwen_family()?;
        config.resolve_tokenizer_dirs()?;
        config.fold_kv_cache()?;
        config.check()?;
        Ok(config)
    }

    /// Rewrites every `family: "qwen"` entry to the family of the shape of the model its directory
    /// holds (the shape's representative; every model of a shape takes that starter), so the
    /// starters, protocols, reuse defaults and option gates keep reading a family name this
    /// build supports. Runs before anything reads the name; a directory that names no model of
    /// the family, or contradicts itself, is refused here.
    fn resolve_qwen_family(&mut self) -> Result<(), StartupError> {
        for (index, engine) in self.engines.iter_mut().enumerate() {
            if engine.family != crate::family::spec::QWEN_FAMILY {
                continue;
            }
            match crate::family::qwen::identity::identify(&engine.model_dir) {
                Ok(spec) => {
                    engine.family = crate::family::qwen::identity::shape_of(spec)
                        .family()
                        .to_owned();
                }
                Err(error) => {
                    return Err(StartupError(format!(
                        "engines[{index}].model_dir {}: {}",
                        engine.model_dir.display(),
                        error.describe()
                    )));
                }
            }
        }
        Ok(())
    }

    fn resolve_tokenizer_dirs(&mut self) -> Result<(), StartupError> {
        let mut errors = Vec::new();
        self.resolve_tokenizer_dirs_collect(&mut errors);
        match errors.into_iter().next() {
            Some(first) => Err(StartupError(first)),
            None => Ok(()),
        }
    }

    /// Resolves omitted (`None`) `tokenizer_dir` entries to `model_dir` (or its first GGUF shard)
    /// only when the entry is a GGUF file or a directory holding a GGUF with an embedded
    /// vocabulary. Non-GGUF entries and the `fake` family still require an explicit
    /// `tokenizer_dir`.
    fn resolve_tokenizer_dirs_collect(&mut self, errors: &mut Vec<String>) {
        for (index, engine) in self.engines.iter_mut().enumerate() {
            if !engine.tokenizer_dir.as_os_str().is_empty()
                || engine.model_dir.as_os_str().is_empty()
            {
                continue;
            }
            if engine.family == FAKE_FAMILY {
                errors.push(format!(
                    "engines[{index}].tokenizer_dir is required for the {FAKE_FAMILY} family"
                ));
                continue;
            }
            if engine.family == NEMOCHONK_FAMILY {
                engine.tokenizer_dir = crate::family::gguf_select::directory_of(&engine.model_dir);
                continue;
            }
            let gguf_path = crate::family::gguf_select::is_gguf_file(&engine.model_dir)
                || crate::family::gguf_select::is_gguf(&engine.model_dir);
            if gguf_path {
                let resolved = default_tokenizer_dir(&engine.model_dir);
                if engine.model_dir.exists()
                    && (crate::family::gguf_select::is_gguf_file(&resolved)
                        || crate::family::gguf_select::is_gguf(&resolved))
                {
                    match crate::tokenizer::gguf::vocabulary_gguf(&resolved) {
                        Ok(Some(_)) => engine.tokenizer_dir = resolved,
                        Ok(None) => errors.push(format!(
                            "engines[{index}].tokenizer_dir was omitted, but {} has no embedded GGUF vocabulary and chat template; pass tokenizer_dir explicitly",
                            resolved.display()
                        )),
                        Err(error) => errors.push(format!(
                            "engines[{index}].tokenizer_dir was omitted and {} could not be inspected: {}",
                            resolved.display(),
                            error.describe()
                        )),
                    }
                } else {
                    engine.tokenizer_dir = resolved;
                }
                continue;
            }
            if engine.model_dir.is_dir() {
                match crate::tokenizer::gguf::vocabulary_gguf(&engine.model_dir) {
                    Ok(Some(_)) => {
                        engine.tokenizer_dir = engine.model_dir.clone();
                        continue;
                    }
                    Ok(None) => {}
                    Err(error) => {
                        errors.push(format!(
                            "engines[{index}].tokenizer_dir was omitted and {} could not be inspected: {}",
                            engine.model_dir.display(),
                            error.describe()
                        ));
                        continue;
                    }
                }
            } else if engine.family == SENSENOVA_FAMILY && !engine.model_dir.exists() {
                engine.tokenizer_dir = engine.model_dir.clone();
                continue;
            }
            errors.push(format!(
                "engines[{index}].tokenizer_dir is required unless model_dir is a .gguf file or a directory holding a GGUF with an embedded tokenizer"
            ));
        }
    }

    /// Moves each engine's `kv_cache` into the options object of its family, which is where the
    /// family's start reads it, so every family takes one key at the engine. A family that keeps
    /// no on-disk cache refuses the key, and a family whose options also carry it refuses both.
    fn fold_kv_cache(&mut self) -> Result<(), StartupError> {
        let mut errors = Vec::new();
        self.fold_kv_cache_collect(&mut errors);
        match errors.into_iter().next() {
            Some(first) => Err(StartupError(first)),
            None => Ok(()),
        }
    }

    fn fold_kv_cache_collect(&mut self, errors: &mut Vec<String>) {
        for (index, engine) in self.engines.iter_mut().enumerate() {
            let Some(cache) = engine.kv_cache.take() else {
                continue;
            };
            let refuse = |why: &str| format!("engines[{index}] sets kv_cache, which {why}");
            if engine.family == Q36_FAMILY || engine.family == DENSE_FAMILY {
                let options = engine.qwen36.get_or_insert_with(Default::default);
                if options.kv_cache.is_some() {
                    errors.push(refuse("qwen36.kv_cache also names: set it once"));
                    continue;
                }
                options.kv_cache = Some(cache);
            } else if engine.family == GEMMA4_FAMILY {
                let options = engine.gemma4.get_or_insert_with(Default::default);
                if options.kv_cache.is_some() {
                    errors.push(refuse("gemma4.kv_cache also names: set it once"));
                    continue;
                }
                options.kv_cache = Some(cache);
            } else if engine.family == RAON1_FAMILY
                || engine.family == MINICPM5_FAMILY
                || engine.family == INKLING2_FAMILY
                || engine.family == INKLING_FAMILY
                || engine.family == MELLUM_FAMILY
                || engine.family == FLINT_FAMILY
                || engine.family == MUSE_GLIMMER_FAMILY
                || engine.family == FLASH_FAMILY
                || engine.family == SENSENOVA_FAMILY
                || engine.family == NEMOTRON_FAMILY
            {
                if let Err(err) = cache.checked() {
                    errors.push(format!("engines[{index}].{err}"));
                    continue;
                }
                engine.kv_cache = Some(cache);
            } else {
                errors.push(refuse(&format!(
                    "the {} family does not keep an on-disk prefix cache",
                    engine.family
                )));
            }
        }
    }

    fn check(&self) -> Result<(), StartupError> {
        let mut errors = Vec::new();
        self.collect_check_errors(&mut errors);
        match errors.into_iter().next() {
            Some(first) => Err(StartupError(first)),
            None => Ok(()),
        }
    }

    fn collect_check_errors(&self, errors: &mut Vec<String>) {
        if let Err(error) = self.listen_address() {
            errors.push(error.0);
        }
        if self.api_key_env.is_empty() {
            errors.push("api_key_env must name a variable".to_string());
        }
        for (tenant, env_var) in &self.tenant_keys_env {
            if tenant.is_empty() {
                errors.push("tenant_keys_env tenant id must not be empty".to_string());
            }
            if tenant == super::auth::TenantId::DEFAULT_NAME {
                errors.push(format!(
                    "tenant_keys_env tenant id {} is reserved for api_key_env",
                    super::auth::TenantId::DEFAULT_NAME
                ));
            }
            if env_var.is_empty() {
                errors.push(format!("tenant_keys_env[{tenant}] must name a variable"));
            }
        }
        for (tenant, namespace) in &self.tenant_namespaces {
            if tenant.is_empty() {
                errors.push("tenant_namespaces tenant id must not be empty".to_string());
            }
            if namespace.is_empty() {
                errors.push(format!(
                    "tenant_namespaces[{tenant}] namespace label must not be empty"
                ));
            }
        }
        if self
            .web_dir
            .as_ref()
            .is_some_and(|dir| dir.as_os_str().is_empty())
        {
            errors.push("web_dir must not be empty".to_string());
        }
        if self.engines.is_empty() {
            errors.push("engines must list at least one engine".to_string());
        }
        if let Some(residency) = &self.residency {
            let env_raw = match std::env::var("FIFI_RESIDENCY_CO_RESIDENT") {
                Ok(v) => Some(v),
                Err(std::env::VarError::NotPresent) => None,
                Err(std::env::VarError::NotUnicode(_)) => Some("\u{fffd}".to_string()),
            };
            match resolve_co_resident_admission_allowed(
                residency.co_resident_admission,
                env_raw.as_deref(),
            ) {
                Err(err) => errors.push(err),
                Ok(true) => {
                    if !(1..=4).contains(&residency.max_resident) {
                        errors.push(
                            "residency.max_resident must be between 1 and 4 when co_resident_admission is enabled"
                                .to_string(),
                        );
                    }
                }
                Ok(false) => {
                    if residency.max_resident != 1 {
                        errors.push(
                            "residency.max_resident must be 1 for single-GPU dynamic residency unless co_resident_admission is enabled"
                                .to_string(),
                        );
                    }
                }
            }
            if residency.max_resident > 1 {
                if self.engines.len() < 2 {
                    errors.push(
                        "residency.max_resident > 1 requires at least 2 configured engines"
                            .to_string(),
                    );
                }
                collect_shared_kv_cache_dir_errors(&self.engines, errors);
            }
            if !(1..=600).contains(&residency.drain_timeout_secs) {
                errors.push("residency.drain_timeout_secs must be between 1 and 600".to_string());
            }
            if !(5..=900).contains(&residency.load_timeout_secs) {
                errors.push("residency.load_timeout_secs must be between 5 and 900".to_string());
            }
            if residency.vram_tolerance_mib > 16384 {
                errors.push("residency.vram_tolerance_mib must be at most 16384".to_string());
            }
            if let Some(initial) = &residency.initial_engine
                && !self.engines.iter().any(|engine| &engine.id == initial)
            {
                errors.push(format!(
                    "residency.initial_engine {initial} does not match any configured engine id"
                ));
            }
        }
        for (index, engine) in self.engines.iter().enumerate() {
            if engine.id.is_empty() {
                errors.push(format!("engines[{index}].id must not be empty"));
            }
            if engine.model.as_deref() == Some("") {
                errors.push(format!("engines[{index}].model must not be empty"));
            }
            if engine.model_dir.as_os_str().is_empty() {
                errors.push(format!("engines[{index}].model_dir must not be empty"));
            }
            if let Some(lists) = &engine.spell_check_terms {
                if engine.spell_check.is_none() {
                    errors.push(format!(
                        "engines[{index}].spell_check_terms names word lists but spell_check names no dictionary to layer them onto"
                    ));
                }
                for (position, list) in lists.iter().enumerate() {
                    if list.as_os_str().is_empty() {
                        errors.push(format!(
                            "engines[{index}].spell_check_terms[{position}] must not be empty"
                        ));
                    }
                }
            }
            if self.engines[..index]
                .iter()
                .any(|other| other.id == engine.id)
            {
                errors.push(format!("engine id {} is used twice", engine.id));
            }
            if engine.context_limit == Some(0) {
                errors.push(format!(
                    "engines[{index}].context_limit must be greater than 0"
                ));
            }
            if let Some(slo) = &engine.slo
                && let Err(reason) = slo.try_to_slo_config()
            {
                errors.push(format!("engines[{index}].{reason}"));
            }
            for (field, value) in [
                ("think_replay", engine.think_replay),
                ("notice_toolwrap", engine.notice_toolwrap),
            ] {
                if value == Some(true) {
                    errors.push(format!(
                        "engines[{index}].{field} can only opt out (false); omit it for the default"
                    ));
                }
            }
            if engine.fake.is_some() && engine.family != FAKE_FAMILY {
                errors.push(format!(
                    "engines[{index}] sets fake, which only the {FAKE_FAMILY} family takes"
                ));
            }
            if engine.context_limit.is_some()
                && !matches!(
                    engine.family.as_str(),
                    FAKE_FAMILY
                        | INKLING_FAMILY
                        | INKLING2_FAMILY
                        | RAON1_FAMILY
                        | MINICPM5_FAMILY
                        | SENSENOVA_FAMILY
                        | NEMOCHONK_FAMILY
                        | MELLUM_FAMILY
                        | FLINT_FAMILY
                        | crate::family::muse_glimmer::FAMILY
                )
            {
                errors.push(format!(
                    "engines[{index}] sets context_limit, which only the {FAKE_FAMILY} family and the {INKLING_FAMILY}, {INKLING2_FAMILY}, {RAON1_FAMILY}, {MINICPM5_FAMILY}, {SENSENOVA_FAMILY}, {NEMOCHONK_FAMILY}, {MELLUM_FAMILY}, {FLINT_FAMILY}, and {} families take",
                    crate::family::muse_glimmer::FAMILY
                ));
            }
            if engine.family == INKLING_FAMILY
                && let Err(error) =
                    crate::family::inkling2_mini::factory::context_limit(engine.context_limit)
            {
                errors.push(format!(
                    "engines[{index}].context_limit: {}",
                    error.describe()
                ));
            }
            if engine.family != FLASH_FAMILY && engine.flash_next.is_some() {
                errors.push(format!(
                    "engines[{index}] sets flash_next, which only the {FLASH_FAMILY} family takes"
                ));
            }
            if engine.family != Q36_FAMILY
                && engine.family != DENSE_FAMILY
                && engine.qwen36.is_some()
            {
                errors.push(format!(
                    "engines[{index}] sets qwen36, which only the {Q36_FAMILY} family or {DENSE_FAMILY} family takes"
                ));
            }
            if engine.family != GEMMA4_FAMILY && engine.gemma4.is_some() {
                errors.push(format!(
                    "engines[{index}] sets gemma4, which only the {GEMMA4_FAMILY} family takes"
                ));
            }
            if engine.family != NEMOTRON_FAMILY && engine.nemotron.is_some() {
                errors.push(format!(
                    "engines[{index}] sets nemotron, which only the {NEMOTRON_FAMILY} family takes"
                ));
            }
            if engine.family == SENSENOVA_FAMILY
                && !engine.tokenizer_dir.as_os_str().is_empty()
                && let Err(error) =
                    check_sensenova_tokenizer_path(&engine.model_dir, &engine.tokenizer_dir)
            {
                errors.push(format!("engines[{index}].tokenizer_dir: {error}"));
            }
            if engine.family == NEMOCHONK_FAMILY
                && !engine.tokenizer_dir.as_os_str().is_empty()
                && let Err(error) =
                    check_nemochonk_tokenizer_path(&engine.model_dir, &engine.tokenizer_dir)
            {
                errors.push(format!("engines[{index}].tokenizer_dir: {error}"));
            }
            if !FAMILIES.contains(&engine.family.as_str()) {
                errors.push(format!(
                    "engine {} has family {}, which this build does not support (supported: {})",
                    engine.id,
                    engine.family,
                    FAMILIES.join(", ")
                ));
            }
        }
    }

    pub(crate) fn listen_address(&self) -> Result<SocketAddr, StartupError> {
        listen_address_of(&self.listen)
    }

    /// The error never shows the value.
    pub(crate) fn api_key(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<String, StartupError> {
        match lookup(&self.api_key_env) {
            Some(key) if !key.is_empty() => Ok(key),
            _ => Err(StartupError(format!(
                "environment variable {} is not set or is empty",
                self.api_key_env
            ))),
        }
    }

    /// Resolves optional per-tenant API keys from environment variables.
    /// Errors name only the environment variable, never the secret value.
    pub(crate) fn tenant_keys(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Vec<(String, String)>, StartupError> {
        let mut resolved = Vec::with_capacity(self.tenant_keys_env.len());
        for (tenant, env_var) in &self.tenant_keys_env {
            match lookup(env_var) {
                Some(key) if !key.is_empty() => resolved.push((tenant.clone(), key)),
                _ => {
                    return Err(StartupError(format!(
                        "environment variable {env_var} for tenant {tenant} is not set or is empty"
                    )));
                }
            }
        }
        Ok(resolved)
    }
}

/// Resolves symlinks when `path` (or its closest existing ancestor) exists on disk and normalizes
/// lexical `.` components so distinct aliases pointing to the same physical directory are caught
/// during shared `kv_cache.dir` uniqueness validation.
fn normalize_kv_dir(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            other => normalized.push(other),
        }
    }
    if let Ok(canon) = std::fs::canonicalize(&normalized) {
        return canon;
    }
    if let (Some(parent), Some(file)) = (normalized.parent(), normalized.file_name())
        && !parent.as_os_str().is_empty()
        && let Ok(canon_parent) = std::fs::canonicalize(parent)
    {
        return canon_parent.join(file);
    }
    normalized
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum KvCacheLockTarget {
    ExplicitOrResolved(PathBuf),
    DefaultFamily(&'static str),
}

impl KvCacheLockTarget {
    fn describe(&self) -> String {
        match self {
            Self::ExplicitOrResolved(path) => path.display().to_string(),
            Self::DefaultFamily(subdir) => format!("default family cache dir ({subdir})"),
        }
    }
}

fn collect_shared_kv_cache_dir_errors(engines: &[EngineConfig], errors: &mut Vec<String>) {
    let xdg = std::env::var("XDG_CACHE_HOME").ok();
    let home = std::env::var("HOME").ok();
    let default_root = crate::family::kv_disk::default_dir(xdg.as_deref(), home.as_deref());
    let mut owners: Vec<(&str, KvCacheLockTarget)> = Vec::new();
    for engine in engines {
        let Some((opts, family_dir)) = engine.kv_cache_options() else {
            continue;
        };
        if opts.is_some_and(|o| o.enabled == Some(false)) {
            continue;
        }
        let target = match opts.and_then(|o| o.dir.as_ref()) {
            Some(dir) => KvCacheLockTarget::ExplicitOrResolved(normalize_kv_dir(dir)),
            None => match &default_root {
                Some(root) => KvCacheLockTarget::ExplicitOrResolved(normalize_kv_dir(
                    &crate::family::kv_disk::in_family(root.clone(), family_dir),
                )),
                None => KvCacheLockTarget::DefaultFamily(family_dir),
            },
        };
        if let Some((first_id, _)) = owners.iter().find(|(_, existing)| *existing == target) {
            errors.push(format!(
                "residency.max_resident > 1 refuses shared kv_cache.dir between engines {} and {} ({}); configure distinct kv_cache.dir paths or disable one engine's kv_cache",
                first_id,
                engine.id,
                target.describe()
            ));
        } else {
            owners.push((engine.id.as_str(), target));
        }
    }
}

/// Concise per-engine summary produced by [`preflight_config`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PreflightEngineSummary {
    pub id: String,
    pub family: String,
    pub model: String,
    pub model_dir: PathBuf,
    pub tokenizer_dir: PathBuf,
}

/// Structured summary produced by [`preflight_config`] when a configuration passes all checks.
/// Secret values are never included.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PreflightSummary {
    pub status: &'static str,
    pub config_path: PathBuf,
    pub listen: String,
    pub api_key_env: String,
    pub tenant_count: usize,
    pub engines: Vec<PreflightEngineSummary>,
}

impl PreflightSummary {
    /// Formats the preflight summary as concise pretty-printed JSON.
    pub fn format_summary(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| {
            format!(
                "ok: {} ({} engine(s), listen {})",
                self.config_path.display(),
                self.engines.len(),
                self.listen
            )
        })
    }
}

/// Validates a configuration file in preflight mode (`fifisrv --check-config`) without
/// allocating GPU/device memory or binding a TCP port.
///
/// Checks config JSON syntax and schema, loopback listen address, primary and per-tenant key
/// environment variables (without revealing values), engine definitions, `web_dir` (when set),
/// and that every configured local `model_dir` and `tokenizer_dir` exists on disk. Returns all
/// accumulated validation errors on failure.
pub fn preflight_config_errors(
    path: &Path,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<PreflightSummary, Vec<String>> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| vec![format!("cannot read {}: {error}", path.display())])?;
    let mut config: Config = serde_json::from_str(&text)
        .map_err(|error| vec![format!("cannot parse {}: {error}", path.display())])?;

    let mut errors = Vec::new();
    config.resolve_tokenizer_dirs_collect(&mut errors);
    config.fold_kv_cache_collect(&mut errors);
    config.collect_check_errors(&mut errors);

    if !config.api_key_env.is_empty()
        && let Err(error) = config.api_key(&lookup)
    {
        errors.push(error.0);
    }
    for (tenant, env_var) in &config.tenant_keys_env {
        if tenant.is_empty() || tenant == super::auth::TenantId::DEFAULT_NAME || env_var.is_empty()
        {
            continue;
        }
        match lookup(env_var) {
            Some(key) if !key.is_empty() => {}
            _ => errors.push(format!(
                "environment variable {env_var} for tenant {tenant} is not set or is empty"
            )),
        }
    }

    if let Some(web_dir) = &config.web_dir
        && !web_dir.as_os_str().is_empty()
    {
        if !web_dir.exists() {
            errors.push(format!("web_dir {} does not exist", web_dir.display()));
        } else if !web_dir.join("index.html").is_file() {
            errors.push(format!("web_dir {} has no index.html", web_dir.display()));
        }
    }

    for (index, engine) in config.engines.iter().enumerate() {
        let model_missing = !engine.model_dir.as_os_str().is_empty() && !engine.model_dir.exists();
        if model_missing {
            errors.push(format!(
                "engines[{index}] ({}): model_dir {} does not exist",
                engine.id,
                engine.model_dir.display()
            ));
        }
        if !engine.tokenizer_dir.as_os_str().is_empty()
            && !engine.tokenizer_dir.exists()
            && !(model_missing && engine.tokenizer_dir == engine.model_dir)
        {
            errors.push(format!(
                "engines[{index}] ({}): tokenizer_dir {} does not exist",
                engine.id,
                engine.tokenizer_dir.display()
            ));
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let listen = config
        .listen_address()
        .map(|addr| addr.to_string())
        .unwrap_or_else(|_| config.listen.clone());
    Ok(PreflightSummary {
        status: "ok",
        config_path: path.to_path_buf(),
        listen,
        api_key_env: config.api_key_env.clone(),
        tenant_count: config.tenant_keys_env.len(),
        engines: config
            .engines
            .iter()
            .map(|engine| PreflightEngineSummary {
                id: engine.id.clone(),
                family: engine.family.clone(),
                model: engine.model_name(),
                model_dir: engine.model_dir.clone(),
                tokenizer_dir: engine.tokenizer_dir.clone(),
            })
            .collect(),
    })
}

/// Validates a configuration file in preflight mode, formatting every accumulated error into one
/// [`StartupError`] on failure.
pub fn preflight_config(
    path: &Path,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<PreflightSummary, StartupError> {
    preflight_config_errors(path, lookup).map_err(|errors| {
        if errors.len() == 1 {
            StartupError(format!("config preflight failed: {}", errors[0]))
        } else {
            StartupError(format!(
                "config preflight failed with {} errors:\n  - {}",
                errors.len(),
                errors.join("\n  - ")
            ))
        }
    })
}

/// Parses `--check-config` CLI invocations.
///
/// Returns `Ok(None)` when `--check-config` is absent so normal CLI dispatch proceeds unchanged.
/// Accepts:
/// - `--check-config --config <path>`
/// - `--config <path> --check-config`
/// - `--check-config <path>`
/// - Optional leading `serve` before any of the above.
pub fn parse_check_config_args(args: &[String]) -> Result<Option<PathBuf>, StartupError> {
    let check_count = args
        .iter()
        .filter(|arg| arg.as_str() == "--check-config")
        .count();
    if check_count == 0 {
        return Ok(None);
    }
    let usage = || {
        StartupError(
            "usage: fifisrv --check-config --config <path> (or fifisrv --check-config <path>)"
                .to_string(),
        )
    };
    if check_count > 1 {
        return Err(usage());
    }
    let trimmed = match args.first().map(String::as_str) {
        Some("serve") => &args[1..],
        _ => args,
    };
    let rest: Vec<&str> = trimmed
        .iter()
        .map(String::as_str)
        .filter(|arg| *arg != "--check-config")
        .collect();
    match rest.as_slice() {
        ["--config", path] if !path.is_empty() => Ok(Some(PathBuf::from(path))),
        [path] if !path.is_empty() && !path.starts_with('-') => Ok(Some(PathBuf::from(path))),
        _ => Err(usage()),
    }
}

pub(crate) fn config_path(args: &[String]) -> Result<PathBuf, StartupError> {
    const HELP: &str = "run `fifisrv --help` for every command and flag";
    match args {
        [flag, path] if flag == "--config" => Ok(PathBuf::from(path)),
        [flag] if flag == "--config" => Err(StartupError(format!(
            "--config needs a path: fifisrv --config <path>\n{HELP}"
        ))),
        [flag, _path, extra, ..] if flag == "--config" => Err(StartupError(format!(
            "unknown argument {extra:?} beside --config (the configuration file carries the settings; \
             `fifisrv serve --help` lists the flags of a simplified start)\n{HELP}"
        ))),
        [flag, ..] if flag.starts_with('-') => {
            Err(StartupError(format!("unknown argument {flag:?}\n{HELP}")))
        }
        [word, ..] => Err(StartupError(format!("unknown command {word:?}\n{HELP}"))),
        _ => Err(StartupError(format!(
            "usage: fifisrv --config <path>\nno command given: fifisrv --config <path> \
             serves a configuration file, fifisrv serve --model <path> serves one model\n{HELP}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Config, FakeOptions, StartupError, config_path, resolve_co_resident_admission_allowed,
    };

    /// A wrong invocation names what was wrong and points at `--help`.
    #[test]
    fn a_wrong_invocation_names_the_argument() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<String>>();
        let missing = config_path(&args(&["--config"])).expect_err("needs a path");
        assert!(missing.0.contains("--config needs a path"), "{}", missing.0);
        assert!(missing.0.contains("--help"), "{}", missing.0);
        let extra = config_path(&args(&["--config", "f.json", "--verbose"])).expect_err("unknown");
        assert!(extra.0.contains("\"--verbose\""), "{}", extra.0);
        let flag = config_path(&args(&["--verbose"])).expect_err("unknown");
        assert!(
            flag.0.contains("unknown argument \"--verbose\""),
            "{}",
            flag.0
        );
        let word = config_path(&args(&["frobnicate"])).expect_err("unknown");
        assert!(
            word.0.contains("unknown command \"frobnicate\""),
            "{}",
            word.0
        );
        let none = config_path(&[]).expect_err("no command");
        assert!(none.0.contains("no command given"), "{}", none.0);
        assert_eq!(
            config_path(&args(&["--config", "f.json"])).expect("ok"),
            std::path::PathBuf::from("f.json")
        );
    }

    use std::path::{Path, PathBuf};

    fn write(dir: &Path, text: &str) -> PathBuf {
        let path = dir.join("fifisrv.json");
        std::fs::write(&path, text).expect("write config");
        path
    }

    fn load(text: &str) -> Result<Config, StartupError> {
        let dir = tempfile::tempdir().expect("tempdir");
        Config::from_file(&write(dir.path(), text))
    }

    fn message(result: Result<Config, StartupError>) -> String {
        result.expect_err("must fail").to_string()
    }

    const VALID: &str = r#"{
        "listen": "127.0.0.1:8100",
        "api_key_env": "ENGINESRV_KEY",
        "engines": [
            {"id": "e1", "model_dir": "m", "tokenizer_dir": "t", "family": "fake"}
        ]
    }"#;

    #[test]
    fn supervised_engines_is_opt_in() {
        let config = load(VALID).expect("valid config");
        assert!(!config.supervised_engines, "absent means false");
        let mut value: serde_json::Value = serde_json::from_str(VALID).unwrap();
        value["supervised_engines"] = serde_json::json!(true);
        let config = load(&value.to_string()).expect("valid config");
        assert!(config.supervised_engines);
        value["supervised_engines"] = serde_json::json!("yes");
        assert!(message(load(&value.to_string())).contains("expected a boolean"));
    }

    #[test]
    fn a_flint_object_is_an_unknown_key() {
        let mut value: serde_json::Value = serde_json::from_str(VALID).unwrap();
        value["engines"][0]["family"] = serde_json::json!("flint");
        value["engines"][0]["flint"] = serde_json::json!({"context_limit": 128});
        assert!(message(load(&value.to_string())).contains("unknown field `flint`"));
    }

    #[test]
    fn replay_flags_are_typed_optional_bools_per_engine() {
        let config = load(VALID).expect("valid");
        assert_eq!(config.engines[0].think_replay, None, "absent by default");
        assert_eq!(config.engines[0].notice_toolwrap, None, "absent by default");
        let off = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "think_replay": false, "notice_toolwrap": false"#,
        );
        let config = load(&off).expect("valid");
        assert_eq!(config.engines[0].think_replay, Some(false));
        assert_eq!(config.engines[0].notice_toolwrap, Some(false));
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "think_replay": "yes""#,
        );
        assert!(
            message(load(&text)).contains("expected a boolean"),
            "a string is a startup error: {}",
            message(load(&text))
        );
        let numeric = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "think_replay": 1"#,
        );
        assert!(
            message(load(&numeric)).contains("expected a boolean"),
            "a number is a startup error: {}",
            message(load(&numeric))
        );
        let null = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "think_replay": null, "notice_toolwrap": null"#,
        );
        let config = load(&null).expect("null parses as the absent default");
        assert_eq!(config.engines[0].think_replay, None);
        assert_eq!(config.engines[0].notice_toolwrap, None);
        for field in ["think_replay", "notice_toolwrap"] {
            let enable = VALID.replace(
                r#""family": "fake""#,
                format!(r#""family": "fake", "{field}": true"#).as_str(),
            );
            assert!(
                message(load(&enable)).contains(&format!("{field} can only opt out")),
                "{field}: true is a startup error: {}",
                message(load(&enable))
            );
        }
    }

    #[test]
    fn a_valid_file_loads_with_the_defaults() {
        let config = load(VALID).expect("valid");
        assert_eq!(config.listen_address().expect("address").port(), 8100);
        assert_eq!(config.engines[0].model_name(), "fake");
        assert_eq!(config.engines[0].context_limit, None);
        assert!(config.engines[0].fake.is_none());
    }

    #[test]
    fn web_dir_is_absent_by_default_and_reads_a_path() {
        assert_eq!(load(VALID).expect("valid").web_dir, None, "the default");
        let with = VALID.replace(r#""listen""#, r#""web_dir": "web/dist", "listen""#);
        assert_eq!(
            load(&with).expect("valid").web_dir.as_deref(),
            Some(Path::new("web/dist"))
        );
        let empty = VALID.replace(r#""listen""#, r#""web_dir": "", "listen""#);
        assert!(
            message(load(&empty)).contains("web_dir must not be empty"),
            "an empty web_dir is refused"
        );
    }

    #[test]
    fn prefix_reuse_defaults_to_unset_and_reads_a_boolean() {
        assert_eq!(
            load(VALID).expect("valid").prefix_reuse,
            None,
            "the default"
        );
        let on = VALID.replace(r#""listen""#, r#""prefix_reuse": true, "listen""#);
        assert_eq!(load(&on).expect("valid").prefix_reuse, Some(true), "true");
        let off = VALID.replace(r#""listen""#, r#""prefix_reuse": false, "listen""#);
        assert_eq!(
            load(&off).expect("valid").prefix_reuse,
            Some(false),
            "false"
        );
        // null reads as unset: the same resolution as an omitted key.
        let null = VALID.replace(r#""listen""#, r#""prefix_reuse": null, "listen""#);
        assert_eq!(load(&null).expect("valid").prefix_reuse, None, "null");
        let text = VALID.replace(r#""listen""#, r#""prefix_reuse": "yes", "listen""#);
        assert!(
            message(load(&text)).contains("expected a boolean"),
            "a string"
        );
        let number = VALID.replace(r#""listen""#, r#""prefix_reuse": 1, "listen""#);
        assert!(
            message(load(&number)).contains("expected a boolean"),
            "a number"
        );
    }

    #[test]
    fn prefix_reuse_of_an_engine_is_an_optional_boolean() {
        let key = |value: &str| {
            VALID.replace(
                r#""family": "fake""#,
                &format!(r#""family": "fake", "prefix_reuse": {value}"#),
            )
        };
        let engine = |text: &str| load(text).expect("valid").engines.remove(0);
        assert_eq!(engine(VALID).prefix_reuse, None, "absent by default");
        assert_eq!(engine(&key("false")).prefix_reuse, Some(false));
        assert_eq!(engine(&key("true")).prefix_reuse, Some(true));
        assert_eq!(
            engine(&key("null")).prefix_reuse,
            None,
            "null reads as unset"
        );
        assert!(
            message(load(&key(r#""yes""#))).contains("expected a boolean"),
            "a string"
        );
        assert!(
            message(load(&key("1"))).contains("expected a boolean"),
            "a number"
        );
    }

    #[test]
    fn spell_check_terms_is_an_optional_list_of_word_list_paths_per_engine() {
        let key = |value: &str| {
            VALID.replace(
                r#""family": "fake""#,
                &format!(
                    r#""family": "fake", "spell_check": "/usr/share/hunspell/en_US.dic", "spell_check_terms": {value}"#
                ),
            )
        };
        let engine = |text: &str| load(text).expect("valid").engines.remove(0);
        assert_eq!(
            engine(VALID).spell_check_terms,
            None,
            "absent: the shipped word lists, so the key stays unset"
        );
        assert_eq!(
            engine(&key(
                r#"["dictionaries/inference.dic", "dictionaries/computing.dic"]"#
            ))
            .spell_check_terms,
            Some(vec![
                PathBuf::from("dictionaries/inference.dic"),
                PathBuf::from("dictionaries/computing.dic")
            ])
        );
        assert_eq!(
            engine(&key("[]")).spell_check_terms,
            Some(Vec::new()),
            "an explicit empty list layers nothing"
        );
        assert!(
            message(load(&key(r#""inference.dic""#))).contains("expected a sequence"),
            "a string is not a list: {}",
            message(load(&key(r#""inference.dic""#)))
        );
        assert!(
            message(load(&key(r#"[""]"#))).contains("spell_check_terms[0] must not be empty"),
            "an empty path is refused"
        );
        let without_dictionary = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "spell_check_terms": ["inference.dic"]"#,
        );
        assert!(
            message(load(&without_dictionary))
                .contains("spell_check_terms names word lists but spell_check names no dictionary"),
            "word lists need a dictionary: {}",
            message(load(&without_dictionary))
        );
    }

    #[test]
    fn spell_check_is_an_optional_dictionary_path_per_engine() {
        let key = |value: &str| {
            VALID.replace(
                r#""family": "fake""#,
                &format!(r#""family": "fake", "spell_check": {value}"#),
            )
        };
        let engine = |text: &str| load(text).expect("valid").engines.remove(0);
        assert_eq!(engine(VALID).spell_check, None, "absent by default: off");
        assert_eq!(
            engine(&key(r#""/usr/share/hunspell/en_US.dic""#)).spell_check,
            Some(PathBuf::from("/usr/share/hunspell/en_US.dic"))
        );
        assert_eq!(
            engine(&key("null")).spell_check,
            None,
            "null reads as unset"
        );
        assert!(
            message(load(&key("true"))).contains("path string"),
            "a boolean is not a path"
        );
    }

    #[test]
    fn model_context_limit_and_fake_options_are_read() {
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "model": "demo", "context_limit": 99,
               "fake": {"reply": "Hi.", "token_delay_ms": 5}"#,
        );
        let config = load(&text).expect("valid");
        let engine = &config.engines[0];
        assert_eq!(engine.model_name(), "demo");
        assert_eq!(engine.context_limit, Some(99));
        let options: &FakeOptions = engine.fake.as_ref().expect("options");
        assert_eq!(options.reply.as_deref(), Some("Hi."));
        assert_eq!(options.token_delay_ms, 5);
    }

    #[test]
    fn a_missing_file_names_the_path() {
        let error = Config::from_file(Path::new("/nonexistent/fifisrv.json")).expect_err("error");
        assert!(
            error.to_string().contains("/nonexistent/fifisrv.json"),
            "{error}"
        );
    }

    #[test]
    fn a_parse_error_unknown_member_or_missing_member_stops_startup() {
        assert!(message(load("{")).contains("cannot parse"));
        let unknown = VALID.replace(r#""listen""#, r#""port": 1, "listen""#);
        assert!(message(load(&unknown)).contains("unknown field `port`"));
        let missing = VALID.replace(r#""api_key_env": "ENGINESRV_KEY","#, "");
        assert!(message(load(&missing)).contains("api_key_env"));
    }

    #[test]
    fn a_listen_value_that_is_not_an_address_is_rejected() {
        let text = VALID.replace("127.0.0.1:8100", "localhost");
        assert!(message(load(&text)).contains("listen localhost"));
    }

    #[test]
    fn a_listen_address_that_is_not_loopback_is_rejected() {
        for address in [
            "0.0.0.0:8100",
            "192.0.2.5:8100",
            "[::]:8100",
            "[2001:db8::1]:8100",
        ] {
            let text = VALID.replace("127.0.0.1:8100", address);
            let error = message(load(&text));
            assert!(
                error.contains(&format!("listen {address}")) && error.contains("loopback"),
                "{error}"
            );
        }
    }

    #[test]
    fn loopback_addresses_of_both_families_are_accepted() {
        for address in ["127.0.0.1:8100", "[::1]:8100"] {
            let text = VALID.replace("127.0.0.1:8100", address);
            let config = load(&text).expect(address);
            assert_eq!(config.listen_address().expect("address").port(), 8100);
        }
    }

    #[test]
    fn port_8788_is_refused_on_every_loopback_address() {
        for address in ["127.0.0.1:8788", "[::1]:8788"] {
            let text = VALID.replace("127.0.0.1:8100", address);
            let error = message(load(&text));
            assert!(
                error.contains(&format!("listen {address}")) && error.contains("8788"),
                "{error}"
            );
        }
    }

    #[test]
    fn a_context_limit_of_zero_is_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "context_limit": 0"#,
        );
        assert!(message(load(&text)).contains("engines[0].context_limit"));
    }

    #[test]
    fn context_limit_and_fake_options_on_another_family_are_rejected() {
        for member in [r#""context_limit": 99"#, r#""fake": {}"#] {
            let text = VALID.replace(
                r#""family": "fake""#,
                &format!(r#""family": "flash-next", {member}"#),
            );
            let error = message(load(&text));
            assert!(
                error.contains("engines[0]") && error.contains("only the fake family"),
                "{error}"
            );
        }
    }

    #[test]
    fn an_empty_model_name_is_rejected() {
        let text = VALID.replace(r#""family": "fake""#, r#""family": "fake", "model": """#);
        assert!(message(load(&text)).contains("engines[0].model must not be empty"));
    }

    #[test]
    fn empty_engine_lists_empty_ids_and_repeated_ids_are_rejected() {
        let none = r#"{"listen": "127.0.0.1:1", "api_key_env": "K", "engines": []}"#;
        assert!(message(load(none)).contains("at least one engine"));
        let empty_id = VALID.replace(r#""id": "e1""#, r#""id": """#);
        assert!(message(load(&empty_id)).contains("engines[0].id"));
        let entry = r#"{"id": "e1", "model_dir": "m", "tokenizer_dir": "t", "family": "fake"}"#;
        let twice = VALID.replace(entry, &format!("{entry}, {entry}"));
        assert!(message(load(&twice)).contains("e1 is used twice"));
    }

    #[test]
    fn an_empty_model_directory_is_rejected() {
        let text = VALID.replace(r#""model_dir": "m""#, r#""model_dir": """#);
        assert!(message(load(&text)).contains("engines[0].model_dir"));
    }

    #[test]
    fn a_sensenova_entry_accepts_only_its_embedded_tokenizer_and_no_options() {
        let text = VALID
            .replace(r#""family": "fake""#, r#""family": "sensenova""#)
            .replace(r#""tokenizer_dir": "t""#, r#""tokenizer_dir": "m""#);
        assert_eq!(
            load(&text).expect("valid").engines[0].model_name(),
            "sensenova"
        );
        let external = text.replace(r#""tokenizer_dir": "m""#, r#""tokenizer_dir": "t""#);
        assert!(message(load(&external)).contains("embedded GGUF tokenizer"));
        let with_ctx = text.replace(
            r#""family": "sensenova""#,
            r#""family": "sensenova", "context_limit": 2048"#,
        );
        assert_eq!(
            load(&with_ctx)
                .expect("sensenova takes context_limit")
                .engines[0]
                .context_limit,
            Some(2048)
        );
        let with_kv = text.replace(
            r#""family": "sensenova""#,
            r#""family": "sensenova", "kv_cache": {}"#,
        );
        assert!(
            load(&with_kv).expect("sensenova takes kv_cache").engines[0]
                .kv_cache_options()
                .is_some_and(|(kv, family)| kv.is_some() && family == "sensenova")
        );
        for (member, refusal) in [
            (r#""kv_cache": { "quota_bytes": 1 }"#, "quota_bytes"),
            (r#""qwen36": {}"#, "sets qwen36"),
        ] {
            let with_option = text.replace(
                r#""family": "sensenova""#,
                &format!(r#""family": "sensenova", {member}"#),
            );
            assert!(message(load(&with_option)).contains(refusal), "{member}");
        }
    }

    #[test]
    fn a_nemochonk_entry_requires_the_official_tekken_asset_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model_dir = dir.path().join("model");
        std::fs::create_dir(&model_dir).expect("mkdir model");
        let file = model_dir.join("model.gguf");
        std::fs::write(
            &file,
            crate::tokenizer::gguf::tests::tiny_gguf("nemochonk", "gpt2", "tekken-num3"),
        )
        .expect("write gguf");
        let config = |tokenizer_dir: Option<PathBuf>| {
            let mut engine = serde_json::json!({
                "id": "nemochonk",
                "family": "nemochonk",
                "model_dir": file.clone(),
            });
            if let Some(tokenizer_dir) = tokenizer_dir {
                engine["tokenizer_dir"] = serde_json::json!(tokenizer_dir);
            }
            serde_json::json!({
                "listen": "127.0.0.1:8100",
                "api_key_env": "ENGINESRV_KEY",
                "engines": [engine],
            })
            .to_string()
        };
        let missing = message(load(&config(None)));
        assert!(missing.contains("official Tekken v15 asset"), "{missing}");
        assert!(missing.contains("tekken.json"), "{missing}");
        assert!(missing.contains("compatibility metadata only"), "{missing}");
        std::fs::write(model_dir.join("tekken.json"), "{}").expect("write asset");
        let parsed = load(&config(None)).expect("model directory holds tekken.json");
        assert_eq!(parsed.engines[0].tokenizer_dir, model_dir);
        let external = tempfile::tempdir().expect("external tokenizer dir");
        std::fs::write(external.path().join("tekken.json"), "{}").expect("write asset");
        let parsed =
            load(&config(Some(external.path().to_path_buf()))).expect("explicit tokenizer dir");
        assert_eq!(parsed.engines[0].tokenizer_dir, external.path());
        let wrong_file = dir.path().join("other.gguf");
        let error = message(load(&config(Some(wrong_file))));
        assert!(
            error.contains("requires the official Tekken v15 asset"),
            "{error}"
        );
    }

    #[test]
    fn an_unsupported_family_names_the_family() {
        let text = VALID.replace(r#""family": "fake""#, r#""family": "flash-next""#);
        let error = message(load(&text));
        assert!(
            error.contains("flash-next") && error.contains("does not support"),
            "{error}"
        );
    }

    const FLASH: &str = r#""family": "qwen3_8_flash_next""#;

    #[test]
    fn a_qwen_entry_takes_the_family_of_the_model_its_directory_holds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = |extra: &str| {
            VALID
                .replace(
                    r#""family": "fake""#,
                    &format!(r#""family": "qwen"{extra}"#),
                )
                .replace(
                    r#""model_dir": "m""#,
                    &format!(r#""model_dir": "{}""#, dir.path().display()),
                )
        };
        let refused = message(load(&text("")));
        assert!(
            refused.contains("engines[0]")
                && refused.contains("family qwen")
                && refused.contains("names no model"),
            "{refused}"
        );

        std::fs::write(
            dir.path().join("config.json"),
            include_str!("../../tests/fixtures/qwen4_35b_a3b_config.json"),
        )
        .expect("config");
        let config = load(&text("")).expect("identified");
        assert_eq!(config.engines[0].family, "qwen3_8_flash_next");
        // The option gates read the resolved family: a Qwen4 directory takes the next shape,
        // which reads no `qwen36` block.
        let gate = message(load(&text(r#", "qwen36": {}"#)));
        assert!(
            gate.contains("sets qwen36, which only the qwen3_6_35b_a3b family"),
            "{gate}"
        );

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5_moe"}"#,
        )
        .expect("config");
        assert_eq!(
            load(&text("")).expect("identified").engines[0].family,
            "qwen3_6_35b_a3b"
        );
        let gate = message(load(&text(r#", "flash_next": {}"#)));
        assert!(
            gate.contains("sets flash_next, which only the qwen3_8_flash_next family"),
            "{gate}"
        );
    }

    #[test]
    fn a_flash_next_entry_reads_its_object_and_names_the_model_after_the_family() {
        let text = VALID.replace(
            r#""family": "fake""#,
            &format!(
                r#"{FLASH}, "flash_next": {{"manifest": "/m.json", "cache_limit_bytes": 1024, "prefill_chunk": 4}}"#
            ),
        );
        let config = load(&text).expect("valid");
        let engine = &config.engines[0];
        assert_eq!(engine.model_name(), "qwen3_8_flash_next");
        let options = engine.flash_next.as_ref().expect("options");
        assert_eq!(options.manifest.as_deref(), Some(Path::new("/m.json")));
        assert_eq!(options.cache_limit_bytes, Some(1024));
        assert_eq!(options.prefill_chunk, Some(4));
        assert_eq!(options.tokenizer_vocab_size, None);
    }

    #[test]
    fn a_flash_next_entry_may_leave_out_the_object() {
        let text = VALID.replace(r#""family": "fake""#, FLASH);
        assert!(load(&text).expect("valid").engines[0].flash_next.is_none());
    }

    #[test]
    fn an_unknown_member_of_the_flash_next_object_is_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            &format!(r#"{FLASH}, "flash_next": {{"context_limit": 9}}"#),
        );
        assert!(message(load(&text)).contains("unknown field `context_limit`"));
    }

    #[test]
    fn the_flash_next_object_on_another_family_is_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "flash_next": {}"#,
        );
        let error = message(load(&text));
        assert!(
            error.contains("engines[0]") && error.contains("only the qwen3_8_flash_next family"),
            "{error}"
        );
    }

    #[test]
    fn context_limit_and_fake_options_on_the_flash_family_are_rejected() {
        for member in [r#""context_limit": 99"#, r#""fake": {}"#] {
            let text = VALID.replace(r#""family": "fake""#, &format!("{FLASH}, {member}"));
            let error = message(load(&text));
            assert!(
                error.contains("engines[0]") && error.contains("only the fake family"),
                "{error}"
            );
        }
    }

    const Q36: &str = r#""family": "qwen3_6_35b_a3b""#;

    #[test]
    fn a_dense_entry_accepts_the_shared_qwen36_options() {
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "qwen3_8_27b_dense", "qwen36": {
                "cache_limit_bytes": 1024, "session_cap_bytes": 9283698688
            }"#,
        );
        let config = load(&text).expect("dense family");
        assert_eq!(config.engines[0].model_name(), "qwen3_8_27b_dense");
        assert_eq!(
            config.engines[0].qwen36.as_ref().unwrap().session_cap_bytes,
            Some(9_283_698_688)
        );
    }

    #[test]
    fn a_q36_entry_reads_its_object_and_names_the_model_after_the_family() {
        let text = VALID.replace(
            r#""family": "fake""#,
            &format!(
                r#"{Q36}, "qwen36": {{"cache_limit_bytes": 1024, "context_limit": 4096, "session_cap_bytes": 99, "prefill_chunk": 4}}"#
            ),
        );
        let config = load(&text).expect("valid");
        let engine = &config.engines[0];
        assert_eq!(engine.model_name(), "qwen3_6_35b_a3b");
        let options = engine.qwen36.as_ref().expect("options");
        assert_eq!(options.cache_limit_bytes, Some(1024));
        assert_eq!(options.context_limit, Some(4096));
        assert_eq!(options.session_cap_bytes, Some(99));
        assert_eq!(options.prefill_chunk, Some(4));
        assert!(engine.flash_next.is_none());
    }

    #[test]
    fn a_q36_entry_may_leave_out_the_object() {
        let text = VALID.replace(r#""family": "fake""#, Q36);
        assert!(load(&text).expect("valid").engines[0].qwen36.is_none());
    }

    #[test]
    fn an_unknown_member_of_the_qwen36_object_is_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            &format!(r#"{Q36}, "qwen36": {{"manifest": "/m.json"}}"#),
        );
        assert!(message(load(&text)).contains("unknown field `manifest`"));
    }

    #[test]
    fn the_qwen36_object_on_another_family_is_rejected() {
        for family in [r#""family": "fake""#, FLASH] {
            let text = VALID.replace(
                r#""family": "fake""#,
                &format!(r#"{family}, "qwen36": {{}}"#),
            );
            let error = message(load(&text));
            assert!(
                error.contains("engines[0]") && error.contains("only the qwen3_6_35b_a3b family"),
                "{error}"
            );
        }
    }

    #[test]
    fn the_flash_next_object_on_the_q36_family_is_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            &format!(r#"{Q36}, "flash_next": {{}}"#),
        );
        let error = message(load(&text));
        assert!(
            error.contains("only the qwen3_8_flash_next family"),
            "{error}"
        );
    }

    #[test]
    fn context_limit_and_fake_options_at_the_top_of_a_q36_entry_are_rejected() {
        for member in [r#""context_limit": 99"#, r#""fake": {}"#] {
            let text = VALID.replace(r#""family": "fake""#, &format!("{Q36}, {member}"));
            let error = message(load(&text));
            assert!(
                error.contains("engines[0]") && error.contains("only the fake family"),
                "{error}"
            );
        }
    }

    #[test]
    fn an_empty_key_variable_name_is_rejected() {
        let text = VALID.replace("ENGINESRV_KEY", "");
        assert!(message(load(&text)).contains("api_key_env"));
    }

    #[test]
    fn the_api_key_comes_from_the_variable_that_the_file_names() {
        let config = load(VALID).expect("valid");
        let key = config.api_key(|name| (name == "ENGINESRV_KEY").then(|| "sk-secret".to_string()));
        assert_eq!(key, Ok("sk-secret".to_string()));
    }

    #[test]
    fn a_missing_or_empty_key_stops_startup_and_the_error_names_only_the_variable() {
        let config = load(VALID).expect("valid");
        let missing = config.api_key(|_| None).expect_err("missing");
        assert!(missing.to_string().contains("ENGINESRV_KEY"), "{missing}");
        let empty = config.api_key(|_| Some(String::new())).expect_err("empty");
        assert!(empty.to_string().contains("ENGINESRV_KEY"), "{empty}");
        let other = config.api_key(|name| (name == "OTHER").then(|| "sk-secret".to_string()));
        assert!(
            other.is_err(),
            "a different variable must not satisfy the file"
        );
    }

    #[test]
    fn the_command_line_takes_exactly_config_and_a_path() {
        let args = |items: &[&str]| {
            items
                .iter()
                .map(|item| (*item).to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            config_path(&args(&["--config", "a.json"])),
            Ok(PathBuf::from("a.json"))
        );
        for bad in [
            args(&[]),
            args(&["--config"]),
            args(&["a.json"]),
            args(&["--config", "a", "b"]),
            args(&["--conf", "a"]),
        ] {
            let error = config_path(&bad).expect_err("usage error");
            // The printed line is `fifisrv: {error}`, so the message itself carries no prefix.
            let text = error.to_string();
            assert!(!text.starts_with("fifisrv:"), "{text}");
            assert!(text.contains("fifisrv --help"), "{text}");
            assert!(text.contains("fifisrv"), "{text}");
        }
        // Each refusal names its own problem, not one generic usage line.
        let refusal = |items: &[&str]| config_path(&args(items)).expect_err("refused").0;
        assert!(refusal(&["--config"]).contains("--config needs a path"));
        assert!(
            refusal(&["--config", "a", "b"]).contains("unknown argument \"b\" beside --config")
        );
        assert!(refusal(&["--conf", "a"]).contains("unknown argument \"--conf\""));
        assert!(refusal(&["a.json"]).contains("unknown command \"a.json\""));
        assert!(refusal(&[]).contains("no command given"));
    }

    const NEMOTRON: &str = r#""family": "nemotron35""#;

    #[test]
    fn a_nemotron_entry_reads_its_options_object() {
        let text = VALID.replace(
            r#""family": "fake""#,
            &format!(
                r#"{NEMOTRON}, "nemotron": {{"backend": "cpu_reference", "context_limit": 64, "cache_entries": 1, "prefill_chunk": 2}}"#
            ),
        );
        let config = load(&text).expect("valid");
        let engine = &config.engines[0];
        assert_eq!(engine.model_name(), "nemotron35");
        assert!(engine.nemotron.is_some(), "options");
    }

    #[test]
    fn nemotron_options_on_another_family_are_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "flash-next", "nemotron": {"backend": "cpu_reference", "context_limit": 64, "cache_entries": 1, "prefill_chunk": 2}"#,
        );
        let text = message(load(&text));
        assert!(text.contains("engines[0]"), "{text}");
        assert!(text.contains("only the nemotron35 family"), "{text}");
    }

    fn gemma4_entry(options: &str) -> String {
        VALID.replace(
            r#""family": "fake""#,
            &format!(r#""family": "gemma4", "gemma4": {options}"#),
        )
    }

    #[test]
    fn one_kv_cache_key_at_the_engine_reaches_the_family_that_keeps_a_cache() {
        let at_engine = |family: &str, extra: &str| {
            VALID.replace(
                r#""family": "fake""#,
                &format!(
                    r#""family": "{family}", "kv_cache": {{"dir": "/c", "quota_bytes": 2147483648}}{extra}"#
                ),
            )
        };
        let want = crate::family::kv_disk::KvCacheOptions {
            dir: Some("/c".into()),
            quota_bytes: Some(2_147_483_648),
            enabled: None,
        };
        let q36 = load(&at_engine("qwen3_6_35b_a3b", "")).expect("valid");
        assert_eq!(
            q36.engines[0]
                .qwen36
                .as_ref()
                .and_then(|o| o.kv_cache.as_ref()),
            Some(&want)
        );
        assert!(
            q36.engines[0].kv_cache.is_none(),
            "the key moved into the family"
        );
        let bolt = load(&at_engine("gemma4", "")).expect("valid");
        assert_eq!(
            bolt.engines[0]
                .gemma4
                .as_ref()
                .and_then(|o| o.kv_cache.as_ref()),
            Some(&want)
        );
        // The key at the engine and the same key in the family object is a conflict, not a merge.
        let both = at_engine("gemma4", r#", "gemma4": {"kv_cache": {"dir": "/d"}}"#);
        assert!(message(load(&both)).contains("set it once"));
        // A family without an on-disk cache refuses it with its name.
        let fake = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "kv_cache": {"dir": "/c"}"#,
        );
        assert!(message(load(&fake)).contains("does not keep an on-disk prefix cache"));
        // Flint accepts on-disk `kv_cache` for GGUF `StepDiskTier` checkpoints and `context_limit`.
        let flint = VALID.replace(
            r#""family": "fake""#,
            r#""family": "flint", "context_limit": 32768, "kv_cache": {"dir": "/c"}"#,
        );
        let flint_cfg = load(&flint).expect("flint accepts context_limit and kv_cache");
        assert_eq!(flint_cfg.engines[0].context_limit, Some(32_768));
        // Flash-Next accepts on-disk `kv_cache` for GGUF CUDA persistence and maps to `flash_next`.
        let flash_cfg =
            load(&at_engine("qwen3_8_flash_next", "")).expect("flash_next accepts kv_cache");
        assert_eq!(
            flash_cfg.engines[0].kv_cache_options(),
            Some((Some(&want), "flash_next"))
        );
        // SenseNova accepts on-disk `kv_cache` for CUDA pooled `StepDiskTier` (`FIFI_SENSENOVA_CUDA=1`).
        let sensenova = VALID
            .replace(r#""tokenizer_dir": "t""#, r#""tokenizer_dir": "m""#)
            .replace(
                r#""family": "fake""#,
                r#""family": "sensenova", "kv_cache": {"dir": "/c"}"#,
            );
        assert!(
            load(&sensenova)
                .expect("sensenova accepts kv_cache")
                .engines[0]
                .kv_cache_options()
                .is_some_and(|(kv, family)| kv.is_some() && family == "sensenova")
        );
        // Nemotron 3.5 accepts `kv_cache` for shared `step-state-v2` persistence.
        let nemotron = VALID.replace(
            r#""family": "fake""#,
            r#""family": "nemotron35", "nemotron": {"backend": "cpu_reference", "context_limit": 64, "prefill_chunk": 1}, "kv_cache": {"dir": "/c"}"#,
        );
        assert!(
            load(&nemotron).expect("nemotron accepts kv_cache").engines[0]
                .kv_cache_options()
                .is_some_and(|(kv, family)| kv.is_some() && family == "nemotron35")
        );
    }

    #[test]
    fn a_gemma4_entry_reads_a_session_count_or_auto() {
        use crate::family::gemma::gemma4::Gemma4Options;
        let seqs = |options: &str| {
            let config = load(&gemma4_entry(options)).expect("valid");
            config.engines[0]
                .gemma4
                .as_ref()
                .map(Gemma4Options::seqs)
                .expect("options")
        };
        assert_eq!(format!("{:?}", seqs(r#"{"max_seqs": 4}"#)), "Count(4)");
        assert_eq!(format!("{:?}", seqs(r#"{"max_seqs": "auto"}"#)), "Auto");
        assert_eq!(format!("{:?}", seqs("{}")), "Auto");
        assert_eq!(format!("{:?}", seqs(r#"{"max_seqs": 1}"#)), "Count(1)");
        assert_eq!(format!("{:?}", seqs(r#"{"max_seqs": 9}"#)), "Count(9)");
        assert_eq!(format!("{:?}", seqs(r#"{"max_seqs": 16}"#)), "Count(16)");
    }

    #[test]
    fn a_gemma4_session_count_below_one_is_rejected() {
        for bad in [
            r#"{"max_seqs": 0}"#,
            r#"{"max_seqs": -1}"#,
            r#"{"max_seqs": 2.5}"#,
            r#"{"max_seqs": "many"}"#,
            r#"{"max_seqs": true}"#,
        ] {
            let text = message(load(&gemma4_entry(bad)));
            assert!(text.contains("accepts 1 or more"), "{bad}: {text}");
        }
        let text = message(load(&gemma4_entry(r#"{"max_seqs": 2, "extra": 1}"#)));
        assert!(text.contains("extra"), "{text}");
    }

    #[test]
    fn a_gemma4_prompt_share_reads_a_row_count_and_refuses_the_rest() {
        use crate::family::gemma::gemma4::Gemma4Options;
        let config = load(&gemma4_entry(r#"{"max_seqs": 4, "prompt_rows": 32}"#)).expect("valid");
        let options = config.engines[0].gemma4.as_ref().expect("options");
        assert_eq!(Gemma4Options::prompt_rows(options), Some(32));
        let config = load(&gemma4_entry("{}")).expect("valid");
        let options = config.engines[0].gemma4.as_ref().expect("options");
        assert_eq!(Gemma4Options::prompt_rows(options), None);
        for bad in [r#"{"prompt_rows": 0}"#, r#"{"prompt_rows": 7}"#] {
            let text = message(load(&gemma4_entry(bad)));
            assert!(
                text.contains("below one planned piece of 8 rows"),
                "{bad}: {text}"
            );
        }
        for bad in [
            r#"{"prompt_rows": 5000}"#,
            r#"{"prompt_rows": -3}"#,
            r#"{"prompt_rows": 9.5}"#,
        ] {
            let text = message(load(&gemma4_entry(bad)));
            assert!(text.contains("prompt_rows"), "{bad}: {text}");
        }
        let config = load(&gemma4_entry(r#"{"prompt_rows": 8}"#)).expect("one piece is allowed");
        let options = config.engines[0].gemma4.as_ref().expect("options");
        assert_eq!(Gemma4Options::prompt_rows(options), Some(8));
    }

    #[test]
    fn gemma4_options_on_another_family_are_rejected() {
        let text = VALID.replace(
            r#""family": "fake""#,
            r#""family": "flash-next", "gemma4": {"max_seqs": 2}"#,
        );
        let text = message(load(&text));
        assert!(text.contains("engines[0]"), "{text}");
        assert!(text.contains("only the gemma4 family"), "{text}");
    }

    #[test]
    fn raon1_takes_a_context_limit_and_no_other_family_options() {
        let raon = VALID.replace(
            r#""family": "fake""#,
            r#""family": "raon1", "context_limit": 8192"#,
        );
        let config = load(&raon).expect("raon1 with a context limit");
        assert_eq!(config.engines[0].context_limit, Some(8192));
        let bare = VALID.replace(r#""family": "fake""#, r#""family": "raon1""#);
        assert!(load(&bare).is_ok(), "raon1 needs no options");
        let with_options =
            VALID.replace(r#""family": "fake""#, r#""family": "raon1", "qwen36": {}"#);
        let text = message(load(&with_options));
        assert!(text.contains("only the qwen3_6_35b_a3b family"), "{text}");
    }

    #[test]
    fn tenant_keys_env_is_optional_validated_and_resolved_from_env() {
        let bare = load(VALID).expect("valid");
        assert!(bare.tenant_keys_env.is_empty());
        assert_eq!(bare.tenant_keys(|_| None), Ok(Vec::new()));

        let with_tenants = VALID.replace(
            r#""api_key_env": "ENGINESRV_KEY","#,
            r#""api_key_env": "ENGINESRV_KEY", "tenant_keys_env": {"alpha": "KEY_A", "beta": "KEY_B"},"#,
        );
        let config = load(&with_tenants).expect("valid tenants");
        let resolved = config
            .tenant_keys(|name| match name {
                "KEY_A" => Some("secret-a".to_string()),
                "KEY_B" => Some("secret-b".to_string()),
                _ => None,
            })
            .expect("resolve");
        assert_eq!(
            resolved,
            vec![
                ("alpha".to_string(), "secret-a".to_string()),
                ("beta".to_string(), "secret-b".to_string()),
            ]
        );
        let missing = config.tenant_keys(|_| None).expect_err("missing env");
        assert!(missing.to_string().contains("KEY_A"), "{missing}");

        let reserved = VALID.replace(
            r#""api_key_env": "ENGINESRV_KEY","#,
            r#""api_key_env": "ENGINESRV_KEY", "tenant_keys_env": {"default": "KEY_D"},"#,
        );
        assert!(message(load(&reserved)).contains("reserved"));

        let empty_var = VALID.replace(
            r#""api_key_env": "ENGINESRV_KEY","#,
            r#""api_key_env": "ENGINESRV_KEY", "tenant_keys_env": {"alpha": ""},"#,
        );
        assert!(message(load(&empty_var)).contains("must name a variable"));
    }

    #[test]
    fn preflight_config_passes_for_valid_config_without_device_allocation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model_dir = dir.path().join("model");
        let tok_dir = dir.path().join("tokenizer");
        std::fs::create_dir(&model_dir).expect("mkdir model");
        std::fs::create_dir(&tok_dir).expect("mkdir tokenizer");
        let text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "PRIMARY_KEY",
            "tenant_keys_env": {"team_a": "TEAM_A_KEY"},
            "engines": [{
                "id": "e1",
                "model": "demo-model",
                "family": "fake",
                "model_dir": model_dir,
                "tokenizer_dir": tok_dir,
            }]
        })
        .to_string();
        let path = write(dir.path(), &text);
        let summary = super::preflight_config(&path, |name| match name {
            "PRIMARY_KEY" => Some("secret-primary".to_string()),
            "TEAM_A_KEY" => Some("secret-team-a".to_string()),
            _ => None,
        })
        .expect("preflight must succeed");
        assert_eq!(summary.status, "ok");
        assert_eq!(summary.listen, "127.0.0.1:8100");
        assert_eq!(summary.api_key_env, "PRIMARY_KEY");
        assert_eq!(summary.tenant_count, 1);
        assert_eq!(summary.engines.len(), 1);
        assert_eq!(summary.engines[0].id, "e1");
        assert_eq!(summary.engines[0].model, "demo-model");
        let formatted = summary.format_summary();
        assert!(formatted.contains("127.0.0.1:8100"), "{formatted}");
        assert!(!formatted.contains("secret-primary"), "key must not leak");
        assert!(
            !formatted.contains("secret-team-a"),
            "tenant key must not leak"
        );
    }

    #[test]
    fn preflight_config_reports_invalid_json_unknown_keys_and_all_missing_paths_and_env() {
        let dir = tempfile::tempdir().expect("tempdir");

        // Invalid JSON
        let bad_json = write(dir.path(), "{not json");
        let err = super::preflight_config(&bad_json, |_| Some("k".into())).expect_err("bad json");
        assert!(err.to_string().contains("cannot parse"), "{err}");

        // Unknown key rejected
        let unknown = write(
            dir.path(),
            &VALID.replace(r#""listen""#, r#""extra_flag": true, "listen""#),
        );
        let err = super::preflight_config(&unknown, |_| Some("k".into())).expect_err("unknown key");
        assert!(
            err.to_string().contains("unknown field `extra_flag`"),
            "{err}"
        );

        // Multiple errors collected together: missing primary env, missing tenant env, missing model_dir, missing tokenizer_dir
        let missing_model = dir.path().join("no-such-model");
        let missing_tok = dir.path().join("no-such-tok");
        let multi = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "MISSING_PRIMARY",
            "tenant_keys_env": {"alpha": "MISSING_ALPHA"},
            "engines": [{
                "id": "e1",
                "family": "fake",
                "model_dir": missing_model,
                "tokenizer_dir": missing_tok,
            }]
        })
        .to_string();
        let multi_path = write(dir.path(), &multi);
        let errors = super::preflight_config_errors(&multi_path, |_| None).expect_err("multi fail");
        assert_eq!(errors.len(), 4, "{errors:?}");
        let joined = errors.join("\n");
        assert!(joined.contains("MISSING_PRIMARY"), "{joined}");
        assert!(joined.contains("MISSING_ALPHA"), "{joined}");
        assert!(joined.contains("model_dir"), "{joined}");
        assert!(joined.contains("tokenizer_dir"), "{joined}");
    }

    #[test]
    fn cli_flag_parsing_recognizes_check_config_variants() {
        let args = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert_eq!(
            super::parse_check_config_args(&args(&["--config", "a.json"])),
            Ok(None)
        );
        assert_eq!(
            super::parse_check_config_args(&args(&["--check-config", "--config", "a.json"])),
            Ok(Some(PathBuf::from("a.json")))
        );
        assert_eq!(
            super::parse_check_config_args(&args(&["--config", "a.json", "--check-config"])),
            Ok(Some(PathBuf::from("a.json")))
        );
        assert_eq!(
            super::parse_check_config_args(&args(&["--check-config", "a.json"])),
            Ok(Some(PathBuf::from("a.json")))
        );
        assert_eq!(
            super::parse_check_config_args(&args(&[
                "serve",
                "--config",
                "a.json",
                "--check-config"
            ])),
            Ok(Some(PathBuf::from("a.json")))
        );
        for bad in [
            args(&["--check-config"]),
            args(&["--check-config", "--config"]),
            args(&["--check-config", "--check-config", "a.json"]),
            args(&["--check-config", "--unknown", "a.json"]),
        ] {
            assert!(
                super::parse_check_config_args(&bad).is_err(),
                "expected usage error for {bad:?}"
            );
        }
    }

    #[test]
    fn slo_options_resolve_modes_and_reject_invalid_combinations() {
        use crate::sched::slo::SloMode;

        // Default empty options stay Off.
        let off = super::SloOptions::default()
            .try_to_slo_config()
            .expect("empty slo options");
        assert_eq!(off.mode, SloMode::Off);
        assert!(!off.adaptive_chunk);

        // Backward compatibility: deadlines without explicit mode default to Enforce.
        let legacy = super::SloOptions {
            ttft_ms: Some(2_000.0),
            ..Default::default()
        }
        .try_to_slo_config()
        .expect("legacy enforce");
        assert_eq!(legacy.mode, SloMode::Enforce);
        assert!(legacy.admission_enabled());

        // Adaptive chunking without deadlines defaults to Observe (never 503).
        let adaptive = super::SloOptions {
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
            ..Default::default()
        }
        .try_to_slo_config()
        .expect("adaptive observe");
        assert_eq!(adaptive.mode, SloMode::Observe);
        assert!(adaptive.adaptive_chunk);
        assert!(!adaptive.admission_enabled());

        // Explicit observe with deadlines stays observe.
        let observe = super::SloOptions {
            mode: Some("observe".to_string()),
            ttft_ms: Some(2_000.0),
            tpot_ms: Some(50.0),
            adaptive_chunk: true,
            ..Default::default()
        }
        .try_to_slo_config()
        .expect("explicit observe");
        assert_eq!(observe.mode, SloMode::Observe);
        assert!(!observe.admission_enabled());

        // Explicit auto with contract succeeds and enables dynamic admission.
        let auto_cfg = super::SloOptions {
            mode: Some("auto".to_string()),
            ttft_ms: Some(2_000.0),
            tpot_ms: Some(50.0),
            adaptive_chunk: true,
            ..Default::default()
        }
        .try_to_slo_config()
        .expect("explicit auto with contract");
        assert_eq!(auto_cfg.mode, SloMode::Auto);
        assert!(auto_cfg.admission_enabled());
        assert!(auto_cfg.adaptive_chunk);

        // Invalid combinations are rejected.
        assert!(
            super::SloOptions {
                mode: Some("enforce".to_string()),
                ..Default::default()
            }
            .try_to_slo_config()
            .is_err()
        );
        assert!(
            super::SloOptions {
                mode: Some("auto".to_string()),
                ..Default::default()
            }
            .try_to_slo_config()
            .is_err()
        );
        assert!(
            super::SloOptions {
                mode: Some("off".to_string()),
                adaptive_chunk: true,
                ..Default::default()
            }
            .try_to_slo_config()
            .is_err()
        );
    }

    #[test]
    fn slo_config_returns_the_parser_error_instead_of_disabling() {
        // A caller that skips `Config::check` must still refuse an invalid SLO block: the
        // former silent disable served without the configured admission contract.
        let invalid = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "slo": {"mode": "enforce"}"#,
        );
        let config: Config = serde_json::from_str(&invalid).expect("schema parses");
        let error = config.engines[0]
            .slo_config()
            .expect_err("enforce without a deadline is invalid");
        assert_eq!(
            error,
            "slo.mode='enforce' requires slo.ttft_ms or slo.tpot_ms to be set"
        );
        // The startup gate refuses the same block with the same parser message.
        assert!(message(load(&invalid)).contains(&error));

        // Omitted slo stays disabled; a valid block resolves unchanged.
        let omitted: Config = serde_json::from_str(VALID).expect("valid");
        assert_eq!(
            omitted.engines[0].slo_config().expect("omitted slo"),
            crate::sched::slo::SloConfig::disabled()
        );
        let valid = VALID.replace(
            r#""family": "fake""#,
            r#""family": "fake", "slo": {"mode": "observe", "ttft_ms": 2000.0}"#,
        );
        let config: Config = serde_json::from_str(&valid).expect("schema parses");
        let slo = config.engines[0].slo_config().expect("valid slo");
        assert_eq!(slo.mode, crate::sched::slo::SloMode::Observe);
        assert_eq!(slo.ttft_slo_ms, Some(2_000.0));
    }

    /// The `Option<…Options>` fields of `EngineConfig`, pinned so a new family option cannot
    /// slip past the refusal coverage below. Update procedure: add the field here and to
    /// `FAMILY_OPTION_REFUSALS` with a family that does not own it and the gate's refusal, or
    /// record it as cross-family like `slo` (every starter reads it through `slo_config`).
    const ENGINE_OPTIONS_FIELDS: &[&str] = &[
        "fake",
        "flash_next",
        "qwen36",
        "nemotron",
        "gemma4",
        "kv_cache",
        "slo",
    ];

    /// Family-owned options (and the scalar `context_limit`, under the same ownership rule):
    /// the option's value, a family that does not own it, and the gate's refusal text.
    const FAMILY_OPTION_REFUSALS: &[(&str, &str, &str, &str)] = &[
        (
            "fake",
            "{}",
            "qwen3_8_flash_next",
            "sets fake, which only the fake family takes",
        ),
        (
            "context_limit",
            "2048",
            "qwen3_8_flash_next",
            "sets context_limit, which only the",
        ),
        (
            "flash_next",
            "{}",
            "fake",
            "sets flash_next, which only the qwen3_8_flash_next family takes",
        ),
        ("qwen36", "{}", "fake", "sets qwen36, which only the"),
        (
            "gemma4",
            "{}",
            "fake",
            "sets gemma4, which only the gemma4 family takes",
        ),
        (
            "nemotron",
            r#"{"backend": "cpu_reference", "context_limit": 2048, "prefill_chunk": 4}"#,
            "fake",
            "sets nemotron, which only the nemotron35 family takes",
        ),
        (
            "kv_cache",
            "{}",
            "fake",
            "the fake family does not keep an on-disk prefix cache",
        ),
    ];

    /// The `Option<…Options>` field names of `EngineConfig`, scanned from this file's source
    /// (test-only; no production enumeration exists) so the pinned list cannot drift silently.
    fn engine_config_options_fields() -> Vec<String> {
        let source = include_str!("config.rs");
        let open = "struct EngineConfig {";
        let start = source.find(open).expect("EngineConfig declaration") + open.len();
        let mut depth = 1;
        let mut end = start;
        for (offset, ch) in source[start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = start + offset;
                        break;
                    }
                }
                _ => {}
            }
        }
        // TODO(wfix-q3): this scan and the refusal table are linked by hand; match over a
        // whitespace-normalized body and assert the pinned list against the table.
        let mut names = Vec::new();
        for line in source[start..end].lines() {
            let Some(rest) = line.trim().strip_prefix("pub(crate) ") else {
                continue;
            };
            let Some((name, ty)) = rest.split_once(':') else {
                continue;
            };
            let ty = ty.trim().trim_end_matches(',');
            let Some(inner) = ty.strip_prefix("Option<").and_then(|t| t.strip_suffix('>')) else {
                continue;
            };
            if inner
                .rsplit_once("::")
                .map_or(inner, |(_, last)| last)
                .ends_with("Options")
            {
                names.push(name.trim().to_string());
            }
        }
        names
    }

    #[test]
    fn every_family_option_is_refused_for_a_foreign_family() {
        let mut found = engine_config_options_fields();
        found.sort();
        let mut pinned: Vec<String> = ENGINE_OPTIONS_FIELDS
            .iter()
            .map(|s| s.to_string())
            .collect();
        pinned.sort();
        assert_eq!(
            found, pinned,
            "EngineConfig's Option<…Options> fields changed: update ENGINE_OPTIONS_FIELDS and \
             FAMILY_OPTION_REFUSALS (see the update procedure on ENGINE_OPTIONS_FIELDS)"
        );

        for (field, value, foreign, refusal) in FAMILY_OPTION_REFUSALS {
            let text = VALID.replace(
                r#""family": "fake""#,
                &format!(r#""family": "{foreign}", "{field}": {value}"#),
            );
            let error = message(load(&text));
            assert!(error.contains(refusal), "{field} on {foreign}: {error}");
        }

        // `slo` is cross-family: every starter reads it through `slo_config`, so no family
        // owns it exclusively and no ownership refusal exists. The gate validates its content
        // for every family instead; pin that on two representative families.
        for family in ["fake", "qwen3_8_flash_next"] {
            let valid = VALID.replace(
                r#""family": "fake""#,
                &format!(
                    r#""family": "{family}", "slo": {{"mode": "observe", "ttft_ms": 2000.0}}"#
                ),
            );
            assert!(load(&valid).is_ok(), "valid slo on {family}");
            let invalid = VALID.replace(
                r#""family": "fake""#,
                &format!(r#""family": "{family}", "slo": {{"mode": "enforce"}}"#),
            );
            assert!(
                message(load(&invalid))
                    .contains("slo.mode='enforce' requires slo.ttft_ms or slo.tpot_ms"),
                "invalid slo on {family}"
            );
        }
    }

    #[test]
    fn omitted_tokenizer_dir_resolves_for_embedded_gguf_and_refuses_non_gguf() {
        use crate::tokenizer::gguf::tests::{gguf_file, tiny_gguf};

        let dir = tempfile::tempdir().expect("tempdir");
        let vocab_bytes = tiny_gguf("qwen35moe", "gpt2", "qwen2");

        // 1. Lone .gguf file with embedded vocabulary resolves tokenizer_dir to itself.
        let lone = dir.path().join("community-q4.gguf");
        std::fs::write(&lone, &vocab_bytes).expect("write lone gguf");
        let cfg_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "q36",
                "family": "qwen3_6_35b_a3b",
                "model_dir": lone,
            }]
        })
        .to_string();
        let cfg_path = write(dir.path(), &cfg_text);
        let parsed = Config::from_file(&cfg_path).expect("lone gguf without tokenizer_dir");
        assert_eq!(parsed.engines[0].tokenizer_dir, lone);
        let summary = super::preflight_config(&cfg_path, |_| Some("secret".into()))
            .expect("preflight accepts omitted tokenizer_dir on embedded gguf");
        assert_eq!(summary.engines[0].tokenizer_dir, lone);

        // 2. Explicit null resolves identically to omitted.
        let null_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "q36",
                "family": "qwen3_6_35b_a3b",
                "model_dir": lone,
                "tokenizer_dir": serde_json::Value::Null,
            }]
        })
        .to_string();
        let parsed_null = load(&null_text).expect("null tokenizer_dir on embedded gguf");
        assert_eq!(parsed_null.engines[0].tokenizer_dir, lone);

        // 3. Directory holding an embedded-vocab GGUF resolves tokenizer_dir to the directory.
        let gguf_dir = dir.path().join("gguf-dir");
        std::fs::create_dir(&gguf_dir).expect("mkdir gguf_dir");
        std::fs::write(gguf_dir.join("weights.gguf"), &vocab_bytes).expect("write dir gguf");
        let dir_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "bolt",
                "family": "gemma4",
                "model_dir": gguf_dir,
            }]
        })
        .to_string();
        let dir_cfg = write(dir.path(), &dir_text);
        let parsed_dir = Config::from_file(&dir_cfg).expect("gguf dir without tokenizer_dir");
        assert_eq!(parsed_dir.engines[0].tokenizer_dir, gguf_dir);
        let summary_dir = super::preflight_config(&dir_cfg, |_| Some("secret".into()))
            .expect("preflight accepts gguf dir without tokenizer_dir");
        assert_eq!(summary_dir.engines[0].tokenizer_dir, gguf_dir);

        // 4. Split GGUF shard 2 resolves tokenizer_dir to shard 1 (which carries the header).
        let split_dir = dir.path().join("split");
        std::fs::create_dir(&split_dir).expect("mkdir split");
        let shard1 = split_dir.join("model-00001-of-00002.gguf");
        let shard2 = split_dir.join("model-00002-of-00002.gguf");
        std::fs::write(&shard1, &vocab_bytes).expect("write shard1");
        std::fs::write(&shard2, gguf_file(&[])).expect("write shard2");
        let split_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "q36",
                "family": "qwen3_6_35b_a3b",
                "model_dir": shard2,
            }]
        })
        .to_string();
        let parsed_split = load(&split_text).expect("split shard2 resolves to shard1");
        assert_eq!(parsed_split.engines[0].tokenizer_dir, shard1);

        // 5. Explicit empty string "" is always refused, even on a valid embedded GGUF.
        let empty_tok = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "q36",
                "family": "qwen3_6_35b_a3b",
                "model_dir": lone,
                "tokenizer_dir": "",
            }]
        })
        .to_string();
        let empty_err = message(load(&empty_tok));
        assert!(
            empty_err.contains("tokenizer_dir must not be empty"),
            "{empty_err}"
        );

        // 6. A GGUF file on disk with no embedded vocabulary is refused when tokenizer_dir is omitted.
        let bare_gguf = dir.path().join("no-vocab.gguf");
        std::fs::write(&bare_gguf, gguf_file(&[])).expect("write bare gguf");
        let novocab_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "q36",
                "family": "qwen3_6_35b_a3b",
                "model_dir": bare_gguf,
            }]
        })
        .to_string();
        let novocab_err = message(load(&novocab_text));
        assert!(
            novocab_err.contains("no embedded GGUF vocabulary"),
            "{novocab_err}"
        );

        // 7. Fake family and non-GGUF directories still refuse omitted tokenizer_dir.
        let fake_omitted = VALID.replace(r#""tokenizer_dir": "t", "#, "");
        let fake_err = message(load(&fake_omitted));
        assert!(
            fake_err.contains("required for the fake family"),
            "{fake_err}"
        );

        let plain_dir = dir.path().join("safetensors-only");
        std::fs::create_dir(&plain_dir).expect("mkdir plain_dir");
        let plain_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "q36",
                "family": "qwen3_6_35b_a3b",
                "model_dir": plain_dir,
            }]
        })
        .to_string();
        let plain_err = message(load(&plain_text));
        assert!(
            plain_err.contains("required unless model_dir is a .gguf file"),
            "{plain_err}"
        );

        // 8. SenseNova with omitted tokenizer_dir on an embedded GGUF resolves cleanly.
        let sn_text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "engines": [{
                "id": "sn",
                "family": "sensenova",
                "model_dir": lone,
            }]
        })
        .to_string();
        let sn = load(&sn_text).expect("sensenova omitted tokenizer_dir");
        assert_eq!(sn.engines[0].tokenizer_dir, lone);
    }

    #[test]
    fn tenant_namespaces_accepts_non_empty_mappings_and_refuses_empty_keys_or_labels() {
        let mut ok_val: serde_json::Value = serde_json::from_str(VALID).unwrap();
        ok_val["tenant_namespaces"] = serde_json::json!({
            "alpha": "team-shared",
            "gamma": "team-shared"
        });
        let cfg = load(&ok_val.to_string()).expect("valid tenant_namespaces");
        assert_eq!(
            cfg.tenant_namespaces.get("alpha").map(String::as_str),
            Some("team-shared")
        );
        assert_eq!(
            cfg.tenant_namespaces.get("gamma").map(String::as_str),
            Some("team-shared")
        );

        let mut empty_label: serde_json::Value = serde_json::from_str(VALID).unwrap();
        empty_label["tenant_namespaces"] = serde_json::json!({"alpha": ""});
        assert!(message(load(&empty_label.to_string())).contains("tenant_namespaces"));

        let mut empty_tenant: serde_json::Value = serde_json::from_str(VALID).unwrap();
        empty_tenant["tenant_namespaces"] = serde_json::json!({"": "team-shared"});
        assert!(message(load(&empty_tenant.to_string())).contains("tenant_namespaces"));
    }

    #[test]
    fn inkling2_mini_accepts_kv_cache_and_maps_family_subdir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("inkling-kv");
        let text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "prefix_reuse": true,
            "engines": [{
                "id": "inkling",
                "family": "inkling2_mini",
                "model_dir": "m",
                "tokenizer_dir": "t",
                "context_limit": 262144,
                "kv_cache": {
                    "enabled": true,
                    "dir": cache_dir,
                    "quota_bytes": 1_073_741_824u64
                }
            }]
        })
        .to_string();
        let cfg = load(&text).expect("inkling2_mini with kv_cache");
        let engine = &cfg.engines[0];
        let (opts, subdir) = engine
            .kv_cache_options()
            .expect("inkling2_mini kv_cache_options");
        assert_eq!(subdir, "inkling2_mini");
        let opts = opts.expect("kv_cache present");
        assert_eq!(opts.enabled, Some(true));
        assert_eq!(opts.dir.as_deref(), Some(cache_dir.as_path()));
        assert_eq!(opts.quota_bytes, Some(1_073_741_824u64));
    }

    #[test]
    fn mellum2_1_accepts_kv_cache_and_maps_family_subdir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("mellum-kv");
        let text = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "prefix_reuse": true,
            "engines": [{
                "id": "mellum",
                "family": "mellum2_1",
                "model_dir": "m",
                "tokenizer_dir": "t",
                "context_limit": 32768,
                "kv_cache": {
                    "enabled": true,
                    "dir": cache_dir,
                    "quota_bytes": 1_073_741_824u64
                }
            }]
        })
        .to_string();
        let cfg = load(&text).expect("mellum2_1 with kv_cache");
        let engine = &cfg.engines[0];
        let (opts, subdir) = engine
            .kv_cache_options()
            .expect("mellum2_1 kv_cache_options");
        assert_eq!(subdir, "mellum2_1");
        let opts = opts.expect("kv_cache present");
        assert_eq!(opts.enabled, Some(true));
        assert_eq!(opts.dir.as_deref(), Some(cache_dir.as_path()));
        assert_eq!(opts.quota_bytes, Some(1_073_741_824u64));
    }

    #[test]
    fn co_resident_admission_defaults_off_and_rejects_shared_kv_cache_dir() {
        // Tri-state resolver stays strictly opt-in (`qualified_default = false`).
        assert_eq!(resolve_co_resident_admission_allowed(None, None), Ok(false));
        assert_eq!(
            resolve_co_resident_admission_allowed(Some(true), None),
            Ok(true)
        );
        assert_eq!(
            resolve_co_resident_admission_allowed(Some(true), Some("0")),
            Ok(false)
        );
        assert_eq!(
            resolve_co_resident_admission_allowed(Some(false), Some("1")),
            Ok(true)
        );
        assert!(resolve_co_resident_admission_allowed(None, Some("maybe")).is_err());

        let dir = tempfile::tempdir().expect("tempdir");
        let shared = dir.path().join("shared-kv");

        // Shared explicit kv_cache.dir across two distinct engines with max_resident > 1 refuses.
        let shared_cfg = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "residency": { "max_resident": 2, "co_resident_admission": true },
            "engines": [
                {
                    "id": "raon-a",
                    "family": "raon1",
                    "model_dir": "m1",
                    "tokenizer_dir": "t1",
                    "kv_cache": { "enabled": true, "dir": shared }
                },
                {
                    "id": "mini-b",
                    "family": "minicpm5",
                    "model_dir": "m2",
                    "tokenizer_dir": "t2",
                    "kv_cache": { "enabled": true, "dir": format!("{}/.", shared.display()) }
                }
            ]
        })
        .to_string();
        let err = message(load(&shared_cfg));
        assert!(
            err.contains("shared kv_cache.dir") && err.contains("raon-a") && err.contains("mini-b"),
            "{err}"
        );

        #[cfg(unix)]
        {
            let real_dir = dir.path().join("kv-real");
            let sym_dir = dir.path().join("kv-symlink");
            std::fs::create_dir_all(&real_dir).expect("create real kv dir");
            std::os::unix::fs::symlink(&real_dir, &sym_dir).expect("create symlink kv dir");
            let sym_cfg = serde_json::json!({
                "listen": "127.0.0.1:8100",
                "api_key_env": "ENGINESRV_KEY",
                "residency": { "max_resident": 2, "co_resident_admission": true },
                "engines": [
                    {
                        "id": "raon-a",
                        "family": "raon1",
                        "model_dir": "m1",
                        "tokenizer_dir": "t1",
                        "kv_cache": { "enabled": true, "dir": real_dir }
                    },
                    {
                        "id": "mini-b",
                        "family": "minicpm5",
                        "model_dir": "m2",
                        "tokenizer_dir": "t2",
                        "kv_cache": { "enabled": true, "dir": sym_dir }
                    }
                ]
            })
            .to_string();
            let sym_err = message(load(&sym_cfg));
            assert!(sym_err.contains("shared kv_cache.dir"), "{sym_err}");
        }

        // Two same-family engines sharing default family kv_cache dir also refuse when max_resident > 1.
        let same_default_cfg = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "residency": { "max_resident": 2, "co_resident_admission": true },
            "engines": [
                { "id": "flint-a", "family": "flint", "model_dir": "m1", "tokenizer_dir": "t1" },
                { "id": "flint-b", "family": "flint", "model_dir": "m2", "tokenizer_dir": "t2" }
            ]
        })
        .to_string();
        assert!(message(load(&same_default_cfg)).contains("shared kv_cache.dir"));

        // Distinct explicit kv_cache.dir paths (or disabling kv_cache on one engine) succeeds.
        let dir_a = dir.path().join("kv-a");
        let dir_b = dir.path().join("kv-b");
        let distinct_cfg = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "residency": { "max_resident": 2, "co_resident_admission": true },
            "engines": [
                {
                    "id": "flint-a",
                    "family": "flint",
                    "model_dir": "m1",
                    "tokenizer_dir": "t1",
                    "kv_cache": { "enabled": true, "dir": dir_a }
                },
                {
                    "id": "flint-b",
                    "family": "flint",
                    "model_dir": "m2",
                    "tokenizer_dir": "t2",
                    "kv_cache": { "enabled": true, "dir": dir_b }
                }
            ]
        })
        .to_string();
        let ok = load(&distinct_cfg).expect("distinct kv_cache dirs pass");
        assert_eq!(ok.residency.unwrap().max_resident, 2);

        // `max_resident` above 4 is still refused even when opted in.
        let over4_cfg = serde_json::json!({
            "listen": "127.0.0.1:8100",
            "api_key_env": "ENGINESRV_KEY",
            "residency": { "max_resident": 5, "co_resident_admission": true },
            "engines": [
                { "id": "a", "family": "fake", "model_dir": "m", "tokenizer_dir": "t" }
            ]
        })
        .to_string();
        assert!(message(load(&over4_cfg)).contains("between 1 and 4"));
    }
}
