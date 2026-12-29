//! The per-engine serving configuration: the model entry a front end hands to the engine, its
//! family options, and the checks that belong to one entry. The process-level configuration file,
//! its arguments and its environment lookups stay in the server.

use crate::family::flint::FAMILY as FLINT_FAMILY;
use crate::family::gemma::gemma4::{FAMILY as GEMMA4_FAMILY, Gemma4Options};
use crate::family::inkling::inkling2::FAMILY as INKLING2_FAMILY;
use crate::family::inkling::inkling2_mini::FAMILY as INKLING_FAMILY;
use crate::family::mellum::FAMILY as MELLUM_FAMILY;
use crate::family::minicpm::minicpm5::serve::FAMILY as MINICPM5_FAMILY;
use crate::family::nemochonk::FAMILY as NEMOCHONK_FAMILY;
use crate::family::nemotron::nemotron35::factory::{FAMILY as NEMOTRON_FAMILY, NemotronOptions};
use crate::family::qwen::flash_next::{factory::FAMILY as FLASH_FAMILY, settings::FlashOptions};
use crate::family::qwen::qwen36::{
    factory::{DENSE_FAMILY, FAMILY as Q36_FAMILY},
    settings::Q36Options,
};
use crate::family::qwen::sensenova::{
    FAMILY as SENSENOVA_FAMILY, decision::FAMILY as SENSENOVA_DECISION_FAMILY,
};
use crate::family::raon::raon1::serve::FAMILY as RAON1_FAMILY;
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// The serving family of the `fake` starter. The server's own `fake` module names the same
/// family, and a test in the server pins the two names.
pub const FAKE_FAMILY: &str = "fake";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    pub id: String,
    pub model_dir: PathBuf,
    /// Directory or GGUF file holding the tokenizer. The field may be omitted (or `null`) for a
    /// `model_dir` that is a `.gguf` file or a directory containing a GGUF with an embedded
    /// vocabulary. An explicit empty string `""` is always refused.
    #[serde(default, deserialize_with = "deserialize_tokenizer_dir")]
    pub tokenizer_dir: PathBuf,
    pub family: String,
    /// Explicit backend override. Omit to keep the family default. Accepted values are
    /// `"auto"`, `"cuda"`, `"metal"`, `"mlx"`, and `"vulkan"`.
    #[serde(default)]
    pub backend: Option<String>,
    pub model: Option<String>,
    /// Context limit for families that size runtime KV caches dynamically.
    pub context_limit: Option<u32>,
    pub fake: Option<FakeOptions>,
    pub flash_next: Option<FlashOptions>,
    /// Options shared by `qwen3_6_35b_a3b` and `qwen3_8_27b_dense`.
    pub qwen36: Option<Q36Options>,
    pub nemotron: Option<NemotronOptions>,
    /// Options of the `gemma4` family: the session count.
    pub gemma4: Option<Gemma4Options>,
    /// Per-entry opt-out of resent-thinking replay (default: the template's own resolution — on iff
    /// the pinned-template eligibility says so). The flag can only turn replay off. `false`
    /// disables replay and the notice wrap for this entry only. `true` is rejected. An absent flag
    /// means the default. `ENGINESRV_THINK_REPLAY=0` forces replay off in every case, whatever this
    /// field says.
    pub think_replay: Option<bool>,
    /// Per-entry opt-out of the notice wrap alone. The flag requires replay to stay on. `false`
    /// renders demoted notices plain for this entry only. Like `think_replay`, the flag can only
    /// opt out: `true` is rejected.
    pub notice_toolwrap: Option<bool>,
    /// Opt-in spell check reporting: the path of a Hunspell `.dic` word list. The `.aff` rules
    /// beside it (same stem) are applied for an existing rules file. `POST /v1/spell-check` reports
    /// the unknown prose words of a text or of USER-role message content with the dictionary's
    /// nearest words. The engine never changes a prompt. Whether to apply a suggestion is the
    /// client's decision. Absent: the route refuses with 400.
    pub spell_check: Option<PathBuf>,
    /// Word lists layered onto the engine's `spell_check` dictionary, whose words the dictionary
    /// then knows (`fifi`, `gguf`, `prefill`), so the report never carries them. Omitted: the
    /// word lists the engine ships (`engine/dictionaries/`). `[]`: the dictionary alone. A
    /// non-empty list: those files, each UTF-8 with one term per line. A list without
    /// `spell_check` is refused.
    #[serde(default)]
    pub spell_check_terms: Option<Vec<PathBuf>>,
    /// This engine's prefix reuse, overriding the file's `prefix_reuse` for this entry only.
    /// `true` marks the prompt boundary so the engine can save and restore a prefix state. `false`
    /// serves every turn as a full prefill. An unset value takes a set file flag, else the family
    /// default (`default_prefix_reuse`).
    pub prefix_reuse: Option<bool>,
    /// The on-disk prefix cache of this engine: the one object every family that keeps saved
    /// prefixes in memory takes (`dir`, `quota_bytes`, `enabled`). The server refuses a family
    /// whose options object also names it (`qwen36.kv_cache`, `gemma4.kv_cache`) with both
    /// keys set.
    pub kv_cache: Option<crate::family::kv_disk::KvCacheOptions>,
    /// Opt-in SLO-aware admission control and prefill chunk bounding (default: disabled).
    #[serde(default)]
    pub slo: Option<SloOptions>,
}

/// Per-engine opt-in SLO admission, observation, and prefill-chunking configuration.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SloOptions {
    pub mode: Option<String>,
    pub ttft_ms: Option<f64>,
    pub tpot_ms: Option<f64>,
    pub prefill_chunk: Option<usize>,
    #[serde(default)]
    pub adaptive_chunk: bool,
    pub itl_target_ms: Option<f64>,
}

impl SloOptions {
    pub fn try_to_slo_config(&self) -> Result<crate::sched::slo::SloConfig, String> {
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
pub struct FakeOptions {
    pub reply: Option<String>,
    #[serde(default)]
    pub token_delay_ms: u64,
}

/// Rejects an explicit `"tokenizer_dir": ""`. An omitted or `null` value becomes an empty path,
/// which the configuration resolves against an embedded-tokenizer GGUF.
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

/// Where the tokenizer is read from for an omitted `tokenizer_dir` / `--tokenizer-dir`: for a GGUF
/// file path (`.gguf` or GGUF magic), the first shard itself. Thus its embedded header supplies the
/// vocabulary and chat template without reading unrelated sibling files. The exception is the
/// Inkling text checkpoints, which keep sidecars in their parent directory. For a directory, the
/// directory itself.
pub fn default_tokenizer_dir(model: &Path) -> PathBuf {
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
pub(crate) fn check_sensenova_tokenizer_path(model: &Path, tokenizer: &Path) -> Result<(), String> {
    if model == tokenizer || crate::family::gguf_select::first_shard(model) == tokenizer {
        return Ok(());
    }
    Err(format!(
        "this family uses the embedded GGUF tokenizer; use the model path (or the first shard of the model) instead of {}",
        tokenizer.display()
    ))
}

/// NemoChonk reads the official Tekken v15 `tekken.json` for both backends. A model path, its first
/// shard, or a GGUF path resolves to its directory. Any other tokenizer path must be a directory
/// holding `tekken.json`. GGUF tokenizer metadata is compatibility metadata only.
pub(crate) fn check_nemochonk_tokenizer_path(model: &Path, tokenizer: &Path) -> Result<(), String> {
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
        return Err(format!(
            "the {NEMOCHONK_FAMILY} family requires the official Tekken v15 asset {} (pass its directory as tokenizer_dir; embedded GGUF tokenizer metadata is compatibility metadata only)",
            asset.display()
        ));
    }
    Ok(())
}

impl EngineConfig {
    /// Returns the resolved [`crate::sched::slo::SloConfig`], disabled for an omitted `slo`. An
    /// invalid `slo` block is an error, never a silent disable: a caller that skips the startup
    /// gate must not serve without the configured admission contract.
    pub fn slo_config(&self) -> Result<crate::sched::slo::SloConfig, String> {
        match self.slo.as_ref() {
            None => Ok(crate::sched::slo::SloConfig::disabled()),
            Some(options) => options.try_to_slo_config(),
        }
    }

    /// The on-disk prefix cache object of this engine, whichever family's options carry it. The
    /// function also returns the subdirectory of the default location that family keeps its cache
    /// in. The result is `None` for a family that has no such cache.
    pub(crate) fn kv_cache_options(
        &self,
    ) -> Option<(
        Option<&crate::family::kv_disk::KvCacheOptions>,
        &'static str,
    )> {
        use crate::family::registry::KvCacheSlot;
        match crate::family::registry::kv_cache_slot(&self.family) {
            KvCacheSlot::None => None,
            KvCacheSlot::TopLevel(dir) => Some((self.kv_cache.as_ref(), dir)),
            KvCacheSlot::Qwen36 => Some((
                self.qwen36
                    .as_ref()
                    .and_then(|options| options.kv_cache.as_ref()),
                "qwen36",
            )),
            KvCacheSlot::Gemma4 => Some((
                self.gemma4
                    .as_ref()
                    .and_then(|options| options.kv_cache.as_ref()),
                "gemma4",
            )),
        }
    }

    pub fn model_name(&self) -> String {
        self.model.clone().unwrap_or_else(|| self.family.clone())
    }
}

/// Resolves symlinks for a `path` that exists on disk, or for a path whose closest existing
/// ancestor does. The function also normalizes lexical `.` components. Thus distinct aliases
/// pointing to the same physical directory are caught during shared `kv_cache.dir`
/// uniqueness validation.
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

pub fn collect_engine_family_errors(index: usize, engine: &EngineConfig, errors: &mut Vec<String>) {
    if engine.fake.is_some() && engine.family != FAKE_FAMILY {
        errors.push(format!(
            "engines[{index}] sets fake, which only the {FAKE_FAMILY} family takes"
        ));
    }
    if engine.context_limit.is_some()
        && !crate::family::registry::accepts_context_limit(engine.family.as_str())
    {
        errors.push(format!(
            "engines[{index}] sets context_limit, which only the {FAKE_FAMILY} family and the {INKLING_FAMILY}, {INKLING2_FAMILY}, {RAON1_FAMILY}, {MINICPM5_FAMILY}, {SENSENOVA_FAMILY}, {NEMOCHONK_FAMILY}, {MELLUM_FAMILY}, {FLINT_FAMILY}, {}, and {} families take",
            crate::family::muse_glimmer::FAMILY,
            crate::family::step::vulkan_serve::FAMILY,
        ));
    }
    check_backend_override(index, engine, errors);
    if engine.family == INKLING_FAMILY
        && let Err(error) =
            crate::family::inkling::inkling2_mini::factory::context_limit(engine.context_limit)
    {
        errors.push(format!(
            "engines[{index}].context_limit: {}",
            error.describe()
        ));
    }
    check_family_option_blocks(index, engine, errors);
    check_family_tokenizer_paths(index, engine, errors);
    if !crate::family::registry::is_known_family(&engine.family) {
        errors.push(format!(
            "engine {} has family {}, which this build does not support (supported: {})",
            engine.id,
            engine.family,
            crate::family::registry::family_names_joined()
        ));
    }
}

fn check_backend_override(index: usize, engine: &EngineConfig, errors: &mut Vec<String>) {
    let Some(raw) = engine.backend.as_deref() else {
        return;
    };
    if !matches!(raw, "auto" | "cuda" | "metal" | "mlx" | "vulkan") {
        errors.push(format!(
            "engines[{index}].backend {raw:?} is invalid; expected auto, cuda, metal, mlx, or vulkan"
        ));
        return;
    }
    if raw == "vulkan" && !cfg!(feature = "native-vulkan") {
        errors.push(format!(
            "engines[{index}].backend \"vulkan\" requires --features native-vulkan"
        ));
    }
    if raw == "vulkan" && engine.family != crate::family::step::vulkan_serve::FAMILY {
        errors.push(format!(
            "engines[{index}].backend \"vulkan\" is only supported with family {}",
            crate::family::step::vulkan_serve::FAMILY
        ));
    }
    if engine.family == crate::family::step::vulkan_serve::FAMILY
        && matches!(raw, "cuda" | "metal" | "mlx")
    {
        errors.push(format!(
            "engines[{index}].backend {raw:?} is incompatible with family {}",
            crate::family::step::vulkan_serve::FAMILY
        ));
    }
}

fn check_family_option_blocks(index: usize, engine: &EngineConfig, errors: &mut Vec<String>) {
    if engine.family != FLASH_FAMILY && engine.flash_next.is_some() {
        errors.push(format!(
            "engines[{index}] sets flash_next, which only the {FLASH_FAMILY} family takes"
        ));
    }
    if engine.family != Q36_FAMILY && engine.family != DENSE_FAMILY && engine.qwen36.is_some() {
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
}

fn check_family_tokenizer_paths(index: usize, engine: &EngineConfig, errors: &mut Vec<String>) {
    if matches!(
        engine.family.as_str(),
        SENSENOVA_FAMILY | SENSENOVA_DECISION_FAMILY
    ) && !engine.tokenizer_dir.as_os_str().is_empty()
        && let Err(error) = check_sensenova_tokenizer_path(&engine.model_dir, &engine.tokenizer_dir)
    {
        errors.push(format!("engines[{index}].tokenizer_dir: {error}"));
    }
    if engine.family == NEMOCHONK_FAMILY
        && !engine.tokenizer_dir.as_os_str().is_empty()
        && let Err(error) = check_nemochonk_tokenizer_path(&engine.model_dir, &engine.tokenizer_dir)
    {
        errors.push(format!("engines[{index}].tokenizer_dir: {error}"));
    }
}

pub fn collect_shared_kv_cache_dir_errors(engines: &[EngineConfig], errors: &mut Vec<String>) {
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

pub fn flint_is_gguf_checkpoint(model_dir: &Path) -> bool {
    if crate::family::gguf_select::is_gguf_file(model_dir) {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(model_dir) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .any(|entry| crate::family::gguf_select::is_gguf_file(&entry.path()))
}

/// The unset-key default is on only where reuse is qualified, and off everywhere else. The
/// qualified paths are Flash-Next CUDA, Qwen3.6 CUDA, Bolt (`gemma4`) CUDA, and Inkling 2 Loop
/// (`inkling2_loop`) CUDA. The other qualified paths are Raon-1 (`raon1`) CUDA and Qwen3.6 Apple
/// Silicon MLX on a host whose memory fits. Two Qwen3.6 CUDA modes also resolve OFF for an omitted
/// key, because they mark a boundary nothing restores. The two modes are the tiered experts and the
/// P2P store (Q36_P2P_PREFIX=1). PrefixMemory stays Disabled for them, so the worker would split
/// the prefill and save a tip it can never reuse.
pub fn default_prefix_reuse(engine: &EngineConfig) -> bool {
    default_prefix_reuse_with(engine, std::env::var_os("Q36_P2P_PREFIX").as_deref())
}

/// The pure core of the default, the P2P env passed in so tests pin the
/// table without mutating the process environment.
pub fn default_prefix_reuse_with(engine: &EngineConfig, p2p_env: Option<&std::ffi::OsStr>) -> bool {
    default_prefix_reuse_reason(engine, p2p_env).0
}

/// The default and the reason for it, in one place: the decision, the startup note and the
/// `GET /v1/system` reason all read this, so they cannot disagree.
pub fn default_prefix_reuse_reason(
    engine: &EngineConfig,
    p2p_env: Option<&std::ffi::OsStr>,
) -> (bool, String) {
    if cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )) && engine.family == FLINT_FAMILY
        && flint_is_gguf_checkpoint(&engine.model_dir)
    {
        return (
            true,
            "the Flint GGUF serve is qualified for prefix reuse".to_string(),
        );
    }
    if cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    )) && engine.family == Q36_FAMILY
    {
        return auto_mlx_prefix_reuse(engine);
    }
    // The family has no backend qualified for prefix reuse in this build: an MLX build reaches
    // this for every family but Qwen3.6, and a build without CUDA (Vulkan, CPU) for all of them.
    if !cfg!(all(feature = "native-cuda", target_os = "linux")) {
        return (
            false,
            format!(
                "{} is not qualified for prefix reuse on this build",
                engine.family
            ),
        );
    }
    match engine.family.as_str() {
        FLASH_FAMILY => (true, "the Flash-Next CUDA resume is qualified".to_string()),
        // Bolt's store is host memory sized by the start: a host that cannot fund one entry
        // keeps the store on, and its saves wait until the host can fund one.
        GEMMA4_FAMILY => (
            true,
            "the Bolt serve keeps its store in host memory".to_string(),
        ),
        // Inkling 2 Loop CUDA pairs prefix reuse with shared Honeycomb direct-park admission on
        // qualified discrete Ampere+ GPUs (>= 20 GiB VRAM) and host-admitted fallback elsewhere.
        INKLING2_FAMILY => (
            true,
            "the Inkling 2 Loop CUDA serve is qualified".to_string(),
        ),
        // Raon-1 CUDA combines scoped auto-pooled MLA parking with qualified prefix reuse.
        RAON1_FAMILY => (true, "the Raon-1 CUDA serve is qualified".to_string()),
        crate::family::muse_glimmer::FAMILY => (
            true,
            "the Muse Glimmer CUDA serve enables shared prefix reuse by default (live KV qualification pending in #123)".to_string(),
        ),
        // Flint GGUF CUDA uses the shared LoopStep / StepDiskTier prefix store with host admission.
        FLINT_FAMILY => {
            if flint_is_gguf_checkpoint(&engine.model_dir) {
                (
                    true,
                    "the Flint GGUF serve is qualified for prefix reuse".to_string(),
                )
            } else {
                (
                    false,
                    "the Flint checkpoint is not a GGUF file, so reuse stays off".to_string(),
                )
            }
        }
        Q36_FAMILY => {
            let tiered = engine.qwen36.as_ref().is_some_and(|o| o.tiered.is_some());
            if tiered {
                (
                    false,
                    "the tiered expert mode resolves reuse off".to_string(),
                )
            } else if p2p_env == Some(std::ffi::OsStr::new("1")) {
                (false, "Q36_P2P_PREFIX=1 resolves reuse off".to_string())
            } else {
                (true, "the Qwen3.6 CUDA serve is qualified".to_string())
            }
        }
        other => (false, format!("{other} is not qualified for prefix reuse")),
    }
}

/// The Mac decision for a Qwen3.6 entry that sets no `prefix_reuse`, with its reason.
pub fn auto_mlx_prefix_reuse(engine: &EngineConfig) -> (bool, String) {
    crate::family::qwen::qwen36::factory::mlx_auto_prefix_reuse(
        &engine.family,
        &engine.model_dir,
        &engine.tokenizer_dir,
        engine.qwen36.as_ref(),
    )
}

#[cfg(test)]
mod tests {
    use super::{EngineConfig, FAKE_FAMILY, SloOptions, collect_engine_family_errors};
    use std::path::PathBuf;

    #[test]
    fn slo_options_resolve_modes_and_reject_invalid_combinations() {
        use crate::sched::slo::SloMode;

        // Default empty options stay Off.
        let off = SloOptions::default()
            .try_to_slo_config()
            .expect("empty slo options");
        assert_eq!(off.mode, SloMode::Off);
        assert!(!off.adaptive_chunk);

        // Backward compatibility: deadlines without explicit mode default to Enforce.
        let legacy = SloOptions {
            ttft_ms: Some(2_000.0),
            ..Default::default()
        }
        .try_to_slo_config()
        .expect("legacy enforce");
        assert_eq!(legacy.mode, SloMode::Enforce);
        assert!(legacy.admission_enabled());

        // Adaptive chunking without deadlines defaults to Observe (never 503).
        let adaptive = SloOptions {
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
        let observe = SloOptions {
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
        let auto_cfg = SloOptions {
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
            SloOptions {
                mode: Some("enforce".to_string()),
                ..Default::default()
            }
            .try_to_slo_config()
            .is_err()
        );
        assert!(
            SloOptions {
                mode: Some("auto".to_string()),
                ..Default::default()
            }
            .try_to_slo_config()
            .is_err()
        );
        assert!(
            SloOptions {
                mode: Some("off".to_string()),
                adaptive_chunk: true,
                ..Default::default()
            }
            .try_to_slo_config()
            .is_err()
        );
    }

    fn sample_engine_config(family: &str, backend: Option<&str>) -> EngineConfig {
        EngineConfig {
            id: "test".to_string(),
            model_dir: PathBuf::from("/tmp/model"),
            tokenizer_dir: PathBuf::new(),
            family: family.to_string(),
            backend: backend.map(str::to_owned),
            model: None,
            context_limit: None,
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
        }
    }

    #[test]
    fn backend_override_validates_known_values_and_feature_gates() {
        for value in [None, Some("auto"), Some("cuda"), Some("metal"), Some("mlx")] {
            let mut errors = Vec::new();
            collect_engine_family_errors(0, &sample_engine_config(FAKE_FAMILY, value), &mut errors);
            assert!(
                errors.is_empty(),
                "unexpected errors for {value:?}: {errors:?}"
            );
        }

        let mut bad = Vec::new();
        collect_engine_family_errors(
            0,
            &sample_engine_config(FAKE_FAMILY, Some("rocm")),
            &mut bad,
        );
        assert!(
            bad.iter().any(|e| e.contains("rocm")),
            "expected invalid backend error, got {bad:?}"
        );

        let mut vk_err = Vec::new();
        collect_engine_family_errors(
            0,
            &sample_engine_config(crate::family::step::vulkan_serve::FAMILY, Some("vulkan")),
            &mut vk_err,
        );
        if cfg!(feature = "native-vulkan") {
            assert!(vk_err.is_empty(), "unexpected errors: {vk_err:?}");
        } else {
            assert!(
                vk_err
                    .iter()
                    .any(|e| e.contains("--features native-vulkan")),
                "expected missing feature error, got {vk_err:?}"
            );
        }

        for incompatible in ["cuda", "metal", "mlx"] {
            let mut errors = Vec::new();
            collect_engine_family_errors(
                0,
                &sample_engine_config(
                    crate::family::step::vulkan_serve::FAMILY,
                    Some(incompatible),
                ),
                &mut errors,
            );
            assert!(
                errors.iter().any(|e| e.contains("incompatible")),
                "expected incompatible backend error for {incompatible}: {errors:?}"
            );
        }

        let mut foreign = Vec::new();
        collect_engine_family_errors(
            0,
            &sample_engine_config(FAKE_FAMILY, Some("vulkan")),
            &mut foreign,
        );
        assert!(
            foreign
                .iter()
                .any(|e| e.contains("only supported with family vulkan_dense")),
            "expected fail-closed foreign family error, got {foreign:?}"
        );
    }
}
