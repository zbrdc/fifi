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
pub(crate) const FAKE_FAMILY: &str = "fake";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EngineConfig {
    pub(crate) id: String,
    pub(crate) model_dir: PathBuf,
    /// Directory or GGUF file holding the tokenizer. The field may be omitted (or `null`) for a
    /// `model_dir` that is a `.gguf` file or a directory containing a GGUF with an embedded
    /// vocabulary. An explicit empty string `""` is always refused.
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
    /// Per-entry opt-out of resent-thinking replay (default: the template's own resolution — on iff
    /// the pinned-template eligibility says so). The flag can only turn replay off. `false`
    /// disables replay and the notice wrap for this entry only. `true` is rejected. An absent flag
    /// means the default. `ENGINESRV_THINK_REPLAY=0` forces replay off in every case, whatever this
    /// field says.
    pub(crate) think_replay: Option<bool>,
    /// Per-entry opt-out of the notice wrap alone. The flag requires replay to stay on. `false`
    /// renders demoted notices plain for this entry only. Like `think_replay`, the flag can only
    /// opt out: `true` is rejected.
    pub(crate) notice_toolwrap: Option<bool>,
    /// Opt-in spell check reporting: the path of a Hunspell `.dic` word list. The `.aff` rules
    /// beside it (same stem) are applied for an existing rules file. `POST /v1/spell-check` reports
    /// the unknown prose words of a text or of USER-role message content with the dictionary's
    /// nearest words. The engine never changes a prompt. Whether to apply a suggestion is the
    /// client's decision. Absent: the route refuses with 400.
    pub(crate) spell_check: Option<PathBuf>,
    /// Word lists layered onto the engine's `spell_check` dictionary, whose words the dictionary
    /// then knows (`fifi`, `gguf`, `prefill`), so the report never carries them. Omitted: the
    /// word lists the engine ships (`engine/dictionaries/`). `[]`: the dictionary alone. A
    /// non-empty list: those files, each UTF-8 with one term per line. A list without
    /// `spell_check` is refused.
    #[serde(default)]
    pub(crate) spell_check_terms: Option<Vec<PathBuf>>,
    /// This engine's prefix reuse, overriding the file's `prefix_reuse` for this entry only.
    /// `true` marks the prompt boundary so the engine can save and restore a prefix state. `false`
    /// serves every turn as a full prefill. An unset value takes a set file flag, else the family
    /// default (`run::default_prefix_reuse`).
    pub(crate) prefix_reuse: Option<bool>,
    /// The on-disk prefix cache of this engine: the one object every family that keeps saved
    /// prefixes in memory takes (`dir`, `quota_bytes`, `enabled`). The server refuses a family
    /// whose options object also names it (`qwen36.kv_cache`, `gemma4.kv_cache`) with both
    /// keys set.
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
    pub(crate) fn slo_config(&self) -> Result<crate::sched::slo::SloConfig, String> {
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

    pub(crate) fn model_name(&self) -> String {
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

pub(crate) fn collect_engine_family_errors(
    index: usize,
    engine: &EngineConfig,
    errors: &mut Vec<String>,
) {
    if engine.fake.is_some() && engine.family != FAKE_FAMILY {
        errors.push(format!(
            "engines[{index}] sets fake, which only the {FAKE_FAMILY} family takes"
        ));
    }
    if engine.context_limit.is_some()
        && !crate::family::registry::accepts_context_limit(engine.family.as_str())
    {
        errors.push(format!(
            "engines[{index}] sets context_limit, which only the {FAKE_FAMILY} family and the {INKLING_FAMILY}, {INKLING2_FAMILY}, {RAON1_FAMILY}, {MINICPM5_FAMILY}, {SENSENOVA_FAMILY}, {NEMOCHONK_FAMILY}, {MELLUM_FAMILY}, {FLINT_FAMILY}, and {} families take",
            crate::family::muse_glimmer::FAMILY
        ));
    }
    if engine.family == INKLING_FAMILY
        && let Err(error) =
            crate::family::inkling::inkling2_mini::factory::context_limit(engine.context_limit)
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
    if !crate::family::registry::is_known_family(&engine.family) {
        errors.push(format!(
            "engine {} has family {}, which this build does not support (supported: {})",
            engine.id,
            engine.family,
            crate::family::registry::family_names_joined()
        ));
    }
}

pub(crate) fn collect_shared_kv_cache_dir_errors(
    engines: &[EngineConfig],
    errors: &mut Vec<String>,
) {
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
