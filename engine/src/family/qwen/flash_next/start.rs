//! Starts the Flash-Next engine of one `fifisrv` config entry.
//!
//! The tokenizer bundle loads on the calling thread. It carries only portable data. The engine
//! thread builds everything native inside the `make` closure (`FlashExecutor::open`), so no native
//! value crosses a thread boundary. The tokenizer files come from `tokenizer_dir` and are compared
//! with the artifact manifest; a file that differs logs a warning and is served as found.

use super::artifact::tokenizer_pin;
use super::factory::CONTEXT_LIMIT;
use super::resident::executor::{FlashExecutor, FlashRules};
use super::settings::FlashSettings;
use crate::{
    EngError,
    family::engine_announce::spawn_planned_engine,
    sched::worker::{Engine, ReadyNote},
    tokenizer::TokenizerBundle,
};

/// Loads and pins the tokenizer, then starts the engine thread. The thread loads the weights, so
/// the engine state stays `Loading` until the weights are resident (minutes on the target Mac).
/// Returns the engine and the pinned tokenizer bundle that renders and encodes its prompts.
pub(crate) fn start(
    settings: &FlashSettings,
    prefix_reuse: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle), EngError> {
    let manifest = std::fs::read(&settings.manifest).map_err(|error| {
        EngError::Checkpoint(format!("{}: {error}", settings.manifest.display()))
    })?;
    let pin = tokenizer_pin(&manifest, settings.tokenizer_vocab_size)?;
    let protocol = crate::family::qwen::identity::protocol_of_dir(&settings.artifact)?;
    let bundle = TokenizerBundle::load_for(&settings.tokenizer_dir, &pin, protocol)?;
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_string()))?;
    let prefill_chunk = usize::try_from(settings.prefill_chunk)
        .map_err(|_| EngError::BadRequest("engine config: prefill_chunk exceeds usize".into()))?;
    let settings = settings.clone();
    let kv_cache_owned = kv_cache.cloned();
    let text_identity = *bundle.identity();
    let rules = FlashRules {
        eos,
        sampler_vocab,
        expert_prefetch: settings.expert_prefetch,
    };
    let (engine, _context_limit) = spawn_planned_engine(
        prefill_chunk,
        ready_note,
        "flash_next mlx",
        move |_, announce| {
            let device =
                crate::family::mlx_budget::DeviceBudget::detect_or_implied(&settings.artifact)?;
            let (mut executor, session) = FlashExecutor::open_with_admission(
                &settings.artifact,
                settings.cache_limit,
                rules,
                device,
                prefix_reuse,
            )?;
            if usize::try_from(CONTEXT_LIMIT).ok() != Some(executor.context_limit()) {
                return Err(EngError::Checkpoint(format!(
                    "the executor accepts {} positions, but the server reports {CONTEXT_LIMIT}",
                    executor.context_limit()
                )));
            }
            if let Some(line) =
                executor.configure_prefill(&session, &settings, prefix_reuse, device)?
            {
                eprintln!("{line}");
            }
            executor.enable_canonical_disk_tier(
                &settings.artifact,
                kv_cache_owned.as_ref(),
                prefix_reuse,
                &text_identity,
            )?;
            announce(u32::try_from(executor.context_limit()).unwrap_or(u32::MAX));
            Ok((executor, session))
        },
    )?;
    Ok((engine, bundle))
}
