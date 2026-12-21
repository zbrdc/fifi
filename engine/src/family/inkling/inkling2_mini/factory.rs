//! Startup and platform checks for the single-sequence Inkling text worker.

use super::state_plan;
use crate::{
    EngError,
    sched::worker::{Engine, ReadyNote},
    tokenizer::TokenizerBundle,
};
use std::{ffi::OsStr, path::Path};

const ENABLE_MLX: &str = "FIFI_INKLING2_MINI_MLX";
const ENABLE_GGUF_MLX: &str = "FIFI_INKLING2_MINI_GGUF_MLX";
pub(super) const NATIVE_MLX: bool = cfg!(all(
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
));

pub(crate) fn check_gguf_backend() -> Result<(), EngError> {
    check_backend_with(NATIVE_MLX, std::env::var_os(ENABLE_MLX).as_deref())?;
    check_enabled(
        ENABLE_GGUF_MLX,
        std::env::var_os(ENABLE_GGUF_MLX).as_deref(),
    )
}

pub(crate) fn check_backend() -> Result<(), EngError> {
    if crate::family::step::metal_serve::inkling2_mini_metal_selected_from_env()? {
        return crate::family::step::metal_serve::check_inkling2_mini_metal_backend();
    }
    check_backend_with(NATIVE_MLX, std::env::var_os(ENABLE_MLX).as_deref())
}

pub(crate) fn check_backend_for_entry(
    model_dir: &Path,
    context: Option<u32>,
) -> Result<(), EngError> {
    let selection =
        crate::family::step::metal_serve::inkling2_mini_metal_selection(model_dir, context)?;
    if selection.use_metal() {
        return crate::family::step::metal_serve::check_inkling2_mini_metal_backend();
    }
    check_backend_with(NATIVE_MLX, std::env::var_os(ENABLE_MLX).as_deref())
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn uses_mlx_backend(model_dir: &Path, context: Option<u32>) -> bool {
    let use_metal =
        crate::family::step::metal_serve::inkling2_mini_metal_selection(model_dir, context)
            .is_ok_and(|selection| selection.use_metal());
    !use_metal && check_backend_with(NATIVE_MLX, std::env::var_os(ENABLE_MLX).as_deref()).is_ok()
}

fn check_backend_with(native: bool, setting: Option<&OsStr>) -> Result<(), EngError> {
    if !native {
        return Err(EngError::BadRequest(
            "Inkling 2 Mini requires --features native-mlx on Apple Silicon".into(),
        ));
    }
    check_enabled(ENABLE_MLX, setting)
}

fn check_enabled(name: &str, setting: Option<&OsStr>) -> Result<(), EngError> {
    if setting.is_some_and(|value| value != "1") {
        return Err(EngError::BadRequest(format!(
            "Inkling 2 Mini text serving is disabled by {name}; unset it or set {name}=1"
        )));
    }
    Ok(())
}

pub(crate) fn context_limit(context: Option<u32>) -> Result<u32, EngError> {
    let limit = context.unwrap_or(super::DEFAULT_CONTEXT);
    state_plan(limit)?;
    Ok(limit)
}

pub(crate) fn load_tokenizer(dir: &Path) -> Result<TokenizerBundle, EngError> {
    crate::family::chat_protocols::load_inkling_tokenizer(dir, crate::family::INKLING_MINI_PROTOCOL)
}

pub(crate) fn prefix_reuse_metal_enabled(
    model_dir: &Path,
    context: Option<u32>,
) -> Result<bool, EngError> {
    crate::family::step::metal_serve::inkling2_mini_metal_prefix_reuse_allowed(model_dir, context)
}

pub(crate) fn prefix_reuse_allowed(
    model_dir: &Path,
    context: Option<u32>,
) -> Result<bool, EngError> {
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    if uses_mlx_backend(model_dir, context) {
        return Ok(true);
    }
    prefix_reuse_metal_enabled(model_dir, context)
}

pub(crate) fn start_engine(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32, bool), EngError> {
    let selection =
        crate::family::step::metal_serve::inkling2_mini_metal_selection(model_dir, context)?;
    if selection.use_metal() {
        crate::family::step::metal_serve::check_inkling2_mini_metal_backend()?;
        let context = context_limit(context)?;
        let kv_disk_armed = kv_cache.is_some();
        let (engine, bundle, context) =
            crate::family::step::metal_serve::start_inkling2_mini_entry(
                model_dir,
                tokenizer_dir,
                context,
                prefix_reuse,
                kv_cache,
                selection,
                ready_note,
            )?;
        return Ok((engine, bundle, context, kv_disk_armed));
    }
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    eprintln!(
        "Inkling 2 Mini: native Metal not selected ({}); using MLX backend",
        selection.label()
    );
    check_backend_with(NATIVE_MLX, std::env::var_os(ENABLE_MLX).as_deref())?;
    let context = context_limit(context)?;
    launch(
        model_dir,
        tokenizer_dir,
        context,
        prefix_reuse,
        kv_cache,
        ready_note,
    )
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn launch(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context: u32,
    prefix_reuse: bool,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32, bool), EngError> {
    let load_start = executor::Phase::start_if_enabled();
    let root = model_dir.to_owned();
    let inspection = crate::capability::inspect::inspect(model_dir, tokenizer_dir)?;
    let gguf = inspection.inkling_gguf()?.map(|file| {
        if model_dir.is_file() {
            root.clone()
        } else {
            root.join(&file.file)
        }
    });
    if let Some(path) = &gguf {
        check_gguf_backend()?;
        eprintln!(
            "Inkling 2 Mini: experimental GGUF expert projections on Metal, model={}",
            path.display()
        );
    }
    let bundle = load_tokenizer(tokenizer_dir)?;
    let eos = bundle.eos_token_ids().to_vec();
    let text_identity = *bundle.identity();
    let canonical_ok = crate::family::step::state_disk::mlx_canonical_snapshot_flagged();
    let kv_disk_armed = if prefix_reuse && canonical_ok {
        crate::family::kv_disk::plan_explicit_origin(kv_cache.as_ref(), super::FAMILY)?.is_some()
    } else {
        if !canonical_ok
            && (kv_cache.is_some()
                || crate::family::kv_disk::plan_explicit_origin(None, super::FAMILY)?.is_some())
        {
            eprintln!(
                "Inkling 2 Mini MLX: FIFI_MLX_CANONICAL_SNAPSHOT=0 disables the on-disk kv_cache"
            );
        } else if !prefix_reuse && kv_cache.is_some() {
            eprintln!("Inkling 2 Mini MLX: prefix_reuse is off; on-disk kv_cache stays inactive");
        }
        false
    };
    eprintln!("Inkling 2 Mini: experimental single-sequence text serving, context_limit={context}");
    let (engine, announced_context) = crate::family::engine_announce::spawn_planned_engine(
        1,
        ready_note,
        "inkling2_mini mlx",
        move |_, announce| {
            let decoder = match &gguf {
                Some(path) => super::text::Decoder::open_gguf_native(path, context)?,
                None => super::text::Decoder::open(&root, context)?,
            };
            let (reuse, shape) = if prefix_reuse {
                let layout = super::text::Decoder::state_layout(context)?;
                let shape = crate::family::step::snapshot::SnapshotShape::from_layout(&layout, 0)?;
                let reuse = if canonical_ok {
                    let (backend_tag, numeric_path, weights_hex) = match &gguf {
                        Some(path) => {
                            let header = crate::weights::shared_header(path, super::HEADER_LIMIT)?;
                            let digest = crate::weights::gguf_identity_digest(&header, path, None)
                                .map_err(|e| {
                                    EngError::Checkpoint(format!("inkling2_mini gguf digest: {e}"))
                                })?;
                            (
                                "mlx.gguf",
                                "inkling2_mini-mlx-gguf-v1".to_owned(),
                                crate::weights::sha256_hex(&digest),
                            )
                        }
                        None => (
                            "mlx.safetensors",
                            "inkling2_mini-mlx-safetensors-v1".to_owned(),
                            crate::weights::sha256_hex(&crate::weights::pack_digest(
                                &root,
                                crate::weights::Hidden::Skipped,
                            )?),
                        ),
                    };
                    crate::family::step::state_disk::HostSnapshotReuse::open_explicit(
                        "inkling2_mini mlx",
                        super::FAMILY,
                        "inkling2_mini.mlx",
                        backend_tag,
                        kv_cache.as_ref(),
                        true,
                        weights_hex,
                        &text_identity,
                        &layout,
                        numeric_path,
                        crate::family::session::POOLED_PREFIX_LIMITS,
                    )?
                } else {
                    crate::family::step::state_disk::HostSnapshotReuse::new(
                        crate::family::session::POOLED_PREFIX_LIMITS,
                        None,
                        shape.clone(),
                        layout.rows(),
                    )
                };
                (Some(reuse), Some(shape))
            } else {
                (None, None)
            };
            if let Some(start) = load_start {
                start.report("load", decoder.expert_cache_stats(), &decoder);
            }
            announce(context);
            Ok((
                executor::Executor::new(decoder, eos, context as usize, reuse, shape),
                crate::family::session::DecodeSession::default(),
            ))
        },
    )?;
    Ok((engine, bundle, announced_context, kv_disk_armed))
}

#[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
fn launch(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    _context: u32,
    _prefix_reuse: bool,
    _kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32, bool), EngError> {
    check_backend()?;
    unreachable!("portable Inkling startup is rejected by check_backend")
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod executor {
    use crate::{
        EngError,
        family::{
            executor::{ExecutorOps, GenerationState},
            session::{DecodeSession, Limits, TokenStepper, check_prompt},
        },
        tokenizer::DecodeBatch,
    };

    use super::super::{UNPADDED_VOCAB, mlx::MlxExpertCacheStats, text::Decoder, timing};

    pub(super) struct Phase {
        started: std::time::Instant,
        io: Option<(u64, u64)>,
        cache: MlxExpertCacheStats,
        dense_io: timing::DenseIoStats,
    }

    impl Phase {
        fn new(cache: MlxExpertCacheStats, dense_io: timing::DenseIoStats) -> Self {
            Self {
                started: std::time::Instant::now(),
                io: crate::kernels::mlx::native::process_io(),
                cache,
                dense_io,
            }
        }

        pub(super) fn start_if_enabled() -> Option<Self> {
            timing::phase_enabled().then(|| Self::new(Default::default(), Default::default()))
        }

        pub(super) fn report(&self, phase: &str, end: MlxExpertCacheStats, decoder: &Decoder) {
            let metal = decoder.gguf_metal_memory_stats();
            let dense_io = decoder.dense_io_snapshot().since(self.dense_io);
            let io = crate::kernels::mlx::native::process_io();
            let disk = self.io.zip(io).and_then(|(a, b)| b.0.checked_sub(a.0));
            eprintln!(
                "inkling_phase {}",
                serde_json::json!({
                    "phase": phase, "elapsed_us": self.started.elapsed().as_micros(),
                    "process_disk_read_bytes": disk, "lifetime_peak_footprint_bytes": io.map(|v| v.1),
                    "expert_read_bytes": end.read_bytes - self.cache.read_bytes,
                    "expert_read_ranges": end.read_ranges - self.cache.read_ranges,
                    "dense_file_read_bytes": dense_io.file_bytes,
                    "dense_file_read_ranges": dense_io.file_ranges,
                    "dense_mapped_span_bytes": dense_io.mapped_span_bytes,
                    "dense_mapped_accesses": dense_io.mapped_accesses,
                    "cached_bytes": end.cached_bytes,
                    "mlx_process_active_bytes": metal.as_ref().map(|v| v.active),
                    "mlx_process_pool_bytes": metal.as_ref().map(|v| v.cache),
                    "mlx_process_peak_active_bytes": metal.as_ref().map(|v| v.peak),
                    "hits": end.hits - self.cache.hits, "misses": end.misses - self.cache.misses,
                    "evictions": end.evictions - self.cache.evictions,
                    "staging_allocations": end.staging_allocations - self.cache.staging_allocations,
                })
            );
        }
    }

    pub(super) struct Executor {
        stepper: Stepper,
        resource_ledger: std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        reuse: Option<crate::family::step::state_disk::HostSnapshotReuse>,
        snapshot_shape: Option<crate::family::step::snapshot::SnapshotShape>,
        eos: Vec<u32>,
        context: usize,
        trace_cache: bool,
        phase: Option<Phase>,
        first_sample: bool,
        trace_start: Option<MlxExpertCacheStats>,
    }

    impl Executor {
        pub(super) fn new(
            decoder: Decoder,
            eos: Vec<u32>,
            context: usize,
            mut reuse: Option<crate::family::step::state_disk::HostSnapshotReuse>,
            snapshot_shape: Option<crate::family::step::snapshot::SnapshotShape>,
        ) -> Self {
            let resource_ledger =
                crate::family::mem::resource_ledger::ResourceLedger::from_current_mac(
                    None,
                    decoder.mlx_active_bytes(),
                    None,
                    false,
                    0,
                    0,
                );
            if let Some(reuse) = reuse.as_mut() {
                reuse.attach_resource_ledger(&resource_ledger);
            }
            Self {
                stepper: Stepper { decoder, fed: 0 },
                resource_ledger,
                reuse,
                snapshot_shape,
                eos,
                context,
                trace_cache: timing::phase_enabled(),
                trace_start: None,
                phase: None,
                first_sample: false,
            }
        }

        fn report_cache_trace(&mut self, completed: bool) {
            let Some(start) = self.trace_start.take() else {
                return;
            };
            let end = self.stepper.decoder.expert_cache_stats();
            if let Some(phase) = self.phase.take() {
                let name = if self.first_sample {
                    "decode"
                } else {
                    "prefill"
                };
                phase.report(name, end, &self.stepper.decoder);
                self.stepper.decoder.report_component_timings(name);
            }
            eprintln!(
                "inkling_expert_timing {}",
                serde_json::json!({
                    "completed": completed,
                    "consumed_tokens": self.stepper.fed,
                    "visits": end.visits - start.visits,
                    "fully_cached_visits": end.fully_cached_visits - start.fully_cached_visits,
                    "hits": end.hits - start.hits,
                    "misses": end.misses - start.misses,
                    "evictions": end.evictions - start.evictions,
                    "read_bytes": end.read_bytes - start.read_bytes,
                    "read_ranges": end.read_ranges - start.read_ranges,
                    "staging_allocations": end.staging_allocations - start.staging_allocations,
                    "staging_fallback_syncs": end.staging_fallback_syncs - start.staging_fallback_syncs,
                    "cached_bytes": end.cached_bytes,
                })
            );
        }
    }

    struct Stepper {
        decoder: Decoder,
        fed: usize,
    }

    impl TokenStepper for Stepper {
        const OPERATION: &'static str = "Inkling 2 Mini text";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.decoder.advance(token)?;
            self.fed += 1;
            Ok(())
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            let result = self.decoder.advance_rows(tokens);
            self.fed = self.decoder.position();
            result
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            let logits = self.decoder.step(token)?;
            self.fed += 1;
            Ok(logits)
        }

        fn fed(&self) -> usize {
            self.fed
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.decoder.reset();
            self.fed = 0;
            Ok(())
        }
    }

    impl ExecutorOps for Executor {
        type Session = DecodeSession;

        /// Apple MLX output-constraint qualification awaits verified Mac runtime coverage.
        fn enforces_output_constraints(&self) -> bool {
            false
        }

        fn resource_ledger_arc(
            &self,
        ) -> Option<std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
            Some(std::sync::Arc::clone(&self.resource_ledger))
        }

        fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
            check_prompt(prompt_tokens, self.context)
        }

        fn history<'s>(&self, session: &'s Self::Session) -> &'s [u32] {
            session.history()
        }

        fn reset(&mut self, session: &mut Self::Session) -> Result<(), EngError> {
            self.report_cache_trace(false);
            session.reset(&mut self.stepper)
        }

        crate::family::executor::impl_serial_score!(DecodeSession, |this, _st, req, cancel| {
            crate::family::executor::score_serial_rows(
                &mut this.stepper,
                req,
                cancel,
                UNPADDED_VOCAB,
            )
        });

        fn prefill_piece(&self) -> Option<usize> {
            Some(self.stepper.decoder.prefill_rows())
        }

        fn prefill(&mut self, session: &mut Self::Session, tokens: &[u32]) -> Result<(), EngError> {
            let result = session.prefill(&mut self.stepper, tokens, self.context);
            if result.is_err() {
                self.report_cache_trace(false);
            }
            result
        }

        fn decode(
            &mut self,
            session: &mut Self::Session,
            generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            let fed = self.stepper.fed;
            let result = session.decode(
                &mut self.stepper,
                generation,
                &Limits {
                    eos: &self.eos,
                    sampler_vocab: UNPADDED_VOCAB,
                    context_limit: self.context,
                },
            );
            // DecodeSession leaves the final prompt token pending until the first
            // sampler call. Charge this feed and its output head to prefill.
            if !self.first_sample && self.phase.is_some() && self.stepper.fed > fed {
                let end = self.stepper.decoder.expert_cache_stats();
                if let Some(phase) = self.phase.take() {
                    phase.report("prefill", end, &self.stepper.decoder);
                    self.stepper.decoder.report_component_timings("prefill");
                }
                self.phase = Some(Phase::new(end, self.stepper.decoder.dense_io_snapshot()));
                self.first_sample = true;
            }
            match &result {
                Ok(batch) if batch.finish.is_some() => self.report_cache_trace(true),
                Err(_) => self.report_cache_trace(false),
                _ => {}
            }
            result
        }

        fn boundary(&mut self, _session: &mut Self::Session) {
            if self.trace_cache {
                let cache = self.stepper.decoder.expert_cache_stats();
                self.trace_start = Some(cache);
                self.phase = Some(Phase::new(cache, self.stepper.decoder.dense_io_snapshot()));
                self.first_sample = false;
            }
        }

        crate::family::step::state_disk::impl_host_snapshot_reuse_ops!(reuse);

        fn save_prefix(
            &mut self,
            session: &Self::Session,
            key: &[u32],
            kind: crate::family::session::SaveKind,
        ) -> Result<bool, EngError> {
            let (Some(reuse), Some(shape)) = (self.reuse.as_mut(), self.snapshot_shape.as_ref())
            else {
                return Ok(false);
            };
            reuse.save(
                session,
                self.stepper.fed,
                key,
                kind,
                "inkling2_mini",
                || self.stepper.decoder.export_state_snapshot(shape),
            )
        }

        fn restore_prefix(
            &mut self,
            session: &mut Self::Session,
            prompt: &[u32],
        ) -> Result<usize, EngError> {
            let (Some(reuse), Some(shape)) = (self.reuse.as_mut(), self.snapshot_shape.as_ref())
            else {
                return Ok(0);
            };
            reuse.restore(session, prompt, |snap| {
                self.stepper.decoder.import_state_snapshot(snap, shape)?;
                self.stepper.fed = snap.fed();
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires INKLING_TOKENIZER_FIXTURE with the pinned publisher files"]
    fn publisher_tokenizer_renders_plain_chat_and_thinking_off() {
        use crate::tokenizer::{PromptMessage, Role, Thinking};
        let path = std::env::var("INKLING_TOKENIZER_FIXTURE").unwrap();
        let bundle = load_tokenizer(Path::new(&path)).unwrap();
        let messages = [PromptMessage {
            role: Role::User,
            content: Some("Say hello.".into()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        let rendered = bundle.render_prompt(&messages, &[], Thinking::Off).unwrap();
        assert_eq!(
            rendered,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Say hello.<|end_message|>"
        );
        let ids = bundle.encode_prompt(&messages, &[], Thinking::Off).unwrap();
        assert_eq!(&ids[..2], &[200_002, 200_004]);
        assert_eq!(ids.last(), Some(&200_010));
        // The publisher template leaves channel selection to the model at every effort.
        let (off_ids, boundaries) = bundle
            .encode_prompt_with_boundary(&messages, &[], Thinking::Off)
            .unwrap();
        assert_eq!(off_ids, ids);
        assert_eq!(boundaries.tip, None);
        let default_render = bundle
            .render_prompt(&messages, &[], Thinking::Default)
            .unwrap();
        assert_eq!(
            default_render,
            rendered.replace("Thinking effort level: 0<", "Thinking effort level: 0.9<")
        );
        assert_eq!(bundle.eos_token_ids(), &[200_006]);
        let mut decoder = bundle.chat_decoder();
        assert_eq!(decoder.push(200_008).unwrap(), "<|content_thinking|>");
        assert_eq!(decoder.push(200_010).unwrap(), "<|end_message|>");
        assert_eq!(decoder.push(200_004).unwrap(), "<|content_text|>");
    }

    #[test]
    fn serving_defaults_to_native_mlx_and_honors_disabling_overrides() {
        assert!(check_backend_with(false, None).is_err());
        assert!(check_backend_with(false, Some(OsStr::new("1"))).is_err());
        assert!(check_backend_with(true, None).is_ok());
        assert!(check_backend_with(true, Some(OsStr::new("0"))).is_err());
        assert!(check_backend_with(true, Some(OsStr::new("1"))).is_ok());
        assert!(check_enabled(ENABLE_GGUF_MLX, None).is_ok());
        assert!(check_enabled(ENABLE_GGUF_MLX, Some(OsStr::new("0"))).is_err());
    }

    #[test]
    fn context_defaults_to_the_short_plan_and_checks_bounds() {
        assert_eq!(context_limit(None).unwrap(), 1024);
        assert_eq!(context_limit(Some(4096)).unwrap(), 4096);
        assert!(context_limit(Some(1)).is_err());
        assert!(context_limit(Some(1_048_577)).is_err());
    }
}
