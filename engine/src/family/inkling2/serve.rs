//! Both reference backends use the shared token session and sampler.

use crate::family::inkling2::switches::Switch;
use std::path::Path;

use super::{
    TextBackend,
    cpu_forward::{CpuForward, ServeState},
    phase_profile::{Step, Work},
};
use crate::{
    EngError,
    family::{
        engine_announce as planned,
        executor::{EitherExecutor, SerialDecode, SpeculativeDecode},
        sampler::Sampler,
        session::{DecodeSession, Kept, StoreLimits, TokenStepper, sample_logits},
        speculate::{driver::Speculator, dspark::DsparkDrafter},
        step::{
            inkling_pooled::emit_prefix_io_log,
            layout::PositionEncoding,
            snapshot::StateSnapshot,
            state_disk::{admit_host_entry_for, open_serial_disk_tier},
        },
    },
    sched::worker::{Engine, ReadyNote},
    tokenizer::TokenizerBundle,
    weights::dspark_gguf::DsparkGguf,
};

pub(crate) fn start_engine(
    backend: TextBackend,
    model_dir: &Path,
    tokenizer_dir: &Path,
    settings: TextSettings,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    let bundle = crate::family::chat_protocols::load_inkling_tokenizer(
        tokenizer_dir,
        crate::family::INKLING_LOOP_PROTOCOL,
    )?;
    let vocab_size = bundle.vocab_size();
    let eos = bundle.eos_token_ids().to_vec();
    let text_identity = *bundle.identity();
    let model_dir = model_dir.to_path_buf();
    let explicit_rows = if backend == TextBackend::Cuda {
        planned::env_positive_usize("FIFI_INKLING_CUDA_PREFILL_ROWS")?
    } else {
        None
    };
    let requested_rows = explicit_rows.unwrap_or(if backend == TextBackend::Cuda {
        CUDA_PREFILL_ROWS
    } else {
        1
    });
    let pooled_pref = if backend == TextBackend::Cuda {
        crate::family::step::inkling_pooled::inkling_pooled_preference()?
    } else {
        None
    };
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    type PooledExec = crate::family::pooled_sessions::PooledSessions<
        crate::family::step::pooled_host::PooledStepHost<
            crate::family::step::inkling_pooled::InklingPooledStep,
        >,
    >;
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    type PooledExec = SerialDecode<CpuForward>;
    // Leave cancellation and prefix boundaries with the shared worker.
    let (engine, context_limit) = planned::spawn_planned_either::<
        EitherExecutor<SerialDecode<CpuForward>, SpeculativeDecode<CpuForward, DsparkDrafter>>,
        PooledExec,
        _,
    >(1, ready_note, "Inkling", move |stages, announce| {
        let profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let t_all = std::time::Instant::now();
        stages.begin("weights");
        let draft_env = std::env::var_os("FIFI_INKLING_DSPARK_GGUF").is_some();
        let initial_park_demand = settings.resolve_honeycomb_host_demand(backend, draft_env)?;
        let context = settings.resolve_context(&model_dir, backend, &initial_park_demand)?;
        announce(context);
        let mut draft = super::configured_draft(context as usize)?;
        let t_open = std::time::Instant::now();
        let mut forward = CpuForward::open(&model_dir, context as usize)?;
        let gguf_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
        let draft_workspace = draft.as_ref().map_or(0, |draft| draft.workspace_bytes);
        if let Some(draft) = &mut draft {
            if draft.width != forward.hidden() || draft.vocab != vocab_size as usize {
                return Err(super::bad(
                    "draft hidden width or vocabulary differs from the target",
                ));
            }
            if draft.cuda && backend != TextBackend::Cuda {
                return Err(super::bad("CUDA DSpark requires a CUDA Inkling target"));
            }
            forward.prepare_draft(std::mem::take(&mut draft.taps), draft.max_drafts)?;
        }
        let grouped_draft_prefill_requested = backend == TextBackend::Cuda
            && forward.draft_window_enabled()
            && std::env::var("FIFI_INKLING_DSPARK_GROUPED_PREFILL").as_deref() == Ok("1");
        let planning_rows = if forward.draft_window_enabled() && !grouped_draft_prefill_requested {
            1
        } else {
            requested_rows
        };
        let grouped_verify_requested = backend == TextBackend::Cuda
            && forward.draft_window_enabled()
            && Switch::GroupedVerify.on();
        let device_only_kv =
            settings.device_only_kv_requested(backend, forward.draft_window_enabled());
        let cuda_native_kv_budget =
            settings.cuda_native_kv_host_budget(backend, forward.draft_window_enabled());
        let requested_park_demand = if forward.draft_window_enabled() {
            crate::family::session_park::SessionParkHostDemand::disabled()
        } else {
            initial_park_demand
        };
        let (plan, effective_park_demand) = settings.host_prefill_plan(
            &forward,
            context,
            planning_rows,
            draft_workspace,
            grouped_verify_requested,
            device_only_kv,
            cuda_native_kv_budget,
            &requested_park_demand,
        )?;
        let limits = settings.prefix_limits();
        forward.validate_tokenizer(vocab_size, &eos)?;
        let t_cuda = std::time::Instant::now();
        let pooled_init =
            (backend == TextBackend::Cuda && draft.is_none() && pooled_pref == Some(true))
                .then(|| crate::family::cell_pool::INITIAL_CELLS.min(context as usize));
        let mut forward = match backend {
            TextBackend::Cpu => forward,
            TextBackend::Cuda => {
                stages.begin("CUDA projections");
                cuda_forward(forward, plan.host_reserve, pooled_init)?
            }
        };
        let cuda_forward_ms = t_cuda.elapsed().as_secs_f64() * 1e3;
        if device_only_kv && !forward.has_resident_attention() {
            return Err(EngError::MemoryPlan(
                "Inkling device-only KV requires CUDA resident attention".into(),
            ));
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let (plan, effective_park_demand) = if cuda_native_kv_budget {
            settings.reconcile_post_cuda_host_prefill_plan(
                &forward,
                context,
                planning_rows,
                draft_workspace,
                grouped_verify_requested,
                device_only_kv,
                &effective_park_demand,
            )?
        } else {
            (plan, effective_park_demand)
        };
        let draft_digest = draft.as_ref().map(|d| d.draft_digest.clone());
        let speculator = draft
            .take()
            .map(|draft| start_draft(draft, &mut forward))
            .transpose()?;
        if grouped_verify_requested {
            let enabled = plan.grouped_verify && enable_grouped_verify(&mut forward);
            eprintln!(
                "Inkling CUDA grouped verify {}",
                serde_json::json!({"enabled": enabled, "host_workspace_admitted": plan.grouped_verify})
            );
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if grouped_draft_prefill_requested && plan.prefill_rows > 1 {
            forward.enable_grouped_draft_prefill();
        }
        let grouped = supports_grouped_prefill(&forward);
        let auto_eligible = grouped
            && explicit_rows.is_none()
            && !forward.draft_window_enabled()
            && plan.prefill_rows >= CUDA_PREFILL_ROWS;
        let prefill_rows = if grouped {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            {
                let auto = auto_eligible.then_some(planned::AutoPrefillRequest {
                    floor_rows: plan.prefill_rows,
                    max_rows: CUDA_PREFILL_ROWS_MAX,
                    plan: &plan,
                });
                forward.plan_prompt_chunk(plan.prefill_rows, auto)?
            }
            #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
            {
                plan.prefill_rows
            }
        } else {
            1
        };
        if requested_rows > 1 {
            eprintln!(
                "Inkling CUDA prefill rows {}",
                serde_json::json!({
                    "requested": requested_rows,
                    "admitted": prefill_rows,
                    "auto": auto_eligible,
                    "context": context,
                    "host_reserve_bytes": plan.host_reserve_for(prefill_rows),
                })
            );
        }
        let snapshot_shape = forward.snapshot_spec().shape()?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if backend == TextBackend::Cuda
            && speculator.is_none()
            && settings.prefix_reuse
            && forward.has_resident_attention()
        {
            let weights_hex = CpuForward::weights_identity_digest(&model_dir)?;
            let numeric_path = forward.disk_numeric_path(backend, prefill_rows, None);
            let armed = forward.arm_honeycomb_park(
                &weights_hex,
                &text_identity,
                &numeric_path,
                effective_park_demand.mode,
                settings.kv_cache.as_ref(),
                None,
            )?;
            effective_park_demand.emit_admission_log("inkling2", armed);
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = effective_park_demand;
        let direct_park_on = forward.has_direct_park_store();
        let kv_disk_cfg = crate::family::step::state_disk::resolve_kv_disk_policy(
            "inkling2",
            "FIFI_INKLING_KV_DISK",
            direct_park_on,
            std::env::var("FIFI_INKLING_KV_DISK").as_deref() == Ok("1"),
            device_only_kv,
            settings.kv_cache.as_ref(),
        )?;
        let disk_tier = if let Some(ref kv_cfg) = kv_disk_cfg {
            if speculator.is_some()
                && std::env::var("FIFI_INKLING_DSPARK_DISK").as_deref() != Ok("1")
            {
                eprintln!(
                    "inkling2: kv disk tier off: DSpark-conditioned disk persistence requires qualification (set FIFI_INKLING_DSPARK_DISK=1 to test)"
                );
                None
            } else {
                let t_digest = std::time::Instant::now();
                let weights_hex = CpuForward::weights_identity_digest(&model_dir)?;
                let weights_digest_ms = t_digest.elapsed().as_secs_f64() * 1e3;
                let numeric_path =
                    forward.disk_numeric_path(backend, prefill_rows, draft_digest.as_deref());
                let backend_tag = match backend {
                    TextBackend::Cpu => "cpu.reference",
                    TextBackend::Cuda => "cuda.single-card",
                };
                let t_disk = std::time::Instant::now();
                let tier = open_serial_disk_tier(
                    "inkling2",
                    "inkling2",
                    "inkling2.text",
                    backend_tag,
                    Some(kv_cfg),
                    settings.prefix_reuse,
                    weights_hex,
                    &text_identity,
                    &snapshot_shape,
                    context as usize,
                    &PositionEncoding::Relative,
                    1,
                    numeric_path,
                    false,
                )?;
                if profile_on {
                    let r = |v: f64| (v * 10.0).round() / 10.0;
                    eprintln!(
                        "fifi: load_profile {}",
                        serde_json::json!({
                            "family": "inkling2",
                            "phase": "serve_ready",
                            "gguf_open_ms": r(gguf_open_ms),
                            "cuda_forward_ms": r(cuda_forward_ms),
                            "weights_digest_ms": r(weights_digest_ms),
                            "kv_disk_open_ms": r(t_disk.elapsed().as_secs_f64() * 1e3),
                            "total_ms": r(t_all.elapsed().as_secs_f64() * 1e3),
                        })
                    );
                }
                tier
            }
        } else {
            None
        };
        forward.serve = Some(ServeState {
            snapshot_shape,
            prefill_rows,
            generation: 0,
        });
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if speculator.is_none() && forward.is_pooled_kv() {
            let prefix_path = forward.disk_numeric_path(backend, prefill_rows, None);
            let (pooled, session) =
                crate::family::step::inkling_pooled::open_inkling_pooled_executor(
                    forward,
                    eos,
                    vocab_size as usize,
                    prefill_rows,
                    settings.prefix_reuse && !device_only_kv,
                    prefix_path,
                    disk_tier.map(crate::family::step::state_disk::StepDiskTier::into_disk),
                )?;
            return Ok(crate::sched::worker::BuiltExecutor::Second(pooled, session));
        }
        let reuse_on = settings.prefix_reuse && !device_only_kv && !direct_park_on;
        let admit = |b| admit_host_entry_for("an Inkling prefix state", "Inkling", b);
        let executor = match speculator {
            Some(spec) => {
                let mut ex = SpeculativeDecode::new(
                    forward,
                    spec,
                    eos,
                    vocab_size as usize,
                    context as usize,
                );
                if reuse_on {
                    ex = ex.with_reuse_limits(1, None, admit, limits);
                    if let Some(tier) = disk_tier {
                        ex = ex.with_disk_tier(tier);
                    }
                }
                EitherExecutor::Spec(ex)
            }
            None => {
                let mut ex = SerialDecode::new(forward, eos, vocab_size as usize, context as usize);
                if reuse_on {
                    ex = ex.with_reuse_limits(1, None, admit, limits);
                    if let Some(tier) = disk_tier {
                        ex = ex.with_disk_tier(tier);
                    }
                }
                EitherExecutor::Plain(ex)
            }
        };
        Ok(crate::sched::worker::BuiltExecutor::First(
            executor,
            DecodeSession::default(),
        ))
    })?;
    Ok((engine, bundle, context_limit))
}

fn start_draft(
    draft: InklingDraft,
    forward: &mut CpuForward,
) -> Result<Speculator<DsparkDrafter>, EngError> {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let cap = draft.model.config().final_logit_softcap;
    let drafter = DsparkDrafter::new(draft.model);
    let drafter = if draft.cuda {
        cuda_draft(drafter, forward)?
    } else {
        drafter
    };
    if draft.cuda_head {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        forward.enable_cuda_draft_head(cap)?;
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        return Err(super::bad("CUDA draft head requires native-cuda on Linux"));
    }
    let speculator = Speculator::new(drafter, draft.max_drafts);
    Ok(if draft.adaptive_drafts {
        eprintln!("Inkling DSpark adaptive draft budget enabled");
        speculator.with_adaptive_drafts()
    } else {
        speculator
    })
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_draft(mut drafter: DsparkDrafter, forward: &CpuForward) -> Result<DsparkDrafter, EngError> {
    let cuda = forward
        .draft_cuda_context()
        .ok_or_else(|| super::bad("CUDA DSpark requires a GGUF CUDA Inkling target"))?;
    let target_credit = forward.draft_target_reserve_credit();
    drafter.enable_cuda(cuda, forward.context, |draft_credit| {
        super::cuda_projection::state_headroom(target_credit.saturating_add(draft_credit))
    })?;
    Ok(drafter)
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn cuda_draft(_: DsparkDrafter, _: &CpuForward) -> Result<DsparkDrafter, EngError> {
    Err(super::bad(
        "CUDA DSpark requires a 64-bit Linux build with native-cuda",
    ))
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_forward(
    mut forward: CpuForward,
    host_reserve: u64,
    pooled_initial_cells: Option<usize>,
) -> Result<CpuForward, EngError> {
    forward
        .enable_cuda_with_pooled(host_reserve, pooled_initial_cells)
        .map(|()| forward)
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn cuda_forward(
    _forward: CpuForward,
    _host_reserve: u64,
    _pooled_initial_cells: Option<usize>,
) -> Result<CpuForward, EngError> {
    Err(EngError::BadRequest(
        "Inkling CUDA serving requires a 64-bit Linux build with native-cuda".into(),
    ))
}

/// The prompt rows a CUDA prefill group reserves at the floor unless `FIFI_INKLING_CUDA_PREFILL_ROWS`
/// sets them; the post-KV planner may automatically scale up to [`CUDA_PREFILL_ROWS_MAX`].
pub(super) const CUDA_PREFILL_ROWS: usize = 512;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
const CUDA_PREFILL_ROWS_MAX: usize = 2048;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) fn prefill_rows(backend: TextBackend) -> Result<usize, EngError> {
    if backend != TextBackend::Cuda {
        return Ok(1);
    }
    Ok(planned::env_positive_usize("FIFI_INKLING_CUDA_PREFILL_ROWS")?.unwrap_or(CUDA_PREFILL_ROWS))
}

fn supports_grouped_prefill(forward: &CpuForward) -> bool {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    return forward.supports_grouped_prefill();
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    {
        let _ = forward;
        false
    }
}

fn enable_grouped_verify(forward: &mut CpuForward) -> bool {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    return forward.enable_grouped_verify();
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    {
        let _ = forward;
        false
    }
}

impl CpuForward {
    pub(super) fn sample_target(
        &self,
        logits: &[f32],
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let _span = self.phase_span(Work::Sampling);
        sample_logits(Self::OPERATION, logits, sampler, sampler_vocab)
    }

    fn finish_profile_step(&self, step: Step, tokens: usize) {
        if let Some(profile) = &self.phase_profile {
            profile.finish(step, self.position(), tokens);
        }
    }

    fn report_profile(&mut self, completed: bool) {
        if let Some(profile) = &mut self.phase_profile
            && let Some(receipt) = profile.take_receipt(completed)
        {
            eprintln!("Inkling GGUF phases {receipt}");
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn run_resident_profiled<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<Option<T>, EngError>,
    ) -> Result<Option<T>, EngError> {
        self.maybe_probe_decode_vram_pressure()?;
        let step = self
            .phase_profile
            .as_ref()
            .map(|p| p.begin_decode(self.position()));
        match run(self) {
            Ok(Some(out)) => {
                if let Some(step) = step {
                    self.finish_profile_step(step, 1);
                }
                Ok(Some(out))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                if let Some(step) = step {
                    self.finish_profile_step(step, 0);
                    self.report_profile(false);
                }
                Err(err)
            }
        }
    }
}

impl TokenStepper for CpuForward {
    const OPERATION: &'static str = "inkling2_text";

    /// Apple Metal Inkling paths await verified Mac runtime qualification for output constraints.
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn enforces_output_constraints(&self) -> bool {
        !self.has_metal()
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        self.maybe_probe_decode_vram_pressure()?;
        self.token(token, false).map(|_| ())
    }

    fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
        Self::set_request_budget(self, prompt_tokens, completion_limit);
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        let step = self
            .phase_profile
            .as_ref()
            .map(|p| p.begin_prefill(self.position()));
        let res = {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            if tokens.len() > 1 && self.supports_grouped_prefill() {
                self.prefill_grouped(tokens)
            } else {
                tokens.iter().try_for_each(|&t| self.feed(t))
            }
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            if tokens.len() > 1 && self.has_metal() {
                self.prefill_metal_grouped(tokens)
            } else {
                tokens.iter().try_for_each(|&t| self.feed(t))
            }
            #[cfg(not(any(
                all(feature = "native-cuda", target_os = "linux"),
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            )))]
            tokens.iter().try_for_each(|&t| self.feed(t))
        };
        if let Some(step) = step {
            self.finish_profile_step(step, 0);
            if res.is_err() {
                self.report_profile(false);
            }
        }
        res
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        self.maybe_probe_decode_vram_pressure()?;
        let step = self
            .phase_profile
            .as_ref()
            .map(|p| p.begin_decode(self.position()));
        let res = self.token(token, true)?.ok_or_else(|| EngError::Backend {
            operation: Self::OPERATION,
            message: "the output projection returned no logits".into(),
        });
        if let Some(step) = step {
            self.finish_profile_step(step, usize::from(res.is_ok()));
            if res.is_err() {
                self.report_profile(false);
            }
        }
        res
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn supports_compact_scoring(&self) -> bool {
        self.supports_grouped_prefill() && !self.draft_window_enabled()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
        use crate::family::step::stepper::{check_compact_vocab, compact_row_from_logits};
        let vocab = self.spec.unpadded_vocab_size as usize;
        check_compact_vocab(vocab, sampler_vocab)?;
        if (selected as usize) >= sampler_vocab {
            return Err(EngError::BadRequest(format!(
                "score: selected token {selected} is outside sampler_vocab {sampler_vocab}"
            )));
        }
        if let Some(row) = self.run_resident_profiled(|s| {
            s.compact_row_resident_token(token, selected, sampler_vocab)
        })? {
            return Ok(Some(row));
        }
        let logits = TokenStepper::logits(self, token)?;
        compact_row_from_logits(&logits, vocab, sampler_vocab, selected).map(Some)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn compact_batch_size(&self) -> usize {
        if !self.supports_compact_scoring() {
            return 0;
        }
        self.serve.as_ref().map_or(64, |s| s.prefill_rows).min(256)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
        self.score_grouped_batch(inputs, selected, sampler_vocab)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if sampler.allows_device_greedy()
            && let Some(next) =
                self.run_resident_profiled(|s| s.greedy_resident_token(token, sampler_vocab))?
        {
            return Ok(next);
        }
        let logits = self.logits(token)?;
        self.sample_target(&logits, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.position()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        let failed = self.is_failed();
        self.report_profile(!failed);
        if let Some(s) = &mut self.serve
            && failed
        {
            s.generation += 1;
        }
        Self::reset(self);
        Ok(())
    }

    fn keeps_full_state_in_ram(&self) -> bool {
        true
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.serve
            .as_ref()?
            .snapshot_shape
            .bytes(self.position())
            .ok()
            .map(|b| b as u64)
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let timing_on = crate::family::executor::prefix_restore_timing_enabled();
        let t_all = timing_on.then(std::time::Instant::now);
        let shape = self
            .serve
            .as_ref()
            .ok_or_else(|| super::bad("prefix keep requires an armed Inkling serve state"))?
            .snapshot_shape
            .clone();
        #[cfg(any(
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        ))]
        if self.has_native_relative_rings() {
            let t_read = timing_on.then(std::time::Instant::now);
            let kept = self.pack_device_native(&shape)?.into_single_kept();
            emit_prefix_io_log(
                true,
                "save_native",
                (kept.rows, kept.bytes()),
                ("gpu_read_us", t_read),
                None,
                t_all,
            );
            return Ok(kept);
        }
        let t_read = timing_on.then(std::time::Instant::now);
        let state = self.snapshot()?;
        let gpu_us = t_read.map_or(0, |t| t.elapsed().as_micros() as u64);
        let t_pack = timing_on.then(std::time::Instant::now);
        let kept = self
            .snapshot_spec()
            .pack_with_shape(&shape, &state, false)?
            .into_single_kept();
        emit_prefix_io_log(
            false,
            "save",
            (kept.rows, kept.bytes()),
            ("pack_us", t_pack),
            Some(("gpu_read_us", gpu_us)),
            t_all,
        );
        Ok(kept)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let timing_on = crate::family::executor::prefix_restore_timing_enabled();
        let t_all = timing_on.then(std::time::Instant::now);
        let shape = self
            .serve
            .as_ref()
            .ok_or_else(|| super::bad("prefix restore requires an armed Inkling serve state"))?
            .snapshot_shape
            .clone();
        let [bytes] = kept.parts.as_slice() else {
            return Err(EngError::Checkpoint(format!(
                "Inkling prefix state expects 1 packed buffer, got {}",
                kept.parts.len()
            )));
        };
        #[cfg(any(
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        ))]
        if self.has_native_relative_rings() {
            let t_write = timing_on.then(std::time::Instant::now);
            self.restore_device_native(&shape, kept.rows, bytes)?;
            emit_prefix_io_log(
                true,
                "restore_native",
                (kept.rows, bytes.len() as u64),
                ("gpu_write_us", t_write),
                None,
                t_all,
            );
            return Ok(());
        }
        let t_unpack = timing_on.then(std::time::Instant::now);
        let state = self
            .snapshot_spec()
            .unpack_bytes(&shape, kept.rows, bytes)?;
        let unpack_us = t_unpack.map_or(0, |t| t.elapsed().as_micros() as u64);
        let t_write = timing_on.then(std::time::Instant::now);
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if self.has_metal() {
            self.restore_metal(&state)?;
        } else {
            self.restore(&state);
        }
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        self.restore(&state);
        emit_prefix_io_log(
            false,
            "restore",
            (kept.rows, bytes.len() as u64),
            ("gpu_write_us", t_write),
            Some(("unpack_us", unpack_us)),
            t_all,
        );
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.serve.as_ref().map_or(0, |s| s.generation)
    }

    fn supports_full_snapshot(&self) -> bool {
        self.serve.is_some()
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn supports_streaming_disk_io(&self) -> bool {
        self.serve.is_some() && self.has_native_relative_rings()
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn export_sparse_slot(
        &mut self,
        skip_prefix_rows: usize,
    ) -> Result<Option<crate::family::step::state_disk::SparseSlotParts>, EngError> {
        self.export_device_sparse_slot(skip_prefix_rows)
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn begin_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
        self.begin_device_streaming_restore(positions)
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn place_streaming_chunk(&mut self, slab_offset: usize, bytes: &[u8]) -> Result<(), EngError> {
        self.place_device_streaming_chunk(slab_offset, bytes)
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn finish_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
        self.finish_device_streaming_restore(positions)
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn abort_streaming_restore(&mut self) {
        self.abort_device_streaming_restore();
    }

    fn export_snapshot(&mut self) -> Result<Option<StateSnapshot>, EngError> {
        let Some(shape) = self.serve.as_ref().map(|s| s.snapshot_shape.clone()) else {
            return Ok(None);
        };
        #[cfg(any(
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        ))]
        if self.has_native_relative_rings() {
            return self.pack_device_native(&shape).map(Some);
        }
        let state = self.snapshot()?;
        self.snapshot_spec()
            .pack_with_shape(&shape, &state, true)
            .map(Some)
    }

    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        if self.serve.is_none() {
            return Err(super::bad(
                "snapshot import requires an armed Inkling serve state",
            ));
        }
        #[cfg(any(
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        ))]
        if self.has_native_relative_rings() {
            let expected_shape = self.snapshot_spec().shape()?;
            if snap.shape() != &expected_shape {
                return Err(super::bad(
                    "Inkling snapshot shape does not match active load",
                ));
            }
            return self.restore_device_native(&expected_shape, snap.fed(), snap.buffer());
        }
        let state = self.snapshot_spec().unpack(snap)?;
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if self.has_metal() {
            return self.restore_metal(&state);
        }
        self.restore(&state);
        Ok(())
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        self.serve.as_ref().map(|s| s.prefill_rows)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn stepper_prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        match &self.weights {
            super::cpu_weights::Weights::Gguf(weights) => weights.prefill_bank_report(),
            _ => None,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        match &self.weights {
            super::cpu_weights::Weights::Gguf(weights) => weights.moe_heat_report(),
            _ => None,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        match &self.weights {
            super::cpu_weights::Weights::Gguf(weights) => weights.moe_evict_report(),
            _ => None,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn on_turn_end(&mut self, _aborted: bool) {
        self.on_serve_turn_end();
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn idle_work_pending(&self) -> bool {
        self.idle_moe_evict_pending()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn idle_work_step(&mut self) {
        self.idle_moe_evict_step();
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn direct_park_store(&self) -> Option<&crate::family::session_park::SessionParkStore> {
        self.park.as_ref()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn direct_park_set_tenant_scope(&mut self, scope: Option<&str>) {
        if let Some(park) = self.park.as_mut() {
            park.set_tenant_scope(scope);
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn direct_park_save(
        &mut self,
        key: &[u32],
        kind: crate::family::session::SaveKind,
    ) -> Result<bool, EngError> {
        self.direct_park_save_impl(key, kind)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn direct_park_restore(&mut self, p: &[u32], tip: usize) -> Result<Option<usize>, EngError> {
        self.direct_park_restore_impl(p, tip)
    }

    fn kv_dtype_label(&self) -> Option<String> {
        let (l, g, _) = self.device_kv_formats_and_transform();
        Some(crate::family::kv_format::KvFormat::pair_label(l, g))
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.device_kv_formats_and_transform().2
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn residency_degradation(&self) -> Option<String> {
        match &self.weights {
            super::cpu_weights::Weights::Gguf(w) => w.cuda()?.degradation(),
            _ => None,
        }
    }
}

pub(crate) struct TextSettings {
    /// Explicit context override (`config.context_limit` or `FIFI_INKLING_CONTEXT_TOKENS`).
    /// `None` plans from the model maximum and available memory on CUDA (or `DEFAULT_TEXT_CONTEXT`
    /// on the CPU reference backend).
    pub(crate) context: Option<u32>,
    pub(crate) prefix_reuse: bool,
    pub(crate) kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
}

pub(crate) struct InklingDraft {
    pub(super) model: DsparkGguf,
    pub(super) cuda: bool,
    pub(super) cuda_head: bool,
    pub(super) adaptive_drafts: bool,
    pub(super) taps: Vec<usize>,
    pub(super) max_drafts: usize,
    pub(super) width: usize,
    pub(super) vocab: usize,
    pub(crate) workspace_bytes: u64,
    pub(super) draft_digest: String,
}

/// The longest context whose host state is small enough to start without a host memory plan.
const UNPLANNED_TEXT_CONTEXT: u32 = 128;

impl TextSettings {
    fn prefix_limits(&self) -> StoreLimits {
        let on = usize::from(self.prefix_reuse);
        StoreLimits {
            roots: on,
            entries: on * 2,
        }
    }

    fn device_only_kv_requested(&self, backend: TextBackend, drafting: bool) -> bool {
        backend == TextBackend::Cuda
            && !self.prefix_reuse
            && !drafting
            && Switch::CudaDeviceOnlyKv.on()
            && Switch::ResidentAttention.on()
    }

    fn cuda_native_kv_host_budget(&self, backend: TextBackend, drafting: bool) -> bool {
        backend == TextBackend::Cuda && !drafting && Switch::ResidentAttention.on()
    }

    fn resolve_honeycomb_host_demand(
        &self,
        backend: TextBackend,
        drafting: bool,
    ) -> Result<crate::family::session_park::SessionParkHostDemand, EngError> {
        let eligible = backend == TextBackend::Cuda
            && !drafting
            && self.prefix_reuse
            && Switch::ResidentAttention.on();
        crate::family::session_park::SessionParkHostDemand::resolve_direct_mixed_cuda(
            eligible,
            "FIFI_INKLING_KV_DISK",
        )
    }

    fn dual_kv_host_copies(
        &self,
        backend: TextBackend,
        head_dim: u64,
        park_demand: &crate::family::session_park::SessionParkHostDemand,
    ) -> Result<(u64, u64), EngError> {
        if self.device_only_kv_requested(backend, false) {
            return Ok((0, 0));
        }
        let limits = self.prefix_limits();
        let prefix_copies = (limits.roots + limits.entries) as u64;
        if self.cuda_native_kv_host_budget(backend, false) {
            let working_copy = u64::from(!Switch::ResidentToken.on());
            if park_demand.replaces_legacy_prefix_store {
                return Ok((working_copy, park_demand.total_host_bytes));
            }
            let scaled_prefix = cuda_native_prefix_f32_copy_equiv(head_dim, prefix_copies)?;
            return Ok((working_copy + scaled_prefix, 0));
        }
        Ok(if park_demand.replaces_legacy_prefix_store {
            (1, park_demand.total_host_bytes)
        } else {
            (1 + prefix_copies, 0)
        })
    }

    fn resolve_context(
        &self,
        model_dir: &Path,
        backend: TextBackend,
        park_demand: &crate::family::session_park::SessionParkHostDemand,
    ) -> Result<u32, EngError> {
        let (spec, weight_bytes) = CpuForward::inspect_spec(model_dir)?;
        if let Some(explicit) = self.context {
            return spec.kv_plan(explicit).map(|_| explicit);
        }
        if backend != TextBackend::Cuda || std::env::var_os("FIFI_INKLING_DSPARK_GGUF").is_some() {
            return Ok(super::DEFAULT_TEXT_CONTEXT.min(spec.model_max_length));
        }
        let visits = spec.visits();
        let g = visits
            .iter()
            .filter(|v| v.attention == super::Attention::Global)
            .count() as u64;
        let t = visits.len() as u64;
        let (copies, extra_host_fixed_bytes) =
            self.dual_kv_host_copies(backend, spec.head_dim, park_demand)?;
        let shape = planned::DualKvShape {
            trained: spec.model_max_length,
            default_ctx: super::DEFAULT_TEXT_CONTEXT,
            global_visits: g,
            local_visits: t - g,
            total_visits: t,
            kv_heads: spec.num_key_value_heads,
            head_dim: spec.head_dim,
            swa_kv_heads: spec.swa_num_key_value_heads,
            swa_head_dim: spec.swa_head_dim,
            window: u64::from(spec.sliding_window_size.min(spec.model_max_length)),
            copies,
            extra_host_fixed_bytes,
            weight_bytes,
        };
        Ok(planned::plan_dual_kv_probed(
            super::FAMILY,
            shape,
            "Inkling text state",
            "Inkling",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn host_prefill_plan(
        &self,
        forward: &CpuForward,
        context: u32,
        requested_rows: usize,
        draft_workspace: u64,
        grouped_verify_requested: bool,
        device_only_kv: bool,
        cuda_native_kv_budget: bool,
        park_demand: &crate::family::session_park::SessionParkHostDemand,
    ) -> Result<
        (
            planned::HostPrefillPlan,
            crate::family::session_park::SessionParkHostDemand,
        ),
        EngError,
    > {
        let working_resident_kv =
            device_only_kv || (cuda_native_kv_budget && Switch::ResidentToken.on());
        let working_state_bytes = forward.host_state_bytes(working_resident_kv)?;
        let prefix_bounds = if cuda_native_kv_budget {
            forward.planned_cuda_prefix_entry_bounds()?
        } else {
            let entry_bytes = forward.host_state_bytes(false)?;
            (entry_bytes, entry_bytes)
        };
        self.admit_host_prefill_plan(
            forward,
            context,
            requested_rows,
            draft_workspace,
            grouped_verify_requested,
            working_state_bytes,
            prefix_bounds,
            park_demand,
        )
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    fn reconcile_post_cuda_host_prefill_plan(
        &self,
        forward: &CpuForward,
        context: u32,
        requested_rows: usize,
        draft_workspace: u64,
        grouped_verify_requested: bool,
        device_only_kv: bool,
        park_demand: &crate::family::session_park::SessionParkHostDemand,
    ) -> Result<
        (
            planned::HostPrefillPlan,
            crate::family::session_park::SessionParkHostDemand,
        ),
        EngError,
    > {
        let native_rings = forward.has_native_relative_rings();
        let working_resident_kv = device_only_kv
            || (native_rings && Switch::ResidentToken.on() && !forward.has_evicted_experts());
        let working_state_bytes = forward.host_state_bytes(working_resident_kv)?;
        let entry_bytes = if native_rings {
            forward.actual_prefix_entry_bytes()?
        } else {
            forward.host_state_bytes(false)?
        };
        self.admit_host_prefill_plan(
            forward,
            context,
            requested_rows,
            draft_workspace,
            grouped_verify_requested,
            working_state_bytes,
            (entry_bytes, entry_bytes),
            park_demand,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_host_prefill_plan(
        &self,
        forward: &CpuForward,
        context: u32,
        requested_rows: usize,
        draft_workspace: u64,
        grouped_verify_requested: bool,
        working_state_bytes: u64,
        prefix_bounds: (u64, u64),
        park_demand: &crate::family::session_park::SessionParkHostDemand,
    ) -> Result<
        (
            planned::HostPrefillPlan,
            crate::family::session_park::SessionParkHostDemand,
        ),
        EngError,
    > {
        let prefix_limits = self.prefix_limits();
        // The draft proposal finishes before the target opens its verification window.
        let verify_bytes = forward.window_workspace_bytes()?;
        let window_bytes = verify_bytes.max(draft_workspace);
        let state_needs_admission = context > UNPLANNED_TEXT_CONTEXT
            || self.prefix_reuse
            || window_bytes != 0
            || park_demand.replaces_legacy_prefix_store;
        let admit_with_demand = |demand: &crate::family::session_park::SessionParkHostDemand| {
            let max_state = host_state_budget_for_kv(
                working_state_bytes,
                prefix_bounds.1,
                prefix_limits,
                demand,
            )?;
            match planned::admit_host_state(
                "Inkling text state",
                "Inkling",
                max_state,
                window_bytes,
                state_needs_admission,
                requested_rows > 1,
            ) {
                Ok(admitted) => Ok((max_state, admitted)),
                Err(EngError::MemoryPlan(_))
                    if prefix_bounds.0 < prefix_bounds.1
                        && !demand.replaces_legacy_prefix_store
                        && (prefix_limits.roots + prefix_limits.entries) > 0 =>
                {
                    let min_state = host_state_budget_for_kv(
                        working_state_bytes,
                        prefix_bounds.0,
                        prefix_limits,
                        demand,
                    )?;
                    let admitted = planned::admit_host_state(
                        "Inkling text state",
                        "Inkling",
                        min_state,
                        window_bytes,
                        state_needs_admission,
                        requested_rows > 1,
                    )?;
                    Ok((min_state, admitted))
                }
                Err(err) => Err(err),
            }
        };
        let (effective_demand, state_bytes, (mut plan, capacity)) = match admit_with_demand(
            park_demand,
        ) {
            Ok((state_bytes, admitted)) => (*park_demand, state_bytes, admitted),
            Err(EngError::MemoryPlan(reason)) if park_demand.auto_fallback_eligible() => {
                eprintln!(
                    "inkling2: Honeycomb auto host admission deferred ({reason}); falling back to legacy PrefixStore"
                );
                let fallback = crate::family::session_park::SessionParkHostDemand::disabled();
                let (fallback_bytes, admitted) = admit_with_demand(&fallback)?;
                (fallback, fallback_bytes, admitted)
            }
            Err(err) => return Err(err),
        };
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(capacity) = capacity {
            if grouped_verify_requested {
                let extra = forward.grouped_verify_workspace_bytes()?;
                if let Some(host_reserve) = planned::fit_grouped_verify(
                    state_bytes,
                    draft_workspace,
                    verify_bytes,
                    extra,
                    capacity,
                ) {
                    plan.grouped_verify = true;
                    plan.host_reserve = host_reserve;
                }
            }
            if requested_rows > 1 {
                plan.admit_prefill(
                    requested_rows,
                    forward.context,
                    super::cuda_projection::gguf::attention::prefill::host_reserve(),
                    forward.prefill_workspace_bytes_per_row()?,
                    capacity,
                );
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = (&mut plan, capacity, grouped_verify_requested, state_bytes);
        Ok((plan, effective_demand))
    }
}

fn host_state_budget_for_kv(
    working_state_bytes: u64,
    prefix_entry_bytes: u64,
    prefix_limits: StoreLimits,
    park_demand: &crate::family::session_park::SessionParkHostDemand,
) -> Result<u64, EngError> {
    if park_demand.replaces_legacy_prefix_store {
        working_state_bytes
            .checked_add(park_demand.total_host_bytes)
            .ok_or_else(|| EngError::MemoryPlan("Inkling Honeycomb host reserve overflows".into()))
    } else {
        let prefix_copies = (prefix_limits.roots + prefix_limits.entries) as u64;
        let prefix_bytes = prefix_entry_bytes
            .checked_mul(prefix_copies)
            .ok_or_else(|| EngError::MemoryPlan("Inkling host state size overflows".into()))?;
        working_state_bytes
            .checked_add(prefix_bytes)
            .ok_or_else(|| EngError::MemoryPlan("Inkling host state size overflows".into()))
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn cuda_native_prefix_f32_copy_equiv(head_dim: u64, prefix_copies: u64) -> Result<u64, EngError> {
    use crate::family::kv_format::KvTransformMeta;
    use crate::kernels::cuda::resident::relative_attention::{
        RelativeKvFormat, inkling_kv_candidates,
    };
    if prefix_copies == 0 {
        return Ok(0);
    }
    let tx = KvTransformMeta::parse_env_for_head_dim("FIFI_KV_HADAMARD", head_dim, false)?;
    let candidates = inkling_kv_candidates(tx)?;
    let equiv = candidates
        .iter()
        .map(|cand| match cand {
            RelativeKvFormat::F32 => prefix_copies,
            RelativeKvFormat::F16 => prefix_copies.div_ceil(2),
            RelativeKvFormat::Int8 => prefix_copies.div_ceil(3),
        })
        .min()
        .unwrap_or(prefix_copies);
    Ok(equiv)
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn cuda_native_prefix_f32_copy_equiv(_head_dim: u64, prefix_copies: u64) -> Result<u64, EngError> {
    Ok(prefix_copies)
}

#[cfg(test)]
mod disk_identity_tests {
    use super::super::TextBackend;
    use super::super::cpu_forward::{TextMath, format_disk_numeric_path};
    use super::{Switch, TextSettings};

    #[test]
    fn disk_numeric_path_isolates_distinct_prefill_row_geometries() {
        let math: TextMath = serde_json::from_value(serde_json::json!({
            "d_rel": 16,
            "rel_extent": 64,
            "sconv_kernel_size": 4,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "log_scaling_n_floor": 256,
            "log_scaling_alpha": 0.1,
            "final_logit_softcapping": 30.0,
            "mlp_gate_softcap": 30.0,
            "mlp_up_softcap": 30.0,
            "route_scale": 1.0,
            "q_bias": false,
            "o_bias": false,
            "attn_res_normalize_values": false,
            "use_value_norm_no_gamma": false,
            "use_gate_bias": false
        }))
        .expect("TextMath json");
        let p128 = format_disk_numeric_path(TextBackend::Cuda, 128, &math, "off");
        let p256 = format_disk_numeric_path(TextBackend::Cuda, 256, &math, "off");
        let p256_again = format_disk_numeric_path(TextBackend::Cuda, 256, &math, "off");
        let p512 = format_disk_numeric_path(TextBackend::Cuda, 512, &math, "off");
        assert_eq!(p256, p256_again);
        assert_ne!(p128, p256);
        assert_ne!(p256, p512);
        assert!(p256.contains("prefill_rows=256"), "{p256}");
    }

    #[test]
    fn device_only_kv_decision_respects_backend_prefix_reuse_and_drafting() {
        let base = TextSettings {
            context: Some(4096),
            prefix_reuse: false,
            kv_cache: None,
        };
        let expected_cuda = Switch::CudaDeviceOnlyKv.on() && Switch::ResidentAttention.on();
        assert_eq!(
            base.device_only_kv_requested(TextBackend::Cuda, false),
            expected_cuda
        );
        assert!(!base.device_only_kv_requested(TextBackend::Cuda, true));
        assert!(!base.device_only_kv_requested(TextBackend::Cpu, false));

        let reuse = TextSettings {
            prefix_reuse: true,
            ..base
        };
        assert!(!reuse.device_only_kv_requested(TextBackend::Cuda, false));
    }

    #[test]
    fn kv_disk_policy_rejects_conflict_with_direct_park_and_supersedes_kv_cache() {
        let resolve =
            |park, env_on, dev_only, kv: Option<&crate::family::kv_disk::KvCacheSettings>| {
                crate::family::step::state_disk::resolve_kv_disk_policy(
                    "inkling2",
                    "FIFI_INKLING_KV_DISK",
                    park,
                    env_on,
                    dev_only,
                    kv,
                )
            };
        let kv = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: Some(std::path::PathBuf::from("/tmp/nvme-park")),
            quota_bytes: Some(1 << 30),
        };
        assert!(resolve(true, true, false, None).is_err());
        assert!(resolve(true, true, false, Some(&kv)).is_err());
        assert!(resolve(true, false, false, Some(&kv)).unwrap().is_none());
        assert!(resolve(false, true, false, None).unwrap().is_some());
        assert!(resolve(false, false, false, Some(&kv)).unwrap().is_some());
        assert!(resolve(false, true, true, Some(&kv)).unwrap().is_none());
    }

    #[test]
    fn cuda_native_kv_host_budget_respects_backend_and_drafting() {
        let base = TextSettings {
            context: Some(131_072),
            prefix_reuse: true,
            kv_cache: None,
        };
        assert!(!base.device_only_kv_requested(TextBackend::Cuda, false));
        assert_eq!(
            base.cuda_native_kv_host_budget(TextBackend::Cuda, false),
            Switch::ResidentAttention.on()
        );
        assert!(!base.cuda_native_kv_host_budget(TextBackend::Cuda, true));
        assert!(!base.cuda_native_kv_host_budget(TextBackend::Cpu, false));
    }

    #[test]
    fn host_state_budget_for_kv_uses_native_prefix_entry_bytes_and_honors_honeycomb() {
        use crate::family::prefix::StoreLimits;
        use crate::family::session_park::SessionParkHostDemand;

        let limits = StoreLimits {
            roots: 1,
            entries: 2,
        };
        let legacy = SessionParkHostDemand::disabled();
        // 128K Inkling-2 Int8G32 native rings: ~12.58 MiB non-KV working state + 3 * ~2.384 GB
        // packed entries (vs 36.31 GB when four F32 host KV copies were reserved).
        let working_resident = 12_582_912u64;
        let native_entry = 2_384_068_608u64;
        let total =
            super::host_state_budget_for_kv(working_resident, native_entry, limits, &legacy)
                .expect("native prefix budget");
        assert_eq!(total, working_resident + 3 * native_entry);
        assert!(total < 8 * (1 << 30));

        // Honeycomb replaces the 3 legacy PrefixStore entries with its bounded host demand.
        let honeycomb = SessionParkHostDemand {
            mode: crate::family::session_park::SessionParkMode::DirectMixed,
            park_budget_bytes: 16 << 30,
            staging_bytes: 64 << 20,
            total_host_bytes: (16 << 30) + (64 << 20),
            replaces_legacy_prefix_store: true,
            explicit_env_override: false,
            activation: "test",
        };
        let hc_total =
            super::host_state_budget_for_kv(working_resident, native_entry, limits, &honeycomb)
                .expect("honeycomb budget");
        assert_eq!(hc_total, working_resident + honeycomb.total_host_bytes);
    }

    #[test]
    fn dual_kv_host_copies_avoids_phantom_four_copy_budget_when_resident() {
        use crate::family::session_park::{SessionParkHostDemand, SessionParkMode};

        let settings = TextSettings {
            context: None,
            prefix_reuse: true,
            kv_cache: None,
        };
        let legacy = SessionParkHostDemand::disabled();
        let (copies, extra) = settings
            .dual_kv_host_copies(TextBackend::Cpu, 128, &legacy)
            .expect("cpu dual kv copies");
        assert_eq!((copies, extra), (4, 0));

        let honeycomb = SessionParkHostDemand {
            mode: SessionParkMode::DirectMixed,
            park_budget_bytes: 4 << 30,
            staging_bytes: 32 << 20,
            total_host_bytes: (4 << 30) + (32 << 20),
            replaces_legacy_prefix_store: true,
            explicit_env_override: false,
            activation: "test",
        };
        let (hc_copies, hc_extra) = settings
            .dual_kv_host_copies(TextBackend::Cuda, 128, &honeycomb)
            .expect("cuda honeycomb dual kv copies");
        if settings.cuda_native_kv_host_budget(TextBackend::Cuda, false)
            && Switch::ResidentToken.on()
        {
            assert_eq!((hc_copies, hc_extra), (0, honeycomb.total_host_bytes));
        }
    }
}
