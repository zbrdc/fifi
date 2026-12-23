//! Unified serving launcher for `nemotron_h_moe` GGUF models.
//!
//! - On CUDA Linux (`native-cuda`), launches directly onto Fifi's shared [`LoopStep`] +
//!   [`CardDevice`] + [`serial_reuse_gguf_disk_with_lattice`] stack (`HostStoreDisk`
//!   `step-state-v2`, `ResourceLedger`, `RecurrentKind::Mamba`, `PositionEncoding::None`) with
//!   zero custom `ExecutorOps` implementation.
//! - On non-CUDA hosts, serves through `SerialDecode<Step>` (CPU reference oracle).

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
use std::path::Path;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use std::{path::PathBuf, rc::Rc, sync::Arc, time::Instant};

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
pub(crate) use crate::family::executor::StartedEngine;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::{
    engine_announce::{bounded_context, spawn_planned_engine},
    kv_disk::KvCacheSettings,
    project::cuda::{CudaWeights, served_admission},
    step::{
        attend,
        card_device::{CardDevice, acquire_card_guard, embed_table_keep_free},
        delta,
        dormant_exec::StepPlanSpec,
        expert_store,
        layout::{PositionEncoding, RecurrentKind},
        loop_shape::LoopShape,
        loop_step::step::{LoopStep, MAX_SPLITS, Routing, StepSpec},
        mamba, moe,
        prefill_geometry::PrefillGeometry,
        recipe::{dense_tensors, gate_fuses, tensors},
        stepper::serial_reuse_gguf_disk_with_lattice,
    },
};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::CudaContext;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::sched::worker::Engine;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::tokenizer::TokenizerIdentity;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::weights::{GgufLimits, GgufWeights};
use crate::{EngError, sched::worker::ReadyNote};

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use super::{ARCH, BlockKind, FAMILY, NemotronHMoeSpec};

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
use super::{
    FAMILY,
    step::Step,
    weights::{Weights, select_gguf},
};

/// Builds a shared [`StepSpec`] for a `nemotron_h_moe` hybrid Mamba-2 / NoPE GQA / ReLU² MoE
/// GGUF specification (`RecurrentKind::Mamba`, `rot_dims = 0`), keeping family construction out of
/// shared `loop_step/step.rs`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn step_spec_from_nemotron_h_moe(
    spec: &NemotronHMoeSpec,
    q8_kv: bool,
) -> Result<StepSpec, EngError> {
    spec.validate()?;
    let mamba_dims = mamba::MambaDims {
        num_heads: spec.ssm_num_heads,
        head_dim: spec.ssm_head_dim(),
        state_size: spec.ssm_state_size,
        n_groups: spec.ssm_group_count,
        conv_kernel: spec.ssm_conv_kernel,
        eps: spec.rms_eps,
        time_step_min: spec.time_step_min,
    };
    mamba_dims.validate()?;
    let layers = spec.recipe_layers();
    let row_splits = if q8_kv {
        crate::kernels::cuda::resident::attn_decode::AttnSplit::Q8.max_splits
    } else {
        MAX_SPLITS
    };
    let attn_dims = attend::Dims {
        heads: spec.attention_heads,
        kv_heads: spec.kv_heads,
        head_dim: spec.head_dim,
        scale: 1.0 / (spec.head_dim as f32).sqrt(),
        eps: spec.rms_eps,
        rot_dims: 0,
        freq_base: 10_000.0,
        row_splits,
    };
    let delta_dims = delta::Dims {
        key_heads: 0,
        key_dim: 0,
        value_heads: 0,
        value_dim: 0,
        conv_kernel: 1,
        conv_dim: 0,
    };
    let shape = LoopShape {
        hidden: spec.hidden_size,
        feed_forward: spec.moe_intermediate_size,
        heads_q: spec.attention_heads,
        heads_kv: spec.kv_heads,
        head_dim: spec.head_dim,
        delta_key_heads: 0,
        delta_key_dim: 0,
        delta_value_heads: 0,
        delta_value_dim: 0,
        conv_kernel: spec.ssm_conv_kernel,
        vocab: spec.vocab_size,
        context: spec.context_length as usize,
        eps: spec.rms_eps,
    };
    let plan_spec = StepPlanSpec::with_geometry(
        ARCH,
        spec.mamba_count(),
        mamba_dims.ring_floats(),
        mamba_dims.record_floats(),
        spec.attention_count(),
        spec.attention_heads,
        spec.kv_heads,
        spec.head_dim,
        q8_kv,
        (0, [0; 4], 10_000.0, 1.0, spec.context_length as usize),
    )
    .with_recurrent_kind(RecurrentKind::Mamba)
    .with_layers_of(&layers)?;
    let has_moe = spec.moe_count() > 0;
    let floor = if spec.norm_topk_prob { 1e-20 } else { 1.0 };
    Ok(StepSpec {
        family: ARCH,
        shape,
        routing: Routing {
            pre_scale: 1.0,
            iterations: 1,
            fixed_identity: true,
        },
        layers,
        experts: has_moe.then_some((spec.expert_count, spec.expert_used_count)),
        gated_shared: false,
        dense_ff: 0,
        shared_ff: spec.shared_expert_intermediate_size,
        has_gate: false,
        delta_dims,
        attn_dims,
        attn_slot_dims: Vec::new(),
        attn_slot_window: Vec::new(),
        inv_freq: vec![1.0; (spec.head_dim / 2).max(1)],
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: Some(mamba_dims),
        ungated_moe_rule: has_moe.then_some(moe::SigmoidRule::Host {
            floor,
            scale: spec.routed_scaling_factor,
        }),
        plan_spec,
    })
}

/// Starts a `nemotron_h_moe` hybrid Mamba-2 / NoPE GQA / ungated ReLU² MoE checkpoint on the
/// unified CUDA [`LoopStep`] + [`CardDevice`] path with `HostStoreDisk` (`step-state-v2`) and
/// `ResourceLedger`. Converts GGUF `blk.{i}.ssm_a` (`-exp(A_log)`) to `A_log` once at upload time.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_cuda_engine(
    file: PathBuf,
    limits: GgufLimits,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    sampler_vocab: usize,
    text_identity: TokenizerIdentity,
    kv_cache: Option<KvCacheSettings>,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    geometry: PrefillGeometry,
) -> Result<(Engine, u32), EngError> {
    let header = crate::weights::shared_header(&file, limits.max_header_bytes)?;
    let spec = NemotronHMoeSpec::from_header_file(&header, &file)?;
    bounded_context(FAMILY, context_limit, spec.context_length)?;
    geometry.check_capacity(spec.hidden_size)?;
    let mut guard = acquire_card_guard()?;
    let requested = context_limit.map(|v| v as usize);
    let piece = geometry.piece_rows;
    let vocab = spec.vocab_size;
    let hidden = spec.hidden_size;
    let pos_enc = PositionEncoding::None;

    spawn_planned_engine(piece, ready_note, "the card", move |stages, announce| {
        let began = Instant::now();
        let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
        let gguf = Arc::new(GgufWeights::open_any_type(&file, limits, None)?);
        let model_layers = spec.recipe_layers();
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim);
        let (keep_free, _) = embed_table_keep_free(&gguf, true);
        let (mut loaded, _plan) = expert_store::load_planned_native_dense(
            ARCH,
            &ctx,
            &gguf,
            &model_layers,
            &all_names,
            &dense,
            &fuses,
            keep_free,
            &["FIFI_HOST_EXPERT_BYTES"],
        )?;
        // Convert GGUF ssm_a = -exp(A_log) -> A_log once on upload (zero runtime overhead).
        for (i, kind) in spec.blocks.iter().enumerate() {
            if *kind == BlockKind::Mamba {
                let name = format!("blk.{i}.ssm_a");
                loaded.map_raw_f32(&ctx, &name, |idx, a| {
                    if !a.is_finite() || a >= 0.0 {
                        return Err(EngError::Checkpoint(format!(
                            "{FAMILY}: {name}[{idx}] = {a}; expected strictly negative finite -exp(A_log)"
                        )));
                    }
                    Ok((-a).ln())
                })?;
            }
        }
        guard.commit();
        let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
        let mut expert_store = None;
        let init = step_spec_from_nemotron_h_moe(&spec, false)?;
        let mut step = LoopStep::open_spec_planned(
            Rc::clone(&ctx),
            loaded,
            init.plan_spec,
            spec.context_length as usize,
            requested,
            keep_free,
            1,
            true,
            &mut expert_store,
            piece,
            |q8| step_spec_from_nemotron_h_moe(&spec, q8),
        )?;
        step.configure_dormant_identity(gguf.header(), true)?;
        let numeric_path = step.numeric_path();
        let rows = step.cache_rows();
        let kv_fmt = step.kv_format_label();
        let (kv_pair, kv_tx_id) = step.resolved_kv_identity();
        stages.publish_kv_identity(kv_pair, kv_tx_id);
        let device = CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0)?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let (plain, session) = serial_reuse_gguf_disk_with_lattice(
            device,
            eos,
            sampler_vocab,
            rows,
            piece,
            1,
            FAMILY,
            "step.nemotron_h_moe",
            kv_cache.as_ref(),
            prefix_reuse,
            &file,
            &header,
            &text_identity,
            &pos_enc,
            numeric_path,
        )?;
        eprintln!(
            "{ARCH} cuda: ready in {:.1} s; kv={kv_fmt} mamba={} moe={} attn={} (serial, prefix_reuse={prefix_reuse}) serves {rows} positions",
            began.elapsed().as_secs_f64(),
            spec.mamba_count(),
            spec.moe_count(),
            spec.attention_count(),
        );
        Ok((plain, session))
    })
}

/// Non-CUDA reference host engine using shared `SerialDecode<Step>` directly (zero custom
/// `ExecutorOps` wrapper).
#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn start_engine(
    model_dir: &Path,
    requested_context: Option<u32>,
    _prefix_reuse: bool,
    _kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, bool), EngError> {
    use crate::family::{
        engine_announce::bounded_context, executor::SerialDecode, session::DecodeSession,
    };
    use crate::sched::worker::spawn_engine_noted;
    use crate::tokenizer::gguf::bundle_from_gguf_for;

    let file = select_gguf(model_dir)?;
    let bundle = bundle_from_gguf_for(&file, crate::family::QWEN_PROTOCOL)?;
    let (sampler_vocab, eos) = (
        bundle.vocab_size() as usize,
        bundle.eos_token_ids().to_vec(),
    );
    let weights = Weights::open(&file)?;
    let trained = weights.spec().context_length;
    let limit = bounded_context(FAMILY, requested_context, trained)?;
    let engine = spawn_engine_noted(1, ready_note, move |_| {
        let step = Step::open(weights, limit as usize)?;
        Ok((
            SerialDecode::new(step, eos, sampler_vocab, limit as usize),
            DecodeSession::default(),
        ))
    })?;
    Ok((
        StartedEngine {
            engine,
            bundle,
            context_limit: limit,
        },
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::FAMILY;
    use super::super::step::Step;
    use super::super::weights::Weights;
    use crate::family::kv_disk::DiskOwner;
    use crate::family::kv_disk::KvCacheSettings;
    use crate::family::session::{DecodeSession, POOLED_PREFIX_LIMITS, SaveKind, TokenStepper};
    use crate::family::step::state_disk::HostSnapshotReuse;
    use crate::tokenizer::TokenizerIdentity;

    #[test]
    fn disk_prefix_reuse_cold_reopen_and_tenant_isolation() {
        let model_dir = tempfile::tempdir().unwrap();
        let cache_dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(cache_dir.path(), std::fs::Permissions::from_mode(0o700))
                .unwrap();
        }
        let gguf_path = model_dir.path().join("tiny.gguf");
        let min_pos = crate::family::kv_disk::MIN_POSITIONS;
        let ctx = (min_pos + 16) as u32;
        super::super::step::tests::write_tiny_gguf_with_ctx(&gguf_path, -0.5, ctx);

        let text_id = TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let open_pair = || {
            let weights = Weights::open(&gguf_path).unwrap();
            let mut step = Step::open(weights, ctx as usize).unwrap();
            let kv = KvCacheSettings {
                enabled: Some(true),
                dir: Some(cache_dir.path().to_path_buf()),
                quota_bytes: Some(128 * 1024 * 1024),
            };
            let mut reuse = HostSnapshotReuse::open_explicit(
                FAMILY,
                FAMILY,
                "step.nemotron_h_moe",
                "cpu.reference",
                Some(&kv),
                true,
                "nemotron-h-moe-test-weights".to_string(),
                &text_id,
                step.state_layout(),
                "f32.host".to_string(),
                POOLED_PREFIX_LIMITS,
            )
            .unwrap();
            let ledger = step.resource_ledger_arc();
            reuse.attach_resource_ledger(&ledger);
            step.reset().unwrap();
            (step, reuse, DecodeSession::default())
        };

        let prefix: Vec<u32> = (0..(min_pos + 1)).map(|i| (i % 15) as u32).collect();
        let mut full_prompt = prefix.clone();
        full_prompt.push(7);
        full_prompt.push(9);
        {
            let (mut step, mut reuse, mut st) = open_pair();
            assert!(reuse.has_disk_tier());
            assert!(reuse.shared_disk_budget().is_some());
            reuse.set_tenant_scope(Some("tenant-a"));
            st.prefill(&mut step, &prefix, ctx as usize).unwrap();
            let fed = step.fed();
            assert!(
                reuse
                    .save(&st, fed, &prefix, SaveKind::Tip, FAMILY, || {
                        step.export_state_snapshot()
                    })
                    .unwrap()
            );

            // Tenant isolation: tenant-b must not see tenant-a's cached hybrid state.
            st.reset(&mut step).unwrap();
            reuse.set_tenant_scope(Some("tenant-b"));
            assert_eq!(
                reuse
                    .restore(&mut st, &full_prompt, |snap| step
                        .import_state_snapshot(snap))
                    .unwrap(),
                0
            );
            assert_eq!(step.fed(), 0);

            // Same tenant restores the exact saved position.
            reuse.set_tenant_scope(Some("tenant-a"));
            assert_eq!(
                reuse
                    .restore(&mut st, &full_prompt, |snap| step
                        .import_state_snapshot(snap))
                    .unwrap(),
                prefix.len()
            );
            assert_eq!(step.fed(), prefix.len() - 1);
            assert_eq!(st.pending(), Some(*prefix.last().unwrap()));

            reuse.spill_entry_now(&prefix, SaveKind::Tip);
            reuse.drain_disk();
        }
        assert!(
            std::fs::read_dir(cache_dir.path())
                .unwrap()
                .next()
                .is_some()
        );

        let oracle_logits = {
            let weights = Weights::open(&gguf_path).unwrap();
            let mut oracle = Step::open(weights, ctx as usize).unwrap();
            for &tok in &full_prompt[..full_prompt.len() - 1] {
                oracle.feed(tok).unwrap();
            }
            oracle.logits(*full_prompt.last().unwrap()).unwrap()
        };

        let (mut step, mut reuse, mut st) = open_pair();
        reuse.set_tenant_scope(Some("tenant-a"));
        assert_eq!(
            reuse
                .restore(&mut st, &full_prompt, |snap| step
                    .import_state_snapshot(snap))
                .unwrap(),
            prefix.len()
        );
        step.feed(st.pending().unwrap()).unwrap();
        for &tok in &full_prompt[prefix.len()..full_prompt.len() - 1] {
            step.feed(tok).unwrap();
        }
        assert_eq!(
            step.logits(*full_prompt.last().unwrap()).unwrap(),
            oracle_logits
        );
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    #[test]
    #[ignore = "real Cascade-3 IQ4_NL GPU benchmark: run explicitly via fifi-gpu-run -- --ignored --nocapture"]
    fn bench_cascade3_real_gguf_cuda() {
        use super::*;
        use crate::family::step::stepper::DeviceStep;

        let Some(path) = std::env::var_os("FIFI_CASCADE3_GGUF").map(PathBuf::from) else {
            eprintln!("skipping bench_cascade3_real_gguf_cuda: set FIFI_CASCADE3_GGUF");
            return;
        };
        assert!(
            path.exists(),
            "missing Cascade-3 GGUF at {}",
            path.display()
        );
        let limits = super::super::weights::LIMITS;
        let header = crate::weights::shared_header(&path, limits.max_header_bytes).unwrap();
        let spec = NemotronHMoeSpec::from_header_file(&header, &path).unwrap();
        let ctx = Rc::new(CudaContext::with_admission(&served_admission()).unwrap());
        let gguf = Arc::new(GgufWeights::open_any_type(&path, limits, None).unwrap());
        let model_layers = spec.recipe_layers();
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim);
        let (keep_free, _) = embed_table_keep_free(&gguf, true);
        let t_load = Instant::now();
        let (mut loaded, _plan) = expert_store::load_planned_native_dense(
            ARCH,
            &ctx,
            &gguf,
            &model_layers,
            &all_names,
            &dense,
            &fuses,
            keep_free,
            &["FIFI_HOST_EXPERT_BYTES"],
        )
        .unwrap();
        for (i, kind) in spec.blocks.iter().enumerate() {
            if *kind == BlockKind::Mamba {
                let name = format!("blk.{i}.ssm_a");
                loaded
                    .map_raw_f32(&ctx, &name, |idx, a| {
                        assert!(a.is_finite() && a < 0.0, "{name}[{idx}] = {a}");
                        Ok((-a).ln())
                    })
                    .unwrap();
            }
        }
        let load_s = t_load.elapsed().as_secs_f64();
        let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
        let mut expert_store = None;
        let piece = std::env::var("FIFI_CASCADE3_PIECE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(512);
        let init = step_spec_from_nemotron_h_moe(&spec, false).unwrap();
        let mut step = LoopStep::open_spec_planned(
            Rc::clone(&ctx),
            loaded,
            init.plan_spec,
            spec.context_length as usize,
            Some(2560),
            keep_free,
            1,
            true,
            &mut expert_store,
            piece,
            |q8| step_spec_from_nemotron_h_moe(&spec, q8),
        )
        .unwrap();
        step.configure_dormant_identity(gguf.header(), true)
            .unwrap();
        let rows = step.cache_rows();
        let mut card =
            CardDevice::new_for_shape(step, &gguf, spec.vocab_size, spec.hidden_size, 0).unwrap();

        let read_bytes = || -> u64 {
            std::fs::read_to_string("/proc/self/io")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find_map(|l| l.strip_prefix("read_bytes: "))
                        .and_then(|v| v.trim().parse().ok())
                })
                .unwrap_or(0)
        };

        let sweep = std::env::var("FIFI_CASCADE3_SWEEP").is_ok_and(|v| v == "1");
        let prefill_n = std::env::var("FIFI_CASCADE3_PREFILL_N")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(512);
        let sizes: Vec<usize> = if sweep {
            vec![512, 1024, 2048]
        } else {
            vec![prefill_n]
        };
        let max_n = *sizes.iter().max().unwrap();
        assert!(
            max_n <= 2528,
            "FIFI_CASCADE3_PREFILL_N={max_n} exceeds bench ceiling (2528 + 32 = 2560)"
        );
        let full_prompt: Vec<u32> = (0..max_n).map(|i| 100 + (i % 1000) as u32).collect();
        // Warmup 8 tokens
        card.reset().unwrap();
        card.feed_rows(&full_prompt[..8], 0).unwrap();
        card.reset().unwrap();

        let mut last_prefill_ms = 0.0f64;
        let mut last_prefill_tps = 0.0f64;
        let mut last_n = 0usize;
        let io_before = read_bytes();
        for &n in &sizes {
            card.reset().unwrap();
            let prompt = &full_prompt[..n];
            let t_prefill = Instant::now();
            card.feed_rows(prompt, 0).unwrap();
            card.step.stream().synchronize().unwrap();
            let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
            let prefill_tps = prompt.len() as f64 / (prefill_ms / 1e3);
            println!(
                "cascade3_iq4_nl_prefill: piece={piece} n={n} ms={prefill_ms:.2} tps={prefill_tps:.1}"
            );
            last_prefill_ms = prefill_ms;
            last_prefill_tps = prefill_tps;
            last_n = n;
        }

        let decode_steps = 32usize;
        let greedy_summary = if card.takes_tokens() {
            let mut gtok = 42u32;
            let t_greedy = Instant::now();
            for step_idx in 0..decode_steps {
                gtok = card
                    .decode_token(gtok, last_n + step_idx, spec.vocab_size)
                    .unwrap();
            }
            card.step.stream().synchronize().unwrap();
            let greedy_ms = t_greedy.elapsed().as_secs_f64() * 1e3;
            let greedy_tps = decode_steps as f64 / (greedy_ms / 1e3);
            format!("{greedy_ms:.2}ms ({greedy_tps:.2} tok/s)")
        } else {
            "skipped(no_device_table)".to_owned()
        };

        // Reset to the baseline prompt end position for full-logits decode comparison.
        let logits_n = 512.min(max_n);
        card.reset().unwrap();
        card.feed_rows(&full_prompt[..logits_n], 0).unwrap();
        card.step.stream().synchronize().unwrap();
        let mut tok = 42u32;
        let t_decode = Instant::now();
        for step_idx in 0..decode_steps {
            let logits = card.logits(tok, logits_n + step_idx).unwrap();
            assert_eq!(logits.len(), spec.vocab_size);
            tok = (tok + 1) % 1000 + 1;
        }
        card.step.stream().synchronize().unwrap();
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        let decode_tps = decode_steps as f64 / (decode_ms / 1e3);
        let io_delta = read_bytes().saturating_sub(io_before);
        println!(
            "cascade3_iq4_nl_cuda: load={load_s:.2}s ctx={rows} piece={piece} last_n={last_n} logits_n={logits_n} prefill_last={last_prefill_ms:.2}ms ({last_prefill_tps:.1} tok/s) greedy_32={greedy_summary} logits_32={decode_ms:.2}ms ({decode_tps:.2} tok/s) takes_tokens={} steady_disk_read_bytes={io_delta}",
            card.takes_tokens()
        );
    }
}
