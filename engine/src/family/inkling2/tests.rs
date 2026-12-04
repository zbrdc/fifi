use super::{Attention, TextSpec};
use serde_json::{Value, json};

fn release_config() -> Value {
    json!({
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "eos_token_id": 200006,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        "text_config": {
            "model_type": "inkling2_loop_text", "model_max_length": 1048576,
            "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8, "swa_head_dim": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
            "n_layers_per_attn_res_block": 6,
            "n_routed_experts": 128, "num_experts_per_tok": 8, "n_shared_experts": 0,
            "intermediate_size": 1152,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3,
                            "gate_rank": 64, "is_varloop": false}
        }
    })
}

fn spec(config: &Value) -> Result<TextSpec, crate::EngError> {
    TextSpec::from_config(&serde_json::to_vec(config).unwrap())
}

#[test]
fn reuses_core_weights_and_allocates_each_visit_its_own_state() {
    let spec = spec(&release_config()).unwrap();
    let visits = spec.visits();
    assert_eq!(spec.stored_layers(), 24);
    assert_eq!(visits.len(), 48);
    let weights = visits
        .iter()
        .map(|visit| visit.weight_layer)
        .collect::<Vec<_>>();
    assert_eq!(
        weights,
        (0..6)
            .chain((0..3).flat_map(|_| 6..18))
            .chain(18..24)
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        visits
            .iter()
            .map(|visit| visit.state_slot)
            .collect::<Vec<_>>(),
        (0..48).collect::<Vec<_>>(),
    );
    assert_eq!(
        visits
            .iter()
            .filter(|visit| visit.attention == Attention::Global)
            .count(),
        8
    );
}

#[test]
fn caps_only_local_bf16_cache_at_the_attention_window() {
    let spec = spec(&release_config()).unwrap();
    let plan = spec.kv_plan(8192).unwrap();
    assert_eq!((plan.local_visits, plan.global_visits), (40, 8));
    assert_eq!(plan.windowed_bytes, 416 * 1024 * 1024);
    assert_eq!(plan.all_full_bytes, 1536 * 1024 * 1024);
    let short = spec.kv_plan(512).unwrap();
    assert_eq!(short.windowed_bytes, short.all_full_bytes);
    assert!(spec.kv_plan(0).is_err());
    assert!(spec.kv_plan(1048577).is_err());
}

#[test]
fn rejects_variable_loops_invalid_head_geometry_and_duplicate_local_layers() {
    let mut config = release_config();
    config["text_config"]["loop_config"]["is_varloop"] = json!(true);
    assert!(spec(&config).is_err());
    let mut config = release_config();
    config["text_config"]["swa_num_key_value_heads"] = json!(7);
    assert!(spec(&config).is_err());
    let mut config = release_config();
    config["text_config"]["local_layer_ids"] = json!([0, 0]);
    assert!(spec(&config).is_err());
}

#[test]
fn text_backends_default_to_the_build_and_take_one_override() {
    use super::TextBackend::{self, Cpu, Cuda};

    let default = if cfg!(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    )) {
        Some(Cuda)
    } else if cfg!(target_pointer_width = "64") {
        Some(Cpu)
    } else {
        None
    };
    assert_eq!(TextBackend::select(false, false).unwrap(), default);
    assert!(TextBackend::select(true, true).is_err());
    if cfg!(target_pointer_width = "64") {
        assert!(matches!(TextBackend::select(true, false), Ok(Some(Cpu))));
    } else {
        assert!(TextBackend::select(true, false).is_err());
    }
    if cfg!(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    )) {
        assert!(matches!(TextBackend::select(false, true), Ok(Some(Cuda))));
    } else {
        assert!(TextBackend::select(false, true).is_err());
    }
}

#[test]
fn dual_kv_budget_scales_cleanly_on_6gb_card_and_24gb_card() {
    use crate::family::engine_announce::{DualKvShape, plan_dual_kv_context};

    let spec = spec(&release_config()).unwrap();
    let visits = spec.visits();
    let g = visits
        .iter()
        .filter(|v| v.attention == Attention::Global)
        .count() as u64;
    let t = visits.len() as u64;
    let shape_with_weights = |weight_bytes: u64| DualKvShape {
        trained: spec.model_max_length,
        default_ctx: super::DEFAULT_TEXT_CONTEXT,
        global_visits: g,
        local_visits: t - g,
        total_visits: t,
        kv_heads: spec.num_key_value_heads,
        head_dim: spec.head_dim,
        swa_kv_heads: spec.swa_num_key_value_heads,
        swa_head_dim: spec.swa_head_dim,
        window: u64::from(spec.sliding_window_size),
        copies: 4, // 1 active + 1 root + 2 LRU entries
        weight_bytes,
    };

    // 6 GiB laptop GPU + 14 GiB host RAM: streamed 7.5 GiB GGUF with ~3.5 GiB free host RAM after
    // OS floor and mapped pages plans a bounded context (`~8K..16K`), while exhausted host RAM
    // (`1.2 GiB` < 4-copy SWA reserve) clamps cleanly to the floor (`<= DEFAULT_TEXT_CONTEXT`).
    let tight_6gb = plan_dual_kv_context(
        super::FAMILY,
        shape_with_weights(7_500 << 20),
        Some(3_500 << 20),
        Some(5_500 << 20),
    );
    assert!(
        (2_048..=16_384).contains(&tight_6gb),
        "expected bounded context on 6 GiB card / 14 GiB host, got {tight_6gb}"
    );
    let ram_floor_6gb = plan_dual_kv_context(
        super::FAMILY,
        shape_with_weights(17_000 << 20),
        Some(1_200 << 20),
        Some(5_500 << 20),
    );
    assert!(
        ram_floor_6gb <= super::DEFAULT_TEXT_CONTEXT,
        "tight host RAM on 6 GiB card must clamp to floor, got {ram_floor_6gb}"
    );

    // 24 GiB workstation GPU + 64 GiB host RAM with 7.5 GiB IQ1_M checkpoint admits >= 32K context.
    let workstation_24gb = plan_dual_kv_context(
        super::FAMILY,
        shape_with_weights(7_500 << 20),
        Some(48_000 << 20),
        Some(23_500 << 20),
    );
    assert!(
        workstation_24gb > tight_6gb && workstation_24gb >= 32_768,
        "expected > {tight_6gb} and >= 32K context on 24 GiB card / 64 GiB host, got {workstation_24gb}"
    );
}

#[test]
fn inkling_latency_aware_restore_selects_cold_on_short_prompt_and_nvme_on_long_context() {
    use crate::family::kv_disk::KvCacheSettings;
    use crate::family::session::SaveKind;
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::snapshot::StateSnapshot;
    use crate::family::step::state_disk::open_serial_disk_tier;

    // 1. Exact full-scale Inkling-2 48-visit geometry (40 SWA 1024-window + 8 global + 48 causal
    //    convs): verify the measured short-context 422,936,576 B snapshot size and confirm the
    //    shared cost model skips NVMe restore at 1,372 tokens (2.82 s > 0.68 s cold) while
    //    selecting NVMe restore once context crosses break-even (36,000 tokens: 17.64 s < 17.88 s
    //    even at linear prefill speed, and 9.31 s < 14.89 s at 16,384 tokens under 1.1 tok/ms).
    let full_spec = spec(&release_config()).unwrap();
    let full_shape =
        super::cpu_forward::InklingSnapshotSpec::from_text_spec_for_test(&full_spec, 65_536, 4)
            .shape()
            .unwrap();
    assert_eq!(full_shape.bytes(1_275).unwrap(), 422_936_576);

    let dir = tempfile::tempdir().unwrap();
    let text_id = crate::tokenizer::TokenizerIdentity {
        tokenizer_json: [5u8; 32],
        tokenizer_config_json: [6u8; 32],
        chat_template_jinja: [7u8; 32],
        generation_config_json: [8u8; 32],
    };
    let kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(dir.path().join("full-kv")),
        quota_bytes: Some(4 << 30),
    };
    let mut full_tier = crate::family::kv_disk::with_test_probe_rate(
        crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
        || {
            open_serial_disk_tier(
                "inkling2",
                "inkling2",
                "inkling2.text",
                "cuda.single-card",
                Some(&kv_cfg),
                true,
                "inkling-weights".into(),
                &text_id,
                &full_shape,
                65_536,
                &PositionEncoding::Relative,
                1,
                "inkling2-cuda".into(),
                false,
            )
        },
    )
    .unwrap()
    .expect("explicit tier opens");

    full_tier.record_prefill_sample(1_371, 681.0);
    full_tier.record_restore_sample(422_936_576, 2_761.0);

    let short_est = full_tier
        .estimate_restore_cost(1_372, 0, 1_276)
        .expect("short estimate");
    assert!(
        !short_est.favors_restore(),
        "short-context Inkling NVMe restore must lose to cold prefill: {short_est:?}"
    );
    let long_est = full_tier
        .estimate_restore_cost(36_000, 0, 35_840)
        .expect("long estimate");
    assert!(
        long_est.favors_restore(),
        "long-context Inkling NVMe restore must beat cold prefill once fixed SWA base amortizes: {long_est:?}"
    );

    // 2. End-to-end StepDiskTier spill + promote_snapshot_for_prompt on a scaled 48-visit Inkling
    //    geometry: short request skips NVMe promotion while preserving the valid disk manifest, and
    //    a longer-context request promotes the checkpoint cleanly.
    let mut scaled_cfg = release_config();
    scaled_cfg["text_config"]["hidden_size"] = json!(96);
    scaled_cfg["text_config"]["num_attention_heads"] = json!(6);
    scaled_cfg["text_config"]["num_key_value_heads"] = json!(2);
    scaled_cfg["text_config"]["head_dim"] = json!(16);
    scaled_cfg["text_config"]["swa_num_attention_heads"] = json!(6);
    scaled_cfg["text_config"]["swa_num_key_value_heads"] = json!(2);
    scaled_cfg["text_config"]["swa_head_dim"] = json!(16);
    scaled_cfg["text_config"]["sliding_window_size"] = json!(64);
    let scaled_spec = spec(&scaled_cfg).unwrap();
    let scaled_shape =
        super::cpu_forward::InklingSnapshotSpec::from_text_spec_for_test(&scaled_spec, 8_192, 4)
            .shape()
            .unwrap();
    let scaled_kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(dir.path().join("scaled-kv")),
        quota_bytes: Some(1 << 30),
    };
    let mut tier = crate::family::kv_disk::with_test_probe_rate(
        crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
        || {
            open_serial_disk_tier(
                "inkling2",
                "inkling2",
                "inkling2.text",
                "cuda.single-card",
                Some(&scaled_kv_cfg),
                true,
                "inkling-scaled".into(),
                &text_id,
                &scaled_shape,
                8_192,
                &PositionEncoding::Relative,
                1,
                "inkling2-cuda-scaled".into(),
                false,
            )
        },
    )
    .unwrap()
    .expect("scaled tier opens");

    let short_prompt: Vec<u32> = (0..1_500).map(|i| (i * 13 + 3) as u32).collect();
    let long_prompt: Vec<u32> = (0..5_000).map(|i| (i * 17 + 9) as u32).collect();
    let short_bytes = scaled_shape.bytes(1_199).unwrap();
    let long_bytes = scaled_shape.bytes(4_499).unwrap();
    let short_snap =
        StateSnapshot::from_parts(scaled_shape.clone(), 1_199, vec![0x5Au8; short_bytes]).unwrap();
    let long_snap =
        StateSnapshot::from_parts(scaled_shape.clone(), 4_499, vec![0xA5u8; long_bytes]).unwrap();
    assert!(tier.spill_snapshot(&short_prompt[..1_200], SaveKind::Tip, short_snap));
    assert!(tier.spill_snapshot(&long_prompt[..4_500], SaveKind::Tip, long_snap.clone()));
    let drain = tier.drain_pending_with_bound(&|_, _| std::time::Duration::from_secs(240));
    assert!(drain.persisted && !drain.failed_or_timed_out);

    // Calibrate prefill (4.0 tok/ms) and restore (10,000 B/ms): on the 1,280-token prompt, fixed
    // 40-visit SWA + conv overhead pushes T_restore + T_delta above T_cold, whereas at 4,600
    // tokens only the 8 global visits grow and NVMe restoration beats cold prefill.
    tier.record_prefill_sample(1_600, 400.0);
    tier.record_restore_sample(1_000_000, 100.0);

    assert!(
        tier.promote_snapshot_for_prompt(&short_prompt[..1_280], 1_280, 0, 1)
            .is_none(),
        "short prompt must select cold prefill"
    );
    assert_eq!(tier.disk_stats().cost_skipped_promotions, 1);
    assert!(tier.has_exact(&short_prompt[..1_200]));
    assert!(tier.has_exact(&long_prompt[..4_500]));

    let (restored_len, restored_snap) = tier
        .promote_snapshot_for_prompt(&long_prompt[..4_600], 4_600, 0, 1)
        .expect("long-context prompt must promote from NVMe");
    assert_eq!(restored_len, 4_500);
    assert_eq!(restored_snap.buffer(), long_snap.buffer());
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod cuda_restart_tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use crate::family::executor::GenerationState;
    use crate::family::inkling2::{TextBackend, TextSettings, start_engine};
    use crate::family::kv_disk::KvCacheSettings;
    use crate::kernels::cuda::device_present;
    use crate::sched::job::{Job, JobEvent, JobUsage, PrefixSource};
    use crate::sched::worker::Engine;
    use crate::tokenizer::{IncrementalDecoder, TokenizerBundle};

    fn synthetic_ids(count: usize, seed: u64, vocab: usize) -> Vec<u32> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        (0..count)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                128 + ((s >> 33) as usize % (vocab - 256)) as u32
            })
            .collect()
    }

    #[test]
    #[ignore = "needs INKLING_GGUF, INKLING_TOKENIZER_DIR, and a CUDA device; run with --ignored"]
    fn inkling_cuda_nvme_restart_restores_exact_tokens_through_serial_decode() {
        assert!(
            device_present("inkling_cuda_nvme_restart_restores_exact_tokens_through_serial_decode"),
            "needs a CUDA device"
        );
        let gguf = PathBuf::from(
            std::env::var("INKLING_GGUF").expect("INKLING_GGUF names an Inkling 2 GGUF checkpoint"),
        );
        let tok_dir = PathBuf::from(
            std::env::var("INKLING_TOKENIZER_DIR")
                .expect("INKLING_TOKENIZER_DIR names the Inkling 2 tokenizer directory"),
        );
        let cache_dir = tempfile::tempdir().expect("tempdir");
        let kv_dir = cache_dir.path().join("kv");
        let kv_settings = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir.clone()),
            quota_bytes: Some(2 << 30),
        };

        let submit = |engine: &Engine,
                      bundle: &TokenizerBundle,
                      prompt: &[u32],
                      boundary: Option<usize>|
         -> (Vec<u32>, JobUsage, f64) {
            let decoder = IncrementalDecoder::new(bundle.tokenizer());
            let generation = GenerationState::new(decoder).with_max_tokens(10);
            let (mut job, mut handle) = Job::new(prompt.to_vec(), generation).expect("job");
            if let Some(mark) = boundary {
                job = job.with_prefix_boundary(mark).expect("boundary");
            }
            let began = Instant::now();
            engine.handle().try_submit(job).expect("submit");
            let (mut tokens, mut usage, mut ttft) = (Vec::new(), None, None);
            while let Some(event) = handle.events.blocking_recv() {
                match event {
                    JobEvent::Batch(batch) => {
                        ttft.get_or_insert_with(|| began.elapsed().as_secs_f64());
                        tokens.extend(batch.tokens);
                    }
                    JobEvent::Finished(done) => usage = Some(done),
                    JobEvent::Error(err) => panic!("job error: {err:?}"),
                    JobEvent::Overloaded { message, .. } => panic!("overloaded: {message}"),
                    JobEvent::Started => {}
                }
            }
            (tokens, usage.expect("finished"), ttft.expect("first token"))
        };

        let (engine0, bundle0, _) = start_engine(
            TextBackend::Cuda,
            &gguf,
            &tok_dir,
            TextSettings {
                context: Some(2_048),
                prefix_reuse: false,
                kv_cache: None,
            },
            None,
        )
        .expect("start cold reference engine");
        let vocab = bundle0.vocab_size() as usize;
        let first = synthetic_ids(1_280, 7, vocab);
        let tip = first.len() - 4;
        let mut second = first[..tip].to_vec();
        second.extend(synthetic_ids(96, 19, vocab));
        let mut third = first[..tip].to_vec();
        third.extend(synthetic_ids(80, 31, vocab));

        let _ = submit(&engine0, &bundle0, &synthetic_ids(8, 99, vocab), None);
        // Split cold reference prompts at `tip` so their grouped GEMM chunk boundaries match the
        // `[0..tip]` + `[tip..]` chunking of the NVMe- and RAM-restored runs.
        let (cold_second_tokens, cold_second_usage, cold_ttft) =
            submit(&engine0, &bundle0, &second, Some(tip));
        assert_eq!(cold_second_usage.reused_tokens, 0);
        let (cold_third_tokens, cold_third_usage, _) =
            submit(&engine0, &bundle0, &third, Some(tip));
        assert_eq!(cold_third_usage.reused_tokens, 0);
        drop(engine0.shutdown());

        let (engine1, bundle1, _) = start_engine(
            TextBackend::Cuda,
            &gguf,
            &tok_dir,
            TextSettings {
                context: Some(2_048),
                prefix_reuse: true,
                kv_cache: Some(kv_settings.clone()),
            },
            None,
        )
        .expect("start engine 1");
        let (_, first_usage, _) = submit(&engine1, &bundle1, &first, Some(tip));
        assert_eq!(first_usage.reused_tokens, 0);
        drop(engine1.shutdown());

        assert!(
            kv_dir.join("objects").is_dir(),
            "expected persisted step-state-v2 objects in {}",
            kv_dir.display()
        );

        let (engine2, bundle2, _) = start_engine(
            TextBackend::Cuda,
            &gguf,
            &tok_dir,
            TextSettings {
                context: Some(2_048),
                prefix_reuse: true,
                kv_cache: Some(kv_settings),
            },
            None,
        )
        .expect("start engine 2");
        let (nvme_tokens, nvme_usage, nvme_ttft) = submit(&engine2, &bundle2, &second, Some(tip));
        assert_eq!(nvme_usage.reused_tokens, tip as u32);
        let nvme_prefix = nvme_usage.prefix.expect("prefix report on NVMe restore");
        assert_eq!(nvme_prefix.tier.source, PrefixSource::Disk);
        assert!(nvme_prefix.tier.disk_bytes > 0);
        assert_eq!(
            nvme_tokens, cold_second_tokens,
            "Inkling NVMe-restored decode tokens must match cold start bit-for-bit"
        );

        let (ram_tokens, ram_usage, ram_ttft) = submit(&engine2, &bundle2, &third, Some(tip));
        assert_eq!(ram_usage.reused_tokens, tip as u32);
        let ram_prefix = ram_usage.prefix.expect("prefix report on warmed RAM");
        assert_eq!(ram_prefix.tier.source, PrefixSource::Pinned);
        assert_eq!(ram_prefix.tier.disk_bytes, 0);
        assert_eq!(
            ram_tokens, cold_third_tokens,
            "Inkling warmed-RAM decode tokens must match cold start bit-for-bit"
        );

        eprintln!(
            "inkling cuda nvme restart: reused={tip}/{} | cold_ttft={:.3}s nvme_ttft={:.3}s ({} B) ram_ttft={:.3}s",
            second.len(),
            cold_ttft,
            nvme_ttft,
            nvme_prefix.tier.disk_bytes,
            ram_ttft,
        );
        drop(engine2.shutdown());
    }

    /// Live multi-length NVMe restore cost-gate sweep on Inkling 2 CUDA
    /// (`Inkling-2-Mini-UD-IQ1_M.gguf`) across short (`1,088` cached / `1,184` prompt), medium
    /// (`3,072` cached / `3,168` prompt), and long (`6,144` cached / `6,240` prompt) prefixes:
    /// records both uncalibrated cold-boot behavior and calibrated predicted vs. actual
    /// `T_restore`, `T_delta_prefill`, and `T_cold_prefill` alongside gate vs. ground-truth
    /// decisions.
    #[test]
    #[ignore = "needs INKLING_GGUF, INKLING_TOKENIZER_DIR, and a CUDA device; run with --ignored"]
    fn inkling_measure_nvme_cost_gate_short_medium_long() {
        use crate::family::step::state_disk::{
            begin_cost_gate_trace_for_test, set_cost_gate_override_for_test,
            take_cost_gate_trace_for_test,
        };

        assert!(
            device_present("inkling_measure_nvme_cost_gate_short_medium_long"),
            "needs a CUDA device"
        );
        set_cost_gate_override_for_test(None);

        let gguf = PathBuf::from(
            std::env::var("INKLING_GGUF").expect("INKLING_GGUF names an Inkling 2 GGUF checkpoint"),
        );
        let tok_dir = PathBuf::from(
            std::env::var("INKLING_TOKENIZER_DIR")
                .expect("INKLING_TOKENIZER_DIR names the Inkling 2 tokenizer directory"),
        );
        let cache_dir = tempfile::tempdir().expect("tempdir");
        let kv_dir = cache_dir.path().join("kv");
        let kv_settings = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir),
            quota_bytes: Some(8 << 30),
        };

        const CONTEXT: u32 = 8_192;
        const DELTA: usize = 96;
        const CASES: [(usize, u64, &str); 3] = [
            (1_088, 101, "short"),
            (3_072, 202, "medium"),
            (6_144, 303, "long"),
        ];

        let submit = |engine: &Engine,
                      bundle: &TokenizerBundle,
                      prompt: &[u32],
                      boundary: Option<usize>|
         -> (Vec<u32>, JobUsage, f64) {
            let decoder = IncrementalDecoder::new(bundle.tokenizer());
            let generation = GenerationState::new(decoder).with_max_tokens(4);
            let (mut job, mut handle) = Job::new(prompt.to_vec(), generation).expect("job");
            if let Some(mark) = boundary {
                job = job.with_prefix_boundary(mark).expect("boundary");
            }
            let began = Instant::now();
            engine.handle().try_submit(job).expect("submit");
            let (mut tokens, mut usage, mut ttft) = (Vec::new(), None, None);
            while let Some(event) = handle.events.blocking_recv() {
                match event {
                    JobEvent::Batch(batch) => {
                        ttft.get_or_insert_with(|| began.elapsed().as_secs_f64() * 1_000.0);
                        tokens.extend(batch.tokens);
                    }
                    JobEvent::Finished(done) => usage = Some(done),
                    JobEvent::Error(err) => panic!("job error: {err:?}"),
                    JobEvent::Overloaded { message, .. } => panic!("overloaded: {message}"),
                    JobEvent::Started => {}
                }
            }
            (tokens, usage.expect("finished"), ttft.expect("first token"))
        };

        // 1. Engine 1: measure ground-truth cold prefill (`reused_tokens == 0`) across all 3
        //    prompts using `CostGateTrace::prefill_ms_sum` for exact pure prefill timing, then shut down.
        let (cold_results, vocab, cal_spill, case_spills, case_prompts) = {
            let cold_kv_tmp = tempfile::tempdir().expect("cold kv tmp");
            let (engine0, bundle0, _) = start_engine(
                TextBackend::Cuda,
                &gguf,
                &tok_dir,
                TextSettings {
                    context: Some(CONTEXT),
                    prefix_reuse: true,
                    kv_cache: Some(KvCacheSettings {
                        enabled: Some(true),
                        dir: Some(cold_kv_tmp.path().join("cold-kv")),
                        quota_bytes: Some(1 << 30),
                    }),
                },
                None,
            )
            .expect("start cold inkling engine");
            let vocab = bundle0.vocab_size() as usize;
            let _ = submit(&engine0, &bundle0, &synthetic_ids(32, 99, vocab), None);

            let cal_spill = synthetic_ids(1_088 + 16, 909, vocab);
            let mut case_spills = Vec::new();
            let mut case_prompts = Vec::new();
            let mut cold_results = Vec::new();
            for &(ckpt, seed, _) in &CASES {
                let spill_p = synthetic_ids(ckpt + 16, seed, vocab);
                let mut eval_p = spill_p[..ckpt].to_vec();
                eval_p.extend(synthetic_ids(DELTA, seed + 50, vocab));
                begin_cost_gate_trace_for_test();
                // Split at `Some(ckpt)` on an empty store (`reused_tokens == 0`, distinct seeds) so
                // cold prefill uses identical chunk boundaries to the restored runs.
                let (toks, usage, ttft_ms) = submit(&engine0, &bundle0, &eval_p, Some(ckpt));
                let tr = take_cost_gate_trace_for_test().expect("cold trace");
                assert_eq!(usage.reused_tokens, 0);
                cold_results.push((toks, tr.prefill_ms_sum, ttft_ms));
                case_spills.push(spill_p);
                case_prompts.push(eval_p);
            }
            drop(engine0.shutdown());
            (cold_results, vocab, cal_spill, case_spills, case_prompts)
        };

        // 2. Engine 2a/2b: spill calibration seed + all 3 benchmark seeds (`short`, `medium`,
        //    `long`) in two 2-entry passes (staying under `PrefixStore`'s 3-entry watermark so
        //    graceful shutdown persists all 4 entries durably to NVMe).
        for batch in [
            vec![
                (&cal_spill[..], 1_088usize),
                (&case_spills[0][..], CASES[0].0),
            ],
            vec![
                (&case_spills[1][..], CASES[1].0),
                (&case_spills[2][..], CASES[2].0),
            ],
        ] {
            let (engine1, bundle1, _) = start_engine(
                TextBackend::Cuda,
                &gguf,
                &tok_dir,
                TextSettings {
                    context: Some(CONTEXT),
                    prefix_reuse: true,
                    kv_cache: Some(kv_settings.clone()),
                },
                None,
            )
            .expect("start spill inkling engine");
            for (spill_p, ckpt) in batch {
                let _ = submit(&engine1, &bundle1, spill_p, Some(ckpt));
            }
            drop(engine1.shutdown());
        }

        // 3. Engine 3 (`cost_gate = false`): measure ground-truth NVMe restore + delta
        //    prefill across all 3 checkpoints on a cold-RAM restart!
        let forced_nvme_results = {
            set_cost_gate_override_for_test(Some(false));
            let (engine2, bundle2, _) = start_engine(
                TextBackend::Cuda,
                &gguf,
                &tok_dir,
                TextSettings {
                    context: Some(CONTEXT),
                    prefix_reuse: true,
                    kv_cache: Some(kv_settings.clone()),
                },
                None,
            )
            .expect("start forced-nvme inkling engine");
            let _ = submit(&engine2, &bundle2, &synthetic_ids(32, 88, vocab), None);

            let mut out = Vec::new();
            for ((&(ckpt, _, label), eval_p), (cold_toks, _, _)) in
                CASES.iter().zip(&case_prompts).zip(&cold_results)
            {
                begin_cost_gate_trace_for_test();
                let (nvme_toks, usage, ttft_ms) = submit(&engine2, &bundle2, eval_p, Some(ckpt));
                let tr = take_cost_gate_trace_for_test().expect("forced trace");
                assert_eq!(usage.reused_tokens, ckpt as u32);
                assert_eq!(&nvme_toks, cold_toks, "Inkling {label} NVMe parity");
                let (snap_bytes, actual_restore_ms) = tr.last_restore.expect("restore sample");
                let actual_delta_ms = tr.prefill_ms_sum;
                out.push((snap_bytes, actual_restore_ms, actual_delta_ms, ttft_ms));
            }
            drop(engine2.shutdown());
            set_cost_gate_override_for_test(None);
            out
        };

        // 4. Engine 4 (`FIFI_KV_DISK_COST_GATE=1` default):
        //    First run the uncalibrated `cal` request (`1,088` cached + `96` delta) to record cold-boot
        //    calibration behavior, then evaluate `short`, `medium`, and `long` through the live
        //    calibrated cost gate!
        let mut records = Vec::new();
        {
            let (engine3, bundle3, _) = start_engine(
                TextBackend::Cuda,
                &gguf,
                &tok_dir,
                TextSettings {
                    context: Some(CONTEXT),
                    prefix_reuse: true,
                    kv_cache: Some(kv_settings),
                },
                None,
            )
            .expect("start gated inkling engine");

            let mut cal_eval = cal_spill[..1_088].to_vec();
            cal_eval.extend(synthetic_ids(DELTA, 959, vocab));
            begin_cost_gate_trace_for_test();
            let (_, cal_usage, cal_ttft_ms) = submit(&engine3, &bundle3, &cal_eval, Some(1_088));
            let cal_tr = take_cost_gate_trace_for_test().expect("cal trace");
            eprintln!(
                "[inkling2/cold_boot_calibration] reused={} decisions={} restore_sample={:?} delta_ms={:.1} ttft_ms={:.1}",
                cal_usage.reused_tokens,
                cal_tr.decision_count,
                cal_tr.last_restore,
                cal_tr.prefill_ms_sum,
                cal_ttft_ms,
            );
            records.push(serde_json::json!({
                "family": "inkling2_cuda",
                "bucket": "cold_boot_uncalibrated",
                "cached_tokens": 1_088,
                "prompt_tokens": cal_eval.len(),
                "reused_tokens": cal_usage.reused_tokens,
                "decision_count": cal_tr.decision_count,
                "actual_restore_ms": cal_tr.last_restore.map(|(_, ms)| ms),
                "actual_delta_ms": cal_tr.prefill_ms_sum,
                "ttft_ms": cal_ttft_ms,
            }));
            // Feed one uncached bulk prompt (`1,088 >= 512` rows) so `StepDiskTier`'s bulk
            // prefill EWMA is calibrated alongside the restore + small-delta EWMAs from `cal_eval`.
            let _ = submit(&engine3, &bundle3, &synthetic_ids(1_088, 707, vocab), None);

            for (idx, (&(ckpt, _, label), eval_p)) in CASES.iter().zip(&case_prompts).enumerate() {
                let (ref cold_toks, actual_cold_ms, cold_ttft_ms) = cold_results[idx];
                let (snap_bytes, actual_restore_ms, actual_delta_ms, forced_nvme_ttft_ms) =
                    forced_nvme_results[idx];
                let actual_restored_total_ms = actual_restore_ms + actual_delta_ms;

                begin_cost_gate_trace_for_test();
                let (gated_toks, gated_usage, gated_ttft_ms) =
                    submit(&engine3, &bundle3, eval_p, Some(ckpt));
                let tr = take_cost_gate_trace_for_test().expect("gated trace");
                assert!(
                    tr.decision_count >= 1,
                    "expected calibrated cost gate evaluation on {label}"
                );
                let (_, cand_len, est) = tr.decisions[0];
                assert_eq!(cand_len, ckpt);
                let gate_promoted = gated_usage.reused_tokens == ckpt as u32;
                assert_eq!(gate_promoted, est.favors_restore());
                assert_eq!(&gated_toks, cold_toks, "Inkling {label} gated parity");

                let optimal_favors_restore = actual_restored_total_ms <= actual_cold_ms;
                let decision_correct = gate_promoted == optimal_favors_restore;
                eprintln!(
                    "[inkling2/{label}] ckpt={ckpt}/{} ({} B) | pred_restore={:.1}ms pred_delta={:.1}ms pred_tot={:.1}ms vs pred_cold={:.1}ms (gate={}) | actual_restore={:.1}ms actual_delta={:.1}ms actual_tot={:.1}ms vs actual_cold={:.1}ms (optimal={}, correct={}) | ttft: cold={:.1}ms forced_nvme={:.1}ms gated={:.1}ms",
                    eval_p.len(),
                    snap_bytes,
                    est.restore_ms,
                    est.delta_prefill_ms,
                    est.total_restored_ms(),
                    est.cold_prefill_ms,
                    if gate_promoted { "RESTORE" } else { "COLD" },
                    actual_restore_ms,
                    actual_delta_ms,
                    actual_restored_total_ms,
                    actual_cold_ms,
                    if optimal_favors_restore {
                        "RESTORE"
                    } else {
                        "COLD"
                    },
                    decision_correct,
                    cold_ttft_ms,
                    forced_nvme_ttft_ms,
                    gated_ttft_ms,
                );
                records.push(serde_json::json!({
                    "family": "inkling2_cuda",
                    "bucket": label,
                    "cached_tokens": ckpt,
                    "prompt_tokens": eval_p.len(),
                    "snapshot_bytes": snap_bytes,
                    "pred_restore_ms": est.restore_ms,
                    "pred_delta_ms": est.delta_prefill_ms,
                    "pred_restored_total_ms": est.total_restored_ms(),
                    "pred_cold_ms": est.cold_prefill_ms,
                    "actual_restore_ms": actual_restore_ms,
                    "actual_delta_ms": actual_delta_ms,
                    "actual_restored_total_ms": actual_restored_total_ms,
                    "actual_cold_ms": actual_cold_ms,
                    "cold_ttft_ms": cold_ttft_ms,
                    "forced_nvme_ttft_ms": forced_nvme_ttft_ms,
                    "gated_ttft_ms": gated_ttft_ms,
                    "gate_decision": if gate_promoted { "restore" } else { "cold" },
                    "optimal_decision": if optimal_favors_restore { "restore" } else { "cold" },
                    "decision_correct": decision_correct,
                    "exact_token_parity": true,
                }));
            }
            drop(engine3.shutdown());
        }

        if let Ok(out) = std::env::var("FIFI_INKLING_COST_GATE_OUT") {
            std::fs::write(&out, serde_json::to_string_pretty(&records).unwrap())
                .expect("write inkling cost gate json");
        }
    }
}

#[test]
fn derived_k2v1_pages_follow_kv_plan_geometry() {
    use crate::family::step::derived_state::{CodecConfig, Plane, budget_bytes};

    let spec = spec(&release_config()).unwrap();
    let plan = spec.kv_plan(524_288).unwrap();
    let k2v1 = CodecConfig::k2v1();
    assert_eq!(
        (
            k2v1.row_words(Plane::Key, 128),
            k2v1.row_words(Plane::Value, 128)
        ),
        (8, 5)
    );
    // 64 (global visit, KV head) pairs x 524288 rows x 52 B (8 K words, 4 V words and
    // the gain), plus 8192 kernel tables of 17952 B (wa: 1891893248).
    let bytes = budget_bytes(
        plan.global_visits,
        spec.num_key_value_heads as usize,
        spec.head_dim as usize,
        524_288,
        &k2v1,
    );
    assert_eq!(bytes, 1_891_893_248);
    // the codes without gain and tables: the comparison document's 1.5 GiB
    assert_eq!(64 * 524_288 * 48, 3 << 29);
}

#[test]
#[cfg(target_pointer_width = "64")]
#[ignore = "needs a local Inkling-2 Mini GGUF: set FIFI_INKLING2_GGUF to its path"]
fn real_gguf_reports_the_release_geometry() {
    let path = std::env::var("FIFI_INKLING2_GGUF").expect("set FIFI_INKLING2_GGUF to a GGUF path");
    let spec = super::GgufPlan::open(std::path::Path::new(&path))
        .expect("open the GGUF")
        .spec;
    assert_eq!((spec.num_key_value_heads, spec.head_dim), (8, 128));
    assert_eq!(spec.kv_plan(524_288).unwrap().global_visits, 8);
}
