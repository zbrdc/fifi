//! Native Metal serving launcher and backend gate for Muse Glimmer 1.5 (`muse_glimmer`) over
//! the shared `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::spawn_metal_step_engine`.

use std::path::Path;

use crate::EngError;
use crate::family::kv_disk::KvCacheSettings;
use crate::family::step::metal_profile::{
    MetalSelection, MetalSelectionPolicy, probe_metal_backend,
};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

/// Default context limit for Muse Glimmer native Metal serving.
pub(crate) const DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Qualified default-on ceiling on Apple M4 Max (`>= 28 GiB` working set).
pub(crate) const QUALIFIED_DEFAULT_CONTEXT_LIMIT: u32 = 262_144;

/// Maximum native context limit admitted by the Muse Glimmer native Metal launcher.
pub(crate) const MAX_CONTEXT_LIMIT: u32 = 262_144;

const METAL_ENV: &str = "FIFI_MUSE_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy {
    env_var: METAL_ENV,
    qualified_default_context: QUALIFIED_DEFAULT_CONTEXT_LIMIT,
    require_native_for_opt_in: false,
    non_metal: "engine config: Muse Glimmer 1.5 Metal serving requires --features native-metal on Apple Silicon",
    over_context: "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 above the qualified context limit",
    no_device: "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 (Metal device unavailable)",
    outside_profile: "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 outside the qualified M4 Max >= 28 GiB profile",
    rollback: "engine config: Muse Glimmer 1.5 native Metal serving disabled by FIFI_MUSE_METAL=0",
};

fn select_muse_metal_backend(context_limit: Option<u32>) -> Result<MetalSelection, EngError> {
    if cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        let context = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
        if !(2..=MAX_CONTEXT_LIMIT).contains(&context) {
            return Err(EngError::BadRequest(format!(
                "engine config: Muse Glimmer Metal context_limit must be between 2 and {MAX_CONTEXT_LIMIT}, found {context}"
            )));
        }
    }
    let env = std::env::var(METAL_ENV).ok();
    probe_metal_backend(
        &METAL_POLICY,
        env.as_deref(),
        context_limit,
        DEFAULT_CONTEXT_LIMIT,
    )
}

/// Validates that Muse Glimmer native Metal serving is available on this build and permitted by
/// `FIFI_MUSE_METAL` or the qualified Apple M4 Max default profile.
pub(crate) fn check_muse_metal_backend(context_limit: Option<u32>) -> Result<(), EngError> {
    select_muse_metal_backend(context_limit).map(|_| ())
}

/// Starts a Muse Glimmer 1.5 GGUF engine on native Metal (`MetalStepRunner` + shared
/// `SerialDecode` with optional prefix reuse and NVMe persistence).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_muse_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use super::ARCH;
    use crate::family::MUSE_GLIMMER_PROTOCOL;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, select_gguf_for_arch,
        spawn_metal_step_engine,
    };

    let selection = select_muse_metal_backend(context_limit)?;
    let gguf_path = select_gguf_for_arch(model_dir, ARCH, "Muse Glimmer Metal model")?;
    let context_limit = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    let (max_chunk, chunk_source) = resolve_metal_prefill_chunk_from_env(None, context_limit)?;
    let bundle = TokenizerBundle::load_observed_for(tokenizer_dir, MUSE_GLIMMER_PROTOCOL)?;
    let (engine, context_limit) = spawn_metal_step_engine(
        MetalLaunchSpec {
            label: "muse_glimmer metal",
            open_stage: "opening Muse Glimmer Metal GGUF",
            family_dir: "muse_glimmer",
            adapter: "muse_glimmer.metal",
            selection_note: format!("selection={}", selection.label(METAL_ENV, None)),
            gguf_path,
            context_limit,
            max_chunk,
            max_seqs: 1,
            chunk_source,
            bundle: &bundle,
            kv_cache,
            reuse_limits: prefix_reuse.then_some(KEPT_LIMITS),
            numeric_path: format!("metal;kv=f16;prefill={max_chunk}"),
            default_on: false,
            ready_note,
        },
        |path, cache_rows, max_chunk| {
            MetalStepRunner::open_gguf_hybrid(path, cache_rows, max_chunk, hybrid_spec_from_mapped)
        },
    )?;
    Ok((engine, bundle, context_limit))
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn hybrid_spec_from_mapped(
    header: &crate::weights::GgufHeader,
    file_bytes: &[u8],
    row_splits: usize,
    slack: usize,
) -> Result<crate::family::step::metal_runner::HybridMetalSpec, EngError> {
    use super::{ARCH, MuseGlimmerGgufSpec};
    use crate::family::step::metal_runner::HybridMetalSpec;
    let spec = MuseGlimmerGgufSpec::from_mapped_bytes(header, file_bytes)?;
    let attn_slot_dims = spec.slot_dims(row_splits);
    let attn_slot_window = spec.slot_windows();
    let layers = spec.layers();
    let sliding_slots = spec.sliding_per_slot(slack)?;
    let position_encoding = spec.position_encoding();
    Ok(HybridMetalSpec {
        family: ARCH,
        context: spec.context,
        block_count: spec.block_count,
        hidden: spec.hidden,
        vocab: spec.vocab,
        eps: spec.eps,
        heads_q: spec.heads_q,
        heads_kv: spec.heads_kv,
        head_dim: spec.head_dim,
        rot_dims: spec.rot_dims,
        freq_base: spec.freq_base,
        freq_base_swa: Some(spec.freq_base_swa),
        gated_queries: true,
        uninterleave_qk: true,
        logit_scale: spec.logit_scale,
        embed_norm_eps: Some(spec.eps),
        final_softcap: spec.final_logit_softcapping,
        moe: None,
        dense_ff: Some(spec.ffn),
        shared_ff: None,
        max_ff: spec.ffn,
        layers,
        attn_slot_dims,
        attn_slot_window,
        attn_slot_swa: spec.is_swa,
        sliding_slots,
        position_encoding,
    })
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_muse_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    context_limit: Option<u32>,
    _prefix_reuse: bool,
    _kv_cache: Option<KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_muse_metal_backend(context_limit)?;
    unreachable!("non-Metal Muse Glimmer start is rejected by check_muse_metal_backend")
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_CONTEXT_LIMIT, MAX_CONTEXT_LIMIT, METAL_POLICY, QUALIFIED_DEFAULT_CONTEXT_LIMIT,
    };
    use crate::family::step::metal_profile::{
        MetalSelection, check_metal_selection, resolve_metal_selection,
    };

    #[test]
    fn metal_context_limits_match_documented_ceiling() {
        assert_eq!(DEFAULT_CONTEXT_LIMIT, 32_768);
        assert_eq!(QUALIFIED_DEFAULT_CONTEXT_LIMIT, 262_144);
        assert_eq!(MAX_CONTEXT_LIMIT, 262_144);
    }

    #[test]
    fn muse_metal_selection_policy_matches_qualified_profile_and_rollback() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        let small = Some(("Apple M4", 16usize << 30));
        assert_eq!(
            resolve_metal_selection(&METAL_POLICY, true, None, 32_768, None, m4_max).unwrap(),
            MetalSelection::QualifiedProfileDefault("M4 Max")
        );
        assert_eq!(
            resolve_metal_selection(&METAL_POLICY, true, None, 262_144, None, m4_max).unwrap(),
            MetalSelection::QualifiedProfileDefault("M4 Max")
        );
        assert!(matches!(
            resolve_metal_selection(&METAL_POLICY, true, None, 262_145, None, m4_max).unwrap(),
            MetalSelection::Unavailable(_)
        ));
        assert!(matches!(
            resolve_metal_selection(&METAL_POLICY, true, None, 32_768, None, small).unwrap(),
            MetalSelection::Unavailable(_)
        ));
        assert!(matches!(
            resolve_metal_selection(&METAL_POLICY, true, None, 32_768, None, None).unwrap(),
            MetalSelection::Unavailable(_)
        ));
        assert_eq!(
            resolve_metal_selection(&METAL_POLICY, true, Some("1"), 262_144, None, small).unwrap(),
            MetalSelection::ExplicitOptIn
        );
        let rollback =
            resolve_metal_selection(&METAL_POLICY, true, Some("0"), 32_768, None, m4_max).unwrap();
        assert_eq!(rollback, MetalSelection::ExplicitRollback);
        assert!(check_metal_selection(rollback, METAL_POLICY.rollback).is_err());
        assert!(matches!(
            resolve_metal_selection(&METAL_POLICY, false, None, 32_768, None, m4_max).unwrap(),
            MetalSelection::Unavailable(_)
        ));
        assert!(
            resolve_metal_selection(&METAL_POLICY, true, Some("maybe"), 32_768, None, m4_max)
                .is_err()
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and MUSE_GLIMMER_TOKENIZER_DIR on Apple Silicon Metal"]
    fn real_gguf_metal_qual_prefix_disk_cancel_and_rollback() {
        use super::{METAL_ENV, hybrid_spec_from_mapped, select_muse_metal_backend};
        use crate::family::MUSE_GLIMMER_PROTOCOL;
        use crate::family::executor::{ExecutorOps, KEPT_LIMITS};
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::{DecodeSession, SaveKind, TokenStepper};
        use crate::family::step::metal_runner::MetalStepRunner;
        use crate::family::step::metal_serve::{
            MetalDiskTierSpec, auto_metal_prefill_chunk, warm_and_build_metal_step_executor,
        };
        use crate::tokenizer::TokenizerBundle;
        use std::path::{Path, PathBuf};
        use std::time::Instant;

        let path =
            PathBuf::from(std::env::var("MUSE_GLIMMER_GGUF_FILE").expect("MUSE_GLIMMER_GGUF_FILE"));
        let tok_dir = PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR").expect("MUSE_GLIMMER_TOKENIZER_DIR"),
        );
        let bundle = TokenizerBundle::load_observed_for(&tok_dir, MUSE_GLIMMER_PROTOCOL)
            .expect("load Muse Glimmer tokenizer");
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let sampler_vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");

        // 1. Default-on selection on live M4 Max when FIFI_MUSE_METAL is unset, plus =0 refusal.
        let env_set = std::env::var_os(METAL_ENV).is_some();
        if !env_set {
            assert_eq!(
                select_muse_metal_backend(None).expect("default selection"),
                MetalSelection::QualifiedProfileDefault("M4 Max")
            );
            assert_eq!(
                select_muse_metal_backend(Some(QUALIFIED_DEFAULT_CONTEXT_LIMIT))
                    .expect("262K selection"),
                MetalSelection::QualifiedProfileDefault("M4 Max")
            );
        }
        let rb = resolve_metal_selection(
            &METAL_POLICY,
            true,
            Some("0"),
            DEFAULT_CONTEXT_LIMIT,
            None,
            Some(("Apple M4 Max", 31usize << 30)),
        )
        .expect("rollback selection");
        assert!(check_metal_selection(rb, METAL_POLICY.rollback).is_err());

        // 2. Full 262,144-context working-set admission and single-token smoke.
        let chunk_262k = auto_metal_prefill_chunk(MAX_CONTEXT_LIMIT);
        let t_262 = Instant::now();
        let mut runner_262 = MetalStepRunner::open_gguf_hybrid(
            &path,
            (MAX_CONTEXT_LIMIT as usize) + 1,
            chunk_262k,
            hybrid_spec_from_mapped,
        )
        .expect("open 262K Muse Metal");
        let live_262_mib = runner_262.live_bytes() as f64 / (1024.0 * 1024.0);
        let ws_mib = runner_262
            .recommended_max_working_set_size()
            .expect("working set") as f64
            / (1024.0 * 1024.0);
        let (tok_262, _) = runner_262.decode_greedy(200_000, 0).expect("262K greedy");
        eprintln!(
            "MUSE_METAL_QUAL_262K open_s={:.2} chunk={chunk_262k} live_mib={live_262_mib:.1} working_set_mib={ws_mib:.1} tok0={tok_262}",
            t_262.elapsed().as_secs_f64()
        );
        drop(runner_262);

        // 3. Production executor qual: SWA wrap (> 2048), warm prefix reuse, NVMe restart, abort recovery.
        const CTX: u32 = 32_768;
        const CHUNK: usize = 256;
        const TURN1_TOKENS: usize = 2560; // 10 * 256, crosses Muse sliding_window=2048
        const DECODE_STEPS: usize = 32;

        let mut turn1 = bundle
            .tokenizer()
            .encode("Review the following telemetry log and prepare a concise summary:\n")
            .expect("encode seed");
        let filler = bundle
            .tokenizer()
            .encode("Frame ok: latency 12.4 ms, active pages 256, ring aligned, checksum valid.\n")
            .expect("encode filler");
        while turn1.len() < TURN1_TOKENS {
            turn1.extend_from_slice(&filler);
        }
        turn1.truncate(TURN1_TOKENS);
        let tail_q = bundle
            .tokenizer()
            .encode("\nSummarize the key invariant in one short sentence.")
            .expect("encode tail");
        let mut full_prompt = turn1.clone();
        full_prompt.extend_from_slice(&tail_q);

        let temp_dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp_dir.path().join("kv_cache");
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(cache_dir.clone()),
            quota_bytes: Some(8u64 << 30),
        };
        let dir_bytes = |root: &Path| -> u64 {
            fn walk(p: &Path) -> u64 {
                let mut sum = 0u64;
                if let Ok(entries) = std::fs::read_dir(p) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        sum += if path.is_dir() {
                            walk(&path)
                        } else {
                            entry.metadata().map_or(0, |m| m.len())
                        };
                    }
                }
                sum
            }
            walk(root)
        };
        let argmax_low_id = |logits: &[f32]| -> u32 {
            let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i as u32
        };
        let open_exec = || {
            let runner = MetalStepRunner::open_gguf_hybrid(
                &path,
                (CTX as usize) + 1,
                CHUNK,
                hybrid_spec_from_mapped,
            )
            .expect("open 32K Muse Metal");
            warm_and_build_metal_step_executor(
                runner,
                eos.clone(),
                sampler_vocab,
                CTX,
                CHUNK,
                Some(KEPT_LIMITS),
                MetalDiskTierSpec {
                    label: "muse_glimmer metal qual",
                    family_dir: "muse_glimmer",
                    adapter: "muse_glimmer.metal",
                    kv_cache: Some(&kv_cfg),
                    text_identity: &text_identity,
                    numeric_path: format!("metal;kv=f16;prefill={CHUNK}"),
                    default_on: false,
                },
            )
            .expect("warm_and_build_metal_step_executor")
        };
        let decode_tail = |step: &mut crate::family::step::metal_runner::MetalTokenStepper| {
            step.feed(turn1[TURN1_TOKENS - 1]).expect("pending tok");
            step.feed_rows(&tail_q[..tail_q.len() - 1])
                .expect("tail prefill");
            let first = step.logits(*tail_q.last().expect("tail last")).expect("l0");
            let mut toks = vec![argmax_low_id(&first)];
            for _ in 1..DECODE_STEPS {
                let l = step.logits(*toks.last().expect("prev")).expect("decode");
                toks.push(argmax_low_id(&l));
            }
            (first, toks)
        };

        let (mut exec1, live_32_mib_bytes, prefix_note) = open_exec();
        let mut st1 = DecodeSession::default();
        exec1.reset(&mut st1).expect("reset1");
        let t_cold = Instant::now();
        for start in (0..TURN1_TOKENS).step_by(CHUNK) {
            exec1
                .prefill(&mut st1, &turn1[start..start + CHUNK])
                .expect("cold prefill");
        }
        let cold_s = t_cold.elapsed().as_secs_f64();
        assert!(
            exec1
                .save_prefix(&st1, &turn1, SaveKind::Tip)
                .expect("save tip"),
            "expected prefix save/spill"
        );
        exec1.background_drain();
        let disk_bytes = dir_bytes(&cache_dir);
        assert!(disk_bytes > 0, "expected persisted NVMe disk bytes > 0");
        let (ref_logits, ref_tokens) = decode_tail(exec1.step_mut());

        // Warm prefix restore on same executor.
        let mut st_warm = DecodeSession::default();
        let t_warm = Instant::now();
        let warm_reused = exec1
            .restore_prefix(&mut st_warm, &full_prompt)
            .expect("warm restore");
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;
        assert_eq!(warm_reused, TURN1_TOKENS, "warm prefix hit mismatch");
        let (warm_logits, warm_tokens) = decode_tail(exec1.step_mut());
        let warm_max_abs = ref_logits
            .iter()
            .zip(&warm_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(warm_tokens, ref_tokens, "warm prefix token mismatch");
        drop(exec1);

        // Process-restart NVMe disk restore on fresh executor.
        let (mut exec2, _, _) = open_exec();
        let mut st_disk = DecodeSession::default();
        let t_disk = Instant::now();
        let disk_reused = exec2
            .restore_prefix(&mut st_disk, &full_prompt)
            .expect("disk restore");
        let disk_ms = t_disk.elapsed().as_secs_f64() * 1e3;
        assert_eq!(disk_reused, TURN1_TOKENS, "disk restore count mismatch");
        let (disk_logits, disk_tokens) = decode_tail(exec2.step_mut());
        let disk_max_abs = ref_logits
            .iter()
            .zip(&disk_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(disk_tokens, ref_tokens, "disk restore token mismatch");

        // Mid-prefill abort recovery: partial prefill -> reset -> disk restore -> exact parity.
        let mut st_abort = DecodeSession::default();
        exec2.reset(&mut st_abort).expect("reset abort");
        exec2
            .prefill(&mut st_abort, &turn1[..512])
            .expect("partial prefill");
        let mut st_ok = DecodeSession::default();
        exec2.reset(&mut st_ok).expect("reset recover");
        let rec_reused = exec2
            .restore_prefix(&mut st_ok, &full_prompt)
            .expect("recover restore");
        assert_eq!(rec_reused, TURN1_TOKENS, "recovery restore mismatch");
        let (_, rec_tokens) = decode_tail(exec2.step_mut());
        assert_eq!(rec_tokens, ref_tokens, "post-abort recovery token mismatch");

        eprintln!(
            "MUSE_METAL_QUAL_32K live_mib={:.1} cold_s={cold_s:.2} disk_bytes={disk_bytes} warm_reused={warm_reused} warm_ms={warm_ms:.1} warm_max_abs={warm_max_abs:.6} disk_reused={disk_reused} disk_ms={disk_ms:.1} disk_max_abs={disk_max_abs:.6} recover_ok=true prefix_note={prefix_note}",
            live_32_mib_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and MUSE_GLIMMER_TOKENIZER_DIR on Apple Silicon Metal"]
    fn real_gguf_metal_pooled_sessions_and_int8_kv_qual() {
        use super::hybrid_spec_from_mapped;
        use crate::family::MUSE_GLIMMER_PROTOCOL;
        use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
        use crate::family::kv_format::KvFormat;
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::session::DecodeSession;
        use crate::family::step::layout::KV_INT8_G32;
        use crate::family::step::metal_pooled::{MetalPartHost, open_metal_pooled_sessions};
        use crate::family::step::metal_runner::{MetalStepRunner, MetalTokenStepper};
        use crate::tokenizer::{IncrementalDecoder, TokenizerBundle};
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::time::Instant;

        let ctx = 4096usize.max(2 * crate::family::cell_pool::INITIAL_CELLS);
        const CHUNK: usize = 128;
        const STEPS_A: usize = 16;
        const STEPS_POOLED: usize = 8;

        let path =
            PathBuf::from(std::env::var("MUSE_GLIMMER_GGUF_FILE").expect("MUSE_GLIMMER_GGUF_FILE"));
        let tok_dir = PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR").expect("MUSE_GLIMMER_TOKENIZER_DIR"),
        );
        let bundle = TokenizerBundle::load_observed_for(&tok_dir, MUSE_GLIMMER_PROTOCOL)
            .expect("load Muse Glimmer tokenizer");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let prompt_a = bundle
            .tokenizer()
            .encode("Explain why sliding-window attention bounds KV memory growth in one sentence.")
            .expect("encode prompt A");
        let prompt_b = bundle
            .tokenizer()
            .encode("List three primary colors separated by commas.")
            .expect("encode prompt B");

        let run_serial = |exec: &mut SerialDecode<MetalTokenStepper>,
                          prompt: &[u32],
                          steps: usize|
         -> Vec<u32> {
            let mut st = DecodeSession::default();
            exec.reset(&mut st).expect("serial reset");
            exec.prefill(&mut st, prompt).expect("serial prefill");
            let mut gen_state =
                GenerationState::non_sampling(IncrementalDecoder::new(bundle.tokenizer()))
                    .with_max_tokens(steps as u32);
            for _ in 0..steps {
                let batch = exec.decode(&mut st, &mut gen_state).expect("serial decode");
                if batch.finish.is_some() {
                    break;
                }
            }
            exec.history(&st)[prompt.len()..].to_vec()
        };

        // Leg A1 + Leg B: single F16 load for baselines and interleaved 2-session PooledSessions.
        let t_f16 = Instant::now();
        let runner_f16 = MetalStepRunner::open_gguf_hybrid_with_kv_format(
            &path,
            ctx,
            CHUNK,
            KvFormat::F16,
            hybrid_spec_from_mapped,
        )
        .expect("open F16 Muse Metal");
        let open_f16_s = t_f16.elapsed().as_secs_f64();
        let live_f16 = runner_f16.live_bytes() as u64;
        let ws = runner_f16.recommended_max_working_set_size().unwrap_or(0) as u64;
        let ledger =
            ResourceLedger::from_current_mac((ws > 0).then_some(ws), live_f16, None, false, 0, 0)
                .expect("mac ledger");
        let mut serial_f16 =
            SerialDecode::new(MetalTokenStepper::new(runner_f16), eos.clone(), vocab, ctx)
                .with_resource_ledger(Arc::clone(&ledger));
        let ref_a = run_serial(&mut serial_f16, &prompt_a, STEPS_A);
        let ref_b = run_serial(&mut serial_f16, &prompt_b, STEPS_POOLED);
        assert!(ref_a.len() >= STEPS_POOLED, "short ref_a={ref_a:?}");
        assert!(!ref_b.is_empty(), "empty ref_b");

        let host = MetalPartHost::new(serial_f16, eos.clone(), vocab, ctx, Arc::clone(&ledger));
        let (mut pooled, mut sess_a) =
            open_metal_pooled_sessions(host, 2, false).expect("open pooled 2");
        let mut sess_b = pooled.new_session().expect("new session B");
        pooled.reset(&mut sess_a).expect("reset A");
        pooled.reset(&mut sess_b).expect("reset B");
        pooled.prefill(&mut sess_a, &prompt_a).expect("prefill A");
        pooled.prefill(&mut sess_b, &prompt_b).expect("prefill B");
        let mut gen_a = GenerationState::non_sampling(IncrementalDecoder::new(bundle.tokenizer()))
            .with_max_tokens(STEPS_POOLED as u32);
        let mut gen_b = GenerationState::non_sampling(IncrementalDecoder::new(bundle.tokenizer()))
            .with_max_tokens(ref_b.len() as u32);
        for _ in 0..STEPS_POOLED.max(ref_b.len()) {
            if pooled.history(&sess_a).len() - prompt_a.len() < STEPS_POOLED {
                let _ = pooled
                    .decode(&mut sess_a, &mut gen_a)
                    .expect("pooled dec A");
            }
            if pooled.history(&sess_b).len() - prompt_b.len() < ref_b.len() {
                let _ = pooled
                    .decode(&mut sess_b, &mut gen_b)
                    .expect("pooled dec B");
            }
        }
        let pooled_a = pooled.history(&sess_a)[prompt_a.len()..].to_vec();
        let pooled_b = pooled.history(&sess_b)[prompt_b.len()..].to_vec();
        assert_eq!(pooled_a, ref_a[..STEPS_POOLED], "pooled session A mismatch");
        assert_eq!(pooled_b, ref_b, "pooled session B mismatch");
        eprintln!(
            "MUSE_METAL_POOLED_OK open_f16_s={open_f16_s:.2} live_f16_bytes={live_f16} a_toks={} b_toks={}",
            pooled_a.len(),
            pooled_b.len()
        );
        drop((sess_a, sess_b, pooled, ledger));

        // Leg A2: KV_INT8_G32 load, memory reduction, and greedy parity against F16 baseline.
        let t_q8 = Instant::now();
        let runner_q8 = MetalStepRunner::open_gguf_hybrid_with_kv_format(
            &path,
            ctx,
            CHUNK,
            KV_INT8_G32,
            hybrid_spec_from_mapped,
        )
        .expect("open Int8G32 Muse Metal");
        let open_q8_s = t_q8.elapsed().as_secs_f64();
        let live_q8 = runner_q8.live_bytes() as u64;
        assert!(
            live_q8 < live_f16,
            "expected Int8G32 live bytes ({live_q8}) < F16 live bytes ({live_f16})"
        );
        let mut serial_q8 = SerialDecode::new(MetalTokenStepper::new(runner_q8), eos, vocab, ctx);
        let q8_a = run_serial(&mut serial_q8, &prompt_a, STEPS_A);
        let cmp_len = ref_a.len().min(q8_a.len());
        let matches = ref_a[..cmp_len]
            .iter()
            .zip(&q8_a[..cmp_len])
            .filter(|(a, b)| a == b)
            .count();
        assert!(cmp_len > 0, "empty Int8G32 generation");
        assert!(
            q8_a.iter().all(|&tok| (tok as usize) < vocab),
            "Int8G32 emitted out-of-vocab token"
        );
        eprintln!(
            "MUSE_METAL_INT8_OK open_q8_s={open_q8_s:.2} live_q8_bytes={live_q8} delta_bytes={} matches={matches}/{cmp_len} ref_a={ref_a:?} q8_a={q8_a:?}",
            live_f16 - live_q8
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and MUSE_GLIMMER_TOKENIZER_DIR on Apple Silicon Metal"]
    fn real_gguf_metal_batched_window_f16_and_int8_qual() {
        use super::hybrid_spec_from_mapped;
        use crate::family::MUSE_GLIMMER_PROTOCOL;
        use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
        use crate::family::kv_format::KvFormat;
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::pooled_sessions::PartHost;
        use crate::family::session::DecodeSession;
        use crate::family::step::layout::KV_INT8_G32;
        use crate::family::step::metal_pooled::{MetalPartHost, open_metal_pooled_sessions};
        use crate::family::step::metal_runner::{MetalStepRunner, MetalTokenStepper};
        use crate::tokenizer::{IncrementalDecoder, TokenizerBundle};
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::time::Instant;

        let ctx = 4096usize.max(2 * crate::family::cell_pool::INITIAL_CELLS);
        const CHUNK: usize = 128;
        const STEPS: usize = 8;

        let path =
            PathBuf::from(std::env::var("MUSE_GLIMMER_GGUF_FILE").expect("MUSE_GLIMMER_GGUF_FILE"));
        let tok_dir = PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR").expect("MUSE_GLIMMER_TOKENIZER_DIR"),
        );
        let bundle = TokenizerBundle::load_observed_for(&tok_dir, MUSE_GLIMMER_PROTOCOL)
            .expect("load Muse Glimmer tokenizer");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let prompt_a = bundle
            .tokenizer()
            .encode("Explain why sliding-window attention bounds KV memory growth in one sentence.")
            .expect("encode prompt A");
        let prompt_b = bundle
            .tokenizer()
            .encode("List three primary colors separated by commas.")
            .expect("encode prompt B");

        let run_solo = |exec: &mut SerialDecode<MetalTokenStepper>,
                        prompt: &[u32],
                        steps: usize|
         -> (Vec<u32>, f64) {
            let mut st = DecodeSession::default();
            exec.reset(&mut st).expect("solo reset");
            exec.prefill(&mut st, prompt).expect("solo prefill");
            let mut gen_state =
                GenerationState::non_sampling(IncrementalDecoder::new(bundle.tokenizer()))
                    .with_max_tokens(steps as u32);
            let t0 = Instant::now();
            for _ in 0..steps {
                let batch = exec.decode(&mut st, &mut gen_state).expect("solo decode");
                if batch.finish.is_some() {
                    break;
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            (exec.history(&st)[prompt.len()..].to_vec(), elapsed_ms)
        };

        for (tag, fmt) in [("f16", KvFormat::F16), ("int8_g32", KV_INT8_G32)] {
            let t_open = Instant::now();
            let runner = MetalStepRunner::open_gguf_hybrid_with_kv_format(
                &path,
                ctx,
                CHUNK,
                fmt,
                hybrid_spec_from_mapped,
            )
            .unwrap_or_else(|err| panic!("open {tag} Muse Metal: {err:?}"));
            let open_s = t_open.elapsed().as_secs_f64();
            let live_bytes = runner.live_bytes() as u64;
            let ws = runner.recommended_max_working_set_size().unwrap_or(0) as u64;
            let ledger = ResourceLedger::from_current_mac(
                (ws > 0).then_some(ws),
                live_bytes,
                None,
                false,
                0,
                0,
            )
            .expect("mac ledger");
            let mut serial =
                SerialDecode::new(MetalTokenStepper::new(runner), eos.clone(), vocab, ctx)
                    .with_resource_ledger(Arc::clone(&ledger));
            let (ref_a, solo_a_ms) = run_solo(&mut serial, &prompt_a, STEPS);
            let (ref_b, solo_b_ms) = run_solo(&mut serial, &prompt_b, STEPS);
            let n_steps = ref_a.len().min(ref_b.len());
            assert!(
                n_steps >= 4,
                "fmt={tag} expected >= 4 decode steps, got ref_a={} ref_b={}",
                ref_a.len(),
                ref_b.len()
            );
            let solo_ms = solo_a_ms + solo_b_ms;

            let host = MetalPartHost::new(serial, eos.clone(), vocab, ctx, Arc::clone(&ledger))
                .with_batched_window(true);
            assert!(
                PartHost::batched(&host),
                "fmt={tag} expected PartHost::batched == true on Muse Metal"
            );
            let direct_rows = PartHost::direct_window_rows(&host);
            let (mut pooled, mut sess_a) =
                open_metal_pooled_sessions(host, 2, false).expect("open pooled 2");
            let mut sess_b = pooled.new_session().expect("new session B");
            pooled.reset(&mut sess_a).expect("reset A");
            pooled.reset(&mut sess_b).expect("reset B");
            pooled.prefill(&mut sess_a, &prompt_a).expect("prefill A");
            pooled.prefill(&mut sess_b, &prompt_b).expect("prefill B");

            let mut gen_a =
                GenerationState::non_sampling(IncrementalDecoder::new(bundle.tokenizer()))
                    .with_max_tokens(n_steps as u32);
            let mut gen_b =
                GenerationState::non_sampling(IncrementalDecoder::new(bundle.tokenizer()))
                    .with_max_tokens(n_steps as u32);
            let t_win = Instant::now();
            for step in 0..n_steps {
                let mut sessions = [&mut sess_a, &mut sess_b];
                let mut gens = [&mut gen_a, &mut gen_b];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .unwrap_or_else(|err| panic!("fmt={tag} step={step} decode_window: {err:?}"));
                assert_eq!(out.len(), 2, "fmt={tag} step={step} window len");
                let mut iter = out.into_iter();
                let batch_a = iter.next().expect("row 0").expect("row 0 ok");
                let batch_b = iter.next().expect("row 1").expect("row 1 ok");
                assert_eq!(
                    batch_a.tokens,
                    vec![ref_a[step]],
                    "fmt={tag} step={step} session A mismatch"
                );
                assert_eq!(
                    batch_b.tokens,
                    vec![ref_b[step]],
                    "fmt={tag} step={step} session B mismatch"
                );
            }
            let batched_ms = t_win.elapsed().as_secs_f64() * 1e3;
            let pooled_a = pooled.history(&sess_a)[prompt_a.len()..].to_vec();
            let pooled_b = pooled.history(&sess_b)[prompt_b.len()..].to_vec();
            assert_eq!(pooled_a, ref_a[..n_steps], "fmt={tag} pooled_a mismatch");
            assert_eq!(pooled_b, ref_b[..n_steps], "fmt={tag} pooled_b mismatch");
            eprintln!(
                "MUSE_METAL_BATCHED_WINDOW_OK fmt={tag} open_s={open_s:.2} live_bytes={live_bytes} direct_rows={direct_rows} steps={n_steps} solo_ms={solo_ms:.2} batched_ms={batched_ms:.2} parity=exact"
            );
            drop((sess_a, sess_b, pooled, ledger));
        }
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and MUSE_GLIMMER_TOKENIZER_DIR on Apple Silicon Metal"]
    fn real_gguf_metal_feed_prompt_spans_parity() {
        use super::hybrid_spec_from_mapped;
        use crate::family::MUSE_GLIMMER_PROTOCOL;
        use crate::family::executor::SerialDecode;
        use crate::family::kv_format::KvFormat;
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::mmproj::{PromptSpan, feed_prompt_spans};
        use crate::family::session::TokenStepper;
        use crate::family::step::metal_pooled::MetalPartHost;
        use crate::family::step::metal_runner::{MetalStepRunner, MetalTokenStepper};
        use crate::tokenizer::TokenizerBundle;
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::time::Instant;

        let ctx = 4096usize;
        const CHUNK: usize = 128;
        let path =
            PathBuf::from(std::env::var("MUSE_GLIMMER_GGUF_FILE").expect("MUSE_GLIMMER_GGUF_FILE"));
        let tok_dir = PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR").expect("MUSE_GLIMMER_TOKENIZER_DIR"),
        );
        let bundle = TokenizerBundle::load_observed_for(&tok_dir, MUSE_GLIMMER_PROTOCOL)
            .expect("load Muse Glimmer tokenizer");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let prompt = bundle
            .tokenizer()
            .encode("Explain why sliding-window attention bounds KV memory growth in one sentence.")
            .expect("encode prompt");
        assert!(prompt.len() >= 6, "prompt too short: {}", prompt.len());
        let last = *prompt.last().expect("last token");
        let prefix = &prompt[..prompt.len() - 1];
        let split_a = prefix.len() / 3;
        let split_b = (prefix.len() * 2) / 3;
        assert!(split_a >= 1 && split_b > split_a && split_b < prefix.len());

        let t_open = Instant::now();
        let runner = MetalStepRunner::open_gguf_hybrid_with_kv_format(
            &path,
            ctx,
            CHUNK,
            KvFormat::F16,
            hybrid_spec_from_mapped,
        )
        .expect("open Muse Glimmer Metal F16");
        let open_s = t_open.elapsed().as_secs_f64();
        let live_bytes = runner.live_bytes() as u64;
        let ws = runner.recommended_max_working_set_size().unwrap_or(0) as u64;
        let hidden = runner.hidden();
        let mut mid_rows = Vec::with_capacity((split_b - split_a) * hidden);
        for &tok in &prefix[split_a..split_b] {
            mid_rows.extend_from_slice(&runner.embed_row_for_test(tok).expect("embed_row"));
        }

        let mut stepper = MetalTokenStepper::new(runner);
        stepper.reset().expect("reset ref");
        stepper.feed_rows(prefix).expect("feed_rows ref");
        let ref_logits = stepper.logits(last).expect("ref logits");

        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| i)
                .unwrap()
        };

        // Guard checks must reject invalid spans without poisoning stepper state.
        stepper.reset().expect("reset splice");
        let bad_nan = vec![f32::NAN; hidden];
        let err = feed_prompt_spans(
            &mut stepper,
            &[
                PromptSpan::Tokens(&prefix[..split_a]),
                PromptSpan::Embeds {
                    rows: &bad_nan,
                    n_rows: 1,
                    row_width: hidden,
                    content_digest: [0x11; 32],
                },
            ],
            Some([0x22; 32]),
        )
        .expect_err("NaN embed span must fail");
        assert!(matches!(err, crate::EngError::BadRequest(_)));
        assert_eq!(stepper.fed(), 0);

        // Live spliced feed via TokenStepper + feed_prompt_spans.
        let spans_a = [
            PromptSpan::Tokens(&prefix[..split_a]),
            PromptSpan::Embeds {
                rows: &mid_rows,
                n_rows: split_b - split_a,
                row_width: hidden,
                content_digest: [0x11; 32],
            },
            PromptSpan::Tokens(&prefix[split_b..]),
        ];
        let summary_a =
            feed_prompt_spans(&mut stepper, &spans_a, Some([0x22; 32])).expect("feed_prompt_spans");
        assert!(summary_a.has_embeds);
        assert!(!summary_a.allow_token_only_prefix_reuse);
        assert_eq!(summary_a.token_rows, split_a + (prefix.len() - split_b));
        assert_eq!(summary_a.embed_rows, split_b - split_a);
        assert_eq!(summary_a.total_rows, prefix.len());
        let key_a = summary_a.prefix_cache_key.expect("prefix_cache_key");
        let splice_logits = stepper.logits(last).expect("splice logits");
        let max_abs = splice_logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs <= 2e-3,
            "spliced feed_prompt_spans vs feed_rows max_abs={max_abs}"
        );
        assert_eq!(argmax(&splice_logits), argmax(&ref_logits));

        // Verify distinct content digest produces a distinct cache key and MetalPartHost delegates.
        let spans_b = [
            PromptSpan::Tokens(&prefix[..split_a]),
            PromptSpan::Embeds {
                rows: &mid_rows,
                n_rows: split_b - split_a,
                row_width: hidden,
                content_digest: [0x33; 32],
            },
            PromptSpan::Tokens(&prefix[split_b..]),
        ];
        let ledger =
            ResourceLedger::from_current_mac((ws > 0).then_some(ws), live_bytes, None, false, 0, 0)
                .expect("mac ledger");
        let serial =
            SerialDecode::new(stepper, eos, vocab, ctx).with_resource_ledger(Arc::clone(&ledger));
        let mut host =
            MetalPartHost::new(serial, bundle.eos_token_ids().to_vec(), vocab, ctx, ledger);
        host.reset().expect("host reset");
        assert!(host.supports_embed_rows());
        let summary_b = feed_prompt_spans(&mut host, &spans_b, Some([0x22; 32]))
            .expect("host feed_prompt_spans");
        let key_b = summary_b.prefix_cache_key.expect("key_b");
        assert_ne!(key_a, key_b, "distinct media digest must isolate cache key");
        let host_logits = host.logits(last).expect("host logits");
        let host_max_abs = host_logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            host_max_abs <= 2e-3,
            "MetalPartHost feed_prompt_spans vs feed_rows max_abs={host_max_abs}"
        );
        assert_eq!(argmax(&host_logits), argmax(&ref_logits));

        eprintln!(
            "MUSE_METAL_FEED_PROMPT_SPANS_OK open_s={open_s:.2} prefix_len={} mid_embed={} hidden={hidden} max_abs={max_abs:.6} host_max_abs={host_max_abs:.6} argmax={}",
            prefix.len(),
            split_b - split_a,
            argmax(&splice_logits)
        );
    }
}
