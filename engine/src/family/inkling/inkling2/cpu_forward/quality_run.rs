//! The Inkling quality leg: teacher-forced scoring of a fixed token stream on one GGUF file,
//! through the CUDA forward the server runs. Each window's prompt goes in the served prompt
//! chunks (`FIFI_INKLING_CUDA_PREFILL_ROWS`, 512 when unset) and each scored position is a decode
//! token, so the process's switches select the arm. The sidecars are those of
//! `family::teacher_forced`.

use super::CpuForward;
use crate::family::{
    inkling::inkling2::{TextBackend, serve::prefill_rows},
    session::TokenStepper,
    teacher_forced::{Run, score_windows},
};
use std::{cell::RefCell, path::Path};

type RouteLog = Vec<(usize, Vec<usize>)>;

thread_local! {
    static ROUTE_LOG: RefCell<Option<RouteLog>> = const { RefCell::new(None) };
}

pub(super) fn record_route(layer: usize, selected: &[usize]) {
    ROUTE_LOG.with(|slot| {
        if let Some(log) = slot.borrow_mut().as_mut() {
            log.push((layer, selected.to_vec()));
        }
    });
}

#[test]
#[ignore = "the 3090 under fifi-gpu-run: KVQ_MODEL (an Inkling GGUF), KVQ_IDS, KVQ_IDS_SHA, KVQ_LAYOUT, KVQ_WINDOWS, KVQ_OUT, optional KVQ_REF"]
fn inkling_quality_leg() {
    let run = Run::from_env().expect("run");
    let model = std::env::var_os("KVQ_MODEL").expect("KVQ_MODEL");
    let mut forward = CpuForward::open(Path::new(&model), run.context + 1).expect("model");
    forward.enable_cuda(0).expect("CUDA");
    assert!(forward.supports_grouped_prefill(), "grouped prompt prefill");
    let chunk = prefill_rows(TextBackend::Cuda).expect("prompt chunk");
    let vocab = forward.spec.unpadded_vocab_size as usize;
    println!("kvq Inkling prompt chunk {chunk} vocabulary {vocab}");
    score_windows(&mut forward, &run, chunk, vocab).expect("windows");
}

/// Dumps per-token `(token, pass, layer, experts)` core-layer routing traces across the Inkling
/// 12-window corpus for offline DuoMI cross-pass residency simulation.
/// Run with host-routed decode (`FIFI_INKLING_CUDA_RESIDENT_TOKEN=0`,
/// `FIFI_INKLING_CUDA_RESIDENT_VISIT=0`, `FIFI_INKLING_CUDA_CHAIN_MLP_EXPERTS=0`,
/// `FIFI_INKLING_CUDA_DEVICE_ROUTING=0`) so every decode visit calls `observe_route`.
#[test]
#[ignore = "requires FIFI_INKLING2_GGUF, FIFI_INKLING2_CORPUS_DIR, FIFI_DUOMI_TRACE_OUT"]
fn dump_inkling2_duomi_routing_trace() {
    let model = std::env::var_os("FIFI_INKLING2_GGUF").expect("FIFI_INKLING2_GGUF");
    let corpus =
        Path::new(&std::env::var_os("FIFI_INKLING2_CORPUS_DIR").expect("FIFI_INKLING2_CORPUS_DIR"))
            .to_path_buf();
    let out_path = std::env::var_os("FIFI_DUOMI_TRACE_OUT").expect("FIFI_DUOMI_TRACE_OUT");
    let per_window: usize = std::env::var("FIFI_DUOMI_TOKENS_PER_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let max_prompt: usize = std::env::var("FIFI_DUOMI_MAX_PROMPT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);

    let layout: serde_json::Value =
        serde_json::from_slice(&std::fs::read(corpus.join("layout.json")).expect("layout.json"))
            .expect("parse layout.json");
    let windows: Vec<(usize, usize, usize)> = layout["windows"]
        .as_array()
        .expect("windows array")
        .iter()
        .map(|w| {
            (
                w[0].as_u64().expect("lo") as usize,
                w[1].as_u64().expect("score_lo") as usize,
                w[2].as_u64().expect("hi") as usize,
            )
        })
        .collect();
    let ids_raw = std::fs::read(corpus.join("ids.u32")).expect("ids.u32");
    let ids: Vec<u32> = ids_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();

    // Measure exact per-expert byte footprint from core layer 6 in the GGUF header.
    let gguf = crate::weights::GgufWeights::open_any_type(
        Path::new(&model),
        crate::weights::GgufLimits {
            max_header_bytes: 64 << 20,
            max_tensor_bytes: 4 << 30,
        },
        None,
    )
    .expect("open inkling gguf");
    let n_experts = 128u64;
    let layer6_exps_bytes: u64 = gguf
        .header()
        .tensors()
        .iter()
        .filter(|t| t.name().starts_with("blk.6.ffn_") && t.name().ends_with("_exps.weight"))
        .map(|t| t.byte_len())
        .sum();
    let expert_bytes = (layer6_exps_bytes / n_experts).max(1);
    drop(gguf);

    let mut forward =
        CpuForward::open(Path::new(&model), max_prompt + per_window + 16).expect("model");
    forward.enable_cuda(0).expect("CUDA");
    let core_start = forward.spec.core.core_start;
    let core_end = forward.spec.core.core_end;
    let num_passes = forward.spec.core.num_passes;
    let core_len = core_end - core_start;

    let mut events = Vec::new();
    let mut global_tok = 0usize;
    for (wi, &(lo, score_lo, hi)) in windows.iter().enumerate() {
        forward.reset();
        let prompt_lo = score_lo.saturating_sub(max_prompt).max(lo);
        let prompt = &ids[prompt_lo..score_lo];
        if !prompt.is_empty() {
            forward.feed_rows(prompt).expect("prefill prompt");
        }
        let n_score = per_window.min(hi.saturating_sub(score_lo));
        for dt in 0..n_score {
            ROUTE_LOG.with(|slot| *slot.borrow_mut() = Some(Vec::with_capacity(48)));
            forward.feed(ids[score_lo + dt]).expect("decode token");
            let visits = ROUTE_LOG
                .with(|slot| slot.borrow_mut().take())
                .unwrap_or_default();
            assert_eq!(
                visits.len(),
                forward.visits.len(),
                "expected {} visits per decode token (set host-routed decode switches), got {}",
                forward.visits.len(),
                visits.len()
            );
            for pass in 0..num_passes {
                let base = core_start + pass * core_len;
                for offset in 0..core_len {
                    let (layer, ref picks) = visits[base + offset];
                    assert_eq!(layer, core_start + offset);
                    events.push(serde_json::json!({
                        "token": global_tok,
                        "window": wi,
                        "pass": pass,
                        "layer": layer,
                        "experts": picks,
                    }));
                }
            }
            global_tok += 1;
        }
        eprintln!(
            "duomi_trace: window {wi}/{} done ({global_tok} tokens, {} events)",
            windows.len(),
            events.len()
        );
    }

    let payload = serde_json::json!({
        "expert_bytes": expert_bytes,
        "tokens": global_tok,
        "windows": windows.len(),
        "events": events,
    });
    std::fs::write(&out_path, serde_json::to_vec(&payload).expect("serialize"))
        .expect("write trace json");
    eprintln!(
        "duomi_trace: wrote {} events ({global_tok} tokens, expert_bytes={expert_bytes}) to {:?}",
        events.len(),
        out_path
    );
}

#[test]
#[ignore = "requires leased RTX 3090, FIFI_INKLING_MODEL_DIR, FIFI_MOE_EVICT=1, and FIFI_MOE_HEAT_EPOCH_STEPS<=4"]
fn inkling2_per_expert_compaction_and_whole_layer_fallback_qual() {
    use crate::family::inkling::inkling2::cpu_weights::Weights;

    let path = std::env::var_os("FIFI_INKLING_MODEL_DIR")
        .expect("FIFI_INKLING_MODEL_DIR must point to Inkling-2 GGUF");
    let decode_steps: usize = std::env::var("FIFI_QUAL_DECODE_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let prompt_len: u32 = std::env::var("FIFI_QUAL_PROMPT_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32)
        .max(2);

    let mut f = CpuForward::open(Path::new(&path), 1024).expect("open inkling2");
    f.enable_cuda(0).expect("enable cuda");

    let prompt_a: Vec<u32> = (100..100 + prompt_len).collect();
    let prompt_b: Vec<u32> = (500..500 + prompt_len).collect();

    let run_greedy = |model: &mut CpuForward, prompt: &[u32], steps: usize| -> (Vec<u32>, f64) {
        model.reset();
        for &tok in &prompt[..prompt.len() - 1] {
            model.token(tok, false).expect("prefill tok");
        }
        let mut cur = *prompt.last().expect("prompt non-empty");
        let mut out = Vec::with_capacity(steps);
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            let next = if let Some(tok) = model
                .greedy_resident_token(cur, model.spec.unpadded_vocab_size as usize)
                .expect("greedy_resident_token")
            {
                tok
            } else {
                let logits = model.token(cur, true).expect("decode tok").expect("logits");
                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .expect("argmax")
                    .0 as u32
            };
            out.push(next);
            cur = next;
        }
        let ms_per_tok = (t0.elapsed().as_secs_f64() * 1000.0) / (steps.max(1) as f64);
        (out, ms_per_tok)
    };

    let graph_replays = |model: &CpuForward| -> u64 {
        let Weights::Gguf(w) = &model.weights else {
            return 0;
        };
        w.moe_heat_report()
            .and_then(|r| r.gpu_stats)
            .map_or(0, |s| s.graph_replays)
    };

    // Phase 1: Full-resident ResidentToken baseline (zero taps, zero test flags; builds routing
    // heat epochs + oracle for Phase 3 post-restore ResidentToken CUDA Graph re-entry).
    assert!(
        f.taps.is_empty(),
        "candidate execution must run without diagnostic taps"
    );
    let (base_rt_a, base_rt_a_ms) = run_greedy(&mut f, &prompt_a, decode_steps);
    let (base_rt_b, base_rt_b_ms) = run_greedy(&mut f, &prompt_b, decode_steps);
    let replays_before = graph_replays(&f);

    // Phase 2: Runtime per-expert physical compaction under demand (256 MiB target, zero taps).
    assert!(
        f.taps.is_empty(),
        "Phase 2 candidate must run without diagnostic taps"
    );
    let (evicted, freed_bytes) = f
        .reclaim_experts_for_demand(256 << 20, false)
        .expect("reclaim_experts_for_demand");
    assert!(
        evicted > 0,
        "expected per-expert compaction to evict cold experts"
    );
    assert!(
        freed_bytes >= (200 << 20),
        "expected >= 200 MiB physically freed, got {freed_bytes}"
    );
    let compacted_layers = match &f.weights {
        Weights::Gguf(w) => w.cold_layers_for_test(),
        _ => unreachable!(),
    };
    assert!(
        !compacted_layers.is_empty(),
        "expected at least one compacted layer"
    );
    let (comp_a, comp_a_ms) = run_greedy(&mut f, &prompt_a, decode_steps);
    let (comp_b, comp_b_ms) = run_greedy(&mut f, &prompt_b, decode_steps);

    let evict_rep_during = match &f.weights {
        Weights::Gguf(w) => w.moe_evict_report().expect("moe_evict_report"),
        _ => unreachable!(),
    };
    assert_eq!(evict_rep_during.evicted_experts as usize, evicted);

    // Phase 3: Idle slack restoration back to full residency + ResidentToken CUDA Graph re-entry
    // (zero taps, zero test flags).
    assert!(
        f.taps.is_empty(),
        "Phase 3 candidate must run without diagnostic taps"
    );
    let (restored, restored_bytes) = f
        .restore_experts_on_slack(4 << 30, false)
        .expect("restore_experts_on_slack");
    assert_eq!(
        restored, evicted,
        "all compacted experts must restore cleanly on slack"
    );
    let evict_rep_after = match &f.weights {
        Weights::Gguf(w) => w.moe_evict_report().expect("moe_evict_report"),
        _ => unreachable!(),
    };
    assert_eq!(evict_rep_after.evicted_experts, 0);

    let (rest_a, rest_a_ms) = run_greedy(&mut f, &prompt_a, decode_steps);
    let (rest_b, rest_b_ms) = run_greedy(&mut f, &prompt_b, decode_steps);
    assert_eq!(
        rest_a, base_rt_a,
        "post-restore prompt A greedy parity failed"
    );
    assert_eq!(
        rest_b, base_rt_b,
        "post-restore prompt B greedy parity failed"
    );
    let replays_after = graph_replays(&f);
    assert!(
        replays_after > replays_before,
        "ResidentToken CUDA Graph must re-enter after full restoration (before={replays_before}, after={replays_after})"
    );

    // Unmeasured full-resident host-routed oracle verification (0 experts evicted; isolates
    // physical expert compaction from ResidentVisit vs host-routed FMA rounding, kept completely
    // outside candidate runtime measurements).
    let set_forced = |model: &mut CpuForward, layers: &[u32]| {
        if let Weights::Gguf(w) = &model.weights {
            w.set_forced_host_route_layers_for_test(layers);
        }
        model.resident_token = None;
    };
    set_forced(&mut f, &compacted_layers);
    let (oracle_comp_a, _) = run_greedy(&mut f, &prompt_a, decode_steps);
    let (oracle_comp_b, _) = run_greedy(&mut f, &prompt_b, decode_steps);
    set_forced(&mut f, &[0]);
    let (oracle_whole_a, _) = run_greedy(&mut f, &prompt_a, decode_steps.min(8));
    set_forced(&mut f, &[]);

    assert_eq!(
        comp_a, oracle_comp_a,
        "matched prompt greedy parity failed under per-expert compaction"
    );
    assert_eq!(
        comp_b, oracle_comp_b,
        "novel prompt greedy parity failed under per-expert compaction"
    );

    // Phase 4: Verify 4c6a45e6b whole-layer eviction fallback remains intact & exact (zero taps).
    assert!(
        f.taps.is_empty(),
        "Phase 4 candidate must run without diagnostic taps"
    );
    let whole_freed = match &f.weights {
        Weights::Gguf(w) => w.evict_whole_layer_for_test(0),
        _ => unreachable!(),
    };
    f.resident_token = None;
    assert!(
        whole_freed > 0,
        "whole-layer fallback must free layer 0 VRAM"
    );
    let (whole_a, whole_a_ms) = run_greedy(&mut f, &prompt_a, decode_steps.min(8));
    assert_eq!(
        whole_a, oracle_whole_a,
        "whole-layer fallback greedy parity failed"
    );

    let batch_streamed = match &f.weights {
        Weights::Gguf(w) => w.batch_streamed_for_test(),
        _ => unreachable!(),
    };

    let summary = serde_json::json!({
        "decode_steps": decode_steps,
        "batch_streamed": batch_streamed,
        "compacted_layers": compacted_layers,
        "evicted_experts": evicted,
        "freed_bytes": freed_bytes,
        "freed_mib": (freed_bytes as f64) / (1024.0 * 1024.0),
        "restored_experts": restored,
        "restored_bytes": restored_bytes,
        "restored_mib": (restored_bytes as f64) / (1024.0 * 1024.0),
        "whole_layer0_freed_bytes": whole_freed,
        "whole_layer0_freed_mib": (whole_freed as f64) / (1024.0 * 1024.0),
        "base_rt_a_ms_tok": base_rt_a_ms,
        "base_rt_b_ms_tok": base_rt_b_ms,
        "comp_a_ms_tok": comp_a_ms,
        "comp_b_ms_tok": comp_b_ms,
        "rest_a_ms_tok": rest_a_ms,
        "rest_b_ms_tok": rest_b_ms,
        "whole_a_ms_tok": whole_a_ms,
        "replays_before": replays_before,
        "replays_after": replays_after,
        "physical_reloads_total": evict_rep_during.physical_reloads_total,
        "physical_reload_bytes_total": evict_rep_during.physical_reload_bytes_total,
        "observed_pcie_gb_s": evict_rep_during.observed_pcie_gb_s,
        "matched_compaction_parity": true,
        "novel_compaction_parity": true,
        "post_restore_rt_a_parity": true,
        "post_restore_rt_b_parity": true,
        "whole_layer_fallback_parity": true,
    });
    if let Some(out) = std::env::var_os("FIFI_QUAL_OUT") {
        std::fs::write(&out, serde_json::to_vec_pretty(&summary).expect("json"))
            .expect("write FIFI_QUAL_OUT");
    }
    eprintln!("fifi: inkling2_per_expert_qual {summary}");
}

#[test]
#[ignore = "requires leased RTX 3090, FIFI_INKLING_MODEL_DIR, and FIFI_MOE_EVICT unset"]
fn inkling2_8k_no_pressure_retains_full_resident_token() {
    use crate::family::inkling::inkling2::cpu_weights::Weights;

    let path = std::env::var_os("FIFI_INKLING_MODEL_DIR")
        .expect("FIFI_INKLING_MODEL_DIR must point to Inkling-2 GGUF");
    assert!(
        std::env::var_os("FIFI_MOE_EVICT").is_none(),
        "test verifies default unset FIFI_MOE_EVICT behavior"
    );
    let mut f = CpuForward::open(Path::new(&path), 8192).expect("open inkling2 8K");
    f.enable_cuda(0).expect("enable cuda");

    let Weights::Gguf(w) = &f.weights else {
        panic!("expected GGUF weights");
    };
    assert!(
        w.moe_evict_report().is_none(),
        "8K no-pressure load with FIFI_MOE_EVICT unset must keep moe_evict unarmed"
    );
    assert!(
        w.cold_layers_for_test().is_empty(),
        "8K no-pressure load must keep all 24 expert layers resident"
    );
    assert!(
        !w.batch_streamed_for_test(),
        "8K no-pressure load must keep batch_streamed off (zero extra staging VRAM)"
    );

    f.reset();
    for tok in 100..115u32 {
        f.token(tok, false).expect("prefill");
    }
    let next = f
        .greedy_resident_token(115, f.spec.unpadded_vocab_size as usize)
        .expect("greedy_resident_token");
    assert!(
        next.is_some(),
        "8K no-pressure load must retain full-resident ResidentToken decode"
    );
    eprintln!("fifi: inkling2_8k_no_pressure_ok first_tok={:?}", next);
}
