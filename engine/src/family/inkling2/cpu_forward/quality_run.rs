//! The Inkling quality leg: teacher-forced scoring of a fixed token stream on one GGUF file,
//! through the CUDA forward the server runs. Each window's prompt goes in the served prompt
//! chunks (`FIFI_INKLING_CUDA_PREFILL_ROWS`, 512 when unset) and each scored position is a decode
//! token, so the process's switches select the arm. The sidecars are those of
//! `family::teacher_forced`.

use super::CpuForward;
use crate::family::{
    inkling2::{TextBackend, serve::prefill_rows},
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
