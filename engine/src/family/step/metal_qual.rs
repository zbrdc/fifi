//! Metal-only real-model qualification harnesses on Apple Silicon.
//!
//! Runs teacher-forced KLD scoring (`KVQ1` / `LLR1` sidecars via [`crate::family::teacher_forced`]),
//! full-sequence greedy prefill-vs-sequential parity, multi-length prefill sweeps, repeated-run
//! streaming ITL latency distributions, and unified-memory / thermal telemetry over
//! [`MetalStepRunner`]. Every live test is `#[ignore]` and requires local checkpoint files.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use super::metal_runner::{MetalStepRunner, MetalTokenStepper};
use crate::family::teacher_forced::{Run, score_windows};
use serde_json::{Value, json};

const DEFAULT_Q36_SAMPLER_VOCAB: usize = 248_077;
const DEFAULT_MAX_CHUNK: usize = 16;
const DEFAULT_FEED_ROWS: usize = 1024;

fn default_q36_model_path() -> PathBuf {
    if let Ok(path) = std::env::var("KVQ_MODEL").or_else(|_| std::env::var("METAL_Q36_GGUF")) {
        return PathBuf::from(path);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(format!(
        "{home}/fifi/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-Q4_K_M.gguf"
    ))
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn load_ids_or_fallback(min_len: usize) -> (Vec<u32>, String) {
    if let Ok(path) = std::env::var("KVQ_IDS") {
        let bytes = std::fs::read(&path).expect("read KVQ_IDS");
        let ids: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(
            ids.len() >= min_len,
            "KVQ_IDS has {} tokens, need at least {min_len}",
            ids.len()
        );
        return (ids, path);
    }
    // Deterministic fallback repeating "The capital of France is Paris." tokens.
    let seed = [760u32, 6511, 314, 9338, 369, 11751, 13];
    let ids = seed.iter().copied().cycle().take(min_len).collect();
    (ids, "synthetic-repeat".to_owned())
}

fn write_optional_json(value: &Value) {
    if let Ok(out) = std::env::var("METAL_QUAL_OUT") {
        let path = Path::new(&out);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).expect("create METAL_QUAL_OUT parent");
        }
        let body = serde_json::to_string_pretty(value).expect("serialize JSON");
        std::fs::write(path, format!("{body}\n")).expect("write METAL_QUAL_OUT");
        println!("METAL_QUAL_WROTE {out}");
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize_latencies(samples_ms: &[f64]) -> Value {
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len() as f64;
    let sum: f64 = sorted.iter().sum();
    let mean = if sorted.is_empty() { 0.0 } else { sum / n };
    let var = if sorted.len() > 1 {
        sorted.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let stddev = var.sqrt();
    let tok_s = if sum > 0.0 { (n * 1000.0) / sum } else { 0.0 };
    json!({
        "count": sorted.len(),
        "total_ms": sum,
        "min_ms": sorted.first().copied().unwrap_or(0.0),
        "p50_ms": percentile_sorted(&sorted, 50.0),
        "p95_ms": percentile_sorted(&sorted, 95.0),
        "p99_ms": percentile_sorted(&sorted, 99.0),
        "max_ms": sorted.last().copied().unwrap_or(0.0),
        "mean_ms": mean,
        "stddev_ms": stddev,
        "tok_s": tok_s,
    })
}

fn process_rss_vsz_kib() -> (u64, u64) {
    let pid = std::process::id().to_string();
    let out = Command::new("/bin/ps")
        .args(["-o", "rss=,vsz=", "-p", &pid])
        .output();
    let Ok(out) = out else {
        return (0, 0);
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut nums = text
        .split_whitespace()
        .filter_map(|s| s.parse::<u64>().ok());
    (nums.next().unwrap_or(0), nums.next().unwrap_or(0))
}

fn pmset_therm_lines() -> Vec<String> {
    let Ok(out) = Command::new("/usr/bin/pmset")
        .args(["-g", "therm"])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect()
}

fn memory_pressure_summary() -> Vec<String> {
    let Ok(out) = Command::new("/usr/bin/memory_pressure").output() else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| {
            l.starts_with("The system has")
                || l.starts_with("Pages free:")
                || l.starts_with("Pages active:")
                || l.starts_with("Pages inactive:")
                || l.starts_with("Swapins:")
                || l.starts_with("Swapouts:")
                || l.starts_with("System-wide memory free percentage:")
        })
        .map(str::to_owned)
        .collect()
}

fn mem_snapshot(label: &str, runner: Option<&MetalStepRunner>) -> Value {
    let (rss_kib, vsz_kib) = process_rss_vsz_kib();
    let (live_bytes, live_buffers) = runner
        .map(|r| (r.live_bytes(), r.live_buffers()))
        .unwrap_or((0, 0));
    json!({
        "checkpoint": label,
        "metal_live_bytes": live_bytes,
        "metal_live_gib": (live_bytes as f64) / ((1u64 << 30) as f64),
        "metal_live_buffers": live_buffers,
        "process_rss_kib": rss_kib,
        "process_rss_gib": ((rss_kib as f64) * 1024.0) / ((1u64 << 30) as f64),
        "process_vsz_kib": vsz_kib,
        "pmset_therm": pmset_therm_lines(),
        "memory_pressure": memory_pressure_summary(),
    })
}

fn argmax_low_id(logits: &[f32]) -> (u32, f32) {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_id = idx;
        }
    }
    (best_id as u32, best_val)
}

/// Teacher-forced KLD quality leg for Qwen 3.6 35B-A3B on Metal, writing standard `KVQ1`
/// sidecars (and optional `LLR1` logit rows) compatible with `scripts/kld_vs_llamacpp/scorecard.py`.
#[test]
#[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf and KVQ_* env vars on Apple Silicon"]
fn metal_qwen36_kld_leg() {
    let run = Run::from_env().expect("KVQ run env");
    let model_path = default_q36_model_path();
    let sampler_vocab = env_usize("KVQ_SAMPLER_VOCAB", DEFAULT_Q36_SAMPLER_VOCAB);
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let feed_rows = env_usize("KVQ_FEED_ROWS", DEFAULT_FEED_ROWS);
    let cache_rows = env_usize("KVQ_CACHE_ROWS", run.context + 1);

    let t0 = Instant::now();
    let runner = MetalStepRunner::open_gguf_qwen(&model_path, cache_rows, max_chunk)
        .expect("open Qwen3.6 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();
    println!(
        "metal_qwen36_kld_leg: loaded {} in {load_s:.2}s (vocab={}, sampler_vocab={sampler_vocab}, cache_rows={cache_rows}, max_chunk={max_chunk}, feed_rows={feed_rows}, metal_live_bytes={})",
        model_path.display(),
        runner.vocab(),
        runner.live_bytes()
    );

    let mut stepper = MetalTokenStepper::new(runner);
    score_windows(&mut stepper, &run, feed_rows, sampler_vocab).expect("score_windows");
}

/// Full-sequence greedy parity: compares chunked prefill + greedy decode against pure
/// token-by-token sequential decode over 64 generated tokens on multiple prompts, logging
/// exact token IDs and per-step logit diffs.
#[test]
#[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf on Apple Silicon"]
fn metal_qwen36_greedy_parity() {
    let model_path = default_q36_model_path();
    let gen_steps = env_usize("METAL_PARITY_STEPS", 64);
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let (ids, ids_source) = load_ids_or_fallback(256);

    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("capital_of_france", vec![760, 6511, 314, 9338, 369]),
        ("corpus_w0_p64", ids[0..64].to_vec()),
        ("corpus_w0_p128_offset64", ids[64..192].to_vec()),
    ];
    let max_total = prompts
        .iter()
        .map(|(_, p)| p.len() + gen_steps)
        .max()
        .unwrap_or(256);

    let t0 = Instant::now();
    let mut runner = MetalStepRunner::open_gguf_qwen(&model_path, max_total + 16, max_chunk)
        .expect("open Qwen3.6 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();

    let mut cases = Vec::new();
    let mut all_exact_token_match = true;
    for (name, prompt) in &prompts {
        // Path A: chunked prefill of prompt[..len-1], then greedy decode from prompt[len-1].
        runner.reset().expect("reset prefill");
        runner
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("prefill");
        let mut prefill_gen = Vec::with_capacity(gen_steps);
        let mut prefill_logits_list = Vec::with_capacity(gen_steps);
        let mut tok = *prompt.last().unwrap();
        for pos in (prompt.len() - 1..).take(gen_steps) {
            let logits = runner.decode_logits(tok, pos).expect("prefill decode");
            let (id, _) = argmax_low_id(&logits);
            prefill_gen.push(id);
            prefill_logits_list.push(logits);
            tok = id;
        }

        // Path B: pure token-by-token sequential decode for the entire prompt + generation.
        runner.reset().expect("reset seq");
        for (p, &t) in prompt[..prompt.len() - 1].iter().enumerate() {
            let _ = runner.decode_logits(t, p).expect("seq prompt decode");
        }
        let mut seq_gen = Vec::with_capacity(gen_steps);
        let mut tok = *prompt.last().unwrap();
        let mut max_logit_diff = 0.0f32;
        let mut first_token_max_logit_diff = 0.0f32;
        let mut agree_steps = 0usize;
        let mut first_divergence_step: Option<usize> = None;

        for (step_idx, pos) in (prompt.len() - 1..).take(gen_steps).enumerate() {
            let seq_logits = runner.decode_logits(tok, pos).expect("seq gen decode");
            let (id, _) = argmax_low_id(&seq_logits);
            seq_gen.push(id);
            if id == prefill_gen[step_idx] {
                agree_steps += 1;
            } else if first_divergence_step.is_none() {
                first_divergence_step = Some(step_idx);
            }
            let step_diff = prefill_logits_list[step_idx]
                .iter()
                .zip(&seq_logits)
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            if step_idx == 0 {
                first_token_max_logit_diff = step_diff;
            }
            if first_divergence_step.is_none() {
                max_logit_diff = max_logit_diff.max(step_diff);
            }
            tok = id;
        }

        if agree_steps != gen_steps {
            all_exact_token_match = false;
        }
        println!(
            "METAL_Q36_GREEDY_PARITY case={name} prompt_len={} gen_steps={gen_steps} \
             agree={agree_steps}/{gen_steps} first_div={first_divergence_step:?} \
             first_tok_max_diff={first_token_max_logit_diff:.6} prefix_max_diff={max_logit_diff:.6}",
            prompt.len()
        );
        cases.push(json!({
            "case": name,
            "prompt_len": prompt.len(),
            "prompt_ids": prompt,
            "gen_steps": gen_steps,
            "agree_steps": agree_steps,
            "exact_sequence_match": agree_steps == gen_steps,
            "first_divergence_step": first_divergence_step,
            "first_token_max_logit_diff": first_token_max_logit_diff,
            "matching_prefix_max_logit_diff": max_logit_diff,
            "prefill_generated_ids": prefill_gen,
            "sequential_generated_ids": seq_gen,
        }));
    }

    let report = json!({
        "model": model_path.display().to_string(),
        "ids_source": ids_source,
        "load_s": load_s,
        "max_chunk": max_chunk,
        "gen_steps": gen_steps,
        "all_exact_token_match": all_exact_token_match,
        "cases": cases,
    });
    write_optional_json(&report);
    assert!(
        all_exact_token_match,
        "greedy prefill vs sequential decode diverged on one or more cases"
    );
}

/// Multi-length prefill sweep recording prefill time/throughput, TTFT, and steady decode throughput.
#[test]
#[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf on Apple Silicon"]
fn metal_qwen36_prefill_sweep() {
    let model_path = default_q36_model_path();
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let decode_steps = env_usize("METAL_SWEEP_DECODE_STEPS", 32);
    let lengths: Vec<usize> = std::env::var("METAL_SWEEP_LENGTHS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![64, 256, 512, 1024, 2048, 4096]);
    let max_prompt = lengths.iter().copied().max().unwrap_or(4096);
    let (ids, ids_source) = load_ids_or_fallback(max_prompt + decode_steps + 16);

    let t0 = Instant::now();
    let mut runner =
        MetalStepRunner::open_gguf_qwen(&model_path, max_prompt + decode_steps + 16, max_chunk)
            .expect("open Qwen3.6 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();

    // Warmup pass so shader compilation and initial page-in are excluded from steady sweep numbers.
    runner.reset().expect("warmup reset");
    runner.feed_tokens(&ids[..31], 0).expect("warmup prefill");
    let mut tok = ids[31];
    for step in 0..8 {
        let (next, _) = runner.decode_greedy(tok, 31 + step).expect("warmup decode");
        tok = next;
    }

    let mut rows = Vec::new();
    for &prompt_len in &lengths {
        runner.reset().expect("sweep reset");
        let t_prefill = Instant::now();
        runner
            .feed_tokens(&ids[..prompt_len - 1], 0)
            .expect("sweep prefill");
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let t_first = Instant::now();
        let (first_id, _) = runner
            .decode_greedy(ids[prompt_len - 1], prompt_len - 1)
            .expect("sweep first decode");
        let first_decode_s = t_first.elapsed().as_secs_f64();
        let ttft_s = prefill_s + first_decode_s;

        let mut tok = first_id;
        let t_dec = Instant::now();
        for pos in (prompt_len..).take(decode_steps) {
            let (next_id, _) = runner.decode_greedy(tok, pos).expect("sweep decode");
            tok = next_id;
        }
        let decode_s = t_dec.elapsed().as_secs_f64();

        let prefill_tok_s = ((prompt_len - 1) as f64) / prefill_s;
        let ttft_prompt_tok_s = (prompt_len as f64) / ttft_s;
        let decode_tok_s = (decode_steps as f64) / decode_s;
        let decode_ms_per_tok = (decode_s * 1000.0) / (decode_steps as f64);

        println!(
            "METAL_Q36_SWEEP prompt_len={prompt_len} prefill_ms={:.1} prefill_tok_s={prefill_tok_s:.2} \
             first_decode_ms={:.2} ttft_ms={:.1} ttft_tok_s={ttft_prompt_tok_s:.2} \
             decode_tok_s={decode_tok_s:.2} decode_ms_per_tok={decode_ms_per_tok:.2}",
            prefill_s * 1000.0,
            first_decode_s * 1000.0,
            ttft_s * 1000.0,
        );
        rows.push(json!({
            "prompt_len": prompt_len,
            "prefill_tokens": prompt_len - 1,
            "prefill_ms": prefill_s * 1000.0,
            "prefill_tok_s": prefill_tok_s,
            "first_decode_ms": first_decode_s * 1000.0,
            "ttft_ms": ttft_s * 1000.0,
            "ttft_prompt_tok_s": ttft_prompt_tok_s,
            "decode_steps": decode_steps,
            "decode_s": decode_s,
            "decode_tok_s": decode_tok_s,
            "decode_ms_per_tok": decode_ms_per_tok,
            "first_generated_id": first_id,
        }));
    }

    let report = json!({
        "model": model_path.display().to_string(),
        "ids_source": ids_source,
        "load_s": load_s,
        "max_chunk": max_chunk,
        "decode_steps": decode_steps,
        "sweep": rows,
    });
    write_optional_json(&report);
}

/// Repeated warm-run streaming inter-token latency (ITL) distribution (p50/p95/p99/max).
#[test]
#[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf on Apple Silicon"]
fn metal_qwen36_itl_distribution() {
    let model_path = default_q36_model_path();
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let runs = env_usize("METAL_ITL_RUNS", 3);
    let steps = env_usize("METAL_ITL_STEPS", 128);
    let prompt_len = env_usize("METAL_ITL_PROMPT_LEN", 128);
    let (ids, ids_source) = load_ids_or_fallback(prompt_len + 16);

    let t0 = Instant::now();
    let mut runner =
        MetalStepRunner::open_gguf_qwen(&model_path, prompt_len + steps + 32, max_chunk)
            .expect("open Qwen3.6 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();

    // Warmup run (excluded from measured ITL).
    runner.reset().expect("warmup reset");
    runner
        .feed_tokens(&ids[..prompt_len - 1], 0)
        .expect("warmup prefill");
    let mut tok = ids[prompt_len - 1];
    for step in 0..16 {
        let (next, _) = runner
            .decode_greedy(tok, prompt_len - 1 + step)
            .expect("warmup decode");
        tok = next;
    }

    let mut all_samples = Vec::with_capacity(runs * steps);
    let mut run_reports = Vec::with_capacity(runs);
    for run_idx in 0..runs {
        runner.reset().expect("run reset");
        let t_prefill = Instant::now();
        runner
            .feed_tokens(&ids[..prompt_len - 1], 0)
            .expect("run prefill");
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_first = Instant::now();
        let (first_id, _) = runner
            .decode_greedy(ids[prompt_len - 1], prompt_len - 1)
            .expect("run first decode");
        let first_decode_ms = t_first.elapsed().as_secs_f64() * 1000.0;

        let mut samples = Vec::with_capacity(steps);
        let mut tok = first_id;
        for pos in (prompt_len..).take(steps) {
            let t_tok = Instant::now();
            let (next_id, _) = runner.decode_greedy(tok, pos).expect("itl decode");
            let dt_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
            samples.push(dt_ms);
            all_samples.push(dt_ms);
            tok = next_id;
        }
        let summary = summarize_latencies(&samples);
        println!(
            "METAL_Q36_ITL run={run_idx} prompt_len={prompt_len} steps={steps} \
             ttft_ms={:.1} p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms tok_s={:.2}",
            prefill_ms + first_decode_ms,
            summary["p50_ms"].as_f64().unwrap_or(0.0),
            summary["p95_ms"].as_f64().unwrap_or(0.0),
            summary["p99_ms"].as_f64().unwrap_or(0.0),
            summary["max_ms"].as_f64().unwrap_or(0.0),
            summary["tok_s"].as_f64().unwrap_or(0.0),
        );
        run_reports.push(json!({
            "run": run_idx,
            "prefill_ms": prefill_ms,
            "first_decode_ms": first_decode_ms,
            "ttft_ms": prefill_ms + first_decode_ms,
            "summary": summary,
            "samples_ms": samples,
        }));
    }

    let aggregate = summarize_latencies(&all_samples);
    println!(
        "METAL_Q36_ITL_ALL count={} p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms mean={:.2}ms stddev={:.2}ms tok_s={:.2}",
        all_samples.len(),
        aggregate["p50_ms"].as_f64().unwrap_or(0.0),
        aggregate["p95_ms"].as_f64().unwrap_or(0.0),
        aggregate["p99_ms"].as_f64().unwrap_or(0.0),
        aggregate["max_ms"].as_f64().unwrap_or(0.0),
        aggregate["mean_ms"].as_f64().unwrap_or(0.0),
        aggregate["stddev_ms"].as_f64().unwrap_or(0.0),
        aggregate["tok_s"].as_f64().unwrap_or(0.0),
    );
    let report = json!({
        "model": model_path.display().to_string(),
        "ids_source": ids_source,
        "load_s": load_s,
        "max_chunk": max_chunk,
        "prompt_len": prompt_len,
        "runs": runs,
        "steps_per_run": steps,
        "aggregate": aggregate,
        "per_run": run_reports,
    });
    write_optional_json(&report);
}

/// Unified-memory and thermal accounting across load, prefill, decode, reset, and drop.
#[test]
#[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf on Apple Silicon"]
fn metal_qwen36_memory_and_thermal() {
    let model_path = default_q36_model_path();
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let cache_rows = env_usize("METAL_MEM_CACHE_ROWS", 32_769);
    let prompt_len = env_usize("METAL_MEM_PROMPT_LEN", 1024);
    let decode_steps = env_usize("METAL_MEM_DECODE_STEPS", 64);
    let (ids, ids_source) = load_ids_or_fallback(prompt_len + 16);

    let mut checkpoints = Vec::new();
    checkpoints.push(mem_snapshot("before_open", None));

    let t0 = Instant::now();
    let mut runner = MetalStepRunner::open_gguf_qwen(&model_path, cache_rows, max_chunk)
        .expect("open Qwen3.6 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();
    checkpoints.push(mem_snapshot("after_open", Some(&runner)));

    runner
        .feed_tokens(&ids[..prompt_len - 1], 0)
        .expect("mem prefill");
    checkpoints.push(mem_snapshot("after_prefill", Some(&runner)));

    let mut tok = ids[prompt_len - 1];
    for pos in (prompt_len - 1..).take(decode_steps) {
        let (next, _) = runner.decode_greedy(tok, pos).expect("mem decode");
        tok = next;
    }
    checkpoints.push(mem_snapshot("after_decode", Some(&runner)));

    runner.reset().expect("mem reset");
    checkpoints.push(mem_snapshot("after_reset", Some(&runner)));

    drop(runner);
    checkpoints.push(mem_snapshot("after_drop", None));

    for snap in &checkpoints {
        println!(
            "METAL_Q36_MEM checkpoint={} metal_live_gib={:.3} metal_live_buffers={} rss_gib={:.3}",
            snap["checkpoint"].as_str().unwrap_or(""),
            snap["metal_live_gib"].as_f64().unwrap_or(0.0),
            snap["metal_live_buffers"].as_u64().unwrap_or(0),
            snap["process_rss_gib"].as_f64().unwrap_or(0.0),
        );
    }

    let report = json!({
        "model": model_path.display().to_string(),
        "ids_source": ids_source,
        "load_s": load_s,
        "cache_rows": cache_rows,
        "max_chunk": max_chunk,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "power_telemetry_note": "hardware watt-level powermetrics requires root privileges and is not invoked in unprivileged sessions; pmset -g therm and memory_pressure are recorded",
        "checkpoints": checkpoints,
    });
    write_optional_json(&report);
}

fn default_mellum_model_path() -> PathBuf {
    if let Ok(path) = std::env::var("KVQ_MODEL").or_else(|_| std::env::var("METAL_MELLUM_GGUF")) {
        return PathBuf::from(path);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(format!(
        "{home}/fifi/models/mellum2.1-12b-a2.5b-thinking/Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf"
    ))
}

/// Real-model Metal baseline & parity qualification for Mellum 2.1 12B-A2.5B-Thinking (Q8_0):
/// coherent greedy generation, 64-token prefill-vs-sequential parity (crossing the SWA=1024
/// boundary on synthetic/long prompts as well as real short prompts), multi-length prefill sweep,
/// repeated warm ITL distribution, and unified-memory/thermal accounting.
#[test]
#[ignore = "requires local Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf on Apple Silicon"]
fn metal_mellum21_live_baseline_and_parity() {
    let model_path = default_mellum_model_path();
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let cache_rows = env_usize("METAL_MELLUM_CACHE_ROWS", 4096);
    let gen_steps = env_usize("METAL_PARITY_STEPS", 64);

    let mut mem_checkpoints = Vec::new();
    mem_checkpoints.push(mem_snapshot("before_open", None));

    let t0 = Instant::now();
    let mut runner = MetalStepRunner::open_gguf_mellum(&model_path, cache_rows, max_chunk)
        .expect("open Mellum 2.1 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();
    mem_checkpoints.push(mem_snapshot("after_open", Some(&runner)));
    println!(
        "METAL_MELLUM_LOAD load_s={load_s:.2} vocab={} hidden={} cache_rows={} metal_live_gib={:.3}",
        runner.vocab(),
        runner.hidden(),
        runner.cache_rows(),
        (runner.live_bytes() as f64) / ((1u64 << 30) as f64),
    );

    // 1. Greedy parity on two prompts:
    //    - "The capital of France is" -> [629, 5782, 332, 8438, 359] (expect 12330 " Paris")
    //    - "def fib(n):\n" -> [910, 7817, 42, 112, 800, 233]
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("capital_of_france", vec![629, 5782, 332, 8438, 359]),
        ("python_fib", vec![910, 7817, 42, 112, 800, 233]),
    ];
    let mut parity_cases = Vec::new();
    let mut all_exact = true;
    for (name, prompt) in &prompts {
        runner.reset().expect("reset prefill");
        runner
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("mellum prefill");
        let mut prefill_gen = Vec::with_capacity(gen_steps);
        let mut prefill_logits_list = Vec::with_capacity(gen_steps);
        let mut tok = *prompt.last().unwrap();
        for pos in (prompt.len() - 1..).take(gen_steps) {
            let logits = runner.decode_logits(tok, pos).expect("mellum decode");
            let (id, _) = argmax_low_id(&logits);
            prefill_gen.push(id);
            prefill_logits_list.push(logits);
            tok = id;
        }

        runner.reset().expect("reset seq");
        for (p, &t) in prompt[..prompt.len() - 1].iter().enumerate() {
            let _ = runner.decode_logits(t, p).expect("mellum seq prompt");
        }
        let mut seq_gen = Vec::with_capacity(gen_steps);
        let mut tok = *prompt.last().unwrap();
        let mut agree = 0usize;
        let mut first_div: Option<usize> = None;
        let mut first_diff = 0.0f32;
        let mut prefix_max_diff = 0.0f32;
        for (step_idx, pos) in (prompt.len() - 1..).take(gen_steps).enumerate() {
            let seq_logits = runner.decode_logits(tok, pos).expect("mellum seq gen");
            let (id, _) = argmax_low_id(&seq_logits);
            seq_gen.push(id);
            if id == prefill_gen[step_idx] {
                agree += 1;
            } else if first_div.is_none() {
                first_div = Some(step_idx);
            }
            let diff = prefill_logits_list[step_idx]
                .iter()
                .zip(&seq_logits)
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            if step_idx == 0 {
                first_diff = diff;
            }
            if first_div.is_none() {
                prefix_max_diff = prefix_max_diff.max(diff);
            }
            tok = id;
        }
        if agree != gen_steps {
            all_exact = false;
        }
        println!(
            "METAL_MELLUM_PARITY case={name} agree={agree}/{gen_steps} first_div={first_div:?} \
             first_id={} first_diff={first_diff:.6} prefix_max_diff={prefix_max_diff:.6}",
            prefill_gen[0]
        );
        parity_cases.push(json!({
            "case": name,
            "prompt_ids": prompt,
            "gen_steps": gen_steps,
            "agree_steps": agree,
            "exact_sequence_match": agree == gen_steps,
            "first_divergence_step": first_div,
            "first_token_max_logit_diff": first_diff,
            "matching_prefix_max_logit_diff": prefix_max_diff,
            "prefill_generated_ids": prefill_gen,
            "sequential_generated_ids": seq_gen,
        }));
    }

    // 2. Prefill sweep (including crossing the SWA=1024 boundary at 2048!).
    let seed = [
        629u32, 5782, 332, 8438, 359, 12330, 910, 7817, 42, 112, 800, 233,
    ];
    let sweep_ids: Vec<u32> = seed.iter().copied().cycle().take(2048 + 64).collect();
    let lengths = [64usize, 256, 512, 1024, 2048];
    let decode_steps = 32usize;
    let mut sweep_rows = Vec::new();
    for &prompt_len in &lengths {
        runner.reset().expect("sweep reset");
        let t_p = Instant::now();
        runner
            .feed_tokens(&sweep_ids[..prompt_len - 1], 0)
            .expect("sweep prefill");
        let prefill_s = t_p.elapsed().as_secs_f64();

        let t_f = Instant::now();
        let (first_id, _) = runner
            .decode_greedy(sweep_ids[prompt_len - 1], prompt_len - 1)
            .expect("sweep first");
        let first_s = t_f.elapsed().as_secs_f64();
        let ttft_s = prefill_s + first_s;

        let mut tok = first_id;
        let t_d = Instant::now();
        for pos in (prompt_len..).take(decode_steps) {
            let (next, _) = runner.decode_greedy(tok, pos).expect("sweep dec");
            tok = next;
        }
        let dec_s = t_d.elapsed().as_secs_f64();
        let prefill_tok_s = ((prompt_len - 1) as f64) / prefill_s;
        let decode_tok_s = (decode_steps as f64) / dec_s;
        let decode_ms = (dec_s * 1000.0) / (decode_steps as f64);
        println!(
            "METAL_MELLUM_SWEEP prompt_len={prompt_len} prefill_ms={:.1} prefill_tok_s={prefill_tok_s:.2} \
             first_decode_ms={:.2} ttft_ms={:.1} decode_tok_s={decode_tok_s:.2} decode_ms_per_tok={decode_ms:.2}",
            prefill_s * 1000.0,
            first_s * 1000.0,
            ttft_s * 1000.0,
        );
        sweep_rows.push(json!({
            "prompt_len": prompt_len,
            "prefill_ms": prefill_s * 1000.0,
            "prefill_tok_s": prefill_tok_s,
            "first_decode_ms": first_s * 1000.0,
            "ttft_ms": ttft_s * 1000.0,
            "decode_steps": decode_steps,
            "decode_tok_s": decode_tok_s,
            "decode_ms_per_tok": decode_ms,
        }));
    }
    mem_checkpoints.push(mem_snapshot("after_sweep", Some(&runner)));

    // 3. Repeated warm ITL distribution (3 x 128 tokens at prompt_len=128).
    let itl_runs = 3usize;
    let itl_steps = 128usize;
    let itl_prompt_len = 128usize;
    let mut all_samples = Vec::with_capacity(itl_runs * itl_steps);
    let mut per_run = Vec::with_capacity(itl_runs);
    for run_idx in 0..itl_runs {
        runner.reset().expect("itl reset");
        let t_p = Instant::now();
        runner
            .feed_tokens(&sweep_ids[..itl_prompt_len - 1], 0)
            .expect("itl prefill");
        let prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;
        let t_f = Instant::now();
        let (first_id, _) = runner
            .decode_greedy(sweep_ids[itl_prompt_len - 1], itl_prompt_len - 1)
            .expect("itl first");
        let first_ms = t_f.elapsed().as_secs_f64() * 1000.0;
        let mut samples = Vec::with_capacity(itl_steps);
        let mut tok = first_id;
        for pos in (itl_prompt_len..).take(itl_steps) {
            let t_tok = Instant::now();
            let (next, _) = runner.decode_greedy(tok, pos).expect("itl step");
            let dt = t_tok.elapsed().as_secs_f64() * 1000.0;
            samples.push(dt);
            all_samples.push(dt);
            tok = next;
        }
        let sum = summarize_latencies(&samples);
        println!(
            "METAL_MELLUM_ITL run={run_idx} p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms tok_s={:.2}",
            sum["p50_ms"].as_f64().unwrap_or(0.0),
            sum["p95_ms"].as_f64().unwrap_or(0.0),
            sum["p99_ms"].as_f64().unwrap_or(0.0),
            sum["max_ms"].as_f64().unwrap_or(0.0),
            sum["tok_s"].as_f64().unwrap_or(0.0),
        );
        per_run.push(json!({
            "run": run_idx,
            "prefill_ms": prefill_ms,
            "first_decode_ms": first_ms,
            "ttft_ms": prefill_ms + first_ms,
            "summary": sum,
            "samples_ms": samples,
        }));
    }
    let itl_agg = summarize_latencies(&all_samples);
    println!(
        "METAL_MELLUM_ITL_ALL count={} p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms mean={:.2}ms stddev={:.2}ms tok_s={:.2}",
        all_samples.len(),
        itl_agg["p50_ms"].as_f64().unwrap_or(0.0),
        itl_agg["p95_ms"].as_f64().unwrap_or(0.0),
        itl_agg["p99_ms"].as_f64().unwrap_or(0.0),
        itl_agg["max_ms"].as_f64().unwrap_or(0.0),
        itl_agg["mean_ms"].as_f64().unwrap_or(0.0),
        itl_agg["stddev_ms"].as_f64().unwrap_or(0.0),
        itl_agg["tok_s"].as_f64().unwrap_or(0.0),
    );

    runner.reset().expect("final reset");
    mem_checkpoints.push(mem_snapshot("after_reset", Some(&runner)));
    drop(runner);
    mem_checkpoints.push(mem_snapshot("after_drop", None));

    let report = json!({
        "model": model_path.display().to_string(),
        "load_s": load_s,
        "cache_rows": cache_rows,
        "max_chunk": max_chunk,
        "all_exact_parity": all_exact,
        "parity": parity_cases,
        "sweep": sweep_rows,
        "itl_aggregate": itl_agg,
        "itl_per_run": per_run,
        "memory_checkpoints": mem_checkpoints,
    });
    write_optional_json(&report);
    assert!(
        all_exact,
        "Mellum 2.1 prefill vs sequential decode diverged"
    );
}

/// Teacher-forced KLD quality leg for Mellum 2.1 12B-A2.5B-Thinking on Metal.
#[test]
#[ignore = "requires local Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf and KVQ_* env vars on Apple Silicon"]
fn metal_mellum21_kld_leg() {
    let run = Run::from_env().expect("KVQ run env");
    let model_path = default_mellum_model_path();
    let sampler_vocab = env_usize("KVQ_SAMPLER_VOCAB", 98_304);
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);
    let feed_rows = env_usize("KVQ_FEED_ROWS", DEFAULT_FEED_ROWS);
    let cache_rows = env_usize("KVQ_CACHE_ROWS", run.context + 1);

    let t0 = Instant::now();
    let runner = MetalStepRunner::open_gguf_mellum(&model_path, cache_rows, max_chunk)
        .expect("open Mellum 2.1 GGUF on Metal");
    let load_s = t0.elapsed().as_secs_f64();
    println!(
        "metal_mellum21_kld_leg: loaded {} in {load_s:.2}s (vocab={}, sampler_vocab={sampler_vocab}, cache_rows={cache_rows}, metal_live_bytes={})",
        model_path.display(),
        runner.vocab(),
        runner.live_bytes()
    );

    let mut stepper = MetalTokenStepper::new(runner);
    score_windows(&mut stepper, &run, feed_rows, sampler_vocab).expect("score_windows");
}

fn default_inkling_dir() -> PathBuf {
    if let Ok(path) = std::env::var("KVQ_MODEL").or_else(|_| std::env::var("METAL_INKLING_DIR")) {
        return PathBuf::from(path);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(format!("{home}/fifi/models/inkling2-mini"))
}

/// Real-model Metal baseline and exact CPU-reference parity for Inkling 2 Mini
/// (`model-00001-of-00001.safetensors`, BF16 dense + NVFP4/MXFP8 experts):
/// verifies Metal-vs-CPU logit agreement on identical weights and tokens, runs greedy generation,
/// measures prompt prefill and streaming ITL latency distribution, and records unified-memory and
/// thermal checkpoints.
#[test]
#[ignore = "requires local ~/fifi/models/inkling2-mini safetensors checkpoint on Apple Silicon"]
fn metal_inkling2_mini_live_baseline_and_parity() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;

    let model_dir = default_inkling_dir();
    let context = env_usize("METAL_INKLING_CONTEXT", 2048);
    let parity_steps = env_usize("METAL_INKLING_PARITY_STEPS", 8);
    let itl_steps = env_usize("METAL_INKLING_ITL_STEPS", 32);

    // 1. CPU reference on the exact same safetensors checkpoint (first 8 greedy steps).
    // Prompt tokens (o200k-style / Inkling tokenizer IDs; load from tokenizer.json if present).
    let prompt: Vec<u32> = std::env::var("METAL_INKLING_PROMPT_IDS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![371, 151_451, 149_879, 151_194, 149_884]);

    let mut cpu = CpuForward::open(&model_dir, context).expect("open Inkling CPU reference");
    let vocab = cpu.vocab_size() as usize;
    for &t in &prompt[..prompt.len() - 1] {
        cpu.feed(t).expect("cpu feed");
    }
    let mut cpu_gen = Vec::with_capacity(parity_steps);
    let mut cpu_logits_list = Vec::with_capacity(parity_steps);
    let mut tok = *prompt.last().unwrap();
    for _ in 0..parity_steps {
        let logits = cpu.logits(tok).expect("cpu logits");
        let (id, _) = argmax_low_id(&logits);
        cpu_gen.push(id);
        cpu_logits_list.push(logits);
        tok = id;
    }
    drop(cpu);

    // 2. Metal zero-copy safetensors run on the exact same checkpoint.
    let mut mem_checkpoints = Vec::new();
    mem_checkpoints.push(mem_snapshot("before_open", None));

    let t0 = Instant::now();
    let mut metal = CpuForward::open(&model_dir, context).expect("open Inkling for Metal");
    metal.enable_metal().expect("enable Metal on Inkling");
    let load_s = t0.elapsed().as_secs_f64();
    let (live_bytes, live_buffers) = metal.metal_stats();
    println!(
        "METAL_INKLING_LOAD load_s={load_s:.2} vocab={vocab} context={context} metal_live_gib={:.3} buffers={live_buffers}",
        (live_bytes as f64) / ((1u64 << 30) as f64)
    );
    let (rss_kib, vsz_kib) = process_rss_vsz_kib();
    mem_checkpoints.push(json!({
        "checkpoint": "after_open",
        "metal_live_bytes": live_bytes,
        "metal_live_gib": (live_bytes as f64) / ((1u64 << 30) as f64),
        "metal_live_buffers": live_buffers,
        "process_rss_kib": rss_kib,
        "process_rss_gib": ((rss_kib as f64) * 1024.0) / ((1u64 << 30) as f64),
        "process_vsz_kib": vsz_kib,
        "pmset_therm": pmset_therm_lines(),
    }));

    // Parity against CPU reference on the exact same weights + tokens.
    let t_p = Instant::now();
    for &t in &prompt[..prompt.len() - 1] {
        metal.feed(t).expect("metal feed");
    }
    let prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    let mut metal_gen = Vec::with_capacity(parity_steps);
    let mut max_logit_diff = 0.0f32;
    let mut first_tok_max_diff = 0.0f32;
    let mut agree_steps = 0usize;
    let mut kl_sum = 0.0f64;
    let mut tok = *prompt.last().unwrap();
    for step_idx in 0..parity_steps {
        let logits = metal.logits(tok).expect("metal logits");
        let (id, _) = argmax_low_id(&logits);
        metal_gen.push(id);
        if id == cpu_gen[step_idx] {
            agree_steps += 1;
        }
        let diff = logits
            .iter()
            .zip(&cpu_logits_list[step_idx])
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if step_idx == 0 {
            first_tok_max_diff = diff;
        }
        max_logit_diff = max_logit_diff.max(diff);
        // Exact full-vocab KL(cpu || metal) in f64 for step_idx.
        let lse_c = crate::family::teacher_forced::log_sum_exp(&cpu_logits_list[step_idx]);
        let lse_m = crate::family::teacher_forced::log_sum_exp(&logits);
        let kl: f64 = cpu_logits_list[step_idx]
            .iter()
            .zip(&logits)
            .map(|(&c, &m)| {
                let lp_c = f64::from(c) - lse_c;
                let lp_m = f64::from(m) - lse_m;
                lp_c.exp() * (lp_c - lp_m)
            })
            .sum();
        kl_sum += kl;
        tok = id;
    }
    let mean_kl_vs_cpu = kl_sum / (parity_steps as f64);
    println!(
        "METAL_INKLING_PARITY_VS_CPU agree={agree_steps}/{parity_steps} \
         first_tok_max_diff={first_tok_max_diff:.6} max_logit_diff={max_logit_diff:.6} \
         mean_kl_vs_cpu={mean_kl_vs_cpu:.8} cpu_ids={cpu_gen:?} metal_ids={metal_gen:?}"
    );

    // Streaming ITL distribution (warm decode steps).
    let mut samples = Vec::with_capacity(itl_steps);
    for _ in 0..itl_steps {
        let t_tok = Instant::now();
        let logits = metal.logits(tok).expect("metal itl");
        let dt = t_tok.elapsed().as_secs_f64() * 1000.0;
        let (id, _) = argmax_low_id(&logits);
        samples.push(dt);
        tok = id;
    }
    let itl_summary = summarize_latencies(&samples);
    println!(
        "METAL_INKLING_ITL count={} p50={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms tok_s={:.2}",
        samples.len(),
        itl_summary["p50_ms"].as_f64().unwrap_or(0.0),
        itl_summary["p95_ms"].as_f64().unwrap_or(0.0),
        itl_summary["p99_ms"].as_f64().unwrap_or(0.0),
        itl_summary["max_ms"].as_f64().unwrap_or(0.0),
        itl_summary["tok_s"].as_f64().unwrap_or(0.0),
    );

    let (live_after, bufs_after) = metal.metal_stats();
    let (rss_after, vsz_after) = process_rss_vsz_kib();
    mem_checkpoints.push(json!({
        "checkpoint": "after_decode",
        "metal_live_bytes": live_after,
        "metal_live_gib": (live_after as f64) / ((1u64 << 30) as f64),
        "metal_live_buffers": bufs_after,
        "process_rss_kib": rss_after,
        "process_rss_gib": ((rss_after as f64) * 1024.0) / ((1u64 << 30) as f64),
        "process_vsz_kib": vsz_after,
        "pmset_therm": pmset_therm_lines(),
    }));
    drop(metal);
    mem_checkpoints.push(mem_snapshot("after_drop", None));

    let report = json!({
        "model": model_dir.display().to_string(),
        "load_s": load_s,
        "vocab": vocab,
        "context": context,
        "prompt_ids": prompt,
        "prefill_ms": prefill_ms,
        "parity_steps": parity_steps,
        "agree_steps": agree_steps,
        "first_tok_max_diff": first_tok_max_diff,
        "max_logit_diff": max_logit_diff,
        "mean_kl_vs_cpu": mean_kl_vs_cpu,
        "cpu_generated_ids": cpu_gen,
        "metal_generated_ids": metal_gen,
        "itl_summary": itl_summary,
        "itl_samples_ms": samples,
        "memory_checkpoints": mem_checkpoints,
    });
    write_optional_json(&report);
    assert_eq!(
        agree_steps, parity_steps,
        "Inkling 2 Mini Metal diverged from CPU reference"
    );
    assert!(
        mean_kl_vs_cpu < 1e-4,
        "Inkling 2 Mini Metal KL vs CPU {mean_kl_vs_cpu} exceeds 1e-4"
    );
}

/// Teacher-forced KLD quality leg for Inkling 2 Mini on Metal.
#[test]
#[ignore = "requires local ~/fifi/models/inkling2-mini and KVQ_* env vars on Apple Silicon"]
fn metal_inkling2_mini_kld_leg() {
    use crate::family::inkling::inkling2::CpuForward;

    let run = Run::from_env().expect("KVQ run env");
    let model_dir = default_inkling_dir();
    let feed_rows = env_usize("KVQ_FEED_ROWS", 1);
    let mut forward =
        CpuForward::open(&model_dir, run.context + 1).expect("open Inkling 2 Mini for Metal");
    forward.enable_metal().expect("enable Metal on Inkling");
    let vocab = env_usize("KVQ_SAMPLER_VOCAB", forward.vocab_size() as usize);
    let (live_bytes, _) = forward.metal_stats();
    println!(
        "metal_inkling2_mini_kld_leg: loaded {} (vocab={vocab}, context={}, metal_live_bytes={live_bytes})",
        model_dir.display(),
        run.context + 1
    );
    score_windows(&mut forward, &run, feed_rows, vocab).expect("score_windows");
}

fn sha256_file_hex(path: &Path) -> (u64, String) {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = std::fs::File::open(path).expect("open file for sha256");
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).expect("read file for sha256");
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    (total, hex)
}

fn top_k_ids_and_logits(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (idx, &val) in logits.iter().enumerate() {
        let id = idx as u32;
        if best.len() < k || val > best.last().unwrap().1 {
            let pos = best
                .iter()
                .position(|&(other_id, other_val)| {
                    val > other_val || (val == other_val && id < other_id)
                })
                .unwrap_or(best.len());
            best.insert(pos, (id, val));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best
}

fn top1_margin(logits: &[f32]) -> (u32, f32, f32) {
    let top2 = top_k_ids_and_logits(logits, 2);
    let (id0, v0) = top2[0];
    let v1 = top2.get(1).map(|&(_, v)| v).unwrap_or(f32::NEG_INFINITY);
    (id0, v0, v0 - v1)
}

fn mellum_oracle_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("METAL_MELLUM_ORACLE_DIR")
            .expect("METAL_MELLUM_ORACLE_DIR must point to staged Mellum P1..P5 oracle"),
    )
}

/// Frozen-reference numerical qualification for Mellum 2.1 Q8_0 on Metal against the pinned
/// `llama.cpp` CPU FA-off oracle (`P1`–`P5`, 128 steps each = 640 teacher-forced + 640
/// free-running steps). Verifies checkpoint byte size and SHA-256 before scoring.
#[test]
#[ignore = "requires local Mellum2.1 Q8_0 GGUF and staged mellum-oracle P1..P5 on Apple Silicon"]
fn metal_mellum21_oracle_p1_p5() {
    const EXPECTED_SHA256: &str =
        "69e0ac02a16586c2c9e991f1e3b8a1eb403882e7ab9e69ea01eb23dbbbc6841f";
    const EXPECTED_BYTES: u64 = 12_925_417_760;

    let model_path = default_mellum_model_path();
    let oracle_dir = mellum_oracle_dir();
    let cache_rows = env_usize("METAL_MELLUM_CACHE_ROWS", 4096);
    let max_chunk = env_usize("KVQ_MAX_CHUNK", DEFAULT_MAX_CHUNK);

    // 1. Verify checkpoint identity (exact byte size + SHA-256).
    let t_hash = Instant::now();
    let (file_bytes, file_sha256) = sha256_file_hex(&model_path);
    let hash_s = t_hash.elapsed().as_secs_f64();
    println!(
        "METAL_MELLUM_ORACLE_IDENTITY bytes={file_bytes} expected_bytes={EXPECTED_BYTES} \
         sha256={file_sha256} sha256_match={} hash_s={hash_s:.2}",
        file_sha256 == EXPECTED_SHA256
    );
    assert_eq!(
        file_bytes, EXPECTED_BYTES,
        "Mellum GGUF byte size mismatch against frozen oracle identity"
    );
    assert_eq!(
        file_sha256, EXPECTED_SHA256,
        "Mellum GGUF SHA-256 mismatch against frozen oracle identity"
    );

    // 2. Open Metal runner with explicit oracle-matching settings (ctx=4096, greedy).
    let t_load = Instant::now();
    let mut runner = MetalStepRunner::open_gguf_mellum(&model_path, cache_rows, max_chunk)
        .expect("open Mellum 2.1 Metal runner");
    let load_s = t_load.elapsed().as_secs_f64();

    let mut follow_map = serde_json::Map::new();
    let mut free_map = serde_json::Map::new();
    let mut total_steps = 0usize;
    let mut total_disagree = 0usize;

    for name in ["P1", "P2", "P3", "P4", "P5"] {
        let ids_path = oracle_dir.join("prompts").join(format!("{name}.ids.json"));
        let ref_path = oracle_dir
            .join("cpu-clean")
            .join(format!("{name}.run.json"));
        let ids_doc: Value = serde_json::from_str(
            &std::fs::read_to_string(&ids_path).expect("read Mellum prompt ids"),
        )
        .expect("parse Mellum prompt ids");
        let ref_doc: Value = serde_json::from_str(
            &std::fs::read_to_string(&ref_path).expect("read Mellum cpu-clean run"),
        )
        .expect("parse Mellum cpu-clean run");

        let prompt: Vec<u32> = ids_doc["ids"]
            .as_array()
            .expect("prompt ids array")
            .iter()
            .map(|v| v.as_u64().expect("token id") as u32)
            .collect();
        let ref_steps = ref_doc["steps"].as_array().expect("ref steps array");
        assert_eq!(
            prompt.len(),
            ref_doc["n_prompt"].as_u64().expect("n_prompt") as usize,
            "{name}: prompt token length mismatch"
        );
        let n_gen = ref_steps.len();

        // --- Teacher-forced (follow CPU FA-off stream) ---
        runner.reset().expect("reset before follow");
        let t_prefill = Instant::now();
        runner
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("follow prefill");
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut argmax_disagree_steps: Vec<usize> = Vec::new();
        let mut cpu_margin_at_disagree: Vec<f64> = Vec::new();
        let mut metal_margin_at_disagree: Vec<f64> = Vec::new();
        let mut max_top5_logit_abs_diff = 0.0f64;
        let mut sum_top5_logit_abs_diff = 0.0f64;
        let mut top5_count = 0usize;
        let mut max_top1_logit_abs_diff_same_argmax = 0.0f64;
        let mut max_lse_abs_diff = 0.0f64;
        let mut sum_lse_abs_diff = 0.0f64;
        let mut steps_diff_top5_set = 0usize;
        let mut steps_diff_top5_order = 0usize;

        let mut cur_tok = *prompt.last().expect("non-empty prompt");
        let t_decode = Instant::now();
        for (i, step) in ref_steps.iter().enumerate() {
            let logits = runner
                .decode_logits(cur_tok, prompt.len() - 1 + i)
                .expect("follow decode");
            let (m_id, m_top1, m_margin) = top1_margin(&logits);
            let m_top5 = top_k_ids_and_logits(&logits, 5);
            let m_lse = crate::family::teacher_forced::log_sum_exp(&logits);

            let ref_argmax = step["argmax"].as_u64().expect("ref argmax") as u32;
            let ref_token = step["token"].as_u64().expect("ref token") as u32;
            let ref_lse = step["lse"].as_f64().expect("ref lse");
            let ref_top = step["top"].as_array().expect("ref top");
            let ref_top_pairs: Vec<(u32, f64)> = ref_top
                .iter()
                .map(|pair| {
                    let a = pair.as_array().expect("top pair");
                    (
                        a[0].as_u64().expect("id") as u32,
                        a[1].as_f64().expect("logit"),
                    )
                })
                .collect();

            let cpu_margin = ref_top_pairs[0].1 - ref_top_pairs[1].1;
            let lse_diff = (m_lse - ref_lse).abs();
            max_lse_abs_diff = max_lse_abs_diff.max(lse_diff);
            sum_lse_abs_diff += lse_diff;

            for &(tid, ref_v) in &ref_top_pairs {
                let d = (f64::from(logits[tid as usize]) - ref_v).abs();
                max_top5_logit_abs_diff = max_top5_logit_abs_diff.max(d);
                sum_top5_logit_abs_diff += d;
                top5_count += 1;
            }

            if m_id != ref_argmax {
                argmax_disagree_steps.push(i);
                cpu_margin_at_disagree.push(cpu_margin);
                metal_margin_at_disagree.push(f64::from(m_margin));
            } else {
                let d1 = (f64::from(m_top1) - ref_top_pairs[0].1).abs();
                max_top1_logit_abs_diff_same_argmax = max_top1_logit_abs_diff_same_argmax.max(d1);
            }

            let m_ids: Vec<u32> = m_top5.iter().map(|&(id, _)| id).collect();
            let r_ids: Vec<u32> = ref_top_pairs.iter().map(|&(id, _)| id).collect();
            if m_ids != r_ids {
                steps_diff_top5_order += 1;
            }
            let mut m_sorted = m_ids;
            let mut r_sorted = r_ids;
            m_sorted.sort_unstable();
            r_sorted.sort_unstable();
            if m_sorted != r_sorted {
                steps_diff_top5_set += 1;
            }

            cur_tok = ref_token;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let mean_top5_diff = sum_top5_logit_abs_diff / (top5_count.max(1) as f64);
        let mean_lse_diff = sum_lse_abs_diff / (n_gen.max(1) as f64);
        total_steps += n_gen;
        total_disagree += argmax_disagree_steps.len();

        // --- Free-running greedy pass ---
        runner.reset().expect("reset before free");
        runner
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("free prefill");
        let mut free_tok = *prompt.last().expect("non-empty prompt");
        let mut first_div: Option<usize> = None;
        let mut div_cpu_tok: Option<u32> = None;
        let mut div_metal_tok: Option<u32> = None;
        let mut div_cpu_margin: Option<f64> = None;
        let mut div_metal_margin: Option<f64> = None;
        let mut free_ids = Vec::with_capacity(n_gen);

        for (i, step) in ref_steps.iter().enumerate() {
            let logits = runner
                .decode_logits(free_tok, prompt.len() - 1 + i)
                .expect("free decode");
            let (m_id, _, m_margin) = top1_margin(&logits);
            free_ids.push(m_id);
            let ref_token = step["token"].as_u64().expect("ref token") as u32;
            if first_div.is_none() && m_id != ref_token {
                let ref_top = step["top"].as_array().expect("ref top");
                let r0 = ref_top[0][1].as_f64().expect("r0");
                let r1 = ref_top[1][1].as_f64().expect("r1");
                first_div = Some(i);
                div_cpu_tok = Some(ref_token);
                div_metal_tok = Some(m_id);
                div_cpu_margin = Some(r0 - r1);
                div_metal_margin = Some(f64::from(m_margin));
            }
            free_tok = m_id;
        }

        println!(
            "METAL_MELLUM_ORACLE {name} prompt={} follow_agree={}/{n_gen} \
             disagree={argmax_disagree_steps:?} mean_top5_diff={mean_top5_diff:.4} \
             max_top5_diff={max_top5_logit_abs_diff:.4} mean_lse_diff={mean_lse_diff:.4} \
             free_first_div={first_div:?} prefill_ms={prefill_ms:.1} decode_ms={decode_ms:.1}",
            prompt.len(),
            n_gen - argmax_disagree_steps.len(),
        );

        follow_map.insert(
            name.to_owned(),
            json!({
                "n_prompt": prompt.len(),
                "n_gen": n_gen,
                "argmax_agree_steps": n_gen - argmax_disagree_steps.len(),
                "argmax_disagree_steps": argmax_disagree_steps,
                "cpu_margin_at_disagree": cpu_margin_at_disagree,
                "metal_margin_at_disagree": metal_margin_at_disagree,
                "mean_top5_logit_abs_diff": mean_top5_logit_abs_diff_or_zero(mean_top5_diff),
                "max_top5_logit_abs_diff": max_top5_logit_abs_diff,
                "max_top1_logit_abs_diff_same_argmax": max_top1_logit_abs_diff_same_argmax,
                "mean_lse_abs_diff": mean_lse_diff,
                "max_lse_abs_diff": max_lse_abs_diff,
                "steps_with_different_top5_set": steps_diff_top5_set,
                "steps_with_different_top5_order": steps_diff_top5_order,
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
            }),
        );
        free_map.insert(
            name.to_owned(),
            json!({
                "equal_tokens": first_div.is_none(),
                "first_divergence": first_div,
                "cpu_token": div_cpu_tok,
                "metal_token": div_metal_tok,
                "cpu_margin_at_divergence": div_cpu_margin,
                "metal_margin_at_divergence": div_metal_margin,
                "metal_generated_ids": free_ids,
            }),
        );
    }

    let agree_pct = 100.0 * ((total_steps - total_disagree) as f64) / (total_steps.max(1) as f64);
    println!(
        "METAL_MELLUM_ORACLE_TOTAL agree={}/{total_steps} ({agree_pct:.2}%) disagree={total_disagree}",
        total_steps - total_disagree
    );
    let report = json!({
        "model": model_path.display().to_string(),
        "file_bytes": file_bytes,
        "file_sha256": file_sha256,
        "sha256_verified": file_sha256 == EXPECTED_SHA256 && file_bytes == EXPECTED_BYTES,
        "oracle_reference": "llama.cpp CPU FA-off (-t 12, ctx=4096, greedy, P1..P5)",
        "execution_settings": {
            "backend": "metal-step-runner",
            "attention": "fp16_kv_online_softmax_swa1024_yarn_mscale2",
            "cache_rows": cache_rows,
            "max_chunk": max_chunk,
            "decoding": "greedy",
        },
        "load_s": load_s,
        "total_steps": total_steps,
        "total_argmax_agree": total_steps - total_disagree,
        "total_argmax_disagree": total_disagree,
        "total_argmax_agree_pct": agree_pct,
        "follow": follow_map,
        "free": free_map,
    });
    write_optional_json(&report);
}

fn mean_top5_logit_abs_diff_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn inkling_prompts_path() -> PathBuf {
    PathBuf::from(
        std::env::var("METAL_INKLING_PROMPTS_JSON")
            .expect("METAL_INKLING_PROMPTS_JSON must point to tokenized prompts JSON"),
    )
}

/// Expanded multi-prompt CPU-reference parity for Inkling 2 Mini on Metal (`64`–`128` steps per
/// prompt across factual, code, math, and technical prompts on identical safetensors weights and
/// token sequences).
#[test]
#[ignore = "requires local ~/fifi/models/inkling2-mini and inkling-prompts.json on Apple Silicon"]
fn metal_inkling2_mini_multi_prompt_parity() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;

    let model_dir = default_inkling_dir();
    let prompts_path = inkling_prompts_path();
    let context = env_usize("METAL_INKLING_CONTEXT", 2048);
    let parity_steps = env_usize("METAL_INKLING_PARITY_STEPS", 64);

    let prompts_doc: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(&prompts_path).expect("read inkling-prompts.json"),
    )
    .expect("parse inkling-prompts.json");
    assert!(
        !prompts_doc.is_empty(),
        "inkling-prompts.json must contain at least one prompt"
    );

    struct InklingCpuRun {
        name: String,
        prompt: Vec<u32>,
        ids: Vec<u32>,
        logits: Vec<Vec<f32>>,
    }

    // 1. Run CPU reference across all prompts (one model load, reset between prompts).
    let mut cpu = CpuForward::open(&model_dir, context).expect("open Inkling CPU reference");
    let vocab = cpu.vocab_size() as usize;
    let mut cpu_runs: Vec<InklingCpuRun> = Vec::with_capacity(prompts_doc.len());
    for entry in &prompts_doc {
        let name = entry["name"].as_str().expect("prompt name").to_owned();
        let prompt: Vec<u32> = entry["ids"]
            .as_array()
            .expect("prompt ids")
            .iter()
            .map(|v| v.as_u64().expect("token id") as u32)
            .collect();
        TokenStepper::reset(&mut cpu).expect("cpu reset");
        for &t in &prompt[..prompt.len() - 1] {
            cpu.feed(t).expect("cpu feed");
        }
        let mut gen_ids = Vec::with_capacity(parity_steps);
        let mut gen_logits = Vec::with_capacity(parity_steps);
        let mut tok = *prompt.last().expect("non-empty prompt");
        for _ in 0..parity_steps {
            let logits = cpu.logits(tok).expect("cpu logits");
            let (id, _) = argmax_low_id(&logits);
            gen_ids.push(id);
            gen_logits.push(logits);
            tok = id;
        }
        println!(
            "METAL_INKLING_CPU_REF_DONE prompt={name} prompt_len={} steps={parity_steps}",
            prompt.len()
        );
        cpu_runs.push(InklingCpuRun {
            name,
            prompt,
            ids: gen_ids,
            logits: gen_logits,
        });
    }
    drop(cpu);

    // 2. Run Metal zero-copy across all prompts and compare every step against CPU reference.
    let mut mem_checkpoints = vec![mem_snapshot("before_open", None)];
    let t0 = Instant::now();
    let mut metal = CpuForward::open(&model_dir, context).expect("open Inkling Metal");
    metal.enable_metal().expect("enable Metal on Inkling");
    let load_s = t0.elapsed().as_secs_f64();
    let (live_bytes, live_buffers) = metal.metal_stats();
    let (rss_kib, vsz_kib) = process_rss_vsz_kib();
    mem_checkpoints.push(json!({
        "checkpoint": "after_open",
        "metal_live_bytes": live_bytes,
        "metal_live_gib": (live_bytes as f64) / ((1u64 << 30) as f64),
        "metal_live_buffers": live_buffers,
        "process_rss_kib": rss_kib,
        "process_rss_gib": ((rss_kib as f64) * 1024.0) / ((1u64 << 30) as f64),
        "process_vsz_kib": vsz_kib,
        "pmset_therm": pmset_therm_lines(),
    }));

    let mut prompt_reports = Vec::with_capacity(cpu_runs.len());
    let mut total_steps = 0usize;
    let mut total_agree = 0usize;
    let mut global_max_diff = 0.0f32;
    let mut global_kl_sum = 0.0f64;
    let mut global_max_kl = 0.0f64;
    let mut all_itl_samples = Vec::new();
    let mut max_prompt_len = 0usize;

    for run in &cpu_runs {
        let (name, prompt, cpu_ids, cpu_logits_list) =
            (&run.name, &run.prompt, &run.ids, &run.logits);
        max_prompt_len = max_prompt_len.max(prompt.len());
        TokenStepper::reset(&mut metal).expect("metal reset");
        let t_p = Instant::now();
        for &t in &prompt[..prompt.len() - 1] {
            metal.feed(t).expect("metal feed");
        }
        let prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;

        let mut metal_ids = Vec::with_capacity(parity_steps);
        let mut itl_samples = Vec::with_capacity(parity_steps);
        let mut agree_steps = 0usize;
        let mut first_div: Option<usize> = None;
        let mut first_tok_max_diff = 0.0f32;
        let mut max_logit_diff = 0.0f32;
        let mut kl_sum = 0.0f64;
        let mut max_kl = 0.0f64;

        let mut tok = *prompt.last().expect("non-empty prompt");
        for step_idx in 0..parity_steps {
            let t_tok = Instant::now();
            let logits = metal.logits(tok).expect("metal logits");
            let dt_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
            itl_samples.push(dt_ms);
            all_itl_samples.push(dt_ms);

            let (id, _) = argmax_low_id(&logits);
            metal_ids.push(id);
            if id == cpu_ids[step_idx] {
                agree_steps += 1;
            } else if first_div.is_none() {
                first_div = Some(step_idx);
            }

            let diff = logits
                .iter()
                .zip(&cpu_logits_list[step_idx])
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            if step_idx == 0 {
                first_tok_max_diff = diff;
            }
            max_logit_diff = max_logit_diff.max(diff);

            let lse_c = crate::family::teacher_forced::log_sum_exp(&cpu_logits_list[step_idx]);
            let lse_m = crate::family::teacher_forced::log_sum_exp(&logits);
            let kl: f64 = cpu_logits_list[step_idx]
                .iter()
                .zip(&logits)
                .map(|(&c, &m)| {
                    let lp_c = f64::from(c) - lse_c;
                    let lp_m = f64::from(m) - lse_m;
                    lp_c.exp() * (lp_c - lp_m)
                })
                .sum();
            kl_sum += kl;
            max_kl = max_kl.max(kl);

            // Follow CPU token so prefix stays identical if any step ever disagrees; when
            // first_div is None this is identical to free-running greedy.
            tok = cpu_ids[step_idx];
        }

        let mean_kl = kl_sum / (parity_steps as f64);
        let itl_summary = summarize_latencies(&itl_samples);
        total_steps += parity_steps;
        total_agree += agree_steps;
        global_max_diff = global_max_diff.max(max_logit_diff);
        global_kl_sum += kl_sum;
        global_max_kl = global_max_kl.max(max_kl);

        println!(
            "METAL_INKLING_MULTI prompt={name} len={} agree={agree_steps}/{parity_steps} \
             first_div={first_div:?} max_diff={max_logit_diff:.6} mean_kl={mean_kl:.3e} \
             max_kl={max_kl:.3e} p50={:.2}ms tok_s={:.2}",
            prompt.len(),
            itl_summary["p50_ms"].as_f64().unwrap_or(0.0),
            itl_summary["tok_s"].as_f64().unwrap_or(0.0),
        );

        prompt_reports.push(json!({
            "name": name,
            "prompt_len": prompt.len(),
            "steps": parity_steps,
            "agree_steps": agree_steps,
            "exact_sequence_match": agree_steps == parity_steps,
            "first_divergence_step": first_div,
            "first_tok_max_diff": first_tok_max_diff,
            "max_logit_diff": max_logit_diff,
            "mean_kl_vs_cpu": mean_kl,
            "max_kl_vs_cpu": max_kl,
            "prefill_ms": prefill_ms,
            "itl_summary": itl_summary,
            "cpu_generated_ids": cpu_ids,
            "metal_generated_ids": metal_ids,
        }));
    }

    drop(metal);
    mem_checkpoints.push(mem_snapshot("after_drop", None));

    let aggregate_mean_kl = global_kl_sum / (total_steps.max(1) as f64);
    let aggregate_itl = summarize_latencies(&all_itl_samples);
    println!(
        "METAL_INKLING_MULTI_TOTAL agree={total_agree}/{total_steps} \
         max_diff={global_max_diff:.6} mean_kl={aggregate_mean_kl:.3e} \
         max_kl={global_max_kl:.3e} p50={:.2}ms tok_s={:.2}",
        aggregate_itl["p50_ms"].as_f64().unwrap_or(0.0),
        aggregate_itl["tok_s"].as_f64().unwrap_or(0.0),
    );

    let report = json!({
        "model": model_dir.display().to_string(),
        "scope": "short_context_functional_parity",
        "max_prompt_len": max_prompt_len,
        "load_s": load_s,
        "vocab": vocab,
        "context": context,
        "steps_per_prompt": parity_steps,
        "total_steps": total_steps,
        "total_agree": total_agree,
        "all_exact_match": total_agree == total_steps,
        "global_max_logit_diff": global_max_diff,
        "aggregate_mean_kl_vs_cpu": aggregate_mean_kl,
        "global_max_kl_vs_cpu": global_max_kl,
        "aggregate_itl": aggregate_itl,
        "prompts": prompt_reports,
        "memory_checkpoints": mem_checkpoints,
    });
    write_optional_json(&report);
    assert_eq!(
        total_agree, total_steps,
        "Inkling 2 Mini Metal diverged from CPU reference on multi-prompt parity"
    );
    assert!(
        aggregate_mean_kl < 1e-4,
        "Inkling 2 Mini Metal aggregate KL vs CPU {aggregate_mean_kl} exceeds 1e-4"
    );
}

/// Opt-in per-kernel GPU hotspot profiler for Qwen3.6, Mellum 2.1, and Inkling 2 Mini.
/// Run with `FIFI_METAL_PROFILE=1 METAL_PROFILE_MODEL=all` (or `q36` / `mellum` / `inkling`).
#[test]
#[ignore = "requires local checkpoints on Apple Silicon and FIFI_METAL_PROFILE=1"]
fn metal_profile_hotspots() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;
    use crate::kernels::metal::{metal_profile_dump, metal_profile_reset};

    let which = std::env::var("METAL_PROFILE_MODEL").unwrap_or_else(|_| "all".to_owned());
    let decode_steps = env_usize("METAL_PROFILE_DECODE_STEPS", 8);
    let prefill_chunk = env_usize("METAL_PROFILE_PREFILL_CHUNK", 64);

    if which == "all" || which == "q36" {
        let model = default_q36_model_path();
        let (ids, _) = load_ids_or_fallback(256);
        let mut runner =
            MetalStepRunner::open_gguf_qwen(&model, 512, prefill_chunk).expect("open q36");
        runner.reset().expect("reset q36");
        runner
            .feed_tokens(&ids[..prefill_chunk], 0)
            .expect("warm prefill");
        let _ = runner
            .decode_greedy(ids[prefill_chunk], prefill_chunk)
            .expect("warm decode 0");
        let _ = runner
            .decode_greedy(ids[prefill_chunk + 1], prefill_chunk + 1)
            .expect("warm decode 1");

        // Profile 1 prefill chunk (m=64)
        metal_profile_reset();
        let t0 = Instant::now();
        runner
            .feed_tokens(
                &ids[prefill_chunk + 2..2 * prefill_chunk + 2],
                prefill_chunk + 2,
            )
            .expect("profile prefill");
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("METAL_PROFILE_WALL tag=q36_prefill_m{prefill_chunk} wall_ms={wall_ms:.2}");
        metal_profile_dump("q36_prefill", 1);

        // Profile decode_steps tokens
        metal_profile_reset();
        let t0 = Instant::now();
        let mut tok = ids[2 * prefill_chunk + 2];
        for s in 0..decode_steps {
            let (next, _) = runner
                .decode_greedy(tok, 2 * prefill_chunk + 2 + s)
                .expect("profile decode");
            tok = next;
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / decode_steps as f64;
        println!("METAL_PROFILE_WALL tag=q36_decode wall_ms_per_tok={wall_ms:.2}");
        metal_profile_dump("q36_decode", decode_steps);
        drop(runner);
    }

    if which == "all" || which == "mellum" {
        let model = default_mellum_model_path();
        let (ids, _) = load_ids_or_fallback(256);
        let mut runner =
            MetalStepRunner::open_gguf_mellum(&model, 512, prefill_chunk).expect("open mellum");
        runner.reset().expect("reset mellum");
        runner
            .feed_tokens(&ids[..prefill_chunk], 0)
            .expect("warm prefill");
        let _ = runner
            .decode_greedy(ids[prefill_chunk], prefill_chunk)
            .expect("warm decode");

        metal_profile_reset();
        let t0 = Instant::now();
        runner
            .feed_tokens(
                &ids[prefill_chunk + 1..2 * prefill_chunk + 1],
                prefill_chunk + 1,
            )
            .expect("profile prefill");
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("METAL_PROFILE_WALL tag=mellum_prefill_m{prefill_chunk} wall_ms={wall_ms:.2}");
        metal_profile_dump("mellum_prefill", 1);

        metal_profile_reset();
        let t0 = Instant::now();
        let mut tok = ids[2 * prefill_chunk + 1];
        for s in 0..decode_steps {
            let (next, _) = runner
                .decode_greedy(tok, 2 * prefill_chunk + 1 + s)
                .expect("profile decode");
            tok = next;
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / decode_steps as f64;
        println!("METAL_PROFILE_WALL tag=mellum_decode wall_ms_per_tok={wall_ms:.2}");
        metal_profile_dump("mellum_decode", decode_steps);
        drop(runner);
    }

    if which == "all" || which == "inkling" {
        let model_dir = default_inkling_dir();
        let mut metal = CpuForward::open(&model_dir, 512).expect("open inkling");
        metal.enable_metal().expect("enable metal");
        let prompt = [371u32, 151_451, 149_879, 151_194, 149_884];
        for &t in &prompt[..prompt.len() - 1] {
            metal.feed(t).expect("warm feed");
        }
        let mut tok = *prompt.last().unwrap();
        let logits = metal.logits(tok).expect("warm decode");
        tok = argmax_low_id(&logits).0;

        metal_profile_reset();
        let t0 = Instant::now();
        for _ in 0..decode_steps {
            let logits = metal.logits(tok).expect("profile decode");
            tok = argmax_low_id(&logits).0;
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / decode_steps as f64;
        println!("METAL_PROFILE_WALL tag=inkling_decode wall_ms_per_tok={wall_ms:.2}");
        metal_profile_dump("inkling_decode", decode_steps);
    }
}

/// Systematic Inkling 2 Mini short-suffix prefill investigation (1..512 tokens across 0/4K/16K/32K
/// retained contexts), comparing `prefill_metal_grouped` (with 7-stage wall breakdown) against
/// single-frame `bench_resident_token` and optional per-kernel `FIFI_METAL_PROFILE=1` hardware times.
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon"]
fn inkling_short_suffix_profile() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::inkling::inkling2::metal_prefill_stage_profile as stp;
    use crate::kernels::metal::{metal_profile_dump, metal_profile_enabled, metal_profile_reset};

    let model_dir = default_inkling_dir();
    let mut forward = CpuForward::open(&model_dir, 32_768).expect("open inkling 32K");
    forward.enable_metal().expect("enable metal");

    // Deterministic non-trivial token stream for suffix prefill sweeps.
    let seed_ids: Vec<u32> = (0..512)
        .map(|i| {
            let base = [371u32, 151_451, 149_879, 151_194, 149_884, 1205, 8821, 4419];
            base[i % base.len()] + ((i * 17) as u32 % 500)
        })
        .collect();

    // Warm all pipelines (grouped prefill + single-frame resident decode).
    forward
        .prefill_metal_grouped(&seed_ids[..64])
        .expect("warm grouped");
    forward
        .bench_resident_token(seed_ids[64])
        .expect("warm resident");

    if metal_profile_enabled() {
        // Sweep 2: exact per-kernel GPU hardware breakdown for key cells.
        for &retained in &[0usize, 30_720] {
            for &m in &[1usize, 16, 43, 64] {
                forward
                    .seed_metal_context_for_bench(retained)
                    .expect("seed");
                metal_profile_reset();
                let t0 = Instant::now();
                forward
                    .prefill_metal_grouped(&seed_ids[..m])
                    .expect("grouped");
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                println!("GPU_PROF_GROUPED ctx={retained} m={m} wall_ms={wall_ms:.2}");
                metal_profile_dump(&format!("grouped_ctx{retained}_m{m}"), 1);
            }
            forward
                .seed_metal_context_for_bench(retained)
                .expect("seed");
            metal_profile_reset();
            let t0 = Instant::now();
            forward.bench_resident_token(seed_ids[0]).expect("resident");
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("GPU_PROF_RESIDENT ctx={retained} m=1 wall_ms={wall_ms:.2}");
            metal_profile_dump(&format!("resident_ctx{retained}_m1"), 1);
        }
        return;
    }

    // Sweep 1: true uninstrumented wall time + 7-stage wall breakdown across all 9 suffix lengths x 4 contexts.
    use crate::family::inkling::metal::grouped_moe_stats;
    use crate::family::inkling::metal_prefill::{
        resident_prefill_enabled, resident_prefill_profile as rpp,
    };
    let retained_ctxs = [0usize, 4_096, 16_384, 30_720];
    let suffix_lens = [1usize, 4, 16, 32, 43, 64, 128, 256, 512];
    let resident_lens = [1usize, 4, 16, 32, 43, 64];

    let (live_b, live_n) = forward.metal_stats();
    println!(
        "=== SWEEP 1A: prefill_metal_grouped (grouped_moe={}, resident_prefill={}, metal_live_mib={:.2}, buffers={live_n}) ===",
        crate::family::inkling::metal::grouped_moe_enabled(),
        resident_prefill_enabled(),
        live_b as f64 / (1024.0 * 1024.0),
    );
    for &retained in &retained_ctxs {
        for &m in &suffix_lens {
            forward
                .seed_metal_context_for_bench(retained)
                .expect("seed");
            stp::reset();
            rpp::reset();
            grouped_moe_stats::reset();
            let t0 = Instant::now();
            forward
                .prefill_metal_grouped(&seed_ids[..m])
                .expect("grouped");
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let s = stp::snapshot();
            let rp = rpp::snapshot();
            let (asgn, uniq, grps, calls) = grouped_moe_stats::snapshot();
            let reuse = if grps > 0 {
                asgn as f64 / grps as f64
            } else {
                1.0
            };
            let avg_uniq = if calls > 0 {
                uniq as f64 / calls as f64
            } else {
                0.0
            };
            let avg_grps = if calls > 0 {
                grps as f64 / calls as f64
            } else {
                0.0
            };
            let tok_s = (m as f64) / (wall_ms / 1e3);
            if rp.chunks > 0 {
                let idle_ms = rp.drain_wall_us.saturating_sub(rp.drain_gpu_us) as f64 / 1e3;
                println!(
                    "GROUPED ctx={retained:5} m={m:3} wall_ms={wall_ms:8.2} ms_per_tok={:6.2} tok_s={tok_s:6.2} | up={:5.1} enc={:5.1} gpu={:6.1} sync_idle={idle_ms:5.1} plan={:5.1} drains={:3} rd={:5.1}KiB wr={:6.1}KiB | reuse={reuse:4.2}x uniq={avg_uniq:5.1} grp={avg_grps:5.1}",
                    wall_ms / m as f64,
                    rp.embed_upload_us as f64 / 1e3,
                    rp.encode_us as f64 / 1e3,
                    rp.drain_gpu_us as f64 / 1e3,
                    rp.host_route_plan_us as f64 / 1e3,
                    rp.drains,
                    rp.host_bytes_rd as f64 / 1024.0,
                    rp.host_bytes_wr as f64 / 1024.0,
                );
            } else {
                println!(
                    "GROUPED ctx={retained:5} m={m:3} wall_ms={wall_ms:8.2} ms_per_tok={:6.2} tok_s={tok_s:6.2} | ctrl={:6.1} proj={:6.1} attn_wo={:7.1} mlp_ctrl={:5.1} router={:5.1} experts={:7.1} finish={:5.1} | reuse={reuse:4.2}x uniq={avg_uniq:5.1} grp={avg_grps:5.1}",
                    wall_ms / m as f64,
                    s.attn_ctrl_us as f64 / 1e3,
                    s.attn_proj_us as f64 / 1e3,
                    s.rel_attn_wo_us as f64 / 1e3,
                    s.mlp_ctrl_us as f64 / 1e3,
                    s.router_us as f64 / 1e3,
                    s.experts_us as f64 / 1e3,
                    s.finish_us as f64 / 1e3,
                );
            }
        }
    }
    let (live_b2, live_n2) = forward.metal_stats();
    println!(
        "AFTER_SWEEP metal_live_mib={:.2} buffers={live_n2}",
        live_b2 as f64 / (1024.0 * 1024.0)
    );

    if std::env::var("SKIP_RESIDENT_SWEEP").as_deref() == Ok("1") {
        return;
    }

    println!("=== SWEEP 1B: single-frame resident_token loop (1 MetalFrame/tok) ===");
    for &retained in &retained_ctxs {
        for &m in &resident_lens {
            forward
                .seed_metal_context_for_bench(retained)
                .expect("seed");
            let t0 = Instant::now();
            for &tok in &seed_ids[..m] {
                forward.bench_resident_token(tok).expect("resident");
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let tok_s = (m as f64) / (wall_ms / 1e3);
            println!(
                "RESIDENT ctx={retained:5} m={m:3} wall_ms={wall_ms:8.2} ms_per_tok={:6.2} tok_s={tok_s:6.2}",
                wall_ms / m as f64,
            );
        }
    }
}

/// Emits deterministic FNV-1a digest + argmax of full Inkling 2 Mini logits after 43- and 64-token
/// grouped prefill so token-major (`FIFI_METAL_INKLING_GROUPED_MOE=0`) and expert-grouped (`=1`)
/// can be compared bit-for-bit on the real checkpoint.
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon"]
fn inkling_grouped_moe_checkpoint_digest() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;

    let model_dir = default_inkling_dir();
    let mut forward = CpuForward::open(&model_dir, 4_096).expect("open inkling");
    forward.enable_metal().expect("enable metal");
    let seed_ids: Vec<u32> = (0..65)
        .map(|i| {
            let base = [371u32, 151_451, 149_879, 151_194, 149_884, 1205, 8821, 4419];
            base[i % base.len()] + ((i * 17) as u32 % 500)
        })
        .collect();
    for &m in &[43usize, 64] {
        forward.reset().expect("reset");
        forward
            .prefill_metal_grouped(&seed_ids[..m - 1])
            .expect("prefill");
        let logits = forward.logits(seed_ids[m - 1]).expect("logits");
        let (top_id, top_v) = argmax_low_id(&logits);
        let mut h = 0xcbf29ce484222325u64;
        for &v in &logits {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        let mut greedy = vec![top_id];
        let mut next = top_id;
        for _ in 1..16 {
            let l = forward.logits(next).expect("decode logits");
            let (id, _) = argmax_low_id(&l);
            greedy.push(id);
            next = id;
        }
        println!(
            "MOE_DIGEST grouped_moe={} tiled_rel_attn={} m={m} vocab={} top_id={top_id} top_v={top_v:.6} fnv1a={h:#018x} greedy16={greedy:?}",
            crate::family::inkling::metal::grouped_moe_enabled(),
            crate::family::inkling::metal::tiled_rel_attn_enabled(),
            logits.len()
        );
    }
}

/// Full-vocabulary numerical qualification for Inkling 2 Mini Metal prefill optimizations
/// (Slice 1 grouped MoE + Slice 2 Q-tiled relative attention) against exact scalar reference:
/// - `FIFI_KLD_REF_DIR=<dir>` with `FIFI_KLD_MODE=save` writes reference logits (`(0,0)`).
/// - `FIFI_KLD_REF_DIR=<dir>` with `FIFI_KLD_MODE=check` computes full-vocab forward KLD,
///   reverse KLD, JS divergence, max/mean/P99.9 abs logit diff, top-1/top-5/top-10 agreement,
///   and 16-token greedy continuation match across `ctx in {0, 4096}` x `m in {16, 43, 64}`.
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon"]
fn inkling_grouped_prefill_full_kld_parity() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;

    let ref_dir = std::env::var("FIFI_KLD_REF_DIR")
        .unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned());
    let mode = std::env::var("FIFI_KLD_MODE").unwrap_or_else(|_| "check".to_owned());
    let grouped_moe = crate::family::inkling::metal::grouped_moe_enabled();
    let tiled_attn = crate::family::inkling::metal::tiled_rel_attn_enabled();
    let dense_mma = crate::kernels::metal::dense_gemm_mma_enabled();

    let model_dir = default_inkling_dir();
    let mut forward = CpuForward::open(&model_dir, 8_192).expect("open inkling");
    forward.enable_metal().expect("enable metal");

    let base_ids = [371u32, 151_451, 149_879, 151_194, 149_884, 1205, 8821, 4419];
    let make_tokens = |n: usize, salt: usize| -> Vec<u32> {
        (0..n)
            .map(|i| base_ids[(i + salt) % base_ids.len()] + (((i + salt) * 17) as u32 % 500))
            .collect()
    };

    let softmax_f64 = |logits: &[f32]| -> Vec<f64> {
        let m = logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let mut exps: Vec<f64> = logits.iter().map(|&x| (f64::from(x) - m).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for p in &mut exps {
            *p /= sum;
        }
        exps
    };
    let topk_ids = |logits: &[f32], k: usize| -> Vec<u32> {
        let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        idx.into_iter().take(k).map(|(i, _)| i as u32).collect()
    };

    let cases: &[(usize, usize)] = &[(0, 16), (0, 43), (0, 64), (4096, 43)];
    let prefix_4k = make_tokens(4096, 13);

    for &(ctx, m) in cases {
        forward.reset().expect("reset");
        if ctx > 0 {
            forward
                .prefill_metal_grouped(&prefix_4k[..ctx])
                .expect("prefix");
        }
        let suffix = make_tokens(m, ctx + 7);
        forward
            .prefill_metal_grouped(&suffix[..m - 1])
            .expect("suffix");
        let logits = forward.logits(suffix[m - 1]).expect("logits");
        let (top_id, top_v) = argmax_low_id(&logits);
        let mut greedy = vec![top_id];
        let mut next = top_id;
        for _ in 1..16 {
            let l = forward.logits(next).expect("decode logits");
            let (id, _) = argmax_low_id(&l);
            greedy.push(id);
            next = id;
        }

        let path = format!("{ref_dir}/inkling_kld_ref_ctx{ctx}_m{m}.bin");
        let gpath = format!("{ref_dir}/inkling_kld_ref_ctx{ctx}_m{m}.greedy");
        if mode == "save" {
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, bytes).expect("write ref logits");
            let gbytes: Vec<u8> = greedy.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&gpath, gbytes).expect("write ref greedy");
            println!(
                "KLD_REF_SAVED ctx={ctx} m={m} grouped_moe={grouped_moe} tiled_attn={tiled_attn} vocab={} top_id={top_id} top_v={top_v:.6}",
                logits.len()
            );
        } else {
            let raw = std::fs::read(&path).expect("read ref logits");
            let ref_logits: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            assert_eq!(ref_logits.len(), logits.len());
            let graw = std::fs::read(&gpath).expect("read ref greedy");
            let ref_greedy: Vec<u32> = graw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();

            let p_ref = softmax_f64(&ref_logits);
            let p_opt = softmax_f64(&logits);
            let mut kld_fwd = 0.0f64;
            let mut kld_rev = 0.0f64;
            let mut jsd = 0.0f64;
            let mut diffs: Vec<f32> = Vec::with_capacity(logits.len());
            let mut sum_diff = 0.0f64;
            for i in 0..logits.len() {
                let d = (logits[i] - ref_logits[i]).abs();
                diffs.push(d);
                sum_diff += f64::from(d);
                let pr = p_ref[i].max(1e-300);
                let po = p_opt[i].max(1e-300);
                let pm = 0.5 * (pr + po);
                if p_ref[i] > 0.0 {
                    kld_fwd += p_ref[i] * (pr / po).ln();
                    jsd += 0.5 * p_ref[i] * (pr / pm).ln();
                }
                if p_opt[i] > 0.0 {
                    kld_rev += p_opt[i] * (po / pr).ln();
                    jsd += 0.5 * p_opt[i] * (po / pm).ln();
                }
            }
            diffs.sort_by(|a, b| a.total_cmp(b));
            let max_abs = *diffs.last().unwrap();
            let p999_abs = diffs[(diffs.len() * 999) / 1000];
            let mean_abs = sum_diff / logits.len() as f64;
            let ref_t10 = topk_ids(&ref_logits, 10);
            let opt_t10 = topk_ids(&logits, 10);
            let top1_eq = ref_t10[0] == opt_t10[0];
            let top5_overlap = ref_t10[..5]
                .iter()
                .filter(|id| opt_t10[..5].contains(id))
                .count();
            let top10_overlap = ref_t10.iter().filter(|id| opt_t10.contains(id)).count();
            let greedy_match = greedy
                .iter()
                .zip(&ref_greedy)
                .filter(|(a, b)| a == b)
                .count();
            let top_v_diff = (top_v - ref_logits[ref_t10[0] as usize]).abs();
            println!(
                "KLD_CHECK ctx={ctx} m={m} grouped_moe={grouped_moe} tiled_attn={tiled_attn} dense_mma={dense_mma} | kld_fwd={kld_fwd:.3e} kld_rev={kld_rev:.3e} jsd={jsd:.3e} | max_abs={max_abs:.4e} p999_abs={p999_abs:.4e} mean_abs={mean_abs:.4e} top_v_diff={top_v_diff:.4e} | top1_eq={top1_eq} top5={top5_overlap}/5 top10={top10_overlap}/10 greedy16={greedy_match}/16"
            );
            assert!(top1_eq, "top1 mismatch at ctx={ctx} m={m}");
            assert!(
                kld_fwd < 1e-2,
                "forward KLD {kld_fwd} >= 1e-2 at ctx={ctx} m={m}"
            );
        }
    }
}

/// Builds a genuinely populated coding/documentation corpus of `target_tokens` tokens using
/// real tokenized repository text with 3 distinct passkey needles planted at ~5%, ~50%, and ~90%
/// depths, followed by a query suffix asking for one of the needles.
fn build_populated_needle_corpus(
    bundle: &crate::tokenizer::TokenizerBundle,
    target_prefix_tokens: usize,
    needles: &[(&str, &str, usize)],
) -> Vec<u32> {
    let tok = bundle.tokenizer();
    // Collect real Rust source text from the workspace so every token comes from realistic code.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let seed_files = [
        "src/family/step/metal_serve.rs",
        "src/family/inkling/metal_prefill.rs",
        "src/family/inkling/metal_decode.rs",
        "src/family/inkling/metal.rs",
        "src/family/inkling/inkling2/cpu_forward.rs",
        "src/family/executor.rs",
        "src/family/session.rs",
        "src/kernels/metal/resident/relative_attention.rs",
    ];
    let mut base_chunks: Vec<Vec<u32>> = Vec::new();
    for rel in seed_files {
        if let Ok(text) = std::fs::read_to_string(manifest_dir.join(rel))
            && let Ok(ids) = tok.encode(text.as_str())
            && !ids.is_empty()
        {
            base_chunks.push(ids);
        }
    }
    assert!(
        !base_chunks.is_empty(),
        "failed to load repository Rust sources for populated context corpus"
    );

    let mut sorted_needles: Vec<(&str, &str, usize)> = needles.to_vec();
    sorted_needles.sort_by_key(|n| n.2);

    let mut out: Vec<u32> = Vec::with_capacity(target_prefix_tokens + 256);
    let header_ids = tok
        .encode(
            "You are reviewing a large multi-file Rust repository archive containing embedded configuration audit tokens.\n\n",
        )
        .expect("encode header");
    out.extend_from_slice(&header_ids);

    let mut next_needle = 0usize;
    let mut section = 0usize;
    while out.len() < target_prefix_tokens {
        while next_needle < sorted_needles.len() && out.len() >= sorted_needles[next_needle].2 {
            let (label, code, _) = sorted_needles[next_needle];
            let note = format!(
                "\n\n// === AUDIT RECORD {label} ===\n// The secret verification code for {label} is {code}.\n// Repeat: {label} verification code = {code}.\n// === END AUDIT RECORD {label} ===\n\n"
            );
            let n_ids = tok.encode(note.as_str()).expect("encode needle");
            out.extend_from_slice(&n_ids);
            next_needle += 1;
        }
        let banner = format!("\n// --- archive section {section} ---\n");
        let b_ids = tok.encode(banner.as_str()).expect("encode banner");
        out.extend_from_slice(&b_ids);
        let src = &base_chunks[section % base_chunks.len()];
        let next_stop = sorted_needles
            .get(next_needle)
            .map_or(target_prefix_tokens, |n| n.2.min(target_prefix_tokens));
        let need = next_stop.saturating_sub(out.len());
        let take = src.len().min(need);
        out.extend_from_slice(&src[..take]);
        section += 1;
    }
    // Insert any trailing needle if target was short.
    while next_needle < sorted_needles.len() {
        let (label, code, _) = sorted_needles[next_needle];
        let note = format!(
            "\n\n// === AUDIT RECORD {label} ===\n// The secret verification code for {label} is {code}.\n// === END AUDIT RECORD {label} ===\n\n"
        );
        let n_ids = tok.encode(note.as_str()).expect("encode needle");
        out.extend_from_slice(&n_ids);
        next_needle += 1;
    }
    out.truncate(target_prefix_tokens);
    out
}

/// Full-vocabulary F16 vs Int8 global-KV numerical parity qualification for Inkling 2 Mini on Metal
/// across genuinely populated contexts (`FIFI_KV_KLD_CTXS`, default `4096,16384,32768,65536`).
/// Measures 200,058-vocab forward/reverse KLD, JSD, abs logit diffs, top-1/5/10 overlap, 32-token
/// greedy continuation match, and planted needle retrieval agreement.
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon"]
fn inkling_kv_format_f16_vs_int8_kld_parity() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;
    use crate::kernels::metal::RelativeKvFormat;

    let model_dir = default_inkling_dir();
    let bundle = crate::family::inkling::inkling2_mini::factory::load_tokenizer(&model_dir)
        .expect("load tokenizer");
    let ctxs: Vec<usize> = std::env::var("FIFI_KV_KLD_CTXS")
        .unwrap_or_else(|_| "4096,16384,32768,65536".to_owned())
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().expect("parse ctx"))
        .collect();
    let max_ctx = *ctxs.iter().max().expect("non-empty ctx list");
    let capacity = max_ctx + 512;

    let softmax_f64 = |logits: &[f32]| -> Vec<f64> {
        let m = logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let mut exps: Vec<f64> = logits.iter().map(|&x| (f64::from(x) - m).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for p in &mut exps {
            *p /= sum;
        }
        exps
    };
    let topk_ids = |logits: &[f32], k: usize| -> Vec<u32> {
        let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        idx.into_iter().take(k).map(|(i, _)| i as u32).collect()
    };

    let run_arm = |fmt: RelativeKvFormat,
                   prompts: &[(usize, Vec<u32>, &str)]|
     -> Vec<(Vec<f32>, Vec<u32>, String, f64)> {
        let mut fwd = CpuForward::open(&model_dir, capacity).expect("open inkling");
        fwd.enable_metal_with_global_kv_format(fmt)
            .expect("enable metal");
        let (live_bytes, _) = fwd.metal_stats();
        let live_mib = live_bytes as f64 / (1024.0 * 1024.0);
        let mut results = Vec::with_capacity(prompts.len());
        for (ctx, tokens, expected_code) in prompts {
            fwd.reset().expect("reset");
            fwd.prefill_metal_grouped(&tokens[..tokens.len() - 1])
                .expect("prefill");
            let logits = fwd.logits(*tokens.last().unwrap()).expect("first logits");
            let (top_id, _) = argmax_low_id(&logits);
            let mut greedy = vec![top_id];
            let mut next = top_id;
            for _ in 1..32 {
                let l = fwd.logits(next).expect("decode logits");
                let (id, _) = argmax_low_id(&l);
                greedy.push(id);
                next = id;
            }
            let decoded = bundle.tokenizer().decode(&greedy).unwrap_or_default();
            println!(
                "KV_ARM fmt={fmt:?} ctx={ctx} live_mib={live_mib:.1} needle_hit={} decoded={decoded:?}",
                decoded.contains(expected_code)
            );
            results.push((logits, greedy, decoded, live_mib));
        }
        results
    };

    let mut prompts: Vec<(usize, Vec<u32>, &str)> = Vec::new();
    for &ctx in &ctxs {
        let code = "kestrel-4917";
        let needles = [
            ("ALPHA_EARLY", code, ctx / 10),
            ("BETA_MID", "cobalt-8304", ctx / 2),
        ];
        let mut tokens = build_populated_needle_corpus(&bundle, ctx.saturating_sub(64), &needles);
        let query = "\n\nQuestion: What is the exact secret verification code for ALPHA_EARLY from the audit record above?\nAnswer: The secret verification code for ALPHA_EARLY is ";
        let q_ids = bundle.tokenizer().encode(query).expect("encode query");
        tokens.extend_from_slice(&q_ids);
        prompts.push((ctx, tokens, code));
    }

    let f16_res = run_arm(RelativeKvFormat::F16, &prompts);
    let int8_res = run_arm(RelativeKvFormat::Int8, &prompts);

    let mut rows = Vec::new();
    for (idx, (ctx, _, expected_code)) in prompts.iter().enumerate() {
        let (ref ref_logits, ref ref_greedy, ref ref_text, f16_mib) = f16_res[idx];
        let (ref q8_logits, ref q8_greedy, ref q8_text, int8_mib) = int8_res[idx];
        let p_ref = softmax_f64(ref_logits);
        let p_q8 = softmax_f64(q8_logits);
        let mut kld_fwd = 0.0f64;
        let mut kld_rev = 0.0f64;
        let mut jsd = 0.0f64;
        let mut diffs = Vec::with_capacity(ref_logits.len());
        let mut sum_diff = 0.0f64;
        for i in 0..ref_logits.len() {
            let d = (q8_logits[i] - ref_logits[i]).abs();
            diffs.push(d);
            sum_diff += f64::from(d);
            let pr = p_ref[i].max(1e-300);
            let po = p_q8[i].max(1e-300);
            let pm = 0.5 * (pr + po);
            if p_ref[i] > 0.0 {
                kld_fwd += p_ref[i] * (pr / po).ln();
                jsd += 0.5 * p_ref[i] * (pr / pm).ln();
            }
            if p_q8[i] > 0.0 {
                kld_rev += p_q8[i] * (po / pr).ln();
                jsd += 0.5 * p_q8[i] * (po / pm).ln();
            }
        }
        diffs.sort_by(|a, b| a.total_cmp(b));
        let max_abs = *diffs.last().unwrap();
        let p999_abs = diffs[(diffs.len() * 999) / 1000];
        let mean_abs = sum_diff / ref_logits.len() as f64;
        let ref_t10 = topk_ids(ref_logits, 10);
        let q8_t10 = topk_ids(q8_logits, 10);
        let top1_eq = ref_t10[0] == q8_t10[0];
        let top5 = ref_t10[..5]
            .iter()
            .filter(|id| q8_t10[..5].contains(id))
            .count();
        let top10 = ref_t10.iter().filter(|id| q8_t10.contains(id)).count();
        let greedy32 = ref_greedy
            .iter()
            .zip(q8_greedy)
            .filter(|(a, b)| a == b)
            .count();
        let f16_needle = ref_text.contains(expected_code);
        let int8_needle = q8_text.contains(expected_code);
        println!(
            "KV_KLD ctx={ctx} | f16_mib={f16_mib:.1} int8_mib={int8_mib:.1} | kld_fwd={kld_fwd:.3e} kld_rev={kld_rev:.3e} jsd={jsd:.3e} | max_abs={max_abs:.4e} p999_abs={p999_abs:.4e} mean_abs={mean_abs:.4e} | top1_eq={top1_eq} top5={top5}/5 top10={top10}/10 greedy32={greedy32}/32 | needle f16={f16_needle} int8={int8_needle}"
        );
        rows.push(json!({
            "ctx": ctx,
            "f16_live_mib": f16_mib,
            "int8_live_mib": int8_mib,
            "kld_fwd": kld_fwd,
            "kld_rev": kld_rev,
            "jsd": jsd,
            "max_abs": max_abs,
            "p999_abs": p999_abs,
            "mean_abs": mean_abs,
            "top1_eq": top1_eq,
            "top5_overlap": top5,
            "top10_overlap": top10,
            "greedy32_match": greedy32,
            "f16_needle_hit": f16_needle,
            "int8_needle_hit": int8_needle,
            "f16_decoded": ref_text,
            "int8_decoded": q8_text,
        }));
    }
    write_optional_json(&json!({ "kv_kld_parity": rows }));
}

/// Genuinely populated long-context qualification for Inkling 2 Mini on Apple Silicon Metal
/// (`FIFI_LC_CONTEXT=65536|131072|262144|524288`, `FIFI_LC_KV_FORMAT=f16|int8`).
/// Feeds real tokenized repository code across the entire target context with 3 planted needles
/// (~5%, ~50%, ~90% depths), measures depth-bucketed real prefill throughput, short-suffix
/// prefill at full depth (`m = 43, 64`), sustained decode ITL (`p50/p95/p99 ms`, `tok/s`),
/// multi-depth needle retrieval, and `metal_live_mib` stability.
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon"]
fn inkling_populated_long_context_qual() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;
    use crate::kernels::metal::RelativeKvFormat;

    let model_dir = default_inkling_dir();
    let bundle = crate::family::inkling::inkling2_mini::factory::load_tokenizer(&model_dir)
        .expect("load tokenizer");
    let target_ctx = env_usize("FIFI_LC_CONTEXT", 65_536);
    let fmt_str = std::env::var("FIFI_LC_KV_FORMAT").unwrap_or_else(|_| "f16".to_owned());
    let global_fmt = match fmt_str.trim().to_ascii_lowercase().as_str() {
        "f16" | "fp16" => RelativeKvFormat::F16,
        "int8" | "q8" => RelativeKvFormat::Int8,
        other => panic!("unsupported FIFI_LC_KV_FORMAT={other:?}"),
    };
    let decode_steps = env_usize("FIFI_LC_DECODE_STEPS", 64);

    let t_open = Instant::now();
    let mut fwd = CpuForward::open(&model_dir, target_ctx).expect("open inkling");
    fwd.enable_metal_with_global_kv_format(global_fmt)
        .expect("enable metal");
    let load_s = t_open.elapsed().as_secs_f64();
    let (live_start, bufs_start) = fwd.metal_stats();
    println!(
        "LC_INIT ctx={target_ctx} fmt={fmt_str} load_s={load_s:.2} metal_live_mib={:.2} metal_buffers={bufs_start}",
        live_start as f64 / (1024.0 * 1024.0)
    );

    // Reserve 1024 tokens at the tail for m=43/64/512 suffix prefill + 3 multi-turn needle queries + sustained decode.
    let prefix_len = target_ctx.saturating_sub(1024);
    let needles = [
        ("EARLY_05PCT", "orchard-7319", prefix_len / 20),
        ("MID_50PCT", "quartz-4826", prefix_len / 2),
        ("LATE_90PCT", "falcon-9153", (prefix_len * 9) / 10),
    ];
    let chat_open = bundle
        .tokenizer()
        .encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>")
        .expect("encode chat open");
    let mut corpus = chat_open;
    let body =
        build_populated_needle_corpus(&bundle, prefix_len.saturating_sub(corpus.len()), &needles);
    corpus.extend_from_slice(&body);
    let eos_ids = bundle.eos_token_ids().to_vec();

    // 1. Genuinely populate the entire context in 4096-token reporting slices (64-token Metal chunks).
    let report_step = 4096usize;
    let mut depth_bands = Vec::new();
    let mut band_tokens = 0usize;
    let mut band_start_pos = 0usize;
    let mut band_t0 = Instant::now();
    let t_pop_all = Instant::now();
    let mut pos = 0usize;
    while pos < corpus.len() {
        let end = (pos + report_step).min(corpus.len());
        fwd.prefill_metal_grouped(&corpus[pos..end])
            .expect("populate chunk");
        band_tokens += end - pos;
        pos = end;
        if pos.is_multiple_of(65_536) || pos == corpus.len() {
            let dt = band_t0.elapsed().as_secs_f64();
            let tps = band_tokens as f64 / dt;
            let (live_now, _) = fwd.metal_stats();
            println!(
                "LC_PREFILL_BAND ctx={target_ctx} fmt={fmt_str} range={band_start_pos}..{pos} tokens={band_tokens} wall_s={dt:.2} tok_s={tps:.2} live_mib={:.2}",
                live_now as f64 / (1024.0 * 1024.0)
            );
            depth_bands.push(json!({
                "start": band_start_pos,
                "end": pos,
                "tokens": band_tokens,
                "wall_s": dt,
                "tok_s": tps,
                "live_mib": live_now as f64 / (1024.0 * 1024.0),
            }));
            band_start_pos = pos;
            band_tokens = 0;
            band_t0 = Instant::now();
        }
    }
    let pop_wall_s = t_pop_all.elapsed().as_secs_f64();
    let pop_tok_s = corpus.len() as f64 / pop_wall_s;

    // 2. Measure short-suffix prefill latency at full populated depth (m = 43, 64, 512).
    let suffix_src = bundle
        .tokenizer()
        .encode(
            "\n// End of repository archive. Preparing multi-depth audit verification summary across all three recorded verification tokens in order.\n// Please verify EARLY_05PCT, MID_50PCT, and LATE_90PCT carefully.\n",
        )
        .expect("encode suffix");
    let make_suffix =
        |m: usize| -> Vec<u32> { (0..m).map(|i| suffix_src[i % suffix_src.len()]).collect() };
    let s43 = make_suffix(43);
    let t_s43 = Instant::now();
    fwd.prefill_metal_grouped(&s43).expect("suffix 43");
    let s43_ms = t_s43.elapsed().as_secs_f64() * 1e3;
    let s43_tps = 43.0 / (s43_ms * 1e-3);

    let s64 = make_suffix(64);
    let t_s64 = Instant::now();
    fwd.prefill_metal_grouped(&s64).expect("suffix 64");
    let s64_ms = t_s64.elapsed().as_secs_f64() * 1e3;
    let s64_tps = 64.0 / (s64_ms * 1e-3);

    let s512 = make_suffix(512);
    let t_s512 = Instant::now();
    fwd.prefill_metal_grouped(&s512).expect("suffix 512");
    let s512_ms = t_s512.elapsed().as_secs_f64() * 1e3;
    let s512_tps = 512.0 / (s512_ms * 1e-3);
    println!(
        "LC_SUFFIX ctx={target_ctx} fmt={fmt_str} pos={} | m43_ms={s43_ms:.2} m43_tps={s43_tps:.2} | m64_ms={s64_ms:.2} m64_tps={s64_tps:.2} | m512_ms={s512_ms:.2} m512_tps={s512_tps:.2}",
        fwd.fed()
    );

    // 3. Query all 3 planted needles in multi-turn Inkling chat format + measure sustained decode ITL.
    let mut needle_results = Vec::new();
    let mut all_decode_ms: Vec<f64> = Vec::new();
    for (idx, &(label, code, depth_pos)) in needles.iter().enumerate() {
        let q_text = if idx == 0 {
            format!(
                "\n\nWhat is the exact secret verification code for {label} from the audit record above? Reply with only the code.<|end_message|><|message_model|><|content_text|>"
            )
        } else {
            format!(
                "<|end_message|><|message_user|><|content_text|>What is the exact secret verification code for {label} from the audit record above? Reply with only the code.<|end_message|><|message_model|><|content_text|>"
            )
        };
        let q_ids = bundle
            .tokenizer()
            .encode(q_text.as_str())
            .expect("encode needle query");
        fwd.prefill_metal_grouped(&q_ids[..q_ids.len() - 1])
            .expect("prefill needle query");
        let t_first = Instant::now();
        let first_logits = fwd.logits(*q_ids.last().unwrap()).expect("needle first");
        let first_ms = t_first.elapsed().as_secs_f64() * 1e3;
        let (mut next, _) = argmax_low_id(&first_logits);
        let mut generated = vec![next];
        for _ in 1..24 {
            if eos_ids.contains(&next) {
                break;
            }
            let l = fwd.logits(next).expect("decode needle token");
            let (id, _) = argmax_low_id(&l);
            generated.push(id);
            next = id;
        }
        let decoded = bundle.tokenizer().decode(&generated).unwrap_or_default();
        let hit = decoded.contains(code);
        println!(
            "LC_NEEDLE ctx={target_ctx} fmt={fmt_str} label={label} depth_pos={depth_pos} hit={hit} first_ms={first_ms:.2} decoded={decoded:?}"
        );
        needle_results.push(json!({
            "label": label,
            "expected": code,
            "depth_pos": depth_pos,
            "hit": hit,
            "first_ms": first_ms,
            "decoded": decoded,
        }));
    }

    // 4. Dedicated sustained decode ITL turn (64 tokens at full populated depth).
    let itl_q = bundle
        .tokenizer()
        .encode("<|end_message|><|message_user|><|content_text|>Briefly list the three main responsibilities of the Rust modules in the archive above.<|end_message|><|message_model|><|content_text|>")
        .expect("encode itl query");
    fwd.prefill_metal_grouped(&itl_q[..itl_q.len() - 1])
        .expect("prefill itl query");
    let first_itl_logits = fwd.logits(*itl_q.last().unwrap()).expect("itl first");
    let (mut next_itl, _) = argmax_low_id(&first_itl_logits);
    let mut itl_gen = vec![next_itl];
    for _ in 1..decode_steps {
        let t_tok = Instant::now();
        let l = fwd.logits(next_itl).expect("decode itl token");
        let dt_ms = t_tok.elapsed().as_secs_f64() * 1e3;
        all_decode_ms.push(dt_ms);
        let (id, _) = argmax_low_id(&l);
        itl_gen.push(id);
        next_itl = id;
    }
    let itl_decoded = bundle.tokenizer().decode(&itl_gen).unwrap_or_default();
    println!(
        "LC_DECODE_SAMPLE ctx={target_ctx} fmt={fmt_str} steps={} decoded={itl_decoded:?}",
        all_decode_ms.len()
    );

    all_decode_ms.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: usize| -> f64 {
        let idx = ((all_decode_ms.len().saturating_sub(1)) * p) / 100;
        all_decode_ms.get(idx).copied().unwrap_or(0.0)
    };
    let mean_ms = if all_decode_ms.is_empty() {
        0.0
    } else {
        all_decode_ms.iter().sum::<f64>() / all_decode_ms.len() as f64
    };
    let decode_tps = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };
    let (live_end, bufs_end) = fwd.metal_stats();
    let live_start_mib = live_start as f64 / (1024.0 * 1024.0);
    let live_end_mib = live_end as f64 / (1024.0 * 1024.0);
    let hits = needle_results
        .iter()
        .filter(|r| r["hit"].as_bool() == Some(true))
        .count();
    println!(
        "LC_SUMMARY ctx={target_ctx} fmt={fmt_str} pop_tok_s={pop_tok_s:.2} pop_wall_s={pop_wall_s:.2} | m43_tps={s43_tps:.2} m64_tps={s64_tps:.2} m512_tps={s512_tps:.2} | decode_tps={decode_tps:.2} itl_p50={:.2}ms itl_p95={:.2}ms itl_p99={:.2}ms | needles={hits}/3 | live_start_mib={live_start_mib:.2} live_end_mib={live_end_mib:.2} drift_mib={:.2}",
        pct(50),
        pct(95),
        pct(99),
        live_end_mib - live_start_mib,
    );
    write_optional_json(&json!({
        "context": target_ctx,
        "kv_format": fmt_str,
        "load_s": load_s,
        "prefix_len": prefix_len,
        "pop_wall_s": pop_wall_s,
        "pop_tok_s": pop_tok_s,
        "depth_bands": depth_bands,
        "suffix_m43_ms": s43_ms,
        "suffix_m43_tps": s43_tps,
        "suffix_m64_ms": s64_ms,
        "suffix_m64_tps": s64_tps,
        "suffix_m512_ms": s512_ms,
        "suffix_m512_tps": s512_tps,
        "decode_steps": all_decode_ms.len(),
        "decode_mean_ms": mean_ms,
        "decode_tps": decode_tps,
        "decode_itl_p50_ms": pct(50),
        "decode_itl_p95_ms": pct(95),
        "decode_itl_p99_ms": pct(99),
        "needles": needle_results,
        "needles_hit": hits,
        "needles_total": needles.len(),
        "metal_live_start_mib": live_start_mib,
        "metal_live_end_mib": live_end_mib,
        "metal_buffers_start": bufs_start,
        "metal_buffers_end": bufs_end,
    }));
}

/// Real-checkpoint Inkling 2 Mini Metal compact native persistence qualification:
/// - Persists multi-frame incremental F16 or Int8 `PageChunk` checkpoints via `SerialDecode` +
///   `StepDiskTier` (`open_serial_disk_tier_framed_row_major`), verifying sparse dirty readback
///   and `PageChunk` object reuse on disk.
/// - Exercises an independent session fork sharing the prefix frames to verify content-addressed
///   deduplication.
/// - Drops the entire engine and reopens a fresh `CpuForward` + `StepDiskTier` (simulating a full
///   process restart), streaming the checkpoint directly from NVMe into Metal GPU rings, and
///   asserting bit-exact first-token logits (`max_abs == 0.0`) and 32/32 identical greedy tokens.
/// - Verifies format isolation (opposite F16 <-> Int8 identity misses cleanly without cross-restore).
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon"]
fn inkling_metal_native_persistence_restart_and_fork_parity() {
    use crate::family::executor::{ExecutorOps, SerialDecode};
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::kv_disk::KvCacheSettings;
    use crate::family::session::{DecodeSession, SaveKind, StoreLimits, TokenStepper};
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::state_disk::{
        framed_layout_rows, open_serial_disk_tier_framed_row_major,
    };
    use crate::kernels::metal::RelativeKvFormat;

    const PREFILL_CHUNK: usize = 64;
    const DECODE_STEPS: usize = 32;

    let target_ctx: usize = std::env::var("FIFI_PERSIST_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let fmt_str = std::env::var("FIFI_PERSIST_FMT").unwrap_or_else(|_| "f16".into());
    let (kv_fmt, opposite_fmt, fmt_label, opp_label) =
        match fmt_str.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => (RelativeKvFormat::F16, RelativeKvFormat::Int8, "f16", "int8"),
            "int8" | "q8" => (RelativeKvFormat::Int8, RelativeKvFormat::F16, "int8", "f16"),
            other => panic!("FIFI_PERSIST_FMT must be f16 or int8, got {other:?}"),
        };
    let prompt_tokens: usize = std::env::var("FIFI_PERSIST_PROMPT_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9_216);
    assert!(
        prompt_tokens >= 4_608 && prompt_tokens.is_multiple_of(PREFILL_CHUNK),
        "prompt_tokens ({prompt_tokens}) must be >= 4608 and a multiple of {PREFILL_CHUNK}"
    );

    let model_dir = default_inkling_dir();
    let bundle = crate::family::inkling::inkling2_mini::factory::load_tokenizer(&model_dir)
        .expect("load inkling tokenizer");
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab_size = bundle.vocab_size();
    let weights_hex = CpuForward::weights_identity_digest(&model_dir).expect("weights digest");

    // Build deterministic multi-frame real-tokenizer prompt + independent fork suffix.
    let seed_text = concat!(
        "<|message_system|><|content_text|>You are a careful systems engineer.<|end_message|>",
        "<|message_user|><|content_text|>Analyze the following Rust engine telemetry archive:\n",
    );
    let mut prompt = bundle.tokenizer().encode(seed_text).expect("encode header");
    let filler = bundle
        .tokenizer()
        .encode(
            "Record frame: latency 12.4 ms, active pages 256, checksum ok, ring head aligned.\n",
        )
        .expect("encode filler");
    while prompt.len() < prompt_tokens {
        prompt.extend_from_slice(&filler);
    }
    prompt.truncate(prompt_tokens);
    let tail_q = bundle
        .tokenizer()
        .encode("\nSummarize the key invariant.<|end_message|><|message_model|><|content_text|>")
        .expect("encode tail query");
    let fork_suffix = bundle
        .tokenizer()
        .encode(
            "\nList three edge cases for rollback.<|end_message|><|message_model|><|content_text|>",
        )
        .expect("encode fork suffix");

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let cache_dir = temp_dir.path().join("kv_cache");
    let kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(cache_dir.clone()),
        quota_bytes: Some(32u64 << 30),
    };

    let dir_bytes = |root: &std::path::Path| -> u64 {
        fn walk(p: &std::path::Path) -> u64 {
            let mut sum = 0u64;
            if let Ok(entries) = std::fs::read_dir(p) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        sum += walk(&path);
                    } else if let Ok(m) = entry.metadata() {
                        sum += m.len();
                    }
                }
            }
            sum
        }
        walk(root)
    };

    let open_exec = |fmt: RelativeKvFormat, label: &str| -> (SerialDecode<CpuForward>, usize) {
        let mut fwd = CpuForward::open(&model_dir, target_ctx).expect("open inkling");
        fwd.validate_tokenizer(vocab_size, &eos)
            .expect("validate tok");
        fwd.enable_metal_with_global_kv_format(fmt)
            .expect("enable metal");
        let _ = fwd
            .arm_metal_prefix_reuse(PREFILL_CHUNK)
            .expect("arm prefix reuse");
        let shape = fwd
            .armed_snapshot_shape()
            .cloned()
            .expect("armed snapshot shape");
        let frame_rows = framed_layout_rows(&shape, target_ctx).expect("frame_rows");
        let tier = open_serial_disk_tier_framed_row_major(
            "inkling2_mini metal qual",
            "inkling2_mini",
            "inkling2_mini.metal",
            "metal.apple-silicon",
            Some(&kv_cfg),
            true,
            weights_hex.clone(),
            &text_identity,
            &shape,
            target_ctx,
            &PositionEncoding::Relative,
            PREFILL_CHUNK,
            format!("metal;kv={label};prefill={PREFILL_CHUNK}"),
            frame_rows,
            false,
        )
        .expect("open tier")
        .expect("tier active");
        let sampler_vocab = fwd.vocab_size() as usize;
        // RAM budget = 1 byte forces pure NVMe persistence & streaming restore path (same as 256K/512K).
        let exec = SerialDecode::new(fwd, eos.clone(), sampler_vocab, target_ctx)
            .with_reuse_limits(
                PREFILL_CHUNK,
                Some(1),
                |_| Ok(()),
                StoreLimits {
                    roots: 0,
                    entries: 34,
                },
            )
            .with_blocks_per_lineage()
            .with_disk_tier(tier);
        (exec, frame_rows)
    };

    // Phase 1: Populate multi-frame prompt with incremental checkpoints + capture reference continuation.
    let (mut exec1, frame_rows) = open_exec(kv_fmt, fmt_label);
    let mid_cut = ((frame_rows + PREFILL_CHUNK) / PREFILL_CHUNK) * PREFILL_CHUNK;
    assert!(
        mid_cut < prompt_tokens,
        "mid_cut ({mid_cut}) must be strictly below prompt_tokens ({prompt_tokens})"
    );
    let mut st1 = DecodeSession::default();
    exec1.reset(&mut st1).expect("reset1");
    let t_save_start = Instant::now();
    for start in (0..mid_cut).step_by(PREFILL_CHUNK) {
        exec1
            .prefill(&mut st1, &prompt[start..start + PREFILL_CHUNK])
            .expect("prefill part1");
    }
    assert!(
        exec1
            .save_prefix(&st1, &prompt[..mid_cut], SaveKind::Periodic)
            .expect("save mid"),
        "expected mid checkpoint spill"
    );
    for start in (mid_cut..prompt_tokens).step_by(PREFILL_CHUNK) {
        exec1
            .prefill(&mut st1, &prompt[start..start + PREFILL_CHUNK])
            .expect("prefill part2");
    }
    assert!(
        exec1
            .save_prefix(&st1, &prompt[..prompt_tokens], SaveKind::Tip)
            .expect("save tip"),
        "expected tip checkpoint spill"
    );
    exec1.background_drain();
    let save_total_s = t_save_start.elapsed().as_secs_f64();
    let disk_after_primary = dir_bytes(&cache_dir);

    // Reference continuation directly from live Metal GPU state (before restart).
    let fwd1 = exec1.step_mut();
    fwd1.feed(prompt[prompt_tokens - 1])
        .expect("ref pending tok");
    fwd1.prefill_metal_grouped(&tail_q[..tail_q.len() - 1])
        .expect("ref tail prefill");
    let ref_logits = fwd1
        .logits(*tail_q.last().unwrap())
        .expect("ref first logits");
    let mut ref_tokens = vec![argmax_low_id(&ref_logits).0];
    for _ in 1..DECODE_STEPS {
        let l = fwd1
            .logits(*ref_tokens.last().unwrap())
            .expect("ref decode");
        ref_tokens.push(argmax_low_id(&l).0);
    }

    // Phase 2: Forked session sharing [0..mid_cut) (complete frame 0) + divergent suffix.
    let mut fork_prompt = prompt[..mid_cut].to_vec();
    while fork_prompt.len() < prompt_tokens {
        fork_prompt.extend_from_slice(&fork_suffix);
    }
    fork_prompt.truncate(prompt_tokens);
    let mut st_fork = DecodeSession::default();
    let fork_restored = exec1
        .restore_prefix(&mut st_fork, &fork_prompt)
        .expect("fork restore");
    assert_eq!(
        fork_restored, mid_cut,
        "fork must stream-restore shared mid checkpoint"
    );
    for start in (mid_cut..prompt_tokens).step_by(PREFILL_CHUNK) {
        exec1
            .prefill(&mut st_fork, &fork_prompt[start..start + PREFILL_CHUNK])
            .expect("fork prefill");
    }
    assert!(
        exec1
            .save_prefix(&st_fork, &fork_prompt[..prompt_tokens], SaveKind::Tip)
            .expect("save fork tip"),
        "expected fork tip spill"
    );
    exec1.background_drain();
    let disk_after_fork = dir_bytes(&cache_dir);
    let fork_delta_bytes = disk_after_fork.saturating_sub(disk_after_primary);

    // Drop everything to simulate full process restart.
    drop(exec1);

    // Phase 3: Reopen fresh engine, stream-restore directly into Metal rings, verify exact parity.
    let mut query_prompt = prompt.clone();
    query_prompt.extend_from_slice(&tail_q);
    let (mut exec2, _) = open_exec(kv_fmt, fmt_label);
    let (live_before, _) = exec2.step().metal_stats();
    let mut st2 = DecodeSession::default();
    let t_restore = Instant::now();
    let restored = exec2
        .restore_prefix(&mut st2, &query_prompt)
        .expect("streaming restore after restart");
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        restored, prompt_tokens,
        "expected full streaming restore of {prompt_tokens} tokens"
    );
    let (live_after, _) = exec2.step().metal_stats();
    let fwd2 = exec2.step_mut();
    fwd2.feed(prompt[prompt_tokens - 1])
        .expect("restored pending tok");
    fwd2.prefill_metal_grouped(&tail_q[..tail_q.len() - 1])
        .expect("restored tail prefill");
    let got_logits = fwd2
        .logits(*tail_q.last().unwrap())
        .expect("restored first logits");
    let mut max_abs = 0.0f32;
    for (&a, &b) in ref_logits.iter().zip(&got_logits) {
        max_abs = max_abs.max((a - b).abs());
    }
    let mut got_tokens = vec![argmax_low_id(&got_logits).0];
    for _ in 1..DECODE_STEPS {
        let l = fwd2
            .logits(*got_tokens.last().unwrap())
            .expect("restored decode");
        got_tokens.push(argmax_low_id(&l).0);
    }
    let exact_matches = ref_tokens
        .iter()
        .zip(&got_tokens)
        .filter(|(a, b)| a == b)
        .count();
    let snap_bytes = exec2
        .step()
        .armed_snapshot_shape()
        .unwrap()
        .bytes(prompt_tokens - 1)
        .unwrap();
    let restore_mb_s = (snap_bytes as f64 / (1024.0 * 1024.0)) / (restore_ms / 1e3);
    println!(
        "PERSIST_PARITY ctx={target_ctx} fmt={fmt_label} prompt={prompt_tokens} frame_rows={frame_rows} | snap_mib={:.2} disk_primary_mib={:.2} fork_delta_mib={:.2} | restore_ms={restore_ms:.1} ({restore_mb_s:.1} MiB/s) | max_abs={max_abs:.6e} greedy={exact_matches}/{DECODE_STEPS} | metal_live_mib={:.2}->{:.2}",
        snap_bytes as f64 / (1024.0 * 1024.0),
        disk_after_primary as f64 / (1024.0 * 1024.0),
        fork_delta_bytes as f64 / (1024.0 * 1024.0),
        live_before as f64 / (1024.0 * 1024.0),
        live_after as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(
        max_abs, 0.0,
        "streaming NVMe -> Metal GPU restore must match live logits bit-identically"
    );
    assert_eq!(
        got_tokens, ref_tokens,
        "32/32 greedy continuation must match identically after restart"
    );
    assert!(
        fork_delta_bytes < snap_bytes as u64,
        "fork delta ({fork_delta_bytes} B) must be strictly smaller than full snapshot ({snap_bytes} B) via PageChunk dedup"
    );
    drop(exec2);

    // Phase 4: Format isolation (opposite KV format must cleanly miss on the same cache_dir).
    let (mut exec_opp, _) = open_exec(opposite_fmt, opp_label);
    let mut st_opp = DecodeSession::default();
    let opp_restored = exec_opp
        .restore_prefix(&mut st_opp, &query_prompt)
        .expect("opposite format lookup");
    assert_eq!(
        opp_restored, 0,
        "opposite KV format ({opp_label}) must not cross-restore {fmt_label} checkpoints"
    );
    println!("PERSIST_ISOLATION {fmt_label} -> {opp_label}: restored={opp_restored} (clean miss)");
    write_optional_json(&json!({
        "context": target_ctx,
        "kv_format": fmt_label,
        "prompt_tokens": prompt_tokens,
        "frame_rows": frame_rows,
        "snapshot_bytes": snap_bytes,
        "disk_after_primary_bytes": disk_after_primary,
        "disk_after_fork_bytes": disk_after_fork,
        "fork_delta_bytes": fork_delta_bytes,
        "save_phase_s": save_total_s,
        "restore_ms": restore_ms,
        "restore_mib_s": restore_mb_s,
        "max_abs_logit_diff": max_abs,
        "greedy_matches": exact_matches,
        "greedy_total": DECODE_STEPS,
        "opposite_format_restored": opp_restored,
        "metal_live_before_mib": live_before as f64 / (1024.0 * 1024.0),
        "metal_live_after_mib": live_after as f64 / (1024.0 * 1024.0),
    }));
}
