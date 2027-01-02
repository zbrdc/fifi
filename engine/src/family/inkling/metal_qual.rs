//! Inkling 2 Mini Metal qualification harnesses on Apple Silicon.
//!
//! Reuses shared telemetry and reporting helpers from [`crate::family::step::metal_qual`].
//! Every live test is ignored by default and requires local checkpoint files.

use std::path::PathBuf;
use std::time::Instant;

use crate::family::step::metal_qual::{
    argmax_low_id, env_usize, mem_snapshot, pmset_therm_lines, process_rss_vsz_kib,
    summarize_latencies, write_optional_json,
};
use crate::family::teacher_forced::{Run, score_windows};
use serde_json::{Value, json};

fn default_inkling_dir() -> PathBuf {
    if let Ok(path) = std::env::var("KVQ_MODEL").or_else(|_| std::env::var("METAL_INKLING_DIR")) {
        return PathBuf::from(path);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(format!("{home}/fifi/models/inkling2-mini"))
}

/// Real-model Metal baseline and CPU parity test for Inkling 2 Mini
/// (`model-00001-of-00001.safetensors`, BF16 dense and NVFP4/MXFP8 experts).
/// Checks Metal-vs-CPU logits on identical weights and tokens.
/// Runs greedy generation and measures prefill and streaming ITL latency.
/// Records unified-memory and thermal checkpoints.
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

fn inkling_prompts_path() -> PathBuf {
    PathBuf::from(
        std::env::var("METAL_INKLING_PROMPTS_JSON")
            .expect("METAL_INKLING_PROMPTS_JSON must point to tokenized prompts JSON"),
    )
}

/// Multi-prompt CPU parity test for Inkling 2 Mini on Metal.
/// Runs `64`–`128` steps per prompt across factual, code, math, and technical inputs.
/// Uses identical safetensors weights and token sequences.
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

/// Opt-in per-kernel GPU hotspot profiler for Inkling 2 Mini on Metal.
/// Run with `FIFI_METAL_PROFILE=1`.
#[test]
#[ignore = "requires local Inkling 2 Mini checkpoint on Apple Silicon and FIFI_METAL_PROFILE=1"]
fn metal_profile_hotspots_inkling() {
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::TokenStepper;
    use crate::kernels::metal::{metal_profile_dump, metal_profile_reset};

    let decode_steps = env_usize("METAL_PROFILE_DECODE_STEPS", 8);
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

/// Prints deterministic FNV-1a digest and argmax of Inkling 2 Mini logits.
/// Runs 43- and 64-token grouped prefill on the real checkpoint.
/// Compares token-major (`FIFI_METAL_INKLING_GROUPED_MOE=0`) and expert-grouped (`=1`).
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

/// Builds a populated corpus of `target_tokens` tokens from repository text.
/// Plants 3 passkey needles at ~5%, ~50%, and ~90% depths.
/// Appends a query suffix asking for one needle.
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
/// Feeds tokenized repository code across the target context with 3 planted needles.
/// Plants needles at ~5%, ~50%, and ~90% depths.
/// Measures depth-bucketed prefill throughput and short-suffix prefill (`m = 43, 64`).
/// Reports decode ITL (`p50/p95/p99 ms`, `tok/s`), needle retrieval, and `metal_live_mib`.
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
///   `StepDiskTier` (`open_serial_disk_tier_framed_row_major`), checking sparse dirty readback
///   and `PageChunk` object reuse on disk.
/// - Exercises an independent session fork sharing the prefix frames to check content-addressed
///   deduplication.
/// - Drops the engine and reopens `CpuForward` and `StepDiskTier` to simulate restart.
///   Streams the checkpoint from NVMe into Metal GPU rings.
///   Asserts bit-exact first-token logits (`max_abs == 0.0`) and 32/32 greedy tokens.
/// - Checks format isolation (opposite F16 <-> Int8 identity misses cleanly without cross-restore).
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

mod batched_decode_parity {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::EngError;
    use crate::family::inkling::inkling2::{Attention, LayerVisit};
    use crate::family::inkling::metal::{MetalRelativePart, MetalSafetensorsProjection};
    use crate::family::inkling::metal_decode::{
        ExportedVisitConvs, InklingDecodeConfig, VisitConvTails,
    };
    use crate::family::inkling::metal_prefill::MAX_BATCHED_DECODE_M;
    use crate::family::mapped_file::MappedFile;
    use crate::family::step::metal_qual::argmax_low_id;
    use crate::kernels::metal::{RELATIVE_HEAD_DIM, RelativeAttentionShape, RelativeKvFormat};
    use crate::weights::safetensors_shards::SafetensorsShardReader;

    const HIDDEN: usize = 32;
    const GATE_RANK: usize = 8;
    const Q_HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const D_REL: usize = 4;
    const REL_EXTENT: usize = 8;
    const CAPACITY: usize = 8;
    const N_EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const N_PAIRS: usize = 32;
    const VOCAB: usize = 32;
    const Q_CH: usize = Q_HEADS * RELATIVE_HEAD_DIM;
    const KV_CH: usize = KV_HEADS * RELATIVE_HEAD_DIM;
    const REL_LEN: usize = Q_HEADS * D_REL;
    const KV_TAPS: usize = KV_HEADS * 4;

    const VISITS: [LayerVisit; 6] = [
        LayerVisit {
            weight_layer: 0,
            state_slot: 0,
            attention: Attention::Local,
        },
        LayerVisit {
            weight_layer: 1,
            state_slot: 1,
            attention: Attention::Global,
        },
        LayerVisit {
            weight_layer: 2,
            state_slot: 2,
            attention: Attention::Local,
        },
        LayerVisit {
            weight_layer: 1,
            state_slot: 3,
            attention: Attention::Global,
        },
        LayerVisit {
            weight_layer: 2,
            state_slot: 4,
            attention: Attention::Local,
        },
        LayerVisit {
            weight_layer: 3,
            state_slot: 5,
            attention: Attention::Local,
        },
    ];

    fn decode_cfg() -> InklingDecodeConfig<'static> {
        InklingDecodeConfig {
            visits: &VISITS,
            core_start: 1,
            core_end: 3,
            num_passes: 2,
            n_layers_per_attn_res_block: 2,
            hidden: HIDDEN,
            gate_rank: GATE_RANK,
            q_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            d_rel: D_REL,
            rel_extent: REL_EXTENT,
            n_routed_experts: N_EXPERTS,
            top_k: TOP_K,
            vocab: VOCAB,
            rms_norm_eps: 1e-6,
            qk_l2_clip: 10.0,
            rel_l2_clip: 10.0,
            log_floor: 2,
            log_alpha: 0.25,
            mlp_caps: [16.0, 16.0],
            route_scale: 1.0,
            final_logit_softcap: 30.0,
        }
    }

    fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn hash_str(s: &str) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in s.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn det_f32(seed: u64, idx: usize, scale: f32) -> f32 {
        let v = mix64(seed ^ idx as u64) as f64 / (u64::MAX as f64);
        ((v * 2.0 - 1.0) as f32) * scale
    }

    fn f32_to_bf16_le(v: f32) -> [u8; 2] {
        let bits = v.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        ((rounded >> 16) as u16).to_le_bytes()
    }

    fn synthetic_vec(name: &str, len: usize) -> Result<Vec<f32>, EngError> {
        let seed = hash_str(name);
        let is_positive_scale = name.ends_with(".weight")
            && (name.contains("norm") || name == "model.llm.norm.weight")
            || name.ends_with(".scale");
        Ok((0..len)
            .map(|i| {
                if is_positive_scale {
                    1.0 + det_f32(seed, i, 0.15)
                } else if name.contains("rel_logits_proj") {
                    det_f32(seed, i, 0.15)
                } else if name.ends_with(".bias") {
                    det_f32(seed, i, 0.25)
                } else {
                    det_f32(seed, i, 0.2)
                }
            })
            .collect())
    }

    fn synthetic_row(name: &str, row: usize, width: usize) -> Result<Vec<f32>, EngError> {
        let seed = hash_str(name) ^ ((row as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        Ok((0..width).map(|i| det_f32(seed, i, 0.2)).collect())
    }

    fn synthetic_embed(token: u32) -> Vec<f32> {
        let seed = 0x1234_5678_9abc_def0u64 ^ u64::from(token);
        (0..HIDDEN).map(|i| det_f32(seed, i, 0.5)).collect()
    }

    struct TensorBuilder {
        entries: Vec<(String, String, Vec<usize>, usize, usize)>,
        data: Vec<u8>,
    }

    impl TensorBuilder {
        fn new() -> Self {
            Self {
                entries: Vec::new(),
                data: Vec::new(),
            }
        }

        fn push(&mut self, name: String, dtype: &str, shape: Vec<usize>, bytes: &[u8]) {
            let start = self.data.len();
            self.data.extend_from_slice(bytes);
            let end = self.data.len();
            self.entries
                .push((name, dtype.to_owned(), shape, start, end));
        }

        fn push_bf16(&mut self, name: String, rows: usize, cols: usize) {
            let seed = hash_str(&name);
            let scale = (1.0 / (cols as f32).sqrt()).min(0.25);
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for i in 0..(rows * cols) {
                bytes.extend_from_slice(&f32_to_bf16_le(det_f32(seed, i, scale)));
            }
            self.push(name, "BF16", vec![rows, cols], &bytes);
        }

        fn push_f32_shaped(&mut self, name: String, shape: Vec<usize>, vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.push(name, "F32", shape, &bytes);
        }

        fn push_f32(&mut self, name: String, vals: &[f32]) {
            self.push_f32_shaped(name, vec![vals.len()], vals);
        }

        fn push_moe_layer(&mut self, layer: usize, use_nvfp4: bool, nvfp4_scale_dtype: &str) {
            let prefix = format!("model.llm.layers.{layer}.mlp.experts");
            for (suf, rows, cols) in [
                ("w13_weight", N_PAIRS * 2, HIDDEN),
                ("w2_weight", HIDDEN, N_PAIRS),
            ] {
                let name = format!("{prefix}.{suf}");
                let seed = hash_str(&name);
                if use_nvfp4 {
                    let stored_cols = cols / 2;
                    let codes: Vec<u8> = (0..(N_EXPERTS * rows * stored_cols))
                        .map(|i| mix64(seed ^ i as u64) as u8)
                        .collect();
                    let scales: Vec<u8> = (0..(N_EXPERTS * rows * (cols / 16)))
                        .map(|i| 0x28 + (mix64(seed ^ (i as u64 + 999)) as u8 % 28))
                        .collect();
                    self.push(
                        name.clone(),
                        "U8",
                        vec![N_EXPERTS, rows, stored_cols],
                        &codes,
                    );
                    self.push(
                        format!("{name}_scale"),
                        nvfp4_scale_dtype,
                        vec![N_EXPERTS, rows, cols / 16],
                        &scales,
                    );
                } else {
                    let codes: Vec<u8> = (0..(N_EXPERTS * rows * cols))
                        .map(|i| {
                            let h = mix64(seed ^ i as u64) as u8;
                            let mag = 0x20 + (h % 0x20);
                            if (h & 0x40) != 0 { mag | 0x80 } else { mag }
                        })
                        .collect();
                    let scales: Vec<u8> = (0..(N_EXPERTS * rows * (cols / 32)))
                        .map(|i| 125 + (mix64(seed ^ (i as u64 + 777)) as u8 % 3))
                        .collect();
                    self.push(name.clone(), "F8_E4M3", vec![N_EXPERTS, rows, cols], &codes);
                    self.push(
                        format!("{name}_scale"),
                        "U8",
                        vec![N_EXPERTS, rows, cols / 32],
                        &scales,
                    );
                }
            }
        }

        fn finish_file(self) -> Vec<u8> {
            let mut header_map = serde_json::Map::new();
            for (name, dtype, shape, start, end) in self.entries {
                header_map.insert(
                    name,
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
            let mut header = serde_json::to_vec(&serde_json::Value::Object(header_map))
                .expect("serialize synthetic header");
            let pad = (16 - ((8 + header.len()) % 16)) % 16;
            header.resize(header.len() + pad, b' ');
            let mut file = Vec::with_capacity(8 + header.len() + self.data.len());
            file.extend_from_slice(&(header.len() as u64).to_le_bytes());
            file.extend_from_slice(&header);
            file.extend_from_slice(&self.data);
            file
        }
    }

    struct SyntheticFixture {
        dir: PathBuf,
        meta: SafetensorsShardReader,
        proj: MetalSafetensorsProjection,
        _mapped: MappedFile,
    }

    impl Drop for SyntheticFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    impl SyntheticFixture {
        fn new(global_fmt: RelativeKvFormat) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let mut b = TensorBuilder::new();
            for p in 0..4usize {
                let layer = format!("model.llm.layers.{p}");
                let attn = format!("{layer}.attn");
                for (suf, r, c) in [
                    ("wq_du.weight", Q_CH, HIDDEN),
                    ("wk_dv.weight", KV_CH, HIDDEN),
                    ("wv_dv.weight", KV_CH, HIDDEN),
                    ("wr_du.weight", REL_LEN, HIDDEN),
                    ("attn_sink_proj.weight", Q_HEADS, HIDDEN),
                    ("gate_attn.weight", Q_CH, HIDDEN),
                    ("wo_ud.weight", HIDDEN, Q_CH),
                ] {
                    b.push_bf16(format!("{attn}.{suf}"), r, c);
                }
                if p == 1 {
                    b.push_bf16(format!("{attn}.k_sconv.weight_proj"), KV_TAPS, HIDDEN);
                    b.push_bf16(format!("{attn}.v_sconv.weight_proj"), KV_TAPS, HIDDEN);
                }
                if p == 1 || p == 2 {
                    for tag in ["attn", "k", "v", "mlp"] {
                        let ctrl = format!("{layer}.controllers.{tag}");
                        b.push_bf16(format!("{ctrl}.down_weight"), GATE_RANK, 2 * HIDDEN);
                        b.push_bf16(format!("{ctrl}.gain_weight"), HIDDEN, GATE_RANK);
                        b.push_bf16(format!("{ctrl}.forget_weight"), HIDDEN, GATE_RANK);
                    }
                }
                b.push_bf16(format!("{layer}.mlp.gate.weight"), N_EXPERTS, HIDDEN);
                b.push_moe_layer(p, p == 0, "U8");
            }
            b.push_bf16("model.llm.unembed.weight".to_owned(), VOCAB, HIDDEN);
            for suf in ["w13_weight", "w2_weight"] {
                let name = format!("model.llm.layers.0.mlp.experts.{suf}");
                b.push_f32(format!("{name}_outer_scale_denominator"), &[16.0]);
                b.push_f32(format!("{name}_amax"), &[4.0, 5.0, 6.0, 7.0]);
            }
            let bytes = b.finish_file();

            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("fifi-inkling-batched-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let shard = dir.join("model.safetensors");
            std::fs::write(&shard, &bytes).expect("write synthetic shard");
            let meta = SafetensorsShardReader::open(&shard).expect("open shard meta");
            let mapped = MappedFile::open(&shard, bytes.len() as u64).expect("map shard");
            let proj = MetalSafetensorsProjection::open(mapped.as_ref()).expect("open metal proj");
            let shapes: Vec<RelativeAttentionShape> = VISITS
                .iter()
                .map(|v| RelativeAttentionShape {
                    query_heads: Q_HEADS,
                    kv_heads: KV_HEADS,
                    relative_dims: D_REL,
                    relative_extent: REL_EXTENT,
                    capacity: CAPACITY,
                    format: if v.attention == Attention::Global {
                        global_fmt
                    } else {
                        RelativeKvFormat::F16
                    },
                })
                .collect();
            proj.init_relative_rings(&shapes).expect("init rings");
            Self {
                dir,
                meta,
                proj,
                _mapped: mapped,
            }
        }

        fn empty_tails() -> Vec<[Vec<Vec<f32>>; 4]> {
            (0..VISITS.len())
                .map(|_| [Vec::new(), Vec::new(), Vec::new(), Vec::new()])
                .collect()
        }

        fn tail_refs(owned: &[[Vec<Vec<f32>>; 4]]) -> Vec<VisitConvTails<'_>> {
            owned
                .iter()
                .map(|t| VisitConvTails {
                    k: &t[0],
                    v: &t[1],
                    attn: &t[2],
                    mlp: &t[3],
                })
                .collect()
        }

        fn clone_part(&self, src: &MetalRelativePart, keep_conv_synced: bool) -> MetalRelativePart {
            let mut dst = self
                .proj
                .allocate_matching_relative_part(HIDDEN)
                .expect("alloc cloned part");
            for (d_ring, s_ring) in dst.rings.iter().zip(src.rings.iter()) {
                let k = s_ring
                    .k_cache
                    .read(0, s_ring.k_cache.bytes())
                    .expect("read k ring");
                let v = s_ring
                    .v_cache
                    .read(0, s_ring.v_cache.bytes())
                    .expect("read v ring");
                d_ring.k_cache.write(0, &k).expect("write k ring");
                d_ring.v_cache.write(0, &v).expect("write v ring");
            }
            if keep_conv_synced {
                for (d_c, s_c) in dst.convs.iter().zip(src.convs.iter()) {
                    for (db, sb) in [
                        (&d_c.k_hist, &s_c.k_hist),
                        (&d_c.v_hist, &s_c.v_hist),
                        (&d_c.attn_hist, &s_c.attn_hist),
                        (&d_c.mlp_hist, &s_c.mlp_hist),
                    ] {
                        let raw = sb.read(0, sb.bytes()).expect("read conv");
                        db.write(0, &raw).expect("write conv");
                    }
                }
                dst.conv_synced = src.conv_synced;
            }
            dst
        }
    }

    fn verify_format_parity(global_fmt: RelativeKvFormat) {
        let fx = SyntheticFixture::new(global_fmt);
        let cfg = decode_cfg();
        let file_bytes = fx._mapped.as_ref();
        let prefix_lens = [0usize, 2usize, 5usize];
        let step_tokens: [[u32; 3]; 4] = [[1, 7, 13], [2, 8, 14], [3, 9, 15], [4, 10, 16]];

        let mut solo_parts: Vec<MetalRelativePart> = (0..3)
            .map(|_| {
                fx.proj
                    .allocate_matching_relative_part(HIDDEN)
                    .expect("alloc solo part")
            })
            .collect();
        let mut exported_tails: Vec<ExportedVisitConvs> = Vec::with_capacity(3);
        let empty = SyntheticFixture::empty_tails();
        let empty_refs = SyntheticFixture::tail_refs(&empty);

        for (s, &plen) in prefix_lens.iter().enumerate() {
            fx.proj
                .swap_relative_part(&mut solo_parts[s])
                .expect("swap in solo");
            for pos in 0..plen {
                let emb = synthetic_embed((s as u32) * 5 + pos as u32);
                let _ = fx
                    .proj
                    .decode_token_resident(
                        &fx.meta,
                        file_bytes,
                        &cfg,
                        pos,
                        &emb,
                        &empty_refs,
                        "model.llm.unembed.weight",
                        synthetic_vec,
                        synthetic_row,
                    )
                    .expect("solo warmup ok")
                    .expect("solo warmup ran");
            }
            let tails = fx
                .proj
                .export_resident_decode_convs(plen)
                .expect("export convs")
                .unwrap_or_else(SyntheticFixture::empty_tails);
            exported_tails.push(tails);
            fx.proj
                .swap_relative_part(&mut solo_parts[s])
                .expect("swap out solo");
        }

        // Session 1 (prefix_len=2) tests non-empty host-tail sync (`conv_synced == false`) on step 0;
        // sessions 0 and 2 start with GPU convs already synced.
        let mut batched_parts: Vec<MetalRelativePart> = (0..3)
            .map(|s| fx.clone_part(&solo_parts[s], s != 1))
            .collect();
        let mut positions = prefix_lens.to_vec();
        let mut max_abs_all = 0.0f32;

        for (step, toks) in step_tokens.iter().enumerate() {
            let mut solo_logits = Vec::with_capacity(3);
            for (s, &tok) in toks.iter().enumerate() {
                fx.proj
                    .swap_relative_part(&mut solo_parts[s])
                    .expect("swap in solo step");
                let emb = synthetic_embed(tok);
                let out = fx
                    .proj
                    .decode_token_resident(
                        &fx.meta,
                        file_bytes,
                        &cfg,
                        positions[s],
                        &emb,
                        &empty_refs,
                        "model.llm.unembed.weight",
                        synthetic_vec,
                        synthetic_row,
                    )
                    .expect("solo step ok")
                    .expect("solo step ran");
                solo_logits.push(out);
                fx.proj
                    .swap_relative_part(&mut solo_parts[s])
                    .expect("swap out solo step");
            }

            let embeds: Vec<Vec<f32>> = toks.iter().map(|&t| synthetic_embed(t)).collect();
            let tail_opts: Vec<Option<Vec<VisitConvTails<'_>>>> = (0..3)
                .map(|s| {
                    (step == 0 && !batched_parts[s].conv_synced)
                        .then(|| SyntheticFixture::tail_refs(&exported_tails[s]))
                })
                .collect();
            let mut refs: Vec<&mut MetalRelativePart> = batched_parts.iter_mut().collect();
            let batched_logits = fx
                .proj
                .decode_parts_resident(
                    &fx.meta,
                    file_bytes,
                    &cfg,
                    &mut refs,
                    &positions,
                    &embeds,
                    &tail_opts,
                    "model.llm.unembed.weight",
                    synthetic_vec,
                    synthetic_row,
                )
                .expect("batched step ok")
                .expect("batched step ran");
            assert_eq!(batched_logits.len(), 3);
            for s in 0..3 {
                let (solo_id, _) = argmax_low_id(&solo_logits[s]);
                let (batched_id, _) = argmax_low_id(&batched_logits[s]);
                let diff = solo_logits[s]
                    .iter()
                    .zip(&batched_logits[s])
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                max_abs_all = max_abs_all.max(diff);
                assert_eq!(
                    batched_id, solo_id,
                    "fmt={global_fmt:?} step={step} sess={s} pos={} argmax mismatch (diff={diff:.6e})",
                    positions[s]
                );
                assert!(
                    diff <= 1e-3,
                    "fmt={global_fmt:?} step={step} sess={s} pos={} max_abs={diff:.6e} > 1e-3",
                    positions[s]
                );
            }
            for p in &mut positions {
                *p += 1;
            }
        }
        println!(
            "INKLING_METAL_BATCHED_PARITY fmt={global_fmt:?} steps=4 sessions=3 max_abs={max_abs_all:.6e}"
        );
    }

    #[test]
    fn inkling_metal_batched_decode_matches_solo_f16_and_int8() {
        verify_format_parity(RelativeKvFormat::F16);
        verify_format_parity(RelativeKvFormat::Int8);
    }

    #[test]
    fn inkling_metal_batched_decode_refuses_invalid_inputs_without_mutation() {
        let fx = SyntheticFixture::new(RelativeKvFormat::F16);
        let cfg = decode_cfg();
        let file_bytes = fx._mapped.as_ref();
        let mut p0 = fx.proj.allocate_matching_relative_part(HIDDEN).expect("p0");
        let sentinel = vec![0x5au8; p0.rings[0].k_cache.bytes()];
        p0.rings[0]
            .k_cache
            .write(0, &sentinel)
            .expect("write sentinel");
        let mut extra: Vec<MetalRelativePart> = (0..MAX_BATCHED_DECODE_M)
            .map(|_| {
                fx.proj
                    .allocate_matching_relative_part(HIDDEN)
                    .expect("extra part")
            })
            .collect();
        let emb = vec![synthetic_embed(1); 2];
        let none_tails = vec![None, None];
        let empty = SyntheticFixture::empty_tails();
        let make_tails = |n: usize| {
            (0..n)
                .map(|_| Some(SyntheticFixture::tail_refs(&empty)))
                .collect::<Vec<_>>()
        };

        // Fewer than two parts.
        assert!(
            fx.proj
                .decode_parts_resident(
                    &fx.meta,
                    file_bytes,
                    &cfg,
                    &mut [&mut p0],
                    &[0],
                    &emb[..1],
                    &make_tails(1),
                    "model.llm.unembed.weight",
                    synthetic_vec,
                    synthetic_row,
                )
                .is_err()
        );
        // More than MAX_BATCHED_DECODE_M parts.
        {
            let mut too_many: Vec<&mut MetalRelativePart> =
                std::iter::once(&mut p0).chain(extra.iter_mut()).collect();
            let pos_many = vec![0usize; too_many.len()];
            let emb_many = vec![synthetic_embed(1); too_many.len()];
            let tails_many = make_tails(too_many.len());
            assert!(
                fx.proj
                    .decode_parts_resident(
                        &fx.meta,
                        file_bytes,
                        &cfg,
                        &mut too_many,
                        &pos_many,
                        &emb_many,
                        &tails_many,
                        "model.llm.unembed.weight",
                        synthetic_vec,
                        synthetic_row,
                    )
                    .is_err()
            );
        }
        // Mismatched lengths.
        assert!(
            fx.proj
                .decode_parts_resident(
                    &fx.meta,
                    file_bytes,
                    &cfg,
                    &mut [&mut p0, &mut extra[0]],
                    &[0],
                    &emb,
                    &make_tails(2),
                    "model.llm.unembed.weight",
                    synthetic_vec,
                    synthetic_row,
                )
                .is_err()
        );
        // Missing host conv tails when conv_synced is false.
        assert!(
            fx.proj
                .decode_parts_resident(
                    &fx.meta,
                    file_bytes,
                    &cfg,
                    &mut [&mut p0, &mut extra[0]],
                    &[0, 0],
                    &emb,
                    &none_tails,
                    "model.llm.unembed.weight",
                    synthetic_vec,
                    synthetic_row,
                )
                .is_err()
        );
        // Wrong visit count on second part leaves valid part intact.
        let bad_shape = RelativeAttentionShape {
            query_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            relative_dims: D_REL,
            relative_extent: REL_EXTENT,
            capacity: CAPACITY,
            format: RelativeKvFormat::F16,
        };
        let mut wrong = fx
            .proj
            .allocate_relative_part(&[bad_shape], HIDDEN, KV_CH)
            .expect("wrong visit count part");
        assert!(
            fx.proj
                .decode_parts_resident(
                    &fx.meta,
                    file_bytes,
                    &cfg,
                    &mut [&mut p0, &mut wrong],
                    &[0, 0],
                    &emb,
                    &make_tails(2),
                    "model.llm.unembed.weight",
                    synthetic_vec,
                    synthetic_row,
                )
                .is_err()
        );
        assert_eq!(
            p0.rings[0]
                .k_cache
                .read(0, sentinel.len())
                .expect("read sentinel"),
            sentinel
        );
        assert!(!p0.conv_synced);
    }

    struct SyntheticCheckpoint {
        dir: PathBuf,
    }

    impl Drop for SyntheticCheckpoint {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    impl SyntheticCheckpoint {
        fn new(poison_embed: bool) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let mut b = TensorBuilder::new();
            // All BF16 / U8 / F8_E4M3 tensors first so F32 tensors stay aligned with zero gaps.
            for name in ["model.llm.embed.weight", "model.llm.unembed.weight"] {
                if poison_embed && name == "model.llm.embed.weight" {
                    let nan_bytes = 0x7fc0u16.to_le_bytes();
                    let mut raw = Vec::with_capacity(VOCAB * HIDDEN * 2);
                    for _ in 0..(VOCAB * HIDDEN) {
                        raw.extend_from_slice(&nan_bytes);
                    }
                    b.push(name.to_owned(), "BF16", vec![VOCAB, HIDDEN], &raw);
                } else {
                    b.push_bf16(name.to_owned(), VOCAB, HIDDEN);
                }
            }
            for name in ["model.llm.embed_norm.weight", "model.llm.norm.weight"] {
                let mut raw = Vec::with_capacity(HIDDEN * 2);
                for _ in 0..HIDDEN {
                    raw.extend_from_slice(&f32_to_bf16_le(1.0));
                }
                b.push(name.to_owned(), "BF16", vec![HIDDEN], &raw);
            }
            for p in 0..4usize {
                let local = p == 0 || p == 2;
                let layer = format!("model.llm.layers.{p}");
                let attn = format!("{layer}.attn");
                for (suf, r, c) in [
                    ("wq_du.weight", Q_CH, HIDDEN),
                    ("wk_dv.weight", KV_CH, HIDDEN),
                    ("wv_dv.weight", KV_CH, HIDDEN),
                    ("wr_du.weight", REL_LEN, HIDDEN),
                    ("attn_sink_proj.weight", Q_HEADS, HIDDEN),
                    ("gate_attn.weight", Q_CH, HIDDEN),
                    ("wo_ud.weight", HIDDEN, Q_CH),
                ] {
                    b.push_bf16(format!("{attn}.{suf}"), r, c);
                }
                if !local {
                    b.push_bf16(format!("{attn}.k_sconv.weight_proj"), KV_TAPS, HIDDEN);
                    b.push_bf16(format!("{attn}.v_sconv.weight_proj"), KV_TAPS, HIDDEN);
                }
                if p == 1 || p == 2 {
                    for tag in ["attn", "k", "v", "mlp"] {
                        let ctrl = format!("{layer}.controllers.{tag}");
                        b.push_bf16(format!("{ctrl}.down_weight"), GATE_RANK, 2 * HIDDEN);
                        b.push_bf16(format!("{ctrl}.gain_weight"), HIDDEN, GATE_RANK);
                        b.push_bf16(format!("{ctrl}.forget_weight"), HIDDEN, GATE_RANK);
                    }
                }
                b.push_bf16(format!("{layer}.mlp.gate.weight"), N_EXPERTS, HIDDEN);
                b.push_moe_layer(p, p == 0, "F8_E4M3");
            }
            // Append all 4-byte-aligned F32 tensors after the 16-byte-aligned BF16/quantized blocks.
            for kind in ["cross_pass_queries", "cross_pass_kv_queries"] {
                let name = format!("model.llm.middle_cycle_{kind}");
                let vals = synthetic_vec(&name, 4 * HIDDEN).expect("ctrl q");
                b.push_f32_shaped(name, vec![4, HIDDEN], &vals);
            }
            let out_q = "model.llm.attn_res.output_query".to_owned();
            let out_q_vals = synthetic_vec(&out_q, HIDDEN).expect("out q");
            b.push_f32(out_q, &out_q_vals);
            for p in 0..4usize {
                let local = p == 0 || p == 2;
                let layer = format!("model.llm.layers.{p}");
                let attn = format!("{layer}.attn");
                let ks_suf = if local { "weight" } else { "static_w" };
                for (name, len) in [
                    (format!("{layer}.mlp.gate.bias"), N_EXPERTS),
                    (format!("{attn}.q_l2_clip.scale"), Q_CH),
                    (format!("{attn}.rel_l2_clip.scale"), REL_LEN),
                    (format!("{attn}.k_sconv.{ks_suf}"), 4 * KV_CH),
                    (format!("{attn}.v_sconv.{ks_suf}"), 4 * KV_CH),
                    (format!("{layer}.attn_sconv.weight"), 4 * HIDDEN),
                    (format!("{layer}.mlp_sconv.weight"), 4 * HIDDEN),
                    (format!("model.llm.attn_res.mlp_queries.{p}"), HIDDEN),
                    (format!("{layer}.mlp_norm.weight"), HIDDEN),
                ] {
                    let vals = synthetic_vec(&name, len).expect("vec");
                    b.push_f32(name, &vals);
                }
                let tbl_name = format!("{attn}.rel_logits_proj.proj");
                let tbl = synthetic_vec(&tbl_name, D_REL * REL_EXTENT).expect("rel tbl");
                b.push_f32_shaped(tbl_name, vec![D_REL, REL_EXTENT], &tbl);
                if local {
                    let nm = format!("{layer}.attn_norm.weight");
                    let vals = synthetic_vec(&nm, HIDDEN).expect("norm");
                    b.push_f32(nm, &vals);
                } else {
                    for an in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                        let nm = format!("{layer}.{an}.weight");
                        let vals = synthetic_vec(&nm, HIDDEN).expect("norm");
                        b.push_f32(nm, &vals);
                    }
                }
                if let Some(qidx) = p.checked_sub(1) {
                    let rows = if local { 1 } else { 3 };
                    let nm = format!("model.llm.attn_res.attn_queries.{qidx}");
                    let vals = synthetic_vec(&nm, rows * HIDDEN).expect("attn q");
                    b.push_f32_shaped(nm, vec![rows, HIDDEN], &vals);
                }
            }
            for suf in ["w13_weight", "w2_weight"] {
                let name = format!("model.llm.layers.0.mlp.experts.{suf}");
                b.push_f32(format!("{name}_outer_scale_denominator"), &[16.0]);
                b.push_f32(format!("{name}_amax"), &[4.0, 5.0, 6.0, 7.0]);
            }
            let payload_len = b.data.len() as u64;
            let mut weight_map = serde_json::Map::new();
            for (name, _, _, _, _) in &b.entries {
                weight_map.insert(name.clone(), serde_json::json!("model.safetensors"));
            }
            let bytes = b.finish_file();
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("fifi-inkling-ckpt-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create ckpt dir");
            std::fs::write(dir.join("model.safetensors"), &bytes).expect("write shard");
            let index = serde_json::json!({
                "metadata": { "total_size": payload_len },
                "weight_map": weight_map,
            });
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                serde_json::to_vec(&index).expect("index json"),
            )
            .expect("write index");
            let config_str = format!(
                r#"{{
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "eos_token_id": 0,
  "quantization_config": {{ "quant_method": "modelopt", "quant_algo": "NVFP4" }},
  "text_config": {{
    "model_type": "inkling2_loop_text",
    "model_max_length": 4096,
    "hidden_size": {HIDDEN},
    "num_hidden_layers": 4,
    "vocab_size": {VOCAB},
    "unpadded_vocab_size": {VOCAB},
    "num_attention_heads": {Q_HEADS},
    "num_key_value_heads": {KV_HEADS},
    "head_dim": {RELATIVE_HEAD_DIM},
    "swa_num_attention_heads": {Q_HEADS},
    "swa_num_key_value_heads": {KV_HEADS},
    "swa_head_dim": {RELATIVE_HEAD_DIM},
    "sliding_window_size": {CAPACITY},
    "local_layer_ids": [0, 2],
    "n_layers_per_attn_res_block": 1,
    "n_routed_experts": {N_EXPERTS},
    "num_experts_per_tok": {TOP_K},
    "n_shared_experts": 0,
    "intermediate_size": {N_PAIRS},
    "loop_config": {{
      "core_start": 1,
      "core_end": 3,
      "num_passes": 2,
      "gate_rank": {GATE_RANK},
      "is_varloop": false
    }},
    "d_rel": {D_REL},
    "rel_extent": {REL_EXTENT},
    "sconv_kernel_size": 4,
    "rms_norm_eps": 1e-6,
    "qk_l2_clip_threshold": 1.0,
    "rel_l2_clip_threshold": 1.0,
    "log_scaling_n_floor": 16,
    "log_scaling_alpha": 0.1,
    "final_logit_softcapping": 30.0,
    "mlp_gate_softcap": 10.0,
    "mlp_up_softcap": 10.0,
    "route_scale": 1.0,
    "q_bias": false,
    "o_bias": false,
    "attn_res_normalize_values": true,
    "use_value_norm_no_gamma": true,
    "use_gate_bias": true
  }}
}}"#
            );
            std::fs::write(dir.join("config.json"), config_str.as_bytes()).expect("write config");
            Self { dir }
        }
    }

    fn test_tokenizer(vocab: usize) -> crate::tokenizer::Tokenizer {
        let entries: Vec<String> = (0..vocab).map(|id| format!("\"t{id}\":{id}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
            entries.join(",")
        );
        crate::tokenizer::Tokenizer::from_bytes(json.as_bytes()).expect("synthetic tokenizer")
    }

    #[test]
    fn inkling_metal_serial_part_host_decode_window_matches_solo() {
        use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
        use crate::family::inkling::inkling2::CpuForward;
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::pooled_sessions::PartHost;
        use crate::family::session::TokenStepper;
        use crate::family::step::metal_pooled::{SerialPartHost, open_serial_pooled_sessions};
        use crate::tokenizer::IncrementalDecoder;
        use std::sync::Arc;

        let ckpt = SyntheticCheckpoint::new(false);
        let tok = test_tokenizer(VOCAB);
        let prompts: [Vec<u32>; 3] = [vec![1], vec![2, 3, 4], vec![5, 6, 7, 8, 9, 10]];
        let ctx = 3 * crate::family::cell_pool::INITIAL_CELLS;

        let mut solo_toks = Vec::with_capacity(3);
        for prompt in &prompts {
            let mut solo = CpuForward::open_synthetic(&ckpt.dir, ctx).expect("open solo");
            solo.enable_metal_with_global_kv_format(RelativeKvFormat::F16)
                .expect("enable solo metal");
            for &t in &prompt[..prompt.len() - 1] {
                TokenStepper::feed(&mut solo, t).expect("solo feed");
            }
            let mut next = *prompt.last().unwrap();
            let mut emitted = Vec::with_capacity(4);
            for _ in 0..4 {
                let logits = TokenStepper::logits(&mut solo, next).expect("solo logits");
                next = argmax_low_id(&logits).0;
                emitted.push(next);
            }
            solo_toks.push(emitted);
        }
        let expected_steps: Vec<[u32; 3]> = (0..4)
            .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
            .collect();

        for batched in [false, true] {
            let mut fwd = CpuForward::open_synthetic(&ckpt.dir, ctx).expect("open pooled");
            fwd.enable_metal_with_global_kv_format(RelativeKvFormat::F16)
                .expect("enable pooled metal");
            let ledger = ResourceLedger::from_current_mac(Some(1 << 30), 0, None, false, 0, 0)
                .expect("mac ledger");
            let serial = SerialDecode::new(fwd, vec![], VOCAB, ctx)
                .with_resource_ledger(Arc::clone(&ledger));
            let host = SerialPartHost::new(serial, vec![], VOCAB, 1 << 30, ledger)
                .with_batched_window(batched);
            assert_eq!(host.batched(), batched);
            let (mut pooled, mut s0) =
                open_serial_pooled_sessions(host, 3, true).expect("open serial pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &want)) in out.into_iter().zip(expected_row).enumerate() {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![want],
                        "inkling_serial_pooled batched={batched} step={step_i} row={row_idx}"
                    );
                }
            }
        }
        println!("INKLING_METAL_POOLED_E2E steps=4 sessions=3 batched_and_serial=exact");
    }

    #[test]
    fn inkling_metal_serial_part_nan_embed_poisons_failed_part() {
        const CHILD: &str = "family::inkling::metal_qual::batched_decode_parity::inkling_metal_serial_part_nan_embed_poisons_failed_part";
        use crate::family::inkling::inkling2::CpuForward;
        use crate::family::step::metal_pooled::SerialPartStepper;

        // Exercise both the default batched path and (in a child process with resident decode
        // disabled) the Ok(None) serial fallback loop in pooled.rs.
        let ckpt = SyntheticCheckpoint::new(true);
        let mut fwd = CpuForward::open_synthetic(&ckpt.dir, 16).expect("open poisoned ckpt");
        fwd.enable_metal_with_global_kv_format(RelativeKvFormat::F16)
            .expect("enable metal");
        let mut p0 = SerialPartStepper::new_part(&mut fwd, 16).expect("p0");
        let mut p1 = SerialPartStepper::new_part(&mut fwd, 16).expect("p1");
        let err = SerialPartStepper::step_parts_logits(&mut fwd, &mut [&mut p0, &mut p1], &[1, 2])
            .expect_err("NaN embed must fail closed");
        let is_fallback_child = std::env::var_os("INKLING_POISON_FALLBACK_CHILD").is_some();
        if !is_fallback_child {
            assert!(
                matches!(
                    err,
                    EngError::Backend {
                        operation: "inkling_metal_batched_decode",
                        ..
                    } | EngError::Checkpoint(_)
                ),
                "expected batched backend/checkpoint error, got {err:?}"
            );
        } else {
            assert!(
                !matches!(err, EngError::BadRequest(_)),
                "expected non-BadRequest fallback error, got {err:?}"
            );
        }
        let err2 = SerialPartStepper::step_parts_logits(&mut fwd, &mut [&mut p0, &mut p1], &[1, 2])
            .expect_err("poisoned part must refuse reuse");
        assert!(
            matches!(err2, EngError::BadRequest(ref msg) if msg.contains("failed")),
            "expected failed-part refusal, got {err2:?}"
        );
        if !is_fallback_child {
            let exe = std::env::current_exe().expect("test binary");
            let out = std::process::Command::new(exe)
                .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                .env("INKLING_POISON_FALLBACK_CHILD", "1")
                .env("FIFI_METAL_INKLING_RESIDENT_DECODE", "0")
                .output()
                .expect("spawn Ok(None) fallback child");
            assert!(
                out.status.success(),
                "Ok(None) fallback poisoning child failed:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
