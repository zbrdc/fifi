//! Real-checkpoint `Qwen3.8-Flash-Next` GGUF paired F32 vs Int8G32 QSA index qualification harness:
//! 1. `real_flash_next_context_admission_and_allocation_ladder`: 4K..256K planning
//!    (`FlashLoadPlan`), real GPU `StatePlan` allocation, exact saved VRAM, and real 48-layer
//!    `ArenaStatePlan` snapshot round-trip + cross-format `Int8G32 -> F32` refusal. 2.
//!    `real_flash_next_gguf_paired_ab_run`: full 48-layer `Qwen3.8-Flash-Next-UD-IQ3_XXS` GGUF
//!    paired A/B runner with per-layer QSA block-selection & score taps. The runner has a full
//!    248,320-vocab teacher-forced logit dump, greedy retrieval output, and CPU/RSS/VRAM/sync
//!    telemetry. The runner also covers in-place snapshot restore, cross-format refusal,
//!    and cancellation/reset safety.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use super::super::{
    driver::TokenFeeds,
    staged_moe::{GgufMoeOwner, GgufStep},
    state::{FlashGeometry, QsaCacheStorage, StatePlan},
    step::FlashStep,
    step_plan::Slot,
};
use crate::{
    EngError,
    family::{
        mem::Facts,
        qwen::flash_next::{
            host_plan::{HOST_LABELS, HostMemory},
            load::gguf::{
                GgufModel, plan::Card, staged_trunk::GgufTrunk, token_feed::GgufTokenFeeds,
            },
            moe::context_budget::KvFormat,
            step::GgufDecodePrecision,
        },
        step::layout::{POISON_BYTE, QsaIndexFormat},
    },
    kernels::cuda::{CudaContext, DeviceRange, resident::step_params::StepParams},
};

#[derive(serde::Serialize)]
struct TapRecord {
    position: usize,
    layer: usize,
    completed_blocks: usize,
    budget_blocks: usize,
    chosen: Vec<i32>,
    scores: Vec<f32>,
}

struct TapState {
    positions: BTreeSet<usize>,
    records: Vec<TapRecord>,
}

thread_local! {
    static QSA_TAP: RefCell<Option<TapState>> = const { RefCell::new(None) };
}

fn arm_tap(positions: impl IntoIterator<Item = usize>) {
    QSA_TAP.with(|cell| {
        *cell.borrow_mut() = Some(TapState {
            positions: positions.into_iter().collect(),
            records: Vec::new(),
        });
    });
}

fn take_tap() -> Vec<TapRecord> {
    QSA_TAP.with(|cell| {
        cell.borrow_mut()
            .take()
            .map_or_else(Vec::new, |s| s.records)
    })
}

#[expect(clippy::too_many_arguments)]
pub(in super::super) fn maybe_tap(
    step: &FlashStep<'_>,
    layer: usize,
    pos: usize,
    m: usize,
    completed_blocks: usize,
    budget_blocks: usize,
    scores: DeviceRange<'_>,
    chosen: DeviceRange<'_>,
) -> Result<(), EngError> {
    let want = QSA_TAP.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|s| m == 1 && s.positions.contains(&pos))
    });
    if !want || completed_blocks == 0 {
        return Ok(());
    }
    let scores_vec = step.read_f32(scores, completed_blocks)?;
    let chosen_n = completed_blocks.min(budget_blocks);
    let mut chosen_raw = vec![0u8; chosen_n * 4];
    chosen
        .buffer()
        .read_at(&step.stream, chosen.offset(), &mut chosen_raw)?;
    let chosen_vec: Vec<i32> = chosen_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    QSA_TAP.with(|cell| {
        if let Some(state) = cell.borrow_mut().as_mut() {
            state.records.push(TapRecord {
                position: pos,
                layer,
                completed_blocks,
                budget_blocks,
                chosen: chosen_vec,
                scores: scores_vec,
            });
        }
    });
    Ok(())
}

fn host_rss_bytes() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    statm
        .split_whitespace()
        .nth(1)
        .and_then(|p| p.parse::<u64>().ok())
        .unwrap_or(0)
        * 4096
}

fn process_cpu_seconds() -> f64 {
    // /proc/self/stat fields 14 (utime) and 15 (stime) in clock ticks (100 Hz on Linux).
    let text = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let Some(after_comm) = text.rsplit_once(')').map(|(_, r)| r) else {
        return 0.0;
    };
    let mut fields = after_comm.split_whitespace();
    let utime: u64 = fields.nth(11).and_then(|s| s.parse().ok()).unwrap_or(0);
    let stime: u64 = fields.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    (utime + stime) as f64 / 100.0
}

fn greedy(values: &[f32]) -> (usize, f32, f32) {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    (best, best_v, second_v)
}

/// Appends one position's logits to the optional dump and records the position.
fn dump_logits(
    out: &mut Option<std::io::BufWriter<std::fs::File>>,
    dumped: &mut Vec<usize>,
    position: usize,
    logits: &[f32],
) {
    if let Some(out) = out.as_mut() {
        for value in logits {
            out.write_all(&value.to_le_bytes()).expect("write logit");
        }
        dumped.push(position);
    }
}

fn logsumexp(values: &[f32]) -> f64 {
    let m = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = values.iter().map(|&v| ((v as f64) - m).exp()).sum();
    m + s.ln()
}

fn top_k_entries(values: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
    let nth = k.min(pairs.len().saturating_sub(1));
    pairs.select_nth_unstable_by(nth, |a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs
}

#[derive(serde::Deserialize)]
struct Workload {
    name: String,
    context: usize,
    prompt_ids: Vec<u32>,
    #[serde(default)]
    teacher_forced_ids: Vec<u32>,
    #[serde(default)]
    greedy_steps: usize,
    #[serde(default)]
    tap_positions: Vec<usize>,
    #[serde(default)]
    dump_logit_positions: Vec<usize>,
    #[serde(default)]
    verify_snapshot_and_cancel: bool,
}

#[test]
#[ignore = "requires pinned Qwen3.8-Flash-Next GGUF and RTX 3090"]
fn real_flash_next_context_admission_and_allocation_ladder() {
    let path = std::env::var_os("FIFI_FLASH_GGUF").expect("FIFI_FLASH_GGUF");
    let model = GgufModel::open(Path::new(&path))
        .expect("open GGUF")
        .expect("qwen4exp model");
    let shape = model.config().model_shape().expect("shape");
    let geometry = FlashGeometry::new(&shape, model.config().kinds()).expect("geometry");
    let ctx = CudaContext::new().expect("cuda context");
    let stream = ctx.stream().expect("stream");
    let info = ctx.memory_info().expect("memory info");
    let facts =
        Facts::read_card(HOST_LABELS, Ok((info.free as u64, info.total as u64))).expect("facts");
    let card = Card {
        free_vram: facts.card_free(),
        host: HostMemory::of(&facts.host),
        ring_budget: 0,
    };
    const LEASE_21_GIB: u64 = 21 * 1024 * 1024 * 1024;
    let lease_card = Card {
        free_vram: facts.card_free().min(LEASE_21_GIB),
        host: HostMemory::of(&facts.host),
        ring_budget: 0,
    };
    let min_slots = model.config().top_k() + 1;
    let plan_f32 = model
        .load_plan_staged(card)
        .expect("plan f32")
        .with_index_format(QsaIndexFormat::F32);
    let plan_q8 = model
        .load_plan_staged(card)
        .expect("plan q8")
        .with_index_format(QsaIndexFormat::Int8G32);
    let lease_f32 = model
        .load_plan_staged(lease_card)
        .expect("lease plan f32")
        .with_index_format(QsaIndexFormat::F32);
    let lease_q8 = model
        .load_plan_staged(lease_card)
        .expect("lease plan q8")
        .with_index_format(QsaIndexFormat::Int8G32);

    let mut rungs = Vec::new();
    for &positions in &[4_096usize, 32_768, 65_536, 131_072, 262_144] {
        let f32_load = plan_f32.at_context(positions as u64, KvFormat::F16, min_slots);
        let q8_load = plan_q8.at_context(positions as u64, KvFormat::F16, min_slots);
        let lease_f32_load = lease_f32.at_context(positions as u64, KvFormat::F16, min_slots);
        let lease_q8_load = lease_q8.at_context(positions as u64, KvFormat::F16, min_slots);

        let f32_sp = StatePlan::with_qsa_cache(
            &geometry,
            positions,
            KvFormat::F16,
            QsaCacheStorage::F16,
            QsaIndexFormat::F32,
        )
        .expect("f32 state plan");
        let q8_sp = StatePlan::with_qsa_cache(
            &geometry,
            positions,
            KvFormat::F16,
            QsaCacheStorage::F16,
            QsaIndexFormat::Int8G32,
        )
        .expect("q8 state plan");

        let base = ctx.live_bytes();
        let f32_live = {
            let arena = ctx.arena(&f32_sp.arena_tensors()).expect("alloc f32 arena");
            let used = ctx.live_bytes() - base;
            assert_eq!(arena.bytes(), f32_sp.arena_bytes());
            used
        };
        let q8_live = {
            let arena = ctx.arena(&q8_sp.arena_tensors()).expect("alloc q8 arena");
            let used = ctx.live_bytes() - base;
            assert_eq!(arena.bytes(), q8_sp.arena_bytes());
            used
        };

        // Snapshot round-trip + cross-format refusal on the real 48-layer geometry at 4K.
        let mut snap_verified = false;
        if positions == 4_096 {
            let src = ctx.arena(&q8_sp.arena_tensors()).expect("src q8");
            let dst = ctx.arena(&q8_sp.arena_tensors()).expect("dst q8");
            let f32_dst = ctx.arena(&f32_sp.arena_tensors()).expect("dst f32");
            let poison = vec![POISON_BYTE; dst.bytes()];
            dst.buffer().write_at(&stream, 0, &poison).expect("poison");
            let snap = q8_sp.export_snapshot(&src, &stream, 2_053).expect("export");
            assert_eq!(
                q8_sp.import_snapshot(&dst, &stream, &snap).expect("import"),
                2_053
            );
            let re = q8_sp
                .export_snapshot(&dst, &stream, 2_053)
                .expect("re-export");
            assert_eq!(re.buffer(), snap.buffer());
            assert!(
                f32_sp.import_snapshot(&f32_dst, &stream, &snap).is_err(),
                "cross-format Int8G32 -> F32 import must fail closed"
            );
            snap_verified = true;
        }

        let describe = |r: &Result<crate::family::mem::moe_context::LoadPlan, EngError>| match r {
            Ok(l) => serde_json::json!({
                "admitted": true,
                "kv_bytes": l.kv_bytes,
                "slots_per_layer": l.context.plan.slots_per_layer(),
                "bank_bytes": l.context.plan.bank_bytes(),
                "cold_bytes": l.context.plan.cold_bytes(),
                "store_tier": format!("{:?}", l.context.plan.store_tier()),
                "index_format": format!("{:?}", l.context.index_format),
            }),
            Err(e) => serde_json::json!({
                "admitted": false,
                "error": e.describe(),
            }),
        };
        let rung = serde_json::json!({
            "positions": positions,
            "plan_f32": describe(&f32_load),
            "plan_int8g32": describe(&q8_load),
            "plan_21gib_f32": describe(&lease_f32_load),
            "plan_21gib_int8g32": describe(&lease_q8_load),
            "arena_live_bytes_f32": f32_live,
            "arena_live_bytes_int8g32": q8_live,
            "arena_bytes_saved": f32_live.saturating_sub(q8_live),
            "index_key_bytes_f32": f32_sp.bytes().unwrap().index_key_bytes,
            "index_key_bytes_int8g32": q8_sp.bytes().unwrap().index_key_bytes,
            "real_48layer_snapshot_verified": snap_verified,
        });
        eprintln!("REAL_LADDER_RUNG {rung}");
        rungs.push(rung);
    }

    let report = serde_json::json!({
        "card_total_bytes": info.total,
        "card_free_bytes": info.free,
        "trunk_bytes": plan_f32.trunk_bytes,
        "delta_state_bytes": plan_f32.delta_state_bytes,
        "rungs": rungs,
    });
    if let Ok(out) = std::env::var("QSA_LADDER_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&report).unwrap()).expect("write ladder");
    }
}

#[test]
#[ignore = "requires pinned Qwen3.8-Flash-Next GGUF and RTX 3090"]
fn real_flash_next_gguf_paired_ab_run() {
    let model_path = std::env::var_os("FIFI_FLASH_GGUF").expect("FIFI_FLASH_GGUF");
    let workload_path = std::env::var("QSA_WORKLOAD_IN").expect("QSA_WORKLOAD_IN");
    let workload: Workload =
        serde_json::from_str(&std::fs::read_to_string(&workload_path).expect("read workload"))
            .expect("parse workload");
    let index_format = QsaIndexFormat::from_env().expect("QsaIndexFormat::from_env");

    let open_t0 = Instant::now();
    let model = GgufModel::open(Path::new(&model_path))
        .expect("open GGUF")
        .expect("qwen4exp model");
    let open_s = open_t0.elapsed().as_secs_f64();
    let shape = model.config().model_shape().expect("shape");
    let layers = model.config().layers();
    let ple = shape.ple_layer;

    let slots: usize = std::env::var("FIFI_FLASH_GGUF_PROBE_EXPERT_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(shape.moe.top_k() + 1);

    let ctx = CudaContext::new().expect("cuda context");
    let stream = ctx.stream().expect("stream");
    let stage_t0 = Instant::now();
    let before_trunk = ctx.live_bytes();
    let trunk = GgufTrunk::upload_with_final(&model, &ctx, &stream, 0..layers).expect("trunk");
    let trunk_bytes = ctx.live_bytes() - before_trunk;
    let ngram = trunk.model().ngram().expect("ngram");
    let total_steps =
        workload.prompt_ids.len() + workload.teacher_forced_ids.len() + workload.greedy_steps;
    assert!(
        total_steps <= workload.context,
        "total_steps {total_steps} > context {}",
        workload.context
    );
    let mut feed = GgufTokenFeeds::new(
        trunk.model(),
        &ngram,
        crate::family::decode_step::flash_runtime::ple_threads(),
    )
    .expect("feeds");

    let before_step = ctx.live_bytes();
    let mut bound = GgufStep::new_with_index(&ctx, &stream, &trunk, workload.context, index_format)
        .expect("GgufStep");
    bound.set_decode_precision(GgufDecodePrecision::Exact);
    let step_payload_bytes = ctx.live_bytes() - before_step;

    let before_bank = (ctx.live_bytes(), ctx.live_owners().pinned);
    let mut owner = GgufMoeOwner::new(&bound, slots).expect("GgufMoeOwner");
    let bank_device_bytes = ctx.live_bytes() - before_bank.0;
    let pinned_bytes = ctx.live_owners().pinned - before_bank.1;
    let stage_s = stage_t0.elapsed().as_secs_f64();

    let dump_set: BTreeSet<usize> = workload.dump_logit_positions.iter().copied().collect();
    let mut logits_bin = std::env::var("QSA_LOGITS_OUT")
        .ok()
        .map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("create QSA_LOGITS_OUT")));
    let mut dumped_positions: Vec<usize> = Vec::new();
    let mut logit_summaries = Vec::new();

    arm_tap(workload.tap_positions.iter().copied());

    let cpu_before = process_cpu_seconds();
    let wall_t0 = Instant::now();
    let mut decode_latencies_ms = Vec::new();
    let mut greedy_generated: Vec<u32> = Vec::new();
    let mut all_fed_tokens: Vec<u32> = Vec::with_capacity(total_steps);
    let mut sync_count = 0usize;

    fn run_step_one<'a>(
        stream: &crate::kernels::cuda::DeviceStream,
        (ple, layers, vocab): (usize, usize, usize),
        bound: &GgufStep<'a>,
        owner: &mut GgufMoeOwner<'a>,
        feed: &mut GgufTokenFeeds<'_>,
        (position, token, want_logits): (usize, u32, bool),
        syncs: &mut usize,
    ) -> Result<Option<Vec<f32>>, EngError> {
        let step = bound.step();
        let start = feed.begin(token)?;
        step.begin_token()?;
        let (words, at) = step.words_buffer()?;
        words.write_at(
            stream,
            at,
            &StepParams::new(token as i32, position as i32)?.to_bytes(),
        )?;
        let state = step.slot(Slot::Stream)?;
        let write = |values: &[f32]| -> Result<(), EngError> {
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            state.buffer().write_at(stream, state.offset(), &raw)
        };
        write(&start.stream)?;
        bound.run_layers(owner, 0..ple, position)?;
        let mut residual = step.read_f32(state, start.stream.len())?;
        *syncs += 1;
        let update = feed.ple_update(token, &residual)?;
        for (v, d) in residual.iter_mut().zip(update) {
            *v += d;
        }
        write(&residual)?;
        bound.run_layers(owner, ple..layers, position)?;
        let logits = if want_logits {
            step.head(1)?;
            let row = step.read_f32(step.slot(Slot::Logits)?, vocab)?;
            *syncs += 1;
            Some(row)
        } else {
            None
        };
        step.finish_token()?;
        *syncs += 1;
        Ok(logits)
    }
    let dims = (ple, layers, shape.vocab);

    // 1. Prompt prefill
    let prefill_t0 = Instant::now();
    let prompt_len = workload.prompt_ids.len();
    let mut last_prompt_logits = Vec::new();
    for (pos, &tok) in workload.prompt_ids.iter().enumerate() {
        all_fed_tokens.push(tok);
        let want = pos + 1 == prompt_len || dump_set.contains(&pos);
        if let Some(row) = run_step_one(
            &stream,
            dims,
            &bound,
            &mut owner,
            &mut feed,
            (pos, tok, want),
            &mut sync_count,
        )
        .expect("prefill step")
        {
            if dump_set.contains(&pos) {
                dump_logits(&mut logits_bin, &mut dumped_positions, pos, &row);
            }
            if pos + 1 == prompt_len {
                let (top_id, top_v, sec_v) = greedy(&row);
                let lse = logsumexp(&row);
                let target_nll = workload
                    .teacher_forced_ids
                    .first()
                    .map(|&t| lse - f64::from(row[t as usize]));
                logit_summaries.push(serde_json::json!({
                    "position": pos,
                    "phase": "prompt_end",
                    "argmax": top_id,
                    "top1_logit": top_v,
                    "top2_logit": sec_v,
                    "margin": top_v - sec_v,
                    "logsumexp": lse,
                    "target_nll": target_nll,
                    "top16": top_k_entries(&row, 16),
                }));
                last_prompt_logits = row;
            }
        }
    }
    let prefill_s = prefill_t0.elapsed().as_secs_f64();

    // 2. Teacher-forced continuation steps
    let mut cur_pos = prompt_len;
    for (idx, &tok) in workload.teacher_forced_ids.iter().enumerate() {
        all_fed_tokens.push(tok);
        let t_tok = Instant::now();
        let row = run_step_one(
            &stream,
            dims,
            &bound,
            &mut owner,
            &mut feed,
            (cur_pos, tok, true),
            &mut sync_count,
        )
        .expect("teacher-forced step")
        .expect("logits");
        decode_latencies_ms.push(t_tok.elapsed().as_secs_f64() * 1e3);
        if dump_set.contains(&cur_pos) {
            dump_logits(&mut logits_bin, &mut dumped_positions, cur_pos, &row);
        }
        let (top_id, top_v, sec_v) = greedy(&row);
        let lse = logsumexp(&row);
        let target_nll = workload
            .teacher_forced_ids
            .get(idx + 1)
            .map(|&t| lse - f64::from(row[t as usize]));
        logit_summaries.push(serde_json::json!({
            "position": cur_pos,
            "phase": "teacher_forced",
            "argmax": top_id,
            "top1_logit": top_v,
            "top2_logit": sec_v,
            "margin": top_v - sec_v,
            "logsumexp": lse,
            "target_nll": target_nll,
            "top16": top_k_entries(&row, 16),
        }));
        cur_pos += 1;
    }

    // 3. Greedy generation (for retrieval holdouts)
    if workload.greedy_steps > 0 {
        let mut next_tok = greedy(&last_prompt_logits).0 as u32;
        greedy_generated.push(next_tok);
        for _ in 1..workload.greedy_steps {
            all_fed_tokens.push(next_tok);
            let t_tok = Instant::now();
            let row = run_step_one(
                &stream,
                dims,
                &bound,
                &mut owner,
                &mut feed,
                (cur_pos, next_tok, true),
                &mut sync_count,
            )
            .expect("greedy step")
            .expect("logits");
            if dump_set.contains(&cur_pos) {
                dump_logits(&mut logits_bin, &mut dumped_positions, cur_pos, &row);
            }
            decode_latencies_ms.push(t_tok.elapsed().as_secs_f64() * 1e3);
            let (top_id, top_v, sec_v) = greedy(&row);
            logit_summaries.push(serde_json::json!({
                "position": cur_pos,
                "phase": "greedy",
                "fed_token": next_tok,
                "argmax": top_id,
                "top1_logit": top_v,
                "top2_logit": sec_v,
                "margin": top_v - sec_v,
            }));
            next_tok = top_id as u32;
            greedy_generated.push(next_tok);
            cur_pos += 1;
        }
    }

    let total_wall_s = wall_t0.elapsed().as_secs_f64();
    let cpu_s = process_cpu_seconds() - cpu_before;
    let tap_records = take_tap();

    // 4. Optional real-checkpoint 48-layer snapshot save/restore + reset/cancellation check
    let mut snapshot_exact_parity = None;
    if workload.verify_snapshot_and_cancel && cur_pos + 1 < workload.context {
        // Capture the host half before the original next step advances it. `begin` reads rows
        // but changes no PLE state; only `ple_update` advances the history and ring.
        let (ple_history, ple_ring) = feed.ple_state().expect("GGUF PLE host state");
        let (ple_history, ple_ring) = (ple_history.to_vec(), ple_ring.to_vec());
        let boundary_host_tail =
            crate::family::step::snapshot::pack_host_ple_tail(&ple_history, &ple_ring)
                .expect("pack boundary PLE host state");
        let host_tail = |feeds: &GgufTokenFeeds<'_>| {
            let (history, ring) = feeds.ple_state().expect("GGUF PLE host state");
            crate::family::step::snapshot::pack_host_ple_tail(history, ring)
                .expect("pack PLE host state")
        };
        let snapshot_bit_exact =
            |got: &crate::family::step::snapshot::StateSnapshot,
             want: &crate::family::step::snapshot::StateSnapshot| {
                got.fed() == want.fed()
                    && got.first_stored_rows() == want.first_stored_rows()
                    && got.shape().same_layout(want.shape())
                    && got.buffer() == want.buffer()
            };
        let snap = bound
            .step()
            .export_snapshot_with_tail(cur_pos, &[])
            .expect("export 48-layer snapshot");
        let next_tok = 9707u32;
        let orig_logits = run_step_one(
            &stream,
            dims,
            &bound,
            &mut owner,
            &mut feed,
            (cur_pos, next_tok, true),
            &mut sync_count,
        )
        .expect("orig next step")
        .expect("logits");
        let orig_post = bound
            .step()
            .export_snapshot_with_tail(cur_pos + 1, &[])
            .expect("export original post-step state");
        let orig_post_host_tail = host_tail(&feed);
        bound.step().reset().expect("reset/cancel");
        let (restored_fed, _) = bound
            .step_mut()
            .import_snapshot_with_tail(&snap, 0)
            .expect("import 48-layer snapshot");
        assert_eq!(restored_fed, cur_pos);
        let mut restored_feed = GgufTokenFeeds::new(
            trunk.model(),
            &ngram,
            crate::family::decode_step::flash_runtime::ple_threads(),
        )
        .expect("restored feed");
        restored_feed
            .ple_resume(&ple_history, &ple_ring)
            .expect("restore the host PLE history and ring");
        let roundtrip = bound
            .step()
            .export_snapshot_with_tail(cur_pos, &[])
            .expect("export immediate restore roundtrip");
        let immediate_device_bit_exact = snapshot_bit_exact(&roundtrip, &snap);
        assert!(
            immediate_device_bit_exact,
            "immediate device snapshot roundtrip differed"
        );
        let boundary_host_bit_exact = host_tail(&restored_feed) == boundary_host_tail;
        assert!(
            boundary_host_bit_exact,
            "restored boundary PLE host bytes differed"
        );
        let restored_logits = run_step_one(
            &stream,
            dims,
            &bound,
            &mut owner,
            &mut restored_feed,
            (cur_pos, next_tok, true),
            &mut sync_count,
        )
        .expect("restored next step")
        .expect("logits");
        let restored_post = bound
            .step()
            .export_snapshot_with_tail(cur_pos + 1, &[])
            .expect("export restored post-step state");
        let post_step_device_bit_exact = snapshot_bit_exact(&restored_post, &orig_post);
        assert!(
            post_step_device_bit_exact,
            "post-step device state differed after restore"
        );
        let post_step_host_bit_exact = host_tail(&restored_feed) == orig_post_host_tail;
        assert!(
            post_step_host_bit_exact,
            "post-step PLE host bytes differed after restore"
        );
        let max_diff = orig_logits
            .iter()
            .zip(&restored_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let orig_argmax = greedy(&orig_logits).0;
        let restored_argmax = greedy(&restored_logits).0;
        let bit_exact = orig_logits.len() == restored_logits.len()
            && orig_logits
                .iter()
                .zip(&restored_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        eprintln!(
            "REAL_SNAPSHOT_PARITY restored_fed={restored_fed} max_logit_diff={max_diff} orig_argmax={orig_argmax} restored_argmax={restored_argmax} bit_exact={bit_exact} immediate_device={immediate_device_bit_exact} boundary_host={boundary_host_bit_exact} post_device={post_step_device_bit_exact} post_host={post_step_host_bit_exact}"
        );
        assert!(
            bit_exact,
            "snapshot restore changed logits: max_diff={max_diff}, orig_argmax={orig_argmax}, restored_argmax={restored_argmax}"
        );
        snapshot_exact_parity = Some(serde_json::json!({
            "snapshot_bytes": snap.buffer().len(),
            "restored_fed": restored_fed,
            "logits_bit_exact": bit_exact,
            "immediate_device_roundtrip_bit_exact": immediate_device_bit_exact,
            "boundary_host_tail_bit_exact": boundary_host_bit_exact,
            "post_step_device_bit_exact": post_step_device_bit_exact,
            "post_step_host_tail_bit_exact": post_step_host_bit_exact,
            "next_token_max_logit_diff": max_diff,
            "orig_argmax": orig_argmax,
            "restored_argmax": restored_argmax,
        }));
    }

    if let Some(mut w) = logits_bin {
        w.flush().expect("flush logits");
    }

    let stats = owner.stats();
    let decode_total_s: f64 = decode_latencies_ms.iter().sum::<f64>() / 1000.0;
    let receipt = serde_json::json!({
        "workload": workload.name,
        "index_format": format!("{index_format:?}"),
        "context": workload.context,
        "expert_slots": slots,
        "prompt_tokens": prompt_len,
        "teacher_forced_tokens": workload.teacher_forced_ids.len(),
        "greedy_steps": workload.greedy_steps,
        "greedy_generated": greedy_generated,
        "open_seconds": open_s,
        "stage_seconds": stage_s,
        "prefill_seconds": prefill_s,
        "prefill_tok_per_s": prompt_len as f64 / prefill_s.max(1e-9),
        "ttft_seconds": prefill_s,
        "decode_seconds": decode_total_s,
        "decode_latencies_ms": decode_latencies_ms,
        "decode_tok_per_s": if decode_total_s > 0.0 { decode_latencies_ms.len() as f64 / decode_total_s } else { 0.0 },
        "total_wall_seconds": total_wall_s,
        "cpu_seconds": cpu_s,
        "cpu_utilization_pct": (cpu_s / total_wall_s.max(1e-9)) * 100.0,
        "sync_count": sync_count,
        "trunk_bytes": trunk_bytes,
        "step_payload_bytes": step_payload_bytes,
        "bank_device_bytes": bank_device_bytes,
        "total_device_bytes": ctx.live_bytes(),
        "pinned_bytes": pinned_bytes,
        "temp_f32_workspace_bytes": 0,
        "host_rss_bytes": host_rss_bytes(),
        "bank": {
            "passes": stats.passes,
            "picks": stats.picks,
            "hits": stats.hits,
            "misses": stats.misses,
            "demotions": stats.demotions,
            "hit_rate": stats.hit_rate(),
            "record_bytes": owner.record_bytes(),
            "refill_bytes_upper_bound": (stats.misses as usize).saturating_mul(owner.record_bytes()),
        },
        "dumped_logit_positions": dumped_positions,
        "vocab_size": shape.vocab,
        "logit_summaries": logit_summaries,
        "tap_records": tap_records,
        "snapshot_restore_check": snapshot_exact_parity,
    });
    eprintln!(
        "REAL_AB_DONE workload={} fmt={index_format:?} prefill={:.2}s ({:.2} tok/s) decode_tok_s={:.2} step_bytes={} total_dev_bytes={} bank_hit={:.4} greedy={:?}",
        workload.name,
        prefill_s,
        prompt_len as f64 / prefill_s.max(1e-9),
        if decode_total_s > 0.0 {
            decode_latencies_ms.len() as f64 / decode_total_s
        } else {
            0.0
        },
        step_payload_bytes,
        ctx.live_bytes(),
        stats.hit_rate(),
        &greedy_generated[..greedy_generated.len().min(16)],
    );
    if let Ok(out) = std::env::var("QSA_RUN_OUT") {
        std::fs::write(&out, serde_json::to_string(&receipt).unwrap()).expect("write receipt");
    }
}
