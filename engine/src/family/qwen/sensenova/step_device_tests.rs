//! The slice-C decode parity rig: the device trunk executor
//! ([`LoopStep`](crate::family::step::loop_step::step::LoopStep)) against the CPU reference
//! (`family/qwen/sensenova/step.rs`) on the released Q4_K_M checkpoint — the same file,
//! the same tokens, both paths opened once and stepped in lockstep. The 24-token smoke
//! prompt is the CPU lane's vendor-oracle prompt (`What is the capital of France?…`, the
//! exact ids of the lane's smoke script); the rig then continues greedily, where every
//! drawn id must match the reference's.
//!
//! The slice-D tests ride the same checkpoint without the CPU reference (which costs ~2 min
//! per step here): the prefill of the prompt against the decode walk above, the prefill
//! throughput, and the kernel-level check that the YaRN frequency table reaches
//! `attn_prep_chunk`.
//!
//! Needs a device and `SENSENOVA_GGUF` (the released SenseNova-Loop-9B GGUF); without
//! either the rig skips with a note.

use std::rc::Rc;
use std::sync::Arc;

use crate::EngError;
use crate::family::math::rms_plain;
use crate::family::project::Projector;
use crate::family::project::cuda::{BorrowedLoader, CudaWeights, LoadOptions, WeightLayout};
use crate::family::project::gguf::{GgufMatrix, GgufProjector};
use crate::family::qwen::sensenova::step::LoopState;
use crate::family::qwen::sensenova::step::{logits, trunk_traced};
use crate::family::qwen::sensenova::weights::{Layer, LoopWeights, Mixer};
use crate::family::session::TokenStepper;
use crate::family::step::dormant_exec::{bytes_range, floats, le_f32};
use crate::family::step::loop_step::serve::CardStep;
use crate::family::step::loop_step::step::{Carried, LoopStep, looped};
use crate::kernels::cuda::prefill::attn_prep_chunk::{
    AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode,
};
use crate::kernels::cuda::resident::attn_prep::{RopeParams, SlotMode};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::resident::quantize_q8_1::cpu_q8_1;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, device_present};
use crate::weights::{GgufLimits, GgufWeights};

/// The smoke prompt's exact ids (the vendor-oracle run of the CPU lane).
const PROMPT: [u32; 24] = [
    248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 3299, 13, 248046, 198,
    248045, 74455, 198, 248068, 271, 248069, 271,
];
mod paired;
mod projection;

const GREEDY: usize = 8;
const CACHE_ROWS: usize = 512;
/// The prompt's chunk cuts for the prefill gate: every cut ends where a walk row ends.
const CUTS: [usize; 6] = [1, 2, 3, 6, 12, 24];
/// The decode steps both cards take after the prompt.
const CONTINUE: usize = 4;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    // A plain fold skips NaN (f32::max ignores it), which passed a NaN logits row.
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            if x.is_finite() && y.is_finite() {
                (x - y).abs()
            } else {
                f32::INFINITY
            }
        })
        .fold(0.0, f32::max)
}

/// The largest magnitude of a row; NaN when the row holds a non-finite value.
fn worst_abs(row: &[f32]) -> f32 {
    row.iter().fold(0.0f32, |m, &v| {
        if v.is_finite() {
            m.max(v.abs())
        } else {
            f32::NAN
        }
    })
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

fn download_f32(context: &CudaContext, buffer: &DeviceBuffer) -> Result<Vec<f32>, EngError> {
    let mut bytes = vec![0u8; buffer.bytes()];
    context.download(buffer, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// The released checkpoint opened for both paths: the context, the device weights, the
/// CPU-side weights and the projector. `None` (with a note) when the rig cannot run here.
type Rig = (Rc<CudaContext>, CudaWeights, LoopWeights, GgufProjector);

fn open_rig(what: &str) -> Option<Rig> {
    if !device_present(what) {
        return None;
    }
    let (file, weights) = open_host()?;
    let ctx = Rc::new(CudaContext::new().unwrap());
    let model = looped(
        weights.shape(),
        weights.plan().visits(),
        weights.rope(),
        crate::family::kv_format::policy::CheckpointIdentity::fixture(),
    );
    let loaded = crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap();
    let projector = weights.projector();
    Some((ctx, loaded, weights, projector))
}

/// The released checkpoint's CPU side: the file and the Loop weights over it. `None` (with a
/// note) when the file is not named here.
fn open_host() -> Option<(Arc<GgufWeights>, LoopWeights)> {
    let Ok(path) = std::env::var("SENSENOVA_GGUF") else {
        eprintln!("skipped: set SENSENOVA_GGUF to the released Loop-9B GGUF");
        return None;
    };
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let weights = LoopWeights::open(file.clone()).unwrap();
    Some((file, weights))
}

fn open_card<'a>(
    ctx: &Rc<CudaContext>,
    loaded: &'a CudaWeights,
    weights: &LoopWeights,
    cache_rows: usize,
) -> LoopStep<'a> {
    let model = crate::family::step::loop_step::step::looped(
        weights.shape(),
        weights.plan().visits(),
        weights.rope(),
        crate::family::kv_format::policy::CheckpointIdentity::fixture(),
    );
    LoopStep::open_model_with_kv(
        ctx.clone(),
        loaded,
        &model,
        weights.plan().routing(),
        cache_rows,
        false,
    )
    .unwrap()
}

/// Little-endian f32 words out of raw bytes (a carried f32 buffer).
fn le_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// The K/V planes' IEEE binary16, little endian, decoded to f32.
fn le_f16_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| {
            let bits = u16::from_le_bytes(*c);
            let sign = (bits as u32 & 0x8000) << 16;
            let exponent = (bits >> 10) & 0x1f;
            let fraction = (bits & 0x3ff) as u32;
            if exponent == 0 {
                (fraction as f32 * 2f32.powi(-24)).copysign(f32::from_bits(sign))
            } else {
                f32::from_bits(sign | ((exponent as u32 + 112) << 23) | (fraction << 13))
            }
        })
        .collect()
}

/// Every carried buffer of one card, downloaded in the order of [`LoopStep::carried`] (the
/// K/V planes decoded from fp16).
fn carried_snapshot(
    ctx: &CudaContext,
    card: &LoopStep<'_>,
    rows: usize,
) -> Vec<(String, Vec<f32>)> {
    card.stream().synchronize().unwrap();
    card.carried(rows)
        .unwrap()
        .into_iter()
        .map(|(piece, buf, at, len)| {
            let mut bytes = vec![0u8; buf.bytes()];
            ctx.download(buf, &mut bytes).unwrap();
            let decode = if matches!(piece, Carried::K(_) | Carried::V(_)) {
                le_f16_vec
            } else {
                le_f32_vec
            };
            (format!("{piece:?}"), decode(&bytes[at..at + len]))
        })
        .collect()
}

/// The max difference of every carried buffer between two cards, in the order of
/// [`LoopStep::carried`].
fn carried_diffs(
    ctx: &CudaContext,
    a: &LoopStep<'_>,
    b: &LoopStep<'_>,
    rows: usize,
) -> Vec<(String, f32)> {
    diff_snapshots(
        &carried_snapshot(ctx, a, rows),
        &carried_snapshot(ctx, b, rows),
    )
}

/// [`carried_diffs`] over two downloaded states.
fn diff_snapshots(a: &[(String, Vec<f32>)], b: &[(String, Vec<f32>)]) -> Vec<(String, f32)> {
    a.iter()
        .zip(b)
        .map(|((name, x), (_, y))| (name.clone(), max_abs_diff(x, y)))
        .collect()
}

/// The card's logits row once the stream drained.
fn drain_row(ctx: &CudaContext, card: &LoopStep<'_>) -> Vec<f32> {
    card.stream().synchronize().unwrap();
    download_f32(ctx, card.logits_row()).unwrap()
}

/// One token through both paths: the reference's logits row and the card's. Traced
/// steps also snapshot the residual row after every visit on both sides.
#[allow(clippy::too_many_arguments)]
fn both(
    ctx: &CudaContext,
    projector: &mut GgufProjector,
    weights: &LoopWeights,
    state: &mut LoopState,
    card: &mut LoopStep<'_>,
    token: u32,
    pos: u32,
    cpu_trace: Option<&mut Vec<Vec<f32>>>,
    card_trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<(Vec<f32>, Vec<f32>, u128, u128), EngError> {
    let t0 = std::time::Instant::now();
    let hidden = match cpu_trace {
        Some(t) => crate::family::qwen::sensenova::step::trunk_traced(
            projector, weights, state, token, pos, t,
        )?,
        None => crate::family::qwen::sensenova::step::trunk(projector, weights, state, token, pos)?,
    };
    let reference = crate::family::qwen::sensenova::step::logits(projector, weights, &hidden)?;
    let cpu_us = t0.elapsed().as_micros();
    let t1 = std::time::Instant::now();
    let embed = projector.rows(weights.token_embd(), &[token])?;
    match card_trace {
        Some(t) => card.decode_traced(&embed, pos as usize, t)?,
        None => card.decode(&embed, pos as usize)?,
    }
    card.stream().synchronize()?;
    let drawn = download_f32(ctx, card.logits_row())?;
    let card_us = t1.elapsed().as_micros();
    Ok((reference, drawn, cpu_us, card_us))
}

fn top2_margin(row: &[f32]) -> f32 {
    let mut top = [f32::NEG_INFINITY; 2];
    for &v in row {
        if v > top[0] {
            top[1] = top[0];
            top[0] = v;
        } else if v > top[1] {
            top[1] = v;
        }
    }
    top[0] - top[1]
}

#[test]
fn card_trunk_matches_the_cpu_reference() {
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova step parity") else {
        return;
    };
    let plan_probe = weights.plan();
    eprintln!(
        "mhc plan: start {} end {} iterations {} pre_scale {} fixed {}",
        plan_probe.mhc_start,
        plan_probe.mhc_end,
        plan_probe.mhc_iterations,
        plan_probe.mhc_pre_scale,
        plan_probe.mhc_fixed_identity
    );
    let mut state = LoopState::new(weights.shape(), weights.plan());
    let mut card = open_card(&ctx, &loaded, &weights, CACHE_ROWS);

    // Prompt pass: every step's row stays close; no argmax demand mid-prompt. The last
    // step's reference row seeds the greedy draw. Step 0 and the first step whose
    // predecessor drifted past 1.0 dump their per-visit residual diff.
    let mut worst = 0.0f32;
    let mut last = Vec::new();
    let mut prev_diff = f32::INFINITY;
    let mut traced_bad = false;
    // The per-visit residual differences at position 0, and the full-row differences at
    // positions 1 and 2.
    let mut pos0_resid: Vec<f32> = Vec::new();
    let mut early = [0.0f32; 2];
    // The debug knob shortens the prompt (the CPU reference costs ~2 min per step).
    let prompt_steps = std::env::var("SENSENOVA_STEPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (1..=PROMPT.len()).contains(n))
        .unwrap_or(PROMPT.len());
    for (pos, &token) in PROMPT.iter().take(prompt_steps).enumerate() {
        let trace_this = pos == 0 || (prev_diff > 1.0 && !traced_bad);
        let mut cpu_trace = Vec::new();
        let mut card_trace = Vec::new();
        let (reference, drawn, cpu_us, card_us) = both(
            &ctx,
            &mut projector,
            &weights,
            &mut state,
            &mut card,
            token,
            pos as u32,
            trace_this.then_some(&mut cpu_trace),
            trace_this.then_some(&mut card_trace),
        )
        .unwrap();
        assert_eq!(reference.len(), drawn.len(), "the vocab widths differ");
        let diff = max_abs_diff(&reference, &drawn);
        eprintln!(
            "pos {pos:2} diff {diff:9.4} margin {:-8.3} cpu_ms {:6} card_ms {:6}",
            top2_margin(&reference),
            cpu_us / 1000,
            card_us / 1000
        );
        if trace_this {
            // pos 0 traces unconditionally (prev_diff is INFINITY there); it must not
            // consume the one drift trace.
            if pos > 0 {
                traced_bad = true;
            }
            for (il, pair) in cpu_trace.chunks(2).zip(card_trace.chunks(2)).enumerate() {
                let (b, r) = (
                    max_abs_diff(&pair.0[0], &pair.1[0]),
                    max_abs_diff(&pair.0[1], &pair.1[1]),
                );
                if pos == 0 {
                    pos0_resid.push(r);
                }
                if r > 1e-3 || b > 1e-3 || il < 6 {
                    eprintln!("  visit {il:2} branch {b:9.4} resid {r:9.4}");
                }
            }
        }
        if pos == 1 || pos == 2 {
            early[pos - 1] = diff;
        }
        worst = worst.max(diff);
        prev_diff = diff;
        last = reference;
    }
    eprintln!("prompt worst row diff {worst:.4}");

    // Greedy continuation: ids are reported against the reference's, not asserted — the
    // reference is the pure-f32 CPU lane and the measured token-parity horizon is ~24
    // tokens (gate 3's comment).
    let mut token = argmax(&last);
    for pos in PROMPT.len()..PROMPT.len() + GREEDY {
        let (reference, drawn, cpu_us, card_us) = both(
            &ctx,
            &mut projector,
            &weights,
            &mut state,
            &mut card,
            token,
            pos as u32,
            None,
            None,
        )
        .unwrap();
        let (reference_id, drawn_id) = (argmax(&reference), argmax(&drawn));
        eprintln!(
            "pos {pos:2} diff {:9.4} margin {:-8.3} cpu_ms {:6} card_ms {:6} ids {reference_id} {drawn_id}",
            max_abs_diff(&reference, &drawn),
            top2_margin(&reference),
            cpu_us / 1000,
            card_us / 1000
        );
        worst = worst.max(max_abs_diff(&reference, &drawn));
        token = reference_id;
    }
    eprintln!("greedy worst row diff {worst:.4}");

    // Gate 1 — the trunk math at fresh state: every pos-0 visit row sits at q8 noise;
    // the seed visits measure <=0.13 and the drift compounds visit-to-visit through the
    // residual stream to 1.54 at the final visit (deterministic across runs), so 2.0
    // bounds the amplification while a single broken visit (the residual rotation bug:
    // 13.4 at visit 1, compounding to 158) still fails it by an order of magnitude.
    let worst_visit = pos0_resid.iter().copied().fold(0.0f32, f32::max);
    assert_eq!(pos0_resid.len(), 56, "the pos-0 trace is not whole");
    assert!(
        worst_visit < 2.0,
        "pos-0 visit drift: worst {worst_visit:.4}"
    );

    // Gate 2 — the scoring path with one and two tokens of history: the softmax and the
    // cached k/v are active (they are invisible at pos 0, where softmax over one token is
    // the identity) while the recurrence compounding has not yet engaged. A rope, mscale
    // or cache-layout bug lands here at O(1)+; q8 noise measures 0.32-0.36.
    assert!(early[0] < 1.0, "pos-1 row drift {}", early[0]);
    assert!(early[1] < 1.0, "pos-2 row drift {}", early[1]);

    // Gate 3 — structural: every row of the whole run is finite and bounded. The card's q8
    // activations and fp16 KV seed ~1e-2 row noise that BOTH recurrences (the GDN state and
    // the KV cache) compound at a measured ~1.35x per token, reaching ~14 by token 16 and
    // flipping the first greedy argmax at token 25 (margin 2.8, drift 3.7) — so no
    // f32-tight row bound or token-identity assert can hold past that horizon.
    assert!(
        worst.is_finite() && worst < 16.0,
        "the logits rows diverged: worst {worst:.4}"
    );
}

/// The position probe (the lane's diagnostic): the prompt through position
/// `SENSENOVA_PROBE_POS` (default 16) on the card against the CPU reference, every
/// position traced; the last three print their per-visit dump and their head split, and
/// every row of those three is saved raw under `SENSENOVA_PROBE_ROWS`, with the reference
/// rows of the last five. Then a
/// fresh card prefills rows 0..=N for each of those five N and its row stands against the
/// reference row at N. With `SENSENOVA_PROBE_CARD_ONLY` set no CPU step runs: the rows come
/// from that directory, so the prefill runs on the default route in one process and on
/// `FIFI_SENSENOVA_PREFILL_GEMM=dq` in the next. Given the directory, each prefill row is
/// saved there as `prefill-<route>-<n>.bin`. The decode step follows
/// `FIFI_SENSENOVA_DECODE_GEMM`: by default every projection in it, the head included, takes
/// the q8_1 row and the matvec. Nothing is asserted beyond the shapes.
#[test]
fn card_position_probe() {
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova position probe") else {
        return;
    };
    let probe = probe_pos();
    let rows_dir = std::env::var("SENSENOVA_PROBE_ROWS").unwrap_or_default();
    let prefilled = prefill_rows(&ctx, &loaded, &weights, &mut projector, probe);
    let reference: Vec<Vec<f32>> = if std::env::var_os("SENSENOVA_PROBE_CARD_ONLY").is_some() {
        prefilled
            .iter()
            .map(|(n, _)| load_row(&rows_dir, *n))
            .collect()
    } else {
        decode_walk(&ctx, &loaded, &weights, &mut projector, probe, &rows_dir)
    };
    let route = std::env::var("FIFI_SENSENOVA_PREFILL_GEMM").unwrap_or("default".to_owned());
    for ((n, row), reference) in prefilled.iter().zip(&reference) {
        assert_eq!(row.len(), reference.len(), "the vocab widths differ");
        eprintln!(
            "prefill 0..={n:2} route {route:<7} diff {:9.4} margin {:-8.3} ids {} {}",
            max_abs_diff(reference, row),
            top2_margin(reference),
            argmax(reference),
            argmax(row)
        );
        if !rows_dir.is_empty() {
            save_rows(&rows_dir, &format!("prefill-{route}-{n}"), &[row]);
        }
    }
}

/// The decode walk on the card alone through the step's route (`FIFI_SENSENOVA_DECODE_GEMM`):
/// positions 0..=`SENSENOVA_PROBE_POS` of the prompt, the last five logits rows against the
/// reference rows [`decode_walk`] saved under `SENSENOVA_PROBE_ROWS`. No CPU step runs, so both
/// routes fit one lease. Reports each row's diff, the reference's top-2 margin and both argmax
/// ids, and asserts the trunk test's gate 3 on those rows. Without the directory it returns at
/// once.
#[test]
fn card_decode_walk_against_the_saved_rows() {
    let rows_dir = std::env::var("SENSENOVA_PROBE_ROWS").unwrap_or_default();
    if rows_dir.is_empty() {
        eprintln!("no SENSENOVA_PROBE_ROWS: nothing to stand the walk against");
        return;
    }
    let Some((ctx, loaded, weights, mut projector)) =
        open_rig("sensenova decode walk against the saved rows")
    else {
        return;
    };
    let route = std::env::var("FIFI_SENSENOVA_DECODE_GEMM").unwrap_or("default".to_owned());
    let mut card = open_card(&ctx, &loaded, &weights, CACHE_ROWS);
    let (mut worst, mut worst_pos) = (0.0f32, 0);
    for (pos, &token) in PROMPT.iter().take(probe_pos() + 1).enumerate() {
        let embed = projector.rows(weights.token_embd(), &[token]).unwrap();
        card.decode(&embed, pos).unwrap();
        if pos + 5 > probe_pos() {
            let drawn = drain_row(&ctx, &card);
            let reference = load_row(&rows_dir, pos);
            let diff = max_abs_diff(&reference, &drawn);
            eprintln!(
                "pos {pos:2} route {route:<7} diff {diff:9.4} margin {:-8.3} ids {} {}",
                top2_margin(&reference),
                argmax(&reference),
                argmax(&drawn)
            );
            if diff > worst {
                worst = diff;
                worst_pos = pos;
            }
        }
    }
    eprintln!("decode walk route {route}: worst row diff {worst:.4} at position {worst_pos}");
    assert!(
        worst.is_finite() && worst < 16.0,
        "the logits rows diverged: worst {worst:.4} at position {worst_pos}"
    );
}

/// The prompt through `probe` on the card against the CPU reference, one position per
/// line. Returns the reference rows of the last five positions; given a directory, saves
/// those and every row of the last three there as little-endian f32.
fn decode_walk(
    ctx: &Rc<CudaContext>,
    loaded: &CudaWeights,
    weights: &LoopWeights,
    projector: &mut GgufProjector,
    probe: usize,
    rows_dir: &str,
) -> Vec<Vec<f32>> {
    let mut state = LoopState::new(weights.shape(), weights.plan());
    let mut card = open_card(ctx, loaded, weights, CACHE_ROWS);
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let save = !rows_dir.is_empty();
    if save {
        std::fs::create_dir_all(rows_dir).unwrap();
    }
    for (pos, &token) in PROMPT.iter().take(probe + 1).enumerate() {
        let mut cpu_trace = Vec::new();
        let mut card_trace = Vec::new();
        let (reference, drawn, cpu_us, card_us) = both(
            ctx,
            projector,
            weights,
            &mut state,
            &mut card,
            token,
            pos as u32,
            Some(&mut cpu_trace),
            Some(&mut card_trace),
        )
        .unwrap();
        assert_eq!(
            cpu_trace.len(),
            2 * crate::family::qwen::sensenova::TRUNK_LAYERS,
            "the trace is not whole"
        );
        eprintln!(
            "pos {pos:2} diff {:9.4} margin {:-8.3} cpu_ms {:6} card_ms {:6} ids {} {}",
            max_abs_diff(&reference, &drawn),
            top2_margin(&reference),
            cpu_us / 1000,
            card_us / 1000,
            argmax(&reference),
            argmax(&drawn)
        );
        if pos + 3 > probe {
            visit_dump(&cpu_trace, &card_trace);
            let (cpu_final, card_final) = (cpu_trace.last().unwrap(), card_trace.last().unwrap());
            let (normed_ref, normed_card) = head_split(
                projector, weights, &reference, &drawn, cpu_final, card_final,
            );
            if save {
                save_rows(rows_dir, &format!("visits-ref-{pos}"), &cpu_trace);
                save_rows(rows_dir, &format!("visits-card-{pos}"), &card_trace);
                save_rows(rows_dir, &format!("final-ref-{pos}"), one(cpu_final));
                save_rows(rows_dir, &format!("final-card-{pos}"), one(card_final));
                save_rows(rows_dir, &format!("normed-ref-{pos}"), one(&normed_ref));
                save_rows(rows_dir, &format!("normed-card-{pos}"), one(&normed_card));
                save_rows(rows_dir, &format!("logits-card-{pos}"), one(&drawn));
            }
        }
        if pos + 5 > probe {
            if save {
                save_rows(rows_dir, &format!("ref-{pos}"), one(&reference));
            }
            rows.push(reference);
        }
    }
    rows
}

/// One row as a row list, for `save_rows`.
fn one<T>(row: &T) -> &[T] {
    std::slice::from_ref(row)
}

/// Rows saved raw: little-endian f32 words in one file per name, the rows concatenated.
fn save_rows<T: AsRef<[f32]>>(dir: &str, name: &str, rows: &[T]) {
    let flat: Vec<f32> = rows.iter().flat_map(|row| row.as_ref()).copied().collect();
    std::fs::write(format!("{dir}/{name}.bin"), le_f32(&flat)).unwrap();
}

/// The per-visit residual diffs of one traced step beside the magnitude of the CPU's rows:
/// an outlier activation shows as a row whose largest element dwarfs the others.
fn visit_dump(cpu_trace: &[Vec<f32>], card_trace: &[Vec<f32>]) {
    for (il, (cpu, card)) in cpu_trace.chunks(2).zip(card_trace.chunks(2)).enumerate() {
        eprintln!(
            "  visit {il:2} branch {:9.4} resid {:9.4} cpu_abs {:9.3} {:9.3}",
            max_abs_diff(&cpu[0], &card[0]),
            max_abs_diff(&cpu[1], &card[1]),
            worst_abs(&cpu[0]),
            worst_abs(&cpu[1])
        );
    }
}

/// The head split: the CPU head over the card's final residual row stands between the two
/// logits rows. `trunk` is the reference's row against it (what the 56 visits added), `head`
/// is it against the card's row (what the output norm, the q8_1 step and the head matvec
/// added). The final residual's and the normed row's magnitudes and the normed rows' diff
/// say how far the head's input already was; the card's largest 32-block step there says
/// how coarse its q8_1 step is. Returns the two normed rows, before any quantization.
fn head_split(
    projector: &mut GgufProjector,
    weights: &LoopWeights,
    reference: &[f32],
    drawn: &[f32],
    cpu_final: &[f32],
    card_final: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let over_card =
        crate::family::qwen::sensenova::step::logits(projector, weights, card_final).unwrap();
    let normed = |row: &[f32]| {
        crate::family::math::rms_plain(row, weights.output_norm(), weights.shape().eps).unwrap()
    };
    let (normed_ref, normed_card) = (normed(cpu_final), normed(card_final));
    let (at, big) = argmax_abs(&normed_card);
    let block = (at / 32 * 32..at / 32 * 32 + 32)
        .map(|j| normed_card[j].abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "  head split: total {:9.4} = trunk {:9.4} + head {:9.4}; ids \
         reference {} over-card {} card {}",
        max_abs_diff(reference, drawn),
        max_abs_diff(reference, &over_card),
        max_abs_diff(&over_card, drawn),
        argmax(reference),
        argmax(&over_card),
        argmax(drawn)
    );
    eprintln!(
        "  final residual: largest reference {:.3}, card {:.3}; normed row: \
         diff {:9.4}, largest reference {:.3}, card {:.3} at {at}; \
         its 32-block step {:.5}",
        worst_abs(cpu_final),
        worst_abs(card_final),
        max_abs_diff(&normed_ref, &normed_card),
        worst_abs(&normed_ref),
        big,
        block / 127.0
    );
    (normed_ref, normed_card)
}

/// The index and the magnitude of a row's largest element.
fn argmax_abs(row: &[f32]) -> (usize, f32) {
    row.iter()
        .enumerate()
        .fold((0, 0.0f32), |(at, big), (i, &v)| {
            if v.abs() > big {
                (i, v.abs())
            } else {
                (at, big)
            }
        })
}

/// The prompt's rows 0..=N prefilled as one chunk on a fresh card, for the last five N up
/// to `probe`; each row is position N's.
fn prefill_rows(
    ctx: &Rc<CudaContext>,
    loaded: &CudaWeights,
    weights: &LoopWeights,
    projector: &mut GgufProjector,
    probe: usize,
) -> Vec<(usize, Vec<f32>)> {
    let h = weights.shape().hidden;
    let embed = projector.rows(weights.token_embd(), &PROMPT).unwrap();
    (probe - 4..=probe)
        .map(|n| {
            let mut card = open_card(ctx, loaded, weights, CACHE_ROWS);
            card.prefill(&embed[..(n + 1) * h], 0).unwrap();
            (n, drain_row(ctx, &card))
        })
        .collect()
}

/// `SENSENOVA_PROBE_POS` (default 16), kept inside the prompt.
fn probe_pos() -> usize {
    std::env::var("SENSENOVA_PROBE_POS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (5..PROMPT.len()).contains(n))
        .unwrap_or(16)
}

/// A reference row [`decode_walk`] saved: little-endian f32 words.
fn load_row(dir: &str, pos: usize) -> Vec<f32> {
    le_f32_vec(&std::fs::read(format!("{dir}/ref-{pos}.bin")).unwrap())
}

/// The slice-D prefill gate, device-internal: the decode walk that the rig above
/// validated is the reference, so the same prompt through `prefill` on a fresh card, cut
/// into consecutive chunks, must land where the walk lands at every cut. Then both cards
/// decode the walk's greedy ids, which proves the prefilled state (the recurrent states,
/// the conv rings, the cache rows) feeds decode.
#[test]
fn card_prefill_matches_the_card_decode_walk() {
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova prefill parity") else {
        return;
    };
    let mut walked = open_card(&ctx, &loaded, &weights, CACHE_ROWS);
    let mut prefilled = open_card(&ctx, &loaded, &weights, CACHE_ROWS);
    let h = weights.shape().hidden;
    let embed = projector.rows(weights.token_embd(), &PROMPT).unwrap();
    assert_eq!(embed.len(), PROMPT.len() * h, "the prompt embed rows");

    // The walk: the logits row at every prompt position.
    let walk_rows: Vec<Vec<f32>> = PROMPT
        .iter()
        .enumerate()
        .map(|(pos, _)| {
            walked.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
            drain_row(&ctx, &walked)
        })
        .collect();

    // The prefill: consecutive chunks, each ending where a walk row ends.
    let mut start = 0;
    let mut diffs = [0.0f32; CUTS.len()];
    for (diff, &end) in diffs.iter_mut().zip(&CUTS) {
        let t0 = std::time::Instant::now();
        prefilled
            .prefill(&embed[start * h..end * h], start)
            .unwrap();
        let row = drain_row(&ctx, &prefilled);
        *diff = max_abs_diff(&walk_rows[end - 1], &row);
        eprintln!(
            "prefill [{start:2}..{end:2}] {:6} ms: row diff vs the walk at pos {} {:.4}, ids {} {}",
            t0.elapsed().as_micros() / 1000,
            end - 1,
            *diff,
            argmax(&walk_rows[end - 1]),
            argmax(&row)
        );
        start = end;
    }

    // The continuation: both cards take the walk's greedy ids.
    let mut token = argmax(&walk_rows[PROMPT.len() - 1]);
    let mut continuation = [0.0f32; CONTINUE];
    for (i, pos) in (PROMPT.len()..PROMPT.len() + CONTINUE).enumerate() {
        let embed = projector.rows(weights.token_embd(), &[token]).unwrap();
        walked.decode(&embed, pos).unwrap();
        prefilled.decode(&embed, pos).unwrap();
        let (a, b) = (drain_row(&ctx, &walked), drain_row(&ctx, &prefilled));
        continuation[i] = max_abs_diff(&a, &b);
        eprintln!(
            "continuation pos {pos}: row diff {:.4}, ids {} {}",
            continuation[i],
            argmax(&a),
            argmax(&b)
        );
        token = argmax(&a);
    }
    let continuation_worst = continuation.iter().copied().fold(0.0f32, f32::max);
    let worst = diffs.iter().copied().fold(0.0f32, f32::max);
    eprintln!("prefill worst row diff {worst:.4}; continuation worst {continuation_worst:.4}");

    // Gate 1 — one token through both paths: the dense projections (MMQ) against the
    // matvecs, the chunk kernels against the step kernels: rounding only.
    assert!(
        diffs[0] < 0.5,
        "prefill of one token: row diff {}",
        diffs[0]
    );
    // Gate 2 — two and three tokens of history: the cached k/v, the softmax over several
    // keys and the recurrent state are active (the bounds are the decode rig's).
    assert!(
        diffs[1] < 1.0 && diffs[2] < 1.0,
        "prefill with history: row diffs {} {}",
        diffs[1],
        diffs[2]
    );
    // Gate 3 — structural: the compounding over the prompt stays finite and bounded, and
    // the continuation adds no jump of its own.
    assert!(
        worst.is_finite() && worst < 16.0,
        "the prefilled rows diverged: worst {worst:.4}"
    );
    assert!(
        continuation_worst.is_finite() && continuation_worst < 16.0,
        "the rows diverged after the prompt: worst {continuation_worst:.4}"
    );
}

/// The prefill throughput: a 1100-token prompt (one full 1024-row chunk and the
/// remainder) three times end to end. Reports tokens per second and asserts the logits row
/// is finite; the floor guards against a silent collapse of the chunk path.
#[test]
fn card_prefill_throughput() {
    const TOKENS: usize = 1100;
    /// Three prompts end to end.
    const CACHE: usize = 3 * TOKENS;
    /// A quarter of the measured rate (see the lane's NOW card).
    const FLOOR: f64 = 200.0;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova prefill throughput")
    else {
        return;
    };
    let vocab = weights.shape().vocab;
    let ids: Vec<u32> = (1..=TOKENS as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
        .map(|id| id % vocab as u32)
        .collect();
    let embed = projector.rows(weights.token_embd(), &ids).unwrap();
    let mut card = open_card(&ctx, &loaded, &weights, CACHE);
    let mut best = 0.0f64;
    for (run, p0) in [0, TOKENS, 2 * TOKENS].into_iter().enumerate() {
        let t0 = std::time::Instant::now();
        card.prefill(&embed, p0).unwrap();
        card.stream().synchronize().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let row = download_f32(&ctx, card.logits_row()).unwrap();
        let worst = worst_abs(&row);
        assert!(worst.is_finite(), "run {run}: the logits row is not finite");
        let rate = TOKENS as f64 / secs;
        best = best.max(rate);
        // FNV-1a of the row's bytes: a byte-level mark of the chunk path across builds.
        let mark = row
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
        eprintln!(
            "prefill run {run}: {TOKENS} tokens in {:.1} ms = {:.0} tok/s (worst |logit| {worst:.1}, row mark {mark:016x})",
            secs * 1e3,
            rate
        );
    }
    assert!(
        best > FLOOR,
        "prefill throughput {best:.0} tok/s is under the floor {FLOOR}"
    );
}

/// The cost of a chunk of K rows against one row, at decode depth: after a 512-token prompt,
/// nine chunks of each K, each drained before the next. Reports the median per chunk and per
/// row. A verify step of K - 1 drafted tokens is such a chunk, so the ratio to one row is what
/// a drafter has to beat. The head runs on the last row only.
#[test]
fn card_reports_the_cost_of_a_k_row_step() {
    const PROMPT: usize = 512;
    const REPEATS: usize = 9;
    // `SENSENOVA_K_ROWS=8` measures that one row count, for a kernel trace of it.
    let rows: Vec<usize> = match std::env::var("SENSENOVA_K_ROWS") {
        Ok(list) => list.split(',').map(|k| k.parse().unwrap()).collect(),
        Err(_) => vec![1, 2, 4, 5, 8, 9, 16, 32],
    };
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova k-row step cost") else {
        return;
    };
    let vocab = weights.shape().vocab as u32;
    let ids = |from: usize, count: usize| -> Vec<u32> {
        (from as u32 + 1..=(from + count) as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab)
            .collect()
    };
    let total: usize = PROMPT + rows.iter().map(|k| k * REPEATS).sum::<usize>();
    let mut card = open_card(&ctx, &loaded, &weights, total);
    let embed = projector
        .rows(weights.token_embd(), &ids(0, PROMPT))
        .unwrap();
    card.prefill(&embed, 0).unwrap();
    card.stream().synchronize().unwrap();
    let mut pos = PROMPT;
    let mut one_row = 0.0f64;
    for k in rows {
        let mut ms = Vec::new();
        for _ in 0..REPEATS {
            let embed = projector.rows(weights.token_embd(), &ids(pos, k)).unwrap();
            let t0 = std::time::Instant::now();
            card.prefill(&embed, pos).unwrap();
            card.stream().synchronize().unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            pos += k;
        }
        ms.sort_by(f64::total_cmp);
        let median = ms[REPEATS / 2];
        if k == 1 {
            one_row = median;
        }
        eprintln!(
            "chunk of {k:>2} rows: {median:6.2} ms, {:5.2} ms per row, {:4.2} times one row",
            median / k as f64,
            median / one_row
        );
    }
    let row = download_f32(&ctx, card.logits_row()).unwrap();
    assert!(worst_abs(&row).is_finite(), "the logits row is not finite");
}

/// A chunk of 2, 3 or 4 rows gives every row the bits a one-row step gives it: one stream of 48
/// tokens fed row by row on one card and in chunks on another, every position's logits row
/// compared byte for byte. A round that verifies drafted tokens relies on this.
#[test]
fn card_few_row_chunks_have_the_bits_of_one_row_steps() {
    const TOKENS: usize = 48;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova few-row chunk bits")
    else {
        return;
    };
    let vocab = weights.shape().vocab as u32;
    let ids: Vec<u32> = (1..=TOKENS as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab)
        .collect();
    let mut rows_of = |k: usize| -> Vec<Vec<f32>> {
        let mut card = open_card(&ctx, &loaded, &weights, TOKENS + 1);
        let mut rows = Vec::with_capacity(TOKENS);
        for (chunk, tokens) in ids.chunks(k).enumerate() {
            let embed = projector.rows(weights.token_embd(), tokens).unwrap();
            card.prefill(&embed, chunk * k).unwrap();
            for row in 0..tokens.len() {
                card.head_of_row(row).unwrap();
                rows.push(drain_row(&ctx, &card));
            }
        }
        rows
    };
    let single = rows_of(1);
    for k in [2, 3, 4] {
        let chunked = rows_of(k);
        let differing = single.iter().zip(&chunked).filter(|(a, b)| a != b).count();
        let worst = single
            .iter()
            .zip(&chunked)
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0f32, f32::max);
        eprintln!("chunks of {k}: {differing} of {TOKENS} rows differ, worst |diff| {worst:.6}");
        assert_eq!(differing, 0, "chunks of {k} rows differ from one-row steps");
    }
}

/// Anatomy, not a gate: where the quantized routes leave the exact one inside a step. Four cards
/// carry the same state (16 tokens on the decoding routes), then take position 16 four ways:
/// one row exact (the reference), one row quantized, a 16-row chunk quantized (its row 0 is
/// position 16), and the same chunk exact. Prints, per visit, the relative error of row 0 of the
/// mixer output and of the residual against the reference.
#[test]
fn card_reports_where_the_quantized_routes_leave_the_exact_one() {
    const PREFIX: usize = 16;
    const CHUNK: usize = 16;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova route anatomy") else {
        return;
    };
    let vocab = weights.shape().vocab as u32;
    let ids: Vec<u32> = (1..=(PREFIX + CHUNK) as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab)
        .collect();
    let mut carried = |exact_after: bool, rows: usize| -> Vec<Vec<f32>> {
        let mut card = open_card(&ctx, &loaded, &weights, PREFIX + CHUNK + 1);
        card.set_exact(true);
        for (pos, &token) in ids[..PREFIX].iter().enumerate() {
            let row = projector.rows(weights.token_embd(), &[token]).unwrap();
            card.prefill(&row, pos).unwrap();
        }
        card.stream().synchronize().unwrap();
        card.set_exact(exact_after);
        let embed = projector
            .rows(weights.token_embd(), &ids[PREFIX..PREFIX + rows])
            .unwrap();
        let mut trace = Vec::new();
        card.chunk_traced(&embed, PREFIX, &mut trace).unwrap();
        trace
    };
    let reference = carried(true, 1);
    let arms = [
        ("one row, quantized", carried(false, 1)),
        ("16 rows, quantized", carried(false, CHUNK)),
        ("16 rows, exact", carried(true, CHUNK)),
    ];
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let rel = |a: &[f32], b: &[f32]| {
        let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        norm(&diff) / norm(b).max(1e-30)
    };
    eprintln!(
        "visit  half      one-row-q   16-row-q   16-row-exact   (relative L2 error of row 0)"
    );
    for (i, want) in reference.iter().enumerate() {
        let errors: Vec<f64> = arms.iter().map(|(_, t)| rel(&t[i], want)).collect();
        let half = if i % 2 == 0 { "mixer" } else { "resid" };
        eprintln!(
            "{:>5}  {half}  {:>10.3e} {:>10.3e} {:>10.3e}",
            i / 2,
            errors[0],
            errors[1],
            errors[2]
        );
    }
    assert_eq!(
        reference.len(),
        arms[1].1.len(),
        "the traces have different lengths"
    );
}

/// The routed-expert model of the lineage on this step, with no code of its own: its header
/// gives the visits and the widths, its layer list gives the load. Teacher-forces one stream of
/// `QWEN_EXPERTS_TOKENS` tokens (default 64) in chunks of each row count of `QWEN_EXPERTS_K_ROWS`
/// (default 1) and writes every position's logits row to `<QWEN_EXPERTS_ROWS_OUT>.k<rows>`. The
/// stream is `<that path>.ids`, written by a greedy one-row walk from 16 hashed ids when it is
/// not there. With `QWEN_EXPERTS_EXACT` set every product decodes its weights over f32 rows.
/// Not a gate: the rows are compared outside, against another engine on the same ids.
#[test]
fn card_runs_the_routed_expert_model_of_the_lineage() {
    use crate::family::qwen::recipe::routed_experts;
    use crate::family::step::trunk_recipe::{layers, tensors};
    const SEED: usize = 16;
    let (Ok(path), Ok(out)) = (
        std::env::var("QWEN_EXPERTS_GGUF"),
        std::env::var("QWEN_EXPERTS_ROWS_OUT"),
    ) else {
        eprintln!("skipped: set QWEN_EXPERTS_GGUF and QWEN_EXPERTS_ROWS_OUT");
        return;
    };
    if !device_present("the routed-expert model") {
        return;
    }
    let count: usize = std::env::var("QWEN_EXPERTS_TOKENS").map_or(64, |v| v.parse().unwrap());
    let chunk_rows: Vec<usize> = match std::env::var("QWEN_EXPERTS_K_ROWS") {
        Ok(list) => list.split(',').map(|k| k.parse().unwrap()).collect(),
        Err(_) => vec![1],
    };
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let model = routed_experts(file.header()).unwrap();
    let names = tensors(&layers(&model.visits, model.blocks).0);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded = BorrowedLoader::new(&ctx)
        .unwrap()
        .load_sliced(
            &file,
            &refs,
            LoadOptions {
                layout: WeightLayout::Native,
                ..LoadOptions::default()
            },
            &[],
            0,
        )
        .unwrap();
    let shape = model.shape;
    let embd = crate::family::project::gguf::GgufMatrix::new(
        file.header(),
        "token_embd.weight",
        shape.vocab,
        shape.hidden,
    )
    .unwrap();
    let mut projector = GgufProjector::new(file.clone());
    // The model has one residual stream; the routing of a two-stream range is unused.
    let routing = crate::family::step::loop_step::step::Routing {
        pre_scale: 1.0,
        iterations: 1,
        fixed_identity: true,
    };
    // `QWEN_EXPERTS_EXACT` puts every product on its decoding route: the reference rows.
    let exact = std::env::var_os("QWEN_EXPERTS_EXACT").is_some();
    let open = || {
        let mut card =
            LoopStep::open_model(ctx.clone(), &loaded, &model, routing, count + 1).unwrap();
        card.set_exact(exact);
        card
    };
    let mut feed = |card: &mut LoopStep<'_>, tokens: &[u32], pos: usize| -> Vec<Vec<f32>> {
        let embed = projector.rows(&embd, tokens).unwrap();
        card.prefill(&embed, pos).unwrap();
        (0..tokens.len())
            .map(|row| {
                card.head_of_row(row).unwrap();
                drain_row(&ctx, card)
            })
            .collect()
    };
    let ids_path = format!("{out}.ids");
    let ids: Vec<u32> = match std::fs::read(&ids_path) {
        Ok(bytes) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect(),
        Err(_) => {
            let mut card = open();
            let mut ids: Vec<u32> = (1..=SEED as u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % shape.vocab as u32)
                .collect();
            for pos in 0..count - 1 {
                let row = feed(&mut card, &[ids[pos]], pos).remove(0);
                if pos + 1 >= SEED {
                    ids.push(argmax(&row));
                }
            }
            let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            std::fs::write(&ids_path, bytes).unwrap();
            ids
        }
    };
    assert_eq!(ids.len(), count, "the token stream has another length");
    for k in chunk_rows {
        let mut card = open();
        let mut bytes = Vec::with_capacity(count * shape.vocab * 4);
        let t0 = std::time::Instant::now();
        crate::family::step::moe::take_dispatch_notes();
        for (chunk, tokens) in ids.chunks(k).enumerate() {
            for row in feed(&mut card, tokens, chunk * k) {
                assert!(worst_abs(&row).is_finite(), "a logits row is not finite");
                bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        std::fs::write(format!("{out}.k{k}"), bytes).unwrap();
        // TODO(bw4-1): a copy of the harness's mapping in window_parity::arm_replaying; share it.
        let mut dispatches: Vec<_> = crate::family::step::moe::take_dispatch_notes()
            .into_iter()
            .map(|note| {
                (
                    note.rows,
                    note.gate_up_grouped,
                    note.down_grouped,
                    note.reason.as_str(),
                )
            })
            .collect();
        dispatches.sort();
        dispatches.dedup();
        eprintln!(
            "chunks of {k} rows: dispatches (rows, gate/up grouped, down grouped, reason): {dispatches:?}"
        );
        eprintln!(
            "chunks of {k} rows: {count} logits rows written in {:.2} s",
            t0.elapsed().as_secs_f64()
        );
    }
}

/// Any model of the lineage on the served step, through the shared window-parity sweep
/// (`family::step::window_parity`): one teacher-forced stream (`FIFI_WINDOW_PARITY_PROMPT`'s ids
/// through the file's tokenizer, else 64 hashed ids of seed 16; `FIFI_WINDOW_PARITY_TOKENS`
/// caps them) in one-row steps, which take the served decode, and in windows of
/// each `FIFI_WINDOW_PARITY_KS` (default `1,2,8,9,14,16`), every window on a fresh step through
/// the prompt chunk driver (`LoopStep::prefill`); k consecutive tokens of one sequence in one
/// step. Production's pooled decode window (`step_parts_drawn`: several sequences, one token
/// each) is not what this test runs. The step here is full-resident, every arm on a fresh step
/// over the loaded weights. With `FIFI_WINDOW_PARITY_SOLO_K=<k>` the test runs one
/// window size per process on the served loader itself (`serve::load_card_step`, the evict store
/// or the full residency as the environment resolves it, `FIFI_WINDOW_PARITY_SESSIONS` pooled
/// sessions, default 16) and writes that arm alone; `scripts/window_parity_merge.py` compares
/// the arms of such runs. With `FIFI_WINDOW_PARITY_SOLO_START=s` as well, the first `s` ids take
/// one-row steps and the windows begin at `s`; `<prefix>.k<k>` then holds the rows from `s`.
/// With `FIFI_WINDOW_PARITY_OUT` set, the receipt `<prefix>.parity.json`
/// holds every position's row hash, the differing positions and greedy flips of each window
/// against the one-row arm, the routed dispatches and the MoE evict counters; `<prefix>.ids` and
/// `<prefix>.k<K>` hold the ids and each arm's f32 rows for another engine's comparison. Not a
/// gate: it records.
#[test]
#[ignore = "real checkpoint: set FIFI_WINDOW_PARITY_GGUF"]
fn card_records_where_windows_leave_the_served_decodes_bits() {
    use crate::family::step::card_device::CardDevice;
    use crate::family::step::prefill_geometry::PrefillGeometry;
    use crate::family::step::trunk_recipe::Model;
    use crate::family::step::window_parity;

    let Ok(path) = std::env::var("FIFI_WINDOW_PARITY_GGUF") else {
        eprintln!("skipped: set FIFI_WINDOW_PARITY_GGUF");
        return;
    };
    if !device_present("the window parity sweep") {
        return;
    }
    let limits = GgufLimits {
        max_header_bytes: 32 << 20,
        max_tensor_bytes: 8 << 30,
    };
    let count: usize =
        std::env::var("FIFI_WINDOW_PARITY_TOKENS").map_or(64, |v| v.parse().unwrap());
    let prefix = std::env::var("FIFI_WINDOW_PARITY_OUT").ok();
    let ids_of = |vocab: usize| {
        window_parity::stream_ids(std::path::Path::new(&path), count, vocab).unwrap()
    };
    let write_arm = |report: &window_parity::WindowParityReport, rows: &[Vec<Vec<f32>>]| {
        let Some(prefix) = prefix.as_deref() else {
            return;
        };
        let bytes: Vec<u8> = ids_of(report.vocab)
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        std::fs::write(format!("{prefix}.ids"), bytes).unwrap();
        for (arm, rows) in report.arms.iter().zip(rows) {
            let bytes: Vec<u8> = rows
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(format!("{prefix}.k{}", arm.k), bytes).unwrap();
            std::fs::write(
                format!("{prefix}.k{}.json", arm.k),
                window_parity::WindowParityReport {
                    operation: report.operation,
                    tokens: report.tokens,
                    vocab: report.vocab,
                    arms: vec![arm.clone()],
                }
                .to_json(),
            )
            .unwrap();
        }
    };

    if let Ok(solo) = std::env::var("FIFI_WINDOW_PARITY_SOLO_K") {
        let k: usize = solo.parse().unwrap();
        let sessions: usize =
            std::env::var("FIFI_WINDOW_PARITY_SESSIONS").map_or(16, |v| v.parse().unwrap());
        let (_ctx, gguf, model, step, _dense) =
            crate::family::step::loop_step::serve::load_card_step(
                std::path::Path::new(&path),
                limits,
                u32::MAX,
                None,
                false,
                sessions,
                false,
                PrefillGeometry::default(),
                crate::family::qwen::recipe::model_of,
            )
            .unwrap();
        let (vocab, hidden) = (model.shape.vocab, model.shape.hidden);
        let mut card = CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0).unwrap();
        let ids = ids_of(vocab);
        let start: usize =
            std::env::var("FIFI_WINDOW_PARITY_SOLO_START").map_or(0, |v| v.parse().unwrap());
        if start > 0 {
            // `FIFI_WINDOW_PARITY_SOLO_START=s`: the first s ids one row at a time, then windows
            // of k from s. `<prefix>.k<k>` holds the rows from s; compare them with a one-row
            // receipt's rows at the same offset.
            let rows =
                window_parity::arm_from(&mut card, &mut CardDevice::window_rows, &ids, k, start)
                    .unwrap();
            if let Some(prefix) = prefix.as_deref() {
                let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                std::fs::write(format!("{prefix}.ids"), bytes).unwrap();
                let bytes: Vec<u8> = rows
                    .iter()
                    .flatten()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                std::fs::write(format!("{prefix}.k{k}"), bytes).unwrap();
            }
            eprintln!(
                "window parity k={k} from {start} (solo, {sessions} sessions): {} rows",
                rows.len()
            );
            return;
        }
        let (arm, rows) =
            window_parity::arm(&mut card, &mut CardDevice::window_rows, &ids, k).unwrap();
        eprintln!(
            "window parity k={k} (solo, {sessions} sessions): {:.2} s, dispatches {:?}, evict {:?}",
            arm.seconds, arm.dispatches, arm.evict
        );
        let report = window_parity::WindowParityReport {
            operation: <CardDevice as crate::family::step::stepper::DeviceStep>::OPERATION,
            tokens: ids.len(),
            vocab,
            arms: vec![arm],
        };
        write_arm(&report, &[rows]);
        return;
    }

    let ks: Vec<usize> = std::env::var("FIFI_WINDOW_PARITY_KS")
        .map(|list| list.split(',').map(|k| k.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![1, 2, 8, 9, 14, 16]);
    let file = Arc::new(
        GgufWeights::open_any_type(&std::path::PathBuf::from(&path), limits, None).unwrap(),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded: &'static crate::family::project::cuda::CudaWeights = Box::leak(Box::new(
        crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap(),
    ));
    let Model { shape, .. } = &model;
    let open = || {
        let step = LoopStep::open_model(ctx.clone(), loaded, &model, routing, count + 1)?;
        CardDevice::new_for_shape(step, &file, shape.vocab, shape.hidden, 0)
    };
    let ids = ids_of(shape.vocab);
    let (report, rows) = window_parity::sweep(open, CardDevice::window_rows, &ids, &ks).unwrap();
    for arm in &report.arms {
        eprintln!(
            "window parity k={}: {:.2} s, dispatches {:?}, evict {:?}",
            arm.k, arm.seconds, arm.dispatches, arm.evict
        );
    }
    eprintln!(
        "window parity (k, differing positions, greedy flips): {:?}",
        report.summary()
    );
    write_arm(&report, &rows);
    if let Some(prefix) = prefix.as_deref() {
        std::fs::write(format!("{prefix}.parity.json"), report.to_json()).unwrap();
    }
}

/// The served pooled decode window beside each session's one-row decodes, through the shared
/// pooled window-parity arm (`family::step::window_parity::pooled`): on the served loader
/// (`serve::load_card_step`, `FIFI_WINDOW_PARITY_SESSIONS` pooled sessions, default 16),
/// `FIFI_WINDOW_PARITY_POOLED_SESSIONS` sessions (default 8) each take a hashed stream of
/// their own; a part takes its stream's first `FIFI_WINDOW_PARITY_POOLED_PREFIX` ids (default
/// 8) one row at a time through the served decode; then `FIFI_WINDOW_PARITY_POOLED_WINDOWS`
/// windows (default 8) step the parts together, one token each, through
/// `CardDevice::step_parts_drawn`, the window a served batched decode takes
/// (`LoopStep::step_parts_drawn`: passes of at most the step's direct width of rows). The arms
/// are one per width of `FIFI_WINDOW_PARITY_POOLED_WIDTHS` (default `2,4,8`, each at most the
/// step's `direct_window_rows()`; a wider call takes two passes and keeps only the last pass's
/// rows), over
/// the first sessions, and `FIFI_WINDOW_PARITY_POOLED_MATES` (default 3) more of two parts:
/// session 0 with session 1, 2 and 3, for whether a session's row depends on its window-mates.
/// Every session's window rows are compared with its one-row decodes' rows at the same
/// positions. With `FIFI_WINDOW_PARITY_OUT` set, `<prefix>.pooled.json` holds the receipt. Not a
/// gate: it records.
#[test]
#[ignore = "real checkpoint: set FIFI_WINDOW_PARITY_GGUF"]
fn card_records_whether_pooled_windows_keep_each_parts_decode_bits() {
    use crate::family::step::card_device::CardDevice;
    use crate::family::step::loop_step::step::LoopPart;
    use crate::family::step::pooled_host::PooledDeviceStep;
    use crate::family::step::prefill_geometry::PrefillGeometry;
    use crate::family::step::stepper::DeviceStep;
    use crate::family::step::window_parity;

    let Ok(path) = std::env::var("FIFI_WINDOW_PARITY_GGUF") else {
        eprintln!("skipped: set FIFI_WINDOW_PARITY_GGUF");
        return;
    };
    if !device_present("the pooled window parity arm") {
        return;
    }
    let number = |name: &str, default: usize| {
        std::env::var(name).map_or(default, |value| value.parse().unwrap())
    };
    let sessions = number("FIFI_WINDOW_PARITY_POOLED_SESSIONS", 8);
    let prefix = number("FIFI_WINDOW_PARITY_POOLED_PREFIX", 8);
    let windows = number("FIFI_WINDOW_PARITY_POOLED_WINDOWS", 8);
    let widths: Vec<usize> = std::env::var("FIFI_WINDOW_PARITY_POOLED_WIDTHS").map_or_else(
        |_| vec![2, 4, 8],
        |list| {
            list.split(',')
                .map(|width| width.parse().unwrap())
                .collect()
        },
    );
    let mates = number("FIFI_WINDOW_PARITY_POOLED_MATES", 3);
    assert!(
        widths.iter().all(|&width| width >= 2),
        "each width is 2 or more: a pooled window steps two or more parts"
    );
    let mut arms: Vec<Vec<usize>> = widths.iter().map(|&width| (0..width).collect()).collect();
    arms.extend((1..=mates).map(|mate| vec![0, mate]));
    assert!(
        arms.iter().all(|arm| arm.iter().all(|&s| s < sessions)),
        "the arms name sessions below {sessions}"
    );

    let limits = GgufLimits {
        max_header_bytes: 32 << 20,
        max_tensor_bytes: 8 << 30,
    };
    let (_ctx, gguf, model, step, _dense) = crate::family::step::loop_step::serve::load_card_step(
        std::path::Path::new(&path),
        limits,
        u32::MAX,
        None,
        false,
        number("FIFI_WINDOW_PARITY_SESSIONS", 16),
        false,
        PrefillGeometry::default(),
        crate::family::qwen::recipe::model_of,
    )
    .unwrap();
    let vocab = model.shape.vocab;
    let hidden = model.shape.hidden;
    let mut card = CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0).unwrap();
    assert!(
        card.batched(),
        "the served step takes no pooled decode window"
    );
    // The window takes passes of at most the step's direct width; a wider arm would take more
    // than one pass and keep only the last pass's rows.
    let direct = card.direct_window_rows();
    eprintln!("pooled window parity: direct width {direct}");
    assert!(
        widths.iter().all(|&width| (2..=direct).contains(&width)),
        "each width is 2..={direct}: a wider call takes more than one pass and keeps only the last pass's rows"
    );
    let streams: Vec<Vec<u32>> = (0..sessions)
        .map(|session| window_parity::hashed_ids(prefix + windows, vocab, session as u32 + 1))
        .collect();
    // The served decode on a part: its rows one at a time with the part swapped in.
    let mut feed = |card: &mut CardDevice, part: &mut LoopPart, ids: &[u32], pos: usize| {
        card.swap_part(part);
        let rows: Result<window_parity::WindowRows, EngError> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| card.logits(id, pos + i))
            .collect();
        card.swap_part(part);
        *CardDevice::part_cursor_mut(part).0 = pos + ids.len();
        rows
    };
    let report = window_parity::pooled(
        &mut card,
        &mut feed,
        &mut CardDevice::window_logits_rows,
        &streams,
        prefix,
        windows,
        &arms,
        vocab,
    )
    .unwrap();
    for arm in &report.arms {
        eprintln!(
            "pooled window parity, sessions {:?}: {:.2} s, (differing positions, greedy flips, max abs) {:?}, prefix equal {:?}",
            arm.sessions,
            arm.seconds,
            arm.differences
                .iter()
                .map(|d| d
                    .as_ref()
                    .map(|d| (d.positions.len(), d.greedy_flips.len(), d.max_abs)))
                .collect::<Vec<_>>(),
            arm.prefix_equal
        );
    }
    eprintln!(
        "pooled window parity: parts repeat equal {:?}, first arm repeated equal {}",
        report.parts_repeat_equal, report.repeat_equal
    );
    eprintln!(
        "pooled window parity: session 0's rows stable across its arms, per window: {:?}",
        report.rows_stable_across_arms(0)
    );
    if let Ok(out) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
        std::fs::write(format!("{out}.pooled.json"), report.to_json()).unwrap();
    }
}

/// The rows of the GGUF's `token_embd.weight` on the host, the way [`CardDevice`] gathers them.
struct GgufEmbedding {
    projector: std::cell::RefCell<GgufProjector>,
    embd: GgufMatrix,
}

impl TargetEmbedding for GgufEmbedding {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        self.projector.borrow_mut().rows(&self.embd, tokens)
    }
}

/// Verify windows one after the other, as a speculative session runs them, with window graphs and
/// without. A graph recorded at one position runs again at the next ones, so the rows differ for
/// a launch that keeps the position it was recorded at. The stream crosses a KV block of 128 rows,
/// and each third window drops its last row, as a rejected draft does.
#[test]
#[ignore = "real checkpoint: set FIFI_WINDOW_PARITY_GGUF"]
fn chained_verify_windows_give_the_same_rows_with_and_without_graphs() {
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    use crate::family::step::spec_host::{StepModelHost, take_verify_graph_counts};
    use crate::family::step::window_parity;

    let Ok(path) = std::env::var("FIFI_WINDOW_PARITY_GGUF") else {
        eprintln!("skipped: set FIFI_WINDOW_PARITY_GGUF");
        return;
    };
    if !device_present("the chained verify windows") {
        return;
    }
    let path = std::path::PathBuf::from(path);
    let limits = GgufLimits {
        max_header_bytes: 32 << 20,
        max_tensor_bytes: 8 << 30,
    };
    let file = Arc::new(GgufWeights::open_any_type(&path, limits, None).unwrap());
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded: &'static CudaWeights = Box::leak(Box::new(
        crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap(),
    ));
    let shape = &model.shape;
    let ids = window_parity::stream_ids(&path, 144, shape.vocab).unwrap();
    assert_eq!(ids.len(), 144, "a shorter prompt does not cross a KV block");
    let windows = |graphs: bool, k: usize| {
        let mut step =
            LoopStep::open_model(ctx.clone(), loaded, &model, routing, ids.len() + 1).unwrap();
        step.enable_verify_spec(k.max(2) - 1).expect("verify spec");
        step.host_set_verify_graphs_enabled(graphs);
        let paged = step.state_for_test().is_external_kv();
        let tap_spec = TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            shape.hidden,
            step.visit_count(),
        );
        let embedding = GgufEmbedding {
            projector: std::cell::RefCell::new(GgufProjector::new(Arc::clone(&file))),
            embd: GgufMatrix::new(
                file.header(),
                "token_embd.weight",
                shape.vocab,
                shape.hidden,
            )
            .unwrap(),
        };
        let taps = FeatureTapBuffer::new(tap_spec.expect("tap spec"));
        let backend = TappedSpecBackend::over(step, taps, embedding);
        let mut subject = D1OnStep::new(StepWindowModel::over(backend), shape.vocab);
        let _ = take_verify_graph_counts();
        let mut rows = Vec::with_capacity(ids.len());
        let (mut turn, began) = (0, std::time::Instant::now());
        while rows.len() < ids.len() {
            let tokens = &ids[rows.len()..ids.len().min(rows.len() + k)];
            subject.run_window(tokens).expect("the window");
            turn += 1;
            let discarded = usize::from(turn % 3 == 0 && tokens.len() > 1);
            let kept = tokens.len() - discarded;
            rows.extend(subject.rows.iter().take(kept).cloned());
            let commit = Commit {
                committed_rows: rows.len(),
                kept_rows: kept,
                discarded_rows: discarded,
                state_slot: kept - 1,
            };
            subject.commit_window(&commit).expect("the commit");
        }
        let window_ms = began.elapsed().as_secs_f64() * 1e3 / f64::from(turn);
        // Rows of NaN have equal bits, so a comparison alone would pass on a dead step.
        assert!(
            rows.iter().flatten().all(|v| v.is_finite()),
            "graphs={graphs} k={k}: a logit is not finite"
        );
        (rows, take_verify_graph_counts(), paged, window_ms)
    };
    for k in [1, 2, 4, 8] {
        let (eager, off, _, eager_ms) = windows(false, k);
        let (graphed, (captures, replays), paged, graphed_ms) = windows(true, k);
        let difference = window_parity::differing(&graphed, &eager);
        eprintln!(
            "chained k={k} paged={paged}: captures={captures} replays={replays} \
             ms/window eager={eager_ms:.2} graphs={graphed_ms:.2} {difference:?}"
        );
        assert!(difference.is_none(), "k={k}: {difference:?}");
        assert_eq!(off, (0, 0), "k={k}: graphs ran while they were off");
        // Only several rows over the paged pool run without a graph.
        assert_eq!(replays > 0, k == 1 || !paged, "k={k}: replays={replays}");
    }
}

/// The real checkpoint through the window a speculative session runs
/// (`StepWindowModel::run_window` on the shared step: the walked path, and the verify-spec graph
/// path once `enable_verify_spec` is on), every window beside the one-row steps from the same
/// state. The one-row arm feeds the stream with a snapshot at every window start; each window
/// then runs from its snapshot and its rows are compared with the steps' rows at those
/// positions, so nothing compounds over windows. Records: prints the receipt and, with
/// `FIFI_WINDOW_PARITY_OUT` set, writes `<prefix>.walked.json` and `<prefix>.spec.json`.
#[test]
#[ignore = "real checkpoint: set FIFI_WINDOW_PARITY_GGUF"]
fn card_windows_beside_their_steps_through_the_verify_paths() {
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    use crate::family::step::card_device::CardDevice;
    use crate::family::step::trunk_recipe::Model;
    use crate::family::step::window_parity;

    let Ok(path) = std::env::var("FIFI_WINDOW_PARITY_GGUF") else {
        eprintln!("skipped: set FIFI_WINDOW_PARITY_GGUF");
        return;
    };
    if !device_present("the verify-path window parity sweep") {
        return;
    }
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(&path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded: &'static CudaWeights = Box::leak(Box::new(
        crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap(),
    ));
    let Model { shape, .. } = &model;
    let count: usize =
        std::env::var("FIFI_WINDOW_PARITY_TOKENS").map_or(64, |v| v.parse().unwrap());
    let ids =
        window_parity::stream_ids(&std::path::PathBuf::from(&path), count, shape.vocab).unwrap();
    let ks = [2usize, 8, 9, 16];
    let embedding = || GgufEmbedding {
        projector: std::cell::RefCell::new(GgufProjector::new(Arc::clone(&file))),
        embd: GgufMatrix::new(
            file.header(),
            "token_embd.weight",
            shape.vocab,
            shape.hidden,
        )
        .unwrap(),
    };
    for spec in [false, true] {
        let mut step =
            LoopStep::open_model(ctx.clone(), loaded, &model, routing, count + 1).unwrap();
        if spec {
            step.enable_verify_spec(ks[ks.len() - 1] - 1)
                .expect("verify spec");
        }
        let taps = FeatureTapBuffer::new(
            TargetTapSpec::new(
                vec![FINAL_NORM_TAP_SENTINEL],
                shape.hidden,
                step.visit_count(),
            )
            .expect("tap spec"),
        );
        let backend = TappedSpecBackend::over(step, taps, embedding());
        let mut subject = D1OnStep::new(StepWindowModel::over(backend), shape.vocab);
        // The one-row arm, with a snapshot at every window start of every K.
        let starts: std::collections::BTreeSet<usize> =
            ks.iter().flat_map(|&k| (0..ids.len()).step_by(k)).collect();
        let (mut reference, mut bases) = (
            Vec::with_capacity(ids.len()),
            std::collections::BTreeMap::new(),
        );
        for (pos, &token) in ids.iter().enumerate() {
            if starts.contains(&pos) {
                bases.insert(pos, subject.snapshot().expect("snapshot"));
            }
            reference.push(subject.logits(token).expect("one-row step"));
        }
        let path = if spec { "spec" } else { "walked" };
        let mut arms = Vec::new();
        for &k in &ks {
            let started = std::time::Instant::now();
            let mut rows = Vec::with_capacity(ids.len());
            for (chunk, tokens) in ids.chunks(k).enumerate() {
                subject
                    .restore(&bases[&(chunk * k)])
                    .expect("back to the window start");
                subject.run_window(tokens).expect("the window");
                rows.extend(subject.rows.iter().cloned());
            }
            // TODO(bw4-2): take the dispatch notes around each run_window and the evict report,
            // so this receipt carries them as the sweep's does.
            let arm = window_parity::WindowArm {
                k,
                seconds: started.elapsed().as_secs_f64(),
                row_hashes: rows
                    .iter()
                    .map(|row| window_parity::row_hash(row))
                    .collect(),
                difference: window_parity::differing(&rows, &reference),
                dispatches: Vec::new(),
                evict: None,
                warm_equal: None,
                reuse_equal: None,
            };
            eprintln!(
                "window parity {path} k={k}: difference {:?}",
                arm.difference
            );
            arms.push(arm);
        }
        let report = window_parity::WindowParityReport {
            operation: <CardDevice as crate::family::step::stepper::DeviceStep>::OPERATION,
            tokens: ids.len(),
            vocab: shape.vocab,
            arms,
        };
        if let Ok(prefix) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
            std::fs::write(format!("{prefix}.{path}.json"), report.to_json()).unwrap();
        }
    }
}

/// The routed-expert model on the stepper the worker drives, opened the way the served start
/// opens any model of the lineage (header to model, layer list to load, step, stepper). One
/// forced token per position through `logits` must draw the greedy ids the harness run wrote
/// to `<QWEN_EXPERTS_ROWS_OUT>.ids` with one-row prompt chunks: the served decode step is that
/// walk. A reset then repeats the first rows bit for bit. The ids come from one-row prompt chunks
/// and these rows from decode steps: the two have the same bits on the looped model, and a near
/// tie between two ids would fail this comparison if they ever differed here.
#[test]
fn the_served_stepper_runs_the_routed_expert_model() {
    const SEED: usize = 16;
    let (Ok(path), Ok(out)) = (
        std::env::var("QWEN_EXPERTS_GGUF"),
        std::env::var("QWEN_EXPERTS_ROWS_OUT"),
    ) else {
        eprintln!("skipped: set QWEN_EXPERTS_GGUF and QWEN_EXPERTS_ROWS_OUT");
        return;
    };
    if !device_present("the routed-expert served stepper") {
        return;
    }
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let ids: Vec<u32> = std::fs::read(format!("{out}.ids"))
        .expect("the id stream of the harness run")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    assert!(
        model.experts.is_some(),
        "the file is not the routed-expert model"
    );
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded: &'static CudaWeights = Box::leak(Box::new(
        crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap(),
    ));
    let step = LoopStep::open_model(ctx.clone(), loaded, &model, routing, ids.len() + 1).unwrap();
    let mut card = CardStep::new(step, &file, &model).unwrap();
    let walk = |card: &mut CardStep, count: usize| -> Vec<Vec<f32>> {
        card.reset().unwrap();
        (0..count)
            .map(|pos| card.logits(ids[pos]).unwrap())
            .collect()
    };
    let rows = walk(&mut card, ids.len() - 1);
    let mut differ = Vec::new();
    for (pos, row) in rows.iter().enumerate() {
        assert!(worst_abs(row).is_finite(), "a logits row is not finite");
        if pos + 1 >= SEED && argmax(row) != ids[pos + 1] {
            differ.push(pos);
        }
    }
    assert!(
        differ.is_empty(),
        "the served steps draw other ids than the walk at positions {differ:?}"
    );
    assert_eq!(card.fed(), ids.len() - 1);
    let again = walk(&mut card, SEED);
    assert!(
        again.iter().zip(&rows).all(|(a, b)| a
            .iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))),
        "a reset card repeats other rows"
    );
}

/// A decode step from a token id against the step from a host embedding row, for a lineage
/// model (`LINEAGE_STEP_GGUF`): two cards walk the same forced ids. The logits rows must have
/// the same bits at every position (the device gathers the row the host gathers), and the id the
/// device leaves must be the lowest id of the largest logit among the sampler's ids, which is
/// the host sampler's greedy pick.
#[test]
fn the_token_step_has_the_rows_and_the_pick_of_the_host_step() {
    const STEPS: usize = 48;
    let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF");
        return;
    };
    if !device_present("the token step") {
        return;
    }
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded = crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap();
    let shape = model.shape;
    let embd = crate::family::project::gguf::GgufMatrix::new(
        file.header(),
        "token_embd.weight",
        shape.vocab,
        shape.hidden,
    )
    .unwrap();
    let mut projector = GgufProjector::new(file.clone());
    let open = || LoopStep::open_model(ctx.clone(), &loaded, &model, routing, STEPS + 1).unwrap();
    let (mut host, mut card) = (open(), open());
    let tensor = file.header().tensor("token_embd.weight").unwrap();
    let mut bytes = vec![0u8; tensor.byte_len() as usize];
    file.read_range("token_embd.weight", 0, &mut bytes).unwrap();
    let table = crate::kernels::cuda::resident::embed::EmbedTable::upload(
        &ctx,
        "token_embd.weight",
        (tensor.ggml_type(), shape.vocab, shape.hidden),
        &bytes,
    )
    .unwrap();
    card.set_embedding(table).unwrap();
    drop(bytes);
    // The sampler leaves the ids past its vocabulary out; the pick must do the same.
    let vocab = shape.vocab - 243;
    let ids: Vec<u32> = (1..=STEPS as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab as u32)
        .collect();
    for (pos, &token) in ids.iter().enumerate() {
        let row = projector.rows(&embd, &[token]).unwrap();
        host.decode(&row, pos).unwrap();
        let want = drain_row(&ctx, &host);
        let picked = card.decode_token(token, pos, vocab).unwrap();
        let got = drain_row(&ctx, &card);
        assert!(
            want.iter()
                .map(|x| x.to_bits())
                .eq(got.iter().map(|x| x.to_bits())),
            "position {pos}: the token step has another logits row"
        );
        assert_eq!(
            picked,
            argmax(&want[..vocab]),
            "position {pos}: another pick"
        );
    }
    assert!(
        card.token_step_replayed(),
        "the token step never replayed its record"
    );
    card.reset().unwrap();
    let again = card.decode_token(ids[0], 0, vocab).unwrap();
    host.reset().unwrap();
    let row = projector.rows(&embd, &ids[..1]).unwrap();
    host.decode(&row, 0).unwrap();
    assert_eq!(again, argmax(&drain_row(&ctx, &host)[..vocab]));
}

/// Timing, not a gate: a greedy token on the served stepper of a lineage model
/// (`LINEAGE_STEP_GGUF`) after a prompt of `LINEAGE_STEP_PROMPT` ids (default 512), 64 steps
/// each way on one card: picked on the device (the stepper's own `next_token`), and through
/// the logits row and the host sampler, which is what a stepper without the table does. Both
/// walks force the same ids, so they do the same work on the card.
#[test]
fn card_reports_the_served_greedy_step_with_and_without_the_device_pick() {
    use crate::family::sampler::Sampler;
    const STEPS: usize = 64;
    let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF");
        return;
    };
    if !device_present("the served greedy step") {
        return;
    }
    let prompt: usize = std::env::var("LINEAGE_STEP_PROMPT").map_or(512, |v| v.parse().unwrap());
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded: &'static CudaWeights = Box::leak(Box::new(
        crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap(),
    ));
    let rows = prompt + 2 * STEPS + 32;
    let step = LoopStep::open_model(ctx.clone(), loaded, &model, routing, rows).unwrap();
    let mut card = CardStep::new(step, &file, &model).unwrap();
    let vocab = model.shape.vocab - 243;
    let ids: Vec<u32> = (1..=(prompt + 2 * STEPS + 16) as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab as u32)
        .collect();
    assert!(
        card.picks_on_device(),
        "the embedding table did not fit on the device"
    );
    card.feed_rows(&ids[..prompt]).unwrap();
    let mut sampler = Sampler::greedy();
    // The stepper takes a request's first token through the host; the timed steps come after.
    let first = card.next_token(ids[prompt], &mut sampler, vocab).unwrap();
    assert!((first as usize) < vocab);
    let prompt = prompt + 1;
    let mut timed = |card: &mut CardStep, base: usize, device: bool| -> (f64, u32) {
        // The first steps record the launches; they are not timed.
        let mut kept = 0;
        let mut step = |card: &mut CardStep, token: u32| -> u32 {
            if device {
                card.next_token(token, &mut sampler, vocab).unwrap()
            } else {
                let logits = card.logits(token).unwrap();
                sampler.sample(&logits[..vocab]).unwrap()
            }
        };
        for &token in &ids[base..base + 4] {
            kept ^= step(card, token);
        }
        let t = std::time::Instant::now();
        for &token in &ids[base + 4..base + 4 + STEPS] {
            kept ^= step(card, token);
        }
        (t.elapsed().as_secs_f64() * 1e3 / STEPS as f64, kept)
    };
    let (on_device, _) = timed(&mut card, prompt, true);
    let (on_host, _) = timed(&mut card, prompt + STEPS + 4, false);
    eprintln!(
        "{} at {prompt} prompt ids, greedy ms per token: device pick {on_device:.3} ({:.1} tok/s) | logits row and host sampler {on_host:.3} ({:.1} tok/s)",
        model.family,
        1e3 / on_device,
        1e3 / on_host
    );
}

/// The planned open of a lineage model (`LINEAGE_STEP_GGUF`): asked for `LINEAGE_STEP_WANTED`
/// positions (default: more than any device holds), the step takes what the device admits and
/// leaves the bytes it was told to keep free. The deepest position then takes a step, so the
/// planned cache is a cache the kernels accept.
#[test]
fn the_planned_step_takes_the_context_the_device_admits() {
    use crate::family::mem::DEVICE;
    let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF");
        return;
    };
    if !device_present("the planned step") {
        return;
    }
    let wanted: usize =
        std::env::var("LINEAGE_STEP_WANTED").map_or(1 << 22, |v| v.parse().unwrap());
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded = crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap();
    let keep_free = DEVICE.runtime_overhead_floor;
    let per_position = LoopStep::bytes_per_position(&model).unwrap();
    let before = ctx.memory_info().unwrap().free as u64;
    let mut card = LoopStep::open_planned(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        wanted,
        None,
        keep_free,
    )
    .unwrap();
    let rows = card.cache_rows();
    let after = ctx.memory_info().unwrap().free as u64;
    eprintln!(
        "{}: {per_position} bytes per position; free {before} before the step, {after} after; {rows} positions planned of {wanted} wanted ({:.2} GiB of cache)",
        model.family,
        (rows as u64 * per_position) as f64 / (1u64 << 30) as f64
    );
    assert!(
        rows <= wanted && rows >= wanted.min(crate::family::step::loop_step::step::PREFILL_ROWS)
    );
    assert!(
        after >= keep_free / 2,
        "the plan left {after} bytes free, far under the {keep_free} it was told to keep"
    );
    let shape = model.shape;
    let embd = crate::family::project::gguf::GgufMatrix::new(
        file.header(),
        "token_embd.weight",
        shape.vocab,
        shape.hidden,
    )
    .unwrap();
    let mut projector = GgufProjector::new(file.clone());
    let row = projector.rows(&embd, &[17]).unwrap();
    card.decode(&row, rows - 1).unwrap();
    assert!(worst_abs(&drain_row(&ctx, &card)).is_finite());
    assert!(card.decode(&row, rows).is_err());
}

/// Timing, not a gate: the parts of one served decode step of a lineage model
/// (`LINEAGE_STEP_GGUF`), after a prompt of `LINEAGE_STEP_PROMPT` hashed ids (default 512).
/// Over 64 steps each: the host gather of the embedding row; the step with its upload, waited
/// on without reading anything; the read of the logits row and its conversion; an argmax over
/// the row, the least a host sampler does. What the host pays around the kernels is what a
/// token tail on the device would save.
#[test]
fn card_reports_the_parts_of_a_served_step() {
    const STEPS: usize = 64;
    let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF");
        return;
    };
    if !device_present("the parts of a served step") {
        return;
    }
    let prompt: usize = std::env::var("LINEAGE_STEP_PROMPT").map_or(512, |v| v.parse().unwrap());
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&file).unwrap();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded = crate::family::step::loop_step::serve::load_model(&ctx, &file, &model).unwrap();
    let shape = model.shape;
    let embd = crate::family::project::gguf::GgufMatrix::new(
        file.header(),
        "token_embd.weight",
        shape.vocab,
        shape.hidden,
    )
    .unwrap();
    let mut projector = GgufProjector::new(file.clone());
    let mut card = LoopStep::open_model(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        prompt + 2 * STEPS + 8,
    )
    .unwrap();
    let ids: Vec<u32> = (1..=(prompt + 2 * STEPS) as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % shape.vocab as u32)
        .collect();
    let rows = projector.rows(&embd, &ids[..prompt]).unwrap();
    card.prefill(&rows, 0).unwrap();
    card.stream().synchronize().unwrap();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3 / STEPS as f64;
    // The first steps record the launches; they are not timed.
    for (i, &token) in ids[prompt..prompt + 4].iter().enumerate() {
        let row = projector.rows(&embd, &[token]).unwrap();
        card.decode(&row, prompt + i).unwrap();
    }
    card.stream().synchronize().unwrap();
    let base = prompt + 4;
    let (mut gather, mut step, mut read, mut pick) = (0.0, 0.0, 0.0, 0.0);
    let mut bytes = vec![0u8; card.logits_row().bytes()];
    let mut kept = 0u32;
    for (i, &token) in ids[base..base + STEPS].iter().enumerate() {
        let t = std::time::Instant::now();
        let row = projector.rows(&embd, &[token]).unwrap();
        gather += ms(t);
        let t = std::time::Instant::now();
        card.decode(&row, base + i).unwrap();
        card.stream().synchronize().unwrap();
        step += ms(t);
        let t = std::time::Instant::now();
        card.logits_row()
            .read_at(card.stream(), 0, &mut bytes)
            .unwrap();
        let logits: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        read += ms(t);
        let t = std::time::Instant::now();
        kept ^= argmax(&logits);
        pick += ms(t);
    }
    let total = gather + step + read + pick;
    eprintln!(
        "{} at {prompt} prompt ids, ms per step: embedding gather {gather:.3} | upload, kernels and wait {step:.3} | logits read and conversion {read:.3} | argmax {pick:.3} | total {total:.3} ({:.1} tok/s); host share {:.1}% (check {kept})",
        model.family,
        1e3 / total,
        100.0 * (gather + read + pick) / total
    );
}

/// Anatomy, not a gate: where a chunk leaves a one-row step when both are on the decoding
/// routes, for the routed-expert model. Every card carries the same state (the first half of
/// the stream `<QWEN_EXPERTS_ROWS_OUT>.ids`, one row at a time on the decoding routes), then
/// takes the next position as one row (the reference) and as row 0 of chunks of 2, 5 and 16
/// rows. Prints, per visit, the relative error of row 0 of the mixer output and of the residual
/// after the feed-forward: the first visit and half where a chunk departs names the part whose
/// chunk form computes another value. The 2-row chunk takes the few-row kernels of a step; the
/// larger two take the chunk kernels of the delta rule and the products.
#[test]
fn card_reports_where_an_exact_chunk_leaves_the_exact_row() {
    use crate::family::qwen::recipe::routed_experts;
    use crate::family::step::trunk_recipe::{layers, tensors};
    let (Ok(path), Ok(out)) = (
        std::env::var("QWEN_EXPERTS_GGUF"),
        std::env::var("QWEN_EXPERTS_ROWS_OUT"),
    ) else {
        eprintln!("skipped: set QWEN_EXPERTS_GGUF and QWEN_EXPERTS_ROWS_OUT");
        return;
    };
    if !device_present("the routed-expert chunk anatomy") {
        return;
    }
    let file = Arc::new(
        GgufWeights::open_any_type(
            &std::path::PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let model = routed_experts(file.header()).unwrap();
    let names = tensors(&layers(&model.visits, model.blocks).0);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let ctx = Rc::new(CudaContext::new().unwrap());
    let loaded = BorrowedLoader::new(&ctx)
        .unwrap()
        .load_sliced(
            &file,
            &refs,
            LoadOptions {
                layout: WeightLayout::Native,
                ..LoadOptions::default()
            },
            &[],
            0,
        )
        .unwrap();
    let shape = model.shape;
    let embd = crate::family::project::gguf::GgufMatrix::new(
        file.header(),
        "token_embd.weight",
        shape.vocab,
        shape.hidden,
    )
    .unwrap();
    let mut projector = GgufProjector::new(file.clone());
    let routing = crate::family::step::loop_step::step::Routing {
        pre_scale: 1.0,
        iterations: 1,
        fixed_identity: true,
    };
    let ids: Vec<u32> = std::fs::read(format!("{out}.ids"))
        .expect("the id stream of the harness run")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let prefix = ids.len() / 2;
    let mut carried = |rows: usize| -> Vec<Vec<f32>> {
        let mut card = LoopStep::open_model_with_kv(
            ctx.clone(),
            &loaded,
            &model,
            routing,
            ids.len() + 1,
            false,
        )
        .unwrap();
        card.set_exact(true);
        for (pos, &token) in ids[..prefix].iter().enumerate() {
            let row = projector.rows(&embd, &[token]).unwrap();
            card.prefill(&row, pos).unwrap();
        }
        card.stream().synchronize().unwrap();
        let embed = projector.rows(&embd, &ids[prefix..prefix + rows]).unwrap();
        let mut trace = Vec::new();
        card.chunk_traced(&embed, prefix, &mut trace).unwrap();
        trace
    };
    let reference = carried(1);
    let again = carried(1);
    let arms = [carried(2), carried(5), carried(16)];
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let rel = |a: &[f32], b: &[f32]| {
        let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        norm(&diff) / norm(b).max(1e-30)
    };
    eprintln!(
        "visit  half   one-row-again   2-rows     5-rows    16-rows   (relative L2 error of row 0)"
    );
    for (i, want) in reference.iter().enumerate() {
        let half = if i % 2 == 0 { "mixer" } else { "resid" };
        eprintln!(
            "{:>5}  {half}  {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e}",
            i / 2,
            rel(&again[i], want),
            rel(&arms[0][i], want),
            rel(&arms[1][i], want),
            rel(&arms[2][i], want)
        );
    }
    assert!(arms.iter().all(|t| t.len() == reference.len()));
}

/// Accuracy probe, not a gate. Teacher-forces one stream of 240 tokens from position 0 in chunks
/// of each row count of `SENSENOVA_K_ROWS` and writes the logits row of every position to
/// `<SENSENOVA_ROWS_OUT>.k<rows>` as little-endian f32. The stream is `<that path>.ids`: when the
/// file is missing, the first run makes it (16 fixed tokens, then its own greedy choices) and
/// writes it. A run with `FIFI_SENSENOVA_DECODE_GEMM=dq` and one row is the reference: every
/// projection and the head decode each weight and read f32 rows. Scoring the files against it
/// says how far each route is from that reference.
#[test]
fn card_writes_the_rows_of_k_row_chunks() {
    const TOKENS: usize = 240;
    const SEED: usize = 16;
    let Ok(out) = std::env::var("SENSENOVA_ROWS_OUT") else {
        return;
    };
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova rows of k-row chunks")
    else {
        return;
    };
    let vocab = weights.shape().vocab as u32;
    let chunk_rows: Vec<usize> = match std::env::var("SENSENOVA_K_ROWS") {
        Ok(list) => list.split(',').map(|k| k.parse().unwrap()).collect(),
        Err(_) => vec![1],
    };
    // The rows of one chunk at `pos`: the walk, then the head on each of its rows.
    let mut feed = |card: &mut LoopStep<'_>, tokens: &[u32], pos: usize| -> Vec<Vec<f32>> {
        let embed = projector.rows(weights.token_embd(), tokens).unwrap();
        card.prefill(&embed, pos).unwrap();
        (0..tokens.len())
            .map(|row| {
                card.head_of_row(row).unwrap();
                drain_row(&ctx, card)
            })
            .collect()
    };
    let ids_path = format!("{out}.ids");
    let ids: Vec<u32> = match std::fs::read(&ids_path) {
        Ok(bytes) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect(),
        Err(_) => {
            let mut card = open_card(&ctx, &loaded, &weights, TOKENS + 1);
            let mut ids: Vec<u32> = (1..=SEED as u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab)
                .collect();
            for pos in 0..TOKENS - 1 {
                let row = feed(&mut card, &[ids[pos]], pos).remove(0);
                if pos + 1 >= SEED {
                    ids.push(argmax(&row));
                }
            }
            let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            std::fs::write(&ids_path, bytes).unwrap();
            ids
        }
    };
    assert_eq!(ids.len(), TOKENS, "the token stream has another length");
    for k in chunk_rows {
        let mut card = open_card(&ctx, &loaded, &weights, TOKENS + 1);
        let mut bytes = Vec::with_capacity(TOKENS * vocab as usize * 4);
        for (chunk, tokens) in ids.chunks(k).enumerate() {
            for row in feed(&mut card, tokens, chunk * k) {
                assert!(worst_abs(&row).is_finite(), "a logits row is not finite");
                bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        std::fs::write(format!("{out}.k{k}"), bytes).unwrap();
        eprintln!("chunks of {k} rows: {TOKENS} logits rows written");
    }
}

/// The prefill over a long prompt: 1061 pseudo-random tokens walked one by one on one card
/// and prefilled on the other in chunks of 1, 63, 192, 256, 512 and 37 rows (a full 1024-row
/// chunk among them), then four greedy steps on both. Reports the row diff at every cut: the
/// short gate's diff grew with prompt position, and only a long chunk shows whether it keeps
/// growing (a chunk kernel accumulating error) or levels (decaying state).
#[test]
fn card_prefill_long_prompt_matches_the_walk() {
    /// The prompt: one full 1024-row chunk and a remainder.
    const TOKENS: usize = 1024 + 37;
    /// The chunk cuts: every cut ends where a walk row ends.
    const CUTS: [usize; 6] = [1, 64, 256, 512, 1024, TOKENS];
    /// The cards' cache rows: the prompt and the continuation.
    const ROWS: usize = 2048;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova long prefill parity")
    else {
        return;
    };
    let mut walked = open_card(&ctx, &loaded, &weights, ROWS);
    let mut prefilled = open_card(&ctx, &loaded, &weights, ROWS);
    let h = weights.shape().hidden;
    let vocab = weights.shape().vocab;
    let ids: Vec<u32> = (1..=TOKENS as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
        .map(|id| id % vocab as u32)
        .collect();
    let embed = projector.rows(weights.token_embd(), &ids).unwrap();

    // The walk: queued ahead, drained for its row at every cut position only.
    let mut walk_rows: Vec<Vec<f32>> = Vec::new();
    for pos in 0..TOKENS {
        walked.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
        if CUTS.contains(&(pos + 1)) {
            walk_rows.push(drain_row(&ctx, &walked));
        }
    }

    // The prefill: consecutive chunks, each ending where a walk row ends.
    let mut start = 0;
    let mut diffs = [0.0f32; CUTS.len()];
    for ((diff, &end), walk) in diffs.iter_mut().zip(&CUTS).zip(&walk_rows) {
        let t0 = std::time::Instant::now();
        prefilled
            .prefill(&embed[start * h..end * h], start)
            .unwrap();
        let row = drain_row(&ctx, &prefilled);
        *diff = max_abs_diff(walk, &row);
        eprintln!(
            "long prefill [{start:4}..{end:4}] {:6} ms: row diff vs the walk at pos {} {:.4}, ids {} {}",
            t0.elapsed().as_micros() / 1000,
            end - 1,
            *diff,
            argmax(walk),
            argmax(&row)
        );
        start = end;
    }

    // The continuation: both cards take the walk's greedy ids.
    let mut token = argmax(&walk_rows[CUTS.len() - 1]);
    let mut continuation = [0.0f32; CONTINUE];
    for (i, pos) in (TOKENS..TOKENS + CONTINUE).enumerate() {
        let embed = projector.rows(weights.token_embd(), &[token]).unwrap();
        walked.decode(&embed, pos).unwrap();
        prefilled.decode(&embed, pos).unwrap();
        let (a, b) = (drain_row(&ctx, &walked), drain_row(&ctx, &prefilled));
        continuation[i] = max_abs_diff(&a, &b);
        eprintln!(
            "long continuation pos {pos}: row diff {:.4}, ids {} {}",
            continuation[i],
            argmax(&a),
            argmax(&b)
        );
        token = argmax(&a);
    }
    let worst = diffs.iter().copied().fold(0.0f32, f32::max);
    let continuation_worst = continuation.iter().copied().fold(0.0f32, f32::max);
    eprintln!("long prefill worst row diff {worst:.4}; continuation worst {continuation_worst:.4}");
    assert!(
        worst.is_finite() && worst < 16.0,
        "the long prefilled rows diverged: worst {worst:.4}"
    );
    assert!(
        continuation_worst.is_finite() && continuation_worst < 16.0,
        "the rows diverged after the long prompt: worst {continuation_worst:.4}"
    );
}

/// Where the long-prompt divergence lives, against the walk's own noise floor: two cards walk
/// the same 64 pseudo-random tokens, the second from a first token whose largest embedding
/// value sits one q8 step higher; a third card then prefills the same tokens in chunks of 1,
/// 1, 3, 6, 13 and 40 rows. Prints the logits row diff of both pairs at every cut, then the
/// max difference of every carried buffer for both pairs: the q8 activations make every
/// step's rounding a discrete choice, so the walk against its own one-step perturbation is
/// the spread the prefill has to be judged against.
#[test]
fn card_long_prompt_divergence_localized() {
    const TOKENS: usize = 64;
    /// The chunk cuts: every cut ends where a walk row ends.
    const CUTS: [usize; 6] = [1, 2, 5, 11, 24, TOKENS];
    const ROWS: usize = 256;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova long prompt divergence")
    else {
        return;
    };
    let h = weights.shape().hidden;
    let vocab = weights.shape().vocab;
    let ids: Vec<u32> = (1..=TOKENS as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
        .map(|id| id % vocab as u32)
        .collect();
    let embed = projector.rows(weights.token_embd(), &ids).unwrap();

    // The perturbed walk: the first token's largest embedding value one q8 step (1/127 of
    // the row's largest) higher.
    let (k, top) = embed[..h]
        .iter()
        .enumerate()
        .map(|(i, x)| (i, x.abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let mut nudged = embed.clone();
    nudged[k] += top / 127.0;

    let mut walk = open_card(&ctx, &loaded, &weights, ROWS);
    let mut walk_nudged = open_card(&ctx, &loaded, &weights, ROWS);
    let (mut rows, mut nudged_rows) = (Vec::new(), Vec::new());
    for pos in 0..TOKENS {
        walk.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
        walk_nudged
            .decode(&nudged[pos * h..(pos + 1) * h], pos)
            .unwrap();
        if CUTS.contains(&(pos + 1)) {
            rows.push(drain_row(&ctx, &walk));
            nudged_rows.push(drain_row(&ctx, &walk_nudged));
        }
    }
    let floor: Vec<f32> = rows
        .iter()
        .zip(&nudged_rows)
        .map(|(a, b)| max_abs_diff(a, b))
        .collect();
    let floor_carried = carried_diffs(&ctx, &walk, &walk_nudged, TOKENS);
    drop(walk_nudged);

    let mut prefilled = open_card(&ctx, &loaded, &weights, ROWS);
    let mut start = 0;
    let mut prefill = [0.0f32; CUTS.len()];
    for ((diff, &end), row) in prefill.iter_mut().zip(&CUTS).zip(&rows) {
        prefilled
            .prefill(&embed[start * h..end * h], start)
            .unwrap();
        *diff = max_abs_diff(row, &drain_row(&ctx, &prefilled));
        start = end;
    }
    let prefill_carried = carried_diffs(&ctx, &walk, &prefilled, TOKENS);

    eprintln!(
        "row diff at pos {:?}: walk vs one q8 step in token 0: {floor:.3?}; prefill vs walk: {prefill:.3?}",
        CUTS.map(|c| c - 1)
    );
    eprintln!("carried buffer      walk vs nudged   prefill vs walk");
    for ((name, a), (_, b)) in floor_carried.iter().zip(&prefill_carried) {
        eprintln!("  {name:<16} {a:14.5}  {b:14.5}");
    }
    let finite = |d: &f32| d.is_finite();
    assert!(
        floor.iter().chain(&prefill).all(finite)
            && floor_carried
                .iter()
                .chain(&prefill_carried)
                .map(|(_, d)| d)
                .all(finite),
        "a non-finite value reached the logits or the carried state"
    );
}

/// Which stage breaks the second token. The long-prompt probe showed a one-row prefill at
/// position 1 already off the floor, so row counts are not the question: the walk takes two
/// tokens; a card prefills them as two one-row chunks; a third as one two-row chunk. The
/// carried buffers after each chunk stand next to the walk's state at that stage and to the
/// floor there, which a second walk from a nudged first token gives. A third card issues the
/// two chunks back to back and must reach the synchronized card's state: a blocking row upload
/// landed at once, and the chunk before wrote its final residual over it.
#[test]
fn card_second_token_from_carried_state_localized() {
    const TOKENS: usize = 2;
    const ROWS: usize = 256;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova second token") else {
        return;
    };
    let h = weights.shape().hidden;
    let vocab = weights.shape().vocab;
    let ids: Vec<u32> = (1..=TOKENS as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
        .map(|id| id % vocab as u32)
        .collect();
    let embed = projector.rows(weights.token_embd(), &ids).unwrap();
    let mut nudged_embed = embed.clone();
    nudged_embed[h] += 1.0 / 127.0;

    const _: () = assert!(TOKENS == 2);
    let mut walk = open_card(&ctx, &loaded, &weights, ROWS);
    let mut nudged = open_card(&ctx, &loaded, &weights, ROWS);
    let (mut walk_rows, mut walk_states, mut floor_rows, mut floors) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for pos in 0..TOKENS {
        walk.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
        nudged
            .decode(&nudged_embed[pos * h..(pos + 1) * h], pos)
            .unwrap();
        walk_rows.push(drain_row(&ctx, &walk));
        floor_rows.push(max_abs_diff(&walk_rows[pos], &drain_row(&ctx, &nudged)));
        walk_states.push(carried_snapshot(&ctx, &walk, pos + 1));
        floors.push(carried_diffs(&ctx, &walk, &nudged, pos + 1));
    }
    // The walk and one more card at a time: a fourth model instance on the card ran out of
    // memory.
    drop(nudged);

    let mut singles = open_card(&ctx, &loaded, &weights, ROWS);
    let (mut singles_rows, mut after_chunk) = (Vec::new(), Vec::new());
    for pos in 0..TOKENS {
        singles
            .prefill(&embed[pos * h..(pos + 1) * h], pos)
            .unwrap();
        singles_rows.push(max_abs_diff(&walk_rows[pos], &drain_row(&ctx, &singles)));
        let state = carried_snapshot(&ctx, &singles, pos + 1);
        after_chunk.push(diff_snapshots(&walk_states[pos], &state));
    }
    let singles_last = carried_snapshot(&ctx, &singles, TOKENS);
    drop(singles);

    let last = TOKENS - 1;
    let mut pair = open_card(&ctx, &loaded, &weights, ROWS);
    pair.prefill(&embed, 0).unwrap();
    let pair_diff = max_abs_diff(&walk_rows[last], &drain_row(&ctx, &pair));
    let pair_state = carried_snapshot(&ctx, &pair, TOKENS);
    let pair_carried = diff_snapshots(&walk_states[last], &pair_state);

    drop(pair);
    let mut burst = open_card(&ctx, &loaded, &weights, ROWS);
    for pos in 0..TOKENS {
        burst.prefill(&embed[pos * h..(pos + 1) * h], pos).unwrap();
    }
    let burst_row = max_abs_diff(&walk_rows[last], &drain_row(&ctx, &burst));
    let burst_state = carried_snapshot(&ctx, &burst, TOKENS);
    let burst_vs_synced = diff_snapshots(&singles_last, &burst_state)
        .iter()
        .map(|(_, d)| *d)
        .fold(0.0_f32, f32::max);

    eprintln!(
        "row diff after token 0: floor {:.4}, one-row chunk {:.4}; after token 1: floor {:.4}, two one-row chunks {:.4}, one two-row chunk {:.4}, two back to back {:.4} (their state against the synchronized pair: {:.5})",
        floor_rows[0],
        singles_rows[0],
        floor_rows[last],
        singles_rows[last],
        pair_diff,
        burst_row,
        burst_vs_synced
    );
    let stages = [
        ("floor 1", &floors[0]),
        ("chunk 1", &after_chunk[0]),
        ("floor 2", &floors[last]),
        ("chunks 1+2", &after_chunk[last]),
        ("one 2-row", &pair_carried),
    ];
    let cells = |i: usize| -> String {
        stages
            .iter()
            .map(|(_, column)| format!("{:12.5}", column[i].1))
            .collect()
    };
    eprintln!(
        "carried buffer   {}",
        stages
            .iter()
            .map(|(title, _)| format!("{title:>12}"))
            .collect::<String>()
    );
    for (i, (name, _)) in stages[0].1.iter().enumerate() {
        eprintln!("  {name:<16}{}", cells(i));
    }
    let finite = |d: &f32| d.is_finite();
    let diffs = floor_rows
        .iter()
        .chain(&singles_rows)
        .chain([&pair_diff, &burst_row, &burst_vs_synced])
        .chain(
            stages
                .iter()
                .flat_map(|(_, column)| column.iter().map(|(_, d)| d)),
        );
    assert!(
        diffs.into_iter().all(finite),
        "a non-finite value reached the logits or the carried state"
    );
    assert!(
        burst_vs_synced < 1e-4,
        "chunks issued back to back diverge from the same chunks with a synchronize between them: {burst_vs_synced:.5}"
    );
}

/// The YaRN table reaches the kernel (owed by slice B2): the kernel derives
/// `rope_base^(-2i/n_rot)` when it gets no table, so passing that table must change nothing
/// beyond rounding, and a zero table must not rotate: its rows do not depend on the position,
/// and its first row equals the derived table's first row at position 0, where nothing rotates
/// either.
#[test]
fn attn_prep_chunk_applies_the_frequency_table() {
    if !device_present("attn_prep_chunk frequency table") {
        return;
    }
    const M: usize = 2;
    const HQ: usize = 4;
    const HKV: usize = 2;
    const HD: usize = 256;
    const N_ROT: usize = 64;
    const ROWS: usize = 32;
    const BASE: f32 = 5_000_000.0;
    let ld = HQ * 2 * HD + 2 * HKV * HD;
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    // Deterministic projection rows in [-1, 1].
    let mut seed = 0x9e37_79b9u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0
    };
    let proj: Vec<f32> = (0..M * ld).map(|_| noise()).collect();
    let norm = ctx.upload(&le_f32(&vec![1.0; HD])).unwrap();
    let run = |p0: i64, table: Option<&[f32]>| -> Vec<f32> {
        let cache_bytes = ROWS * HKV * HD * 2;
        let proj_dev = ctx.upload(&le_f32(&proj)).unwrap();
        let k_cache = ctx.upload(&vec![0u8; cache_bytes]).unwrap();
        let v_cache = ctx.upload(&vec![0u8; cache_bytes]).unwrap();
        let q = ctx.upload(&vec![0u8; M * HQ * HD * 4]).unwrap();
        let inv_freq = table.map(|t| ctx.upload(&le_f32(t)).unwrap());
        ctx.attn_prep_chunk(
            &stream,
            AttnPrepChunkCall {
                shape: AttnPrepChunkShape {
                    m: M,
                    n_head: HQ,
                    n_kv_head: HKV,
                    head_dim: HD,
                    n_rot: N_ROT,
                    has_gate: true,
                    slot: SlotMode::Position,
                    rows: ROWS,
                    ld,
                    p0,
                },
                rope: RopeParams {
                    eps: 1e-6,
                    rope_base: BASE,
                },
                proj: floats(&proj_dev, 0, M * ld).unwrap(),
                norms: Some((floats(&norm, 0, HD).unwrap(), floats(&norm, 0, HD).unwrap())),
                q: floats(&q, 0, M * HQ * HD).unwrap(),
                mode: PrepChunkMode::AppendFp16 {
                    k_cache: bytes_range(&k_cache, cache_bytes).unwrap(),
                    v_cache: bytes_range(&v_cache, cache_bytes).unwrap(),
                },
                status: None,
                inv_freq: inv_freq.as_ref().map(|t| floats(t, 0, N_ROT / 2).unwrap()),
            },
        )
        .unwrap();
        stream.synchronize().unwrap();
        download_f32(&ctx, &q).unwrap()
    };
    let derived_at_0 = run(0, None);
    let derived_at_8 = run(8, None);
    let zeros = vec![0.0; N_ROT / 2];
    let zero_at_8 = run(8, Some(&zeros));
    let zero_at_0 = run(0, Some(&zeros));
    let table: Vec<f32> = (0..N_ROT / 2)
        .map(|i| 1.0 / BASE.powf(2.0 * i as f32 / N_ROT as f32))
        .collect();
    let table_at_8 = run(8, Some(&table));

    let row = HQ * HD;
    let unrotated = max_abs_diff(&zero_at_8[..row], &derived_at_0[..row]);
    // Row 1 carries other projection values than row 0, so its unrotated form is its own
    // zero-table row at position 1.
    let still = max_abs_diff(&zero_at_8[row..], &zero_at_0[row..]);
    let rotated = max_abs_diff(&zero_at_8, &derived_at_8);
    let same_table = max_abs_diff(&table_at_8, &derived_at_8);
    eprintln!(
        "zero table at pos 8: row 0 vs derived at pos 0: {unrotated:.6}; row 1 vs zero table at pos 0: {still:.6}; vs derived at pos 8: {rotated:.4}; the standard table vs derived: {same_table:.7}"
    );
    assert!(rotated > 1e-3, "pos 8 is not rotated: {rotated:.6}");
    assert!(
        unrotated < 1e-6 && still < 1e-6,
        "a zero table must not rotate: {unrotated:.6}, row 1 vs zero table at pos 0: {still:.6}"
    );
    assert!(
        same_table < 1e-4,
        "the standard table differs from the derived one: {same_table:.7}"
    );
}

/// The decode rate on its own: the prompt through `prefill`, then [`STEPS`] greedy steps as
/// the serve loop runs them (every step drains for its token), then as many again queued
/// ahead without a drain. The drained figure comes as a mean, a median and a minimum over the
/// steps; the queued figure is the mean over one block, which has no per-step times. The
/// modes have different inputs and drain semantics; the run is also what `nsys` profiles (the
/// decode census in the lane's NOW card). `SENSENOVA_DECODE_CONTEXT=N` replaces the smoke
/// prompt by `N` pseudo-random tokens (the long-prompt test's ids): the same steps at a
/// longer context.
#[test]
fn card_decode_trace() {
    const STEPS: usize = 64;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova decode trace") else {
        return;
    };
    let context = std::env::var("SENSENOVA_DECODE_CONTEXT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let vocab = weights.shape().vocab;
    let ids: Vec<u32> = if context == 0 {
        PROMPT.to_vec()
    } else {
        (1..=context as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
            .map(|id| id % vocab as u32)
            .collect()
    };
    let mut card = open_card(
        &ctx,
        &loaded,
        &weights,
        CACHE_ROWS.max(ids.len() + 2 * STEPS + 1),
    );
    let h = weights.shape().hidden;
    let prompt = projector.rows(weights.token_embd(), &ids).unwrap();
    // Chunks of at most 1024 rows: the long-prompt test's full chunk.
    for (c, rows) in prompt.chunks(1024 * h).enumerate() {
        card.prefill(rows, c * 1024).unwrap();
    }
    let mut token = argmax(&drain_row(&ctx, &card));

    // Logical sweep bytes include revisits, not cache behavior, state traffic or small tensors.
    eprintln!(
        "decode step_weight_bytes={} physical_weights={} cc={:?}",
        card.step_weight_bytes(),
        loaded.physical_device_bytes(),
        ctx.device_attributes().unwrap().compute_capability
    );
    let mut samples = Vec::with_capacity(STEPS);

    let mut drained = Vec::with_capacity(STEPS);
    for pos in ids.len()..ids.len() + STEPS {
        let t0 = std::time::Instant::now();
        let embed = projector.rows(weights.token_embd(), &[token]).unwrap();
        let embedded = std::time::Instant::now();
        card.decode(&embed, pos).unwrap();
        let submitted = std::time::Instant::now();
        card.stream().synchronize().unwrap();
        let ready = std::time::Instant::now();
        let row = download_f32(&ctx, card.logits_row()).unwrap();
        let fetched = std::time::Instant::now();
        token = argmax(&row);
        let done = std::time::Instant::now();
        assert!(row.iter().all(|x| x.is_finite()));
        drained.push((done - t0).as_secs_f64() * 1e3);
        samples.push((
            pos,
            embedded - t0,
            submitted - embedded,
            ready - submitted,
            fetched - ready,
            done - fetched,
            done - t0,
        ));
    }
    for (pos, embed, submit, drain, readback, select, total) in samples {
        eprintln!(
            "decode_ns pos={pos} embed={} submit={} drain={} readback={} argmax={} total={}",
            embed.as_nanos(),
            submit.as_nanos(),
            drain.as_nanos(),
            readback.as_nanos(),
            select.as_nanos(),
            total.as_nanos()
        );
    }
    let serialized = drained.iter().sum::<f64>() / STEPS as f64;
    drained.sort_by(f64::total_cmp);

    let embed = projector.rows(weights.token_embd(), &[token]).unwrap();
    card.stream().synchronize().unwrap();
    let t0 = std::time::Instant::now();
    for pos in ids.len() + STEPS..ids.len() + 2 * STEPS {
        card.decode(&embed, pos).unwrap();
    }
    card.stream().synchronize().unwrap();
    let pipelined = t0.elapsed().as_secs_f64() * 1e3 / STEPS as f64;
    eprintln!(
        "decode: {serialized:.1} ms/step with the per-step drain (median {:.1}, min {:.1}), {pipelined:.1} ms/step queued ahead; context {} tokens",
        drained[STEPS / 2],
        drained[0],
        ids.len()
    );
    assert!(serialized.is_finite() && pipelined.is_finite());
}

/// Device microbenchmark, not a gate: the decode step's weight sweep at 1, 2, 4 and 8
/// activation columns, and at one column the dq route's f32 matvec against the default matvec
/// for each weight shape. A batched step reads the weights once for all of its tokens, so
/// this is the weight term of one token of a batch on this card. The glue, the launch gaps
/// and the per-sequence attention state of a real batched step are not in it. The GB/s it
/// prints is weight bytes per second, not measured HBM traffic.
#[test]
fn card_decode_sweep_columns() {
    let Some((ctx, loaded, weights, _projector)) = open_rig("sensenova decode sweep columns")
    else {
        return;
    };
    let card = open_card(&ctx, &loaded, &weights, CACHE_ROWS);
    let gib = card.step_weight_bytes() as f64 / 1e9;
    eprintln!("sweep reads {gib:.2} GB per pass: median and minimum of 5 groups of 5 sweeps");
    let spread = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0])
    };
    for ncols in [1, 2, 4, 8] {
        let (mid, min) = spread(&mut card.sweep_micros(ncols, 5, 5, false).unwrap());
        eprintln!(
            "sweep {ncols} column(s): median {mid:.0} us, min {min:.0} us = {:.0} GB/s; weight term {:.2} ms per token = {:.0} tok/s from this term alone",
            gib / (mid * 1e-6),
            mid * 1e-6 * 1e3 / ncols as f64,
            ncols as f64 / (mid * 1e-6),
        );
    }
    eprintln!(
        "one column, per weight shape: the default matvec against the dq route's f32 matvec, median and min of 5 groups of 5 sweeps"
    );
    for (shape, mut matvec, mut dq) in card.sweep_shape_micros(5, 5).unwrap() {
        let ((mm, mn), (dm, dn)) = (spread(&mut matvec), spread(&mut dq));
        eprintln!(
            "shape {shape}: matvec median {mm:.0} us, min {mn:.0} us; dq median {dm:.0} us, min {dn:.0} us"
        );
    }
}

// ---- The q8_1 activation step on the position probe's saved rows ----------------------

/// The rows of one file the position probe saved: little-endian f32, `width` to a row.
fn load_rows(dir: &str, name: &str, width: usize) -> Vec<Vec<f32>> {
    le_f32_vec(&std::fs::read(format!("{dir}/{name}.bin")).unwrap())
        .chunks_exact(width)
        .map(<[f32]>::to_vec)
        .collect()
}

/// The projections of `layer` that read the row under the post norm (`ffn`) or under the
/// mixer's norm: the tensor's name in the block and its CPU weight.
fn row_projections(layer: &Layer, ffn: bool) -> Vec<(&'static str, &GgufMatrix)> {
    if ffn {
        return vec![("ffn_gate", &layer.ffn_gate), ("ffn_up", &layer.ffn_up)];
    }
    match &layer.mixer {
        Mixer::Attn { q, k, v, .. } => vec![("attn_q", q), ("attn_k", k), ("attn_v", v)],
        Mixer::Delta {
            qkvz, beta_alpha, ..
        } => {
            vec![("attn_qkv_gate", qkvz), ("ssm_beta_alpha", beta_alpha)]
        }
    }
}

fn rms(row: &[f32]) -> f32 {
    (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt()
}

/// `b` against `a`: the relative root mean square of the gap and its relative largest value.
fn relative(a: &[f32], b: &[f32]) -> (f32, f32) {
    let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    (rms(&diff) / rms(a), max_abs_diff(a, b) / worst_abs(a))
}

/// The size of the q8_1 activation step on the rows the position probe saved, CPU only: the
/// projections of the two visits before the departure, over the f32 normed row and over the
/// same row after the quantizers' rule. The row is the traced residual after the visit before
/// it, the visit's input, under the mixer's norm or under the post norm. Under the post norm it
/// is a stand-in: the FFN reads the visit's input plus its mixer branch (a plain visit) or the
/// second router's output (an mHC visit), and an mHC visit's routed mixer input is not in the
/// trace either. The FFN lines measure the rule on that row, not the FFN's own step. One line
/// per projection.
#[test]
fn q8_1_activation_effect_on_the_saved_rows() {
    let Ok(dir) = std::env::var("SENSENOVA_PROBE_ROWS") else {
        eprintln!("skipped: set SENSENOVA_PROBE_ROWS to the position probe's saved rows");
        return;
    };
    let Some((_, weights)) = open_host() else {
        return;
    };
    let mut projector = weights.projector();
    let shape = weights.shape();
    for pos in [16, 15, 14] {
        for side in ["card", "ref"] {
            let trace = load_rows(&dir, &format!("visits-{side}-{pos}"), shape.hidden);
            for il in [10, 11] {
                let block = weights.plan().block(weights.plan().physical(il));
                let layer = &weights.layers()[block];
                for (ffn, norm) in [(false, &layer.attn_norm), (true, &layer.post_norm)] {
                    let row = rms_plain(&trace[2 * (il - 1) + 1], norm, shape.eps).unwrap();
                    let (stepped, scales) = cpu_q8_1(&row);
                    let (at, step) = scales
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    eprintln!(
                        "pos {pos} {side} visit {il:2} {}: max |x| {:6.1}; largest step {:.3} over values {}..{}",
                        if ffn {
                            "post norm (a stand-in row for the FFN)"
                        } else {
                            "mixer norm (a stand-in row on an mHC visit)"
                        },
                        worst_abs(&row),
                        step,
                        32 * at,
                        32 * at + 32
                    );
                    for (name, weight) in row_projections(layer, ffn) {
                        let exact = projector.linear(weight, &row).unwrap();
                        let (l2, max) =
                            relative(&exact, &projector.linear(weight, &stepped).unwrap());
                        eprintln!(
                            "  blk.{block}.{name:<16} q8_1 step: relative rms {l2:.4}, largest {max:.4}"
                        );
                    }
                }
            }
        }
    }
}

/// Anatomy, not a gate: which products carry the batched route's error. From one carried state
/// (16 tokens on the decoding routes) a 16-row chunk runs quantized with the weights of one
/// shape and type on the decoding routes, one class per run. Prints the relative error of
/// row 0 of the last residual against the all-exact chunk, and the mean over the visits.
#[test]
fn card_reports_which_products_carry_the_batched_error() {
    use crate::family::step::rows::exact_class;
    const PREFIX: usize = 16;
    const CHUNK: usize = 16;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova class anatomy") else {
        return;
    };
    let shape = *weights.shape();
    let vocab = shape.vocab as u32;
    let ids: Vec<u32> = (1..=(PREFIX + CHUNK) as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab)
        .collect();
    let mut carried = |exact_after: bool, rows: usize| -> Vec<Vec<f32>> {
        let mut card = open_card(&ctx, &loaded, &weights, PREFIX + CHUNK + 1);
        card.set_exact(true);
        for (pos, &token) in ids[..PREFIX].iter().enumerate() {
            let row = projector.rows(weights.token_embd(), &[token]).unwrap();
            card.prefill(&row, pos).unwrap();
        }
        card.stream().synchronize().unwrap();
        card.set_exact(exact_after);
        let embed = projector
            .rows(weights.token_embd(), &ids[PREFIX..PREFIX + rows])
            .unwrap();
        let mut trace = Vec::new();
        card.chunk_traced(&embed, PREFIX, &mut trace).unwrap();
        card.stream().synchronize().unwrap();
        trace
    };
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let rel = |a: &[f32], b: &[f32]| {
        let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        norm(&diff) / norm(b).max(1e-30)
    };
    let reference = carried(true, CHUNK);
    let (h, ff) = (shape.hidden, shape.feed_forward);
    let (q, kv) = (
        shape.heads_q * 2 * shape.head_dim,
        shape.heads_kv * shape.head_dim,
    );
    let classes = [
        ("none (all quantized)", None),
        ("delta inputs", Some((shape.qkvz_dim(), h, QuantType::Q6K))),
        (
            "delta logits",
            Some((2 * shape.delta_value_heads, h, QuantType::Q4K)),
        ),
        (
            "delta out, attention out",
            Some((h, shape.delta_inner(), QuantType::Q4K)),
        ),
        ("feed-forward gate, up", Some((ff, h, QuantType::Q4K))),
        ("feed-forward down", Some((h, ff, QuantType::Q6K))),
        ("attention q", Some((q, h, QuantType::Q4K))),
        ("attention k", Some((kv, h, QuantType::Q4K))),
        ("attention v", Some((kv, h, QuantType::Q6K))),
    ];
    eprintln!("class made exact             last-resid   mean-resid   mean-mixer");
    for (label, class) in classes {
        exact_class::set(class);
        let trace = carried(false, CHUNK);
        exact_class::set(None);
        let errors: Vec<f64> = trace
            .iter()
            .zip(&reference)
            .map(|(a, b)| rel(a, b))
            .collect();
        let mean = |odd: usize| {
            let picked: Vec<f64> = errors.iter().skip(odd).step_by(2).copied().collect();
            picked.iter().sum::<f64>() / picked.len() as f64
        };
        eprintln!(
            "{label:<27}  {:>10.3e}  {:>10.3e}  {:>10.3e}",
            errors[errors.len() - 1],
            mean(1),
            mean(0)
        );
    }
}

// ---- The reference walk over the quantized model's activations ----------------------------------

/// The reference walk as the card's decode step quantizes: every projection but the routers
/// reads the q8_1 step of its row ([`cpu_q8_1`]), as `decode_inner` feeds `matvec_native`. The
/// routers are F32 and read the normed row as it is; their handles are told by identity.
struct Q8Projector<'a> {
    plain: &'a mut GgufProjector,
    plain_weights: Vec<usize>,
    /// Projections behind the step, taken or not, and router calls that read the row.
    stepped: usize,
    routed: usize,
    /// Whether a projection takes the step; off, the walk through the wrapper is the
    /// reference walk.
    step: bool,
}

impl<'a> Q8Projector<'a> {
    fn new(plain: &'a mut GgufProjector, weights: &LoopWeights) -> Self {
        let plain_weights = weights
            .layers()
            .iter()
            .flat_map(|layer| layer.mhc_attn.iter().chain(&layer.mhc_ffn))
            .map(|router| std::ptr::from_ref(&router.weight) as usize)
            .collect();
        Q8Projector {
            plain,
            plain_weights,
            stepped: 0,
            routed: 0,
            step: true,
        }
    }
}

impl Projector for Q8Projector<'_> {
    type Weight = GgufMatrix;

    fn linear(&mut self, weight: &GgufMatrix, x: &[f32]) -> Result<Vec<f32>, EngError> {
        if self
            .plain_weights
            .contains(&(std::ptr::from_ref(weight) as usize))
        {
            self.routed += 1;
            return self.plain.linear(weight, x);
        }
        self.stepped += 1;
        if !self.step {
            return self.plain.linear(weight, x);
        }
        self.plain.linear(weight, &cpu_q8_1(x).0)
    }

    fn expert_linear(
        &mut self,
        stack: &GgufMatrix,
        expert: u32,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.plain.expert_linear(stack, expert, x)
    }

    fn rows(&mut self, table: &GgufMatrix, wanted: &[u32]) -> Result<Vec<f32>, EngError> {
        self.plain.rows(table, wanted)
    }
}

/// The prompt's positions 0 to 16 over `projector`: every position's logits row and every
/// visit's branch and residual row, each token at its own position into one fresh state, as the
/// position probe's reference went.
fn saved_prompt_walk<P: Projector<Weight = GgufMatrix>>(
    projector: &mut P,
    weights: &LoopWeights,
) -> (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>) {
    let mut state = LoopState::new(weights.shape(), weights.plan());
    (0..=16)
        .map(|pos| {
            let mut trace = Vec::new();
            let hidden = trunk_traced(
                projector,
                weights,
                &mut state,
                PROMPT[pos],
                pos as u32,
                &mut trace,
            )
            .unwrap();
            (logits(projector, weights, &hidden).unwrap(), trace)
        })
        .unzip()
}

/// The identity run: the wrapper with the step off is the reference walk. Through position 16
/// its logits rows and its visits must give the position probe's saved reference rows; then
/// whatever the emulated walk changes comes from the step alone. CPU only; needs the saved rows
/// and the model, and skips without them. About 36 min.
#[test]
fn identity_walk_is_the_reference_walk() {
    let Ok(dir) = std::env::var("SENSENOVA_PROBE_ROWS") else {
        eprintln!("skipped: set SENSENOVA_PROBE_ROWS to the position probe's saved rows");
        return;
    };
    let Some((_, weights)) = open_host() else {
        return;
    };
    let vocab = weights.shape().vocab;
    let hidden = weights.shape().hidden;
    let mut projector = weights.projector();
    let mut identity = Q8Projector::new(&mut projector, &weights);
    identity.step = false;
    let (rows, traces) = saved_prompt_walk(&mut identity, &weights);
    assert!(
        identity.stepped > 0 && identity.routed > 0,
        "the wrapper saw no projection"
    );
    let mut worst = 0.0f32;
    for pos in 12..=16 {
        let saved = load_rows(&dir, &format!("ref-{pos}"), vocab).remove(0);
        let diff = max_abs_diff(&saved, &rows[pos]);
        let visits = (14..=16).contains(&pos).then(|| {
            load_rows(&dir, &format!("visits-ref-{pos}"), hidden)
                .iter()
                .zip(&traces[pos])
                .map(|(a, b)| max_abs_diff(a, b))
                .fold(0.0, f32::max)
        });
        eprintln!(
            "pos {pos} identity walk against the saved reference row: max abs {diff:e}{}",
            visits.map_or_else(String::new, |v| format!("; over its visit rows {v:e}"))
        );
        worst = worst.max(diff).max(visits.unwrap_or(0.0));
    }
    assert!(
        worst < 1e-2,
        "the wrapper moved the reference: max abs {worst:e}"
    );
}

/// The reference walk over the quantized model's activations, CPU only, on the prompt the
/// position probe traced. If the card's departure at 16 is what the quantizers' step does to
/// this input, the emulated row stands as far from the reference as the card's; if it stands
/// with the reference, the card adds something the rule does not have. Reports, and saves its
/// logits rows as `emulated-{pos}` and its visits as `visits-emulated-{pos}` beside the others.
#[test]
fn emulated_walk_over_the_saved_prompt() {
    let Ok(dir) = std::env::var("SENSENOVA_PROBE_ROWS") else {
        eprintln!("skipped: set SENSENOVA_PROBE_ROWS to the position probe's saved rows");
        return;
    };
    let Some((_, weights)) = open_host() else {
        return;
    };
    let vocab = weights.shape().vocab;
    let mut projector = weights.projector();
    let mut emulated = Q8Projector::new(&mut projector, &weights);
    let (rows, traces) = saved_prompt_walk(&mut emulated, &weights);
    assert!(
        emulated.stepped > 0 && emulated.routed > 0,
        "the wrapper saw no projection"
    );
    eprintln!(
        "{} projections read the q8_1 step, {} router calls the row",
        emulated.stepped, emulated.routed
    );
    for pos in 12..=16 {
        let reference = load_rows(&dir, &format!("ref-{pos}"), vocab).remove(0);
        save_rows(&dir, &format!("emulated-{pos}"), one(&rows[pos]));
        save_rows(&dir, &format!("visits-emulated-{pos}"), &traces[pos]);
        let to_reference = max_abs_diff(&reference, &rows[pos]);
        let card = (14..=16)
            .contains(&pos)
            .then(|| load_rows(&dir, &format!("logits-card-{pos}"), vocab).remove(0));
        let to_card = match &card {
            Some(card) => format!(
                "{:9.4} (id {})",
                max_abs_diff(card, &rows[pos]),
                argmax(card)
            ),
            None => "        ---".to_string(),
        };
        eprintln!(
            "pos {pos:2} emulated against the reference row: max abs {to_reference:9.4} (ids reference {} emulated {}); against the card's row: {to_card}",
            argmax(&reference),
            argmax(&rows[pos])
        );
    }
}

/// One served request on the stepper the worker drives (`serve::CardStep`), walked the way the
/// session walks it: every prompt row but the last through `feed_rows`, then the pending token
/// and each drawn token through `logits`. Returns the rows of those steps.
fn served_request(card: &mut CardStep, drawn: &[u32]) -> Vec<Vec<f32>> {
    let (last, head) = PROMPT.split_last().expect("a non-empty prompt");
    card.reset().expect("the card resets");
    card.feed_rows(head).expect("the prompt rows");
    let mut rows = vec![card.logits(*last).expect("the pending token")];
    for &token in drawn {
        rows.push(card.logits(token).expect("a drawn token"));
    }
    rows
}

/// The served stepper against the direct walk: the prompt through the prefill and the pending
/// token through a decode step draw the walk's greedy ids, with the rows inside the gate of
/// [`card_prefill_matches_the_card_decode_walk`]; a card reset after a request is the fresh
/// card again, bits included.
#[test]
fn the_served_stepper_matches_the_direct_walk_and_resets_to_a_fresh_card() {
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova served stepper") else {
        return;
    };
    let (file, stepper_host) = open_host().expect("the rig opened the file");
    // Serving leaks the load for the process; the stepper's step borrows it the same way.
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let mut walked = open_card(&ctx, loaded, &weights, CACHE_ROWS);
    let step = open_card(&ctx, loaded, &weights, CACHE_ROWS);
    let model = looped(
        stepper_host.shape(),
        stepper_host.plan().visits(),
        stepper_host.rope(),
        crate::family::kv_format::policy::CheckpointIdentity::fixture(),
    );
    let mut card = CardStep::new(step, &file, &model).unwrap();

    // The oracle: the walk's row at every prompt position, then its greedy continuation.
    let h = weights.shape().hidden;
    let embed = projector.rows(weights.token_embd(), &PROMPT).unwrap();
    let mut oracle: Vec<Vec<f32>> = (0..PROMPT.len())
        .map(|pos| {
            walked.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
            drain_row(&ctx, &walked)
        })
        .collect();
    for pos in PROMPT.len()..PROMPT.len() + CONTINUE {
        let token = argmax(oracle.last().unwrap());
        let embed = projector.rows(weights.token_embd(), &[token]).unwrap();
        walked.decode(&embed, pos).unwrap();
        oracle.push(drain_row(&ctx, &walked));
    }
    let first_row = PROMPT.len() - 1;
    // The ids the walk draws from its last prompt row on: the stepper is fed these.
    let walk: Vec<u32> = oracle[..oracle.len() - 1]
        .iter()
        .skip(first_row)
        .map(|row| argmax(row))
        .collect();

    let first = served_request(&mut card, &walk);
    assert_eq!(card.fed(), PROMPT.len() + walk.len(), "every row consumed");
    assert_eq!(first.len(), walk.len() + 1);
    let mut worst = 0.0f32;
    for ((served, oracle_row), &drawn) in first.iter().zip(&oracle[first_row..]).zip(&walk) {
        assert_eq!(
            argmax(served),
            argmax(oracle_row),
            "the served row draws the walk's id"
        );
        assert_eq!(drawn, argmax(oracle_row), "the walk fed the stepper");
        worst = worst.max(max_abs_diff(served, oracle_row));
    }
    eprintln!("served stepper: worst row diff against the walk {worst:.4}");
    assert!(
        worst.is_finite() && worst < 16.0,
        "the served rows diverged from the walk: worst {worst:.4}"
    );

    // The next request on the same card: the reset returns it to the fresh card.
    let second = served_request(&mut card, &walk);
    assert_eq!(second, first, "a reset card is not the fresh card");

    // The reset clears through stream-ordered fills on the step's stream, never through a host
    // upload: one reset adds fills to the observer and no ranged upload.
    let total = |counts: std::collections::BTreeMap<usize, usize>| counts.values().sum::<usize>();
    let before = ctx.buffer_requests();
    card.reset().expect("the card resets");
    let after = ctx.buffer_requests();
    let fills = total(after.memsets) - total(before.memsets);
    let uploads = total(after.ranged_h2d) - total(before.ranged_h2d);
    assert!(
        fills > 0 && uploads == 0,
        "a reset must fill on the stream and upload nothing: {fills} fills, {uploads} uploads"
    );
}

/// A decode step is a chunk of one row: after the same 512-token prompt on two cards, 64 greedy
/// steps through `decode` on one and through a one-row `prefill` on the other give the same
/// logits bits. Reports the time of a step on both entries. With `SENSENOVA_ROWS_OUT` set,
/// writes the logits rows of both to `<that path>.walk` and `<that path>.chunk` as
/// little-endian f32, for a byte comparison between two builds.
#[test]
fn card_chunk_of_one_against_the_decode_walk() {
    const PROMPT_TOKENS: usize = 512;
    const STEPS: usize = 64;
    let Some((ctx, loaded, weights, mut projector)) = open_rig("sensenova chunk of one") else {
        return;
    };
    let vocab = weights.shape().vocab;
    let ids: Vec<u32> = (1..=PROMPT_TOKENS as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) >> 7)
        .map(|id| id % vocab as u32)
        .collect();
    let embed = projector.rows(weights.token_embd(), &ids).unwrap();
    let cache = PROMPT_TOKENS + STEPS + 1;
    let mut walked = open_card(&ctx, &loaded, &weights, cache);
    let mut chunked = open_card(&ctx, &loaded, &weights, cache);
    walked.prefill(&embed, 0).unwrap();
    chunked.prefill(&embed, 0).unwrap();
    let mut token = argmax(&drain_row(&ctx, &walked));
    assert_eq!(token, argmax(&drain_row(&ctx, &chunked)));
    let (mut walk_ms, mut chunk_ms, mut worst) = (Vec::new(), Vec::new(), 0.0f32);
    let mut differing = 0;
    let (mut walk_rows, mut chunk_rows) = (Vec::new(), Vec::new());
    for step in 0..STEPS {
        let pos = PROMPT_TOKENS + step;
        let row = projector.rows(weights.token_embd(), &[token]).unwrap();
        let t0 = std::time::Instant::now();
        walked.decode(&row, pos).unwrap();
        let a = drain_row(&ctx, &walked);
        walk_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let t0 = std::time::Instant::now();
        chunked.prefill(&row, pos).unwrap();
        let b = drain_row(&ctx, &chunked);
        chunk_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        worst = worst.max(max_abs_diff(&a, &b));
        walk_rows.extend(a.iter().flat_map(|v| v.to_le_bytes()));
        chunk_rows.extend(b.iter().flat_map(|v| v.to_le_bytes()));
        if argmax(&a) != argmax(&b) {
            differing += 1;
        }
        token = argmax(&a);
    }
    // The median leaves out the two steps that load the kernels and record the step.
    let median = |ms: &mut Vec<f64>| {
        ms.sort_by(f64::total_cmp);
        ms[ms.len() / 2]
    };
    let (walk, chunk) = (median(&mut walk_ms), median(&mut chunk_ms));
    eprintln!(
        "decode step, replayed {walk:.2} ms ({:.1} tok/s) | launched as a chunk of one {chunk:.2} ms ({:.1} tok/s) | medians of {STEPS} | worst |diff| {worst:.4} | differing ids {differing} of {STEPS}",
        1e3 / walk,
        1e3 / chunk,
    );
    assert!(
        walked.replayed(),
        "the decode steps did not replay a record"
    );
    if let Ok(out) = std::env::var("SENSENOVA_ROWS_OUT") {
        std::fs::write(format!("{out}.walk"), &walk_rows).unwrap();
        std::fs::write(format!("{out}.chunk"), &chunk_rows).unwrap();
    }
    assert!(
        walk_rows == chunk_rows,
        "a one-row chunk and a decode step differ: worst |diff| {worst}"
    );
}

#[test]
fn dormant_loopstep_arm_d_exactness_cancellation_and_graph_replay() {
    use crate::family::project::cuda::{CudaWeight, CudaWeights};
    use crate::family::step::dormant_exec::{DormantExecConfig, DormantMode};
    use crate::family::step::loop_shape::{LoopShape, RopePlan};
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::trunk_recipe::{Blocks, Model, Visit, every_nth_attends};
    use crate::kernels::cuda::QuantTensor;
    use crate::weights::GgufType;

    if !device_present("dormant_loopstep_arm_d_exactness_cancellation_and_graph_replay") {
        return;
    }

    const HIDDEN: usize = 256;
    const FF: usize = 512;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const HD: usize = 256;
    const VOCAB: usize = 256;
    const CACHE_ROWS: usize = 1536;

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn q8_0_weight(
        ctx: &CudaContext,
        name: &str,
        rows: usize,
        k: usize,
        seed: u64,
        scale: f32,
    ) -> CudaWeight {
        let blocks_per_row = k / 32;
        let row_bytes = blocks_per_row * 34;
        let source_len = rows * row_bytes;
        let mut data = vec![0u8; source_len];
        let mut rng = seed;
        let scale_bits = half::f16::from_f32(scale).to_le_bytes();
        for row in 0..rows {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * 34;
                data[off..off + 2].copy_from_slice(&scale_bits);
                for j in 0..32 {
                    let q = (lcg_f32(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                    data[off + 2 + j] = q as u8;
                }
            }
        }
        let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
            dst.copy_from_slice(&data[at..at + dst.len()]);
            Ok(())
        };
        let weight = ctx
            .upload_native(
                QuantTensor {
                    name: "synth",
                    ty: GgufType::Q80,
                    n_rows: rows,
                    k,
                    source_len,
                },
                1 << 20,
                &mut read,
            )
            .unwrap();
        CudaWeight::Native {
            name: name.to_owned(),
            weight,
        }
    }

    fn raw_f32(ctx: &CudaContext, name: &str, vals: &[f32]) -> CudaWeight {
        let bytes = le_f32(vals);
        CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F32,
            buffer: ctx.upload(&bytes).unwrap(),
        }
    }

    let ctx = Rc::new(CudaContext::new().unwrap());
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
        heads_q: HQ,
        heads_kv: HKV,
        head_dim: HD,
        delta_key_heads: 2,
        delta_key_dim: 128,
        delta_value_heads: 4,
        delta_value_dim: 128,
        conv_kernel: 4,
        vocab: VOCAB,
        context: CACHE_ROWS,
        eps: 1e-6,
    };
    let visits: Vec<Visit> = every_nth_attends(4, 4);
    let model = Model {
        family: "sensenova",
        identity: crate::family::kv_format::policy::CheckpointIdentity::fixture(),
        shape,
        visits,
        blocks: Blocks {
            split_delta_inputs: false,
            experts: false,
        },
        experts: None,
        rope: RopePlan {
            dims: 64,
            sections: [32, 0, 0, 0],
            freq_base: 10000.0,
            factor: 1.0,
            original_context: CACHE_ROWS,
        },
    };
    let routing = crate::family::step::loop_step::step::Routing {
        pre_scale: 1.0,
        iterations: 1,
        fixed_identity: false,
    };

    let mut weights_vec = Vec::new();
    let ones_h = vec![1.0_f32; HIDDEN];
    let ones_hd = vec![1.0_f32; HD];
    let ones_vd = vec![1.0_f32; shape.delta_value_dim];
    weights_vec.push(q8_0_weight(&ctx, "output.weight", VOCAB, HIDDEN, 101, 0.01));
    weights_vec.push(raw_f32(&ctx, "output_norm.weight", &ones_h));
    for b in 0..4usize {
        let stem = format!("blk.{b}");
        weights_vec.push(raw_f32(&ctx, &format!("{stem}.attn_norm.weight"), &ones_h));
        weights_vec.push(raw_f32(
            &ctx,
            &format!("{stem}.post_attention_norm.weight"),
            &ones_h,
        ));
        weights_vec.push(q8_0_weight(
            &ctx,
            &format!("{stem}.ffn_gate.weight"),
            FF,
            HIDDEN,
            200 + b as u64,
            0.002,
        ));
        weights_vec.push(q8_0_weight(
            &ctx,
            &format!("{stem}.ffn_up.weight"),
            FF,
            HIDDEN,
            300 + b as u64,
            0.002,
        ));
        weights_vec.push(q8_0_weight(
            &ctx,
            &format!("{stem}.ffn_down.weight"),
            HIDDEN,
            FF,
            400 + b as u64,
            0.002,
        ));
        if b < 3 {
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_qkv_gate.weight"),
                shape.qkvz_dim(),
                HIDDEN,
                500 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ssm_beta_alpha.weight"),
                2 * shape.delta_value_heads,
                HIDDEN,
                600 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ssm_out.weight"),
                HIDDEN,
                shape.delta_inner(),
                700 + b as u64,
                0.002,
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.ssm_conv1d.weight"),
                &vec![0.1_f32; shape.conv_dim() * shape.conv_kernel],
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.ssm_a"),
                &vec![-0.2_f32; shape.delta_value_heads],
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.ssm_dt.bias"),
                &vec![0.05_f32; shape.delta_value_heads],
            ));
            weights_vec.push(raw_f32(&ctx, &format!("{stem}.ssm_norm.weight"), &ones_vd));
        } else {
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_q.weight"),
                2 * HQ * HD,
                HIDDEN,
                801,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_k.weight"),
                HKV * HD,
                HIDDEN,
                802,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_v.weight"),
                HKV * HD,
                HIDDEN,
                803,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_output.weight"),
                HIDDEN,
                HQ * HD,
                804,
                0.001,
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.attn_q_norm.weight"),
                &ones_hd,
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.attn_k_norm.weight"),
                &ones_hd,
            ));
        }
    }
    let loaded = CudaWeights::from_weights(weights_vec).unwrap();

    let mut rng = 0x9988_7766_5544_3322_u64;
    let total_tokens = 1280;
    let embed_all: Vec<f32> = (0..total_tokens * HIDDEN)
        .map(|_| 0.25 * lcg_f32(&mut rng))
        .collect();
    let row_of = |pos: usize| &embed_all[pos * HIDDEN..(pos + 1) * HIDDEN];

    let spill_dir_d = tempfile::tempdir().unwrap();
    let cfg_exact = DormantExecConfig {
        mode: DormantMode::Exact,
        block_tokens: 128,
        sink_blocks: 1,
        recent_blocks: 2,
        low_watermark_blocks: 4,
        high_watermark_blocks: 6,
        top_k: 128,
        adaptive_every: 0,
        min_top_k: 128,
        max_top_k: 512,
        target_mass: 0.97,
        rank: 16,
        sink: 4,
        recent: 64,
        ema_decay: 0.75,
        stall_threshold: 0.10,
        zero_evicted: true,
        compact_vram: false,
        host_attn: false,
        sparse_prefill: false,
        block_sketch: false,
        block_only: false,
        block_sketch_sub_tokens: 0,
        prefill_cold_blocks: 64,
        park_budget_bytes: 256 * 1024,
        nvme_dir: Some(spill_dir_d.path().join("spill")),
        nvme_max_bytes: None,
        peer: None,
    };

    // Dormant recall requires unrotated KV. Don't let the dense oracle auto-select
    // Hadamard on eligible GPUs: that changes quantization before any eviction.
    let mut arm_b = LoopStep::open_model_with_kv_pair(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        CACHE_ROWS,
        crate::family::kv_format::KvPlanePair::INT8_G32,
        crate::family::kv_format::KvTransformMeta::NONE,
    )
    .unwrap();
    let mut arm_d = LoopStep::open_model_with_dormant(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        CACHE_ROWS,
        true,
        Some(cfg_exact.clone()),
    )
    .unwrap();

    assert_eq!(arm_b.kv_format_label(), arm_d.kv_format_label());
    assert_eq!(arm_b.kv_transform(), arm_d.kv_transform());
    // 1. Short decode checks CUDA Graph replay in graph-eligible regime (pos < sink + recent).
    for pos in 0..4usize {
        arm_d.decode(row_of(pos), pos).unwrap();
    }
    arm_d.stream().synchronize().unwrap();
    assert!(
        arm_d.replayed(),
        "Arm D must replay CUDA graph in short graph-eligible regime"
    );
    arm_d.reset().unwrap();

    // 2. Multi-cycle lifecycle: Arm D (evict + zero + NVMe spill + recall) == Arm B bit-for-bit.
    arm_b.prefill(&embed_all[..896 * HIDDEN], 0).unwrap();
    arm_d.prefill(&embed_all[..896 * HIDDEN], 0).unwrap();
    let kept_b = arm_b.keep(896).unwrap();
    let kept_d = arm_d.keep(896).unwrap();

    // Continue prefill to 1024 (triggers eviction #1 in Arm D).
    arm_b
        .prefill(&embed_all[896 * HIDDEN..1024 * HIDDEN], 896)
        .unwrap();
    arm_d
        .prefill(&embed_all[896 * HIDDEN..1024 * HIDDEN], 896)
        .unwrap();

    // Cycle 1 decode 1024..1160 (triggers restoration #1 at 1024 and eviction #2 at 1152).
    for pos in 1024..1160usize {
        arm_b.decode(row_of(pos), pos).unwrap();
        arm_d.decode(row_of(pos), pos).unwrap();
        let lb = drain_row(&ctx, &arm_b);
        let ld = drain_row(&ctx, &arm_d);
        assert!(
            !arm_d.replayed(),
            "Arm D must not attempt graph replay past high watermark"
        );
        assert_eq!(
            max_abs_diff(&lb, &ld),
            0.0,
            "Cycle 1 Arm D vs Arm B mismatch at pos {pos}"
        );
    }

    // Simulate cancellation and prefix reuse via put_back(896).
    arm_b.put_back(&kept_b).unwrap();
    arm_d.put_back(&kept_d).unwrap();

    // Cycle 2 branch decode 896..1200 (crosses 1024 eviction #3 -> restoration #2 -> 1152 eviction #4 -> restoration #3).
    for pos in 896..1200usize {
        // Flip embedding slightly on branch to test fresh path after cancellation.
        let mut branch_row = row_of(pos).to_vec();
        branch_row[0] *= -1.0;
        arm_b.decode(&branch_row, pos).unwrap();
        arm_d.decode(&branch_row, pos).unwrap();
        let lb = drain_row(&ctx, &arm_b);
        let ld = drain_row(&ctx, &arm_d);
        assert_eq!(
            max_abs_diff(&lb, &ld),
            0.0,
            "Cycle 2 post-put_back Arm D vs Arm B mismatch at pos {pos}"
        );
    }

    let rep_d = arm_d.dormant_report().unwrap();
    assert!(
        rep_d.blocks_demoted > 0,
        "expected demotions in Arm D: {rep_d:?}"
    );
    assert!(
        rep_d.blocks_promoted > 0,
        "expected promotions in Arm D: {rep_d:?}"
    );
    assert!(
        rep_d.nvme_write_bytes > 0,
        "expected NVMe writes in Arm D: {rep_d:?}"
    );
    assert!(
        rep_d.nvme_read_bytes > 0,
        "expected NVMe reads in Arm D: {rep_d:?}"
    );

    arm_d.reset().unwrap();
    for pos in 0..4usize {
        arm_d.decode(row_of(pos), pos).unwrap();
    }
    arm_d.stream().synchronize().unwrap();
    assert!(
        arm_d.replayed(),
        "Arm D must re-enable CUDA graph replay after reset()"
    );
    drop(arm_d);
    drop(arm_b);

    // 3. Arm C (Sparse + compact_vram = true) lifecycle, compaction, and NVMe spill.
    let spill_dir_c = tempfile::tempdir().unwrap();
    let cfg_sparse = DormantExecConfig {
        mode: DormantMode::Sparse,
        compact_vram: true,
        nvme_dir: Some(spill_dir_c.path().join("spill")),
        ..cfg_exact
    };
    let mut arm_c = LoopStep::open_model_with_dormant(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        CACHE_ROWS,
        true,
        Some(cfg_sparse),
    )
    .unwrap();
    arm_c.prefill(&embed_all[..896 * HIDDEN], 0).unwrap();
    let kept_c = arm_c.keep(896).unwrap();
    arm_c
        .prefill(&embed_all[896 * HIDDEN..1024 * HIDDEN], 896)
        .unwrap();
    for pos in 1024..1040usize {
        arm_c.decode(row_of(pos), pos).unwrap();
        let lc = drain_row(&ctx, &arm_c);
        assert!(
            worst_abs(&lc).is_finite(),
            "Arm C produced non-finite logits at pos {pos}"
        );
    }
    let rep_c = arm_c.dormant_report().unwrap();
    assert!(
        rep_c.compacted,
        "Arm C must compact KV pool past high watermark"
    );
    assert!(
        rep_c.hot_kv_bytes < rep_c.dense_kv_bytes,
        "Arm C hot_kv_bytes ({}) must be below dense_kv_bytes ({})",
        rep_c.hot_kv_bytes,
        rep_c.dense_kv_bytes
    );
    assert!(rep_c.blocks_demoted > 0);
    assert!(rep_c.nvme_write_bytes > 0);
    assert!(rep_c.chosen_topk_mean > 0.0);

    // Cancel and put_back(896) on compacted Arm C, then decode and reset.
    arm_c.put_back(&kept_c).unwrap();
    for pos in 896..1032usize {
        arm_c.decode(row_of(pos), pos).unwrap();
        let lc = drain_row(&ctx, &arm_c);
        assert!(worst_abs(&lc).is_finite());
    }
    arm_c.reset().unwrap();
    for pos in 0..4usize {
        arm_c.decode(row_of(pos), pos).unwrap();
    }
    arm_c.stream().synchronize().unwrap();
    assert!(
        arm_c.replayed(),
        "Arm C must replay CUDA graph after reset()"
    );
}

#[test]
#[ignore = "full-model card benchmark: DORMANT_BENCH_GGUF, DORMANT_BENCH_TOKENIZER, DORMANT_BENCH_OUT_JSON, optional DORMANT_BENCH_CONTEXTS, DORMANT_BENCH_DECODE_STEPS"]
fn card_dormant_multicontext_needle_itl_and_memory_bench() {
    use crate::family::mem::process_resident_bytes;
    use crate::family::project::Projector;
    use crate::family::project::gguf::{GgufMatrix, GgufProjector};
    use crate::family::qwen::recipe::model_of;
    use crate::family::step::loop_step::serve::load_model;
    use crate::family::step::loop_step::step::LoopStep;
    use crate::weights::{GgufLimits, GgufWeights};
    use std::time::Instant;

    if !device_present("card_dormant_multicontext_needle_itl_and_memory_bench") {
        return;
    }

    let gguf_path = std::env::var("DORMANT_BENCH_GGUF").expect("DORMANT_BENCH_GGUF must be set");
    let tok_path =
        std::env::var("DORMANT_BENCH_TOKENIZER").expect("DORMANT_BENCH_TOKENIZER must be set");
    let out_json =
        std::env::var("DORMANT_BENCH_OUT_JSON").expect("DORMANT_BENCH_OUT_JSON must be set");
    let contexts: Vec<usize> = std::env::var("DORMANT_BENCH_CONTEXTS")
        .unwrap_or_else(|_| "32768,65536,131072,262144".to_owned())
        .split(',')
        .map(|s| s.trim().parse::<usize>().expect("valid context integer"))
        .collect();
    let decode_steps: usize = std::env::var("DORMANT_BENCH_DECODE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let needle_depth_pct: usize = std::env::var("DORMANT_BENCH_NEEDLE_PCT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15);

    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).expect("load tokenizer.json");
    let file = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&gguf_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open GGUF"),
    );
    let (model, routing) = model_of(&file).expect("model_of");
    let ctx = Rc::new(CudaContext::new().expect("CudaContext"));
    let loaded = load_model(&ctx, &file, &model).expect("load_model");
    let mut projector = GgufProjector::new(Arc::clone(&file));
    let embd = GgufMatrix::new(
        file.header(),
        "token_embd.weight",
        model.shape.vocab,
        model.shape.hidden,
    )
    .expect("token_embd");

    let filler_sentence = "The distributed storage controller inspects local slab boundaries, validates block checksums across device streams, and records deterministic allocation telemetry for every scheduler epoch. ";
    let filler_ids: Vec<u32> = tokenizer
        .encode(filler_sentence, false)
        .expect("encode filler")
        .get_ids()
        .to_vec();
    let needle_primary = "\n[AUDIT RECORD node_alpha_primary]: The verification code for node alpha_primary is 58294176.\n";
    let needle_mid =
        "\n[AUDIT RECORD node_beta_mid]: The verification code for node beta_mid is 19402837.\n";
    let needle_late = "\n[AUDIT RECORD node_gamma_late]: The verification code for node gamma_late is 73619045.\n";
    let query_suffix = "\nQuestion: What is the verification code for node alpha_primary?\nAnswer: The verification code for node alpha_primary is ";
    let target_answer = "58294176";

    let primary_ids: Vec<u32> = tokenizer
        .encode(needle_primary, false)
        .unwrap()
        .get_ids()
        .to_vec();
    let mid_ids: Vec<u32> = tokenizer
        .encode(needle_mid, false)
        .unwrap()
        .get_ids()
        .to_vec();
    let late_ids: Vec<u32> = tokenizer
        .encode(needle_late, false)
        .unwrap()
        .get_ids()
        .to_vec();
    let query_ids: Vec<u32> = tokenizer
        .encode(query_suffix, false)
        .unwrap()
        .get_ids()
        .to_vec();
    let answer_ids: Vec<u32> = tokenizer
        .encode(target_answer, false)
        .unwrap()
        .get_ids()
        .to_vec();

    let kv_format_env = std::env::var("FIFI_STEP_KV_FORMAT").unwrap_or_else(|_| "f16".into());
    let dormant_armed = std::env::var("FIFI_KV_DORMANT_RECALL").as_deref() == Ok("1");
    let dormant_mode_env =
        std::env::var("FIFI_KV_DORMANT_MODE").unwrap_or_else(|_| "sparse".into());

    let percentile_f64 = |sorted: &[f64], q: f64| -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() as f64 - 1.0) * q).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };

    let mut results = Vec::new();
    for &ctx_tokens in &contexts {
        let prompt_body_len = ctx_tokens.saturating_sub(query_ids.len());
        let p_primary = (prompt_body_len * needle_depth_pct / 100)
            .min(prompt_body_len.saturating_sub(primary_ids.len()));
        let p_mid = (prompt_body_len * 50 / 100).min(prompt_body_len.saturating_sub(mid_ids.len()));
        let p_late =
            (prompt_body_len * 85 / 100).min(prompt_body_len.saturating_sub(late_ids.len()));

        let mut prompt_ids = Vec::with_capacity(ctx_tokens);
        while prompt_ids.len() < prompt_body_len {
            let cur = prompt_ids.len();
            if cur >= p_primary && cur < p_primary + primary_ids.len() {
                prompt_ids.extend_from_slice(&primary_ids);
                continue;
            }
            if cur >= p_mid && cur < p_mid + mid_ids.len() {
                prompt_ids.extend_from_slice(&mid_ids);
                continue;
            }
            if cur >= p_late && cur < p_late + late_ids.len() {
                prompt_ids.extend_from_slice(&late_ids);
                continue;
            }
            let take = filler_ids.len().min(prompt_body_len - cur);
            prompt_ids.extend_from_slice(&filler_ids[..take]);
        }
        prompt_ids.truncate(prompt_body_len);
        prompt_ids.extend_from_slice(&query_ids);
        let prompt_len = prompt_ids.len();

        let cap_rows = prompt_len + decode_steps + 16;
        let mut step = match LoopStep::open_model(ctx.clone(), &loaded, &model, routing, cap_rows) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("bench ctx={ctx_tokens}: open refused ({e:?})");
                results.push(serde_json::json!({
                    "ctx_tokens": ctx_tokens,
                    "prompt_len": prompt_len,
                    "status": "oom_refused",
                    "error": e.describe(),
                }));
                continue;
            }
        };

        let t_pre = Instant::now();
        let mut pos = 0usize;
        for chunk in prompt_ids.chunks(16_384) {
            let emb = projector.rows(&embd, chunk).expect("embed chunk");
            step.prefill(&emb, pos).expect("prefill");
            pos += chunk.len();
        }
        step.stream().synchronize().expect("sync prefill");
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_s = (prompt_len as f64) / (prefill_ms / 1000.0);

        let kept = step.keep(prompt_len).expect("keep prompt");
        let prefill_logits = download_f32(&ctx, step.logits_row()).expect("logits");
        let mut next_tok = argmax(&prefill_logits);
        let mut generated_ids = Vec::with_capacity(decode_steps);
        let mut itl_ms = Vec::with_capacity(decode_steps);

        for d in 0..decode_steps {
            generated_ids.push(next_tok);
            let row = projector.rows(&embd, &[next_tok]).expect("embed decode");
            let t0 = Instant::now();
            step.decode(&row, prompt_len + d).expect("decode");
            step.stream().synchronize().expect("sync decode");
            itl_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let cur_logits = download_f32(&ctx, step.logits_row()).expect("logits");
            next_tok = argmax(&cur_logits);
        }

        let generated_text = tokenizer
            .decode(&generated_ids, true)
            .expect("decode generated");
        let exact_needle_match = generated_text.contains(target_answer);

        // Exact teacher-forced mean NLL on all needle value tokens starting from prompt_len.
        step.put_back(&kept).expect("put_back for NLL");
        let mut nll_sum = 0.0_f64;
        for (i, &target_tok) in answer_ids.iter().enumerate() {
            let logits = if i == 0 {
                prefill_logits.clone()
            } else {
                let row = projector
                    .rows(&embd, &[answer_ids[i - 1]])
                    .expect("embed answer tok");
                step.decode(&row, prompt_len + i - 1).expect("decode tf");
                drain_row(&ctx, &step)
            };
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let log_z = max_l
                + logits
                    .iter()
                    .map(|&v| ((v as f64) - max_l).exp())
                    .sum::<f64>()
                    .ln();
            let target_l = logits[target_tok as usize] as f64;
            nll_sum += log_z - target_l;
        }
        let needle_mean_nll = nll_sum / (answer_ids.len().max(1) as f64);

        let mut sorted_itl = itl_ms.clone();
        sorted_itl.sort_by(f64::total_cmp);
        let itl_ms_mean = itl_ms.iter().sum::<f64>() / (itl_ms.len().max(1) as f64);
        let decode_tok_s = 1000.0 / itl_ms_mean.max(1e-9);
        let mem_info = ctx.memory_info().expect("memory_info");
        let vram_used_mib = ((mem_info.total - mem_info.free) as f64) / (1024.0 * 1024.0);
        let vram_free_mib = (mem_info.free as f64) / (1024.0 * 1024.0);
        let host_rss_mib = (process_resident_bytes() as f64) / (1024.0 * 1024.0);
        let dormant_report = step.dormant_report().map(|r| r.to_json_value());

        let record = serde_json::json!({
            "ctx_tokens": ctx_tokens,
            "prompt_len": prompt_len,
            "status": "ok",
            "kv_format": kv_format_env,
            "dormant_armed": dormant_armed,
            "dormant_mode": if dormant_armed { dormant_mode_env.as_str() } else { "off" },
            "needle_depth_pct": needle_depth_pct,
            "exact_needle_match": exact_needle_match,
            "needle_mean_nll": needle_mean_nll,
            "generated_preview": generated_text.chars().take(120).collect::<String>(),
            "prefill_ms": prefill_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_steps": decode_steps,
            "decode_tok_s": decode_tok_s,
            "itl_ms_mean": itl_ms_mean,
            "itl_ms_p50": percentile_f64(&sorted_itl, 0.50),
            "itl_ms_p95": percentile_f64(&sorted_itl, 0.95),
            "itl_ms_p99": percentile_f64(&sorted_itl, 0.99),
            "vram_used_mib": vram_used_mib,
            "vram_free_mib": vram_free_mib,
            "host_rss_mib": host_rss_mib,
            "dormant": dormant_report,
        });
        eprintln!("DORMANT_BENCH {}", record);
        results.push(record);
    }

    let payload = serde_json::json!({
        "gguf": gguf_path,
        "kv_format": kv_format_env,
        "dormant_armed": dormant_armed,
        "dormant_mode": if dormant_armed { dormant_mode_env.as_str() } else { "off" },
        "results": results,
    });
    std::fs::write(&out_json, serde_json::to_string_pretty(&payload).unwrap())
        .expect("write DORMANT_BENCH_OUT_JSON");
}

/// End-to-end RTX 3090 release benchmark sweep for SenseNova-Loop-9B + DFlash2:
/// compares draft-off (with CUDA Graph replay enabled), fixed draft depths `k = 1, 2, 3, 4, 5, 7`,
/// and adaptive `VerifyCostModel` across code, prose, and math prompts.
///
/// Verifies 100% deterministic token-for-token greedy parity against draft-off, CUDA Graph replay
/// on draft-off, peak VRAM, separate draft ms and verify ms, per-position acceptance `p0..p6`, and
/// sustained end-to-end generated tok/s.
#[test]
#[ignore = "requires SENSENOVA_GGUF and FIFI_TEST_SENSENOVA_DFLASH2_GGUF on GPU"]
fn sensenova_dflash2_depth_sweep() {
    use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
    use crate::family::session::DecodeSession;
    use crate::family::step::spec_host::{
        Dflash2ServeOptions, Dflash2TapMode, open_dflash2_executor,
    };
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let Some(target_path) = std::env::var_os("SENSENOVA_GGUF") else {
        panic!("set SENSENOVA_GGUF to SenseNova-Loop-9B GGUF");
    };
    let Some(drafter_path) = std::env::var_os("FIFI_TEST_SENSENOVA_DFLASH2_GGUF") else {
        panic!("set FIFI_TEST_SENSENOVA_DFLASH2_GGUF to SenseNova-Loop-9B DFlash2 GGUF");
    };
    if !device_present("sensenova_dflash2_depth_sweep") {
        panic!("CUDA device not present");
    }

    let gen_tokens: u32 = std::env::var("FIFI_SWEEP_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let tap_mode = match std::env::var("FIFI_SENSENOVA_DFLASH2_TAP_MODE")
        .ok()
        .as_deref()
    {
        Some("post") => Dflash2TapMode::Post,
        _ => Dflash2TapMode::Pre,
    };

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open target gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let bundle = bundle_from_gguf(std::path::Path::new(&target_path)).expect("gguf tokenizer");
    let tok = bundle.tokenizer();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = model.shape.vocab;
    let hidden = model.shape.hidden;

    let prompts: [(&str, &str); 3] = [
        (
            "code",
            "Write a clean, well-documented Python implementation of an LRU cache using a doubly linked list and hash map with O(1) get and put operations:\n\n```python\n",
        ),
        (
            "prose",
            "Explain in clear technical prose how modern out-of-order CPU pipelines use reorder buffers, reservation stations, and register renaming to eliminate false data hazards while preserving precise exceptions:\n\n",
        ),
        (
            "math",
            "Solve step by step: A train leaves station A at 8:00 AM traveling at 75 km/h toward station B, 420 km away. At 8:40 AM, a second train leaves station B toward station A at 95 km/h. At what exact time do the two trains meet, and how far from station A?\n\nSolution:\n",
        ),
    ];
    let encoded_prompts: Vec<(&str, Vec<u32>)> = prompts
        .iter()
        .map(|(cat, text)| (*cat, tok.encode(text).expect("encode prompt")))
        .collect();
    let max_prompt = encoded_prompts
        .iter()
        .map(|(_, ids)| ids.len())
        .max()
        .unwrap_or(64);
    let cache_rows = max_prompt + gen_tokens as usize + 32;

    let epoch_ms = || -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    };

    // 1. Draft-off baseline via CardStep (with on-device EmbedTable + CUDA Graph replay).
    let mut baseline_tokens: Vec<Vec<u32>> = Vec::new();
    let mut baseline_per_cat = Vec::new();
    let (baseline_tok_s, baseline_replayed, baseline_vram_mib, baseline_t0_ms, baseline_t1_ms) = {
        let step = LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
            .expect("open baseline step");
        let card = CardStep::new(step, &gguf, &model).expect("card step");
        assert!(
            card.picks_on_device(),
            "baseline CardStep should pick on device"
        );
        let mut exec = SerialDecode::new(card, eos.clone(), vocab, cache_rows);

        // Warmup 8 tokens on first prompt to record CUDA graph before timed runs.
        {
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            exec.prefill(&mut st, &encoded_prompts[0].1).unwrap();
            let mut gstate = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(8);
            while exec.decode(&mut st, &mut gstate).unwrap().finish.is_none() {}
        }

        let cfg_t0 = epoch_ms();
        let mut total_gen = 0usize;
        let mut total_decode_sec = 0.0f64;
        for (cat, ids) in &encoded_prompts {
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            exec.prefill(&mut st, ids).unwrap();
            let mut gstate =
                GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
            let mut out = Vec::new();
            let t0 = std::time::Instant::now();
            loop {
                let batch = exec.decode(&mut st, &mut gstate).unwrap();
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            let sec = t0.elapsed().as_secs_f64();
            let tok_s = out.len() as f64 / sec.max(1e-9);
            total_gen += out.len();
            total_decode_sec += sec;
            baseline_per_cat.push(serde_json::json!({
                "category": cat,
                "tokens": out.len(),
                "decode_sec": sec,
                "tok_s": tok_s,
            }));
            baseline_tokens.push(out);
        }
        let cfg_t1 = epoch_ms();
        let info = ctx.memory_info().expect("memory_info");
        let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
        let replayed = exec.step().token_step_replayed();
        assert!(
            replayed,
            "draft-off CardStep baseline did not replay CUDA graph"
        );
        let tok_s = total_gen as f64 / total_decode_sec.max(1e-9);
        (tok_s, replayed, used_mib, cfg_t0, cfg_t1)
    };
    eprintln!(
        "baseline (draft-off, CUDA graph): {:.2} tok/s | vram={:.1} MiB | replayed={}",
        baseline_tok_s, baseline_vram_mib, baseline_replayed
    );

    // 2. Either matched 4-way A/B (`FIFI_SWEEP_MODE=ab`) or full fixed-k + adaptive sweep.
    let ab_mode = std::env::var("FIFI_SWEEP_MODE")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("ab"));
    let configs: Vec<(&str, usize, bool, bool)> = if ab_mode {
        vec![
            ("k=3-eager", 3, false, false),
            ("k=3-graphed", 3, false, true),
            ("adaptive", 4, true, true),
        ]
    } else {
        vec![
            ("k=1", 1, false, true),
            ("k=2", 2, false, true),
            ("k=3", 3, false, true),
            ("k=4", 4, false, true),
            ("k=5", 5, false, true),
            ("k=7", 7, false, true),
            ("adaptive", 4, true, true),
        ]
    };
    let mut results = Vec::new();
    for (label, k, adaptive, verify_graphs) in configs {
        let mut step = LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
            .expect("open spec step");
        step.enable_verify_spec(k).expect("enable_verify_spec");
        let head = step.head_ref();
        let visits = step.visit_count();
        let opts = Dflash2ServeOptions {
            drafter_path: std::path::PathBuf::from(&drafter_path),
            max_drafts: Some(k),
            adaptive,
            tap_mode,
            verify_graphs,
        };
        let (mut exec, active_k) = open_dflash2_executor(
            step,
            Rc::clone(&ctx),
            head,
            &gguf,
            vocab,
            hidden,
            visits,
            eos.clone(),
            vocab,
            cache_rows,
            &opts,
        )
        .expect("open_dflash2_executor");
        assert_eq!(active_k, k);

        let _ = crate::family::step::spec_host::take_verify_graph_counts();
        // Short warmup (4 tokens) so CUDA kernels are JIT-warmed before timing.
        {
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            exec.prefill(&mut st, &encoded_prompts[0].1).unwrap();
            let mut gstate = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(4);
            while exec.decode(&mut st, &mut gstate).unwrap().finish.is_none() {}
        }
        exec.speculator_mut().stats = Default::default();
        exec.speculator_mut().timing = Default::default();

        let cfg_t0 = epoch_ms();
        let mut total_gen = 0usize;
        let mut total_decode_sec = 0.0f64;
        let mut per_cat = Vec::new();
        for (idx, (cat, ids)) in encoded_prompts.iter().enumerate() {
            let pre_stats = exec.speculator().stats.clone();
            let pre_timing = exec.speculator().timing();
            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            exec.prefill(&mut st, ids).unwrap();
            let mut gstate =
                GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
            let mut out = Vec::new();
            let t0 = std::time::Instant::now();
            loop {
                let batch = exec.decode(&mut st, &mut gstate).unwrap();
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            let sec = t0.elapsed().as_secs_f64();
            assert_eq!(
                out,
                baseline_tokens[idx],
                "parity mismatch for {label} on {cat}: got len {} vs {}",
                out.len(),
                baseline_tokens[idx].len()
            );
            let post_stats = &exec.speculator().stats;
            let post_timing = exec.speculator().timing();
            let d_windows = post_stats.windows - pre_stats.windows;
            let d_accepted = post_stats.accepted - pre_stats.accepted;
            let d_draft_calls = post_timing.draft_calls - pre_timing.draft_calls;
            let d_verify_calls = post_timing.verify_calls - pre_timing.verify_calls;
            let d_plain_calls = post_timing.plain_calls - pre_timing.plain_calls;
            let d_depth_counts: Vec<u64> = (0..=k)
                .map(|d| post_timing.depth_counts[d] - pre_timing.depth_counts[d])
                .collect();
            let cat_tok_s = out.len() as f64 / sec.max(1e-9);
            per_cat.push(serde_json::json!({
                "category": cat,
                "tokens": out.len(),
                "decode_sec": sec,
                "tok_s": cat_tok_s,
                "windows": d_windows,
                "plain_calls": d_plain_calls,
                "tok_per_step": if d_windows > 0 { (d_windows + d_accepted) as f64 / d_windows as f64 } else { 1.0 },
                "mean_draft_ms": if d_draft_calls > 0 { (post_timing.draft_ms - pre_timing.draft_ms) / d_draft_calls as f64 } else { 0.0 },
                "mean_verify_ms": if d_verify_calls > 0 { (post_timing.verify_ms - pre_timing.verify_ms) / d_verify_calls as f64 } else { 0.0 },
                "depth_counts": d_depth_counts,
            }));
            total_gen += out.len();
            total_decode_sec += sec;
        }
        let cfg_t1 = epoch_ms();
        let stats = &exec.speculator().stats;
        let timing = exec.speculator().timing();
        let info = ctx.memory_info().expect("memory_info");
        let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
        let tok_s = total_gen as f64 / total_decode_sec.max(1e-9);
        let speedup = tok_s / baseline_tok_s.max(1e-9);
        let tok_per_step = if stats.windows > 0 {
            (stats.windows + stats.accepted) as f64 / stats.windows as f64
        } else {
            1.0
        };
        let pos_rates = stats.position_acceptance_rates();
        let (verify_captures, verify_replays) =
            crate::family::step::spec_host::take_verify_graph_counts();
        let total_steps = timing.capture_calls + timing.eager_calls + timing.replay_calls;
        let replay_rate = if total_steps > 0 {
            timing.replay_calls as f64 / total_steps as f64
        } else {
            0.0
        };
        let depth_counts: Vec<u64> = (0..=k).map(|d| timing.depth_counts[d]).collect();
        eprintln!(
            "{label:11}: {tok_s:6.2} tok/s ({speedup:.3}x) | tok/step={tok_per_step:.3} | draft={:.2}ms verify={:.2}ms replay={:.2}ms cap={}({:.1}ms) plain={} | graphs={verify_captures}c/{verify_replays}r ({:.1}%) | depths={depth_counts:?} probes={}u/{}s | vram={used_mib:.1} MiB | {}",
            timing.mean_draft_ms(),
            timing.mean_verify_ms(),
            timing.mean_replay_ms(),
            timing.capture_calls,
            timing.capture_ms,
            timing.plain_calls,
            replay_rate * 100.0,
            timing.upward_probes,
            timing.standdown_probes,
            stats.position_summary(),
        );
        if verify_graphs {
            assert!(
                verify_replays > 0,
                "expected CUDA verify graph replays for {label}, got captures={verify_captures} replays={verify_replays}"
            );
        } else {
            assert_eq!(
                verify_replays, 0,
                "expected eager-only execution for {label}, got replays={verify_replays}"
            );
        }
        results.push(serde_json::json!({
            "label": label,
            "max_drafts": k,
            "adaptive": adaptive,
            "verify_graphs": verify_graphs,
            "tok_s": tok_s,
            "speedup_vs_draft_off": speedup,
            "tokens_per_step": tok_per_step,
            "windows": stats.windows,
            "drafts_proposed": stats.drafted,
            "drafts_accepted": stats.accepted,
            "plain_calls": timing.plain_calls,
            "mean_draft_ms": timing.mean_draft_ms(),
            "mean_verify_ms": timing.mean_verify_ms(),
            "mean_replay_ms": timing.mean_replay_ms(),
            "mean_plain_ms": if timing.plain_calls > 0 { timing.plain_ms / timing.plain_calls as f64 } else { 0.0 },
            "capture_calls": timing.capture_calls,
            "capture_ms": timing.capture_ms,
            "eager_calls": timing.eager_calls,
            "eager_ms": timing.eager_ms,
            "replay_calls": timing.replay_calls,
            "replay_ms": timing.replay_ms,
            "replay_rate": replay_rate,
            "upward_probes": timing.upward_probes,
            "standdown_probes": timing.standdown_probes,
            "depth_counts": depth_counts,
            "verify_graph_captures": verify_captures,
            "verify_graph_replays": verify_replays,
            "t_start_ms": cfg_t0,
            "t_end_ms": cfg_t1,
            "peak_vram_mib": used_mib,
            "pos_acceptance": pos_rates,
            "exact_parity": true,
            "per_category": per_cat,
        }));
    }

    let report = serde_json::json!({
        "gen_tokens_per_prompt": gen_tokens,
        "tap_mode": format!("{tap_mode:?}"),
        "ab_mode": ab_mode,
        "baseline": {
            "tok_s": baseline_tok_s,
            "peak_vram_mib": baseline_vram_mib,
            "cuda_graph_replayed": baseline_replayed,
            "t_start_ms": baseline_t0_ms,
            "t_end_ms": baseline_t1_ms,
            "per_category": baseline_per_cat,
        },
        "configs": results,
    });
    if let Ok(out_path) = std::env::var("FIFI_SENSENOVA_DFLASH2_SWEEP_OUT") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write sweep report");
        eprintln!("wrote sweep report to {out_path}");
    }
}

/// Long-context qualification sweep for SenseNova-Loop-9B + DFlash2 across 8K, 32K, 64K,
/// and 128K prompts comparing draft-off, fixed `k=3`, and `adaptive (cap=4)`.
///
/// Records:
/// - `LoopStep::open_planned` admitted context ceiling with and without DFlash2 `spec_reserve`,
/// - separate prefill tok/s + TTFT and decode tok/s + ITL P50/P95/P99 (both amortized per-token
///   and raw step latency),
/// - separate Unix epoch windows for prefill and decode so external GPU power logs isolate
///   decode-only J/token from prefill energy,
/// - peak VRAM and remaining free headroom, exact greedy parity, per-position acceptance, depth
///   distribution, and CUDA verify graph replay rate.
#[test]
#[ignore = "requires SENSENOVA_GGUF and FIFI_TEST_SENSENOVA_DFLASH2_GGUF on GPU"]
fn sensenova_dflash2_long_context_sweep() {
    use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
    use crate::family::mem::DEVICE;
    use crate::family::session::DecodeSession;
    use crate::family::step::spec_host::{
        Dflash2ServeOptions, Dflash2TapMode, open_dflash2_executor,
    };
    use crate::kernels::cuda::resident::embed::EmbedTable;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let Some(target_path) = std::env::var_os("SENSENOVA_GGUF") else {
        panic!("set SENSENOVA_GGUF to SenseNova-Loop-9B GGUF");
    };
    let Some(drafter_path) = std::env::var_os("FIFI_TEST_SENSENOVA_DFLASH2_GGUF") else {
        panic!("set FIFI_TEST_SENSENOVA_DFLASH2_GGUF to SenseNova-Loop-9B DFlash2 GGUF");
    };
    if !device_present("sensenova_dflash2_long_context_sweep") {
        panic!("CUDA device not present");
    }

    let gen_tokens: u32 = std::env::var("FIFI_SWEEP_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let ctx_lengths: Vec<usize> = std::env::var("FIFI_LONG_CTX_LIST")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .filter(|&n| n >= 256)
                .collect()
        })
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![8192, 32768, 65536, 131072]);

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open target gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let bundle = bundle_from_gguf(std::path::Path::new(&target_path)).expect("gguf tokenizer");
    let tok = bundle.tokenizer();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = model.shape.vocab;
    let hidden = model.shape.hidden;

    // 1. Measure memory competition via `LoopStep::open_planned` (admitted context ceiling).
    let q8_kv_default = LoopStep::q8_kv(None, &model).expect("the pre-placement KV form");
    let bytes_per_pos = LoopStep::bytes_per_position(&model).expect("bytes_per_position");
    let embed_table_bytes = gguf
        .header()
        .tensor("token_embd.weight")
        .filter(|t| EmbedTable::gathers(t.ggml_type()))
        .map_or(0, |t| t.byte_len());
    let base_floor = DEVICE
        .runtime_overhead_floor
        .max(DEVICE.embedding_table_reserve);
    let spec_reserve: u64 = 2 * 1024 * 1024 * 1024;
    let trained = model.shape.context;
    let admitted_draft_off = {
        let step = LoopStep::open_planned(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            trained,
            None,
            base_floor.saturating_add(embed_table_bytes),
        )
        .expect("open_planned draft-off");
        step.cache_rows()
    };
    let admitted_dflash2 = {
        let step = LoopStep::open_planned(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            trained,
            None,
            base_floor.saturating_add(spec_reserve),
        )
        .expect("open_planned dflash2");
        step.cache_rows()
    };
    eprintln!(
        "admission: trained={trained} q8_kv_default={q8_kv_default} bytes/pos={bytes_per_pos} | draft-off={admitted_draft_off} rows | dflash2(2GiB reserve)={admitted_dflash2} rows (delta={} rows)",
        admitted_dflash2 as isize - admitted_draft_off as isize,
    );

    let epoch_ms = || -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    };
    let percentile = |samples: &[f64], p: f64| -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let idx =
            ((p * (sorted.len().saturating_sub(1)) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    };

    // Deterministic technical systems corpus + task suffix sized to exact `target_tokens`.
    let build_long_prompt = |target_tokens: usize| -> Vec<u32> {
        let templates = [
            "Subsystem {i}: Virtual memory slab allocator tier {t} manages {sz} KiB pages across {n} NUMA domains with lock-free per-CPU magazines, watermark reclamation at 82 percent occupancy, and asynchronous TLB shootdown batching that bounds tail latency to {lat} microseconds under sustained page-fault storms.\n",
            "Subsystem {i}: Non-blocking ring queue stage {t} pairs cache-line-aligned head and tail cursors with bounded spin-then-park backoff across {n} worker threads, delivering {sz} thousand packets per second while keeping L3 miss rates under {lat} percent and preserving FIFO ordering per flow key.\n",
            "Subsystem {i}: Log-structured merge tree shard {t} compacts {n} sorted runs of {sz} MiB SSTables using leveled size ratios, bloom filter prefixes of 10 bits per key, and direct-IO write-ahead logging so read amplification stays bounded below {lat} seeks on point lookups.\n",
            "Subsystem {i}: GPU kernel scheduler stream {t} pipelines {n} warp-specialized tiles of size {sz} through double-buffered shared memory with asynchronous barrier handoffs, hiding global DRAM latency while maintaining occupancy above {lat} percent without register spills.\n",
        ];
        let suffix = "\nBased on the subsystem telemetry specifications above, write a concise engineering analysis comparing the throughput bottlenecks across the slab allocator, ring queue, LSM compaction, and GPU kernel scheduler, and derive the steady-state service rate when four stages run in series with service times 12 us, 18 us, 15 us, and 20 us:\n\nAnalysis:\n";
        let suffix_ids = tok.encode(suffix).expect("encode suffix");
        let need_prefix = target_tokens.saturating_sub(suffix_ids.len());
        let mut prefix_ids: Vec<u32> = Vec::with_capacity(need_prefix + 256);
        let mut idx = 1usize;
        while prefix_ids.len() < need_prefix {
            let mut batch = String::with_capacity(8192);
            for _ in 0..32 {
                let tpl = templates[idx % templates.len()];
                let line = tpl
                    .replace("{i}", &idx.to_string())
                    .replace("{t}", &((idx % 7) + 1).to_string())
                    .replace("{n}", &((idx % 16) + 2).to_string())
                    .replace("{sz}", &(((idx * 13) % 512) + 16).to_string())
                    .replace("{lat}", &(((idx * 7) % 45) + 5).to_string());
                batch.push_str(&line);
                idx += 1;
            }
            let chunk = tok.encode(&batch).expect("encode batch");
            prefix_ids.extend_from_slice(&chunk);
        }
        prefix_ids.truncate(need_prefix);
        prefix_ids.extend_from_slice(&suffix_ids);
        assert_eq!(prefix_ids.len(), target_tokens);
        prefix_ids
    };

    let mut context_reports = Vec::new();
    for &ctx_len in &ctx_lengths {
        let prompt_ids = build_long_prompt(ctx_len);
        let cache_rows = ctx_len + gen_tokens as usize + 32;
        eprintln!(
            "\n=== Long-context qualification: ctx={ctx_len} gen={gen_tokens} cache_rows={cache_rows} ==="
        );

        // 1. Draft-off baseline (CardStep with CUDA Graph replay).
        let (baseline_tokens, baseline_json, baseline_decode_tok_s) = {
            let step = LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
                .expect("open baseline step");
            let card = CardStep::new(step, &gguf, &model).expect("card step");
            assert!(card.picks_on_device());
            let mut exec = SerialDecode::new(card, eos.clone(), vocab, cache_rows);

            // Short warmup (8 tokens on short prefix) so CUDA graph is recorded before timed run.
            {
                let mut st = DecodeSession::default();
                exec.reset(&mut st).unwrap();
                exec.prefill(&mut st, &prompt_ids[..64]).unwrap();
                let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(8);
                while exec.decode(&mut st, &mut g).unwrap().finish.is_none() {}
            }

            let mut st = DecodeSession::default();
            exec.reset(&mut st).unwrap();
            let pf_t0_ms = epoch_ms();
            let pf_start = std::time::Instant::now();
            exec.prefill(&mut st, &prompt_ids).unwrap();
            let prefill_sec = pf_start.elapsed().as_secs_f64();
            let pf_t1_ms = epoch_ms();

            let mut g =
                GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
            let mut out = Vec::new();
            let mut step_ms = Vec::new();
            let mut token_itl_ms = Vec::new();
            let dec_t0_ms = epoch_ms();
            let dec_start = std::time::Instant::now();
            let mut first_step_ms = 0.0f64;
            loop {
                let s0 = std::time::Instant::now();
                let batch = exec.decode(&mut st, &mut g).unwrap();
                let dt_ms = s0.elapsed().as_secs_f64() * 1000.0;
                let n = batch.tokens.len();
                if out.is_empty() {
                    first_step_ms = dt_ms;
                } else if n > 0 {
                    step_ms.push(dt_ms);
                    for _ in 0..n {
                        token_itl_ms.push(dt_ms / n as f64);
                    }
                }
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            let decode_sec = dec_start.elapsed().as_secs_f64();
            let dec_t1_ms = epoch_ms();
            let info = ctx.memory_info().expect("memory_info");
            let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
            let free_mib = info.free as f64 / (1024.0 * 1024.0);
            let replayed = exec.step().token_step_replayed();
            assert!(replayed, "draft-off baseline did not replay CUDA graph");
            let prefill_tok_s = ctx_len as f64 / prefill_sec.max(1e-9);
            let decode_tok_s = out.len() as f64 / decode_sec.max(1e-9);
            let ttft_ms = prefill_sec * 1000.0 + first_step_ms;
            eprintln!(
                "ctx={ctx_len:6} draft-off  : prefill={prefill_tok_s:7.1} tok/s (ttft={ttft_ms:8.1}ms) | decode={decode_tok_s:6.2} tok/s (1.000x) | itl p50={:.2} p95={:.2} p99={:.2}ms | vram={used_mib:.1} MiB (free={free_mib:.1} MiB) | replayed={replayed}",
                percentile(&token_itl_ms, 0.50),
                percentile(&token_itl_ms, 0.95),
                percentile(&token_itl_ms, 0.99),
            );
            let j = serde_json::json!({
                "label": "draft-off",
                "prefill_sec": prefill_sec,
                "prefill_tok_s": prefill_tok_s,
                "ttft_ms": ttft_ms,
                "decode_sec": decode_sec,
                "decode_tokens": out.len(),
                "decode_tok_s": decode_tok_s,
                "speedup_vs_draft_off": 1.0,
                "itl_p50_ms": percentile(&token_itl_ms, 0.50),
                "itl_p95_ms": percentile(&token_itl_ms, 0.95),
                "itl_p99_ms": percentile(&token_itl_ms, 0.99),
                "step_p50_ms": percentile(&step_ms, 0.50),
                "step_p95_ms": percentile(&step_ms, 0.95),
                "step_p99_ms": percentile(&step_ms, 0.99),
                "peak_vram_mib": used_mib,
                "free_vram_mib": free_mib,
                "cuda_graph_replayed": replayed,
                "prefill_t0_ms": pf_t0_ms,
                "prefill_t1_ms": pf_t1_ms,
                "decode_t0_ms": dec_t0_ms,
                "decode_t1_ms": dec_t1_ms,
            });
            (out, j, decode_tok_s)
        };

        // 2. Compare fixed k=3 and adaptive (cap=4) on identical prompt tokens & gen_tokens.
        let mut spec_results = Vec::new();
        for (label, k, adaptive) in [("k=3", 3usize, false), ("adaptive", 4usize, true)] {
            let mut step =
                LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
                    .expect("open spec step");
            step.enable_verify_spec(k).expect("enable_verify_spec");
            let head = step.head_ref();
            let visits = step.visit_count();
            let opts = Dflash2ServeOptions {
                drafter_path: std::path::PathBuf::from(&drafter_path),
                max_drafts: Some(k),
                adaptive,
                tap_mode: Dflash2TapMode::Pre,
                verify_graphs: true,
            };
            let (mut exec, active_k) = open_dflash2_executor(
                step,
                Rc::clone(&ctx),
                head,
                &gguf,
                vocab,
                hidden,
                visits,
                eos.clone(),
                vocab,
                cache_rows,
                &opts,
            )
            .expect("open_dflash2_executor");
            assert_eq!(active_k, k);

            // Short warmup (6 tokens on short prefix) so kernels/graphs warm before timed run.
            {
                let mut st = DecodeSession::default();
                exec.reset(&mut st).unwrap();
                exec.prefill(&mut st, &prompt_ids[..64]).unwrap();
                let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(6);
                while exec.decode(&mut st, &mut g).unwrap().finish.is_none() {}
            }

            let warm_steady = std::env::var("FIFI_LONG_WARM_STEADY")
                .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "on"));
            let phases: &[&str] = if warm_steady {
                &["cold", "warm"]
            } else {
                &["cold"]
            };

            for &phase in phases {
                let _ = crate::family::step::spec_host::take_verify_graph_counts();
                let (ec_hits_0, ec_miss_0) = exec.model().backend().embed_cache_stats();
                exec.speculator_mut().stats = Default::default();
                exec.speculator_mut().timing = Default::default();

                let mut st = DecodeSession::default();
                exec.reset(&mut st).unwrap();
                let pf_t0_ms = epoch_ms();
                let pf_start = std::time::Instant::now();
                exec.prefill(&mut st, &prompt_ids).unwrap();
                let prefill_sec = pf_start.elapsed().as_secs_f64();
                let pf_t1_ms = epoch_ms();

                let mut g =
                    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
                let mut out = Vec::new();
                let mut step_ms = Vec::new();
                let mut token_itl_ms = Vec::new();
                let dec_t0_ms = epoch_ms();
                let dec_start = std::time::Instant::now();
                let mut first_step_ms = 0.0f64;
                loop {
                    let s0 = std::time::Instant::now();
                    let batch = exec.decode(&mut st, &mut g).unwrap();
                    let dt_ms = s0.elapsed().as_secs_f64() * 1000.0;
                    let n = batch.tokens.len();
                    if out.is_empty() {
                        first_step_ms = dt_ms;
                    } else if n > 0 {
                        step_ms.push(dt_ms);
                        for _ in 0..n {
                            token_itl_ms.push(dt_ms / n as f64);
                        }
                    }
                    out.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                let decode_sec = dec_start.elapsed().as_secs_f64();
                let dec_t1_ms = epoch_ms();
                assert_eq!(
                    out,
                    baseline_tokens,
                    "parity mismatch for {label} ({phase}) at ctx={ctx_len}: got len {} vs {}",
                    out.len(),
                    baseline_tokens.len()
                );

                let stats = &exec.speculator().stats;
                let timing = exec.speculator().timing();
                let (ec_hits_1, ec_miss_1) = exec.model().backend().embed_cache_stats();
                let ec_hits = ec_hits_1.saturating_sub(ec_hits_0);
                let ec_miss = ec_miss_1.saturating_sub(ec_miss_0);
                let info = ctx.memory_info().expect("memory_info");
                let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
                let free_mib = info.free as f64 / (1024.0 * 1024.0);
                let prefill_tok_s = ctx_len as f64 / prefill_sec.max(1e-9);
                let decode_tok_s = out.len() as f64 / decode_sec.max(1e-9);
                let speedup = decode_tok_s / baseline_decode_tok_s.max(1e-9);
                let ttft_ms = prefill_sec * 1000.0 + first_step_ms;
                let tok_per_step = if stats.windows > 0 {
                    (stats.windows + stats.accepted) as f64 / stats.windows as f64
                } else {
                    1.0
                };
                let (verify_captures, verify_replays) =
                    crate::family::step::spec_host::take_verify_graph_counts();
                let total_steps = timing.capture_calls + timing.eager_calls + timing.replay_calls;
                let replay_rate = if total_steps > 0 {
                    timing.replay_calls as f64 / total_steps as f64
                } else {
                    0.0
                };
                let depth_counts: Vec<u64> = (0..=k).map(|d| timing.depth_counts[d]).collect();
                assert!(
                    verify_replays > 0,
                    "expected CUDA verify graph replays for {label} ({phase}) at ctx={ctx_len}"
                );
                let tag = if warm_steady {
                    format!("{label}-{phase}")
                } else {
                    label.to_string()
                };
                eprintln!(
                    "ctx={ctx_len:6} {tag:14}: prefill={prefill_tok_s:7.1} tok/s (ttft={ttft_ms:8.1}ms) | decode={decode_tok_s:6.2} tok/s ({speedup:.3}x) | itl p50={:.2} p95={:.2} p99={:.2}ms | t/s={tok_per_step:.2} draft={:.2}ms ver={:.2}ms rep={:.2}ms | graphs={verify_captures}c/{verify_replays}r ({:.1}%) | ecache={ec_hits}h/{ec_miss}m | depths={depth_counts:?} | vram={used_mib:.1} MiB (free={free_mib:.1} MiB) | {}",
                    percentile(&token_itl_ms, 0.50),
                    percentile(&token_itl_ms, 0.95),
                    percentile(&token_itl_ms, 0.99),
                    timing.mean_draft_ms(),
                    timing.mean_verify_ms(),
                    timing.mean_replay_ms(),
                    replay_rate * 100.0,
                    stats.position_summary(),
                );
                let mut entry = serde_json::json!({
                    "label": tag,
                    "phase": phase,
                    "max_drafts": k,
                    "adaptive": adaptive,
                    "prefill_sec": prefill_sec,
                    "prefill_tok_s": prefill_tok_s,
                    "ttft_ms": ttft_ms,
                    "decode_sec": decode_sec,
                    "decode_tokens": out.len(),
                    "decode_tok_s": decode_tok_s,
                    "speedup_vs_draft_off": speedup,
                    "itl_p50_ms": percentile(&token_itl_ms, 0.50),
                    "itl_p95_ms": percentile(&token_itl_ms, 0.95),
                    "itl_p99_ms": percentile(&token_itl_ms, 0.99),
                    "step_p50_ms": percentile(&step_ms, 0.50),
                    "step_p95_ms": percentile(&step_ms, 0.95),
                    "step_p99_ms": percentile(&step_ms, 0.99),
                    "tokens_per_step": tok_per_step,
                    "windows": stats.windows,
                    "drafts_proposed": stats.drafted,
                    "drafts_accepted": stats.accepted,
                    "plain_calls": timing.plain_calls,
                    "mean_draft_ms": timing.mean_draft_ms(),
                    "mean_verify_ms": timing.mean_verify_ms(),
                    "mean_replay_ms": timing.mean_replay_ms(),
                });
                let extra = serde_json::json!({
                    "capture_calls": timing.capture_calls,
                    "capture_ms": timing.capture_ms,
                    "replay_rate": replay_rate,
                    "verify_graph_captures": verify_captures,
                    "verify_graph_replays": verify_replays,
                    "embed_cache_hits": ec_hits,
                    "embed_cache_misses": ec_miss,
                    "depth_counts": depth_counts,
                    "upward_probes": timing.upward_probes,
                    "standdown_probes": timing.standdown_probes,
                    "pos_acceptance": stats.position_acceptance_rates(),
                    "peak_vram_mib": used_mib,
                    "free_vram_mib": free_mib,
                    "exact_parity": true,
                    "prefill_t0_ms": pf_t0_ms,
                    "prefill_t1_ms": pf_t1_ms,
                    "decode_t0_ms": dec_t0_ms,
                    "decode_t1_ms": dec_t1_ms,
                });
                entry
                    .as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                spec_results.push(entry);
            }
        }

        context_reports.push(serde_json::json!({
            "context_tokens": ctx_len,
            "cache_rows": cache_rows,
            "baseline": baseline_json,
            "configs": spec_results,
        }));
    }

    let report = serde_json::json!({
        "gen_tokens": gen_tokens,
        "admission": {
            "trained_context": trained,
            "q8_kv_default": q8_kv_default,
            "bytes_per_position": bytes_per_pos,
            "embed_table_bytes": embed_table_bytes,
            "spec_reserve_bytes": spec_reserve,
            "admitted_rows_draft_off": admitted_draft_off,
            "admitted_rows_dflash2": admitted_dflash2,
            "admitted_delta_rows": admitted_dflash2 as isize - admitted_draft_off as isize,
        },
        "contexts": context_reports,
    });
    if let Ok(out_path) = std::env::var("FIFI_SENSENOVA_DFLASH2_LONG_OUT") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write long-context report");
        eprintln!("wrote long-context report to {out_path}");
    }
}

#[test]
fn loop_step_multi_session_exact_dormant_parity_grow_snapshot_and_drop_cleanup() {
    use crate::family::project::cuda::{CudaWeight, CudaWeights};
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::step::dormant_exec::{DormantExecConfig, DormantMode};
    use crate::family::step::loop_shape::{LoopShape, RopePlan};
    use crate::family::step::trunk_recipe::{Blocks, Model, Visit, every_nth_attends};
    use crate::kernels::cuda::QuantTensor;
    use crate::weights::GgufType;

    if !device_present(
        "loop_step_multi_session_exact_dormant_parity_grow_snapshot_and_drop_cleanup",
    ) {
        return;
    }

    const HIDDEN: usize = 256;
    const FF: usize = 512;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const HD: usize = 256;
    const VOCAB: usize = 256;
    const CEILING_ROWS: usize = 1536;
    const INITIAL_PART_ROWS: usize = 1024;
    const GROWN_PART_ROWS: usize = 1536;

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn q8_0_weight(
        ctx: &CudaContext,
        name: &str,
        rows: usize,
        k: usize,
        seed: u64,
        scale: f32,
    ) -> CudaWeight {
        let blocks_per_row = k / 32;
        let row_bytes = blocks_per_row * 34;
        let source_len = rows * row_bytes;
        let mut data = vec![0u8; source_len];
        let mut rng = seed;
        let scale_bits = half::f16::from_f32(scale).to_le_bytes();
        for row in 0..rows {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * 34;
                data[off..off + 2].copy_from_slice(&scale_bits);
                for j in 0..32 {
                    let q = (lcg_f32(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                    data[off + 2 + j] = q as u8;
                }
            }
        }
        let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
            dst.copy_from_slice(&data[at..at + dst.len()]);
            Ok(())
        };
        let weight = ctx
            .upload_native(
                QuantTensor {
                    name: "synth",
                    ty: GgufType::Q80,
                    n_rows: rows,
                    k,
                    source_len,
                },
                1 << 20,
                &mut read,
            )
            .unwrap();
        CudaWeight::Native {
            name: name.to_owned(),
            weight,
        }
    }

    fn raw_f32(ctx: &CudaContext, name: &str, vals: &[f32]) -> CudaWeight {
        let bytes = le_f32(vals);
        CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F32,
            buffer: ctx.upload(&bytes).unwrap(),
        }
    }

    let ctx = Rc::new(CudaContext::new().unwrap());
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
        heads_q: HQ,
        heads_kv: HKV,
        head_dim: HD,
        delta_key_heads: 2,
        delta_key_dim: 128,
        delta_value_heads: 4,
        delta_value_dim: 128,
        conv_kernel: 4,
        vocab: VOCAB,
        context: CEILING_ROWS,
        eps: 1e-6,
    };
    let visits: Vec<Visit> = every_nth_attends(4, 4);
    let model = Model {
        family: "sensenova",
        identity: crate::family::kv_format::policy::CheckpointIdentity::fixture(),
        shape,
        visits,
        blocks: Blocks {
            split_delta_inputs: false,
            experts: false,
        },
        experts: None,
        rope: RopePlan {
            dims: 64,
            sections: [32, 0, 0, 0],
            freq_base: 10_000.0,
            factor: 1.0,
            original_context: CEILING_ROWS,
        },
    };
    let routing = crate::family::step::loop_step::step::Routing {
        pre_scale: 1.0,
        iterations: 1,
        fixed_identity: false,
    };
    let ones_h = vec![1.0_f32; HIDDEN];
    let ones_hd = vec![1.0_f32; HD];
    let ones_vd = vec![1.0_f32; shape.delta_value_dim];
    let mut weights_vec = vec![
        raw_f32(&ctx, "output_norm.weight", &ones_h),
        q8_0_weight(&ctx, "output.weight", VOCAB, HIDDEN, 101, 0.01),
    ];
    for b in 0..4usize {
        let stem = format!("blk.{b}");
        weights_vec.push(raw_f32(&ctx, &format!("{stem}.attn_norm.weight"), &ones_h));
        weights_vec.push(raw_f32(
            &ctx,
            &format!("{stem}.post_attention_norm.weight"),
            &ones_h,
        ));
        weights_vec.push(q8_0_weight(
            &ctx,
            &format!("{stem}.ffn_gate.weight"),
            FF,
            HIDDEN,
            200 + b as u64,
            0.002,
        ));
        weights_vec.push(q8_0_weight(
            &ctx,
            &format!("{stem}.ffn_up.weight"),
            FF,
            HIDDEN,
            300 + b as u64,
            0.002,
        ));
        weights_vec.push(q8_0_weight(
            &ctx,
            &format!("{stem}.ffn_down.weight"),
            HIDDEN,
            FF,
            400 + b as u64,
            0.002,
        ));
        if b != 3 {
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_qkv_gate.weight"),
                shape.qkvz_dim(),
                HIDDEN,
                500 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ssm_beta_alpha.weight"),
                2 * shape.delta_value_heads,
                HIDDEN,
                600 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ssm_out.weight"),
                HIDDEN,
                shape.delta_inner(),
                700 + b as u64,
                0.002,
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.ssm_conv1d.weight"),
                &vec![0.1_f32; shape.conv_dim() * shape.conv_kernel],
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.ssm_a"),
                &vec![-0.2_f32; shape.delta_value_heads],
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.ssm_dt.bias"),
                &vec![0.05_f32; shape.delta_value_heads],
            ));
            weights_vec.push(raw_f32(&ctx, &format!("{stem}.ssm_norm.weight"), &ones_vd));
        } else {
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_q.weight"),
                2 * HQ * HD,
                HIDDEN,
                801,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_k.weight"),
                HKV * HD,
                HIDDEN,
                802,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_v.weight"),
                HKV * HD,
                HIDDEN,
                803,
                0.0015,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.attn_output.weight"),
                HIDDEN,
                HQ * HD,
                804,
                0.001,
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.attn_q_norm.weight"),
                &ones_hd,
            ));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.attn_k_norm.weight"),
                &ones_hd,
            ));
        }
    }
    let loaded = CudaWeights::from_weights(weights_vec).unwrap();

    // Deterministic synthetic embedding table indexed by token id (0..VOCAB).
    let mut rng = 0x1357_2468_ABCD_EF01_u64;
    let emb_table: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|_| 0.25 * lcg_f32(&mut rng))
        .collect();
    let gather = |toks: &[u32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(toks.len() * HIDDEN);
        for &t in toks {
            let idx = (t as usize) % VOCAB;
            out.extend_from_slice(&emb_table[idx * HIDDEN..(idx + 1) * HIDDEN]);
        }
        out
    };

    let spill_dir = tempfile::tempdir().unwrap();
    let cfg_exact = DormantExecConfig {
        mode: DormantMode::Exact,
        block_tokens: 128,
        sink_blocks: 1,
        recent_blocks: 2,
        low_watermark_blocks: 4,
        high_watermark_blocks: 6,
        top_k: 128,
        adaptive_every: 0,
        min_top_k: 128,
        max_top_k: 512,
        target_mass: 0.97,
        rank: 16,
        sink: 4,
        recent: 64,
        ema_decay: 0.75,
        stall_threshold: 0.10,
        zero_evicted: true,
        compact_vram: false,
        host_attn: false,
        sparse_prefill: false,
        block_sketch: false,
        block_only: false,
        block_sketch_sub_tokens: 0,
        prefill_cold_blocks: 64,
        park_budget_bytes: 256 * 1024,
        nvme_dir: Some(spill_dir.path().join("spill")),
        nvme_max_bytes: None,
        peer: None,
    };

    // 1. Sparse mode must STILL refuse multi-session serving (`check_sessions()`).
    let mut cfg_sparse = cfg_exact.clone();
    cfg_sparse.mode = DormantMode::Sparse;
    let sparse_step = LoopStep::open_model_with_dormant(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        CEILING_ROWS,
        true,
        Some(cfg_sparse),
    )
    .unwrap();
    assert!(
        sparse_step.check_sessions().is_err(),
        "DormantMode::Sparse must remain single-session"
    );
    drop(sparse_step);

    // 2. Dense vs Exact multi-session LoopStep.
    // Dormant recall requires unrotated KV. Don't let the dense oracle auto-select
    // Hadamard on eligible GPUs: that changes quantization before any eviction.
    let mut dense = LoopStep::open_model_with_kv_pair(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        CEILING_ROWS,
        crate::family::kv_format::KvPlanePair::INT8_G32,
        crate::family::kv_format::KvTransformMeta::NONE,
    )
    .unwrap();
    let mut exact = LoopStep::open_model_with_dormant(
        ctx.clone(),
        &loaded,
        &model,
        routing,
        CEILING_ROWS,
        true,
        Some(cfg_exact),
    )
    .unwrap();
    assert_eq!(dense.kv_format_label(), exact.kv_format_label());
    assert_eq!(dense.kv_transform(), exact.kv_transform());
    exact.check_sessions().unwrap();
    assert!(exact.can_batch_window());

    // Two concurrent sessions sharing a 256-token prefix, diverging for the remaining 764 tokens
    // (total 1020 tokens -> 8 blocks > high_watermark=6, triggering eviction + zeroing + NVMe spill).
    let mut toks_a = Vec::with_capacity(1020);
    let mut toks_b = Vec::with_capacity(1020);
    for i in 0..1020u32 {
        if i < 256 {
            let t = (i * 7 + 3) % (VOCAB as u32);
            toks_a.push(t);
            toks_b.push(t);
        } else {
            toks_a.push((i * 11 + 5) % (VOCAB as u32));
            toks_b.push((i * 19 + 13) % (VOCAB as u32));
        }
    }

    // Allocate parts with dynamic `INITIAL_PART_ROWS = 1024 < CEILING_ROWS = 1536`.
    let mut pa_d = dense.new_part(INITIAL_PART_ROWS).unwrap();
    let mut pb_d = dense.new_part(INITIAL_PART_ROWS).unwrap();
    let mut pa_e = exact.new_part(INITIAL_PART_ROWS).unwrap();
    let mut pb_e = exact.new_part(INITIAL_PART_ROWS).unwrap();

    // Prefill Session A on dense and exact, then export snapshot from exact (must recall capped blocks!).
    let embeds_a = gather(&toks_a);
    dense.swap_part(&mut pa_d);
    dense.prefill(&embeds_a, 0).unwrap();
    dense.swap_part(&mut pa_d);
    pa_d.fed = toks_a.len();

    exact.swap_part(&mut pa_e);
    exact.note_dormant_tokens(0, &toks_a).unwrap();
    exact.prefill(&embeds_a, 0).unwrap();
    let snap_a_exact = exact.export_snapshot(toks_a.len()).unwrap();
    exact.swap_part(&mut pa_e);
    pa_e.fed = toks_a.len();

    // Prefill Session B on dense and exact (triggers cross-session RAM->NVMe cascade).
    let embeds_b = gather(&toks_b);
    dense.swap_part(&mut pb_d);
    dense.prefill(&embeds_b, 0).unwrap();
    dense.swap_part(&mut pb_d);
    pb_d.fed = toks_b.len();

    exact.swap_part(&mut pb_e);
    exact.note_dormant_tokens(0, &toks_b).unwrap();
    exact.prefill(&embeds_b, 0).unwrap();
    exact.swap_part(&mut pb_e);
    pb_e.fed = toks_b.len();

    // Grow both parts from 1024 -> 1536 while Session B still has capped blocks!
    dense.grow_part(&mut pa_d, GROWN_PART_ROWS).unwrap();
    dense.grow_part(&mut pb_d, GROWN_PART_ROWS).unwrap();
    exact.grow_part(&mut pa_e, GROWN_PART_ROWS).unwrap();
    exact.grow_part(&mut pb_e, GROWN_PART_ROWS).unwrap();

    // Batched multi-session decode for 12 steps (crossing 1024 block boundary -> re-evict + recall).
    let greedy = Sampler::new(SamplingParams::greedy(), 0);
    let mut cur_a = 42u32;
    let mut cur_b = 99u32;
    for step_idx in 0..12usize {
        let drawn_d = dense
            .step_parts_drawn(
                &mut [&mut pa_d, &mut pb_d],
                &[cur_a, cur_b],
                &[&greedy, &greedy],
                VOCAB,
                |t| Ok(gather(t)),
            )
            .unwrap();
        let drawn_e = exact
            .step_parts_drawn(
                &mut [&mut pa_e, &mut pb_e],
                &[cur_a, cur_b],
                &[&greedy, &greedy],
                VOCAB,
                |t| Ok(gather(t)),
            )
            .unwrap();
        assert_eq!(
            drawn_d, drawn_e,
            "batched multi-session Exact Honeycomb token mismatch at step {step_idx}"
        );
        cur_a = drawn_d[0];
        cur_b = drawn_d[1];
    }

    // Drop Session B (simulate cancellation -> DormantSessionGuard::drop -> release_session)
    // and verify Session A continues with bitwise-exact logits!
    drop(pb_d);
    drop(pb_e);

    dense.swap_part(&mut pa_d);
    exact.swap_part(&mut pa_e);
    for step_idx in 0..4usize {
        let p = 1032 + step_idx;
        let row = gather(&[cur_a]);
        dense.decode(&row, p).unwrap();
        exact.note_dormant_tokens(p, &[cur_a]).unwrap();
        exact.decode(&row, p).unwrap();
        let ld = drain_row(&ctx, &dense);
        let le = drain_row(&ctx, &exact);
        assert_eq!(
            max_abs_diff(&ld, &le),
            0.0,
            "Session A logits diverged after Session B drop at pos {p}"
        );
        cur_a = (cur_a + 1) % (VOCAB as u32);
    }
    dense.swap_part(&mut pa_d);
    exact.swap_part(&mut pa_e);

    // Import exported snapshot into fresh Session C: missing prefix tokens must fail closed,
    // while matching prefix tokens restore with bitwise parity vs dense at pos 1020.
    let mut pc_e = exact.new_part(GROWN_PART_ROWS).unwrap();
    exact.swap_part(&mut pc_e);
    assert!(
        exact.import_snapshot(&snap_a_exact, None).is_err(),
        "importing a non-empty snapshot without prefix tokens must fail closed under dormant recall"
    );
    exact.import_snapshot(&snap_a_exact, Some(&toks_a)).unwrap();
    let probe_row = gather(&[17]);
    exact.note_dormant_tokens(1020, &[17]).unwrap();
    exact.decode(&probe_row, 1020).unwrap();
    let le_snap = drain_row(&ctx, &exact);
    exact.swap_part(&mut pc_e);

    // Compare against a fresh dense part prefilled identically with toks_a.
    let mut pc_d = dense.new_part(GROWN_PART_ROWS).unwrap();
    dense.swap_part(&mut pc_d);
    dense.prefill(&embeds_a, 0).unwrap();
    dense.decode(&probe_row, 1020).unwrap();
    let ld_snap = drain_row(&ctx, &dense);
    dense.swap_part(&mut pc_d);
    assert_eq!(
        max_abs_diff(&ld_snap, &le_snap),
        0.0,
        "exported/imported snapshot diverged under Exact Honeycomb"
    );

    // Verify production telemetry report populated cleanly.
    let prod = exact
        .dormant_production_report()
        .expect("armed exact step must emit production DormantReport");
    assert_eq!(prod.mode, "exact");
    assert!(!prod.compacted);
    assert!(prod.blocks_demoted > 0, "expected demotions: {prod:?}");
    assert!(prod.blocks_promoted > 0, "expected recalls: {prod:?}");
    assert!(
        prod.peak_park_bytes > 0,
        "expected RAM park bytes: {prod:?}"
    );
    assert!(
        prod.nvme_write_bytes > 0,
        "expected NVMe spill writes: {prod:?}"
    );
    assert!(
        prod.nvme_read_bytes > 0,
        "expected NVMe recall reads: {prod:?}"
    );
}

/// Multi-turn long-context coding benchmark for SenseNova-Loop-9B + DFlash2 with `PrefixStore`
/// reuse (recurrent GDN state + trailing 2,112-row `FeatureTapBuffer` snapshots).
///
/// Builds realistic 32K, 64K, and 128K code-review/refactoring sessions directly from real Rust
/// and CUDA source files in this repository, runs 4 turns per context (`Turn 1` cold + `Turns 2-4`
/// prefix-restored warm, 512-token code outputs by default), verifies exact greedy parity across
/// every turn (plus optional cold-vs-restored Turn 2 bit-identity check), and records separate
/// restore, delta-prefill, TTFT, decode, total-turn, graph-replay, embed-cache, VRAM, and epoch
/// power windows for draft-off, fixed `k=3`, and `adaptive (cap=4)`.
#[test]
#[ignore = "requires SENSENOVA_GGUF and FIFI_TEST_SENSENOVA_DFLASH2_GGUF on GPU"]
fn sensenova_dflash2_multiturn_coding_bench() {
    use crate::family::executor::{ExecutorOps, GenerationState};
    use crate::family::session::{DecodeSession, SaveKind, StoreLimits};
    use crate::family::step::spec_host::{
        Dflash2ServeOptions, Dflash2TapMode, open_dflash2_executor,
    };
    use crate::family::step::stepper::serial_reuse_limits;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    const CODING_LIMITS: StoreLimits = StoreLimits {
        roots: 1,
        entries: 4,
    };

    let Some(target_path) = std::env::var_os("SENSENOVA_GGUF") else {
        panic!("set SENSENOVA_GGUF to SenseNova-Loop-9B GGUF");
    };
    let Some(drafter_path) = std::env::var_os("FIFI_TEST_SENSENOVA_DFLASH2_GGUF") else {
        panic!("set FIFI_TEST_SENSENOVA_DFLASH2_GGUF to SenseNova-Loop-9B DFlash2 GGUF");
    };
    if !device_present("sensenova_dflash2_multiturn_coding_bench") {
        panic!("CUDA device not present");
    }

    let gen_tokens: u32 = std::env::var("FIFI_CODING_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let num_turns: usize = std::env::var("FIFI_CODING_TURNS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .clamp(2, 6);
    let verify_cold_turn2 =
        std::env::var("FIFI_CODING_VERIFY_COLD_TURN2").map_or(true, |v| v != "0");
    let ctx_lengths: Vec<usize> = std::env::var("FIFI_CODING_CTX_LIST")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .filter(|&n| n >= 2048)
                .collect()
        })
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![32768, 65536, 131072]);

    let repo_src = std::env::var("FIFI_CODING_REPO_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src")));
    let corpus_files = [
        "family/executor.rs",
        "family/step/spec_host.rs",
        "family/step/verify.rs",
        "family/speculate/taps.rs",
        "family/speculate/driver.rs",
        "family/speculate/planner.rs",
        "family/project/gguf.rs",
        "family/step/loop_step/serve.rs",
        "kernels/cuda/native/resident/attn_decode_loop.cu",
        "kernels/cuda/native/resident/dflash2_ops.cu",
        "family/session.rs",
    ];
    let mut repo_bundle = String::from(
        "System: You are a senior Rust and CUDA systems engineer reviewing and extending an LLM inference engine. Respond with concrete Rust code, invariants, and targeted unit tests.\n\n",
    );
    for rel in corpus_files {
        let full = repo_src.join(rel);
        let text = std::fs::read_to_string(&full)
            .unwrap_or_else(|e| panic!("read {}: {e}", full.display()));
        repo_bundle.push_str(&format!("// ===== FILE: engine/src/{rel} =====\n"));
        repo_bundle.push_str(&text);
        repo_bundle.push('\n');
    }

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open target gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let bundle = bundle_from_gguf(std::path::Path::new(&target_path)).expect("gguf tokenizer");
    let tok = bundle.tokenizer();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = model.shape.vocab;
    let hidden = model.shape.hidden;

    let repo_tokens = tok.encode(&repo_bundle).expect("encode repo corpus");
    let turn1_suffix = tok
        .encode("\nUser (Turn 1): Audit prefix save/restore invariants across `SerialDecode`, `SpeculativeDecode`, and `FeatureTapBuffer`, then write a concise Rust design and helper implementation ensuring zero stale tap rows after rollback or prefix restore.\n\nAssistant:\n")
        .expect("encode turn1 suffix");
    let followup_prompts: Vec<Vec<u32>> = [
        "\nUser (Turn 2): Now write targeted Rust unit tests covering lattice alignment, trailing tap window pruning across multiple turns, and fail-closed shape mismatch handling.\n\nAssistant:\n",
        "\nUser (Turn 3): Next, inspect `attn_decode_loop.cu` and `spec_host.rs` in the repository context above and propose concrete guardrails to guarantee bit-exact parity across split-K chunk boundaries and CUDA Graph replay.\n\nAssistant:\n",
        "\nUser (Turn 4): Finally, summarize the exact host RAM and GPU VRAM budget of multi-turn prefix reuse at 32K, 64K, and 128K context and write a Rust validation checklist function.\n\nAssistant:\n",
        "\nUser (Turn 5): Add a regression test verifying `drop_above` evicts deeper tips whenever a shorter prefix is restored.\n\nAssistant:\n",
        "\nUser (Turn 6): Summarize the final review checklist in concise Rust doc comments.\n\nAssistant:\n",
    ]
    .iter()
    .map(|s| tok.encode(s).expect("encode followup"))
    .collect();

    let epoch_ms = || -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    };
    let percentile = |samples: &[f64], p: f64| -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let idx =
            ((p * (sorted.len().saturating_sub(1)) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    };

    let host_rss_mib = || -> f64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find(|line| line.starts_with("VmRSS:"))
                    .and_then(|line| line.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<f64>().ok())
            })
            .map_or(0.0, |kb| kb / 1024.0)
    };

    const PIECE: usize = crate::family::step::loop_step::step::PREFILL_ROWS;
    // Prefills `prompt[start..]` in `PIECE`-sized chunks, returning `(delta_prefill_sec, save_prefix_ms)`
    // so initial D2H state export + tap snapshot cost is measured separately from prefill compute.
    let prefill_with_saves = |exec: &mut dyn ExecutorOps<Session = DecodeSession>,
                              st: &mut DecodeSession,
                              prompt: &[u32],
                              start: usize,
                              root_pos: usize|
     -> (f64, f64) {
        let mut pos = start;
        let aligned_tip = (prompt.len() / PIECE) * PIECE;
        let mut prefill_sec = 0.0f64;
        let mut save_ms = 0.0f64;
        while pos < prompt.len() {
            let next = (pos + PIECE).min(prompt.len());
            let tp = std::time::Instant::now();
            exec.prefill(st, &prompt[pos..next]).expect("prefill piece");
            prefill_sec += tp.elapsed().as_secs_f64();
            pos = next;
            if pos == root_pos && pos < prompt.len() {
                let ts = std::time::Instant::now();
                let _ = exec.save_prefix(st, &prompt[..pos], SaveKind::Root);
                save_ms += ts.elapsed().as_secs_f64() * 1000.0;
            } else if pos == aligned_tip && pos.is_multiple_of(PIECE) {
                let ts = std::time::Instant::now();
                let _ = exec.save_prefix(st, &prompt[..pos], SaveKind::Tip);
                save_ms += ts.elapsed().as_secs_f64() * 1000.0;
            }
        }
        (prefill_sec, save_ms)
    };

    let mut context_reports = Vec::new();
    for (ctx_idx, &ctx_len) in ctx_lengths.iter().enumerate() {
        // Align Turn 1 prompt to a `PIECE` multiple so Turn 1 Tip saves cleanly at `ctx_len`.
        let aligned_ctx = (ctx_len / PIECE) * PIECE;
        let need_repo = aligned_ctx.saturating_sub(turn1_suffix.len());
        let mut turn1_prompt = Vec::with_capacity(aligned_ctx);
        while turn1_prompt.len() < need_repo {
            let take = (need_repo - turn1_prompt.len()).min(repo_tokens.len());
            turn1_prompt.extend_from_slice(&repo_tokens[..take]);
        }
        turn1_prompt.extend_from_slice(&turn1_suffix);
        assert_eq!(turn1_prompt.len(), aligned_ctx);

        let max_total_tokens = aligned_ctx + num_turns * (gen_tokens as usize + 128) + 256;
        let cache_rows = max_total_tokens;
        let root_pos = (4096usize.min(aligned_ctx / 2) / PIECE) * PIECE;

        let q8_kv_active = LoopStep::q8_kv(None, &model).expect("the pre-placement KV form");
        eprintln!(
            "\n=== Multi-turn coding benchmark: ctx={aligned_ctx} turns={num_turns} gen={gen_tokens} cache_rows={cache_rows} q8_kv={q8_kv_active} ==="
        );

        // 1. Draft-off baseline with `SerialDecode` PrefixStore.
        let (baseline_turn_prompts, baseline_turn_outputs, baseline_turns_json) = {
            let step = LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
                .expect("open coding baseline step");
            let card = CardStep::new(step, &gguf, &model).expect("card step");
            assert!(card.picks_on_device());
            let (mut exec, mut st) =
                serial_reuse_limits(card, eos.clone(), vocab, cache_rows, PIECE, CODING_LIMITS);

            // Warm CUDA graph once on a tiny prefix before Turn 1.
            {
                exec.reset(&mut st).unwrap();
                exec.prefill(&mut st, &turn1_prompt[..64]).unwrap();
                let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(8);
                while exec.decode(&mut st, &mut g).unwrap().finish.is_none() {}
            }

            let mut history_prompt = turn1_prompt.clone();
            let mut turn_prompts = Vec::with_capacity(num_turns);
            let mut turn_outputs = Vec::with_capacity(num_turns);
            let mut turns_json = Vec::with_capacity(num_turns);

            for turn in 0..num_turns {
                turn_prompts.push(history_prompt.clone());
                exec.reset(&mut st).unwrap();
                let pf_t0_ms = epoch_ms();
                let t_restore = std::time::Instant::now();
                let restored = if turn > 0 {
                    exec.restore_prefix_under(&mut st, &history_prompt, history_prompt.len())
                        .expect("restore baseline prefix")
                } else {
                    0
                };
                let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
                if turn > 0 {
                    assert!(
                        restored > 0,
                        "expected baseline prefix hit on turn {}",
                        turn + 1
                    );
                }
                let (delta_prefill_sec, save_prefix_ms) =
                    prefill_with_saves(&mut exec, &mut st, &history_prompt, restored, root_pos);
                let pf_t1_ms = epoch_ms();

                let mut g =
                    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
                let mut out = Vec::new();
                let mut token_itl_ms = Vec::new();
                let dec_t0_ms = epoch_ms();
                let t_dec = std::time::Instant::now();
                let mut first_step_ms = 0.0f64;
                loop {
                    let s0 = std::time::Instant::now();
                    let batch = exec.decode(&mut st, &mut g).unwrap();
                    let dt_ms = s0.elapsed().as_secs_f64() * 1000.0;
                    let n = batch.tokens.len();
                    if out.is_empty() {
                        first_step_ms = dt_ms;
                    } else if n > 0 {
                        for _ in 0..n {
                            token_itl_ms.push(dt_ms / n as f64);
                        }
                    }
                    out.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                let decode_sec = t_dec.elapsed().as_secs_f64();
                let dec_t1_ms = epoch_ms();
                let ttft_ms =
                    restore_ms + save_prefix_ms + delta_prefill_sec * 1000.0 + first_step_ms;
                let total_turn_sec =
                    (restore_ms + save_prefix_ms) / 1000.0 + delta_prefill_sec + decode_sec;
                let decode_tok_s = out.len() as f64 / decode_sec.max(1e-9);
                let info = ctx.memory_info().expect("memory_info");
                let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
                let free_mib = info.free as f64 / (1024.0 * 1024.0);
                let rss_mib = host_rss_mib();
                let delta_tokens = history_prompt.len().saturating_sub(restored);
                let hit_pct = 100.0 * restored as f64 / history_prompt.len().max(1) as f64;
                eprintln!(
                    "ctx={aligned_ctx:6} turn={} draft-off : prompt={:6} restored={:6} ({:5.1}%) delta={:5} | restore={restore_ms:5.2}ms save={save_prefix_ms:5.2}ms ttft={ttft_ms:8.1}ms | decode={decode_tok_s:6.2} tok/s (1.000x) itl50={:.2}ms | turn={total_turn_sec:6.2}s | vram={used_mib:.1} MiB rss={rss_mib:.0} MiB",
                    turn + 1,
                    history_prompt.len(),
                    restored,
                    hit_pct,
                    delta_tokens,
                    percentile(&token_itl_ms, 0.50),
                );
                let mut turn_obj = serde_json::json!({
                    "turn": turn + 1,
                    "prompt_tokens": history_prompt.len(),
                    "restored_tokens": restored,
                    "delta_tokens": delta_tokens,
                    "prefix_hit_pct": hit_pct,
                    "restore_ms": restore_ms,
                    "save_prefix_ms": save_prefix_ms,
                    "delta_prefill_sec": delta_prefill_sec,
                    "ttft_ms": ttft_ms,
                    "decode_sec": decode_sec,
                    "total_turn_sec": total_turn_sec,
                    "decode_tokens": out.len(),
                    "decode_tok_s": decode_tok_s,
                    "speedup_vs_draft_off": 1.0,
                    "turn_speedup_vs_draft_off": 1.0,
                });
                let extra = serde_json::json!({
                    "itl_p50_ms": percentile(&token_itl_ms, 0.50),
                    "itl_p95_ms": percentile(&token_itl_ms, 0.95),
                    "itl_p99_ms": percentile(&token_itl_ms, 0.99),
                    "peak_vram_mib": used_mib,
                    "free_vram_mib": free_mib,
                    "host_rss_mib": rss_mib,
                    "turn_t0_ms": pf_t0_ms,
                    "turn_t1_ms": dec_t1_ms,
                    "prefill_t0_ms": pf_t0_ms,
                    "prefill_t1_ms": pf_t1_ms,
                    "decode_t0_ms": dec_t0_ms,
                    "decode_t1_ms": dec_t1_ms,
                });
                turn_obj
                    .as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                turns_json.push(turn_obj);
                turn_outputs.push(out.clone());
                if turn + 1 < num_turns
                    && let Some(followup) = followup_prompts.get(turn)
                {
                    history_prompt.extend_from_slice(&out);
                    history_prompt.extend_from_slice(followup);
                }
            }
            (turn_prompts, turn_outputs, turns_json)
        };

        // 2. Compare DFlash2 fixed `k=3` and `adaptive (cap=4)` with `PrefixStore` + `TapSnapshot`.
        let mut config_reports = Vec::new();
        for (label, k, adaptive) in [("k=3", 3usize, false), ("adaptive", 4usize, true)] {
            let mut step =
                LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
                    .expect("open coding spec step");
            step.enable_verify_spec(k).expect("enable_verify_spec");
            let head = step.head_ref();
            let visits = step.visit_count();
            let opts = Dflash2ServeOptions {
                drafter_path: std::path::PathBuf::from(&drafter_path),
                max_drafts: Some(k),
                adaptive,
                tap_mode: Dflash2TapMode::Pre,
                verify_graphs: true,
            };
            let (exec, active_k) = open_dflash2_executor(
                step,
                Rc::clone(&ctx),
                head,
                &gguf,
                vocab,
                hidden,
                visits,
                eos.clone(),
                vocab,
                cache_rows,
                &opts,
            )
            .expect("open_dflash2_executor");
            assert_eq!(active_k, k);
            let budget =
                crate::family::mem::host_store_budget(crate::family::mem::process_resident_bytes());
            let mut exec = exec.with_reuse_limits(
                PIECE,
                budget,
                crate::family::step::keep::admit,
                CODING_LIMITS,
            );

            // Short warmup on 64 tokens so kernels/graphs initialize before Turn 1.
            {
                let mut st = DecodeSession::default();
                exec.reset(&mut st).unwrap();
                exec.prefill(&mut st, &turn1_prompt[..64]).unwrap();
                let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(6);
                while exec.decode(&mut st, &mut g).unwrap().finish.is_none() {}
            }

            let mut st = DecodeSession::default();
            let mut turns_json = Vec::with_capacity(num_turns);
            let mut cold_turn2_verified = false;

            for turn in 0..num_turns {
                let prompt = &baseline_turn_prompts[turn];
                let _ = crate::family::step::spec_host::take_verify_graph_counts();
                exec.speculator_mut().stats = Default::default();
                exec.speculator_mut().timing = Default::default();
                let (ec_h0, ec_m0) = exec.model().backend().embed_cache_stats();

                exec.reset(&mut st).unwrap();
                let pf_t0_ms = epoch_ms();
                let t_restore = std::time::Instant::now();
                let restored = if turn > 0 {
                    exec.restore_prefix_under(&mut st, prompt, prompt.len())
                        .expect("restore spec prefix")
                } else {
                    0
                };
                let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
                if turn > 0 {
                    assert!(
                        restored > 0,
                        "expected DFlash2 prefix hit for {label} on turn {}",
                        turn + 1
                    );
                }
                let (delta_prefill_sec, save_prefix_ms) =
                    prefill_with_saves(&mut exec, &mut st, prompt, restored, root_pos);
                let pf_t1_ms = epoch_ms();

                let mut g =
                    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
                let mut out = Vec::new();
                let mut token_itl_ms = Vec::new();
                let dec_t0_ms = epoch_ms();
                let t_dec = std::time::Instant::now();
                let mut first_step_ms = 0.0f64;
                loop {
                    let s0 = std::time::Instant::now();
                    let batch = exec.decode(&mut st, &mut g).unwrap();
                    let dt_ms = s0.elapsed().as_secs_f64() * 1000.0;
                    let n = batch.tokens.len();
                    if out.is_empty() {
                        first_step_ms = dt_ms;
                    } else if n > 0 {
                        for _ in 0..n {
                            token_itl_ms.push(dt_ms / n as f64);
                        }
                    }
                    out.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                let decode_sec = t_dec.elapsed().as_secs_f64();
                let dec_t1_ms = epoch_ms();
                assert_eq!(
                    out,
                    baseline_turn_outputs[turn],
                    "exact greedy parity mismatch for {label} at ctx={aligned_ctx} turn={}",
                    turn + 1
                );

                let stats = &exec.speculator().stats;
                let timing = exec.speculator().timing();
                let (verify_captures, verify_replays) =
                    crate::family::step::spec_host::take_verify_graph_counts();
                let (ec_h1, ec_m1) = exec.model().backend().embed_cache_stats();
                let ec_hits = ec_h1.saturating_sub(ec_h0);
                let ec_misses = ec_m1.saturating_sub(ec_m0);
                let info = ctx.memory_info().expect("memory_info");
                let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
                let free_mib = info.free as f64 / (1024.0 * 1024.0);
                let rss_mib = host_rss_mib();
                let ttft_ms =
                    restore_ms + save_prefix_ms + delta_prefill_sec * 1000.0 + first_step_ms;
                let total_turn_sec =
                    (restore_ms + save_prefix_ms) / 1000.0 + delta_prefill_sec + decode_sec;
                let decode_tok_s = out.len() as f64 / decode_sec.max(1e-9);
                let base_dec = baseline_turns_json[turn]["decode_tok_s"]
                    .as_f64()
                    .unwrap_or(1.0);
                let base_turn_sec = baseline_turns_json[turn]["total_turn_sec"]
                    .as_f64()
                    .unwrap_or(1.0);
                let speedup = decode_tok_s / base_dec.max(1e-9);
                let turn_speedup = base_turn_sec / total_turn_sec.max(1e-9);
                let tok_per_step = if stats.windows > 0 {
                    (stats.windows + stats.accepted) as f64 / stats.windows as f64
                } else {
                    1.0
                };
                let delta_tokens = prompt.len().saturating_sub(restored);
                let hit_pct = 100.0 * restored as f64 / prompt.len().max(1) as f64;
                eprintln!(
                    "ctx={aligned_ctx:6} turn={} {label:9}: prompt={:6} restored={:6} ({:5.1}%) delta={:5} | restore={restore_ms:5.2}ms save={save_prefix_ms:5.2}ms ttft={ttft_ms:8.1}ms | decode={decode_tok_s:6.2} tok/s ({speedup:.3}x) itl50={:.2}ms | t/s={tok_per_step:.2} drft={:.2}ms ver={:.2}ms | g={verify_captures}c/{verify_replays}r ec={ec_hits}h/{ec_misses}m | turn={total_turn_sec:6.2}s ({turn_speedup:.3}x) | vram={used_mib:.1} MiB rss={rss_mib:.0} MiB",
                    turn + 1,
                    prompt.len(),
                    restored,
                    hit_pct,
                    delta_tokens,
                    percentile(&token_itl_ms, 0.50),
                    timing.mean_draft_ms(),
                    timing.mean_verify_ms(),
                );
                let mut turn_obj = serde_json::json!({
                    "turn": turn + 1,
                    "prompt_tokens": prompt.len(),
                    "restored_tokens": restored,
                    "delta_tokens": delta_tokens,
                    "prefix_hit_pct": hit_pct,
                    "restore_ms": restore_ms,
                    "save_prefix_ms": save_prefix_ms,
                    "delta_prefill_sec": delta_prefill_sec,
                    "ttft_ms": ttft_ms,
                    "decode_sec": decode_sec,
                    "total_turn_sec": total_turn_sec,
                    "decode_tokens": out.len(),
                    "decode_tok_s": decode_tok_s,
                    "speedup_vs_draft_off": speedup,
                    "turn_speedup_vs_draft_off": turn_speedup,
                    "itl_p50_ms": percentile(&token_itl_ms, 0.50),
                    "itl_p95_ms": percentile(&token_itl_ms, 0.95),
                    "itl_p99_ms": percentile(&token_itl_ms, 0.99),
                    "tokens_per_step": tok_per_step,
                    "windows": stats.windows,
                    "drafts_proposed": stats.drafted,
                    "drafts_accepted": stats.accepted,
                });
                let extra = serde_json::json!({
                    "mean_draft_ms": timing.mean_draft_ms(),
                    "mean_verify_ms": timing.mean_verify_ms(),
                    "verify_graph_captures": verify_captures,
                    "verify_graph_replays": verify_replays,
                    "embed_cache_hits": ec_hits,
                    "embed_cache_misses": ec_misses,
                    "peak_vram_mib": used_mib,
                    "free_vram_mib": free_mib,
                    "host_rss_mib": rss_mib,
                    "exact_parity": true,
                    "turn_t0_ms": pf_t0_ms,
                    "turn_t1_ms": dec_t1_ms,
                    "prefill_t0_ms": pf_t0_ms,
                    "prefill_t1_ms": pf_t1_ms,
                    "decode_t0_ms": dec_t0_ms,
                    "decode_t1_ms": dec_t1_ms,
                });
                turn_obj
                    .as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                turns_json.push(turn_obj);
            }

            // Optional cold-vs-restored Turn 2 + branched-from-Root exactness check on first context.
            let mut branch_verified = false;
            if verify_cold_turn2 && ctx_idx == 0 && !adaptive {
                // (a) Branch off Turn 1's earlier Root (dropping deeper Turn 2-4 Tips) vs cold.
                let mut branch_prompt = turn1_prompt[..root_pos].to_vec();
                let branch_q = tok
                    .encode("\nUser (Branched): Rewind to the repository root and list the three most critical safety invariants in `executor.rs` as concise Rust bullet comments.\n\nAssistant:\n")
                    .expect("encode branch prompt");
                branch_prompt.extend_from_slice(&branch_q);

                exec.reset(&mut st).unwrap();
                let br_restored = exec
                    .restore_prefix_under(&mut st, &branch_prompt, branch_prompt.len())
                    .expect("restore root for branch");
                assert_eq!(
                    br_restored, root_pos,
                    "branched turn must restore Root@{root_pos} (got {br_restored})"
                );
                for chunk in branch_prompt[br_restored..].chunks(PIECE) {
                    exec.prefill(&mut st, chunk).unwrap();
                }
                let mut g_br =
                    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(128);
                let mut br_warm = Vec::new();
                loop {
                    let batch = exec.decode(&mut st, &mut g_br).unwrap();
                    br_warm.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                exec.reset(&mut st).unwrap();
                for chunk in branch_prompt.chunks(PIECE) {
                    exec.prefill(&mut st, chunk).unwrap();
                }
                let mut g_br_cold =
                    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(128);
                let mut br_cold = Vec::new();
                loop {
                    let batch = exec.decode(&mut st, &mut g_br_cold).unwrap();
                    br_cold.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                assert_eq!(
                    br_warm, br_cold,
                    "branched restore off Root@{root_pos} diverged from cold execution"
                );
                branch_verified = true;
                eprintln!(
                    "ctx={aligned_ctx:6} branched-from-Root@{root_pos} exactness verified ({} tokens bit-identical)",
                    br_warm.len()
                );

                // (b) Cold Turn 2 vs prefix-restored Turn 2 bit-identical check.
                let prompt2 = &baseline_turn_prompts[1];
                exec.reset(&mut st).unwrap();
                for chunk in prompt2.chunks(PIECE) {
                    exec.prefill(&mut st, chunk).unwrap();
                }
                let mut g =
                    GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(gen_tokens);
                let mut cold_t2 = Vec::new();
                loop {
                    let batch = exec.decode(&mut st, &mut g).unwrap();
                    cold_t2.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                assert_eq!(
                    cold_t2, baseline_turn_outputs[1],
                    "cold Turn 2 diverged from prefix-restored Turn 2 at ctx={aligned_ctx}"
                );
                cold_turn2_verified = true;
                eprintln!(
                    "ctx={aligned_ctx:6} cold-vs-restored Turn 2 exactness verified ({} tokens bit-identical)",
                    cold_t2.len()
                );
            }

            config_reports.push(serde_json::json!({
                "label": label,
                "max_drafts": k,
                "adaptive": adaptive,
                "cold_turn2_verified": cold_turn2_verified,
                "branch_verified": branch_verified,
                "turns": turns_json,
            }));
        }

        context_reports.push(serde_json::json!({
            "context_tokens": aligned_ctx,
            "cache_rows": cache_rows,
            "q8_kv": q8_kv_active,
            "turns": num_turns,
            "gen_tokens": gen_tokens,
            "baseline_turns": baseline_turns_json,
            "configs": config_reports,
        }));
    }

    let report = serde_json::json!({
        "gen_tokens": gen_tokens,
        "turns": num_turns,
        "contexts": context_reports,
    });
    if let Ok(out_path) = std::env::var("FIFI_CODING_OUT") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write coding benchmark report");
        eprintln!("wrote multi-turn coding report to {out_path}");
    }
}

/// Frozen teacher-forced KL/NLL non-inferiority gate (`Int8G32` KV vs `F16` KV reference) on
/// SenseNova-Loop-9B (GQA 4:1, head_dim 256) plus measured `256K` and `512K` KV/admission memory
/// envelope report.
#[test]
#[ignore = "requires SENSENOVA_GGUF on GPU"]
fn sensenova_q8_kv_quality_and_512k_envelope() {
    use crate::family::mem::DEVICE;
    use crate::family::session::TokenStepper;
    use crate::family::step::attend::plane_bytes;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let Some(target_path) = std::env::var_os("SENSENOVA_GGUF") else {
        panic!("set SENSENOVA_GGUF to SenseNova-Loop-9B GGUF");
    };
    if !device_present("sensenova_q8_kv_quality_and_512k_envelope") {
        panic!("CUDA device not present");
    }

    let prompt_tokens: usize = std::env::var("FIFI_Q8_KL_PROMPT_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let score_tokens: usize = std::env::var("FIFI_Q8_KL_SCORE_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open target gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let bundle = bundle_from_gguf(std::path::Path::new(&target_path)).expect("gguf tokenizer");
    let tok = bundle.tokenizer();
    let vocab = model.shape.vocab;

    // 1. Measure F16 vs Int8G32 KV bytes/pos and actual 256K/512K memory envelope.
    let s = &model.shape;
    let (_, sl) = crate::family::step::trunk_recipe::layers(&model.visits, model.blocks);
    let f16_bytes_per_pos = 2 * sl.attend * plane_bytes(1, s.heads_kv, s.head_dim, false);
    let q8_bytes_per_pos = 2 * sl.attend * plane_bytes(1, s.heads_kv, s.head_dim, true);
    let info_weights = ctx.memory_info().expect("memory_info");
    let weights_used_mib = (info_weights.total - info_weights.free) as f64 / (1024.0 * 1024.0);
    let free_after_weights_mib = info_weights.free as f64 / (1024.0 * 1024.0);
    let kv_256k_f16_mib = (262_144usize * f16_bytes_per_pos) as f64 / (1024.0 * 1024.0);
    let kv_256k_q8_mib = (262_144usize * q8_bytes_per_pos) as f64 / (1024.0 * 1024.0);
    let kv_512k_f16_mib = (524_288usize * f16_bytes_per_pos) as f64 / (1024.0 * 1024.0);
    let kv_512k_q8_mib = (524_288usize * q8_bytes_per_pos) as f64 / (1024.0 * 1024.0);
    let base_floor_mib = DEVICE
        .runtime_overhead_floor
        .max(DEVICE.embedding_table_reserve) as f64
        / (1024.0 * 1024.0);
    eprintln!(
        "memory_envelope: attend_visits={} kv_heads={} head_dim={} | f16={} B/pos q8={} B/pos ({:.1}% KV reduction)",
        sl.attend,
        s.heads_kv,
        s.head_dim,
        f16_bytes_per_pos,
        q8_bytes_per_pos,
        (1.0 - q8_bytes_per_pos as f64 / f16_bytes_per_pos as f64) * 100.0,
    );
    eprintln!(
        "memory_envelope: weights+base={weights_used_mib:.1} MiB free={free_after_weights_mib:.1} MiB floor={base_floor_mib:.1} MiB | 256K KV: f16={kv_256k_f16_mib:.1} MiB q8={kv_256k_q8_mib:.1} MiB | 512K KV: f16={kv_512k_f16_mib:.1} MiB q8={kv_512k_q8_mib:.1} MiB"
    );

    // 2. Teacher-forced KL(F16 || Int8G32) and delta-NLL on real repository source code.
    let src_text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/family/executor.rs"
    ))
    .expect("read executor.rs");
    let all_ids = tok.encode(&src_text).expect("encode executor.rs");
    let total_need = prompt_tokens + score_tokens + 1;
    assert!(
        all_ids.len() >= total_need,
        "corpus has {} tokens, need {total_need}",
        all_ids.len()
    );
    let prefix = &all_ids[..prompt_tokens];
    let eval_stream = &all_ids[prompt_tokens..prompt_tokens + score_tokens + 1];
    let cache_rows = total_need + 64;

    let collect_logits = |q8_kv: bool| -> Vec<Vec<f32>> {
        let step = LoopStep::open_model_with_kv(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            cache_rows,
            q8_kv,
        )
        .expect("open step");
        let mut card = CardStep::new(step, &gguf, &model).expect("card step");
        card.reset().expect("reset");
        card.feed_rows(prefix).expect("prefill prefix");
        let mut out = Vec::with_capacity(score_tokens);
        for &tok_id in &eval_stream[..score_tokens] {
            let logits = card.logits(tok_id).expect("logits");
            assert!(logits.len() >= vocab);
            out.push(logits[..vocab].to_vec());
        }
        out
    };

    let f16_logits = collect_logits(false);
    let q8_logits = collect_logits(true);

    let log_softmax_f64 = |row: &[f32]| -> Vec<f64> {
        let max_v = row
            .iter()
            .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
        let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();
        row.iter().map(|&v| f64::from(v) - lse).collect()
    };

    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut sum_nll_f16 = 0.0f64;
    let mut sum_nll_q8 = 0.0f64;
    let mut top1_matches = 0usize;
    for i in 0..score_tokens {
        let target_tok = eval_stream[i + 1] as usize;
        let lp_f16 = log_softmax_f64(&f16_logits[i]);
        let lp_q8 = log_softmax_f64(&q8_logits[i]);
        let mut kl = 0.0f64;
        for v in 0..vocab {
            let p = lp_f16[v].exp();
            kl += p * (lp_f16[v] - lp_q8[v]);
        }
        kl = kl.max(0.0);
        sum_kl += kl;
        max_kl = max_kl.max(kl);
        sum_nll_f16 += -lp_f16[target_tok];
        sum_nll_q8 += -lp_q8[target_tok];
        let arg_f16 = f16_logits[i]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx);
        let arg_q8 = q8_logits[i]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx);
        if arg_f16 == arg_q8 {
            top1_matches += 1;
        }
    }
    let mean_kl = sum_kl / score_tokens as f64;
    let nll_f16 = sum_nll_f16 / score_tokens as f64;
    let nll_q8 = sum_nll_q8 / score_tokens as f64;
    let delta_nll = nll_q8 - nll_f16;
    let top1_pct = 100.0 * top1_matches as f64 / score_tokens as f64;
    eprintln!(
        "q8_kv_quality_gate: prompt={prompt_tokens} scored={score_tokens} | mean_kl={mean_kl:.6} max_kl={max_kl:.6} | nll_f16={nll_f16:.5} nll_q8={nll_q8:.5} delta_nll={delta_nll:+.6} | top1_match={top1_matches}/{score_tokens} ({top1_pct:.2}%)"
    );
    assert!(
        mean_kl <= 0.01,
        "Int8G32 mean KL {mean_kl:.6} exceeded 0.01 non-inferiority gate"
    );
    assert!(
        delta_nll.abs() <= 0.02,
        "Int8G32 |delta_nll| {:.6} exceeded 0.02 non-inferiority gate",
        delta_nll.abs()
    );
}

struct SynthG4Fixture {
    ctx: Rc<CudaContext>,
    model: crate::family::step::trunk_recipe::Model,
    routing: crate::family::step::loop_step::step::Routing,
    loaded: crate::family::project::cuda::CudaWeights,
    embed_table: Vec<f32>,
}

const SYNTH_HIDDEN: usize = 256;
const SYNTH_FF: usize = 512;
const SYNTH_HQ: usize = 16;
const SYNTH_HKV: usize = 4;
const SYNTH_HD: usize = 256;
const SYNTH_VOCAB: usize = 256;
const SYNTH_CEILING_ROWS: usize = 512;

impl SynthG4Fixture {
    fn open() -> Self {
        use crate::family::project::cuda::{CudaWeight, CudaWeights};
        use crate::family::step::loop_shape::{LoopShape, RopePlan};
        use crate::family::step::trunk_recipe::{Blocks, Model, Visit, every_nth_attends};
        use crate::kernels::cuda::QuantTensor;
        use crate::weights::GgufType;

        fn lcg_f32(state: &mut u64) -> f32 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }

        fn q8_0_weight(
            ctx: &CudaContext,
            name: &str,
            rows: usize,
            k: usize,
            seed: u64,
            scale: f32,
        ) -> CudaWeight {
            let blocks_per_row = k / 32;
            let row_bytes = blocks_per_row * 34;
            let source_len = rows * row_bytes;
            let mut data = vec![0u8; source_len];
            let mut rng = seed;
            let scale_bits = half::f16::from_f32(scale).to_le_bytes();
            for row in 0..rows {
                for blk in 0..blocks_per_row {
                    let off = row * row_bytes + blk * 34;
                    data[off..off + 2].copy_from_slice(&scale_bits);
                    for j in 0..32 {
                        let q = (lcg_f32(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                        data[off + 2 + j] = q as u8;
                    }
                }
            }
            let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                dst.copy_from_slice(&data[at..at + dst.len()]);
                Ok(())
            };
            let weight = ctx
                .upload_native(
                    QuantTensor {
                        name: "synth_g4",
                        ty: GgufType::Q80,
                        n_rows: rows,
                        k,
                        source_len,
                    },
                    1 << 20,
                    &mut read,
                )
                .unwrap();
            CudaWeight::Native {
                name: name.to_owned(),
                weight,
            }
        }

        fn raw_f32(ctx: &CudaContext, name: &str, vals: &[f32]) -> CudaWeight {
            CudaWeight::Raw {
                name: name.to_owned(),
                ty: GgufType::F32,
                buffer: ctx.upload(&le_f32(vals)).unwrap(),
            }
        }

        let ctx = Rc::new(CudaContext::new().unwrap());
        let shape = LoopShape {
            hidden: SYNTH_HIDDEN,
            feed_forward: SYNTH_FF,
            heads_q: SYNTH_HQ,
            heads_kv: SYNTH_HKV,
            head_dim: SYNTH_HD,
            delta_key_heads: 2,
            delta_key_dim: 128,
            delta_value_heads: 4,
            delta_value_dim: 128,
            conv_kernel: 4,
            vocab: SYNTH_VOCAB,
            context: SYNTH_CEILING_ROWS,
            eps: 1e-6,
        };
        let visits: Vec<Visit> = every_nth_attends(4, 4);
        let model = Model {
            family: "sensenova",
            identity: crate::family::kv_format::policy::CheckpointIdentity::fixture(),
            shape,
            visits,
            blocks: Blocks {
                split_delta_inputs: false,
                experts: false,
            },
            experts: None,
            rope: RopePlan {
                dims: 64,
                sections: [32, 0, 0, 0],
                freq_base: 10_000.0,
                factor: 1.0,
                original_context: SYNTH_CEILING_ROWS,
            },
        };
        let routing = crate::family::step::loop_step::step::Routing {
            pre_scale: 1.0,
            iterations: 1,
            fixed_identity: false,
        };
        let ones_h = vec![1.0_f32; SYNTH_HIDDEN];
        let ones_hd = vec![1.0_f32; SYNTH_HD];
        let ones_vd = vec![1.0_f32; shape.delta_value_dim];
        let mut weights_vec = vec![
            raw_f32(&ctx, "output_norm.weight", &ones_h),
            q8_0_weight(&ctx, "output.weight", SYNTH_VOCAB, SYNTH_HIDDEN, 101, 0.01),
        ];
        for b in 0..4usize {
            let stem = format!("blk.{b}");
            weights_vec.push(raw_f32(&ctx, &format!("{stem}.attn_norm.weight"), &ones_h));
            weights_vec.push(raw_f32(
                &ctx,
                &format!("{stem}.post_attention_norm.weight"),
                &ones_h,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ffn_gate.weight"),
                SYNTH_FF,
                SYNTH_HIDDEN,
                200 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ffn_up.weight"),
                SYNTH_FF,
                SYNTH_HIDDEN,
                300 + b as u64,
                0.002,
            ));
            weights_vec.push(q8_0_weight(
                &ctx,
                &format!("{stem}.ffn_down.weight"),
                SYNTH_HIDDEN,
                SYNTH_FF,
                400 + b as u64,
                0.002,
            ));
            if b != 3 {
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.attn_qkv_gate.weight"),
                    shape.qkvz_dim(),
                    SYNTH_HIDDEN,
                    500 + b as u64,
                    0.002,
                ));
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.ssm_beta_alpha.weight"),
                    2 * shape.delta_value_heads,
                    SYNTH_HIDDEN,
                    600 + b as u64,
                    0.002,
                ));
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.ssm_out.weight"),
                    SYNTH_HIDDEN,
                    shape.delta_inner(),
                    700 + b as u64,
                    0.002,
                ));
                weights_vec.push(raw_f32(
                    &ctx,
                    &format!("{stem}.ssm_conv1d.weight"),
                    &vec![0.1_f32; shape.conv_dim() * shape.conv_kernel],
                ));
                weights_vec.push(raw_f32(
                    &ctx,
                    &format!("{stem}.ssm_a"),
                    &vec![-0.2_f32; shape.delta_value_heads],
                ));
                weights_vec.push(raw_f32(
                    &ctx,
                    &format!("{stem}.ssm_dt.bias"),
                    &vec![0.05_f32; shape.delta_value_heads],
                ));
                weights_vec.push(raw_f32(&ctx, &format!("{stem}.ssm_norm.weight"), &ones_vd));
            } else {
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.attn_q.weight"),
                    2 * SYNTH_HQ * SYNTH_HD,
                    SYNTH_HIDDEN,
                    801,
                    0.0015,
                ));
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.attn_k.weight"),
                    SYNTH_HKV * SYNTH_HD,
                    SYNTH_HIDDEN,
                    802,
                    0.0015,
                ));
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.attn_v.weight"),
                    SYNTH_HKV * SYNTH_HD,
                    SYNTH_HIDDEN,
                    803,
                    0.0015,
                ));
                weights_vec.push(q8_0_weight(
                    &ctx,
                    &format!("{stem}.attn_output.weight"),
                    SYNTH_HIDDEN,
                    SYNTH_HQ * SYNTH_HD,
                    804,
                    0.001,
                ));
                weights_vec.push(raw_f32(
                    &ctx,
                    &format!("{stem}.attn_q_norm.weight"),
                    &ones_hd,
                ));
                weights_vec.push(raw_f32(
                    &ctx,
                    &format!("{stem}.attn_k_norm.weight"),
                    &ones_hd,
                ));
            }
        }
        let loaded = CudaWeights::from_weights(weights_vec).unwrap();
        let mut embed_table = vec![0.0_f32; SYNTH_VOCAB * SYNTH_HIDDEN];
        let mut rng = 0xCAFE_4444_0001_u64;
        for v in &mut embed_table {
            *v = 0.25 * lcg_f32(&mut rng);
        }
        Self {
            ctx,
            model,
            routing,
            loaded,
            embed_table,
        }
    }

    fn gather(&self, toks: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(toks.len() * SYNTH_HIDDEN);
        for &t in toks {
            let base = (t as usize) * SYNTH_HIDDEN;
            out.extend_from_slice(&self.embed_table[base..base + SYNTH_HIDDEN]);
        }
        out
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits[..SYNTH_VOCAB]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }
}

#[test]
fn loopstep_group4_q8_batched_window_parity_and_graph_replay() {
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::step::loop_step::step::LoopStep;

    if !device_present("loopstep_group4_q8_batched_window_parity_and_graph_replay") {
        return;
    }

    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    // No receipt names a synthetic fixture, so the automatic answer is F16; the test asks for
    // Int8G32 explicitly to exercise the format-identity separation.
    assert!(!LoopStep::q8_kv(None, &f.model).expect("the pre-placement KV form"));

    let mut batched = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
    )
    .expect("open explicit g4 Int8G32 step");
    let f16_step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open explicit f16 step");
    assert_eq!(batched.kv_format_label(), "int8-g32");
    assert_eq!(f16_step.kv_format_label(), "f16");
    assert_ne!(batched.prefix_path(), f16_step.prefix_path());
    assert!(batched.numeric_path().starts_with("kv int8-g32"));
    assert!(f16_step.numeric_path().starts_with("kv f16"));
    assert!(batched.can_batch_window());
    assert!(!f16_step.can_batch_window());
    drop(f16_step);

    let mut seq = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
    )
    .expect("open sequential reference g4 Int8G32 step");

    // Three live concurrent sessions with distinct prompt lengths crossing 64-key tile boundaries.
    let prompts: [Vec<u32>; 3] = [
        (0..71u32)
            .map(|i| (i * 7 + 3) % (SYNTH_VOCAB as u32))
            .collect(),
        (0..135u32)
            .map(|i| (i * 11 + 5) % (SYNTH_VOCAB as u32))
            .collect(),
        (0..205u32)
            .map(|i| (i * 19 + 13) % (SYNTH_VOCAB as u32))
            .collect(),
    ];
    let mut parts_b = [
        batched.new_part(256).unwrap(),
        batched.new_part(256).unwrap(),
        batched.new_part(256).unwrap(),
    ];
    let mut parts_s = [
        seq.new_part(256).unwrap(),
        seq.new_part(256).unwrap(),
        seq.new_part(256).unwrap(),
    ];
    for i in 0..3 {
        let emb = f.gather(&prompts[i]);
        batched.swap_part(&mut parts_b[i]);
        batched.prefill(&emb, 0).unwrap();
        batched.swap_part(&mut parts_b[i]);
        parts_b[i].fed = prompts[i].len();

        seq.swap_part(&mut parts_s[i]);
        seq.prefill(&emb, 0).unwrap();
        seq.swap_part(&mut parts_s[i]);
        parts_s[i].fed = prompts[i].len();
    }
    // Exercise dynamic grow_part on live Int8G32 group=4 sessions before batched decode.
    batched
        .grow_part(&mut parts_b[1], SYNTH_CEILING_ROWS)
        .unwrap();
    batched
        .grow_part(&mut parts_b[2], SYNTH_CEILING_ROWS)
        .unwrap();
    seq.grow_part(&mut parts_s[1], SYNTH_CEILING_ROWS).unwrap();
    seq.grow_part(&mut parts_s[2], SYNTH_CEILING_ROWS).unwrap();

    // Run 8 decode steps comparing batched WindowWalk (`step_parts_drawn`) against sequential
    // per-session decode with CUDA Graph capture + replay (`decode`).
    let greedy = Sampler::new(SamplingParams::greedy(), 0);
    let mut cur = [17u32, 42u32, 99u32];
    for step_idx in 0..8usize {
        let [p0, p1, p2] = &mut parts_b;
        let drawn_b = batched
            .step_parts_drawn(
                &mut [p0, p1, p2],
                &cur,
                &[&greedy, &greedy, &greedy],
                SYNTH_VOCAB,
                |t| Ok(f.gather(t)),
            )
            .expect("batched g4 Int8G32 step_parts_drawn");

        let mut drawn_s = Vec::with_capacity(3);
        for i in 0..3 {
            let emb = f.gather(&[cur[i]]);
            let pos = parts_s[i].fed;
            seq.swap_part(&mut parts_s[i]);
            seq.decode(&emb, pos).expect("sequential g4 decode + graph");
            let logits = drain_row(&f.ctx, &seq);
            seq.swap_part(&mut parts_s[i]);
            parts_s[i].fed = pos + 1;
            drawn_s.push(SynthG4Fixture::argmax(&logits));
        }
        assert_eq!(
            drawn_b, drawn_s,
            "g4 Int8G32 batched WindowWalk diverged from sequential graph decode at step {step_idx}"
        );
        cur = [drawn_b[0], drawn_b[1], drawn_b[2]];
    }
    eprintln!(
        "loopstep_group4_q8_batched_window: 3 live sessions x 8 steps matched sequential graph decode bit-identically"
    );
}

#[test]
fn loop_step_park_format_mismatch_fails_closed() {
    use crate::family::kv_format::KvTransformMeta;
    use crate::family::session_park::{AnchorKind, SessionParkConfig, SessionParkStore};
    use crate::family::step::loop_step::step::LoopStep;

    if !device_present("loop_step_park_format_mismatch_fails_closed") {
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    const PERSIST_POS: usize = crate::family::kv_disk::MIN_POSITIONS + 16;
    const PERSIST_CELLS: usize = PERSIST_POS + 16;
    let persist_prompt: Vec<u32> = (0..(PERSIST_POS + 8) as u32)
        .map(|i| (i * 13 + 7) % (SYNTH_VOCAB as u32))
        .collect();
    let mut step_reopen = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        PERSIST_CELLS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("reopen rotated LoopStep");
    let park_dir = tempfile::tempdir().unwrap();
    let park_cfg = SessionParkConfig {
        session_park: true,
        semantic_anchors: true,
        block_tokens: 128,
        max_entries: 4,
        park_budget_bytes: 128 * 1024 * 1024,
        nvme_dir: Some(park_dir.path().join("spill")),
        nvme_max_bytes: Some(256 * 1024 * 1024),
        ..SessionParkConfig::default()
    };
    // U-12 format arm: an F16-expecting store (`ParkKvFormat::F16`) against an Int8G32 state whose
    // transform MATCHES (the spec carries the same rotation). Only the format check in
    // `ensure_loop_step_kv_compatible` rejects this; the pre-U-12 transform-only gate accepted it.
    let mut park_format_mismatch = SessionParkStore::from_loop_step_config(
        &f.ctx,
        step_reopen.resolved_spec(),
        crate::family::session_park::ParkKvFormat::F16,
        park_cfg,
    )
    .expect("F16-expecting loop_step park store");
    let park_cancel = std::sync::atomic::AtomicBool::new(false);
    let anchor_key = &persist_prompt[..PERSIST_POS + 1];
    let save_err = step_reopen
        .park_save_anchor(
            &mut park_format_mismatch,
            anchor_key,
            AnchorKind::PostDecode,
            &park_cancel,
        )
        .expect_err(
            "Int8G32 state must fail closed on F16-expecting park store (U-12 format check)",
        );
    assert!(
        matches!(&save_err, crate::EngError::BadRequest(m) if m.contains("KV format mismatch")),
        "save must reject on the format arm, got: {save_err:?}"
    );
    let restore_err = step_reopen
        .park_restore_anchor(
            &mut park_format_mismatch,
            &persist_prompt[..PERSIST_POS + 2],
            PERSIST_POS + 1,
        )
        .expect_err("Int8G32 state must fail closed on F16-expecting park store restore (U-12 format check)");
    assert!(
        matches!(&restore_err, crate::EngError::BadRequest(m) if m.contains("KV format mismatch")),
        "restore must reject on the format arm, got: {restore_err:?}"
    );
}

#[test]
fn loop_step_q8_hadamard_end_to_end() {
    use crate::family::kv_disk::{HEALTHY_TEST_PROBE_RATE_BPS, Resolved, with_test_probe_rate};
    use crate::family::kv_format::KvTransformMeta;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::session::{PrefixIdentity, PrefixStore, SaveKind, StoreLimits};
    use crate::family::session_park::open_card_disk;
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::spec_host::TappedStep;
    use crate::family::step::state_disk::StateFamily;

    if !device_present("loop_step_q8_hadamard_end_to_end") {
        return;
    }

    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));

    // 1. Unsupported transform modes/formats/geometries must fail closed on LoopStep.
    assert!(
        LoopStep::open_model_with_kv_transform(
            f.ctx.clone(),
            &f.loaded,
            &f.model,
            f.routing,
            SYNTH_CEILING_ROWS,
            false,
            KvTransformMeta::FWHT_Q8_D256,
        )
        .is_err(),
        "explicit F16 LoopStep must reject q8_dh256"
    );
    assert!(
        LoopStep::open_model_with_kv_transform(
            f.ctx.clone(),
            &f.loaded,
            &f.model,
            f.routing,
            SYNTH_CEILING_ROWS,
            true,
            KvTransformMeta::RESEARCH_Q4_SYM_DH256,
        )
        .is_err(),
        "LoopStep must reject sub-byte research carrier q4_sym_dh256"
    );
    assert!(
        LoopStep::open_model_with_kv_transform(
            f.ctx.clone(),
            &f.loaded,
            &f.model,
            f.routing,
            SYNTH_CEILING_ROWS,
            true,
            KvTransformMeta::FWHT_Q8_D128,
        )
        .is_err(),
        "d=256 LoopStep must reject dh128"
    );

    // 2. Transform identity separation vs untransformed Int8G32.
    let mut step_rot = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("open rotated LoopStep");
    let step_plain = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
    )
    .expect("open plain LoopStep");

    assert_ne!(step_rot.prefix_path(), step_plain.prefix_path());
    let expected_tx_tag = format!("kv_transform {}", KvTransformMeta::FWHT_Q8_D256.tag());
    assert!(
        step_rot.numeric_path().contains(&expected_tx_tag),
        "expected {expected_tx_tag:?} in numeric_path: {}",
        step_rot.numeric_path()
    );
    assert!(!step_plain.numeric_path().contains("kv_transform "));
    assert!(step_rot.can_batch_window());
    assert!(step_rot.snapshot_shape().has_visit_transforms());
    assert!(!step_plain.snapshot_shape().has_visit_transforms());

    // 3. Chunk prefill (At::Chunk) + speculative multi-row verify (At::Row m=4) vs 40 single-token
    //    decodes (At::Row n=1) with CUDA Graph capture/replay.
    let prompt: Vec<u32> = (0..48u32)
        .map(|i| (i * 13 + 7) % (SYNTH_VOCAB as u32))
        .collect();
    step_rot
        .prefill(&f.gather(&prompt[..36]), 0)
        .expect("rotated chunk prefill");
    let mut taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step_rot.visit_count(),
        )
        .expect("tap spec"),
    );
    let verify_logits = step_rot
        .verify_rows_tapped(&f.gather(&prompt[36..40]), 36, &mut taps)
        .expect("rotated At::Row m=4 verify");
    assert_eq!(verify_logits.len(), 4);

    let mut step_seq = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("open sequential rotated LoopStep");
    let mut seq_logits = Vec::with_capacity(4);
    for (pos, &tok) in prompt.iter().take(40).enumerate() {
        step_seq
            .decode(&f.gather(&[tok]), pos)
            .expect("rotated single-token decode");
        if pos >= 36 {
            seq_logits.push(drain_row(&f.ctx, &step_seq));
        }
    }
    // 3a. Verify At::Row m=4 matches 4 sequential decodes after identical prefill(36) under
    //     FWHT_Q8_D256 at > 0.9999 cosine and bit-identical 4/4 argmax.
    let mut step_prefill_then_dec = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("open post-prefill decode rotated LoopStep");
    step_prefill_then_dec
        .prefill(&f.gather(&prompt[..36]), 0)
        .expect("rotated chunk prefill reference");
    let mut post_prefill_dec = Vec::with_capacity(4);
    for (pos, &tok) in prompt.iter().enumerate().take(40).skip(36) {
        step_prefill_then_dec
            .decode(&f.gather(&[tok]), pos)
            .expect("rotated post-prefill sequential decode");
        post_prefill_dec.push(drain_row(&f.ctx, &step_prefill_then_dec));
    }
    for (k, (v_row, d_row)) in verify_logits.iter().zip(&post_prefill_dec).enumerate() {
        let cos_m4 = SynthG4Fixture::cosine(&v_row[..SYNTH_VOCAB], &d_row[..SYNTH_VOCAB]);
        assert!(
            cos_m4 > 0.9999,
            "At::Row m=4 verify row {k} diverged from sequential decode after prefill: cos={cos_m4:.6}"
        );
        assert_eq!(
            SynthG4Fixture::argmax(v_row),
            SynthG4Fixture::argmax(d_row),
            "At::Row m=4 top-1 mismatch after prefill at offset {k}"
        );
    }

    // 3b. At::Chunk(36) + At::Row(4) vs 40 sequential decodes matches plain Int8G32's own
    //     chunk-vs-decode fidelity (`mmq` + FP16 prefill attention vs `matvec` + FP32 decode).
    let mut plain_cv = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
    )
    .expect("open plain chunk verify LoopStep");
    plain_cv
        .prefill(&f.gather(&prompt[..36]), 0)
        .expect("plain chunk prefill");
    let mut plain_taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            plain_cv.visit_count(),
        )
        .expect("plain tap spec"),
    );
    let plain_verify = plain_cv
        .verify_rows_tapped(&f.gather(&prompt[36..40]), 36, &mut plain_taps)
        .expect("plain At::Row m=4 verify");
    let mut plain_seq_ref = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
    )
    .expect("open plain sequential LoopStep");
    let mut plain_seq_logits = Vec::with_capacity(4);
    for (pos, &tok) in prompt.iter().take(40).enumerate() {
        plain_seq_ref
            .decode(&f.gather(&[tok]), pos)
            .expect("plain sequential decode");
        if pos >= 36 {
            plain_seq_logits.push(drain_row(&f.ctx, &plain_seq_ref));
        }
    }
    for k in 0..4usize {
        let cos_rot = SynthG4Fixture::cosine(
            &verify_logits[k][..SYNTH_VOCAB],
            &seq_logits[k][..SYNTH_VOCAB],
        );
        let cos_plain = SynthG4Fixture::cosine(
            &plain_verify[k][..SYNTH_VOCAB],
            &plain_seq_logits[k][..SYNTH_VOCAB],
        );
        assert!(
            cos_rot > 0.998 && (cos_rot - cos_plain).abs() < 5e-4,
            "At::Chunk + At::Row m=4 row {k} drifted beyond plain Int8G32 baseline: rot={cos_rot:.6} plain={cos_plain:.6}"
        );
    }
    drop(step_rot);

    // 4. Batched multi-sequence window (`step_parts_drawn` + `grow_part`) vs sequential `decode`
    //    under FWHT_Q8_D256 (pins unfused batched WindowWalk == fused single-token decode).
    let mut batched = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("open batched rotated LoopStep");
    let prompts: [Vec<u32>; 3] = [
        (0..71u32)
            .map(|i| (i * 7 + 3) % (SYNTH_VOCAB as u32))
            .collect(),
        (0..135u32)
            .map(|i| (i * 11 + 5) % (SYNTH_VOCAB as u32))
            .collect(),
        (0..205u32)
            .map(|i| (i * 19 + 13) % (SYNTH_VOCAB as u32))
            .collect(),
    ];
    let mut parts_b = [
        batched.new_part(256).unwrap(),
        batched.new_part(256).unwrap(),
        batched.new_part(256).unwrap(),
    ];
    let mut parts_s = [
        step_seq.new_part(256).unwrap(),
        step_seq.new_part(256).unwrap(),
        step_seq.new_part(256).unwrap(),
    ];
    for i in 0..3 {
        let emb = f.gather(&prompts[i]);
        batched.swap_part(&mut parts_b[i]);
        batched.prefill(&emb, 0).unwrap();
        batched.swap_part(&mut parts_b[i]);
        parts_b[i].fed = prompts[i].len();

        step_seq.swap_part(&mut parts_s[i]);
        step_seq.prefill(&emb, 0).unwrap();
        step_seq.swap_part(&mut parts_s[i]);
        parts_s[i].fed = prompts[i].len();
    }
    batched
        .grow_part(&mut parts_b[1], SYNTH_CEILING_ROWS)
        .unwrap();
    batched
        .grow_part(&mut parts_b[2], SYNTH_CEILING_ROWS)
        .unwrap();
    step_seq
        .grow_part(&mut parts_s[1], SYNTH_CEILING_ROWS)
        .unwrap();
    step_seq
        .grow_part(&mut parts_s[2], SYNTH_CEILING_ROWS)
        .unwrap();

    let greedy = Sampler::new(SamplingParams::greedy(), 0);
    let mut cur = [17u32, 42u32, 99u32];
    for step_idx in 0..6usize {
        let [p0, p1, p2] = &mut parts_b;
        let drawn_b = batched
            .step_parts_drawn(
                &mut [p0, p1, p2],
                &cur,
                &[&greedy, &greedy, &greedy],
                SYNTH_VOCAB,
                |t| Ok(f.gather(t)),
            )
            .expect("batched rotated step_parts_drawn");
        let mut drawn_s = Vec::with_capacity(3);
        for i in 0..3 {
            let emb = f.gather(&[cur[i]]);
            let pos = parts_s[i].fed;
            step_seq.swap_part(&mut parts_s[i]);
            step_seq
                .decode(&emb, pos)
                .expect("sequential rotated decode");
            let logits = drain_row(&f.ctx, &step_seq);
            step_seq.swap_part(&mut parts_s[i]);
            parts_s[i].fed = pos + 1;
            drawn_s.push(SynthG4Fixture::argmax(&logits));
        }
        assert_eq!(
            drawn_b, drawn_s,
            "rotated batched WindowWalk diverged from sequential decode at step {step_idx}"
        );
        cur = [drawn_b[0], drawn_b[1], drawn_b[2]];
    }
    drop(batched);
    drop(step_seq);

    // 5. Prefix snapshot + StepDiskTier persistence (>= MIN_POSITIONS) + cross-transform negative
    //    isolation + restart parity & continued greedy generation.
    const PERSIST_POS: usize = crate::family::kv_disk::MIN_POSITIONS + 16;
    const PERSIST_CELLS: usize = PERSIST_POS + 16;
    let persist_prompt: Vec<u32> = (0..(PERSIST_POS + 8) as u32)
        .map(|i| (i * 13 + 7) % (SYNTH_VOCAB as u32))
        .collect();
    let mut step_plain_persist = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        PERSIST_CELLS,
        true,
    )
    .expect("open plain LoopStep for persistence isolation");
    let mut step_persist = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        PERSIST_CELLS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("open persist rotated LoopStep");
    step_persist
        .prefill(&f.gather(&persist_prompt[..PERSIST_POS]), 0)
        .expect("prefill for persistence");
    let snap_rot = step_persist
        .export_snapshot(PERSIST_POS)
        .expect("export rotated snapshot");
    assert_eq!(
        snap_rot.shape().visit_transforms,
        vec![KvTransformMeta::FWHT_Q8_D256]
    );
    assert!(
        step_plain_persist
            .import_snapshot(&snap_rot, Some(&persist_prompt[..PERSIST_POS]))
            .is_err(),
        "untransformed LoopStep must reject rotated StateSnapshot"
    );

    let mut golden_tokens = Vec::with_capacity(4);
    let mut tok = persist_prompt[PERSIST_POS];
    for pos in PERSIST_POS..(PERSIST_POS + 4) {
        step_persist
            .decode(&f.gather(&[tok]), pos)
            .expect("golden continued decode");
        tok = SynthG4Fixture::argmax(&drain_row(&f.ctx, &step_persist));
        golden_tokens.push(tok);
    }

    let dir = tempfile::tempdir().unwrap();
    let resolved = Resolved {
        dir: dir.path().join("cache"),
        quota_bytes: 128 << 20,
        host_bytes: None,
    };
    let limits = StoreLimits {
        roots: 0,
        entries: 4,
    };
    let ident = PrefixIdentity::pinned("synth_g4_w", "synth_g4_tok", "synth_g4_tpl");
    let pos_enc = PositionEncoding::rotary(
        f.model.rope.dims,
        f.model.rope.freq_base,
        f.model.rope.factor,
        f.model.rope.original_context,
        [
            f.model.rope.sections[0] as u32,
            f.model.rope.sections[1] as u32,
            f.model.rope.sections[2] as u32,
        ],
        None,
    );
    let tip_key = &persist_prompt[..PERSIST_POS + 1];
    let promote_probe = &persist_prompt[..PERSIST_POS + 2];
    {
        let mut store = PrefixStore::with_limits(limits);
        assert!(
            store
                .save_loaded(
                    tip_key,
                    persist_prompt[PERSIST_POS],
                    step_persist.prefix_path(),
                    SaveKind::Tip,
                    snap_rot.clone(),
                )
                .unwrap()
        );
        let shape_persist = step_persist.snapshot_shape();
        let mut disk = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
            open_card_disk(
                limits,
                &ident,
                step_persist.dormant_recall(),
                &shape_persist,
                &resolved,
                None,
                "hadamard-rot",
                &step_persist.numeric_path(),
                step_persist.can_batch_window(),
                &pos_enc,
            )
        })
        .expect("open rotated card disk");
        let family = StateFamily::new(&shape_persist, PERSIST_CELLS);
        disk.drain_within(&family, &store, &|_, _| std::time::Duration::from_secs(30));
        assert!(disk.tier.cache.has_exact(tip_key));
    }
    drop(step_persist);

    // Reopen under plain NONE -> must never hit or restore rotated disk entry.
    {
        let mut store_plain = PrefixStore::with_limits(limits);
        let shape_plain = step_plain_persist.snapshot_shape();
        let mut disk_plain = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
            open_card_disk(
                limits,
                &ident,
                step_plain_persist.dormant_recall(),
                &shape_plain,
                &resolved,
                None,
                "hadamard-plain",
                &step_plain_persist.numeric_path(),
                step_plain_persist.can_batch_window(),
                &pos_enc,
            )
        })
        .expect("open plain card disk");
        let mut family_plain = StateFamily::new(&shape_plain, PERSIST_CELLS);
        disk_plain.promote(
            &mut family_plain,
            &mut store_plain,
            &step_plain_persist.prefix_path(),
            promote_probe,
        );
        assert!(
            store_plain
                .snapshot_for(tip_key, &step_plain_persist.prefix_path())
                .is_none(),
            "plain disk reopen must isolate rotated entries"
        );
    }

    // Reopen under matching FWHT_Q8_D256 -> promote from disk, import, continue greedy tokens bit-identically.
    let mut step_reopen = LoopStep::open_model_with_kv_transform(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        PERSIST_CELLS,
        true,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("reopen rotated LoopStep");
    let mut store_reopen = PrefixStore::with_limits(limits);
    let shape_reopen = step_reopen.snapshot_shape();
    let mut disk_reopen = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
        open_card_disk(
            limits,
            &ident,
            step_reopen.dormant_recall(),
            &shape_reopen,
            &resolved,
            None,
            "hadamard-reopen",
            &step_reopen.numeric_path(),
            step_reopen.can_batch_window(),
            &pos_enc,
        )
    })
    .expect("reopen rotated card disk");
    let mut family_reopen = StateFamily::new(&shape_reopen, PERSIST_CELLS);
    disk_reopen.promote(
        &mut family_reopen,
        &mut store_reopen,
        &step_reopen.prefix_path(),
        promote_probe,
    );
    let restored_snap = store_reopen
        .snapshot_for(tip_key, &step_reopen.prefix_path())
        .expect("rotated disk entry must promote under matching transform");
    step_reopen
        .import_snapshot(restored_snap, Some(&persist_prompt[..PERSIST_POS]))
        .expect("import restored rotated snapshot");
    // 6. Honeycomb SessionParkStore namespace isolation, transform enforcement, and semantic anchor
    //    save/restore parity across both `from_step_state_config` and `from_loop_step_config`.
    {
        use crate::family::kv_format::KvRowShape;
        use crate::family::session_park::{AnchorKind, SessionParkConfig, SessionParkStore};
        use crate::family::step::layout::{AttentionSpec, KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::state::State;
        use crate::tokenizer::TokenizerIdentity;
        use crate::weights::GgufHeader;

        let mut hdr_bytes = [0u8; 24];
        hdr_bytes[..4].copy_from_slice(b"GGUF");
        hdr_bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
        let park_hdr = GgufHeader::parse(&mut &hdr_bytes[..], hdr_bytes.len() as u64, 1024)
            .expect("minimal GGUF header");
        let park_tok = TokenizerIdentity {
            tokenizer_json: [0x11; 32],
            tokenizer_config_json: [0x22; 32],
            chat_template_jinja: [0x33; 32],
            generation_config_json: [0x44; 32],
        };
        let park_dir = tempfile::tempdir().unwrap();
        let park_cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            block_tokens: 128,
            max_entries: 4,
            park_budget_bytes: 128 * 1024 * 1024,
            nvme_dir: Some(park_dir.path().join("spill")),
            nvme_max_bytes: Some(256 * 1024 * 1024),
            ..SessionParkConfig::default()
        };

        let mixed_layout = StepStateLayout::builder(32)
            .push_attention(
                AttentionSpec::uniform(
                    KV_INT8_G32,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 256,
                    },
                    None,
                )
                .with_transform(KvTransformMeta::FWHT_Q8_D256),
            )
            .push_attention(AttentionSpec::uniform(
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            ))
            .finalize()
            .expect("mixed transform layout");
        let mixed_state = State::from_layout(&Zeroed(OnDevice(&f.ctx)), &mixed_layout)
            .expect("allocate mixed transform state");
        assert!(
            SessionParkStore::from_step_state_config(
                &f.ctx,
                &mixed_state,
                &park_hdr,
                &park_tok,
                &pos_enc,
                park_cfg.clone(),
            )
            .is_err(),
            "SessionParkStore::from_step_state_config must reject heterogeneous visit transforms"
        );

        let mut park_state = SessionParkStore::from_step_state_config(
            &f.ctx,
            step_reopen.state_for_test(),
            &park_hdr,
            &park_tok,
            &pos_enc,
            park_cfg.clone(),
        )
        .expect("rotated step_state park store");
        let park_plain_state = SessionParkStore::from_step_state_config(
            &f.ctx,
            step_plain_persist.state_for_test(),
            &park_hdr,
            &park_tok,
            &pos_enc,
            park_cfg.clone(),
        )
        .expect("plain step_state park store");
        assert_ne!(
            park_state.active_namespace(),
            park_plain_state.active_namespace(),
            "step_state Honeycomb namespaces must isolate transformed and untransformed states"
        );

        let park_cancel = std::sync::atomic::AtomicBool::new(false);
        let anchor_key = &persist_prompt[..PERSIST_POS + 1];
        assert!(
            step_reopen
                .park_save_anchor(
                    &mut park_state,
                    anchor_key,
                    AnchorKind::PostDecode,
                    &park_cancel,
                )
                .expect("save rotated semantic anchor")
        );
        assert!(
            step_plain_persist
                .park_save_anchor(
                    &mut park_state,
                    anchor_key,
                    AnchorKind::PostDecode,
                    &park_cancel,
                )
                .is_err(),
            "plain state must fail closed on rotated SessionParkStore::save_loop_step_anchor"
        );
        assert!(
            step_plain_persist
                .park_restore_anchor(
                    &mut park_state,
                    &persist_prompt[..PERSIST_POS + 2],
                    PERSIST_POS + 1,
                )
                .is_err(),
            "plain state must fail closed on rotated SessionParkStore::restore_loop_step_anchor"
        );

        let mut park_loop = SessionParkStore::from_loop_step_config(
            &f.ctx,
            step_reopen.resolved_spec(),
            crate::family::session_park::ParkKvFormat::Int8G32,
            park_cfg,
        )
        .expect("rotated loop_step park store");
        assert!(
            step_reopen
                .park_save_anchor(
                    &mut park_loop,
                    anchor_key,
                    AnchorKind::PostDecode,
                    &park_cancel,
                )
                .expect("save rotated loop_step anchor")
        );
        assert!(
            step_plain_persist
                .park_save_anchor(
                    &mut park_loop,
                    anchor_key,
                    AnchorKind::PostDecode,
                    &park_cancel,
                )
                .is_err(),
            "plain state must fail closed on rotated from_loop_step_config park store"
        );

        let mut step_park_reopen = LoopStep::open_model_with_kv_transform(
            f.ctx.clone(),
            &f.loaded,
            &f.model,
            f.routing,
            PERSIST_CELLS,
            true,
            KvTransformMeta::FWHT_Q8_D256,
        )
        .expect("open rotated LoopStep for Honeycomb restore");
        assert_eq!(
            step_park_reopen
                .park_restore_anchor(
                    &mut park_state,
                    &persist_prompt[..PERSIST_POS + 2],
                    PERSIST_POS + 1,
                )
                .expect("restore rotated semantic anchor"),
            PERSIST_POS + 1
        );
        let mut park_tokens = Vec::with_capacity(4);
        let mut tok_p = persist_prompt[PERSIST_POS];
        for pos in PERSIST_POS..(PERSIST_POS + 4) {
            step_park_reopen
                .decode(&f.gather(&[tok_p]), pos)
                .expect("Honeycomb restored continued decode");
            tok_p = SynthG4Fixture::argmax(&drain_row(&f.ctx, &step_park_reopen));
            park_tokens.push(tok_p);
        }
        assert_eq!(
            park_tokens, golden_tokens,
            "continued generation after Honeycomb anchor restore must match bit-identically"
        );
    }
    let mut reopen_tokens = Vec::with_capacity(4);
    let mut tok_r = persist_prompt[PERSIST_POS];
    for pos in PERSIST_POS..(PERSIST_POS + 4) {
        step_reopen
            .decode(&f.gather(&[tok_r]), pos)
            .expect("reopened continued decode");
        tok_r = SynthG4Fixture::argmax(&drain_row(&f.ctx, &step_reopen));
        reopen_tokens.push(tok_r);
    }
    assert_eq!(
        reopen_tokens, golden_tokens,
        "continued generation after rotated disk restore must match bit-identically"
    );

    let discrete_ampere_or_newer = f.ctx.is_ampere().unwrap_or(false)
        && !crate::kernels::cuda::device_is_integrated().unwrap_or(true);
    assert_eq!(
        crate::family::step::attend::resolve_step_kv_transform_for_open(
            None,
            discrete_ampere_or_newer,
            true,
            16,
            2,
            256,
            false,
            false,
            true,
        )
        .expect("eligible GQA=8 d=256 capability resolution"),
        KvTransformMeta::NONE,
        "unset FIFI_KV_HADAMARD stays untransformed until a receipt qualifies the Hadamard form"
    );
    assert_eq!(
        crate::family::step::attend::resolve_step_kv_transform_for_open(
            None,
            discrete_ampere_or_newer,
            true,
            16,
            4,
            256,
            false,
            false,
            true,
        )
        .expect("unqualified GQA=4 capability resolution"),
        KvTransformMeta::NONE,
        "GQA=4 shared LoopStep stays untransformed until SenseNova live qualification finishes"
    );
    assert_eq!(
        crate::family::step::attend::resolve_step_kv_transform_for_open(
            None,
            discrete_ampere_or_newer,
            true,
            16,
            2,
            256,
            false,
            true,
            true,
        )
        .expect("dormant capability resolution"),
        KvTransformMeta::NONE,
        "dormant-active shared LoopStep stays untransformed by default"
    );
    assert_eq!(
        crate::family::step::attend::resolve_step_kv_transform(
            Some("0"),
            discrete_ampere_or_newer,
            true,
            16,
            2,
            256,
            false,
            false,
            true,
        )
        .expect("explicit rollback resolution"),
        KvTransformMeta::NONE,
        "explicit FIFI_KV_HADAMARD=0 must roll back to untransformed Int8G32"
    );

    eprintln!(
        "LOOP_STEP_Q8_HADAMARD_E2E_OK verify_m4_parity=true batched_window_parity=true disk_restart_parity=true golden_tokens={golden_tokens:?}"
    );
}

/// Cross-restart NVMe prefix persistence, fault injection, branch rewind, and concurrent active
/// decode ITL qualification for default-on `Int8G32` group=4 SenseNova (default 256K context).
///
/// Exercises ONE cold prefill (`ctx` tokens, default 262,144), persists `Root@4096` (via budget
/// spill) and `Tip@ctx` (via graceful stop drain) to `HostStoreDisk` (`O_DIRECT` uncached I/O),
/// records exact KV vs recurrent payload sizes and on-disk write amplification, tears down the
/// entire engine, injects an interrupted staging write, a truncated manifest, and a bit-flipped
/// branch checkpoint (`Corrupt@4160`), reopens cold, and verifies:
/// 1. Interrupted/truncated artifacts are rejected on reopen while valid roots/tips remain intact.
/// 2. Concurrent Session A active decode ITL P50/P95/P99/max across baseline, off-thread `O_DIRECT`
///    NVMe promotion (`begin_async_promote` / `poll_async_promote`), and incremental copy-stream
///    H2D restore (`begin_part_h2d_restore` / `step_part_h2d_restore` at production cadence).
/// 3. Complete cross-restart restored TTFT (solo and concurrent) vs cold prefill, with 64/64
///    bit-identical greedy tokens for `Tip@ctx`.
/// 4. Read-time CRC32C/SHA256 rejection of `Corrupt@4160` with automatic fallback to `Root@4096`,
///    branch restored TTFT, and 64/64 bit-identical greedy tokens.
/// 5. Bounded disk quota enforcement and clean space reclamation on teardown.
#[test]
#[ignore = "requires SENSENOVA_GGUF and NVMe scratch directory on GPU"]
fn sensenova_256k_prefix_persistence_restart_and_itl_bench() {
    use crate::family::kv_disk::{
        AsyncPromoteStart, HostStoreDisk, PUMP_IDLE_BYTES, Resolved, free_bytes,
    };
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::session::{
        PrefixIdentity, PrefixStore, SaveKind, StoreLimits, TokenStepper,
    };
    use crate::family::session_park::open_card_disk;
    use crate::family::step::snapshot::PartKind;
    use crate::family::step::state::StateSnapshot;
    use crate::family::step::state_disk::StateFamily;
    use crate::tokenizer::gguf::bundle_from_gguf;
    use std::collections::HashSet;
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let Some(target_path) = std::env::var_os("SENSENOVA_GGUF") else {
        panic!("set SENSENOVA_GGUF to SenseNova-Loop-9B GGUF");
    };
    if !device_present("sensenova_256k_prefix_persistence_restart_and_itl_bench") {
        panic!("CUDA device not present");
    }

    const ROOT_POS: usize = 4_096;
    const CORRUPT_DELTA: usize = 64;
    const CORRUPT_POS: usize = ROOT_POS + CORRUPT_DELTA;
    const BRANCH_DELTA: usize = 128;
    const TIP_DELTA: usize = 165;
    const GEN_TOKENS: usize = 64;
    const SESS_A_ROWS: usize = 4_096;
    const SESS_A_PROMPT_LEN: usize = 1_024;
    const SESS_A_WARMUP_TOKENS: usize = 8;
    const SESS_A_BASELINE_TOKENS: usize = 64;
    const CONCURRENT_H2D_CHUNKS_PER_TICK: usize = 2;

    let ctx_tokens: usize = std::env::var("FIFI_PERSIST_CTX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(262_144);
    assert!(
        ctx_tokens >= 8_192,
        "FIFI_PERSIST_CTX_TOKENS must be >= 8192, got {ctx_tokens}"
    );
    let quota_gib: u64 = std::env::var("FIFI_PERSIST_QUOTA_GIB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let quota_bytes: u64 = quota_gib << 30;
    let nvme_dir: PathBuf = std::env::var_os("FIFI_PERSIST_NVME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("fifi-persist-{ctx_tokens}-{}", std::process::id()))
        });

    if nvme_dir.exists() {
        std::fs::remove_dir_all(&nvme_dir).expect("clean stale FIFI_PERSIST_NVME_DIR");
    }
    let parent_probe = nvme_dir.parent().unwrap_or_else(|| Path::new("/"));
    std::fs::create_dir_all(parent_probe).expect("create parent dir");
    let nvme_free_before = free_bytes(parent_probe).expect("statvfs free_bytes before");
    let min_required_free = quota_bytes.saturating_add(4u64 << 30);
    assert!(
        nvme_free_before >= min_required_free,
        "insufficient NVMe free space at {}: have {:.2} GiB, require >= {:.2} GiB (quota {quota_gib} GiB + 4 GiB headroom)",
        parent_probe.display(),
        nvme_free_before as f64 / (1024.0 * 1024.0 * 1024.0),
        min_required_free as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let epoch_ms = || -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    };
    let percentile = |samples: &[f64], p: f64| -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let idx =
            ((p * (sorted.len().saturating_sub(1)) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    };
    let itl_summary = |samples: &[f64]| -> serde_json::Value {
        let max_v = samples.iter().copied().fold(0.0_f64, f64::max);
        let mean_v = if samples.is_empty() {
            0.0
        } else {
            samples.iter().sum::<f64>() / samples.len() as f64
        };
        serde_json::json!({
            "count": samples.len(),
            "mean_ms": mean_v,
            "p50_ms": percentile(samples, 0.50),
            "p95_ms": percentile(samples, 0.95),
            "p99_ms": percentile(samples, 0.99),
            "max_ms": max_v,
        })
    };
    let walk_dir_stats = |root: &Path| -> (u64, u64, u64, u64, u64) {
        fn recurse(
            base: &Path,
            cur: &Path,
            entries: &mut u64,
            objects: &mut u64,
            other: &mut u64,
            alloc_bytes: &mut u64,
        ) {
            let Ok(rd) = std::fs::read_dir(cur) else {
                return;
            };
            for ent in rd.flatten() {
                let p = ent.path();
                let Ok(meta) = std::fs::symlink_metadata(&p) else {
                    continue;
                };
                if meta.is_dir() {
                    recurse(base, &p, entries, objects, other, alloc_bytes);
                } else if meta.is_file() {
                    let len = meta.len();
                    *alloc_bytes += meta.blocks() * 512;
                    let rel = p.strip_prefix(base).unwrap_or(&p);
                    let first = rel.components().next().and_then(|c| c.as_os_str().to_str());
                    match first {
                        Some("entries") => *entries += len,
                        Some("objects") => *objects += len,
                        _ => *other += len,
                    }
                }
            }
        }
        let (mut entries, mut objects, mut other, mut alloc_bytes) = (0, 0, 0, 0);
        recurse(
            root,
            root,
            &mut entries,
            &mut objects,
            &mut other,
            &mut alloc_bytes,
        );
        (
            entries + objects + other,
            entries,
            objects,
            other,
            alloc_bytes,
        )
    };
    let snapshot_breakdown = |shape: &crate::family::step::state::SnapshotShape,
                              fed: usize|
     -> (u64, u64, u64) {
        let mut kv_bytes = 0u64;
        let mut recurrent_bytes = 0u64;
        for part in shape.parts(fed).expect("shape parts") {
            let b = part.bytes as u64;
            match part.kind {
                PartKind::Ring | PartKind::Record | PartKind::ExtraFixed => recurrent_bytes += b,
                PartKind::Keys
                | PartKind::Values
                | PartKind::IndexKeys
                | PartKind::WindowKeys
                | PartKind::WindowValues => kv_bytes += b,
            }
        }
        (kv_bytes + recurrent_bytes, kv_bytes, recurrent_bytes)
    };
    let pump_until_idle =
        |disk: &mut HostStoreDisk,
         family: &StateFamily<'_, crate::family::step::loop_step::step::LoopPrefixPath>| {
            let began = Instant::now();
            while disk.pending() {
                disk.pump_with(family, PUMP_IDLE_BYTES);
                assert!(
                    began.elapsed().as_secs() < 600,
                    "kv disk writer stalled during spill pump"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        };
    let read_rss_mib = || -> f64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("VmRSS:")
                        .and_then(|rest| rest.split_whitespace().next())
                        .and_then(|num| num.parse::<f64>().ok())
                })
            })
            .map_or(0.0, |kib| kib / 1024.0)
    };
    let vram_mib = |ctx: &CudaContext| -> (f64, f64) {
        let info = ctx.memory_info().expect("memory_info");
        (
            (info.total - info.free) as f64 / (1024.0 * 1024.0),
            info.free as f64 / (1024.0 * 1024.0),
        )
    };
    let decode_greedy_n =
        |card: &mut CardStep, first_tok: u32, n: usize, vocab: usize| -> (f64, Vec<u32>) {
            let mut sampler = Sampler::new(SamplingParams::greedy(), 0);
            let mut out = Vec::with_capacity(n);
            let t0 = Instant::now();
            let mut next = card
                .next_token(first_tok, &mut sampler, vocab)
                .expect("first decode token");
            let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
            out.push(next);
            for _ in 1..n {
                next = card
                    .next_token(next, &mut sampler, vocab)
                    .expect("greedy decode token");
                out.push(next);
            }
            (first_ms, out)
        };

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open target gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    assert!(
        !LoopStep::q8_kv(Some(&ctx), &model).expect("the post-placement KV form"),
        "no receipt names SenseNova, so automatic Int8G32 falls back to F16"
    );
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let bundle = bundle_from_gguf(Path::new(&target_path)).expect("gguf tokenizer");
    let tok = bundle.tokenizer();
    let vocab = model.shape.vocab;
    let cache_rows = ctx_tokens + 1_024;

    let build_tokens = |target_len: usize, seed_offset: usize, suffix: &str| -> Vec<u32> {
        let templates = [
            "Module {i}: Tiered prefix cache shard {t} verifies {sz} KiB aligned blocks with CRC32C and SHA256 across {n} direct IO rings while keeping tail latency under {lat} ms.\n",
            "Module {i}: Copy stream uploader {t} pipelines {n} double-buffered pinned slabs of {sz} MiB into inactive KV planes without stalling compute graph replay above {lat} us.\n",
            "Module {i}: Branch checkpoint root {t} pins {sz} token repository context across {n} concurrent coding turns and bounds disk quota usage under {lat} GiB.\n",
            "Module {i}: Quantized GQA group four state {t} stores {sz} head channels with per-32 half scales across {n} attention visits while holding peak VRAM near {lat} GiB.\n",
        ];
        let suffix_ids = tok.encode(suffix).expect("encode suffix");
        let need_prefix = target_len.saturating_sub(suffix_ids.len());
        let mut out = Vec::with_capacity(need_prefix + 256);
        let mut idx = seed_offset + 1;
        while out.len() < need_prefix {
            let mut batch = String::with_capacity(8192);
            for _ in 0..32 {
                let tpl = templates[idx % templates.len()];
                let line = tpl
                    .replace("{i}", &idx.to_string())
                    .replace("{t}", &((idx % 7) + 1).to_string())
                    .replace("{n}", &((idx % 16) + 2).to_string())
                    .replace("{sz}", &(((idx * 13) % 512) + 16).to_string())
                    .replace("{lat}", &(((idx * 7) % 45) + 5).to_string());
                batch.push_str(&line);
                idx += 1;
            }
            out.extend_from_slice(&tok.encode(&batch).expect("encode corpus chunk"));
        }
        out.truncate(need_prefix);
        out.extend_from_slice(&suffix_ids);
        assert_eq!(out.len(), target_len);
        out
    };

    let base_prompt = build_tokens(
        ctx_tokens,
        0,
        "\nSummary of repository state prior to turn follow-up:\n",
    );
    let tip_delta_tokens = build_tokens(
        TIP_DELTA,
        500_000,
        "\nTurn 2 task: explain the exact rollback guarantee after cross-restart NVMe restoration:\n",
    );
    let branch_delta_tokens = build_tokens(
        BRANCH_DELTA,
        700_000,
        "\nBranch task: compare copy-stream H2D overlap against synchronous prefix restore:\n",
    );
    let sess_a_prompt = build_tokens(
        SESS_A_PROMPT_LEN,
        900_000,
        "\nSession A continuous coding answer:\n",
    );

    let mut tip_followup = Vec::with_capacity(ctx_tokens + TIP_DELTA);
    tip_followup.extend_from_slice(&base_prompt);
    tip_followup.extend_from_slice(&tip_delta_tokens);
    let tip_key = tip_followup[..ctx_tokens + 1].to_vec();

    // Branch shares `root_key = base_prompt[..ROOT_POS + 1]` (pos 0..4096 committed + pending token
    // at index 4096), then diverges into `branch_delta_tokens`.
    let root_key = base_prompt[..ROOT_POS + 1].to_vec();
    let mut branch_prompt = Vec::with_capacity(ROOT_POS + 1 + BRANCH_DELTA);
    branch_prompt.extend_from_slice(&root_key);
    branch_prompt.extend_from_slice(&branch_delta_tokens);
    let corrupt_branch_key = branch_prompt[..CORRUPT_POS + 1].to_vec();
    assert_ne!(
        branch_prompt[ROOT_POS + 1],
        base_prompt[ROOT_POS + 1],
        "branch prompt must diverge immediately after root boundary"
    );

    let identity = PrefixIdentity::pinned(
        format!("sensenova-loop-9b-persist-{ctx_tokens}"),
        "sensenova-gguf-tok-v1",
        "sensenova-chat-v1",
    );
    let store_limits = StoreLimits {
        roots: 2,
        entries: 4,
    };
    const PATIENT: fn(u64, Option<f64>) -> Duration = |_, _| Duration::from_secs(600);

    let open_disk_for = |step: &LoopStep<'static>, host_bytes: Option<u64>| -> HostStoreDisk {
        let resolved = Resolved {
            dir: nvme_dir.clone(),
            quota_bytes,
            host_bytes,
        };
        let rope = &model.rope;
        let position_encoding = crate::family::step::layout::PositionEncoding::rotary(
            rope.dims,
            rope.freq_base,
            rope.factor,
            rope.original_context,
            [
                rope.sections[0] as u32,
                rope.sections[1] as u32,
                rope.sections[2] as u32,
            ],
            None,
        );
        open_card_disk(
            store_limits,
            &identity,
            step.dormant_recall(),
            &step.snapshot_shape(),
            &resolved,
            None,
            "persist-bench",
            &step.numeric_path(),
            step.can_batch_window(),
            &position_encoding,
        )
        .expect("open_card_disk on NVMe")
    };

    eprintln!(
        "\n=== Lane 1 NVMe persistence + restart + concurrent ITL: ctx={ctx_tokens} quota={quota_gib} GiB dir={} free={:.2} GiB ===",
        nvme_dir.display(),
        nvme_free_before as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    // -------------------------------------------------------------------------
    // Phase 1: Single cold prefill, persist Root@4096 + Tip@ctx, capture goldens
    // -------------------------------------------------------------------------
    let p1_t0 = epoch_ms();
    let (
        root_total_bytes,
        root_kv_bytes,
        root_recurrent_bytes,
        tip_total_bytes,
        tip_kv_bytes,
        tip_recurrent_bytes,
        cold_prefill_ms,
        root_export_ms,
        root_nvme_write_ms,
        tip_export_ms,
        tip_nvme_drain_ms,
        clean_disk_total_bytes,
        clean_disk_entries_bytes,
        clean_disk_objects_bytes,
        clean_disk_other_bytes,
        clean_disk_alloc_bytes,
        write_amplification,
        post_corrupt_disk_bytes,
        valid_objects,
        golden_tip_tokens,
        golden_branch_tokens,
        p1_peak_vram_mib,
        p1_peak_rss_mib,
    ) = {
        let step = LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
            .expect("open Phase 1 LoopStep");
        assert_eq!(step.kv_format_label(), "int8-g32");
        let mut card = CardStep::new(step, &gguf, &model).expect("Phase 1 CardStep");
        assert!(card.picks_on_device());
        let shape = card.loop_step().snapshot_shape();
        let path = card.loop_step().prefix_path();
        let family = StateFamily::new(&shape, cache_rows);
        // Set host_bytes = Some(1) in Phase 1 so `spill_over_budget` writes Root@4096 to NVMe
        // through the exact production budget-spill path while `drain_within` writes Tip@ctx.
        let mut disk = open_disk_for(card.loop_step(), Some(1));
        let mut store: PrefixStore<
            StateSnapshot,
            crate::family::step::loop_step::step::LoopPrefixPath,
        > = PrefixStore::with_limits(store_limits);

        // 1A. Cold prefill first 4096 tokens -> export & persist Root@4096.
        let pf0 = Instant::now();
        card.feed_rows(&base_prompt[..ROOT_POS])
            .expect("cold prefill root");
        let root_prefill_ms = pf0.elapsed().as_secs_f64() * 1000.0;

        let exp_r0 = Instant::now();
        let snap_root = card
            .loop_step()
            .export_snapshot(ROOT_POS)
            .expect("export Root@4096");
        let root_export_ms = exp_r0.elapsed().as_secs_f64() * 1000.0;
        let (root_total_bytes, root_kv_bytes, root_recurrent_bytes) =
            snapshot_breakdown(&shape, ROOT_POS);
        assert_eq!(snap_root.payload_bytes(), root_total_bytes);

        let saved_root = store
            .save_loaded(
                &root_key,
                *root_key.last().unwrap(),
                path,
                SaveKind::Root,
                snap_root,
            )
            .expect("store Root@4096");
        assert!(saved_root);
        let w_r0 = Instant::now();
        disk.spill_over_budget(&family, &store);
        pump_until_idle(&mut disk, &family);
        let root_nvme_write_ms = w_r0.elapsed().as_secs_f64() * 1000.0;
        assert!(disk.tier.cache.has_exact(&root_key));

        // 1B. Continue SINGLE cold prefill for remaining tokens 4096..ctx -> export Tip@ctx.
        let pf1 = Instant::now();
        card.feed_rows(&base_prompt[ROOT_POS..])
            .expect("cold prefill tail");
        let tail_prefill_ms = pf1.elapsed().as_secs_f64() * 1000.0;
        let cold_prefill_ms = root_prefill_ms + tail_prefill_ms;

        let exp_t0 = Instant::now();
        let snap_tip = card
            .loop_step()
            .export_snapshot(ctx_tokens)
            .expect("export Tip@ctx");
        let tip_export_ms = exp_t0.elapsed().as_secs_f64() * 1000.0;
        let (tip_total_bytes, tip_kv_bytes, tip_recurrent_bytes) =
            snapshot_breakdown(&shape, ctx_tokens);
        assert_eq!(snap_tip.payload_bytes(), tip_total_bytes);

        // Capture golden Tip@ctx follow-up greedy output directly on the live GPU state.
        card.feed_rows(&tip_followup[ctx_tokens..tip_followup.len() - 1])
            .expect("golden tip delta");
        let (_, golden_tip_tokens) =
            decode_greedy_n(&mut card, *tip_followup.last().unwrap(), GEN_TOKENS, vocab);

        let saved_tip = store
            .save_loaded(
                &tip_key,
                *tip_key.last().unwrap(),
                path,
                SaveKind::Tip,
                snap_tip,
            )
            .expect("store Tip@ctx");
        assert!(saved_tip);
        let w_t0 = Instant::now();
        disk.drain_within(&family, &store, &PATIENT);
        let tip_nvme_drain_ms = w_t0.elapsed().as_secs_f64() * 1000.0;
        assert!(disk.tier.cache.has_exact(&tip_key));

        // Record exact clean disk usage & write amplification (Root@4096 + Tip@ctx only).
        let (
            clean_disk_total_bytes,
            clean_disk_entries_bytes,
            clean_disk_objects_bytes,
            clean_disk_other_bytes,
            clean_disk_alloc_bytes,
        ) = walk_dir_stats(&nvme_dir);
        let logical_payload_sum = root_total_bytes + tip_total_bytes;
        let write_amplification = clean_disk_total_bytes as f64 / logical_payload_sum as f64;
        assert!(
            clean_disk_total_bytes <= quota_bytes,
            "clean disk bytes {clean_disk_total_bytes} exceeded quota {quota_bytes}"
        );

        let valid_objects: HashSet<PathBuf> = std::fs::read_dir(nvme_dir.join("objects"))
            .expect("read valid objects")
            .flatten()
            .map(|e| e.path())
            .collect();

        // 1C. Restore Root@4096 from RAM, capture golden branch output with a single contiguous
        //     delta prefill (matching Phase 4's exact chunking), then export Corrupt@4160.
        let root_snap = store
            .snapshots()
            .find(|s| s.fed() == ROOT_POS)
            .expect("root snapshot in RAM");
        card.loop_step_mut()
            .import_snapshot(root_snap, Some(&base_prompt[..ROOT_POS]))
            .expect("import root for golden branch");
        card.set_restored_pos(ROOT_POS);
        card.feed_rows(&branch_prompt[ROOT_POS..branch_prompt.len() - 1])
            .expect("feed golden branch delta");
        let (_, golden_branch_tokens) =
            decode_greedy_n(&mut card, *branch_prompt.last().unwrap(), GEN_TOKENS, vocab);

        card.loop_step_mut()
            .import_snapshot(root_snap, Some(&base_prompt[..ROOT_POS]))
            .expect("re-import root for Corrupt@4160");
        card.set_restored_pos(ROOT_POS);
        card.feed_rows(&branch_prompt[ROOT_POS..CORRUPT_POS])
            .expect("feed branch prefix to 4160");
        let snap_corrupt = card
            .loop_step()
            .export_snapshot(CORRUPT_POS)
            .expect("export Corrupt@4160");

        let mut corrupt_store: PrefixStore<
            StateSnapshot,
            crate::family::step::loop_step::step::LoopPrefixPath,
        > = PrefixStore::with_limits(store_limits);
        assert!(
            corrupt_store
                .save_loaded(
                    &corrupt_branch_key,
                    *corrupt_branch_key.last().unwrap(),
                    path,
                    SaveKind::Tip,
                    snap_corrupt,
                )
                .expect("store Corrupt@4160")
        );
        disk.drain_within(&family, &corrupt_store, &PATIENT);
        assert!(disk.tier.cache.has_exact(&corrupt_branch_key));

        let (post_corrupt_disk_bytes, _, _, _, _) = walk_dir_stats(&nvme_dir);
        assert!(
            post_corrupt_disk_bytes <= quota_bytes,
            "post-corrupt disk bytes {post_corrupt_disk_bytes} exceeded quota {quota_bytes}"
        );
        let (p1_vram, _) = vram_mib(&ctx);
        let p1_rss = read_rss_mib();
        eprintln!(
            "Phase 1 complete: cold_prefill={:.2}s | Root@4096={:.2} MiB (kv={:.2} rec={:.2}) export={:.1}ms nvme={:.1}ms | Tip@{ctx_tokens}={:.2} MiB (kv={:.2} rec={:.2}) export={:.1}ms nvme={:.1}ms ({:.1} MiB/s) | disk={:.2} MiB (amp={:.4}x) | vram={p1_vram:.1} MiB rss={p1_rss:.1} MiB",
            cold_prefill_ms / 1000.0,
            root_total_bytes as f64 / (1024.0 * 1024.0),
            root_kv_bytes as f64 / (1024.0 * 1024.0),
            root_recurrent_bytes as f64 / (1024.0 * 1024.0),
            root_export_ms,
            root_nvme_write_ms,
            tip_total_bytes as f64 / (1024.0 * 1024.0),
            tip_kv_bytes as f64 / (1024.0 * 1024.0),
            tip_recurrent_bytes as f64 / (1024.0 * 1024.0),
            tip_export_ms,
            tip_nvme_drain_ms,
            (tip_total_bytes as f64 / (1024.0 * 1024.0)) / (tip_nvme_drain_ms / 1000.0).max(1e-6),
            clean_disk_total_bytes as f64 / (1024.0 * 1024.0),
            write_amplification,
        );
        // Full engine teardown happens when this scope exits.
        (
            root_total_bytes,
            root_kv_bytes,
            root_recurrent_bytes,
            tip_total_bytes,
            tip_kv_bytes,
            tip_recurrent_bytes,
            cold_prefill_ms,
            root_export_ms,
            root_nvme_write_ms,
            tip_export_ms,
            tip_nvme_drain_ms,
            clean_disk_total_bytes,
            clean_disk_entries_bytes,
            clean_disk_objects_bytes,
            clean_disk_other_bytes,
            clean_disk_alloc_bytes,
            write_amplification,
            post_corrupt_disk_bytes,
            valid_objects,
            golden_tip_tokens,
            golden_branch_tokens,
            p1_vram,
            p1_rss,
        )
    };
    let p1_t1 = epoch_ms();

    // -------------------------------------------------------------------------
    // Phase 2: Inject interrupted write + truncated manifest + bit-flipped object
    // -------------------------------------------------------------------------
    let torn_staging = nvme_dir.join("staging").join("interrupted-write.0.part");
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&torn_staging)
            .expect("create torn staging file");
        f.write_all(&vec![0xA5u8; 65_536])
            .expect("write torn staging");
        f.sync_all().expect("sync torn staging");
    }
    let trunc_manifest = nvme_dir
        .join("entries")
        .join("00000000000000000000000000000000000000000000000000000000deadbeef.json");
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&trunc_manifest)
            .expect("create truncated manifest");
        f.write_all(b"{\"format\":\"fifi-kv-manifest\",\"truncated\":")
            .expect("write truncated manifest");
        f.sync_all().expect("sync truncated manifest");
    }
    let mut corrupt_candidates: Vec<(u64, PathBuf)> = std::fs::read_dir(nvme_dir.join("objects"))
        .expect("list objects")
        .flatten()
        .map(|e| e.path())
        .filter(|p| !valid_objects.contains(p))
        .filter_map(|p| std::fs::metadata(&p).ok().map(|m| (m.len(), p)))
        .collect();
    corrupt_candidates.sort_by_key(|(len, _)| *len);
    let (corrupt_obj_len, corrupt_obj_path) = corrupt_candidates
        .pop()
        .expect("Corrupt@4160 must have at least one unique object file");
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&corrupt_obj_path)
            .expect("open corrupt object for in-place bit flip");
        let off = corrupt_obj_len / 2;
        let mut byte = [0u8; 1];
        f.read_exact_at(&mut byte, off).expect("read target byte");
        byte[0] ^= 0x40;
        f.write_all_at(&byte, off).expect("flip target byte");
        f.sync_all().expect("sync flipped object");
    }
    eprintln!(
        "Phase 2 fault injection ready: torn_staging=64 KiB, truncated_manifest=deadbeef.json, flipped_object={} ({} B)",
        corrupt_obj_path.file_name().unwrap().to_string_lossy(),
        corrupt_obj_len
    );

    // -------------------------------------------------------------------------
    // Phase 3 & 4: Full cold restart, concurrent ITL measurement, exact Tip & Root
    // -------------------------------------------------------------------------
    let p3_t0 = epoch_ms();
    let (
        reopen_catalog_count,
        baseline_itls,
        nvme_read_itls,
        h2d_copy_itls,
        tip_nvme_promote_ms,
        tip_nvme_verified_bytes,
        tip_nvme_read_mib_s,
        tip_concurrent_h2d_ms,
        tip_concurrent_h2d_gib_s,
        tip_solo_h2d_ms,
        tip_solo_h2d_gib_s,
        tip_delta_ttft_ms,
        solo_restored_ttft_ms,
        concurrent_restored_ttft_ms,
        overlap_peak_vram_mib,
        overlap_peak_rss_mib,
        sess_a_graph_replayed,
        branch_nvme_promote_ms,
        branch_h2d_ms,
        branch_delta_ttft_ms,
        branch_restored_ttft_ms,
        corrupt_missed_count,
        post_fallback_catalog_count,
    ) = {
        let step = LoopStep::open_model(Rc::clone(&ctx), loaded, &model, routing, cache_rows)
            .expect("reopen Phase 3 LoopStep");
        assert_eq!(step.kv_format_label(), "int8-g32");
        let mut card = CardStep::new(step, &gguf, &model).expect("reopen Phase 3 CardStep");
        let shape = card.loop_step().snapshot_shape();
        let path = card.loop_step().prefix_path();
        let mut family = StateFamily::new(&shape, cache_rows);
        let mut disk = open_disk_for(card.loop_step(), None);
        let mut store: PrefixStore<
            StateSnapshot,
            crate::family::step::loop_step::step::LoopPrefixPath,
        > = PrefixStore::with_limits(store_limits);

        // Verify interrupted write + truncated manifest were swept cleanly on reopen.
        let staging_left = std::fs::read_dir(nvme_dir.join("staging"))
            .expect("read staging after reopen")
            .count();
        assert_eq!(
            staging_left, 0,
            "reopen must sweep interrupted staging file"
        );
        assert!(
            !trunc_manifest.exists(),
            "reopen must drop truncated manifest"
        );
        let catalog = disk.verified_catalog_entries(cache_rows);
        let reopen_catalog_count = catalog.len();
        assert_eq!(
            reopen_catalog_count, 3,
            "expected Root@4096, Tip@ctx, and size-intact Corrupt@4160 in catalog after reopen"
        );
        assert!(
            catalog
                .iter()
                .any(|(k, _)| k.as_ref() == root_key.as_slice()),
            "Root@4096 missing from catalog after reopen"
        );
        assert!(
            catalog
                .iter()
                .any(|(k, _)| k.as_ref() == tip_key.as_slice()),
            "Tip@ctx missing from catalog after reopen"
        );

        // Move the 256K KV slot into inactive `part_b` and activate a 4K slot for Session A.
        let mut part_b = card
            .loop_step()
            .new_part(SESS_A_ROWS)
            .expect("alloc 4K Session A part");
        card.loop_step_mut().swap_part(&mut part_b);
        assert_eq!(part_b.cells(), cache_rows);
        assert_eq!(card.loop_step().cache_rows(), SESS_A_ROWS);

        // Prefill Session A + warm up CUDA graph.
        card.reset().expect("reset Session A");
        card.feed_rows(&sess_a_prompt[..sess_a_prompt.len() - 1])
            .expect("prefill Session A");
        let mut sampler_a = Sampler::new(SamplingParams::greedy(), 0);
        let mut tok_a = card
            .next_token(*sess_a_prompt.last().unwrap(), &mut sampler_a, vocab)
            .expect("Session A first token");
        for _ in 1..SESS_A_WARMUP_TOKENS {
            tok_a = card
                .next_token(tok_a, &mut sampler_a, vocab)
                .expect("Session A warmup token");
        }
        let sess_a_graph_replayed = card.token_step_replayed();
        assert!(
            sess_a_graph_replayed,
            "Session A must replay CUDA graph during ITL measurement"
        );

        let step_sess_a = |card: &mut CardStep,
                           tok_a: &mut u32,
                           sampler_a: &mut Sampler,
                           samples: &mut Vec<f64>| {
            if card.fed() + 8 >= SESS_A_ROWS {
                card.reset().expect("reset Session A on wrap");
                card.feed_rows(&sess_a_prompt[..sess_a_prompt.len() - 1])
                    .expect("reprefill Session A");
                *tok_a = card
                    .next_token(*sess_a_prompt.last().unwrap(), sampler_a, vocab)
                    .expect("Session A wrap token");
            }
            let t0 = Instant::now();
            *tok_a = card
                .next_token(*tok_a, sampler_a, vocab)
                .expect("Session A decode token");
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        };

        // 3A. Baseline Session A decode ITL (64 tokens, no background NVMe or H2D).
        let mut baseline_itls = Vec::with_capacity(SESS_A_BASELINE_TOKENS);
        for _ in 0..SESS_A_BASELINE_TOKENS {
            step_sess_a(&mut card, &mut tok_a, &mut sampler_a, &mut baseline_itls);
        }

        // 3B. Off-thread O_DIRECT NVMe promotion of Tip@ctx concurrent with Session A decode.
        let cancel = Arc::new(AtomicBool::new(false));
        let nvme_t0 = Instant::now();
        let AsyncPromoteStart::Started(promote_id) =
            disk.begin_async_promote(&family, &store, &path, &tip_followup, Arc::clone(&cancel))
        else {
            panic!("expected async NVMe promote of Tip@ctx to start");
        };
        let mut nvme_read_itls = Vec::new();
        loop {
            step_sess_a(&mut card, &mut tok_a, &mut sampler_a, &mut nvme_read_itls);
            if let Some((_, ok)) = disk
                .poll_async_promotes(&mut family, &mut store, &path)
                .into_iter()
                .find(|&(id, _)| id == promote_id)
            {
                assert!(ok, "async NVMe promote of Tip@ctx must succeed");
                break;
            }
        }
        let tip_nvme_promote_ms = nvme_t0.elapsed().as_secs_f64() * 1000.0;
        let hit = disk
            .tier
            .hit
            .take()
            .expect("disk tier hit recorded for Tip@ctx");
        let tip_nvme_verified_bytes = hit.bytes;
        assert_eq!(tip_nvme_verified_bytes, tip_total_bytes);
        let tip_nvme_read_mib_s =
            (tip_nvme_verified_bytes as f64 / (1024.0 * 1024.0)) / (hit.ms / 1000.0).max(1e-6);

        // 3C. Incremental copy-stream H2D restore (2 x 8 MiB/tick) concurrent with Session A.
        assert!(
            card.loop_step()
                .ensure_async_h2d_ready()
                .expect("ensure_async_h2d_ready"),
            "pinned copy-stream async H2D stage must be ready"
        );
        let saved_tip = store
            .snapshots()
            .find(|s| s.fed() == ctx_tokens)
            .expect("promoted Tip@ctx snapshot in RAM");
        let h2d_t0 = Instant::now();
        let mut imp = card
            .loop_step()
            .begin_part_h2d_restore(&part_b, saved_tip)
            .expect("begin_part_h2d_restore");
        let mut h2d_copy_itls = Vec::new();
        loop {
            step_sess_a(&mut card, &mut tok_a, &mut sampler_a, &mut h2d_copy_itls);
            if card
                .loop_step()
                .step_part_h2d_restore(&mut part_b, &mut imp, CONCURRENT_H2D_CHUNKS_PER_TICK, false)
                .expect("step_part_h2d_restore concurrent")
            {
                break;
            }
        }
        let tip_concurrent_h2d_ms = h2d_t0.elapsed().as_secs_f64() * 1000.0;
        let tip_concurrent_h2d_gib_s = (tip_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            / (tip_concurrent_h2d_ms / 1000.0).max(1e-6);
        let (overlap_peak_vram_mib, _) = vram_mib(&ctx);
        let overlap_peak_rss_mib = read_rss_mib();

        // 3D. Measure solo blocking copy-stream H2D (zero extra NVMe reads) for solo TTFT.
        let solo_t0 = Instant::now();
        let mut imp_solo = card
            .loop_step()
            .begin_part_h2d_restore(&part_b, saved_tip)
            .expect("begin solo H2D restore");
        assert!(
            card.loop_step()
                .step_part_h2d_restore(&mut part_b, &mut imp_solo, usize::MAX, true)
                .expect("step solo H2D restore")
        );
        card.loop_step()
            .sync_for_reclaim()
            .expect("sync solo H2D handoff");
        let tip_solo_h2d_ms = solo_t0.elapsed().as_secs_f64() * 1000.0;
        let tip_solo_h2d_gib_s = (tip_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            / (tip_solo_h2d_ms / 1000.0).max(1e-6);

        // 3E. Activate restored 256K part, feed 165-token delta, verify 64/64 exact parity.
        card.loop_step_mut().swap_part(&mut part_b);
        drop(part_b);
        card.set_restored_pos(ctx_tokens);
        let d_t0 = Instant::now();
        card.feed_rows(&tip_followup[ctx_tokens..tip_followup.len() - 1])
            .expect("restored tip delta prefill");
        let tip_delta_prefill_ms = d_t0.elapsed().as_secs_f64() * 1000.0;
        let (tip_first_tok_ms, restored_tip_tokens) =
            decode_greedy_n(&mut card, *tip_followup.last().unwrap(), GEN_TOKENS, vocab);
        assert_eq!(
            restored_tip_tokens, golden_tip_tokens,
            "cross-restart Tip@{ctx_tokens} greedy tokens diverged from golden"
        );
        let tip_delta_ttft_ms = tip_delta_prefill_ms + tip_first_tok_ms;
        let solo_restored_ttft_ms = tip_nvme_promote_ms + tip_solo_h2d_ms + tip_delta_ttft_ms;
        let concurrent_restored_ttft_ms =
            tip_nvme_promote_ms + tip_concurrent_h2d_ms + tip_delta_ttft_ms;

        // ---------------------------------------------------------------------
        // Phase 4: Corrupt@4160 CRC32C/SHA256 rejection -> automatic Root@4096 fallback
        // ---------------------------------------------------------------------
        let br_nvme_t0 = Instant::now();
        disk.promote(&mut family, &mut store, &path, &branch_prompt);
        let branch_nvme_promote_ms = br_nvme_t0.elapsed().as_secs_f64() * 1000.0;
        let corrupt_missed_count = disk.tier.counters.missed;
        assert_eq!(
            corrupt_missed_count, 1,
            "Corrupt@4160 must fail CRC32C/SHA256 verification and be counted as a miss"
        );
        assert_eq!(
            disk.tier.counters.restored, 2,
            "expected 2 verified NVMe restores (Tip@ctx + fallback Root@4096)"
        );
        let post_fallback_catalog_count = disk.verified_catalog_entries(cache_rows).len();
        assert_eq!(
            post_fallback_catalog_count, 2,
            "pruning Corrupt@4160 must leave exactly Root@4096 and Tip@ctx intact"
        );

        let saved_root = store
            .snapshots()
            .find(|s| s.fed() == ROOT_POS)
            .expect("fallback Root@4096 snapshot promoted into RAM");
        let br_h2d_t0 = Instant::now();
        card.loop_step_mut()
            .import_snapshot(saved_root, Some(&branch_prompt[..ROOT_POS]))
            .expect("import Root@4096 from NVMe fallback");
        card.loop_step()
            .sync_for_reclaim()
            .expect("sync Root@4096 import");
        let branch_h2d_ms = br_h2d_t0.elapsed().as_secs_f64() * 1000.0;
        card.set_restored_pos(ROOT_POS);

        let br_d0 = Instant::now();
        card.feed_rows(&branch_prompt[ROOT_POS..branch_prompt.len() - 1])
            .expect("branch delta prefill after Root@4096 fallback");
        let branch_delta_prefill_ms = br_d0.elapsed().as_secs_f64() * 1000.0;
        let (branch_first_tok_ms, restored_branch_tokens) =
            decode_greedy_n(&mut card, *branch_prompt.last().unwrap(), GEN_TOKENS, vocab);
        assert_eq!(
            restored_branch_tokens, golden_branch_tokens,
            "cross-restart Root@4096 branch greedy tokens diverged from golden"
        );
        let branch_delta_ttft_ms = branch_delta_prefill_ms + branch_first_tok_ms;
        let branch_restored_ttft_ms = branch_nvme_promote_ms + branch_h2d_ms + branch_delta_ttft_ms;

        (
            reopen_catalog_count,
            baseline_itls,
            nvme_read_itls,
            h2d_copy_itls,
            tip_nvme_promote_ms,
            tip_nvme_verified_bytes,
            tip_nvme_read_mib_s,
            tip_concurrent_h2d_ms,
            tip_concurrent_h2d_gib_s,
            tip_solo_h2d_ms,
            tip_solo_h2d_gib_s,
            tip_delta_ttft_ms,
            solo_restored_ttft_ms,
            concurrent_restored_ttft_ms,
            overlap_peak_vram_mib,
            overlap_peak_rss_mib,
            sess_a_graph_replayed,
            branch_nvme_promote_ms,
            branch_h2d_ms,
            branch_delta_ttft_ms,
            branch_restored_ttft_ms,
            corrupt_missed_count,
            post_fallback_catalog_count,
        )
    };
    let p3_t1 = epoch_ms();

    // -------------------------------------------------------------------------
    // Phase 5: Clean removal & NVMe space reclamation verification
    // -------------------------------------------------------------------------
    let (pre_cleanup_disk_bytes, _, _, _, _) = walk_dir_stats(&nvme_dir);
    assert!(
        pre_cleanup_disk_bytes <= quota_bytes,
        "pre-cleanup disk bytes {pre_cleanup_disk_bytes} exceeded quota {quota_bytes}"
    );
    std::fs::remove_dir_all(&nvme_dir).expect("clean NVMe persistence bench dir");
    assert!(!nvme_dir.exists(), "NVMe bench dir must be removed");
    let nvme_free_after = free_bytes(parent_probe).expect("statvfs free_bytes after");

    let speedup_solo = cold_prefill_ms / solo_restored_ttft_ms.max(1e-6);
    let speedup_concurrent = cold_prefill_ms / concurrent_restored_ttft_ms.max(1e-6);
    let base_sum = itl_summary(&baseline_itls);
    let nvme_sum = itl_summary(&nvme_read_itls);
    let h2d_sum = itl_summary(&h2d_copy_itls);

    eprintln!(
        "\n=== Lane 1 Results (ctx={ctx_tokens}) ===\n\
         Cold prefill: {:.2} s | Solo cross-restart TTFT: {:.2} s ({speedup_solo:.1}x faster) [nvme={:.1} ms ({tip_nvme_read_mib_s:.1} MiB/s) + solo_h2d={:.1} ms ({tip_solo_h2d_gib_s:.2} GiB/s) + delta={:.1} ms]\n\
         Concurrent cross-restart TTFT: {:.2} s ({speedup_concurrent:.1}x faster) [nvme={:.1} ms + conc_h2d={:.1} ms ({tip_concurrent_h2d_gib_s:.2} GiB/s) + delta={:.1} ms]\n\
         Session A ITL (ms) [graph={sess_a_graph_replayed}]:\n\
           baseline (n={}): p50={:.2} p95={:.2} p99={:.2} max={:.2}\n\
           nvme_read (n={}): p50={:.2} p95={:.2} p99={:.2} max={:.2}\n\
           h2d_copy (n={}): p50={:.2} p95={:.2} p99={:.2} max={:.2}\n\
         Fault injection: staging swept=true, trunc manifest dropped=true, Corrupt@4160 missed={corrupt_missed_count}, fallback Root@4096 TTFT={branch_restored_ttft_ms:.1} ms (nvme={branch_nvme_promote_ms:.1} + h2d={branch_h2d_ms:.1} + delta={branch_delta_ttft_ms:.1}), 64/64 exact\n\
         Disk quota: clean={:.2} MiB (amp={write_amplification:.4}x) <= {quota_gib} GiB | free before={:.2} GiB after={:.2} GiB",
        cold_prefill_ms / 1000.0,
        solo_restored_ttft_ms / 1000.0,
        tip_nvme_promote_ms,
        tip_solo_h2d_ms,
        tip_delta_ttft_ms,
        concurrent_restored_ttft_ms / 1000.0,
        tip_nvme_promote_ms,
        tip_concurrent_h2d_ms,
        tip_delta_ttft_ms,
        baseline_itls.len(),
        percentile(&baseline_itls, 0.50),
        percentile(&baseline_itls, 0.95),
        percentile(&baseline_itls, 0.99),
        baseline_itls.iter().copied().fold(0.0_f64, f64::max),
        nvme_read_itls.len(),
        percentile(&nvme_read_itls, 0.50),
        percentile(&nvme_read_itls, 0.95),
        percentile(&nvme_read_itls, 0.99),
        nvme_read_itls.iter().copied().fold(0.0_f64, f64::max),
        h2d_copy_itls.len(),
        percentile(&h2d_copy_itls, 0.50),
        percentile(&h2d_copy_itls, 0.95),
        percentile(&h2d_copy_itls, 0.99),
        h2d_copy_itls.iter().copied().fold(0.0_f64, f64::max),
        clean_disk_total_bytes as f64 / (1024.0 * 1024.0),
        nvme_free_before as f64 / (1024.0 * 1024.0 * 1024.0),
        nvme_free_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let report = serde_json::json!({
        "ctx_tokens": ctx_tokens,
        "kv_format": "int8-g32",
        "gqa_group": model.shape.heads_q / model.shape.heads_kv.max(1),
        "quota_gib": quota_gib,
        "quota_bytes": quota_bytes,
        "nvme_free_before_bytes": nvme_free_before,
        "nvme_free_after_bytes": nvme_free_after,
        "phase1_t0_ms": p1_t0,
        "phase1_t1_ms": p1_t1,
        "phase3_t0_ms": p3_t0,
        "phase3_t1_ms": p3_t1,
        "cold_prefill_ms": cold_prefill_ms,
        "checkpoints": {
            "root_4096": {
                "positions": ROOT_POS,
                "total_bytes": root_total_bytes,
                "kv_bytes": root_kv_bytes,
                "recurrent_bytes": root_recurrent_bytes,
                "export_ms": root_export_ms,
                "nvme_write_ms": root_nvme_write_ms,
            },
            "tip_ctx": {
                "positions": ctx_tokens,
                "total_bytes": tip_total_bytes,
                "kv_bytes": tip_kv_bytes,
                "recurrent_bytes": tip_recurrent_bytes,
                "export_ms": tip_export_ms,
                "nvme_drain_ms": tip_nvme_drain_ms,
                "nvme_write_mib_s": (tip_total_bytes as f64 / (1024.0 * 1024.0)) / (tip_nvme_drain_ms / 1000.0).max(1e-6),
            },
        },
        "disk_footprint": {
            "clean_total_bytes": clean_disk_total_bytes,
            "clean_entries_bytes": clean_disk_entries_bytes,
            "clean_objects_bytes": clean_disk_objects_bytes,
            "clean_other_bytes": clean_disk_other_bytes,
            "clean_alloc_blocks_bytes": clean_disk_alloc_bytes,
            "logical_payload_sum_bytes": root_total_bytes + tip_total_bytes,
            "write_amplification": write_amplification,
            "post_corrupt_total_bytes": post_corrupt_disk_bytes,
            "pre_cleanup_total_bytes": pre_cleanup_disk_bytes,
            "within_quota": clean_disk_total_bytes <= quota_bytes && post_corrupt_disk_bytes <= quota_bytes,
        },
        "fault_injection": {
            "torn_staging_swept": true,
            "truncated_manifest_dropped": true,
            "reopen_catalog_count": reopen_catalog_count,
            "corrupt_4160_missed_count": corrupt_missed_count,
            "post_fallback_catalog_count": post_fallback_catalog_count,
        },
        "cross_restart_tip": {
            "nvme_promote_ms": tip_nvme_promote_ms,
            "nvme_verified_bytes": tip_nvme_verified_bytes,
            "nvme_read_mib_s": tip_nvme_read_mib_s,
            "concurrent_h2d_chunks_per_tick": CONCURRENT_H2D_CHUNKS_PER_TICK,
            "concurrent_h2d_ms": tip_concurrent_h2d_ms,
            "concurrent_h2d_gib_s": tip_concurrent_h2d_gib_s,
            "solo_h2d_ms": tip_solo_h2d_ms,
            "solo_h2d_gib_s": tip_solo_h2d_gib_s,
            "delta_tokens": TIP_DELTA,
            "delta_ttft_ms": tip_delta_ttft_ms,
            "solo_restored_ttft_ms": solo_restored_ttft_ms,
            "concurrent_restored_ttft_ms": concurrent_restored_ttft_ms,
            "speedup_solo_vs_cold": speedup_solo,
            "speedup_concurrent_vs_cold": speedup_concurrent,
            "exact_tokens": GEN_TOKENS,
            "exact_match": true,
        },
        "cross_restart_branch_fallback": {
            "root_positions": ROOT_POS,
            "branch_delta_tokens": BRANCH_DELTA,
            "nvme_promote_ms": branch_nvme_promote_ms,
            "h2d_ms": branch_h2d_ms,
            "delta_ttft_ms": branch_delta_ttft_ms,
            "restored_ttft_ms": branch_restored_ttft_ms,
            "exact_tokens": GEN_TOKENS,
            "exact_match": true,
        },
        "concurrent_session_a_itl": {
            "session_a_rows": SESS_A_ROWS,
            "session_a_prompt_len": SESS_A_PROMPT_LEN,
            "cuda_graph_replayed": sess_a_graph_replayed,
            "baseline": base_sum,
            "during_nvme_read": nvme_sum,
            "during_h2d_copy": h2d_sum,
        },
        "memory": {
            "phase1_peak_vram_mib": p1_peak_vram_mib,
            "phase1_peak_rss_mib": p1_peak_rss_mib,
            "overlap_peak_vram_mib": overlap_peak_vram_mib,
            "overlap_peak_rss_mib": overlap_peak_rss_mib,
        },
    });
    if let Ok(out_path) = std::env::var("FIFI_PERSIST_OUT") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write persistence report");
        eprintln!("wrote persistence report to {out_path}");
    }
}

// ---- D1 on the shared step: the production window model over the production backend ----

use crate::family::sampler::{Sampler, SamplingParams};
use crate::family::session::Kept;
use crate::family::speculate::cuda_output::TargetEmbedding;
use crate::family::speculate::d1_oracle::{D1Subject, Fault};
use crate::family::speculate::driver::{TargetConditioning, WindowModel};
use crate::family::speculate::exact_sample::ChainVerdict;
use crate::family::speculate::planner::VerifyStepKind;
use crate::family::speculate::taps::TapSnapshot;
use crate::family::speculate::window::Commit;
use crate::family::step::spec_host::TappedSpecBackend;
use crate::family::step::verify::StepWindowModel;

/// The embedding rows of the synthetic fixture: its in-memory table stands for the target's own
/// `token_embd.weight`.
struct FixtureEmbedding<'a>(&'a SynthG4Fixture);

impl TargetEmbedding for FixtureEmbedding<'_> {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        Ok(self.0.gather(tokens))
    }
}

/// [`D1Subject`] over the shared CUDA step behind no draft head: the n-gram arm's smallest form.
/// Every call is the production `StepWindowModel`'s, so the oracle judges the path a session
/// runs. S2a is the logit checks A, C and E. The state checks D, F and G wait for the R2c record
/// and a fault seam; until then a state comparison or an armed fault answers fail-closed instead
/// of passing unheard.
struct D1OnStep<E> {
    model: StepWindowModel<TappedSpecBackend<LoopStep<'static>, E>>,
    vocab: usize,
    rows: Vec<Vec<f32>>,
    fault: Option<Fault>,
}

type D1Result<T> = std::result::Result<T, EngError>;

impl<E: TargetEmbedding> D1OnStep<E> {
    fn new(model: StepWindowModel<TappedSpecBackend<LoopStep<'static>, E>>, vocab: usize) -> Self {
        Self {
            model,
            vocab,
            rows: Vec::new(),
            fault: None,
        }
    }
    fn armed(&self) -> D1Result<()> {
        if self.fault.is_some() {
            return Err(EngError::BadRequest(
                "d1 real device: an armed fault refuses the call; the shared step has no fault seam (S2b)"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

impl<E: TargetEmbedding> TokenStepper for D1OnStep<E> {
    const OPERATION: &'static str =
        <StepWindowModel<TappedSpecBackend<LoopStep<'static>, E>> as TokenStepper>::OPERATION;

    fn feed(&mut self, token: u32) -> D1Result<()> {
        self.model.feed(token)
    }
    fn feed_rows(&mut self, tokens: &[u32]) -> D1Result<()> {
        self.model.feed_rows(tokens)
    }
    fn logits(&mut self, token: u32) -> D1Result<Vec<f32>> {
        self.armed()?;
        self.model.logits(token)
    }
    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> D1Result<u32> {
        self.model.next_token(token, sampler, sampler_vocab)
    }
    fn fed(&self) -> usize {
        self.model.fed()
    }
    fn reset(&mut self) -> D1Result<()> {
        self.model.reset()
    }
    fn kept_bytes(&self) -> Option<u64> {
        self.model.kept_bytes()
    }
    fn keep(&mut self) -> D1Result<Kept> {
        self.model.keep()
    }
    fn put_back(&mut self, kept: &Kept) -> D1Result<()> {
        self.model.put_back(kept)
    }
    fn kept_generation(&self) -> u64 {
        self.model.kept_generation()
    }
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.model.kv_transform()
    }
}

impl<E: TargetEmbedding> WindowModel for D1OnStep<E> {
    fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
        self.model.draft_conditioning()
    }
    fn run_window(&mut self, inputs: &[u32]) -> D1Result<()> {
        self.armed()?;
        self.model.run_window(inputs)?;
        self.rows = (0..inputs.len())
            .map(|row| {
                WindowModel::row_logits(&mut self.model, row, self.vocab).and_then(|row| {
                    row.ok_or_else(|| {
                        EngError::BadRequest("a window row without logits".to_owned())
                    })
                })
            })
            .collect::<D1Result<_>>()?;
        Ok(())
    }
    fn run_window_greedy(&mut self, inputs: &[u32], sampler_vocab: usize) -> D1Result<()> {
        self.armed()?;
        self.rows.clear();
        self.model.run_window_greedy(inputs, sampler_vocab)
    }
    fn can_verify_rows_exact(
        &self,
        rows: usize,
        sampler_vocab: usize,
        params: SamplingParams,
    ) -> bool {
        self.model
            .can_verify_rows_exact(rows, sampler_vocab, params)
    }
    fn run_window_exact(
        &mut self,
        inputs: &[u32],
        sampler_vocab: usize,
        params: SamplingParams,
    ) -> D1Result<()> {
        self.armed()?;
        self.rows.clear();
        self.model.run_window_exact(inputs, sampler_vocab, params)
    }
    fn draw(&mut self, row: usize, sampler: &mut Sampler, sampler_vocab: usize) -> D1Result<u32> {
        self.model.draw(row, sampler, sampler_vocab)
    }
    fn row_logits(&mut self, row: usize, sampler_vocab: usize) -> D1Result<Option<Vec<f32>>> {
        self.model.row_logits(row, sampler_vocab)
    }
    fn verify_rows_exact(
        &mut self,
        inputs: &[u32],
        pos: usize,
        sampler_vocab: usize,
        seed: u64,
        params: SamplingParams,
        eos: &[u32],
        limit: usize,
    ) -> D1Result<Option<ChainVerdict>> {
        self.armed()?;
        self.model
            .verify_rows_exact(inputs, pos, sampler_vocab, seed, params, eos, limit)
    }
    fn last_verify_step_kind(&self) -> VerifyStepKind {
        self.model.last_verify_step_kind()
    }
    fn tap_snapshot_bytes(&self) -> u64 {
        self.model.tap_snapshot_bytes()
    }
    fn snapshot_taps(&self) -> Option<TapSnapshot> {
        self.model.snapshot_taps()
    }
    fn restore_taps(&mut self, snapshot: &TapSnapshot) -> D1Result<()> {
        self.model.restore_taps(snapshot)
    }
    fn commit_window(&mut self, commit: &Commit) -> D1Result<()> {
        self.model.commit_window(commit)
    }
}

impl<E: TargetEmbedding> D1Subject for D1OnStep<E> {
    type State = Kept;
    fn snapshot(&mut self) -> D1Result<Kept> {
        self.model.keep()
    }
    fn restore(&mut self, state: &Kept) -> D1Result<()> {
        self.model.put_back(state)
    }
    fn state_difference(&self, _left: &Kept, _right: &Kept) -> Option<String> {
        Some(
            "the state checks arrive with the R2c session-state identity (S2b); this device run compared no state"
                .to_owned(),
        )
    }
    fn window_rows(&self) -> D1Result<Vec<Vec<f32>>> {
        Ok(self.rows.clone())
    }
    fn inject_fault(&mut self, fault: Fault) {
        self.fault = Some(fault);
    }
}

/// The D1 oracle's logit checks on real hardware, through the shared `LoopStep` and the
/// production window model: a window's rows equal the one-row steps (A), no row depends on a
/// later one (C) and a tie breaks low on both legs (E). Runs under `fifi-gpu-run`; skips
/// without a device.
#[test]
fn d1_real_device_ngram_arm_passes_the_logit_checks_on_the_shared_step() {
    use crate::family::speculate::d1_oracle::{full_logits, later_rows_isolated, ties_break_low};
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };

    if !device_present("d1_real_device") {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open LoopStep");
    let taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step.visit_count(),
        )
        .expect("tap spec"),
    );
    let backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
    let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
    let prompt: Vec<u32> = (0..36u32)
        .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
        .collect();
    subject
        .feed_rows(&prompt)
        .expect("prefill through the window model");
    assert_eq!(subject.fed(), prompt.len());
    let rows = |n: usize| {
        [3u32, 1, 4, 1, 5, 2, 6, 0]
            .into_iter()
            .take(n)
            .collect::<Vec<_>>()
    };
    let alternatives = [0u32, 7, 3, 5];
    for n in [2usize, 4, 8] {
        let tally = full_logits(&mut subject, &rows(n)).expect("A: full logits");
        assert_eq!(tally.comparisons, n);
        later_rows_isolated(&mut subject, &rows(n), &alternatives).expect("C: later rows isolated");
    }
    ties_break_low(&mut subject, SYNTH_VOCAB, &rows(4)).expect("E: ties break low");
    assert_eq!(
        subject.fed(),
        prompt.len(),
        "every oracle leg restores its snapshot"
    );
    eprintln!(
        "d1_real_device: A, C and E hold on the shared LoopStep over {} prompt rows, windows of 2, 4 and 8",
        prompt.len()
    );
}

/// Diagnostic companion of the check-A test. Check A stops at the first differing row; this
/// prints the whole map first: for every window length the step takes (2 to 8 rows) and every
/// row, how many logits differ from the one-row step, the worst absolute difference and whether
/// the greedy choice agrees. It then asserts bit-equality, so a window length that the one-row
/// path and the window path compute differently is a failure with its map in the log.
#[test]
fn d1_real_device_maps_every_window_length_against_one_row_steps() {
    use crate::family::speculate::d1_oracle::host_greedy;
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    if !device_present("d1_real_device_window_length_map") {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open LoopStep");
    let taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step.visit_count(),
        )
        .expect("tap spec"),
    );
    let backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
    let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
    let prompt: Vec<u32> = (0..36u32)
        .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
        .collect();
    subject
        .feed_rows(&prompt)
        .expect("prefill through the window model");
    let inputs = [3u32, 1, 4, 1, 5, 2, 6, 0];
    let mut differing = Vec::new();
    for n in 2..=inputs.len() {
        let inputs = &inputs[..n];
        let base = subject.snapshot().expect("snapshot");
        let mut reference = Vec::with_capacity(n);
        for &token in inputs {
            reference.push(subject.logits(token).expect("one-row step"));
        }
        subject.restore(&base).expect("restore");
        subject.run_window(inputs).expect("window");
        let rows = subject.window_rows().expect("window rows");
        subject.restore(&base).expect("restore");
        assert_eq!(rows.len(), n, "the window keeps one row per input");
        for (row, (got, want)) in rows.iter().zip(&reference).enumerate() {
            let bits = got
                .iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count() as u32;
            let worst = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let same_choice = host_greedy(got, SYNTH_VOCAB) == host_greedy(want, SYNTH_VOCAB);
            eprintln!(
                "D1 window map: n={n} row={row} differing={bits} worst_abs_diff={worst:.3e} same_greedy={same_choice}"
            );
            if bits != 0 {
                differing.push((n, row));
            }
        }
    }
    assert!(
        differing.is_empty(),
        "window rows that differ from the one-row step as (window length, row): {differing:?}"
    );
}

/// The opt-in device OneHot verifier on the production window model: the same window's device
/// verdict equals the host FP64 chain over the downloaded rows. The switch is forced on through
/// the test-only backend override, so the default-off production switch stays untouched.
#[test]
fn d1_real_device_onehot_verifier_matches_the_host_chain_on_a_window() {
    use crate::family::speculate::exact_sample::{
        DraftProb, probs_from_logits, verify_speculative_chain,
    };
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };

    if !device_present("d1_real_device_onehot_verifier") {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let mut step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open LoopStep");
    let taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step.visit_count(),
        )
        .expect("tap spec"),
    );
    step.enable_verify_spec(7)
        .expect("verify spec for the device verifier");
    let mut backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
    backend.set_device_exact_verify_for_tests(true);
    let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
    let prompt: Vec<u32> = (0..36u32)
        .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
        .collect();
    subject
        .feed_rows(&prompt)
        .expect("prefill through the window model");
    let inputs = [3u32, 1, 4, 1, 5, 2, 6, 0];
    let pos = subject.fed();
    let base = subject.snapshot().expect("snapshot");
    subject.run_window(&inputs).expect("window");
    let rows = subject.window_rows().expect("window rows");
    let params = SamplingParams::new(0.8, 1.0, 0).expect("plain temperature");
    let target = rows
        .iter()
        .map(|row| probs_from_logits(row, params).expect("finite logits"))
        .collect::<Vec<_>>();
    let target_refs: Vec<&[f64]> = target.iter().map(Vec::as_slice).collect();
    let draft_probs = vec![DraftProb::OneHot; inputs.len() - 1];
    let expected = verify_speculative_chain(
        &inputs[1..],
        &target_refs,
        &draft_probs,
        0xfeed_face,
        pos as u64,
        8,
        |_| false,
    )
    .expect("host chain");
    let got = subject
        .verify_rows_exact(&inputs, pos, SYNTH_VOCAB, 0xfeed_face, params, &[], 8)
        .expect("device exact verify")
        .expect("the forced-on verifier must answer");
    // `row_overlaps` is a calibration metric only; the device verifier reports zeros for it.
    // Acceptance, committed tokens and the stop state are the behavioral contract.
    assert_eq!(got.accepted_drafts, expected.accepted_drafts);
    assert_eq!(got.tokens, expected.tokens);
    assert_eq!(got.stopped, expected.stopped);
    subject.restore(&base).expect("restore");
}

#[test]
fn d1_real_device_exact_verify_skips_logits_d2h() {
    use crate::family::sampler::SamplingParams;
    use crate::family::speculate::exact_sample::{
        DraftProb, probs_from_logits, verify_speculative_chain,
    };
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    use crate::family::speculate::window::Commit;
    if !device_present("d1_real_device_exact_verify_skips_logits_d2h") {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let mut step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open synth step");
    let taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step.visit_count(),
        )
        .expect("tap spec"),
    );
    step.enable_verify_spec(7)
        .expect("verify spec for device-only exact verify");
    let mut backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
    backend.set_device_exact_verify_for_tests(true);
    let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
    let prompt: Vec<u32> = (0..36u32)
        .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
        .collect();
    subject
        .feed_rows(&prompt)
        .expect("prefill through the window model");
    let inputs = [3u32, 1, 4, 1, 5, 2, 6, 0];
    let pos = subject.fed();
    let params = SamplingParams::new(0.8, 1.0, 0).expect("plain temperature");
    let base = subject.snapshot().expect("snapshot");

    // Reference verdict from host FP64 path on full logits.
    subject
        .run_window(&inputs)
        .expect("reference logits window");
    let rows = subject.window_rows().expect("window rows");
    let target = rows
        .iter()
        .map(|row| probs_from_logits(row, params).expect("finite logits"))
        .collect::<Vec<_>>();
    let target_refs: Vec<&[f64]> = target.iter().map(Vec::as_slice).collect();
    let draft_probs = vec![DraftProb::OneHot; inputs.len() - 1];
    let expected = verify_speculative_chain(
        &inputs[1..],
        &target_refs,
        &draft_probs,
        0xfeed_face,
        pos as u64,
        8,
        |_| false,
    )
    .expect("host chain");
    subject
        .restore(&base)
        .expect("restore before device-only run");

    assert!(subject.can_verify_rows_exact(inputs.len(), SYNTH_VOCAB, params));
    subject
        .run_window_exact(&inputs, SYNTH_VOCAB, params)
        .expect("device-only exact window");
    let err = subject
        .row_logits(0, SYNTH_VOCAB)
        .expect_err("device-only exact window must not populate host logits");
    assert!(
        format!("{err:?}").contains("device-only exact verify"),
        "{err:?}"
    );
    let got = subject
        .verify_rows_exact(&inputs, pos, SYNTH_VOCAB, 0xfeed_face, params, &[], 8)
        .expect("device exact verify")
        .expect("device-only verifier must answer");
    assert_eq!(got.accepted_drafts, expected.accepted_drafts);
    assert_eq!(got.tokens, expected.tokens);
    assert_eq!(got.stopped, expected.stopped);
    let kept = got.accepted_drafts + 1;
    subject
        .commit_window(&Commit {
            committed_rows: pos + kept,
            kept_rows: kept,
            discarded_rows: inputs.len() - kept,
            state_slot: kept - 1,
        })
        .expect("commit device-only exact window");
    assert_eq!(subject.fed(), pos + kept);
    assert_eq!(
        subject.snapshot_taps().expect("taps").total_rows(),
        pos + kept
    );
}

/// The map above feeds token 0 as the last input of its full window, so a difference in that row
/// alone could come from the window's length or from the token. This probe taps every visit and
/// the final norm beside the logits, runs five named windows, and then sweeps every token id
/// through the last row of a window of two to eight rows, repeating a diverging one three times
/// from one snapshot (a result that moves between repetitions is a race; one that is stable but
/// wrong is a path difference). It asserts that every named window, and every window of the
/// sweep, matches the one-row steps bit for bit in every row.
#[test]
fn d1_real_device_separates_the_full_window_from_a_zero_token() {
    use crate::family::speculate::d1_oracle::host_greedy;
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    if !device_present("d1_full_window_vs_zero_token") {
        eprintln!("skipped: no CUDA device");
        return;
    }
    const TAPS: usize = 5;
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open LoopStep");
    let taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![0, 1, 2, 3, FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step.visit_count(),
        )
        .expect("tap spec"),
    );
    let backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
    let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
    let prompt: Vec<u32> = (0..36u32)
        .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
        .collect();
    subject
        .feed_rows(&prompt)
        .expect("prefill through the window model");
    fn tap(row: &[f32], i: usize) -> &[f32] {
        &row[i * SYNTH_HIDDEN..(i + 1) * SYNTH_HIDDEN]
    }
    /// One row against its one-row step: the logits gap, the gap of every tap, and whether the
    /// greedy choices agree.
    type Gap = ((usize, f32), Vec<(usize, f32)>, bool);

    fn gap(a: &[f32], b: &[f32]) -> (usize, f32) {
        let bits = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        (bits, worst)
    }
    /// Runs `inputs` as one-row steps and then `repeats` times as one window from the same
    /// state. Per row: the logits gap, the tap gaps and whether the greedy choices agree; then
    /// how many of the repeated windows' last rows equal the first repetition bit for bit.
    fn compare(
        subject: &mut D1OnStep<FixtureEmbedding<'static>>,
        inputs: &[u32],
        repeats: usize,
    ) -> (Vec<Gap>, usize) {
        let pos = subject.fed();
        let base = subject.snapshot().expect("snapshot");
        let mut reference = Vec::with_capacity(inputs.len());
        let mut reference_taps = Vec::with_capacity(inputs.len());
        for &token in inputs {
            reference.push(subject.logits(token).expect("one-row step"));
            let k = reference.len() - 1;
            reference_taps.push(subject.model.backend().tapped_features()[pos + k].to_vec());
        }
        subject.restore(&base).expect("restore");
        let mut out = Vec::with_capacity(inputs.len());
        let mut same_as_first = 0usize;
        let mut first_last_row: Option<Vec<f32>> = None;
        for _ in 0..repeats {
            subject.run_window(inputs).expect("window");
            let rows = subject.window_rows().expect("window rows");
            let staged = subject.model.backend().tapped_staging();
            assert_eq!(
                staged.len(),
                inputs.len(),
                "the window stages one tapped row per input"
            );
            if let Some(first) = &first_last_row {
                if rows[inputs.len() - 1]
                    .iter()
                    .zip(first)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    same_as_first += 1;
                }
            } else {
                first_last_row = Some(rows[inputs.len() - 1].clone());
                for (row, (got, want)) in rows.iter().zip(&reference).enumerate() {
                    out.push((
                        gap(got, want),
                        (0..TAPS)
                            .map(|i| gap(tap(&staged[row], i), tap(&reference_taps[row], i)))
                            .collect(),
                        host_greedy(got, SYNTH_VOCAB) == host_greedy(want, SYNTH_VOCAB),
                    ));
                }
            }
            subject.restore(&base).expect("restore");
        }
        (out, same_as_first)
    }
    let show = |label: &str,
                inputs: &[u32],
                row: usize,
                token: u32,
                entry: &((usize, f32), Vec<(usize, f32)>, bool),
                repeats: (usize, usize)| {
        let (logits, taps, same_choice) = entry;
        let differing: Vec<usize> = taps.iter().map(|t| t.0).collect();
        let worst: Vec<f32> = taps.iter().map(|t| t.1).collect();
        eprintln!(
            "D1 window probe: {label} ({inputs:?}) row={row} token={token} logits_differing={} logits_worst={:.3e} taps_differing(visit0,1,2,3,final_norm)={differing:?} taps_worst={worst:?} same_greedy={same_choice} window_repeated_equal={}/{}",
            logits.0, logits.1, repeats.0, repeats.1
        );
    };
    let cases: [(&str, &[u32]); 5] = [
        ("eight rows, no zero token", &[3, 1, 4, 1, 5, 2, 6, 9]),
        ("seven rows, last token zero", &[3, 1, 4, 1, 5, 2, 0]),
        ("eight rows, zero in the middle", &[3, 1, 0, 1, 5, 2, 6, 9]),
        ("one row, token zero", &[0]),
        ("eight rows, last token zero", &[3, 1, 4, 1, 5, 2, 6, 0]),
    ];
    let mut differing = Vec::new();
    for (label, inputs) in cases {
        let (gaps, same) = compare(&mut subject, inputs, 3);
        assert_eq!(
            gaps.len(),
            inputs.len(),
            "the window keeps one row per input"
        );
        for (row, (entry, token)) in gaps.iter().zip(inputs).enumerate() {
            show(label, inputs, row, *token, entry, (same, 2));
            if (entry.0).0 != 0 {
                differing.push((label, token, row));
            }
        }
    }
    /// (window length, last-row tokens that differ and kept the greedy choice, per-row counts).
    type SweepDiffering = (usize, Vec<(u32, bool)>, Vec<usize>);
    let mut sweep_differing: Vec<SweepDiffering> = Vec::new();
    for n in 2..=8 {
        let mut diverging = Vec::new();
        let mut first_tap_identical = [0usize; TAPS];
        let mut diverging_rows = vec![0usize; n];
        for token in 0..SYNTH_VOCAB as u32 {
            let mut inputs = [3u32, 1, 4, 1, 5, 2, 6, 0];
            inputs[n - 1] = token;
            let (gaps, _) = compare(&mut subject, &inputs[..n], 1);
            for (row, (logits, _, _)) in gaps.iter().enumerate() {
                if logits.0 != 0 {
                    diverging_rows[row] += 1;
                }
            }
            let (logits, taps, same_choice) = &gaps[n - 1];
            if logits.0 != 0 {
                for (i, t) in taps.iter().enumerate() {
                    if t.0 == 0 {
                        first_tap_identical[i] += 1;
                    }
                }
                diverging.push((token, *same_choice));
            }
        }
        eprintln!(
            "D1 last-token sweep: n={n} windows: {} of {SYNTH_VOCAB} tokens make the last row differ; among those the tap is identical for (visit0,1,2,3,final_norm) in {first_tap_identical:?}; (token, same greedy): {diverging:?}; windows whose row r differs, r -> count: {diverging_rows:?}",
            diverging.len()
        );
        if diverging_rows.iter().any(|&count| count != 0) {
            sweep_differing.push((n, diverging.clone(), diverging_rows.clone()));
        }
        for &(token, _) in diverging.iter().take(8) {
            let mut inputs = [3u32, 1, 4, 1, 5, 2, 6, 0];
            inputs[n - 1] = token;
            let (gaps, same) = compare(&mut subject, &inputs[..n], 3);
            show(
                &format!("sweep n={n}"),
                &inputs[..n],
                n - 1,
                token,
                &gaps[n - 1],
                (same, 2),
            );
        }
    }
    assert!(
        differing.is_empty() && sweep_differing.is_empty(),
        "windows that differ from the one-row steps: named (case, token, row): {differing:?}; sweep (rows, last-row tokens, rows' counts): {sweep_differing:?}"
    );
}

/// Names the first point of the step at which a window's row leaves its one-row step. A sweep
/// first looks for a window of one to eight rows, over every token id in its last row, whose rows
/// differ from the one-row steps; the test then records both legs for the sweep's first hit or,
/// when the sweep is clean, for the five-row window that once left its step on its last row.
/// Both legs record the step's scratch after the feed, after every half, after the final norm
/// and after each row's head, and the ranges each mixer call received; the test sets every row
/// of the window's buffers beside the row of its own step's, at every point, and names the first
/// buffer where they differ. It passes when the sweep is clean and the recorded window differs
/// nowhere. Runs under `fifi-gpu-run`; skips without a device.
#[test]
fn d1_real_device_names_the_first_stage_where_a_window_leaves_its_one_row_steps() {
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };
    use crate::family::step::rows::q8;
    use crate::family::step::spec_host::TestStage;
    if !device_present("d1_first_divergent_stage") {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let step = LoopStep::open_model_with_kv(
        f.ctx.clone(),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        false,
    )
    .expect("open LoopStep");
    let taps = FeatureTapBuffer::new(
        TargetTapSpec::new(
            vec![0, 1, 2, 3, FINAL_NORM_TAP_SENTINEL],
            SYNTH_HIDDEN,
            step.visit_count(),
        )
        .expect("tap spec"),
    );
    let backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
    let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
    let prompt: Vec<u32> = (0..36u32)
        .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
        .collect();
    subject
        .feed_rows(&prompt)
        .expect("prefill through the window model");
    /// `width` bytes of `row`, cut short where the buffer ends.
    fn row(buffer: &[u8], row: usize, width: usize) -> &[u8] {
        let start = (row * width).min(buffer.len());
        &buffer[start..(start + width).min(buffer.len())]
    }
    fn differing(a: &[u8], b: &[u8]) -> usize {
        a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
    }
    /// The buffers of a walk point whose rows have a known width, with that width in bytes.
    fn compared(point: &str) -> Vec<(&'static str, usize)> {
        let f32_row = SYNTH_HIDDEN * 4;
        let mut names = Vec::new();
        match point {
            "feed" => {}
            "final" => {
                names.push(("normed", f32_row));
                names.push(("normed_q8", q8(SYNTH_HIDDEN, 1)));
            }
            p if p.starts_with("head") => names.push(("logits", SYNTH_VOCAB * 4)),
            // A one-row step's projections read the float rows, so its norm packs no q8 rows
            // there; the calls that read the rows are compared on their own.
            p if p.ends_with(".mixer") => {
                names.push(("normed", f32_row));
                names.push(("mix_out", f32_row));
            }
            _ => {
                names.push(("normed", f32_row));
                names.push(("normed_q8", q8(SYNTH_HIDDEN, 1)));
                names.push(("forward_out", f32_row));
            }
        }
        if point != "final" && !point.starts_with("head") {
            names.splice(0..0, [("resid0", f32_row), ("resid1", f32_row)]);
        }
        names
    }
    const SEQ: [u32; 8] = [3, 1, 4, 1, 5, 2, 6, 9];
    let base = subject.snapshot().expect("snapshot");
    let mut chosen: Option<(usize, u32, usize)> = None;
    'sweep: for n in 1..=SEQ.len() {
        for token in 0..SYNTH_VOCAB as u32 {
            let mut inputs = SEQ;
            inputs[n - 1] = token;
            subject.restore(&base).expect("restore");
            let mut one_row = Vec::with_capacity(n);
            for &t in &inputs[..n] {
                one_row.push(subject.logits(t).expect("one-row step"));
            }
            subject.restore(&base).expect("restore");
            subject.run_window(&inputs[..n]).expect("window");
            let differing_values: usize = subject
                .window_rows()
                .expect("window rows")
                .iter()
                .zip(&one_row)
                .map(|(window, step)| {
                    window
                        .iter()
                        .zip(step)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .sum();
            if differing_values != 0 {
                chosen = Some((n, token, differing_values));
                break 'sweep;
            }
        }
    }
    // The window compared at every point: the sweep's first hit, or else the five-row window
    // that once left its step on its last row.
    let (n, token) = chosen.map_or((5, 41), |(n, token, _)| (n, token));
    let mut fixed = SEQ;
    fixed[n - 1] = token;
    let inputs = &fixed[..n];
    let swept = if chosen.is_some() {
        "a hit of the sweep"
    } else {
        "a clean sweep"
    };
    eprintln!("D1 stages: {swept}; a {n}-row window over {inputs:?} is compared at every point");
    // Every one-row step records its own walk, so row `r` of the window has a step to stand
    // beside: the window's `r`-th single-row mixer call, or row `r` of its multi-row call, and
    // row `r` of its halves, against the `r`-th step's call and row.
    subject.model.backend_mut().record_stages();
    subject.restore(&base).expect("restore");
    subject.model.backend().take_test_stages();
    for &t in inputs {
        subject.logits(t).expect("one-row step");
    }
    let one = subject.model.backend().take_test_stages();
    subject.restore(&base).expect("restore");
    subject.model.backend().take_test_stages();
    subject.run_window(inputs).expect("window");
    let window = subject.model.backend().take_test_stages();
    /// The walk of a leg from its last feed on, cut at the heads.
    fn split(stages: &[TestStage]) -> (&[TestStage], &[TestStage]) {
        let from = stages
            .iter()
            .rposition(|s| s.point == "feed")
            .expect("the step records the walk");
        let walk = &stages[from..];
        let head = walk
            .iter()
            .position(|s| s.point.starts_with("head"))
            .unwrap_or(walk.len());
        (&walk[..head], &walk[head..])
    }
    /// The stages before the heads as the walk's points, each with the mixer calls recorded
    /// ahead of it: a point is a stage with buffers, the calls are the stages with ranges.
    type Point<'a> = (&'a TestStage, Vec<&'a TestStage>);
    fn points(body: &[TestStage]) -> Vec<Point<'_>> {
        let mut out: Vec<Point<'_>> = Vec::new();
        let mut calls: Vec<&TestStage> = Vec::new();
        for stage in body {
            if stage.ranges.is_empty() {
                out.push((stage, std::mem::take(&mut calls)));
            } else {
                calls.push(stage);
            }
        }
        out
    }
    /// The names of a point's calls, once each, in the order they were recorded.
    fn names<'a>(calls: &[&'a TestStage]) -> Vec<&'a str> {
        let mut names: Vec<&str> = Vec::new();
        for call in calls {
            if !names.contains(&call.point.as_str()) {
                names.push(call.point.as_str());
            }
        }
        names
    }
    /// The points of a leg, each with the names of the calls recorded ahead of it.
    fn shape(points: &[Point<'_>]) -> Vec<String> {
        points
            .iter()
            .map(|(stage, calls)| format!("{}{{{}}}", stage.point, names(calls).join(",")))
            .collect()
    }
    /// The bytes of `name` at a point: the whole range of a mixer call, or `width` bytes of
    /// `row` of a buffer.
    fn part(stage: &TestStage, name: &str, index: usize, width: usize) -> Vec<u8> {
        stage
            .ranges
            .iter()
            .find(|r| r.0 == name)
            .map(|r| r.2.clone())
            .or_else(|| {
                stage
                    .buffers
                    .iter()
                    .find(|b| b.0 == name)
                    .map(|b| row(&b.1, index, width).to_vec())
            })
            .unwrap_or_default()
    }
    /// The buffer of the residual double buffer that is live at a point; the other one is the
    /// half a row has left behind, which nothing reads again.
    fn live<'a>(stage: &TestStage, name: &'a str) -> &'a str {
        if !name.starts_with("resid") {
            name
        } else if stage.cur == 0 {
            "resid0"
        } else {
            "resid1"
        }
    }
    /// The walks of a leg, each from its feed on.
    fn walks(stages: &[TestStage]) -> Vec<&[TestStage]> {
        let starts: Vec<usize> = stages
            .iter()
            .enumerate()
            .filter(|(_, s)| s.point == "feed")
            .map(|(i, _)| i)
            .collect();
        starts
            .iter()
            .enumerate()
            .map(|(k, &from)| {
                let to = starts.get(k + 1).map_or(stages.len(), |&next| next);
                &stages[from..to]
            })
            .collect()
    }
    let one_walks = walks(&one);
    let window_walk: &[TestStage] = walks(&window)[0];
    assert_eq!(one_walks.len(), n, "the one-row steps each record a walk");
    let one_points: Vec<Vec<Point<'_>>> = one_walks.iter().map(|w| points(split(w).0)).collect();
    let (window_body, window_heads) = split(window_walk);
    let window_points = points(window_body);
    assert!(
        one_points.iter().all(|p| shape(p) == shape(&one_points[0])),
        "the one-row steps record the same points: {:?}",
        one_points.iter().map(|p| shape(p)).collect::<Vec<_>>()
    );
    assert_eq!(
        shape(&window_points),
        shape(&one_points[0]),
        "the window's points stand beside the steps' (window {:?}, steps {:?})",
        shape(&window_points),
        shape(&one_points[0])
    );
    let vocab_row = SYNTH_VOCAB * 4;
    let mut first: Option<(String, String, usize)> = None;
    let mut note = |point: &str, name: &str, row: usize, differing_bytes: usize| {
        if differing_bytes != 0 && first.is_none() {
            first = Some((point.to_owned(), name.to_owned(), row));
        }
    };
    for (s, (window_point, window_calls)) in window_points.iter().enumerate() {
        let point = window_point.point.as_str();
        let mut lines: Vec<String> = Vec::new();
        // Row `r` of the window's buffers beside row `r`'s own step.
        for (r, step_points) in one_points.iter().enumerate().take(n) {
            let theirs = step_points[s].0;
            let mut parts_line = Vec::new();
            for (name, width) in compared(point) {
                let name = live(window_point, name);
                let differing_bytes = differing(
                    &part(theirs, live(theirs, name), 0, width),
                    &part(window_point, name, r, width),
                );
                parts_line.push(format!("{name}={differing_bytes}"));
                note(point, name, r, differing_bytes);
                if differing_bytes != 0 && r == 0 {
                    let a = part(theirs, name, 0, width);
                    let b = part(window_point, name, r, width);
                    let at = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
                    eprintln!(
                        "D1 stages: dump {point} {name} row {r}: step {} bytes, window {} bytes, first differing byte {}; step {:02x?}, window {:02x?}; start: step {:02x?}, window {:02x?}",
                        a.len(),
                        b.len(),
                        at,
                        &a[at..(at + 16).min(a.len())],
                        &b[at..(at + 16).min(b.len())],
                        &a[..16.min(a.len())],
                        &b[..16.min(b.len())]
                    );
                }
            }
            lines.push(format!("row {r}: {}", parts_line.join(" ")));
        }
        let window_names = names(window_calls);
        let step_names = names(&one_points[0][s].1);
        if window_names != step_names {
            lines.push(format!(
                "calls {window_names:?} beside the steps' {step_names:?}"
            ));
            note(point, "calls", 0, 1);
            eprintln!("D1 stages: point={point} {}", lines.join(" | "));
            continue;
        }
        for name in window_names {
            let calls: Vec<&TestStage> = window_calls
                .iter()
                .filter(|c| c.point == name)
                .copied()
                .collect();
            let theirs: Vec<&TestStage> = one_points
                .iter()
                .map(|p| {
                    p[s].1
                        .iter()
                        .find(|c| c.point == name)
                        .copied()
                        .expect("every step makes this call")
                })
                .collect();
            match calls.len() {
                // One call for the window. A range of several rows: row `r` against step `r`'s
                // row. A range a step reads once whole: against the state step `0` read.
                1 => {
                    for (i, (_, row_bytes, bytes)) in calls[0].ranges.iter().enumerate() {
                        let held = if *row_bytes != 0 {
                            bytes.len() / row_bytes
                        } else {
                            1
                        };
                        let rows: Vec<usize> = if held > 1 { (0..n).collect() } else { vec![0] };
                        for r in rows {
                            let Some((_, _, theirs)) = theirs[r].ranges.get(i) else {
                                lines.push(format!("{name}: step {r} reads no such range"));
                                note(point, name, r, 1);
                                continue;
                            };
                            let ours = if held > 1 {
                                row(bytes, r, *row_bytes)
                            } else {
                                bytes.as_slice()
                            };
                            let differing_bytes = differing(theirs, ours);
                            lines.push(format!("{name}[row {r}]={differing_bytes}/{}", ours.len()));
                            note(point, name, r, differing_bytes);
                        }
                    }
                }
                // One call per row: the window's call `r` beside step `r`'s call.
                k if k == n => {
                    for (r, (call, theirs)) in calls.iter().zip(&theirs).enumerate() {
                        for ((name, _, bytes), (_, _, theirs_bytes)) in
                            call.ranges.iter().zip(&theirs.ranges)
                        {
                            let differing_bytes = differing(theirs_bytes, bytes);
                            lines
                                .push(format!("{name} call {r}={differing_bytes}/{}", bytes.len()));
                            note(point, name, r, differing_bytes);
                        }
                        if call.ranges.len() != theirs.ranges.len() {
                            lines.push(format!(
                                "{name} call {r}: {} ranges beside the step's {}",
                                call.ranges.len(),
                                theirs.ranges.len()
                            ));
                            note(point, name, r, 1);
                        }
                    }
                }
                count => {
                    lines.push(format!(
                        "{name}: {count} calls in the window, one or {n} expected"
                    ));
                    note(point, name, 0, 1);
                }
            }
        }
        eprintln!("D1 stages: point={point} {}", lines.join(" | "));
    }
    // The window's heads name their rows, one stage each; each stands beside a step's head.
    assert_eq!(
        window_heads.len(),
        n,
        "the window runs one head per row: {:?}",
        window_heads
            .iter()
            .map(|h| h.point.as_str())
            .collect::<Vec<_>>()
    );
    for (r, head) in window_heads.iter().enumerate() {
        assert_eq!(head.point, format!("head{r}"));
        let theirs = split(one_walks[r]).1;
        assert_eq!(
            theirs.len(),
            1,
            "a one-row step runs one head: {:?}",
            theirs.iter().map(|h| h.point.as_str()).collect::<Vec<_>>()
        );
        let differing_bytes = differing(
            &part(&theirs[0], "logits", 0, vocab_row),
            &part(head, "logits", 0, vocab_row),
        );
        eprintln!(
            "D1 stages: point=head{r} logits={differing_bytes}/{}",
            vocab_row
        );
        note(&head.point, "logits", r, differing_bytes);
    }
    eprintln!(
        "D1 stages: ranges that changed between two reads: {}",
        subject.model.backend().unstable_test_ranges()
    );
    assert!(
        chosen.is_none() && first.is_none(),
        "a window leaves its one-row steps: sweep hit (rows, last token, differing logits) {chosen:?}; first divergence (point, buffer, row) {first:?} for the {n}-row window over {inputs:?}; walks: window {:?}, steps {:?}",
        shape(&window_points),
        shape(&one_points[0])
    );
}

/// The token sequences the window sweeps feed: 16 ids each, so a window of up to 16 rows has its
/// own input at every row. The first eight of each are the one-to-eight sweep's.
const D1_WINDOW_SEQUENCES: [[u32; 16]; 4] = [
    [3, 1, 4, 1, 5, 2, 6, 9, 5, 3, 5, 8, 9, 7, 9, 3],
    [3, 1, 4, 1, 41, 2, 6, 9, 2, 6, 4, 3, 3, 8, 3, 2],
    [0; 16],
    [255, 128, 7, 63, 200, 1, 1, 1, 42, 0, 255, 17, 64, 9, 201, 3],
];

/// Windows of one to eight rows beside their one-row steps, on both ways a session runs a
/// window: the walked path a step takes before it opens the verify spec, and the device spec
/// path with the verify graphs a production session opens (a capture, then replays). Four
/// context positions, four token sequences, three runs each; every row's logits bit for bit,
/// and the carried state after a window beside the state after its steps. Runs under
/// `fifi-gpu-run`; skips without a device.
#[test]
fn d1_real_device_windows_of_one_to_eight_rows_keep_their_steps_bits() {
    d1_windows_beside_their_steps(8, "one_to_eight");
}

/// The same sweep over one to sixteen rows: the band the identity ledger left unclassified
/// (`doc/explanation/execution-identity-responsibilities.md`, R4), where a trunk pass takes the
/// mid-row kernels. Rows 1..=8 must keep their bits; for 9..=16 the test records, per window
/// size, how many windows leave the one-row steps' bits, the greatest logit difference and the
/// greedy flips, and judges nothing: it is `#[ignore]`d and run for its record. The fixture is
/// dense, so the routed grouped dispatch is not on this path; the routed-expert model's harness
/// covers that one. Runs under `fifi-gpu-run`; skips without a device.
#[test]
#[ignore = "records where rows 9..=16 leave the one-row steps' bits; run with --ignored"]
fn d1_real_device_windows_of_nine_to_sixteen_rows_record_where_they_leave_their_steps_bits() {
    d1_windows_beside_their_steps(16, "one_to_sixteen");
}

/// Rows a window of this size is held to the one-row steps' bits; above, the sweep records.
const D1_BIT_IDENTICAL_ROWS: usize = 8;

fn d1_windows_beside_their_steps(max_rows: usize, label: &str) {
    use crate::family::speculate::taps::{
        FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec,
    };

    if !device_present(label) {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let rows = SYNTH_CEILING_ROWS;

    fn differing(a: &[f32], b: &[f32]) -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
            + a.len().abs_diff(b.len())
    }
    fn argmax(row: &[f32]) -> usize {
        row.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(best, top), (i, &v)| {
                if v > top { (i, v) } else { (best, top) }
            })
            .0
    }
    let sequences = D1_WINDOW_SEQUENCES;
    for with_spec in [false, true] {
        // Per window size: (windows run, windows that left the bits, greatest logit difference,
        // rows whose greedy pick differs, first runs whose carried state differs).
        let mut per_n: std::collections::BTreeMap<usize, (usize, usize, f32, usize, usize)> =
            Default::default();
        let mut step = LoopStep::open_model_with_kv(
            f.ctx.clone(),
            &f.loaded,
            &f.model,
            f.routing,
            rows,
            false,
        )
        .expect("open LoopStep");
        let visits = step.visit_count();
        if with_spec {
            step.enable_verify_spec(max_rows - 1).expect("verify spec");
        }
        let taps = FeatureTapBuffer::new(
            TargetTapSpec::new(
                vec![0, 1, 2, 3, FINAL_NORM_TAP_SENTINEL],
                SYNTH_HIDDEN,
                visits,
            )
            .expect("tap spec"),
        );
        let backend = TappedSpecBackend::over(step, taps, FixtureEmbedding(f));
        let mut subject = D1OnStep::new(StepWindowModel::over(backend), SYNTH_VOCAB);
        let prompt: Vec<u32> = (0..36u32)
            .map(|i| (i * 13 + 7) % SYNTH_VOCAB as u32)
            .collect();
        subject.feed_rows(&prompt).expect("prefill");
        // Context positions: after the prompt, then past a few block and ring boundaries.
        let mut bases: Vec<(usize, Kept)> = Vec::new();
        for target in [subject.fed(), 64, 128, 200] {
            while subject.fed() < target {
                let token = (subject.fed() * 7 + 3) % SYNTH_VOCAB;
                subject.feed(token as u32).expect("feed");
            }
            bases.push((subject.fed(), subject.snapshot().expect("snapshot")));
        }
        let path = if with_spec { "verify-spec" } else { "walked" };
        let mut bad: Vec<String> = Vec::new();
        let mut windows = 0usize;
        let mut dispatch_notes = std::collections::BTreeSet::new();
        for (pos, kept) in &bases {
            for n in 1..=max_rows {
                for seq in &sequences {
                    subject.restore(kept).expect("restore");
                    let mut reference = Vec::with_capacity(n);
                    for &t in &seq[..n] {
                        reference.push(subject.logits(t).expect("one-row step"));
                    }
                    let after_steps =
                        carried_snapshot(&f.ctx, subject.model.backend().test_step(), rows);
                    let mut dispatches = std::collections::BTreeSet::new();
                    for repeat in 0..3 {
                        subject.restore(kept).expect("restore");
                        crate::family::step::moe::take_dispatch_notes();
                        subject.run_window(&seq[..n]).expect("window");
                        // TODO(bw4-1): a copy of the harness's mapping in window_parity::arm_replaying.
                        dispatches.extend(
                            crate::family::step::moe::take_dispatch_notes()
                                .into_iter()
                                .map(|note| {
                                    (
                                        note.rows,
                                        note.gate_up_grouped,
                                        note.down_grouped,
                                        note.reason.as_str(),
                                    )
                                }),
                        );
                        windows += 1;
                        dispatch_notes.extend(dispatches.iter().copied());
                        let entry = per_n.entry(n).or_default();
                        entry.0 += 1;
                        let mut left_the_bits = false;
                        for (row, (got, want)) in subject
                            .window_rows()
                            .expect("window rows")
                            .iter()
                            .zip(&reference)
                            .enumerate()
                        {
                            let differing = differing(got, want);
                            if argmax(got) != argmax(want) {
                                entry.3 += 1;
                            }
                            if differing != 0 {
                                left_the_bits = true;
                                entry.2 = entry.2.max(
                                    got.iter()
                                        .zip(want)
                                        .map(|(x, y)| (x - y).abs())
                                        .fold(0.0, f32::max),
                                );
                                if n <= D1_BIT_IDENTICAL_ROWS {
                                    bad.push(format!(
                                        "{path}: pos {pos} n {n} first token {} repeat {repeat} row {row}: {differing} logits differ",
                                        seq[0]
                                    ));
                                }
                            }
                        }
                        if left_the_bits {
                            entry.1 += 1;
                        }
                        if repeat == 0 {
                            let after_window =
                                carried_snapshot(&f.ctx, subject.model.backend().test_step(), rows);
                            // The trunk's residual staging row is scratch: after a window it
                            // holds the first row's, after steps the last step's. Everything a
                            // later row reads is compared.
                            let mut carried_differs = false;
                            for ((name, x), (_, y)) in after_steps.iter().zip(&after_window) {
                                if name == "Hidden" {
                                    continue;
                                }
                                let differing = differing(x, y);
                                if differing != 0 {
                                    carried_differs = true;
                                    if n <= D1_BIT_IDENTICAL_ROWS {
                                        bad.push(format!(
                                            "{path}: pos {pos} n {n} first token {}: carried {name}: {differing} values differ after the window",
                                            seq[0]
                                        ));
                                    }
                                }
                            }
                            if carried_differs {
                                entry.4 += 1;
                            }
                        }
                    }
                    subject.restore(kept).expect("restore");
                    if !dispatches.is_empty() {
                        eprintln!(
                            "D1 dispatch ({label}/{path}): n {n} first token {}: {:?}",
                            seq[0], dispatches
                        );
                    }
                }
            }
        }
        let (captures, replays) = crate::family::step::spec_host::take_verify_graph_counts();
        eprintln!(
            "D1 windows ({label}/{path}): {windows} windows over {} positions; graph captures {captures}, replays {replays}; {} differences in rows 1..={D1_BIT_IDENTICAL_ROWS}",
            bases.len(),
            bad.len()
        );
        for line in bad.iter().take(40) {
            eprintln!("D1 windows ({label}/{path}): {line}");
        }
        // Printed also when empty: the record then shows the path took no routed dispatch.
        eprintln!(
            "D1 dispatch ({label}/{path}): {} distinct routed dispatches over all windows {:?}",
            dispatch_notes.len(),
            dispatch_notes
        );
        for (n, (run, left, max_abs, flips, carried)) in &per_n {
            eprintln!(
                "D1 windows ({label}/{path}): n {n}: {left}/{run} windows leave the bits, max |dlogit| {max_abs:.3e}, greedy flips on {flips} rows, carried state differs after {carried} first runs"
            );
        }
        assert!(
            windows > 0,
            "the sweep ran no window on the {label}/{path} path"
        );
        assert!(
            bad.is_empty(),
            "{} differences in rows 1..={D1_BIT_IDENTICAL_ROWS} on the {label}/{path} path; the first are printed above",
            bad.len()
        );
    }
}

/// Phase C Slice 2 real-checkpoint served qualification on `Qwen3.6-35B-A3B-Q4_K_M.gguf`:
/// verifies exact packed physical `State` allocation vs `StepStateLayout`, full-vocabulary
/// teacher-forced KL/NLL/top-1 vs `F16` on non-holdout dev source (`executor.rs`), session
/// continuation / `keep`+`put_back` prefix reuse / `grow_part` / CUDA graph replay, and
/// populated 32K served prefill + decode throughput, TTFT, ITL, peak VRAM, and power/energy.
#[test]
#[ignore = "real 20 GiB Qwen3.6-35B-A3B checkpoint"]
fn phase_c_s2_qwen36_served_packed_kv_qualification() {
    use crate::family::kv_format::{KvPlanePair, KvTransformMeta};
    use crate::tokenizer::gguf::bundle_from_gguf;
    use std::time::Instant;

    if !device_present("phase_c_s2_qwen36_served_packed_kv_qualification") {
        return;
    }
    let Ok(target_path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF to a Qwen3.6 GGUF checkpoint");
        return;
    };
    if !std::path::Path::new(&target_path).exists() {
        eprintln!("skip: {target_path} not present");
        return;
    }

    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open qwen36 gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let bundle = bundle_from_gguf(std::path::Path::new(&target_path)).expect("gguf tokenizer");
    let tok = bundle.tokenizer();
    let vocab = model.shape.vocab;

    let src_text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/family/executor.rs"
    ))
    .expect("read executor.rs");
    let base_ids = tok.encode(&src_text).expect("encode executor.rs");
    let mut long_ids = Vec::with_capacity(262_400);
    while long_ids.len() < 262_400 {
        long_ids.extend_from_slice(&base_ids);
    }

    let prompt_tokens = 1024usize;
    let score_tokens = 64usize;
    let qual_rows = prompt_tokens + score_tokens + 64;
    let prefix = &base_ids[..prompt_tokens];
    let eval_stream = &base_ids[prompt_tokens..prompt_tokens + score_tokens + 1];

    let formats: &[(&str, KvPlanePair, KvTransformMeta)] = &[
        ("f16_ref", KvPlanePair::F16, KvTransformMeta::NONE),
        (
            "int8_g32_dh",
            KvPlanePair::INT8_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "int4_g32_dh_s4",
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
        (
            "int4_g64_dh_s4",
            KvPlanePair::INT4_SYM_G64,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
        (
            "int6_g32_dh",
            KvPlanePair::INT6_SYM_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "k8v4_sym_dh",
            KvPlanePair::K8V4_SYM_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "int5_g32_dh",
            KvPlanePair::INT5_SYM_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
    ];

    let log_softmax_f64 = |row: &[f32]| -> Vec<f64> {
        let max_v = row
            .iter()
            .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
        let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();
        row.iter().map(|&v| f64::from(v) - lse).collect()
    };

    let kv_state_bytes = |step: &LoopStep<'_>| -> u64 {
        let st = step.state_for_test();
        let mut total = 0u64;
        for slot in 0..st.attention_slots() {
            total += st.key_buffer(slot).unwrap().bytes() as u64;
            if let Some(vb) = st.value_buffer(slot).unwrap() {
                total += vb.bytes() as u64;
            }
        }
        total
    };

    let mut ref_logits: Option<Vec<Vec<f32>>> = None;
    let mut q8_kv_bytes_qual = 0u64;
    for &(label, pair, tx) in formats {
        let step = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            qual_rows,
            pair,
            tx,
        )
        .unwrap_or_else(|e| panic!("open {label}: {e:?}"));
        let actual_kv_b = kv_state_bytes(&step);
        let planned_kv_b = step
            .state_layout_for(qual_rows)
            .unwrap()
            .attention()
            .iter()
            .map(|v| (v.k_plane_bytes + v.v_plane_bytes) as u64)
            .sum::<u64>();
        assert_eq!(
            actual_kv_b, planned_kv_b,
            "{label}: actual State KV bytes {actual_kv_b} != planned StepStateLayout {planned_kv_b}"
        );
        if label == "int8_g32_dh" {
            q8_kv_bytes_qual = actual_kv_b;
        }
        let mut card = CardStep::new(step, &gguf, &model).expect("card step");
        card.reset().expect("reset");
        card.feed_rows(prefix).expect("prefill prefix");
        let mut out = Vec::with_capacity(score_tokens);
        for &tok_id in &eval_stream[..score_tokens] {
            let logits = card.logits(tok_id).expect("logits");
            assert!(
                logits.iter().take(vocab).all(|v| v.is_finite()),
                "{label}: non-finite logits"
            );
            out.push(logits[..vocab].to_vec());
        }
        if let Some(ref f16_l) = ref_logits {
            let mut sum_kl = 0.0f64;
            let mut max_kl = 0.0f64;
            let mut sum_nll_ref = 0.0f64;
            let mut sum_nll_cur = 0.0f64;
            let mut top1_ok = 0usize;
            for i in 0..score_tokens {
                let target = eval_stream[i + 1] as usize;
                let lp_ref = log_softmax_f64(&f16_l[i]);
                let lp_cur = log_softmax_f64(&out[i]);
                let mut kl = 0.0f64;
                for v in 0..vocab {
                    kl += lp_ref[v].exp() * (lp_ref[v] - lp_cur[v]);
                }
                sum_kl += kl;
                max_kl = max_kl.max(kl);
                sum_nll_ref -= lp_ref[target];
                sum_nll_cur -= lp_cur[target];
                if argmax(&f16_l[i]) == argmax(&out[i]) {
                    top1_ok += 1;
                }
            }
            let mean_kl = sum_kl / (score_tokens as f64);
            let dnll = (sum_nll_cur - sum_nll_ref) / (score_tokens as f64);
            let vs_q8 = if q8_kv_bytes_qual > 0 {
                (actual_kv_b as f64 / q8_kv_bytes_qual as f64 - 1.0) * 100.0
            } else {
                0.0
            };
            println!(
                "[phase_c_s2_q36_qual p={prompt_tokens} s={score_tokens}] {label:15} | kv={:.2} MiB ({vs_q8:+.1}% vs Q8) | mean_kl={mean_kl:.6} max_kl={max_kl:.6} dnll={dnll:+.6} top1={top1_ok}/{score_tokens}",
                actual_kv_b as f64 / (1024.0 * 1024.0),
            );
        } else {
            println!(
                "[phase_c_s2_q36_qual p={prompt_tokens} s={score_tokens}] {label:15} | kv={:.2} MiB (exact F16 reference)",
                actual_kv_b as f64 / (1024.0 * 1024.0),
            );
            ref_logits = Some(out);
        }
    }

    // Lifecycle check on packed Int4G32+DH+sink4: keep/put_back prefix reuse, reset, grow_part,
    // and CUDA graph replay (second decode step reuses recorded graph).
    {
        let step = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            256,
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        )
        .expect("open packed lifecycle");
        let mut part = step.new_part(128).expect("new_part");
        let p_toks = &base_ids[..64];
        let mut card = CardStep::new(step, &gguf, &model).expect("card");
        card.reset().expect("reset");
        card.feed_rows(p_toks).expect("feed");
        let kept = card.keep().expect("keep");
        let l1 = card.logits(base_ids[64]).expect("decode1")[..vocab].to_vec();
        let l2 = card.logits(base_ids[65]).expect("decode2")[..vocab].to_vec();
        card.reset().expect("reset2");
        card.put_back(&kept).expect("put_back");
        let l1_r = card.logits(base_ids[64]).expect("decode1_restored")[..vocab].to_vec();
        let l2_r = card.logits(base_ids[65]).expect("decode2_restored")[..vocab].to_vec();
        assert_eq!(
            max_abs_diff(&l1, &l1_r),
            0.0,
            "keep/put_back step1 mismatch"
        );
        assert_eq!(
            max_abs_diff(&l2, &l2_r),
            0.0,
            "keep/put_back step2 mismatch"
        );
        // Verify on-device greedy step captures and replays a CUDA graph on packed Int4G32+DH+sink4
        // (step 0 records first_top2_margin, step 1 captures CUDA graph, step 2 replays it).
        let mut greedy = crate::family::sampler::Sampler::greedy();
        let g0 = card
            .next_token(base_ids[66], &mut greedy, vocab)
            .expect("margin step");
        let g1 = card
            .next_token(g0, &mut greedy, vocab)
            .expect("graph capture step");
        let _g2 = card
            .next_token(g1, &mut greedy, vocab)
            .expect("graph replay step");
        assert!(
            card.token_step_replayed(),
            "packed Int4G32+DH+sink4 must replay CUDA graph on consecutive decode steps"
        );
        let bg_before = part.state_backing_generation_for_test();
        card.loop_step_mut()
            .grow_part(&mut part, 256)
            .expect("grow_part packed");
        assert_eq!(part.cells(), 256);
        let bg_after = part.state_backing_generation_for_test();
        assert!(
            bg_after > bg_before,
            "R2c grow_part must bump backing_generation ({bg_before} -> {bg_after})"
        );
        // Verify R2c packed snapshot export/import (including FP16 sink sidecars) is bit-exact.
        // Restore to `p_toks.len()` first so DeltaNet recurrent state matches `p_toks.len()`.
        card.reset().expect("reset before snapshot export");
        card.put_back(&kept)
            .expect("put_back before snapshot export");
        let snap = card
            .loop_step_mut()
            .export_snapshot(p_toks.len())
            .expect("export packed snapshot");
        card.reset().expect("reset before snapshot import");
        card.loop_step_mut()
            .import_snapshot(&snap, Some(p_toks))
            .expect("import packed snapshot");
        let embd_snap = GgufMatrix::new(
            gguf.header(),
            "token_embd.weight",
            vocab,
            model.shape.hidden,
        )
        .expect("embedding tensor");
        let mut proj_snap = GgufProjector::new(Arc::clone(&gguf));
        let emb64 = proj_snap.rows(&embd_snap, &[base_ids[64]]).expect("emb64");
        card.loop_step_mut()
            .decode(&emb64, p_toks.len())
            .expect("decode1_snap");
        let l1_snap = drain_row(&ctx, card.loop_step_mut())[..vocab].to_vec();
        assert_eq!(
            max_abs_diff(&l1, &l1_snap),
            0.0,
            "packed snapshot export/import mismatch"
        );
        println!(
            "[phase_c_s3_q36_lifecycle] int4_g32_dh_s4 keep/put_back=EXACT(0.0) snapshot_rt=EXACT(0.0) graph_replay=PASS grow_part(128->256)=PASS backing_gen={bg_before}->{bg_after}"
        );
    }

    // Packed Pooled `SlotTable` batched multi-sequence decode verification (`step_parts_drawn` vs
    // serial single-sequence greedy oracle, concurrent grow_part, cancellation/drop, continuation).
    {
        let mut step_bat = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            256,
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        )
        .expect("open packed pooled batched");
        assert!(
            step_bat.can_batch_window(),
            "packed Int4G32+DH+sink4 must enable PooledSessions SlotTable batched windows"
        );
        let mut step_ser = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            256,
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        )
        .expect("open packed pooled serial");
        let embd = GgufMatrix::new(
            gguf.header(),
            "token_embd.weight",
            vocab,
            model.shape.hidden,
        )
        .expect("embedding tensor");
        let mut proj_host = GgufProjector::new(Arc::clone(&gguf));
        let lens = [32usize, 64usize, 96usize];
        let mut parts_b: Vec<_> = (0..3)
            .map(|_| step_bat.new_part(128).expect("new_part bat"))
            .collect();
        let mut parts_s: Vec<_> = (0..3)
            .map(|_| step_ser.new_part(128).expect("new_part ser"))
            .collect();
        for (i, &len) in lens.iter().enumerate() {
            let rows = proj_host.rows(&embd, &base_ids[..len]).expect("embed");
            step_bat.swap_part(&mut parts_b[i]);
            step_bat.reset().expect("reset bat");
            step_bat.prefill(&rows, 0).expect("prefill bat");
            step_bat.swap_part(&mut parts_b[i]);
            parts_b[i].fed = len;

            step_ser.swap_part(&mut parts_s[i]);
            step_ser.reset().expect("reset ser");
            step_ser.prefill(&rows, 0).expect("prefill ser");
            step_ser.swap_part(&mut parts_s[i]);
            parts_s[i].fed = len;
        }
        // Grow sequence 2 mid-flight before batched stepping.
        step_bat
            .grow_part(&mut parts_b[2], 256)
            .expect("grow bat[2]");
        step_ser
            .grow_part(&mut parts_s[2], 256)
            .expect("grow ser[2]");

        let greedy = crate::family::sampler::Sampler::greedy();
        let mut cur = [base_ids[32], base_ids[64], base_ids[96]];
        for step_idx in 0..4usize {
            let [p0, p1, p2] = &mut parts_b[..] else {
                unreachable!()
            };
            let drawn_b = step_bat
                .step_parts_drawn(
                    &mut [p0, p1, p2],
                    &cur,
                    &[&greedy, &greedy, &greedy],
                    vocab,
                    |toks| proj_host.rows(&embd, toks),
                )
                .expect("packed step_parts_drawn");
            let mut drawn_s = Vec::with_capacity(3);
            for i in 0..3 {
                let emb = proj_host.rows(&embd, &[cur[i]]).expect("embed 1");
                let pos = parts_s[i].fed;
                step_ser.swap_part(&mut parts_s[i]);
                step_ser.decode(&emb, pos).expect("serial decode");
                let logits = drain_row(&ctx, &step_ser);
                step_ser.swap_part(&mut parts_s[i]);
                parts_s[i].fed = pos + 1;
                drawn_s.push(argmax(&logits[..vocab]));
            }
            assert_eq!(
                drawn_b, drawn_s,
                "packed SlotTable batched vs serial mismatch at step {step_idx}"
            );
            cur.copy_from_slice(&drawn_b);
        }
        // Cancel/drop middle sequence (parts_b[1]) and continue remaining 2 sequences cleanly.
        parts_b.remove(1);
        let [p0, p2] = &mut parts_b[..] else {
            unreachable!()
        };
        let drawn_after_cancel = step_bat
            .step_parts_drawn(
                &mut [p0, p2],
                &[cur[0], cur[2]],
                &[&greedy, &greedy],
                vocab,
                |toks| proj_host.rows(&embd, toks),
            )
            .expect("packed step_parts_drawn after cancel");
        assert_eq!(drawn_after_cancel.len(), 2);
        println!(
            "[phase_c_s3_q36_pooled] int4_g32_dh_s4 slot_table_batched_vs_serial=EXACT(3x4 steps) grow+cancel+continue=PASS"
        );
    }

    let sample_power_w = || -> Option<f64> {
        let out = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=power.draw", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        let s = String::from_utf8(out.stdout).ok()?;
        s.lines().next()?.trim().parse::<f64>().ok()
    };

    // Populated 32K, 64K, and 128K served prefill + decode throughput, TTFT, ITL, actual physical
    // KV MiB, VRAM peak, and full-workload NVML power/energy (counterbalanced Q8 fwd + rev at 32K).
    let bench_decode = 64usize;
    let run_populated = |cap: usize,
                         prompt: usize,
                         label: &str,
                         pair: KvPlanePair,
                         tx: KvTransformMeta,
                         q8_kv_ref: u64|
     -> u64 {
        let step = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            cap,
            pair,
            tx,
        )
        .unwrap_or_else(|e| panic!("open {cap} {label}: {e:?}"));
        let actual_kv_b = kv_state_bytes(&step);
        let info_alloc = ctx.memory_info().expect("memory_info");
        let vram_used_mib = (info_alloc.total - info_alloc.free) as f64 / (1024.0 * 1024.0);
        let mut card = CardStep::new(step, &gguf, &model).expect("card");
        card.reset().expect("reset");

        let mut greedy = crate::family::sampler::Sampler::greedy();
        let p_w0 = sample_power_w();
        let t_prefill0 = Instant::now();
        card.feed_rows(&long_ids[..prompt]).expect("prefill");
        let mut cur_tok = card
            .next_token(long_ids[prompt], &mut greedy, vocab)
            .expect("ttft tok");
        let ttft_ms = t_prefill0.elapsed().as_secs_f64() * 1000.0;
        let p_w1 = sample_power_w();
        let prefill_tok_s = (prompt as f64) / (ttft_ms * 1e-3);

        for _ in 0..2 {
            cur_tok = card
                .next_token(cur_tok, &mut greedy, vocab)
                .expect("warmup decode");
        }
        let replayed = card.token_step_replayed();
        let d_w0 = sample_power_w();
        let t_dec0 = Instant::now();
        for _ in 0..bench_decode {
            cur_tok = card
                .next_token(cur_tok, &mut greedy, vocab)
                .expect("decode");
        }
        let dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let d_w1 = sample_power_w();
        let dec_tok_s = (bench_decode as f64) / (dec_ms * 1e-3);
        let itl_ms = dec_ms / (bench_decode as f64);
        let vs_q8 = if q8_kv_ref > 0 {
            (actual_kv_b as f64 / q8_kv_ref as f64 - 1.0) * 100.0
        } else {
            0.0
        };
        let pf_energy = match (p_w0, p_w1) {
            (Some(a), Some(b)) => format!(
                "{:.2} mJ/tok ({:.0}W)",
                ((a + b) * 0.5) * ttft_ms / (prompt as f64),
                (a + b) * 0.5
            ),
            _ => "n/a".to_owned(),
        };
        let dec_energy = match (d_w0, d_w1) {
            (Some(a), Some(b)) => format!(
                "{:.1} mJ/tok ({:.0}W)",
                ((a + b) * 0.5) * dec_ms / (bench_decode as f64),
                (a + b) * 0.5
            ),
            _ => "n/a".to_owned(),
        };
        println!(
            "[phase_c_s3_q36_pop T={cap:6}] {label:16} | kv={:.1} MiB ({vs_q8:+.1}% vs Q8) | vram={vram_used_mib:.0} MiB | prefill={prefill_tok_s:.1} tok/s (TTFT={ttft_ms:.1} ms, E={pf_energy}) | decode={dec_tok_s:.2} tok/s (ITL={itl_ms:.2} ms, graph={replayed}, E={dec_energy})",
            actual_kv_b as f64 / (1024.0 * 1024.0),
        );
        actual_kv_b
    };

    // 32K full portfolio + counterbalanced rev Int8G32 reference
    let q8_kv_32k = run_populated(
        32_768,
        32_700,
        "int8_g32_dh_fwd",
        KvPlanePair::INT8_G32,
        KvTransformMeta::FWHT_Q8_D256,
        0,
    );
    for &(label, pair, tx) in &[
        (
            "int4_g32_dh_s4",
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
        (
            "int4_g64_dh_s4",
            KvPlanePair::INT4_SYM_G64,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
        (
            "k8v4_sym_dh",
            KvPlanePair::K8V4_SYM_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "int6_g32_dh",
            KvPlanePair::INT6_SYM_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "int5_g32_dh",
            KvPlanePair::INT5_SYM_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "int8_g32_dh_rev",
            KvPlanePair::INT8_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
    ] {
        let _ = run_populated(32_768, 32_700, label, pair, tx, q8_kv_32k);
    }

    // 64K and 128K populated matched Int8G32 vs packed Int4G32 & Int4G64
    for &(cap, prompt) in &[(65_536usize, 65_468usize), (131_072usize, 131_004usize)] {
        let q8_kv = run_populated(
            cap,
            prompt,
            "int8_g32_dh",
            KvPlanePair::INT8_G32,
            KvTransformMeta::FWHT_Q8_D256,
            0,
        );
        let _ = run_populated(
            cap,
            prompt,
            "int4_g32_dh_s4",
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
            q8_kv,
        );
        let _ = run_populated(
            cap,
            prompt,
            "int4_g64_dh_s4",
            KvPlanePair::INT4_SYM_G64,
            KvTransformMeta::FWHT_D256_SINK4_F16,
            q8_kv,
        );
    }

    // 256K physical admission comparison (admitted capacity vs populated execution)
    for &(label, pair, tx) in &[
        (
            "int8_g32_dh",
            KvPlanePair::INT8_G32,
            KvTransformMeta::FWHT_Q8_D256,
        ),
        (
            "int4_g32_dh_s4",
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
        (
            "int4_g64_dh_s4",
            KvPlanePair::INT4_SYM_G64,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
    ] {
        match LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            262_144,
            pair,
            tx,
        ) {
            Ok(step) => {
                let kv_mib = kv_state_bytes(&step) as f64 / (1024.0 * 1024.0);
                let info = ctx.memory_info().expect("memory_info");
                let used_mib = (info.total - info.free) as f64 / (1024.0 * 1024.0);
                println!(
                    "[phase_c_s3_q36_admit] {label:16} cap=262144 | ADMITTED | kv={kv_mib:.1} MiB | vram={used_mib:.0} MiB"
                );
            }
            Err(e) => {
                println!("[phase_c_s3_q36_admit] {label:16} cap=262144 | REFUSED ({e:?})");
            }
        }
    }
}

/// Phase C Slice 3+ complete long-context evidence & production headroom reconciliation on live
/// `Qwen3.6-35B-A3B-Q4_K_M.gguf` (RTX 3090):
/// 1. Reconciles the 1,536 MiB host-coordinator VRAM headroom and `DEVICE.load_headroom` (1,024 MiB)
///    using authoritative `ResourceLedger::discrete_with_device_snapshot`, proving that 256K `Int8G32`
///    is refused under production headroom while 256K `Int4G32+DH+sink4` and `Int4G64+DH+sink4` are
///    admitted with explicit reservations and clean rollback on drop.
/// 2. Verifies concurrent 2x128K `ResourceLedger` admission and tenant/format isolation across
///    `LoopPrefixPath` and `CausalNamespaceSpec`.
/// 3. Executes fully populated 256K (`T = 262,144`, prompt `262,076` + 64 decode tokens) on safely
///    admitted `Int4G32+DH+sink4` and `Int4G64+DH+sink4`, measuring TTFT, prefill/decode throughput,
///    ITL, CUDA graph replay, peak VRAM, remaining free headroom, and full-workload NVML energy.
#[test]
#[ignore = "requires local Qwen3.6-35B-A3B GGUF; 256K populated execution + production admission"]
fn phase_c_s3_qwen36_populated_256k_and_production_admission() {
    use crate::family::kv_format::{
        DEFAULT_PLANE_ALIGN, KvBlockReprDesc, KvPlanePair, KvRowShape, KvTransformMeta,
    };
    use crate::family::mem::DEVICE;
    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };
    use crate::family::step::chunk_identity::{CausalChunkNamespace, CausalNamespaceSpec};
    use crate::family::step::loop_step::step::LoopStep;
    use std::time::Instant;

    if !device_present("phase_c_s3_qwen36_populated_256k_and_production_admission") {
        return;
    }
    let Ok(target_path) = std::env::var("LINEAGE_STEP_GGUF") else {
        eprintln!("skipped: set LINEAGE_STEP_GGUF to a Qwen3.6 GGUF checkpoint");
        return;
    };
    if !std::path::Path::new(&target_path).exists() {
        eprintln!("skip: {target_path} not present");
        return;
    }

    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open qwen36 gguf"),
    );
    let (model, routing) = crate::family::qwen::recipe::model_of(&gguf).expect("model_of");
    let loaded =
        crate::family::step::loop_step::serve::load_model(&ctx, &gguf, &model).expect("load_model");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let vocab = model.shape.vocab;
    let base_info = ctx.memory_info().expect("base memory_info");
    let base_used_mib = (base_info.total - base_info.free) as f64 / (1024.0 * 1024.0);
    let base_free_mib = base_info.free as f64 / (1024.0 * 1024.0);
    println!(
        "[phase_c_s3_256k_base] total={:.0} MiB used={base_used_mib:.0} MiB free={base_free_mib:.0} MiB",
        base_info.total as f64 / (1024.0 * 1024.0),
    );

    // 1. Authoritative ResourceLedger production admission under BOTH 1,536 MiB host headroom and
    //    DEVICE.load_headroom (1,024 MiB) + concurrent 2x128K admission comparison.
    const HOST_HEADROOM_BYTES: u64 = 1536 * 1024 * 1024;
    let base_used_bytes = (base_info.total - base_info.free) as u64;
    let host_ledger = Arc::new(ResourceLedger::discrete(base_info.total as u64, 0));
    host_ledger.set_domain_overhead(
        PhysicalMemoryDomain::DiscreteDevice,
        HOST_HEADROOM_BYTES,
        base_used_bytes,
    );
    let load_ledger = Arc::new(ResourceLedger::discrete(base_info.total as u64, 0));
    load_ledger.set_domain_overhead(
        PhysicalMemoryDomain::DiscreteDevice,
        DEVICE.load_headroom,
        base_used_bytes,
    );

    let plan_kv_bytes = |cap: usize, pair: KvPlanePair, tx: KvTransformMeta| -> u64 {
        let probe = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            128,
            pair,
            tx,
        )
        .expect("probe open");
        probe
            .state_layout_for(cap)
            .expect("layout")
            .standalone_bytes()
            .expect("standalone_bytes")
    };

    let kv256_q8 = plan_kv_bytes(
        262_144,
        KvPlanePair::INT8_G32,
        KvTransformMeta::FWHT_Q8_D256,
    );
    let kv256_q4_32 = plan_kv_bytes(
        262_144,
        KvPlanePair::INT4_SYM_G32,
        KvTransformMeta::FWHT_D256_SINK4_F16,
    );
    let kv256_q4_64 = plan_kv_bytes(
        262_144,
        KvPlanePair::INT4_SYM_G64,
        KvTransformMeta::FWHT_D256_SINK4_F16,
    );
    let kv128_q8 = plan_kv_bytes(
        131_072,
        KvPlanePair::INT8_G32,
        KvTransformMeta::FWHT_Q8_D256,
    );
    let kv128_q4_32 = plan_kv_bytes(
        131_072,
        KvPlanePair::INT4_SYM_G32,
        KvTransformMeta::FWHT_D256_SINK4_F16,
    );

    let owner = host_ledger.register_owner(ResourceOwnerKind::PagedKv, "kvq-256k-host");
    let owner_load = load_ledger.register_owner(ResourceOwnerKind::PagedKv, "kvq-256k-load");
    let q8_host_res = host_ledger.try_reserve(
        owner,
        PhysicalMemoryDomain::DiscreteDevice,
        ResourceCategory::GlobalKv,
        kv256_q8,
    );
    let q8_load_res = load_ledger.try_reserve(
        owner_load,
        PhysicalMemoryDomain::DiscreteDevice,
        ResourceCategory::GlobalKv,
        kv256_q8,
    );
    println!(
        "[phase_c_s3_256k_ledger] int8_g32_dh   256K ({:.1} MiB) | host_1536_admit={} (headroom={:.1} MiB) | load_1024_admit={} (headroom={:.1} MiB)",
        kv256_q8 as f64 / (1024.0 * 1024.0),
        q8_host_res.is_ok(),
        host_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice) as f64
            / (1024.0 * 1024.0),
        q8_load_res.is_ok(),
        load_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice) as f64
            / (1024.0 * 1024.0),
    );
    // On a 24 GiB card with Qwen3.6 resident (~21.0 GiB), 256K Int8G32 (2,720 MiB) exceeds the
    // 1,536 MiB host-coordinator headroom policy and must be refused rather than leaving 861 MiB.
    assert!(
        q8_host_res.is_err(),
        "256K Int8G32 must be refused under 1,536 MiB host headroom policy"
    );
    assert!(
        q8_load_res.is_err(),
        "256K Int8G32 must be refused under 1,024 MiB DEVICE.load_headroom policy"
    );

    for (label, bytes) in [
        ("int4_g32_dh_s4", kv256_q4_32),
        ("int4_g64_dh_s4", kv256_q4_64),
    ] {
        let r_host = host_ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                bytes,
            )
            .unwrap_or_else(|e| {
                panic!("{label} 256K must be admitted under 1,536 MiB headroom: {e:?}")
            });
        let rem_host = host_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice) as f64
            / (1024.0 * 1024.0);
        drop(r_host);
        let r_load = load_ledger
            .try_reserve(
                owner_load,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                bytes,
            )
            .unwrap_or_else(|e| {
                panic!("{label} 256K must be admitted under 1,024 MiB headroom: {e:?}")
            });
        let rem_load = load_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice) as f64
            / (1024.0 * 1024.0);
        drop(r_load);
        println!(
            "[phase_c_s3_256k_ledger] {label:14} 256K ({:.1} MiB) | host_1536_admit=true (rem={rem_host:.1} MiB) | load_1024_admit=true (rem={rem_load:.1} MiB)",
            bytes as f64 / (1024.0 * 1024.0),
        );
    }

    // Concurrent 2x128K ResourceLedger admission under 1,536 MiB host headroom:
    // 2x128K Int4G32 (1,440 MiB total) admits both sessions simultaneously, whereas 2x128K Int8G32
    // (2,720 MiB total) refuses the second concurrent session cleanly without leaking the first.
    let o_q4_1 = host_ledger.register_owner(ResourceOwnerKind::PagedKv, "kvq-128k-q4-1");
    let o_q4_2 = host_ledger.register_owner(ResourceOwnerKind::PagedKv, "kvq-128k-q4-2");
    let o_q8_1 = host_ledger.register_owner(ResourceOwnerKind::PagedKv, "kvq-128k-q8-1");
    let o_q8_2 = host_ledger.register_owner(ResourceOwnerKind::PagedKv, "kvq-128k-q8-2");
    let s1_q4 = host_ledger
        .try_reserve(
            o_q4_1,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            kv128_q4_32,
        )
        .expect("1st 128K Int4G32 session admitted");
    let s2_q4 = host_ledger
        .try_reserve(
            o_q4_2,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            kv128_q4_32,
        )
        .expect("2nd concurrent 128K Int4G32 session admitted");
    drop((s1_q4, s2_q4));
    let s1_q8 = host_ledger
        .try_reserve(
            o_q8_1,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            kv128_q8,
        )
        .expect("1st 128K Int8G32 session admitted");
    let s2_q8 = host_ledger.try_reserve(
        o_q8_2,
        PhysicalMemoryDomain::DiscreteDevice,
        ResourceCategory::GlobalKv,
        kv128_q8,
    );
    assert!(
        s2_q8.is_err(),
        "2nd concurrent 128K Int8G32 session must be refused under 1,536 MiB headroom"
    );
    drop(s1_q8);
    println!(
        "[phase_c_s3_256k_concurrent] 2x128K under 1536MiB headroom: int4_g32_dh_s4=ADMITTED(2/2) int8_g32_dh=REFUSED_2ND(1/2)"
    );

    // Tenant + format isolation verification (LoopPrefixPath + Contract B repr_digest + CausalChunkNamespace).
    let step_q4 = LoopStep::open_model_with_kv_pair(
        Rc::clone(&ctx),
        loaded,
        &model,
        routing,
        128,
        KvPlanePair::INT4_SYM_G32,
        KvTransformMeta::FWHT_D256_SINK4_F16,
    )
    .expect("open q4 isolation probe");
    let step_q6 = LoopStep::open_model_with_kv_pair(
        Rc::clone(&ctx),
        loaded,
        &model,
        routing,
        128,
        KvPlanePair::INT6_SYM_G32,
        KvTransformMeta::FWHT_Q8_D256,
    )
    .expect("open q6 isolation probe");
    assert_ne!(step_q4.prefix_path(), step_q6.prefix_path());
    let row_q36 = KvRowShape {
        heads_kv: 2,
        head_dim: 256,
    };
    let repr_q4 = KvBlockReprDesc::derive(
        KvPlanePair::INT4_SYM_G32,
        row_q36,
        10,
        128,
        DEFAULT_PLANE_ALIGN,
    )
    .expect("repr q4");
    let repr_q6 = KvBlockReprDesc::derive(
        KvPlanePair::INT6_SYM_G32,
        row_q36,
        10,
        128,
        DEFAULT_PLANE_ALIGN,
    )
    .expect("repr q6");
    let base_ns = CausalNamespaceSpec {
        model_digest: [0x11; 32],
        tokenizer_digest: [0x22; 32],
        adapter_digest: [0x33; 32],
        rope_and_layout_digest: repr_q4.repr_digest(),
        tenant_scope: [0u8; 32],
    };
    let ns_a_q4 = CausalChunkNamespace::from_spec(&base_ns.with_tenant_scope("tenant-alpha"));
    let ns_b_q4 = CausalChunkNamespace::from_spec(&base_ns.with_tenant_scope("tenant-beta"));
    let mut base_ns_q6 = base_ns;
    base_ns_q6.rope_and_layout_digest = repr_q6.repr_digest();
    let ns_a_q6 = CausalChunkNamespace::from_spec(&base_ns_q6.with_tenant_scope("tenant-alpha"));
    assert_ne!(ns_a_q4, ns_b_q4);
    assert_ne!(ns_a_q4, ns_a_q6);
    drop((step_q4, step_q6));
    println!(
        "[phase_c_s3_256k_isolation] prefix_path + Contract B repr_digest + tenant CausalChunkNamespace isolation=PASS"
    );

    // 2. Fully populated 256K execution (exact T = 262,144 populated positions:
    //    262,077 prefill + 1 TTFT + 2 warmup + 64 timed decode = 262,144) with explicit
    //    component-level runtime overhead accounting (LoopStep scratch + CardStep EmbedTable +
    //    prefill/graph pool) reconciled against ResourceLedger ExecutionWorkspace + GlobalKv.
    let sample_power_w = || -> Option<f64> {
        let out = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=power.draw", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        let s = String::from_utf8(out.stdout).ok()?;
        s.lines().next()?.trim().parse::<f64>().ok()
    };
    let tok_prompt = 262_077usize;
    let warmup_decode = 2usize;
    let bench_decode = 64usize;
    let total_populated = tok_prompt + 1 + warmup_decode + bench_decode;
    assert_eq!(
        total_populated, 262_144,
        "256K populated token accounting must equal 262,144 exactly"
    );
    let long_ids: Vec<u32> = (0..(tok_prompt + 8))
        .map(|i| 100 + ((i.wrapping_mul(2654435761) >> 16) as u32 % (vocab as u32 - 200)))
        .collect();
    let embed_table_bytes = gguf
        .header()
        .tensor("token_embd.weight")
        .filter(|t| crate::kernels::cuda::resident::embed::EmbedTable::gathers(t.ggml_type()))
        .map_or(0, |t| t.byte_len());
    let ws_owner = load_ledger.register_owner(ResourceOwnerKind::Engine, "kvq-256k-workspace");

    for &(label, pair, tx) in &[
        (
            "int4_g32_dh_s4",
            KvPlanePair::INT4_SYM_G32,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
        (
            "int4_g64_dh_s4",
            KvPlanePair::INT4_SYM_G64,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ),
    ] {
        let planned_kv = plan_kv_bytes(262_144, pair, tx);
        let pre_open_free = ctx.memory_info().expect("pre-open memory_info").free as u64;
        let step = LoopStep::open_model_with_kv_pair(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            262_144,
            pair,
            tx,
        )
        .unwrap_or_else(|e| panic!("open 256K {label}: {e:?}"));
        let actual_kv = step
            .state_layout_for(262_144)
            .expect("layout")
            .standalone_bytes()
            .expect("standalone");
        assert_eq!(actual_kv, planned_kv, "{label}: planned vs actual KV bytes");
        let post_step_free = ctx.memory_info().expect("post-step memory_info").free as u64;
        let step_scratch_bytes = pre_open_free
            .saturating_sub(post_step_free)
            .saturating_sub(actual_kv);
        let mut card = CardStep::new(step, &gguf, &model).expect("card");
        let post_card_free = ctx.memory_info().expect("post-card memory_info").free as u64;
        let card_embed_bytes = post_step_free.saturating_sub(post_card_free);
        // Reconcile pre-open ResourceLedger admission with BOTH GlobalKv and ExecutionWorkspace
        // (LoopStep scratch + GPU EmbedTable; graph-pool delta is measured post-decode below)
        // under DEVICE.load_headroom.
        let planned_runtime_oh = step_scratch_bytes.saturating_add(card_embed_bytes);
        let _ws_guard = load_ledger
            .try_reserve(
                ws_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExecutionWorkspace,
                planned_runtime_oh,
            )
            .unwrap_or_else(|e| panic!("admit {label} 256K workspace under load_headroom: {e:?}"));
        let _kv_guard = load_ledger
            .try_reserve(
                owner_load,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                actual_kv,
            )
            .unwrap_or_else(|e| panic!("admit {label} 256K KV under load_headroom: {e:?}"));
        let host_full_admit = host_ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                actual_kv.saturating_add(planned_runtime_oh),
            )
            .is_ok();
        card.reset().expect("reset");

        let mut greedy = crate::family::sampler::Sampler::greedy();
        let p_w0 = sample_power_w();
        let t_pf0 = Instant::now();
        card.feed_rows(&long_ids[..tok_prompt])
            .expect("prefill 256K");
        let mut cur_tok = card
            .next_token(long_ids[tok_prompt], &mut greedy, vocab)
            .expect("ttft tok 256K");
        let ttft_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
        let p_w1 = sample_power_w();
        let prefill_tok_s = ((tok_prompt + 1) as f64) / (ttft_ms * 1e-3);

        for _ in 0..warmup_decode {
            cur_tok = card
                .next_token(cur_tok, &mut greedy, vocab)
                .expect("warmup decode 256K");
        }
        let replayed = card.token_step_replayed();
        let d_w0 = sample_power_w();
        let t_dec0 = Instant::now();
        for _ in 0..bench_decode {
            cur_tok = card
                .next_token(cur_tok, &mut greedy, vocab)
                .expect("decode 256K");
        }
        let dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let d_w1 = sample_power_w();
        let info_peak = ctx.memory_info().expect("peak memory_info");
        let peak_used_mib = (info_peak.total - info_peak.free) as f64 / (1024.0 * 1024.0);
        let peak_free_mib = info_peak.free as f64 / (1024.0 * 1024.0);
        let dec_tok_s = (bench_decode as f64) / (dec_ms * 1e-3);
        let itl_ms = dec_ms / (bench_decode as f64);
        let pf_energy = match (p_w0, p_w1) {
            (Some(a), Some(b)) => format!(
                "{:.2} mJ/tok ({:.0}W)",
                ((a + b) * 0.5) * ttft_ms / ((tok_prompt + 1) as f64),
                (a + b) * 0.5
            ),
            _ => "n/a".to_owned(),
        };
        let dec_energy = match (d_w0, d_w1) {
            (Some(a), Some(b)) => format!(
                "{:.1} mJ/tok ({:.0}W)",
                ((a + b) * 0.5) * dec_ms / (bench_decode as f64),
                (a + b) * 0.5
            ),
            _ => "n/a".to_owned(),
        };
        let retained_prior_mib =
            (base_info.free as u64).saturating_sub(pre_open_free) as f64 / (1024.0 * 1024.0);
        let graph_pool_mib =
            post_card_free.saturating_sub(info_peak.free as u64) as f64 / (1024.0 * 1024.0);
        let runtime_overhead_mib =
            (base_free_mib - peak_free_mib) - (actual_kv as f64 / (1024.0 * 1024.0));
        println!(
            "[phase_c_s3_q36_pop T={total_populated} (pf={tok_prompt}+ttft=1+warm={warmup_decode}+dec={bench_decode})] {label:16} | kv={:.1} MiB | runtime_oh={runtime_overhead_mib:.0} MiB (retained={retained_prior_mib:.0} + step_scratch={:.0} + embed={:.0} [gguf={:.0}] + graph={graph_pool_mib:.0}) | host_1536_with_oh={host_full_admit} | vram={peak_used_mib:.0} MiB (free={peak_free_mib:.0} MiB vs load_headroom=1024 MiB, host_headroom=1536 MiB) | prefill={prefill_tok_s:.1} tok/s (TTFT={ttft_ms:.1} ms, E={pf_energy}) | decode={dec_tok_s:.2} tok/s (ITL={itl_ms:.2} ms, graph={replayed}, E={dec_energy})",
            actual_kv as f64 / (1024.0 * 1024.0),
            step_scratch_bytes as f64 / (1024.0 * 1024.0),
            card_embed_bytes as f64 / (1024.0 * 1024.0),
            embed_table_bytes as f64 / (1024.0 * 1024.0),
        );
        assert!(
            info_peak.free as u64 >= DEVICE.load_headroom,
            "{label}: populated 256K violated DEVICE.load_headroom 1,024 MiB ({peak_free_mib:.0} MiB free)"
        );
    }
}

#[test]
fn loopstep_pooled_window_and_stepper_honor_grammar_and_modifiers_on_device() {
    use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
    use crate::family::mem::resource_ledger::ResourceLedger;
    use crate::family::pooled_sessions::PooledSessions;
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::session::{DecodeSession, StoreLimits, TokenStepper};
    use crate::family::step::loop_step::step::{LoopPart, LoopPrefixPath, LoopStep};
    use crate::family::step::pooled_host::{PooledDeviceStep, finish_pooled_step_host_with_ledger};
    use crate::family::step::snapshot::SnapshotShape;
    use crate::family::step::stepper::{DeviceStep, DeviceStepper, ShortlistIo};
    use crate::tokenizer::{
        AllowedTokenSet, GrammarPhase, IncrementalDecoder, LazyGrammarConfig,
        LazyGrammarController, Tokenizer,
    };

    if !device_present("loopstep_pooled_window_and_stepper_honor_grammar_and_modifiers_on_device") {
        return;
    }

    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    struct SynthPooledStep {
        step: LoopStep<'static>,
        fix: &'static SynthG4Fixture,
        device_greedy_picks: usize,
    }
    impl DeviceStep for SynthPooledStep {
        const OPERATION: &'static str = "synth_pooled_loop";
        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            let emb = self.fix.gather(tokens);
            self.step.prefill(&emb, pos)
        }
        fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
            let emb = self.fix.gather(&[token]);
            self.step.decode(&emb, pos)
        }
        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            Some(self.step.shortlist_io())
        }
        fn takes_tokens(&self) -> bool {
            self.step.takes_tokens()
        }
        fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.device_greedy_picks += 1;
            self.step.decode_token(token, pos, sampler_vocab)
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.step.reset()
        }
        fn reset_running(&mut self) -> Result<(), EngError> {
            self.step.reset_running()
        }
        fn kept_bytes(&self) -> u64 {
            self.step.kept_bytes()
        }
        fn keep(&self, rows: usize) -> Result<crate::family::session::Kept, EngError> {
            self.step.keep(rows)
        }
        fn put_back(&mut self, kept: &crate::family::session::Kept) -> Result<(), EngError> {
            self.step.put_back(kept)
        }
    }
    impl PooledDeviceStep for SynthPooledStep {
        type Part = LoopPart;
        type PrefixPath = LoopPrefixPath;
        const LABEL: &'static str = "synth_pooled_loop";
        fn prefix_path(&self) -> LoopPrefixPath {
            self.step.prefix_path()
        }
        fn context_cells(&self) -> usize {
            self.step.cache_rows()
        }
        fn ceiling_cells(&self) -> usize {
            self.step.ceiling_cells()
        }
        fn vocab_rows(&self) -> usize {
            SYNTH_VOCAB
        }
        fn new_part(&mut self, cells: usize) -> Result<LoopPart, EngError> {
            self.step.new_part(cells)
        }
        fn swap_part(&mut self, part: &mut LoopPart) {
            self.step.swap_part(part);
        }
        fn grow_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<(), EngError> {
            self.step.grow_part(part, cells)
        }
        fn part_cells(part: &LoopPart) -> usize {
            part.cells()
        }
        fn part_fed(part: &LoopPart) -> usize {
            part.fed
        }
        fn part_cursor_mut(part: &mut LoopPart) -> (&mut usize, &mut bool) {
            (&mut part.fed, &mut part.failed)
        }
        fn part_bytes_at(&self, cells: usize) -> u64 {
            self.step.part_bytes_at(cells)
        }
        fn free_device_bytes(&self) -> Option<u64> {
            self.step.free_device_bytes()
        }
        fn snapshot_shape(&self) -> SnapshotShape {
            self.step.snapshot_shape()
        }
        fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
            self.step.snapshot_bytes(fed)
        }
        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            self.step.sync_for_reclaim()
        }
        fn batched(&self) -> bool {
            self.step.can_batch_window()
        }
        fn direct_window_rows(&self) -> usize {
            self.step.direct_window_rows()
        }
        fn step_parts_drawn(
            &mut self,
            parts: &mut [&mut LoopPart],
            tokens: &[u32],
            samplers: &[&Sampler],
            sampler_vocab: usize,
        ) -> Result<Vec<u32>, EngError> {
            let fix = self.fix;
            self.step.step_parts_drawn(
                parts,
                tokens,
                samplers,
                sampler_vocab,
                |t| Ok(fix.gather(t)),
            )
        }
    }

    let vocab_entries: Vec<String> = (0..SYNTH_VOCAB).map(|i| format!("\"t{i}\":{i}")).collect();
    let tok_json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
        vocab_entries.join(",")
    );
    let tok = Tokenizer::from_bytes(tok_json.as_bytes()).expect("synth tokenizer");

    let open_serial = || {
        let step = LoopStep::open_model_with_kv(
            f.ctx.clone(),
            &f.loaded,
            &f.model,
            f.routing,
            SYNTH_CEILING_ROWS,
            true,
        )
        .expect("open serial LoopStep");
        let stepper = DeviceStepper::over(SynthPooledStep {
            step,
            fix: f,
            device_greedy_picks: 0,
        })
        .unwrap();
        assert!(stepper.enforces_output_constraints());
        SerialDecode::new(
            stepper,
            vec![SYNTH_VOCAB as u32 - 1],
            SYNTH_VOCAB,
            SYNTH_CEILING_ROWS,
        )
    };

    // 1. Single-row DeviceStepper: verify grammar trigger + logit_bias + logprobs + min_tokens.
    let mut probe_exec = open_serial();
    let mut probe_sess = DecodeSession::default();
    probe_exec.prefill(&mut probe_sess, &[1, 2, 3]).unwrap();
    let mut probe_sampler = Sampler::greedy();
    let base_tok = probe_exec
        .step_mut()
        .next_token(3, &mut probe_sampler, SYNTH_VOCAB)
        .unwrap();
    assert_eq!(probe_exec.step().device().device_greedy_picks, 0);
    let forced_tok = if base_tok == 7 { 8 } else { 7 };

    let mut biased = Sampler::greedy()
        .with_logit_bias(vec![(forced_tok, 100.0)])
        .unwrap();
    biased.sample(&[0.0; SYNTH_VOCAB]).unwrap();
    assert_eq!(
        probe_exec
            .step_mut()
            .next_token(base_tok, &mut biased, SYNTH_VOCAB)
            .unwrap(),
        forced_tok
    );
    assert_eq!(probe_exec.step().device().device_greedy_picks, 0);

    let mut with_lp = Sampler::greedy().with_logprobs(Some(1)).unwrap();
    with_lp.sample(&[0.0; SYNTH_VOCAB]).unwrap();
    assert_eq!(with_lp.take_logprobs().len(), 1);
    let _ = probe_exec
        .step_mut()
        .next_token(forced_tok, &mut with_lp, SYNTH_VOCAB)
        .unwrap();
    assert_eq!(probe_exec.step().device().device_greedy_picks, 0);
    assert_eq!(with_lp.take_logprobs().len(), 1);

    let mut banned = Sampler::greedy();
    banned.sample(&[0.0; SYNTH_VOCAB]).unwrap();
    banned.set_banned_tokens(&[base_tok]);
    let picked = probe_exec
        .step_mut()
        .next_token(base_tok, &mut banned, SYNTH_VOCAB)
        .unwrap();
    assert_ne!(picked, base_tok);
    assert_eq!(probe_exec.step().device().device_greedy_picks, 0);

    // 2. Build PooledSessions (batched WindowWalk) and compare 3-slot window vs solo SerialDecode.
    let make_grammar_gen = || {
        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(SYNTH_VOCAB, SYNTH_VOCAB as u32 - 1, vec![base_tok])
                .with_bound_token(base_tok),
            AllowedTokenSet::new(vec![forced_tok, 9], vec![]),
        )
        .into_boxed();
        GenerationState::with_sampler(
            IncrementalDecoder::new(&tok),
            Sampler::greedy().with_lazy_grammar(ctrl),
        )
        .with_max_tokens(5)
    };
    let make_mod_gen = || {
        let params = SamplingParams::new(0.8, 0.9, 4)
            .unwrap()
            .with_penalties(0.2, 0.3)
            .unwrap();
        GenerationState::with_sampler(
            IncrementalDecoder::new(&tok),
            Sampler::new(params, 123)
                .with_logit_bias(vec![(11, 2.5)])
                .unwrap()
                .with_logprobs(Some(2))
                .unwrap(),
        )
        .with_min_tokens(4)
        .with_max_tokens(5)
    };
    let make_plain_gen = || {
        GenerationState::with_sampler(
            IncrementalDecoder::new(&tok),
            Sampler::new(SamplingParams::new(0.7, 0.95, 0).unwrap(), 555),
        )
        .with_max_tokens(5)
    };

    let prompts = [vec![1u32, 2, 3], vec![4, 5, 6], vec![7, 8, 9]];
    let mut solo_outs = Vec::new();
    for (idx, p) in prompts.iter().enumerate() {
        let mut ex = open_serial();
        assert!(ex.enforces_output_constraints());
        let mut sess = DecodeSession::default();
        ex.prefill(&mut sess, p).unwrap();
        let mut gen_state = match idx {
            0 => make_grammar_gen(),
            1 => make_mod_gen(),
            _ => make_plain_gen(),
        };
        let mut toks = Vec::new();
        loop {
            let b = ex.decode(&mut sess, &mut gen_state).unwrap();
            toks.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        solo_outs.push((
            toks,
            gen_state.sampler.state_digest(),
            gen_state.sampler.grammar_state_digest(),
            gen_state.sampler.take_logprobs(),
        ));
    }

    let step_pool =
        LoopStep::open_model_with_kv(f.ctx.clone(), &f.loaded, &f.model, f.routing, 4096, true)
            .expect("open pooled LoopStep");
    assert!(step_pool.can_batch_window());
    let shape = step_pool.snapshot_shape();
    let ledger = Arc::new(ResourceLedger::discrete(8 << 30, 8 << 30));
    let (mut pooled, mut s0): (PooledSessions<_>, _) = finish_pooled_step_host_with_ledger(
        SynthPooledStep {
            step: step_pool,
            fix: f,
            device_greedy_picks: 0,
        },
        vec![SYNTH_VOCAB as u32 - 1],
        SYNTH_VOCAB,
        16,
        3,
        false,
        shape,
        StoreLimits {
            roots: 0,
            entries: 0,
        },
        None,
        None,
        ledger,
    )
    .expect("pooled host");
    assert!(pooled.enforces_output_constraints());

    let mut s1 = pooled.new_session().unwrap();
    let mut s2 = pooled.new_session().unwrap();
    pooled.prefill(&mut s0, &prompts[0]).unwrap();
    pooled.prefill(&mut s1, &prompts[1]).unwrap();
    pooled.prefill(&mut s2, &prompts[2]).unwrap();
    let mut g0 = make_grammar_gen();
    let mut g1 = make_mod_gen();
    let mut g2 = make_plain_gen();

    let mut pooled_toks = [Vec::new(), Vec::new(), Vec::new()];
    let mut done = [false; 3];
    while done != [true, true, true] {
        let mut s_refs = Vec::new();
        let mut g_refs = Vec::new();
        let mut map = Vec::new();
        for (idx, (s, g)) in [&mut s0, &mut s1, &mut s2]
            .into_iter()
            .zip([&mut g0, &mut g1, &mut g2])
            .enumerate()
        {
            if !done[idx] {
                map.push(idx);
                s_refs.push(s);
                g_refs.push(g);
            }
        }
        let batch = pooled.decode_window(&mut s_refs, &mut g_refs).unwrap();
        for (pos, res) in batch.into_iter().enumerate() {
            let b = res.unwrap();
            let slot = map[pos];
            pooled_toks[slot].extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                done[slot] = true;
            }
        }
    }

    assert_eq!(g0.sampler.grammar_phase(), Some(&GrammarPhase::Constrained));
    assert!(
        pooled_toks[0][1..]
            .iter()
            .all(|t| *t == forced_tok || *t == 9)
    );
    for (slot, g) in [&mut g0, &mut g1, &mut g2].into_iter().enumerate() {
        assert!(
            !g.sampler.has_banned_tokens(),
            "slot {slot} leaked banned_tokens"
        );
        if slot != 1 {
            assert!(
                !g.sampler.has_logits_modifiers(),
                "slot {slot} unexpectedly gained permanent logit modifiers"
            );
        }
        assert_eq!(
            (
                pooled_toks[slot].clone(),
                g.sampler.state_digest(),
                g.sampler.grammar_state_digest(),
                g.sampler.take_logprobs()
            ),
            solo_outs[slot],
            "pooled window slot {slot} diverged from solo SerialDecode on RTX 3090"
        );
    }
    eprintln!(
        "loopstep_pooled_window_and_stepper_honor_grammar_and_modifiers_on_device: 3-slot mixed grammar+modifiers+logprobs window matched solo bit-for-bit on CUDA"
    );
}

/// The served precision decision on real hardware: what the shared policy resolves once an
/// authoritative device record exists, for the receipted checkpoint and for one no receipt names.
///
/// This is a measurement, not a benchmark. It prints the device record the policy read and the
/// decision it reached, so a run shows whether the placement facts establish what the receipt
/// requires rather than assuming they do.
#[test]
fn the_served_kv_form_on_real_hardware() {
    if !device_present("the served KV form") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda context"));
    let device = ctx.device_ref().expect("the authoritative device record");
    println!(
        "device: name={:?} compute_capability={:?} unified_addressing={:?} managed_memory={:?} integrated={:?}",
        device.name,
        device.compute_capability,
        device.unified_addressing,
        device.managed_memory,
        device.integrated
    );

    for (label, path) in [
        ("lineage", std::env::var("LINEAGE_STEP_GGUF").ok()),
        ("sensenova", std::env::var("SENSENOVA_GGUF").ok()),
    ] {
        let Some(path) = path else {
            eprintln!("skipped {label}: no checkpoint set for it");
            continue;
        };
        let file = Arc::new(
            GgufWeights::open_any_type(
                &std::path::PathBuf::from(path),
                GgufLimits {
                    max_header_bytes: 32 << 20,
                    max_tensor_bytes: 8 << 30,
                },
                None,
            )
            .expect("open the checkpoint"),
        );
        let (model, _routing) = crate::family::qwen::recipe::model_of(&file).expect("model_of");
        let q8 = LoopStep::q8_kv(Some(&ctx), &model).expect("the post-placement KV form");
        println!(
            "{label}: architecture={} file_type={} geometry={}/{}/{} experts={:?} -> q8_kv={q8}",
            model.identity.architecture,
            model.identity.weight_file_type,
            model.shape.heads_q,
            model.shape.heads_kv,
            model.shape.head_dim,
            model.experts
        );
        if label == "sensenova" {
            assert!(
                !q8,
                "no receipt names SenseNova, so automatic Int8G32 falls back to F16"
            );
        }
    }
}

/// Real Flint v1.1 (`general.architecture == "flint"`, 49 layers: 35 SWA RoPE window=513 +
/// 14 global NoPE, all 49 with learned `attn_sinks`, D=128, G=8, 256 experts top-6) live RTX 3090
/// residency audit, hybrid SWA F16 + packed-global lifecycle verification (ring wraparound past
/// window=513, State::snapshot/import_snapshot round-trip, State::grow_cuda + CUDA graph replay),
/// and Stage-1 progressive screening with exact full-vocabulary KL divergence against matched F16.
#[test]
#[ignore = "requires local Flint v1.1 GGUF (FLINT_STEP_GGUF); residency + hybrid packed Stage-1 screening"]
fn flint_v1_1_residency_and_stage1_packed_kv_screening() {
    use crate::family::flint::recipe::FlintGgufSpec;
    use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
    use crate::family::mem::DEVICE;
    use crate::family::step::expert_store::{
        kv_device_reserve, load_planned_native_dense, swa_kv_base_reserve,
    };
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::recipe::{dense_tensors, gate_fuses, tensors};
    use std::time::Instant;

    if !device_present("flint_v1_1_residency_and_stage1_packed_kv_screening") {
        return;
    }
    let Ok(target_path) = std::env::var("FLINT_STEP_GGUF") else {
        eprintln!("skipped: set FLINT_STEP_GGUF to a local Flint v1.1 GGUF checkpoint");
        return;
    };
    if !std::path::Path::new(&target_path).exists() {
        eprintln!("skip: Flint v1.1 checkpoint {target_path} not present");
        return;
    }

    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let pre_load = ctx.memory_info().expect("pre_load memory_info");
    let gguf = Arc::new(
        GgufWeights::open_any_type(
            std::path::Path::new(&target_path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .expect("open flint v1.1 gguf"),
    );
    let flint = FlintGgufSpec::from_weights(&gguf).expect("FlintGgufSpec::from_weights");
    let swa_layers = flint.is_swa.iter().filter(|&&s| s).count();
    let global_layers = flint.block_count - swa_layers;
    let sinks_layers = flint.has_sinks.iter().filter(|&&s| s).count();
    let vocab = flint.vocab;
    let hidden = flint.hidden;
    let piece = LoopStep::test_prefill_rows(hidden);
    let slack = piece.max(16);

    // Reserve enough device headroom for Stage-1 + grow test + F16 reference without spilling
    // dense weights (exact production `load_planned_native_dense` contract).
    let model_layers = flint.layers();
    let all_names = tensors(&model_layers);
    let dense = dense_tensors(&model_layers, Some("output.weight"));
    let fuses = gate_fuses(&model_layers, flint.head_dim);
    let f16_kv_per_cell = LoopStep::swa_kv_bytes_per_cell_for(
        &flint.is_swa,
        flint.heads_q,
        flint.heads_kv,
        flint.head_dim,
    )
    .expect("kv/cell");
    let target_kv = 4096usize;
    let reserve_base = swa_kv_base_reserve(
        DEVICE.load_headroom + (1536 << 20),
        swa_layers,
        flint.sliding_window,
        slack,
        flint.heads_kv,
        flint.head_dim,
    );
    let reserve_bytes = kv_device_reserve("flint", reserve_base, f16_kv_per_cell, target_kv as u64)
        .expect("flint reserve");
    let (loaded, spill_plan) = load_planned_native_dense(
        "flint",
        &ctx,
        &gguf,
        &model_layers,
        &all_names,
        &dense,
        &fuses,
        reserve_bytes,
        &["FIFI_HOST_EXPERT_BYTES"],
    )
    .expect("load_planned_native_dense");
    let post_load = ctx.memory_info().expect("post_load memory_info");
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!(
        "[flint_v1_1_residency] path={target_path} | layers={} (swa={swa_layers} w={}, global={global_layers} NoPE, sinks={sinks_layers}) | heads={}/{} D={} vocab={vocab} hidden={hidden} | non_routed={:.1} MiB routed={:.1} MiB | resident_dev={:.1} MiB host_spill={:.1} MiB | vram_before_free={:.1} MiB vram_after_free={:.1} MiB (weight_delta={:.1} MiB)",
        flint.block_count,
        flint.sliding_window,
        flint.heads_q,
        flint.heads_kv,
        flint.head_dim,
        mib(spill_plan.non_routed_bytes),
        mib(spill_plan.routed_bytes),
        mib(spill_plan.resident_device_bytes),
        mib(spill_plan.planned_host_bytes),
        mib(pre_load.free as u64),
        mib(post_load.free as u64),
        mib((pre_load.free as u64).saturating_sub(post_load.free as u64)),
    );

    // Tokenize real Rust source (`executor.rs`) via Flint's own GGUF tokenizer, exceeding the full
    // production SWA ring (`sliding_window + slack`, e.g. `513 + 1024 = 1537`) so `fed` genuinely
    // wraps the SWA ring alongside global packed attention + learned sinks.
    let bundle = crate::tokenizer::gguf::bundle_from_gguf(std::path::Path::new(&target_path))
        .expect("flint gguf tokenizer");
    let tok = bundle.tokenizer();
    let src_text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/family/executor.rs"
    ))
    .expect("read executor.rs");
    let base_ids = tok.encode(&src_text).expect("encode executor.rs");
    let ring_cells = flint.sliding_window + slack;
    let prompt_tokens = (ring_cells + 63).max(544);
    let score_tokens = 64usize;
    let init_rows = (prompt_tokens + score_tokens + 64).next_power_of_two();
    let mut seq = Vec::with_capacity(prompt_tokens + score_tokens + 1);
    while seq.len() < prompt_tokens + score_tokens + 1 {
        seq.extend_from_slice(&base_ids);
    }
    seq.truncate(prompt_tokens + score_tokens + 1);
    let prefix = &seq[..prompt_tokens];
    let eval_stream = &seq[prompt_tokens..];

    let formats: &[(&str, KvPlanePair, KvTransformMeta)] = &[
        ("f16_ref", KvPlanePair::F16, KvTransformMeta::NONE),
        (
            "int6_g32_plain",
            KvPlanePair::uniform(KvFormat::INT6_G32, KvTransformMeta::NONE),
            KvTransformMeta::NONE,
        ),
        (
            "int6_g32_dh",
            KvPlanePair::uniform(KvFormat::INT6_G32, KvTransformMeta::FWHT_Q8_D128),
            KvTransformMeta::FWHT_Q8_D128,
        ),
        (
            "int5_g32_dh",
            KvPlanePair::uniform(KvFormat::INT5_G32, KvTransformMeta::FWHT_Q8_D128),
            KvTransformMeta::FWHT_Q8_D128,
        ),
        (
            "int4_g32_dh_s4",
            KvPlanePair::uniform(KvFormat::INT4_G32, KvTransformMeta::FWHT_Q8_D128_SINK4_F16),
            KvTransformMeta::FWHT_Q8_D128_SINK4_F16,
        ),
        (
            "int4_g64_dh_s4",
            KvPlanePair::uniform(KvFormat::INT4_G64, KvTransformMeta::FWHT_Q8_D128_SINK4_F16),
            KvTransformMeta::FWHT_Q8_D128_SINK4_F16,
        ),
        (
            "k8v4_sym_dh_s4",
            KvPlanePair::asymmetric(
                KvFormat::INT8_G32,
                KvFormat::INT4_G32,
                KvTransformMeta::FWHT_Q8_D128_SINK4_F16,
            ),
            KvTransformMeta::FWHT_Q8_D128_SINK4_F16,
        ),
    ];

    let mut ref_logits: Option<Vec<Vec<f32>>> = None;
    let mut f16_global_kv = 0u64;
    let mut f16_swa_kv = 0u64;

    for &(label, pair, tx) in formats {
        let pre_open = ctx.memory_info().expect("pre_open");
        let step = {
            let q8_kv = !pair.k.is_float() || !pair.v.is_float();
            let prefill_rows = LoopStep::test_prefill_rows(flint.hidden);
            let test_slack = prefill_rows.max(16);
            let mut desc = flint.step_spec(test_slack, q8_kv).expect("flint step_spec");
            desc.plan_spec = desc.plan_spec.with_kv_pair(pair);
            let mut none_store = None;
            LoopStep::open_spec_with(
                Rc::clone(&ctx),
                loaded,
                desc,
                init_rows,
                q8_kv,
                None,
                &mut none_store,
                false,
                init_rows,
                prefill_rows,
                Some(tx),
                (1, 0),
            )
        }
        .unwrap_or_else(|e| panic!("open flint {label}: {e:?}"));
        let (global_kv, swa_kv, rec_b) = step.state_for_test().category_backed_bytes();
        let post_step = ctx.memory_info().expect("post_step");
        let step_oh = (pre_open.free as u64)
            .saturating_sub(post_step.free as u64)
            .saturating_sub(global_kv + swa_kv + rec_b);
        if label == "f16_ref" {
            f16_global_kv = global_kv;
            f16_swa_kv = swa_kv;
        } else {
            assert_eq!(
                swa_kv, f16_swa_kv,
                "{label}: SWA F16 ring bytes {swa_kv} must match F16 reference {f16_swa_kv}"
            );
            assert!(
                global_kv < f16_global_kv,
                "{label}: packed global KV {global_kv} must be strictly smaller than F16 {f16_global_kv}"
            );
        }

        let mut card = CardStep::new_for_shape(step, &gguf, vocab, hidden, 0)
            .unwrap_or_else(|e| panic!("card flint {label}: {e:?}"));
        card.reset().expect("reset");

        let t_pf0 = Instant::now();
        card.feed_rows(prefix).expect("prefill past window=513");
        let pf_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
        let pf_tok_s = (prompt_tokens as f64) / (pf_ms * 1e-3);

        let t_dec0 = Instant::now();
        let mut out = Vec::with_capacity(score_tokens);
        for &tok_id in &eval_stream[..score_tokens] {
            let logits = card.logits(tok_id).expect("decode logits");
            assert!(
                logits.iter().take(vocab).all(|v| v.is_finite()),
                "{label}: non-finite logits on Flint v1.1"
            );
            out.push(logits[..vocab].to_vec());
        }
        let dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let dec_tok_s = (score_tokens as f64) / (dec_ms * 1e-3);

        // Lifecycle qualification on int4_g32_dh_s4 after SWA ring wraparound (> 529 tokens):
        // 1) Prefix keep/put_back AND State::export_snapshot -> reset -> import_snapshot reproduce
        //    BIT-EXACT next logits after ring wraparound.
        // 2) State::grow_cuda via grow_part (1024 -> 2048) advances backing_generation cleanly.
        // 3) Consecutive greedy decode steps capture and replay a CUDA graph (`token_step_replayed`).
        let mut graphed = false;
        if label == "int4_g32_dh_s4" {
            let fed_now = card.fed();
            assert!(
                fed_now > flint.sliding_window + slack,
                "must have wrapped SWA ring (fed={fed_now} <= {})",
                flint.sliding_window + slack
            );
            let kept = card.keep().expect("flint keep");
            let snap = card
                .loop_step_mut()
                .export_snapshot(fed_now)
                .expect("flint export_snapshot");
            let next_tok = eval_stream[score_tokens];
            let expected_after = card.logits(next_tok).expect("post-snap baseline logits");

            card.reset().expect("reset before put_back");
            card.put_back(&kept).expect("flint put_back");
            let got_kept = card.logits(next_tok).expect("put_back logits");
            assert_eq!(
                &got_kept[..vocab],
                &expected_after[..vocab],
                "Flint hybrid SWA F16 + packed-global keep/put_back must be bit-exact after ring wraparound"
            );

            card.reset().expect("reset before import_snapshot");
            card.loop_step_mut()
                .import_snapshot(&snap, Some(&seq[..fed_now]))
                .expect("import flint packed snapshot");
            let embd = crate::family::project::gguf::GgufMatrix::new(
                gguf.header(),
                "token_embd.weight",
                vocab,
                hidden,
            )
            .expect("flint embd");
            let mut proj_snap = crate::family::project::gguf::GgufProjector::new(Arc::clone(&gguf));
            let row_buf = proj_snap.rows(&embd, &[next_tok]).expect("embed row");
            card.loop_step_mut()
                .decode(&row_buf, fed_now)
                .expect("decode after import_snapshot");
            let got_restored = drain_row(&ctx, card.loop_step_mut());
            assert_eq!(
                &got_restored[..vocab],
                &expected_after[..vocab],
                "Flint hybrid SWA F16 + packed-global snapshot restore must be bit-exact after ring wraparound"
            );

            // Verify CUDA graph capture & replay on hybrid SWA F16 + packed-global decode.
            card.reset().expect("reset before graph check");
            card.put_back(&kept).expect("put_back before graph check");
            let mut greedy = crate::family::sampler::Sampler::greedy();
            let g0 = card
                .next_token(next_tok, &mut greedy, vocab)
                .expect("graph step 0");
            let g1 = card
                .next_token(g0, &mut greedy, vocab)
                .expect("graph step 1");
            let _g2 = card
                .next_token(g1, &mut greedy, vocab)
                .expect("graph step 2");
            graphed = card.token_step_replayed();

            // Verify R2c grow_cuda on POPULATED hybrid SWA F16 + packed-global state (fed_now >
            // ring capacity, 1024 -> 2048): exercises copy_plane_cuda across wrapped SWA rings,
            // packed global planes, and sink4 sidecars, and verifies BIT-EXACT post-grow logits.
            card.reset().expect("reset before populated grow");
            card.put_back(&kept)
                .expect("put_back before populated grow");
            let gen_before = card.loop_step_mut().state_for_test().backing_generation();
            card.loop_step_mut()
                .grow_active_state_for_test(init_rows * 2, fed_now)
                .expect("flint populated grow_cuda 1024->2048");
            let gen_after = card.loop_step_mut().state_for_test().backing_generation();
            assert_eq!(
                gen_after,
                gen_before + 1,
                "grow_cuda must advance backing_generation"
            );
            card.loop_step_mut()
                .decode(&row_buf, fed_now)
                .expect("decode after populated grow_cuda");
            let got_grown = drain_row(&ctx, card.loop_step_mut());
            assert_eq!(
                &got_grown[..vocab],
                &expected_after[..vocab],
                "Flint hybrid populated grow_cuda 1024->2048 must be bit-exact after ring wraparound"
            );
            println!(
                "[flint_v1_1_lifecycle] {label}: SWA wraparound (fed={fed_now} > ring={}), keep/put_back=BIT_EXACT, export/import_snapshot=BIT_EXACT, populated_grow_cuda {init_rows}->{} (gen {gen_before}->{gen_after})=BIT_EXACT, graph={graphed}",
                flint.sliding_window + slack,
                init_rows * 2,
            );
        }

        if let Some(ref f16_l) = ref_logits {
            let log_softmax_f64 = |logits: &[f32]| -> Vec<f64> {
                let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum: f64 = logits.iter().map(|&v| (f64::from(v) - m).exp()).sum();
                let lse = m + sum.ln();
                logits.iter().map(|&v| f64::from(v) - lse).collect()
            };
            let mut sum_kl = 0.0f64;
            let mut max_kl = 0.0f64;
            let mut sum_nll_ref = 0.0f64;
            let mut sum_nll_cur = 0.0f64;
            let mut top1_ok = 0usize;
            for i in 0..score_tokens {
                let target = eval_stream[i + 1] as usize;
                let lp_ref = log_softmax_f64(&f16_l[i]);
                let lp_cur = log_softmax_f64(&out[i]);
                let mut kl = 0.0f64;
                for v in 0..vocab {
                    kl += lp_ref[v].exp() * (lp_ref[v] - lp_cur[v]);
                }
                sum_kl += kl;
                max_kl = max_kl.max(kl);
                sum_nll_ref -= lp_ref[target];
                sum_nll_cur -= lp_cur[target];
                if argmax(&f16_l[i]) == argmax(&out[i]) {
                    top1_ok += 1;
                }
            }
            let mean_kl = sum_kl / (score_tokens as f64);
            let dnll = (sum_nll_cur - sum_nll_ref) / (score_tokens as f64);
            let g_save = (1.0 - (global_kv as f64 / f16_global_kv as f64)) * 100.0;
            println!(
                "[flint_v1_1_stage1 p={prompt_tokens} s={score_tokens}] {label:15} | global_kv={:.2} MiB (-{g_save:.1}% vs F16) swa_kv={:.2} MiB step_oh={:.1} MiB | pf={pf_tok_s:.1} tok/s dec={dec_tok_s:.2} tok/s graph={graphed} | mean_kl={mean_kl:.6} max_kl={max_kl:.6} dnll={dnll:+.6} top1={top1_ok}/{score_tokens}",
                mib(global_kv),
                mib(swa_kv),
                mib(step_oh),
            );
        } else {
            println!(
                "[flint_v1_1_stage1 p={prompt_tokens} s={score_tokens}] {label:15} | global_kv={:.2} MiB (ref)       swa_kv={:.2} MiB step_oh={:.1} MiB | pf={pf_tok_s:.1} tok/s dec={dec_tok_s:.2} tok/s graph={graphed} | REFERENCE",
                mib(global_kv),
                mib(swa_kv),
                mib(step_oh),
            );
            ref_logits = Some(out);
        }
    }
}

#[test]
fn loopstep_open_planned_records_and_validates_kv_tier_plan() {
    use crate::family::mem::DEVICE;
    use crate::family::mem::resource_ledger::ResourceLedger;
    use crate::family::step::loop_step::step::LoopStep;

    if !device_present("loopstep_open_planned_records_and_validates_kv_tier_plan") {
        return;
    }

    let f: &'static SynthG4Fixture = Box::leak(Box::new(SynthG4Fixture::open()));
    let keep_free = DEVICE.runtime_overhead_floor;
    let step = LoopStep::open_planned(
        Rc::clone(&f.ctx),
        &f.loaded,
        &f.model,
        f.routing,
        SYNTH_CEILING_ROWS,
        Some(SYNTH_CEILING_ROWS),
        keep_free,
    )
    .expect("open_planned synthetic g4");
    let tier = step
        .planned_tier_plan()
        .expect("open_planned must populate StepKvTierPlan");
    assert_eq!(tier.rows, step.cache_rows());
    assert_eq!(tier.device_positions, step.cache_rows() as u64);
    assert_eq!(tier.host_positions, 0);
    assert_eq!(tier.local_nvme_positions, 0);

    // Fits a discrete ledger with sufficient headroom, and fails closed when tight.
    let ample = ResourceLedger::discrete(tier.device_kv_bytes + keep_free, 0);
    tier.validate_against_resource_ledger(&ample)
        .expect("ample discrete ledger validates planned step tier");
    if tier.device_kv_bytes > 1 {
        let tight = ResourceLedger::discrete(tier.device_kv_bytes - 1, 0);
        assert!(
            matches!(
                tier.validate_against_resource_ledger(&tight),
                Err(EngError::MemoryPlan(_))
            ),
            "tight discrete ledger must refuse planned step KV tier"
        );
    }
}
