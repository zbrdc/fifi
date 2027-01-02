//! Device tests of the Raon-1 forward pass against the host reference. Both need the published
//! Q4_K_M file (`RAON_Q4_KM`) and a device, so every test here is `#[ignore]`d: a normal run lists
//! them as ignored instead of passing them empty, and `cargo test -- --ignored` runs them and
//! fails when the file or the device is missing.
//!
//! The host reference is slow (minutes for a short prompt), so its all-position logits can be
//! kept in the file named by `RAON_REF_LOGITS`: the first run writes it, later runs read it.

use std::path::PathBuf;

use super::TableDemand;
use super::cuda::{HeadRows, Raon1Device, RaonLoadMode};
use super::reference::{ActivationRule, attn_half, ffn_half, head, hyper, with_activation_rule};
use super::serve::raon_card_load_with_retry;
use super::{Raon1Model, open_raon_1_mini_preview};
use crate::EngError;
use crate::kernels::cuda::device_present;
use crate::kernels::cuda::{CudaContext, DeviceBuffer};

/// The first twelve tokens of the frozen fixture prompt.
const PROMPT: [u32; 12] = [
    166_863, 54_935, 7_821, 44, 11_456, 189_096, 257_706, 142_907, 189_286, 9_305, 39_154, 166_294,
];

/// Greedy tokens decoded one at a time after the prompt.
const DECODED: usize = 12;

fn model_path() -> PathBuf {
    PathBuf::from(std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M file"))
}

/// The device presence check of a test that was asked for by `--ignored`: no device fails it.
/// The walk's DeltaNet states and single-plane F16 MLA rows: the stock 18 and 7, plus the core's
/// (12..=22) nine and two (layers 15 and 19) per further pass. The stock walk has no loop account.
fn walk_counts(device: &Raon1Device) -> (u64, u64) {
    let passes = device
        .loop_account()
        .map_or(1, |account| account["passes"].as_u64().expect("passes"));
    (18 + 9 * (passes - 1), 7 + 2 * (passes - 1))
}

fn require_device(test: &str) {
    assert!(device_present(test), "{test} needs a CUDA device");
}

/// The host reference's residual after the embedding: the token row in all four streams.
fn host_embedding(model: &Raon1Model, tokens: &[u32]) -> Vec<f32> {
    let spec = model.spec();
    let h = spec.hidden as usize;
    let hc = spec.streams as usize;
    let table = model.read_f32("token_embd.weight").expect("embedding");
    let mut inp = vec![0f32; h * hc * tokens.len()];
    for (t, &token) in tokens.iter().enumerate() {
        let row = &table[token as usize * h..(token as usize + 1) * h];
        for s in 0..hc {
            let at = (t * hc + s) * h;
            inp[at..at + h].copy_from_slice(row);
        }
    }
    inp
}

/// The host logits of every position of `tokens`.
fn host_logits(model: &Raon1Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let spec = model.spec();
    let hy = hyper(model, spec).expect("hyperparameters");
    let hc = spec.streams as usize;
    let h = spec.hidden as usize;
    let mut inp = host_embedding(model, tokens);
    let mut sink = |_: &str, _: &[f32]| {};
    for layer in 0..spec.layers {
        inp = attn_half(model, spec, &hy, &inp, layer, &mut sink).expect("attention half");
        inp = ffn_half(model, spec, &hy, &inp, layer, &mut sink, None).expect("ffn half");
    }
    (0..tokens.len())
        .map(|t| {
            let prefix = &inp[..(t + 1) * h * hc];
            head(model, spec, &hy, prefix, t + 1, &mut sink).expect("head")
        })
        .collect()
}

fn top_k(row: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    order.truncate(k);
    order
}

/// Prefill logits for every position of the prompt, then greedy single-token decode: the device
/// logits row of every position of the whole sequence.
fn device_sequence(device: &mut Raon1Device) -> (Vec<u32>, Vec<Vec<f32>>) {
    device.reset().expect("reset");
    let mut tokens = PROMPT.to_vec();
    let mut rows = device.feed(&PROMPT, 0, HeadRows::All).expect("prompt feed");
    for _ in 0..DECODED {
        let next = top_k(rows.last().expect("a logits row"), 1)[0] as u32;
        let mut out = device
            .feed(&[next], tokens.len(), HeadRows::Last)
            .expect("decode step");
        tokens.push(next);
        rows.append(&mut out);
    }
    (tokens, rows)
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn read_rows(bytes: &[u8], vocab: usize) -> Vec<Vec<f32>> {
    bytes
        .chunks_exact(vocab * 4)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .collect()
}

fn write_rows(path: &std::path::Path, rows: &[Vec<f32>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|row| row.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    std::fs::write(path, bytes).expect("write logits");
}

/// Writes the greedy sequence of the device (prompt plus decoded tokens) to
/// `RAON_DEVICE_SEQ` and its logits rows, one per position, to `RAON_DEVICE_SEQ.logits`.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_writes_its_greedy_sequence_and_logits() {
    let path = model_path();
    let out = PathBuf::from(
        std::env::var("RAON_DEVICE_SEQ").expect("RAON_DEVICE_SEQ names the output file"),
    );
    require_device("the_device_writes_its_greedy_sequence_and_logits");
    let mut device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let tier = device
        .planned_tier_plan()
        .expect("Raon1Device::load must populate StepKvTierPlan");
    assert_eq!(tier.rows, device.cells());
    assert_eq!(tier.device_positions, device.cells() as u64);
    let (tokens, rows) = device_sequence(&mut device);
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(&out, bytes).expect("write the sequence");
    write_rows(&out.with_extension("logits"), &rows);
    eprintln!("device sequence {tokens:?}");
}

/// Accuracy probe, not a gate, device half. Writes a stream of `RAON_ACC_TOKENS` tokens (default
/// 48: the fixture prompt, then the device's greedy choices) to `<RAON_ACC_OUT>.ids`, and the
/// device's logits row of every position twice: fed one token at a time (`.decode`) and fed as
/// one chunk (`.prefill`). Rows are little-endian f32, one vocabulary each.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_writes_rows_for_an_accuracy_comparison() {
    let out = PathBuf::from(std::env::var("RAON_ACC_OUT").expect("RAON_ACC_OUT names the output"));
    let count: usize = std::env::var("RAON_ACC_TOKENS")
        .map(|v| v.parse().expect("a token count"))
        .unwrap_or(48);
    require_device("the_device_writes_rows_for_an_accuracy_comparison");
    let mut device = Raon1Device::load(&model_path(), Some(4096), &mut |_| {}).expect("load");
    device.reset().expect("reset");
    let mut tokens: Vec<u32> = Vec::with_capacity(count);
    let mut decode: Vec<Vec<f32>> = Vec::with_capacity(count);
    for pos in 0..count {
        let token = match PROMPT.get(pos) {
            Some(&token) => token,
            None => top_k(decode.last().expect("a logits row"), 1)[0] as u32,
        };
        let mut row = device.feed(&[token], pos, HeadRows::Last).expect("a step");
        tokens.push(token);
        decode.append(&mut row);
    }
    device.reset().expect("reset");
    let prefill = device.feed(&tokens, 0, HeadRows::All).expect("the chunk");
    let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(out.with_extension("ids"), ids).expect("write the ids");
    write_rows(&out.with_extension("decode"), &decode);
    write_rows(&out.with_extension("prefill"), &prefill);
    eprintln!("{count} positions written for the decode and the prefill route");
}

/// Accuracy probe, host half, no device. Reads `<RAON_ACC_OUT>.ids` and writes the host
/// reference's rows under each rule of `RAON_ACC_RULES` (default `exact,fork,q8_1`) to
/// `<RAON_ACC_OUT>.host-<rule>`. `exact` reads f32 activations and is the reference of the
/// comparison; `fork` rounds as the fork's CPU path does; `q8_1` as the device does.
#[test]
#[ignore = "needs RAON_Q4_KM; minutes per rule on the host"]
fn the_host_writes_rows_for_an_accuracy_comparison() {
    let out = PathBuf::from(std::env::var("RAON_ACC_OUT").expect("RAON_ACC_OUT names the output"));
    let rules = std::env::var("RAON_ACC_RULES").unwrap_or("exact,fork,q8_1".to_owned());
    let model = open_raon_1_mini_preview(&model_path(), None).expect("open");
    let tokens = read_u32s(&std::fs::read(out.with_extension("ids")).expect("the ids"));
    for name in rules.split(',') {
        let rule = match name {
            "exact" => ActivationRule::Exact,
            "fork" => ActivationRule::ForkCpu,
            "q8_1" => ActivationRule::Q8_1Blocks,
            other => panic!("unknown rule {other}"),
        };
        let t0 = std::time::Instant::now();
        let rows = with_activation_rule(rule, || host_logits(&model, &tokens));
        write_rows(&out.with_extension(format!("host-{name}")), &rows);
        eprintln!(
            "host rule {name}: {} rows in {:.0} s",
            rows.len(),
            t0.elapsed().as_secs_f64()
        );
    }
}

/// The logits rows of `tokens` on the host reference under `rule`, kept in `cache` when it is
/// given (the host reference takes minutes).
fn host_rows_cached(
    model: &Raon1Model,
    tokens: &[u32],
    rule: ActivationRule,
    cache: &std::path::Path,
) -> Vec<Vec<f32>> {
    let vocab = model.spec().vocab as usize;
    // The cache file name carries a hash of the token sequence, so a cache of another sequence is
    // never read.
    let hash = tokens.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &t| {
        (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01b3)
    });
    let cache = &cache.with_extension(format!("{hash:016x}.bin"));
    match std::fs::read(cache) {
        Ok(bytes) if bytes.len() == tokens.len() * vocab * 4 => read_rows(&bytes, vocab),
        _ => {
            let rows = with_activation_rule(rule, || host_logits(model, tokens));
            write_rows(cache, &rows);
            rows
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// Worst per-position logit difference of two row sets.
fn worst_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| max_abs_diff(x, y))
        .fold(0f32, f32::max)
}

/// The device sequence against the host reference run under both activation rules: the fork's
/// CPU rule (Q8_K blocks of 256) and the device's rule (blocks of 32 with an f16 scale). The
/// two host runs differ only in activation rounding, so their gap is the noise the quantization
/// rule alone makes in these logits; the device is accepted when it sits within that gap of the
/// host run that uses its own rule, and a top-1 difference is accepted only where the host's top
/// two logits are closer than that gap. The host logits are kept in `RAON_REF_LOGITS` (fork
/// rule) and `RAON_REF_LOGITS_Q8_1` (device rule).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_logits_sit_within_the_activation_rule_noise_of_the_host_reference() {
    let path = model_path();
    let seq = PathBuf::from(std::env::var("RAON_DEVICE_SEQ").expect("RAON_DEVICE_SEQ"));
    let fork_cache = PathBuf::from(std::env::var("RAON_REF_LOGITS").expect("RAON_REF_LOGITS"));
    let q81_cache =
        PathBuf::from(std::env::var("RAON_REF_LOGITS_Q8_1").expect("RAON_REF_LOGITS_Q8_1"));
    let model = open_raon_1_mini_preview(&path, None).expect("open");
    let vocab = model.spec().vocab as usize;
    let tokens = read_u32s(&std::fs::read(&seq).expect("the device sequence"));
    let device_rows = read_rows(
        &std::fs::read(seq.with_extension("logits")).expect("the device logits"),
        vocab,
    );
    assert_eq!(tokens.len(), device_rows.len());
    let fork = host_rows_cached(&model, &tokens, ActivationRule::ForkCpu, &fork_cache);
    let q81 = host_rows_cached(&model, &tokens, ActivationRule::Q8_1Blocks, &q81_cache);
    let noise = worst_diff(&fork, &q81);
    let device_vs_fork = worst_diff(&device_rows, &fork);
    let device_vs_q81 = worst_diff(&device_rows, &q81);
    eprintln!(
        "max abs logit difference: host fork rule vs host device rule {noise:.4} | device vs host fork rule {device_vs_fork:.4} | device vs host device rule {device_vs_q81:.4}"
    );
    let mut failures = Vec::new();
    for (position, ((dev, host), other)) in device_rows.iter().zip(&q81).zip(&fork).enumerate() {
        let (host20, dev20, other20) = (top_k(host, 20), top_k(dev, 20), top_k(other, 20));
        let mut sorted_host = host20.clone();
        let mut sorted_dev = dev20.clone();
        sorted_host.sort_unstable();
        sorted_dev.sort_unstable();
        let overlap = sorted_host
            .iter()
            .filter(|id| sorted_dev.contains(id))
            .count();
        let margin = host[host20[0]] - host[host20[1]];
        let top1 = host20[0] == dev20[0];
        eprintln!(
            "position {position:2}: top1 host(device rule) {:6} device {:6} host(fork rule) {:6} | top20 overlap with host(device rule) {overlap} | device vs host(device rule) {:.4} | host margin {margin:.3}",
            host20[0],
            dev20[0],
            other20[0],
            max_abs_diff(dev, host),
        );
        if !top1 && margin > 2.0 * noise {
            failures.push(position);
        }
    }
    // The bound has two terms. `noise` is the rule term: how far the two activation rules land
    // apart when the host reference runs them (its dot products accumulate in f64). The device
    // kernels accumulate in f32, and that drift against an f64 host measured at up to 1.5x the
    // rule gap on this fixture (1.67 against a 1.11 gap, identical on the pre- and post-rebase
    // tips, 2026-11-23), so the gate allows the rule gap twice over; a porting defect lands
    // orders beyond the gap, not inside a factor of two, and still trips it.
    let bound = 2.0 * noise;
    assert!(
        device_vs_q81 <= bound,
        "the device differs from the host run of its own rule by {device_vs_q81}, more than the {bound} = 2 x {noise} that the rounding rule plus the f32 accumulation drift makes"
    );
    assert!(
        failures.is_empty(),
        "top-1 differs beyond the {bound} rule-plus-accumulation noise at positions {failures:?}"
    );
}

/// A deterministic prompt of ids spread over the vocabulary (not text).
fn synthetic_tokens(count: usize) -> Vec<u32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            1000 + ((state >> 33) % 200_000) as u32
        })
        .collect()
}

/// The stages of the host reference that the stage tests compare.
const STAGE_NAMES: [&str; 5] = [
    "attn_norm",
    "hc_attn_out",
    "ffn_norm",
    "l_out",
    "ffn_moe_probs_biased",
];

/// The cache file of the host stages of `tokens` over `layers` layers under `rule`, in the
/// directory `RAON_STAGE_CACHE` when it is set.
fn stage_cache(tokens: &[u32], layers: usize, rule: ActivationRule) -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("RAON_STAGE_CACHE")?);
    let hash = tokens.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &t| {
        (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01b3)
    });
    Some(dir.join(format!("stages-{rule:?}-{layers}-{hash:016x}.bin")))
}

fn write_stages(path: &std::path::Path, stages: &[super::cuda::Stage]) {
    let mut bytes = (stages.len() as u32).to_le_bytes().to_vec();
    for (name, data) in stages {
        bytes.extend((name.len() as u32).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend((data.len() as u64).to_le_bytes());
        bytes.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(path, bytes).expect("write the stage cache");
}

fn read_stages(path: &std::path::Path) -> Option<Vec<super::cuda::Stage>> {
    let bytes = std::fs::read(path).ok()?;
    let mut at = 0usize;
    let mut take = |count: usize| -> Option<&[u8]> {
        let part = bytes.get(at..at + count)?;
        at += count;
        Some(part)
    };
    let count = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    let mut stages = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        let name = String::from_utf8(take(name_len)?.to_vec()).ok()?;
        let len = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
        let data = take(len * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        stages.push((name, data));
    }
    Some(stages)
}

/// The host stages of the first `layers` layers of `tokens` under `rule`, read from the cache
/// when it holds them.
fn host_stages(
    model: &Raon1Model,
    tokens: &[u32],
    layers: usize,
    rule: ActivationRule,
) -> Vec<super::cuda::Stage> {
    let cache = stage_cache(tokens, layers, rule);
    if let Some(stages) = cache.as_deref().and_then(read_stages) {
        return stages;
    }
    let spec = model.spec();
    let hy = hyper(model, spec).expect("hyperparameters");
    let mut host: Vec<super::cuda::Stage> = Vec::new();
    let mut inp = host_embedding(model, tokens);
    for layer in 0..layers {
        let mut sink = |name: &str, data: &[f32]| {
            if STAGE_NAMES
                .iter()
                .any(|stage| name == format!("{stage}-{layer}"))
            {
                host.push((name.to_owned(), data.to_vec()));
            }
        };
        inp = with_activation_rule(rule, || {
            attn_half(model, spec, &hy, &inp, layer, &mut sink).expect("attention half")
        });
        inp = with_activation_rule(rule, || {
            ffn_half(model, spec, &hy, &inp, layer, &mut sink, None).expect("ffn half")
        });
    }
    if let Some(path) = &cache {
        write_stages(path, &host);
    }
    host
}

fn max_abs_diff_of(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// The experts a host router row selects (sorted) and the margin of its sixth score to its
/// seventh.
fn routed_set(row: &[f32], used: usize) -> (Vec<usize>, f32) {
    let order = top_k(row, used + 1);
    let margin = row[order[used - 1]] - row[order[used]];
    let mut set = order[..used].to_vec();
    set.sort_unstable();
    (set, margin)
}

/// The per-layer stages of the first `layers` layers, device against the host reference under
/// both activation rules. The device feeds `tokens[..split]` untraced, then traces the feed of
/// the rest; the host runs the whole sequence and its rows from `split` on are compared.
///
/// The two host runs differ only in activation rounding, so their difference is the noise of
/// the rounding rule itself. A residual stage (`hc_attn_out`, `l_out`) of the device is accepted
/// when its difference from the nearer host run is no larger than the difference between the
/// host runs (plus float rounding of the range); a token whose experts differ from both host
/// runs is accepted only when its margin, between the host's sixth and seventh biased router
/// scores, is no larger than the largest margin at which the two host runs disagree with each
/// other. Prints every stage. Returns the stages and the routed token rows that fail, and the
/// worst stage error as a fraction of that stage's range.
#[allow(clippy::type_complexity)]
fn compare_stages(
    path: &std::path::Path,
    tokens: &[u32],
    split: usize,
    layers: usize,
) -> (Vec<String>, Vec<(String, f32)>, f32) {
    let mut worst_relative = 0.0f32;
    let model = open_raon_1_mini_preview(path, None).expect("open");
    let spec = model.spec();
    let hy = hyper(&model, spec).expect("hyperparameters");
    let (ne, nu) = (spec.experts as usize, hy.used_experts);
    let nt = tokens.len();
    let fork = host_stages(&model, tokens, layers, ActivationRule::ForkCpu);
    let q81 = host_stages(&model, tokens, layers, ActivationRule::Q8_1Blocks);
    let find = |stages: &[super::cuda::Stage], name: &str| -> Vec<f32> {
        stages
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, data)| data.clone())
            .unwrap_or_else(|| panic!("host stage {name}"))
    };
    let mut device = Raon1Device::load(path, Some(nt.max(4096).next_multiple_of(256)), &mut |_| {})
        .expect("device load");
    device.reset().expect("reset");
    if split > 0 {
        device
            .feed(&tokens[..split], 0, HeadRows::None)
            .expect("prefix feed");
    }
    device.trace_next_feed();
    device
        .feed(&tokens[split..], split, HeadRows::None)
        .expect("traced feed");
    let traced = device.take_trace();
    // A chunked feed traces the same stage once per chunk: join them in order.
    let joined = |name: &str| -> Vec<f32> {
        traced
            .iter()
            .filter(|(n, _)| n == name)
            .flat_map(|(_, data)| data.iter().copied())
            .collect()
    };
    let (mut bad, mut routing) = (Vec::new(), Vec::new());
    for layer in 0..layers {
        for stage in ["attn_norm", "hc_attn_out", "ffn_norm", "l_out"] {
            // The norm outputs have a small range and are reported only; the residuals are gated.
            let gated = stage == "hc_attn_out" || stage == "l_out";
            let name = format!("{stage}-{layer}");
            let (all_fork, all_q81) = (find(&fork, &name), find(&q81, &name));
            let per_token = all_fork.len() / nt;
            let (want_fork, want_q81) = (
                &all_fork[split * per_token..],
                &all_q81[split * per_token..],
            );
            let got = joined(&name);
            assert_eq!(want_fork.len(), got.len(), "{name}: length");
            let range = want_fork
                .iter()
                .fold(0f32, |acc, v| acc.max(v.abs()))
                .max(1e-6);
            let (dev_fork, dev_q81, noise) = (
                max_abs_diff_of(want_fork, &got),
                max_abs_diff_of(want_q81, &got),
                max_abs_diff_of(want_fork, want_q81),
            );
            eprintln!(
                "{name:16} range {range:.4} | device vs host fork rule {:.2e} | device vs host device rule {:.2e} | host rules apart {:.2e}",
                dev_fork / range,
                dev_q81 / range,
                noise / range
            );
            let nearer = dev_fork.min(dev_q81);
            // The bound and the tracked worst cover the residual stages only: the norm stages
            // have small ranges and large relative rounding, so they are printed, not gated.
            if gated {
                worst_relative = worst_relative.max(nearer / range);
            }
            // Twice the intra-rule gap: the second term is the device's f32 accumulation
            // against the f64 host reference, measured at up to 1.8x the rule gap on the short
            // prompts this gate serves (2026-11-23, identical pre- and post-rebase).
            if gated && (nearer > 2.0 * noise + range * 1e-6 || !nearer.is_finite()) {
                bad.push(name);
            }
        }
        let Some(biased_fork) = fork
            .iter()
            .find(|(n, _)| *n == format!("ffn_moe_probs_biased-{layer}"))
            .map(|(_, d)| d)
        else {
            continue;
        };
        let biased_q81 = find(&q81, &format!("ffn_moe_probs_biased-{layer}"));
        let ids = joined(&format!("moe_ids-{layer}"));
        let rows: Vec<_> = (split..nt)
            .map(|t| {
                (
                    routed_set(&biased_fork[t * ne..(t + 1) * ne], nu),
                    routed_set(&biased_q81[t * ne..(t + 1) * ne], nu).0,
                )
            })
            .collect();
        // The largest margin at which the two host runs route a token differently.
        let host_noise = rows
            .iter()
            .filter(|((set, _), other)| set != other)
            .map(|((_, margin), _)| *margin)
            .fold(0f32, f32::max);
        let mut flips = 0;
        // The router weights are plain floats, so the two host rules agree on routing almost
        // exactly (margins below 2e-4 here) while the device's f32 router sits up to 0.014 from
        // the f64 host on this fixture (2026-11-23). A set change inside that drift is
        // accumulation noise; beyond it, a defect.
        let router_drift = 0.02;
        for (index, ((set, margin), other)) in rows.iter().enumerate() {
            let at = index * nu;
            let mut dev_set: Vec<usize> = ids[at..at + nu].iter().map(|&v| v as usize).collect();
            dev_set.sort_unstable();
            if &dev_set != set {
                flips += 1;
                if &dev_set != other && *margin > host_noise.max(router_drift) {
                    routing.push((format!("layer {layer} token {}", split + index), *margin));
                }
            }
        }
        eprintln!(
            "moe-{layer:<11} routed sets differ from the host fork rule at {flips} of {} tokens; host rules disagree up to margin {host_noise:.4}",
            nt - split
        );
    }
    (bad, routing, worst_relative)
}

/// Fills the stage cache (`RAON_STAGE_CACHE`) with the host stages of the stage tests, on the
/// host alone: `RAON_STAGE_TOKENS` picks the prompt (4: the fixture prefix, 300 or 1101: the
/// synthetic prompts of the chunk and split tests), `RAON_STAGE_LAYERS` the layers.
#[test]
#[ignore = "needs RAON_Q4_KM; fills the host stage cache without a device"]
fn the_host_stages_are_cached_for_the_stage_tests() {
    let path = model_path();
    assert!(
        std::env::var_os("RAON_STAGE_CACHE").is_some(),
        "RAON_STAGE_CACHE names the cache directory"
    );
    let count: usize = std::env::var("RAON_STAGE_TOKENS")
        .expect("RAON_STAGE_TOKENS")
        .parse()
        .expect("a token count");
    let tokens = if count == 4 {
        PROMPT[..4].to_vec()
    } else {
        synthetic_tokens(count)
    };
    let model = open_raon_1_mini_preview(&path, None).expect("open");
    for rule in [ActivationRule::ForkCpu, ActivationRule::Q8_1Blocks] {
        let stages = host_stages(&model, &tokens, stage_layers(4), rule);
        eprintln!("{rule:?}: {} stages", stages.len());
    }
}

fn stage_layers(default: usize) -> usize {
    std::env::var("RAON_STAGE_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// The per-layer stages of the first layers (all 25 with `RAON_STAGE_LAYERS=25`), for locating
/// a defect and for reading the noise floor. The stage-by-stage comparison against the rule
/// noise cannot stay tight at depth — the f64 host reference and the f32 device kernels drift
/// apart smoothly through the layers (measured ratios of the device error to the intra-rule
/// noise from 0.5x at layer 0 to 9.4x at layer 15 on a healthy build, 2026-11-23) — so at depth
/// this gate asserts only the catastrophic form: no stage more than 5% of its range off (the
/// healthy worst is ~0.1%), and no routing flip beyond the router drift floor.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_stages_match_the_host_reference_for_the_first_layers() {
    let path = model_path();
    require_device("the_device_stages_match_the_host_reference_for_the_first_layers");
    let (bad, routing, worst_relative) = compare_stages(&path, &PROMPT[..4], 0, stage_layers(4));
    eprintln!("routing beyond the host rule noise: {routing:?}");
    eprintln!("stages beyond the 2x rule noise: {bad:?} (diagnostic at depth)");
    assert!(
        worst_relative < 0.05,
        "a stage sits {worst_relative:.4} of its range from both host rules; a healthy build stays near 0.001"
    );
    assert!(
        routing.is_empty(),
        "routing flips beyond the drift floor: {routing:?}"
    );
}

/// A prompt past one chunk: the delta-rule state and the convolution history carry across the
/// chunk boundary at 256 tokens.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_stages_match_across_a_chunk_boundary() {
    let path = model_path();
    require_device("the_device_stages_match_across_a_chunk_boundary");
    let tokens = synthetic_tokens(300);
    let (bad, routing, _) = compare_stages(&path, &tokens, 0, stage_layers(4));
    eprintln!("routing beyond the host rule noise: {routing:?}");
    assert!(
        bad.is_empty() && routing.is_empty(),
        "stages beyond the host rule noise: {bad:?}; routing beyond it: {routing:?}"
    );
}

/// A decode step over more than 1,024 keys: the latent attention splits the keys and reduces the
/// partial softmaxes.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_stages_match_with_split_key_attention() {
    let path = model_path();
    require_device("the_device_stages_match_with_split_key_attention");
    let tokens = synthetic_tokens(1101);
    let (bad, routing, _) = compare_stages(&path, &tokens, 1100, stage_layers(4));
    eprintln!("routing beyond the host rule noise: {routing:?}");
    assert!(
        bad.is_empty() && routing.is_empty(),
        "stages beyond the host rule noise: {bad:?}; routing beyond it: {routing:?}"
    );
}

/// Final logits recorded by an independent implementation over the frozen 42-token fixture
/// prompt, separate from the host reference. The device's top three must be the same ids, within the quantization noise.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_top_logits_match_the_recorded_logits_on_the_fixture_prompt() {
    let path = model_path();
    require_device("the_device_top_logits_match_the_recorded_logits_on_the_fixture_prompt");
    const FIXTURE: [u32; 42] = [
        166863, 54935, 7821, 44, 11456, 189096, 257706, 142907, 189286, 9305, 39154, 166294,
        107408, 51684, 46, 224037, 18624, 166295, 11234, 166471, 167757, 142907, 22233, 5407, 5066,
        46, 254733, 27335, 44, 4565, 46, 124319, 156431, 44, 235664, 73629, 177858, 9678, 444,
        2452, 44, 3248,
    ];
    const RECORDED_TOP3: [(usize, f32); 3] = [(44, 21.71462), (58, 19.871094), (369, 19.577736)];
    let mut device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let tier = device
        .planned_tier_plan()
        .expect("Raon1Device::load must populate StepKvTierPlan");
    assert_eq!(tier.rows, device.cells());
    assert_eq!(tier.device_positions, device.cells() as u64);
    device.reset().expect("reset");
    let rows = device
        .feed(&FIXTURE, 0, HeadRows::Last)
        .expect("fixture feed");
    let row = &rows[0];
    let top = top_k(row, 3);
    for (rank, &(id, want)) in RECORDED_TOP3.iter().enumerate() {
        eprintln!(
            "rank {rank}: recorded {id} {want:.4} | device {} {:.4}",
            top[rank], row[top[rank]]
        );
        assert_eq!(top[rank], id, "rank {rank} id");
        assert!(
            (row[id] - want).abs() < 0.5,
            "logit of {id}: {} vs {want}",
            row[id]
        );
    }
}

/// The lever of the Raon-1 serving chain on a tight card. The card load reads it through
/// `plan_or_filter_routed_load`.
const HOST_EXPERT_LEVER: &str = "FIFI_HOST_EXPERT_BYTES=2147483648";

/// The memory in MiB that a device test of the two table demands takes off the card before its
/// load, named like `RAON_Q4_KM`.
const HOG_MIB_VAR: &str = "RAON_TEST_HOG_MIB";

/// The host reference cache of `var`, or a file under the temporary directory.
fn ref_cache(var: &str, default: &str) -> PathBuf {
    std::env::var(var).map_or_else(|_| std::env::temp_dir().join(default), PathBuf::from)
}

/// The memory refusal of a failed card load. A load, or a failure of another kind, fails the test.
fn memory_refusal_of(result: Result<Raon1Device, EngError>) -> String {
    match result {
        Err(EngError::MemoryPlan(text)) => text,
        Err(other) => panic!("a memory refusal, got {}", other.describe()),
        Ok(_) => panic!("a memory refusal, got a load"),
    }
}

/// The memory a device test takes off the card for its duration. The fields drop in order: the
/// buffer first, then its context.
struct DeviceHog {
    mib: usize,
    buffer: DeviceBuffer,
    context: CudaContext,
}

impl DeviceHog {
    /// The bytes the hog holds on the device.
    fn bytes(&self) -> usize {
        self.buffer.bytes()
    }
}

/// Takes `RAON_TEST_HOG_MIB` MiB off the device for the caller's scope. The buffer lives on a
/// context of its own, so the card load takes the second adapter lease. An unset variable fails
/// the test, as an unset `RAON_Q4_KM` does.
fn device_hog() -> DeviceHog {
    let raw = std::env::var(HOG_MIB_VAR)
        .unwrap_or_else(|_| panic!("{HOG_MIB_VAR} names the MiB the test takes off the device"));
    let mib: usize = raw
        .parse()
        .unwrap_or_else(|_| panic!("{HOG_MIB_VAR} is a whole number of MiB, got {raw:?}"));
    let context = CudaContext::new().expect("a context for the hog");
    let with_context = context.memory_info().expect("free bytes").free;
    let buffer = context
        .upload(&vec![0u8; mib * 1024 * 1024])
        .expect("the hog upload");
    let with_hog = context.memory_info().expect("free bytes").free;
    let hog = DeviceHog {
        mib,
        buffer,
        context,
    };
    eprintln!(
        "{HOG_MIB_VAR}={mib} ({} bytes of hog): {with_context} bytes free with the hog context, {with_hog} bytes free with the hog",
        hog.bytes()
    );
    hog
}

/// The text of a refusal before its clause of measured bytes.
fn refusal_head(text: &str) -> &str {
    text.split(" (").next().unwrap_or(text)
}

/// The decoded positions whose greedy token differs from `tokens` beyond `bound`, the margin rule
/// of the module for a top-1 difference. The row before a decoded position picks its token.
fn greedy_tokens_beyond(
    rows: &[Vec<f32>],
    tokens: &[u32],
    prompt: usize,
    bound: f32,
) -> Vec<usize> {
    (prompt..tokens.len())
        .filter(|&position| {
            let row = &rows[position - 1];
            let top = top_k(row, 2);
            top[0] != tokens[position] as usize && row[top[0]] - row[top[1]] > bound
        })
        .collect()
}

/// The two card loads of the fixture prompt under `RAON_TEST_HOG_MIB`, both at the auto context.
/// One load carries the device embedding table in its fixed demand, the other leaves it out.
/// Both load, and both sit within the rule of the host reference. The card without the table in
/// its demand keeps the table on the host. A refusal of a load names the lever of the serving
/// chain.
#[test]
#[ignore = "needs RAON_Q4_KM, RAON_TEST_HOG_MIB and a device; run with --ignored"]
fn the_device_loads_the_fixture_with_the_table_carried_and_left_out_and_the_logits_agree() {
    let path = model_path();
    require_device(
        "the_device_loads_the_fixture_with_the_table_carried_and_left_out_and_the_logits_agree",
    );
    let hog = device_hog();
    let mib = hog.mib;
    // One card at a time: the weights of the model fill most of the device.
    let run = |table: TableDemand| {
        let mut ceiling = 0;
        let mut device = Raon1Device::load_with_table(
            &path,
            None,
            RaonLoadMode::ForceSerial,
            table,
            &mut |cells| ceiling = cells,
        )
        .unwrap_or_else(|refusal| {
            panic!(
                "the load with {table:?} refused under {HOG_MIB_VAR}={mib}: {}; the serving chain loads with {HOST_EXPERT_LEVER}",
                refusal.describe()
            )
        });
        let on_device = device.takes_tokens();
        eprintln!(
            "ceiling with {table:?}: {ceiling} cells, embedding table on the device: {on_device}"
        );
        (on_device, device_sequence(&mut device))
    };
    let (carried_on_device, (carried_tokens, carried_rows)) = run(TableDemand::Carry);
    let (omitted_on_device, (omitted_tokens, omitted_rows)) = run(TableDemand::Omit);
    assert!(
        !omitted_on_device,
        "the card without the table in its demand keeps the table on the host: under {HOG_MIB_VAR}={mib} it took its tokens on the device (the carried card: {carried_on_device}), and the measured row of the #645 receipt under an external hog is 2000 MiB (a hog inside this process needs about 300 MiB more)"
    );
    drop(hog);
    // The rule of the module for the prompt rows: the gap of the host reference under its two
    // activation rules, twice over.
    let model = open_raon_1_mini_preview(&path, None).expect("open");
    let fork = host_rows_cached(
        &model,
        &PROMPT,
        ActivationRule::ForkCpu,
        &ref_cache("RAON_REF_LOGITS", "raon1-649-ref-logits"),
    );
    let q81 = host_rows_cached(
        &model,
        &PROMPT,
        ActivationRule::Q8_1Blocks,
        &ref_cache("RAON_REF_LOGITS_Q8_1", "raon1-649-ref-logits-q8-1"),
    );
    let noise = worst_diff(&fork, &q81);
    let bound = 2.0 * noise;
    let prompt = PROMPT.len();
    let (carried_gap, omitted_gap) = (
        worst_diff(&carried_rows[..prompt], &q81),
        worst_diff(&omitted_rows[..prompt], &q81),
    );
    eprintln!(
        "max abs logit difference of the prompt rows: host rules {noise:.4} | table carried {carried_gap:.4} | table left out {omitted_gap:.4} | carried vs left out {:.4}",
        worst_diff(&carried_rows[..prompt], &omitted_rows[..prompt])
    );
    assert!(
        carried_gap <= bound && omitted_gap <= bound,
        "the prompt rows sit within {bound} = 2 x {noise} of the host run of the device rule: carried {carried_gap}, left out {omitted_gap}"
    );
    let (carried_beyond, omitted_beyond) = (
        greedy_tokens_beyond(&carried_rows, &omitted_tokens, prompt, bound),
        greedy_tokens_beyond(&omitted_rows, &carried_tokens, prompt, bound),
    );
    assert!(
        carried_beyond.is_empty() && omitted_beyond.is_empty(),
        "the greedy tokens of the two loads agree within {bound}: against the carried rows {carried_beyond:?}, against the left-out rows {omitted_beyond:?}"
    );
}

/// The retry of a refused card load on the device. The precondition is a card that refuses the
/// load with the table in its fixed demand: `RAON_TEST_HOG_MIB` takes that memory off the card.
/// A card that still admits the load fails the test with the hog, the free bytes and the
/// ceiling. The attempts come from the recording closure, the ceiling from the announce of the
/// harness.
#[test]
#[ignore = "needs RAON_Q4_KM, RAON_TEST_HOG_MIB and a device; run with --ignored"]
fn a_refused_card_load_retries_once_without_the_table() {
    let path = model_path();
    require_device("a_refused_card_load_retries_once_without_the_table");
    let hog = device_hog();
    let mib = hog.mib;
    let ceiling = std::cell::Cell::new(0);
    let load = |table: TableDemand| {
        Raon1Device::load_with_table(
            &path,
            None,
            RaonLoadMode::ForceSerial,
            table,
            &mut |cells| ceiling.set(cells),
        )
    };
    let first_refusal = match load(TableDemand::Carry) {
        Err(EngError::MemoryPlan(text)) => text,
        Err(other) => panic!(
            "the first attempt refuses with a memory refusal, got {}",
            other.describe()
        ),
        Ok(_) => {
            let free = hog.context.memory_info().map(|info| info.free).unwrap_or(0);
            panic!(
                "the card admitted the load with the table carried under {HOG_MIB_VAR}={mib} ({} cells of ceiling, {free} bytes free): raise the hog",
                ceiling.get()
            );
        }
    };
    eprintln!("the card refused the load with the table carried: {first_refusal}");
    let mut attempts = Vec::new();
    let without = raon_card_load_with_retry(
        false,
        |table| {
            attempts.push(table);
            load(table)
        },
        |line| eprintln!("{line}"),
    );
    let without_refusal = memory_refusal_of(without);
    assert_eq!(attempts, [TableDemand::Carry]);
    // The refusal of one attempt stands as it is, up to the measured bytes in its last clause.
    assert!(
        refusal_head(&without_refusal) == refusal_head(&first_refusal)
            && !without_refusal.contains("refused twice"),
        "without the retry the one refusal stands: {without_refusal}; the first attempt refused with: {first_refusal}"
    );
    attempts.clear();
    let with = raon_card_load_with_retry(
        true,
        |table| {
            attempts.push(table);
            load(table)
        },
        |line| eprintln!("{line}"),
    );
    assert_eq!(attempts, [TableDemand::Carry, TableDemand::Omit]);
    let mut retried = with.unwrap_or_else(|refusal| {
        panic!(
            "the retry without the table refused under {HOG_MIB_VAR}={mib}: {}; the serving chain loads with {HOST_EXPERT_LEVER}",
            refusal.describe()
        )
    });
    eprintln!(
        "the retry loaded with the ceiling {} cells, embedding table on the device: {}",
        ceiling.get(),
        retried.takes_tokens()
    );
    let (tokens, rows) = device_sequence(&mut retried);
    assert_eq!(rows.len(), tokens.len());
    assert!(rows.iter().flatten().all(|logit| logit.is_finite()));
}

/// Prefill and decode rates at the prompt lengths of `RAON_BENCH` (comma separated tokens),
/// on the context the free device memory admits. Prints one line per length.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_reports_prefill_and_decode_rates() {
    let path = model_path();
    let lengths = std::env::var("RAON_BENCH").expect("RAON_BENCH lists the prompt lengths");
    require_device("the_device_reports_prefill_and_decode_rates");
    let mut device = Raon1Device::load(&path, None, &mut |cells| {
        eprintln!("planned context {cells}");
    })
    .expect("device load");
    for length in lengths
        .split(',')
        .map(|v| v.trim().parse::<usize>().expect("length"))
    {
        let tokens: Vec<u32> = (0..length)
            .map(|i| 1000 + (i as u32 * 7919) % 200_000)
            .collect();
        device.reset().expect("reset");
        let start = std::time::Instant::now();
        device.feed(&tokens, 0, HeadRows::Last).expect("prefill");
        let prefill = start.elapsed().as_secs_f64();
        let decode_steps = 32.min(device.cells().saturating_sub(length));
        let decode_rate = if decode_steps > 0 {
            let start = std::time::Instant::now();
            for step in 0..decode_steps {
                device
                    .feed(&[1234 + step as u32], length + step, HeadRows::Last)
                    .expect("decode");
            }
            Some(decode_steps as f64 / start.elapsed().as_secs_f64())
        } else {
            None
        };
        let pick_steps = 32.min(device.cells().saturating_sub(length + decode_steps));
        let pick_rate = if device.takes_tokens() && pick_steps > 0 {
            let vocab = device.vocab();
            let start = std::time::Instant::now();
            let mut tok = 1234u32;
            for step in 0..pick_steps {
                tok = device
                    .decode_token(tok, length + decode_steps + step, vocab)
                    .expect("decode_token");
            }
            Some(pick_steps as f64 / start.elapsed().as_secs_f64())
        } else {
            None
        };
        eprintln!(
            "prompt {length}: prefill {:.1} tok/s ({prefill:.2} s) | decode {} tok/s (replay={}) | pick {:?} tok/s (replay={})",
            length as f64 / prefill,
            decode_rate.map_or_else(|| "n/a".to_owned(), |r| format!("{r:.1}")),
            device.decode_replayed(),
            pick_rate.map(|r| format!("{r:.1}")),
            device.token_step_replayed()
        );
    }
}

/// Captured decode logits and device greedy picks match across repeated prompts and resets.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_replayed_decode_and_token_pick_match_across_reset() {
    let path = model_path();
    require_device("the_replayed_decode_and_token_pick_match_across_reset");
    let mut device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let tier = device
        .planned_tier_plan()
        .expect("Raon1Device::load must populate StepKvTierPlan");
    assert_eq!(tier.rows, device.cells());
    assert_eq!(tier.device_positions, device.cells() as u64);
    assert!(device.takes_tokens(), "expected device embedding table");
    let vocab = device.vocab();
    let argmax = |row: &[f32]| -> u32 {
        row.iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then(ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .expect("non-empty logits")
    };
    let prompts: [&[u32]; 2] = [
        &[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
        &[9000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000, 1500],
    ];
    for (run, prompt) in prompts.iter().enumerate() {
        device.reset().expect("reset logits");
        let last = device
            .feed(prompt, 0, HeadRows::Last)
            .expect("prefill")
            .pop()
            .expect("row");
        let mut tok = argmax(&last);
        let mut want = Vec::new();
        for step in 0..6 {
            let row = device
                .feed(&[tok], prompt.len() + step, HeadRows::Last)
                .expect("decode")
                .pop()
                .expect("row");
            tok = argmax(&row);
            want.push(tok);
        }
        assert!(
            device.decode_replayed(),
            "run {run}: decode graph not replayed"
        );

        device.reset().expect("reset pick");
        let last = device
            .feed(prompt, 0, HeadRows::Last)
            .expect("prefill 2")
            .pop()
            .expect("row");
        let mut tok = argmax(&last);
        let mut got = Vec::new();
        for step in 0..6 {
            tok = device
                .decode_token(tok, prompt.len() + step, vocab)
                .expect("decode_token");
            got.push(tok);
        }
        assert!(
            device.token_step_replayed(),
            "run {run}: token graph not replayed"
        );
        assert_eq!(
            got, want,
            "run {run}: device greedy picks differ from logits argmax"
        );
    }
}

/// Where a prompt chunk spends its time at the depths of `RAON_SCORE_DEPTHS` (comma separated,
/// ascending): the seconds of two whole chunks fed at each depth, and of the latent attention's
/// score alone in every layer, on the served route and under the exact switch.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_times_the_latent_score_of_a_chunk() {
    use super::cuda::CHUNK;
    let path = model_path();
    let depths: Vec<usize> = std::env::var("RAON_SCORE_DEPTHS")
        .expect("RAON_SCORE_DEPTHS lists the depths")
        .split(',')
        .map(|v| v.trim().parse().expect("a depth"))
        .collect();
    require_device("the_device_times_the_latent_score_of_a_chunk");
    let mut device = Raon1Device::load(&path, None, &mut |cells| {
        eprintln!("planned context {cells}");
    })
    .expect("device load");
    let token = |i: usize| 1000 + (i as u32 * 7919) % 200_000;
    device.reset().expect("reset");
    let mut fed = 0;
    for depth in depths {
        assert!(depth >= fed, "the depths ascend");
        if depth > fed {
            let tokens: Vec<u32> = (fed..depth).map(token).collect();
            device.feed(&tokens, fed, HeadRows::None).expect("prefix");
        }
        let mut chunks = [0f64; 2];
        for (index, seconds) in chunks.iter_mut().enumerate() {
            let at = depth + index * CHUNK;
            let tokens: Vec<u32> = (at..at + CHUNK).map(token).collect();
            let start = std::time::Instant::now();
            device.feed(&tokens, at, HeadRows::None).expect("chunk");
            *seconds = start.elapsed().as_secs_f64();
        }
        fed = depth + 2 * CHUNK;
        let served = device.time_scores(CHUNK, depth, 3).expect("served score");
        device.set_exact(true);
        let exact = device.time_scores(CHUNK, depth, 3).expect("exact score");
        device.set_exact(false);
        eprintln!(
            "depth {depth}: chunks of {CHUNK} rows {:.1} ms and {:.1} ms | latent attend of all layers: served {:.1} ms, exact {:.1} ms | chunk less the served attend {:.1} ms",
            chunks[0] * 1e3,
            chunks[1] * 1e3,
            served * 1e3,
            exact * 1e3,
            (chunks[0] - served) * 1e3
        );
    }
}

/// The last logits row of a synthetic prompt of `RAON_LAST_ROW_TOKENS` tokens, on the context the
/// free device memory admits: writes the prompt ids as a JSON array to `RAON_LAST_ROW_OUT.ids.json`
/// and the top 20 `id logit` pairs to `RAON_LAST_ROW_OUT.top20`, for comparison with another
/// implementation of the model on the same ids.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_device_writes_the_last_logits_row_of_a_synthetic_prompt() {
    let path = model_path();
    require_device("the_device_writes_the_last_logits_row_of_a_synthetic_prompt");
    let count: usize = std::env::var("RAON_LAST_ROW_TOKENS")
        .expect("RAON_LAST_ROW_TOKENS")
        .parse()
        .expect("a token count");
    let out = PathBuf::from(std::env::var("RAON_LAST_ROW_OUT").expect("RAON_LAST_ROW_OUT"));
    let tokens = synthetic_tokens(count);
    let mut device = Raon1Device::load(&path, None, &mut |_| {}).expect("device load");
    device.reset().expect("reset");
    let rows = device.feed(&tokens, 0, HeadRows::Last).expect("prefill");
    let row = &rows[0];
    let text: String = top_k(row, 20)
        .iter()
        .map(|&id| format!("{id} {}\n", row[id]))
        .collect();
    std::fs::write(out.with_extension("top20"), text).expect("write the top 20");
    std::fs::write(
        out.with_extension("ids.json"),
        serde_json::to_vec(&tokens).expect("ids"),
    )
    .expect("write the ids");
}

/// The device as a token stepper of the teacher-forced scorer.
struct Scored {
    device: Raon1Device,
    pos: usize,
}

impl crate::family::session::TokenStepper for Scored {
    const OPERATION: &'static str = "raon1_quality_logits";

    fn feed(&mut self, token: u32) -> Result<(), crate::EngError> {
        self.feed_rows(&[token])
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), crate::EngError> {
        self.device.feed(tokens, self.pos, HeadRows::None)?;
        self.pos += tokens.len();
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, crate::EngError> {
        let mut rows = self.device.feed(&[token], self.pos, HeadRows::Last)?;
        self.pos += 1;
        rows.pop()
            .ok_or_else(|| crate::EngError::BadRequest("raon1: the step returned no row".into()))
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) -> Result<(), crate::EngError> {
        self.device.reset()?;
        self.pos = 0;
        Ok(())
    }
}

/// Scores the windows `KVQ_WINDOWS` of the file `KVQ_MODEL` on the device: each window's unscored
/// tokens through the chunked feed, then one forced token per scored position. With `KVQ_EXACT`
/// set every product decodes its weights over f32 rows, the reference of the other arms.
#[test]
#[ignore = "a card under fifi-gpu-run: KVQ_MODEL, KVQ_SAMPLER_VOCAB, KVQ_IDS, KVQ_IDS_SHA, KVQ_LAYOUT, KVQ_WINDOWS, KVQ_OUT, optional KVQ_REF and KVQ_EXACT"]
fn the_device_scores_teacher_forced_windows() {
    use crate::family::teacher_forced::{Run, score_windows};
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let run = Run::from_env().expect("run");
    let sampler_vocab: usize = env("KVQ_SAMPLER_VOCAB").parse().expect("KVQ_SAMPLER_VOCAB");
    require_device("the_device_scores_teacher_forced_windows");
    let mut device = Raon1Device::load(
        &PathBuf::from(env("KVQ_MODEL")),
        Some(run.context + 1),
        &mut |_| {},
    )
    .expect("device load");
    let exact = std::env::var_os("KVQ_EXACT").is_some();
    device.set_exact(exact);
    println!("kvq raon1 leg: exact={exact}");
    let mut stepper = Scored { device, pos: 0 };
    score_windows(&mut stepper, &run, 1024, sampler_vocab).expect("score");
}

fn reuse_ids(count: usize, salt: u32, vocab: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|i| ((i ^ salt.wrapping_mul(0x9E37)).wrapping_mul(2_654_435_761) >> 7) % vocab as u32)
        .collect()
}

fn walk_bytes(device: &mut Raon1Device, prompt: &[u32], forced: &[u32]) -> Vec<Vec<u8>> {
    use super::cuda::CHUNK;
    let mut out = Vec::new();
    let mut pos = 0;
    for piece in prompt.chunks(CHUNK) {
        let rows = device.feed(piece, pos, HeadRows::Last).expect("chunk");
        pos += piece.len();
        out.push(rows[0].iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    for &token in forced {
        let rows = device.feed(&[token], pos, HeadRows::Last).expect("decode");
        pos += 1;
        out.push(rows[0].iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    out
}

fn first_diff(a: &[Vec<u8>], b: &[Vec<u8>]) -> Option<usize> {
    assert_eq!(a.len(), b.len(), "the walks have other lengths");
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Two facts prompt reuse stands on: a cold start repeats its bits after a full reset, and a step
/// reads no latent cache row at or above its position (the same walk has the same bits over rows
/// left by a longer sequence, and over cache planes filled with f16 NaN).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn a_cold_start_repeats_its_bits_and_reads_no_cache_row_at_or_above_its_position() {
    const PROMPT: usize = 1500;
    const CACHE: usize = 2048;
    let path = model_path();
    require_device("a_cold_start_repeats_its_bits_and_reads_no_cache_row_at_or_above_its_position");
    let mut device = Raon1Device::load(&path, Some(CACHE), &mut |_| {}).expect("device load");
    let vocab = device.vocab();
    let (prompt, forced) = (
        reuse_ids(PROMPT, 1, vocab - 300),
        reuse_ids(6, 2, vocab - 300),
    );
    device.reset().expect("reset");
    let cold = walk_bytes(&mut device, &prompt, &forced);
    assert!(
        cold.iter().all(|row| row
            .as_chunks::<4>()
            .0
            .iter()
            .all(|w| f32::from_le_bytes(*w).is_finite())),
        "a cold row is not finite"
    );

    device.reset().expect("reset again");
    let again = walk_bytes(&mut device, &prompt, &forced);
    assert_eq!(first_diff(&cold, &again), None, "after a full reset");

    device.reset().expect("reset longer");
    walk_bytes(&mut device, &reuse_ids(CACHE - 8, 3, vocab - 300), &forced);
    device.reset_running().expect("reset_running");
    let over_rows = walk_bytes(&mut device, &prompt, &forced);
    assert_eq!(
        first_diff(&cold, &over_rows),
        None,
        "over the rows of another sequence"
    );

    device
        .fill_cache(0, 0x7E00u16.to_le_bytes())
        .expect("fill_cache");
    device.reset_running().expect("reset_running nan");
    let over_nan = walk_bytes(&mut device, &prompt, &forced);
    assert_eq!(first_diff(&cold, &over_nan), None, "over planes of NaN");
    eprintln!(
        "raon cold start: {} rows of {} bytes repeat after a reset, over another sequence's rows \
         and over NaN planes",
        cold.len(),
        cold[0].len()
    );
}

/// Both recorded decode graphs (logits and device greedy token pick) survive `put_back` and
/// replay bit-identically.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn the_recorded_steps_survive_a_state_put_back() {
    const PROMPT: usize = 300;
    const STEPS: usize = 6;
    const CACHE: usize = 2048;
    let path = model_path();
    require_device("the_recorded_steps_survive_a_state_put_back");
    let mut device = Raon1Device::load(&path, Some(CACHE), &mut |_| {}).expect("device load");
    assert!(device.takes_tokens(), "expected device embedding table");
    let sampled = device.vocab() - 300;
    let (prompt, forced, other) = (
        reuse_ids(PROMPT, 1, sampled),
        reuse_ids(STEPS, 2, sampled),
        reuse_ids(2 * STEPS, 3, sampled),
    );
    device.reset().expect("reset fresh");
    let fresh = walk_bytes(&mut device, &prompt, &forced);
    let fresh = &fresh[1..];

    device.reset().expect("reset keep");
    device.feed(&prompt, 0, HeadRows::None).expect("prefill");
    let kept = device.keep(PROMPT).expect("keep");
    assert_eq!(kept.bytes(), device.kept_bytes());
    let steps = |device: &mut Raon1Device, tokens: &[u32]| -> Vec<Vec<u8>> {
        tokens
            .iter()
            .enumerate()
            .map(|(at, &token)| {
                let rows = device
                    .feed(&[token], PROMPT + at, HeadRows::Last)
                    .expect("decode");
                rows[0].iter().flat_map(|v| v.to_le_bytes()).collect()
            })
            .collect()
    };
    let first = steps(&mut device, &forced);
    assert!(
        device.decode_replayed(),
        "the decode step never replayed its record"
    );
    assert_eq!(first_diff(fresh, &first), None, "before a put back");
    steps(&mut device, &other);
    device.put_back(&kept).expect("put_back");
    let row0: Vec<u8> = device
        .feed(&forced[..1], PROMPT, HeadRows::Last)
        .expect("decode replay")[0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(device.decode_replayed(), "the put back dropped the record");
    assert_eq!(row0, first[0], "the replay after a put back");
    device.put_back(&kept).expect("put_back 2");
    let second = steps(&mut device, &forced);
    assert_eq!(first_diff(&first, &second), None, "after a put back");

    let token_steps = |device: &mut Raon1Device, tokens: &[u32]| -> (Vec<u32>, Vec<Vec<u8>>) {
        tokens
            .iter()
            .enumerate()
            .map(|(at, &token)| {
                let picked = device
                    .decode_token(token, PROMPT + at, sampled)
                    .expect("decode_token");
                (picked, device.last_logits_bytes().expect("last_logits"))
            })
            .unzip()
    };
    device.put_back(&kept).expect("put_back token");
    let (picks, token_rows) = token_steps(&mut device, &forced);
    assert!(
        device.token_step_replayed(),
        "the token step never replayed"
    );
    assert_eq!(first_diff(&first, &token_rows), None, "the token step");
    token_steps(&mut device, &other);
    device.put_back(&kept).expect("put_back token 2");
    let picked = device
        .decode_token(forced[0], PROMPT, sampled)
        .expect("decode_token replay");
    assert!(
        device.token_step_replayed(),
        "the put back dropped the token record"
    );
    assert_eq!(
        (picked, device.last_logits_bytes().expect("logits")),
        (picks[0], first[0].clone())
    );
    device.put_back(&kept).expect("put_back token 3");
    let (again, again_rows) = token_steps(&mut device, &forced);
    assert_eq!(again, picks, "the picks after a put back");
    assert_eq!(first_diff(&first, &again_rows), None, "the token rows");
    eprintln!(
        "raon records: {STEPS} decode steps and {STEPS} token steps replay with their bits after a \
         put back of {} bytes",
        kept.bytes()
    );
}

/// Prompt reuse served end-to-end through `SerialDecode::with_reuse`, `RaonStep`, and the real
/// engine worker: a reused turn has the exact bits of its cold start with the same boundary mark,
/// both on chunk logits and decoded tokens (including device greedy picks).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn a_reused_turn_has_the_bits_of_its_cold_start_with_the_same_boundary_mark() {
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use super::cuda::CHUNK;
    use super::serve::RaonStep;
    use crate::EngError;
    use crate::family::executor::{GenerationState, SerialDecode};
    use crate::family::sampler::Sampler;
    use crate::family::session::{DecodeSession, Kept, TokenStepper, block_spacing_for};
    use crate::sched::job::{Job, JobEvent};
    use crate::sched::worker::spawn_engine;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_lone_gguf;

    const TAIL: usize = 4;
    const DECODED: u32 = 8;

    #[derive(Default, Clone, PartialEq)]
    struct Ran {
        chunks: Vec<(usize, usize, Vec<u8>)>,
        decoded: Vec<(Vec<u8>, u32)>,
        on_device: usize,
    }

    struct Tap {
        step: RaonStep,
        ran: Arc<Mutex<Ran>>,
    }

    impl TokenStepper for Tap {
        const OPERATION: &'static str = RaonStep::OPERATION;

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.feed_rows(&[token])
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            let first = self.step.fed();
            self.step.feed_rows(tokens)?;
            let last_row = (tokens.len() - 1) % CHUNK;
            let row = self.step.device().chunk_last_logits_bytes(last_row)?;
            self.ran
                .lock()
                .unwrap()
                .chunks
                .push((first, tokens.len(), row));
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.step.logits(token)
        }

        fn next_token(
            &mut self,
            token: u32,
            sampler: &mut Sampler,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            let on_device = self.step.device().takes_tokens()
                && sampler.is_greedy()
                && !sampler.capture_armed()
                && sampler.first_top2_margin().is_some();
            let picked = self.step.next_token(token, sampler, sampler_vocab)?;
            let row = self.step.device().last_logits_bytes()?;
            let mut ran = self.ran.lock().unwrap();
            ran.decoded.push((row, picked));
            ran.on_device += usize::from(on_device);
            Ok(picked)
        }

        fn fed(&self) -> usize {
            self.step.fed()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.step.reset()
        }

        fn kept_bytes(&self) -> Option<u64> {
            self.step.kept_bytes()
        }

        fn keep(&mut self) -> Result<Kept, EngError> {
            self.step.keep()
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.step.put_back(kept)
        }

        fn kept_generation(&self) -> u64 {
            self.step.kept_generation()
        }
    }

    struct Answer {
        ran: Ran,
        tokens: Vec<u32>,
        reused: usize,
        first_token: f64,
        whole: f64,
    }

    let path = model_path();
    require_device("a_reused_turn_has_the_bits_of_its_cold_start_with_the_same_boundary_mark");
    let length: usize = std::env::var("REUSE_PROMPT_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2_600);
    let turn = 300;
    let bundle = bundle_from_lone_gguf(&path).expect("bundle");
    let vocab = bundle.vocab_size() as usize;
    let cache = (length + 2 * (turn + DECODED as usize) + 64)
        .max(2048)
        .next_multiple_of(256);
    let ran = Arc::new(Mutex::new(Ran::default()));
    let thread_ran = Arc::clone(&ran);
    let load_path = path.clone();
    let engine = spawn_engine(CHUNK, move |_| {
        let device = Raon1Device::load(&load_path, Some(cache), &mut |_| {})?;
        let tap = Tap {
            step: RaonStep::over(device).unwrap(),
            ran: thread_ran,
        };
        let executor = SerialDecode::new(tap, Vec::new(), vocab, cache).with_reuse(
            CHUNK,
            None,
            crate::family::step::keep::admit,
        );
        Ok((executor, DecodeSession::default()))
    })
    .expect("spawn_engine");

    let request = |prompt: &[u32], marked: bool| -> Answer {
        *ran.lock().unwrap() = Ran::default();
        let decoder = IncrementalDecoder::new(bundle.tokenizer());
        let generation = GenerationState::new(decoder).with_max_tokens(DECODED);
        let (mut job, mut handle) = Job::new(prompt.to_vec(), generation).unwrap();
        if marked {
            job = job.with_prefix_boundary(prompt.len() - TAIL).unwrap();
        }
        let began = Instant::now();
        assert!(engine.handle().try_submit(job).is_ok(), "the job queues");
        let (mut tokens, mut reused, mut first_token) = (Vec::new(), None, None);
        while let Some(event) = handle.events.blocking_recv() {
            match event {
                JobEvent::Batch(batch) => {
                    first_token.get_or_insert_with(|| began.elapsed().as_secs_f64());
                    tokens.extend(batch.tokens);
                }
                JobEvent::Finished(usage) => reused = Some(usage.reused_tokens as usize),
                JobEvent::Error(error) => panic!("{error:?}"),
                JobEvent::Overloaded { message, .. } => panic!("overloaded: {message}"),
                JobEvent::Started => {}
            }
        }
        Answer {
            ran: ran.lock().unwrap().clone(),
            tokens,
            reused: reused.expect("the job finished"),
            first_token: first_token.expect("a token"),
            whole: began.elapsed().as_secs_f64(),
        }
    };
    let cold = |prompt: &[u32]| -> Answer {
        request(&reuse_ids(3, 99, vocab), false);
        let answer = request(prompt, true);
        assert_eq!(answer.reused, 0, "a cold start reuses nothing");
        answer
    };
    let same_bits = |a: &Ran, b: &Ran| a.chunks == b.chunks && a.decoded == b.decoded;

    let first = reuse_ids(length, 1, vocab);
    let one = request(&first, true);
    assert_eq!(one.reused, 0);
    assert_eq!(one.tokens.len(), DECODED as usize);
    let mut second = first.clone();
    second.extend(&one.tokens);
    second.extend(reuse_ids(turn, 2, vocab));

    let cold_second = cold(&second);
    let cold_again = cold(&second);
    assert!(
        same_bits(&cold_second.ran, &cold_again.ran),
        "a cold start has other bits the second time"
    );
    assert_eq!(cold_second.tokens, cold_again.tokens);

    let one_again = cold(&first);
    assert!(
        same_bits(&one.ran, &one_again.ran) && one.tokens == one_again.tokens,
        "request 1 has other bits over the rows of other sequences"
    );
    let warm = request(&second, true);
    let tip = first.len() - TAIL;
    let kept = (tip - 1) / block_spacing_for(tip, 4_096) * block_spacing_for(tip, 4_096);
    assert_eq!(
        warm.reused, kept,
        "the block boundary below request 1's tip"
    );
    assert_eq!(
        warm.ran.chunks.first().map(|chunk| chunk.0),
        Some(kept - 1),
        "the first row a reused request feeds"
    );
    let above: Vec<_> = cold_second
        .ran
        .chunks
        .iter()
        .filter(|chunk| chunk.0 + 1 >= kept)
        .cloned()
        .collect();
    assert!(!above.is_empty() && above.len() < cold_second.ran.chunks.len());
    assert!(
        warm.ran.chunks == above,
        "a reused request ran other chunks, or other bits, than its cold start"
    );
    assert!(
        warm.ran.decoded == cold_second.ran.decoded,
        "a reused request decoded from other bits than its cold start"
    );
    assert_eq!(warm.tokens, cold_second.tokens);
    assert_eq!(warm.ran.on_device, cold_second.ran.on_device);

    let mut third = second.clone();
    third.extend(&warm.tokens);
    third.extend(reuse_ids(turn, 3, vocab));
    let warm_third = request(&third, true);
    assert!(warm_third.reused >= kept);
    let cold_third = cold(&third);
    let above: Vec<_> = cold_third
        .ran
        .chunks
        .iter()
        .filter(|chunk| chunk.0 + 1 >= warm_third.reused)
        .cloned()
        .collect();
    assert!(
        warm_third.ran.chunks == above && warm_third.ran.decoded == cold_third.ran.decoded,
        "the third turn has other bits than its cold start"
    );
    assert_eq!(warm_third.tokens, cold_third.tokens);

    let fed = |ran: &Ran| ran.chunks.iter().map(|chunk| chunk.1).sum::<usize>();
    let row_bytes = cold_second.ran.decoded[0].0.len();
    eprintln!(
        "raon reused turn: prompt {} tokens, kept at {kept}; rows fed cold {} reused {}; \
         {} chunk rows and {} decoded rows of {row_bytes} bytes equal; {} of {} tokens picked \
         on the device",
        second.len(),
        fed(&cold_second.ran),
        fed(&warm.ran),
        warm.ran.chunks.len(),
        warm.ran.decoded.len(),
        warm.ran.on_device,
        warm.tokens.len(),
    );
    eprintln!(
        "raon reused turn: first token after {:.3} s cold, {:.3} s cold again, {:.3} s reused; \
         whole request {:.3} s cold, {:.3} s reused",
        cold_second.first_token,
        cold_again.first_token,
        warm.first_token,
        cold_second.whole,
        warm.whole,
    );
    eprintln!(
        "raon third turn: prompt {} tokens, reused {}; first token after {:.3} s cold, {:.3} s \
         reused",
        third.len(),
        warm_third.reused,
        cold_third.first_token,
        warm_third.first_token,
    );
    drop(engine.shutdown());
}

/// Non-greedy sampled decode through `RaonStep::next_token` (device shortlist + softmax-mass
/// certificate) matches host `Sampler::sample` token-for-token, RNG state, and top-2 margin
/// bit-for-bit across bounded `top_k <= 20`, narrower `sampler_vocab < vocab`, open-vocabulary
/// `top_k == 0` (certified and uncertified fallback), and host-fallback (`top_k > 20`, capture).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn device_sampled_requests_match_host_sampler_token_for_token() {
    use std::time::Instant;

    use super::serve::RaonStep;
    use crate::family::sampler::{Sampler, SamplingParams, open_draws};
    use crate::family::session::TokenStepper;

    let path = model_path();
    require_device("device_sampled_requests_match_host_sampler_token_for_token");
    let device = Raon1Device::load(&path, Some(2048), &mut |_| {}).expect("device load");
    let vocab = device.vocab();
    let narrow_vocab = vocab - 17;
    let mut step = RaonStep::over(device).unwrap();
    let prompt = &PROMPT[..];
    let steps = 16usize;

    let cases = [
        (
            "bounded_k20",
            SamplingParams::new(0.8, 0.9, 20).unwrap(),
            42u64,
            vocab,
            false,
            false,
        ),
        (
            "bounded_narrow",
            SamplingParams::new(0.8, 0.9, 10).unwrap(),
            13u64,
            narrow_vocab,
            false,
            false,
        ),
        (
            "open_p95",
            SamplingParams::new(0.8, 0.95, 0).unwrap(),
            42u64,
            vocab,
            false,
            false,
        ),
        (
            "open_narrow",
            SamplingParams::new(0.8, 0.95, 0).unwrap(),
            19u64,
            narrow_vocab,
            false,
            false,
        ),
        (
            "open_hot_fallback",
            SamplingParams::new(2.0, 1.0, 0).unwrap(),
            7u64,
            vocab,
            false,
            true,
        ),
        (
            "fallback_k50",
            SamplingParams::new(0.8, 0.95, 50).unwrap(),
            99u64,
            vocab,
            false,
            false,
        ),
        (
            "fallback_capture",
            SamplingParams::new(0.8, 0.9, 10).unwrap(),
            55u64,
            vocab,
            true,
            false,
        ),
    ];

    for (label, params, seed, svocab, arm_capture, expect_fallback) in cases {
        // Host reference via full logits readback + Sampler::sample.
        step.reset().expect("reset host");
        step.feed_rows(&prompt[..prompt.len() - 1])
            .expect("prefill host");
        let mut host_sampler = Sampler::new(params, seed);
        let host_cap = arm_capture.then(|| host_sampler.arm_capture(4));
        let mut tok = *prompt.last().unwrap();
        let mut want = Vec::with_capacity(steps);
        let t_host = Instant::now();
        for _ in 0..steps {
            let logits = step.logits(tok).expect("logits");
            tok = host_sampler.sample(&logits[..svocab]).expect("host sample");
            want.push(tok);
        }
        let host_s = t_host.elapsed().as_secs_f64();

        // Device shortlist / certificate path via TokenStepper::next_token.
        let (draws0, fallbacks0) = open_draws::counts();
        step.reset().expect("reset dev");
        step.feed_rows(&prompt[..prompt.len() - 1])
            .expect("prefill dev");
        let mut dev_sampler = Sampler::new(params, seed);
        let dev_cap = arm_capture.then(|| dev_sampler.arm_capture(4));
        let mut tok = *prompt.last().unwrap();
        let mut got = Vec::with_capacity(steps);
        let t_dev = Instant::now();
        for _ in 0..steps {
            tok = step
                .next_token(tok, &mut dev_sampler, svocab)
                .expect("next_token");
            got.push(tok);
        }
        let dev_s = t_dev.elapsed().as_secs_f64();
        let (draws1, fallbacks1) = open_draws::counts();
        let (draws_d, fallbacks_d) = (draws1 - draws0, fallbacks1 - fallbacks0);

        assert!(
            step.device().decode_replayed(),
            "{label}: decode graph was not replayed"
        );
        assert_eq!(got, want, "{label}: token stream mismatch");
        assert_eq!(
            dev_sampler.rng_state(),
            host_sampler.rng_state(),
            "{label}: rng_state mismatch"
        );
        assert_eq!(
            dev_sampler.first_top2_margin().map(f32::to_bits),
            host_sampler.first_top2_margin().map(f32::to_bits),
            "{label}: first_top2_margin mismatch"
        );
        if let (Some(h), Some(d)) = (host_cap, dev_cap) {
            let (h_len, d_len) = (
                h.lock().unwrap().positions.len(),
                d.lock().unwrap().positions.len(),
            );
            assert_eq!(d_len, h_len, "{label}: capture positions");
            assert_eq!(d_len, 4, "{label}: expected 4 captured positions");
        }
        if !arm_capture && params.top_k() == 0 {
            assert_eq!(draws_d, steps as u64, "{label}: expected open device draws");
            if expect_fallback {
                assert!(
                    fallbacks_d > 0,
                    "{label}: expected uncertified open fallback"
                );
            }
        } else {
            assert_eq!(draws_d, 0, "{label}: unexpected open device draws");
        }
        eprintln!(
            "raon sampled {label}: {steps} tokens match host exact (open_draws={draws_d}, \
             fallbacks={fallbacks_d}) | host {:.1} tok/s ({:.3} s) | device {:.1} tok/s ({:.3} s)",
            steps as f64 / host_s,
            host_s,
            steps as f64 / dev_s,
            dev_s,
        );
    }
}

/// P1 Gates 1–3 for Raon-1 unified `State` (18 DeltaNet recurrent layers + 7 single-plane F16
/// MLA latent planes) with pinned staged snapshots and graph-safe `grow_cells`:
/// 1. Exact MLA (`8,064 B/pos`) + recurrent snapshot byte breakdown and bit-identical round-trip.
/// 2. Bit-identical continuation logits bytes and 16/16 greedy tokens after full `reset()` +
///    `fill_cache` poison + in-place `import_snapshot`.
/// 3. CUDA Graph capture/replay preservation across in-place `import_snapshot` and rollback, plus
///    explicit graph invalidation and bit-identical re-capture/replay across `grow_cells` buffer
///    reallocation.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_state_snapshot_equivalence_graph_replay_and_grow() {
    use crate::family::step::snapshot::PartKind;

    let path = model_path();
    require_device("raon1_state_snapshot_equivalence_graph_replay_and_grow");
    let mut device = Raon1Device::load(&path, Some(2048), &mut |_| {}).expect("device load");
    let vocab = device.vocab();
    assert!(
        device.takes_tokens(),
        "Raon-1 P1 gate expects resident embedding table for CUDA graph replay"
    );

    const PREFIX: usize = 1_200;
    const CONT: usize = 96;
    const STEPS: usize = 16;
    let tokens = synthetic_tokens(PREFIX + CONT);
    let prefix = &tokens[..PREFIX];
    let cont = &tokens[PREFIX..PREFIX + CONT];

    // Warm up both CUDA graphs (Replay::run runs step 1 eagerly, records + replays on step 2).
    device.reset().expect("warmup reset");
    device
        .feed(&PROMPT[..PROMPT.len() - 1], 0, HeadRows::None)
        .expect("warmup prefill");
    device
        .step_decode(*PROMPT.last().unwrap(), PROMPT.len() - 1)
        .expect("warmup decode step 1");
    device
        .step_decode(*PROMPT.last().unwrap(), PROMPT.len())
        .expect("warmup decode step 2 (capture)");
    let _ = device
        .decode_token(*PROMPT.last().unwrap(), PROMPT.len() + 1, vocab)
        .expect("warmup tail step 1");
    let _ = device
        .decode_token(*PROMPT.last().unwrap(), PROMPT.len() + 2, vocab)
        .expect("warmup tail step 2 (capture)");
    assert!(device.decode_replayed(), "decode graph must be recorded");
    assert!(device.token_step_replayed(), "tail graph must be recorded");

    // 1. Live reference run: prefill 1,200 tokens -> export snapshot -> feed 96 cont -> 16 steps.
    device.reset().expect("ref reset");
    device
        .feed(prefix, 0, HeadRows::None)
        .expect("ref prefix feed");
    let snap = device
        .export_snapshot(PREFIX)
        .expect("export Raon-1 snapshot");
    let shape = device.snapshot_shape();
    let mut kv_bytes = 0usize;
    let mut rec_bytes = 0usize;
    let mut key_planes = 0usize;
    let mut val_planes = 0usize;
    for part in shape.parts(PREFIX).expect("shape parts") {
        match part.kind {
            PartKind::Ring | PartKind::Record | PartKind::ExtraFixed => rec_bytes += part.bytes,
            PartKind::Keys | PartKind::IndexKeys | PartKind::WindowKeys => {
                kv_bytes += part.bytes;
                key_planes += 1;
            }
            PartKind::Values | PartKind::WindowValues => {
                kv_bytes += part.bytes;
                val_planes += 1;
            }
        }
    }
    let rows = walk_counts(&device).1 as usize;
    assert_eq!(
        key_planes, rows,
        "Raon-1 must export {rows} single-plane MLA caches"
    );
    assert_eq!(
        val_planes, 0,
        "MLA single-plane caches have no separate V plane"
    );
    assert_eq!(
        kv_bytes,
        PREFIX * rows * 1_152,
        "exact MLA bytes (1,152 B/pos each)"
    );
    assert_eq!(
        snap.payload_bytes() as usize,
        kv_bytes + rec_bytes,
        "snapshot payload bytes must equal MLA + recurrent bytes"
    );
    assert_eq!(
        device.snapshot_bytes(PREFIX).expect("snapshot_bytes"),
        kv_bytes + rec_bytes
    );

    let capture_cont = |dev: &mut Raon1Device| -> (Vec<u8>, Vec<u32>, Vec<u8>) {
        // Two step_decode calls (at cont - 2 and cont - 1) exercise both warmup + graph capture/replay
        // of decode_replay even after grow_cells invalidation, followed by 15 decode_token steps.
        dev.feed(&cont[..CONT - 2], PREFIX, HeadRows::None)
            .expect("cont prefill");
        dev.step_decode(cont[CONT - 2], PREFIX + CONT - 2)
            .expect("cont step_decode 1");
        dev.step_decode(cont[CONT - 1], PREFIX + CONT - 1)
            .expect("cont boundary logits (step_decode 2)");
        let boundary_logits = dev.last_logits_bytes().expect("boundary logits bytes");
        let next0 = top_k(&read_rows(&boundary_logits, vocab)[0], 1)[0] as u32;
        let mut out = Vec::with_capacity(STEPS);
        out.push(next0);
        let mut tok = next0;
        for step_idx in 1..STEPS {
            tok = dev
                .decode_token(tok, PREFIX + CONT - 1 + step_idx, vocab)
                .expect("greedy decode_token");
            out.push(tok);
        }
        let final_logits = dev.last_logits_bytes().expect("final logits bytes");
        (boundary_logits, out, final_logits)
    };
    let (golden_boundary, golden_tokens, golden_final) = capture_cont(&mut device);

    // 2. Poison entire device state (reset + fill_cache) -> in-place import_snapshot -> verify
    //    bit-identical re-export, preserved CUDA graphs, and bit-identical continuation logits.
    device.reset().expect("wipe reset");
    device
        .fill_cache(0, [0xDE, 0xAD])
        .expect("poison MLA cache before import");
    device
        .import_snapshot(&snap)
        .expect("in-place import_snapshot");
    assert!(
        device.decode_replayed() && device.token_step_replayed(),
        "in-place import_snapshot must preserve recorded CUDA graphs without re-capture"
    );
    let re_exported = device
        .export_snapshot(PREFIX)
        .expect("re-export after import");
    assert_eq!(
        re_exported.buffer(),
        snap.buffer(),
        "re-exported MLA + recurrent snapshot must be bit-identical after import"
    );
    let (restored_boundary, restored_tokens, restored_final) = capture_cont(&mut device);
    assert_eq!(
        restored_boundary, golden_boundary,
        "boundary continuation logits diverged after import_snapshot"
    );
    assert_eq!(
        restored_tokens, golden_tokens,
        "16 greedy continuation tokens diverged after import_snapshot"
    );
    assert_eq!(
        restored_final, golden_final,
        "final continuation logits diverged after import_snapshot"
    );

    // 3. Rollback to snap -> grow_cells(2048 -> 4096) -> verify explicit graph invalidation,
    //    bit-identical MLA + recurrent state after reallocation, and bit-identical re-captured
    //    CUDA graph continuation.
    device.reset().expect("pre-grow reset");
    device
        .import_snapshot(&snap)
        .expect("rollback before grow_cells");
    device
        .grow_cells(4_096, PREFIX)
        .expect("grow_cells 2048 -> 4096");
    assert_eq!(device.cells(), 4_096);
    assert!(
        !device.decode_replayed() && !device.token_step_replayed(),
        "grow_cells must invalidate recorded CUDA graphs before releasing old state buffers"
    );
    let grown_snap = device
        .export_snapshot(PREFIX)
        .expect("export after grow_cells");
    assert_eq!(
        grown_snap.buffer(),
        snap.buffer(),
        "MLA + recurrent state must remain bit-identical across grow_cells reallocation"
    );
    let (grown_boundary, grown_tokens, grown_final) = capture_cont(&mut device);
    assert!(
        device.decode_replayed() && device.token_step_replayed(),
        "CUDA graphs must re-capture and replay cleanly after grow_cells"
    );
    assert_eq!(
        grown_boundary, golden_boundary,
        "boundary continuation logits diverged after grow_cells"
    );
    assert_eq!(
        grown_tokens, golden_tokens,
        "16 greedy continuation tokens diverged after grow_cells"
    );
    assert_eq!(
        grown_final, golden_final,
        "final continuation logits diverged after grow_cells"
    );
    eprintln!(
        "raon1 P1 Gates 1-3 PASS: prefix={PREFIX} cont={CONT} steps={STEPS} | mla_kv={kv_bytes} B (7 planes) rec={rec_bytes} B | bit-exact restore, rollback, grow_cells (2048->4096), and CUDA graph replay verified"
    );
}

/// A snapshot of another recurrence depth is refused before any byte reaches the card, and the
/// refusal leaves the device's own state bit-identical. The depth is pinned for the session, so
/// the foreign shape is the walk at the other depth over the same layers and cells.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_refuses_a_snapshot_of_another_depth() {
    use super::cuda::{state_layout, visit_layers};
    use crate::family::step::snapshot::{SnapshotShape, StateSnapshot};

    let path = model_path();
    require_device("raon1_refuses_a_snapshot_of_another_depth");
    let mut device = Raon1Device::load(&path, Some(2048), &mut |_| {}).expect("device load");
    device.reset().expect("reset");
    device
        .feed(&PROMPT[..PROMPT.len() - 1], 0, HeadRows::None)
        .expect("prefill");
    let fed = PROMPT.len() - 1;
    let before = device.export_snapshot(fed).expect("export");

    let passes = device
        .loop_account()
        .map_or(1, |account| account["passes"].as_u64().expect("passes")) as usize;
    let other = usize::from(passes == 1) + 1;
    let layers = visit_layers(other);
    let shape = SnapshotShape::from_layout(
        &state_layout(&layers, device.cells()).expect("the other depth's layout"),
        0,
    )
    .expect("the other depth's shape");
    let foreign = StateSnapshot::from_parts(
        shape.clone(),
        fed,
        vec![0u8; shape.bytes(fed).expect("the other depth's bytes")],
    )
    .expect("a well-formed snapshot of the other depth");
    assert_ne!(&shape, &device.snapshot_shape(), "the depths must differ");

    let refusal = device
        .import_snapshot(&foreign)
        .expect_err("a snapshot of another depth must be refused");
    assert!(
        matches!(refusal, crate::EngError::BadRequest(_)),
        "{refusal:?}"
    );
    let after = device
        .export_snapshot(fed)
        .expect("export after the refusal");
    assert_eq!(
        before.buffer(),
        after.buffer(),
        "the refused import must leave the state alone"
    );
    eprintln!(
        "raon1 depth refusal PASS: session depth {passes}, refused a depth-{other} snapshot, state unchanged ({fed} fed)"
    );
}

/// P1 Gates 4–7 for Raon-1 cross-restart NVMe persistence through the production
/// `serial_reuse_gguf_disk` (`SerialDecode` + `StepDiskTier` + `HostStoreDisk`) stack:
/// 4. Cross-restart NVMe recovery (cold RAM + cold GPU) with bit-identical greedy continuation
///    and preserved CUDA Graph replay.
/// 5. Corrupted on-disk MLA object detection (CRC32C/SHA256) with automatic pruning and clean
///    fallback to cold prefill matching golden output.
/// 6. Clean directory/quota footprint and teardown.
/// 7. Measured cross-restart restore TTFT vs cold prefill (configurable via
///    `FIFI_RAON_PERSIST_CTX_TOKENS`, default 8,192).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_nvme_cross_restart_corrupt_fallback_and_ttft_qual() {
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::time::Instant;

    use super::cuda::CHUNK;
    use super::serve::FAMILY;
    use crate::family::executor::{ExecutorOps, GenerationState};
    use crate::family::kv_disk::{KvCacheSettings, free_bytes};
    use crate::family::session::SaveKind;
    use crate::family::step::stepper::serial_reuse_gguf_disk;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let path = model_path();
    require_device("raon1_nvme_cross_restart_corrupt_fallback_and_ttft_qual");

    let ctx_tokens: usize = std::env::var("FIFI_RAON_PERSIST_CTX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8_192);
    assert!(
        ctx_tokens >= 2_048 && ctx_tokens.is_multiple_of(CHUNK),
        "FIFI_RAON_PERSIST_CTX_TOKENS must be a multiple of CHUNK={CHUNK} >= 2048, got {ctx_tokens}"
    );
    const DELTA_TOKENS: usize = 128;
    const GEN_TOKENS: u32 = 32;
    let quota_bytes: u64 = 12u64 << 30;
    let nvme_root: PathBuf = std::env::var_os("FIFI_RAON_PERSIST_NVME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "fifi-raon1-persist-{ctx_tokens}-{}",
                std::process::id()
            ))
        });
    if nvme_root.exists() {
        std::fs::remove_dir_all(&nvme_root).expect("clean stale nvme_root");
    }
    let parent_probe = nvme_root.parent().unwrap_or_else(|| Path::new("/"));
    std::fs::create_dir_all(parent_probe).expect("create parent dir");
    let free_before = free_bytes(parent_probe).expect("statvfs free before");
    let kv_settings = KvCacheSettings {
        enabled: Some(true),
        dir: Some(nvme_root.clone()),
        quota_bytes: Some(quota_bytes),
    };

    let bundle = bundle_from_gguf(&path).expect("raon1 gguf tokenizer");
    let tok = bundle.tokenizer();
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = usize::try_from(bundle.vocab_size()).expect("vocab usize");

    // Deterministic prompt of `ctx_tokens + DELTA_TOKENS` tokens.
    let all_tokens = synthetic_tokens(ctx_tokens + DELTA_TOKENS);
    let save_key = &all_tokens[..ctx_tokens];
    let cache_rows = (ctx_tokens + DELTA_TOKENS + GEN_TOKENS as usize + 256).next_multiple_of(256);

    let open_exec = || {
        let model =
            Raon1Device::load(&path, Some(cache_rows), &mut |_| {}).expect("load Raon1Device");
        let (cells, header, pos_enc) = (
            model.cells(),
            model.weights_header().clone(),
            model.position_encoding(),
        );
        serial_reuse_gguf_disk(
            model,
            eos.clone(),
            vocab,
            cells,
            CHUNK,
            FAMILY,
            "step.raon1",
            Some(&kv_settings),
            true,
            &path,
            &header,
            &text_identity,
            &pos_enc,
            format!(
                "raon1-cuda-f16-mla; {}",
                crate::kernels::cuda::numeric_switches()
            ),
        )
        .expect("serial_reuse_gguf_disk")
    };

    let walk_bytes = |dir: &Path| -> u64 {
        fn rec(p: &Path, acc: &mut u64) {
            let Ok(rd) = std::fs::read_dir(p) else { return };
            for e in rd.flatten() {
                let path = e.path();
                if let Ok(m) = std::fs::symlink_metadata(&path) {
                    if m.is_dir() {
                        rec(&path, acc);
                    } else if m.is_file() {
                        *acc += m.len();
                    }
                }
            }
        }
        let mut total = 0u64;
        rec(dir, &mut total);
        total
    };

    let run_decode = |exec: &mut crate::family::executor::SerialDecode<super::serve::RaonStep>,
                      st: &mut crate::family::session::DecodeSession|
     -> (f64, Vec<u32>) {
        let mut gstate =
            GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(GEN_TOKENS);
        let mut out = Vec::with_capacity(GEN_TOKENS as usize);
        let mut first_ms = 0.0f64;
        loop {
            let t0 = Instant::now();
            let batch = exec.decode(st, &mut gstate).expect("decode");
            if out.is_empty() {
                first_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        (first_ms, out)
    };

    // -------------------------------------------------------------------------
    // Phase 1: Cold prefill -> save lattice checkpoint -> drain to NVMe -> restart
    // -------------------------------------------------------------------------
    let (cold_prefill_ms, cold_ttft_ms, drain_ms, snap_bytes, disk_bytes, golden_tokens) = {
        let (mut exec, mut st) = open_exec();
        assert!(
            exec.disk_tier_stats().is_some(),
            "Raon-1 StepDiskTier must open on NVMe"
        );
        // Short warmup so CUDA graph is recorded before measuring cold TTFT.
        exec.reset(&mut st).expect("warmup reset");
        exec.prefill(&mut st, &PROMPT).expect("warmup prefill");
        let _ = run_decode(&mut exec, &mut st);

        exec.reset(&mut st).expect("cold reset");
        let pf0 = Instant::now();
        for chunk in save_key.chunks(CHUNK) {
            exec.prefill(&mut st, chunk).expect("cold prefill chunk");
        }
        let cold_prefix_ms = pf0.elapsed().as_secs_f64() * 1000.0;
        let snap_bytes = exec
            .step()
            .device()
            .snapshot_bytes(ctx_tokens)
            .expect("snapshot_bytes");
        let saved = exec
            .save_prefix(&st, save_key, SaveKind::Tip)
            .expect("save_prefix Tip");
        assert!(saved, "Raon-1 lattice save_prefix must succeed");

        let d0 = Instant::now();
        exec.background_drain();
        let drain_ms = d0.elapsed().as_secs_f64() * 1000.0;

        // Finish full prompt delta and capture golden greedy tokens.
        exec.prefill(&mut st, &all_tokens[ctx_tokens..])
            .expect("cold delta prefill");
        let cold_prefill_ms = pf0.elapsed().as_secs_f64() * 1000.0 - drain_ms;
        let (first_ms, golden_tokens) = run_decode(&mut exec, &mut st);
        let cold_ttft_ms = cold_prefill_ms + first_ms;
        let stats = exec.disk_tier_stats().expect("disk stats");
        assert!(
            stats.spills >= 1,
            "expected >= 1 checkpoint spilled to NVMe, got {stats:?}"
        );
        let disk_bytes = walk_bytes(&nvme_root);
        assert!(
            disk_bytes <= quota_bytes,
            "disk bytes {disk_bytes} exceeded quota {quota_bytes}"
        );
        eprintln!(
            "Raon-1 Phase 1: ctx={ctx_tokens} cold_prefix={:.2}s cold_ttft={:.2}s | snap={:.2} MiB disk={:.2} MiB (amp={:.4}x) drain={:.1}ms",
            cold_prefix_ms / 1000.0,
            cold_ttft_ms / 1000.0,
            snap_bytes as f64 / (1024.0 * 1024.0),
            disk_bytes as f64 / (1024.0 * 1024.0),
            disk_bytes as f64 / snap_bytes as f64,
            drain_ms,
        );
        (
            cold_prefill_ms,
            cold_ttft_ms,
            drain_ms,
            snap_bytes,
            disk_bytes,
            golden_tokens,
        )
    };

    // -------------------------------------------------------------------------
    // Phase 2: Full cold restart -> verified NVMe restore -> exact continuation
    // -------------------------------------------------------------------------
    let (restore_ms, delta_prefill_ms, restored_ttft_ms, graph_replayed) = {
        let (mut exec, mut st) = open_exec();
        exec.reset(&mut st).expect("restart reset");
        let r0 = Instant::now();
        let covered = exec
            .restore_prefix_under(&mut st, &all_tokens, all_tokens.len())
            .expect("cross-restart restore_prefix_under");
        let restore_ms = r0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            covered, ctx_tokens,
            "cross-restart NVMe restore must cover all {ctx_tokens} prefix tokens, got {covered}"
        );
        let dp0 = Instant::now();
        exec.prefill(&mut st, &all_tokens[covered..])
            .expect("delta prefill after restart");
        let delta_prefill_ms = dp0.elapsed().as_secs_f64() * 1000.0;
        let (first_ms, restored_tokens) = run_decode(&mut exec, &mut st);
        let restored_ttft_ms = restore_ms + delta_prefill_ms + first_ms;
        let graph_replayed = exec.step().device().token_step_replayed();
        assert!(
            graph_replayed,
            "Raon-1 CUDA tail graph must replay after cross-restart NVMe restore"
        );
        assert_eq!(
            restored_tokens, golden_tokens,
            "Raon-1 cross-restart NVMe continuation diverged from golden"
        );
        let stats = exec.disk_tier_stats().expect("disk stats");
        assert!(
            stats.promotions >= 1,
            "expected >= 1 NVMe promotion on restart, got {stats:?}"
        );
        (
            restore_ms,
            delta_prefill_ms,
            restored_ttft_ms,
            graph_replayed,
        )
    };

    // -------------------------------------------------------------------------
    // Phase 3: Corrupt stored MLA object on disk -> verify CRC32C/SHA256 reject
    //          + clean fallback to cold prefill matching golden tokens
    // -------------------------------------------------------------------------
    let objects_dir = nvme_root.join("objects");
    let mut objects: Vec<(u64, PathBuf)> = std::fs::read_dir(&objects_dir)
        .expect("list raon1 objects")
        .flatten()
        .map(|e| e.path())
        .filter_map(|p| std::fs::metadata(&p).ok().map(|m| (m.len(), p)))
        .collect();
    objects.sort_by_key(|(len, _)| *len);
    let (obj_len, victim) = objects.pop().expect("at least one stored Raon-1 object");
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&victim)
            .expect("open victim object");
        let mut b = [0u8; 1];
        f.read_exact_at(&mut b, obj_len / 2).expect("read byte");
        b[0] ^= 0x40;
        f.write_all_at(&b, obj_len / 2).expect("flip byte");
        f.sync_all().expect("sync corrupt object");
    }
    {
        let (mut exec, mut st) = open_exec();
        exec.reset(&mut st).expect("corrupt-phase reset");
        let covered = exec
            .restore_prefix_under(&mut st, &all_tokens, all_tokens.len())
            .expect("corrupt restore must fall back cleanly without error");
        assert_eq!(
            covered, 0,
            "corrupted Raon-1 NVMe entry must be rejected (covered=0), got {covered}"
        );
        for chunk in all_tokens.chunks(CHUNK) {
            exec.prefill(&mut st, chunk)
                .expect("cold fallback prefill chunk");
        }
        let (_, fallback_tokens) = run_decode(&mut exec, &mut st);
        assert_eq!(
            fallback_tokens, golden_tokens,
            "cold fallback after corrupted Raon-1 checkpoint diverged from golden"
        );
    }

    // -------------------------------------------------------------------------
    // Phase 4: Clean teardown & report
    // -------------------------------------------------------------------------
    std::fs::remove_dir_all(&nvme_root).expect("remove nvme_root");
    assert!(!nvme_root.exists());
    let free_after = free_bytes(nvme_root.parent().unwrap_or_else(|| Path::new("/")))
        .expect("statvfs free after");
    let speedup = cold_ttft_ms / restored_ttft_ms.max(1e-6);
    eprintln!(
        "=== Raon-1 P1 Gates 4-7 PASS (ctx={ctx_tokens}) ===\n\
         Cold TTFT: {:.2} s (prefill={:.2} s) | Restored TTFT: {:.3} s ({speedup:.2}x faster) [nvme+h2d={restore_ms:.1} ms + delta={delta_prefill_ms:.1} ms]\n\
         Snap={:.2} MiB | Disk={:.2} MiB (amp={:.4}x) | Drain={drain_ms:.1} ms | Graph={graph_replayed} | Corrupt fallback=exact ({GEN_TOKENS}/{GEN_TOKENS})\n\
         NVMe free: before={:.2} GiB after={:.2} GiB",
        cold_ttft_ms / 1000.0,
        cold_prefill_ms / 1000.0,
        restored_ttft_ms / 1000.0,
        snap_bytes as f64 / (1024.0 * 1024.0),
        disk_bytes as f64 / (1024.0 * 1024.0),
        disk_bytes as f64 / snap_bytes as f64,
        free_before as f64 / (1024.0 * 1024.0 * 1024.0),
        free_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    if let Ok(out_path) = std::env::var("FIFI_RAON_PERSIST_OUT") {
        let report = serde_json::json!({
            "family": "raon1",
            "ctx_tokens": ctx_tokens,
            "delta_tokens": DELTA_TOKENS,
            "gen_tokens": GEN_TOKENS,
            "snapshot_bytes": snap_bytes,
            "disk_bytes": disk_bytes,
            "write_amplification": disk_bytes as f64 / snap_bytes as f64,
            "cold_prefill_ms": cold_prefill_ms,
            "cold_ttft_ms": cold_ttft_ms,
            "drain_ms": drain_ms,
            "restore_nvme_and_h2d_ms": restore_ms,
            "delta_prefill_ms": delta_prefill_ms,
            "restored_ttft_ms": restored_ttft_ms,
            "speedup_vs_cold": speedup,
            "cuda_graph_replayed": graph_replayed,
            "exact_restart_match": true,
            "corrupt_rejected_and_cold_fallback_exact": true,
            "nvme_free_before_bytes": free_before,
            "nvme_free_after_bytes": free_after,
        });
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write raon1 persistence report");
        eprintln!("wrote raon1 persistence report to {out_path}");
    }
}

/// Full served NVMe prefix persistence and cold-restart parity through `start_raon1_engine` +
/// `StepDiskTier` (`step-state-v2`): Engine 1 spills a 2,048-token MLA + RDA state snapshot to
/// disk and shuts down; Engine 2 starts cold on the same directory, promotes the snapshot from
/// NVMe (`PrefixSource::Disk`) with bit-exact greedy decode parity against a cold run, and warms
/// host RAM so a subsequent turn restores directly from memory (`PrefixSource::Pinned`).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn a_restart_restores_raon_from_nvme_with_exact_bits_and_replays_decode() {
    use std::time::Instant;

    use super::serve::start_raon1_engine;
    use crate::family::executor::GenerationState;
    use crate::family::kv_disk::KvCacheSettings;
    use crate::sched::job::{Job, JobEvent, JobUsage, PrefixSource};
    use crate::sched::worker::Engine;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_lone_gguf;

    const TAIL: usize = 4;
    const DECODED: u32 = 12;

    let path = model_path();
    require_device("a_restart_restores_raon_from_nvme_with_exact_bits_and_replays_decode");
    let cache_dir = tempfile::tempdir().expect("tempdir");
    let kv_dir = cache_dir.path().join("kv");
    let kv_settings = KvCacheSettings {
        enabled: Some(true),
        dir: Some(kv_dir.clone()),
        quota_bytes: Some(2 << 30),
    };
    let bundle = bundle_from_lone_gguf(&path).expect("bundle");
    let vocab = bundle.vocab_size() as usize;

    let first = reuse_ids(2_600, 11, vocab);
    let mut second = first[..2_300].to_vec();
    second.extend(reuse_ids(300, 22, vocab));
    let mut third = first[..2_048].to_vec();
    third.extend(reuse_ids(320, 33, vocab));

    let submit =
        |engine: &Engine, prompt: &[u32], boundary: Option<usize>| -> (Vec<u32>, JobUsage, f64) {
            let decoder = IncrementalDecoder::new(bundle.tokenizer());
            let generation = GenerationState::new(decoder).with_max_tokens(DECODED);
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

    // Cold reference engine (`prefix_reuse = false`): run `second` and `third` with the same
    // boundary marks used on `started2` so every prefill chunk matches the restored runs.
    let started0 = start_raon1_engine(
        &path,
        Some(4_096),
        bundle_from_lone_gguf(&path).expect("bundle 0"),
        None,
        false,
        None,
    )
    .expect("start cold reference engine");
    let _ = submit(&started0.engine, &reuse_ids(8, 99, vocab), None);
    let (cold_second_tokens, cold_second_usage, cold_ttft) =
        submit(&started0.engine, &second, Some(second.len() - TAIL));
    assert_eq!(cold_second_usage.reused_tokens, 0);
    assert_eq!(cold_second_tokens.len(), DECODED as usize);

    let (cold_third_tokens, cold_third_usage, _) =
        submit(&started0.engine, &third, Some(third.len() - TAIL));
    assert_eq!(cold_third_usage.reused_tokens, 0);
    drop(started0.engine.shutdown());

    // Engine 1: run marked `first` to persist the 2,048-token Block checkpoint to NVMe on
    // graceful shutdown.
    let started1 = start_raon1_engine(
        &path,
        Some(4_096),
        bundle_from_lone_gguf(&path).expect("bundle 1"),
        Some(kv_settings.clone()),
        true,
        None,
    )
    .expect("start engine 1");
    let (_, first_usage, _) = submit(&started1.engine, &first, Some(first.len() - TAIL));
    assert_eq!(first_usage.reused_tokens, 0);
    drop(started1.engine.shutdown());

    assert!(
        kv_dir.join("objects").is_dir(),
        "expected persisted step-state-v2 objects in {}",
        kv_dir.display()
    );

    // Engine 2: fresh cold start with empty RAM PrefixStore; Turn 1 restores 2,048 tokens from
    // NVMe (`PrefixSource::Disk`), and Turn 2 hits warmed RAM (`PrefixSource::Pinned`).
    let started2 = start_raon1_engine(
        &path,
        Some(4_096),
        bundle_from_lone_gguf(&path).expect("bundle 2"),
        Some(kv_settings),
        true,
        None,
    )
    .expect("start engine 2");
    let (nvme_tokens, nvme_usage, nvme_ttft) =
        submit(&started2.engine, &second, Some(second.len() - TAIL));
    assert_eq!(nvme_usage.reused_tokens, 2_048, "NVMe restore reused count");
    let nvme_prefix = nvme_usage.prefix.expect("prefix report on disk tier");
    assert_eq!(nvme_prefix.tier.source, PrefixSource::Disk);
    assert!(nvme_prefix.tier.disk_bytes > 0);
    assert_eq!(
        nvme_tokens, cold_second_tokens,
        "NVMe-restored decode tokens must match cold start bit-for-bit"
    );

    let (ram_tokens, ram_usage, ram_ttft) =
        submit(&started2.engine, &third, Some(third.len() - TAIL));
    assert_eq!(ram_usage.reused_tokens, 2_048, "RAM warmup reused count");
    let ram_prefix = ram_usage.prefix.expect("prefix report on warmed RAM");
    assert_eq!(ram_prefix.tier.source, PrefixSource::Pinned);
    assert_eq!(ram_prefix.tier.disk_bytes, 0);
    assert_eq!(
        ram_tokens, cold_third_tokens,
        "warmed-RAM decode tokens must match cold start bit-for-bit"
    );

    eprintln!(
        "raon nvme restart: reused=2048/{} | cold_ttft={:.3}s nvme_ttft={:.3}s ({} B) ram_ttft={:.3}s",
        second.len(),
        cold_ttft,
        nvme_ttft,
        nvme_prefix.tier.disk_bytes,
        ram_ttft,
    );
    drop(started2.engine.shutdown());
}

/// P3 Gates 1-6 for pooled Raon-1 multi-session serving over shared `PooledSessions` +
/// `PooledStepHost` (no separate Raon scheduler):
/// - Exact isolation of 3 concurrent sessions' 7 MLA planes and 18 DeltaNet recurrent states.
/// - Cell zeroing on part creation and reassignment.
/// - Graph-safe `grow_part` across `1024 -> 2048` cells while sibling sessions remain live.
/// - Accurate per-session device memory accounting (`part_bytes_at`).
/// - Safe mid-decode cancellation of one parked session while siblings finish bit-identically.
/// - Bit-exact parity of concurrent interleaved decoding against sequential solo execution.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_pooled_sessions_isolation_growth_cancel_and_parity() {
    use super::cuda::{CHUNK, Raon1Part};
    use super::serve::FAMILY;
    use crate::family::executor::{ExecutorOps, GenerationState};
    use crate::family::pooled_sessions::{PooledSession, PooledSessions};
    use crate::family::step::pooled_host::{PooledStepHost, pooled_reuse_gguf_disk};
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let path = model_path();
    require_device("raon1_pooled_sessions_isolation_growth_cancel_and_parity");

    let bundle = bundle_from_gguf(&path).expect("raon1 gguf tokenizer");
    let tok = bundle.tokenizer();
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = usize::try_from(bundle.vocab_size()).expect("vocab usize");

    const CEILING: usize = 8_192;
    const STEPS: u32 = 16;
    let prompt_a = reuse_ids(600, 101, vocab);
    // Prompt B exceeds `INITIAL_CELLS` (1024) to force `grow_part` while sibling sessions are live.
    let prompt_b = reuse_ids(1_400, 202, vocab);
    let prompt_c = reuse_ids(450, 303, vocab);

    let model = Raon1Device::load_pooled(&path, Some(CEILING), &mut |_| {})
        .expect("load_pooled Raon1Device");
    assert_eq!(model.ceiling_cells(), CEILING);
    assert_eq!(model.cells(), crate::family::cell_pool::INITIAL_CELLS);
    // Verify exact per-session device memory accounting: DeltaNet states of 2,805,760 B each +
    // cells * (MLA rows * 1,152 B) + 32 B params.
    let (deltas, rows) = walk_counts(&model);
    let bytes_1k = model.part_bytes_at(1_024);
    let bytes_4k = model.part_bytes_at(4_096);
    assert_eq!(
        bytes_4k - bytes_1k,
        3_072 * rows * 1_152,
        "part_bytes_at delta must match {rows} single-plane F16 MLA rows (1,152 B/pos each)"
    );
    assert_eq!(
        bytes_1k,
        deltas * 2_805_760 + 1_024 * rows * 1_152 + 32,
        "part_bytes_at(1024) must equal {deltas} DeltaNet states + 1024 * {rows} MLA rows + StepParams"
    );

    let header = model.weights_header().clone();
    let pos_enc = model.position_encoding();
    let (mut exec, mut s0) = pooled_reuse_gguf_disk(
        model,
        eos,
        vocab,
        CHUNK,
        4,
        false,
        FAMILY,
        "step.raon1",
        None,
        false,
        &path,
        &header,
        &text_identity,
        &pos_enc,
        format!(
            "raon1-cuda-f16-mla; {}",
            crate::kernels::cuda::numeric_switches()
        ),
    )
    .expect("pooled_reuse_gguf_disk");
    assert_eq!(exec.max_seqs(), 4);

    let run_solo = |exec: &mut PooledSessions<PooledStepHost<Raon1Device>>,
                    st: &mut PooledSession<Raon1Part>,
                    prompt: &[u32],
                    piece: usize|
     -> Vec<u32> {
        exec.reset_for_request(st, prompt.len(), Some(STEPS), false)
            .expect("solo reset_for_request");
        for chunk in prompt.chunks(piece) {
            exec.prefill(st, chunk).expect("solo prefill");
        }
        let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
        let mut out = Vec::with_capacity(STEPS as usize);
        loop {
            let batch = exec.decode(st, &mut g).expect("solo decode");
            out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(out.len(), STEPS as usize);
        out
    };

    // 1. Sequential solo reference outputs for A, B, and C using the exact same prefill chunk
    //    boundaries as the concurrent interleaved run below.
    let golden_a = run_solo(&mut exec, &mut s0, &prompt_a, 300);
    let golden_b = run_solo(&mut exec, &mut s0, &prompt_b, CHUNK);
    let golden_c = run_solo(&mut exec, &mut s0, &prompt_c, 225);

    // 2. Concurrent interleaved execution across 3 sessions (s0=A, s1=B growing >1024, s2=C).
    let mut s1 = exec.new_session().expect("new_session s1");
    let mut s2 = exec.new_session().expect("new_session s2");

    exec.reset_for_request(&mut s0, prompt_a.len(), Some(STEPS), false)
        .expect("reset s0");
    exec.reset_for_request(&mut s1, prompt_b.len(), Some(STEPS), false)
        .expect("reset s1 (triggers grow_part)");
    exec.reset_for_request(&mut s2, prompt_c.len(), Some(STEPS), false)
        .expect("reset s2");

    // Interleave prefill chunks across all three sessions.
    exec.prefill(&mut s0, &prompt_a[..300]).expect("s0 pf 1");
    exec.prefill(&mut s1, &prompt_b[..CHUNK]).expect("s1 pf 1");
    exec.prefill(&mut s2, &prompt_c[..225]).expect("s2 pf 1");
    exec.prefill(&mut s0, &prompt_a[300..]).expect("s0 pf 2");
    exec.prefill(&mut s1, &prompt_b[CHUNK..]).expect("s1 pf 2");
    exec.prefill(&mut s2, &prompt_c[225..]).expect("s2 pf 2");

    let mut ga = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
    let mut gb = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
    let mut gc = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
    let (mut out_a, mut out_b, mut out_c_partial) = (Vec::new(), Vec::new(), Vec::new());

    // Step all 3 sessions concurrently for 6 decode windows, then cancel/drop s2 mid-decode.
    for _ in 0..6 {
        let mut sess = [&mut s0, &mut s1, &mut s2];
        let mut gens = [&mut ga, &mut gb, &mut gc];
        let res = exec.decode_window(&mut sess, &mut gens).expect("window 3");
        out_a.extend(res[0].as_ref().expect("a step").tokens.iter().copied());
        out_b.extend(res[1].as_ref().expect("b step").tokens.iter().copied());
        out_c_partial.extend(res[2].as_ref().expect("c step").tokens.iter().copied());
    }
    assert_eq!(
        out_c_partial.as_slice(),
        &golden_c[..out_c_partial.len()],
        "s2 partial concurrent tokens must match solo golden C before cancellation"
    );
    // Cancel s2 mid-decode and drop its session + lease.
    exec.boundary(&mut s2);
    drop(s2);

    // Continue s0 and s1 concurrently to completion.
    while out_a.len() < STEPS as usize || out_b.len() < STEPS as usize {
        let mut sess = [&mut s0, &mut s1];
        let mut gens = [&mut ga, &mut gb];
        let res = exec.decode_window(&mut sess, &mut gens).expect("window 2");
        out_a.extend(res[0].as_ref().expect("a tail").tokens.iter().copied());
        out_b.extend(res[1].as_ref().expect("b tail").tokens.iter().copied());
    }
    assert_eq!(
        out_a, golden_a,
        "concurrent pooled Session A diverged from sequential solo golden A"
    );
    assert_eq!(
        out_b, golden_b,
        "concurrent pooled Session B (grown >1024) diverged from sequential solo golden B"
    );

    // 3. Reassignment & cell zeroing gate: open a fresh session s3 reusing freed cells and run C.
    let mut s3 = exec.new_session().expect("new_session s3 after cancel");
    let out_c_reassigned = run_solo(&mut exec, &mut s3, &prompt_c, 225);
    assert_eq!(
        out_c_reassigned, golden_c,
        "reassigned session s3 diverged from solo golden C (stale MLA or DeltaNet contamination)"
    );

    drop(s3);
    drop(s1);
    drop(s0);
    eprintln!(
        "raon1 P3 Gates 1-6 PASS: 3-way concurrent isolation, grow_part (1024->2048), mid-decode cancel, cell zeroing on reassignment, exact part_bytes_at ({bytes_1k} B @ 1K, {bytes_4k} B @ 4K), and bit-exact parity verified"
    );
}

/// P3 Gate 7: Concurrent Session A decode ITL vs paired solo baseline while Session B restores a
/// persisted checkpoint (`FIFI_RAON_POOLED_CTX_TOKENS`, default 8,192; supports 262,144) across a
/// cold restart via background async NVMe `O_DIRECT` read + incremental copy-stream H2D transfer,
/// plus cancellation of an in-flight async H2D restore.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_pooled_concurrent_nvme_restore_and_itl_qual() {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::cuda::CHUNK;
    use super::serve::FAMILY;
    use crate::family::executor::{AsyncDiskPromoteStart, ExecutorOps, GenerationState};
    use crate::family::kv_disk::{KvCacheSettings, free_bytes};
    use crate::family::session::SaveKind;
    use crate::family::step::pooled_host::pooled_reuse_gguf_disk;
    use crate::family::step::stepper::serial_reuse_gguf_disk;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let path = model_path();
    require_device("raon1_pooled_concurrent_nvme_restore_and_itl_qual");

    let ctx_tokens: usize = std::env::var("FIFI_RAON_POOLED_CTX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8_192);
    assert!(
        ctx_tokens >= 2_048 && ctx_tokens.is_multiple_of(CHUNK),
        "FIFI_RAON_POOLED_CTX_TOKENS must be a multiple of CHUNK={CHUNK} >= 2048, got {ctx_tokens}"
    );

    const DELTA_TOKENS: usize = 128;
    const GEN_B_TOKENS: u32 = 32;
    const PROMPT_A_LEN: usize = 512;
    const BASELINE_ITL_TOKENS: u32 = 128;
    const CONCURRENT_A_MAX_TOKENS: u32 = 512;
    let quota_bytes: u64 = 12u64 << 30;
    let nvme_root: PathBuf = std::env::var_os("FIFI_RAON_POOLED_NVME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "fifi-raon1-pooled-{ctx_tokens}-{}",
                std::process::id()
            ))
        });
    if nvme_root.exists() {
        std::fs::remove_dir_all(&nvme_root).expect("clean stale pooled nvme_root");
    }
    let parent_probe = nvme_root.parent().unwrap_or_else(|| Path::new("/"));
    std::fs::create_dir_all(parent_probe).expect("create parent dir");
    let free_before = free_bytes(parent_probe).expect("statvfs free before");
    let kv_settings = KvCacheSettings {
        enabled: Some(true),
        dir: Some(nvme_root.clone()),
        quota_bytes: Some(quota_bytes),
    };

    let bundle = bundle_from_gguf(&path).expect("raon1 gguf tokenizer");
    let tok = bundle.tokenizer();
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = usize::try_from(bundle.vocab_size()).expect("vocab usize");

    let prompt_b = synthetic_tokens(ctx_tokens + DELTA_TOKENS);
    let save_key_b = &prompt_b[..ctx_tokens];
    let prompt_a = reuse_ids(PROMPT_A_LEN, 777, vocab);

    // Reserve pool ceiling large enough for Session A (1,024 cells) + Session B (ctx + delta + gen).
    let serial_cells =
        (ctx_tokens + DELTA_TOKENS + GEN_B_TOKENS as usize + 256).next_multiple_of(256);
    let pooled_ceiling = (ctx_tokens + 4_096).next_multiple_of(1_024);

    let pct = |samples: &[f64], p: f64| -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut v = samples.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
        v[idx.min(v.len() - 1)]
    };

    // -------------------------------------------------------------------------
    // Phase 1: Persist `ctx_tokens` checkpoint via single-session `serial_reuse_gguf_disk`
    // (also validates cross-mode checkpoint compatibility with pooled Raon-1).
    // -------------------------------------------------------------------------
    let (golden_b, snap_bytes, drain_ms) = {
        let model = Raon1Device::load(&path, Some(serial_cells), &mut |_| {})
            .expect("load serial Raon1Device");
        let (cells, header, pos_enc) = (
            model.cells(),
            model.weights_header().clone(),
            model.position_encoding(),
        );
        let (mut exec, mut st) = serial_reuse_gguf_disk(
            model,
            eos.clone(),
            vocab,
            cells,
            CHUNK,
            FAMILY,
            "step.raon1",
            Some(&kv_settings),
            true,
            &path,
            &header,
            &text_identity,
            &pos_enc,
            format!(
                "raon1-cuda-f16-mla; {}",
                crate::kernels::cuda::numeric_switches()
            ),
        )
        .expect("serial_reuse_gguf_disk");

        exec.reset(&mut st).expect("p1 reset");
        for chunk in save_key_b.chunks(CHUNK) {
            exec.prefill(&mut st, chunk).expect("p1 prefill");
        }
        let snap_bytes = exec
            .step()
            .device()
            .snapshot_bytes(ctx_tokens)
            .expect("snapshot_bytes");
        assert!(
            exec.save_prefix(&st, save_key_b, SaveKind::Tip)
                .expect("save_prefix Tip"),
            "Phase 1 save_prefix Tip must succeed"
        );
        let d0 = Instant::now();
        exec.background_drain();
        let drain_ms = d0.elapsed().as_secs_f64() * 1000.0;

        exec.prefill(&mut st, &prompt_b[ctx_tokens..])
            .expect("p1 delta prefill");
        let mut g =
            GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(GEN_B_TOKENS);
        let mut golden = Vec::with_capacity(GEN_B_TOKENS as usize);
        loop {
            let batch = exec.decode(&mut st, &mut g).expect("p1 decode");
            golden.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert!(
            !golden.is_empty(),
            "Phase 1 golden continuation must produce at least 1 token"
        );
        (golden, snap_bytes, drain_ms)
    };

    // -------------------------------------------------------------------------
    // Phase 2: Cold restart into `PooledSessions` -> paired baseline ITL on Session A ->
    //          concurrent background NVMe read + copy-stream H2D restore on Session B ->
    //          in-flight async H2D cancellation on Session C.
    // -------------------------------------------------------------------------
    let model = Raon1Device::load_pooled(&path, Some(pooled_ceiling), &mut |_| {})
        .expect("load_pooled Raon1Device");
    let (header, pos_enc) = (model.weights_header().clone(), model.position_encoding());
    let (mut exec, mut st_a) = pooled_reuse_gguf_disk(
        model,
        eos,
        vocab,
        CHUNK,
        3,
        false,
        FAMILY,
        "step.raon1",
        Some(&kv_settings),
        true,
        &path,
        &header,
        &text_identity,
        &pos_enc,
        format!(
            "raon1-cuda-f16-mla; {}",
            crate::kernels::cuda::numeric_switches()
        ),
    )
    .expect("pooled_reuse_gguf_disk");

    // 2A: Warmup + paired solo baseline decode ITL on Session A (`n=128`, CUDA Graph active).
    exec.reset_for_request(&mut st_a, prompt_a.len(), Some(BASELINE_ITL_TOKENS), false)
        .expect("baseline reset A");
    exec.prefill(&mut st_a, &prompt_a).expect("baseline pf A");
    let mut ga_base =
        GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(BASELINE_ITL_TOKENS);
    let mut baseline_itls = Vec::with_capacity(BASELINE_ITL_TOKENS as usize);
    let mut golden_a = Vec::with_capacity(BASELINE_ITL_TOKENS as usize);
    for idx in 0..BASELINE_ITL_TOKENS {
        let t0 = Instant::now();
        let batch = exec
            .decode(&mut st_a, &mut ga_base)
            .expect("baseline dec A");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Skip first 2 warmup steps (step 1 eager, step 2 graph capture) when measuring steady ITL.
        if idx >= 2 {
            baseline_itls.push(ms);
        }
        golden_a.extend(batch.tokens);
        if batch.finish.is_some() {
            break;
        }
    }
    assert_eq!(golden_a.len(), BASELINE_ITL_TOKENS as usize);

    // 2B: Start fresh Session A (same prompt) + concurrently restore Session B from NVMe + H2D!
    exec.reset_for_request(
        &mut st_a,
        prompt_a.len(),
        Some(CONCURRENT_A_MAX_TOKENS),
        false,
    )
    .expect("concurrent reset A");
    exec.prefill(&mut st_a, &prompt_a).expect("concurrent pf A");
    let mut ga_conc =
        GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(CONCURRENT_A_MAX_TOKENS);
    let mut concurrent_a_tokens = Vec::new();
    // Warm 2 tokens on Session A so its CUDA graph is hot before overlapping restore starts.
    for _ in 0..2 {
        let batch = exec.decode(&mut st_a, &mut ga_conc).expect("warm conc A");
        concurrent_a_tokens.extend(batch.tokens);
    }

    let mut st_b = exec.new_session().expect("new_session B");
    exec.reset_for_request(&mut st_b, prompt_b.len(), Some(GEN_B_TOKENS), true)
        .expect("reset B (reserves pool cells)");

    let cancel_b = Arc::new(AtomicBool::new(false));
    let t_restore_start = Instant::now();
    let promote_id = match exec.start_async_disk_promote(&prompt_b, None, Arc::clone(&cancel_b)) {
        AsyncDiskPromoteStart::Started(id) => id,
        other => panic!("expected AsyncDiskPromoteStart::Started for Session B, got {other:?}"),
    };

    // Decode Session A continuously while NVMe O_DIRECT + SHA256 promotion runs on worker thread.
    let mut nvme_read_itls = Vec::new();
    let mut promoted = false;
    let mut a_finished = false;
    let nvme_t0 = Instant::now();
    while !promoted {
        if !a_finished && concurrent_a_tokens.len() < CONCURRENT_A_MAX_TOKENS as usize {
            let t0 = Instant::now();
            let batch = exec
                .decode(&mut st_a, &mut ga_conc)
                .expect("nvme-overlap dec A");
            nvme_read_itls.push(t0.elapsed().as_secs_f64() * 1000.0);
            concurrent_a_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                a_finished = true;
            }
        } else {
            std::thread::sleep(Duration::from_millis(2));
        }
        for (id, ok) in exec.poll_async_disk_promotes() {
            if id == promote_id {
                assert!(ok, "Session B async NVMe promotion must succeed");
                promoted = true;
            }
        }
    }
    let nvme_read_wall_ms = nvme_t0.elapsed().as_secs_f64() * 1000.0;

    // Immediately kick off incremental async copy-stream H2D restore into inactive Session B part.
    let h2d_t0 = Instant::now();
    let covered = exec
        .begin_async_h2d_restore(&mut st_b, &prompt_b, None)
        .expect("begin_async_h2d_restore B")
        .expect("Raon-1 pooled host must use async copy-stream H2D restore");
    assert_eq!(
        covered, ctx_tokens,
        "Session B async H2D restore must cover all {ctx_tokens} tokens, got {covered}"
    );
    let mut h2d_itls = Vec::new();
    let mut h2d_steps = 0usize;
    loop {
        h2d_steps += 1;
        let done = exec
            .step_async_h2d_restore(&mut st_b, 1, false)
            .expect("step_async_h2d_restore B");
        if !a_finished && concurrent_a_tokens.len() < CONCURRENT_A_MAX_TOKENS as usize {
            let t0 = Instant::now();
            let batch = exec
                .decode(&mut st_a, &mut ga_conc)
                .expect("h2d-overlap dec A");
            h2d_itls.push(t0.elapsed().as_secs_f64() * 1000.0);
            concurrent_a_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                a_finished = true;
            }
        }
        if done {
            break;
        }
    }
    let h2d_wall_ms = h2d_t0.elapsed().as_secs_f64() * 1000.0;

    // Finish Session B delta prefill and decode 32 tokens, checking exact match vs Phase 1 golden!
    let dp0 = Instant::now();
    exec.prefill(&mut st_b, &prompt_b[covered..])
        .expect("B delta prefill");
    let delta_prefill_ms = dp0.elapsed().as_secs_f64() * 1000.0;
    let mut gb = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(GEN_B_TOKENS);
    let mut restored_b = Vec::with_capacity(GEN_B_TOKENS as usize);
    let mut first_b_ms = 0.0;
    let mut concurrent_restore_ttft_ms = 0.0;
    loop {
        let t0 = Instant::now();
        let batch = exec.decode(&mut st_b, &mut gb).expect("B decode");
        if restored_b.is_empty() {
            first_b_ms = t0.elapsed().as_secs_f64() * 1000.0;
            concurrent_restore_ttft_ms = t_restore_start.elapsed().as_secs_f64() * 1000.0;
        }
        restored_b.extend(batch.tokens);
        if batch.finish.is_some() {
            break;
        }
    }
    assert_eq!(
        restored_b, golden_b,
        "Session B concurrent NVMe+H2D restored tokens diverged from Phase 1 golden"
    );
    let checked_a = concurrent_a_tokens.len().min(golden_a.len());
    assert_eq!(
        &concurrent_a_tokens[..checked_a],
        &golden_a[..checked_a],
        "Session A concurrent decode tokens diverged from solo baseline"
    );

    // Release Session B before testing Session C mid-flight H2D cancellation so pool cells return.
    exec.boundary(&mut st_b);
    drop(st_b);

    // 2C: Start async H2D restore on Session C from warmed RAM prefix, abort after 1 chunk,
    //     and verify Session A continues decoding bit-identically with zero stuck staging lock.
    let mut st_c = exec.new_session().expect("new_session C");
    exec.reset_for_request(&mut st_c, prompt_b.len(), Some(GEN_B_TOKENS), true)
        .expect("reset C");
    let covered_c = exec
        .begin_async_h2d_restore(&mut st_c, &prompt_b, None)
        .expect("begin_async_h2d_restore C")
        .expect("Session C async H2D start");
    assert_eq!(covered_c, ctx_tokens);
    let _ = exec
        .step_async_h2d_restore(&mut st_c, 1, false)
        .expect("step 1 chunk C");
    exec.abort_async_h2d_restore(&mut st_c);
    exec.boundary(&mut st_c);
    drop(st_c);

    // Verify Session A still decodes cleanly after C's aborted H2D restore.
    if !a_finished && concurrent_a_tokens.len() < BASELINE_ITL_TOKENS as usize {
        while concurrent_a_tokens.len() < BASELINE_ITL_TOKENS as usize {
            let batch = exec
                .decode(&mut st_a, &mut ga_conc)
                .expect("post-abort dec A");
            concurrent_a_tokens.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            &concurrent_a_tokens[..BASELINE_ITL_TOKENS as usize],
            golden_a.as_slice(),
            "Session A diverged after Session C aborted async H2D restore"
        );
    }

    drop(st_a);
    drop(exec);
    std::fs::remove_dir_all(&nvme_root).expect("remove pooled nvme_root");
    assert!(!nvme_root.exists());
    let free_after = free_bytes(parent_probe).expect("statvfs free after");

    let (b_p50, b_p95, b_p99, b_max) = (
        pct(&baseline_itls, 0.50),
        pct(&baseline_itls, 0.95),
        pct(&baseline_itls, 0.99),
        pct(&baseline_itls, 1.00),
    );
    let (r_p50, r_p95, r_p99, r_max) = (
        pct(&nvme_read_itls, 0.50),
        pct(&nvme_read_itls, 0.95),
        pct(&nvme_read_itls, 0.99),
        pct(&nvme_read_itls, 1.00),
    );
    let (h_p50, h_p95, h_p99, h_max) = (
        pct(&h2d_itls, 0.50),
        pct(&h2d_itls, 0.95),
        pct(&h2d_itls, 0.99),
        pct(&h2d_itls, 1.00),
    );
    eprintln!(
        "=== Raon-1 P3 Pooled Concurrent NVMe+H2D Restore PASS (ctx={ctx_tokens}) ===\n\
         Snap={:.2} MiB | Drain={drain_ms:.1} ms | Concurrent Restore TTFT={:.3} s (nvme_read={nvme_read_wall_ms:.1} ms, h2d={h2d_wall_ms:.1} ms [{h2d_steps} chunks], delta={delta_prefill_ms:.1} ms, first_tok={first_b_ms:.1} ms)\n\
         Session A ITL baseline  (n={}): p50={b_p50:.2} p95={b_p95:.2} p99={b_p99:.2} max={b_max:.2} ms\n\
         Session A ITL nvme_read (n={}): p50={r_p50:.2} p95={r_p95:.2} p99={r_p99:.2} max={r_max:.2} ms\n\
         Session A ITL async_h2d (n={}): p50={h_p50:.2} p95={h_p95:.2} p99={h_p99:.2} max={h_max:.2} ms\n\
         Exact parity: Session B={GEN_B_TOKENS}/{GEN_B_TOKENS}, Session A=exact, Session C abort=clean | NVMe free: before={:.2} GiB after={:.2} GiB",
        snap_bytes as f64 / (1024.0 * 1024.0),
        concurrent_restore_ttft_ms / 1000.0,
        baseline_itls.len(),
        nvme_read_itls.len(),
        h2d_itls.len(),
        free_before as f64 / (1024.0 * 1024.0 * 1024.0),
        free_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    if let Ok(out_path) = std::env::var("FIFI_RAON_POOLED_OUT") {
        let report = serde_json::json!({
            "family": "raon1_pooled",
            "ctx_tokens": ctx_tokens,
            "delta_tokens": DELTA_TOKENS,
            "gen_b_tokens": GEN_B_TOKENS,
            "snapshot_bytes": snap_bytes,
            "drain_ms": drain_ms,
            "nvme_read_wall_ms": nvme_read_wall_ms,
            "h2d_wall_ms": h2d_wall_ms,
            "h2d_chunks": h2d_steps,
            "delta_prefill_ms": delta_prefill_ms,
            "first_b_token_ms": first_b_ms,
            "concurrent_restore_ttft_ms": concurrent_restore_ttft_ms,
            "itl_baseline": { "n": baseline_itls.len(), "p50_ms": b_p50, "p95_ms": b_p95, "p99_ms": b_p99, "max_ms": b_max },
            "itl_nvme_read": { "n": nvme_read_itls.len(), "p50_ms": r_p50, "p95_ms": r_p95, "p99_ms": r_p99, "max_ms": r_max },
            "itl_async_h2d": { "n": h2d_itls.len(), "p50_ms": h_p50, "p95_ms": h_p95, "p99_ms": h_p99, "max_ms": h_max },
            "exact_session_b_match": true,
            "exact_session_a_match": true,
            "abort_async_h2d_clean": true,
            "nvme_free_before_bytes": free_before,
            "nvme_free_after_bytes": free_after,
        });
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write raon1 pooled report");
        eprintln!("wrote raon1 pooled report to {out_path}");
    }
}

/// Hardening #1: Bounded VRAM/CellPool pressure and pre-stream admission qualification for pooled
/// Raon-1 sessions, reusing the shared `7438e37a7` pre-stream admission and Off-mode idle reclaim
/// paths with zero family-specific scheduler changes:
/// - Competing sessions exhaust a tight 4,096-cell pool cleanly without mid-stream allocation
///   failure or stale CUDA Graph references.
/// - Over-capacity requests are rejected cleanly with `EngError::MemoryPlan` before prefill.
/// - Reclaiming an idle/completed session immediately unlocks admission for the waiting session.
/// - CellPool capacity returns to baseline after cancellation and reclamation (full 4,096-cell
///   prompt fits cleanly afterward).
/// - End-to-end `batch_worker` test through `start_raon1_pooled_engine` verifies pre-stream
///   refusal on an over-ceiling prompt and safe queueing/completion of 3 competing 1,400-token
///   requests on a 4,096-cell pool with bit-exact parity.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_pooled_bounded_vram_pressure_and_admission_qual() {
    use std::sync::atomic::AtomicBool;
    use std::thread;

    use super::cuda::{CHUNK, Raon1Part};
    use super::serve::{FAMILY, start_raon1_pooled_engine};
    use crate::EngError;
    use crate::family::executor::{ExecutorOps, GenerationState};
    use crate::family::pooled_sessions::{PooledSession, PooledSessions};
    use crate::family::session_park::ParkReason;
    use crate::family::step::pooled_host::{PooledStepHost, pooled_reuse_gguf_disk};
    use crate::sched::job::{Job, JobEvent};
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::{bundle_from_gguf, bundle_from_lone_gguf};

    let path = model_path();
    require_device("raon1_pooled_bounded_vram_pressure_and_admission_qual");

    let bundle = bundle_from_gguf(&path).expect("raon1 gguf tokenizer");
    let tok = bundle.tokenizer();
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = usize::try_from(bundle.vocab_size()).expect("vocab usize");

    const TIGHT_CEILING: usize = 4_096;
    const STEPS: u32 = 16;
    // Each 1,400-token prompt + 16-token completion rounds up to 2,048 cells (2 granules of 1024),
    // so exactly 2 fit simultaneously in the 4,096-cell pool and a 3rd hits hard capacity.
    let prompt_a = reuse_ids(1_400, 411, vocab);
    let prompt_b = reuse_ids(1_400, 522, vocab);
    let prompt_c = reuse_ids(1_400, 633, vocab);
    let prompt_full = reuse_ids(3_500, 744, vocab);

    // -------------------------------------------------------------------------
    // Part 1A: Direct `PooledSessions` CellPool exhaustion, Off-mode idle reclaim,
    //          graph safety, and baseline capacity recovery.
    // -------------------------------------------------------------------------
    let (golden_a, golden_b, golden_c) = {
        let model = Raon1Device::load_pooled(&path, Some(TIGHT_CEILING), &mut |_| {})
            .expect("load_pooled tight");
        let (header, pos_enc) = (model.weights_header().clone(), model.position_encoding());
        let (mut exec, mut s0) = pooled_reuse_gguf_disk(
            model,
            eos.clone(),
            vocab,
            CHUNK,
            4,
            false,
            FAMILY,
            "step.raon1",
            None,
            false,
            &path,
            &header,
            &text_identity,
            &pos_enc,
            format!(
                "raon1-cuda-f16-mla; {}",
                crate::kernels::cuda::numeric_switches()
            ),
        )
        .expect("pooled_reuse_gguf_disk tight");

        let bounds0 = exec
            .session_capacity_bounds()
            .expect("session_capacity_bounds");
        assert_eq!(bounds0.total_cells, TIGHT_CEILING);
        assert_eq!(bounds0.max_session_cells, TIGHT_CEILING);

        let run_solo = |exec: &mut PooledSessions<PooledStepHost<Raon1Device>>,
                        st: &mut PooledSession<Raon1Part>,
                        prompt: &[u32]|
         -> Vec<u32> {
            exec.reset_for_request(st, prompt.len(), Some(STEPS), false)
                .expect("solo reset");
            for chunk in prompt.chunks(CHUNK) {
                exec.prefill(st, chunk).expect("solo prefill");
            }
            let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
            let mut out = Vec::with_capacity(STEPS as usize);
            loop {
                let batch = exec.decode(st, &mut g).expect("solo decode");
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out.len(), STEPS as usize);
            out
        };

        let golden_a = run_solo(&mut exec, &mut s0, &prompt_a);
        let golden_b = run_solo(&mut exec, &mut s0, &prompt_b);
        let golden_c = run_solo(&mut exec, &mut s0, &prompt_c);

        // Admit Session A (2,048 cells) + Session B (2,048 cells) -> 4,096 / 4,096 pool full.
        let mut s1 = exec.new_session().expect("new_session B");
        exec.reset_for_request(&mut s0, prompt_a.len(), Some(STEPS), false)
            .expect("admit A (2048)");
        exec.reset_for_request(&mut s1, prompt_b.len(), Some(STEPS), false)
            .expect("admit B (2048)");
        for chunk in prompt_a.chunks(CHUNK) {
            exec.prefill(&mut s0, chunk).expect("pf A");
        }
        for chunk in prompt_b.chunks(CHUNK) {
            exec.prefill(&mut s1, chunk).expect("pf B");
        }

        // Decode 4 steps on A and B so both CUDA graphs are captured and hot.
        let mut ga = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
        let mut gb = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
        let (mut out_a, mut out_b) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            let mut sess = [&mut s0, &mut s1];
            let mut gens = [&mut ga, &mut gb];
            let res = exec.decode_window(&mut sess, &mut gens).expect("window ab");
            out_a.extend(res[0].as_ref().expect("a").tokens.iter().copied());
            out_b.extend(res[1].as_ref().expect("b").tokens.iter().copied());
        }

        // Pool is 100% full: admitting a 3rd session must be refused cleanly BEFORE streaming!
        assert!(
            !exec.can_admit_session(),
            "can_admit_session must report false when 4096/4096 cells are leased"
        );
        let err = exec
            .new_session()
            .err()
            .expect("3rd session must be refused");
        assert!(
            matches!(err, EngError::MemoryPlan(_)),
            "expected MemoryPlan refusal under full pool, got {err:?}"
        );

        // Finish Session B and mark it idle via shared Off-mode parking hook (`7438e37a7`), then
        // verify Session C is admitted immediately by reclaiming Session B's idle 2,048 cells!
        while out_b.len() < STEPS as usize {
            let batch = exec.decode(&mut s1, &mut gb).expect("finish B");
            out_b.extend(batch.tokens);
        }
        assert_eq!(
            out_b, golden_b,
            "Session B diverged under tight pool pressure"
        );
        exec.park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &AtomicBool::new(false))
            .expect("park idle B (Off-mode idle reclaim)");

        assert!(
            exec.can_admit_session(),
            "can_admit_session must return true once idle Session B can be reclaimed"
        );
        let mut s2 = exec
            .new_session()
            .expect("Session C must admit via Off-mode idle reclaim of B");
        exec.reset_for_request(&mut s2, prompt_c.len(), Some(STEPS), false)
            .expect("size Session C (2048)");
        for chunk in prompt_c.chunks(CHUNK) {
            exec.prefill(&mut s2, chunk).expect("pf C");
        }
        let mut gc = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(STEPS);
        let mut out_c = Vec::new();
        while out_a.len() < STEPS as usize || out_c.len() < STEPS as usize {
            if out_a.len() < STEPS as usize && out_c.len() < STEPS as usize {
                let mut sess = [&mut s0, &mut s2];
                let mut gens = [&mut ga, &mut gc];
                let res = exec.decode_window(&mut sess, &mut gens).expect("window ac");
                out_a.extend(res[0].as_ref().expect("a").tokens.iter().copied());
                out_c.extend(res[1].as_ref().expect("c").tokens.iter().copied());
            } else if out_c.len() < STEPS as usize {
                let batch = exec.decode(&mut s2, &mut gc).expect("tail C");
                out_c.extend(batch.tokens);
            }
        }
        assert_eq!(
            out_a, golden_a,
            "active Session A diverged across refused admission and idle reclaim of B"
        );
        assert_eq!(
            out_c, golden_c,
            "reclaimed Session C diverged from solo golden"
        );

        // Drop B and C, cancel/reset A, and prove full 4,096-cell baseline capacity recovered!
        drop(s2);
        drop(s1);
        let out_full = run_solo(&mut exec, &mut s0, &prompt_full);
        assert_eq!(out_full.len(), STEPS as usize);
        drop(s0);
        drop(exec);
        (golden_a, golden_b, golden_c)
    };

    // -------------------------------------------------------------------------
    // Part 1B: End-to-end `batch_worker` pre-stream refusal + queueing deferral
    //          via `start_raon1_pooled_engine` (real scheduler thread).
    // -------------------------------------------------------------------------
    let started = start_raon1_pooled_engine(
        &path,
        Some(TIGHT_CEILING as u32),
        bundle_from_lone_gguf(&path).expect("bundle pooled"),
        None,
        false,
        4,
        None,
    )
    .expect("start_raon1_pooled_engine");

    // Over-ceiling prompt (4,097 > 4,096) must be refused BEFORE streaming any token.
    {
        let over = reuse_ids(TIGHT_CEILING + 1, 900, vocab);
        let generation = GenerationState::new(IncrementalDecoder::new(started.bundle.tokenizer()))
            .with_max_tokens(4);
        let (job, mut handle) = Job::new(over, generation).expect("over job");
        started
            .engine
            .handle()
            .try_submit(job)
            .expect("submit over");
        let mut saw_batch = false;
        let mut saw_refusal = false;
        while let Some(ev) = handle.events.blocking_recv() {
            match ev {
                JobEvent::Batch(_) => saw_batch = true,
                JobEvent::Error(EngError::PromptTooLong { .. })
                | JobEvent::Error(EngError::ContextLimit(_))
                | JobEvent::Error(EngError::MemoryPlan(_))
                | JobEvent::Overloaded { .. } => {
                    saw_refusal = true;
                    break;
                }
                JobEvent::Started => {}
                other => panic!("unexpected event for over-ceiling prompt: {other:?}"),
            }
        }
        assert!(!saw_batch, "over-ceiling prompt must never stream tokens");
        assert!(
            saw_refusal,
            "over-ceiling prompt must be refused pre-stream"
        );
    }

    // Submit 3 competing 1,400-token jobs simultaneously onto the 4,096-cell pooled engine:
    // 2 admit immediately, 3rd queues safely in `batch_worker`, all 3 finish bit-identically!
    let eng_handle = started.engine.handle();
    let tok_ref = started.bundle.tokenizer();
    thread::scope(|scope| {
        let handles: Vec<_> = [
            (prompt_a, golden_a, "A"),
            (prompt_b, golden_b, "B"),
            (prompt_c, golden_c, "C"),
        ]
        .into_iter()
        .map(|(prompt, golden, tag)| {
            let eng = eng_handle.clone();
            scope.spawn(move || {
                let generation =
                    GenerationState::new(IncrementalDecoder::new(tok_ref)).with_max_tokens(STEPS);
                let (job, mut rx) = Job::new(prompt, generation).expect("job");
                eng.try_submit(job).expect("submit competing job");
                let mut out = Vec::new();
                let mut finished = false;
                while let Some(ev) = rx.events.blocking_recv() {
                    match ev {
                        JobEvent::Started => {}
                        JobEvent::Batch(b) => out.extend(b.tokens),
                        JobEvent::Finished(_) => finished = true,
                        JobEvent::Error(e) => {
                            panic!("competing job {tag} failed mid-stream: {e:?}")
                        }
                        JobEvent::Overloaded { message, .. } => {
                            panic!("competing job {tag} unexpectedly overloaded: {message}")
                        }
                    }
                }
                assert!(finished, "competing job {tag} must finish cleanly");
                assert_eq!(out, golden, "competing job {tag} diverged from solo golden");
            })
        })
        .collect();
        for h in handles {
            h.join().expect("join competing worker thread");
        }
    });
    drop(started.engine.shutdown());
    eprintln!(
        "raon1 Hardening #1 PASS: tight 4,096-cell pool exhaustion refused pre-stream, Off-mode idle reclaim admitted waiter, baseline 4,096-cell capacity recovered, and 3-way competing batch_worker deferral finished bit-identically"
    );
}

/// Hardening #2: Repeated `256K` (configurable via `FIFI_RAON_STRESS_CTX_TOKENS`, default 8,192)
/// restore/cancel/reuse stress test across `FIFI_RAON_STRESS_CYCLES` (default 3) consecutive
/// cycles on pooled Raon-1 while Session A continuously decodes live:
/// - Cancel during async NVMe `O_DIRECT` read.
/// - Cancel during incremental async copy-stream H2D restore.
/// - Reuse of reclaimed pool cells + subsequent full exact restore (`32/32` match).
/// - Tracks VRAM drift, host RSS, Session A ITL P99, true token-1 restore TTFT, graph replay,
///   and durable NVMe checkpoint count across every cycle.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_pooled_repeated_256k_restore_cancel_reuse_stress() {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use super::cuda::CHUNK;
    use super::serve::FAMILY;
    use crate::family::executor::{AsyncDiskPromoteStart, ExecutorOps, GenerationState};
    use crate::family::kv_disk::{KvCacheSettings, free_bytes};
    use crate::family::session::SaveKind;
    use crate::family::step::pooled_host::pooled_reuse_gguf_disk;
    use crate::family::step::stepper::serial_reuse_gguf_disk;
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;

    let path = model_path();
    require_device("raon1_pooled_repeated_256k_restore_cancel_reuse_stress");

    let ctx_tokens: usize = std::env::var("FIFI_RAON_STRESS_CTX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8_192);
    let cycles: usize = std::env::var("FIFI_RAON_STRESS_CYCLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    assert!(
        ctx_tokens >= 2_048 && ctx_tokens.is_multiple_of(CHUNK) && cycles >= 2,
        "invalid stress params ctx_tokens={ctx_tokens} cycles={cycles}"
    );

    const DELTA_TOKENS: usize = 128;
    const GEN_B_TOKENS: u32 = 32;
    const PROMPT_A_LEN: usize = 512;
    const BASELINE_ITL_TOKENS: u32 = 128;
    const CYCLE_A_MAX_TOKENS: u32 = 512;
    let quota_bytes: u64 = 12u64 << 30;
    let nvme_root: PathBuf = std::env::var_os("FIFI_RAON_STRESS_NVME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "fifi-raon1-stress-{ctx_tokens}-{}",
                std::process::id()
            ))
        });
    if nvme_root.exists() {
        std::fs::remove_dir_all(&nvme_root).expect("clean stale stress nvme_root");
    }
    let parent_probe = nvme_root.parent().unwrap_or_else(|| Path::new("/"));
    std::fs::create_dir_all(parent_probe).expect("create parent dir");
    let free_before = free_bytes(parent_probe).expect("statvfs free before");
    let kv_settings = KvCacheSettings {
        enabled: Some(true),
        dir: Some(nvme_root.clone()),
        quota_bytes: Some(quota_bytes),
    };

    let bundle = bundle_from_gguf(&path).expect("raon1 gguf tokenizer");
    let tok = bundle.tokenizer();
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = usize::try_from(bundle.vocab_size()).expect("vocab usize");

    let prompt_b = synthetic_tokens(ctx_tokens + DELTA_TOKENS);
    let save_key_b = &prompt_b[..ctx_tokens];
    let prompt_a = reuse_ids(PROMPT_A_LEN, 888, vocab);

    let serial_cells =
        (ctx_tokens + DELTA_TOKENS + GEN_B_TOKENS as usize + 256).next_multiple_of(256);
    let pooled_ceiling = (ctx_tokens + 4_096).next_multiple_of(1_024);

    let rss_mib = || -> f64 {
        let Ok(raw) = std::fs::read_to_string("/proc/self/statm") else {
            return 0.0;
        };
        let pages: u64 = raw
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        (pages * 4096) as f64 / (1024.0 * 1024.0)
    };
    let count_durable_entries = |root: &Path| -> usize {
        let entries_dir = root.join("entries");
        std::fs::read_dir(entries_dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().extension().is_some_and(|ext| ext == "json"))
                    .count()
            })
            .unwrap_or(0)
    };
    let pct = |samples: &[f64], p: f64| -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut v = samples.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
        v[idx.min(v.len() - 1)]
    };

    // Phase 1: Persist durable `ctx_tokens` checkpoint once and record golden 32 tokens.
    let (golden_b, snap_bytes) = {
        let model = Raon1Device::load(&path, Some(serial_cells), &mut |_| {})
            .expect("load serial Raon1Device");
        let (cells, header, pos_enc) = (
            model.cells(),
            model.weights_header().clone(),
            model.position_encoding(),
        );
        let (mut exec, mut st) = serial_reuse_gguf_disk(
            model,
            eos.clone(),
            vocab,
            cells,
            CHUNK,
            FAMILY,
            "step.raon1",
            Some(&kv_settings),
            true,
            &path,
            &header,
            &text_identity,
            &pos_enc,
            format!(
                "raon1-cuda-f16-mla; {}",
                crate::kernels::cuda::numeric_switches()
            ),
        )
        .expect("serial_reuse_gguf_disk");
        exec.reset(&mut st).expect("p1 reset");
        for chunk in save_key_b.chunks(CHUNK) {
            exec.prefill(&mut st, chunk).expect("p1 prefill");
        }
        let snap_bytes = exec
            .step()
            .device()
            .snapshot_bytes(ctx_tokens)
            .expect("snapshot_bytes");
        assert!(
            exec.save_prefix(&st, save_key_b, SaveKind::Tip)
                .expect("save_prefix Tip")
        );
        exec.background_drain();
        exec.prefill(&mut st, &prompt_b[ctx_tokens..])
            .expect("p1 delta");
        let mut g =
            GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(GEN_B_TOKENS);
        let mut out = Vec::with_capacity(GEN_B_TOKENS as usize);
        loop {
            let batch = exec.decode(&mut st, &mut g).expect("p1 decode");
            out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert!(
            !out.is_empty(),
            "Phase 1 stress golden continuation must produce at least 1 token"
        );
        (out, snap_bytes)
    };
    let durable_initial = count_durable_entries(&nvme_root);
    assert_eq!(
        durable_initial, 1,
        "expected exactly 1 durable NVMe checkpoint after Phase 1"
    );

    // Phase 2: Cold restart into `PooledSessions` and run `cycles` consecutive stress cycles.
    let model = Raon1Device::load_pooled(&path, Some(pooled_ceiling), &mut |_| {})
        .expect("load_pooled stress");
    let (header, pos_enc) = (model.weights_header().clone(), model.position_encoding());
    let (mut exec, mut st_a) = pooled_reuse_gguf_disk(
        model,
        eos,
        vocab,
        CHUNK,
        3,
        false,
        FAMILY,
        "step.raon1",
        Some(&kv_settings),
        true,
        &path,
        &header,
        &text_identity,
        &pos_enc,
        format!(
            "raon1-cuda-f16-mla; {}",
            crate::kernels::cuda::numeric_switches()
        ),
    )
    .expect("pooled_reuse_gguf_disk stress");

    // Paired solo baseline on Session A (`n=128`, skip first 2 warmup tokens).
    exec.reset_for_request(&mut st_a, prompt_a.len(), Some(BASELINE_ITL_TOKENS), false)
        .expect("base reset A");
    exec.prefill(&mut st_a, &prompt_a).expect("base pf A");
    let mut ga_base =
        GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(BASELINE_ITL_TOKENS);
    let mut baseline_itls = Vec::with_capacity(BASELINE_ITL_TOKENS as usize);
    let mut golden_a = Vec::with_capacity(BASELINE_ITL_TOKENS as usize);
    for idx in 0..BASELINE_ITL_TOKENS {
        let t0 = Instant::now();
        let batch = exec.decode(&mut st_a, &mut ga_base).expect("base dec A");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if idx >= 2 {
            baseline_itls.push(ms);
        }
        golden_a.extend(batch.tokens);
        if batch.finish.is_some() {
            break;
        }
    }
    let query_free_vram_mib = || -> u64 {
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.lines().next().and_then(|l| l.trim().parse::<u64>().ok()))
            .unwrap_or(0)
    };
    let vram_free_baseline_mib = query_free_vram_mib();
    let rss_baseline_mib = rss_mib();
    let mut cycle_reports = Vec::with_capacity(cycles);

    for cycle in 1..=cycles {
        // Fresh Session A for this cycle (2 warmup steps so its CUDA graph is hot).
        exec.reset_for_request(&mut st_a, prompt_a.len(), Some(CYCLE_A_MAX_TOKENS), false)
            .expect("cycle reset A");
        exec.prefill(&mut st_a, &prompt_a).expect("cycle pf A");
        let mut ga =
            GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(CYCLE_A_MAX_TOKENS);
        let mut a_toks = Vec::new();
        let mut a_done = false;
        for _ in 0..2 {
            let batch = exec.decode(&mut st_a, &mut ga).expect("warm A");
            a_toks.extend(batch.tokens);
            if batch.finish.is_some() {
                a_done = true;
                break;
            }
        }

        // Sub-step A: Cancel an in-flight async NVMe read on Cycle 1 (before RAM cache warms)
        // or whenever NVMe promotion starts; if already in RAM on cycles >= 2, record as RAM hit.
        let mut nvme_cancel_exercised = false;
        {
            let cancel_nvme = Arc::new(AtomicBool::new(false));
            if let AsyncDiskPromoteStart::Started(pid) =
                exec.start_async_disk_promote(&prompt_b, None, Arc::clone(&cancel_nvme))
            {
                nvme_cancel_exercised = true;
                for _ in 0..2 {
                    if !a_done && a_toks.len() < CYCLE_A_MAX_TOKENS as usize {
                        let batch = exec.decode(&mut st_a, &mut ga).expect("pre-cancel dec A");
                        a_toks.extend(batch.tokens);
                        if batch.finish.is_some() {
                            a_done = true;
                        }
                    }
                }
                cancel_nvme.store(true, Ordering::SeqCst);
                exec.cancel_async_disk_promote_id(pid);
                // Drain any completion notification cleanly.
                let drain_deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < drain_deadline {
                    let done = exec.poll_async_disk_promotes();
                    if done.iter().any(|&(id, _)| id == pid) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }

        // Sub-step B: Promote from NVMe (if not already in RAM) while Session A decodes live.
        let mut nvme_itls = Vec::new();
        let t_restore_start = Instant::now();
        let cancel_b = Arc::new(AtomicBool::new(false));
        let nvme_t0 = Instant::now();
        let mut promoted_from_nvme = false;
        if let AsyncDiskPromoteStart::Started(pid) =
            exec.start_async_disk_promote(&prompt_b, None, Arc::clone(&cancel_b))
        {
            promoted_from_nvme = true;
            let mut promoted = false;
            while !promoted {
                if !a_done && a_toks.len() < CYCLE_A_MAX_TOKENS as usize {
                    let t0 = Instant::now();
                    let batch = exec.decode(&mut st_a, &mut ga).expect("nvme dec A");
                    nvme_itls.push(t0.elapsed().as_secs_f64() * 1000.0);
                    a_toks.extend(batch.tokens);
                    if batch.finish.is_some() {
                        a_done = true;
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(2));
                }
                for (id, ok) in exec.poll_async_disk_promotes() {
                    if id == pid {
                        assert!(ok, "cycle {cycle}: async NVMe promote must succeed");
                        promoted = true;
                    }
                }
            }
        }
        let nvme_read_ms = nvme_t0.elapsed().as_secs_f64() * 1000.0;

        // Sub-step C: Start incremental async H2D restore on a candidate session, step 4 chunks
        // interleaved with Session A, then ABORT mid-flight and drop the session to reclaim cells!
        {
            let mut st_abort = exec.new_session().expect("new_session abort");
            exec.reset_for_request(&mut st_abort, prompt_b.len(), Some(GEN_B_TOKENS), true)
                .expect("reset abort");
            let cov = exec
                .begin_async_h2d_restore(&mut st_abort, &prompt_b, None)
                .expect("begin abort H2D")
                .expect("async H2D start for abort");
            assert_eq!(cov, ctx_tokens);
            for _ in 0..4 {
                let finished = exec
                    .step_async_h2d_restore(&mut st_abort, 1, false)
                    .expect("step abort H2D");
                if !a_done && a_toks.len() < CYCLE_A_MAX_TOKENS as usize {
                    let batch = exec.decode(&mut st_a, &mut ga).expect("abort-h2d dec A");
                    a_toks.extend(batch.tokens);
                    if batch.finish.is_some() {
                        a_done = true;
                    }
                }
                if finished {
                    break;
                }
            }
            exec.abort_async_h2d_restore(&mut st_abort);
            exec.boundary(&mut st_abort);
            drop(st_abort);
        }

        // Sub-step D: Open a fresh Session B reusing the reclaimed cells, complete full async
        // copy-stream H2D restore + 128-token delta + 32-token decode while Session A decodes!
        let mut st_b = exec.new_session().expect("new_session B reuse");
        exec.reset_for_request(&mut st_b, prompt_b.len(), Some(GEN_B_TOKENS), true)
            .expect("reset B reuse");
        let h2d_t0 = Instant::now();
        let covered = exec
            .begin_async_h2d_restore(&mut st_b, &prompt_b, None)
            .expect("begin B H2D")
            .expect("async H2D start B");
        assert_eq!(covered, ctx_tokens);
        let mut h2d_itls = Vec::new();
        let mut h2d_steps = 0usize;
        loop {
            h2d_steps += 1;
            let done = exec
                .step_async_h2d_restore(&mut st_b, 1, false)
                .expect("step B H2D");
            if !a_done && a_toks.len() < CYCLE_A_MAX_TOKENS as usize {
                let t0 = Instant::now();
                let batch = exec.decode(&mut st_a, &mut ga).expect("h2d dec A");
                h2d_itls.push(t0.elapsed().as_secs_f64() * 1000.0);
                a_toks.extend(batch.tokens);
                if batch.finish.is_some() {
                    a_done = true;
                }
            }
            if done {
                break;
            }
        }
        let h2d_ms = h2d_t0.elapsed().as_secs_f64() * 1000.0;
        let dp0 = Instant::now();
        exec.prefill(&mut st_b, &prompt_b[covered..])
            .expect("B delta");
        let delta_ms = dp0.elapsed().as_secs_f64() * 1000.0;

        let mut gb =
            GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(GEN_B_TOKENS);
        let mut restored_b = Vec::with_capacity(GEN_B_TOKENS as usize);
        let mut first_b_ms = 0.0;
        loop {
            let t0 = Instant::now();
            let batch = exec.decode(&mut st_b, &mut gb).expect("B decode");
            if restored_b.is_empty() {
                first_b_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            restored_b.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        let restore_ttft_ms = nvme_read_ms + h2d_ms + delta_ms + first_b_ms;
        let _ = t_restore_start;
        assert_eq!(
            restored_b, golden_b,
            "cycle {cycle}: Session B restored continuation diverged from Phase 1 golden"
        );
        let checked_a = a_toks.len().min(golden_a.len());
        assert_eq!(
            &a_toks[..checked_a],
            &golden_a[..checked_a],
            "cycle {cycle}: Session A concurrent tokens diverged from baseline"
        );

        exec.boundary(&mut st_b);
        drop(st_b);
        // Trigger pool reclaim by resetting A's cycle cursor before reading post-cycle free VRAM.
        exec.reset_for_request(&mut st_a, prompt_a.len(), Some(4), false)
            .expect("post-cycle reclaim reset");
        let free_vram_mib = query_free_vram_mib();
        let rss_now_mib = rss_mib();
        let durable_now = count_durable_entries(&nvme_root);
        assert_eq!(
            durable_now, durable_initial,
            "cycle {cycle}: durable NVMe checkpoint count drifted"
        );

        let entry = serde_json::json!({
            "cycle": cycle,
            "nvme_cancel_exercised": nvme_cancel_exercised,
            "promoted_from_nvme": promoted_from_nvme,
            "nvme_read_ms": nvme_read_ms,
            "h2d_ms": h2d_ms,
            "h2d_chunks": h2d_steps,
            "delta_ms": delta_ms,
            "restore_cycle_ttft_ms": restore_ttft_ms,
            "itl_nvme_p99_ms": pct(&nvme_itls, 0.99),
            "itl_nvme_n": nvme_itls.len(),
            "itl_h2d_p99_ms": pct(&h2d_itls, 0.99),
            "itl_h2d_n": h2d_itls.len(),
            "free_vram_after_mib": free_vram_mib,
            "rss_after_mib": rss_now_mib,
            "durable_disk_entries": durable_now,
            "exact_b": true,
            "exact_a": true,
        });
        eprintln!(
            "Raon-1 stress cycle {cycle}/{cycles}: nvme_cancel={nvme_cancel_exercised} nvme_ms={nvme_read_ms:.1} h2d_ms={h2d_ms:.1} ({h2d_steps} chunks) delta_ms={delta_ms:.1} | itl_h2d_p99={:.2}ms | free_vram={free_vram_mib} MiB rss={rss_now_mib:.1} MiB durable={durable_now}",
            pct(&h2d_itls, 0.99),
        );
        cycle_reports.push(entry);
    }

    // Assert bounded VRAM drift between cycle 1 and final cycle (<= 64 MiB tolerance for driver).
    let first_vram = cycle_reports[0]["free_vram_after_mib"]
        .as_u64()
        .unwrap_or(0);
    let last_vram = cycle_reports[cycles - 1]["free_vram_after_mib"]
        .as_u64()
        .unwrap_or(0);
    let vram_drift_mib = first_vram.abs_diff(last_vram);
    assert!(
        vram_drift_mib <= 64,
        "VRAM drift across {cycles} cycles exceeded 64 MiB: cycle1={first_vram} MiB vs cycle{cycles}={last_vram} MiB (drift={vram_drift_mib} MiB)"
    );

    drop(st_a);
    drop(exec);
    std::fs::remove_dir_all(&nvme_root).expect("remove stress nvme_root");
    assert!(!nvme_root.exists());
    let free_after = free_bytes(parent_probe).expect("statvfs free after");

    eprintln!(
        "=== Raon-1 Hardening #2 Repeated Stress PASS (ctx={ctx_tokens}, cycles={cycles}) ===\n\
         Snap={:.2} MiB | Baseline ITL p99={:.2} ms (n={}) | VRAM free: baseline={vram_free_baseline_mib} -> c1={first_vram} -> c{cycles}={last_vram} MiB (drift={vram_drift_mib} MiB)\n\
         RSS: baseline={rss_baseline_mib:.1} MiB -> final={:.1} MiB | Durable entries={durable_initial} | NVMe free: {:.2} -> {:.2} GiB",
        snap_bytes as f64 / (1024.0 * 1024.0),
        pct(&baseline_itls, 0.99),
        baseline_itls.len(),
        cycle_reports[cycles - 1]["rss_after_mib"]
            .as_f64()
            .unwrap_or(0.0),
        free_before as f64 / (1024.0 * 1024.0 * 1024.0),
        free_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    if let Ok(out_path) = std::env::var("FIFI_RAON_STRESS_OUT") {
        let report = serde_json::json!({
            "family": "raon1_pooled_stress",
            "ctx_tokens": ctx_tokens,
            "cycles": cycles,
            "snapshot_bytes": snap_bytes,
            "vram_free_baseline_mib": vram_free_baseline_mib,
            "vram_drift_c1_to_last_mib": vram_drift_mib,
            "rss_baseline_mib": rss_baseline_mib,
            "baseline_itl_p50_ms": pct(&baseline_itls, 0.50),
            "baseline_itl_p99_ms": pct(&baseline_itls, 0.99),
            "baseline_itl_n": baseline_itls.len(),
            "durable_disk_entries": durable_initial,
            "cycle_reports": cycle_reports,
            "nvme_free_before_bytes": free_before,
            "nvme_free_after_bytes": free_after,
        });
        std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
            .expect("write raon1 stress report");
        eprintln!("wrote raon1 stress report to {out_path}");
    }
}

/// Live multi-length NVMe restore cost-gate sweep on Raon-1 (`raon-1-mini-preview-Q4_K_M.gguf`)
/// across short (`2,048` cached / `2,304` prompt), medium (`4,096` cached / `4,352` prompt), and
/// long (`8,192` cached / `8,448` prompt) prefixes: records predicted vs. actual `T_restore`,
/// `T_delta_prefill`, and `T_cold_prefill` alongside gate vs. ground-truth decisions.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_measure_nvme_cost_gate_short_medium_long() {
    use super::cuda::{CHUNK, Raon1Device};
    use super::serve::FAMILY;
    use crate::family::executor::{ExecutorOps, GenerationState, SerialDecode};
    use crate::family::kv_disk::KvCacheSettings;
    use crate::family::session::{DecodeSession, SaveKind};
    use crate::family::step::state_disk::{
        begin_cost_gate_trace_for_test, set_cost_gate_override_for_test,
        take_cost_gate_trace_for_test,
    };
    use crate::family::step::stepper::{DeviceStepper, serial_reuse_gguf_disk};
    use crate::tokenizer::IncrementalDecoder;
    use crate::tokenizer::gguf::bundle_from_gguf;
    use std::time::Instant;

    let path = model_path();
    require_device("raon1_measure_nvme_cost_gate_short_medium_long");
    set_cost_gate_override_for_test(None);

    let bundle = bundle_from_gguf(&path).expect("raon1 gguf bundle");
    let tok = bundle.tokenizer();
    let text_id = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab = bundle.vocab_size() as usize;

    let kv_tmp = tempfile::tempdir().expect("kv tempdir");
    let kv_dir = kv_tmp.path().join("kv");
    let kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(kv_dir),
        quota_bytes: Some(4 << 30),
    };

    const CONTEXT: usize = 9_216;
    const DELTA: usize = 256;
    const CASES: [(usize, u32, &str); 3] = [
        (2_048, 101, "short"),
        (4_096, 202, "medium"),
        (8_192, 303, "long"),
    ];

    let model = Raon1Device::load(&path, Some(CONTEXT), &mut |_| {}).expect("load Raon1Device");
    let (cells, header, pos_enc) = (
        model.cells(),
        model.weights_header().clone(),
        model.position_encoding(),
    );
    let shape = model.step_state().0.snapshot_shape();
    let (mut exec, mut st) = serial_reuse_gguf_disk(
        model,
        eos,
        vocab,
        cells,
        CHUNK,
        FAMILY,
        "step.raon1",
        Some(&kv_cfg),
        true,
        &path,
        &header,
        &text_id,
        &pos_enc,
        format!(
            "raon1-cuda-f16-mla; {}",
            crate::kernels::cuda::numeric_switches()
        ),
    )
    .expect("serial_reuse_gguf_disk");

    let feed_chunked = |exec: &mut SerialDecode<DeviceStepper<Raon1Device>>,
                        st: &mut DecodeSession,
                        slice: &[u32]| {
        for chunk in slice.chunks(CHUNK) {
            exec.prefill(st, chunk).expect("prefill chunk");
        }
    };
    let decode_4 =
        |exec: &mut SerialDecode<DeviceStepper<Raon1Device>>, st: &mut DecodeSession| -> Vec<u32> {
            let mut g = GenerationState::new(IncrementalDecoder::new(tok)).with_max_tokens(4);
            let mut out = Vec::new();
            loop {
                let b = exec.decode(st, &mut g).expect("decode");
                out.extend(b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            out
        };

    // Warmup + calibrate `StepDiskTier` (`2,048` cached + `256` delta on seed `909`).
    let cal = reuse_ids(2_048 + DELTA, 909, vocab);
    exec.reset(&mut st).unwrap();
    feed_chunked(&mut exec, &mut st, &cal[..2_048]);
    assert!(
        exec.save_prefix(&st, &cal[..2_048], SaveKind::Block)
            .unwrap()
    );
    exec.background_drain();
    exec.clear_ram_store_for_test();
    exec.reset(&mut st).unwrap();
    let cal_reused = exec.restore_prefix(&mut st, &cal).unwrap();
    assert_eq!(cal_reused, 2_048);
    feed_chunked(&mut exec, &mut st, &cal[cal_reused..]);
    let _ = decode_4(&mut exec, &mut st);

    // Spill all 3 checkpoints (`short`, `medium`, `long`) onto NVMe.
    let mut prompts = Vec::new();
    for &(ckpt, seed, _) in &CASES {
        let p = reuse_ids(ckpt + DELTA, seed, vocab);
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        feed_chunked(&mut exec, &mut st, &p[..ckpt]);
        assert!(exec.save_prefix(&st, &p[..ckpt], SaveKind::Block).unwrap());
        exec.background_drain();
        prompts.push(p);
    }

    let mut records = Vec::new();
    for (&(ckpt, _, label), prompt) in CASES.iter().zip(&prompts) {
        let snap_bytes = shape.bytes(ckpt - 1).expect("snap bytes");

        // 1. Ground-truth cold prefill (`[0..ckpt]` in `CHUNK` pieces + `[ckpt..]` so chunk splits match).
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let tc0 = Instant::now();
        feed_chunked(&mut exec, &mut st, &prompt[..ckpt]);
        feed_chunked(&mut exec, &mut st, &prompt[ckpt..]);
        let actual_cold_ms = tc0.elapsed().as_secs_f64() * 1_000.0;
        let cold_toks = decode_4(&mut exec, &mut st);

        // 2. Ground-truth NVMe restore + delta prefill (`cost_gate = false`).
        set_cost_gate_override_for_test(Some(false));
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let tr0 = Instant::now();
        let forced_reused = exec.restore_prefix(&mut st, prompt).unwrap();
        let actual_restore_ms = tr0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(forced_reused, ckpt);
        let td0 = Instant::now();
        feed_chunked(&mut exec, &mut st, &prompt[forced_reused..]);
        let actual_delta_ms = td0.elapsed().as_secs_f64() * 1_000.0;
        let actual_restored_total_ms = actual_restore_ms + actual_delta_ms;
        let nvme_toks = decode_4(&mut exec, &mut st);
        assert_eq!(nvme_toks, cold_toks, "Raon-1 {label} greedy parity");
        set_cost_gate_override_for_test(None);

        // 3. Live cost-gated run (`FIFI_KV_DISK_COST_GATE=1` default) with trace capture!
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        begin_cost_gate_trace_for_test();
        let gated_reused = exec.restore_prefix(&mut st, prompt).unwrap();
        let trace = take_cost_gate_trace_for_test().expect("trace");
        assert!(
            trace.decision_count >= 1,
            "expected calibrated cost gate evaluation"
        );
        let (_, cand_len, est) = trace.decisions[0];
        assert_eq!(cand_len, ckpt);
        let gate_promoted = gated_reused == ckpt;
        assert_eq!(gate_promoted, est.favors_restore());
        let optimal_favors_restore = actual_restored_total_ms <= actual_cold_ms;
        let decision_correct = gate_promoted == optimal_favors_restore;

        eprintln!(
            "[raon1/{label}] ckpt={ckpt}/{} ({} B) | pred_restore={:.1}ms pred_delta={:.1}ms pred_tot={:.1}ms vs pred_cold={:.1}ms (gate={}) | actual_restore={:.1}ms actual_delta={:.1}ms actual_tot={:.1}ms vs actual_cold={:.1}ms (optimal={}, correct={})",
            prompt.len(),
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
        );
        records.push(serde_json::json!({
            "family": "raon1_cuda",
            "bucket": label,
            "cached_tokens": ckpt,
            "prompt_tokens": prompt.len(),
            "snapshot_bytes": snap_bytes,
            "pred_restore_ms": est.restore_ms,
            "pred_delta_ms": est.delta_prefill_ms,
            "pred_restored_total_ms": est.total_restored_ms(),
            "pred_cold_ms": est.cold_prefill_ms,
            "actual_restore_ms": actual_restore_ms,
            "actual_delta_ms": actual_delta_ms,
            "actual_restored_total_ms": actual_restored_total_ms,
            "actual_cold_ms": actual_cold_ms,
            "gate_decision": if gate_promoted { "restore" } else { "cold" },
            "optimal_decision": if optimal_favors_restore { "restore" } else { "cold" },
            "decision_correct": decision_correct,
            "exact_token_parity": true,
        }));
    }

    if let Ok(out) = std::env::var("FIFI_RAON_COST_GATE_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&records).unwrap())
            .expect("write raon cost gate json");
    }
}

/// Records the loaded device's loop account (visits, replay bytes, resident bytes, admission
/// figures) to `FIFI_RAON_LOOP_ACCOUNT_OUT` when set, and pins it to the planned depth.
/// Run once with `FIFI_RAON_LOOP_PASSES` unset and once with `=2`: the two records are the
/// measured memory accounting (the T = 2 delta must be per-pass state plus attention rows,
/// never weights).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn looped_depth_reports_visits_state_and_resident_bytes() {
    require_device("looped_depth_reports_visits_state_and_resident_bytes");
    let path = model_path();
    let device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let account = device.loop_account().expect("loop account");
    let passes = account["passes"].as_u64().expect("passes");
    assert!(matches!(passes, 1 | 2), "this build serves 1 and 2");
    // 25 physical layers, the 11 of layers 12 to 22 visited once per pass.
    assert_eq!(account["physical_layers"].as_u64(), Some(25));
    assert_eq!(account["core_layers"].as_u64(), Some(11));
    let visits = 25 + 11 * (passes - 1);
    assert_eq!(account["logical_visits"].as_u64(), Some(visits));
    assert_eq!(account["replay_visits"].as_u64(), Some(11 * (passes - 1)));
    assert_eq!(
        account["replay_state_bytes"].as_u64() == Some(0),
        passes == 1,
        "replay bytes come from the second pass only"
    );
    // One F16 MLA latent row (576 values) per attention visit per position: 7 attention
    // visits at T = 1, two more per pass (layers 15 and 19 are in the core).
    let kv = account["kv_bytes_per_position"]
        .as_u64()
        .expect("kv per position");
    assert_eq!(kv, (2 * passes + 5) * 576 * 2);
    let slots = device.delta_slots().len();
    assert_eq!(slots, 18 + 9 * (passes as usize - 1));
    eprintln!("loop account {account}");
    if let Ok(out) = std::env::var("FIFI_RAON_LOOP_ACCOUNT_OUT") {
        std::fs::write(
            &out,
            serde_json::to_string_pretty(&account).expect("account json"),
        )
        .expect("write raon loop account json");
    }
}

/// Every pass over the core carries its own state: after a prefill, block 12's first- and
/// second-pass delta records and convolution rings differ (aliased slots would be identical).
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn looped_passes_hold_independent_state() {
    use crate::family::step::snapshot::PartKind;
    require_device("looped_passes_hold_independent_state");
    let path = model_path();
    let mut device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let tier = device
        .planned_tier_plan()
        .expect("Raon1Device::load must populate StepKvTierPlan");
    assert_eq!(tier.rows, device.cells());
    assert_eq!(tier.device_positions, device.cells() as u64);
    let passes = device.loop_account().expect("loop account")["passes"]
        .as_u64()
        .expect("passes") as usize;
    let prompt = synthetic_tokens(48);
    device.feed(&prompt, 0, HeadRows::None).expect("prefill");
    let snap = device.export_snapshot(prompt.len()).expect("snapshot");
    let parts = device
        .snapshot_shape()
        .parts(prompt.len())
        .expect("shape parts");
    let slots = device.delta_slots();
    let total = slots.len();
    assert_eq!(total, 18 + 9 * (passes - 1));
    let start_of = |kind: PartKind| {
        let mut offset = 0usize;
        for part in &parts {
            if part.kind == kind {
                return offset;
            }
            offset += part.bytes;
        }
        panic!("no {kind:?} part in the Raon-1 snapshot")
    };
    let each_of = |kind: PartKind| {
        let bytes = parts.iter().find(|p| p.kind == kind).expect("part").bytes;
        assert_eq!(bytes % total, 0, "one region per delta visit: {kind:?}");
        bytes / total
    };
    // The delta region of `slot` in a snapshot: the fixed parts come first, so the offset
    // is the same for a snapshot of any length.
    fn region<'a>(
        snap: &'a crate::family::step::snapshot::StateSnapshot,
        start: usize,
        each: usize,
    ) -> impl Fn(usize) -> Vec<u8> + 'a {
        move |slot| snap.data[start + slot * each..start + (slot + 1) * each].to_vec()
    }
    let (record, ring) = (
        region(&snap, start_of(PartKind::Record), each_of(PartKind::Record)),
        region(&snap, start_of(PartKind::Ring), each_of(PartKind::Ring)),
    );
    let block_12: Vec<usize> = slots
        .iter()
        .filter(|(block, _)| *block == 12)
        .map(|(_, slot)| *slot)
        .collect();
    assert_eq!(
        block_12.len(),
        passes,
        "one delta slot per pass over block 12"
    );
    let first = record(block_12[0]);
    eprintln!(
        "delta slots {total}, block 12 slots {block_12:?}, record slot {} B, ring slot {} B",
        first.len(),
        ring(block_12[0]).len()
    );
    if let Some(&second) = block_12.get(1) {
        assert_ne!(
            first,
            record(second),
            "block 12's second pass needs its own record"
        );
        assert_ne!(
            ring(block_12[0]),
            ring(second),
            "and its own convolution ring"
        );
    }
    // The slots are live state: a further step moves block 12's first-pass record.
    device
        .feed(&[prompt[0]], prompt.len(), HeadRows::None)
        .expect("decode");
    let after = device.export_snapshot(prompt.len() + 1).expect("snapshot");
    let moved = region(
        &after,
        start_of(PartKind::Record),
        each_of(PartKind::Record),
    );
    assert_ne!(
        first,
        moved(block_12[0]),
        "a decode step must advance the record"
    );
}

/// Incremental decode correctness at the planned depth: a prefill split across two feeds
/// reproduces the one-shot logits and the next decode step within the rule noise, with the
/// same greedy pick.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn looped_depth_piecewise_prefill_and_decode_match_one_shot() {
    require_device("looped_depth_piecewise_prefill_and_decode_match_one_shot");
    let path = model_path();
    let mut device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let tier = device
        .planned_tier_plan()
        .expect("Raon1Device::load must populate StepKvTierPlan");
    assert_eq!(tier.rows, device.cells());
    assert_eq!(tier.device_positions, device.cells() as u64);
    let passes = device.loop_account().expect("loop account")["passes"]
        .as_u64()
        .expect("passes");
    let tokens = synthetic_tokens(64);
    let cut = 20;
    let whole = device
        .feed(&tokens, 0, HeadRows::Last)
        .expect("one-shot prefill")
        .remove(0);
    let whole_step = device
        .feed(&[tokens[0]], tokens.len(), HeadRows::Last)
        .expect("one-shot decode")
        .remove(0);
    device.reset().expect("reset");
    device
        .feed(&tokens[..cut], 0, HeadRows::None)
        .expect("first piece");
    let split = device
        .feed(&tokens[cut..], cut, HeadRows::Last)
        .expect("second piece")
        .remove(0);
    let split_step = device
        .feed(&[tokens[0]], tokens.len(), HeadRows::Last)
        .expect("split decode")
        .remove(0);
    let (prefill_diff, decode_diff) = (
        max_abs_diff(&whole, &split),
        max_abs_diff(&whole_step, &split_step),
    );
    eprintln!(
        "passes {passes}: piecewise prefill max|diff| {prefill_diff:.4}, decode {decode_diff:.4}"
    );
    // Twice the activation-rule gap measured on the fixture (1.67) bounds the chunk-shape noise.
    assert!(prefill_diff <= 4.0, "piecewise prefill diff {prefill_diff}");
    assert!(decode_diff <= 4.0, "piecewise decode diff {decode_diff}");
    assert_eq!(top_k(&whole, 1), top_k(&split, 1), "greedy pick");
    assert_eq!(
        top_k(&whole_step, 1),
        top_k(&split_step, 1),
        "greedy pick after decode"
    );
}

/// Batched compact scoring on `Raon1Device` matches serial `compact_row` across multi-stream mHC
/// collapse and looped-depth passes, preserves DeltaNet/MLA state for subsequent decode steps, and
/// refuses invalid inputs before mutating device state.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn compact_rows_batch_matches_serial_and_preserves_state() {
    use crate::family::session::TokenStepper;
    use crate::family::step::stepper::DeviceStepper;

    require_device("compact_rows_batch_matches_serial_and_preserves_state");
    let path = model_path();
    let device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let vocab = device.vocab();
    let passes = device
        .loop_account()
        .and_then(|v| v["passes"].as_u64())
        .unwrap_or(1);
    let mut step = DeviceStepper::over(device).expect("device stepper");
    let tokens: Vec<u32> = (0..40u32).map(|i| 100 + ((i * 7919) % 4096)).collect();
    let prompt_len = 8usize;
    let inputs = &tokens[prompt_len - 1..tokens.len() - 2];
    let selected = &tokens[prompt_len..tokens.len() - 1];
    let (tail_in, tail_sel) = (tokens[tokens.len() - 2], tokens[tokens.len() - 1]);

    // Invalid inputs must fail without advancing `step.fed()`.
    step.feed_rows(&tokens[..prompt_len - 1]).expect("prefix");
    let fed_before = step.fed();
    assert!(step.compact_rows_batch(&[1, 2], &[3], vocab).is_err());
    assert!(
        step.compact_rows_batch(&[vocab as u32, 2], &[3, 4], vocab)
            .is_err()
    );
    assert!(
        step.compact_rows_batch(&[1, 2], &[3, vocab as u32], vocab)
            .is_err()
    );
    assert_eq!(step.fed(), fed_before, "invalid batch mutated cursor");

    // Serial path.
    let mut serial = Vec::with_capacity(inputs.len());
    for (&inp, &sel) in inputs.iter().zip(selected.iter()) {
        serial.push(
            step.compact_row(inp, sel, vocab)
                .expect("serial row")
                .expect("compact row"),
        );
    }
    let serial_after = step
        .compact_row(tail_in, tail_sel, vocab)
        .expect("serial after")
        .expect("compact row");

    // Batched path on exact same prefix + continuation + follow-up step.
    step.reset().expect("reset");
    step.feed_rows(&tokens[..prompt_len - 1]).expect("prefix");
    let batched = step
        .compact_rows_batch(inputs, selected, vocab)
        .expect("batched rows")
        .expect("batched enabled");
    let batch_after = step
        .compact_row(tail_in, tail_sel, vocab)
        .expect("batched after")
        .expect("compact row");

    assert_eq!(batched.len(), serial.len());
    let mut max_lp_diff = 0.0f64;
    let mut max_ent_diff = 0.0f64;
    let mut argmax_eq = 0usize;
    for (i, (s, b)) in serial.iter().zip(batched.iter()).enumerate() {
        max_lp_diff = max_lp_diff.max((s.selected_logprob - b.selected_logprob).abs());
        max_ent_diff = max_ent_diff.max((s.entropy - b.entropy).abs());
        if s.argmax == b.argmax {
            argmax_eq += 1;
        }
        assert!(
            b.selected_logprob.is_finite() && b.entropy.is_finite() && b.margin.is_finite(),
            "row {i} non-finite: {b:?}"
        );
    }
    let after_lp_diff = (serial_after.selected_logprob - batch_after.selected_logprob).abs();
    eprintln!(
        "raon1 compact_rows_batch passes={passes} m={}: max|dlp|={max_lp_diff:.5} max|dent|={max_ent_diff:.5} argmax={argmax_eq}/{} after|dlp|={after_lp_diff:.5}",
        inputs.len(),
        inputs.len(),
    );
    assert!(
        max_lp_diff <= 0.35,
        "batched logprob drifted: {max_lp_diff}"
    );
    assert!(
        after_lp_diff <= 0.35,
        "post-batch follow-up logprob drifted: {after_lp_diff}"
    );
}

/// The shared window-parity sweep on the served Raon-1 step (`family::step::window_parity`): one
/// teacher-forced stream (`FIFI_WINDOW_PARITY_PROMPT`'s ids through the file's tokenizer, else
/// 64 hashed ids) in one-row steps, which take `step_decode`, and in windows through the
/// multi-row walk with every row's head, every arm on a freshly loaded model. The walk holds
/// chunks to the single rows within a tolerance, so the sweep records instead of gating: it
/// prints the receipt and, with `FIFI_WINDOW_PARITY_OUT` set, writes `<prefix>.raon1.json`.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_windows_beside_the_served_decode() {
    use crate::family::step::window_parity;

    let path = model_path();
    require_device("raon1_windows_beside_the_served_decode");
    let vocab = open_raon_1_mini_preview(&path, None)
        .expect("the Raon-1 file")
        .spec()
        .vocab as usize;
    let open = || Raon1Device::load(&path, Some(4096), &mut |_| {});
    let window_rows = |step: &mut Raon1Device, tokens: &[u32], pos: usize| {
        step.feed(
            tokens,
            pos,
            if tokens.len() < 2 {
                HeadRows::Last
            } else {
                HeadRows::All
            },
        )
    };
    let ids = window_parity::stream_ids(&path, 64, vocab).expect("the stream");
    let (report, rows) = window_parity::sweep(open, window_rows, &ids, &[1, 2, 8, 9, 14, 16])
        .expect("the sweep runs");
    assert_eq!(report.operation, "raon1");
    assert!(rows.iter().all(|arm| arm.len() == ids.len()));
    for arm in &report.arms {
        eprintln!(
            "raon1 window parity k={}: {:.2} s, dispatches {:?}, evict {:?}, difference {:?}",
            arm.k, arm.seconds, arm.dispatches, arm.evict, arm.difference
        );
    }
    if let Ok(prefix) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
        std::fs::write(format!("{prefix}.raon1.json"), report.to_json()).expect("the receipt");
    }
}

/// The shared solo-start arm on the served Raon-1 step (`window_parity::arm_from`): the first
/// `FIFI_WINDOW_PARITY_SOLO_START` ids one row at a time, then windows of `FIFI_WINDOW_PARITY_SOLO_K`
/// from there. Writes `<prefix>.k<k>` (the rows from the start) and `.ids`, the cross-family
/// counterpart of the Qwen solo-start arm; compare with a one-row receipt at the same offset by
/// `row_hash`. Reuses the sweep's open/feed closures over the shared harness, no family copy.
#[test]
#[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
fn raon1_windows_from_a_solo_start() {
    use crate::family::step::window_parity;

    let path = model_path();
    require_device("raon1_windows_from_a_solo_start");
    let k: usize = std::env::var("FIFI_WINDOW_PARITY_SOLO_K").map_or(2, |v| v.parse().unwrap());
    let start: usize =
        std::env::var("FIFI_WINDOW_PARITY_SOLO_START").map_or(8, |v| v.parse().unwrap());
    let count: usize =
        std::env::var("FIFI_WINDOW_PARITY_TOKENS").map_or(64, |v| v.parse().unwrap());
    let vocab = open_raon_1_mini_preview(&path, None)
        .expect("the Raon-1 file")
        .spec()
        .vocab as usize;
    let mut step = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("the Raon-1 step");
    let mut window_rows = |step: &mut Raon1Device, tokens: &[u32], pos: usize| {
        step.feed(
            tokens,
            pos,
            if tokens.len() < 2 {
                HeadRows::Last
            } else {
                HeadRows::All
            },
        )
    };
    let ids = window_parity::stream_ids(&path, count, vocab).expect("the stream");
    let rows = window_parity::arm_from(&mut step, &mut window_rows, &ids, k, start)
        .expect("the solo-start arm");
    eprintln!(
        "raon1 window parity k={k} from {start}: {} rows",
        rows.len()
    );
    if let Ok(prefix) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        std::fs::write(format!("{prefix}.ids"), bytes).expect("the ids");
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(format!("{prefix}.k{k}"), bytes).expect("the rows");
    }
}

/// Real full-release checkpoint check: per-request effort switching updates logits and replays cleanly.
#[test]
#[ignore = "needs RAON_FULL_Q4_KM (or RAON_Q4_KM) and a device; run with --ignored"]
fn the_full_release_effort_steering_changes_logits_and_replays_cleanly() {
    use crate::family::step::stepper::DeviceStep;
    use crate::tokenizer::ReasoningEffort;

    let path = PathBuf::from(
        std::env::var("RAON_FULL_Q4_KM")
            .or_else(|_| std::env::var("RAON_Q4_KM"))
            .expect("RAON_FULL_Q4_KM or RAON_Q4_KM must name a Raon-1 GGUF"),
    );
    require_device("the_full_release_effort_steering_changes_logits_and_replays_cleanly");
    let mut device = Raon1Device::load(&path, Some(4096), &mut |_| {}).expect("device load");
    let (def_alpha, is_def) = device
        .resolve_forward_steer_effort(None)
        .expect("resolve default")
        .expect("steering configured");
    assert!(is_def);
    assert!((def_alpha - 0.05).abs() < 1e-6);
    assert!(matches!(
        device.set_forward_steer_effort(Some(ReasoningEffort::Minimal)),
        Err(EngError::BadRequest(_))
    ));
    let prompt: [u32; 8] = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000];
    let mut run = |effort: Option<ReasoningEffort>| -> Vec<f32> {
        device.set_forward_steer_effort(effort).expect("set effort");
        device.reset().expect("reset");
        let rows = device.feed(&prompt, 0, HeadRows::Last).expect("prefill");
        assert!(!rows.is_empty());
        let dec = device
            .feed(&[1234], prompt.len(), HeadRows::Last)
            .expect("decode");
        dec.into_iter().next().expect("decode row")
    };
    let low = run(Some(ReasoningEffort::Low));
    let high = run(Some(ReasoningEffort::High));
    let max = run(Some(ReasoningEffort::Max));
    let none = run(Some(ReasoningEffort::None));
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(max_diff(&low, &max) > 1e-3, "low vs max diff too small");
    assert!(max_diff(&high, &max) > 1e-4, "high vs max diff too small");
    for (i, (&n, &m)) in none.iter().zip(&max).enumerate() {
        assert_eq!(n.to_bits(), m.to_bits(), "none vs max mismatch at {i}");
    }
    // Verify graph replay works cleanly after switching back to Low.
    let low_replay = run(Some(ReasoningEffort::Low));
    let _ = device
        .feed(&[1235], prompt.len() + 1, HeadRows::Last)
        .expect("decode 2");
    assert!(
        max_diff(&low, &low_replay) < 1e-4,
        "low repeat drifted after dynamic switch"
    );
}
