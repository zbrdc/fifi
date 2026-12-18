//! The device against the host on the small model: the same tokens through the CUDA driver
//! (trunk upload, native projections, DeltaNet scan in the tiled order, native MoE block, host
//! PLE feed) and through the host forward over the same file. The weights are one set of bytes;
//! the device quantizes its activations to q8_1 and widens some tensors to half precision, so the
//! logits agree to a tolerance and the arg-max agrees exactly.
//!
//! Each test needs the card and holds a CUDA adapter lease for its process, and a process holds
//! at most two: run them by name, one per process, with `--ignored`.

use super::{
    GgufModel, host,
    placement::ExpertSetup,
    smallmodel::{Small, write_small, write_small_out_proj, write_small_with},
};
use crate::family::{
    project::cuda::CudaProjector,
    qwen::flash_next::cuda::{
        driver::TokenDriver,
        gguf_device::{GgufDevice, gguf_driver},
        pack_feeds::PackFeeds,
    },
    session::TokenStepper,
};

/// The GGUF start through the factory, as an operator who set the switch and the entry's
/// `cuda_decode` would: the small model of `dir`, with its tokenizer files beside it.
fn start_small(
    dir: &std::path::Path,
    ready: crate::sched::worker::ReadyNote,
) -> crate::family::qwen::flash_next::factory::StartedEngine {
    let options = crate::family::qwen::flash_next::settings::FlashOptions {
        cuda_decode: Some(true),
        ..Default::default()
    };
    let env = crate::family::qwen::flash_next::settings::FlashEnv {
        gguf_start: Some("1".into()),
        ..Default::default()
    };
    crate::family::qwen::flash_next::factory::start_engine_resolved(
        dir,
        dir,
        Some(&options),
        &env,
        false,
        None,
        ready,
    )
    .expect("the engine starts")
    .0
}

/// The driver over the small model, owning its model, card handle and weights.
fn driver_of(small: &Small, positions: usize) -> TokenDriver<GgufDevice, PackFeeds> {
    let model = GgufModel::open(&small.first)
        .expect("open")
        .expect("a qwen4exp model");
    let projector = CudaProjector::new().expect("the card");
    gguf_driver(
        model,
        projector,
        8 << 20,
        positions,
        2,
        ExpertSetup::Resident,
    )
    .expect("the driver")
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("nonempty")
}

/// How far the device logits sit from the host's over a token sequence.
struct Agreement {
    /// The largest absolute difference at any position.
    worst: f32,
    /// The largest ratio of a position's difference to its bound.
    worst_ratio: f32,
    /// Positions whose top-1 matched, and positions whose host margin was too small to ask.
    matched: usize,
    undecided: usize,
    /// Positions where a selection was close enough to flip: the run stops at the first.
    flippable: usize,
    /// Positions whose difference was held to the bound.
    compared: usize,
}

/// The activation rounding step of the device, as a fraction of a block's largest value: a q8_1
/// block stores 8-bit integers at scale `amax / 127`, so a value is off by at most half a step.
const Q8_HALF_STEP: f32 = 0.5 / 127.0;

/// The bound on a logit's difference at a position whose host logits reach `scale`. Every
/// quantized projection (about twelve a layer and the head) adds an independent relative error of
/// at most half a q8_1 step; independent errors add in quadrature, and the logit row is a
/// linear read-out of values of the size of `scale`.
fn bound(layers: usize, scale: f32) -> f32 {
    Q8_HALF_STEP * ((12 * layers + 1) as f32).sqrt() * scale
}

/// Runs `tokens` through the device and the host forward over the small model of `layers`
/// layers and compares every position: each difference stays under [`bound`], and where the
/// host's top-1 leads the second by more than twice the bound the device picks the same id.
fn agreement(small: &Small, layers: usize, tokens: &[u32]) -> Agreement {
    let model: &'static GgufModel = Box::leak(Box::new(
        GgufModel::open(&small.first)
            .expect("open")
            .expect("a qwen4exp model"),
    ));
    let mut driver = driver_of(small, tokens.len() + 8);
    let reference = host::HostModel::load(model, layers).expect("host layers");
    crate::family::step::indexer::margins::take();
    let want = host::run(model, &reference, tokens, 2).expect("host forward");
    // A selection whose last kept block leads the first dropped one by less than twice the
    // bound's relative error can flip under the device's activation rounding; a flip changes
    // the attended positions, so the position is not a test of the arithmetic.
    let flip_gap = 2.0 * f64::from(bound(layers, 1.0));
    let mut sensitive = std::collections::BTreeSet::new();
    for (pos, gap) in crate::family::step::indexer::margins::take() {
        if gap < flip_gap {
            sensitive.insert(pos as usize);
        }
    }
    let mut out = Agreement {
        worst: 0.0,
        worst_ratio: 0.0,
        matched: 0,
        undecided: 0,
        flippable: 0,
        compared: 0,
    };
    for (at, &token) in tokens.iter().enumerate() {
        let got = driver.logits(token).expect("device logits");
        let host_row = &want.logits[at];
        assert_eq!(got.len(), host_row.len());
        assert!(got.iter().all(|v| v.is_finite()), "position {at}");
        let diff = got
            .iter()
            .zip(host_row)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = host_row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let limit = bound(layers, scale);
        if sensitive.contains(&at) {
            eprintln!(
                "position {at}: a selection within the flip gap, difference {diff} not asserted"
            );
            out.flippable += 1;
            // Past a flip the recurrent state differs, so no later position tests the arithmetic.
            break;
        }
        out.compared += 1;
        assert!(
            diff <= limit,
            "position {at}: difference {diff} over the bound {limit} (scale {scale})"
        );
        out.worst = out.worst.max(diff);
        out.worst_ratio = out.worst_ratio.max(diff / limit);
        let top = argmax(host_row);
        let second = host_row
            .iter()
            .enumerate()
            .filter(|(id, _)| *id != top)
            .map(|(_, v)| *v)
            .fold(f32::MIN, f32::max);
        if host_row[top] - second > 2.0 * limit {
            assert_eq!(argmax(&got), top, "position {at}");
            out.matched += 1;
        } else {
            out.undecided += 1;
        }
    }
    eprintln!(
        "{} positions, {layers} layers: worst difference {}, worst ratio to the bound {:.3}, top-1 matched {}, undecided {}, compared {}, flippable {}",
        tokens.len(),
        out.worst,
        out.worst_ratio,
        out.matched,
        out.undecided,
        out.compared,
        out.flippable
    );
    out
}

fn sequence(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| (i * 37 + 11) % 512).collect()
}

#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn the_device_logits_follow_the_host_forward_on_the_small_model() {
    let small = write_small(7);
    let got = agreement(&small, 4, &[5, 9, 200, 17, 33, 481]);
    assert!(got.matched >= 2, "{} of 6 positions decided", got.matched);
}

/// The out-projection of a K type has blocks of 256 values over heads of 128. Only the staged
/// plan has the head-tile slot for such a block; this step, which has none, projects the scan's
/// output as it lies, and the logits follow the host forward as they do with a Q8_0 matrix.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn the_device_logits_follow_the_host_forward_with_a_q6_k_out_projection() {
    let small = write_small_out_proj(7, crate::weights::GgufType::Q6K);
    let got = agreement(&small, 4, &[5, 9, 200, 17, 33, 481]);
    assert!(got.matched >= 2, "{} of 6 positions decided", got.matched);
}

/// A prompt past the indexer's budget (4 positions, the block ratio of the model) over two QSA
/// layers: from the eighth token on the selection drops blocks. The run is held to the bound up
/// to the first selection that the device's rounding may flip.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn the_device_follows_the_host_when_the_indexer_drops_positions() {
    let small = write_small_with(7, 8, 4);
    let got = agreement(&small, 8, &sequence(48));
    // Dropping starts at position 7: the positions before the first flippable selection hold
    // at least ten of them.
    assert!(got.compared >= 17, "{} positions compared", got.compared);
}

/// More than a thousand positions deep, over two QSA layers whose indexer keeps every block
/// (a budget past the depth), so no selection can flip and every position is held to the bound.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn the_device_follows_the_host_a_thousand_positions_deep() {
    let small = write_small_with(7, 8, 2048);
    let got = agreement(&small, 8, &sequence(1030));
    assert_eq!(got.compared, 1030, "every position is compared");
    assert!(
        got.matched >= 400,
        "{} of 1030 positions decided",
        got.matched
    );
}

fn time_run<S: TokenStepper>(driver: &mut S) -> f64 {
    driver.reset().expect("reset");
    let start = std::time::Instant::now();
    for at in 0..48u32 {
        let logits = driver.logits(5 + at * 7 % 400).expect("logits");
        assert!(logits.iter().all(|v| v.is_finite()));
    }
    start.elapsed().as_secs_f64() * 1e3 / 48.0
}

/// Decode time per token on the small model, which picks ten experts per layer: the median of
/// five runs of 48 tokens after one warm-up run. It prints the figure; the check is that every
/// run completes and the logits stay finite.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn the_decode_time_per_token_on_the_small_model() {
    let small = write_small(7);
    let mut driver = driver_of(&small, 128);
    time_run(&mut driver);
    let mut times: Vec<f64> = (0..5).map(|_| time_run(&mut driver)).collect();
    times.sort_by(f64::total_cmp);
    eprintln!(
        "decode ms per token on the small model: median {:.3}, runs {times:.3?}",
        times[2]
    );
}

/// A tokenizer of eight single-letter tokens, the shape the family tests use.
const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;

/// A default start of the engine factory on a directory holding the small model and a
/// tokenizer: the plan, the upload and the executor are the served ones, and the greedy tokens
/// of a job equal the host forward's own greedy choice over the tokenizer's eight ids.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn an_engine_started_on_the_small_gguf_serves_the_greedy_tokens_of_the_host_forward() {
    use crate::{
        family::{executor::GenerationState, sampler::Sampler},
        sched::{
            job::{Job, JobEvent},
            worker::EngineNote,
        },
        tokenizer::{IncrementalDecoder, Tokenizer},
    };
    const NEW_TOKENS: usize = 6;
    let small = write_small(7);
    let dir = small.dir.path();
    for (name, text) in [
        ("tokenizer.json", TOKENIZER_JSON),
        (
            "tokenizer_config.json",
            r#"{"eos_token":"h","chat_template":"{{ messages[0].content }}"}"#,
        ),
    ] {
        std::fs::write(dir.join(name), text).expect("tokenizer file");
    }
    let prompt = [1u32, 2, 3];

    let model: &'static GgufModel = Box::leak(Box::new(
        GgufModel::open(&small.first)
            .expect("open")
            .expect("a qwen4exp model"),
    ));
    let reference = host::HostModel::load(model, 4).expect("host layers");
    let mut tokens = prompt.to_vec();
    let mut want = Vec::new();
    for _ in 0..NEW_TOKENS {
        let run = host::run(model, &reference, &tokens, 2).expect("host forward");
        let last = run.logits.last().expect("logits");
        let next = argmax(&last[..8]) as u32;
        want.push(next);
        tokens.push(next);
    }

    let (tx, rx) = std::sync::mpsc::channel();
    let started = start_small(
        dir,
        Some(Box::new(move |note| tx.send(note).expect("note"))),
    );
    if let EngineNote::Failed(why) = rx.recv().expect("a note") {
        panic!("the start failed: {why}");
    }
    let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
    let state =
        GenerationState::with_sampler(IncrementalDecoder::new(&tokenizer), Sampler::greedy())
            .with_max_tokens(NEW_TOKENS as u32);
    let (job, mut response) = Job::new(prompt.to_vec(), state).expect("job");
    started.engine.handle().try_submit(job).expect("submit");
    let mut got = Vec::new();
    while let Some(event) = response.events.blocking_recv() {
        match event {
            JobEvent::Batch(batch) => got.extend(batch.tokens),
            JobEvent::Error(error) => panic!("{error:?}"),
            JobEvent::Overloaded { message, .. } => panic!("overloaded: {message}"),
            JobEvent::Started | JobEvent::Finished(_) => {}
        }
    }
    eprintln!("engine tokens {got:?}, host greedy tokens {want:?}");
    assert!(started.engine.shutdown().failure.is_none());
    assert_eq!(got, want);
}

/// Stopping the engine returns the card memory it took. The reading before the start is taken
/// with a card handle already open, so the context's own bytes are in both readings.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn stopping_the_engine_gives_back_its_card_memory() {
    use crate::sched::worker::EngineNote;
    const SLACK: usize = 256 << 20;
    let small = write_small(7);
    let dir = small.dir.path();
    for (name, text) in [
        ("tokenizer.json", TOKENIZER_JSON),
        (
            "tokenizer_config.json",
            r#"{"eos_token":"h","chat_template":"{{ messages[0].content }}"}"#,
        ),
    ] {
        std::fs::write(dir.join(name), text).expect("tokenizer file");
    }
    let probe = CudaProjector::new().expect("the card");
    let before = probe.memory_info().expect("memory").free;
    let live_before = crate::kernels::cuda::live_device_bytes();
    let (tx, rx) = std::sync::mpsc::channel();
    let started = start_small(
        dir,
        Some(Box::new(move |note| tx.send(note).expect("note"))),
    );
    if let EngineNote::Failed(why) = rx.recv().expect("a note") {
        panic!("the start failed: {why}");
    }
    let during = probe.memory_info().expect("memory").free;
    let live_during = crate::kernels::cuda::live_device_bytes();
    assert!(started.engine.shutdown().failure.is_none());
    let after = probe.memory_info().expect("memory").free;
    let live_after = crate::kernels::cuda::live_device_bytes();
    eprintln!(
        "live device bytes: before {live_before}, running {live_during}, stopped {live_after}"
    );
    assert!(
        live_during > live_before,
        "the running engine holds buffers"
    );
    assert_eq!(
        live_after, live_before,
        "the stopped engine freed every buffer"
    );
    eprintln!(
        "card free MiB: before {}, running {}, stopped {}",
        before >> 20,
        during >> 20,
        after >> 20
    );
    assert!(
        after + SLACK >= before,
        "the stopped engine kept {} MiB",
        (before - after) >> 20
    );
}

/// Where the first difference sits: the residual stream after every layer, device against host,
/// at the positions around the first one where the indexer drops blocks.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn which_layer_first_differs_when_the_indexer_drops_positions() {
    let small = write_small_with(7, 8, 4);
    let model: &'static GgufModel = Box::leak(Box::new(
        GgufModel::open(&small.first)
            .expect("open")
            .expect("a qwen4exp model"),
    ));
    let tokens = sequence(27);
    let mut driver = driver_of(&small, tokens.len() + 8);
    let reference = host::HostModel::load(model, 8).expect("host layers");
    let want = host::run(model, &reference, &tokens, 2).expect("host forward");
    crate::family::qwen::flash_next::cuda::gguf_device::layer_trace::start();
    for (at, &token) in tokens.iter().enumerate() {
        driver.logits(token).expect("device logits");
        let streams = crate::family::qwen::flash_next::cuda::gguf_device::layer_trace::take();
        let mut line = format!("position {at}:");
        for (layer, got) in streams.iter().enumerate() {
            let host_stream = &want.layer_out[at][layer];
            let scale = host_stream.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = got
                .iter()
                .zip(host_stream)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            line.push_str(&format!(" L{layer} {:.4}", diff / scale.max(1e-6)));
        }
        eprintln!("{line}");
    }
}

/// The real file's first two layers on the card against the host forward from the file's own
/// dequantized weights, token by token: the residual stream after each layer stays within the
/// activation-rounding bound. The experts are cached, `FIFI_FLASH_SLOTS` (default 64) per layer
/// and read from the file on a miss; the host decodes each picked expert from the file.
/// Needs FIFI_FLASH_GGUF and the card.
#[test]
#[ignore = "needs a GPU and the real file"]
fn real_file_first_layers_follow_the_host_with_streamed_experts() {
    // A run ignored on purpose: an unresolved location fails instead of passing vacuously.
    let path = crate::test_paths::required("FIFI_FLASH_GGUF");
    let open = || {
        GgufModel::open(&path)
            .expect("open the real model")
            .expect("a qwen4exp model at FIFI_FLASH_GGUF")
    };
    let model: &'static GgufModel = Box::leak(Box::new(open()));
    let slots: usize = std::env::var("FIFI_FLASH_SLOTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(64);
    let stacks = super::placement::layer_stacks(model).expect("stacks");
    let placement = super::placement::cache_plan(&stacks, model.config().top_k(), slots, 0);
    eprintln!("placement: {placement}");
    let projector = CudaProjector::new().expect("the card");
    let tokens = [760u32, 6511, 314];
    let mut driver = gguf_driver(
        open(),
        projector,
        64 << 20,
        tokens.len() + 8,
        2,
        ExpertSetup::Cached(placement),
    )
    .expect("the driver");
    let layers = 2;
    let reference = host::HostModel::load(model, layers).expect("host layers");
    let want = host::run(model, &reference, &tokens, 2).expect("host forward");
    crate::family::qwen::flash_next::cuda::gguf_device::layer_trace::start();
    for (at, &token) in tokens.iter().enumerate() {
        driver.logits(token).expect("device logits");
        let streams = crate::family::qwen::flash_next::cuda::gguf_device::layer_trace::take();
        // `split_at` panics on a short trace, as indexing each layer did.
        let (traced, _) = streams.split_at(layers);
        for (layer, got) in traced.iter().enumerate() {
            let host_stream = &want.layer_out[at][layer];
            let scale = host_stream.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = got
                .iter()
                .zip(host_stream)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let limit = bound(layer + 1, scale);
            eprintln!(
                "token {at} layer {layer}: max difference {diff:.5} against the bound {limit:.5} (scale {scale:.3})"
            );
            assert!(
                got.iter().all(|v| v.is_finite()) && diff <= limit,
                "token {at} layer {layer}: difference {diff} over the bound {limit}"
            );
        }
    }
}

/// Bounded Flash-Next CUDA live NVMe persistence soak across five required gates:
/// 1. Cross-restart exactness across short (`1,056`, unaligned `fed % 4 == 3`), medium (`2,049`,
///    block-aligned `fed % 4 == 0`), and long (`3,200`) `step-state-v2` NVMe checkpoints, plus
///    warmed-RAM (`PrefixSource::Pinned`) continuation and divergent-suffix block shortening.
/// 2. Slab byte corruption detection (`corrupt_rejects >= 1`), clean quarantine/shortening to an
///    intact earlier `Block` checkpoint, and clean cold-prefill fallback when all slabs corrupt.
/// 3. Mid-decode cancellation (`DecodeFinish::Cancelled`), arena unpoisoned invariant, and clean
///    subsequent restore + greedy parity.
/// 4. Variable checkpoint sizes exercising both open QSA raw-key rings and 3-gram host PLE state
///    (`history` + `ple_ring` across EOS `3` and non-EOS tokens).
/// 5. CUDA Graph capture/replay coexistence and zero leaked GPU/arena bytes (`live_device_bytes`)
///    across engine/driver teardown.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn flash_next_cuda_nvme_soak_restart_corrupt_cancel_sizes_and_graph_safety() {
    use crate::{
        family::{
            executor::{ExecutorOps, GenerationState},
            kv_disk::KvCacheSettings,
            qwen::flash_next::cuda::{
                executor::{CudaRules, FlashCudaExecutor},
                resume,
            },
            sampler::Sampler,
            session::{PrefixIdentity, SaveKind},
        },
        sched::job::PrefixSource,
        tokenizer::{DecodeFinish, IncrementalDecoder, Tokenizer},
    };
    use std::sync::{Arc, atomic::Ordering};

    resume::arm_for_tests();
    let small = write_small_with(7, 8, 4);
    let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
    let rules = || CudaRules {
        eos: Arc::from(vec![7u32]),
        sampler_vocab: 8,
    };
    let id = || PrefixIdentity::pinned("flash-soak-weights", "flash-soak-tok", "flash-soak-tmpl");
    let kv_tmp = tempfile::tempdir().expect("kv tempdir");
    let kv_dir = kv_tmp.path().join("kv");
    let kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(kv_dir.clone()),
        quota_bytes: Some(2 << 30),
    };

    let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
        (0..len as u32)
            .map(|i| {
                if i == 500 {
                    3 // Exercise PLE EOS history reset mid-prompt as well as 2-token active history
                } else {
                    let v = (i.wrapping_mul(5).wrapping_add(seed)) % 6;
                    if v >= 3 { v + 1 } else { v } // tokens in {0,1,2,4,5,6}, avoiding PLE EOS=3 & stop=7
                }
            })
            .collect()
    };

    const POSITIONS: usize = 3_584;
    const SHORT_CKPT: usize = 1_056; // fed = 1055 (1055 % 4 == 3 -> 3 open raw keys in QsaRawRing)
    const MED_CKPT: usize = 2_049; // fed = 2048 (2048 % 4 == 0 -> exact QSA block boundary)
    const LONG_CKPT: usize = 3_200; // fed = 3199 (Tip checkpoint)
    const DECODE_STEPS: u32 = 8;

    let base_prompt = make_prompt(LONG_CKPT + 32, 1);
    let mut med_branch = base_prompt[..MED_CKPT].to_vec();
    med_branch.extend(make_prompt(31, 4)); // total 2,080 tokens, diverges right after MED_CKPT
    let mut short_branch = base_prompt[..SHORT_CKPT].to_vec();
    short_branch.extend(make_prompt(24, 2)); // total 1,080 tokens, diverges right after SHORT_CKPT
    let mut warmup_next = base_prompt[..LONG_CKPT].to_vec();
    warmup_next.extend(make_prompt(40, 5)); // total 3,240 tokens, hits warm RAM after NVMe restore

    // Keep one persistent context handle so baseline `live_device_bytes` excludes one-time CUDA
    // context init while staying within the 2-lease process limit alongside `driver_of`.
    let anchor = CudaProjector::new().expect("anchor card");
    let live_baseline = crate::kernels::cuda::live_device_bytes();

    let run_decode = |exec: &mut FlashCudaExecutor<_>, st: &mut _, steps: u32| -> Vec<u32> {
        let mut g = GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
            .with_max_tokens(steps);
        let mut out = Vec::with_capacity(steps as usize);
        loop {
            let batch = exec.decode(st, &mut g).expect("decode");
            out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(out.len(), steps as usize);
        out
    };

    // 0. Cold ground-truth reference tokens & logits for all 4 prompts (`prefix_reuse` unarmed).
    let (cold_long_toks, cold_warm_toks, cold_med_toks, cold_short_toks) = {
        let driver = driver_of(&small, POSITIONS);
        let (mut exec, mut st) =
            FlashCudaExecutor::without_prefix_resume(driver, rules(), id()).expect("cold exec");

        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &base_prompt).unwrap();
        let long_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);

        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &warmup_next).unwrap();
        let warm_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);

        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &med_branch).unwrap();
        let med_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);

        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &short_branch).unwrap();
        let short_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        (long_toks, warm_toks, med_toks, short_toks)
    };
    assert_eq!(
        crate::kernels::cuda::live_device_bytes(),
        live_baseline,
        "cold reference teardown must free all arena and weight device bytes"
    );

    // 1. Engine 1: prefill progressively and spill SHORT (`Block`), MED (`Block`), and LONG (`Tip`)
    //    checkpoints to NVMe, then drain and drop completely (simulating process exit).
    {
        let driver = driver_of(&small, POSITIONS);
        let (mut exec, mut st) =
            FlashCudaExecutor::open_with_disk(driver, rules(), id(), Some(&kv_cfg))
                .expect("open_with_disk 1");
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &base_prompt[..SHORT_CKPT]).unwrap();
        assert!(
            exec.save_prefix(&st, &base_prompt[..SHORT_CKPT], SaveKind::Block)
                .unwrap()
        );

        exec.prefill(&mut st, &base_prompt[SHORT_CKPT..MED_CKPT])
            .unwrap();
        assert!(
            exec.save_prefix(&st, &base_prompt[..MED_CKPT], SaveKind::Block)
                .unwrap()
        );

        exec.prefill(&mut st, &base_prompt[MED_CKPT..LONG_CKPT])
            .unwrap();
        assert!(
            exec.save_prefix(&st, &base_prompt[..LONG_CKPT], SaveKind::Tip)
                .unwrap()
        );

        exec.background_drain();
        let stats = exec.disk_tier_mut().expect("disk tier").disk_stats();
        assert_eq!(
            stats.spills, 3,
            "expected all 3 variable-size checkpoints spilled"
        );
    }
    assert_eq!(
        crate::kernels::cuda::live_device_bytes(),
        live_baseline,
        "Engine 1 teardown must free all device buffers"
    );

    // 2. Engine 2 (cold restart): verify CUDA Graph capture/replay coexistence, NVMe `Tip` restore,
    //    warmed-RAM follow-up turn, mid-decode cancellation safety, divergent `MED_CKPT` shortening,
    //    and unaligned `SHORT_CKPT` (`fed % 4 == 3`) cross-restart exactness.
    {
        // Capture & replay a minimal device copy graph on `anchor`'s context to prove graph
        // lifetime coexistence across ArenaStatePlan import/export/reset cycles without taking a
        // third process lease.
        let g_stream = anchor.context().stream().expect("graph stream");
        let g_src = anchor.context().allocate(256).expect("g_src");
        let g_dst = anchor.context().allocate(256).expect("g_dst");
        g_src.write_at(&g_stream, 0, &[0x5Au8; 256]).unwrap();
        let g_pins = [&g_src, &g_dst];
        let (captured_graph, ()) = anchor
            .context()
            .capture(
                &g_stream,
                crate::kernels::cuda::CapturePlan {
                    pins: &g_pins,
                    holds: Vec::new(),
                },
                || {
                    anchor.context().copy_device_pinned(
                        &g_stream,
                        g_src.range(0, 256)?,
                        g_dst.range(0, 256)?,
                    )
                },
            )
            .expect("capture graph");

        let driver = driver_of(&small, POSITIONS);
        let (mut exec, mut st) =
            FlashCudaExecutor::open_with_disk(driver, rules(), id(), Some(&kv_cfg))
                .expect("open_with_disk 2");

        // 2a. Cold-restart restore from LONG_CKPT (`3,200`) on NVMe.
        exec.reset(&mut st).unwrap();
        let reused_long = exec.restore_prefix(&mut st, &base_prompt).unwrap();
        assert_eq!(reused_long, LONG_CKPT);
        assert_eq!(
            exec.prefix_report().unwrap().tier.source,
            PrefixSource::Disk
        );
        captured_graph
            .launch(&g_stream)
            .expect("graph replay during restored session");
        g_stream.synchronize().unwrap();
        exec.prefill(&mut st, &base_prompt[reused_long..]).unwrap();
        let nvme_long_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        assert_eq!(
            nvme_long_toks, cold_long_toks,
            "NVMe 3,200-token restore parity"
        );

        // 2b. Follow-up turn (`warmup_next`) in the SAME session must hit warmed RAM (`Pinned`)
        //     via `FlashStepper::warm_kept_from_snapshot` with 0 additional NVMe promotions!
        let promos_before = exec.disk_tier_mut().unwrap().disk_stats().promotions;
        exec.reset(&mut st).unwrap();
        let reused_warm = exec.restore_prefix(&mut st, &warmup_next).unwrap();
        assert_eq!(reused_warm, LONG_CKPT);
        assert_eq!(
            exec.prefix_report().unwrap().tier.source,
            PrefixSource::Pinned
        );
        assert_eq!(
            exec.disk_tier_mut().unwrap().disk_stats().promotions,
            promos_before,
            "warmed RAM turn must not re-read NVMe"
        );
        exec.prefill(&mut st, &warmup_next[reused_warm..]).unwrap();
        let ram_warm_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        assert_eq!(
            ram_warm_toks, cold_warm_toks,
            "warmed-RAM continuation parity"
        );

        // 2c. Mid-decode cancellation safety: cancel after 2 tokens, verify `Cancelled` and clean
        //     subsequent NVMe/RAM recovery without arena poison.
        exec.reset(&mut st).unwrap();
        let reused_cancel = exec.restore_prefix(&mut st, &base_prompt).unwrap();
        assert_eq!(reused_cancel, LONG_CKPT);
        exec.prefill(&mut st, &base_prompt[reused_cancel..])
            .unwrap();
        let mut g_cancel =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(DECODE_STEPS);
        let b1 = exec.decode(&mut st, &mut g_cancel).unwrap();
        assert!(b1.finish.is_none());
        g_cancel.cancel.store(true, Ordering::SeqCst);
        let b2 = exec.decode(&mut st, &mut g_cancel).unwrap();
        assert_eq!(b2.finish, Some(DecodeFinish::Cancelled));

        // Immediately verify clean post-cancel recovery on divergent `med_branch` (`2,049` Block)
        // after clearing RAM so NVMe block shortening is exercised (`cost_gate = false` so
        // pure correctness of every checkpoint size is tested deterministically).
        crate::family::step::state_disk::set_cost_gate_override_for_test(Some(false));
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let reused_med = exec.restore_prefix(&mut st, &med_branch).unwrap();
        assert_eq!(reused_med, MED_CKPT);
        exec.prefill(&mut st, &med_branch[reused_med..]).unwrap();
        let nvme_med_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        assert_eq!(
            nvme_med_toks, cold_med_toks,
            "NVMe 2,049-token Block restore parity"
        );

        // 2d. Unaligned `SHORT_CKPT` (`1,056`, `fed = 1,055`, 3 open raw keys in `QsaRawRing`).
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let reused_short = exec.restore_prefix(&mut st, &short_branch).unwrap();
        assert_eq!(reused_short, SHORT_CKPT);
        exec.prefill(&mut st, &short_branch[reused_short..])
            .unwrap();
        let nvme_short_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        assert_eq!(
            nvme_short_toks, cold_short_toks,
            "NVMe 1,056-token unaligned restore parity"
        );

        let mut verify_graph_out = [0u8; 256];
        g_dst.read_at(&g_stream, 0, &mut verify_graph_out).unwrap();
        assert_eq!(verify_graph_out, [0x5Au8; 256]);
    }
    assert_eq!(
        crate::kernels::cuda::live_device_bytes(),
        live_baseline,
        "Engine 2 + CUDA Graph teardown must free every device allocation"
    );

    // 3. Corruption fallback gate: corrupt the newest/largest object file in `kv_dir/objects`
    //    belonging to `LONG_CKPT` (or corrupt all object files), verify `corrupt_rejects >= 1`
    //    and clean fallback to intact shorter `Block` / cold prefill with exact greedy parity!
    {
        let mut obj_files: Vec<_> = std::fs::read_dir(kv_dir.join("objects"))
            .expect("objects dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .collect();
        assert!(!obj_files.is_empty(), "expected persisted object slabs");
        obj_files.sort_by_key(|e| std::cmp::Reverse(e.metadata().unwrap().len()));
        // Corrupt the largest slab (`LONG_CKPT`'s QSA plane slab): must reject `LONG_CKPT` and
        // shorten cleanly to `MED_CKPT` (`2,049`)!
        let target = obj_files[0].path();
        let mut raw = std::fs::read(&target).expect("read slab");
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        std::fs::write(&target, &raw).expect("corrupt largest slab");

        let driver = driver_of(&small, POSITIONS);
        let (mut exec, mut st) =
            FlashCudaExecutor::open_with_disk(driver, rules(), id(), Some(&kv_cfg))
                .expect("open_with_disk corrupt-1");
        exec.reset(&mut st).unwrap();
        let fallback_reused = exec.restore_prefix(&mut st, &base_prompt).unwrap();
        let stats = exec.disk_tier_mut().unwrap().disk_stats();
        assert!(
            stats.corrupt_rejects >= 1,
            "corrupted slab must increment corrupt_rejects, got {stats:?}"
        );
        assert_eq!(
            fallback_reused, MED_CKPT,
            "corrupted 3,200 Tip must shorten cleanly to intact 2,049 Block"
        );
        exec.prefill(&mut st, &base_prompt[fallback_reused..])
            .unwrap();
        let fallback_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        assert_eq!(
            fallback_toks, cold_long_toks,
            "shortened fallback must match cold greedy tokens"
        );

        // Now corrupt ALL remaining object files -> must fall back cleanly to 0-reused cold prefill!
        for entry in &obj_files[1..] {
            let p = entry.path();
            if let Ok(mut bytes) = std::fs::read(&p)
                && !bytes.is_empty()
            {
                let idx = bytes.len() / 2;
                bytes[idx] ^= 0xAA;
                let _ = std::fs::write(&p, &bytes);
            }
        }
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let cold_fallback_reused = exec.restore_prefix(&mut st, &base_prompt).unwrap();
        assert_eq!(
            cold_fallback_reused, 0,
            "all-corrupt NVMe must fall back to cold prefill"
        );
        exec.prefill(&mut st, &base_prompt).unwrap();
        let cold_fallback_toks = run_decode(&mut exec, &mut st, DECODE_STEPS);
        assert_eq!(
            cold_fallback_toks, cold_long_toks,
            "cold fallback must match reference"
        );
    }
    crate::family::step::state_disk::set_cost_gate_override_for_test(None);
    assert_eq!(
        crate::kernels::cuda::live_device_bytes(),
        live_baseline,
        "corruption fallback teardown must leave zero leaked device bytes"
    );
    eprintln!("=== Flash-Next Live NVMe Soak PASS (restart, corrupt, cancel, sizes, graph) ===");
}

/// Live multi-length NVMe restore cost-gate sweep on Flash-Next CUDA (`1,056` short, `2,049`
/// medium, `3,584` long): records predicted vs. actual `T_restore`, `T_delta_prefill`, and
/// `T_cold_prefill` alongside gate vs. ground-truth decisions.
#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn flash_next_measure_nvme_cost_gate_short_medium_long() {
    use crate::{
        family::{
            executor::{ExecutorOps, GenerationState},
            kv_disk::KvCacheSettings,
            qwen::flash_next::cuda::{
                executor::{CudaRules, FlashCudaExecutor},
                resume,
            },
            sampler::Sampler,
            session::{PrefixIdentity, SaveKind},
            step::state_disk::{
                begin_cost_gate_trace_for_test, set_cost_gate_override_for_test,
                take_cost_gate_trace_for_test,
            },
        },
        tokenizer::{IncrementalDecoder, Tokenizer},
    };
    use std::{sync::Arc, time::Instant};

    resume::arm_for_tests();
    set_cost_gate_override_for_test(None);

    let small = write_small_with(7, 8, 4);
    let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
    let rules = CudaRules {
        eos: Arc::from(vec![7u32]),
        sampler_vocab: 8,
    };
    let id = PrefixIdentity::pinned("flash-cost-weights", "flash-cost-tok", "flash-cost-tmpl");
    let kv_tmp = tempfile::tempdir().expect("kv tempdir");
    let kv_dir = kv_tmp.path().join("kv");
    let kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(kv_dir),
        quota_bytes: Some(2 << 30),
    };

    const POSITIONS: usize = 3_840;
    const DELTA: usize = 64;
    const CASES: [(usize, u32, &str); 3] = [
        (1_056, 1, "short"),
        (2_049, 2, "medium"),
        (3_584, 4, "long"),
    ];
    let make_seq = |len: usize, seed: u32| -> Vec<u32> {
        (0..len as u32)
            .map(|i| {
                let v = (i.wrapping_mul(5).wrapping_add(seed)) % 6;
                if v >= 3 { v + 1 } else { v }
            })
            .collect()
    };

    let driver = driver_of(&small, POSITIONS);
    let (mut exec, mut st) =
        FlashCudaExecutor::open_with_disk(driver, rules, id, Some(&kv_cfg)).expect("open exec");

    let decode_4 = |exec: &mut FlashCudaExecutor<_>, st: &mut _| -> Vec<u32> {
        let mut g = GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
            .with_max_tokens(4);
        let mut out = Vec::new();
        loop {
            let b = exec.decode(st, &mut g).unwrap();
            out.extend(b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        out
    };

    // Calibration seed conversation (`1,152` cached + `64` delta) so both `ewma_prefill_toks_per_ms`
    // and `ewma_restore_bytes_per_ms` are calibrated from real device execution before sweeping.
    let cal_prompt = make_seq(1_152 + DELTA, 5);
    exec.reset(&mut st).unwrap();
    exec.prefill(&mut st, &cal_prompt[..1_152]).unwrap();
    assert!(
        exec.save_prefix(&st, &cal_prompt[..1_152], SaveKind::Tip)
            .unwrap()
    );
    exec.background_drain();
    exec.clear_ram_store_for_test();
    exec.reset(&mut st).unwrap();
    let cal_reused = exec.restore_prefix(&mut st, &cal_prompt).unwrap();
    assert_eq!(cal_reused, 1_152);
    exec.prefill(&mut st, &cal_prompt[cal_reused..]).unwrap();
    let _ = decode_4(&mut exec, &mut st);

    // Spill all 3 benchmark checkpoints (`short`, `medium`, `long`) on distinct seeds first.
    let mut prompts = Vec::new();
    for &(ckpt, seed, _) in &CASES {
        let p = make_seq(ckpt + DELTA, seed);
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &p[..ckpt]).unwrap();
        assert!(exec.save_prefix(&st, &p[..ckpt], SaveKind::Tip).unwrap());
        exec.background_drain();
        prompts.push(p);
    }

    let mut records = Vec::new();
    for (&(ckpt, _, label), prompt) in CASES.iter().zip(&prompts) {
        // 1. Ground-truth cold prefill (`T_cold_actual_ms`): run on a non-matching seed or with
        //    RAM cleared and `FIFI_KV_DISK_COST_GATE` irrelevant by resetting & prefilling `prompt` directly.
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let t0 = Instant::now();
        exec.prefill(&mut st, prompt).unwrap();
        let actual_cold_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let cold_toks = decode_4(&mut exec, &mut st);

        // 2. Ground-truth NVMe restore + delta prefill (`cost_gate = false` so we always
        //    measure actual NVMe restore latency even if the gate would skip!).
        set_cost_gate_override_for_test(Some(false));
        exec.clear_ram_store_for_test();
        exec.reset(&mut st).unwrap();
        let tr0 = Instant::now();
        let forced_reused = exec.restore_prefix(&mut st, prompt).unwrap();
        let actual_restore_ms = tr0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(forced_reused, ckpt);
        let td0 = Instant::now();
        exec.prefill(&mut st, &prompt[forced_reused..]).unwrap();
        let actual_delta_ms = td0.elapsed().as_secs_f64() * 1_000.0;
        let actual_restored_total_ms = actual_restore_ms + actual_delta_ms;
        let nvme_toks = decode_4(&mut exec, &mut st);
        assert_eq!(nvme_toks, cold_toks, "Flash-Next {label} greedy parity");
        set_cost_gate_override_for_test(None);

        // 3. Live cost-gated decision (`FIFI_KV_DISK_COST_GATE=1` default) with trace capture!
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

        let snap_bytes = exec
            .disk_tier_mut()
            .unwrap()
            .estimate_restore_cost(prompt.len(), 0, ckpt)
            .map(|_| exec.step().driver_snapshot_bytes_for_test(ckpt - 1))
            .unwrap_or(0);
        let optimal_favors_restore = actual_restored_total_ms <= actual_cold_ms;
        let decision_correct = gate_promoted == optimal_favors_restore;
        eprintln!(
            "[flash_next/{label}] ckpt={ckpt}/{} ({} B) | pred_restore={:.1}ms pred_delta={:.1}ms pred_tot={:.1}ms vs pred_cold={:.1}ms (gate={}) | actual_restore={:.1}ms actual_delta={:.1}ms actual_tot={:.1}ms vs actual_cold={:.1}ms (optimal={}, correct={})",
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
            "family": "flash_next_cuda",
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

    if let Ok(out) = std::env::var("FIFI_FLASH_COST_GATE_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&records).unwrap())
            .expect("write flash cost gate json");
    }
}

#[test]
#[ignore = "needs a GPU (about 2 GiB)"]
fn qsa_index_ab_sparse_drop_receipt() {
    let fmt = crate::family::step::layout::QsaIndexFormat::from_env().expect("index format");
    let small = write_small_with(7, 8, 16);
    let anchor = CudaProjector::new().expect("anchor");
    let base_bytes = crate::kernels::cuda::live_device_bytes();
    let mut driver = driver_of(&small, 1024);
    let driver_bytes = crate::kernels::cuda::live_device_bytes().saturating_sub(base_bytes);
    let tokens = sequence(256);
    let t0 = std::time::Instant::now();
    let mut logits_rows = Vec::with_capacity(tokens.len());
    for &tok in &tokens {
        let row = driver.logits(tok).expect("logits");
        assert!(row.iter().all(|v| v.is_finite()));
        logits_rows.push(row);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let ms_per_tok = total_ms / tokens.len() as f64;
    eprintln!(
        "QSA_DRIVER_AB format={fmt:?} driver_live_bytes={driver_bytes} tokens={} total_ms={total_ms:.2} ms_per_tok={ms_per_tok:.4}",
        tokens.len()
    );
    if let Ok(out) = std::env::var("QSA_AB_RECEIPT_OUT") {
        let payload = serde_json::json!({
            "format": format!("{fmt:?}"),
            "driver_live_bytes": driver_bytes,
            "tokens": tokens,
            "total_ms": total_ms,
            "ms_per_tok": ms_per_tok,
            "logits": logits_rows,
        });
        std::fs::write(&out, serde_json::to_string(&payload).unwrap()).expect("write receipt");
    }
    drop(driver);
    drop(anchor);
}
