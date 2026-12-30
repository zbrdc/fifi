//! The session-level device rig: a REAL GGUF file holding every tensor of
//! the two-layer rig spec, loaded through the production per-card loaders
//! into a [`CardStack`], wrapped in the [`CardSession`], and driven as the
//! executor would drive it - prompt feeds, logits reads, the fold, the
//! reset, and the wrapper's refusals. The block-level numerics are the
//! card token rig's proof; this rig proves the session wrapper: the step
//! params of the first token, the token-word writes of the later ones, the
//! status fold, the vocabulary-shard concat, and the turn reset.

use super::card_block_device_tests::{FileEntry, write_gguf};
use super::card_session::CardSession;
use super::card_step::CardStack;
use super::dims::{KvMode, StepDims, StepOptions};
use super::native_device_rig::{Rng, device_present, q4k_rows, raw_values};
use super::resources::{GlobalNames, MoeSpecs};
use crate::family::decode_step::layer_table::LayerTable;
use crate::family::decode_step::mixer_geometry::MixerGeometry;
use crate::family::decode_step::shard::ShardTable;

use crate::EngError;
use crate::family::AttentionKind;
use crate::family::gguf_model::Inventory;
use crate::family::project::cuda::{BorrowedLoader, LoadOptions, WeightLayout, served_admission};
use crate::family::qwen::qwen36::cuda::card_load::card_loads;
use crate::family::qwen::qwen36::cuda::card_weights::load_card_weights;
use crate::family::qwen::qwen36::host::HostShape;
use crate::family::session::TokenStepper;
use crate::family::spec::{FamilySpec, QWEN3_6_35B_A3B};
use crate::kernels::cuda::peer_ring::{RingTransport, uniform_routes};
use crate::weights::GgufType;
use crate::weights::{GgufLimits, GgufWeights};

/// DeltaNet then Full, the model's head pattern: the two kinds the card
/// paths cover, at a vocabulary the file can afford twice.
static TWO_LAYERS: [AttentionKind; 2] = [AttentionKind::DeltaNet, AttentionKind::Full];

pub(super) fn rig_spec() -> FamilySpec {
    FamilySpec {
        layers: 2,
        vocab: 4096,
        layers_attention: &TWO_LAYERS,
        ..QWEN3_6_35B_A3B
    }
}

/// Best value and best runner-up of a logits row, for the greedy-separation
/// print.
fn top2_of(row: &[f32]) -> (f32, f32) {
    let (mut best, mut runner) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in row {
        if v > best {
            runner = best;
            best = v;
        } else if v > runner {
            runner = v;
        }
    }
    (best, runner)
}

/// One q4_k stack of `experts` experts of `rows` rows of `k` values, in
/// GGUF rank-3 order `[k, rows, experts]`.
fn q4k_stack(experts: usize, rows: usize, k: usize, rng: &mut Rng) -> FileEntry {
    FileEntry {
        name: String::new(),
        ty: GgufType::Q4K,
        dims: vec![k as u64, rows as u64, experts as u64],
        payload: (0..experts).flat_map(|_| q4k_rows(rows, k, rng)).collect(),
    }
}

/// Give each Q4_K sub-block a signed range around zero while retaining its
/// random quantized values and scale. Only the context-sensitivity rig uses
/// this: the original all-positive-biased fixture can ignore earlier tokens.
fn center_q4k_fixture(bytes: &mut [u8]) {
    assert_eq!(bytes.len() % 144, 0);
    for block in bytes.as_chunks_mut::<144>().0 {
        let d = u16::from_le_bytes([block[0], block[1]]);
        let min = match d {
            0x0400 => 0x1000u16,
            0x0600 => 0x1200u16,
            _ => panic!("unexpected Q4_K rig scale {d:#06x}"),
        };
        block[2..4].copy_from_slice(&min.to_le_bytes());
        let scales: [u8; 12] = block[4..16].try_into().expect("Q4_K scale bytes");
        for i in 0..4 {
            let low = scales[i] & 63;
            let high = (scales[i + 8] & 15) | ((scales[i] >> 6) << 4);
            block[4 + i] = low | ((high >> 4) << 6);
            block[8 + i] = low | ((high >> 4) << 6);
            block[12 + i] = (high & 15) | ((high & 15) << 4);
        }
    }
}

#[test]
fn centered_fixture_preserves_quantized_values_and_has_both_signs() {
    use super::native_device_rig::q4k_value;
    let mut rng = Rng::new(0x5E55);
    let original = q4k_rows(32, 256, &mut rng);
    let mut centered = original.clone();
    center_q4k_fixture(&mut centered);
    for (before, after) in original
        .as_chunks::<144>()
        .0
        .iter()
        .zip(centered.as_chunks::<144>().0)
    {
        assert_eq!(&before[..2], &after[..2], "block scale");
        assert_eq!(&before[16..], &after[16..], "quantized values");
        let scale = |block: &[u8], i: usize| {
            let s = &block[4..16];
            if i < 4 {
                s[i] & 63
            } else {
                (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4)
            }
        };
        for i in 0..8 {
            assert_eq!(scale(before, i), scale(after, i), "sub-block scale {i}");
        }
    }
    let values: Vec<f64> = centered
        .as_chunks::<144>()
        .0
        .iter()
        .flat_map(|block| (0..256).map(|i| q4k_value(block, i)))
        .collect();
    assert!(values.iter().any(|v| *v < 0.0));
    assert!(values.iter().any(|v| *v > 0.0));
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mean_abs = values.iter().map(|v| v.abs()).sum::<f64>() / values.len() as f64;
    assert!(
        mean.abs() < mean_abs * 0.3,
        "fixture mean {mean}, mean abs {mean_abs}"
    );
}

// One-per-process by design: the session keeps its stack, weights and states
// leaked for its whole life (the 'static owner pattern), so its two CUDA
// adapter leases never release and every later CUDA test in this process
// would fail on lease admission. Run it with --ignored, alone.
#[test]
#[ignore = "holds its two CUDA adapter leases for the process lifetime; run with --ignored, one per process"]
fn a_card_session_feeds_logits_folds_and_resets_over_a_real_gguf() {
    const NAME: &str = "a_card_session_feeds_logits_folds_and_resets_over_a_real_gguf";
    if !device_present(NAME) {
        return;
    }
    let result = run_session_rig(NAME, [0, 0], false, RingTransport::DirectP2P);
    result.expect("the card session rig");
}

#[test]
#[ignore = "requires a coordinated CUDA pair with host staging"]
fn staged_physical_session_preserves_logits_and_reset() {
    const NAME: &str = "staged_physical_session_preserves_logits_and_reset";
    assert!(device_present(NAME));
    run_session_rig(NAME, [0, 1], false, RingTransport::HostStaged).expect("staged session parity");
}

#[test]
#[ignore = "requires two peer-enabled GPUs and holds their adapter leases for the process lifetime"]
fn prefill_without_head_matches_normal_logits_on_peer_gpus() {
    const NAME: &str = "prefill_without_head_matches_normal_logits_on_peer_gpus";
    assert!(device_present(NAME));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    run_session_rig(NAME, devices, false, RingTransport::DirectP2P)
        .expect("two-GPU session parity");
}

#[test]
#[ignore = "requires two peer-enabled GPUs and holds their adapter leases for the process lifetime"]
fn async_broadcasts_preserve_logits_on_peer_gpus() {
    const NAME: &str = "async_broadcasts_preserve_logits_on_peer_gpus";
    assert!(device_present(NAME));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    run_session_rig(NAME, devices, true, RingTransport::DirectP2P)
        .expect("async two-GPU session parity");
}

pub(super) fn build_rig_session_for_chunk(
    devices: [usize; 2],
    context_tokens: usize,
    prefix_limits: crate::family::session::StoreLimits,
    chunk_rows: usize,
    centered_weights: bool,
    prepare_async: bool,
) -> Result<
    (
        CardSession,
        &'static CardStack,
        &'static [&'static crate::family::project::cuda::CudaWeights],
        GlobalNames,
        usize,
    ),
    EngError,
> {
    build_rig_session(
        devices,
        context_tokens,
        prefix_limits,
        Some(chunk_rows),
        centered_weights,
        prepare_async,
    )
}

pub(super) fn rig_options(context_tokens: usize) -> StepOptions {
    StepOptions {
        kv_mode: KvMode::Int8G32,
        context_tokens,
        delta_slots: 1,
        forked_experts: false,
        tiered: None,
        layout: WeightLayout::Native,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rig_session(
    devices: [usize; 2],
    context_tokens: usize,
    prefix_limits: crate::family::session::StoreLimits,
    chunk_rows: Option<usize>,
    centered_weights: bool,
    prepare_async: bool,
) -> Result<
    (
        CardSession,
        &'static CardStack,
        &'static [&'static crate::family::project::cuda::CudaWeights],
        GlobalNames,
        usize,
    ),
    EngError,
> {
    build_routed_rig(
        devices,
        context_tokens,
        prefix_limits,
        chunk_rows,
        centered_weights,
        prepare_async,
        RingTransport::DirectP2P,
    )
}

pub(super) fn build_routed_rig(
    devices: [usize; 2],
    context_tokens: usize,
    prefix_limits: crate::family::session::StoreLimits,
    chunk_rows: Option<usize>,
    centered_weights: bool,
    prepare_async: bool,
    route: RingTransport,
) -> Result<
    (
        CardSession,
        &'static CardStack,
        &'static [&'static crate::family::project::cuda::CudaWeights],
        GlobalNames,
        usize,
    ),
    EngError,
> {
    let spec = rig_spec();
    let inv = Inventory::for_spec(&spec)?;
    let shape = HostShape::from_spec(&spec, 64)?;
    let d = StepDims::new(&shape, &inv)?;
    let options = rig_options(context_tokens);
    let table_layers = LayerTable::new(&d, &inv)?;

    let (_dir, weights, names) = rig_weights(&d, &inv, &table_layers, centered_weights)?;
    let vocab = d.shape.vocab;

    // The stack and the per-card loads, through the production loaders on
    // the cards' own contexts.
    let admission = served_admission();
    let shard = ShardTable::new(&d.shape, 2, 32)?;
    let loads = card_loads(&shard, &inv, GgufType::Q4K)?;
    let payload = chunk_rows
        .map(|rows| {
            super::card_prefill::chunk_mailbox_values(rows, d.shape.hidden, d.shape.moe.top_k)
        })
        .transpose()?;
    let (mut stack, states) = CardStack::with_payload_and_routes(
        &d,
        &options,
        &devices,
        &admission,
        &shard,
        payload,
        uniform_routes(devices.len(), route),
    )?;
    stack.enable_broadcast_sync_for_test();
    if prepare_async {
        stack.prepare_async_broadcasts_for_test()?;
    }
    let load_options = LoadOptions {
        layout: WeightLayout::Native,
        ..LoadOptions::default()
    };
    let mut owned: Vec<&'static mut crate::family::project::cuda::CudaWeights> = Vec::new();
    for (card, load) in loads.iter().enumerate() {
        let loader = BorrowedLoader::new(&stack.contexts()[card])?;
        let weights = load_card_weights(&loader, &weights, load, card, load_options)?;
        owned.push(Box::leak(Box::new(weights)));
    }
    // The leaked slice of shared refs: one per engine, like the start's
    // leaks. The mut handles convert by consuming them.
    let loaded: &'static [&'static crate::family::project::cuda::CudaWeights] = Box::leak(
        owned
            .into_iter()
            .map(|weights| &*weights)
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let stack: &'static CardStack = Box::leak(Box::new(stack));
    let table_static: &'static LayerTable = Box::leak(Box::new(table_layers));
    let mut session = CardSession::new(
        stack,
        states,
        loaded,
        table_static,
        &inv,
        &d,
        &options,
        vocab,
        Default::default(),
        prefix_limits,
        None,
        // The rig's cards share one compute capability.
        true,
    )?;
    session.set_skip_prefill_head_for_test(false);

    Ok((session, stack, loaded, names, vocab))
}

pub(super) fn rig_weights(
    d: &StepDims,
    inv: &Inventory,
    table_layers: &LayerTable,
    centered_weights: bool,
) -> Result<(tempfile::TempDir, GgufWeights, GlobalNames), EngError> {
    // The file: every mixer, MoE and global tensor of the spec, full-width.
    let geometry = MixerGeometry::new(d)?;
    let moe_specs = MoeSpecs::new(d)?;
    let mut rng = Rng::new(0x5E55);
    let mut entries: Vec<FileEntry> = Vec::new();
    for layer in 0..table_layers.len() {
        let kind = table_layers.slot(layer)?.kind;
        for spec in geometry.dense_specs(WeightLayout::Native, kind)? {
            entries.push(FileEntry {
                name: table_layers.name(layer, spec.role)?.to_owned(),
                ty: GgufType::Q4K,
                dims: vec![spec.k as u64, spec.rows as u64],
                payload: q4k_rows(spec.rows, spec.k, &mut rng),
            });
        }
        for spec in geometry.raw_specs(kind)? {
            // The conv1d is the ONE raw tensor the card loads slice by
            // CHANNEL rows, so the file carries it rank 2 - kernel values
            // wide, one row per channel - like the shipped checkpoint.
            let dims = if spec.role == crate::family::gguf_model::Role::SsmConv1d {
                vec![
                    d.shape.delta.conv_kernel as u64,
                    d.shape.delta.conv_dim() as u64,
                ]
            } else {
                vec![spec.values as u64]
            };
            entries.push(FileEntry {
                name: table_layers.name(layer, spec.role)?.to_owned(),
                ty: GgufType::F32,
                dims,
                payload: raw_values(&spec.role, spec.values)
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            });
        }
        let f32_entry = |role, values: usize| -> Result<FileEntry, EngError> {
            Ok(FileEntry {
                name: table_layers.name(layer, role)?.to_owned(),
                ty: GgufType::F32,
                dims: vec![values as u64],
                payload: raw_values(&role, values)
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            })
        };
        let (h, m) = (d.shape.hidden, &d.shape.moe);
        entries.push(f32_entry(
            crate::family::gguf_model::Role::FfnGateInp,
            moe_specs.router_values,
        )?);
        entries.push(f32_entry(
            crate::family::gguf_model::Role::FfnGateInpShexp,
            moe_specs.shexp_values,
        )?);
        for (role, experts, rows, k) in [
            (
                crate::family::gguf_model::Role::FfnGateExps,
                m.experts,
                m.inter,
                h,
            ),
            (
                crate::family::gguf_model::Role::FfnUpExps,
                m.experts,
                m.inter,
                h,
            ),
            (
                crate::family::gguf_model::Role::FfnDownExps,
                m.experts,
                h,
                m.inter,
            ),
        ] {
            let mut entry = q4k_stack(experts, rows, k, &mut rng);
            entry.name = table_layers.name(layer, role)?.to_owned();
            entries.push(entry);
        }
        for (role, rows, k) in [
            (
                crate::family::gguf_model::Role::FfnGateShexp,
                m.shared_inter,
                h,
            ),
            (
                crate::family::gguf_model::Role::FfnUpShexp,
                m.shared_inter,
                h,
            ),
            (
                crate::family::gguf_model::Role::FfnDownShexp,
                h,
                m.shared_inter,
            ),
        ] {
            entries.push(FileEntry {
                name: table_layers.name(layer, role)?.to_owned(),
                ty: GgufType::Q4K,
                dims: vec![k as u64, rows as u64],
                payload: q4k_rows(rows, k, &mut rng),
            });
        }
    }
    // The globals: the q4_k embedding (card 0), the full head (sliced per
    // card at load), and the replicated final norm.
    let names = GlobalNames::new(inv)?;
    let (h, vocab) = (d.shape.hidden, d.shape.vocab);
    entries.push(FileEntry {
        name: names.embed.clone(),
        ty: GgufType::Q4K,
        dims: vec![h as u64, vocab as u64],
        payload: q4k_rows(vocab, h, &mut rng),
    });
    entries.push(FileEntry {
        name: names.head.clone(),
        ty: GgufType::Q4K,
        dims: vec![h as u64, vocab as u64],
        payload: q4k_rows(vocab, h, &mut rng),
    });
    entries.push(FileEntry {
        name: names.norm.clone(),
        ty: GgufType::F32,
        dims: vec![h as u64],
        payload: raw_values(&crate::family::gguf_model::Role::OutputNorm, h)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    });

    if centered_weights {
        for entry in &mut entries {
            if entry.ty == GgufType::Q4K {
                center_q4k_fixture(&mut entry.payload);
            }
        }
    }
    let dir = tempfile::tempdir().map_err(|e| EngError::Checkpoint(e.to_string()))?;
    let path = write_gguf(dir.path(), "session.gguf", &entries);
    let weights = GgufWeights::open(
        &path,
        GgufLimits {
            max_header_bytes: 1 << 22,
            max_tensor_bytes: 1 << 30,
        },
        None,
    )?;

    Ok((dir, weights, names))
}

// Bound each window by host-visible outputs; keep raw timestamps for joining
// with external per-device counters. No model loads or per-token I/O here.
fn measure_warm_session(
    session: &mut CardSession,
    row: &[f32],
    greedy: &[u32],
    vocab: usize,
) -> Result<(), EngError> {
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    let wall = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    const REPEATS: usize = 512;
    assert_eq!(greedy.len(), 4);
    println!("SESSION_GREEDY tokens={greedy:?}");
    for phase in ["prefill", "generate"] {
        let mut samples = Vec::with_capacity(REPEATS);
        let begin = wall();
        let clock = Instant::now();
        for _ in 0..REPEATS {
            TokenStepper::reset(session)?;
            if phase == "prefill" {
                session.feed(0)?;
                session.feed(1)?;
                let output = session.logits(2)?;
                assert_eq!(output.len(), row.len());
                assert!(
                    row.iter()
                        .zip(output)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            } else {
                let mut sampler = crate::family::sampler::Sampler::greedy();
                let mut token = 0;
                let mut times = [0u128; 4];
                for (elapsed, expected) in times.iter_mut().zip(greedy) {
                    let start = Instant::now();
                    token = session.next_token(token, &mut sampler, vocab)?;
                    *elapsed = start.elapsed().as_nanos();
                    assert_eq!(token, *expected);
                }
                samples.push(times);
            }
        }
        let elapsed = clock.elapsed().as_nanos();
        let end = wall();
        println!(
            "SESSION_WINDOW phase={phase} requests={REPEATS} begin_ns={begin} end_ns={end} elapsed_ns={elapsed}"
        );
        for times in samples {
            println!("SESSION_TOKENS ns={times:?}");
        }
    }
    Ok(())
}

fn run_session_rig(
    name: &'static str,
    devices: [usize; 2],
    compare_async: bool,
    route: RingTransport,
) -> Result<(), EngError> {
    let (mut session, stack, loaded, names, vocab) = build_routed_rig(
        devices,
        8,
        crate::family::session::StoreLimits::default(),
        None,
        false,
        compare_async,
        route,
    )?;
    let limit = session.context_limit();
    if limit < 4 {
        return Err(EngError::Checkpoint(format!(
            "{name}: the fixture context limit {limit} is too small for the rig"
        )));
    }

    // The prompt feeds: no read-back, the fed book advances.
    session.feed(0)?;
    session.feed(1)?;
    let row = session.logits(2)?;
    assert_eq!(session.fed(), 3);
    assert_eq!(row.len(), vocab, "{name}: the head shards rebuild the row");
    assert!(row.iter().all(|v| v.is_finite()), "{name}: finite logits");
    let (best, runner) = top2_of(&row);
    println!(
        "{name}: greedy gap after 3 tokens: {:.3} (runner {runner:.3}, best {best:.3})",
        best - runner
    );

    // The out-of-vocabulary token refuses by name and changes nothing.
    let refused = session
        .logits(vocab as u32)
        .expect_err("out-of-vocab token");
    assert!(
        matches!(refused, EngError::BadRequest(_)),
        "{name}: the wrapper refuses the id, got {refused:?}"
    );
    assert_eq!(session.fed(), 3);

    // Past the limit the session refuses: feed to the limit then one more.
    for token in 3..limit as u32 {
        session.feed(token)?;
    }
    let refused = session
        .feed(limit as u32)
        .expect_err("past the context limit");
    assert!(
        matches!(refused, EngError::BadRequest(_)),
        "{name}: the limit refusal, got {refused:?}"
    );

    // The turn reset: same tokens again, the same logits row bit for bit.
    TokenStepper::reset(&mut session)?;
    assert_eq!(session.fed(), 0);
    session.feed(0)?;
    session.feed(1)?;
    let row_after = session.logits(2)?;
    assert_eq!(
        row, row_after,
        "{name}: the reset run reproduces the logits row exactly"
    );

    // Record a later decode row after another prompt feed. The optimized
    // path must preserve state both before and after a logits-producing step.
    session.feed(3)?;
    let next_row = session.logits(4)?;
    TokenStepper::reset(&mut session)?;
    session.set_skip_prefill_head_for_test(true);
    session.feed(0)?;
    session.feed(1)?;
    let optimized_row = session.logits(2)?;
    assert_eq!(row, optimized_row, "{name}: first decoded logits");
    session.feed(3)?;
    let optimized_next = session.logits(4)?;
    assert_eq!(next_row, optimized_next, "{name}: later decoded logits");

    for (stage, floats) in [("first", &row), ("later", &next_row)] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for f in floats {
            h.update(f.to_le_bytes());
        }
        println!("SESSION_ROW stage={stage} sha256={:x}", h.finalize());
    }
    // Matched warm microprobe only: two logical cards in both arms. Time
    // through host-visible logits (including synchronization), not dispatch,
    // queueing, sampling, model loading, or HTTP time to first token.
    for pass in 0..8 {
        TokenStepper::reset(&mut session)?;
        let start = std::time::Instant::now();
        session.feed(0)?;
        session.feed(1)?;
        let first = session.logits(2)?;
        let first_ns = start.elapsed().as_nanos();
        session.feed(3)?;
        let start = std::time::Instant::now();
        let later = session.logits(4)?;
        let later_ns = start.elapsed().as_nanos();
        for (reference, observed) in [(&row, first), (&next_row, later)] {
            assert_eq!(reference.len(), observed.len());
            assert!(
                reference
                    .iter()
                    .zip(observed)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        println!(
            "SESSION_WARM devices={devices:?} pass={pass} prompt=3 first_logits_ns={first_ns} later_logits_ns={later_ns} bitwise=true"
        );
    }

    if compare_async {
        stack.set_async_broadcasts_for_test(true);
        TokenStepper::reset(&mut session)?;
        session.feed(0)?;
        session.feed(1)?;
        let async_row = session.logits(2)?;
        assert_eq!(row, async_row, "{name}: async first decoded logits");
        session.feed(3)?;
        let async_next = session.logits(4)?;
        assert_eq!(next_row, async_next, "{name}: async later decoded logits");
        stack.set_async_broadcasts_for_test(false);
    }

    // Compare consecutive greedy draws through the same session. The first draw
    // must latch the full-row margin before the following draws use shard winners.
    let base = {
        let mut draws = |enabled| -> Result<_, EngError> {
            TokenStepper::reset(&mut session)?;
            session.set_compact_greedy_for_test(enabled);
            let mut sampler = crate::family::sampler::Sampler::greedy();
            let before = session.compact_draws;
            let mut token = 0;
            let mut tokens = Vec::new();
            for _ in 0..4 {
                token = session.next_token(token, &mut sampler, vocab)?;
                tokens.push(token);
            }
            assert_eq!(session.fed(), 4);
            assert_eq!(session.compact_draws - before, if enabled { 3 } else { 0 });
            Ok((tokens, sampler.first_top2_margin()))
        };
        let host_base = draws(false)?;
        assert_eq!(host_base, draws(true)?);
        host_base.0
    };
    session.set_compact_greedy_for_test(false);

    if !compare_async && (devices == [0, 0] || matches!(route, RingTransport::HostStaged)) {
        measure_warm_session(&mut session, &row, &base, vocab)?;
    }

    // Compact device-greedy must stand down when grammar masking, logit_bias, min_tokens EOS ban,
    // or logprobs capture is armed, matching full host sampling bit-for-bit on two cards.
    {
        use crate::family::sampler::Sampler;
        use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

        let mut sample_sequence = |enabled: bool,
                                   make_sampler: &dyn Fn() -> Sampler|
         -> Result<(Vec<u32>, usize), EngError> {
            TokenStepper::reset(&mut session)?;
            session.set_compact_greedy_for_test(enabled);
            let mut s = make_sampler();
            let before = session.compact_draws;
            let mut token = 0u32;
            let mut out = Vec::with_capacity(4);
            for _ in 0..4 {
                token = session.next_token(token, &mut s, vocab)?;
                out.push(token);
            }
            Ok((out, session.compact_draws - before))
        };

        // 1. Pre-trigger lazy grammar -> device greedy -> trigger activates mask -> host forced.
        let allowed_forced = if base[2] == 0 { 1 } else { 0 };
        let make_grammar_sampler = || {
            let ctrl = LazyGrammarController::new(
                LazyGrammarConfig::new(vocab, 16, vec![base[0], base[1]]),
                AllowedTokenSet::new(vec![allowed_forced], vec![]),
            )
            .into_boxed();
            Sampler::greedy().with_lazy_grammar(ctrl)
        };
        let (host_g, h_compact_g) = sample_sequence(false, &make_grammar_sampler)?;
        let (comp_g, c_compact_g) = sample_sequence(true, &make_grammar_sampler)?;
        assert_eq!(host_g, comp_g, "{name}: grammar peer sequence");
        assert_eq!(h_compact_g, 0);
        // Step 0 latches margin (KMP 0 -> 1), step 1 picks pre-trigger on device (KMP 1 -> 2),
        // and steps 2-3 stand down under the active grammar mask.
        assert_eq!(c_compact_g, 1);
        assert_eq!(host_g[2], allowed_forced);

        // 2. logit_bias + logprobs + min_tokens (banned_tokens) all bypass compact_greedy (0 compact draws).
        let make_biased = || Sampler::greedy().with_logit_bias(vec![(3, 100.0)]).unwrap();
        let (hb, _) = sample_sequence(false, &make_biased)?;
        let (cb, c_biased) = sample_sequence(true, &make_biased)?;
        assert_eq!(hb, cb);
        assert_eq!(c_biased, 0, "{name}: logit_bias must bypass compact_greedy");

        let make_lp = || Sampler::greedy().with_logprobs(Some(1)).unwrap();
        let (hl, _) = sample_sequence(false, &make_lp)?;
        let (cl, c_lp) = sample_sequence(true, &make_lp)?;
        assert_eq!(hl, cl);
        assert_eq!(c_lp, 0, "{name}: logprobs must bypass compact_greedy");

        let make_banned = || {
            let mut s = Sampler::greedy();
            s.set_banned_tokens(&[base[0]]);
            s
        };
        let (hban, _) = sample_sequence(false, &make_banned)?;
        let (cban, c_banned) = sample_sequence(true, &make_banned)?;
        assert_eq!(hban, cban);
        assert_eq!(
            c_banned, 0,
            "{name}: banned_tokens must bypass compact_greedy"
        );
    }
    session.set_compact_greedy_for_test(false);

    // A corrupt head makes a logits-producing step fail. A prompt-only feed
    // must still succeed with that head, proving that it was not launched.
    let head = match loaded[0].get(&names.head) {
        Some(crate::family::project::cuda::CudaWeight::Native { weight, .. }) => weight.buffer(),
        _ => {
            return Err(EngError::Checkpoint(
                "test fixture has no native head".into(),
            ));
        }
    };
    let stream = &stack.streams()[0];
    let mut saved = vec![0u8; head.bytes()];
    head.read_at(stream, 0, &mut saved)?;
    head.write_at(stream, 0, &vec![0xff; saved.len()])?;
    TokenStepper::reset(&mut session)?;
    let feed_result = session.feed(0);
    let logits_result = if feed_result.is_ok() {
        Some(session.logits(1))
    } else {
        None
    };
    head.write_at(stream, 0, &saved)?;
    feed_result?;
    assert!(
        matches!(logits_result, Some(Err(EngError::Backend { .. }))),
        "{name}: the decode must still reject a non-finite head"
    );
    Ok(())
}

/// Each session rig holds its CUDA leases for the process lifetime. Run each
/// ignored test alone with a device runner and one test thread.
#[test]
#[ignore = "holds CUDA adapter leases for the process lifetime; run alone"]
fn card_prefix_turn_chain_restores_bitwise() {
    const NAME: &str = "card_prefix_turn_chain_restores_bitwise";
    assert!(device_present(NAME));
    run_card_prefix_turn_chain(NAME, [0, 0]);
}

/// Device proof on the 4,096-spacing family: a restored cursor off the 1,024 piece
/// lattice - the common Tip restore at an arbitrary position, and the root restore, which
/// moves the cursor the same way - cuts the turn's rolling block at the true boundary
/// below the new tip; the piece that contains the cut splits and re-anchors, and the
/// resumed turn must still match a from-scratch control bit for bit (the rig's two-GPU
/// kernel path, the same parity class as the turn-chain test above).
#[test]
#[ignore = "holds CUDA adapter leases for the process lifetime; run alone"]
fn card_cut_after_an_off_lattice_restore_matches_bitwise() {
    const NAME: &str = "card_cut_after_an_off_lattice_restore_matches_bitwise";
    assert!(device_present(NAME));
    run_card_cut_chain(NAME, [0, 0]);
}

fn run_card_cut_chain(name: &'static str, devices: [usize; 2]) {
    use crate::family::executor::ExecutorOps;
    use crate::family::session::{DecodeSession, SaveKind, TokenStepper};
    const PIECE: usize = 1_024;
    const SPACING: usize = 4_096;
    let (session, _stack, _loaded, _names, vocab) = build_rig_session(
        devices,
        5_500,
        crate::family::session::StoreLimits {
            roots: 1,
            entries: 2,
        },
        None,
        false,
        false,
    )
    .expect("the rig session");
    let mut exec = session.into_serial_decode(vec![7]);

    // One growing conversation: the first turn ends at the off-lattice tip 2,099
    // (2,099 = 2 x 1,024 + 51), the extension pushes the new tip to 5,000, and the plan
    // cuts at 4,096: 4,096 - 2,099 = 1,997 leaves 973 after the piece multiples, so the
    // cut is not a chunk end of the restored cursor and the piece containing it splits.
    // The root phase re-renders the two tokens above the root so the tip does not match
    // and the root (2,050 = 2 x 1,024 + 2, off the lattice too) serves instead.
    let t1: Vec<u32> = (0..2_100).map(|i| (i * 7 + 1) % 900).collect();
    let mut t2 = t1.clone();
    t2.extend((0..2_901).map(|i| (i * 11 + 3) % 900));
    let tip1 = 2_099;
    let root = 2_050;
    let tip2 = 5_000;
    let cut = 4_096;
    // The plan the worker will rule for the extension turn, taken from the projection
    // itself: the cut keeps its true boundary, a full piece plus 973 tokens above the
    // restored cursor, so the piece that contains it splits and re-anchors.
    let plan = crate::sched::worker::planned_points_for_tests(
        Some(tip2),
        None,
        tip1,
        PIECE,
        crate::family::session::StoreLimits {
            roots: 1,
            entries: 2,
        },
        Some(SPACING),
    );
    assert_eq!(
        plan,
        vec![(cut, SaveKind::Block), (tip2, SaveKind::Tip)],
        "the ruled plan cuts at the true boundary below the new tip"
    );
    assert_eq!(tip1 % PIECE, 51);
    assert_eq!(root % PIECE, 2);
    assert_eq!(
        (cut - tip1) % PIECE,
        973,
        "the cut is off both cursors' lattices"
    );
    assert_eq!(
        (cut - root) % PIECE,
        1_022,
        "the cut is off the root's lattice too"
    );
    assert_eq!(t2.len(), tip2 + 1);

    for phase in ["the tip restore", "the root restore"] {
        let rooted = phase == "the root restore";
        let mut c = t2.clone();
        if rooted {
            // The seam re-renders the two tokens above the root: inside t1's tip key, so
            // only the root matches the extension prompt.
            c[root] = (c[root] + 1) % 900;
            c[root + 1] = (c[root + 1] + 2) % 900;
            assert_ne!(c[root], t1[root]);
            assert_ne!(c[root + 1], t1[root + 1]);
        }
        let anchor = if rooted { root } else { tip1 };

        // Turn 1: prefill t1 piecewise and save the anchor - the tip, or the root with the
        // tip saved above it (the root-bearing plan's first turn).
        let mut st = DecodeSession::default();
        ExecutorOps::reset(&mut exec, &mut st).expect("reset 1");
        for piece in t1[..anchor].chunks(PIECE) {
            ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefill t1");
        }
        let saved = ExecutorOps::save_prefix(
            &mut exec,
            &st,
            &t1[..anchor],
            if rooted {
                SaveKind::Root
            } else {
                SaveKind::Tip
            },
        )
        .expect("the anchor save call");
        assert!(saved, "{name}/{phase}: the anchor save must succeed");
        if rooted {
            for piece in t1[anchor..tip1].chunks(PIECE) {
                ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefill t1 tip");
            }
            let saved = ExecutorOps::save_prefix(&mut exec, &st, &t1[..tip1], SaveKind::Tip)
                .expect("the tip save call");
            assert!(saved, "{name}/{phase}: the tip save must succeed");
        }

        // The extension turn: the anchor restores (the seam refuses the tip in the root
        // phase), the pieces run from the off-lattice cursor, the cut's piece splits at
        // the true boundary, and the turn's own Block and Tip save there and at the new tip.
        ExecutorOps::reset(&mut exec, &mut st).expect("reset 2");
        let covered =
            ExecutorOps::restore_prefix(&mut exec, &mut st, &c).expect("the restore call");
        assert_eq!(
            covered, anchor,
            "{name}/{phase}: the anchor serves the extension"
        );
        let mut pos = covered;
        while pos < cut {
            let end = (pos + PIECE).min(cut);
            ExecutorOps::prefill(&mut exec, &mut st, &c[pos..end]).expect("prefill to cut");
            pos = end;
        }
        // The save key carries its pending token (the contract: fed + 1 == key.len()),
        // so the mid-turn Block save at the cut keys c[..cut] exactly as the pieces left
        // it - the state the split piece produced.
        let saved = ExecutorOps::save_prefix(&mut exec, &st, &c[..cut], SaveKind::Block)
            .expect("the block save call");
        assert!(saved, "{name}/{phase}: the split piece saves the cut");
        // The tail runs to the conversation's end so the last token, c[tip2], stays
        // pending - the position the worker's turn ends at.
        while pos < c.len() {
            let end = (pos + PIECE).min(c.len());
            ExecutorOps::prefill(&mut exec, &mut st, &c[pos..end]).expect("prefill to tip");
            pos = end;
        }
        let saved =
            ExecutorOps::save_prefix(&mut exec, &st, &c, SaveKind::Tip).expect("the tip save call");
        assert!(saved, "{name}/{phase}: the turn tip saves");
        assert_eq!(
            st.pending(),
            Some(c[tip2]),
            "{name}/{phase}: restored pending token"
        );
        assert_eq!(
            TokenStepper::fed(exec.step()),
            c.len() - 1,
            "{name}/{phase}: restored prefill count"
        );
        let restored_row = TokenStepper::logits(exec.step_mut(), c[tip2]).expect("logits");
        let restored_export = exec
            .step()
            .export_states_for_test()
            .expect("export restored");

        // Control: the same tokens fed from scratch through the conversation's end,
        // no restore.
        ExecutorOps::reset(&mut exec, &mut st).expect("reset 3");
        for piece in c[..c.len()].chunks(PIECE) {
            ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefill control");
        }
        let control_row = TokenStepper::logits(exec.step_mut(), c[tip2]).expect("logits");
        let control_export = exec
            .step()
            .export_states_for_test()
            .expect("export control");

        assert_eq!(
            restored_row.len(),
            vocab,
            "{name}/{phase}: full vocabulary row"
        );
        assert!(
            restored_row.iter().all(|v| v.is_finite()),
            "{name}/{phase}: finite logits"
        );
        assert_eq!(
            restored_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            control_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{name}/{phase}: the restored logits match bit for bit"
        );
        assert_eq!(
            restored_export.len(),
            control_export.len(),
            "{name}/{phase}: one export per card"
        );
        for (card, (got, want)) in restored_export
            .iter()
            .zip(control_export.iter())
            .enumerate()
        {
            assert_eq!(
                got.identity, want.identity,
                "{name}/{phase}: card {card} identity"
            );
            assert_eq!(
                got.tokens, want.tokens,
                "{name}/{phase}: card {card} token count"
            );
            assert_eq!(
                got.tokens,
                c.len(),
                "{name}/{phase}: card {card} consumed every token"
            );
            assert_eq!(
                got.delta.len(),
                want.delta.len(),
                "{name}/{phase}: card {card} DeltaNet layers"
            );
            assert_eq!(
                got.kv.len(),
                want.kv.len(),
                "{name}/{phase}: card {card} KV layers"
            );
            assert_eq!(
                got.kv, want.kv,
                "{name}/{phase}: card {card} KV plane bytes"
            );
            assert_eq!(got.delta.len(), 1, "{name}/{phase}: one DeltaNet layer");
            assert_eq!(got.kv.len(), 1, "{name}/{phase}: one attention layer");
            for (layer, (got, want)) in got.delta.iter().zip(&want.delta).enumerate() {
                for (field, got, want) in [
                    ("recurrent", &got.recurrent, &want.recurrent),
                    ("conv", &got.conv, &want.conv),
                ] {
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{name}/{phase}: card {card} layer {layer} {field} bits"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires two peer-enabled GPUs and holds their adapter leases for the process lifetime"]
fn card_prefix_turn_chain_restores_bitwise_on_peer_gpus() {
    const NAME: &str = "card_prefix_turn_chain_restores_bitwise_on_peer_gpus";
    assert!(device_present(NAME));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    run_card_prefix_turn_chain(NAME, devices);
}

/// Exercise the worker's save/restore sequence and compare its resulting
/// logits and committed state to a run from scratch.
fn run_card_prefix_turn_chain(name: &'static str, devices: [usize; 2]) {
    use crate::family::executor::ExecutorOps;
    use crate::family::session::{DecodeSession, SaveKind, TokenStepper};
    let (session, _stack, _loaded, _names, vocab) = build_rig_session(
        devices,
        256,
        crate::family::session::StoreLimits {
            roots: 0,
            entries: 2,
        },
        None,
        false,
        false,
    )
    .expect("the rig session");
    let mut exec = session.into_serial_decode(vec![7]);

    // t1 is a strict prefix of t2 (the growing-conversation shape).
    let t1: Vec<u32> = (0..60).map(|i| (i * 7 + 1) % 900).collect();
    let mut t2 = t1.clone();
    t2.extend((0..40).map(|i| (i * 11 + 3) % 900));

    // Turn 1: prefill t1 piecewise and save at the boundary, exactly like
    // the worker's save points.
    let mut st = DecodeSession::default();
    ExecutorOps::reset(&mut exec, &mut st).expect("reset 1");
    for piece in t1[..59].chunks(16) {
        ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefill t1");
    }
    let saved = ExecutorOps::save_prefix(&mut exec, &st, &t1[..59], SaveKind::Tip)
        .expect("the save call itself");
    assert!(saved, "{name}: the boundary save must succeed");
    let shards = exec
        .step()
        .export_states_for_test()
        .expect("two card exports");
    let committed_bytes: u64 = shards.iter().map(|state| state.payload_bytes()).sum();
    assert!(shards.iter().all(|state| state.payload_bytes() > 0));

    // Turn 2 through the restore: same tokens, covered prefix.
    ExecutorOps::reset(&mut exec, &mut st).expect("reset 2");
    let covered =
        ExecutorOps::restore_prefix(&mut exec, &mut st, &t2).expect("the restore call itself");
    assert_eq!(covered, 59, "{name}: the restore covers t1's saved prefix");
    assert_eq!(
        exec.prefix_report().unwrap().hit,
        crate::sched::job::PrefixHit::Tip
    );
    for piece in t2[covered..].chunks(16) {
        ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefill t2 tail");
    }
    assert_eq!(
        st.pending(),
        t2.last().copied(),
        "{name}: restored pending token"
    );
    assert_eq!(
        TokenStepper::fed(exec.step()),
        t2.len() - 1,
        "{name}: restored prefill count"
    );
    let restored_row = TokenStepper::logits(exec.step_mut(), t2[t2.len() - 1]).expect("logits");
    let restored_export = exec
        .step()
        .export_states_for_test()
        .expect("export restored");

    // Control: the same tokens fed from scratch, no restore.
    ExecutorOps::reset(&mut exec, &mut st).expect("reset 3");
    for piece in t2.chunks(16) {
        ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefill control");
    }
    assert_eq!(
        st.pending(),
        t2.last().copied(),
        "{name}: control pending token"
    );
    assert_eq!(
        TokenStepper::fed(exec.step()),
        t2.len() - 1,
        "{name}: control prefill count"
    );
    let control_row = TokenStepper::logits(exec.step_mut(), t2[t2.len() - 1]).expect("logits");
    let control_export = exec
        .step()
        .export_states_for_test()
        .expect("export control");
    let report = exec.prefix_report().expect("served peer-prefix report");
    assert_eq!((report.entries, report.bytes), (1, committed_bytes));
    assert_eq!(
        report.hit,
        crate::sched::job::PrefixHit::Miss,
        "reset clears the prior request's hit"
    );

    assert_eq!(restored_row.len(), vocab, "{name}: full vocabulary row");
    assert!(
        restored_row.iter().all(|v| v.is_finite()),
        "{name}: finite logits"
    );
    assert_eq!(
        restored_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        control_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{name}: the restored logits match bit for bit"
    );
    assert_eq!(
        restored_export.len(),
        control_export.len(),
        "{name}: one export per card"
    );
    assert_eq!(restored_export.len(), 2, "{name}: both card exports exist");
    for (card, (got, want)) in restored_export
        .iter()
        .zip(control_export.iter())
        .enumerate()
    {
        assert_eq!(got.identity, want.identity, "{name}: card {card} identity");
        assert_eq!(got.tokens, want.tokens, "{name}: card {card} token count");
        assert_eq!(
            got.tokens,
            t2.len(),
            "{name}: card {card} consumed every token"
        );
        assert_eq!(got.delta.len(), 1, "{name}: one DeltaNet layer");
        assert_eq!(got.kv.len(), 1, "{name}: one attention layer");
        assert_eq!(
            got.delta.len(),
            want.delta.len(),
            "{name}: card {card} DeltaNet layers"
        );
        for (layer, (got, want)) in got.delta.iter().zip(&want.delta).enumerate() {
            for (field, got, want) in [
                ("recurrent", &got.recurrent, &want.recurrent),
                ("conv", &got.conv, &want.conv),
            ] {
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{name}: card {card} layer {layer} {field} bits"
                );
            }
        }
        assert_eq!(got.kv, want.kv, "{name}: card {card} KV plane bytes");
    }
}

/// The chunk-driver keystone: the card session's per-card weight views
/// construct the single-device chunk machinery's ChunkModel under the CARD
/// geometry - the constructor is where card/single-device compatibility is
/// decided (every weight check runs against the geometry's specs, and the
/// card's views satisfy them by construction). If this holds, the card
/// chunk driver reuses the stage functions unchanged and only adds the
/// per-layer ring sums.
#[test]
fn card_views_construct_chunk_models() {
    const NAME: &str = "card_views_construct_chunk_models";
    if !device_present(NAME) {
        return;
    }
    let _ = NAME;
    let (session, stack, _loaded, _names, _vocab) = build_rig_session(
        [0, 0],
        256,
        crate::family::session::StoreLimits::default(),
        None,
        false,
        false,
    )
    .expect("the rig session");
    let spec = rig_spec();
    let inv = Inventory::for_spec(&spec).expect("inventory");
    let shape = HostShape::from_spec(&spec, 64).expect("shape");
    let d = StepDims::new(&shape, &inv).expect("dims");
    let table = LayerTable::new(&d, &inv).expect("layers");
    for card in 0..2 {
        let geometry = MixerGeometry::for_card(&d, stack.table(), card).expect("card geometry");
        let (mixer, moe) = session.chunk_views_for_test(card);
        let weights = super::prefill::ChunkWeights::new(mixer, &moe, session.embed_for_test());
        let inter = stack.table().expert_inter(card).expect("card inter").len();
        let shared_inter = stack
            .table()
            .shared_inter(card)
            .expect("card shared inter")
            .len();
        let model =
            super::prefill::ChunkModel::card(&table, &geometry, &d, weights, inter, shared_inter);
        assert!(
            model.is_ok(),
            "{NAME}: card {card} views must construct the CARD chunk model: {:?}",
            model.err()
        );
        assert_eq!(
            model.expect("checked above").moe_dims().inter,
            inter,
            "{NAME}: card {card} dims carry its inter slice"
        );
    }
}
