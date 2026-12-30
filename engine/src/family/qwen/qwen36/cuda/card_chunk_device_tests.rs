//! The chunk driver's device gate: one chunk through BOTH cards vs the
//! per-token path over the same tokens. The chunk path runs MMQ GEMMs
//! where the per-token path runs native matvecs, so the gate is the
//! greedy token and a top-2 margin bound (the single-device chunk suite's
//! own standard for the same comparison), not bit equality.

use super::card_prefill::{
    CardChunkInputs, build_card_chunk, build_card_chunk_with_stage_rows, run_card_chunk,
};
use super::card_session::CardSession;
use super::card_session_device_tests::rig_spec;
use super::dims::{KvMode, StepDims, StepOptions};
use crate::EngError;
use crate::family::decode_step::{layer_table::LayerTable, mixer_geometry::MixerGeometry};
use crate::family::executor::ExecutorOps;
use crate::family::gguf_model::Inventory;
use crate::family::qwen::qwen36::host::HostShape;
use crate::family::session::TokenStepper;
use crate::kernels::cuda::device_present;

/// One full chunk pass and one per-token pass over the same rows: the
/// greedy winner must agree and the top-2 margin stay inside the slack
/// the single-device chunk suite uses for MMQ-vs-matvec.
#[test]
#[ignore = "holds its CUDA adapter leases for the process lifetime; run alone"]
fn card_chunk_matches_the_per_token_path() {
    if !device_present("card_chunk_matches_the_per_token_path") {
        return;
    }
    let staging = check_card_chunk([0, 0], 8, None, false);
    assert!(
        staging.iter().all(Option::is_none),
        "card_chunk_matches_the_per_token_path: the default path on this rig must be the \
         direct KV8 path (no staging); this regression covers nothing else"
    );
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn card_chunk_matches_the_per_token_path_on_physical_peers() {
    assert!(device_present(
        "card_chunk_matches_the_per_token_path_on_physical_peers"
    ));
    // The device runner must expose only the intended peer pair, in the
    // desired order, via CUDA_VISIBLE_DEVICES; these are logical ordinals.
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 8, None, false);
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn large_card_chunk_matches_the_per_token_path_on_physical_peers() {
    assert!(device_present(
        "large_card_chunk_matches_the_per_token_path_on_physical_peers"
    ));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 96, None, false);
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn max_card_chunk_matches_the_per_token_path_on_physical_peers() {
    assert!(device_present(
        "max_card_chunk_matches_the_per_token_path_on_physical_peers"
    ));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 512, None, false);
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn wide_card_chunk_matches_the_per_token_path_on_physical_peers() {
    assert!(device_present(
        "wide_card_chunk_matches_the_per_token_path_on_physical_peers"
    ));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 1024, None, false);
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn wider_card_chunk_matches_the_per_token_path_on_physical_peers() {
    assert!(device_present(
        "wider_card_chunk_matches_the_per_token_path_on_physical_peers"
    ));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 2048, None, false);
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn segmented_card_chunk_matches_the_per_token_path_on_physical_peers() {
    assert!(device_present(
        "segmented_card_chunk_matches_the_per_token_path_on_physical_peers"
    ));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 96, Some(32), false);
}

#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn async_broadcast_chunk_matches_synchronous_on_physical_peers() {
    assert!(device_present(
        "async_broadcast_chunk_matches_synchronous_on_physical_peers"
    ));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    check_card_chunk(devices, 96, Some(32), true);
}

/// Persistent per-layer staging (the Q36_P2P_CHUNK_STAGED path) against the
/// plain chunk over the same rows: the staged planes hold the same bytes the
/// whole-prefix re-dequant would produce, so every logit must be bit-identical.
/// Three consecutive chunks exercise the watermark: the first fills from
/// zero, the later ones dequant only their new rows.
#[test]
#[ignore = "holds its CUDA adapter leases for the process lifetime; run alone"]
fn staged_card_chunk_matches_the_unstaged_chunk() {
    if !device_present("staged_card_chunk_matches_the_unstaged_chunk") {
        return;
    }
    const NAME: &str = "staged_card_chunk_matches_the_unstaged_chunk";
    let capacity = 256usize;
    let rows = 8usize;
    let (mut session, stack, loaded, names, _vocab) =
        crate::family::qwen::qwen36::cuda::card_session_device_tests::build_rig_session_for_chunk(
            [0, 0],
            capacity,
            crate::family::session::StoreLimits::default(),
            rows,
            false,
            false,
        )
        .expect("the rig session");
    let spec = rig_spec();
    let inv = Inventory::for_spec(&spec).expect("inventory");
    let shape = HostShape::from_spec(&spec, 64).expect("shape");
    let d = StepDims::new(&shape, &inv).expect("dims");
    let options = StepOptions {
        kv_mode: KvMode::Int8G32,
        context_tokens: capacity,
        delta_slots: 1,
        forked_experts: false,
        tiered: None,
        layout: crate::family::project::cuda::WeightLayout::Native,
    };
    let table = LayerTable::new(&d, &inv).expect("layers");
    let inputs = || CardChunkInputs {
        weights: loaded,
        embed_name: Box::leak(names.embed.clone().into_boxed_str()),
    };
    let build = |persistent: bool| {
        super::card_prefill::build_card_chunk_with_stage_rows(
            stack,
            &d,
            &table,
            inputs(),
            &options,
            rows,
            capacity,
            persistent,
        )
        .unwrap_or_else(|error| panic!("{NAME}: the chunk build refused: {error:?}"))
    };
    let plain = build(false);
    let staged = build(true);
    assert_eq!(
        plain.layer_staged_for_test(),
        vec![false; 2],
        "{NAME}: the control chunk must not carry per-layer staging"
    );
    assert_eq!(
        staged.layer_staged_for_test(),
        vec![true; 2],
        "{NAME}: the staged chunk must carry per-layer staging on both cards"
    );

    // Each pass consumes exactly `rows` tokens of its OWN slice: rows - 1
    // through the chunk driver and one more through the logits step, so the
    // next pass continues the same prefill job and the staging watermark
    // crosses chunk bounds without re-feeding earlier passes.
    let tokens: Vec<u32> = (0..(3 * rows) as u32)
        .map(|i| (i * 37 + 11) % 900)
        .collect();
    let leg = |session: &mut CardSession, chunk: &super::card_prefill::CardChunk| -> Vec<_> {
        TokenStepper::reset(session).expect("reset leg");
        let mut out = Vec::new();
        for pass in 0..3 {
            let upto = (pass + 1) * rows;
            let (chunk_rows, [last]) = tokens[pass * rows..upto].split_at(rows - 1) else {
                unreachable!("len checked above");
            };
            let fed = TokenStepper::fed(session);
            run_card_chunk(stack, session.states_mut(), chunk, chunk_rows, fed)
                .unwrap_or_else(|error| panic!("{NAME}: chunk {pass} refused: {error:?}"));
            session.note_chunk_rows(chunk_rows.len());
            out.push(TokenStepper::logits(session, *last).expect("leg logits"));
        }
        out
    };
    let plain_logits = leg(&mut session, &plain);
    let staged_logits = leg(&mut session, &staged);
    assert_eq!(
        plain_logits, staged_logits,
        "{NAME}: staged logits differ from the plain chunk"
    );
}

/// The staging views the builder's attention-path decision produces: none on a
/// card that takes the direct KV8 path, the requested staging otherwise. The
/// predicate is the builder's own (`prefill::kv8_direct_prefill_active`); it
/// reads only the head width and head counts, which yarn does not change.
fn expected_staging(
    stack: &super::card_step::CardStack,
    dims: &StepDims,
    stage_rows: Option<usize>,
    capacity: usize,
    name: &str,
) -> Vec<Option<(usize, bool)>> {
    (0..2)
        .map(|card| {
            let geometry =
                MixerGeometry::for_card(dims, stack.table(), card).expect("the card geometry");
            let direct =
                super::prefill::kv8_direct_prefill_active(&stack.contexts()[card], &geometry)
                    .unwrap_or_else(|error| {
                        panic!("{name}: the direct-path predicate refused: {error:?}")
                    });
            if direct {
                None
            } else {
                Some((stage_rows.unwrap_or(capacity), true))
            }
        })
        .collect()
}

fn check_card_chunk(
    devices: [usize; 2],
    rows: usize,
    stage_rows: Option<usize>,
    compare_async: bool,
) -> Vec<Option<(usize, bool)>> {
    const NAME: &str = "card_chunk_matches_the_per_token_path";
    // The serving-hook parity check below consumes two complete chunks and a
    // final token. Keep the original small fixtures unchanged, but give the
    // larger fixtures enough KV capacity for that entire sequence.
    let capacity = if rows > 1024 {
        8192
    } else if rows > 512 {
        4096
    } else if rows > 127 {
        2048
    } else {
        256
    };
    // The centered fixture gives the earlier chunk rows context weight; the
    // default all-positive fixture can ignore them, which would let a state or
    // boundary fault pass unseen.
    let (mut session, stack, loaded, names, vocab) =
        crate::family::qwen::qwen36::cuda::card_session_device_tests::build_rig_session_for_chunk(
            devices,
            capacity,
            crate::family::session::StoreLimits::default(),
            rows,
            true,
            compare_async,
        )
        .expect("the rig session");
    assert_eq!(TokenStepper::stepper_prefill_piece(&session), None);
    let spec = rig_spec();
    let inv = Inventory::for_spec(&spec).expect("inventory");
    let shape = HostShape::from_spec(&spec, 64).expect("shape");
    let d = StepDims::new(&shape, &inv).expect("dims");
    let options = StepOptions {
        kv_mode: KvMode::Int8G32,
        context_tokens: capacity,
        delta_slots: 1,
        forked_experts: false,
        tiered: None,
        layout: crate::family::project::cuda::WeightLayout::Native,
    };
    let table = LayerTable::new(&d, &inv).expect("layers");
    // The rig requests the same mailbox sizing rule as production, so the
    // larger peer test exercises a real multi-row exchange, not a truncation.
    assert!(rows <= super::card_prefill::max_chunk_rows(d.shape.hidden));
    if rows == 2048 {
        assert_eq!(rows, super::card_prefill::max_chunk_rows(d.shape.hidden));
    }
    let inputs = || CardChunkInputs {
        weights: loaded,
        embed_name: Box::leak(names.embed.clone().into_boxed_str()),
    };
    let chunk = match stage_rows {
        Some(stage_rows) => build_card_chunk_with_stage_rows(
            stack,
            &d,
            &table,
            inputs(),
            &options,
            rows,
            stage_rows,
            false,
        ),
        None => build_card_chunk(stack, &d, &table, inputs(), &options, rows),
    }
    .unwrap_or_else(|error| panic!("{NAME}: the chunk build refused: {error:?}"));
    // Which attention path a card takes is the builder's decision, not the
    // fixture's. Since the direct KV8 D256 G8 prefill path the default chunk
    // builds no FP16 staging buffer, and the staging path is taken only when
    // the builder's own predicate says so. Assert the path that is taken.
    let expected = expected_staging(stack, &d, stage_rows, capacity, NAME);
    assert_eq!(
        chunk.staging_for_test().expect("staging views"),
        expected,
        "{NAME}: the chunk must take the attention path the builder selects: \
         direct KV8 (no staging) or the requested staging"
    );

    // Deterministic, in-range token ids.
    let tokens: Vec<u32> = (0..rows as u32 + 1).map(|i| (i * 37 + 11) % 900).collect();
    let (chunk_rows, [last]) = tokens.split_at(tokens.len() - 1) else {
        unreachable!("len checked above");
    };

    // The per-token control: every row through run_token.
    TokenStepper::reset(&mut session).expect("reset control");
    let mut control_rows = Vec::new();
    for &token in chunk_rows {
        control_rows.push(TokenStepper::logits(&mut session, token).expect("control logits"));
    }
    let control_last = TokenStepper::logits(&mut session, *last).expect("control last");

    // The chunk pass: rows through the driver, the last token per-token.
    TokenStepper::reset(&mut session).expect("reset chunk");
    let fed = TokenStepper::fed(&session);
    run_card_chunk(stack, session.states_mut(), &chunk, chunk_rows, fed)
        .unwrap_or_else(|error| panic!("{NAME}: the chunk run refused: {error:?}"));
    session.note_chunk_rows(chunk_rows.len());
    let chunk_last = TokenStepper::logits(&mut session, *last).expect("chunk last");

    if compare_async {
        TokenStepper::reset(&mut session).expect("reset async chunk");
        stack.set_async_broadcasts_for_test(true);
        let fed = TokenStepper::fed(&session);
        run_card_chunk(stack, session.states_mut(), &chunk, chunk_rows, fed)
            .expect("async chunk run");
        session.note_chunk_rows(chunk_rows.len());
        let async_last = TokenStepper::logits(&mut session, *last).expect("async chunk last");
        assert_eq!(chunk_last, async_last, "{NAME}: async chunk logits");
        stack.set_async_broadcasts_for_test(false);
    }

    // The gate: the same greedy winner, margin within the single-device
    // chunk suite's slack (2 * (peak * 1e-3 + 1e-6)).
    let winner = |row: &[f32]| -> (usize, f32, f32) {
        let mut best = (0usize, f32::NEG_INFINITY);
        let mut runner = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best.1 {
                runner = best.1;
                best = (i, v);
            } else if v > runner {
                runner = v;
            }
        }
        (best.0, best.1, runner)
    };
    // The gate as a function of the two logit rows, so the negative control
    // below can show it still rejects a divergent chunk pass.
    let gate = |control: &[f32], chunk: &[f32]| -> Result<(), String> {
        let (want_tok, want_best, want_runner) = winner(control);
        let (got_tok, got_best, got_runner) = winner(chunk);
        let peak = control.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let slack = 2.0 * (peak * 1e-3 + 1e-6);
        if (got_best - want_best).abs() > slack || (got_runner - want_runner).abs() > slack {
            return Err(format!(
                "the last-token margins diverge: chunk ({got_best:.4} vs {got_runner:.4}) \
                 control ({want_best:.4} vs {want_runner:.4}), slack {slack:.5}"
            ));
        }
        // A hard disagreement on the winner is a real failure even when both
        // margins hold: report it distinctly.
        if got_tok != want_tok {
            return Err(format!(
                "the greedy winner differs: chunk {got_tok} vs control {want_tok} \
                 (peak {peak:.3}, slack {slack:.5})"
            ));
        }
        Ok(())
    };
    let normal_max_abs = control_last
        .iter()
        .zip(&chunk_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if let Err(why) = gate(&control_last, &chunk_last) {
        panic!("{NAME}: {why}");
    }
    // The comparison itself rejects a divergent logits row, not only inputs
    // that happen to differ: raise another vocabulary token above the winner.
    let (top_tok, top_logit, _) = winner(&control_last);
    let mut altered = control_last.clone();
    let challenger = (top_tok + 1) % altered.len();
    altered[challenger] = top_logit + 10.0;
    assert!(
        gate(&control_last, &altered).is_err(),
        "{NAME}: the gate accepted a logits row whose greedy winner changed"
    );
    // Negative control on the direct path: the centered fixture makes earlier
    // chunk rows carry context, so a chunk pass that drops its first row must
    // move every logit by more than the normal chunk-versus-token numeric
    // noise. The established top-2 margin gate is looser than this one-row
    // shift; the full-row delta is what detects the boundary defect.
    TokenStepper::reset(&mut session).expect("reset perturbed chunk");
    let fed = TokenStepper::fed(&session);
    run_card_chunk(stack, session.states_mut(), &chunk, &chunk_rows[1..], fed)
        .unwrap_or_else(|error| panic!("{NAME}: the perturbed chunk run refused: {error:?}"));
    session.note_chunk_rows(chunk_rows.len() - 1);
    let perturbed_last = TokenStepper::logits(&mut session, *last).expect("perturbed chunk last");
    let perturbed_bits = control_last
        .iter()
        .zip(&perturbed_last)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let perturbed_max_abs = control_last
        .iter()
        .zip(&perturbed_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        perturbed_bits,
        control_last.len(),
        "{NAME}: the centered fixture did not move every logit when the first chunk row was \
         dropped; changed_bits={perturbed_bits} max_abs={perturbed_max_abs:.9}"
    );
    assert!(
        perturbed_max_abs > normal_max_abs * 1.25,
        "{NAME}: the dropped-row logits differ no more than normal chunk-versus-token noise; \
         max_abs={perturbed_max_abs:.9} normal_max_abs={normal_max_abs:.9}          (required > 1.25x normal)"
    );
    // The driver does not expose intermediate logits. Check that the control
    // consumed the expected rows; only the final logits are compared here.
    assert_eq!(
        control_rows.len(),
        chunk_rows.len(),
        "{NAME}: the control fed every row"
    );

    // Exercise the serving hook across two full chunks plus an eager tail.
    let longer: Vec<u32> = (0..(rows as u32 * 2 + 2))
        .map(|i| (i * 29 + 17) % 900)
        .collect();
    let (prompt, [last]) = longer.split_at(longer.len() - 1) else {
        unreachable!("the prompt has a final token");
    };
    TokenStepper::reset(&mut session).expect("reset long control");
    for &token in prompt {
        TokenStepper::feed(&mut session, token).expect("long control feed");
    }
    let long_control = TokenStepper::logits(&mut session, *last).expect("long control logits");
    TokenStepper::reset(&mut session).expect("reset long chunk");
    session.set_chunk_for_test(chunk);
    assert_eq!(TokenStepper::stepper_prefill_piece(&session), Some(rows));

    // The embedding table has a final padded row outside the sampler vocabulary.
    // Refuse invalid IDs anywhere in the input, including a later piece and the
    // eager tail, before any earlier row can change the session.
    let sampler_vocab = vocab - 1;
    session.set_sampler_vocab_for_test(sampler_vocab);
    let padded = u32::try_from(sampler_vocab).expect("rig vocabulary fits u32");
    let mut late = vec![11; rows + 3];
    late[rows + 1] = padded;
    for bad in [vec![padded, 11], vec![11, padded], late, vec![u32::MAX, 11]] {
        let error = TokenStepper::feed_rows(&mut session, &bad).expect_err("invalid ID refused");
        assert!(
            matches!(error, EngError::BadRequest(ref text) if text.contains("outside the sampler vocabulary")),
            "{NAME}: unexpected refusal: {error:?}"
        );
        assert_eq!(
            TokenStepper::fed(&session),
            0,
            "{NAME}: refusal must not feed any row"
        );
    }
    session.set_sampler_vocab_for_test(vocab);
    TokenStepper::feed_rows(&mut session, prompt).expect("long chunk feed");
    let long_chunk = TokenStepper::logits(&mut session, *last).expect("long chunk logits");
    if compare_async {
        TokenStepper::reset(&mut session).expect("reset async long chunk");
        stack.set_async_broadcasts_for_test(true);
        TokenStepper::feed_rows(&mut session, prompt).expect("async long chunk feed");
        let async_long =
            TokenStepper::logits(&mut session, *last).expect("async long chunk logits");
        assert_eq!(long_chunk, async_long, "{NAME}: async multi-chunk logits");
        stack.set_async_broadcasts_for_test(false);
    }
    let (want_tok, want_best, want_runner) = winner(&long_control);
    let (got_tok, got_best, got_runner) = winner(&long_chunk);
    let peak = long_control.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let slack = 2.0 * (peak * 1e-3 + 1e-6);
    assert_eq!(got_tok, want_tok, "{NAME}: winner after multiple chunks");
    assert!(
        (got_best - want_best).abs() <= slack && (got_runner - want_runner).abs() <= slack,
        "{NAME}: margins after multiple chunks exceed {slack:.5}"
    );
    let executor = session.into_serial_decode(Vec::new());
    assert_eq!(ExecutorOps::prefill_piece(&executor), Some(rows));
    println!("{NAME}: {rows} rows, winner {want_tok}, chunk margin {got_best:.4}/{got_runner:.4}");
    expected
}

/// Diagnostic only: the rig creates its prefix store before attaching a chunk,
/// then gives that store a test-only chunk identity. Production chunked P2P
/// sessions continue to disable prefix reuse.
#[test]
#[ignore = "requires two physical peer-enabled GPUs and holds their adapter leases; run alone"]
fn chunk_prefix_turn_chain_diagnostic_on_physical_peers() {
    use super::prefix::CudaPrefillPath;
    use crate::family::session::{DecodeSession, SaveKind, StoreLimits};

    const NAME: &str = "chunk_prefix_turn_chain_diagnostic_on_physical_peers";
    assert!(device_present(NAME));
    let devices = [0, 1];
    let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe GPUs");
    crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer access");
    crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peer access");
    let limits = StoreLimits {
        roots: 0,
        entries: 2,
    };
    let (mut session, stack, loaded, names, _vocab) =
        crate::family::qwen::qwen36::cuda::card_session_device_tests::build_rig_session_for_chunk(
            devices, 256, limits, 32, true, false,
        )
        .expect("rig session");
    let spec = rig_spec();
    let inventory = Inventory::for_spec(&spec).expect("inventory");
    let shape = HostShape::from_spec(&spec, 64).expect("shape");
    let dims = StepDims::new(&shape, &inventory).expect("dims");
    let table = LayerTable::new(&dims, &inventory).expect("layers");
    let options = StepOptions {
        kv_mode: KvMode::Int8G32,
        context_tokens: 256,
        delta_slots: 1,
        forked_experts: false,
        tiered: None,
        layout: crate::family::project::cuda::WeightLayout::Native,
    };
    let chunk = build_card_chunk(
        stack,
        &dims,
        &table,
        CardChunkInputs {
            weights: loaded,
            embed_name: Box::leak(names.embed.clone().into_boxed_str()),
        },
        &options,
        32,
    )
    .expect("chunk build");
    assert_eq!(
        chunk.staging_for_test().expect("staging views"),
        expected_staging(
            stack,
            &dims,
            None,
            256,
            "chunk_prefix_turn_chain_diagnostic_on_physical_peers"
        ),
        "the chunk must take the attention path the builder selects: \
         direct KV8 (no staging) or the requested staging"
    );
    // This test-only sequence bypasses the production construction gate:
    // the prefix store already exists when the chunk is attached.
    session.set_chunk_for_test(chunk);
    let mut exec = session.into_serial_decode(Vec::new());
    assert_eq!(ExecutorOps::prefix_limits(&exec), limits);
    let path = CudaPrefillPath::ChunkedForTest(KvMode::Int8G32, 32);
    let wrong_rows = CudaPrefillPath::ChunkedForTest(KvMode::Int8G32, 16);
    exec.step_mut().set_prefix_path_for_test(path);
    let tokens: Vec<u32> = (0..100).map(|i| (i * 11 + 3) % 900).collect();
    let mut st = DecodeSession::default();
    let mut natural_reference = Vec::new();

    for cut in [31, 32, 33, 59] {
        ExecutorOps::reset(&mut exec, &mut st).expect("reset before save");
        for piece in tokens[..cut].chunks(32) {
            ExecutorOps::prefill(&mut exec, &mut st, piece).expect("prefix prefill");
        }
        assert!(
            ExecutorOps::save_prefix(&mut exec, &st, &tokens[..cut], SaveKind::Tip)
                .expect("save prefix"),
            "{NAME}: cut {cut} must save"
        );
        for other in [CudaPrefillPath::Steps(KvMode::Int8G32), wrong_rows] {
            ExecutorOps::reset(&mut exec, &mut st).expect("reset before path miss");
            exec.step_mut().set_prefix_path_for_test(other);
            assert_eq!(
                ExecutorOps::restore_prefix(&mut exec, &mut st, &tokens).expect("path miss"),
                0,
                "{NAME}: a different numeric identity must miss"
            );
        }
        ExecutorOps::reset(&mut exec, &mut st).expect("reset before restore");
        exec.step_mut().set_prefix_path_for_test(path);
        let covered =
            ExecutorOps::restore_prefix(&mut exec, &mut st, &tokens).expect("restore prefix");
        assert_eq!(covered, cut, "{NAME}: restore the intended cut");
        for piece in tokens[covered..].chunks(32) {
            ExecutorOps::prefill(&mut exec, &mut st, piece).expect("restored tail");
        }
        let restored = TokenStepper::logits(exec.step_mut(), *tokens.last().unwrap())
            .expect("restored logits");
        let restored_states = exec
            .step()
            .export_states_for_test()
            .expect("restored states");

        // Match the exact save-point split when recomputing from scratch.
        ExecutorOps::reset(&mut exec, &mut st).expect("reset aligned control");
        for span in [&tokens[..cut], &tokens[cut..]] {
            for piece in span.chunks(32) {
                ExecutorOps::prefill(&mut exec, &mut st, piece).expect("aligned control");
            }
        }
        let aligned =
            TokenStepper::logits(exec.step_mut(), *tokens.last().unwrap()).expect("aligned logits");
        let aligned_states = exec
            .step()
            .export_states_for_test()
            .expect("aligned states");
        assert_eq!(restored.len(), aligned.len());
        assert_eq!(
            restored.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            aligned.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{NAME}: restored and aligned-control logits differ at cut {cut}"
        );
        assert_eq!(restored_states.len(), 2);
        assert_eq!(aligned_states.len(), 2);
        for (card, (got, want)) in restored_states.iter().zip(&aligned_states).enumerate() {
            assert_eq!(got.identity, want.identity, "{NAME}: card {card} identity");
            assert_eq!(got.tokens, want.tokens, "{NAME}: card {card} token count");
            assert_eq!(
                got.tokens,
                tokens.len(),
                "{NAME}: card {card} consumed tokens"
            );
            assert_eq!(got.kv.len(), 1, "{NAME}: card {card} attention layer");
            assert_eq!(got.delta.len(), 1, "{NAME}: card {card} DeltaNet layer");
            assert_eq!(got.kv, want.kv, "{NAME}: card {card} KV bytes");
            assert_eq!(got.delta.len(), want.delta.len());
            for (g, w) in got.delta.iter().zip(&want.delta) {
                for (left, right) in [(&g.recurrent, &w.recurrent), (&g.conv, &w.conv)] {
                    assert_eq!(
                        left.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        right.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{NAME}: card {card} DeltaNet state bits at cut {cut}"
                    );
                }
            }
        }

        // A fresh request without that save-point split can group rows
        // differently. Report its drift instead of assuming equivalence.
        ExecutorOps::reset(&mut exec, &mut st).expect("reset natural control");
        for piece in tokens.chunks(32) {
            ExecutorOps::prefill(&mut exec, &mut st, piece).expect("natural control");
        }
        let natural =
            TokenStepper::logits(exec.step_mut(), *tokens.last().unwrap()).expect("natural logits");
        assert!(natural.iter().chain(&restored).all(|v| v.is_finite()));
        let changed = natural
            .iter()
            .zip(&restored)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max_abs = natural
            .iter()
            .zip(&restored)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let winner = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        println!(
            "{NAME}: cut={cut} chunk=32 aligned_bitwise=true natural_changed_logits={changed} natural_max_abs={max_abs:.9} restored_winner={} natural_winner={}",
            winner(&restored),
            winner(&natural)
        );
        natural_reference = natural;
    }

    // Negative control: change the history but keep the length and last
    // token fixed. A matching final-token embedding must not make this test
    // pass when the synthetic model cannot distinguish changed context.
    let mut altered = tokens.clone();
    for token in &mut altered[..59] {
        *token = (*token + 137) % 900;
    }
    ExecutorOps::reset(&mut exec, &mut st).expect("reset altered control");
    assert_eq!(
        ExecutorOps::restore_prefix(&mut exec, &mut st, &altered).expect("changed-key miss"),
        0,
        "{NAME}: a changed prefix must miss"
    );
    for piece in altered.chunks(32) {
        ExecutorOps::prefill(&mut exec, &mut st, piece).expect("altered context");
    }
    let altered_logits =
        TokenStepper::logits(exec.step_mut(), *altered.last().unwrap()).expect("altered logits");
    assert_eq!(natural_reference.len(), altered_logits.len());
    assert!(altered_logits.iter().all(|v| v.is_finite()));
    let changed = natural_reference
        .iter()
        .zip(&altered_logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let max_abs = natural_reference
        .iter()
        .zip(&altered_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("{NAME}: changed_context_logits={changed} changed_context_max_abs={max_abs:.9}");
    assert!(
        changed > 0,
        "{NAME}: altered history must change the logits"
    );
}
