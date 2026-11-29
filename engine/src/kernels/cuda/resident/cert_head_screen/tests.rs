//! Wrapper validation and CUDA device parity tests for [`CudaContext::cert_head_screen`].

use std::collections::HashSet;

use super::*;
use crate::family::step::cert_head::{CertifiedHeadScreen, exact_dot_f64};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, testkit};

fn f64_to_ordered_bits(value: f64) -> u64 {
    let bits = value.to_bits();
    if (bits & 0x8000_0000_0000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

fn upload_i8(ctx: &CudaContext, values: &[i8]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().map(|&v| v as u8).collect();
    testkit::upload_bytes(ctx, &bytes)
}

fn upload_f64(ctx: &CudaContext, values: &[f64]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    testkit::upload_bytes(ctx, &bytes)
}

fn decode_u32s(bytes: &[u8]) -> Vec<u32> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty(), "u32 slice length must be a multiple of 4");
    chunks.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn signed_f32(rng: &mut testkit::Rng) -> f32 {
    (rng.unit() * 2.0 - 1.0) as f32
}

fn brute_force_argmax(weights: &[f32], vocab: usize, hidden: usize, x: &[f32]) -> (u32, f64) {
    let mut best_id = 0u32;
    let mut best_val = f64::NEG_INFINITY;
    for v in 0..vocab {
        let val = exact_dot_f64(&weights[v * hidden..(v + 1) * hidden], x);
        if v == 0 || val > best_val {
            best_val = val;
            best_id = v as u32;
        }
    }
    (best_id, best_val)
}

fn rescore_candidates(weights: &[f32], hidden: usize, x: &[f32], candidates: &[u32]) -> (u32, f64) {
    let mut best_id = u32::MAX;
    let mut best_val = f64::NEG_INFINITY;
    for &id in candidates {
        let v = id as usize;
        let val = exact_dot_f64(&weights[v * hidden..(v + 1) * hidden], x);
        if best_id == u32::MAX || val > best_val || (val == best_val && id < best_id) {
            best_val = val;
            best_id = id;
        }
    }
    (best_id, best_val)
}

struct GpuScreenOutput {
    state: CertHeadScreenState,
    cand_count: u32,
    cand_ids: Vec<u32>,
}

fn run_gpu_screen(
    ctx: &CudaContext,
    stream: &DeviceStream,
    screen: &CertifiedHeadScreen,
    x: &[f32],
    max_candidates: usize,
) -> GpuScreenOutput {
    let vocab = screen.vocab();
    let hidden = screen.dim();
    let w_q_dev = upload_i8(ctx, screen.quantized_weights());
    let scale_dev = testkit::upload_f32(ctx, screen.scales());
    let err_l2_dev = upload_f64(ctx, screen.err_l2());
    let err_linf_dev = upload_f64(ctx, screen.err_linf());
    let x_dev = testkit::upload_f32(ctx, x);

    let layout = CertHeadScreenScratch::for_shape(vocab, max_candidates).expect("scratch layout");
    let scratch = testkit::upload_filled(ctx, 0xa5, layout.total_bytes);

    ctx.cert_head_screen(
        stream,
        CertHeadScreenCall {
            w_q: w_q_dev.range(0, vocab * hidden).expect("w_q"),
            row_scale: scale_dev.range(0, vocab * 4).expect("row_scale"),
            err_l2: err_l2_dev.range(0, vocab * 8).expect("err_l2"),
            err_linf: err_linf_dev.range(0, vocab * 8).expect("err_linf"),
            x: x_dev.range(0, hidden * 4).expect("x"),
            bounds_out: scratch
                .range(layout.bounds_offset, layout.bounds_bytes)
                .expect("bounds_out"),
            state: scratch
                .range(layout.state_offset, layout.state_bytes)
                .expect("state"),
            cand_ids: scratch
                .range(layout.cand_ids_offset, layout.cand_ids_bytes)
                .expect("cand_ids"),
            cand_count: scratch
                .range(layout.cand_count_offset, layout.cand_count_bytes)
                .expect("cand_count"),
            vocab,
            hidden,
            max_candidates,
        },
    )
    .expect("cert_head_screen launch");
    stream.synchronize().expect("stream synchronize");

    let all_scratch = testkit::read_bytes(ctx, &scratch, layout.total_bytes);
    let state = CertHeadScreenState::from_bytes(
        &all_scratch[layout.state_offset..layout.state_offset + layout.state_bytes],
    )
    .expect("decode state");
    let cand_count = decode_u32s(
        &all_scratch[layout.cand_count_offset..layout.cand_count_offset + layout.cand_count_bytes],
    )[0];
    let stored = (cand_count as usize).min(max_candidates);
    let cand_ids = decode_u32s(
        &all_scratch[layout.cand_ids_offset..layout.cand_ids_offset + stored * size_of::<u32>()],
    );
    GpuScreenOutput {
        state,
        cand_count,
        cand_ids,
    }
}

fn verify_gpu_matches_exact(
    ctx: &CudaContext,
    stream: &DeviceStream,
    label: &str,
    weights: &[f32],
    vocab: usize,
    hidden: usize,
    x: &[f32],
) -> GpuScreenOutput {
    let screen = CertifiedHeadScreen::from_row_major(weights, vocab, hidden).expect("host screen");
    let (bf_id, bf_val) = brute_force_argmax(weights, vocab, hidden, x);
    let host_res = screen
        .certify_argmax(x, |v| {
            exact_dot_f64(&weights[v * hidden..(v + 1) * hidden], x)
        })
        .expect("host certify_argmax");
    assert_eq!(host_res.token_id, bf_id, "{label}: host vs brute force id");

    let gpu = run_gpu_screen(ctx, stream, &screen, x, vocab);
    assert!(!gpu.state.non_finite, "{label}: unexpected non_finite flag");
    assert!(
        gpu.cand_count >= 1 && (gpu.cand_count as usize) <= vocab,
        "{label}: invalid candidate count {} for vocab {vocab}",
        gpu.cand_count
    );
    assert_eq!(
        gpu.cand_ids.len(),
        gpu.cand_count as usize,
        "{label}: cand_ids length mismatch"
    );

    let unique: HashSet<u32> = gpu.cand_ids.iter().copied().collect();
    assert_eq!(
        unique.len(),
        gpu.cand_ids.len(),
        "{label}: duplicate candidate ids emitted"
    );
    assert!(
        gpu.cand_ids.iter().all(|&id| (id as usize) < vocab),
        "{label}: out-of-range candidate id"
    );
    assert!(
        unique.contains(&bf_id),
        "{label}: true argmax {bf_id} dropped from GPU candidates (count={})",
        gpu.cand_count
    );

    let (gpu_id, gpu_val) = rescore_candidates(weights, hidden, x, &gpu.cand_ids);
    assert_eq!(gpu_id, bf_id, "{label}: rescored argmax mismatch");
    assert_eq!(gpu_val, bf_val, "{label}: rescored exact logit mismatch");
    gpu
}

#[test]
fn scratch_layout_sizing_alignment_and_overflow_checks() {
    let small = CertHeadScreenScratch::for_shape(1, 1).expect("1x1 layout");
    assert_eq!(small.bounds_offset, 0);
    assert_eq!(small.bounds_bytes, 16);
    assert_eq!(small.state_offset, 16);
    assert_eq!(small.state_bytes, STATE_BYTES);
    assert_eq!(small.cand_ids_offset, 48);
    assert_eq!(small.cand_ids_bytes, 4);
    assert_eq!(small.cand_count_offset, 52);
    assert_eq!(small.cand_count_bytes, 4);
    assert_eq!(small.total_bytes, 56);
    assert_eq!(CertHeadScreenScratch::bytes_for(1, 1).expect("bytes"), 56);

    let large = CertHeadScreenScratch::for_shape(248_320, 4096).expect("248k layout");
    assert_eq!(large.bounds_offset % 8, 0);
    assert_eq!(large.state_offset % 8, 0);
    assert_eq!(large.cand_ids_offset % 4, 0);
    assert_eq!(large.cand_count_offset % 4, 0);
    assert_eq!(large.total_bytes, 248_320 * 16 + STATE_BYTES + 4096 * 4 + 4);

    for (vocab, max_cands, needle) in [
        (0, 16, "vocab"),
        (16, 0, "max_candidates"),
        (raw::MAX_VOCAB + 1, 16, "vocab"),
        (16, raw::MAX_VOCAB + 1, "max_candidates"),
    ] {
        let err = CertHeadScreenScratch::bytes_for(vocab, max_cands).expect_err("refused");
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains(needle)),
            "expected BadRequest naming {needle}, got {err:?}"
        );
    }
}

#[test]
fn state_decoding_handles_negative_zero_positive_and_non_finite() {
    for value in [
        f64::NEG_INFINITY,
        -1.0e12,
        -123.5,
        -0.0,
        0.0,
        42.25,
        1.0e12,
        f64::INFINITY,
    ] {
        let mut bytes = [0u8; STATE_BYTES];
        bytes[0..8].copy_from_slice(&f64_to_ordered_bits(value).to_le_bytes());
        bytes[8..16].copy_from_slice(&3.5f64.to_le_bytes());
        bytes[16..24].copy_from_slice(&9.25f64.to_le_bytes());
        bytes[24..28].copy_from_slice(&1u32.to_le_bytes());
        let decoded = CertHeadScreenState::from_bytes(&bytes).expect("decode");
        assert_eq!(decoded.best_lb.to_bits(), value.to_bits());
        assert_eq!(decoded.x_l2, 3.5);
        assert_eq!(decoded.x_l1, 9.25);
        assert!(decoded.non_finite);
    }

    let err = CertHeadScreenState::from_bytes(&[0u8; 16]).expect_err("short state");
    assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("32 bytes")));
}

#[test]
fn cert_head_screen_refuses_bad_arguments_alignment_size_and_overlap() {
    if !testkit::device_present("cert_head_screen bad argument refusals") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    let vocab = 16;
    let hidden = 8;
    let max_candidates = 16;
    let layout = CertHeadScreenScratch::for_shape(vocab, max_candidates).expect("layout");

    let w_q = testkit::upload_filled(&ctx, 0x01, vocab * hidden + 16);
    let row_scale = testkit::upload_filled(&ctx, 0x00, vocab * 4 + 16);
    let err_l2 = testkit::upload_filled(&ctx, 0x00, vocab * 8 + 16);
    let err_linf = testkit::upload_filled(&ctx, 0x00, vocab * 8 + 16);
    let x = testkit::upload_filled(&ctx, 0x00, hidden * 4 + 16);
    let scratch = testkit::upload_filled(&ctx, 0x5a, layout.total_bytes + 64);
    let before_hash = testkit::fnv1a64(&testkit::read_bytes(
        &ctx,
        &scratch,
        layout.total_bytes + 64,
    ));

    let valid_call = || CertHeadScreenCall {
        w_q: w_q.range(0, vocab * hidden).unwrap(),
        row_scale: row_scale.range(0, vocab * 4).unwrap(),
        err_l2: err_l2.range(0, vocab * 8).unwrap(),
        err_linf: err_linf.range(0, vocab * 8).unwrap(),
        x: x.range(0, hidden * 4).unwrap(),
        bounds_out: scratch
            .range(layout.bounds_offset, layout.bounds_bytes)
            .unwrap(),
        state: scratch
            .range(layout.state_offset, layout.state_bytes)
            .unwrap(),
        cand_ids: scratch
            .range(layout.cand_ids_offset, layout.cand_ids_bytes)
            .unwrap(),
        cand_count: scratch
            .range(layout.cand_count_offset, layout.cand_count_bytes)
            .unwrap(),
        vocab,
        hidden,
        max_candidates,
    };

    // Zero dimensions.
    {
        let mut c = valid_call();
        c.vocab = 0;
        let err = ctx.cert_head_screen(&stream, c).expect_err("zero vocab");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("vocab")));
    }
    {
        let mut c = valid_call();
        c.hidden = 0;
        let err = ctx.cert_head_screen(&stream, c).expect_err("zero hidden");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("hidden")));
    }
    {
        let mut c = valid_call();
        c.max_candidates = 0;
        let err = ctx
            .cert_head_screen(&stream, c)
            .expect_err("zero max_candidates");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("max_candidates")));
    }

    // Short buffers.
    {
        let mut c = valid_call();
        c.bounds_out = scratch
            .range(layout.bounds_offset, layout.bounds_bytes - 8)
            .unwrap();
        let err = ctx.cert_head_screen(&stream, c).expect_err("short bounds");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("bounds_out")));
    }
    {
        let mut c = valid_call();
        c.state = scratch.range(layout.state_offset, STATE_BYTES - 4).unwrap();
        let err = ctx.cert_head_screen(&stream, c).expect_err("short state");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("state")));
    }

    // Misaligned offsets.
    {
        let mut c = valid_call();
        c.err_l2 = err_l2.range(4, vocab * 8).unwrap();
        let err = ctx
            .cert_head_screen(&stream, c)
            .expect_err("misaligned err_l2");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("err_l2")));
    }
    {
        let mut c = valid_call();
        c.x = x.range(2, hidden * 4).unwrap();
        let err = ctx.cert_head_screen(&stream, c).expect_err("misaligned x");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("x")));
    }
    {
        let mut c = valid_call();
        c.bounds_out = scratch
            .range(layout.bounds_offset + 4, layout.bounds_bytes)
            .unwrap();
        let err = ctx
            .cert_head_screen(&stream, c)
            .expect_err("misaligned bounds_out");
        assert!(matches!(err, EngError::BadRequest(ref m) if m.contains("bounds_out")));
    }

    // Output-output overlap: state overlapping bounds_out.
    {
        let mut c = valid_call();
        c.state = scratch.range(0, STATE_BYTES).unwrap();
        let err = ctx
            .cert_head_screen(&stream, c)
            .expect_err("output-output overlap");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }
    // Output-output overlap: cand_count overlapping cand_ids.
    {
        let mut c = valid_call();
        c.cand_count = scratch.range(layout.cand_ids_offset, 4).unwrap();
        let err = ctx
            .cert_head_screen(&stream, c)
            .expect_err("cand_count overlaps cand_ids");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }
    // Output-input overlap: cand_ids overlapping x.
    {
        let mut c = valid_call();
        c.cand_ids = x.range(0, hidden * 4).unwrap();
        c.max_candidates = hidden;
        let err = ctx
            .cert_head_screen(&stream, c)
            .expect_err("output-input overlap");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }

    stream.synchronize().expect("sync after refusals");
    let after_hash = testkit::fnv1a64(&testkit::read_bytes(
        &ctx,
        &scratch,
        layout.total_bytes + 64,
    ));
    assert_eq!(before_hash, after_hash, "refused launches mutated scratch");
}

#[test]
fn cert_head_screen_device_parity_across_edge_tied_adversarial_and_peaked_shapes() {
    if !testkit::device_present("cert_head_screen device parity") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = testkit::Rng::new(0x5eed_cafe_4b01);

    // 1. Small edge shapes: vocab = 1, 17, 64 with varied hidden dims.
    for &(vocab, hidden) in &[(1usize, 1usize), (1, 37), (17, 64), (64, 128)] {
        let mut weights = vec![0.0f32; vocab * hidden];
        for v in 0..vocab {
            if vocab > 1 && (v == 0 || v == vocab - 1) {
                continue; // keep explicit zero rows
            }
            let row_mult = if v % 3 == 0 { -2.0 } else { 1.0 };
            for d in 0..hidden {
                weights[v * hidden + d] = signed_f32(&mut rng) * row_mult;
            }
        }
        let x: Vec<f32> = (0..hidden).map(|_| signed_f32(&mut rng) * 2.5).collect();
        verify_gpu_matches_exact(
            &ctx,
            &stream,
            &format!("edge {vocab}x{hidden}"),
            &weights,
            vocab,
            hidden,
            &x,
        );

        // Zero input vector: every row ties at 0.0 -> lowest id 0 must win.
        let zero_x = vec![0.0f32; hidden];
        let zero_gpu = verify_gpu_matches_exact(
            &ctx,
            &stream,
            &format!("zero-x {vocab}x{hidden}"),
            &weights,
            vocab,
            hidden,
            &zero_x,
        );
        assert_eq!(zero_gpu.cand_count as usize, vocab);
    }

    // 2. Tied-argmax matrix: exact ties at rows 7, 19, 53 + near-tie at row 3.
    {
        let vocab = 64;
        let hidden = 32;
        let mut weights = vec![0.0f32; vocab * hidden];
        let base_row: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.137 - 2.1).sin())
            .collect();
        for &idx in &[7usize, 19, 53] {
            weights[idx * hidden..(idx + 1) * hidden].copy_from_slice(&base_row);
        }
        for (d, &v) in base_row.iter().enumerate() {
            weights[3 * hidden + d] = v * (1.0 - 1e-6);
        }
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.29 + 0.5).cos())
            .collect();
        let gpu =
            verify_gpu_matches_exact(&ctx, &stream, "tied-argmax", &weights, vocab, hidden, &x);
        let (winner, _) = rescore_candidates(&weights, hidden, &x, &gpu.cand_ids);
        assert_eq!(winner, 7, "lowest-id tie breaking must select row 7");
    }

    // 3. Adversarial residual matrix: identical quantized codes & scales, differing only in residual.
    {
        let vocab = 16;
        let hidden = 64;
        let mut weights = vec![0.0f32; vocab * hidden];
        let mut x = vec![1.0f32; hidden];
        x[0] = 0.0;
        for v in 0..vocab {
            weights[v * hidden] = 127.0;
            let residual = if v == 11 {
                0.49f32
            } else if v == 4 {
                0.4899f32
            } else {
                -0.49f32
            };
            for d in 1..hidden {
                weights[v * hidden + d] = residual;
            }
        }
        let gpu = verify_gpu_matches_exact(
            &ctx,
            &stream,
            "adversarial-residual",
            &weights,
            vocab,
            hidden,
            &x,
        );
        let (winner, _) = rescore_candidates(&weights, hidden, &x, &gpu.cand_ids);
        assert_eq!(winner, 11, "adversarial residual winner must be row 11");
    }

    // 4. All-negative logits with one zero row winning at 0.0.
    {
        let vocab = 64;
        let hidden = 48;
        let mut weights = vec![0.0f32; vocab * hidden];
        for v in 0..vocab {
            if v == 29 {
                continue;
            }
            for d in 0..hidden {
                weights[v * hidden + d] = -signed_f32(&mut rng).abs() - 0.5;
            }
        }
        let x = vec![1.0f32; hidden];
        let gpu =
            verify_gpu_matches_exact(&ctx, &stream, "all-negative", &weights, vocab, hidden, &x);
        let (winner, _) = rescore_candidates(&weights, hidden, &x, &gpu.cand_ids);
        assert_eq!(winner, 29);
    }

    // 5. Peaked realistic vocab = 4096, hidden = 256: < 10% candidates and bit-exact argmax.
    {
        let vocab = 4096;
        let hidden = 256;
        let mut weights = vec![0.0f32; vocab * hidden];
        for w in &mut weights {
            *w = signed_f32(&mut rng) * 0.25;
        }
        let x: Vec<f32> = (0..hidden).map(|_| signed_f32(&mut rng)).collect();
        let winner = 2718usize;
        for d in 0..hidden {
            weights[winner * hidden + d] = x[d] * 1.5;
        }
        let gpu = verify_gpu_matches_exact(
            &ctx,
            &stream,
            "peaked-4096x256",
            &weights,
            vocab,
            hidden,
            &x,
        );
        assert!(
            (gpu.cand_count as usize) * 10 < vocab,
            "expected <10% candidates on peaked 4096x256 matrix, got {} / {vocab}",
            gpu.cand_count
        );
    }
}

#[test]
fn cert_head_screen_overflow_reports_full_count_without_oob_write() {
    if !testkit::device_present("cert_head_screen overflow detection") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    let vocab = 64;
    let hidden = 32;
    let max_candidates = 7;
    // Identical rows guarantee all 64 rows survive screening.
    let weights = vec![0.5f32; vocab * hidden];
    let x = vec![1.0f32; hidden];
    let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, hidden).expect("screen");

    let w_q_dev = upload_i8(&ctx, screen.quantized_weights());
    let scale_dev = testkit::upload_f32(&ctx, screen.scales());
    let err_l2_dev = upload_f64(&ctx, screen.err_l2());
    let err_linf_dev = upload_f64(&ctx, screen.err_linf());
    let x_dev = testkit::upload_f32(&ctx, &x);

    let bounds_bytes = vocab * 2 * size_of::<f64>();
    let bounds_dev = testkit::upload_filled(&ctx, 0xaa, bounds_bytes);
    let state_dev = testkit::upload_filled(&ctx, 0xbb, STATE_BYTES);
    let cand_count_dev = testkit::upload_filled(&ctx, 0xcc, 4);

    // Surround the 7-entry cand_ids window with 64-byte sentinel guards on both sides.
    let guard = 64usize;
    let cand_bytes = max_candidates * size_of::<u32>();
    let guarded_len = guard + cand_bytes + guard;
    let cand_ids_dev = testkit::upload_filled(&ctx, 0xcd, guarded_len);

    ctx.cert_head_screen(
        &stream,
        CertHeadScreenCall {
            w_q: w_q_dev.range(0, vocab * hidden).unwrap(),
            row_scale: scale_dev.range(0, vocab * 4).unwrap(),
            err_l2: err_l2_dev.range(0, vocab * 8).unwrap(),
            err_linf: err_linf_dev.range(0, vocab * 8).unwrap(),
            x: x_dev.range(0, hidden * 4).unwrap(),
            bounds_out: bounds_dev.range(0, bounds_bytes).unwrap(),
            state: state_dev.range(0, STATE_BYTES).unwrap(),
            cand_ids: cand_ids_dev.range(guard, cand_bytes).unwrap(),
            cand_count: cand_count_dev.range(0, 4).unwrap(),
            vocab,
            hidden,
            max_candidates,
        },
    )
    .expect("overflow launch");
    stream.synchronize().expect("sync");

    let count = decode_u32s(&testkit::read_bytes(&ctx, &cand_count_dev, 4))[0];
    assert_eq!(
        count as usize, vocab,
        "cand_count must report full surviving count"
    );

    let guarded = testkit::read_bytes(&ctx, &cand_ids_dev, guarded_len);
    assert!(
        guarded[..guard].iter().all(|&b| b == 0xcd),
        "leading sentinel overwritten"
    );
    assert!(
        guarded[guard + cand_bytes..].iter().all(|&b| b == 0xcd),
        "trailing sentinel overwritten (OOB write!)"
    );

    let stored = decode_u32s(&guarded[guard..guard + cand_bytes]);
    let unique: HashSet<u32> = stored.iter().copied().collect();
    assert_eq!(unique.len(), max_candidates);
    assert!(unique.iter().all(|&id| (id as usize) < vocab));
}

#[test]
fn cert_head_screen_flags_non_finite_input_and_preserves_all_rows() {
    if !testkit::device_present("cert_head_screen non-finite input") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    let vocab = 32;
    let hidden = 16;
    let mut rng = testkit::Rng::new(0x1234_5678);
    let weights: Vec<f32> = (0..vocab * hidden).map(|_| signed_f32(&mut rng)).collect();
    let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, hidden).expect("screen");

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = vec![0.5f32; hidden];
        x[7] = bad_val;
        let gpu = run_gpu_screen(&ctx, &stream, &screen, &x, vocab);
        assert!(
            gpu.state.non_finite,
            "expected non_finite flag for input {bad_val}"
        );
        assert_eq!(
            gpu.cand_count as usize, vocab,
            "non-finite input must fail closed by retaining all rows"
        );
    }
}
