//! Validation and device bit-exact parity tests for the packed logit bitmask kernel.

use super::*;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, testkit};
use crate::tokenizer::lazy_grammar::LogitBitmask;

fn upload_u32(ctx: &CudaContext, words: &[u32]) -> DeviceBuffer {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    testkit::upload_bytes(ctx, &bytes)
}

fn refusal(result: Result<(), EngError>) -> String {
    match result.expect_err("expected BadRequest refusal") {
        EngError::BadRequest(msg) => msg,
        other => panic!("expected BadRequest, got {other:?}"),
    }
}

fn random_logits(rng: &mut testkit::Rng, rows: usize, vocab: usize) -> Vec<f32> {
    let total = rows * vocab;
    let mut values: Vec<f32> = (0..total).map(|_| rng.normal() as f32).collect();
    // Inject special IEEE-754 bit patterns so allowed slots prove bit-exact passthrough
    // and disallowed slots prove unconditional replacement with -inf.
    let specials = [
        0.0_f32,
        -0.0_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_1234), // quiet NaN with payload
        f32::from_bits(0x0000_0007), // positive subnormal
        f32::from_bits(0x8000_0005), // negative subnormal
    ];
    for (idx, &special) in specials.iter().enumerate() {
        if idx < values.len() {
            values[idx] = special;
        }
        let tail = values.len().saturating_sub(1 + idx);
        if tail < values.len() && tail >= specials.len() {
            values[tail] = special;
        }
    }
    values
}

fn build_row_masks(
    pattern: usize,
    rows: usize,
    vocab: usize,
    rng: &mut testkit::Rng,
) -> Vec<LogitBitmask> {
    (0..rows)
        .map(|row| match pattern {
            0 => LogitBitmask::all_allowed(vocab),
            1 => LogitBitmask::empty(vocab),
            2 => {
                let choices = [0usize, 31.min(vocab - 1), 32.min(vocab - 1), vocab - 1];
                let token = choices[row % choices.len()] as u32;
                LogitBitmask::single(vocab, token)
            }
            3 => {
                let mut mask = LogitBitmask::empty(vocab);
                for col in 0..vocab {
                    if (col + row).is_multiple_of(2) {
                        mask.set(col as u32, true);
                    }
                }
                mask
            }
            _ => {
                let mut mask = LogitBitmask::empty(vocab);
                for col in 0..vocab {
                    if (rng.next_u64() & 1) != 0 {
                        mask.set(col as u32, true);
                    }
                }
                mask
            }
        })
        .collect()
}

#[test]
fn plan_geometry_computes_exact_word_and_byte_counts() {
    for &(rows, vocab, want_words) in &[
        (1, 1, 1),
        (1, 31, 1),
        (1, 32, 1),
        (1, 33, 2),
        (1, 127, 4),
        (1, 4099, 129),
        (5, 1, 1),
        (5, 33, 2),
        (5, 4099, 129),
    ] {
        let geom = plan_geometry(rows, vocab).expect("valid geometry");
        assert_eq!(geom.mask_words, want_words);
        assert_eq!(geom.logits_bytes, rows * vocab * 4);
        assert_eq!(geom.mask_bytes, rows * want_words * 4);
    }
}

#[test]
fn plan_geometry_rejects_zero_dims_and_overflow() {
    let msg = refusal(plan_geometry(0, 32).map(|_| ()));
    assert!(msg.contains("rows >= 1"), "{msg}");

    let msg = refusal(plan_geometry(1, 0).map(|_| ()));
    assert!(msg.contains("vocab >= 1"), "{msg}");

    let msg = refusal(plan_geometry(usize::MAX, 2).map(|_| ()));
    assert!(msg.contains("overflows"), "{msg}");

    let msg = refusal(plan_geometry(1, usize::MAX / 2).map(|_| ()));
    assert!(msg.contains("overflows"), "{msg}");
}

#[test]
fn refuses_bad_dimensions_sizes_alignment_and_overlap_before_launch() {
    if !testkit::device_present("logit_mask wrapper refusals") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let initial_logits = [1.5_f32; 64];
    let logits_dev = testkit::upload_f32(&ctx, &initial_logits);
    let mask_dev = upload_u32(&ctx, &[0u32; 8]);
    let shared_dev = testkit::upload_f32(&ctx, &[2.25_f32; 64]);

    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: logits_dev.range(0, 64 * 4).unwrap(),
            bitmask: mask_dev.range(0, 8 * 4).unwrap(),
            rows: 0,
            vocab: 32,
        },
    ));
    assert!(msg.contains("rows >= 1"), "{msg}");

    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: logits_dev.range(0, 64 * 4).unwrap(),
            bitmask: mask_dev.range(0, 8 * 4).unwrap(),
            rows: 1,
            vocab: 0,
        },
    ));
    assert!(msg.contains("vocab >= 1"), "{msg}");

    // Undersized logits buffer.
    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: logits_dev.range(0, 31 * 4).unwrap(),
            bitmask: mask_dev.range(0, 4).unwrap(),
            rows: 1,
            vocab: 32,
        },
    ));
    assert!(msg.contains("needs 128"), "{msg}");

    // Undersized bitmask buffer (vocab=33 requires 2 words = 8 bytes).
    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: logits_dev.range(0, 33 * 4).unwrap(),
            bitmask: mask_dev.range(0, 4).unwrap(),
            rows: 1,
            vocab: 33,
        },
    ));
    assert!(msg.contains("needs 8"), "{msg}");

    // Misaligned logits range.
    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: logits_dev.range(2, 32 * 4).unwrap(),
            bitmask: mask_dev.range(0, 4).unwrap(),
            rows: 1,
            vocab: 32,
        },
    ));
    assert!(msg.contains("not a multiple of 4"), "{msg}");

    // Misaligned bitmask range.
    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: logits_dev.range(0, 32 * 4).unwrap(),
            bitmask: mask_dev.range(2, 4).unwrap(),
            rows: 1,
            vocab: 32,
        },
    ));
    assert!(msg.contains("not a multiple of 4"), "{msg}");

    // Overlapping logits and bitmask inside one allocation.
    let msg = refusal(ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: shared_dev.range(0, 32 * 4).unwrap(),
            bitmask: shared_dev.range(124, 4).unwrap(),
            rows: 1,
            vocab: 32,
        },
    ));
    assert!(msg.contains("overlap"), "{msg}");

    // None of the refused calls touched device memory.
    stream.synchronize().expect("sync");
    assert_eq!(
        testkit::floats(&testkit::read_bytes(&ctx, &logits_dev, 64 * 4)),
        initial_logits
    );
    assert_eq!(
        testkit::floats(&testkit::read_bytes(&ctx, &shared_dev, 64 * 4)),
        [2.25_f32; 64]
    );

    // Adjacent non-overlapping subranges in the same allocation succeed.
    shared_dev
        .write_at(&stream, 128, &0x0000_0001_u32.to_le_bytes())
        .unwrap();
    ctx.logit_mask(
        &stream,
        LogitMaskCall {
            logits: shared_dev.range(0, 32 * 4).unwrap(),
            bitmask: shared_dev.range(128, 4).unwrap(),
            rows: 1,
            vocab: 32,
        },
    )
    .expect("adjacent non-overlapping ranges");
    stream.synchronize().expect("sync");
    let after = testkit::floats(&testkit::read_bytes(&ctx, &shared_dev, 32 * 4));
    assert_eq!(after[0].to_bits(), 2.25_f32.to_bits());
    for (col, &val) in after.iter().enumerate().skip(1) {
        assert_eq!(
            val.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            "adjacent col {col}"
        );
    }
}

#[test]
fn matches_host_logit_bitmask_bit_for_bit_across_shapes_and_patterns() {
    if !testkit::device_present("logit_mask host parity") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = testkit::Rng::new(0x4c4f_4749_545f_4d53);

    const SENTINEL_COUNT: usize = 7;
    let sentinels: Vec<f32> = (0..SENTINEL_COUNT)
        .map(|i| f32::from_bits(0x4123_4500_u32 + i as u32))
        .collect();

    for &rows in &[1usize, 5] {
        for &vocab in &[1usize, 31, 32, 33, 127, 4099] {
            let mask_words = LogitBitmask::word_count(vocab);
            for pattern in 0..5 {
                let mut host_logits = random_logits(&mut rng, rows, vocab);
                let mut uploaded_logits = host_logits.clone();
                uploaded_logits.extend_from_slice(&sentinels);

                let row_masks = build_row_masks(pattern, rows, vocab, &mut rng);
                let mut packed_words = Vec::with_capacity(rows * mask_words);
                for (row_idx, mask) in row_masks.iter().enumerate() {
                    let start = row_idx * vocab;
                    mask.apply_to_logits(&mut host_logits[start..start + vocab]);
                    let mut words = mask.as_words().to_vec();
                    // Pollute unused tail bits in the final word when vocab % 32 != 0 to confirm
                    // the kernel ignores padding bits and never writes past vocab.
                    let tail = vocab % 32;
                    if tail != 0
                        && let Some(last) = words.last_mut()
                    {
                        *last |= !((1u32 << tail) - 1);
                    }
                    packed_words.extend_from_slice(&words);
                }

                let logits_dev = testkit::upload_f32(&ctx, &uploaded_logits);
                let mask_dev = upload_u32(&ctx, &packed_words);
                ctx.logit_mask(
                    &stream,
                    LogitMaskCall {
                        logits: logits_dev.range(0, rows * vocab * 4).unwrap(),
                        bitmask: mask_dev.range(0, rows * mask_words * 4).unwrap(),
                        rows,
                        vocab,
                    },
                )
                .expect("logit_mask launch");
                stream.synchronize().expect("synchronize");

                let actual = testkit::floats(&testkit::read_bytes(
                    &ctx,
                    &logits_dev,
                    uploaded_logits.len() * 4,
                ));
                for (idx, (&got, &want)) in
                    actual[..rows * vocab].iter().zip(&host_logits).enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "rows={rows} vocab={vocab} pattern={pattern} idx={idx}: got {got:?} ({:#010x}) vs want {want:?} ({:#010x})",
                        got.to_bits(),
                        want.to_bits(),
                    );
                }
                for (s_idx, (&got, &want)) in
                    actual[rows * vocab..].iter().zip(&sentinels).enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "rows={rows} vocab={vocab} pattern={pattern} sentinel={s_idx} corrupted",
                    );
                }
            }
        }
    }
}
