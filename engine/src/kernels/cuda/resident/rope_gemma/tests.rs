//! Split-half rotations checked against independent frozen F64 outputs.
use super::*;
use crate::kernels::cuda::{CudaContext, testkit};

#[test]
fn rope_head_dim_modes_are_admitted_and_refused() {
    // 256 local and 512 global are admitted; mismatched pairs are refused before
    // any native call. RoPE shares the head-shape guard with attention.
    for (q, kv, dim, global) in [(32, 16, 256, false), (32, 4, 512, true)] {
        assert!(super::super::attn_decode_gemma::admit_gemma_heads(q, kv).is_ok());
        assert!(admit_rope_head_dim(dim, global).is_ok());
    }
    assert!(matches!(
        super::super::attn_decode_gemma::admit_gemma_heads(32, 8),
        Err(crate::EngError::BadRequest(_))
    ));
    assert!(admit_rope_head_dim(256, false).is_ok());
    assert!(admit_rope_head_dim(512, true).is_ok());
    for (dim, global) in [
        (256, true),
        (512, false),
        (128, false),
        (128, true),
        (0, false),
    ] {
        let error = admit_rope_head_dim(dim, global).expect_err("mismatched pair must be refused");
        assert!(
            matches!(error, crate::EngError::BadRequest(_)),
            "({dim},{global}): {error:?}"
        );
    }
}

const LOCAL: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/gemma4/kernels/rope-local-8191.bin"
));
const GLOBAL: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/gemma4/kernels/rope-global-zero-8191.bin"
));

#[test]
fn matches_the_frozen_reference_at_position_8191() {
    if !testkit::device_present("rope_gemma frozen fixtures") {
        return;
    }
    for (fixture, dim, global, kv_heads) in
        [(LOCAL, 256usize, false, 8usize), (GLOBAL, 512, true, 1)]
    {
        assert_eq!(fixture.len(), dim * 12);
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let single = &fixture[..dim * 4];
        let q = testkit::upload_bytes(&ctx, &single.repeat(16));
        let k = testkit::upload_bytes(&ctx, &single.repeat(kv_heads));
        let position = testkit::upload_bytes(&ctx, &8191i32.to_le_bytes());
        ctx.rope_gemma(
            &stream,
            RopeGemmaCall {
                q: q.range(0, dim * 16 * 4).expect("q"),
                k: k.range(0, dim * kv_heads * 4).expect("k"),
                pos: position.range(0, 4).expect("position"),
                factors: None,
                rows_q: 1,
                rows_k: 1,
                n_q_head: 16,
                n_kv_head: kv_heads,
                head_dim: dim,
                global_mode: global,
            },
        )
        .expect("rotation");
        stream.synchronize().expect("completion");
        let expected = fixture[dim * 4..].as_chunks::<8>().0;
        for (name, buffer, heads) in [("q", &q, 16), ("k", &k, kv_heads)] {
            let actual = testkit::floats(&testkit::read_bytes(&ctx, buffer, dim * heads * 4));
            for (index, value) in actual.iter().enumerate() {
                let reference = f64::from_le_bytes(expected[index % dim]);
                assert!(
                    (f64::from(*value) - reference).abs() <= 2e-6 + 2e-5 * reference.abs(),
                    "{name} dim={dim} element={index}: {value} versus {reference}"
                );
            }
        }
    }
}

#[test]
fn thirty_one_b_rotates_every_q_and_k_head() {
    if !testkit::device_present("rope_gemma 31B head coverage") {
        return;
    }
    for (fixture, dim, global, kv_heads) in
        [(LOCAL, 256usize, false, 16usize), (GLOBAL, 512, true, 4)]
    {
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let single = &fixture[..dim * 4];
        let q = testkit::upload_bytes(&ctx, &single.repeat(32));
        let k = testkit::upload_bytes(&ctx, &single.repeat(kv_heads));
        let pos = testkit::upload_bytes(&ctx, &8191i32.to_le_bytes());
        ctx.rope_gemma(
            &stream,
            RopeGemmaCall {
                q: q.range(0, q.bytes()).expect("q"),
                k: k.range(0, k.bytes()).expect("k"),
                pos: pos.range(0, 4).expect("pos"),
                factors: None,
                rows_q: 1,
                rows_k: 1,
                n_q_head: 32,
                n_kv_head: kv_heads,
                head_dim: dim,
                global_mode: global,
            },
        )
        .expect("rotation");
        stream.synchronize().expect("completion");
        let expected = fixture[dim * 4..].as_chunks::<8>().0;
        for (name, buffer, heads) in [("q", &q, 32), ("k", &k, kv_heads)] {
            let actual = testkit::floats(&testkit::read_bytes(&ctx, buffer, dim * heads * 4));
            for (index, value) in actual.iter().enumerate() {
                let reference = f64::from_le_bytes(expected[index % dim]);
                assert!(
                    (f64::from(*value) - reference).abs() <= 2e-6 + 2e-5 * reference.abs(),
                    "{name} dim={dim} element={index}: {value} versus {reference}"
                );
            }
        }
    }
}

#[test]
fn refuses_a_head_dim_that_does_not_match_the_mode() {
    if !testkit::device_present("rope_gemma dim refusal") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let q_dev = testkit::upload_f32(&ctx, &[0.0f32; 16 * 256]);
    let k_dev = testkit::upload_f32(&ctx, &[0.0f32; 8 * 256]);
    let pos_dev = testkit::upload_bytes(&ctx, &0i32.to_le_bytes());
    let err = ctx
        .rope_gemma(
            &stream,
            RopeGemmaCall {
                q: q_dev.range(0, 16 * 256 * 4).expect("q"),
                k: k_dev.range(0, 8 * 256 * 4).expect("k"),
                pos: pos_dev.range(0, 4).expect("pos"),
                factors: None,
                rows_q: 1,
                rows_k: 1,
                n_q_head: 16,
                n_kv_head: 8,
                head_dim: 256,
                global_mode: true,
            },
        )
        .expect_err("mode mismatch refused");
    assert!(matches!(err, crate::EngError::BadRequest(_)), "{err:?}");
}

#[test]
fn batch_rows_use_consecutive_positions() {
    if !testkit::device_present("rope_gemma consecutive rows") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let rows = 8;
    for (fixture, dim, global, heads) in [(LOCAL, 256usize, false, 8usize), (GLOBAL, 512, true, 1)]
    {
        let input = &fixture[..dim * 4];
        let q = testkit::upload_bytes(&ctx, &input.repeat(16 * rows));
        let k = testkit::upload_bytes(&ctx, &input.repeat(heads * rows));
        let pos = testkit::upload_bytes(&ctx, &8184i32.to_le_bytes());
        ctx.rope_gemma(
            &stream,
            RopeGemmaCall {
                q: q.range(0, q.bytes()).expect("q"),
                k: k.range(0, k.bytes()).expect("k"),
                pos: pos.range(0, 4).expect("pos"),
                factors: None,
                rows_q: rows,
                rows_k: rows,
                n_q_head: 16,
                n_kv_head: heads,
                head_dim: dim,
                global_mode: global,
            },
        )
        .expect("batch rotation");
        stream.synchronize().expect("batch drain");
        let batch_q = testkit::read_bytes(&ctx, &q, q.bytes());
        let batch_k = testkit::read_bytes(&ctx, &k, k.bytes());
        for row in 0..rows {
            let single_q = testkit::upload_bytes(&ctx, &input.repeat(16));
            let single_k = testkit::upload_bytes(&ctx, &input.repeat(heads));
            let pos = testkit::upload_bytes(&ctx, &((8184 + row) as i32).to_le_bytes());
            ctx.rope_gemma(
                &stream,
                RopeGemmaCall {
                    q: single_q.range(0, single_q.bytes()).expect("q"),
                    k: single_k.range(0, single_k.bytes()).expect("k"),
                    pos: pos.range(0, 4).expect("pos"),
                    factors: None,
                    rows_q: 1,
                    rows_k: 1,
                    n_q_head: 16,
                    n_kv_head: heads,
                    head_dim: dim,
                    global_mode: global,
                },
            )
            .expect("single rotation");
            stream.synchronize().expect("single drain");
            for (batch, single) in [(&batch_q, &single_q), (&batch_k, &single_k)] {
                let bytes = single.bytes();
                assert_eq!(
                    &batch[row * bytes..(row + 1) * bytes],
                    testkit::read_bytes(&ctx, single, bytes),
                    "dim {dim} row {row}"
                );
            }
        }
    }
}

#[test]
fn factors_table_scales_and_zeros_above_threshold() {
    if !testkit::device_present("rope_gemma factors table") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let pos_val = 4096_i32;
    let pos = testkit::upload_bytes(&ctx, &pos_val.to_le_bytes());
    for (dim, global, base, q_heads, kv_heads) in [
        (256_usize, false, 1.0e4_f64, 16_usize, 8_usize),
        (512, true, 1.0e6, 16, 1),
    ] {
        let half = dim / 2;
        let input: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.03125).sin()).collect();
        let factors: Vec<f32> = (0..half)
            .map(|p| match p % 5 {
                0 => 1.0e30,
                1 => 1.0e29,
                _ => 1.0 + (p as f32) * 0.125,
            })
            .collect();
        let q = testkit::upload_f32(&ctx, &input.repeat(q_heads));
        let k = testkit::upload_f32(&ctx, &input.repeat(kv_heads));
        let fac = testkit::upload_f32(&ctx, &factors);
        ctx.rope_gemma(
            &stream,
            RopeGemmaCall {
                q: q.range(0, q.bytes()).expect("q"),
                k: k.range(0, k.bytes()).expect("k"),
                pos: pos.range(0, 4).expect("pos"),
                factors: Some(fac.range(0, fac.bytes()).expect("factors")),
                rows_q: 1,
                rows_k: 1,
                n_q_head: q_heads,
                n_kv_head: kv_heads,
                head_dim: dim,
                global_mode: global,
            },
        )
        .expect("rotation");
        stream.synchronize().expect("drain");
        let got_q = testkit::floats(&testkit::read_bytes(&ctx, &q, q_heads * dim * 4));
        let got_k = testkit::floats(&testkit::read_bytes(&ctx, &k, kv_heads * dim * 4));
        for pair in 0..half {
            let mut freq = if !global || pair < 64 {
                base.powf(-(2.0 * pair as f64) / dim as f64) as f32
            } else {
                0.0
            };
            if freq != 0.0 {
                freq = if factors[pair] >= 1.0e29 {
                    0.0
                } else {
                    freq / factors[pair]
                };
            }
            let (s, c) = (pos_val as f32 * freq).sin_cos();
            let (a, b) = (input[pair], input[pair + half]);
            let want0 = a * c - b * s;
            let want1 = a * s + b * c;
            for (name, got, heads) in [("q", &got_q, q_heads), ("k", &got_k, kv_heads)] {
                for h in [0_usize, heads - 1] {
                    let row = &got[h * dim..][..dim];
                    assert!(
                        (row[pair] - want0).abs() <= 2e-6,
                        "{name} h={h} dim={dim} pair={pair} lo: got={} want={want0}",
                        row[pair]
                    );
                    assert!(
                        (row[pair + half] - want1).abs() <= 2e-6,
                        "{name} h={h} dim={dim} pair={pair} hi: got={} want={want1}",
                        row[pair + half]
                    );
                }
            }
        }
    }
}

#[test]
#[ignore]
fn rope_gemma_microbenchmark() {
    if !testkit::device_present("rope_gemma_microbenchmark") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let pos = testkit::upload_bytes(&ctx, &8191i32.to_le_bytes());
    let rows = 64_usize;
    let iters = 200_usize;
    for (dim, global, kv_heads) in [(256_usize, false, 16_usize), (512, true, 4)] {
        let q = testkit::upload_f32(&ctx, &vec![0.5f32; rows * 32 * dim]);
        let k = testkit::upload_f32(&ctx, &vec![0.5f32; rows * kv_heads * dim]);
        for _ in 0..20 {
            ctx.rope_gemma(
                &stream,
                RopeGemmaCall {
                    q: q.range(0, q.bytes()).expect("q"),
                    k: k.range(0, k.bytes()).expect("k"),
                    pos: pos.range(0, 4).expect("pos"),
                    factors: None,
                    rows_q: rows,
                    rows_k: rows,
                    n_q_head: 32,
                    n_kv_head: kv_heads,
                    head_dim: dim,
                    global_mode: global,
                },
            )
            .expect("warmup");
        }
        stream.synchronize().expect("warmup drain");
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            ctx.rope_gemma(
                &stream,
                RopeGemmaCall {
                    q: q.range(0, q.bytes()).expect("q"),
                    k: k.range(0, k.bytes()).expect("k"),
                    pos: pos.range(0, 4).expect("pos"),
                    factors: None,
                    rows_q: rows,
                    rows_k: rows,
                    n_q_head: 32,
                    n_kv_head: kv_heads,
                    head_dim: dim,
                    global_mode: global,
                },
            )
            .expect("launch");
        }
        stream.synchronize().expect("drain");
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "rope_gemma dim={dim} global={global} rows={rows} q=32 kv={kv_heads}: {us:.2} us/launch"
        );
    }
}
