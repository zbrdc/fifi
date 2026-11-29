//! GELU-tanh outputs frozen independently before the candidate implementation.
use super::*;
use crate::kernels::cuda::{CudaContext, testkit};

const CASE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/gemma4/kernels/gelu-tanh-gate-up.bin"
));

#[test]
fn matches_the_frozen_reference() {
    if !testkit::device_present("gelu_ffn frozen fixture") {
        return;
    }
    const VALUES: usize = 11;
    assert_eq!(CASE.len(), VALUES * 16);
    let gate = testkit::floats(&CASE[..VALUES * 4]);
    let up = testkit::floats(&CASE[VALUES * 4..VALUES * 8]);
    let input: Vec<f32> = gate.iter().copied().cycle().take(32).collect();
    let multiplier: Vec<f32> = up.iter().copied().cycle().take(32).collect();
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let g = testkit::upload_f32(&ctx, &input);
    let u = testkit::upload_f32(&ctx, &multiplier);
    let out = testkit::upload_filled(&ctx, 0xff, 128);
    ctx.gelu_ffn(
        &stream,
        GeluFfnCall {
            out: out.range(0, 128).expect("out"),
            gate: g.range(0, 128).expect("gate"),
            up: u.range(0, 128).expect("up"),
            m: 1,
            n: 32,
        },
    )
    .expect("GELU");
    stream.synchronize().expect("completion");
    let actual = testkit::floats(&testkit::read_bytes(&ctx, &out, 128));
    let expected = CASE[VALUES * 8..].as_chunks::<8>().0;
    for (index, value) in actual.iter().enumerate() {
        let reference = f64::from_le_bytes(expected[index % VALUES]);
        assert!(
            (f64::from(*value) - reference).abs() <= 2e-6 + 2e-5 * reference.abs(),
            "element={index}: {value} versus {reference}"
        );
    }
}

#[test]
fn refuses_a_width_that_is_not_a_multiple_of_32() {
    if !testkit::device_present("gelu_ffn width refusal") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let gate_dev = testkit::upload_f32(&ctx, &[0.0f32; 33]);
    let up_dev = testkit::upload_f32(&ctx, &[0.0f32; 33]);
    let out_dev = testkit::upload_filled(&ctx, 0xff, 33 * 4);
    let err = ctx
        .gelu_ffn(
            &stream,
            GeluFfnCall {
                out: out_dev.range(0, 33 * 4).expect("out"),
                gate: gate_dev.range(0, 33 * 4).expect("gate"),
                up: up_dev.range(0, 33 * 4).expect("up"),
                m: 1,
                n: 33,
            },
        )
        .expect_err("width refused");
    assert!(matches!(err, crate::EngError::BadRequest(_)), "{err:?}");
}

#[test]
fn gelu_ffn_q8_matches_unfused_gelu_plus_quantize_bit_exact() {
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

    if !testkit::device_present("gelu_ffn_q8 bit-exact") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = testkit::Rng::new(0x6e10_f05e);

    for (m, n, label) in [
        (1usize, 10_240usize, "bolt ffn decode m=1 n=10240"),
        (8, 10_240, "bolt ffn window m=8 n=10240"),
        (1, 256, "bolt ple decode m=1 n=256 (padded to 512)"),
        (8, 256, "bolt ple window m=8 n=256 (padded to 512)"),
    ] {
        let total = m * n;
        let gate_host: Vec<f32> = (0..total).map(|_| (rng.normal() as f32) * 2.0).collect();
        let up_host: Vec<f32> = (0..total).map(|_| (rng.normal() as f32) * 1.5).collect();
        let g_dev = testkit::upload_f32(&ctx, &gate_host);
        let u_dev = testkit::upload_f32(&ctx, &up_host);
        let f32_bytes = total * 4;
        let q8_bytes = q8_1_bytes(n, m).expect("q8 bytes");
        let mid_dev = testkit::upload_filled(&ctx, 0xA5, f32_bytes);
        let q8_ref = testkit::upload_filled(&ctx, 0xA5, q8_bytes + 64);
        let q8_got = testkit::upload_filled(&ctx, 0xA5, q8_bytes + 64);

        ctx.gelu_ffn(
            &stream,
            GeluFfnCall {
                out: mid_dev.range(0, f32_bytes).expect("mid"),
                gate: g_dev.range(0, f32_bytes).expect("g"),
                up: u_dev.range(0, f32_bytes).expect("u"),
                m,
                n,
            },
        )
        .expect("gelu_ffn");
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: mid_dev.range(0, f32_bytes).expect("mid"),
                y: q8_ref.range(0, q8_bytes).expect("q8_ref"),
                k: n,
                ncols: m,
            },
        )
        .expect("quantize_q8_1");

        ctx.gelu_ffn_q8(
            &stream,
            GeluFfnCall {
                out: q8_got.range(0, q8_bytes).expect("q8_got"),
                gate: g_dev.range(0, f32_bytes).expect("g"),
                up: u_dev.range(0, f32_bytes).expect("u"),
                m,
                n,
            },
        )
        .expect("gelu_ffn_q8");

        stream.synchronize().expect("sync");
        let ref_all = testkit::read_bytes(&ctx, &q8_ref, q8_bytes + 64);
        let got_all = testkit::read_bytes(&ctx, &q8_got, q8_bytes + 64);
        assert!(
            got_all[q8_bytes..].iter().all(|&b| b == 0xA5),
            "{label}: gelu_ffn_q8 wrote past its range"
        );
        assert_eq!(
            &got_all[..q8_bytes],
            &ref_all[..q8_bytes],
            "{label}: fused gelu_ffn_q8 must match gelu_ffn + quantize_q8_1 bit-exact"
        );
    }
}
