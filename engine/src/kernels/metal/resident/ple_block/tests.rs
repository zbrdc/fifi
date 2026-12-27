//! Device tests on Metal for `ple_rows`, `ple_gate`, and `ple_conv`.

use half::f16;

use super::{PleConvCall, PleGateCall, PleRowsCall};
use crate::EngError;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats, sentinel};
use crate::weights::{GgufType, dequantize};

fn spread(rng: &mut Rng, scale: f32) -> f32 {
    (rng.normal() / 3.0) as f32 * scale
}

fn spread_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| spread(rng, scale)).collect()
}

fn close(got: f32, want: f32) -> bool {
    got.is_finite() && (got - want).abs() <= 2e-4 * want.abs().max(1.0)
}

fn make_iq4_raw(rng: &mut Rng, rows: usize, head_dim: usize) -> Vec<u8> {
    let mut raw = Vec::new();
    for _ in 0..rows * head_dim / 32 {
        let d = 0.05 + spread(rng, 0.02).abs();
        raw.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for _ in 0..16 {
            let low = (spread(rng, 7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let high = (spread(rng, 7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            raw.push(low | (high << 4));
        }
    }
    raw
}

fn zero_centered_rms_f64(x: &[f32], weight: &[f32], eps: f32) -> Vec<f64> {
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let denom = (sum_sq / x.len() as f64 + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&v, &w)| f64::from(v) * (1.0 + f64::from(w)) / denom)
        .collect()
}

struct GateInput<'a> {
    keys: &'a [f32],
    hyper: &'a [f32],
    value: &'a [f32],
    norm_key: &'a [f32],
    norm_query: &'a [f32],
    norm_conv: &'a [f32],
}

fn gate_ref(
    input: GateInput<'_>,
    branches: usize,
    hidden: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let width = branches * hidden;
    let mut gated = vec![0.0f32; width];
    let mut normed = vec![0.0f32; width];
    for b in 0..branches {
        let (lo, hi) = (b * hidden, (b + 1) * hidden);
        let kn = zero_centered_rms_f64(&input.keys[lo..hi], &input.norm_key[lo..hi], eps);
        let qn = zero_centered_rms_f64(&input.hyper[lo..hi], &input.norm_query[lo..hi], eps);
        let dot: f64 = kn.iter().zip(&qn).map(|(k, q)| k * q).sum();
        let d = dot / (hidden as f64).sqrt();
        let shaped = d.abs().max(1e-6).sqrt().copysign(d);
        let g = 1.0 / (1.0 + (-shaped).exp());
        let gated_f32: Vec<f32> = input
            .value
            .iter()
            .map(|&v| (g * f64::from(v)) as f32)
            .collect();
        gated[lo..hi].copy_from_slice(&gated_f32);
        let normed_f64 = zero_centered_rms_f64(&gated_f32, &input.norm_conv[lo..hi], eps);
        for (dst, val) in normed[lo..hi].iter_mut().zip(normed_f64) {
            *dst = val as f32;
        }
    }
    (gated, normed)
}

#[test]
fn the_rows_decode_like_the_host_dequantizer() {
    let rig = Rig::new();
    let mut rng = Rng::new(7);
    for (rows, head_dim, scale) in [(5usize, 160usize, 0.5f32), (3usize, 512usize, -0.375f32)] {
        let raw = make_iq4_raw(&mut rng, rows, head_dim);
        let want: Vec<f32> = dequantize(GgufType::Iq4Nl, &raw)
            .expect("host decode")
            .into_iter()
            .map(|v| v * scale)
            .collect();
        let raw_buf = Padded::new(&rig.ctx, &raw, 0);
        let out_buf = Padded::new(&rig.ctx, &sentinel(rows * head_dim * 4), 0);
        rig.ctx
            .ple_rows(PleRowsCall {
                out: out_buf.all(),
                raw: raw_buf.all(),
                scale,
                rows,
                head_dim,
            })
            .expect("ple_rows");
        assert_eq!(raw_buf.read("raw"), raw);
        let got = floats(&out_buf.read("out"));
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                close(g, w),
                "rows={rows} head_dim={head_dim} value {i}: got {g} want {w}"
            );
        }
    }
}

#[test]
fn the_gate_follows_the_host_step_including_multi_element_hidden() {
    let rig = Rig::new();
    let mut rng = Rng::new(11);
    let eps = 1e-6f32;
    let cases = [
        (4usize, 512usize, false, false),
        (4usize, 300usize, false, false),
        (2usize, 256usize, true, false),
        (2usize, 256usize, false, true),
    ];
    for (branches, hidden, extreme_neg, zero_dot) in cases {
        let width = branches * hidden;
        let mut keys = spread_vec(&mut rng, width, 2.0);
        let mut hyper = spread_vec(&mut rng, width, 3.0);
        let value = spread_vec(&mut rng, hidden, 1.5);
        let nk = spread_vec(&mut rng, width, 0.3);
        let nq = spread_vec(&mut rng, width, 0.3);
        let nc = spread_vec(&mut rng, width, 0.3);
        if extreme_neg {
            keys.fill(10.0);
            hyper.fill(-10.0);
        } else if zero_dot {
            keys.fill(0.0);
        }
        let (want_gated, want_normed) = gate_ref(
            GateInput {
                keys: &keys,
                hyper: &hyper,
                value: &value,
                norm_key: &nk,
                norm_query: &nq,
                norm_conv: &nc,
            },
            branches,
            hidden,
            eps,
        );
        let keys_b = Padded::new(&rig.ctx, &f32_bytes(&keys), 0);
        let hyper_b = Padded::new(&rig.ctx, &f32_bytes(&hyper), 0);
        let value_b = Padded::new(&rig.ctx, &f32_bytes(&value), 0);
        let nk_b = Padded::new(&rig.ctx, &f32_bytes(&nk), 0);
        let nq_b = Padded::new(&rig.ctx, &f32_bytes(&nq), 0);
        let nc_b = Padded::new(&rig.ctx, &f32_bytes(&nc), 0);
        let gated_b = Padded::new(&rig.ctx, &sentinel(width * 4), 0);
        let normed_b = Padded::new(&rig.ctx, &sentinel(width * 4), 0);
        rig.ctx
            .ple_gate(PleGateCall {
                keys: keys_b.all(),
                hyper: hyper_b.all(),
                value: value_b.all(),
                norm_key: nk_b.all(),
                norm_query: nq_b.all(),
                norm_conv: nc_b.all(),
                gated: gated_b.all(),
                normed: normed_b.all(),
                eps,
                branches,
                hidden,
            })
            .expect("ple_gate");
        assert_eq!(keys_b.read("keys"), f32_bytes(&keys));
        assert_eq!(hyper_b.read("hyper"), f32_bytes(&hyper));
        let got_gated = floats(&gated_b.read("gated"));
        let got_normed = floats(&normed_b.read("normed"));
        for i in 0..width {
            assert!(
                close(got_gated[i], want_gated[i]),
                "branches={branches} hidden={hidden} neg={extreme_neg} zero={zero_dot} gated {i}: {} vs {}",
                got_gated[i],
                want_gated[i]
            );
            assert!(
                close(got_normed[i], want_normed[i]),
                "branches={branches} hidden={hidden} neg={extreme_neg} zero={zero_dot} normed {i}: {} vs {}",
                got_normed[i],
                want_normed[i]
            );
        }
    }
}

#[test]
fn the_convolution_and_its_ring_follow_the_host_over_four_tokens() {
    let rig = Rig::new();
    let mut rng = Rng::new(23);
    let (width, conv_kernel, ngram) = (300usize, 4usize, 3usize);
    let taps = conv_kernel - 1;
    let stride = taps * ngram;
    let conv = spread_vec(&mut rng, width * conv_kernel, 0.7);
    let mut ring_host = spread_vec(&mut rng, width * stride, 1.0);
    let conv_b = Padded::new(&rig.ctx, &f32_bytes(&conv), 0);
    let ring_b = Padded::new(&rig.ctx, &f32_bytes(&ring_host), 0);
    let out_b = Padded::new(&rig.ctx, &sentinel(width * 4), 0);
    for token in 0..4 {
        let gated = spread_vec(&mut rng, width, 1.0);
        let normed = spread_vec(&mut rng, width, 1.0);
        let mut want = vec![0.0f32; width];
        for c in 0..width {
            let kernel = &conv[c * conv_kernel..(c + 1) * conv_kernel];
            let slot = &mut ring_host[c * stride..(c + 1) * stride];
            let mut acc = f64::from(kernel[taps]) * f64::from(normed[c]);
            for (k, &w) in kernel[..taps].iter().enumerate() {
                acc += f64::from(w) * f64::from(slot[k * ngram]);
            }
            let sigmoid = 1.0 / (1.0 + (-acc).exp());
            want[c] = (f64::from(gated[c]) + acc * sigmoid) as f32;
            slot.copy_within(1..stride, 0);
            slot[stride - 1] = normed[c];
        }
        let gated_b = Padded::new(&rig.ctx, &f32_bytes(&gated), 0);
        let normed_b = Padded::new(&rig.ctx, &f32_bytes(&normed), 0);
        rig.ctx
            .ple_conv(PleConvCall {
                gated: gated_b.all(),
                normed: normed_b.all(),
                conv: conv_b.all(),
                ring: ring_b.all(),
                out: out_b.all(),
                width,
                conv_kernel,
                ngram,
            })
            .expect("ple_conv");
        let got_out = floats(&out_b.read("out"));
        let got_ring = floats(&ring_b.read("ring"));
        for c in 0..width {
            assert!(
                close(got_out[c], want[c]),
                "token {token} out {c}: got {} want {}",
                got_out[c],
                want[c]
            );
        }
        for i in 0..ring_host.len() {
            assert!(
                close(got_ring[i], ring_host[i]),
                "token {token} ring {i}: got {} want {}",
                got_ring[i],
                ring_host[i]
            );
        }
    }
}

#[test]
fn refuses_invalid_ple_arguments_without_latching_terminal() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let buf = Padded::new(ctx, &sentinel(4096), 0);
    let out = Padded::new(ctx, &sentinel(4096), 0);

    let expect_bad = |res: Result<(), EngError>, label: &str| {
        assert!(
            matches!(res, Err(EngError::BadRequest(_))),
            "{label}: expected BadRequest, got {res:?}"
        );
    };

    expect_bad(
        ctx.ple_rows(PleRowsCall {
            out: out.range(0, 128),
            raw: buf.range(0, 18),
            scale: 1.0,
            rows: 1,
            head_dim: 48,
        }),
        "bad head_dim",
    );
    expect_bad(
        ctx.ple_rows(PleRowsCall {
            out: out.range(0, 128),
            raw: buf.range(0, 18),
            scale: f32::NAN,
            rows: 1,
            head_dim: 32,
        }),
        "nan scale",
    );
    expect_bad(
        ctx.ple_rows(PleRowsCall {
            out: out.range(0, 128),
            raw: out.range(0, 18),
            scale: 1.0,
            rows: 1,
            head_dim: 32,
        }),
        "rows overlap",
    );

    expect_bad(
        ctx.ple_gate(PleGateCall {
            keys: buf.range(0, 128),
            hyper: buf.range(0, 128),
            value: buf.range(0, 128),
            norm_key: buf.range(0, 128),
            norm_query: buf.range(0, 128),
            norm_conv: buf.range(0, 128),
            gated: out.range(0, 128),
            normed: out.range(128, 128),
            eps: 1e-6,
            branches: 0,
            hidden: 32,
        }),
        "bad branches",
    );
    expect_bad(
        ctx.ple_gate(PleGateCall {
            keys: buf.range(0, 128),
            hyper: buf.range(0, 128),
            value: buf.range(0, 128),
            norm_key: buf.range(0, 128),
            norm_query: buf.range(0, 128),
            norm_conv: buf.range(0, 128),
            gated: out.range(0, 128),
            normed: out.range(128, 128),
            eps: -1e-6,
            branches: 1,
            hidden: 32,
        }),
        "negative eps",
    );
    expect_bad(
        ctx.ple_gate(PleGateCall {
            keys: buf.range(0, 128),
            hyper: buf.range(0, 128),
            value: buf.range(0, 128),
            norm_key: buf.range(0, 128),
            norm_query: buf.range(0, 128),
            norm_conv: buf.range(0, 128),
            gated: out.range(0, 128),
            normed: out.range(0, 128),
            eps: 1e-6,
            branches: 1,
            hidden: 32,
        }),
        "gated overlaps normed",
    );
    expect_bad(
        ctx.ple_gate(PleGateCall {
            keys: buf.range(0, 128),
            hyper: buf.range(0, 128),
            value: buf.range(0, 128),
            norm_key: buf.range(0, 128),
            norm_query: buf.range(0, 128),
            norm_conv: buf.range(0, 128),
            gated: buf.range(0, 128),
            normed: out.range(0, 128),
            eps: 1e-6,
            branches: 1,
            hidden: 32,
        }),
        "gated overlaps keys",
    );

    expect_bad(
        ctx.ple_conv(PleConvCall {
            gated: buf.range(0, 128),
            normed: buf.range(128, 128),
            conv: buf.range(256, 256),
            ring: buf.range(512, 128),
            out: out.range(0, 128),
            width: 32,
            conv_kernel: 1,
            ngram: 1,
        }),
        "bad conv_kernel",
    );
    expect_bad(
        ctx.ple_conv(PleConvCall {
            gated: buf.range(0, 128),
            normed: buf.range(128, 128),
            conv: buf.range(256, 256),
            ring: out.range(0, 128),
            out: out.range(0, 128),
            width: 32,
            conv_kernel: 2,
            ngram: 1,
        }),
        "ring overlaps out",
    );

    assert_eq!(out.read("out untouched"), sentinel(4096));

    // Confirm TERMINAL stayed clear by running a valid ple_rows call afterwards.
    let mut rng = Rng::new(99);
    let raw = make_iq4_raw(&mut rng, 1, 32);
    let raw_ok = Padded::new(ctx, &raw, 0);
    let out_ok = Padded::new(ctx, &sentinel(128), 0);
    ctx.ple_rows(PleRowsCall {
        out: out_ok.all(),
        raw: raw_ok.all(),
        scale: 1.0,
        rows: 1,
        head_dim: 32,
    })
    .expect("valid call after refusals must succeed");
}
