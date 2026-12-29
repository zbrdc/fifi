use super::super::super::{DeviceBuffer, MetalContext};
use super::{
    ClampedRelu2Call, GatedMulCall, HcBroadcastCall, HcMeanRowsCall, HcReadCall, HcStaticReadCall,
    LayerNormCall, RdaPackCall, RmsPlainCall, SigmoidBiasRouteCall, SituRowsCall, VecAddCall,
    WeightedSumRowsCall,
};
use crate::EngError;

fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload f32s")
}

fn read_f32s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let raw = buf.read(0, count * 4).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn read_i32s(buf: &DeviceBuffer, count: usize) -> Vec<i32> {
    let raw = buf.read(0, count * 4).expect("read i32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

fn router_radix_key(value: f32) -> i32 {
    let bits = value.to_bits();
    if (bits as i32) < 0 {
        (bits ^ 0x7fff_ffff) as i32
    } else {
        bits as i32
    }
}

fn sigmoid_f64(x: f32) -> f32 {
    (1.0f64 / (1.0f64 + (-f64::from(x)).exp())) as f32
}

fn cpu_sigmoid_bias_route(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    bias_on_logits: bool,
    routed_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let scores: Vec<f32> = logits.iter().map(|&v| sigmoid_f64(v)).collect();
    let mut ranking: Vec<(i32, usize)> = (0..logits.len())
        .map(|e| {
            let key = if bias_on_logits {
                logits[e] + bias[e]
            } else {
                scores[e] + bias[e]
            };
            let key = if key.is_nan() { f32::INFINITY } else { key };
            (router_radix_key(key), e)
        })
        .collect();
    ranking.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranking.truncate(top_k);
    let mass: f32 = ranking.iter().map(|&(_, e)| scores[e]).sum();
    let ids = ranking.iter().map(|&(_, e)| e as i32).collect();
    let weights = ranking
        .iter()
        .map(|&(_, e)| scores[e] / mass * routed_scale)
        .collect();
    (ids, weights)
}

#[test]
fn hc_static_read_rows_matches_cpu_with_and_without_norm() {
    let ctx = MetalContext::new().expect("Metal context");
    let rows = 3usize;
    let hyper = 4usize;
    let eps = 1e-5f32;
    let read_w = [0.25f32, -0.5, 0.75, 0.5];
    let read_buf = upload_f32s(&ctx, &read_w);

    for &dim in &[131usize, 512] {
        let streams: Vec<f32> = (0..rows * hyper * dim)
            .map(|i| (((i * 29 + 7) % 37) as f32 - 18.0) * 0.0625)
            .collect();
        let norm_w: Vec<f32> = (0..dim)
            .map(|d| 0.5 + ((d * 13 + 5) % 19) as f32 * 0.05)
            .collect();
        let streams_buf = upload_f32s(&ctx, &streams);
        let norm_buf = upload_f32s(&ctx, &norm_w);

        for use_norm in [false, true] {
            let out_buf = upload_f32s(&ctx, &vec![-77.0f32; rows * dim]);
            ctx.hc_static_read_rows(HcStaticReadCall {
                rows,
                hyper,
                dim,
                eps,
                streams: streams_buf.range(0, streams_buf.bytes()).unwrap(),
                read_w: read_buf.range(0, read_buf.bytes()).unwrap(),
                norm_w: use_norm.then(|| norm_buf.range(0, norm_buf.bytes()).unwrap()),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            })
            .expect("hc_static_read_rows");
            let got = read_f32s(&out_buf, rows * dim);
            for r in 0..rows {
                let base = r * hyper * dim;
                let mut mixed = vec![0.0f64; dim];
                for (d, m) in mixed.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for (s, &rw) in read_w.iter().enumerate() {
                        acc += f64::from(rw) * f64::from(streams[base + s * dim + d]);
                    }
                    *m = acc;
                }
                let inv = if use_norm {
                    let sq: f64 = mixed.iter().map(|v| v * v).sum();
                    1.0 / (sq / dim as f64 + f64::from(eps)).sqrt()
                } else {
                    1.0
                };
                for (d, &m) in mixed.iter().enumerate() {
                    let want = if use_norm {
                        m * inv * f64::from(norm_w[d])
                    } else {
                        m
                    };
                    let actual = f64::from(got[r * dim + d]);
                    let tol = 1e-5 * want.abs().max(1.0);
                    assert!(
                        (actual - want).abs() <= tol,
                        "hc_static_read dim={dim} use_norm={use_norm} r={r} d={d}: got={actual} want={want}"
                    );
                }
            }
        }

        // Refusals: zero hyper, non-positive eps, overlap.
        let out_buf = upload_f32s(&ctx, &vec![-33.0f32; rows * dim]);
        let bad_hyper = ctx.hc_static_read_rows(HcStaticReadCall {
            rows,
            hyper: 0,
            dim,
            eps,
            streams: streams_buf.range(0, streams_buf.bytes()).unwrap(),
            read_w: read_buf.range(0, read_buf.bytes()).unwrap(),
            norm_w: None,
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        });
        assert!(matches!(bad_hyper, Err(EngError::BadRequest(_))));

        let bad_eps = ctx.hc_static_read_rows(HcStaticReadCall {
            rows,
            hyper,
            dim,
            eps: 0.0,
            streams: streams_buf.range(0, streams_buf.bytes()).unwrap(),
            read_w: read_buf.range(0, read_buf.bytes()).unwrap(),
            norm_w: None,
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        });
        assert!(matches!(bad_eps, Err(EngError::BadRequest(_))));

        let overlap = ctx.hc_static_read_rows(HcStaticReadCall {
            rows,
            hyper,
            dim,
            eps,
            streams: streams_buf.range(0, streams_buf.bytes()).unwrap(),
            read_w: read_buf.range(0, read_buf.bytes()).unwrap(),
            norm_w: None,
            out: streams_buf.range(0, rows * dim * 4).unwrap(),
        });
        assert!(matches!(overlap, Err(EngError::BadRequest(_))));
    }
}

#[test]
fn clamped_relu2_matches_cpu_clamped_unclamped_and_propagates_nan() {
    let ctx = MetalContext::new().expect("Metal context");
    let x = [
        -1.0e6f32,
        f32::NEG_INFINITY,
        -16.0,
        -2.5,
        -1.0e-2,
        -1.0e-4,
        -0.0,
        0.0,
        1.0e-4,
        1.0e-2,
        0.75,
        4.0,
        16.0,
        120.0,
        1.0e6,
        f32::INFINITY,
        f32::NAN,
    ];
    let x_buf = upload_f32s(&ctx, &x);

    for &clamp in &[16.0f32, 0.0, -1.0] {
        let out_buf = upload_f32s(&ctx, &[-99.0f32; 17]);
        ctx.clamped_relu2(ClampedRelu2Call {
            count: x.len(),
            clamp,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("clamped_relu2");
        let got = read_f32s(&out_buf, x.len());
        for (i, (&xv, &actual)) in x.iter().zip(&got).enumerate() {
            let v = if clamp > 0.0 {
                clamp * (xv / clamp).tanh()
            } else {
                xv
            };
            let want = if v > 0.0 || v.is_nan() { v * v } else { 0.0 };
            if want.is_nan() {
                assert!(
                    actual.is_nan(),
                    "clamp={clamp} i={i} expected NaN got {actual}"
                );
            } else if want.is_infinite() {
                assert!(
                    actual.is_infinite() && actual.is_sign_positive(),
                    "clamp={clamp} i={i} expected +inf got {actual}"
                );
            } else {
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (actual - want).abs() <= tol,
                    "clamp={clamp} i={i} x={xv}: got={actual} want={want}"
                );
            }
        }
    }

    // Refusals: zero count, NaN clamp, overlap.
    let out_buf = upload_f32s(&ctx, &[-11.0f32; 17]);
    assert!(matches!(
        ctx.clamped_relu2(ClampedRelu2Call {
            count: 0,
            clamp: 16.0,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.clamped_relu2(ClampedRelu2Call {
            count: x.len(),
            clamp: f32::NAN,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.clamped_relu2(ClampedRelu2Call {
            count: x.len(),
            clamp: 16.0,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            out: x_buf.range(0, x_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn sigmoid_bias_route_rows_matches_mistral_oracle_and_edge_cases() {
    let ctx = MetalContext::new().expect("Metal context");
    let rows = 4usize;
    let experts = 131usize;
    let top_k = 6usize;
    let routed_scale = 2.5f32;

    let logits: Vec<f32> = (0..rows * experts)
        .map(|i| (((i * 37 + 11) % 53) as f32 - 26.0) * 0.125)
        .collect();
    let bias: Vec<f32> = (0..experts)
        .map(|e| (((e * 17 + 3) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let logits_buf = upload_f32s(&ctx, &logits);
    let bias_buf = upload_f32s(&ctx, &bias);

    for bias_on_logits in [false, true] {
        let ids_buf = ctx.allocate(rows * top_k * 4).unwrap();
        let w_buf = upload_f32s(&ctx, &vec![-55.0f32; rows * top_k]);
        ctx.sigmoid_bias_route_rows(SigmoidBiasRouteCall {
            rows,
            experts,
            top_k,
            bias_on_logits,
            routed_scale,
            logits: logits_buf.range(0, logits_buf.bytes()).unwrap(),
            bias: bias_buf.range(0, bias_buf.bytes()).unwrap(),
            out_ids: ids_buf.range(0, ids_buf.bytes()).unwrap(),
            out_weights: w_buf.range(0, w_buf.bytes()).unwrap(),
        })
        .expect("sigmoid_bias_route_rows");
        let got_ids = read_i32s(&ids_buf, rows * top_k);
        let got_w = read_f32s(&w_buf, rows * top_k);
        for r in 0..rows {
            let (want_ids, want_w) = cpu_sigmoid_bias_route(
                &logits[r * experts..(r + 1) * experts],
                &bias,
                top_k,
                bias_on_logits,
                routed_scale,
            );
            assert_eq!(
                &got_ids[r * top_k..(r + 1) * top_k],
                &want_ids[..],
                "bias_on_logits={bias_on_logits} r={r}"
            );
            for k in 0..top_k {
                let g = got_w[r * top_k + k];
                let w = want_w[k];
                let tol = 1e-5 * w.abs().max(1.0);
                assert!(
                    (g - w).abs() <= tol,
                    "bias_on_logits={bias_on_logits} r={r} k={k}: got={g} want={w}"
                );
            }
        }
    }

    // Edge cases: row 0 tests +0.0 > -0.0 and lower-id tie break; row 1 tests NaN -> +inf with
    // lower-id tie break and NaN weight propagation; row 2 tests zero-mass NaN weights.
    let edge_logits = [
        -0.0f32,
        0.0,
        0.0,
        -5.0, // row 0: experts 1, 2 tie at +0.0 above -0.0 at 0
        f32::NAN,
        1.0,
        f32::NAN,
        0.5, // row 1: NaN at 0, 2 -> +inf (lower id wins)
        -1000.0,
        -1000.0,
        -1000.0,
        -1000.0, // row 2: zero sigmoid mass -> NaN weights
    ];
    // Use -0.0 bias for expert 0 so IEEE-754 (-0.0) + (-0.0) stays -0.0 (not +0.0).
    let edge_bias = [-0.0f32, 0.0, 0.0, 0.0];
    let el_buf = upload_f32s(&ctx, &edge_logits);
    let eb_buf = upload_f32s(&ctx, &edge_bias);
    let ei_buf = ctx.allocate(3 * 2 * 4).unwrap();
    let ew_buf = upload_f32s(&ctx, &[-77.0f32; 6]);
    ctx.sigmoid_bias_route_rows(SigmoidBiasRouteCall {
        rows: 3,
        experts: 4,
        top_k: 2,
        bias_on_logits: true,
        routed_scale: 1.0,
        logits: el_buf.range(0, el_buf.bytes()).unwrap(),
        bias: eb_buf.range(0, eb_buf.bytes()).unwrap(),
        out_ids: ei_buf.range(0, ei_buf.bytes()).unwrap(),
        out_weights: ew_buf.range(0, ew_buf.bytes()).unwrap(),
    })
    .expect("edge sigmoid_bias_route_rows");
    let e_ids = read_i32s(&ei_buf, 6);
    let e_w = read_f32s(&ew_buf, 6);
    assert_eq!(
        &e_ids[0..2],
        &[1, 2],
        "+0.0 must outrank -0.0 and tie lower"
    );
    assert_eq!(&e_ids[2..4], &[0, 2], "NaN maps to +inf with lower-id tie");
    assert!(
        e_w[2].is_nan() && e_w[3].is_nan(),
        "NaN mass must propagate NaN weights"
    );
    assert!(
        e_w[4].is_nan() && e_w[5].is_nan(),
        "zero mass must propagate NaN weights"
    );

    // Refusals: top_k > experts, non-finite scale, overlapping outputs.
    assert!(matches!(
        ctx.sigmoid_bias_route_rows(SigmoidBiasRouteCall {
            rows: 3,
            experts: 4,
            top_k: 5,
            bias_on_logits: false,
            routed_scale: 1.0,
            logits: el_buf.range(0, el_buf.bytes()).unwrap(),
            bias: eb_buf.range(0, eb_buf.bytes()).unwrap(),
            out_ids: ei_buf.range(0, ei_buf.bytes()).unwrap(),
            out_weights: ew_buf.range(0, ew_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.sigmoid_bias_route_rows(SigmoidBiasRouteCall {
            rows: 3,
            experts: 4,
            top_k: 2,
            bias_on_logits: false,
            routed_scale: f32::INFINITY,
            logits: el_buf.range(0, el_buf.bytes()).unwrap(),
            bias: eb_buf.range(0, eb_buf.bytes()).unwrap(),
            out_ids: ei_buf.range(0, ei_buf.bytes()).unwrap(),
            out_weights: ew_buf.range(0, ew_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.sigmoid_bias_route_rows(SigmoidBiasRouteCall {
            rows: 3,
            experts: 4,
            top_k: 2,
            bias_on_logits: false,
            routed_scale: 1.0,
            logits: el_buf.range(0, el_buf.bytes()).unwrap(),
            bias: eb_buf.range(0, eb_buf.bytes()).unwrap(),
            out_ids: ei_buf.range(0, ei_buf.bytes()).unwrap(),
            out_weights: ei_buf.range(0, ei_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn rms_plain_rows_matches_cpu_and_refuses_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    let rows = 3usize;
    let eps = 1e-5f32;
    for &dim in &[131usize, 512] {
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 23 + 9) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|d| 0.25 + ((d * 11 + 7) % 17) as f32 * 0.0625)
            .collect();
        let x_buf = upload_f32s(&ctx, &x);
        let w_buf = upload_f32s(&ctx, &w);
        let out_buf = upload_f32s(&ctx, &vec![-88.0f32; rows * dim]);

        ctx.rms_plain_rows(RmsPlainCall {
            rows,
            dim,
            eps,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            w: w_buf.range(0, w_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("rms_plain_rows");
        let got = read_f32s(&out_buf, rows * dim);
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv = 1.0 / (sq / dim as f64 + f64::from(eps)).sqrt();
            for (d, (&xv, &wv)) in row.iter().zip(&w).enumerate() {
                let want = f64::from(xv) * inv * f64::from(wv);
                let actual = f64::from(got[r * dim + d]);
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (actual - want).abs() <= tol,
                    "rms_plain dim={dim} r={r} d={d}: got={actual} want={want}"
                );
            }
        }

        // Refusals: zero dim, negative eps, overlap.
        assert!(matches!(
            ctx.rms_plain_rows(RmsPlainCall {
                rows,
                dim: 0,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.rms_plain_rows(RmsPlainCall {
                rows,
                dim,
                eps: -1e-5,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.rms_plain_rows(RmsPlainCall {
                rows,
                dim,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                out: x_buf.range(0, x_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[test]
fn layer_norm_rows_matches_cpu_and_refuses_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    let rows = 3usize;
    let eps = 1e-6f32;
    for &dim in &[131usize, 300] {
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 29 + 5) % 43) as f32 - 19.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|d| 0.5 + ((d * 13 + 3) % 19) as f32 * 0.0625)
            .collect();
        let b: Vec<f32> = (0..dim)
            .map(|d| (((d * 7 + 1) % 23) as f32 - 11.0) * 0.02)
            .collect();
        let x_buf = upload_f32s(&ctx, &x);
        let w_buf = upload_f32s(&ctx, &w);
        let b_buf = upload_f32s(&ctx, &b);
        let out_buf = upload_f32s(&ctx, &vec![-77.0f32; rows * dim]);

        ctx.layer_norm_rows(LayerNormCall {
            rows,
            dim,
            eps,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            w: w_buf.range(0, w_buf.bytes()).unwrap(),
            b: b_buf.range(0, b_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("layer_norm_rows");
        let got = read_f32s(&out_buf, rows * dim);
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
            let var: f64 = row
                .iter()
                .map(|&v| {
                    let delta = f64::from(v) - mean;
                    delta * delta
                })
                .sum::<f64>()
                / dim as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for d in 0..dim {
                let want = ((f64::from(row[d]) - mean) * inv) * f64::from(w[d]) + f64::from(b[d]);
                let actual = f64::from(got[r * dim + d]);
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (actual - want).abs() <= tol,
                    "layer_norm dim={dim} r={r} d={d}: got={actual} want={want}"
                );
            }
        }

        // Refusals: zero rows, zero dim, non-positive eps, overlap (x/w/b).
        assert!(matches!(
            ctx.layer_norm_rows(LayerNormCall {
                rows: 0,
                dim,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.layer_norm_rows(LayerNormCall {
                rows,
                dim: 0,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.layer_norm_rows(LayerNormCall {
                rows,
                dim,
                eps: 0.0,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.layer_norm_rows(LayerNormCall {
                rows,
                dim,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: x_buf.range(0, x_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.layer_norm_rows(LayerNormCall {
                rows,
                dim,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: out_buf.range(0, w_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.layer_norm_rows(LayerNormCall {
                rows,
                dim,
                eps,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                b: out_buf.range(0, b_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[test]
fn vec_add_matches_cpu_and_refuses_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    for &count in &[1usize, 300] {
        let a: Vec<f32> = (0..count)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.25)
            .collect();
        let b: Vec<f32> = (0..count)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.125)
            .collect();
        let a_buf = upload_f32s(&ctx, &a);
        let b_buf = upload_f32s(&ctx, &b);
        let out_buf = upload_f32s(&ctx, &vec![-66.0f32; count]);

        ctx.vec_add(VecAddCall {
            count,
            a: a_buf.range(0, a_buf.bytes()).unwrap(),
            b: b_buf.range(0, b_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("vec_add");
        let got = read_f32s(&out_buf, count);
        for i in 0..count {
            let want = a[i] + b[i];
            assert_eq!(
                got[i].to_bits(),
                want.to_bits(),
                "vec_add count={count} i={i}: got={} want={want}",
                got[i]
            );
        }

        // Refusals: zero count, overlap with a or b.
        assert!(matches!(
            ctx.vec_add(VecAddCall {
                count: 0,
                a: a_buf.range(0, a_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.vec_add(VecAddCall {
                count,
                a: a_buf.range(0, a_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: a_buf.range(0, a_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.vec_add(VecAddCall {
                count,
                a: a_buf.range(0, a_buf.bytes()).unwrap(),
                b: b_buf.range(0, b_buf.bytes()).unwrap(),
                out: b_buf.range(0, b_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[test]
fn weighted_sum_rows_matches_cpu_and_refuses_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    for &count in &[1usize, 8] {
        for &dim in &[131usize, 300] {
            let rows: Vec<f32> = (0..count * dim)
                .map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let weights: Vec<f32> = (0..count)
                .map(|r| (((r * 7 + 3) % 11) as f32 - 5.0) * 0.125)
                .collect();
            let rows_buf = upload_f32s(&ctx, &rows);
            let weights_buf = upload_f32s(&ctx, &weights);
            let out_buf = upload_f32s(&ctx, &vec![-55.0f32; dim]);

            ctx.weighted_sum_rows(WeightedSumRowsCall {
                count,
                dim,
                rows: rows_buf.range(0, rows_buf.bytes()).unwrap(),
                weights: weights_buf.range(0, weights_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            })
            .expect("weighted_sum_rows");
            let got = read_f32s(&out_buf, dim);
            for (d, &actual) in got.iter().enumerate() {
                let mut want = 0.0f32;
                for (r, &w) in weights.iter().enumerate() {
                    want += w * rows[r * dim + d];
                }
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (actual - want).abs() <= tol,
                    "weighted_sum_rows count={count} dim={dim} d={d}: got={actual} want={want}"
                );
            }

            // Refusals: count == 0, count == 65, dim == 0, dim == 65_537, overlap with rows or weights.
            let run_refused = |c: usize, d: usize, out_target: &DeviceBuffer| {
                ctx.weighted_sum_rows(WeightedSumRowsCall {
                    count: c,
                    dim: d,
                    rows: rows_buf.range(0, rows_buf.bytes()).unwrap(),
                    weights: weights_buf.range(0, weights_buf.bytes()).unwrap(),
                    out: out_target.range(0, out_buf.bytes()).unwrap(),
                })
            };
            assert!(matches!(
                run_refused(0, dim, &out_buf),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(65, dim, &out_buf),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(count, 0, &out_buf),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(count, 65_537, &out_buf),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(count, dim, &rows_buf),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.weighted_sum_rows(WeightedSumRowsCall {
                    count,
                    dim,
                    rows: rows_buf.range(0, rows_buf.bytes()).unwrap(),
                    weights: out_buf.range(0, weights_buf.bytes()).unwrap(),
                    out: out_buf.range(0, out_buf.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
        }
    }

    // Exercise MAX_WEIGHTED_ROWS (64) and permitted read-read overlap (weights inside rows).
    let (max_count, small_dim) = (64usize, 32usize);
    let max_rows: Vec<f32> = (0..max_count * small_dim)
        .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.0625)
        .collect();
    let max_rows_buf = upload_f32s(&ctx, &max_rows);
    let max_out_buf = upload_f32s(&ctx, &vec![-55.0f32; small_dim]);
    ctx.weighted_sum_rows(WeightedSumRowsCall {
        count: max_count,
        dim: small_dim,
        rows: max_rows_buf.range(0, max_rows_buf.bytes()).unwrap(),
        weights: max_rows_buf.range(0, max_count * 4).unwrap(),
        out: max_out_buf.range(0, max_out_buf.bytes()).unwrap(),
    })
    .expect("weighted_sum_rows count=64 with read-read overlap");
    let got_max = read_f32s(&max_out_buf, small_dim);
    for (d, &actual) in got_max.iter().enumerate() {
        let mut want = 0.0f32;
        for r in 0..max_count {
            want += max_rows[r] * max_rows[r * small_dim + d];
        }
        let tol = 1e-5 * want.abs().max(1.0);
        assert!(
            (actual - want).abs() <= tol,
            "weighted_sum_rows count=64 dim={small_dim} d={d}: got={actual} want={want}"
        );
    }
}

#[test]
fn hc_broadcast_copies_bit_exact_and_refuses_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    let (rows, streams, dim) = (3usize, 4usize, 300usize);
    let mut src: Vec<f32> = (0..rows * dim)
        .map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.1)
        .collect();
    // Embed sign-sensitive zero, subnormal, quiet NaN, and signaling NaN payload bit patterns.
    src[0] = -0.0f32;
    src[1] = 0.0f32;
    src[2] = f32::from_bits(1);
    src[3] = f32::from_bits(0x7fc0_1234);
    src[4] = f32::from_bits(0x7f80_1234);
    src[dim + 257] = -0.0f32;
    src[2 * dim + 299] = f32::from_bits(0x7fc0_1234);

    let src_buf = upload_f32s(&ctx, &src);
    let dst_buf = upload_f32s(&ctx, &vec![-44.0f32; rows * streams * dim]);
    ctx.hc_broadcast(HcBroadcastCall {
        rows,
        streams,
        dim,
        src: src_buf.range(0, src_buf.bytes()).unwrap(),
        dst: dst_buf.range(0, dst_buf.bytes()).unwrap(),
    })
    .expect("hc_broadcast");
    let got = read_f32s(&dst_buf, rows * streams * dim);
    for r in 0..rows {
        for s in 0..streams {
            for d in 0..dim {
                let want_bits = src[r * dim + d].to_bits();
                let got_bits = got[(r * streams + s) * dim + d].to_bits();
                assert_eq!(
                    got_bits, want_bits,
                    "hc_broadcast r={r} s={s} d={d}: got=0x{got_bits:08x} want=0x{want_bits:08x}"
                );
            }
        }
    }

    // Refusals: rows == 0/65_537, streams == 0/17, dim == 0/16_385, overlap, alignment, size.
    for &(bad_rows, bad_streams, bad_dim) in &[
        (0usize, streams, dim),
        (65_537, streams, dim),
        (rows, 0, dim),
        (rows, 17, dim),
        (rows, streams, 0),
        (rows, streams, 16_385),
    ] {
        assert!(matches!(
            ctx.hc_broadcast(HcBroadcastCall {
                rows: bad_rows,
                streams: bad_streams,
                dim: bad_dim,
                src: src_buf.range(0, src_buf.bytes()).unwrap(),
                dst: dst_buf.range(0, dst_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
    assert!(matches!(
        ctx.hc_broadcast(HcBroadcastCall {
            rows,
            streams,
            dim,
            src: dst_buf.range(0, src_buf.bytes()).unwrap(),
            dst: dst_buf.range(0, dst_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.hc_broadcast(HcBroadcastCall {
            rows,
            streams,
            dim,
            src: dst_buf.range(4, src_buf.bytes()).unwrap(),
            dst: dst_buf.range(0, dst_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    let padded_src = upload_f32s(&ctx, &vec![0.0f32; rows * dim + 1]);
    assert!(matches!(
        ctx.hc_broadcast(HcBroadcastCall {
            rows,
            streams,
            dim,
            src: padded_src.range(2, src_buf.bytes()).unwrap(),
            dst: dst_buf.range(0, dst_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.hc_broadcast(HcBroadcastCall {
            rows,
            streams,
            dim,
            src: src_buf.range(0, src_buf.bytes() - 4).unwrap(),
            dst: dst_buf.range(0, dst_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
}

fn cpu_safe_tanh_f64(z: f64) -> f64 {
    if z.is_nan() {
        z
    } else if z >= 10.0 {
        1.0
    } else if z <= -10.0 {
        -1.0
    } else {
        z.tanh()
    }
}

fn cpu_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn cpu_softplus_f64(x: f64) -> f64 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

#[test]
fn situ_rows_matches_cpu_packed_interleaved_and_linear_fallback() {
    let ctx = MetalContext::new().expect("Metal context");
    let rows = 3usize;
    let width = 131usize;
    let beta = 4.0f32;
    let gate_vals: Vec<f32> = (0..rows * width)
        .map(|i| {
            if i == 0 {
                120.0
            } else if i == 1 {
                -120.0
            } else if i == 2 {
                f32::NAN
            } else {
                (((i * 37 + 11) % 61) as f32 - 30.0) * 0.5
            }
        })
        .collect();
    let up_vals: Vec<f32> = (0..rows * width)
        .map(|i| {
            if i == 3 {
                400.0
            } else if i == 4 {
                -400.0
            } else {
                (((i * 19 + 5) % 43) as f32 - 21.0) * 0.75
            }
        })
        .collect();
    let gate_buf = upload_f32s(&ctx, &gate_vals);
    let up_buf = upload_f32s(&ctx, &up_vals);
    let out_buf = upload_f32s(&ctx, &vec![0.0f32; rows * width]);

    let mut interleaved = vec![0.0f32; rows * 2 * width];
    for r in 0..rows {
        interleaved[r * 2 * width..r * 2 * width + width]
            .copy_from_slice(&gate_vals[r * width..(r + 1) * width]);
        interleaved[r * 2 * width + width..(r + 1) * 2 * width]
            .copy_from_slice(&up_vals[r * width..(r + 1) * width]);
    }
    let inter_buf = upload_f32s(&ctx, &interleaved);

    for &(linear_beta, packed) in &[(25.0f32, true), (0.0f32, true), (25.0f32, false)] {
        let (g_range, u_range, ld_gate, ld_up, gate_off, up_off) = if packed {
            (
                gate_buf.range(0, gate_buf.bytes()).unwrap(),
                up_buf.range(0, up_buf.bytes()).unwrap(),
                width,
                width,
                0,
                0,
            )
        } else {
            let full = inter_buf.range(0, inter_buf.bytes()).unwrap();
            (full, full, 2 * width, 2 * width, 0, width)
        };
        ctx.situ_rows(SituRowsCall {
            rows,
            width,
            ld_gate,
            ld_up,
            gate_off,
            up_off,
            beta,
            linear_beta,
            gate: g_range,
            up: u_range,
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("situ_rows");
        let got = read_f32s(&out_buf, rows * width);
        for i in 0..rows * width {
            let g = f64::from(gate_vals[i]);
            let u = f64::from(up_vals[i]);
            let act = cpu_safe_tanh_f64(g / f64::from(beta)) * f64::from(beta) * cpu_sigmoid_f64(g);
            let upq = if linear_beta > 0.0 {
                cpu_safe_tanh_f64(u / f64::from(linear_beta)) * f64::from(linear_beta)
            } else {
                u
            };
            let want = (act * upq) as f32;
            if want.is_nan() {
                assert!(got[i].is_nan(), "expected NaN at i={i}");
            } else {
                let tol = 1e-4f32.max(want.abs() * 1e-4);
                assert!(
                    (got[i] - want).abs() <= tol,
                    "situ_rows lb={linear_beta} packed={packed} i={i}: got={} want={want}",
                    got[i]
                );
            }
        }
    }

    for &bad_beta in &[0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            ctx.situ_rows(SituRowsCall {
                rows,
                width,
                ld_gate: width,
                ld_up: width,
                gate_off: 0,
                up_off: 0,
                beta: bad_beta,
                linear_beta: 25.0,
                gate: gate_buf.range(0, gate_buf.bytes()).unwrap(),
                up: up_buf.range(0, up_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
    assert!(matches!(
        ctx.situ_rows(SituRowsCall {
            rows,
            width,
            ld_gate: width,
            ld_up: width,
            gate_off: 1,
            up_off: 0,
            beta,
            linear_beta: 25.0,
            gate: gate_buf.range(0, gate_buf.bytes()).unwrap(),
            up: up_buf.range(0, up_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.situ_rows(SituRowsCall {
            rows,
            width,
            ld_gate: width,
            ld_up: width,
            gate_off: 0,
            up_off: 0,
            beta,
            linear_beta: 25.0,
            gate: out_buf.range(0, out_buf.bytes()).unwrap(),
            up: up_buf.range(0, up_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn gated_mul_matches_cpu_and_rejects_invalid() {
    let ctx = MetalContext::new().expect("Metal context");
    let count = 517usize;
    let x: Vec<f32> = (0..count)
        .map(|i| (((i * 23 + 3) % 41) as f32 - 20.0) * 0.25)
        .collect();
    let g: Vec<f32> = (0..count)
        .map(|i| (((i * 17 + 9) % 37) as f32 - 18.0) * 0.5)
        .collect();
    let x_buf = upload_f32s(&ctx, &x);
    let g_buf = upload_f32s(&ctx, &g);
    let out_buf = upload_f32s(&ctx, &vec![0.0f32; count]);

    ctx.gated_mul(GatedMulCall {
        count,
        x: x_buf.range(0, x_buf.bytes()).unwrap(),
        g: g_buf.range(0, g_buf.bytes()).unwrap(),
        out: out_buf.range(0, out_buf.bytes()).unwrap(),
    })
    .expect("gated_mul");
    let got = read_f32s(&out_buf, count);
    for i in 0..count {
        let want = (f64::from(x[i]) * cpu_sigmoid_f64(f64::from(g[i]))) as f32;
        assert!(
            (got[i] - want).abs() <= 1e-5,
            "gated_mul i={i}: got={} want={want}",
            got[i]
        );
    }
    assert!(matches!(
        ctx.gated_mul(GatedMulCall {
            count: 0,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            g: g_buf.range(0, g_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.gated_mul(GatedMulCall {
            count,
            x: out_buf.range(0, out_buf.bytes()).unwrap(),
            g: g_buf.range(0, g_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn hc_mean_rows_matches_cpu_single_and_batched() {
    let ctx = MetalContext::new().expect("Metal context");
    let streams = 4usize;
    let dim = 131usize;
    for &rows in &[1usize, 3] {
        let resid: Vec<f32> = (0..rows * streams * dim)
            .map(|i| (((i * 31 + 7) % 53) as f32 - 26.0) * 0.125)
            .collect();
        let resid_buf = upload_f32s(&ctx, &resid);
        let out_buf = upload_f32s(&ctx, &vec![0.0f32; rows * dim]);
        ctx.hc_mean_rows(HcMeanRowsCall {
            rows,
            streams,
            dim,
            resid: resid_buf.range(0, resid_buf.bytes()).unwrap(),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("hc_mean_rows");
        let got = read_f32s(&out_buf, rows * dim);
        for r in 0..rows {
            for d in 0..dim {
                let mut sum = 0.0f64;
                for s in 0..streams {
                    sum += f64::from(resid[(r * streams + s) * dim + d]);
                }
                let want = (sum / streams as f64) as f32;
                assert!(
                    (got[r * dim + d] - want).abs() <= 1e-5,
                    "hc_mean_rows r={r} d={d}: got={} want={want}",
                    got[r * dim + d]
                );
            }
        }
        assert!(matches!(
            ctx.hc_mean_rows(HcMeanRowsCall {
                rows,
                streams: 0,
                dim,
                resid: resid_buf.range(0, resid_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.hc_mean_rows(HcMeanRowsCall {
                rows,
                streams,
                dim,
                resid: out_buf.range(0, out_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[test]
fn hc_read_rows_matches_cpu_helmert_solve() {
    let ctx = MetalContext::new().expect("Metal context");
    let streams = 4usize;
    let mixes = 17usize;
    let dim = 67usize;
    let width = streams * dim;
    let eps = 1e-5f32;
    let magnitude = 2.0f32;

    let fn_f16: Vec<half::f16> = (0..mixes * width)
        .map(|i| half::f16::from_f32((((i * 29 + 3) % 47) as f32 - 23.0) * 0.015625))
        .collect();
    let fn_bytes: Vec<u8> = fn_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fn_buf = ctx.upload(&fn_bytes).expect("upload fn half");
    let base: Vec<f32> = (0..mixes).map(|i| (i as f32 - 8.0) * 0.05).collect();
    let scale = [0.4f32, 0.3, 0.2, 0.1];
    let base_buf = upload_f32s(&ctx, &base);
    let scale_buf = upload_f32s(&ctx, &scale);

    for &rows in &[1usize, 3] {
        let resid: Vec<f32> = (0..rows * width)
            .map(|i| (((i * 19 + 13) % 39) as f32 - 19.0) * 0.0625)
            .collect();
        let resid_buf = upload_f32s(&ctx, &resid);
        let branch_buf = upload_f32s(&ctx, &vec![0.0f32; rows * dim]);
        let post_buf = upload_f32s(&ctx, &vec![0.0f32; rows * streams]);
        let comb_buf = upload_f32s(&ctx, &vec![0.0f32; rows * streams * streams]);

        ctx.hc_read_rows(HcReadCall {
            rows,
            dim,
            eps,
            magnitude,
            fn_dtype: crate::kernels::metal::DenseDtype::F16,
            resid: resid_buf.range(0, resid_buf.bytes()).unwrap(),
            fn_weights: fn_buf.range(0, fn_buf.bytes()).unwrap(),
            base: base_buf.range(0, base_buf.bytes()).unwrap(),
            scale: scale_buf.range(0, scale_buf.bytes()).unwrap(),
            branch: branch_buf.range(0, branch_buf.bytes()).unwrap(),
            post: post_buf.range(0, post_buf.bytes()).unwrap(),
            comb: comb_buf.range(0, comb_buf.bytes()).unwrap(),
        })
        .expect("hc_read_rows");

        let got_branch = read_f32s(&branch_buf, rows * dim);
        let got_post = read_f32s(&post_buf, rows * streams);
        let got_comb = read_f32s(&comb_buf, rows * streams * streams);

        let mut helmert = [[0.0f64; 3]; 4];
        for (i, row) in helmert.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let v = if i <= j {
                    1.0
                } else if i == j + 1 {
                    -((j + 1) as f64)
                } else {
                    0.0
                };
                *cell = v / (((j + 1) * (j + 2)) as f64).sqrt();
            }
        }
        for t in 0..rows {
            let inp = &resid[t * width..(t + 1) * width];
            let ss: f64 = inp.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let rms = (ss / width as f64 + f64::from(eps)).sqrt();
            let mut mvals = [0.0f64; 17];
            for (m, mv) in mvals.iter_mut().enumerate() {
                let dot: f64 = (0..width)
                    .map(|r| f64::from(fn_f16[m * width + r].to_f32()) * f64::from(inp[r]))
                    .sum();
                *mv = dot / rms;
            }
            let mut pre = [0.0f64; 4];
            for s in 0..4 {
                pre[s] = cpu_sigmoid_f64(mvals[s] * f64::from(scale[0]) + f64::from(base[s]));
                let want_post = f64::from(magnitude)
                    * cpu_sigmoid_f64(mvals[4 + s] * f64::from(scale[1]) + f64::from(base[4 + s]));
                assert!(
                    (got_post[t * 4 + s] - want_post as f32).abs() <= 1e-4,
                    "hc_read post t={t} s={s}: got={} want={want_post}",
                    got_post[t * 4 + s]
                );
            }
            let mut z = [[0.0f64; 3]; 3];
            for j in 0..3 {
                for q in 0..3 {
                    z[j][q] =
                        mvals[8 + j * 3 + q] * f64::from(scale[2]) + f64::from(base[8 + j * 3 + q]);
                }
            }
            let mut e = [[0.0f64; 4]; 4];
            let mut rho = 0.0f64;
            for i in 0..4 {
                for x in 0..4 {
                    let mut acc = 0.0f64;
                    for j in 0..3 {
                        for q in 0..3 {
                            acc += helmert[x][q] * z[j][q] * helmert[i][j];
                        }
                    }
                    e[i][x] = acc;
                    let chart = 0.5 * f64::from(i == x) + 0.5 / 4.0;
                    rho = rho.max(-acc / chart);
                }
            }
            rho = 1.0 + rho.max(0.0);
            let gamma = cpu_sigmoid_f64(f64::from(scale[3]));
            for i in 0..4 {
                for x in 0..4 {
                    let ident = f64::from(i == x);
                    let phi = e[i][x] / rho + 0.5 * ident + 0.5 / 4.0;
                    let want = (ident + gamma * (phi - ident)) as f32;
                    assert!(
                        (got_comb[t * 16 + i + x * 4] - want).abs() <= 1e-4,
                        "hc_read comb t={t} i={i} x={x}: got={} want={want}",
                        got_comb[t * 16 + i + x * 4]
                    );
                }
            }
            for k in 0..dim {
                let want = (0..4)
                    .map(|s| f64::from(inp[s * dim + k]) * pre[s])
                    .sum::<f64>() as f32;
                assert!(
                    (got_branch[t * dim + k] - want).abs() <= 1e-4,
                    "hc_read branch t={t} k={k}: got={} want={want}",
                    got_branch[t * dim + k]
                );
            }
        }
        assert!(matches!(
            ctx.hc_read_rows(HcReadCall {
                rows,
                dim,
                eps: 0.0,
                magnitude,
                fn_dtype: crate::kernels::metal::DenseDtype::F16,
                resid: resid_buf.range(0, resid_buf.bytes()).unwrap(),
                fn_weights: fn_buf.range(0, fn_buf.bytes()).unwrap(),
                base: base_buf.range(0, base_buf.bytes()).unwrap(),
                scale: scale_buf.range(0, scale_buf.bytes()).unwrap(),
                branch: branch_buf.range(0, branch_buf.bytes()).unwrap(),
                post: post_buf.range(0, post_buf.bytes()).unwrap(),
                comb: comb_buf.range(0, comb_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[test]
fn hc_read_rows_bf16_matches_cpu_helmert_solve() {
    let ctx = MetalContext::new().expect("Metal context");
    let (streams, mixes, dim) = (4usize, 17usize, 67usize);
    let width = streams * dim;
    let (eps, magnitude) = (1e-5f32, 2.0f32);
    let fn_bf16: Vec<half::bf16> = (0..mixes * width)
        .map(|i| half::bf16::from_f32((((i * 29 + 3) % 47) as f32 - 23.0) * 0.015625))
        .collect();
    let fn_bytes: Vec<u8> = fn_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fn_buf = ctx.upload(&fn_bytes).expect("upload fn bf16");
    let base: Vec<f32> = (0..mixes).map(|i| (i as f32 - 8.0) * 0.05).collect();
    let scale = [0.4f32, 0.3, 0.2, 0.1];
    let base_buf = upload_f32s(&ctx, &base);
    let scale_buf = upload_f32s(&ctx, &scale);
    let rows = 3usize;
    let resid: Vec<f32> = (0..rows * width)
        .map(|i| (((i * 19 + 13) % 39) as f32 - 19.0) * 0.0625)
        .collect();
    let resid_buf = upload_f32s(&ctx, &resid);
    let branch_buf = upload_f32s(&ctx, &vec![0.0f32; rows * dim]);
    let post_buf = upload_f32s(&ctx, &vec![0.0f32; rows * streams]);
    let comb_buf = upload_f32s(&ctx, &vec![0.0f32; rows * streams * streams]);
    ctx.hc_read_rows(HcReadCall {
        rows,
        dim,
        eps,
        magnitude,
        fn_dtype: crate::kernels::metal::DenseDtype::Bf16,
        resid: resid_buf.range(0, resid_buf.bytes()).unwrap(),
        fn_weights: fn_buf.range(0, fn_buf.bytes()).unwrap(),
        base: base_buf.range(0, base_buf.bytes()).unwrap(),
        scale: scale_buf.range(0, scale_buf.bytes()).unwrap(),
        branch: branch_buf.range(0, branch_buf.bytes()).unwrap(),
        post: post_buf.range(0, post_buf.bytes()).unwrap(),
        comb: comb_buf.range(0, comb_buf.bytes()).unwrap(),
    })
    .expect("hc_read_rows bf16");
    let got_branch = read_f32s(&branch_buf, rows * dim);
    let got_post = read_f32s(&post_buf, rows * streams);
    let got_comb = read_f32s(&comb_buf, rows * streams * streams);
    let mut helmert = [[0.0f64; 3]; 4];
    for (i, row) in helmert.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let v = if i <= j {
                1.0
            } else if i == j + 1 {
                -((j + 1) as f64)
            } else {
                0.0
            };
            *cell = v / (((j + 1) * (j + 2)) as f64).sqrt();
        }
    }
    for t in 0..rows {
        let inp = &resid[t * width..(t + 1) * width];
        let ss: f64 = inp.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let rms = (ss / width as f64 + f64::from(eps)).sqrt();
        let mut mvals = [0.0f64; 17];
        for (m, mv) in mvals.iter_mut().enumerate() {
            let dot: f64 = (0..width)
                .map(|r| f64::from(fn_bf16[m * width + r].to_f32()) * f64::from(inp[r]))
                .sum();
            *mv = dot / rms;
        }
        let mut pre = [0.0f64; 4];
        for s in 0..4 {
            pre[s] = cpu_sigmoid_f64(mvals[s] * f64::from(scale[0]) + f64::from(base[s]));
            let want_post = f64::from(magnitude)
                * cpu_sigmoid_f64(mvals[4 + s] * f64::from(scale[1]) + f64::from(base[4 + s]));
            assert!(
                (got_post[t * 4 + s] - want_post as f32).abs() <= 1e-4,
                "post t={t} s={s}: got={} want={want_post}",
                got_post[t * 4 + s]
            );
        }
        let mut e = [[0.0f64; 4]; 4];
        let mut rho = 0.0f64;
        for i in 0..4 {
            for x in 0..4 {
                let mut acc = 0.0f64;
                for j in 0..3 {
                    for q in 0..3 {
                        let z = mvals[8 + j * 3 + q] * f64::from(scale[2])
                            + f64::from(base[8 + j * 3 + q]);
                        acc += helmert[x][q] * z * helmert[i][j];
                    }
                }
                e[i][x] = acc;
                let chart = 0.5 * f64::from(i == x) + 0.5 / 4.0;
                rho = rho.max(-acc / chart);
            }
        }
        rho = 1.0 + rho.max(0.0);
        let gamma = cpu_sigmoid_f64(f64::from(scale[3]));
        for i in 0..4 {
            for x in 0..4 {
                let ident = f64::from(i == x);
                let phi = e[i][x] / rho + 0.5 * ident + 0.5 / 4.0;
                let want = (ident + gamma * (phi - ident)) as f32;
                assert!(
                    (got_comb[t * 16 + i + x * 4] - want).abs() <= 1e-4,
                    "comb t={t} i={i} x={x}: got={} want={want}",
                    got_comb[t * 16 + i + x * 4]
                );
            }
        }
        for k in 0..dim {
            let want = (0..4)
                .map(|s| f64::from(inp[s * dim + k]) * pre[s])
                .sum::<f64>() as f32;
            assert!(
                (got_branch[t * dim + k] - want).abs() <= 1e-4,
                "branch t={t} k={k}: got={} want={want}",
                got_branch[t * dim + k]
            );
        }
    }
}

#[test]
fn rda_pack_rows_matches_cpu_and_rejects_invalid() {
    let ctx = MetalContext::new().expect("Metal context");
    let lower_bound = -5.0f32;
    for &(rows, heads, head_dim) in &[(1usize, 4usize, 128usize), (3, 4, 64)] {
        let w = heads * head_dim;
        let g1: Vec<f32> = (0..rows * w)
            .map(|i| (((i * 23 + 1) % 37) as f32 - 18.0) * 0.1)
            .collect();
        let dt_bias: Vec<f32> = (0..w)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let a: Vec<f32> = (0..heads).map(|h| -0.25 - h as f32 * 0.1).collect();
        let beta: Vec<f32> = (0..rows * heads)
            .map(|i| {
                if i == 0 {
                    -25.0
                } else {
                    (i as f32 - 2.0) * 0.5
                }
            })
            .collect();
        let delta: Vec<f32> = (0..rows * heads).map(|i| (i as f32 - 1.0) * 0.3).collect();
        let g2: Vec<f32> = (0..rows * w)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.125)
            .collect();
        let qkv_init: Vec<f32> = (0..rows * 3 * w)
            .map(|i| (((i * 11 + 2) % 31) as f32 - 15.0) * 0.0625)
            .collect();

        let g1_buf = upload_f32s(&ctx, &g1);
        let dt_buf = upload_f32s(&ctx, &dt_bias);
        let a_buf = upload_f32s(&ctx, &a);
        let beta_buf = upload_f32s(&ctx, &beta);
        let delta_buf = upload_f32s(&ctx, &delta);
        let g2_buf = upload_f32s(&ctx, &g2);
        let qkv_buf = upload_f32s(&ctx, &qkv_init);
        let decay_buf = upload_f32s(&ctx, &vec![0.0f32; rows * w]);
        let proj_buf = upload_f32s(&ctx, &vec![0.0f32; rows * (w + heads)]);

        ctx.rda_pack_rows(RdaPackCall {
            rows,
            heads,
            head_dim,
            lower_bound,
            g1: g1_buf.range(0, g1_buf.bytes()).unwrap(),
            dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
            a: a_buf.range(0, a_buf.bytes()).unwrap(),
            beta: beta_buf.range(0, beta_buf.bytes()).unwrap(),
            delta: delta_buf.range(0, delta_buf.bytes()).unwrap(),
            g2: g2_buf.range(0, g2_buf.bytes()).unwrap(),
            qkv: qkv_buf.range(0, qkv_buf.bytes()).unwrap(),
            decay: decay_buf.range(0, decay_buf.bytes()).unwrap(),
            proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
        })
        .expect("rda_pack_rows");

        let got_qkv = read_f32s(&qkv_buf, rows * 3 * w);
        let got_decay = read_f32s(&decay_buf, rows * w);
        let got_proj = read_f32s(&proj_buf, rows * (w + heads));
        for t in 0..rows {
            for h in 0..heads {
                let bi = f64::from(beta[t * heads + h]);
                let de = bi + f64::from(delta[t * heads + h]);
                let fold = (cpu_softplus_f64(-bi) - cpu_softplus_f64(-de)).exp();
                let bp = got_proj[t * (w + heads) + w + h];
                assert!((bp - beta[t * heads + h]).abs() <= 1e-6);
                for d in 0..head_dim {
                    let i = h * head_dim + d;
                    let v_idx = t * 3 * w + 2 * w + i;
                    let want_v = (f64::from(qkv_init[v_idx]) * fold) as f32;
                    assert!(
                        (got_qkv[v_idx] - want_v).abs() <= 1e-4f32.max(want_v.abs() * 1e-4),
                        "rda_pack v t={t} i={i}: got={} want={want_v}",
                        got_qkv[v_idx]
                    );
                    let raw = (f64::from(g1[t * w + i]) + f64::from(dt_bias[i])) * f64::from(a[h]);
                    let want_dec = (f64::from(lower_bound) * cpu_sigmoid_f64(-raw)).exp() as f32;
                    assert!(
                        (got_decay[t * w + i] - want_dec).abs() <= 1e-5,
                        "rda_pack decay t={t} i={i}: got={} want={want_dec}",
                        got_decay[t * w + i]
                    );
                    assert_eq!(got_proj[t * (w + heads) + i], g2[t * w + i]);
                }
            }
            for i in 0..2 * w {
                assert_eq!(got_qkv[t * 3 * w + i], qkv_init[t * 3 * w + i]);
            }
        }
        assert!(matches!(
            ctx.rda_pack_rows(RdaPackCall {
                rows,
                heads: 0,
                head_dim,
                lower_bound,
                g1: g1_buf.range(0, g1_buf.bytes()).unwrap(),
                dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
                a: a_buf.range(0, a_buf.bytes()).unwrap(),
                beta: beta_buf.range(0, beta_buf.bytes()).unwrap(),
                delta: delta_buf.range(0, delta_buf.bytes()).unwrap(),
                g2: g2_buf.range(0, g2_buf.bytes()).unwrap(),
                qkv: qkv_buf.range(0, qkv_buf.bytes()).unwrap(),
                decay: decay_buf.range(0, decay_buf.bytes()).unwrap(),
                proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[test]
fn rows_add_scaled_bias_matches_host_and_rejects_bad_args() {
    let Some(ctx) = device("rows_add_scaled_bias") else {
        return;
    };
    let rows = 5usize;
    for dim in [512usize, 300usize] {
        let init: Vec<f32> = (0..rows * dim)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.03125)
            .collect();
        let bias: Vec<f32> = (0..dim)
            .map(|d| ((d % 41) as f32 - 20.0) * 0.0625)
            .collect();
        let scale = 0.05f32;
        let x_buf = ctx.upload(&f32_bytes(&init)).unwrap();
        let b_buf = ctx.upload(&f32_bytes(&bias)).unwrap();
        ctx.rows_add_scaled_bias(RowsAddScaledBiasCall {
            rows,
            dim,
            scale,
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            bias: b_buf.range(0, b_buf.bytes()).unwrap(),
        })
        .expect("rows_add_scaled_bias");
        let got = read_f32(&ctx, &x_buf, rows * dim);
        for row in 0..rows {
            for d in 0..dim {
                let want = init[row * dim + d] + scale * bias[d];
                assert!(
                    (got[row * dim + d] - want).abs() <= 1e-6,
                    "dim={dim} row={row} d={d}: got={} want={want}",
                    got[row * dim + d]
                );
            }
        }
        let x0_buf = ctx.upload(&f32_bytes(&init)).unwrap();
        ctx.rows_add_scaled_bias(RowsAddScaledBiasCall {
            rows,
            dim,
            scale: 0.0,
            x: x0_buf.range(0, x0_buf.bytes()).unwrap(),
            bias: b_buf.range(0, b_buf.bytes()).unwrap(),
        })
        .expect("zero scale");
        let got0 = read_f32(&ctx, &x0_buf, rows * dim);
        for i in 0..init.len() {
            assert_eq!(got0[i].to_bits(), init[i].to_bits());
        }
    }
    let x_buf = ctx.upload(&f32_bytes(&vec![0.0f32; 4 * 64])).unwrap();
    let b_buf = ctx.upload(&f32_bytes(&vec![0.0f32; 64])).unwrap();
    for (rows, dim, scale) in [(0, 64, 0.1f32), (4, 0, 0.1), (4, 64, f32::NAN)] {
        assert!(matches!(
            ctx.rows_add_scaled_bias(RowsAddScaledBiasCall {
                rows,
                dim,
                scale,
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                bias: b_buf.range(0, b_buf.bytes()).unwrap(),
            }),
            Err(EngError::BadRequest(_))
        ));
    }
    assert!(matches!(
        ctx.rows_add_scaled_bias(RowsAddScaledBiasCall {
            rows: 1,
            dim: 64,
            scale: 0.5,
            x: b_buf.range(0, b_buf.bytes()).unwrap(),
            bias: b_buf.range(0, b_buf.bytes()).unwrap(),
        }),
        Err(EngError::BadRequest(_))
    ));
}
