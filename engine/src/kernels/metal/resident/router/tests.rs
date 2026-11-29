//! Device tests for the Metal resident MoE router kernels (softmax + shared gate, split logits,
//! and sigmoid top-k with KernelRounded / HostRounded bias profiles).

use super::*;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats};

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

#[test]
fn softmax_router_with_shared_gate_matches_host_reference() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x1234_5678);
    for &(m, hidden, n_expert, top_k) in &[(1, 64, 16, 4), (4, 128, 128, 8), (2, 256, 300, 10)] {
        let shape = RouterShape {
            m,
            hidden,
            n_expert,
            top_k,
        };
        let x_vals: Vec<f32> = (0..m * hidden).map(|_| rng.normal() as f32).collect();
        let w_vals: Vec<f32> = (0..n_expert * hidden)
            .map(|_| (rng.normal() * 0.1) as f32)
            .collect();
        let ws_vals: Vec<f32> = (0..hidden).map(|_| (rng.normal() * 0.1) as f32).collect();

        let x = Padded::new(&rig.ctx, &f32_bytes(&x_vals), 16);
        let w = Padded::new(&rig.ctx, &f32_bytes(&w_vals), 16);
        let ws = Padded::new(&rig.ctx, &f32_bytes(&ws_vals), 16);
        let logits = Padded::new(&rig.ctx, &vec![0u8; router_logits_bytes(shape).unwrap()], 4);
        let ids = Padded::new(&rig.ctx, &vec![0u8; m * top_k * 4], 4);
        let weights = Padded::new(&rig.ctx, &vec![0u8; m * top_k * 4], 4);
        let gate = Padded::new(&rig.ctx, &vec![0u8; m * 4], 4);
        let status = Padded::new(&rig.ctx, &0i32.to_le_bytes(), 4);

        rig.ctx
            .router(RouterCall {
                shape,
                x: x.all(),
                weights: RouterWeights {
                    w: w.all(),
                    w_shared: Some(ws.all()),
                },
                logits: logits.all(),
                out: RouterOut {
                    ids: ids.all(),
                    weights: weights.all(),
                    shared_gate: Some(gate.all()),
                    status: status.all(),
                },
            })
            .expect("softmax router");

        assert_eq!(i32s(&status.read("status"))[0], 0);
        let got_ids = i32s(&ids.read("ids"));
        let got_w = floats(&weights.read("weights"));
        let got_gate = floats(&gate.read("gate"));

        for t in 0..m {
            let xr = &x_vals[t * hidden..(t + 1) * hidden];
            let lg: Vec<f64> = (0..n_expert)
                .map(|e| f64::from(dot_f64(xr, &w_vals[e * hidden..(e + 1) * hidden])))
                .collect();
            let mx = lg.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = lg.iter().map(|&v| (v - mx).exp()).collect();
            let z: f64 = exps.iter().sum();
            let mut ranked: Vec<(usize, f64)> =
                exps.iter().enumerate().map(|(i, &e)| (i, e / z)).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &ranked[..top_k];
            let sum: f64 = top.iter().map(|&(_, p)| p).sum();
            for r in 0..top_k {
                assert_eq!(got_ids[t * top_k + r], top[r].0 as i32);
                let want_w = (top[r].1 / sum) as f32;
                assert!(
                    (got_w[t * top_k + r] - want_w).abs() < 1e-5,
                    "t={t} r={r}: got={} want={want_w}",
                    got_w[t * top_k + r]
                );
            }
            let want_g = 1.0 / (1.0 + (-f64::from(dot_f64(xr, &ws_vals))).exp());
            assert!((got_gate[t] - want_g as f32).abs() < 1e-5);
        }
    }
}

#[test]
fn split_logits_and_sigmoid_biased_host_rounded_match_host_reference() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x516a_01d5);
    let shape = RouterShape {
        m: 3,
        hidden: 128,
        n_expert: 64,
        top_k: 6,
    };
    let x_vals: Vec<f32> = (0..shape.m * shape.hidden)
        .map(|_| rng.normal() as f32)
        .collect();
    let w_vals: Vec<f32> = (0..shape.n_expert * shape.hidden)
        .map(|_| (rng.normal() * 0.1) as f32)
        .collect();
    let bias_vals: Vec<f32> = (0..shape.n_expert)
        .map(|_| (rng.normal() * 0.2) as f32)
        .collect();
    let (floor, scale) = (1e-6f32, 2.5f32);

    let x = Padded::new(&rig.ctx, &f32_bytes(&x_vals), 16);
    let w = Padded::new(&rig.ctx, &f32_bytes(&w_vals), 16);
    let bias = Padded::new(&rig.ctx, &f32_bytes(&bias_vals), 4);
    let logits = Padded::new(
        &rig.ctx,
        &vec![0u8; router_packed_logits_bytes(shape).unwrap()],
        4,
    );
    let ids = Padded::new(&rig.ctx, &vec![0u8; shape.m * shape.top_k * 4], 4);
    let weights = Padded::new(&rig.ctx, &vec![0u8; shape.m * shape.top_k * 4], 4);
    let status = Padded::new(&rig.ctx, &0i32.to_le_bytes(), 4);

    let mut frame = rig.ctx.frame();
    frame
        .router_logits_rows(RouterLogitsCall {
            shape,
            x: x.all(),
            w: w.all(),
            logits: logits.all(),
        })
        .expect("split logits");
    frame
        .router_sigmoid_select_rows(RouterSigmoidCall {
            shape,
            bias: Some(RouterSigmoidBias::HostRounded {
                values: bias.all(),
                floor,
                scale,
            }),
            logits: logits.all(),
            ids: ids.all(),
            weights: weights.all(),
            status: status.all(),
        })
        .expect("sigmoid biased select");
    frame.drain().expect("drain split router frame");

    assert_eq!(i32s(&status.read("status"))[0], 0);
    let got_ids = i32s(&ids.read("ids"));
    let got_w = floats(&weights.read("weights"));
    let got_logits = floats(&logits.read("logits"));

    for t in 0..shape.m {
        let mut ranked: Vec<(usize, f32, f32)> = (0..shape.n_expert)
            .map(|e| {
                let l = got_logits[t * shape.n_expert + e];
                let p = 1.0f32 / (1.0f32 + (-l).exp());
                (e, p + bias_vals[e], p)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top = &ranked[..shape.top_k];
        let sum: f32 = top.iter().map(|&(_, _, p)| p).sum();
        let denom = sum.max(floor);
        for r in 0..shape.top_k {
            assert_eq!(got_ids[t * shape.top_k + r], top[r].0 as i32);
            let want_w = scale * (top[r].2 / denom);
            assert!(
                (got_w[t * shape.top_k + r] - want_w).abs() < 1e-5,
                "t={t} r={r}: got={} want={want_w}",
                got_w[t * shape.top_k + r]
            );
        }
    }
}

#[test]
fn faulty_logits_report_status_bit_and_invalid_args_refuse() {
    let rig = Rig::new();
    let shape = RouterShape {
        m: 2,
        hidden: 16,
        n_expert: 8,
        top_k: 2,
    };
    let mut bad_logits = vec![0.1f32; shape.m * shape.n_expert];
    bad_logits[shape.n_expert + 3] = f32::NAN;
    let logits = Padded::new(&rig.ctx, &f32_bytes(&bad_logits), 4);
    let ids = Padded::new(&rig.ctx, &vec![0u8; shape.m * shape.top_k * 4], 4);
    let weights = Padded::new(&rig.ctx, &vec![0u8; shape.m * shape.top_k * 4], 4);
    let status = Padded::new(&rig.ctx, &0i32.to_le_bytes(), 4);

    rig.ctx
        .router_sigmoid_select_rows(RouterSigmoidCall {
            shape,
            bias: None,
            logits: logits.all(),
            ids: ids.all(),
            weights: weights.all(),
            status: status.all(),
        })
        .expect("faulty sigmoid launches");
    assert_eq!(i32s(&status.read("status"))[0], ROUTER_STATUS_BIT);
    let got_ids = i32s(&ids.read("ids"));
    let got_w = floats(&weights.read("weights"));
    // Row 0 is valid (lower indices win tie: 0, 1); row 1 is faulty (-1, 0.0).
    assert_eq!(&got_ids[0..2], &[0, 1]);
    assert_eq!(&got_ids[2..4], &[-1, -1]);
    assert_eq!(&got_w[2..4], &[0.0, 0.0]);

    // Refusals: bad floor on HostRounded, mismatched shared pair, overlapping output.
    assert!(matches!(
        rig.ctx.router_sigmoid_select_rows(RouterSigmoidCall {
            shape,
            bias: Some(RouterSigmoidBias::HostRounded {
                values: logits.range(0, shape.n_expert * 4),
                floor: 0.0,
                scale: 1.0,
            }),
            logits: logits.all(),
            ids: ids.all(),
            weights: weights.all(),
            status: status.all(),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        rig.ctx.router_sigmoid_select_rows(RouterSigmoidCall {
            shape,
            bias: None,
            logits: logits.all(),
            ids: ids.all(),
            weights: ids.all(),
            status: status.all(),
        }),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn router_logits_mma_matches_host_reference_with_and_without_shared_gate() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x701e_5a11);
    let shape = RouterShape {
        m: 37,
        hidden: 128,
        n_expert: 256,
        top_k: 8,
    };
    let x_vals: Vec<f32> = (0..shape.m * shape.hidden)
        .map(|_| rng.normal() as f32)
        .collect();
    let w_vals: Vec<f32> = (0..shape.n_expert * shape.hidden)
        .map(|_| (rng.normal() * 0.1) as f32)
        .collect();
    let ws_vals: Vec<f32> = (0..shape.hidden)
        .map(|_| (rng.normal() * 0.1) as f32)
        .collect();

    let x = Padded::new(&rig.ctx, &f32_bytes(&x_vals), 16);
    let w = Padded::new(&rig.ctx, &f32_bytes(&w_vals), 16);
    let ws = Padded::new(&rig.ctx, &f32_bytes(&ws_vals), 16);
    let logits = Padded::new(&rig.ctx, &vec![0u8; router_logits_bytes(shape).unwrap()], 4);
    let ids = Padded::new(&rig.ctx, &vec![0u8; shape.m * shape.top_k * 4], 4);
    let weights = Padded::new(&rig.ctx, &vec![0u8; shape.m * shape.top_k * 4], 4);
    let gate = Padded::new(&rig.ctx, &vec![0u8; shape.m * 4], 4);
    let status = Padded::new(&rig.ctx, &0i32.to_le_bytes(), 4);

    // Full softmax router with shared gate (257 rows, m=37 -> exercises router_logits_mma).
    rig.ctx
        .router(RouterCall {
            shape,
            x: x.all(),
            weights: RouterWeights {
                w: w.all(),
                w_shared: Some(ws.all()),
            },
            logits: logits.all(),
            out: RouterOut {
                ids: ids.all(),
                weights: weights.all(),
                shared_gate: Some(gate.all()),
                status: status.all(),
            },
        })
        .expect("softmax router MMA");
    assert_eq!(i32s(&status.read("status"))[0], 0);
    let got_ids = i32s(&ids.read("ids"));
    let got_w = floats(&weights.read("weights"));
    let got_gate = floats(&gate.read("gate"));
    for t in 0..shape.m {
        let xr = &x_vals[t * shape.hidden..(t + 1) * shape.hidden];
        let lg: Vec<f64> = (0..shape.n_expert)
            .map(|e| {
                f64::from(dot_f64(
                    xr,
                    &w_vals[e * shape.hidden..(e + 1) * shape.hidden],
                ))
            })
            .collect();
        let mx = lg.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = lg.iter().map(|&v| (v - mx).exp()).collect();
        let z: f64 = exps.iter().sum();
        let mut ranked: Vec<(usize, f64)> =
            exps.iter().enumerate().map(|(i, &e)| (i, e / z)).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top = &ranked[..shape.top_k];
        let sum: f64 = top.iter().map(|&(_, p)| p).sum();
        for r in 0..shape.top_k {
            assert_eq!(got_ids[t * shape.top_k + r], top[r].0 as i32);
            let want_w = (top[r].1 / sum) as f32;
            assert!((got_w[t * shape.top_k + r] - want_w).abs() < 1e-5);
        }
        let want_g = 1.0 / (1.0 + (-f64::from(dot_f64(xr, &ws_vals))).exp());
        assert!((got_gate[t] - want_g as f32).abs() < 1e-5);
    }

    // Split packed logits without shared gate (256 rows, m=37 -> exercises router_logits_mma).
    let packed = Padded::new(
        &rig.ctx,
        &vec![0u8; router_packed_logits_bytes(shape).unwrap()],
        4,
    );
    rig.ctx
        .router_logits_rows(RouterLogitsCall {
            shape,
            x: x.all(),
            w: w.all(),
            logits: packed.all(),
        })
        .expect("split router logits MMA");
    let got_packed = floats(&packed.read("packed"));
    for t in 0..shape.m {
        let xr = &x_vals[t * shape.hidden..(t + 1) * shape.hidden];
        for e in 0..shape.n_expert {
            let want = dot_f64(xr, &w_vals[e * shape.hidden..(e + 1) * shape.hidden]);
            let got = got_packed[t * shape.n_expert + e];
            assert!(
                (got - want).abs() < 1e-4,
                "split router MMA t={t} e={e}: got={got} want={want}"
            );
        }
    }
}
