//! Device tests for the Metal resident MoE combine kernel.

use super::*;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats};

fn combine_host(
    res: &[f32],
    down: &[f32],
    weights: &[f32],
    shared: Option<(&[f32], &[f32])>,
    shape: CombineShape,
) -> Vec<f32> {
    let mut out = vec![0.0f32; shape.m * shape.n];
    for t in 0..shape.m {
        for j in 0..shape.n {
            let mut s = weights[t * shape.top_k] * down[t * shape.top_k * shape.ld_down + j];
            for i in 1..shape.top_k {
                s += weights[t * shape.top_k + i] * down[(t * shape.top_k + i) * shape.ld_down + j];
            }
            if let Some((gate, sh)) = shared {
                s += gate[t] * sh[t * shape.n + j];
            }
            out[t * shape.n + j] = res[t * shape.n + j] + s;
        }
    }
    out
}

#[test]
fn combine_matches_host_with_and_without_shared_and_in_place() {
    let rig = Rig::new();
    let mut rng = Rng::new(0xc0ab_14e0);
    for &(m, n, top_k, ld_down) in &[(1, 64, 4, 64), (4, 256, 8, 272), (3, 1024, 10, 1024)] {
        let shape = CombineShape {
            m,
            n,
            top_k,
            ld_down,
        };
        let res_vals: Vec<f32> = (0..m * n).map(|_| rng.normal() as f32).collect();
        let down_len = (m * top_k - 1) * ld_down + n;
        let down_vals: Vec<f32> = (0..down_len).map(|_| rng.normal() as f32).collect();
        let w_vals: Vec<f32> = (0..m * top_k)
            .map(|_| (rng.normal() * 0.25) as f32)
            .collect();
        let gate_vals: Vec<f32> = (0..m).map(|_| 0.3 + 0.1 * rng.normal() as f32).collect();
        let sh_vals: Vec<f32> = (0..m * n).map(|_| rng.normal() as f32).collect();

        let res = Padded::new(&rig.ctx, &f32_bytes(&res_vals), 16);
        let down = Padded::new(&rig.ctx, &f32_bytes(&down_vals), 32);
        let weights = Padded::new(&rig.ctx, &f32_bytes(&w_vals), 4);
        let gate = Padded::new(&rig.ctx, &f32_bytes(&gate_vals), 8);
        let sh = Padded::new(&rig.ctx, &f32_bytes(&sh_vals), 16);
        let out = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; m * n]), 16);

        // 1. Out-of-place with shared expert.
        rig.ctx
            .moe_combine(CombineCall {
                shape,
                res: res.all(),
                down: down.all(),
                weights: weights.all(),
                shared: Some(SharedTerm {
                    gate: gate.all(),
                    row: sh.all(),
                }),
                out: CombineOut::To(out.all()),
            })
            .expect("combine with shared");
        let got_shared = floats(&out.read("shared out"));
        let want_shared = combine_host(
            &res_vals,
            &down_vals,
            &w_vals,
            Some((&gate_vals, &sh_vals)),
            shape,
        );
        assert_eq!(got_shared.len(), want_shared.len());
        for (i, (&g, &w)) in got_shared.iter().zip(&want_shared).enumerate() {
            assert!((g - w).abs() <= 1e-5, "shared[{i}]: got={g} want={w}");
        }

        // 2. Out-of-place without shared expert, then in-place must match bit-for-bit.
        rig.ctx
            .moe_combine(CombineCall {
                shape,
                res: res.all(),
                down: down.all(),
                weights: weights.all(),
                shared: None,
                out: CombineOut::To(out.all()),
            })
            .expect("combine without shared");
        let got_plain = floats(&out.read("plain out"));
        let want_plain = combine_host(&res_vals, &down_vals, &w_vals, None, shape);
        for (i, (&g, &w)) in got_plain.iter().zip(&want_plain).enumerate() {
            assert!((g - w).abs() <= 1e-5, "plain[{i}]: got={g} want={w}");
        }

        rig.ctx
            .moe_combine(CombineCall {
                shape,
                res: res.all(),
                down: down.all(),
                weights: weights.all(),
                shared: None,
                out: CombineOut::InPlace,
            })
            .expect("combine in-place");
        assert_eq!(floats(&res.read("in-place")), got_plain);
    }
}

#[test]
fn combine_propagates_nan_and_refuses_bad_shapes_and_overlaps() {
    let rig = Rig::new();
    let shape = CombineShape {
        m: 1,
        n: 16,
        top_k: 2,
        ld_down: 16,
    };
    let res = Padded::new(&rig.ctx, &f32_bytes(&[1.0; 16]), 0);
    let mut down_vals = vec![2.0f32; 32];
    down_vals[5] = f32::NAN;
    let down = Padded::new(&rig.ctx, &f32_bytes(&down_vals), 0);
    let weights = Padded::new(&rig.ctx, &f32_bytes(&[0.0f32, 0.5f32]), 0);
    let out = Padded::new(&rig.ctx, &f32_bytes(&[0.0; 16]), 0);

    rig.ctx
        .moe_combine(CombineCall {
            shape,
            res: res.all(),
            down: down.all(),
            weights: weights.all(),
            shared: None,
            out: CombineOut::To(out.all()),
        })
        .expect("nan combine");
    assert!(floats(&out.read("nan out"))[5].is_nan());

    // Refusals: n not multiple of 4, out overlaps down, misaligned out.
    assert!(matches!(
        rig.ctx.moe_combine(CombineCall {
            shape: CombineShape {
                n: 6,
                ld_down: 8,
                ..shape
            },
            res: res.all(),
            down: down.all(),
            weights: weights.all(),
            shared: None,
            out: CombineOut::To(out.all()),
        }),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        rig.ctx.moe_combine(CombineCall {
            shape,
            res: res.all(),
            down: down.all(),
            weights: weights.all(),
            shared: None,
            out: CombineOut::To(down.range(0, 16 * 4)),
        }),
        Err(EngError::BadRequest(_))
    ));
}
