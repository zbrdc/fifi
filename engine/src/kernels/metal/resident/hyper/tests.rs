//! Device tests on Metal for `hyper_read`, `hyper_apply`, and `hyper_mix_apply`.

use half::{bf16, f16};

use super::{
    HyperApplyCall, HyperDtype, HyperMixApplyCall, HyperReadCall, HyperScratch, HyperShape,
    HyperWeights, read_bytes,
};
use crate::EngError;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats, sentinel};

fn spread(rng: &mut Rng, scale: f32) -> f32 {
    (rng.normal() / 3.0) as f32 * scale
}

fn spread_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| spread(rng, scale)).collect()
}

fn close(got: f32, want: f32, tol: f32) -> bool {
    got.is_finite() && (got - want).abs() <= tol * want.abs().max(1.0)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn encode_f16(values: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut exact = Vec::with_capacity(values.len());
    for &v in values {
        let h = f16::from_f32(v);
        bytes.extend_from_slice(&h.to_bits().to_le_bytes());
        exact.push(f64::from(h.to_f32()));
    }
    (bytes, exact)
}

fn encode_bf16(values: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut exact = Vec::with_capacity(values.len());
    for &v in values {
        let h = bf16::from_f32(v);
        bytes.extend_from_slice(&h.to_bits().to_le_bytes());
        exact.push(f64::from(h.to_f32()));
    }
    (bytes, exact)
}

fn encode_q80(values: &[f32]) -> (Vec<u8>, Vec<f64>) {
    assert!(values.len().is_multiple_of(32));
    let mut bytes = Vec::with_capacity((values.len() / 32) * 34);
    let mut exact = Vec::with_capacity(values.len());
    for chunk in values.as_chunks::<32>().0 {
        let peak = chunk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let scale = f16::from_f32(if peak == 0.0 { 1.0 } else { peak / 127.0 });
        let scale_f32 = scale.to_f32();
        bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
        for &v in chunk {
            let q = (v / scale_f32).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            exact.push(f64::from(scale_f32) * f64::from(q));
        }
    }
    (bytes, exact)
}

fn encode_weights(values: &[f32], dtype: HyperDtype, is_matrix: bool) -> (Vec<u8>, Vec<f64>) {
    match (dtype, is_matrix) {
        (HyperDtype::F16, _) => encode_f16(values),
        (HyperDtype::Bf16, _) => encode_bf16(values),
        (HyperDtype::Q80AndF16, false) => encode_f16(values),
        (HyperDtype::Q80AndF16, true) => encode_q80(values),
    }
}

struct HyperRefInput<'a> {
    x: &'a [f32],
    norm_w: &'a [f64],
    down: &'a [f64],
    up: &'a [f64],
    inject: Option<&'a [f64]>,
    eps: f32,
}

struct HyperRefOut {
    normed: Vec<f32>,
    low: Vec<f32>,
    mix: Vec<f32>,
    mixed: Vec<f32>,
    gate: Option<Vec<f32>>,
}

fn hyper_read_ref(shape: HyperShape, input: HyperRefInput<'_>) -> HyperRefOut {
    let width = shape.branches * shape.hidden;
    let mut normed = vec![0.0f64; shape.m * width];
    let mut low = vec![0.0f64; shape.m * shape.rank];
    let mut mix = vec![0.0f64; shape.m * width];
    let mut mixed = vec![0.0f64; shape.m * shape.hidden];
    let mut gate = input.inject.map(|_| vec![0.0f64; shape.m * shape.branches]);
    let bf = shape.branches as f64;

    for t in 0..shape.m {
        for b in 0..shape.branches {
            let off = t * width + b * shape.hidden;
            let row = &input.x[off..off + shape.hidden];
            let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let denom = (sum_sq / shape.hidden as f64 + f64::from(input.eps)).sqrt();
            for d in 0..shape.hidden {
                let w = input.norm_w[b * shape.hidden + d];
                normed[off + d] = f64::from(row[d]) * (1.0 + w) / denom;
            }
        }
        let n_row = &normed[t * width..(t + 1) * width];
        for r in 0..shape.rank {
            let w_row = &input.down[r * width..(r + 1) * width];
            let dot: f64 = w_row.iter().zip(n_row).map(|(w, x)| w * x).sum();
            let scaled = dot / bf;
            low[t * shape.rank + r] = scaled * sigmoid(scaled);
        }
        if let (Some(inject), Some(g_out)) = (input.inject, gate.as_mut()) {
            for b in 0..shape.branches {
                let w_row = &inject[b * width..(b + 1) * width];
                let dot: f64 = w_row.iter().zip(n_row).map(|(w, x)| w * x).sum();
                g_out[t * shape.branches + b] = 2.0 * sigmoid(dot / bf);
            }
        }
        let l_row = &low[t * shape.rank..(t + 1) * shape.rank];
        for d in 0..shape.hidden {
            let mut sum = 0.0f64;
            for b in 0..shape.branches {
                let row = b * shape.hidden + d;
                let w_row = &input.up[row * shape.rank..(row + 1) * shape.rank];
                let dot: f64 = w_row.iter().zip(l_row).map(|(w, l)| w * l).sum();
                let at = t * width + row;
                mix[at] = dot;
                sum += sigmoid(dot) * normed[at];
            }
            mixed[t * shape.hidden + d] = sum / bf;
        }
    }

    HyperRefOut {
        normed: normed.into_iter().map(|v| v as f32).collect(),
        low: low.into_iter().map(|v| v as f32).collect(),
        mix: mix.into_iter().map(|v| v as f32).collect(),
        mixed: mixed.into_iter().map(|v| v as f32).collect(),
        gate: gate.map(|g| g.into_iter().map(|v| v as f32).collect()),
    }
}

fn assert_slice_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(close(g, w, tol), "{label}[{i}]: got {g} want {w}");
    }
}

#[test]
fn hyper_read_matches_host_reference_across_f16_bf16_and_q80() {
    let rig = Rig::new();
    let mut rng = Rng::new(17);
    let eps = 1e-6f32;
    let cases = [
        (
            "f16",
            HyperDtype::F16,
            HyperShape {
                m: 3,
                branches: 4,
                hidden: 300,
                rank: 64,
            },
            true,
        ),
        (
            "bf16",
            HyperDtype::Bf16,
            HyperShape {
                m: 2,
                branches: 4,
                hidden: 256,
                rank: 32,
            },
            false,
        ),
        (
            "q80",
            HyperDtype::Q80AndF16,
            HyperShape {
                m: 2,
                branches: 4,
                hidden: 128,
                rank: 64,
            },
            true,
        ),
    ];

    for (tag, dtype, shape, with_inject) in cases {
        let width = shape.branches * shape.hidden;
        let need = read_bytes(shape, dtype).expect("read_bytes");
        let x = spread_vec(&mut rng, shape.m * width, 1.0);
        let (norm_b, norm_f) = encode_weights(&spread_vec(&mut rng, width, 0.25), dtype, false);
        let (down_b, down_f) =
            encode_weights(&spread_vec(&mut rng, shape.rank * width, 0.15), dtype, true);
        let (up_b, up_f) =
            encode_weights(&spread_vec(&mut rng, width * shape.rank, 0.15), dtype, true);
        let inj_pair = with_inject.then(|| {
            encode_weights(
                &spread_vec(&mut rng, shape.branches * width, 0.15),
                dtype,
                false,
            )
        });
        let want = hyper_read_ref(
            shape,
            HyperRefInput {
                x: &x,
                norm_w: &norm_f,
                down: &down_f,
                up: &up_f,
                inject: inj_pair.as_ref().map(|(_, f)| f.as_slice()),
                eps,
            },
        );

        let x_buf = Padded::new(&rig.ctx, &f32_bytes(&x), 0);
        let norm_buf = Padded::new(&rig.ctx, &norm_b, 0);
        let down_buf = Padded::new(&rig.ctx, &down_b, 0);
        let up_buf = Padded::new(&rig.ctx, &up_b, 0);
        let inj_buf = inj_pair.as_ref().map(|(b, _)| Padded::new(&rig.ctx, b, 0));
        let normed_buf = Padded::new(&rig.ctx, &sentinel(need.normed), 0);
        let low_buf = Padded::new(&rig.ctx, &sentinel(need.low), 0);
        let mix_buf = Padded::new(&rig.ctx, &sentinel(need.mix), 0);
        let mixed_buf = Padded::new(&rig.ctx, &sentinel(need.mixed), 0);
        let gate_buf = with_inject.then(|| Padded::new(&rig.ctx, &sentinel(need.gate), 0));

        rig.ctx
            .hyper_read(HyperReadCall {
                shape,
                eps,
                x: x_buf.all(),
                weights: HyperWeights {
                    dtype,
                    norm: norm_buf.all(),
                    down: down_buf.all(),
                    up: up_buf.all(),
                    inject: inj_buf.as_ref().map(Padded::all),
                },
                scratch: HyperScratch {
                    normed: normed_buf.all(),
                    low: low_buf.all(),
                    mix: mix_buf.all(),
                },
                mixed: mixed_buf.all(),
                gate: gate_buf.as_ref().map(Padded::all),
            })
            .expect("hyper_read");

        assert_eq!(x_buf.read("x"), f32_bytes(&x));
        let tol = 3e-4;
        assert_slice_close(
            &format!("{tag}.normed"),
            &floats(&normed_buf.read("normed")),
            &want.normed,
            tol,
        );
        assert_slice_close(
            &format!("{tag}.low"),
            &floats(&low_buf.read("low")),
            &want.low,
            tol,
        );
        assert_slice_close(
            &format!("{tag}.mix"),
            &floats(&mix_buf.read("mix")),
            &want.mix,
            tol,
        );
        assert_slice_close(
            &format!("{tag}.mixed"),
            &floats(&mixed_buf.read("mixed")),
            &want.mixed,
            tol,
        );
        if let (Some(g_buf), Some(g_want)) = (gate_buf.as_ref(), want.gate.as_ref()) {
            assert_slice_close(
                &format!("{tag}.gate"),
                &floats(&g_buf.read("gate")),
                g_want,
                tol,
            );
        }
    }
}

#[test]
fn hyper_apply_updates_residual_in_place_like_host() {
    let rig = Rig::new();
    let mut rng = Rng::new(31);
    let shape = HyperShape {
        m: 3,
        branches: 4,
        hidden: 300,
        rank: 64,
    };
    let width = shape.branches * shape.hidden;
    let x = spread_vec(&mut rng, shape.m * width, 1.5);
    let gate = spread_vec(&mut rng, shape.m * shape.branches, 1.0);
    let block = spread_vec(&mut rng, shape.m * shape.hidden, 1.2);
    let mut want = x.clone();
    for t in 0..shape.m {
        for b in 0..shape.branches {
            let g = f64::from(gate[t * shape.branches + b]);
            for d in 0..shape.hidden {
                let idx = t * width + b * shape.hidden + d;
                want[idx] = (f64::from(x[idx]) + g * f64::from(block[t * shape.hidden + d])) as f32;
            }
        }
    }
    let x_buf = Padded::new(&rig.ctx, &f32_bytes(&x), 0);
    let gate_buf = Padded::new(&rig.ctx, &f32_bytes(&gate), 0);
    let block_buf = Padded::new(&rig.ctx, &f32_bytes(&block), 0);
    rig.ctx
        .hyper_apply(HyperApplyCall {
            shape,
            x: x_buf.all(),
            gate: gate_buf.all(),
            block: block_buf.all(),
        })
        .expect("hyper_apply");
    assert_eq!(gate_buf.read("gate"), f32_bytes(&gate));
    assert_eq!(block_buf.read("block"), f32_bytes(&block));
    assert_slice_close("hyper_apply.x", &floats(&x_buf.read("x")), &want, 1e-5);
}

#[test]
fn hyper_mix_apply_mixes_streams_and_adds_gated_block() {
    let rig = Rig::new();
    let mut rng = Rng::new(43);
    let shape = HyperShape {
        m: 3,
        branches: 4,
        hidden: 300,
        rank: 64,
    };
    let width = shape.branches * shape.hidden;
    let x = spread_vec(&mut rng, shape.m * width, 1.5);
    let mix = spread_vec(&mut rng, shape.m * shape.branches * shape.branches, 0.5);
    let gate = spread_vec(&mut rng, shape.m * shape.branches, 1.0);
    let block = spread_vec(&mut rng, shape.m * shape.hidden, 1.2);
    let mut want = vec![0.0f32; shape.m * width];
    for t in 0..shape.m {
        for dst in 0..shape.branches {
            for d in 0..shape.hidden {
                let mut acc = 0.0f64;
                for src in 0..shape.branches {
                    let xv = f64::from(x[t * width + src * shape.hidden + d]);
                    let mv = f64::from(
                        mix[t * shape.branches * shape.branches + dst + src * shape.branches],
                    );
                    acc += xv * mv;
                }
                acc += f64::from(block[t * shape.hidden + d])
                    * f64::from(gate[t * shape.branches + dst]);
                want[t * width + dst * shape.hidden + d] = acc as f32;
            }
        }
    }
    let x_buf = Padded::new(&rig.ctx, &f32_bytes(&x), 0);
    let out_buf = Padded::new(&rig.ctx, &sentinel(shape.m * width * 4), 0);
    let mix_buf = Padded::new(&rig.ctx, &f32_bytes(&mix), 0);
    let gate_buf = Padded::new(&rig.ctx, &f32_bytes(&gate), 0);
    let block_buf = Padded::new(&rig.ctx, &f32_bytes(&block), 0);
    rig.ctx
        .hyper_mix_apply(HyperMixApplyCall {
            shape,
            x: x_buf.all(),
            out: out_buf.all(),
            mix: mix_buf.all(),
            gate: gate_buf.all(),
            block: block_buf.all(),
        })
        .expect("hyper_mix_apply");
    assert_eq!(x_buf.read("x"), f32_bytes(&x));
    assert_eq!(mix_buf.read("mix"), f32_bytes(&mix));
    assert_eq!(gate_buf.read("gate"), f32_bytes(&gate));
    assert_eq!(block_buf.read("block"), f32_bytes(&block));
    assert_slice_close(
        "hyper_mix_apply.out",
        &floats(&out_buf.read("out")),
        &want,
        2e-5,
    );
}

#[test]
fn refuses_invalid_hyper_arguments_without_latching_terminal() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let buf = Padded::new(ctx, &sentinel(8192), 0);
    let out = Padded::new(ctx, &sentinel(8192), 0);
    let shape = HyperShape {
        m: 1,
        branches: 4,
        hidden: 32,
        rank: 32,
    };
    let expect_msg = |res: Result<(), EngError>, needle: &str| {
        let err = res.expect_err("expected BadRequest");
        let text = err.describe();
        assert!(
            matches!(err, EngError::BadRequest(_)) && text.contains(needle),
            "expected BadRequest containing {needle:?}, got {text}"
        );
    };

    expect_msg(
        ctx.hyper_read(HyperReadCall {
            shape,
            eps: 1e-6,
            x: buf.range(0, 512),
            weights: HyperWeights {
                dtype: HyperDtype::F16,
                norm: buf.range(512, 256),
                down: buf.range(1024, 8192 - 1024),
                up: buf.range(1024, 8192 - 1024),
                inject: Some(buf.range(512, 1024)),
            },
            scratch: HyperScratch {
                normed: out.range(0, 512),
                low: out.range(512, 128),
                mix: out.range(640, 512),
            },
            mixed: out.range(1152, 128),
            gate: None,
        }),
        "inject and gate",
    );
    expect_msg(
        ctx.hyper_read(HyperReadCall {
            shape,
            eps: -1e-6,
            x: buf.range(0, 512),
            weights: HyperWeights {
                dtype: HyperDtype::F16,
                norm: buf.range(512, 256),
                down: buf.range(1024, 8192 - 1024),
                up: buf.range(1024, 8192 - 1024),
                inject: None,
            },
            scratch: HyperScratch {
                normed: out.range(0, 512),
                low: out.range(512, 128),
                mix: out.range(640, 512),
            },
            mixed: out.range(1152, 128),
            gate: None,
        }),
        "eps",
    );
    expect_msg(
        ctx.hyper_read(HyperReadCall {
            shape: HyperShape { rank: 30, ..shape },
            eps: 1e-6,
            x: buf.range(0, 512),
            weights: HyperWeights {
                dtype: HyperDtype::Q80AndF16,
                norm: buf.range(512, 256),
                down: buf.range(1024, 8192 - 1024),
                up: buf.range(1024, 8192 - 1024),
                inject: None,
            },
            scratch: HyperScratch {
                normed: out.range(0, 512),
                low: out.range(512, 128),
                mix: out.range(640, 512),
            },
            mixed: out.range(1152, 128),
            gate: None,
        }),
        "multiples of 32",
    );
    let large = Padded::new(ctx, &sentinel(16_384), 0);
    expect_msg(
        ctx.hyper_read(HyperReadCall {
            shape,
            eps: 1e-6,
            x: buf.range(0, 512),
            weights: HyperWeights {
                dtype: HyperDtype::F16,
                norm: buf.range(512, 256),
                down: large.range(0, 8192),
                up: large.range(8192, 8192),
                inject: None,
            },
            scratch: HyperScratch {
                normed: out.range(0, 512),
                low: out.range(512, 128),
                mix: out.range(640, 512),
            },
            mixed: buf.range(0, 128),
            gate: None,
        }),
        "overlaps",
    );
    expect_msg(
        ctx.hyper_mix_apply(HyperMixApplyCall {
            shape,
            x: out.range(0, 512),
            out: out.range(0, 512),
            mix: buf.range(0, 64),
            gate: buf.range(64, 16),
            block: buf.range(128, 128),
        }),
        "overlaps",
    );
    expect_msg(
        ctx.hyper_apply(HyperApplyCall {
            shape,
            x: out.range(0, 512),
            gate: out.range(0, 16),
            block: buf.range(0, 128),
        }),
        "overlaps",
    );
    assert_eq!(out.read("out untouched"), sentinel(8192));
    expect_msg(
        super::check_grid([256, 4096 / 8, 32_768]),
        "exceeds u32::MAX",
    );
    expect_msg(super::check_grid([128, 1024, 32_768]), "exceeds u32::MAX");

    let x_ok = Padded::new(ctx, &f32_bytes(&[1.0f32; 128]), 0);
    let gate_ok = Padded::new(ctx, &f32_bytes(&[0.5f32; 4]), 0);
    let block_ok = Padded::new(ctx, &f32_bytes(&[2.0f32; 32]), 0);
    ctx.hyper_apply(HyperApplyCall {
        shape,
        x: x_ok.all(),
        gate: gate_ok.all(),
        block: block_ok.all(),
    })
    .expect("valid hyper_apply after refusals must succeed");
}
