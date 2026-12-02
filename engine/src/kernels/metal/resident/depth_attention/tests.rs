//! Device tests for the Metal resident depth-attention stream kernels.

use super::*;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats};

const QUIET_NAN_BITS: u32 = 0x7fc0_0000;

fn rms_norm_host(row: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let scale = (ss / row.len() as f64 + f64::from(eps)).sqrt().recip();
    row.iter().map(|&v| (f64::from(v) * scale) as f32).collect()
}

#[allow(clippy::too_many_arguments)]
fn mix_host(
    state: &[f32],
    first_block: usize,
    blocks: usize,
    width: usize,
    query: Option<&[f32]>,
    gamma: Option<&[f32]>,
    mix_eps: f32,
    norm_eps: f32,
) -> Vec<f32> {
    let mut out = if let Some(query) = query {
        let current = rms_norm_host(&state[..width], mix_eps);
        let mut rows: Vec<&[f32]> = (first_block..blocks)
            .rev()
            .map(|b| &state[(b + 1) * width..(b + 2) * width])
            .collect();
        rows.push(&current);
        let inv_sqrt = (width as f64).sqrt().recip();
        let scores: Vec<f64> = rows
            .iter()
            .map(|r| {
                let dot: f64 = r
                    .iter()
                    .zip(query)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                dot * inv_sqrt
            })
            .collect();
        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|&s| (s - peak).exp()).collect();
        let mass: f64 = weights.iter().sum();
        let mut mixed = vec![0.0f64; width];
        for (w, r) in weights.iter().zip(&rows) {
            for (dst, &v) in mixed.iter_mut().zip(*r) {
                *dst += w * f64::from(v);
            }
        }
        mixed.into_iter().map(|v| (v / mass) as f32).collect()
    } else {
        state[..width].to_vec()
    };
    if let Some(gamma) = gamma {
        let normed = rms_norm_host(&out, norm_eps);
        out = normed
            .iter()
            .zip(gamma)
            .map(|(&v, &g)| (f64::from(v) * f64::from(g)) as f32)
            .collect();
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn mix_seal_add_and_norm_match_host_reference_across_widths() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x51a7_d3e7);
    for &(width, blocks, first_block) in &[(1, 0, 0), (37, 3, 1), (256, 8, 0), (1024, 15, 4)] {
        let n_rows = blocks + 2;
        let mut state_vals: Vec<f32> = (0..n_rows * width).map(|_| rng.normal() as f32).collect();
        // Seal rows 0..blocks as RMS-normed rows so inputs mirror realistic stream states.
        for b in 0..blocks {
            let start = (b + 1) * width;
            let normed = rms_norm_host(&state_vals[start..start + width], 1e-5);
            state_vals[start..start + width].copy_from_slice(&normed);
        }
        let query_vals: Vec<f32> = (0..width).map(|_| (rng.normal() * 0.25) as f32).collect();
        let gamma_vals: Vec<f32> = (0..width)
            .map(|_| (1.0 + 0.1 * rng.normal()) as f32)
            .collect();
        let next_vals: Vec<f32> = (0..width).map(|_| rng.normal() as f32).collect();
        let add_vals: Vec<f32> = (0..width).map(|_| rng.normal() as f32).collect();

        let state = Padded::new(&rig.ctx, &f32_bytes(&state_vals), 4);
        let query = Padded::new(&rig.ctx, &f32_bytes(&query_vals), 8);
        let gamma = Padded::new(&rig.ctx, &f32_bytes(&gamma_vals), 12);
        let out = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
        let health = Padded::new(&rig.ctx, &f32_bytes(&[0.0]), 4);

        // 1. Mix with query only.
        rig.ctx
            .depth_attention_mix(
                MixCall {
                    state: state.range(0, (blocks + 1) * width * F32),
                    query: query.all(),
                    out: out.all(),
                    health: health.all(),
                },
                MixShape {
                    first_block,
                    blocks,
                    width,
                    eps: 1e-5,
                },
            )
            .expect("depth mix");
        let got = floats(&out.read("mix out"));
        let want = mix_host(
            &state_vals,
            first_block,
            blocks,
            width,
            Some(&query_vals),
            None,
            1e-5,
            1.0,
        );
        assert!(
            max_abs_diff(&got, &want) < 1e-5,
            "width={width} blocks={blocks} diff={}",
            max_abs_diff(&got, &want)
        );
        assert_eq!(floats(&health.read("health"))[0].to_bits(), 0);

        // 2. Mix with query + fused gamma norm.
        rig.ctx
            .depth_attention_mix_states(
                MixStatesCall {
                    state: state.range(0, (blocks + 1) * width * F32),
                    query: Some(query.all()),
                    gamma: Some(gamma.all()),
                    out: out.all(),
                    health: health.all(),
                },
                MixStatesShape {
                    first_block,
                    blocks,
                    width,
                    out_stride: width,
                    mix_eps: 1e-5,
                    norm_eps: 1e-6,
                },
                States::one(blocks + 1),
            )
            .expect("depth mix + gamma");
        let got_gamma = floats(&out.read("mix gamma out"));
        let want_gamma = mix_host(
            &state_vals,
            first_block,
            blocks,
            width,
            Some(&query_vals),
            Some(&gamma_vals),
            1e-5,
            1e-6,
        );
        assert!(
            max_abs_diff(&got_gamma, &want_gamma) < 2e-5,
            "gamma width={width} diff={}",
            max_abs_diff(&got_gamma, &want_gamma)
        );

        // 3. Mix with query=None (raw current copy) + gamma=None.
        rig.ctx
            .depth_attention_mix_states(
                MixStatesCall {
                    state: state.range(0, (blocks + 1) * width * F32),
                    query: None,
                    gamma: None,
                    out: out.all(),
                    health: health.all(),
                },
                MixStatesShape {
                    first_block,
                    blocks,
                    width,
                    out_stride: width,
                    mix_eps: 1e-5,
                    norm_eps: 1.0,
                },
                States::one(blocks + 1),
            )
            .expect("depth raw copy");
        let got_raw = floats(&out.read("raw out"));
        assert_eq!(got_raw, state_vals[..width]);

        // 4. Seal current row into sealed[blocks] and replace current with next.
        let next = Padded::new(&rig.ctx, &f32_bytes(&next_vals), 4);
        rig.ctx
            .depth_attention_seal(
                SealCall {
                    state: state.range(0, (blocks + 2) * width * F32),
                    next: next.all(),
                    health: health.all(),
                },
                StreamShape {
                    blocks,
                    width,
                    eps: 1e-5,
                },
            )
            .expect("depth seal");
        let after_seal = floats(&state.read("sealed state"));
        let want_sealed = rms_norm_host(&state_vals[..width], 1e-5);
        assert_eq!(&after_seal[..width], &next_vals[..]);
        assert!(
            max_abs_diff(
                &after_seal[(blocks + 1) * width..(blocks + 2) * width],
                &want_sealed
            ) < 1e-5
        );

        // 5. Add into current row.
        let addend = Padded::new(&rig.ctx, &f32_bytes(&add_vals), 8);
        rig.ctx
            .depth_attention_add(
                AddCall {
                    state: state.range(0, width * F32),
                    row: addend.all(),
                    health: health.all(),
                },
                width,
            )
            .expect("depth add");
        let after_add = floats(&state.read("added state"));
        let want_add: Vec<f32> = next_vals
            .iter()
            .zip(&add_vals)
            .map(|(&a, &b)| a + b)
            .collect();
        assert_eq!(&after_add[..width], &want_add[..]);

        // 6. Norm rows (two rows sharing one health word).
        let dst0 = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
        let dst1 = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 8);
        rig.ctx
            .depth_attention_norm_rows(
                &[
                    NormCall {
                        src: next.all(),
                        dst: dst0.all(),
                        health: health.all(),
                    },
                    NormCall {
                        src: addend.all(),
                        dst: dst1.all(),
                        health: health.all(),
                    },
                ],
                (width, 1e-5),
            )
            .expect("norm rows");
        assert!(
            max_abs_diff(
                &floats(&dst0.read("dst0")),
                &rms_norm_host(&next_vals, 1e-5)
            ) < 1e-5
        );
        assert!(max_abs_diff(&floats(&dst1.read("dst1")), &rms_norm_host(&add_vals, 1e-5)) < 1e-5);
        assert_eq!(floats(&health.read("final health"))[0].to_bits(), 0);
    }
}

#[test]
fn multi_state_and_mix_jobs_match_single_state_bit_for_bit() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x90b5_1122);
    let (width, blocks, stride, out_stride, n_states) = (192, 4, 7, 224, 3);
    let total_state_rows = (n_states - 1) * stride + (blocks + 1);
    let state_vals: Vec<f32> = (0..total_state_rows * width)
        .map(|_| rng.normal() as f32)
        .collect();
    let q0_vals: Vec<f32> = (0..width).map(|_| rng.normal() as f32).collect();
    let q1_vals: Vec<f32> = (0..width).map(|_| rng.normal() as f32).collect();

    let state = Padded::new(&rig.ctx, &f32_bytes(&state_vals), 0);
    let q0 = Padded::new(&rig.ctx, &f32_bytes(&q0_vals), 4);
    let q1 = Padded::new(&rig.ctx, &f32_bytes(&q1_vals), 8);
    let out_multi = Padded::new(
        &rig.ctx,
        &f32_bytes(&vec![0.0; (n_states - 1) * out_stride + width]),
        0,
    );
    let health = Padded::new(&rig.ctx, &f32_bytes(&[0.0]), 0);

    rig.ctx
        .depth_attention_mix_states(
            MixStatesCall {
                state: state.all(),
                query: Some(q0.all()),
                gamma: None,
                out: out_multi.all(),
                health: health.all(),
            },
            MixStatesShape {
                first_block: 1,
                blocks,
                width,
                out_stride,
                mix_eps: 1e-5,
                norm_eps: 1.0,
            },
            States {
                rows: n_states,
                stride,
            },
        )
        .expect("multi-state mix");
    let got_multi = floats(&out_multi.read("multi out"));

    for s in 0..n_states {
        let single_out = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
        rig.ctx
            .depth_attention_mix(
                MixCall {
                    state: state.range(s * stride * width * F32, (blocks + 1) * width * F32),
                    query: q0.all(),
                    out: single_out.all(),
                    health: health.all(),
                },
                MixShape {
                    first_block: 1,
                    blocks,
                    width,
                    eps: 1e-5,
                },
            )
            .expect("single mix");
        let got_single = floats(&single_out.read("single out"));
        assert_eq!(
            &got_multi[s * out_stride..s * out_stride + width],
            &got_single[..],
            "state {s} bit mismatch"
        );
    }

    // Batched mix_jobs: two jobs reading state 0 with different queries/extents.
    let job_out0 = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
    let job_out1 = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 8);
    rig.ctx
        .depth_attention_mix_jobs(
            &[
                MixJob {
                    state: state.range(0, (blocks + 1) * width * F32),
                    query: q0.all(),
                    out: job_out0.all(),
                    first_block: 1,
                    blocks,
                },
                MixJob {
                    state: state.range(stride * width * F32, 3 * width * F32),
                    query: q1.all(),
                    out: job_out1.all(),
                    first_block: 0,
                    blocks: 2,
                },
            ],
            &health.all(),
            (width, 1e-5),
        )
        .expect("mix jobs");
    assert_eq!(floats(&job_out0.read("job0")), got_multi[..width]);
    let ref1 = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
    rig.ctx
        .depth_attention_mix(
            MixCall {
                state: state.range(stride * width * F32, 3 * width * F32),
                query: q1.all(),
                out: ref1.all(),
                health: health.all(),
            },
            MixShape {
                first_block: 0,
                blocks: 2,
                width,
                eps: 1e-5,
            },
        )
        .expect("ref1");
    assert_eq!(floats(&job_out1.read("job1")), floats(&ref1.read("ref1")));
    assert_eq!(floats(&health.read("health"))[0].to_bits(), 0);
}

#[test]
fn non_finite_input_sets_quiet_nan_health_and_copy_preserves_exact_bits() {
    let rig = Rig::new();
    let width = 64;
    let mut bad_state = vec![1.0f32; 2 * width];
    bad_state[17] = f32::NAN;
    let state = Padded::new(&rig.ctx, &f32_bytes(&bad_state), 4);
    let query = Padded::new(&rig.ctx, &f32_bytes(&vec![0.5f32; width]), 4);
    let out = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0f32; width]), 4);
    let health = Padded::new(&rig.ctx, &f32_bytes(&[0.0f32]), 4);
    rig.ctx
        .depth_attention_mix(
            MixCall {
                state: state.all(),
                query: query.all(),
                out: out.all(),
                health: health.all(),
            },
            MixShape {
                first_block: 0,
                blocks: 1,
                width,
                eps: 1e-5,
            },
        )
        .expect("nan mix launches");
    assert_eq!(
        floats(&health.read("nan health"))[0].to_bits(),
        QUIET_NAN_BITS
    );

    // Bitwise copy preserves NaN payloads, signed zero and subnormals.
    let pattern_bits: Vec<u32> = vec![
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x7fc0_1234,
        0x7f80_0000,
        0xff80_0000,
        0x3f80_0000,
        0xbf80_0000,
    ];
    let src_bytes: Vec<u8> = pattern_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let src = Padded::new(&rig.ctx, &src_bytes, 4);
    let dst = Padded::new(&rig.ctx, &vec![0u8; src_bytes.len()], 8);
    rig.ctx
        .copy_device(src.all(), dst.all())
        .expect("copy_device");
    assert_eq!(dst.read("copied"), src_bytes);
}

#[test]
fn invalid_shapes_and_overlapping_ranges_refuse_before_dispatch() {
    let rig = Rig::new();
    let width = 32;
    let buf = Padded::new(&rig.ctx, &f32_bytes(&vec![1.0f32; 4 * width]), 0);
    let health = Padded::new(&rig.ctx, &f32_bytes(&[0.0f32]), 0);

    // Overlap: out aliases state.
    assert!(matches!(
        rig.ctx.depth_attention_mix(
            MixCall {
                state: buf.range(0, 2 * width * F32),
                query: buf.range(2 * width * F32, width * F32),
                out: buf.range(0, width * F32),
                health: health.all(),
            },
            MixShape {
                first_block: 0,
                blocks: 1,
                width,
                eps: 1e-5,
            },
        ),
        Err(EngError::BadRequest(_))
    ));

    // Invalid shape: first_block > blocks.
    assert!(matches!(
        rig.ctx.depth_attention_mix(
            MixCall {
                state: buf.range(0, 2 * width * F32),
                query: buf.range(2 * width * F32, width * F32),
                out: buf.range(3 * width * F32, width * F32),
                health: health.all(),
            },
            MixShape {
                first_block: 2,
                blocks: 1,
                width,
                eps: 1e-5,
            },
        ),
        Err(EngError::BadRequest(_))
    ));

    // Seal at MAX_BLOCKS refuses.
    assert!(matches!(
        rig.ctx.depth_attention_seal(
            SealCall {
                state: buf.range(0, 2 * width * F32),
                next: buf.range(2 * width * F32, width * F32),
                health: health.all(),
            },
            StreamShape {
                blocks: MAX_BLOCKS,
                width,
                eps: 1e-5,
            },
        ),
        Err(EngError::BadRequest(_))
    ));

    // Empty jobs refuses.
    assert!(matches!(
        rig.ctx
            .depth_attention_mix_jobs(&[], &health.all(), (width, 1e-5)),
        Err(EngError::BadRequest(_))
    ));

    // Empty norm_rows refuses.
    assert!(matches!(
        rig.ctx.depth_attention_norm_rows(&[], (width, 1e-5)),
        Err(EngError::BadRequest(_))
    ));

    // Copy overlap and mismatched length refuse.
    assert!(matches!(
        rig.ctx
            .copy_device(buf.range(0, width * F32), buf.range(0, width * F32)),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        rig.ctx.copy_device(
            buf.range(0, width * F32),
            buf.range(width * F32, 2 * width * F32)
        ),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(floats(&health.read("untouched health"))[0].to_bits(), 0);
}

#[test]
fn depth_attention_control_norm_matches_cpu_reference() {
    let rig = Rig::new();
    let width = 320;
    let eps = 1e-6f32;
    let x_v: Vec<f32> = (0..width)
        .map(|i| ((i as f32 * 0.13).sin()) * 1.4)
        .collect();
    let msg_v: Vec<f32> = (0..width)
        .map(|i| ((i as f32 * 0.29).cos()) * 0.9)
        .collect();
    let gain_v: Vec<f32> = (0..width)
        .map(|i| ((i as f32 * 0.07) - 0.5).sin())
        .collect();
    let forget_v: Vec<f32> = (0..width)
        .map(|i| ((i as f32 * 0.11) + 0.3).cos())
        .collect();
    let gamma_v: Vec<f32> = (0..width).map(|i| 0.8 + 0.002 * (i as f32)).collect();

    let mut controlled: Vec<f32> = (0..width)
        .map(|i| (x_v[i] - forget_v[i].tanh() * x_v[i]) + gain_v[i].tanh() * msg_v[i])
        .collect();
    let ss: f32 = controlled.iter().map(|v| v * v).sum();
    let scale = (ss / width as f32 + eps).sqrt().recip();
    for (v, &g) in controlled.iter_mut().zip(&gamma_v) {
        *v = *v * scale * g;
    }

    let x = Padded::new(&rig.ctx, &f32_bytes(&x_v), 4);
    let msg = Padded::new(&rig.ctx, &f32_bytes(&msg_v), 4);
    let gain = Padded::new(&rig.ctx, &f32_bytes(&gain_v), 4);
    let forget = Padded::new(&rig.ctx, &f32_bytes(&forget_v), 4);
    let gamma = Padded::new(&rig.ctx, &f32_bytes(&gamma_v), 4);
    let out = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
    let health = Padded::new(&rig.ctx, &f32_bytes(&[0.0]), 4);

    let mut frame = rig.ctx.frame();
    frame
        .depth_attention_control_norm(
            ControlNormCall {
                x: x.all(),
                msg: msg.all(),
                gain: gain.all(),
                forget: forget.all(),
                gamma: gamma.all(),
                out: out.all(),
                health: health.all(),
            },
            width,
            eps,
        )
        .expect("control_norm");
    frame.drain().expect("drain");

    let got = floats(&out.read("control_norm out"));
    for (i, (&g, &w)) in got.iter().zip(&controlled).enumerate() {
        assert!((g - w).abs() < 1e-5, "control_norm[{i}]: got={g} want={w}");
    }
    assert_eq!(floats(&health.read("control_norm health"))[0].to_bits(), 0);
}

#[test]
fn depth_attention_norm_cat_and_control_norm_rows_match_single_row() {
    let rig = Rig::new();
    let rows = 11usize;
    let width = 320usize;
    let eps = 1e-6f32;
    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 13) % 97) as f32 - 48.0) * 0.03125)
            .collect()
    };
    let a_v = make(rows * width, 1);
    let b_v = make(rows * width, 2);
    let g_v = make(rows * width, 3);
    let f_v = make(rows * width, 4);
    let gamma_v = make(width, 5);

    let a_buf = Padded::new(&rig.ctx, &f32_bytes(&a_v), 4);
    let b_buf = Padded::new(&rig.ctx, &f32_bytes(&b_v), 4);
    let cat_buf = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; rows * 2 * width]), 4);
    let g_buf = Padded::new(&rig.ctx, &f32_bytes(&g_v), 4);
    let f_buf = Padded::new(&rig.ctx, &f32_bytes(&f_v), 4);
    let gamma_buf = Padded::new(&rig.ctx, &f32_bytes(&gamma_v), 4);
    let out_batch = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; rows * width]), 4);
    let health = Padded::new(&rig.ctx, &f32_bytes(&[0.0]), 4);

    let mut frame = rig.ctx.frame();
    frame
        .depth_attention_norm_cat(
            NormCatCall {
                src_a: a_buf.all(),
                src_b: b_buf.all(),
                dst: cat_buf.all(),
                health: health.all(),
            },
            width,
            eps,
            rows,
        )
        .expect("norm_cat");
    frame
        .depth_attention_control_norm_rows(
            ControlNormCall {
                x: a_buf.all(),
                msg: b_buf.all(),
                gain: g_buf.all(),
                forget: f_buf.all(),
                gamma: gamma_buf.all(),
                out: out_batch.all(),
                health: health.all(),
            },
            width,
            eps,
            rows,
        )
        .expect("control_norm_rows");
    frame.drain().expect("drain");

    let got_cat = floats(&cat_buf.read("norm_cat"));
    let got_ctrl = floats(&out_batch.read("control_norm_rows"));
    assert_eq!(floats(&health.read("health"))[0].to_bits(), 0);

    // Compare row-by-row against single-row dispatches bit-for-bit.
    let one_cat_a = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
    let one_cat_b = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
    let one_ctrl = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; width]), 4);
    for r in 0..rows {
        let off = r * width * 4;
        let len = width * 4;
        let mut f = rig.ctx.frame();
        f.depth_attention_norm_rows(
            &[
                NormCall {
                    src: a_buf.range(off, len),
                    dst: one_cat_a.all(),
                    health: health.all(),
                },
                NormCall {
                    src: b_buf.range(off, len),
                    dst: one_cat_b.all(),
                    health: health.all(),
                },
            ],
            (width, eps),
        )
        .expect("single norm");
        f.depth_attention_control_norm(
            ControlNormCall {
                x: a_buf.range(off, len),
                msg: b_buf.range(off, len),
                gain: g_buf.range(off, len),
                forget: f_buf.range(off, len),
                gamma: gamma_buf.all(),
                out: one_ctrl.all(),
                health: health.all(),
            },
            width,
            eps,
        )
        .expect("single control_norm");
        f.drain().expect("drain single");
        let want_a = floats(&one_cat_a.read("a"));
        let want_b = floats(&one_cat_b.read("b"));
        let want_c = floats(&one_ctrl.read("c"));
        assert_eq!(&got_cat[r * 2 * width..(r * 2 + 1) * width], &want_a[..]);
        assert_eq!(
            &got_cat[(r * 2 + 1) * width..(r * 2 + 2) * width],
            &want_b[..]
        );
        assert_eq!(&got_ctrl[r * width..(r + 1) * width], &want_c[..]);
    }
}
