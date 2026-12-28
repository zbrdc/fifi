use super::super::super::{DeviceBuffer, MetalContext};
use super::{
    GDN_EPS, GDN_HEAD_DIM, GdnDeltaCall, GdnDeltaChannelCall, GdnDeltaChannelShape, GdnDeltaGate,
    GdnDeltaL2, GdnDeltaShape, GdnDeltaWeights,
};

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

#[test]
fn gdn_delta_chunk_and_steps_match_cpu_reference_tiled_and_grouped() {
    let ctx = MetalContext::new().expect("Metal context");
    let m = 4usize;
    let n_k_heads = 2usize;
    let n_v_heads = 4usize;
    let conv_cols = (2 * n_k_heads + n_v_heads) * GDN_HEAD_DIM;
    let conv_ld = conv_cols + 16;
    let z_off = 12usize;
    let beta_off = z_off + n_v_heads * GDN_HEAD_DIM + 4;
    let alpha_off = beta_off + n_v_heads + 4;
    let ld = alpha_off + n_v_heads + 8;

    let conv: Vec<f32> = (0..m * conv_ld)
        .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let proj: Vec<f32> = (0..m * ld)
        .map(|i| (((i * 19 + 5) % 25) as f32 - 12.0) * 0.07)
        .collect();
    let a: Vec<f32> = (0..n_v_heads).map(|h| -0.25 - h as f32 * 0.15).collect();
    let dt_bias: Vec<f32> = (0..n_v_heads).map(|h| -0.3 + h as f32 * 0.2).collect();
    let norm_w: Vec<f32> = (0..GDN_HEAD_DIM)
        .map(|j| 0.85 + (j % 11) as f32 * 0.03)
        .collect();
    let init_state: Vec<f32> = (0..n_v_heads * GDN_HEAD_DIM * GDN_HEAD_DIM)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.01)
        .collect();

    let conv_buf = upload_f32s(&ctx, &conv);
    let proj_buf = upload_f32s(&ctx, &proj);
    let a_buf = upload_f32s(&ctx, &a);
    let dt_buf = upload_f32s(&ctx, &dt_bias);
    let nw_buf = upload_f32s(&ctx, &norm_w);

    for grouped_key_heads in [false, true] {
        let shape = GdnDeltaShape {
            m,
            n_k_heads,
            n_v_heads,
            conv_ld,
            ld,
            z_off,
            beta_off,
            alpha_off,
            grouped_key_heads,
        };
        let chunk_state = upload_f32s(&ctx, &init_state);
        let chunk_out = ctx.allocate(m * n_v_heads * GDN_HEAD_DIM * 4).unwrap();
        ctx.gdn_delta(GdnDeltaCall {
            shape,
            eps: GDN_EPS,
            conv: conv_buf.range(0, conv_buf.bytes()).unwrap(),
            proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
            weights: GdnDeltaWeights {
                a: a_buf.range(0, a_buf.bytes()).unwrap(),
                dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
                norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
            },
            state: chunk_state.range(0, chunk_state.bytes()).unwrap(),
            out: chunk_out.range(0, chunk_out.bytes()).unwrap(),
        })
        .expect("gdn_delta chunk");

        let step_state = upload_f32s(&ctx, &init_state);
        let step_out = ctx.allocate(m * n_v_heads * GDN_HEAD_DIM * 4).unwrap();
        for t in 0..m {
            ctx.gdn_delta(GdnDeltaCall {
                shape: GdnDeltaShape { m: 1, ..shape },
                eps: GDN_EPS,
                conv: conv_buf.range(t * conv_ld * 4, conv_cols * 4).unwrap(),
                proj: proj_buf.range(t * ld * 4, ld * 4).unwrap(),
                weights: GdnDeltaWeights {
                    a: a_buf.range(0, a_buf.bytes()).unwrap(),
                    dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
                    norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
                },
                state: step_state.range(0, step_state.bytes()).unwrap(),
                out: step_out
                    .range(
                        t * n_v_heads * GDN_HEAD_DIM * 4,
                        n_v_heads * GDN_HEAD_DIM * 4,
                    )
                    .unwrap(),
            })
            .expect("gdn_delta step");
        }

        // Chunk vs step-by-step parity.
        let got_chunk = read_f32s(&chunk_out, m * n_v_heads * GDN_HEAD_DIM);
        let got_step = read_f32s(&step_out, m * n_v_heads * GDN_HEAD_DIM);
        for (idx, (&a_v, &b_v)) in got_chunk.iter().zip(&got_step).enumerate() {
            assert!(
                (a_v - b_v).abs() <= 1e-6,
                "grouped={grouped_key_heads} chunk vs step idx={idx}: {a_v} vs {b_v}"
            );
        }

        // CPU f64 reference.
        let mut cpu_state: Vec<f64> = init_state.iter().map(|&v| v as f64).collect();
        let inv_sqrt_d = (GDN_HEAD_DIM as f64).sqrt().recip();
        for t in 0..m {
            for h in 0..n_v_heads {
                let kh = if grouped_key_heads {
                    h / (n_v_heads / n_k_heads)
                } else {
                    h % n_k_heads
                };
                let c_row = t * conv_ld;
                let p_row = t * ld;
                let q_raw = &conv[c_row + kh * GDN_HEAD_DIM..c_row + (kh + 1) * GDN_HEAD_DIM];
                let k_raw = &conv[c_row + (n_k_heads + kh) * GDN_HEAD_DIM
                    ..c_row + (n_k_heads + kh + 1) * GDN_HEAD_DIM];
                let v_row = &conv[c_row + (2 * n_k_heads + h) * GDN_HEAD_DIM
                    ..c_row + (2 * n_k_heads + h + 1) * GDN_HEAD_DIM];

                let q_ss: f64 = q_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let k_ss: f64 = k_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let q_n: Vec<f64> = q_raw
                    .iter()
                    .map(|&x| (x as f64) / (q_ss + GDN_EPS as f64).sqrt() * inv_sqrt_d)
                    .collect();
                let k_n: Vec<f64> = k_raw
                    .iter()
                    .map(|&x| (x as f64) / (k_ss + GDN_EPS as f64).sqrt())
                    .collect();

                let beta = 1.0 / (1.0 + (-(proj[p_row + beta_off + h] as f64)).exp());
                let x_sp = proj[p_row + alpha_off + h] as f64 + dt_bias[h] as f64;
                let sp = if x_sp > 20.0 {
                    x_sp
                } else {
                    (1.0 + x_sp.exp()).ln()
                };
                let decay = (sp * a[h] as f64).exp();

                let s_base = h * GDN_HEAD_DIM * GDN_HEAD_DIM;
                let mut o = [0.0f64; GDN_HEAD_DIM];
                for j in 0..GDN_HEAD_DIM {
                    let mut pred = 0.0f64;
                    for i in 0..GDN_HEAD_DIM {
                        pred += cpu_state[s_base + i * GDN_HEAD_DIM + j] * decay * k_n[i];
                    }
                    let delta = (v_row[j] as f64 - pred) * beta;
                    let mut oj = 0.0f64;
                    for i in 0..GDN_HEAD_DIM {
                        let idx = s_base + i * GDN_HEAD_DIM + j;
                        let s_new = cpu_state[idx] * decay + k_n[i] * delta;
                        cpu_state[idx] = s_new;
                        oj += s_new * q_n[i];
                    }
                    o[j] = oj;
                }
                let o_ss: f64 = o.iter().map(|&v| v * v).sum();
                let inv_rms = 1.0 / (o_ss / GDN_HEAD_DIM as f64 + GDN_EPS as f64).sqrt();
                for j in 0..GDN_HEAD_DIM {
                    let z = proj[p_row + z_off + h * GDN_HEAD_DIM + j] as f64;
                    let silu_z = z / (1.0 + (-z).exp());
                    let want = (o[j] * inv_rms * norm_w[j] as f64 * silu_z) as f32;
                    let got = got_chunk[(t * n_v_heads + h) * GDN_HEAD_DIM + j];
                    assert!(
                        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "grouped={grouped_key_heads} t={t} h={h} j={j}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_gdn_reference(
    shape: GdnDeltaShape,
    gate: GdnDeltaGate,
    conv: &[f32],
    proj: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    init_state: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let GdnDeltaShape {
        m,
        n_k_heads,
        n_v_heads,
        conv_ld,
        ld,
        z_off,
        beta_off,
        alpha_off,
        grouped_key_heads,
    } = shape;
    let mut cpu_state: Vec<f64> = init_state.iter().map(|&v| v as f64).collect();
    let mut cpu_out = vec![0.0f32; m * n_v_heads * GDN_HEAD_DIM];
    let inv_sqrt_d = (GDN_HEAD_DIM as f64).sqrt().recip();
    for t in 0..m {
        for h in 0..n_v_heads {
            let kh = if grouped_key_heads {
                h / (n_v_heads / n_k_heads)
            } else {
                h % n_k_heads
            };
            let c_row = t * conv_ld;
            let p_row = t * ld;
            let q_raw = &conv[c_row + kh * GDN_HEAD_DIM..c_row + (kh + 1) * GDN_HEAD_DIM];
            let k_raw = &conv[c_row + (n_k_heads + kh) * GDN_HEAD_DIM
                ..c_row + (n_k_heads + kh + 1) * GDN_HEAD_DIM];
            let v_row = &conv[c_row + (2 * n_k_heads + h) * GDN_HEAD_DIM
                ..c_row + (2 * n_k_heads + h + 1) * GDN_HEAD_DIM];

            let q_ss: f64 = q_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let k_ss: f64 = k_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let q_n: Vec<f64> = q_raw
                .iter()
                .map(|&x| (x as f64) / (q_ss + GDN_EPS as f64).sqrt() * inv_sqrt_d)
                .collect();
            let k_n: Vec<f64> = k_raw
                .iter()
                .map(|&x| (x as f64) / (k_ss + GDN_EPS as f64).sqrt())
                .collect();

            let beta = 1.0 / (1.0 + (-(proj[p_row + beta_off + h] as f64)).exp());
            let x_sp = proj[p_row + alpha_off + h] as f64 + dt_bias[h] as f64;
            let sp = if x_sp > 20.0 {
                x_sp
            } else {
                (1.0 + x_sp.exp()).ln()
            };
            let decay = (sp * a[h] as f64).exp();

            let s_base = h * GDN_HEAD_DIM * GDN_HEAD_DIM;
            let mut o = [0.0f64; GDN_HEAD_DIM];
            for j in 0..GDN_HEAD_DIM {
                let mut pred = 0.0f64;
                for i in 0..GDN_HEAD_DIM {
                    pred += cpu_state[s_base + i * GDN_HEAD_DIM + j] * decay * k_n[i];
                }
                let delta = (v_row[j] as f64 - pred) * beta;
                let mut oj = 0.0f64;
                for i in 0..GDN_HEAD_DIM {
                    let idx = s_base + i * GDN_HEAD_DIM + j;
                    let s_new = cpu_state[idx] * decay + k_n[i] * delta;
                    cpu_state[idx] = s_new;
                    oj += s_new * q_n[i];
                }
                o[j] = oj;
            }
            let o_ss: f64 = o.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0 / (o_ss / GDN_HEAD_DIM as f64 + GDN_EPS as f64).sqrt();
            for j in 0..GDN_HEAD_DIM {
                let z = proj[p_row + z_off + h * GDN_HEAD_DIM + j] as f64;
                let sig = 1.0 / (1.0 + (-z).exp());
                let gate_z = match gate {
                    GdnDeltaGate::Silu => z * sig,
                    GdnDeltaGate::Sigmoid => sig,
                };
                cpu_out[(t * n_v_heads + h) * GDN_HEAD_DIM + j] =
                    (o[j] * inv_rms * norm_w[j] as f64 * gate_z) as f32;
            }
        }
    }
    (cpu_out, cpu_state.into_iter().map(|v| v as f32).collect())
}

#[test]
fn gdn_delta_sigmoid_gate_matches_f64_reference_tiled_and_untiled() {
    let ctx = MetalContext::new().expect("Metal context");
    let m = 4usize;
    let n_k_heads = 2usize;
    let n_v_heads = 4usize;
    let conv_cols = (2 * n_k_heads + n_v_heads) * GDN_HEAD_DIM;
    let conv_ld = conv_cols + 16;
    let z_off = 12usize;
    let beta_off = z_off + n_v_heads * GDN_HEAD_DIM + 4;
    let alpha_off = beta_off + n_v_heads + 4;
    let ld = alpha_off + n_v_heads + 8;

    let conv: Vec<f32> = (0..m * conv_ld)
        .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let proj: Vec<f32> = (0..m * ld)
        .map(|i| (((i * 19 + 5) % 25) as f32 - 12.0) * 0.07)
        .collect();
    let a: Vec<f32> = (0..n_v_heads).map(|h| -0.25 - h as f32 * 0.15).collect();
    let dt_bias: Vec<f32> = (0..n_v_heads).map(|h| -0.3 + h as f32 * 0.2).collect();
    let norm_w: Vec<f32> = (0..GDN_HEAD_DIM)
        .map(|j| 0.85 + (j % 11) as f32 * 0.03)
        .collect();
    let init_state: Vec<f32> = (0..n_v_heads * GDN_HEAD_DIM * GDN_HEAD_DIM)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.01)
        .collect();

    let conv_buf = upload_f32s(&ctx, &conv);
    let proj_buf = upload_f32s(&ctx, &proj);
    let a_buf = upload_f32s(&ctx, &a);
    let dt_buf = upload_f32s(&ctx, &dt_bias);
    let nw_buf = upload_f32s(&ctx, &norm_w);
    let out_len = m * n_v_heads * GDN_HEAD_DIM;
    let state_len = init_state.len();

    for grouped_key_heads in [false, true] {
        let shape = GdnDeltaShape {
            m,
            n_k_heads,
            n_v_heads,
            conv_ld,
            ld,
            z_off,
            beta_off,
            alpha_off,
            grouped_key_heads,
        };
        let (want_out, want_state) = cpu_gdn_reference(
            shape,
            GdnDeltaGate::Sigmoid,
            &conv,
            &proj,
            &a,
            &dt_bias,
            &norm_w,
            &init_state,
        );

        let silu_state = upload_f32s(&ctx, &init_state);
        let silu_out = ctx.allocate(out_len * 4).unwrap();
        ctx.gdn_delta_with_gate(
            GdnDeltaCall {
                shape,
                eps: GDN_EPS,
                conv: conv_buf.range(0, conv_buf.bytes()).unwrap(),
                proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
                weights: GdnDeltaWeights {
                    a: a_buf.range(0, a_buf.bytes()).unwrap(),
                    dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
                    norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
                },
                state: silu_state.range(0, silu_state.bytes()).unwrap(),
                out: silu_out.range(0, silu_out.bytes()).unwrap(),
            },
            GdnDeltaGate::Silu,
        )
        .expect("gdn_delta silu");
        let got_silu = read_f32s(&silu_out, out_len);

        let mut tiled_out_ref: Option<Vec<f32>> = None;
        for tiled in [false, true] {
            let chunk_state = upload_f32s(&ctx, &init_state);
            let chunk_out = ctx.allocate(out_len * 4).unwrap();
            let mut frame = ctx.frame();
            frame
                .encode_gdn_delta(
                    GdnDeltaCall {
                        shape,
                        eps: GDN_EPS,
                        conv: conv_buf.range(0, conv_buf.bytes()).unwrap(),
                        proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
                        weights: GdnDeltaWeights {
                            a: a_buf.range(0, a_buf.bytes()).unwrap(),
                            dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
                            norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
                        },
                        state: chunk_state.range(0, chunk_state.bytes()).unwrap(),
                        out: chunk_out.range(0, chunk_out.bytes()).unwrap(),
                    },
                    GdnDeltaGate::Sigmoid,
                    tiled,
                )
                .expect("encode sigmoid chunk");
            frame.drain().expect("drain sigmoid chunk");

            let step_state = upload_f32s(&ctx, &init_state);
            let step_out = ctx.allocate(out_len * 4).unwrap();
            for t in 0..m {
                let mut step_frame = ctx.frame();
                step_frame
                    .encode_gdn_delta(
                        GdnDeltaCall {
                            shape: GdnDeltaShape { m: 1, ..shape },
                            eps: GDN_EPS,
                            conv: conv_buf.range(t * conv_ld * 4, conv_cols * 4).unwrap(),
                            proj: proj_buf.range(t * ld * 4, ld * 4).unwrap(),
                            weights: GdnDeltaWeights {
                                a: a_buf.range(0, a_buf.bytes()).unwrap(),
                                dt_bias: dt_buf.range(0, dt_buf.bytes()).unwrap(),
                                norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
                            },
                            state: step_state.range(0, step_state.bytes()).unwrap(),
                            out: step_out
                                .range(
                                    t * n_v_heads * GDN_HEAD_DIM * 4,
                                    n_v_heads * GDN_HEAD_DIM * 4,
                                )
                                .unwrap(),
                        },
                        GdnDeltaGate::Sigmoid,
                        tiled,
                    )
                    .expect("encode sigmoid step");
                step_frame.drain().expect("drain sigmoid step");
            }

            let got_chunk = read_f32s(&chunk_out, out_len);
            let got_step = read_f32s(&step_out, out_len);
            let got_chunk_state = read_f32s(&chunk_state, state_len);
            let got_step_state = read_f32s(&step_state, state_len);

            for (idx, (&c, &s)) in got_chunk.iter().zip(&got_step).enumerate() {
                assert!(
                    (c - s).abs() <= 1e-6,
                    "grouped={grouped_key_heads} tiled={tiled} chunk vs step out idx={idx}: {c} vs {s}"
                );
            }
            for (idx, (&c, &s)) in got_chunk_state.iter().zip(&got_step_state).enumerate() {
                assert!(
                    (c - s).abs() <= 1e-6,
                    "grouped={grouped_key_heads} tiled={tiled} chunk vs step state idx={idx}: {c} vs {s}"
                );
            }
            for (idx, (&got, &want)) in got_chunk.iter().zip(&want_out).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "grouped={grouped_key_heads} tiled={tiled} out idx={idx}: {got} vs {want}"
                );
            }
            for (idx, (&got, &want)) in got_chunk_state.iter().zip(&want_state).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "grouped={grouped_key_heads} tiled={tiled} state idx={idx}: {got} vs {want}"
                );
            }

            let max_vs_silu = got_chunk
                .iter()
                .zip(&got_silu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_vs_silu > 1e-2,
                "grouped={grouped_key_heads} tiled={tiled} sigmoid matched silu unexpectedly (max_diff={max_vs_silu})"
            );

            if let Some(prev) = &tiled_out_ref {
                for (idx, (&a_v, &b_v)) in prev.iter().zip(&got_chunk).enumerate() {
                    assert!(
                        (a_v - b_v).abs() <= 1e-5,
                        "grouped={grouped_key_heads} untiled vs tiled idx={idx}: {a_v} vs {b_v}"
                    );
                }
            } else {
                tiled_out_ref = Some(got_chunk);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_gdn_channels_reference(
    shape: GdnDeltaChannelShape,
    eps: f32,
    norm_eps: f32,
    conv: &[f32],
    proj: &[f32],
    decay: &[f32],
    norm_w: &[f32],
    init_state: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let GdnDeltaChannelShape {
        m,
        n_k_heads,
        n_v_heads,
        conv_ld,
        ld,
        z_off,
        beta_off,
        grouped_key_heads,
        l2,
        gate,
    } = shape;
    let mut cpu_state: Vec<f64> = init_state.iter().map(|&v| v as f64).collect();
    let mut cpu_out = vec![0.0f32; m * n_v_heads * GDN_HEAD_DIM];
    let inv_sqrt_d = (GDN_HEAD_DIM as f64).sqrt().recip();
    let eps64 = eps as f64;
    for t in 0..m {
        for h in 0..n_v_heads {
            let kh = if grouped_key_heads {
                h / (n_v_heads / n_k_heads)
            } else {
                h % n_k_heads
            };
            let c_row = t * conv_ld;
            let p_row = t * ld;
            let q_raw = &conv[c_row + kh * GDN_HEAD_DIM..c_row + (kh + 1) * GDN_HEAD_DIM];
            let k_raw = &conv[c_row + (n_k_heads + kh) * GDN_HEAD_DIM
                ..c_row + (n_k_heads + kh + 1) * GDN_HEAD_DIM];
            let v_row = &conv[c_row + (2 * n_k_heads + h) * GDN_HEAD_DIM
                ..c_row + (2 * n_k_heads + h + 1) * GDN_HEAD_DIM];
            let d_row =
                &decay[(t * n_v_heads + h) * GDN_HEAD_DIM..(t * n_v_heads + h + 1) * GDN_HEAD_DIM];

            let q_ss: f64 = q_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let k_ss: f64 = k_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let q_den = match l2 {
                GdnDeltaL2::Ggml => q_ss.max(eps64 * eps64),
                GdnDeltaL2::AddEps => q_ss + eps64,
            };
            let k_den = match l2 {
                GdnDeltaL2::Ggml => k_ss.max(eps64 * eps64),
                GdnDeltaL2::AddEps => k_ss + eps64,
            };
            let q_n: Vec<f64> = q_raw
                .iter()
                .map(|&x| (x as f64) / q_den.sqrt() * inv_sqrt_d)
                .collect();
            let k_n: Vec<f64> = k_raw.iter().map(|&x| (x as f64) / k_den.sqrt()).collect();

            let beta = 1.0 / (1.0 + (-(proj[p_row + beta_off + h] as f64)).exp());
            let s_base = h * GDN_HEAD_DIM * GDN_HEAD_DIM;
            let mut o = [0.0f64; GDN_HEAD_DIM];
            for j in 0..GDN_HEAD_DIM {
                let mut pred = 0.0f64;
                for i in 0..GDN_HEAD_DIM {
                    pred += cpu_state[s_base + i * GDN_HEAD_DIM + j] * d_row[i] as f64 * k_n[i];
                }
                let delta = (v_row[j] as f64 - pred) * beta;
                let mut oj = 0.0f64;
                for i in 0..GDN_HEAD_DIM {
                    let idx = s_base + i * GDN_HEAD_DIM + j;
                    let s_new = cpu_state[idx] * d_row[i] as f64 + k_n[i] * delta;
                    cpu_state[idx] = s_new;
                    oj += s_new * q_n[i];
                }
                o[j] = oj;
            }
            let o_ss: f64 = o.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0 / (o_ss / GDN_HEAD_DIM as f64 + norm_eps as f64).sqrt();
            for j in 0..GDN_HEAD_DIM {
                let z = proj[p_row + z_off + h * GDN_HEAD_DIM + j] as f64;
                let sig = 1.0 / (1.0 + (-z).exp());
                let gate_z = match gate {
                    GdnDeltaGate::Silu => z * sig,
                    GdnDeltaGate::Sigmoid => sig,
                };
                cpu_out[(t * n_v_heads + h) * GDN_HEAD_DIM + j] =
                    (o[j] * inv_rms * norm_w[j] as f64 * gate_z) as f32;
            }
        }
    }
    (cpu_out, cpu_state.into_iter().map(|v| v as f32).collect())
}

#[test]
fn gdn_delta_channels_matches_f64_reference_decode_chunk_and_near_zero() {
    let ctx = MetalContext::new().expect("Metal context");
    let m = 4usize;
    let n_k_heads = 2usize;
    let n_v_heads = 4usize;
    let conv_cols = (2 * n_k_heads + n_v_heads) * GDN_HEAD_DIM;
    let conv_ld = conv_cols + 16;
    let z_off = 12usize;
    let beta_off = z_off + n_v_heads * GDN_HEAD_DIM + 4;
    let ld = beta_off + n_v_heads + 8;

    let mut conv: Vec<f32> = (0..m * conv_ld)
        .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.05)
        .collect();
    // Token 2: small q/k (~1e-5) so q_ss ~ 1e-8 separates Ggml from AddEps.
    // Token 3: tiny q/k (~1e-9) so q_ss ~ 1e-16 exercises Ggml's max(ss, eps^2) clamp floor.
    for kh in 0..n_k_heads {
        for d in 0..GDN_HEAD_DIM {
            let signed = if (kh + d) % 2 == 0 { 1.0f32 } else { -1.0f32 };
            let r2 = 2 * conv_ld;
            conv[r2 + kh * GDN_HEAD_DIM + d] = signed * 1.0e-5;
            conv[r2 + (n_k_heads + kh) * GDN_HEAD_DIM + d] = signed * 1.0e-5;
            let r3 = 3 * conv_ld;
            conv[r3 + kh * GDN_HEAD_DIM + d] = signed * 1.0e-9;
            conv[r3 + (n_k_heads + kh) * GDN_HEAD_DIM + d] = signed * 1.0e-9;
        }
    }
    let proj: Vec<f32> = (0..m * ld)
        .map(|i| (((i * 19 + 5) % 25) as f32 - 12.0) * 0.07)
        .collect();
    let decay: Vec<f32> = (0..m * n_v_heads * GDN_HEAD_DIM)
        .map(|i| 0.55 + ((i * 17 + 3) % 23) as f32 * 0.018)
        .collect();
    let norm_w: Vec<f32> = (0..GDN_HEAD_DIM)
        .map(|j| 0.85 + (j % 11) as f32 * 0.03)
        .collect();
    let init_state: Vec<f32> = (0..n_v_heads * GDN_HEAD_DIM * GDN_HEAD_DIM)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.02)
        .collect();

    let conv_buf = upload_f32s(&ctx, &conv);
    let proj_buf = upload_f32s(&ctx, &proj);
    let decay_buf = upload_f32s(&ctx, &decay);
    let nw_buf = upload_f32s(&ctx, &norm_w);
    let out_len = m * n_v_heads * GDN_HEAD_DIM;
    let state_len = init_state.len();

    let cases = [
        (GdnDeltaL2::Ggml, GdnDeltaGate::Sigmoid, false, 1.0e-5_f32),
        (GdnDeltaL2::AddEps, GdnDeltaGate::Silu, true, 1.0e-4_f32),
        (GdnDeltaL2::AddEps, GdnDeltaGate::Sigmoid, false, 1.0e-5_f32),
    ];
    let mut ggml_raon_t2: Option<Vec<f32>> = None;
    let mut add_eps_raon_t2: Option<Vec<f32>> = None;

    for (l2, gate, grouped_key_heads, norm_eps) in cases {
        let shape = GdnDeltaChannelShape {
            m,
            n_k_heads,
            n_v_heads,
            conv_ld,
            ld,
            z_off,
            beta_off,
            grouped_key_heads,
            l2,
            gate,
        };
        let (want_out, want_state) = cpu_gdn_channels_reference(
            shape,
            GDN_EPS,
            norm_eps,
            &conv,
            &proj,
            &decay,
            &norm_w,
            &init_state,
        );

        let chunk_state = upload_f32s(&ctx, &init_state);
        let chunk_out = ctx.allocate(out_len * 4).unwrap();
        ctx.gdn_delta_channels(GdnDeltaChannelCall {
            shape,
            eps: GDN_EPS,
            norm_eps,
            conv: conv_buf.range(0, conv_buf.bytes()).unwrap(),
            proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
            decay: decay_buf.range(0, decay_buf.bytes()).unwrap(),
            norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
            state: chunk_state.range(0, chunk_state.bytes()).unwrap(),
            out: chunk_out.range(0, chunk_out.bytes()).unwrap(),
        })
        .expect("gdn_delta_channels chunk");

        let step_state = upload_f32s(&ctx, &init_state);
        let step_out = ctx.allocate(out_len * 4).unwrap();
        for t in 0..m {
            ctx.gdn_delta_channels(GdnDeltaChannelCall {
                shape: GdnDeltaChannelShape { m: 1, ..shape },
                eps: GDN_EPS,
                norm_eps,
                conv: conv_buf.range(t * conv_ld * 4, conv_cols * 4).unwrap(),
                proj: proj_buf.range(t * ld * 4, ld * 4).unwrap(),
                decay: decay_buf
                    .range(
                        t * n_v_heads * GDN_HEAD_DIM * 4,
                        n_v_heads * GDN_HEAD_DIM * 4,
                    )
                    .unwrap(),
                norm_w: nw_buf.range(0, nw_buf.bytes()).unwrap(),
                state: step_state.range(0, step_state.bytes()).unwrap(),
                out: step_out
                    .range(
                        t * n_v_heads * GDN_HEAD_DIM * 4,
                        n_v_heads * GDN_HEAD_DIM * 4,
                    )
                    .unwrap(),
            })
            .expect("gdn_delta_channels step");
        }

        let got_chunk = read_f32s(&chunk_out, out_len);
        let got_step = read_f32s(&step_out, out_len);
        let got_chunk_state = read_f32s(&chunk_state, state_len);
        let got_step_state = read_f32s(&step_state, state_len);

        for (idx, (&c, &s)) in got_chunk.iter().zip(&got_step).enumerate() {
            assert!(
                (c - s).abs() <= 1e-6,
                "l2={l2:?} gate={gate:?} grouped={grouped_key_heads} chunk vs step out idx={idx}: {c} vs {s}"
            );
        }
        for (idx, (&c, &s)) in got_chunk_state.iter().zip(&got_step_state).enumerate() {
            assert!(
                (c - s).abs() <= 1e-6,
                "l2={l2:?} gate={gate:?} grouped={grouped_key_heads} chunk vs step state idx={idx}: {c} vs {s}"
            );
        }
        for (idx, (&got, &want)) in got_chunk.iter().zip(&want_out).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "l2={l2:?} gate={gate:?} grouped={grouped_key_heads} out idx={idx}: {got} vs {want}"
            );
        }
        for (idx, (&got, &want)) in got_chunk_state.iter().zip(&want_state).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "l2={l2:?} gate={gate:?} grouped={grouped_key_heads} state idx={idx}: {got} vs {want}"
            );
        }

        let t2_start = 2 * n_v_heads * GDN_HEAD_DIM;
        let t2_end = 3 * n_v_heads * GDN_HEAD_DIM;
        if gate == GdnDeltaGate::Sigmoid && !grouped_key_heads {
            if l2 == GdnDeltaL2::Ggml {
                ggml_raon_t2 = Some(got_chunk[t2_start..t2_end].to_vec());
            } else {
                add_eps_raon_t2 = Some(got_chunk[t2_start..t2_end].to_vec());
            }
        }
    }

    let g = ggml_raon_t2.expect("ggml t2");
    let a = add_eps_raon_t2.expect("add_eps t2");
    let max_diff = g
        .iter()
        .zip(&a)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-2,
        "Ggml vs AddEps produced nearly identical near-zero token output (max_diff={max_diff})"
    );
}

#[test]
fn gdn_delta_channels_rejects_invalid_args() {
    let ctx = MetalContext::new().expect("Metal context");
    let m = 2usize;
    let nk = 2usize;
    let nv = 4usize;
    let conv_ld = (2 * nk + nv) * GDN_HEAD_DIM;
    let z_off = 0usize;
    let beta_off = nv * GDN_HEAD_DIM;
    let ld = beta_off + nv;
    let shape = GdnDeltaChannelShape {
        m,
        n_k_heads: nk,
        n_v_heads: nv,
        conv_ld,
        ld,
        z_off,
        beta_off,
        grouped_key_heads: false,
        l2: GdnDeltaL2::Ggml,
        gate: GdnDeltaGate::Sigmoid,
    };

    let conv = ctx.allocate(m * conv_ld * 4).unwrap();
    let proj = ctx.allocate(m * ld * 4).unwrap();
    let decay = ctx.allocate(m * nv * GDN_HEAD_DIM * 4).unwrap();
    let norm_w = ctx.allocate(GDN_HEAD_DIM * 4).unwrap();
    let state = ctx.allocate(nv * GDN_HEAD_DIM * GDN_HEAD_DIM * 4).unwrap();
    let out = ctx.allocate(m * nv * GDN_HEAD_DIM * 4).unwrap();

    let call = |s, eps, norm_eps, d_bytes, st: &DeviceBuffer, o: &DeviceBuffer| {
        ctx.gdn_delta_channels(GdnDeltaChannelCall {
            shape: s,
            eps,
            norm_eps,
            conv: conv.range(0, conv.bytes()).unwrap(),
            proj: proj.range(0, proj.bytes()).unwrap(),
            decay: decay.range(0, d_bytes).unwrap(),
            norm_w: norm_w.range(0, norm_w.bytes()).unwrap(),
            state: st.range(0, st.bytes()).unwrap(),
            out: o.range(0, o.bytes()).unwrap(),
        })
    };

    for bad_norm_eps in [0.0f32, -1.0e-5, 1.5, f32::NAN] {
        assert!(
            call(shape, GDN_EPS, bad_norm_eps, decay.bytes(), &state, &out).is_err(),
            "expected error for norm_eps={bad_norm_eps}"
        );
    }
    for bad_eps in [0.0f32, -1.0e-6, f32::INFINITY] {
        assert!(
            call(shape, bad_eps, 1.0e-5, decay.bytes(), &state, &out).is_err(),
            "expected error for eps={bad_eps}"
        );
    }
    assert!(
        call(
            GdnDeltaChannelShape {
                n_v_heads: 3,
                ..shape
            },
            GDN_EPS,
            1.0e-5,
            decay.bytes(),
            &state,
            &out
        )
        .is_err()
    );
    assert!(call(shape, GDN_EPS, 1.0e-5, decay.bytes() - 4, &state, &out).is_err());
    assert!(call(shape, GDN_EPS, 1.0e-5, decay.bytes(), &state, &state).is_err());
    assert!(
        ctx.gdn_delta_channels(GdnDeltaChannelCall {
            shape,
            eps: GDN_EPS,
            norm_eps: 1.0e-5,
            conv: conv.range(0, conv.bytes()).unwrap(),
            proj: proj.range(0, proj.bytes()).unwrap(),
            decay: decay.range(0, decay.bytes()).unwrap(),
            norm_w: norm_w.range(0, norm_w.bytes()).unwrap(),
            state: state.range(0, state.bytes()).unwrap(),
            out: state.range(0, out.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.gdn_delta_channels(GdnDeltaChannelCall {
            shape,
            eps: GDN_EPS,
            norm_eps: 1.0e-5,
            conv: conv.range(0, conv.bytes()).unwrap(),
            proj: proj.range(0, proj.bytes()).unwrap(),
            decay: decay.range(0, decay.bytes()).unwrap(),
            norm_w: norm_w.range(0, norm_w.bytes()).unwrap(),
            state: state.range(0, state.bytes()).unwrap(),
            out: decay.range(0, out.bytes()).unwrap(),
        })
        .is_err()
    );
}
