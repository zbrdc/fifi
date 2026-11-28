use super::super::super::{DeviceBuffer, MetalContext};
use super::{GDN_EPS, GDN_HEAD_DIM, GdnDeltaCall, GdnDeltaShape, GdnDeltaWeights};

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
