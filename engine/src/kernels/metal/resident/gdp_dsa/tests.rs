use super::*;
use crate::kernels::metal::DeviceBuffer;

fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload f32s")
}

fn upload_i32s(ctx: &MetalContext, values: &[i32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload i32s")
}

fn read_f32s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let bytes = buf.read(0, count * 4).expect("read f32s");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

fn host_rms_plain(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv = 1.0 / (sq / x.len() as f64 + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&xv, &wv)| (f64::from(xv) * inv) as f32 * wv)
        .collect()
}

fn host_delta_rule(
    state: &mut [f32],
    (q, k, v): (&[f32], &[f32], &[f32]),
    (decay, beta): (f32, f32),
) -> Vec<f32> {
    let (d, dv) = (k.len(), v.len());
    let mut out = vec![0.0f32; dv];
    for j in 0..dv {
        let row = &mut state[j * d..(j + 1) * d];
        let mut dot_k = 0.0f64;
        for (i, slot) in row.iter_mut().enumerate() {
            let s_val = *slot * decay;
            *slot = s_val;
            dot_k += f64::from(s_val) * f64::from(k[i]);
        }
        let delta = (v[j] - dot_k as f32) * beta;
        let mut dot_q = 0.0f64;
        for (i, slot) in row.iter_mut().enumerate() {
            *slot += k[i] * delta;
            dot_q += f64::from(*slot) * f64::from(q[i]);
        }
        out[j] = dot_q as f32;
    }
    out
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let limit = tol * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= limit,
            "{label}[{i}]: got={g} want={w} diff={} tol={limit}",
            (g - w).abs()
        );
    }
}

#[test]
fn gdp_step_matches_cpu_two_steps_with_and_without_decay_min_and_refuses_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    let eps = 1e-5f32;
    let shapes = [
        (2usize, 4usize, 2usize, 4usize, 3usize, Some(-0.25f32)),
        (2, 4, 2, 4, 3, None),
        (2, 8, 2, 80, 2, Some(-0.25f32)), // exercises dv > GDP_THREADS (64) strided loop
        (2, 256, 2, 256, 8, Some(-0.25f32)), // exercises max 10,240 B dynamic threadgroup memory
    ];
    for &(qkh, d, vh, dv, hh, decay_min) in &shapes {
        let q_dim = qkh * d;
        let inner = vh * dv;
        let conv_dim = q_dim + q_dim * hh + inner * hh;
        let alpha = [0.4f32, -0.2];
        let beta: Vec<f32> = (0..qkh * hh).map(|i| 0.2 * i as f32 - 0.4).collect();
        let gate: Vec<f32> = (0..inner).map(|i| 0.05 * i as f32 - 0.3).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.07)
            .collect();
        let a_w = [-0.5f32, -0.3];
        let dt_bias = [0.1f32, 0.2];
        let g_norm: Vec<f32> = (0..inner).map(|i| 0.8 + 0.01 * i as f32).collect();
        let d_alpha = upload_f32s(&ctx, &alpha);
        let d_beta = upload_f32s(&ctx, &beta);
        let d_gate = upload_f32s(&ctx, &gate);
        let d_cw = upload_f32s(&ctx, &conv_w);
        let d_a = upload_f32s(&ctx, &a_w);
        let d_dt = upload_f32s(&ctx, &dt_bias);
        let d_nw = upload_f32s(&ctx, &g_norm);
        let d_cs = upload_f32s(&ctx, &vec![0.0f32; conv_dim * 3]);
        let d_rs = upload_f32s(&ctx, &vec![0.0f32; inner * d]);
        let d_out = upload_f32s(&ctx, &vec![-99.0f32; inner]);
        let d_mix = upload_f32s(&ctx, &vec![-88.0f32; conv_dim]);

        let mut h_cs = vec![0.0f32; conv_dim * 3];
        let mut h_rs = vec![0.0f32; inner * d];
        for step in 0..2usize {
            let raw: Vec<f32> = (0..conv_dim)
                .map(|i| (((i + step * 5) % 23) as f32 - 11.0) * 0.04)
                .collect();
            let d_raw = upload_f32s(&ctx, &raw);
            ctx.gdp_step(GdpStepCall {
                qk_heads: qkh,
                d,
                v_heads: vh,
                dv,
                conv_kernel: 4,
                householders: hh,
                eps,
                decay_min,
                raw: d_raw.range(0, d_raw.bytes()).unwrap(),
                alpha: d_alpha.range(0, d_alpha.bytes()).unwrap(),
                beta_logits: d_beta.range(0, d_beta.bytes()).unwrap(),
                gate: d_gate.range(0, d_gate.bytes()).unwrap(),
                conv_w: d_cw.range(0, d_cw.bytes()).unwrap(),
                a_w: d_a.range(0, d_a.bytes()).unwrap(),
                dt_bias: d_dt.range(0, d_dt.bytes()).unwrap(),
                norm_w: d_nw.range(0, d_nw.bytes()).unwrap(),
                conv_state: d_cs.range(0, d_cs.bytes()).unwrap(),
                rec_state: d_rs.range(0, d_rs.bytes()).unwrap(),
                out: d_out.range(0, d_out.bytes()).unwrap(),
                mixed: d_mix.range(0, d_mix.bytes()).unwrap(),
            })
            .expect("gdp_step");

            let mut h_mix = vec![0.0f32; conv_dim];
            for ch in 0..conv_dim {
                let hist = ch * 3;
                let taps = &conv_w[ch * 4..ch * 4 + 4];
                let v = taps[0] * h_cs[hist]
                    + taps[1] * h_cs[hist + 1]
                    + taps[2] * h_cs[hist + 2]
                    + taps[3] * raw[ch];
                h_cs[hist] = h_cs[hist + 1];
                h_cs[hist + 1] = h_cs[hist + 2];
                h_cs[hist + 2] = raw[ch];
                h_mix[ch] = v * sigmoid(v);
            }
            let l2 = |s: &[f32]| -> Vec<f32> {
                let sum: f32 = s.iter().map(|v| v * v).sum();
                let inv = 1.0f32 / (sum + 1e-6).sqrt();
                s.iter().map(|v| v * inv).collect()
            };
            let q_scale = 1.0f32 / (d as f32).sqrt();
            let v_base = q_dim + q_dim * hh;
            let zero_q = vec![0.0f32; d];
            let mut h_out = vec![0.0f32; inner];
            for h in 0..vh {
                let qn: Vec<f32> = l2(&h_mix[h * d..(h + 1) * d])
                    .into_iter()
                    .map(|v| v * q_scale)
                    .collect();
                let sp = if alpha[h] + dt_bias[h] > 20.0 {
                    alpha[h] + dt_bias[h]
                } else {
                    (alpha[h] + dt_bias[h]).exp().ln_1p()
                };
                let mut ld = a_w[h] * sp;
                if let Some(m) = decay_min {
                    ld = ld.max(m);
                }
                let decay = ld.exp();
                let slice = &mut h_rs[h * dv * d..(h + 1) * dv * d];
                for st in 0..hh {
                    let qv = if st == hh - 1 { &qn[..] } else { &zero_q[..] };
                    let kn = l2(&h_mix[q_dim + (st * qkh + h) * d..q_dim + (st * qkh + h + 1) * d]);
                    let vv = &h_mix[v_base + (st * qkh + h) * dv..v_base + (st * qkh + h + 1) * dv];
                    let b = sigmoid(beta[st * qkh + h]);
                    let o = host_delta_rule(
                        slice,
                        (qv, &kn, vv),
                        (if st == 0 { decay } else { 1.0 }, b),
                    );
                    if st == hh - 1 {
                        for j in 0..dv {
                            let g = gate[h * dv + j];
                            h_out[h * dv + j] = o[j] * (g * sigmoid(g));
                        }
                    }
                }
                let norm = host_rms_plain(
                    &h_out[h * dv..(h + 1) * dv],
                    &g_norm[h * dv..(h + 1) * dv],
                    eps,
                );
                h_out[h * dv..(h + 1) * dv].copy_from_slice(&norm);
            }
            assert_close(
                &format!("gdp dv={dv} step={step} mixed"),
                &read_f32s(&d_mix, conv_dim),
                &h_mix,
                1e-5,
            );
            assert_close(
                &format!("gdp dv={dv} step={step} conv_state"),
                &read_f32s(&d_cs, conv_dim * 3),
                &h_cs,
                1e-5,
            );
            assert_close(
                &format!("gdp dv={dv} step={step} rec_state"),
                &read_f32s(&d_rs, inner * d),
                &h_rs,
                1e-5,
            );
            assert_close(
                &format!("gdp dv={dv} step={step} out"),
                &read_f32s(&d_out, inner),
                &h_out,
                1e-5,
            );
        }

        // Refusals leave conv_state and rec_state untouched.
        if dv == 4 {
            let cs_before = read_f32s(&d_cs, conv_dim * 3);
            let rs_before = read_f32s(&d_rs, inner * d);
            let d_raw = upload_f32s(&ctx, &vec![0.1f32; conv_dim]);
            let run_refused = |conv_kernel: usize,
                               v_heads: usize,
                               hh: usize,
                               eps: f32,
                               dm: Option<f32>,
                               mixed_buf: &DeviceBuffer| {
                ctx.gdp_step(GdpStepCall {
                    qk_heads: qkh,
                    d,
                    v_heads,
                    dv,
                    conv_kernel,
                    householders: hh,
                    eps,
                    decay_min: dm,
                    raw: d_raw.range(0, d_raw.bytes()).unwrap(),
                    alpha: d_alpha.range(0, d_alpha.bytes()).unwrap(),
                    beta_logits: d_beta.range(0, d_beta.bytes()).unwrap(),
                    gate: d_gate.range(0, d_gate.bytes()).unwrap(),
                    conv_w: d_cw.range(0, d_cw.bytes()).unwrap(),
                    a_w: d_a.range(0, d_a.bytes()).unwrap(),
                    dt_bias: d_dt.range(0, d_dt.bytes()).unwrap(),
                    norm_w: d_nw.range(0, d_nw.bytes()).unwrap(),
                    conv_state: d_cs.range(0, d_cs.bytes()).unwrap(),
                    rec_state: d_rs.range(0, d_rs.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                    mixed: mixed_buf.range(0, d_mix.bytes()).unwrap(),
                })
            };
            assert!(matches!(
                run_refused(3, vh, hh, eps, decay_min, &d_mix),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(4, vh + 1, hh, eps, decay_min, &d_mix),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(4, vh, 0, eps, decay_min, &d_mix),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(4, vh, 9, eps, decay_min, &d_mix),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(4, vh, hh, 0.0, decay_min, &d_mix),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(4, vh, hh, eps, Some(f32::NAN), &d_mix),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                run_refused(4, vh, hh, eps, decay_min, &d_raw),
                Err(EngError::BadRequest(_))
            ));
            assert_eq!(read_f32s(&d_cs, conv_dim * 3), cs_before);
            assert_eq!(read_f32s(&d_rs, inner * d), rs_before);
        }
    }
}

#[test]
fn dsa_append_score_and_gqa_match_cpu_dense_and_sparse_and_refuse_bad_args() {
    let ctx = MetalContext::new().expect("Metal context");
    for &(heads, kv_h, hd, dsa_h, dsa_hd, topk, max_ctx) in &[
        (4usize, 2usize, 4usize, 2usize, 4usize, 2usize, 5usize),
        (2, 1, 192, 2, 16, 2, 4), // exercises hd > 128 multi-chunk accumulator loop
        (2, 1, 8, 2, 16, 2, 4),   // exercises dsa_hd > kv_w
        (2, 1, 448, 2, 16, 2, 4), // exercises hd > 384 (all 4 acc[4] chunks)
    ] {
        let (attn_scale, weight_scale) = (0.5f32, 0.25f32);
        let d_kc = upload_f32s(&ctx, &vec![0.0f32; max_ctx * kv_h * hd]);
        let d_vc = upload_f32s(&ctx, &vec![0.0f32; max_ctx * kv_h * hd]);
        let d_ic = upload_f32s(&ctx, &vec![0.0f32; max_ctx * dsa_hd]);
        let sentinel = -777.0f32;
        let d_sc = upload_f32s(&ctx, &vec![sentinel; max_ctx]);
        let d_sel = upload_i32s(&ctx, &vec![0i32; topk]);
        let d_ao = upload_f32s(&ctx, &vec![-99.0f32; heads * hd]);
        let mut h_kc = Vec::<f32>::new();
        let mut h_vc = Vec::<f32>::new();
        let mut h_ic = Vec::<f32>::new();

        for pos in 0..max_ctx {
            let q: Vec<f32> = (0..heads * hd)
                .map(|i| ((i + pos * 3) as f32 * 0.21).sin())
                .collect();
            let k: Vec<f32> = (0..kv_h * hd)
                .map(|i| ((i + pos * 5) as f32 * 0.37).cos())
                .collect();
            let v: Vec<f32> = (0..kv_h * hd)
                .map(|i| (pos as f32) * 0.5 + (i as f32) * 0.03 - 0.8)
                .collect();
            let qi: Vec<f32> = (0..dsa_h * dsa_hd)
                .map(|i| ((i + pos) as f32 * 0.43).sin())
                .collect();
            let wi: Vec<f32> = (0..dsa_h)
                .map(|i| if i == 0 { -0.5 } else { 0.4 + 0.3 * i as f32 })
                .collect();
            let ki: Vec<f32> = (0..dsa_hd)
                .map(|i| ((pos * 7 + i * 2) as f32 * 0.29).cos())
                .collect();
            h_kc.extend_from_slice(&k);
            h_vc.extend_from_slice(&v);
            h_ic.extend_from_slice(&ki);
            let d_q = upload_f32s(&ctx, &q);
            let d_k = upload_f32s(&ctx, &k);
            let d_v = upload_f32s(&ctx, &v);
            let d_qi = upload_f32s(&ctx, &qi);
            let d_wi = upload_f32s(&ctx, &wi);
            let d_ki = upload_f32s(&ctx, &ki);

            ctx.dsa_append_score(DsaAppendScoreCall {
                pos,
                max_ctx,
                kv_heads: kv_h,
                hd,
                dsa_heads: dsa_h,
                dsa_hd,
                dsa_topk: topk,
                weight_scale,
                k: d_k.range(0, d_k.bytes()).unwrap(),
                v: d_v.range(0, d_v.bytes()).unwrap(),
                q_idx: d_qi.range(0, d_qi.bytes()).unwrap(),
                w_idx: d_wi.range(0, d_wi.bytes()).unwrap(),
                k_idx: d_ki.range(0, d_ki.bytes()).unwrap(),
                k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                idx_cache: d_ic.range(0, d_ic.bytes()).unwrap(),
                scores: d_sc.range(0, d_sc.bytes()).unwrap(),
            })
            .expect("dsa_append_score");

            let rows = pos + 1;
            let selected: Vec<usize> = if rows <= topk {
                let sc = read_f32s(&d_sc, max_ctx);
                assert!(
                    sc.iter().all(|&val| val.to_bits() == sentinel.to_bits()),
                    "dense phase must leave scores untouched at pos={pos}"
                );
                (0..rows).collect()
            } else {
                let gpu_sc = read_f32s(&d_sc, rows);
                let mut host_sc: Vec<(f32, usize)> = (0..rows)
                    .map(|row| {
                        let mut s = 0.0f32;
                        for h in 0..dsa_h {
                            let dot: f64 = (0..dsa_hd)
                                .map(|j| {
                                    f64::from(qi[h * dsa_hd + j])
                                        * f64::from(h_ic[row * dsa_hd + j])
                                })
                                .sum();
                            let df = dot as f32;
                            if df > 0.0 {
                                s += (wi[h] * weight_scale) * df;
                            }
                        }
                        (s, row)
                    })
                    .collect();
                let exp_scores: Vec<f32> = host_sc.iter().map(|&(s, _)| s).collect();
                assert_close(
                    &format!("dsa_score hd={hd} pos={pos}"),
                    &gpu_sc,
                    &exp_scores,
                    1e-5,
                );
                host_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                host_sc.truncate(topk);
                let mut picked: Vec<usize> = host_sc.into_iter().map(|(_, r)| r).collect();
                picked.sort_unstable();
                let picked_i32: Vec<i32> = picked.iter().map(|&r| r as i32).collect();
                d_sel
                    .write(
                        0,
                        &picked_i32
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    )
                    .unwrap();
                picked
            };

            ctx.dsa_gqa(DsaGqaCall {
                pos,
                max_ctx,
                heads,
                kv_heads: kv_h,
                hd,
                dsa_topk: topk,
                attn_scale,
                q: d_q.range(0, d_q.bytes()).unwrap(),
                k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                selected: d_sel.range(0, d_sel.bytes()).unwrap(),
                out: d_ao.range(0, d_ao.bytes()).unwrap(),
            })
            .expect("dsa_gqa");

            let group = heads / kv_h;
            let kv_w = kv_h * hd;
            let mut exp = vec![0.0f32; heads * hd];
            for h in 0..heads {
                let kvh = h / group;
                let qh = &q[h * hd..(h + 1) * hd];
                let mut logits: Vec<f32> = selected
                    .iter()
                    .map(|&row| {
                        (0..hd)
                            .map(|j| qh[j] * h_kc[row * kv_w + kvh * hd + j])
                            .sum::<f32>()
                            * attn_scale
                    })
                    .collect();
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for l in &mut logits {
                    *l = (*l - mx).exp();
                    sum += *l;
                }
                for (slot, &row) in selected.iter().enumerate() {
                    let w = logits[slot] / sum;
                    for j in 0..hd {
                        exp[h * hd + j] += w * h_vc[row * kv_w + kvh * hd + j];
                    }
                }
            }
            assert_close(
                &format!("dsa_gqa hd={hd} pos={pos}"),
                &read_f32s(&d_ao, heads * hd),
                &exp,
                1e-5,
            );
        }

        // Refusals: pos >= max_ctx, non-divisible heads/kv_h, hd > 512, non-finite scale, overlap.
        if hd == 4 {
            let d_q = upload_f32s(&ctx, &vec![0.1f32; heads * hd]);
            let d_k = upload_f32s(&ctx, &vec![0.1f32; kv_h * hd]);
            let d_v = upload_f32s(&ctx, &vec![0.1f32; kv_h * hd]);
            let d_qi = upload_f32s(&ctx, &vec![0.1f32; dsa_h * dsa_hd]);
            let d_wi = upload_f32s(&ctx, &vec![0.1f32; dsa_h]);
            let d_ki = upload_f32s(&ctx, &vec![0.1f32; dsa_hd]);
            let sc_before = read_f32s(&d_sc, max_ctx);
            assert!(matches!(
                ctx.dsa_append_score(DsaAppendScoreCall {
                    pos: max_ctx,
                    max_ctx,
                    kv_heads: kv_h,
                    hd,
                    dsa_heads: dsa_h,
                    dsa_hd,
                    dsa_topk: topk,
                    weight_scale,
                    k: d_k.range(0, d_k.bytes()).unwrap(),
                    v: d_v.range(0, d_v.bytes()).unwrap(),
                    q_idx: d_qi.range(0, d_qi.bytes()).unwrap(),
                    w_idx: d_wi.range(0, d_wi.bytes()).unwrap(),
                    k_idx: d_ki.range(0, d_ki.bytes()).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    idx_cache: d_ic.range(0, d_ic.bytes()).unwrap(),
                    scores: d_sc.range(0, d_sc.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.dsa_append_score(DsaAppendScoreCall {
                    pos: 0,
                    max_ctx,
                    kv_heads: kv_h,
                    hd,
                    dsa_heads: dsa_h,
                    dsa_hd,
                    dsa_topk: topk,
                    weight_scale: f32::INFINITY,
                    k: d_k.range(0, d_k.bytes()).unwrap(),
                    v: d_v.range(0, d_v.bytes()).unwrap(),
                    q_idx: d_qi.range(0, d_qi.bytes()).unwrap(),
                    w_idx: d_wi.range(0, d_wi.bytes()).unwrap(),
                    k_idx: d_ki.range(0, d_ki.bytes()).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    idx_cache: d_ic.range(0, d_ic.bytes()).unwrap(),
                    scores: d_sc.range(0, d_sc.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.dsa_append_score(DsaAppendScoreCall {
                    pos: 0,
                    max_ctx,
                    kv_heads: kv_h,
                    hd,
                    dsa_heads: dsa_h,
                    dsa_hd,
                    dsa_topk: topk,
                    weight_scale,
                    k: d_kc.range(0, kv_h * hd * 4).unwrap(),
                    v: d_v.range(0, d_v.bytes()).unwrap(),
                    q_idx: d_qi.range(0, d_qi.bytes()).unwrap(),
                    w_idx: d_wi.range(0, d_wi.bytes()).unwrap(),
                    k_idx: d_ki.range(0, d_ki.bytes()).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    idx_cache: d_ic.range(0, d_ic.bytes()).unwrap(),
                    scores: d_sc.range(0, d_sc.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
            assert_eq!(read_f32s(&d_sc, max_ctx), sc_before);

            assert!(matches!(
                ctx.dsa_gqa(DsaGqaCall {
                    pos: 0,
                    max_ctx,
                    heads: 3,
                    kv_heads: 2,
                    hd,
                    dsa_topk: topk,
                    attn_scale,
                    q: d_q.range(0, 3 * hd * 4).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    selected: d_sel.range(0, d_sel.bytes()).unwrap(),
                    out: d_ao.range(0, 3 * hd * 4).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.dsa_gqa(DsaGqaCall {
                    pos: 0,
                    max_ctx,
                    heads,
                    kv_heads: kv_h,
                    hd: 513,
                    dsa_topk: topk,
                    attn_scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    selected: d_sel.range(0, d_sel.bytes()).unwrap(),
                    out: d_ao.range(0, d_ao.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.dsa_gqa(DsaGqaCall {
                    pos: 0,
                    max_ctx,
                    heads,
                    kv_heads: kv_h,
                    hd,
                    dsa_topk: topk,
                    attn_scale: f32::NAN,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    selected: d_sel.range(0, d_sel.bytes()).unwrap(),
                    out: d_ao.range(0, d_ao.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.dsa_gqa(DsaGqaCall {
                    pos: 0,
                    max_ctx,
                    heads,
                    kv_heads: kv_h,
                    hd,
                    dsa_topk: topk,
                    attn_scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    k_cache: d_kc.range(0, d_kc.bytes()).unwrap(),
                    v_cache: d_vc.range(0, d_vc.bytes()).unwrap(),
                    selected: d_sel.range(0, d_sel.bytes()).unwrap(),
                    out: d_q.range(0, d_q.bytes()).unwrap(),
                }),
                Err(EngError::BadRequest(_))
            ));
        }
    }
}
