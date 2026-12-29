//! Unit and multi-device GPU parity tests for the Stage 1 Vulkan kernels.

use half::f16;

use super::ops::{
    AttnDecodeCall, AttnPrepCall, DecodeKvLen, GgufMatvecCall, PrepPosition, RmsNormCall,
    SwigluCall, attn_decode_gqa, attn_prep_rope, matvec_gguf, rms_norm_f32, swiglu_f32,
};
use super::weights::{WEIGHT_ALIGN, plan_weight_slabs};
use super::{
    VulkanBuffer, VulkanContext, VulkanFrame, VulkanRange, VulkanWeightEncoding, VulkanWeights,
    lcg_values,
};
use crate::EngError;
use crate::family::step::ffn;
use crate::family::step::rows::{Device, Norm, Out, Rows, StepIo, Vulkan};
use crate::family::step::scratch::{Alloc, OnVulkan};
use crate::weights::{GgufType, gguf_dequant};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn u32_values(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

fn upload_f32(ctx: &VulkanContext, values: &[f32]) -> VulkanBuffer {
    let bytes = f32_bytes(values);
    let buf = VulkanBuffer::device_local(ctx, bytes.len() as u64).expect("device buffer");
    VulkanBuffer::upload(ctx, &buf, 0, &bytes).expect("upload f32");
    buf
}

fn download_f32(ctx: &VulkanContext, buf: &VulkanBuffer, count: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; count * 4];
    VulkanBuffer::download(ctx, buf, 0, &mut bytes).expect("download f32");
    f32_values(&bytes)
}

fn lcg_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn encode_q8_0(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let mut state = seed ^ 0x8000_0001;
    let blocks = rows * (cols / 32);
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        let d = f16::from_f32((((lcg_u64(&mut state) >> 40) as f32) / 16_777_216.0) * 0.05 + 0.005);
        out.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            let q = ((lcg_u64(&mut state) >> 56) as i8).clamp(-120, 120);
            out.push(q as u8);
        }
    }
    out
}

fn encode_q4_k(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let mut state = seed ^ 0x4000_0001;
    let blocks = rows * (cols / 256);
    let mut out = Vec::with_capacity(blocks * 144);
    for _ in 0..blocks {
        let d = f16::from_f32((((lcg_u64(&mut state) >> 40) as f32) / 16_777_216.0) * 0.03 + 0.002);
        let dmin =
            f16::from_f32((((lcg_u64(&mut state) >> 40) as f32) / 16_777_216.0) * 0.02 + 0.001);
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&dmin.to_le_bytes());
        for _ in 0..12 {
            out.push((lcg_u64(&mut state) >> 56) as u8);
        }
        for _ in 0..128 {
            out.push((lcg_u64(&mut state) >> 56) as u8);
        }
    }
    out
}

fn encode_q6_k(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let mut state = seed ^ 0x6000_0001;
    let blocks = rows * (cols / 256);
    let mut out = Vec::with_capacity(blocks * 210);
    for _ in 0..blocks {
        for _ in 0..128 {
            out.push((lcg_u64(&mut state) >> 56) as u8);
        }
        for _ in 0..64 {
            out.push((lcg_u64(&mut state) >> 56) as u8);
        }
        for _ in 0..16 {
            let s = ((lcg_u64(&mut state) >> 58) as i8) - 32;
            out.push(s as u8);
        }
        let d = f16::from_f32((((lcg_u64(&mut state) >> 40) as f32) / 16_777_216.0) * 0.02 + 0.001);
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}

fn cpu_rms_norm(
    x: &mut [f32],
    delta: Option<&[f32]>,
    w: &[f32],
    rows: usize,
    n: usize,
    eps: f32,
    add_one: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        let base = r * n;
        let mut sum_sq = 0.0f64;
        for i in 0..n {
            if let Some(d) = delta {
                x[base + i] += d[base + i];
            }
            let v = x[base + i] as f64;
            sum_sq += v * v;
        }
        let rstd = 1.0 / (sum_sq / n as f64 + eps as f64).sqrt();
        for i in 0..n {
            let scale = w[i] as f64 + if add_one { 1.0 } else { 0.0 };
            out[base + i] = (x[base + i] as f64 * rstd * scale) as f32;
        }
    }
    out
}

fn assert_close(got: &[f32], want: &[f32], rtol: f32, atol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = atol + rtol * w.abs();
        assert!(
            g.is_finite() && (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w}, diff {} > tol {tol}",
            (g - w).abs()
        );
    }
}

fn assert_rms_norm_parity(ctx: &VulkanContext, frame: &VulkanFrame) {
    let rows = 4usize;
    let n = 512usize;
    let eps = 1e-6f32;
    let x_init = lcg_values(rows * n, 11);
    let delta = lcg_values(rows * n, 12);
    let w = lcg_values(n, 13);

    let x_buf = upload_f32(ctx, &x_init);
    let d_buf = upload_f32(ctx, &delta);
    let w_buf = upload_f32(ctx, &w);
    let out_buf = VulkanBuffer::device_local(ctx, (rows * n * 4) as u64).expect("out");

    rms_norm_f32(
        ctx,
        frame,
        RmsNormCall {
            rows,
            n,
            eps,
            add_one_weight: false,
            x: VulkanRange::whole(&x_buf),
            delta: None,
            weight: VulkanRange::whole(&w_buf),
            out: VulkanRange::whole(&out_buf),
        },
    )
    .expect("plain rms_norm");
    let mut x_ref = x_init.clone();
    let want_plain = cpu_rms_norm(&mut x_ref, None, &w, rows, n, eps, false);
    assert_close(
        &download_f32(ctx, &out_buf, rows * n),
        &want_plain,
        1e-5,
        1e-5,
        "rms_norm plain",
    );

    rms_norm_f32(
        ctx,
        frame,
        RmsNormCall {
            rows,
            n,
            eps,
            add_one_weight: true,
            x: VulkanRange::whole(&x_buf),
            delta: Some(VulkanRange::whole(&d_buf)),
            weight: VulkanRange::whole(&w_buf),
            out: VulkanRange::whole(&out_buf),
        },
    )
    .expect("delta + add_one rms_norm");
    let mut x_ref2 = x_init.clone();
    let want_delta = cpu_rms_norm(&mut x_ref2, Some(&delta), &w, rows, n, eps, true);
    assert_close(
        &download_f32(ctx, &x_buf, rows * n),
        &x_ref2,
        1e-6,
        1e-6,
        "rms_norm x in-place",
    );
    assert_close(
        &download_f32(ctx, &out_buf, rows * n),
        &want_delta,
        1e-5,
        1e-5,
        "rms_norm delta add_one",
    );
}

fn assert_swiglu_parity(ctx: &VulkanContext, frame: &VulkanFrame) {
    let rows = 3usize;
    let n_ff = 300usize;
    let ld = 2 * n_ff;
    let gu = lcg_values(rows * ld, 21);
    let gu_buf = upload_f32(ctx, &gu);
    let out_buf = VulkanBuffer::device_local(ctx, (rows * n_ff * 4) as u64).expect("out");
    swiglu_f32(
        ctx,
        frame,
        SwigluCall {
            rows,
            n_ff,
            gate_offset: 0,
            up_offset: n_ff,
            ld_gate: ld,
            ld_up: ld,
            ld_out: n_ff,
            gate: VulkanRange::whole(&gu_buf),
            up: VulkanRange::whole(&gu_buf),
            out: VulkanRange::whole(&out_buf),
        },
    )
    .expect("swiglu concat");
    let mut want = vec![0.0f32; rows * n_ff];
    for r in 0..rows {
        for c in 0..n_ff {
            let g = gu[r * ld + c];
            let u = gu[r * ld + n_ff + c];
            want[r * n_ff + c] = (g / (1.0 + (-g).exp())) * u;
        }
    }
    assert_close(
        &download_f32(ctx, &out_buf, rows * n_ff),
        &want,
        1e-5,
        1e-5,
        "swiglu concat",
    );
}

#[allow(clippy::too_many_arguments)]
fn assert_quant_matvec_shape(
    ctx: &VulkanContext,
    frame: &VulkanFrame,
    rows: usize,
    cols: usize,
    n_tokens: usize,
    ld_y: usize,
    col_off: usize,
    include_k_quants: bool,
) {
    let x = lcg_values(n_tokens * cols, 31);
    let q8_bytes = encode_q8_0(rows, cols, 32);
    let q4_bytes = if include_k_quants {
        encode_q4_k(rows, cols, 33)
    } else {
        Vec::new()
    };
    let q6_bytes = if include_k_quants {
        encode_q6_k(rows, cols, 34)
    } else {
        Vec::new()
    };
    let mut entries: Vec<(&str, VulkanWeightEncoding, usize, usize, &[u8])> =
        vec![("w_q8", VulkanWeightEncoding::Q80, rows, cols, &q8_bytes)];
    let mut checks: Vec<(&str, GgufType, &[u8])> = vec![("w_q8", GgufType::Q80, &q8_bytes)];
    if include_k_quants {
        entries.push(("w_q4", VulkanWeightEncoding::Q4K, rows, cols, &q4_bytes));
        entries.push(("w_q6", VulkanWeightEncoding::Q6K, rows, cols, &q6_bytes));
        checks.push(("w_q4", GgufType::Q4K, &q4_bytes));
        checks.push(("w_q6", GgufType::Q6K, &q6_bytes));
    }
    let weights = VulkanWeights::from_host_tensors(ctx, &[], &entries).expect("quant weights");
    let x_buf = upload_f32(ctx, &x);
    let y_buf = VulkanBuffer::device_local(ctx, (n_tokens * ld_y * 4) as u64).expect("y");
    for (name, ty, raw) in checks {
        let label = format!("{name}({rows}x{cols}x{n_tokens})");
        y_buf.zero(frame).expect("zero y");
        let w = weights.native("test", name).expect("weight");
        let w_range = weights.weight_range(w).expect("w_range");
        matvec_gguf(
            ctx,
            frame,
            GgufMatvecCall {
                weight: w,
                w_range,
                x: VulkanRange::whole(&x_buf),
                y: VulkanRange::whole(&y_buf),
                n_tokens,
                ld_y,
                col_off,
            },
        )
        .expect("matvec");
        let deq = gguf_dequant::dequantize(ty, raw).expect("dequantize cpu oracle");
        let got = download_f32(ctx, &y_buf, n_tokens * ld_y);
        for tok in 0..n_tokens {
            let row_slice = &got[tok * ld_y..(tok + 1) * ld_y];
            assert!(
                row_slice[..col_off].iter().all(|&v| v == 0.0),
                "{label} prefix clobbered"
            );
            assert!(
                row_slice[col_off + rows..].iter().all(|&v| v == 0.0),
                "{label} suffix clobbered"
            );
            let want: Vec<f32> = (0..rows)
                .map(|r| {
                    let mut acc = 0.0f64;
                    for c in 0..cols {
                        acc += (deq[r * cols + c] as f64) * (x[tok * cols + c] as f64);
                    }
                    acc as f32
                })
                .collect();
            assert_close(
                &row_slice[col_off..col_off + rows],
                &want,
                2e-4,
                2e-4,
                &label,
            );
        }
    }
}

fn assert_quant_matvec_parity(ctx: &VulkanContext, frame: &VulkanFrame) {
    assert_quant_matvec_shape(ctx, frame, 37, 512, 3, 128, 19, true);
    assert_quant_matvec_shape(ctx, frame, 13, 256, 2, 32, 5, true);
    assert_quant_matvec_shape(ctx, frame, 11, 768, 1, 16, 3, true);
    assert_quant_matvec_shape(ctx, frame, 9, 32, 1, 16, 2, false);
    assert_quant_matvec_shape(ctx, frame, 9, 288, 2, 16, 1, false);
    assert_quant_matvec_shape(ctx, frame, 8, 512, 5, 10, 2, true);
    assert_quant_matvec_shape(ctx, frame, 6, 768, 3, 10, 2, true);
    assert_quant_matvec_shape(ctx, frame, 6, 512, 1, 10, 2, true);
    assert_quant_matvec_shape(ctx, frame, 5, 256, 1, 8, 1, true);
    assert_quant_matvec_shape(ctx, frame, 13, 256, 16, 24, 3, true);
    assert_quant_matvec_shape(ctx, frame, 11, 256, 19, 24, 4, true);
    let q8_bytes = encode_q8_0(1, 32, 32);
    let weights = VulkanWeights::from_host_tensors(
        ctx,
        &[],
        &[("w_q8", VulkanWeightEncoding::Q80, 1, 32, &q8_bytes)],
    )
    .expect("q8 weight");
    let w = weights.native("test", "w_q8").expect("weight");
    let w_range = weights.weight_range(w).expect("w_range");
    let x_buf = upload_f32(ctx, &[1.0f32; 33]);
    let y_buf = VulkanBuffer::device_local(ctx, 4).expect("y");
    let unaligned_x = VulkanRange::whole(&x_buf)
        .slice(4, 32 * 4)
        .expect("unaligned x slice");
    let err = matvec_gguf(
        ctx,
        frame,
        GgufMatvecCall {
            weight: w,
            w_range,
            x: unaligned_x,
            y: VulkanRange::whole(&y_buf),
            n_tokens: 1,
            ld_y: 1,
            col_off: 0,
        },
    )
    .expect_err("unaligned x offset must fail");
    match err {
        EngError::BadRequest(msg) => {
            assert!(msg.contains("16-byte aligned"), "{msg}");
        }
        other => panic!("expected BadRequest, got {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_attn_prep_decode(
    proj: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    sinks: Option<&[f32]>,
    k_cache: &mut [f16],
    v_cache: &mut [f16],
    m: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    n_rot: usize,
    p0: usize,
    cache_rows: usize,
    window: usize,
    ring: usize,
    has_gate: bool,
    eps: f32,
    rope_base: f32,
) -> Vec<f32> {
    let q_stride = if has_gate { 2 * head_dim } else { head_dim };
    let ld = n_head * q_stride + 2 * n_kv_head * head_dim;
    let half_rot = n_rot / 2;
    let mut q_all = vec![0.0f32; m * n_head * head_dim];

    for t in 0..m {
        let pos = p0 + t;
        let cell = if ring > 0 { pos % ring } else { pos };
        let row_base = t * ld;
        for h in 0..n_head {
            let src = &proj[row_base + h * q_stride..row_base + h * q_stride + head_dim];
            let mut tmp = src.to_vec();
            let sum_sq: f64 = tmp.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let rstd = 1.0 / (sum_sq / head_dim as f64 + eps as f64).sqrt();
            for d in 0..head_dim {
                tmp[d] = (tmp[d] as f64 * rstd * q_norm[d] as f64) as f32;
            }
            let out = &mut q_all[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
            out.copy_from_slice(&tmp);
            for pair in 0..half_rot {
                let freq = rope_base.powf(-(2.0 * pair as f32) / n_rot as f32);
                let theta = pos as f64 * freq as f64;
                let (s, c) = (theta.sin() as f32, theta.cos() as f32);
                out[pair] = tmp[pair] * c - tmp[pair + half_rot] * s;
                out[pair + half_rot] = tmp[pair] * s + tmp[pair + half_rot] * c;
            }
        }
        for kh in 0..n_kv_head {
            let k_src = &proj[row_base + n_head * q_stride + kh * head_dim
                ..row_base + n_head * q_stride + (kh + 1) * head_dim];
            let mut tmp = k_src.to_vec();
            let sum_sq: f64 = tmp.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let rstd = 1.0 / (sum_sq / head_dim as f64 + eps as f64).sqrt();
            for d in 0..head_dim {
                tmp[d] = (tmp[d] as f64 * rstd * k_norm[d] as f64) as f32;
            }
            let mut rot = tmp.clone();
            for pair in 0..half_rot {
                let freq = rope_base.powf(-(2.0 * pair as f32) / n_rot as f32);
                let theta = pos as f64 * freq as f64;
                let (s, c) = (theta.sin() as f32, theta.cos() as f32);
                rot[pair] = tmp[pair] * c - tmp[pair + half_rot] * s;
                rot[pair + half_rot] = tmp[pair] * s + tmp[pair + half_rot] * c;
            }
            let dst = (cell * n_kv_head + kh) * head_dim;
            for d in 0..head_dim {
                k_cache[dst + d] = f16::from_f32(rot[d]);
            }
            let v_src = &proj[row_base + n_head * q_stride + (n_kv_head + kh) * head_dim
                ..row_base + n_head * q_stride + (n_kv_head + kh + 1) * head_dim];
            for d in 0..head_dim {
                v_cache[dst + d] = f16::from_f32(v_src[d]);
            }
        }
    }

    let _ = cache_rows;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let group_size = n_head / n_kv_head;
    let mut out = vec![0.0f32; m * n_head * head_dim];
    for t in 0..m {
        let end_pos = p0 + t + 1;
        let mut start_pos = if window > 0 && end_pos > window {
            end_pos - window
        } else {
            0
        };
        if ring > 0 && end_pos - start_pos > ring {
            start_pos = end_pos - ring;
        }
        for qh in 0..n_head {
            let kvh = qh / group_size;
            let q_vec = &q_all[(t * n_head + qh) * head_dim..(t * n_head + qh + 1) * head_dim];
            let mut max_s = sinks.map_or(f64::NEG_INFINITY, |s| s[qh] as f64);
            let mut scores = Vec::with_capacity(end_pos - start_pos);
            for pos in start_pos..end_pos {
                let cell = if ring > 0 { pos % ring } else { pos };
                let k_off = (cell * n_kv_head + kvh) * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += (q_vec[d] as f64) * (k_cache[k_off + d].to_f32() as f64);
                }
                let s = dot * scale as f64;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = sinks.map_or(0.0f64, |s| (s[qh] as f64 - max_s).exp());
            let mut acc = vec![0.0f64; head_dim];
            for (idx, pos) in (start_pos..end_pos).enumerate() {
                let cell = if ring > 0 { pos % ring } else { pos };
                let v_off = (cell * n_kv_head + kvh) * head_dim;
                let w = (scores[idx] - max_s).exp();
                denom += w;
                for d in 0..head_dim {
                    acc[d] += w * (v_cache[v_off + d].to_f32() as f64);
                }
            }
            for d in 0..head_dim {
                let mut val = (acc[d] / denom) as f32;
                if has_gate {
                    let g = proj[t * ld + qh * 2 * head_dim + head_dim + d];
                    val *= 1.0 / (1.0 + (-g).exp());
                }
                out[(t * n_head + qh) * head_dim + d] = val;
            }
        }
    }
    out
}

fn assert_attn_head_dim_parity(
    ctx: &VulkanContext,
    frame: &VulkanFrame,
    head_dim: usize,
    n_rot: usize,
    m: usize,
    has_gate: bool,
) {
    let n_head = 8usize;
    let n_kv_head = 2usize;
    let cache_rows = m + 2;
    let eps = 1e-6f32;
    let rope_base = 10_000.0f32;
    let q_stride = if has_gate { 2 * head_dim } else { head_dim };
    let ld = n_head * q_stride + 2 * n_kv_head * head_dim;
    let q_norm = lcg_values(head_dim, 61);
    let k_norm = lcg_values(head_dim, 62);
    let proj = lcg_values(m * ld, 63);
    let sinks_vec: Vec<f32> = (0..n_head).map(|h| -0.4 + h as f32 * 0.1).collect();
    let sinks = has_gate.then_some(sinks_vec.as_slice());

    let qn_buf = upload_f32(ctx, &q_norm);
    let kn_buf = upload_f32(ctx, &k_norm);
    let proj_buf = upload_f32(ctx, &proj);
    let sinks_buf = sinks.map(|s| upload_f32(ctx, s));
    let kv_bytes = (cache_rows * n_kv_head * head_dim * 2) as u64;
    let k_buf = VulkanBuffer::device_local(ctx, kv_bytes).expect("k_hd");
    let v_buf = VulkanBuffer::device_local(ctx, kv_bytes).expect("v_hd");
    k_buf.zero(frame).expect("zk_hd");
    v_buf.zero(frame).expect("zv_hd");
    let q_buf = VulkanBuffer::device_local(ctx, (m * n_head * head_dim * 4) as u64).expect("q_hd");
    let o_buf = VulkanBuffer::device_local(ctx, (m * n_head * head_dim * 4) as u64).expect("o_hd");

    attn_prep_rope(
        ctx,
        frame,
        AttnPrepCall {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            ld,
            rows: cache_rows,
            ring: 0,
            has_gate,
            eps,
            rope_base,
            proj: VulkanRange::whole(&proj_buf),
            q_norm: Some(VulkanRange::whole(&qn_buf)),
            k_norm: Some(VulkanRange::whole(&kn_buf)),
            inv_freq: None,
            position: PrepPosition::Immediate(0),
            k_cache: VulkanRange::whole(&k_buf),
            v_cache: VulkanRange::whole(&v_buf),
            q_out: VulkanRange::whole(&q_buf),
        },
    )
    .expect("attn_prep head_dim");
    attn_decode_gqa(
        ctx,
        frame,
        AttnDecodeCall {
            m,
            n_head,
            n_kv_head,
            head_dim,
            ld,
            cache_rows,
            window: 0,
            ring: 0,
            scale: 1.0 / (head_dim as f32).sqrt(),
            has_gate,
            kv_len: DecodeKvLen::Immediate(1),
            q: VulkanRange::whole(&q_buf),
            k_cache: VulkanRange::whole(&k_buf),
            v_cache: VulkanRange::whole(&v_buf),
            proj: has_gate.then(|| VulkanRange::whole(&proj_buf)),
            sinks: sinks_buf.as_ref().map(VulkanRange::whole),
            out: VulkanRange::whole(&o_buf),
        },
    )
    .expect("attn_decode head_dim");

    let mut k_ref = vec![f16::ZERO; cache_rows * n_kv_head * head_dim];
    let mut v_ref = vec![f16::ZERO; cache_rows * n_kv_head * head_dim];
    let want = cpu_attn_prep_decode(
        &proj, &q_norm, &k_norm, sinks, &mut k_ref, &mut v_ref, m, n_head, n_kv_head, head_dim,
        n_rot, 0, cache_rows, 0, 0, has_gate, eps, rope_base,
    );
    let label = format!("attn hd={head_dim} rot={n_rot} gate={has_gate}");
    assert_close(
        &download_f32(ctx, &o_buf, m * n_head * head_dim),
        &want,
        2e-3,
        2e-3,
        &label,
    );
}

fn assert_attn_parity(ctx: &VulkanContext, frame: &VulkanFrame) {
    let n_head = 8usize;
    let n_kv_head = 2usize;
    let head_dim = 128usize;
    let n_rot = 128usize;
    let cache_rows = 16usize;
    let eps = 1e-6f32;
    let rope_base = 5_000_000.0f32;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_norm = lcg_values(head_dim, 41);
    let k_norm = lcg_values(head_dim, 42);
    let qn_buf = upload_f32(ctx, &q_norm);
    let kn_buf = upload_f32(ctx, &k_norm);
    let kv_bytes = (cache_rows * n_kv_head * head_dim * 2) as u64;
    let k_buf = VulkanBuffer::device_local(ctx, kv_bytes).expect("k_cache");
    let v_buf = VulkanBuffer::device_local(ctx, kv_bytes).expect("v_cache");
    k_buf.zero(frame).expect("zero k");
    v_buf.zero(frame).expect("zero v");
    let mut k_ref = vec![f16::ZERO; cache_rows * n_kv_head * head_dim];
    let mut v_ref = vec![f16::ZERO; cache_rows * n_kv_head * head_dim];

    // Prefill chunk m=4, gated Q, linear cache.
    let m = 4usize;
    let ld = n_head * 2 * head_dim + 2 * n_kv_head * head_dim;
    let proj_chunk = lcg_values(m * ld, 43);
    let proj_buf = upload_f32(ctx, &proj_chunk);
    let q_out = VulkanBuffer::device_local(ctx, (m * n_head * head_dim * 4) as u64).expect("q");
    let out_buf = VulkanBuffer::device_local(ctx, (m * n_head * head_dim * 4) as u64).expect("o");
    frame.begin().expect("begin");
    attn_prep_rope(
        ctx,
        frame,
        AttnPrepCall {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            ld,
            rows: cache_rows,
            ring: 0,
            has_gate: true,
            eps,
            rope_base,
            proj: VulkanRange::whole(&proj_buf),
            q_norm: Some(VulkanRange::whole(&qn_buf)),
            k_norm: Some(VulkanRange::whole(&kn_buf)),
            inv_freq: None,
            position: PrepPosition::Immediate(0),
            k_cache: VulkanRange::whole(&k_buf),
            v_cache: VulkanRange::whole(&v_buf),
            q_out: VulkanRange::whole(&q_out),
        },
    )
    .expect("attn_prep chunk");
    attn_decode_gqa(
        ctx,
        frame,
        AttnDecodeCall {
            m,
            n_head,
            n_kv_head,
            head_dim,
            ld,
            cache_rows,
            window: 0,
            ring: 0,
            scale,
            has_gate: true,
            kv_len: DecodeKvLen::Immediate(1),
            q: VulkanRange::whole(&q_out),
            k_cache: VulkanRange::whole(&k_buf),
            v_cache: VulkanRange::whole(&v_buf),
            proj: Some(VulkanRange::whole(&proj_buf)),
            sinks: None,
            out: VulkanRange::whole(&out_buf),
        },
    )
    .expect("attn_decode chunk");
    frame.finish().expect("finish");
    let want_chunk = cpu_attn_prep_decode(
        &proj_chunk,
        &q_norm,
        &k_norm,
        None,
        &mut k_ref,
        &mut v_ref,
        m,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        0,
        cache_rows,
        0,
        0,
        true,
        eps,
        rope_base,
    );
    assert_close(
        &download_f32(ctx, &out_buf, m * n_head * head_dim),
        &want_chunk,
        2e-3,
        2e-3,
        "attn chunk gated",
    );

    // Ring + sliding window + sinks, split into causal steps with m <= ring (no WAW race).
    let ring = 4usize;
    let ring_bytes = (ring * n_kv_head * head_dim * 2) as u64;
    let rk_buf = VulkanBuffer::device_local(ctx, ring_bytes).expect("rk");
    let rv_buf = VulkanBuffer::device_local(ctx, ring_bytes).expect("rv");
    rk_buf.zero(frame).expect("zero rk");
    rv_buf.zero(frame).expect("zero rv");
    let mut rk_ref = vec![f16::ZERO; ring * n_kv_head * head_dim];
    let mut rv_ref = vec![f16::ZERO; ring * n_kv_head * head_dim];
    let ld_plain = (n_head + 2 * n_kv_head) * head_dim;
    let proj_ring = lcg_values(6 * ld_plain, 44);
    let sinks: Vec<f32> = (0..n_head).map(|h| -0.5 + h as f32 * 0.1).collect();
    let sinks_buf = upload_f32(ctx, &sinks);
    // Reject m > ring explicitly before touching the GPU.
    let pr_full = upload_f32(ctx, &proj_ring);
    let q_bad = VulkanBuffer::device_local(ctx, (6 * n_head * head_dim * 4) as u64).expect("qb");
    assert!(matches!(
        attn_prep_rope(
            ctx,
            frame,
            AttnPrepCall {
                m: 6,
                n_head,
                n_kv_head,
                head_dim,
                n_rot,
                ld: ld_plain,
                rows: ring,
                ring,
                has_gate: false,
                eps,
                rope_base,
                proj: VulkanRange::whole(&pr_full),
                q_norm: Some(VulkanRange::whole(&qn_buf)),
                k_norm: Some(VulkanRange::whole(&kn_buf)),
                inv_freq: None,
                position: PrepPosition::Immediate(0),
                k_cache: VulkanRange::whole(&rk_buf),
                v_cache: VulkanRange::whole(&rv_buf),
                q_out: VulkanRange::whole(&q_bad),
            },
        ),
        Err(EngError::BadRequest(_))
    ));
    for (p0_step, m_step) in [(0usize, 4usize), (4usize, 1usize), (5usize, 1usize)] {
        let step_proj = &proj_ring[p0_step * ld_plain..(p0_step + m_step) * ld_plain];
        let pr_buf = upload_f32(ctx, step_proj);
        let q_ring =
            VulkanBuffer::device_local(ctx, (m_step * n_head * head_dim * 4) as u64).expect("qr");
        let o_ring =
            VulkanBuffer::device_local(ctx, (m_step * n_head * head_dim * 4) as u64).expect("or");
        attn_prep_rope(
            ctx,
            frame,
            AttnPrepCall {
                m: m_step,
                n_head,
                n_kv_head,
                head_dim,
                n_rot,
                ld: ld_plain,
                rows: ring,
                ring,
                has_gate: false,
                eps,
                rope_base,
                proj: VulkanRange::whole(&pr_buf),
                q_norm: Some(VulkanRange::whole(&qn_buf)),
                k_norm: Some(VulkanRange::whole(&kn_buf)),
                inv_freq: None,
                position: PrepPosition::Immediate(p0_step as i32),
                k_cache: VulkanRange::whole(&rk_buf),
                v_cache: VulkanRange::whole(&rv_buf),
                q_out: VulkanRange::whole(&q_ring),
            },
        )
        .expect("attn_prep ring");
        attn_decode_gqa(
            ctx,
            frame,
            AttnDecodeCall {
                m: m_step,
                n_head,
                n_kv_head,
                head_dim,
                ld: ld_plain,
                cache_rows: ring,
                window: 4,
                ring,
                scale,
                has_gate: false,
                kv_len: DecodeKvLen::Immediate((p0_step + 1) as i32),
                q: VulkanRange::whole(&q_ring),
                k_cache: VulkanRange::whole(&rk_buf),
                v_cache: VulkanRange::whole(&rv_buf),
                proj: None,
                sinks: Some(VulkanRange::whole(&sinks_buf)),
                out: VulkanRange::whole(&o_ring),
            },
        )
        .expect("attn_decode ring");
        let want_ring = cpu_attn_prep_decode(
            step_proj,
            &q_norm,
            &k_norm,
            Some(&sinks),
            &mut rk_ref,
            &mut rv_ref,
            m_step,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            p0_step,
            ring,
            4,
            ring,
            false,
            eps,
            rope_base,
        );
        assert_close(
            &download_f32(ctx, &o_ring, m_step * n_head * head_dim),
            &want_ring,
            2e-3,
            2e-3,
            "attn ring sinks",
        );
    }

    // Out-of-range device kv_len writes quiet NaN without crashing.
    let bad_kv = VulkanBuffer::device_local(ctx, 4).expect("bad_kv");
    VulkanBuffer::upload(ctx, &bad_kv, 0, &0i32.to_le_bytes()).expect("up bad_kv");
    attn_decode_gqa(
        ctx,
        frame,
        AttnDecodeCall {
            m: 1,
            n_head,
            n_kv_head,
            head_dim,
            ld,
            cache_rows,
            window: 0,
            ring: 0,
            scale,
            has_gate: false,
            kv_len: DecodeKvLen::Device(VulkanRange::whole(&bad_kv)),
            q: VulkanRange::whole(&q_out),
            k_cache: VulkanRange::whole(&k_buf),
            v_cache: VulkanRange::whole(&v_buf),
            proj: None,
            sinks: None,
            out: VulkanRange::whole(&out_buf),
        },
    )
    .expect("attn_decode bad_kv");
    assert!(
        download_f32(ctx, &out_buf, n_head * head_dim)
            .iter()
            .all(|v| v.is_nan())
    );

    // Partial RoPE (n_rot < head_dim) with explicit inv_freq at head_dim=64.
    let hd64 = 64usize;
    let rot32 = 32usize;
    let inv_freq: Vec<f32> = (0..rot32 / 2)
        .map(|i| 10_000.0f32.powf(-(2.0 * i as f32) / rot32 as f32))
        .collect();
    let if_buf = upload_f32(ctx, &inv_freq);
    let qn64 = lcg_values(hd64, 45);
    let kn64 = lcg_values(hd64, 46);
    let qn64_buf = upload_f32(ctx, &qn64);
    let kn64_buf = upload_f32(ctx, &kn64);
    let ld64 = (n_head + 2 * n_kv_head) * hd64;
    let proj64 = lcg_values(2 * ld64, 47);
    let p64_buf = upload_f32(ctx, &proj64);
    let k64_buf = VulkanBuffer::device_local(ctx, (4 * n_kv_head * hd64 * 2) as u64).expect("k64");
    let v64_buf = VulkanBuffer::device_local(ctx, (4 * n_kv_head * hd64 * 2) as u64).expect("v64");
    k64_buf.zero(frame).expect("zk64");
    v64_buf.zero(frame).expect("zv64");
    let q64_buf = VulkanBuffer::device_local(ctx, (2 * n_head * hd64 * 4) as u64).expect("q64");
    let o64_buf = VulkanBuffer::device_local(ctx, (2 * n_head * hd64 * 4) as u64).expect("o64");
    attn_prep_rope(
        ctx,
        frame,
        AttnPrepCall {
            m: 2,
            n_head,
            n_kv_head,
            head_dim: hd64,
            n_rot: rot32,
            ld: ld64,
            rows: 4,
            ring: 0,
            has_gate: false,
            eps,
            rope_base: 10_000.0,
            proj: VulkanRange::whole(&p64_buf),
            q_norm: Some(VulkanRange::whole(&qn64_buf)),
            k_norm: Some(VulkanRange::whole(&kn64_buf)),
            inv_freq: Some(VulkanRange::whole(&if_buf)),
            position: PrepPosition::Immediate(0),
            k_cache: VulkanRange::whole(&k64_buf),
            v_cache: VulkanRange::whole(&v64_buf),
            q_out: VulkanRange::whole(&q64_buf),
        },
    )
    .expect("attn_prep hd64");
    attn_decode_gqa(
        ctx,
        frame,
        AttnDecodeCall {
            m: 2,
            n_head,
            n_kv_head,
            head_dim: hd64,
            ld: ld64,
            cache_rows: 4,
            window: 0,
            ring: 0,
            scale: 1.0 / (hd64 as f32).sqrt(),
            has_gate: false,
            kv_len: DecodeKvLen::Immediate(1),
            q: VulkanRange::whole(&q64_buf),
            k_cache: VulkanRange::whole(&k64_buf),
            v_cache: VulkanRange::whole(&v64_buf),
            proj: None,
            sinks: None,
            out: VulkanRange::whole(&o64_buf),
        },
    )
    .expect("attn_decode hd64");
    let mut k64_ref = vec![f16::ZERO; 4 * n_kv_head * hd64];
    let mut v64_ref = vec![f16::ZERO; 4 * n_kv_head * hd64];
    let want64 = cpu_attn_prep_decode(
        &proj64,
        &qn64,
        &kn64,
        None,
        &mut k64_ref,
        &mut v64_ref,
        2,
        n_head,
        n_kv_head,
        hd64,
        rot32,
        0,
        4,
        0,
        0,
        false,
        eps,
        10_000.0,
    );
    assert_close(
        &download_f32(ctx, &o64_buf, 2 * n_head * hd64),
        &want64,
        2e-3,
        2e-3,
        "attn hd64 partial rope inv_freq",
    );

    // Exercise all Wave32 register bands (h0..h3), partial h1 band half_dim=48, partial RoPE, gate, and sinks.
    assert_attn_head_dim_parity(ctx, frame, 96, 96, 3, false);
    assert_attn_head_dim_parity(ctx, frame, 192, 128, 2, true);
    assert_attn_head_dim_parity(ctx, frame, 256, 256, 2, true);
    assert_attn_split_and_prefill_parity(ctx, frame);

    // Out-of-range device position sets status bit 4 and writes quiet NaN.
    let bad_pos = VulkanBuffer::device_local(ctx, 4).expect("bad_pos");
    VulkanBuffer::upload(ctx, &bad_pos, 0, &(cache_rows as i32).to_le_bytes()).expect("up pos");
    let status = VulkanBuffer::device_local(ctx, 4).expect("status");
    status.zero(frame).expect("zero status");
    attn_prep_rope(
        ctx,
        frame,
        AttnPrepCall {
            m: 1,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            ld,
            rows: cache_rows,
            ring: 0,
            has_gate: true,
            eps,
            rope_base,
            proj: VulkanRange::whole(&proj_buf),
            q_norm: None,
            k_norm: None,
            inv_freq: None,
            position: PrepPosition::Device {
                pos: VulkanRange::whole(&bad_pos),
                status: VulkanRange::whole(&status),
            },
            k_cache: VulkanRange::whole(&k_buf),
            v_cache: VulkanRange::whole(&v_buf),
            q_out: VulkanRange::whole(&q_out),
        },
    )
    .expect("attn_prep oob");
    let mut status_bytes = [0u8; 4];
    VulkanBuffer::download(ctx, &status, 0, &mut status_bytes).expect("dl status");
    assert_eq!(u32_values(&status_bytes)[0] & 4, 4);
    let q_oob = download_f32(ctx, &q_out, n_head * head_dim);
    assert!(q_oob.iter().all(|v| v.is_nan()));
}

fn assert_attn_split_and_prefill_parity(ctx: &VulkanContext, frame: &VulkanFrame) {
    let n_head = 8usize;
    let n_kv_head = 2usize;
    let head_dim = 128usize;
    let n_rot = 128usize;
    let cache_rows = 24usize;
    let eps = 1e-6f32;
    let rope_base = 10_000.0f32;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let ld = n_head * 2 * head_dim + 2 * n_kv_head * head_dim;
    let q_norm = lcg_values(head_dim, 71);
    let k_norm = lcg_values(head_dim, 72);
    let sinks: Vec<f32> = (0..n_head).map(|h| -0.6 + h as f32 * 0.15).collect();
    let proj = lcg_values(21 * ld, 73);

    let qn_buf = upload_f32(ctx, &q_norm);
    let kn_buf = upload_f32(ctx, &k_norm);
    let sinks_buf = upload_f32(ctx, &sinks);
    let kv_bytes = (cache_rows * n_kv_head * head_dim * 2) as u64;
    let k_buf = VulkanBuffer::device_local(ctx, kv_bytes).expect("k_split");
    let v_buf = VulkanBuffer::device_local(ctx, kv_bytes).expect("v_split");
    k_buf.zero(frame).expect("zk_split");
    v_buf.zero(frame).expect("zv_split");
    let mut k_ref = vec![f16::ZERO; cache_rows * n_kv_head * head_dim];
    let mut v_ref = vec![f16::ZERO; cache_rows * n_kv_head * head_dim];

    // m=10 exercises tiled prefill tail warps; p0=10 crosses kTileKv=16; m=1 exercises 8-warp Split-KV.
    let steps: &[(usize, usize, &[usize])] = &[(0, 10, &[6]), (10, 10, &[0, 6]), (20, 1, &[6, 0])];
    for &(p0, m, windows) in steps {
        let step_proj = &proj[p0 * ld..(p0 + m) * ld];
        let proj_buf = upload_f32(ctx, step_proj);
        let q_buf =
            VulkanBuffer::device_local(ctx, (m * n_head * head_dim * 4) as u64).expect("q_split");
        let o_buf =
            VulkanBuffer::device_local(ctx, (m * n_head * head_dim * 4) as u64).expect("o_split");
        attn_prep_rope(
            ctx,
            frame,
            AttnPrepCall {
                m,
                n_head,
                n_kv_head,
                head_dim,
                n_rot,
                ld,
                rows: cache_rows,
                ring: 0,
                has_gate: true,
                eps,
                rope_base,
                proj: VulkanRange::whole(&proj_buf),
                q_norm: Some(VulkanRange::whole(&qn_buf)),
                k_norm: Some(VulkanRange::whole(&kn_buf)),
                inv_freq: None,
                position: PrepPosition::Immediate(p0 as i32),
                k_cache: VulkanRange::whole(&k_buf),
                v_cache: VulkanRange::whole(&v_buf),
                q_out: VulkanRange::whole(&q_buf),
            },
        )
        .expect("attn_prep split/prefill");
        let k_base = k_ref.clone();
        let v_base = v_ref.clone();
        for (i, &window) in windows.iter().enumerate() {
            attn_decode_gqa(
                ctx,
                frame,
                AttnDecodeCall {
                    m,
                    n_head,
                    n_kv_head,
                    head_dim,
                    ld,
                    cache_rows,
                    window,
                    ring: 0,
                    scale,
                    has_gate: true,
                    kv_len: DecodeKvLen::Immediate((p0 + 1) as i32),
                    q: VulkanRange::whole(&q_buf),
                    k_cache: VulkanRange::whole(&k_buf),
                    v_cache: VulkanRange::whole(&v_buf),
                    proj: Some(VulkanRange::whole(&proj_buf)),
                    sinks: Some(VulkanRange::whole(&sinks_buf)),
                    out: VulkanRange::whole(&o_buf),
                },
            )
            .expect("attn_decode split/prefill");
            let want = if i == 0 {
                cpu_attn_prep_decode(
                    step_proj,
                    &q_norm,
                    &k_norm,
                    Some(&sinks),
                    &mut k_ref,
                    &mut v_ref,
                    m,
                    n_head,
                    n_kv_head,
                    head_dim,
                    n_rot,
                    p0,
                    cache_rows,
                    window,
                    0,
                    true,
                    eps,
                    rope_base,
                )
            } else {
                let mut k_tmp = k_base.clone();
                let mut v_tmp = v_base.clone();
                cpu_attn_prep_decode(
                    step_proj,
                    &q_norm,
                    &k_norm,
                    Some(&sinks),
                    &mut k_tmp,
                    &mut v_tmp,
                    m,
                    n_head,
                    n_kv_head,
                    head_dim,
                    n_rot,
                    p0,
                    cache_rows,
                    window,
                    0,
                    true,
                    eps,
                    rope_base,
                )
            };
            let label = format!("attn split/prefill p0={p0} m={m} window={window}");
            assert_close(
                &download_f32(ctx, &o_buf, m * n_head * head_dim),
                &want,
                2e-3,
                2e-3,
                &label,
            );
        }
    }

    // m=9 at head_dim=256 exercises tiled prefill tail warps across all four h0..h3 register bands.
    assert_attn_head_dim_parity(ctx, frame, 256, 256, 9, true);

    // kv_len=300 exercises 2-pass multi-WG Flash-Decoding Split-KV (window=0, window=64, bad_kv).
    let long_rows = 304usize;
    let long_kv = 300usize;
    let long_proj = lcg_values(long_kv * ld, 79);
    let long_kv_bytes = (long_rows * n_kv_head * head_dim * 2) as u64;
    let lk_buf = VulkanBuffer::device_local(ctx, long_kv_bytes).expect("lk_flash");
    let lv_buf = VulkanBuffer::device_local(ctx, long_kv_bytes).expect("lv_flash");
    lk_buf.zero(frame).expect("zlk_flash");
    lv_buf.zero(frame).expect("zlv_flash");
    let mut lk_ref = vec![f16::ZERO; long_rows * n_kv_head * head_dim];
    let mut lv_ref = vec![f16::ZERO; long_rows * n_kv_head * head_dim];

    let prefix_proj = &long_proj[..(long_kv - 1) * ld];
    let prefix_buf = upload_f32(ctx, prefix_proj);
    let q_prefix = VulkanBuffer::device_local(ctx, ((long_kv - 1) * n_head * head_dim * 4) as u64)
        .expect("q_prefix");
    attn_prep_rope(
        ctx,
        frame,
        AttnPrepCall {
            m: long_kv - 1,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            ld,
            rows: long_rows,
            ring: 0,
            has_gate: true,
            eps,
            rope_base,
            proj: VulkanRange::whole(&prefix_buf),
            q_norm: Some(VulkanRange::whole(&qn_buf)),
            k_norm: Some(VulkanRange::whole(&kn_buf)),
            inv_freq: None,
            position: PrepPosition::Immediate(0),
            k_cache: VulkanRange::whole(&lk_buf),
            v_cache: VulkanRange::whole(&lv_buf),
            q_out: VulkanRange::whole(&q_prefix),
        },
    )
    .expect("attn_prep flash prefix");
    let _ = cpu_attn_prep_decode(
        prefix_proj,
        &q_norm,
        &k_norm,
        Some(&sinks),
        &mut lk_ref,
        &mut lv_ref,
        long_kv - 1,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        0,
        long_rows,
        1,
        0,
        true,
        eps,
        rope_base,
    );

    let last_proj = &long_proj[(long_kv - 1) * ld..];
    let last_buf = upload_f32(ctx, last_proj);
    let q_last = VulkanBuffer::device_local(ctx, (n_head * head_dim * 4) as u64).expect("q_last");
    let o_last = VulkanBuffer::device_local(ctx, (n_head * head_dim * 4) as u64).expect("o_last");
    attn_prep_rope(
        ctx,
        frame,
        AttnPrepCall {
            m: 1,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            ld,
            rows: long_rows,
            ring: 0,
            has_gate: true,
            eps,
            rope_base,
            proj: VulkanRange::whole(&last_buf),
            q_norm: Some(VulkanRange::whole(&qn_buf)),
            k_norm: Some(VulkanRange::whole(&kn_buf)),
            inv_freq: None,
            position: PrepPosition::Immediate((long_kv - 1) as i32),
            k_cache: VulkanRange::whole(&lk_buf),
            v_cache: VulkanRange::whole(&lv_buf),
            q_out: VulkanRange::whole(&q_last),
        },
    )
    .expect("attn_prep flash last");

    let lk_base = lk_ref.clone();
    let lv_base = lv_ref.clone();
    for window in [0usize, 64usize] {
        attn_decode_gqa(
            ctx,
            frame,
            AttnDecodeCall {
                m: 1,
                n_head,
                n_kv_head,
                head_dim,
                ld,
                cache_rows: long_rows,
                window,
                ring: 0,
                scale,
                has_gate: true,
                kv_len: DecodeKvLen::Immediate(long_kv as i32),
                q: VulkanRange::whole(&q_last),
                k_cache: VulkanRange::whole(&lk_buf),
                v_cache: VulkanRange::whole(&lv_buf),
                proj: Some(VulkanRange::whole(&last_buf)),
                sinks: Some(VulkanRange::whole(&sinks_buf)),
                out: VulkanRange::whole(&o_last),
            },
        )
        .expect("attn_decode flash");
        let mut lk_tmp = lk_base.clone();
        let mut lv_tmp = lv_base.clone();
        let want = cpu_attn_prep_decode(
            last_proj,
            &q_norm,
            &k_norm,
            Some(&sinks),
            &mut lk_tmp,
            &mut lv_tmp,
            1,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            long_kv - 1,
            long_rows,
            window,
            0,
            true,
            eps,
            rope_base,
        );
        let label = format!("attn flash decode kv_len={long_kv} window={window}");
        assert_close(
            &download_f32(ctx, &o_last, n_head * head_dim),
            &want,
            2e-3,
            2e-3,
            &label,
        );
    }

    // Device kv_len=0 on Flash-Decoding path writes quiet NaN from Pass 2.
    let bad_kv = VulkanBuffer::device_local(ctx, 4).expect("bad_kv_flash");
    VulkanBuffer::upload(ctx, &bad_kv, 0, &0i32.to_le_bytes()).expect("up bad_kv_flash");
    attn_decode_gqa(
        ctx,
        frame,
        AttnDecodeCall {
            m: 1,
            n_head,
            n_kv_head,
            head_dim,
            ld,
            cache_rows: long_rows,
            window: 0,
            ring: 0,
            scale,
            has_gate: true,
            kv_len: DecodeKvLen::Device(VulkanRange::whole(&bad_kv)),
            q: VulkanRange::whole(&q_last),
            k_cache: VulkanRange::whole(&lk_buf),
            v_cache: VulkanRange::whole(&lv_buf),
            proj: Some(VulkanRange::whole(&last_buf)),
            sinks: Some(VulkanRange::whole(&sinks_buf)),
            out: VulkanRange::whole(&o_last),
        },
    )
    .expect("attn_decode flash bad_kv");
    assert!(
        download_f32(ctx, &o_last, n_head * head_dim)
            .iter()
            .all(|v| v.is_nan())
    );
}

fn assert_batched_device_contract_parity(ctx: &VulkanContext, frame: &VulkanFrame) {
    let alloc = OnVulkan(ctx, frame);
    let d = 256usize;
    let n_ff = 256usize;
    let x_init = lcg_values(d, 51);
    let norm_w = lcg_values(d, 52);
    let w_gate = encode_q4_k(n_ff, d, 53);
    let w_up = encode_q6_k(n_ff, d, 54);
    let norm_bytes = f32_bytes(&norm_w);
    let weights = VulkanWeights::from_host_tensors(
        ctx,
        &[("norm.w", &norm_bytes)],
        &[
            ("gate", VulkanWeightEncoding::Q4K, n_ff, d, &w_gate),
            ("up", VulkanWeightEncoding::Q6K, n_ff, d, &w_up),
        ],
    )
    .expect("weights");
    let x_buf = upload_f32(ctx, &x_init);
    let normed = alloc.floats(d).expect("normed");
    let gu = alloc.zeroed(2 * n_ff * 4).expect("gu");
    let act = alloc.floats(n_ff).expect("act");
    let dummy = alloc.bytes(0).expect("zero clamp");
    assert!(dummy.size() >= 4);
    let io = StepIo::<Vulkan> {
        family: "test",
        ctx,
        stream: frame,
        weights: &weights,
        derived: None,
        product_q8: &dummy,
        fixup: &dummy,
        exact: true,
    };
    frame.begin().expect("begin batch");
    Vulkan::norm(
        &io,
        1,
        Norm {
            d,
            eps: 1e-6,
            x: Vulkan::buffer_range(&x_buf, 0, d * 4).expect("x"),
            delta: None,
            weight: io.raw("norm.w").expect("nw"),
        },
        Vulkan::buffer_range(&normed, 0, d * 4).expect("y"),
        Vulkan::buffer_range(&dummy, 0, 4).expect("q8"),
    )
    .expect("norm");
    let x_rows = Rows::both(&dummy, &normed);
    let gate_out = Out {
        dst: Vulkan::buffer_range(&gu, 0, 2 * n_ff * 4).expect("gu"),
        ld: 2 * n_ff,
        col_off: 0,
    };
    let up_out = Out {
        dst: Vulkan::buffer_range(&gu, 0, 2 * n_ff * 4).expect("gu"),
        ld: 2 * n_ff,
        col_off: n_ff,
    };
    io.project_into(io.native("gate").expect("gate"), x_rows, 1, gate_out)
        .expect("proj gate");
    io.project_into(io.native("up").expect("up"), x_rows, 1, up_out)
        .expect("proj up");
    Vulkan::swiglu_join(
        &io,
        1,
        n_ff,
        ffn::Scratch {
            gate: gate_out,
            up: up_out,
            act: Rows::both(&dummy, &act),
        },
        false,
    )
    .expect("swiglu_join");
    frame.finish().expect("finish batch");

    let mut x_ref = x_init;
    let normed_ref = cpu_rms_norm(&mut x_ref, None, &norm_w, 1, d, 1e-6, false);
    let dg = gguf_dequant::dequantize(GgufType::Q4K, &w_gate).expect("deq gate");
    let du = gguf_dequant::dequantize(GgufType::Q6K, &w_up).expect("deq up");
    let mut want = vec![0.0f32; n_ff];
    for r in 0..n_ff {
        let g: f64 = (0..d)
            .map(|c| dg[r * d + c] as f64 * normed_ref[c] as f64)
            .sum();
        let u: f64 = (0..d)
            .map(|c| du[r * d + c] as f64 * normed_ref[c] as f64)
            .sum();
        let g32 = g as f32;
        want[r] = (g32 / (1.0 + (-g32).exp())) * u as f32;
    }
    assert_close(
        &download_f32(ctx, &act, n_ff),
        &want,
        5e-4,
        5e-4,
        "batched Device for Vulkan",
    );
}

#[test]
fn plan_weight_slabs_aligns_splits_and_rejects_oversize() {
    let (places, slabs) =
        plan_weight_slabs(&[("a", 100), ("b", 300), ("c", 500)], 768).expect("plan");
    assert_eq!(places[0], (0, 0));
    assert_eq!(places[1], (0, WEIGHT_ALIGN));
    assert_eq!(places[2], (1, 0));
    assert_eq!(slabs, vec![WEIGHT_ALIGN + 300, 500]);

    let err = plan_weight_slabs(&[("huge", 1024)], 512).expect_err("oversize");
    assert!(matches!(err, EngError::BadRequest(_)));

    let (odd_places, odd_slabs) = plan_weight_slabs(&[("odd_q8", 34)], 256).expect("odd plan");
    assert_eq!(odd_places, vec![(0, 0)]);
    assert_eq!(odd_slabs, vec![36]);
}

#[test]
fn weight_encoding_rejects_bad_width_and_unknown_gguf_type() {
    assert_eq!(
        VulkanWeightEncoding::from_gguf(GgufType::Q4K).expect("q4k"),
        VulkanWeightEncoding::Q4K
    );
    assert!(matches!(
        VulkanWeightEncoding::from_gguf(GgufType::Iq4Nl),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        VulkanWeightEncoding::Q4K.byte_len(4, 128),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(
        VulkanWeightEncoding::Q80.byte_len(2, 64).expect("q8 bytes"),
        136
    );
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn rms_norm_f32_matches_cpu_oracle() {
    let ctx = super::test_context();
    let frame = VulkanFrame::new(&ctx).expect("frame");
    assert_rms_norm_parity(&ctx, &frame);
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn swiglu_f32_matches_cpu_oracle() {
    let ctx = super::test_context();
    let frame = VulkanFrame::new(&ctx).expect("frame");
    assert_swiglu_parity(&ctx, &frame);
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn quantized_matvec_matches_gguf_dequant_cpu_oracle() {
    let ctx = super::test_context();
    let frame = VulkanFrame::new(&ctx).expect("frame");
    assert_quant_matvec_parity(&ctx, &frame);
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn attn_prep_and_decode_gqa_matches_cpu_oracle() {
    let ctx = super::test_context();
    let frame = VulkanFrame::new(&ctx).expect("frame");
    assert_attn_parity(&ctx, &frame);
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn batched_vulkan_frame_runs_shared_step_device_contract() {
    let ctx = super::test_context();
    let frame = VulkanFrame::new(&ctx).expect("frame");
    assert_batched_device_contract_parity(&ctx, &frame);
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn all_available_vulkan_devices_pass_stage1_parity() {
    let devices = VulkanContext::enumerate_devices().expect("enumerate vulkan devices");
    assert!(
        !devices.is_empty(),
        "expected at least one Vulkan 1.3 device"
    );
    for (index, name) in devices {
        let ctx = VulkanContext::open_index(index)
            .unwrap_or_else(|error| panic!("open [{index}] {name:?}: {error:?}"));
        let frame = VulkanFrame::new(&ctx).expect("frame");
        eprintln!("[vulkan] stage1 [{index}] {}", ctx.capabilities().summary());
        assert_rms_norm_parity(&ctx, &frame);
        assert_swiglu_parity(&ctx, &frame);
        assert_quant_matvec_parity(&ctx, &frame);
        assert_attn_parity(&ctx, &frame);
        assert_batched_device_contract_parity(&ctx, &frame);
    }
}
