use half::f16;

use super::super::super::{DeviceBuffer, MetalContext};
use super::{
    ATTN_STATUS_INVALID_STEP_STATE, AttnPrepCall, AttnPrepChunkCall, AttnPrepShape, RopeParams,
    SlotMode,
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

fn read_f16s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let raw = buf.read(0, count * 2).expect("read f16s");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| f16::from_bits(u16::from_le_bytes(*chunk)).to_f32())
        .collect()
}

fn cpu_norm_and_rope(
    src: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    n_rot: usize,
    pos: usize,
    rope_base: f32,
    inv_freq: Option<&[f32]>,
) -> Vec<f32> {
    let d = src.len();
    let mut vals = src.to_vec();
    if let Some(w) = weight {
        let mean_sq = vals.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64;
        let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt();
        for (v, &g) in vals.iter_mut().zip(w) {
            *v = (*v as f64 * inv_rms * g as f64) as f32;
        }
    }
    let half = n_rot / 2;
    let mut out = vals.clone();
    for pair in 0..half {
        let freq = match inv_freq {
            Some(tbl) => tbl[pair] as f64,
            None => (rope_base as f64).powf(-(2.0 * pair as f64) / n_rot as f64),
        };
        let theta = pos as f64 * freq;
        let (s, c) = theta.sin_cos();
        let x0 = vals[pair] as f64;
        let x1 = vals[pair + half] as f64;
        out[pair] = (x0 * c - x1 * s) as f32;
        out[pair + half] = (x0 * s + x1 * c) as f32;
    }
    out
}

#[test]
fn attn_prep_gated_256_and_ring_128_match_cpu_reference() {
    let ctx = MetalContext::new().expect("Metal context");

    // Case 1: Qwen3.6-style gated head_dim=256, partial n_rot=64, linear Position cache, m=3.
    {
        let (m, n_head, n_kv_head, head_dim, n_rot, rows, pos0) = (3, 4, 1, 256, 64, 12, 5);
        let ld = n_head * 2 * head_dim + n_kv_head * 2 * head_dim + 8;
        let eps = 1e-6f32;
        let rope_base = 10_000_000.0f32;

        let proj: Vec<f32> = (0..m * ld)
            .map(|i| (((i * 29 + 7) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let q_norm: Vec<f32> = (0..head_dim)
            .map(|i| 0.85 + (i % 9) as f32 * 0.04)
            .collect();
        let k_norm: Vec<f32> = (0..head_dim)
            .map(|i| 1.15 - (i % 7) as f32 * 0.03)
            .collect();

        let proj_buf = upload_f32s(&ctx, &proj);
        let qn_buf = upload_f32s(&ctx, &q_norm);
        let kn_buf = upload_f32s(&ctx, &k_norm);
        let k_cache = ctx
            .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
            .unwrap();
        let v_cache = ctx
            .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
            .unwrap();
        let q_out = ctx.allocate(m * n_head * head_dim * 4).unwrap();
        let pos_buf = ctx.upload(&(pos0 as i32).to_le_bytes()).unwrap();
        let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();

        ctx.attn_prep(AttnPrepCall {
            shape: AttnPrepShape {
                m,
                n_head,
                n_kv_head,
                head_dim,
                n_rot,
                has_gate: true,
                slot: SlotMode::Position,
                rows,
                ld,
            },
            rope: RopeParams { eps, rope_base },
            proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
            q_norm: Some(qn_buf.range(0, qn_buf.bytes()).unwrap()),
            k_norm: Some(kn_buf.range(0, kn_buf.bytes()).unwrap()),
            inv_freq: None,
            k_cache: k_cache.range(0, k_cache.bytes()).unwrap(),
            v_cache: v_cache.range(0, v_cache.bytes()).unwrap(),
            q: q_out.range(0, q_out.bytes()).unwrap(),
            pos: pos_buf.range(0, 4).unwrap(),
            status: status_buf.range(0, 4).unwrap(),
        })
        .expect("attn_prep gated 256");

        assert_eq!(read_f32s(&status_buf, 1)[0].to_bits(), 0);
        let got_q = read_f32s(&q_out, m * n_head * head_dim);
        let got_k = read_f16s(&k_cache, rows * n_kv_head * head_dim);
        let got_v = read_f16s(&v_cache, rows * n_kv_head * head_dim);

        for t in 0..m {
            let pos = pos0 + t;
            for h in 0..n_head {
                let src = &proj[t * ld + h * 2 * head_dim..t * ld + h * 2 * head_dim + head_dim];
                let want = cpu_norm_and_rope(src, Some(&q_norm), eps, n_rot, pos, rope_base, None);
                for d in 0..head_dim {
                    let got = got_q[(t * n_head + h) * head_dim + d];
                    assert!(
                        (got - want[d]).abs() <= 1e-4,
                        "q t={t} h={h} d={d}: {got} vs {}",
                        want[d]
                    );
                }
            }
            for kh in 0..n_kv_head {
                let k_base = t * ld + n_head * 2 * head_dim + kh * head_dim;
                let v_base = t * ld + n_head * 2 * head_dim + (n_kv_head + kh) * head_dim;
                let want_k = cpu_norm_and_rope(
                    &proj[k_base..k_base + head_dim],
                    Some(&k_norm),
                    eps,
                    n_rot,
                    pos,
                    rope_base,
                    None,
                );
                for d in 0..head_dim {
                    let gk = got_k[(pos * n_kv_head + kh) * head_dim + d];
                    let wk = f16::from_f32(want_k[d]).to_f32();
                    assert!(
                        (gk - wk).abs() <= 2e-3,
                        "k t={t} kh={kh} d={d}: {gk} vs {wk}"
                    );
                    let gv = got_v[(pos * n_kv_head + kh) * head_dim + d];
                    let wv = f16::from_f32(proj[v_base + d]).to_f32();
                    assert_eq!(gv, wv, "v t={t} kh={kh} d={d}");
                }
            }
        }
    }

    // Case 2: Ungated head_dim=128, Ring(4) wraparound at pos=3..6, custom inv_freq, no Q/K norm.
    {
        let (m, n_head, n_kv_head, head_dim, n_rot, rows, pos0) = (3, 4, 2, 128, 128, 4, 3);
        let ld = n_head * head_dim + n_kv_head * 2 * head_dim;
        let proj: Vec<f32> = (0..m * ld)
            .map(|i| (((i * 19 + 3) % 23) as f32 - 11.0) * 0.06)
            .collect();
        let inv_freq: Vec<f32> = (0..n_rot / 2)
            .map(|i| 1.0 / (10_000.0f32).powf(2.0 * i as f32 / n_rot as f32) * 0.9)
            .collect();

        let proj_buf = upload_f32s(&ctx, &proj);
        let inv_buf = upload_f32s(&ctx, &inv_freq);
        let k_cache = ctx
            .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
            .unwrap();
        let v_cache = ctx
            .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
            .unwrap();
        let q_out = ctx.allocate(m * n_head * head_dim * 4).unwrap();
        let pos_buf = ctx.upload(&(pos0 as i32).to_le_bytes()).unwrap();
        let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();

        ctx.attn_prep(AttnPrepCall {
            shape: AttnPrepShape {
                m,
                n_head,
                n_kv_head,
                head_dim,
                n_rot,
                has_gate: false,
                slot: SlotMode::Ring(4),
                rows,
                ld,
            },
            rope: RopeParams {
                eps: 1e-5,
                rope_base: 10_000.0,
            },
            proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
            q_norm: None,
            k_norm: None,
            inv_freq: Some(inv_buf.range(0, inv_buf.bytes()).unwrap()),
            k_cache: k_cache.range(0, k_cache.bytes()).unwrap(),
            v_cache: v_cache.range(0, v_cache.bytes()).unwrap(),
            q: q_out.range(0, q_out.bytes()).unwrap(),
            pos: pos_buf.range(0, 4).unwrap(),
            status: status_buf.range(0, 4).unwrap(),
        })
        .expect("attn_prep ring 128");

        assert_eq!(read_f32s(&status_buf, 1)[0].to_bits(), 0);
        let got_k = read_f16s(&k_cache, rows * n_kv_head * head_dim);
        for t in 0..m {
            let pos = pos0 + t;
            let cell = pos % 4;
            for kh in 0..n_kv_head {
                let k_base = t * ld + n_head * head_dim + kh * head_dim;
                let want_k = cpu_norm_and_rope(
                    &proj[k_base..k_base + head_dim],
                    None,
                    1e-5,
                    n_rot,
                    pos,
                    10_000.0,
                    Some(&inv_freq),
                );
                for d in 0..head_dim {
                    let gk = got_k[(cell * n_kv_head + kh) * head_dim + d];
                    let wk = f16::from_f32(want_k[d]).to_f32();
                    assert!(
                        (gk - wk).abs() <= 2e-3,
                        "ring k t={t} cell={cell} d={d}: {gk} vs {wk}"
                    );
                }
            }
        }
    }
}

#[test]
fn attn_prep_out_of_range_pos_marks_status_poisons_q_and_skips_kv() {
    let ctx = MetalContext::new().expect("Metal context");
    let (m, n_head, n_kv_head, head_dim, rows) = (2, 2, 1, 64, 4);
    let ld = n_head * head_dim + n_kv_head * 2 * head_dim;
    let proj_buf = upload_f32s(&ctx, &vec![1.0f32; m * ld]);
    let sentinel = f16::from_f32(3.5).to_bits().to_le_bytes();
    let k_init: Vec<u8> = (0..rows * n_kv_head * head_dim)
        .flat_map(|_| sentinel)
        .collect();
    let k_cache = ctx.upload(&k_init).unwrap();
    let v_cache = ctx.upload(&k_init).unwrap();
    let q_out = upload_f32s(&ctx, &vec![0.0f32; m * n_head * head_dim]);
    let pos_buf = ctx.upload(&3i32.to_le_bytes()).unwrap(); // 3 + 2 = 5 > rows=4
    let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();

    ctx.attn_prep(AttnPrepCall {
        shape: AttnPrepShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot: 64,
            has_gate: false,
            slot: SlotMode::Position,
            rows,
            ld,
        },
        rope: RopeParams {
            eps: 1e-5,
            rope_base: 10_000.0,
        },
        proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
        q_norm: None,
        k_norm: None,
        inv_freq: None,
        k_cache: k_cache.range(0, k_cache.bytes()).unwrap(),
        v_cache: v_cache.range(0, v_cache.bytes()).unwrap(),
        q: q_out.range(0, q_out.bytes()).unwrap(),
        pos: pos_buf.range(0, 4).unwrap(),
        status: status_buf.range(0, 4).unwrap(),
    })
    .expect("attn_prep invalid pos");

    let status = i32::from_le_bytes(status_buf.read(0, 4).unwrap().try_into().unwrap());
    assert_eq!(status, ATTN_STATUS_INVALID_STEP_STATE);
    for v in read_f32s(&q_out, m * n_head * head_dim) {
        assert_eq!(v.to_bits(), 0x7fc0_0000);
    }
    assert_eq!(k_cache.read(0, k_init.len()).unwrap(), k_init);
    assert_eq!(v_cache.read(0, k_init.len()).unwrap(), k_init);
}

#[test]
fn attn_prep_chunk_matches_device_pos_bit_for_bit() {
    let ctx = MetalContext::new().expect("Metal context");
    let (m, n_head, n_kv_head, head_dim, n_rot, rows, p0) = (3, 4, 2, 64, 32, 16, 5);
    let ld = n_head * 2 * head_dim + n_kv_head * 2 * head_dim + 16;
    let proj: Vec<f32> = (0..m * ld)
        .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.06)
        .collect();
    let q_norm: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let k_norm: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
    let inv_freq: Vec<f32> = (0..n_rot / 2)
        .map(|i| 10_000.0f32.powf(-(2.0 * i as f32) / n_rot as f32))
        .collect();

    let proj_buf = upload_f32s(&ctx, &proj);
    let qn_buf = upload_f32s(&ctx, &q_norm);
    let kn_buf = upload_f32s(&ctx, &k_norm);
    let inv_buf = upload_f32s(&ctx, &inv_freq);

    let shape = AttnPrepShape {
        m,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        has_gate: true,
        slot: SlotMode::Position,
        rows,
        ld,
    };
    let rope = RopeParams {
        eps: 1e-6,
        rope_base: 10_000.0,
    };

    let k_dev = ctx
        .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
        .unwrap();
    let v_dev = ctx
        .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
        .unwrap();
    let q_dev = upload_f32s(&ctx, &vec![0.0f32; m * n_head * head_dim]);
    let pos_buf = ctx.upload(&(p0 as i32).to_le_bytes()).unwrap();
    let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
    ctx.attn_prep(AttnPrepCall {
        shape,
        rope,
        proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
        q_norm: Some(qn_buf.range(0, qn_buf.bytes()).unwrap()),
        k_norm: Some(kn_buf.range(0, kn_buf.bytes()).unwrap()),
        inv_freq: Some(inv_buf.range(0, inv_buf.bytes()).unwrap()),
        k_cache: k_dev.range(0, k_dev.bytes()).unwrap(),
        v_cache: v_dev.range(0, v_dev.bytes()).unwrap(),
        q: q_dev.range(0, q_dev.bytes()).unwrap(),
        pos: pos_buf.range(0, 4).unwrap(),
        status: status_buf.range(0, 4).unwrap(),
    })
    .expect("attn_prep device pos");

    let k_imm = ctx
        .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
        .unwrap();
    let v_imm = ctx
        .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
        .unwrap();
    let q_imm = upload_f32s(&ctx, &vec![0.0f32; m * n_head * head_dim]);
    let mut frame = ctx.frame();
    frame
        .attn_prep_chunk(AttnPrepChunkCall {
            shape,
            rope,
            p0,
            proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
            q_norm: Some(qn_buf.range(0, qn_buf.bytes()).unwrap()),
            k_norm: Some(kn_buf.range(0, kn_buf.bytes()).unwrap()),
            inv_freq: Some(inv_buf.range(0, inv_buf.bytes()).unwrap()),
            k_cache: k_imm.range(0, k_imm.bytes()).unwrap(),
            v_cache: v_imm.range(0, v_imm.bytes()).unwrap(),
            q: q_imm.range(0, q_imm.bytes()).unwrap(),
        })
        .expect("attn_prep_chunk");
    frame.drain().expect("drain chunk prep");

    assert_eq!(
        q_imm.read(0, q_imm.bytes()).unwrap(),
        q_dev.read(0, q_dev.bytes()).unwrap()
    );
    assert_eq!(
        k_imm.read(0, k_imm.bytes()).unwrap(),
        k_dev.read(0, k_dev.bytes()).unwrap()
    );
    assert_eq!(
        v_imm.read(0, v_imm.bytes()).unwrap(),
        v_dev.read(0, v_dev.bytes()).unwrap()
    );
}

#[test]
fn attn_prep_512k_ring_rope_matches_f64_reference() {
    let ctx = MetalContext::new().expect("Metal context");
    let (m, n_head, n_kv_head, head_dim, n_rot, rows, pos0) = (4, 2, 1, 128, 64, 4, 524_284);
    let ld = n_head * head_dim + n_kv_head * 2 * head_dim;
    let mut proj = vec![0.0f32; m * ld];
    for (i, v) in proj.iter_mut().enumerate() {
        *v = (((i * 31 + 17) % 101) as f32 - 50.0) * 0.03;
    }
    let proj_buf = upload_f32s(&ctx, &proj);
    let half = n_rot / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (10_000.0f64.powf(-(2.0 * i as f64) / n_rot as f64)) as f32)
        .collect();
    let inv_buf = upload_f32s(&ctx, &inv_freq);
    let k_cache = ctx.allocate(rows * n_kv_head * head_dim * 2).unwrap();
    let v_cache = ctx.allocate(rows * n_kv_head * head_dim * 2).unwrap();
    let q_out = upload_f32s(&ctx, &vec![0.0f32; m * n_head * head_dim]);
    let pos_buf = ctx.upload(&(pos0 as i32).to_le_bytes()).unwrap();
    let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();

    ctx.attn_prep(AttnPrepCall {
        shape: AttnPrepShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            has_gate: false,
            slot: SlotMode::Ring(4),
            rows,
            ld,
        },
        rope: RopeParams {
            eps: 1e-5,
            rope_base: 10_000.0,
        },
        proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
        q_norm: None,
        k_norm: None,
        inv_freq: Some(inv_buf.range(0, inv_buf.bytes()).unwrap()),
        k_cache: k_cache.range(0, k_cache.bytes()).unwrap(),
        v_cache: v_cache.range(0, v_cache.bytes()).unwrap(),
        q: q_out.range(0, q_out.bytes()).unwrap(),
        pos: pos_buf.range(0, 4).unwrap(),
        status: status_buf.range(0, 4).unwrap(),
    })
    .expect("attn_prep 512k ring");

    assert_eq!(read_f32s(&status_buf, 1)[0].to_bits(), 0);
    let got_q = read_f32s(&q_out, m * n_head * head_dim);
    for t in 0..m {
        let pos = pos0 + t;
        for h in 0..n_head {
            let q_base = t * ld + h * head_dim;
            let want_q = cpu_norm_and_rope(
                &proj[q_base..q_base + head_dim],
                None,
                1e-5,
                n_rot,
                pos,
                10_000.0,
                Some(&inv_freq),
            );
            for d in 0..n_rot {
                let gq = got_q[(t * n_head + h) * head_dim + d];
                assert!(
                    (gq - want_q[d]).abs() <= 2e-5,
                    "512k ring q t={t} pos={pos} h={h} d={d}: {gq} vs {}",
                    want_q[d]
                );
            }
        }
    }
}

#[test]
fn attn_prep_nope_ungated_128_ring_matches_reference() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let (m, n_head, n_kv_head, head_dim, n_rot, rows, pos0) = (2, 4, 2, 128, 0, 4, 5);
    let ld = n_head * head_dim + n_kv_head * 2 * head_dim;
    let proj: Vec<f32> = (0..m * ld)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let q_norm: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i % 7) as f32 * 0.03).collect();
    let k_norm: Vec<f32> = (0..head_dim).map(|i| 1.1 - (i % 5) as f32 * 0.04).collect();
    let proj_buf = upload_f32s(&ctx, &proj);
    let q_norm_buf = upload_f32s(&ctx, &q_norm);
    let k_norm_buf = upload_f32s(&ctx, &k_norm);
    let k_cache = ctx
        .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
        .unwrap();
    let v_cache = ctx
        .upload(&vec![0u8; rows * n_kv_head * head_dim * 2])
        .unwrap();
    let q_out = ctx.allocate(m * n_head * head_dim * 4).unwrap();
    let eps = 1e-6f32;
    let rope_base = 10_000.0f32;
    ctx.attn_prep_chunk(AttnPrepChunkCall {
        shape: AttnPrepShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            has_gate: false,
            slot: SlotMode::Ring(rows as u32),
            rows,
            ld,
        },
        rope: RopeParams { eps, rope_base },
        p0: pos0,
        proj: proj_buf.range(0, proj.len() * 4).unwrap(),
        q_norm: Some(q_norm_buf.range(0, head_dim * 4).unwrap()),
        k_norm: Some(k_norm_buf.range(0, head_dim * 4).unwrap()),
        inv_freq: None,
        k_cache: k_cache.range(0, rows * n_kv_head * head_dim * 2).unwrap(),
        v_cache: v_cache.range(0, rows * n_kv_head * head_dim * 2).unwrap(),
        q: q_out.range(0, m * n_head * head_dim * 4).unwrap(),
    })
    .expect("attn_prep nope ring 128");
    let got_q = read_f32s(&q_out, m * n_head * head_dim);
    let got_k = read_f16s(&k_cache, rows * n_kv_head * head_dim);
    for t in 0..m {
        let cell = (pos0 + t) % rows;
        for h in 0..n_head {
            let src = &proj[t * ld + h * head_dim..][..head_dim];
            let want = cpu_norm_and_rope(src, Some(&q_norm), eps, 0, pos0 + t, rope_base, None);
            for d in 0..head_dim {
                let gq = got_q[(t * n_head + h) * head_dim + d];
                assert!((gq - want[d]).abs() <= 1e-4, "nope q t={t} h={h} d={d}");
            }
        }
        for kh in 0..n_kv_head {
            let k_base = t * ld + n_head * head_dim + kh * head_dim;
            let want = cpu_norm_and_rope(
                &proj[k_base..k_base + head_dim],
                Some(&k_norm),
                eps,
                0,
                pos0 + t,
                rope_base,
                None,
            );
            for d in 0..head_dim {
                let gk = got_k[(cell * n_kv_head + kh) * head_dim + d];
                assert!(
                    (gk - f16::from_f32(want[d]).to_f32()).abs() <= 1e-3,
                    "nope k t={t} kh={kh} d={d}"
                );
            }
        }
    }
}

fn cpu_pack_int8_g32(vals: &[f32]) -> Vec<u8> {
    let head_dim = vals.len();
    let mut out = vec![0u8; head_dim + (head_dim / 32) * 2];
    for (g, chunk) in vals.as_chunks::<32>().0.iter().enumerate() {
        let mut mag = 0.0f32;
        for &x in chunk {
            mag = if mag.is_nan() || x.is_nan() {
                f32::NAN
            } else {
                mag.max(x.abs())
            };
        }
        let scale = f16::from_f32(mag / 127.0);
        let scale_bits = scale.to_bits();
        out[head_dim + g * 2..head_dim + g * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
        let sf = scale.to_f32();
        for (i, &x) in chunk.iter().enumerate() {
            let q = x / sf;
            let code = if scale_bits != 0 && !q.is_nan() {
                q.round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            out[g * 32 + i] = code as u8;
        }
    }
    out
}

#[test]
fn attn_prep_q8_matches_reference_across_dims_ring_nan_and_validation() {
    let ctx = MetalContext::new().expect("Metal context");
    for &(head_dim, n_rot, has_gate, ring, pos0, m) in &[
        (64usize, 64usize, false, 0usize, 2usize, 3usize),
        (128usize, 0usize, false, 5usize, 7usize, 3usize),
        (256usize, 64usize, true, 0usize, 4usize, 2usize),
    ] {
        let (n_head, n_kv_head, rows) = (4usize, 2usize, if ring > 0 { ring } else { 10 });
        let q_stride = if has_gate { 2 * head_dim } else { head_dim };
        let ld = n_head * q_stride + n_kv_head * 2 * head_dim + 4;
        let eps = 1e-6f32;
        let rope_base = 10_000.0f32;
        let head_bytes = head_dim + (head_dim / 32) * 2;
        let cache_bytes = rows * n_kv_head * head_bytes;
        let mut proj: Vec<f32> = (0..m * ld)
            .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.08)
            .collect();
        if head_dim == 128 {
            // Exercise zero group and NaN propagation in V head 1.
            let v1 = n_head * q_stride + n_kv_head * head_dim + head_dim;
            proj[v1..v1 + 32].fill(0.0);
            proj[v1 + 35] = f32::NAN;
        }
        let q_norm: Vec<f32> = (0..head_dim).map(|d| 0.8 + (d % 7) as f32 * 0.05).collect();
        let k_norm: Vec<f32> = (0..head_dim).map(|d| 0.9 + (d % 5) as f32 * 0.04).collect();
        let proj_buf = upload_f32s(&ctx, &proj);
        let q_norm_buf = upload_f32s(&ctx, &q_norm);
        let k_norm_buf = upload_f32s(&ctx, &k_norm);
        let k_cache = ctx.upload(&vec![0u8; cache_bytes]).unwrap();
        let v_cache = ctx.upload(&vec![0u8; cache_bytes]).unwrap();
        let q_out = ctx.allocate(m * n_head * head_dim * 4).unwrap();
        let shape = AttnPrepShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            has_gate,
            slot: if ring > 0 {
                SlotMode::Ring(ring as u32)
            } else {
                SlotMode::Position
            },
            rows,
            ld,
        };
        let rope = RopeParams { eps, rope_base };
        if ring > 0 {
            let pos_buf = ctx.upload(&(pos0 as i32).to_le_bytes()).unwrap();
            let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
            ctx.attn_prep_q8(AttnPrepCall {
                shape,
                rope,
                proj: proj_buf.range(0, proj.len() * 4).unwrap(),
                q_norm: Some(q_norm_buf.range(0, head_dim * 4).unwrap()),
                k_norm: Some(k_norm_buf.range(0, head_dim * 4).unwrap()),
                inv_freq: None,
                k_cache: k_cache.range(0, cache_bytes).unwrap(),
                v_cache: v_cache.range(0, cache_bytes).unwrap(),
                q: q_out.range(0, q_out.bytes()).unwrap(),
                pos: pos_buf.range(0, 4).unwrap(),
                status: status_buf.range(0, 4).unwrap(),
            })
            .expect("attn_prep_q8 device pos");
            assert_eq!(
                u32::from_le_bytes(status_buf.read(0, 4).unwrap()[..4].try_into().unwrap()),
                0
            );
        } else {
            ctx.attn_prep_chunk_q8(AttnPrepChunkCall {
                shape,
                rope,
                p0: pos0,
                proj: proj_buf.range(0, proj.len() * 4).unwrap(),
                q_norm: Some(q_norm_buf.range(0, head_dim * 4).unwrap()),
                k_norm: Some(k_norm_buf.range(0, head_dim * 4).unwrap()),
                inv_freq: None,
                k_cache: k_cache.range(0, cache_bytes).unwrap(),
                v_cache: v_cache.range(0, cache_bytes).unwrap(),
                q: q_out.range(0, q_out.bytes()).unwrap(),
            })
            .expect("attn_prep_chunk_q8");
        }
        let got_k = k_cache.read(0, cache_bytes).unwrap();
        let got_v = v_cache.read(0, cache_bytes).unwrap();
        for t in 0..m {
            let cell = if ring > 0 {
                (pos0 + t) % ring
            } else {
                pos0 + t
            };
            for kh in 0..n_kv_head {
                let k_src = &proj[t * ld + n_head * q_stride + kh * head_dim..][..head_dim];
                let want_k =
                    cpu_norm_and_rope(k_src, Some(&k_norm), eps, n_rot, pos0 + t, rope_base, None);
                let want_k_bytes = cpu_pack_int8_g32(&want_k);
                let off = (cell * n_kv_head + kh) * head_bytes;
                // Scales must match bit-exact; codes within +/-1 for fast-math trig/rsqrt rounding.
                assert_eq!(
                    &got_k[off + head_dim..off + head_bytes],
                    &want_k_bytes[head_dim..head_bytes],
                    "k scales d={head_dim} t={t} kh={kh}"
                );
                for d in 0..head_dim {
                    let gc = got_k[off + d] as i8 as i32;
                    let wc = want_k_bytes[d] as i8 as i32;
                    assert!(
                        (gc - wc).abs() <= 1,
                        "k code d={head_dim} t={t} kh={kh} ch={d}: got={gc} want={wc}"
                    );
                }
                let v_src =
                    &proj[t * ld + n_head * q_stride + (n_kv_head + kh) * head_dim..][..head_dim];
                let want_v_bytes = cpu_pack_int8_g32(v_src);
                assert_eq!(
                    &got_v[off..off + head_bytes],
                    &want_v_bytes[..],
                    "v bytes d={head_dim} t={t} kh={kh}"
                );
            }
        }
        // Reject undersized cache buffer (F16 vs Int8G32 length guard).
        let short_buf = ctx.allocate(cache_bytes - 4).unwrap();
        let pos_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
        let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
        assert!(
            ctx.attn_prep_q8(AttnPrepCall {
                shape,
                rope,
                proj: proj_buf.range(0, proj.len() * 4).unwrap(),
                q_norm: None,
                k_norm: None,
                inv_freq: None,
                k_cache: short_buf.range(0, cache_bytes - 4).unwrap(),
                v_cache: v_cache.range(0, cache_bytes).unwrap(),
                q: q_out.range(0, q_out.bytes()).unwrap(),
                pos: pos_buf.range(0, 4).unwrap(),
                status: status_buf.range(0, 4).unwrap(),
            })
            .is_err()
        );
    }
    // Invalid device pos sets status bit 4 and writes quiet NaN to Q.
    let (m, n_head, n_kv_head, head_dim, rows) = (1usize, 2usize, 1usize, 128usize, 4usize);
    let head_bytes = head_dim + (head_dim / 32) * 2;
    let cache_bytes = rows * n_kv_head * head_bytes;
    let ld = (n_head + 2 * n_kv_head) * head_dim;
    let proj_buf = upload_f32s(&ctx, &vec![0.1f32; ld]);
    let k_cache = ctx.upload(&vec![0u8; cache_bytes]).unwrap();
    let v_cache = ctx.upload(&vec![0u8; cache_bytes]).unwrap();
    let q_out = ctx.allocate(n_head * head_dim * 4).unwrap();
    let pos_buf = ctx.upload(&(-1i32).to_le_bytes()).unwrap();
    let status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
    ctx.attn_prep_q8(AttnPrepCall {
        shape: AttnPrepShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot: 0,
            has_gate: false,
            slot: SlotMode::Position,
            rows,
            ld,
        },
        rope: RopeParams {
            eps: 1e-6,
            rope_base: 10_000.0,
        },
        proj: proj_buf.range(0, ld * 4).unwrap(),
        q_norm: None,
        k_norm: None,
        inv_freq: None,
        k_cache: k_cache.range(0, cache_bytes).unwrap(),
        v_cache: v_cache.range(0, cache_bytes).unwrap(),
        q: q_out.range(0, q_out.bytes()).unwrap(),
        pos: pos_buf.range(0, 4).unwrap(),
        status: status_buf.range(0, 4).unwrap(),
    })
    .expect("attn_prep_q8 bad pos");
    let st = i32::from_le_bytes(status_buf.read(0, 4).unwrap()[..4].try_into().unwrap());
    assert_eq!(st, ATTN_STATUS_INVALID_STEP_STATE);
    assert!(
        read_f32s(&q_out, n_head * head_dim)
            .iter()
            .all(|v| v.is_nan())
    );
}
