use half::f16;

use super::super::super::{DeviceBuffer, MetalContext};
use super::{
    AttnDecodeCall, AttnDecodeChunkCall, AttnDecodeSplitCall, AttnShape, AttnSpan,
    attn_decode_part_bytes,
};

fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload f32s")
}

fn upload_f16s(ctx: &MetalContext, values: &[f32]) -> (DeviceBuffer, Vec<f32>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut rounded = Vec::with_capacity(values.len());
    for &v in values {
        let h = f16::from_f32(v);
        bytes.extend_from_slice(&h.to_bits().to_le_bytes());
        rounded.push(h.to_f32());
    }
    (ctx.upload(&bytes).expect("upload f16s"), rounded)
}

fn read_f32s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let raw = buf.read(0, count * 4).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn cpu_attn_decode(
    shape: AttnShape,
    span: AttnSpan,
    scale: f32,
    q: &[f32],
    proj: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    let group = shape.n_head / shape.n_kv_head;
    let mut out = vec![0.0f32; shape.m * shape.n_head * shape.head_dim];
    for t in 0..shape.m {
        let end = kv_len + t;
        let start = if span.window > 0 && end > span.window {
            end - span.window
        } else {
            0
        };
        for h in 0..shape.n_head {
            let kh = h / group;
            let q_off = (t * shape.n_head + h) * shape.head_dim;
            let mut scores = Vec::with_capacity(end - start + usize::from(sinks.is_some()));
            for pos in start..end {
                let cell = if span.ring > 0 { pos % span.ring } else { pos };
                let k_off = (cell * shape.n_kv_head + kh) * shape.head_dim;
                let mut dot = 0.0f64;
                for d in 0..shape.head_dim {
                    dot += (q[q_off + d] as f64) * (k_cache[k_off + d] as f64);
                }
                scores.push(dot * scale as f64);
            }
            if let Some(s) = sinks {
                scores.push(s[h] as f64);
            }
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..shape.head_dim {
                let mut acc = 0.0f64;
                for (idx, pos) in (start..end).enumerate() {
                    let cell = if span.ring > 0 { pos % span.ring } else { pos };
                    let v_off = (cell * shape.n_kv_head + kh) * shape.head_dim + d;
                    acc += (exps[idx] / sum_e) * (v_cache[v_off] as f64);
                }
                if let Some(p) = proj {
                    let g = p[t * shape.ld + h * 2 * shape.head_dim + shape.head_dim + d] as f64;
                    acc *= 1.0 / (1.0 + (-g).exp());
                }
                out[q_off + d] = acc as f32;
            }
        }
    }
    out
}

#[test]
fn attn_decode_gated_causal_256_and_ring_window_sinks_128_match_cpu_reference() {
    let ctx = MetalContext::new().expect("Metal context");

    // Case 1: Gated head_dim=256, causal m=4 chunk prefill over linear cache (Qwen3.6 layout).
    {
        let shape = AttnShape {
            m: 4,
            n_head: 8,
            n_kv_head: 1,
            head_dim: 256,
            cache_rows: 10,
            ld: 8 * 2 * 256 + 2 * 256,
        };
        let kv_len = 5usize;
        let scale = (shape.head_dim as f32).sqrt().recip();
        let q: Vec<f32> = (0..shape.m * shape.n_head * shape.head_dim)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.06)
            .collect();
        let proj: Vec<f32> = (0..shape.m * shape.ld)
            .map(|i| (((i * 23 + 11) % 27) as f32 - 13.0) * 0.08)
            .collect();
        let k_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 31 + 5) % 23) as f32 - 11.0) * 0.06)
            .collect();
        let v_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 13 + 7) % 25) as f32 - 12.0) * 0.06)
            .collect();

        let q_buf = upload_f32s(&ctx, &q);
        let proj_buf = upload_f32s(&ctx, &proj);
        let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
        let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
        let kv_len_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let out_buf = ctx.allocate(q.len() * 4).unwrap();

        ctx.attn_decode(AttnDecodeCall {
            shape,
            span: AttnSpan::FULL,
            scale,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            kv_len: kv_len_buf.range(0, 4).unwrap(),
            sinks: None,
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("attn_decode gated 256");

        let got = read_f32s(&out_buf, q.len());
        let want = cpu_attn_decode(
            shape,
            AttnSpan::FULL,
            scale,
            &q,
            Some(&proj),
            &k_ref,
            &v_ref,
            kv_len,
            None,
        );
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "gated 256 idx={idx}: {g} vs {w}");
        }
    }

    // Case 2: Ungated head_dim=128, sliding window=3 on ring=5 with zero-value sinks (Mellum style).
    {
        let shape = AttnShape {
            m: 2,
            n_head: 6,
            n_kv_head: 2,
            head_dim: 128,
            cache_rows: 5,
            ld: 0,
        };
        let span = AttnSpan { window: 3, ring: 5 };
        let kv_len = 9usize; // wraps around ring=5!
        let scale = (shape.head_dim as f32).sqrt().recip();
        let q: Vec<f32> = (0..shape.m * shape.n_head * shape.head_dim)
            .map(|i| (((i * 19 + 1) % 21) as f32 - 10.0) * 0.07)
            .collect();
        let k_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 29 + 9) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let v_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 11 + 13) % 19) as f32 - 9.0) * 0.07)
            .collect();
        let sinks: Vec<f32> = (0..shape.n_head).map(|h| -0.4 + h as f32 * 0.25).collect();

        let q_buf = upload_f32s(&ctx, &q);
        let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
        let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
        let kv_len_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let sinks_buf = upload_f32s(&ctx, &sinks);
        let out_buf = ctx.allocate(q.len() * 4).unwrap();

        ctx.attn_decode(AttnDecodeCall {
            shape,
            span,
            scale,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: None,
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            kv_len: kv_len_buf.range(0, 4).unwrap(),
            sinks: Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("attn_decode ring window sinks");

        let got = read_f32s(&out_buf, q.len());
        let want = cpu_attn_decode(
            shape,
            span,
            scale,
            &q,
            None,
            &k_ref,
            &v_ref,
            kv_len,
            Some(&sinks),
        );
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "ring 128 idx={idx}: {g} vs {w}");
        }
    }
}

#[test]
fn attn_decode_invalid_kv_len_writes_quiet_nan() {
    let ctx = MetalContext::new().expect("Metal context");
    let shape = AttnShape {
        m: 2,
        n_head: 2,
        n_kv_head: 1,
        head_dim: 64,
        cache_rows: 4,
        ld: 0,
    };
    let q_buf = upload_f32s(&ctx, &vec![1.0f32; 2 * 2 * 64]);
    let (k_buf, _) = upload_f16s(&ctx, &vec![1.0f32; 4 * 64]);
    let (v_buf, _) = upload_f16s(&ctx, &vec![1.0f32; 4 * 64]);
    let kv_len_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
    let out_buf = upload_f32s(&ctx, &vec![0.0f32; 2 * 2 * 64]);

    ctx.attn_decode(AttnDecodeCall {
        shape,
        span: AttnSpan::FULL,
        scale: 0.125,
        q: q_buf.range(0, q_buf.bytes()).unwrap(),
        proj: None,
        k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
        v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
        kv_len: kv_len_buf.range(0, 4).unwrap(),
        sinks: None,
        out: out_buf.range(0, out_buf.bytes()).unwrap(),
    })
    .expect("attn_decode invalid kv_len");

    for v in read_f32s(&out_buf, 2 * 2 * 64) {
        assert_eq!(v.to_bits(), 0x7fc0_0000);
    }
}

#[test]
fn attn_decode_chunk_matches_device_kv_len_bit_for_bit() {
    let ctx = MetalContext::new().expect("Metal context");
    let (m, n_head, n_kv_head, head_dim, cache_rows, kv_len) = (3, 4, 2, 64, 16, 5);
    let ld = n_head * 2 * head_dim;
    let shape = AttnShape {
        m,
        n_head,
        n_kv_head,
        head_dim,
        cache_rows,
        ld,
    };
    let q: Vec<f32> = (0..m * n_head * head_dim)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.08)
        .collect();
    let proj: Vec<f32> = (0..m * ld)
        .map(|i| (((i * 23 + 5) % 27) as f32 - 13.0) * 0.07)
        .collect();
    let k_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
        .map(|i| (((i * 11 + 9) % 25) as f32 - 12.0) * 0.06)
        .collect();
    let v_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.06)
        .collect();

    let q_buf = upload_f32s(&ctx, &q);
    let proj_buf = upload_f32s(&ctx, &proj);
    let (k_buf, _) = upload_f16s(&ctx, &k_raw);
    let (v_buf, _) = upload_f16s(&ctx, &v_raw);
    let kv_len_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
    let out_dev = upload_f32s(&ctx, &vec![0.0f32; q.len()]);
    let out_imm = upload_f32s(&ctx, &vec![0.0f32; q.len()]);
    let scale = (head_dim as f32).sqrt().recip();

    ctx.attn_decode(AttnDecodeCall {
        shape,
        span: AttnSpan::FULL,
        scale,
        q: q_buf.range(0, q_buf.bytes()).unwrap(),
        proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
        k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
        v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
        kv_len: kv_len_buf.range(0, 4).unwrap(),
        sinks: None,
        out: out_dev.range(0, out_dev.bytes()).unwrap(),
    })
    .expect("attn_decode device kv_len");

    let mut frame = ctx.frame();
    frame
        .attn_decode_chunk(AttnDecodeChunkCall {
            shape,
            span: AttnSpan::FULL,
            scale,
            kv_len,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            sinks: None,
            out: out_imm.range(0, out_imm.bytes()).unwrap(),
        })
        .expect("attn_decode_chunk");
    frame.drain().expect("drain chunk decode");

    assert_eq!(
        out_imm.read(0, out_imm.bytes()).unwrap(),
        out_dev.read(0, out_dev.bytes()).unwrap()
    );
}

#[test]
fn attn_decode_split_matches_cpu_reference_across_long_short_window_and_bad_len() {
    let ctx = MetalContext::new().expect("Metal context");

    // 1. Long odd kv_len=513, gated head_dim=256, n_splits=32 (exercises 8-key tiles + tail + splits).
    {
        let shape = AttnShape {
            m: 1,
            n_head: 16,
            n_kv_head: 2,
            head_dim: 256,
            cache_rows: 520,
            ld: 16 * 2 * 256 + 2 * 2 * 256,
        };
        let kv_len = 513usize;
        let n_splits = 32usize;
        let scale = (shape.head_dim as f32).sqrt().recip();
        let q: Vec<f32> = (0..shape.n_head * shape.head_dim)
            .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let proj: Vec<f32> = (0..shape.ld)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.07)
            .collect();
        let k_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 23 + 11) % 27) as f32 - 13.0) * 0.05)
            .collect();
        let v_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 29 + 3) % 25) as f32 - 12.0) * 0.05)
            .collect();

        let q_buf = upload_f32s(&ctx, &q);
        let proj_buf = upload_f32s(&ctx, &proj);
        let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
        let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
        let kv_len_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let part_bytes = attn_decode_part_bytes(1, shape.n_head, shape.head_dim, n_splits).unwrap();
        let part_buf = ctx.allocate(part_bytes).unwrap();
        let out_buf = ctx.allocate(q.len() * 4).unwrap();

        ctx.attn_decode_split(AttnDecodeSplitCall {
            call: AttnDecodeCall {
                shape,
                span: AttnSpan::FULL,
                scale,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                kv_len: kv_len_buf.range(0, 4).unwrap(),
                sinks: None,
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            },
            part: part_buf.range(0, part_bytes).unwrap(),
            n_splits,
        })
        .expect("attn_decode_split long 513");

        let got = read_f32s(&out_buf, q.len());
        let want = cpu_attn_decode(
            shape,
            AttnSpan::FULL,
            scale,
            &q,
            Some(&proj),
            &k_ref,
            &v_ref,
            kv_len,
            None,
        );
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4,
                "split long 513 idx={idx}: {g} vs {w}"
            );
        }

        // Bad kv_len = 0 writes quiet NaN on the split path too.
        let bad_len = ctx.upload(&0i32.to_le_bytes()).unwrap();
        ctx.attn_decode_split(AttnDecodeSplitCall {
            call: AttnDecodeCall {
                shape,
                span: AttnSpan::FULL,
                scale,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                kv_len: bad_len.range(0, 4).unwrap(),
                sinks: None,
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            },
            part: part_buf.range(0, part_bytes).unwrap(),
            n_splits,
        })
        .expect("attn_decode_split bad kv_len");
        let nan_out = read_f32s(&out_buf, q.len());
        assert!(nan_out.iter().all(|v| v.to_bits() == 0x7fc0_0000));
    }

    // 2. Short kv_len=3 < n_splits=16 (mostly empty splits) + sinks + sliding window=3 on ring=5.
    {
        let shape = AttnShape {
            m: 1,
            n_head: 8,
            n_kv_head: 2,
            head_dim: 128,
            cache_rows: 5,
            ld: 0,
        };
        let span = AttnSpan { window: 3, ring: 5 };
        let kv_len = 3usize;
        let n_splits = 16usize;
        let scale = (shape.head_dim as f32).sqrt().recip();
        let q: Vec<f32> = (0..shape.n_head * shape.head_dim)
            .map(|i| (((i * 11 + 2) % 23) as f32 - 11.0) * 0.06)
            .collect();
        let k_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.06)
            .collect();
        let v_raw: Vec<f32> = (0..shape.cache_rows * shape.n_kv_head * shape.head_dim)
            .map(|i| (((i * 17 + 1) % 21) as f32 - 10.0) * 0.06)
            .collect();
        let sinks: Vec<f32> = (0..shape.n_head)
            .map(|h| -0.5 + 0.25 * (h as f32))
            .collect();

        let q_buf = upload_f32s(&ctx, &q);
        let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
        let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
        let sinks_buf = upload_f32s(&ctx, &sinks);
        let kv_len_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let part_bytes = attn_decode_part_bytes(1, shape.n_head, shape.head_dim, n_splits).unwrap();
        let part_buf = ctx.allocate(part_bytes).unwrap();
        let out_buf = ctx.allocate(q.len() * 4).unwrap();

        ctx.attn_decode_split(AttnDecodeSplitCall {
            call: AttnDecodeCall {
                shape,
                span,
                scale,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                proj: None,
                k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                kv_len: kv_len_buf.range(0, 4).unwrap(),
                sinks: Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            },
            part: part_buf.range(0, part_bytes).unwrap(),
            n_splits,
        })
        .expect("attn_decode_split short empty splits");

        let got = read_f32s(&out_buf, q.len());
        let want = cpu_attn_decode(
            shape,
            span,
            scale,
            &q,
            None,
            &k_ref,
            &v_ref,
            kv_len,
            Some(&sinks),
        );
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "split short 3 idx={idx}: {g} vs {w}");
        }
    }
}

#[test]
fn attn_decode_gqa_geometries_head_dims_and_odd_tails_match_cpu() {
    let ctx = MetalContext::new().expect("Metal context");
    // Exercises group in {1, 2, 3, 4, 8, 12} (including group > 8 tiling), head_dim in {64, 128, 256},
    // short sequences, exact/odd kKeyTile=16 boundaries (1, 15, 16, 17, 31, 33, 65), causal m>1,
    // and both single-pass and split-KV paths.
    let cases = [
        (
            1usize, 4usize, 4usize, 64usize, 1usize, 1usize, false, false,
        ),
        (1, 8, 2, 128, 15, 4, false, true),
        (1, 16, 2, 256, 16, 8, true, false),
        (1, 16, 2, 256, 17, 32, true, false),
        (1, 12, 1, 64, 33, 16, false, true),
        (1, 12, 2, 128, 65, 32, true, true),
        (1, 16, 2, 256, 257, 64, true, false),
        (1, 16, 2, 256, 513, 128, true, false),
        (7, 16, 2, 256, 19, 1, true, false),
        (5, 12, 1, 128, 31, 4, false, true),
    ];

    for (ci, &(m, n_head, n_kv_head, head_dim, kv_len, n_splits, use_gate, use_sinks)) in
        cases.iter().enumerate()
    {
        let cache_rows = kv_len + m + 4;
        let ld = if use_gate { n_head * 2 * head_dim } else { 0 };
        let shape = AttnShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            cache_rows,
            ld,
        };
        let scale = (head_dim as f32).sqrt().recip();
        let q: Vec<f32> = (0..m * n_head * head_dim)
            .map(|i| (((i * (13 + ci * 2) + 5) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let proj: Vec<f32> = if use_gate {
            (0..m * ld)
                .map(|i| (((i * 19 + 3 + ci) % 27) as f32 - 13.0) * 0.06)
                .collect()
        } else {
            Vec::new()
        };
        let k_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
            .map(|i| (((i * 23 + 7 + ci) % 25) as f32 - 12.0) * 0.05)
            .collect();
        let v_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
            .map(|i| (((i * 17 + 11 + ci) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let sinks: Vec<f32> = if use_sinks {
            (0..n_head).map(|h| -0.6 + 0.15 * (h as f32)).collect()
        } else {
            Vec::new()
        };

        let q_buf = upload_f32s(&ctx, &q);
        let proj_buf = use_gate.then(|| upload_f32s(&ctx, &proj));
        let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
        let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
        let sinks_buf = use_sinks.then(|| upload_f32s(&ctx, &sinks));
        let kv_len_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let out_buf = ctx.allocate(q.len() * 4).unwrap();

        let call = AttnDecodeCall {
            shape,
            span: AttnSpan::FULL,
            scale,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: proj_buf.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            kv_len: kv_len_buf.range(0, 4).unwrap(),
            sinks: sinks_buf.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        };

        if n_splits > 1 {
            let part_bytes = attn_decode_part_bytes(m, n_head, head_dim, n_splits).unwrap();
            let part_buf = ctx.allocate(part_bytes).unwrap();
            ctx.attn_decode_split(AttnDecodeSplitCall {
                call,
                part: part_buf.range(0, part_bytes).unwrap(),
                n_splits,
            })
            .expect("gqa split");
        } else {
            ctx.attn_decode(call).expect("gqa single-pass");
        }

        let got = read_f32s(&out_buf, q.len());
        let want = cpu_attn_decode(
            shape,
            AttnSpan::FULL,
            scale,
            &q,
            use_gate.then_some(proj.as_slice()),
            &k_ref,
            &v_ref,
            kv_len,
            use_sinks.then_some(sinks.as_slice()),
        );
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4,
                "case {ci} (m={m} h={n_head} kh={n_kv_head} d={head_dim} kv={kv_len} s={n_splits}) idx={idx}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn attn_prefill_tiled_q16_and_q32_match_cpu_across_dims_tails_windows_and_sinks() {
    let ctx = MetalContext::new().expect("Metal context");
    // Exercises both BQ=16 and BQ=32 FlashAttention-2 prefill kernels across head_dim in {64, 128, 256},
    // GQA ratios {1, 2, 4, 8}, odd m tails (16, 17, 31, 33, 65), causal boundaries (kv_len=1, 19, 65),
    // sliding window + ring wrap, zero-value sinks, and output gate.
    let cases = [
        // (m, n_head, n_kv_head, head_dim, kv_len, window, ring, use_gate, use_sinks)
        (
            16usize, 4usize, 4usize, 64usize, 1usize, 0usize, 0usize, false, false,
        ),
        (17, 8, 2, 128, 19, 0, 0, false, true),
        (31, 16, 2, 256, 33, 0, 0, true, false),
        (33, 16, 2, 256, 1, 0, 0, true, false),
        (65, 16, 2, 256, 65, 0, 0, true, false),
        (25, 8, 2, 128, 41, 16, 48, false, true),
        (35, 8, 4, 64, 53, 19, 64, true, true),
    ];

    for &bq in &[16usize, 32usize] {
        for (ci, &(m, n_head, n_kv_head, head_dim, kv_len, window, ring, use_gate, use_sinks)) in
            cases.iter().enumerate()
        {
            let cache_rows = if ring > 0 { ring } else { kv_len + m + 4 };
            let ld = if use_gate { n_head * 2 * head_dim } else { 0 };
            let shape = AttnShape {
                m,
                n_head,
                n_kv_head,
                head_dim,
                cache_rows,
                ld,
            };
            let span = AttnSpan { window, ring };
            let scale = (head_dim as f32).sqrt().recip();
            let q: Vec<f32> = (0..m * n_head * head_dim)
                .map(|i| (((i * (13 + ci * 2) + 3) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let proj: Vec<f32> = if use_gate {
                (0..m * ld)
                    .map(|i| (((i * 19 + 5 + ci) % 27) as f32 - 13.0) * 0.06)
                    .collect()
            } else {
                Vec::new()
            };
            let k_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
                .map(|i| (((i * 23 + 7 + ci) % 25) as f32 - 12.0) * 0.05)
                .collect();
            let v_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
                .map(|i| (((i * 17 + 11 + ci) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let sinks: Vec<f32> = if use_sinks {
                (0..n_head).map(|h| -0.5 + 0.12 * (h as f32)).collect()
            } else {
                Vec::new()
            };

            let q_buf = upload_f32s(&ctx, &q);
            let proj_buf = use_gate.then(|| upload_f32s(&ctx, &proj));
            let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
            let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
            let sinks_buf = use_sinks.then(|| upload_f32s(&ctx, &sinks));
            let out_buf = ctx.allocate(q.len() * 4).unwrap();

            ctx.attn_prefill_tiled_bq(
                AttnDecodeChunkCall {
                    shape,
                    span,
                    scale,
                    kv_len,
                    q: q_buf.range(0, q_buf.bytes()).unwrap(),
                    proj: proj_buf.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                    sinks: sinks_buf.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    out: out_buf.range(0, out_buf.bytes()).unwrap(),
                },
                bq,
            )
            .expect("attn_prefill_tiled_bq");

            let got = read_f32s(&out_buf, q.len());
            let want = cpu_attn_decode(
                shape,
                span,
                scale,
                &q,
                use_gate.then_some(proj.as_slice()),
                &k_ref,
                &v_ref,
                kv_len,
                use_sinks.then_some(sinks.as_slice()),
            );
            let mut max_diff = 0.0f32;
            for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let d = (g - w).abs();
                if d > max_diff {
                    max_diff = d;
                }
                assert!(
                    d <= 5e-4,
                    "bq={bq} case={ci} (m={m} h={n_head} kh={n_kv_head} hd={head_dim} kv={kv_len} win={window} ring={ring}) idx={idx}: {g} vs {w} (diff={d})"
                );
            }
            eprintln!("attn_prefill_tiled bq={bq} case={ci} max_diff={max_diff:.2e}");
        }
    }

    // Exercise the default D-split FlashAttention-2 prefill dispatch (`attn_decode_chunk` for m>=16)
    // across d=128 and d=256 including linear, odd tails, sliding window, ring wrap, sinks, and gates.
    let dsplit_cases = [
        // (m, n_head, n_kv_head, head_dim, kv_len, window, ring, use_gate, use_sinks)
        (
            17usize, 8usize, 2usize, 128usize, 19usize, 0usize, 0usize, false, true,
        ),
        (25, 8, 2, 128, 41, 16, 48, false, true),
        (33, 8, 2, 128, 65, 0, 0, true, false),
        (16, 16, 2, 256, 1, 0, 0, true, false),
        (31, 16, 2, 256, 33, 0, 0, true, true),
        (65, 16, 2, 256, 65, 0, 0, true, false),
        (27, 8, 2, 256, 45, 20, 48, true, true),
    ];
    for (ci, &(m, n_head, n_kv_head, head_dim, kv_len, window, ring, use_gate, use_sinks)) in
        dsplit_cases.iter().enumerate()
    {
        let cache_rows = if ring > 0 { ring } else { kv_len + m + 4 };
        let ld = if use_gate { n_head * 2 * head_dim } else { 0 };
        let shape = AttnShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            cache_rows,
            ld,
        };
        let span = AttnSpan { window, ring };
        let scale = (head_dim as f32).sqrt().recip();
        let q: Vec<f32> = (0..m * n_head * head_dim)
            .map(|i| (((i * (13 + ci * 2) + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let proj: Vec<f32> = if use_gate {
            (0..m * ld)
                .map(|i| (((i * 19 + 5 + ci) % 27) as f32 - 13.0) * 0.06)
                .collect()
        } else {
            Vec::new()
        };
        let k_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
            .map(|i| (((i * 23 + 7 + ci) % 25) as f32 - 12.0) * 0.05)
            .collect();
        let v_raw: Vec<f32> = (0..cache_rows * n_kv_head * head_dim)
            .map(|i| (((i * 17 + 11 + ci) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let sinks: Vec<f32> = if use_sinks {
            (0..n_head).map(|h| -0.5 + 0.12 * (h as f32)).collect()
        } else {
            Vec::new()
        };

        let q_buf = upload_f32s(&ctx, &q);
        let proj_buf = use_gate.then(|| upload_f32s(&ctx, &proj));
        let (k_buf, k_ref) = upload_f16s(&ctx, &k_raw);
        let (v_buf, v_ref) = upload_f16s(&ctx, &v_raw);
        let sinks_buf = use_sinks.then(|| upload_f32s(&ctx, &sinks));
        let out_buf = ctx.allocate(q.len() * 4).unwrap();

        let mut frame = ctx.frame();
        frame
            .attn_decode_chunk(AttnDecodeChunkCall {
                shape,
                span,
                scale,
                kv_len,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                proj: proj_buf.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                sinks: sinks_buf.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            })
            .expect("attn_decode_chunk dsplit");
        frame.drain().expect("drain dsplit");

        let got = read_f32s(&out_buf, q.len());
        let want = cpu_attn_decode(
            shape,
            span,
            scale,
            &q,
            use_gate.then_some(proj.as_slice()),
            &k_ref,
            &v_ref,
            kv_len,
            use_sinks.then_some(sinks.as_slice()),
        );
        let mut max_diff = 0.0f32;
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let d = (g - w).abs();
            if d > max_diff {
                max_diff = d;
            }
            assert!(
                d <= 5e-4,
                "dsplit case={ci} (m={m} h={n_head} kh={n_kv_head} hd={head_dim} kv={kv_len} win={window} ring={ring}) idx={idx}: {g} vs {w} (diff={d})"
            );
        }
        eprintln!("attn_prefill_dsplit case={ci} max_diff={max_diff:.2e}");
    }

    // Verify invalid device kv_len=0 writes quiet NaN through the D-split prefill path (d=128, d=256).
    for &hd in &[128usize, 256usize] {
        let shape = AttnShape {
            m: 16,
            n_head: 2,
            n_kv_head: 1,
            head_dim: hd,
            cache_rows: 20,
            ld: 0,
        };
        let q_buf = upload_f32s(&ctx, &vec![0.1f32; 16 * 2 * hd]);
        let (k_buf, _) = upload_f16s(&ctx, &vec![0.1f32; 20 * hd]);
        let (v_buf, _) = upload_f16s(&ctx, &vec![0.1f32; 20 * hd]);
        let kv_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
        let out_buf = ctx.allocate(q_buf.bytes()).unwrap();
        ctx.attn_decode(AttnDecodeCall {
            shape,
            span: AttnSpan::FULL,
            scale: (hd as f32).sqrt().recip(),
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: None,
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            kv_len: kv_buf.range(0, 4).unwrap(),
            sinks: None,
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("bad kv_len dsplit");
        let got = read_f32s(&out_buf, 16 * 2 * hd);
        assert!(
            got.iter().all(|v| v.is_nan()),
            "invalid kv_len=0 must fill quiet NaN for d={hd}"
        );
    }

    // Verify invalid device kv_len=0 writes quiet NaN through the tiled prefill path too (m=16).
    {
        let shape = AttnShape {
            m: 16,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 64,
            cache_rows: 20,
            ld: 0,
        };
        let q_buf = upload_f32s(&ctx, &vec![1.0f32; 16 * 2 * 64]);
        let (k_buf, _) = upload_f16s(&ctx, &vec![1.0f32; 20 * 64]);
        let (v_buf, _) = upload_f16s(&ctx, &vec![1.0f32; 20 * 64]);
        let kv_len_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
        let out_buf = upload_f32s(&ctx, &vec![0.0f32; 16 * 2 * 64]);
        ctx.attn_decode(AttnDecodeCall {
            shape,
            span: AttnSpan::FULL,
            scale: 0.125,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: None,
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            kv_len: kv_len_buf.range(0, 4).unwrap(),
            sinks: None,
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        })
        .expect("tiled invalid kv_len");
        for v in read_f32s(&out_buf, 16 * 2 * 64) {
            assert_eq!(v.to_bits(), 0x7fc0_0000);
        }
    }
}

fn upload_int8_g32(
    ctx: &MetalContext,
    rows: usize,
    n_kv_head: usize,
    head_dim: usize,
    values: &[f32],
) -> (DeviceBuffer, Vec<f32>) {
    let head_bytes = head_dim + (head_dim / 32) * 2;
    let mut raw = vec![0u8; rows * n_kv_head * head_bytes];
    let mut dequant = vec![0.0f32; values.len()];
    for row in 0..rows {
        for kh in 0..n_kv_head {
            let src_base = (row * n_kv_head + kh) * head_dim;
            let dst_base = (row * n_kv_head + kh) * head_bytes;
            for g in 0..(head_dim / 32) {
                let chunk = &values[src_base + g * 32..src_base + (g + 1) * 32];
                let mag = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let scale = f16::from_f32(mag / 127.0);
                let sb = scale.to_bits();
                raw[dst_base + head_dim + g * 2..dst_base + head_dim + g * 2 + 2]
                    .copy_from_slice(&sb.to_le_bytes());
                let sf = scale.to_f32();
                for (i, &x) in chunk.iter().enumerate() {
                    let code = if sb != 0 {
                        (x / sf).round_ties_even().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    raw[dst_base + g * 32 + i] = code as u8;
                    dequant[src_base + g * 32 + i] = (code as f32) * sf;
                }
            }
        }
    }
    (ctx.upload(&raw).expect("upload int8_g32"), dequant)
}

#[test]
fn attn_decode_q8_scalar_split_and_tiled_prefill_match_cpu_reference() {
    use super::AttnDecodeChunkSplitCall;
    let ctx = MetalContext::new().expect("Metal context");
    for &hd in &[64usize, 128usize, 256usize] {
        let (n_head, n_kv_head, cache_rows) = (8usize, 2usize, 40usize);
        let scale = (hd as f32).sqrt().recip();
        let k_vals: Vec<f32> = (0..cache_rows * n_kv_head * hd)
            .map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let v_vals: Vec<f32> = (0..cache_rows * n_kv_head * hd)
            .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let (k_buf, k_dq) = upload_int8_g32(&ctx, cache_rows, n_kv_head, hd, &k_vals);
        let (v_buf, v_dq) = upload_int8_g32(&ctx, cache_rows, n_kv_head, hd, &v_vals);
        let sinks: Vec<f32> = (0..n_head).map(|h| -0.5 + h as f32 * 0.1).collect();
        let sinks_buf = upload_f32s(&ctx, &sinks);

        // 1. Scalar + split-KV decode with SWA ring, sinks, and gate.
        let (m, kv_len, window, ring) = (1usize, 37usize, 17usize, 24usize);
        let ld = n_head * 2 * hd + 4;
        let q: Vec<f32> = (0..m * n_head * hd)
            .map(|i| (((i * 17 + 9) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let proj: Vec<f32> = (0..m * ld)
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let q_buf = upload_f32s(&ctx, &q);
        let proj_buf = upload_f32s(&ctx, &proj);
        let kv_buf = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let out_buf = ctx.allocate(q_buf.bytes()).unwrap();
        let shape = AttnShape {
            m,
            n_head,
            n_kv_head,
            head_dim: hd,
            cache_rows,
            ld,
        };
        let span = AttnSpan { window, ring };
        let call = AttnDecodeCall {
            shape,
            span,
            scale,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
            k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
            v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
            kv_len: kv_buf.range(0, 4).unwrap(),
            sinks: Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
            out: out_buf.range(0, out_buf.bytes()).unwrap(),
        };
        let want = cpu_attn_decode(
            shape,
            span,
            scale,
            &q,
            Some(&proj),
            &k_dq,
            &v_dq,
            kv_len,
            Some(&sinks),
        );
        ctx.attn_decode_q8(call).expect("attn_decode_q8");
        for (i, (&g, &w)) in read_f32s(&out_buf, q.len()).iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "scalar q8 d={hd} i={i}: {g} vs {w}");
        }
        let n_splits = 4usize;
        let part_buf = ctx
            .allocate(attn_decode_part_bytes(m, n_head, hd, n_splits).unwrap())
            .unwrap();
        ctx.attn_decode_split_q8(AttnDecodeSplitCall {
            call,
            part: part_buf.range(0, part_buf.bytes()).unwrap(),
            n_splits,
        })
        .expect("attn_decode_split_q8");
        for (i, (&g, &w)) in read_f32s(&out_buf, q.len()).iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4, "split q8 d={hd} i={i}: {g} vs {w}");
        }

        // 2. Tiled prefill q16 (m=16) and q32 (m=28) with linear causal mask + gate + sinks.
        for &mp in &[16usize, 28usize] {
            let qp: Vec<f32> = (0..mp * n_head * hd)
                .map(|i| (((i * 29 + 3) % 27) as f32 - 13.0) * 0.06)
                .collect();
            let pp: Vec<f32> = (0..mp * ld)
                .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.1)
                .collect();
            let qp_buf = upload_f32s(&ctx, &qp);
            let pp_buf = upload_f32s(&ctx, &pp);
            let outp_buf = ctx.allocate(qp_buf.bytes()).unwrap();
            let sp = AttnShape { m: mp, ..shape };
            let ccall = AttnDecodeChunkCall {
                shape: sp,
                span: AttnSpan::FULL,
                scale,
                kv_len: 5,
                q: qp_buf.range(0, qp_buf.bytes()).unwrap(),
                proj: Some(pp_buf.range(0, pp_buf.bytes()).unwrap()),
                k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                sinks: Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
                out: outp_buf.range(0, outp_buf.bytes()).unwrap(),
            };
            let wantp = cpu_attn_decode(
                sp,
                AttnSpan::FULL,
                scale,
                &qp,
                Some(&pp),
                &k_dq,
                &v_dq,
                5,
                Some(&sinks),
            );
            ctx.attn_decode_chunk_q8(ccall)
                .expect("attn_decode_chunk_q8");
            for (i, (&g, &w)) in read_f32s(&outp_buf, qp.len())
                .iter()
                .zip(&wantp)
                .enumerate()
            {
                assert!(
                    (g - w).abs() <= 5e-3,
                    "prefill q8 d={hd} m={mp} i={i}: {g} vs {w}"
                );
            }
            let pbuf = ctx
                .allocate(attn_decode_part_bytes(mp, n_head, hd, 2).unwrap())
                .unwrap();
            ctx.attn_decode_chunk_split_q8(AttnDecodeChunkSplitCall {
                call: ccall,
                part: pbuf.range(0, pbuf.bytes()).unwrap(),
                n_splits: 2,
            })
            .expect("attn_decode_chunk_split_q8");
            for (i, (&g, &w)) in read_f32s(&outp_buf, qp.len())
                .iter()
                .zip(&wantp)
                .enumerate()
            {
                assert!(
                    (g - w).abs() <= 1e-4,
                    "chunk_split q8 d={hd} m={mp} i={i}: {g} vs {w}"
                );
            }
        }

        // 2b. Tiled prefill q16 (m=16) with SWA ring wrap (window=8, ring=24, kv_len=20).
        {
            let (mp, kv_len_r) = (16usize, 20usize);
            let swa_span = AttnSpan {
                window: 8,
                ring: 24,
            };
            let qp: Vec<f32> = (0..mp * n_head * hd)
                .map(|i| (((i * 31 + 11) % 23) as f32 - 11.0) * 0.06)
                .collect();
            let pp: Vec<f32> = (0..mp * ld)
                .map(|i| (((i * 19 + 3) % 17) as f32 - 8.0) * 0.1)
                .collect();
            let qp_buf = upload_f32s(&ctx, &qp);
            let pp_buf = upload_f32s(&ctx, &pp);
            let outp_buf = ctx.allocate(qp_buf.bytes()).unwrap();
            let sp = AttnShape { m: mp, ..shape };
            let rcall = AttnDecodeChunkCall {
                shape: sp,
                span: swa_span,
                scale,
                kv_len: kv_len_r,
                q: qp_buf.range(0, qp_buf.bytes()).unwrap(),
                proj: Some(pp_buf.range(0, pp_buf.bytes()).unwrap()),
                k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                sinks: Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
                out: outp_buf.range(0, outp_buf.bytes()).unwrap(),
            };
            let wantr = cpu_attn_decode(
                sp,
                swa_span,
                scale,
                &qp,
                Some(&pp),
                &k_dq,
                &v_dq,
                kv_len_r,
                Some(&sinks),
            );
            ctx.attn_decode_chunk_q8(rcall)
                .expect("attn_decode_chunk_q8 swa ring");
            for (i, (&g, &w)) in read_f32s(&outp_buf, qp.len())
                .iter()
                .zip(&wantr)
                .enumerate()
            {
                assert!(
                    (g - w).abs() <= 5e-3,
                    "prefill q8 swa ring d={hd} i={i}: {g} vs {w}"
                );
            }
        }

        // 3. Invalid kv_len=0 writes quiet NaN, and undersized cache is rejected.
        let bad_kv = ctx.upload(&0i32.to_le_bytes()).unwrap();
        ctx.attn_decode_q8(AttnDecodeCall {
            kv_len: bad_kv.range(0, 4).unwrap(),
            ..call
        })
        .expect("bad kv_len q8");
        assert!(
            read_f32s(&out_buf, q.len())
                .iter()
                .all(|v| v.to_bits() == 0x7fc0_0000)
        );
        let short_k = ctx.allocate(k_buf.bytes() - 4).unwrap();
        assert!(
            ctx.attn_decode_q8(AttnDecodeCall {
                k_cache: short_k.range(0, short_k.bytes()).unwrap(),
                ..call
            })
            .is_err()
        );
    }
}
