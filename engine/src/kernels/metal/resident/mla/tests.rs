use half::f16;

use super::super::super::{DeviceBuffer, MetalContext};
use super::{
    MLA_GROUP, MLA_PART_STRIDE, MLA_RANK, MLA_ROPE, MlaAttnCall, MlaKvPrepCall, MlaProjectCall,
    MlaQAbsorbCall, MlaReduceCall, mla_part_bytes,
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

fn read_f16s(buf: &DeviceBuffer, count: usize) -> Vec<f16> {
    let raw = buf.read(0, count * 2).expect("read f16s");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| f16::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn mla_pipeline_matches_f64_reference_decode_and_chunk() {
    let ctx = MetalContext::new().expect("Metal context");
    let heads = 16usize;
    let nope = 128usize;
    let rope = MLA_ROPE;
    let rank = MLA_RANK;
    let width = rank + rope;
    let v_dim = 128usize;
    let cells = 64usize;
    let pos0 = 20usize;
    let n = 3usize;
    let total_kv = pos0 + n;
    let eps = 1.0e-5_f32;
    let scale = ((nope + rope) as f64).sqrt().recip() as f32;

    let kv_in: Vec<f32> = (0..total_kv * width)
        .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.08)
        .collect();
    let kv_norm_w: Vec<f32> = (0..rank).map(|i| 0.75 + (i % 13) as f32 * 0.04).collect();
    let qb: Vec<f32> = (0..n * heads * (nope + rope))
        .map(|i| (((i * 23 + 7) % 29) as f32 - 14.0) * 0.06)
        .collect();
    let wk_b: Vec<f32> = (0..heads * rank * nope)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.015)
        .collect();
    let wv_b: Vec<f32> = (0..heads * v_dim * rank)
        .map(|i| (((i * 19 + 11) % 27) as f32 - 13.0) * 0.012)
        .collect();

    let kv_buf = upload_f32s(&ctx, &kv_in);
    let w_buf = upload_f32s(&ctx, &kv_norm_w);
    let qb_buf = upload_f32s(&ctx, &qb);
    let wk_buf = upload_f32s(&ctx, &wk_b);
    let wv_buf = upload_f32s(&ctx, &wv_b);

    let cache_buf = ctx.allocate(cells * width * 2).unwrap();
    ctx.mla_kv_prep(MlaKvPrepCall {
        n: total_kv,
        rank,
        rope,
        pos0: 0,
        cells,
        eps,
        kv: kv_buf.range(0, kv_buf.bytes()).unwrap(),
        w: w_buf.range(0, w_buf.bytes()).unwrap(),
        cache: cache_buf.range(0, cache_buf.bytes()).unwrap(),
    })
    .expect("mla_kv_prep");

    // Verify NoPE tail matches raw f16 cast bit-for-bit (no RoPE applied).
    let got_cache = read_f16s(&cache_buf, total_kv * width);
    let mut cpu_cache_f64 = vec![0.0f64; total_kv * width];
    for t in 0..total_kv {
        let row = &kv_in[t * width..(t + 1) * width];
        let ss: f64 = row[..rank].iter().map(|&x| (x as f64) * (x as f64)).sum();
        let inv_rms = 1.0 / (ss / rank as f64 + eps as f64).sqrt();
        for i in 0..rank {
            let want = f16::from_f32((row[i] as f64 * inv_rms * kv_norm_w[i] as f64) as f32);
            let got = got_cache[t * width + i];
            assert!(
                (got.to_f32() - want.to_f32()).abs() <= 2.0e-3 * want.to_f32().abs().max(1.0),
                "cache prep t={t} i={i}: {} vs {}",
                got.to_f32(),
                want.to_f32()
            );
            cpu_cache_f64[t * width + i] = got.to_f64();
        }
        for i in 0..rope {
            let want = f16::from_f32(row[rank + i]);
            let got = got_cache[t * width + rank + i];
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "NoPE tail mismatch t={t} i={i}: {} vs {}",
                got.to_f32(),
                want.to_f32()
            );
            cpu_cache_f64[t * width + rank + i] = got.to_f64();
        }
    }

    let qeff_buf = ctx.allocate(n * heads * width * 4).unwrap();
    ctx.mla_q_absorb(MlaQAbsorbCall {
        n,
        heads,
        nope,
        rope,
        rank,
        qb: qb_buf.range(0, qb_buf.bytes()).unwrap(),
        wk_b: wk_buf.range(0, wk_buf.bytes()).unwrap(),
        qeff: qeff_buf.range(0, qeff_buf.bytes()).unwrap(),
    })
    .expect("mla_q_absorb");

    let splits = 3usize;
    let keys_per_split = 16usize; // splits * kps = 48 >= 23; split 2 [32..48) is empty.
    let part_buf = ctx
        .allocate(mla_part_bytes(n, heads, splits).unwrap())
        .unwrap();
    ctx.mla_attn(MlaAttnCall {
        n,
        heads,
        rank,
        rope,
        pos0,
        splits,
        keys_per_split,
        scale,
        qeff: qeff_buf.range(0, qeff_buf.bytes()).unwrap(),
        cache: cache_buf.range(0, total_kv * width * 2).unwrap(),
        part: part_buf.range(0, part_buf.bytes()).unwrap(),
    })
    .expect("mla_attn chunk");

    let mix_buf = ctx.allocate(n * heads * rank * 4).unwrap();
    ctx.mla_reduce(MlaReduceCall {
        n,
        heads,
        rank,
        splits,
        part: part_buf.range(0, part_buf.bytes()).unwrap(),
        mix: mix_buf.range(0, mix_buf.bytes()).unwrap(),
    })
    .expect("mla_reduce chunk");

    let out_buf = ctx.allocate(n * heads * v_dim * 4).unwrap();
    ctx.mla_project(MlaProjectCall {
        n,
        heads,
        rank,
        v: v_dim,
        mix: mix_buf.range(0, mix_buf.bytes()).unwrap(),
        wv_b: wv_buf.range(0, wv_buf.bytes()).unwrap(),
        out: out_buf.range(0, out_buf.bytes()).unwrap(),
    })
    .expect("mla_project chunk");

    // Verify empty split 2 wrote m = -INFINITY, l = 0.0.
    let got_part = read_f32s(&part_buf, part_buf.bytes() / 4);
    let groups = heads / MLA_GROUP;
    for t in 0..n {
        for g in 0..groups {
            for sg in 0..MLA_GROUP {
                let off = ((((t * groups + g) * splits + 2) * MLA_GROUP) + sg) * MLA_PART_STRIDE;
                assert_eq!(got_part[off + rank], f32::NEG_INFINITY);
                assert_eq!(got_part[off + rank + 1], 0.0);
            }
        }
    }

    let got_qeff = read_f32s(&qeff_buf, n * heads * width);
    let got_mix = read_f32s(&mix_buf, n * heads * rank);
    let got_out = read_f32s(&out_buf, n * heads * v_dim);

    // CPU f64 reference using the quantized cache written by mla_kv_prep.
    for t in 0..n {
        for h in 0..heads {
            let qrow = &qb[(t * heads + h) * (nope + rope)..(t * heads + h + 1) * (nope + rope)];
            let mut qeff = vec![0.0f64; width];
            for c in 0..rank {
                let wrow = &wk_b[(h * rank + c) * nope..(h * rank + c + 1) * nope];
                let mut acc = 0.0f64;
                for i in 0..nope {
                    acc += wrow[i] as f64 * qrow[i] as f64;
                }
                qeff[c] = acc;
                let got = got_qeff[(t * heads + h) * width + c];
                assert!(
                    (got - acc as f32).abs() <= 5.0e-4 * acc.abs().max(1.0) as f32,
                    "qeff t={t} h={h} c={c}: {got} vs {}",
                    acc as f32
                );
            }
            for i in 0..rope {
                qeff[rank + i] = qrow[nope + i] as f64;
                assert_eq!(got_qeff[(t * heads + h) * width + rank + i], qrow[nope + i]);
            }

            let visible = pos0 + t + 1;
            let mut scores = vec![0.0f64; visible];
            let mut mx = f64::NEG_INFINITY;
            for (pos, sc_slot) in scores.iter_mut().enumerate() {
                let krow = &cpu_cache_f64[pos * width..(pos + 1) * width];
                let mut dot = 0.0f64;
                for d in 0..width {
                    dot += qeff[d] * krow[d];
                }
                let sc = dot * scale as f64;
                *sc_slot = sc;
                mx = mx.max(sc);
            }
            let mut denom = 0.0f64;
            let mut probs = vec![0.0f64; visible];
            for pos in 0..visible {
                let p = (scores[pos] - mx).exp();
                probs[pos] = p;
                denom += p;
            }
            let mut mix = vec![0.0f64; rank];
            for c in 0..rank {
                let mut acc = 0.0f64;
                for pos in 0..visible {
                    acc += probs[pos] * cpu_cache_f64[pos * width + c];
                }
                let m_val = acc / denom;
                mix[c] = m_val;
                let got = got_mix[(t * heads + h) * rank + c];
                assert!(
                    (got - m_val as f32).abs() <= 5.0e-4 * m_val.abs().max(1.0) as f32,
                    "mix t={t} h={h} c={c}: {got} vs {}",
                    m_val as f32
                );
            }
            for r in 0..v_dim {
                let wrow = &wv_b[(h * v_dim + r) * rank..(h * v_dim + r + 1) * rank];
                let mut acc = 0.0f64;
                for c in 0..rank {
                    acc += wrow[c] as f64 * mix[c];
                }
                let got = got_out[(t * heads + h) * v_dim + r];
                assert!(
                    (got - acc as f32).abs() <= 5.0e-4 * acc.abs().max(1.0) as f32,
                    "out t={t} h={h} r={r}: {got} vs {}",
                    acc as f32
                );
            }
        }
    }

    // Single-row decode at pos0 = 22 matches row 2 of the chunk.
    let d_part = ctx.allocate(mla_part_bytes(1, heads, 1).unwrap()).unwrap();
    let d_mix = ctx.allocate(heads * rank * 4).unwrap();
    let d_out = ctx.allocate(heads * v_dim * 4).unwrap();
    ctx.mla_attn(MlaAttnCall {
        n: 1,
        heads,
        rank,
        rope,
        pos0: pos0 + n - 1,
        splits: 1,
        keys_per_split: 32,
        scale,
        qeff: qeff_buf
            .range((n - 1) * heads * width * 4, heads * width * 4)
            .unwrap(),
        cache: cache_buf.range(0, total_kv * width * 2).unwrap(),
        part: d_part.range(0, d_part.bytes()).unwrap(),
    })
    .expect("mla_attn decode");
    ctx.mla_reduce(MlaReduceCall {
        n: 1,
        heads,
        rank,
        splits: 1,
        part: d_part.range(0, d_part.bytes()).unwrap(),
        mix: d_mix.range(0, d_mix.bytes()).unwrap(),
    })
    .expect("mla_reduce decode");
    ctx.mla_project(MlaProjectCall {
        n: 1,
        heads,
        rank,
        v: v_dim,
        mix: d_mix.range(0, d_mix.bytes()).unwrap(),
        wv_b: wv_buf.range(0, wv_buf.bytes()).unwrap(),
        out: d_out.range(0, d_out.bytes()).unwrap(),
    })
    .expect("mla_project decode");

    let got_decode = read_f32s(&d_out, heads * v_dim);
    let chunk_last = &got_out[(n - 1) * heads * v_dim..];
    for (i, (&d, &c)) in got_decode.iter().zip(chunk_last).enumerate() {
        assert!(
            (d - c).abs() <= 1.0e-5 * c.abs().max(1.0),
            "decode vs chunk last row idx={i}: {d} vs {c}"
        );
    }
}

#[test]
fn mla_attn_multi_split_matches_single_split() {
    let ctx = MetalContext::new().expect("Metal context");
    let heads = 16usize;
    let rank = MLA_RANK;
    let rope = MLA_ROPE;
    let width = rank + rope;
    let pos0 = 20usize;
    let n = 3usize;
    let total_kv = pos0 + n;
    let scale = (width as f64).sqrt().recip() as f32;

    let qeff: Vec<f32> = (0..n * heads * width)
        .map(|i| (((i * 29 + 3) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let cache: Vec<u8> = (0..total_kv * width)
        .flat_map(|i| f16::from_f32((((i * 11 + 5) % 29) as f32 - 14.0) * 0.05).to_le_bytes())
        .collect();
    let qeff_buf = upload_f32s(&ctx, &qeff);
    let cache_buf = ctx.upload(&cache).unwrap();

    let run = |splits: usize, kps: usize| -> Vec<f32> {
        let part = ctx
            .allocate(mla_part_bytes(n, heads, splits).unwrap())
            .unwrap();
        let mix = ctx.allocate(n * heads * rank * 4).unwrap();
        ctx.mla_attn(MlaAttnCall {
            n,
            heads,
            rank,
            rope,
            pos0,
            splits,
            keys_per_split: kps,
            scale,
            qeff: qeff_buf.range(0, qeff_buf.bytes()).unwrap(),
            cache: cache_buf.range(0, cache_buf.bytes()).unwrap(),
            part: part.range(0, part.bytes()).unwrap(),
        })
        .expect("mla_attn");
        ctx.mla_reduce(MlaReduceCall {
            n,
            heads,
            rank,
            splits,
            part: part.range(0, part.bytes()).unwrap(),
            mix: mix.range(0, mix.bytes()).unwrap(),
        })
        .expect("mla_reduce");
        read_f32s(&mix, n * heads * rank)
    };

    let single = run(1, 32);
    let multi = run(4, 16);
    for (i, (&s, &m)) in single.iter().zip(&multi).enumerate() {
        assert!(
            (s - m).abs() <= 1.0e-5 * s.abs().max(1.0),
            "single vs 4-split idx={i}: {s} vs {m}"
        );
    }
}

#[test]
fn mla_reduce_empty_split_and_nan_propagation() {
    let ctx = MetalContext::new().expect("Metal context");
    let n = 1usize;
    let heads = 8usize;
    let rank = MLA_RANK;
    let splits = 3usize;
    let mut part = vec![0.0f32; mla_part_bytes(n, heads, splits).unwrap() / 4];

    let set_split = |part: &mut [f32], h: usize, s: usize, val: f32, m: f32, l: f32| {
        let base = (s * MLA_GROUP + h) * MLA_PART_STRIDE;
        for c in 0..rank {
            part[base + c] = val;
        }
        part[base + rank] = m;
        part[base + rank + 1] = l;
    };

    // Head 0: empty split 0, valid split 1 (acc=4.0, l=2.0 -> mix=2.0), empty split 2.
    set_split(&mut part, 0, 0, 999.0, f32::NEG_INFINITY, 0.0);
    set_split(&mut part, 0, 1, 4.0, 1.5, 2.0);
    set_split(&mut part, 0, 2, -999.0, f32::NEG_INFINITY, 0.0);

    // Head 1: empty split with NaN l must propagate NaN despite valid split 1.
    set_split(&mut part, 1, 0, 0.0, f32::NEG_INFINITY, f32::NAN);
    set_split(&mut part, 1, 1, 4.0, 1.5, 2.0);
    set_split(&mut part, 1, 2, 0.0, f32::NEG_INFINITY, 0.0);

    // Head 2: split 0 has NaN m while split 1 is valid; must propagate NaN regardless of order.
    set_split(&mut part, 2, 0, 1.0, f32::NAN, 1.0);
    set_split(&mut part, 2, 1, 4.0, 2.0, 2.0);
    set_split(&mut part, 2, 2, 0.0, f32::NEG_INFINITY, 0.0);

    for h in 3..heads {
        set_split(&mut part, h, 0, 0.0, f32::NEG_INFINITY, 0.0);
        set_split(&mut part, h, 1, 6.0, 0.5, 3.0);
        set_split(&mut part, h, 2, 0.0, f32::NEG_INFINITY, 0.0);
    }

    let part_buf = upload_f32s(&ctx, &part);
    let mix_buf = ctx.allocate(heads * rank * 4).unwrap();
    ctx.mla_reduce(MlaReduceCall {
        n,
        heads,
        rank,
        splits,
        part: part_buf.range(0, part_buf.bytes()).unwrap(),
        mix: mix_buf.range(0, mix_buf.bytes()).unwrap(),
    })
    .expect("mla_reduce");
    let got = read_f32s(&mix_buf, heads * rank);

    for c in 0..rank {
        assert!((got[c] - 2.0).abs() <= 1e-6, "head 0 c={c}: {}", got[c]);
        assert!(got[rank + c].is_nan(), "head 1 c={c} expected NaN");
        assert!(got[2 * rank + c].is_nan(), "head 2 c={c} expected NaN");
        assert!((got[3 * rank + c] - 2.0).abs() <= 1e-6);
    }
}

#[test]
fn mla_rejects_invalid_args() {
    let ctx = MetalContext::new().expect("Metal context");
    let heads = 8usize;
    let nope = 128usize;
    let rope = MLA_ROPE;
    let rank = MLA_RANK;
    let width = rank + rope;
    let v_dim = 128usize;
    let cells = 32usize;

    let kv = ctx.allocate(2 * width * 4).unwrap();
    let w = ctx.allocate(rank * 4).unwrap();
    let cache = ctx.allocate(cells * width * 2).unwrap();
    let qb = ctx.allocate(2 * heads * (nope + rope) * 4).unwrap();
    let wk = ctx.allocate(heads * rank * nope * 4).unwrap();
    let qeff = ctx.allocate(2 * heads * width * 4).unwrap();
    let part = ctx.allocate(mla_part_bytes(2, heads, 2).unwrap()).unwrap();
    let mix = ctx.allocate(2 * heads * rank * 4).unwrap();
    let wv = ctx.allocate(heads * v_dim * rank * 4).unwrap();
    let out = ctx.allocate(2 * heads * v_dim * 4).unwrap();

    // mla_kv_prep: pos0 + n > cells, bad eps, short cache.
    assert!(
        ctx.mla_kv_prep(MlaKvPrepCall {
            n: 2,
            rank,
            rope,
            pos0: cells - 1,
            cells,
            eps: 1e-5,
            kv: kv.range(0, kv.bytes()).unwrap(),
            w: w.range(0, w.bytes()).unwrap(),
            cache: cache.range(0, cache.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_kv_prep(MlaKvPrepCall {
            n: 1,
            rank,
            rope,
            pos0: 0,
            cells,
            eps: 0.0,
            kv: kv.range(0, width * 4).unwrap(),
            w: w.range(0, w.bytes()).unwrap(),
            cache: cache.range(0, cache.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_kv_prep(MlaKvPrepCall {
            n: 1,
            rank,
            rope,
            pos0: 0,
            cells,
            eps: 1e-5,
            kv: kv.range(0, width * 4).unwrap(),
            w: w.range(0, w.bytes()).unwrap(),
            cache: cache.range(0, cache.bytes() - 2).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_kv_prep(MlaKvPrepCall {
            n: 1,
            rank,
            rope,
            pos0: 0,
            cells: 1,
            eps: 1e-5,
            kv: kv.range(0, width * 4).unwrap(),
            w: w.range(0, w.bytes()).unwrap(),
            cache: kv.range(0, width * 2).unwrap(),
        })
        .is_err()
    );

    // mla_q_absorb: nope > 512, overlap.
    assert!(
        ctx.mla_q_absorb(MlaQAbsorbCall {
            n: 1,
            heads,
            nope: 513,
            rope,
            rank,
            qb: qb.range(0, qb.bytes()).unwrap(),
            wk_b: wk.range(0, wk.bytes()).unwrap(),
            qeff: qeff.range(0, qeff.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_q_absorb(MlaQAbsorbCall {
            n: 1,
            heads,
            nope,
            rope,
            rank,
            qb: qb.range(0, qb.bytes()).unwrap(),
            wk_b: wk.range(0, wk.bytes()).unwrap(),
            qeff: qb.range(0, qb.bytes()).unwrap(),
        })
        .is_err()
    );

    // mla_attn: uncovered range, non-multiple kps, non-finite scale, bad heads.
    assert!(
        ctx.mla_attn(MlaAttnCall {
            n: 2,
            heads,
            rank,
            rope,
            pos0: 31,
            splits: 2,
            keys_per_split: 16,
            scale: 0.1,
            qeff: qeff.range(0, qeff.bytes()).unwrap(),
            cache: cache.range(0, cache.bytes()).unwrap(),
            part: part.range(0, part.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_attn(MlaAttnCall {
            n: 1,
            heads,
            rank,
            rope,
            pos0: 0,
            splits: 1,
            keys_per_split: 12,
            scale: 0.1,
            qeff: qeff.range(0, heads * width * 4).unwrap(),
            cache: cache.range(0, width * 2).unwrap(),
            part: part.range(0, part.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_attn(MlaAttnCall {
            n: 1,
            heads,
            rank,
            rope,
            pos0: 0,
            splits: 1,
            keys_per_split: 16,
            scale: f32::NAN,
            qeff: qeff.range(0, heads * width * 4).unwrap(),
            cache: cache.range(0, width * 2).unwrap(),
            part: part.range(0, part.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_attn(MlaAttnCall {
            n: 1,
            heads: 7,
            rank,
            rope,
            pos0: 0,
            splits: 1,
            keys_per_split: 16,
            scale: 0.1,
            qeff: qeff.range(0, qeff.bytes()).unwrap(),
            cache: cache.range(0, width * 2).unwrap(),
            part: part.range(0, part.bytes()).unwrap(),
        })
        .is_err()
    );
    let part3 = ctx.allocate(mla_part_bytes(1, heads, 3).unwrap()).unwrap();
    let err = ctx
        .mla_attn(MlaAttnCall {
            n: 1,
            heads,
            rank,
            rope,
            pos0: 0,
            splits: 3,
            keys_per_split: 0x8000_0000,
            scale: 0.1,
            qeff: qeff.range(0, heads * width * 4).unwrap(),
            cache: cache.range(0, width * 2).unwrap(),
            part: part3.range(0, part3.bytes()).unwrap(),
        })
        .expect_err("expected splits * keys_per_split u32 overflow refusal");
    assert!(
        format!("{err:?}").contains("exceeds u32"),
        "expected u32 overflow error, got {err:?}"
    );
    assert!(
        ctx.mla_attn(MlaAttnCall {
            n: 1,
            heads,
            rank,
            rope,
            pos0: 0,
            splits: 1,
            keys_per_split: 16,
            scale: 0.1,
            qeff: qeff.range(0, heads * width * 4).unwrap(),
            cache: cache.range(0, width * 2).unwrap(),
            part: qeff.range(0, heads * width * 4).unwrap(),
        })
        .is_err()
    );
    let cache_big = ctx.allocate(mla_part_bytes(1, heads, 1).unwrap()).unwrap();
    assert!(
        ctx.mla_attn(MlaAttnCall {
            n: 1,
            heads,
            rank,
            rope,
            pos0: 0,
            splits: 1,
            keys_per_split: 16,
            scale: 0.1,
            qeff: qeff.range(0, heads * width * 4).unwrap(),
            cache: cache_big.range(0, width * 2).unwrap(),
            part: cache_big.range(0, cache_big.bytes()).unwrap(),
        })
        .is_err()
    );

    // mla_reduce: bad rank, overlap.
    assert!(
        ctx.mla_reduce(MlaReduceCall {
            n: 1,
            heads,
            rank: 256,
            splits: 1,
            part: part.range(0, part.bytes()).unwrap(),
            mix: mix.range(0, mix.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_reduce(MlaReduceCall {
            n: 1,
            heads,
            rank,
            splits: 1,
            part: part.range(0, part.bytes()).unwrap(),
            mix: part.range(0, heads * rank * 4).unwrap(),
        })
        .is_err()
    );

    // mla_project: bad v, overlap.
    assert!(
        ctx.mla_project(MlaProjectCall {
            n: 1,
            heads,
            rank,
            v: 0,
            mix: mix.range(0, mix.bytes()).unwrap(),
            wv_b: wv.range(0, wv.bytes()).unwrap(),
            out: out.range(0, out.bytes()).unwrap(),
        })
        .is_err()
    );
    assert!(
        ctx.mla_project(MlaProjectCall {
            n: 1,
            heads,
            rank,
            v: v_dim,
            mix: mix.range(0, mix.bytes()).unwrap(),
            wv_b: wv.range(0, wv.bytes()).unwrap(),
            out: mix.range(0, heads * v_dim * 4).unwrap(),
        })
        .is_err()
    );
    assert!(mla_part_bytes(1, 7, 1).is_err());
}
