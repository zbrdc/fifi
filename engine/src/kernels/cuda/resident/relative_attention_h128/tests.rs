//! CPU layout/accounting tests and RTX 3090 hardware parity + bandwidth benchmarks for the
//! shared `H_128` Walsh-Hadamard + symmetric `Int4G32` / `Int8G32` relative-attention path
//! (Inkling 2 global visits: 24 Q heads, 8 KV heads, head_dim = 128).

use super::{
    HEAD_DIM, INT4_SYM_HEAD_BYTES, INT8_HEAD_BYTES, RelativeH128Format, RelativeH128Io,
    RelativeH128Shape, SKIP_SEED, sink_plane_bytes, split_scratch_bytes,
};
use crate::family::kv_format::{KvRowShape, KvSignPolicy};
use crate::kernels::cuda::resident::relative_attention::{
    RelativeAttentionCall, RelativeAttentionShape, RelativeKvFormat,
};
use crate::kernels::cuda::testkit::{self, Rng, f16_bits, f16_to_f32};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

fn whole(buf: &DeviceBuffer) -> DeviceRange<'_> {
    buf.range(0, buf.bytes()).expect("whole range")
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn rand_f32(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let u = (rng.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn rademacher_host(seed: u64, idx: usize) -> f32 {
    if seed == 0 || seed == SKIP_SEED {
        return 1.0;
    }
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul((idx as u64) + 1));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if (z & 1) != 0 { -1.0 } else { 1.0 }
}

fn fwht_128_host(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1usize;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let norm = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= norm;
    }
}

fn quant_sym_128_host(x: &[f32], qmax: i32) -> Vec<f32> {
    let mut out = vec![0.0f32; HEAD_DIM];
    for g in 0..4 {
        let sl = &x[g * 32..(g + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let bits = f16_bits(amax / (qmax as f32));
        let s = f16_to_f32(bits);
        for i in 0..32 {
            let q = if bits == 0 {
                0
            } else {
                (sl[i] / s)
                    .round_ties_even()
                    .clamp(-(qmax as f32), qmax as f32) as i32
            };
            out[g * 32 + i] = (q as f32) * s;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn host_relative_h128_step_with_capacity(
    q: &[f32],     // [T][Hq][128]
    k_all: &[f32], // [T][Hkv][128]
    v_all: &[f32], // [T][Hkv][128]
    rel: &[f32],   // [T][Hq][R]
    table: &[f32], // [R][E]
    sinks: &[f32], // [T][Hq]
    gates: &[f32], // [T][Hq][128]
    t_idx: usize,
    hq: usize,
    hkv: usize,
    rel_dims: usize,
    rel_ext: usize,
    seed: u64,
    fmt: RelativeH128Format,
    sink_tokens: usize,
    capacity: usize,
) -> Vec<f32> {
    let group = hq / hkv;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let qmax = match fmt {
        RelativeH128Format::Int8 => 127,
        RelativeH128Format::Int4Sym => 7,
    };

    let count = (t_idx + 1).min(capacity);
    let win_start = t_idx + 1 - count;
    let mut kr = vec![vec![vec![0.0f32; HEAD_DIM]; hkv]; t_idx + 1];
    let mut vr = vec![vec![vec![0.0f32; HEAD_DIM]; hkv]; t_idx + 1];
    for p in win_start..=t_idx {
        for kvh in 0..hkv {
            let off = (p * hkv + kvh) * HEAD_DIM;
            let mut kh = k_all[off..off + HEAD_DIM].to_vec();
            let mut vh = v_all[off..off + HEAD_DIM].to_vec();
            if seed != SKIP_SEED {
                for d in 0..HEAD_DIM {
                    let s = rademacher_host(seed, d);
                    kh[d] *= s;
                    vh[d] *= s;
                }
                fwht_128_host(&mut kh);
                fwht_128_host(&mut vh);
            }
            if sink_tokens > 0 && p < sink_tokens {
                kr[p][kvh] = kh.iter().map(|&x| f16_to_f32(f16_bits(x))).collect();
                vr[p][kvh] = vh.iter().map(|&x| f16_to_f32(f16_bits(x))).collect();
            } else {
                kr[p][kvh] = quant_sym_128_host(&kh, qmax);
                vr[p][kvh] = quant_sym_128_host(&vh, qmax);
            }
        }
    }

    let mut out = vec![0.0f32; hq * HEAD_DIM];
    for h in 0..hq {
        let kvh = h / group;
        let qoff = (t_idx * hq + h) * HEAD_DIM;
        let mut qh = q[qoff..qoff + HEAD_DIM].to_vec();
        if seed != SKIP_SEED {
            for (d, qv) in qh.iter_mut().enumerate() {
                *qv *= rademacher_host(seed, d);
            }
            fwht_128_host(&mut qh);
        }
        let sink = sinks[t_idx * hq + h];
        let mut scores = vec![0.0f32; count];
        let mut max_s = sink;
        for (dist, sc) in scores.iter_mut().enumerate() {
            let p = t_idx - dist;
            let dot: f32 = (0..HEAD_DIM).map(|d| qh[d] * kr[p][kvh][d]).sum();
            let mut bias = 0.0f32;
            if dist < rel_ext {
                let roff = (t_idx * hq + h) * rel_dims;
                for l in 0..rel_dims {
                    bias += rel[roff + l] * table[l * rel_ext + dist];
                }
            }
            *sc = dot * scale + bias;
            max_s = max_s.max(*sc);
        }
        let mut denom = (sink - max_s).exp();
        let mut acc = vec![0.0f32; HEAD_DIM];
        for (dist, &sc) in scores.iter().enumerate() {
            let p = t_idx - dist;
            let w = (sc - max_s).exp();
            denom += w;
            for d in 0..HEAD_DIM {
                acc[d] += w * vr[p][kvh][d];
            }
        }
        for v in acc.iter_mut() {
            *v /= denom;
        }
        if seed != SKIP_SEED {
            fwht_128_host(&mut acc);
            for (d, v) in acc.iter_mut().enumerate() {
                *v *= rademacher_host(seed, d);
            }
        }
        for d in 0..HEAD_DIM {
            let g = gates[qoff + d];
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            out[h * HEAD_DIM + d] = acc[d] * sig;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn host_relative_h128_step(
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    rel: &[f32],
    table: &[f32],
    sinks: &[f32],
    gates: &[f32],
    t_idx: usize,
    hq: usize,
    hkv: usize,
    rel_dims: usize,
    rel_ext: usize,
    seed: u64,
    fmt: RelativeH128Format,
    sink_tokens: usize,
) -> Vec<f32> {
    host_relative_h128_step_with_capacity(
        q,
        k_all,
        v_all,
        rel,
        table,
        sinks,
        gates,
        t_idx,
        hq,
        hkv,
        rel_dims,
        rel_ext,
        seed,
        fmt,
        sink_tokens,
        t_idx + 1,
    )
}

#[test]
fn inkling_h128_ring_sizes_and_honeycomb_metadata_match_kv_format() {
    let row = KvRowShape {
        heads_kv: 8,
        head_dim: 128,
    };
    let q8_ring = RelativeH128Format::Int8.ring_bytes(262_144, 8).unwrap();
    let q4_ring = RelativeH128Format::Int4Sym.ring_bytes(262_144, 8).unwrap();
    // 8 global visits * 2 planes (K+V) at 256K: Int8 = 4.25 GiB, Int4Sym = 2.25 GiB (2.00 GiB saved!)
    assert_eq!(INT8_HEAD_BYTES, 136);
    assert_eq!(INT4_SYM_HEAD_BYTES, 72);
    assert_eq!(8 * 2 * q8_ring, 4_563_402_752); // 4.25 GiB exact
    assert_eq!(8 * 2 * q4_ring, 2_415_919_104); // 2.25 GiB exact
    assert_eq!(8 * 2 * (q8_ring - q4_ring), 2_147_483_648); // 2.00 GiB saved exact!
    assert_eq!(
        RelativeH128Format::Int4Sym
            .kv_format()
            .plane_position_bytes(row)
            .unwrap() as usize,
        RelativeH128Format::Int4Sym.ring_bytes(1, 8).unwrap()
    );
    // 4-token F16 sink sidecar: 8 KiB/plane = 16 KiB K+V per global visit = 128 KiB total across 8 visits
    assert_eq!(sink_plane_bytes(4, 8).unwrap(), 8_192);
    assert_eq!(8 * 2 * sink_plane_bytes(4, 8).unwrap(), 131_072);

    let meta_no_sink =
        RelativeH128Format::Int4Sym.transform_meta(Some(KvSignPolicy::DEFAULT_SALT), 0);
    let meta_sink4 =
        RelativeH128Format::Int4Sym.transform_meta(Some(KvSignPolicy::DEFAULT_SALT), 4);
    assert!(meta_no_sink.validate(128).is_ok());
    assert!(meta_sink4.validate(128).is_ok());
    assert!(
        meta_sink4
            .validate_for_formats(RelativeH128Format::Int4Sym.kv_format(), None, 128)
            .is_ok()
    );
    assert_ne!(meta_no_sink, meta_sink4);
}

/// Verifies on RTX 3090:
/// 1. Exact host parity (`< 1e-4`) across Inkling 2 geometry (`24` Q / `8` KV / `D=128`,
///    `rel_dims=16`, learned relative bias + learned zero-value sinks + per-channel sigmoid gates)
///    for `Int8 + D*H_128`, `Int4Sym + D*H_128`, and `Int4Sym + D*H_128 + F16 sink4`.
/// 2. Causal prefill tile (`rows = 16`) followed seamlessly by split-K decode (`pos = 16`,
///    `splits = 4`) matches the host reference verbatim.
#[test]
#[ignore = "requires CUDA device via fifi-gpu-run"]
fn inkling_h128_decode_and_tile_exact_parity_with_bias_sinks_and_gate() {
    const NAME: &str = "inkling_h128_decode_and_tile_exact_parity_with_bias_sinks_and_gate";
    if !testkit::device_present(NAME) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x2026_1202_0128_cafe);

    let (hq, hkv, rel_dims, rel_ext, cap) = (24usize, 8usize, 16usize, 64usize, 64usize);
    let tile_rows = 16usize;
    let total_rows = tile_rows + 1;
    let q_all = rand_f32(&mut rng, total_rows * hq * HEAD_DIM, 1.5);
    let mut k_all = rand_f32(&mut rng, total_rows * hkv * HEAD_DIM, 1.5);
    let mut v_all = rand_f32(&mut rng, total_rows * hkv * HEAD_DIM, 1.5);
    // Inject strong BOS sink spike at pos 0..4 to verify F16 sink sidecar preservation
    for i in 0..(4 * hkv * HEAD_DIM) {
        k_all[i] *= 4.0;
        v_all[i] *= 4.0;
    }
    let rel_all = rand_f32(&mut rng, total_rows * hq * rel_dims, 0.8);
    let table = rand_f32(&mut rng, rel_dims * rel_ext, 0.5);
    let sinks_all = rand_f32(&mut rng, total_rows * hq, 1.5);
    let gates_all = rand_f32(&mut rng, total_rows * hq * HEAD_DIM, 2.0);
    let table_buf = ctx.upload(&f32_to_bytes(&table)).expect("table");

    let seed = KvSignPolicy::SplitMix64LayerV1 {
        salt: KvSignPolicy::DEFAULT_SALT,
    }
    .layer_seed(0);

    for &(fmt, sink_tokens, label) in &[
        (RelativeH128Format::Int8, 0usize, "int8_dh128"),
        (RelativeH128Format::Int4Sym, 0usize, "int4_sym_dh128"),
        (
            RelativeH128Format::Int4Sym,
            4usize,
            "int4_sym_dh128_sink4_f16",
        ),
    ] {
        let ring_bytes = fmt.ring_bytes(cap, hkv).unwrap();
        let keys_buf = ctx.allocate(ring_bytes).expect("keys");
        let vals_buf = ctx.allocate(ring_bytes).expect("vals");
        let sink_k = (sink_tokens > 0).then(|| {
            ctx.allocate(sink_plane_bytes(sink_tokens, hkv).unwrap())
                .expect("sk")
        });
        let sink_v = (sink_tokens > 0).then(|| {
            ctx.allocate(sink_plane_bytes(sink_tokens, hkv).unwrap())
                .expect("sv")
        });
        let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

        let shape = RelativeH128Shape {
            query_heads: hq,
            kv_heads: hkv,
            relative_dims: rel_dims,
            relative_extent: rel_ext,
            capacity: cap,
            kv_format: fmt,
            sink_tokens,
            sign_seed: seed,
        };

        // 1. Causal prefill tile over positions 0..16
        let q_tile = ctx
            .upload(&f32_to_bytes(&q_all[..tile_rows * hq * HEAD_DIM]))
            .expect("q_tile");
        let k_tile = ctx
            .upload(&f32_to_bytes(&k_all[..tile_rows * hkv * HEAD_DIM]))
            .expect("k_tile");
        let v_tile = ctx
            .upload(&f32_to_bytes(&v_all[..tile_rows * hkv * HEAD_DIM]))
            .expect("v_tile");
        let rel_tile = ctx
            .upload(&f32_to_bytes(&rel_all[..tile_rows * hq * rel_dims]))
            .expect("rel_tile");
        let sinks_tile = ctx
            .upload(&f32_to_bytes(&sinks_all[..tile_rows * hq]))
            .expect("sinks_tile");
        let gates_tile = ctx
            .upload(&f32_to_bytes(&gates_all[..tile_rows * hq * HEAD_DIM]))
            .expect("gates_tile");
        let out_tile = ctx
            .allocate(tile_rows * hq * HEAD_DIM * 4)
            .expect("out_tile");

        ctx.relative_h128_tile(
            &stream,
            shape,
            RelativeH128Io {
                out: whole(&out_tile),
                keys: whole(&keys_buf),
                values: whole(&vals_buf),
                sink_keys: sink_k.as_ref().map(whole),
                sink_values: sink_v.as_ref().map(whole),
                status: whole(&status_buf),
                q: whole(&q_tile),
                k: whole(&k_tile),
                v: whole(&v_tile),
                relative: whole(&rel_tile),
                table: whole(&table_buf),
                sinks: whole(&sinks_tile),
                gates: whole(&gates_tile),
            },
            0,
            tile_rows,
        )
        .expect("tile");

        let mut tile_bytes = vec![0u8; out_tile.bytes()];
        out_tile
            .read_at(&stream, 0, &mut tile_bytes)
            .expect("read tile");
        let tile_out = bytes_to_f32(&tile_bytes);
        let mut max_tile_err = 0.0f32;
        for t in [0usize, 3, 7, tile_rows - 1] {
            let want = host_relative_h128_step(
                &q_all,
                &k_all,
                &v_all,
                &rel_all,
                &table,
                &sinks_all,
                &gates_all,
                t,
                hq,
                hkv,
                rel_dims,
                rel_ext,
                seed,
                fmt,
                sink_tokens,
            );
            let got = &tile_out[t * hq * HEAD_DIM..(t + 1) * hq * HEAD_DIM];
            for (&a, &b) in got.iter().zip(&want) {
                max_tile_err = max_tile_err.max((a - b).abs());
            }
        }
        assert!(
            max_tile_err < 1e-4,
            "{label}: tile parity mismatch {max_tile_err}"
        );

        // 2. Follow immediately with split-K decode at pos = 16 (splits = 4)
        let splits = 4usize;
        let pos_dev = ctx.upload(&(tile_rows as i32).to_le_bytes()).expect("pos");
        let scratch = ctx
            .allocate(split_scratch_bytes(hq, splits).unwrap())
            .expect("scratch");
        let q1 = ctx
            .upload(&f32_to_bytes(&q_all[tile_rows * hq * HEAD_DIM..]))
            .expect("q1");
        let k1 = ctx
            .upload(&f32_to_bytes(&k_all[tile_rows * hkv * HEAD_DIM..]))
            .expect("k1");
        let v1 = ctx
            .upload(&f32_to_bytes(&v_all[tile_rows * hkv * HEAD_DIM..]))
            .expect("v1");
        let rel1 = ctx
            .upload(&f32_to_bytes(&rel_all[tile_rows * hq * rel_dims..]))
            .expect("rel1");
        let sinks1 = ctx
            .upload(&f32_to_bytes(&sinks_all[tile_rows * hq..]))
            .expect("sinks1");
        let gates1 = ctx
            .upload(&f32_to_bytes(&gates_all[tile_rows * hq * HEAD_DIM..]))
            .expect("gates1");
        let out1 = ctx.allocate(hq * HEAD_DIM * 4).expect("out1");

        ctx.relative_h128_decode(
            &stream,
            shape,
            RelativeH128Io {
                out: whole(&out1),
                keys: whole(&keys_buf),
                values: whole(&vals_buf),
                sink_keys: sink_k.as_ref().map(whole),
                sink_values: sink_v.as_ref().map(whole),
                status: whole(&status_buf),
                q: whole(&q1),
                k: whole(&k1),
                v: whole(&v1),
                relative: whole(&rel1),
                table: whole(&table_buf),
                sinks: whole(&sinks1),
                gates: whole(&gates1),
            },
            whole(&pos_dev),
            whole(&scratch),
            splits,
        )
        .expect("decode");

        let mut dec_bytes = vec![0u8; out1.bytes()];
        out1.read_at(&stream, 0, &mut dec_bytes).expect("read dec");
        let dec_out = bytes_to_f32(&dec_bytes);
        let want_dec = host_relative_h128_step(
            &q_all,
            &k_all,
            &v_all,
            &rel_all,
            &table,
            &sinks_all,
            &gates_all,
            tile_rows,
            hq,
            hkv,
            rel_dims,
            rel_ext,
            seed,
            fmt,
            sink_tokens,
        );
        let max_dec_err = dec_out
            .iter()
            .zip(&want_dec)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let mut st_bytes = [0u8; 4];
        status_buf.read_at(&stream, 0, &mut st_bytes).expect("st");
        assert_eq!(i32::from_le_bytes(st_bytes), 0, "{label}: non-zero status");
        assert!(
            max_dec_err < 1e-4,
            "{label}: split-K decode parity mismatch {max_dec_err}"
        );
        println!(
            "INKLING_H128_PARITY_OK mode={label} max_tile_err={max_tile_err:.7} max_dec_err={max_dec_err:.7}"
        );
    }
    testkit::record_gpu_passed(NAME);
}

fn bench_ms(
    ctx: &CudaContext,
    stream: &DeviceStream,
    warmup: usize,
    iters: usize,
    mut body: impl FnMut(),
) -> f64 {
    for _ in 0..warmup {
        body();
    }
    stream.synchronize().expect("warmup sync");
    let t0 = ctx.event_timing().expect("t0");
    let t1 = ctx.event_timing().expect("t1");
    stream.record_timing(&t0).expect("rec t0");
    for _ in 0..iters {
        body();
    }
    stream.record_timing(&t1).expect("rec t1");
    stream.synchronize().expect("bench sync");
    (t0.elapsed_ms_since(&t1).expect("elapsed") as f64) / (iters as f64)
}

/// Live RTX 3090 decode execution-efficiency benchmark on Inkling 2's exact global-visit geometry
/// (`24` Q heads, `8` KV heads, `head_dim = 128`, `rel_dims = 16`, `rel_extent = 1024`) across
/// `1K, 4K, 32K, 64K, 128K, 256K` tokens:
///   - P0 baseline: production `relative_attention` (`Int8`, unrotated, `136 B/head`)
///   - P0 primary: fused `relative_attention_h128` (`Int8 + D*H_128`, same `136 B/head`, fused
///     FWHT(Q) + coalesced GQA KV sharing + fused combine inverse FWHT + sigmoid gate, zero extra
///     kernel launches), both pure ring (`sink0`) and exact `F16` sink sidecar (`sink4`)
///   - Research only: packed `Int4Sym + D*H_128` (`72 B/head` payload)
#[test]
#[ignore = "requires CUDA device via fifi-gpu-run"]
fn inkling_h128_int4_vs_int8_rtx3090_bandwidth_bench() {
    const NAME: &str = "inkling_h128_int4_vs_int8_rtx3090_bandwidth_bench";
    if !testkit::device_present(NAME) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x2026_1202_0128_b34c);

    let (hq, hkv, rel_dims, rel_ext, cap) = (24usize, 8usize, 16usize, 1024usize, 262_144usize);
    let splits = 32usize;
    let seed = KvSignPolicy::SplitMix64LayerV1 {
        salt: KvSignPolicy::DEFAULT_SALT,
    }
    .layer_seed(0);

    let q_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, hq * HEAD_DIM, 1.0)))
        .expect("q");
    let k_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, hkv * HEAD_DIM, 1.0)))
        .expect("k");
    let v_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, hkv * HEAD_DIM, 1.0)))
        .expect("v");
    let rel_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, hq * rel_dims, 0.5)))
        .expect("rel");
    let table_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, rel_dims * rel_ext, 0.2)))
        .expect("tab");
    let sinks_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, hq, 0.5)))
        .expect("sinks");
    let gates_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, hq * HEAD_DIM, 1.0)))
        .expect("gates");
    let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("st");
    let scratch = ctx
        .allocate(split_scratch_bytes(hq, splits).unwrap())
        .expect("scratch");
    let out_buf = ctx.allocate(hq * HEAD_DIM * 4).expect("out");

    // Production Int8 ring and fused Int8 + D*H_128 ring share identical byte footprint (136 B/head).
    let q8_bytes = RelativeKvFormat::Int8.row_bytes(hkv) * cap;
    assert_eq!(
        q8_bytes,
        RelativeH128Format::Int8.ring_bytes(cap, hkv).unwrap()
    );
    let q8_k = ctx.allocate(q8_bytes).expect("q8_k");
    let q8_v = ctx.allocate(q8_bytes).expect("q8_v");
    q8_k.zero_at(&stream, 0, q8_bytes).expect("z");
    q8_v.zero_at(&stream, 0, q8_bytes).expect("z");

    // Research-only Int4Sym + D*H_128 ring (72 B/head payload).
    let q4_bytes = RelativeH128Format::Int4Sym.ring_bytes(cap, hkv).unwrap();
    let q4_k = ctx.allocate(q4_bytes).expect("q4_k");
    let q4_v = ctx.allocate(q4_bytes).expect("q4_v");
    q4_k.zero_at(&stream, 0, q4_bytes).expect("z");
    q4_v.zero_at(&stream, 0, q4_bytes).expect("z");

    let sink_k = ctx.allocate(sink_plane_bytes(4, hkv).unwrap()).expect("sk");
    let sink_v = ctx.allocate(sink_plane_bytes(4, hkv).unwrap()).expect("sv");
    sink_k.zero_at(&stream, 0, sink_k.bytes()).expect("z");
    sink_v.zero_at(&stream, 0, sink_v.bytes()).expect("z");

    let mut entries = Vec::new();
    for &kv_len in &[1_024usize, 4_096, 32_768, 65_536, 131_072, 262_144] {
        let pos_dev = ctx
            .upload(&((kv_len - 1) as i32).to_le_bytes())
            .expect("pos");

        let q8_ms = bench_ms(&ctx, &stream, 5, 30, || {
            ctx.relative_attention_split(
                &stream,
                RelativeAttentionCall {
                    shape: RelativeAttentionShape {
                        query_heads: hq,
                        kv_heads: hkv,
                        relative_dims: rel_dims,
                        relative_extent: rel_ext,
                        capacity: cap,
                    },
                    kv_format: RelativeKvFormat::Int8,
                    hadamard_sign_seed: None,
                    out: whole(&out_buf),
                    k_cache: whole(&q8_k),
                    v_cache: whole(&q8_v),
                    status: whole(&status_buf),
                    q: whole(&q_buf),
                    k: whole(&k_buf),
                    v: whole(&v_buf),
                    relative: whole(&rel_buf),
                    table: whole(&table_buf),
                    sinks: whole(&sinks_buf),
                    gates: whole(&gates_buf),
                    pos: whole(&pos_dev),
                },
                whole(&scratch),
                splits,
            )
            .expect("q8 split");
        });

        let q8_dh128_ms = bench_ms(&ctx, &stream, 5, 30, || {
            ctx.relative_h128_decode(
                &stream,
                RelativeH128Shape {
                    query_heads: hq,
                    kv_heads: hkv,
                    relative_dims: rel_dims,
                    relative_extent: rel_ext,
                    capacity: cap,
                    kv_format: RelativeH128Format::Int8,
                    sink_tokens: 0,
                    sign_seed: seed,
                },
                RelativeH128Io {
                    out: whole(&out_buf),
                    keys: whole(&q8_k),
                    values: whole(&q8_v),
                    sink_keys: None,
                    sink_values: None,
                    status: whole(&status_buf),
                    q: whole(&q_buf),
                    k: whole(&k_buf),
                    v: whole(&v_buf),
                    relative: whole(&rel_buf),
                    table: whole(&table_buf),
                    sinks: whole(&sinks_buf),
                    gates: whole(&gates_buf),
                },
                whole(&pos_dev),
                whole(&scratch),
                splits,
            )
            .expect("q8_dh128 split");
        });

        let q8_dh128_sink4_ms = bench_ms(&ctx, &stream, 5, 30, || {
            ctx.relative_h128_decode(
                &stream,
                RelativeH128Shape {
                    query_heads: hq,
                    kv_heads: hkv,
                    relative_dims: rel_dims,
                    relative_extent: rel_ext,
                    capacity: cap,
                    kv_format: RelativeH128Format::Int8,
                    sink_tokens: 4,
                    sign_seed: seed,
                },
                RelativeH128Io {
                    out: whole(&out_buf),
                    keys: whole(&q8_k),
                    values: whole(&q8_v),
                    sink_keys: Some(whole(&sink_k)),
                    sink_values: Some(whole(&sink_v)),
                    status: whole(&status_buf),
                    q: whole(&q_buf),
                    k: whole(&k_buf),
                    v: whole(&v_buf),
                    relative: whole(&rel_buf),
                    table: whole(&table_buf),
                    sinks: whole(&sinks_buf),
                    gates: whole(&gates_buf),
                },
                whole(&pos_dev),
                whole(&scratch),
                splits,
            )
            .expect("q8_dh128_sink4 split");
        });

        let q4_ms = bench_ms(&ctx, &stream, 5, 30, || {
            ctx.relative_h128_decode(
                &stream,
                RelativeH128Shape {
                    query_heads: hq,
                    kv_heads: hkv,
                    relative_dims: rel_dims,
                    relative_extent: rel_ext,
                    capacity: cap,
                    kv_format: RelativeH128Format::Int4Sym,
                    sink_tokens: 4,
                    sign_seed: seed,
                },
                RelativeH128Io {
                    out: whole(&out_buf),
                    keys: whole(&q4_k),
                    values: whole(&q4_v),
                    sink_keys: Some(whole(&sink_k)),
                    sink_values: Some(whole(&sink_v)),
                    status: whole(&status_buf),
                    q: whole(&q_buf),
                    k: whole(&k_buf),
                    v: whole(&v_buf),
                    relative: whole(&rel_buf),
                    table: whole(&table_buf),
                    sinks: whole(&sinks_buf),
                    gates: whole(&gates_buf),
                },
                whole(&pos_dev),
                whole(&scratch),
                splits,
            )
            .expect("q4_dh128 split");
        });

        let q8_gbps = ((kv_len as f64) * 2.0 * (8.0 * 136.0)) / (q8_ms * 1e6);
        let q8_dh128_gbps = ((kv_len as f64) * 2.0 * (8.0 * 136.0)) / (q8_dh128_ms * 1e6);
        let q4_gbps = ((kv_len as f64) * 2.0 * (8.0 * 72.0)) / (q4_ms * 1e6);
        let q8_dh128_vs_q8 = q8_ms / q8_dh128_ms;
        let q4_vs_q8 = q8_ms / q4_ms;
        entries.push(format!(
            "{{\"kv_len\":{kv_len},\"q8_ms\":{q8_ms:.4},\"q8_dh128_ms\":{q8_dh128_ms:.4},\"q8_dh128_sink4_ms\":{q8_dh128_sink4_ms:.4},\"q8_dh128_speedup\":{q8_dh128_vs_q8:.3},\"q8_gbps\":{q8_gbps:.1},\"q8_dh128_gbps\":{q8_dh128_gbps:.1},\"visit8_q8_ms\":{:.3},\"visit8_q8_dh128_ms\":{:.3},\"research_q4_dh128_ms\":{q4_ms:.4},\"research_q4_speedup\":{q4_vs_q8:.3},\"research_q4_gbps\":{q4_gbps:.1}}}",
            q8_ms * 8.0,
            q8_dh128_ms * 8.0
        ));
    }
    println!(
        "INKLING_H128_BENCH_JSON:{{\"primary_tier\":\"int8_hadamard\",\"q8_visit_bytes_256k\":{},\"research_q4_visit_bytes_256k\":{},\"lengths\":[{}]}}",
        q8_bytes * 2,
        q4_bytes * 2,
        entries.join(",")
    );
    testkit::record_gpu_passed(NAME);
}

#[allow(clippy::too_many_arguments)]
fn verify_h128_split_edge_case(
    ctx: &CudaContext,
    stream: &DeviceStream,
    rng: &mut Rng,
    label: &str,
    hq: usize,
    hkv: usize,
    rel_dims: usize,
    rel_ext: usize,
    cap: usize,
    fmt: RelativeH128Format,
    sink_tokens: usize,
    seed: u64,
    prefill_rows: usize,
    splits: usize,
) {
    let total_rows = prefill_rows + 1;
    let q_all = rand_f32(rng, total_rows * hq * HEAD_DIM, 1.5);
    let mut k_all = rand_f32(rng, total_rows * hkv * HEAD_DIM, 1.5);
    let mut v_all = rand_f32(rng, total_rows * hkv * HEAD_DIM, 1.5);
    for i in 0..(sink_tokens.min(total_rows) * hkv * HEAD_DIM) {
        k_all[i] *= 4.0;
        v_all[i] *= 4.0;
    }
    let rel_all = rand_f32(rng, total_rows * hq * rel_dims, 0.8);
    let table = rand_f32(rng, rel_dims * rel_ext, 0.5);
    let sinks_all = rand_f32(rng, total_rows * hq, 1.5);
    let gates_all = rand_f32(rng, total_rows * hq * HEAD_DIM, 2.0);
    let table_buf = ctx.upload(&f32_to_bytes(&table)).expect("table");

    let ring_bytes = fmt.ring_bytes(cap, hkv).unwrap();
    let keys_buf = ctx.allocate(ring_bytes).expect("keys");
    let vals_buf = ctx.allocate(ring_bytes).expect("vals");
    let sink_k = (sink_tokens > 0).then(|| {
        ctx.allocate(sink_plane_bytes(sink_tokens, hkv).unwrap())
            .expect("sk")
    });
    let sink_v = (sink_tokens > 0).then(|| {
        ctx.allocate(sink_plane_bytes(sink_tokens, hkv).unwrap())
            .expect("sv")
    });
    let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

    let shape = RelativeH128Shape {
        query_heads: hq,
        kv_heads: hkv,
        relative_dims: rel_dims,
        relative_extent: rel_ext,
        capacity: cap,
        kv_format: fmt,
        sink_tokens,
        sign_seed: seed,
    };

    let mut first = 0usize;
    while first < prefill_rows {
        let chunk = (prefill_rows - first).min(cap);
        let q_c = ctx
            .upload(&f32_to_bytes(
                &q_all[first * hq * HEAD_DIM..(first + chunk) * hq * HEAD_DIM],
            ))
            .expect("q_c");
        let k_c = ctx
            .upload(&f32_to_bytes(
                &k_all[first * hkv * HEAD_DIM..(first + chunk) * hkv * HEAD_DIM],
            ))
            .expect("k_c");
        let v_c = ctx
            .upload(&f32_to_bytes(
                &v_all[first * hkv * HEAD_DIM..(first + chunk) * hkv * HEAD_DIM],
            ))
            .expect("v_c");
        let rel_c = ctx
            .upload(&f32_to_bytes(
                &rel_all[first * hq * rel_dims..(first + chunk) * hq * rel_dims],
            ))
            .expect("rel_c");
        let sinks_c = ctx
            .upload(&f32_to_bytes(&sinks_all[first * hq..(first + chunk) * hq]))
            .expect("sinks_c");
        let gates_c = ctx
            .upload(&f32_to_bytes(
                &gates_all[first * hq * HEAD_DIM..(first + chunk) * hq * HEAD_DIM],
            ))
            .expect("gates_c");
        let out_c = ctx.allocate(chunk * hq * HEAD_DIM * 4).expect("out_c");
        ctx.relative_h128_tile(
            stream,
            shape,
            RelativeH128Io {
                out: whole(&out_c),
                keys: whole(&keys_buf),
                values: whole(&vals_buf),
                sink_keys: sink_k.as_ref().map(whole),
                sink_values: sink_v.as_ref().map(whole),
                status: whole(&status_buf),
                q: whole(&q_c),
                k: whole(&k_c),
                v: whole(&v_c),
                relative: whole(&rel_c),
                table: whole(&table_buf),
                sinks: whole(&sinks_c),
                gates: whole(&gates_c),
            },
            first,
            chunk,
        )
        .expect("tile");
        first += chunk;
    }

    let pos_dev = ctx
        .upload(&(prefill_rows as i32).to_le_bytes())
        .expect("pos");
    let scratch = ctx
        .allocate(split_scratch_bytes(hq, splits).unwrap())
        .expect("scratch");
    let q1 = ctx
        .upload(&f32_to_bytes(&q_all[prefill_rows * hq * HEAD_DIM..]))
        .expect("q1");
    let k1 = ctx
        .upload(&f32_to_bytes(&k_all[prefill_rows * hkv * HEAD_DIM..]))
        .expect("k1");
    let v1 = ctx
        .upload(&f32_to_bytes(&v_all[prefill_rows * hkv * HEAD_DIM..]))
        .expect("v1");
    let rel1 = ctx
        .upload(&f32_to_bytes(&rel_all[prefill_rows * hq * rel_dims..]))
        .expect("rel1");
    let sinks1 = ctx
        .upload(&f32_to_bytes(&sinks_all[prefill_rows * hq..]))
        .expect("sinks1");
    let gates1 = ctx
        .upload(&f32_to_bytes(&gates_all[prefill_rows * hq * HEAD_DIM..]))
        .expect("gates1");
    let out1 = ctx.allocate(hq * HEAD_DIM * 4).expect("out1");

    ctx.relative_h128_decode(
        stream,
        shape,
        RelativeH128Io {
            out: whole(&out1),
            keys: whole(&keys_buf),
            values: whole(&vals_buf),
            sink_keys: sink_k.as_ref().map(whole),
            sink_values: sink_v.as_ref().map(whole),
            status: whole(&status_buf),
            q: whole(&q1),
            k: whole(&k1),
            v: whole(&v1),
            relative: whole(&rel1),
            table: whole(&table_buf),
            sinks: whole(&sinks1),
            gates: whole(&gates1),
        },
        whole(&pos_dev),
        whole(&scratch),
        splits,
    )
    .expect("decode");

    let mut dec_bytes = vec![0u8; out1.bytes()];
    out1.read_at(stream, 0, &mut dec_bytes).expect("read dec");
    let dec_out = bytes_to_f32(&dec_bytes);
    let want_dec = host_relative_h128_step_with_capacity(
        &q_all,
        &k_all,
        &v_all,
        &rel_all,
        &table,
        &sinks_all,
        &gates_all,
        prefill_rows,
        hq,
        hkv,
        rel_dims,
        rel_ext,
        seed,
        fmt,
        sink_tokens,
        cap,
    );
    let max_dec_err = dec_out
        .iter()
        .zip(&want_dec)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let mut st_bytes = [0u8; 4];
    status_buf.read_at(stream, 0, &mut st_bytes).expect("st");
    assert_eq!(i32::from_le_bytes(st_bytes), 0, "{label}: non-zero status");
    assert!(
        max_dec_err < 1e-4,
        "{label}: split-K decode parity mismatch {max_dec_err}"
    );
    println!("INKLING_H128_EDGE_PARITY_OK case={label} max_dec_err={max_dec_err:.7}");
}

/// Covers Phase 2 (`rel_ext < count`) kUnroll + scalar tail, `pos >= capacity` ring wrap,
/// `count < splits` (`start >= end` early exit), `SKIP_SEED`, `Int8 + sink_tokens > 0`,
/// and all GQA factors `1..=8`.
#[test]
#[ignore = "requires CUDA device via fifi-gpu-run"]
fn inkling_h128_split_phase2_and_edge_cases_parity() {
    const NAME: &str = "inkling_h128_split_phase2_and_edge_cases_parity";
    if !testkit::device_present(NAME) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x2026_1216_0128_beef);
    let active_seed = KvSignPolicy::SplitMix64LayerV1 {
        salt: KvSignPolicy::DEFAULT_SALT,
    }
    .layer_seed(0);

    // Phase 2 unrolled loop + scalar tail (`rel_ext = 16 < count = 96`, `splits = 3`) + `Int8` with `sink4`.
    for (fmt, label) in [
        (RelativeH128Format::Int8, "phase2_int8_sink4"),
        (RelativeH128Format::Int4Sym, "phase2_int4_sink4"),
    ] {
        verify_h128_split_edge_case(
            &ctx,
            &stream,
            &mut rng,
            label,
            24,
            8,
            16,
            16,
            128,
            fmt,
            4,
            active_seed,
            95,
            3,
        );
    }

    // Ring wrap (`pos = 67 >= cap = 48`) hitting `ring_slot_wrap` `s < 0`.
    verify_h128_split_edge_case(
        &ctx,
        &stream,
        &mut rng,
        "wrap_int8_sink4",
        24,
        8,
        16,
        12,
        48,
        RelativeH128Format::Int8,
        4,
        active_seed,
        67,
        4,
    );
    verify_h128_split_edge_case(
        &ctx,
        &stream,
        &mut rng,
        "wrap_mixed_sink_int8",
        24,
        8,
        16,
        12,
        48,
        RelativeH128Format::Int8,
        4,
        active_seed,
        49,
        4,
    );
    verify_h128_split_edge_case(
        &ctx,
        &stream,
        &mut rng,
        "wrap_int4_nosink",
        24,
        8,
        16,
        12,
        48,
        RelativeH128Format::Int4Sym,
        0,
        active_seed,
        67,
        4,
    );

    // `count < splits` (`start >= end` early exit on splits 3..7).
    verify_h128_split_edge_case(
        &ctx,
        &stream,
        &mut rng,
        "empty_splits_int8",
        24,
        8,
        16,
        16,
        64,
        RelativeH128Format::Int8,
        0,
        active_seed,
        2,
        8,
    );

    // `SKIP_SEED` (rotation disabled).
    verify_h128_split_edge_case(
        &ctx,
        &stream,
        &mut rng,
        "skip_seed_int8_sink4",
        24,
        8,
        16,
        12,
        64,
        RelativeH128Format::Int8,
        4,
        SKIP_SEED,
        49,
        3,
    );
    verify_h128_split_edge_case(
        &ctx,
        &stream,
        &mut rng,
        "skip_seed_int4_nosink",
        24,
        8,
        16,
        12,
        64,
        RelativeH128Format::Int4Sym,
        0,
        SKIP_SEED,
        49,
        3,
    );

    // All remaining `kGqa` factors `{1, 2, 4, 5, 6, 7, 8}` (`kUnroll=4` for <=4, `kUnroll=2` for >=5).
    for (hq, hkv, g) in [
        (4usize, 4usize, 1),
        (8, 4, 2),
        (16, 4, 4),
        (10, 2, 5),
        (12, 2, 6),
        (14, 2, 7),
        (16, 2, 8),
    ] {
        for (fmt, fmt_tag) in [
            (RelativeH128Format::Int8, "int8"),
            (RelativeH128Format::Int4Sym, "int4"),
        ] {
            verify_h128_split_edge_case(
                &ctx,
                &stream,
                &mut rng,
                &format!("gqa{g}_{fmt_tag}_sink4"),
                hq,
                hkv,
                16,
                12,
                64,
                fmt,
                4,
                active_seed,
                49,
                3,
            );
        }
    }
    testkit::record_gpu_passed(NAME);
}
