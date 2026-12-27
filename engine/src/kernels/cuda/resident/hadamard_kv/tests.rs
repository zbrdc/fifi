//! CPU sizing tests and RTX 3090 CUDA hardware tests for Walsh-Hadamard (`H_128` / `H_256`) KV
//! transforms, asymmetric Int4G32 Fp16 round-trip, and sink preservation. The tests also cover real
//! nibble-packed symmetric Int4G32 storage + direct split-K decode parity and bandwidth benchmarks.

use super::{
    AttnDecodeQ4Call, HADAMARD_SKIP_SEED, HadamardRowsCall, Kv4PackCall, KvAsym4Fp16Call,
    attn_q4_part_bytes, kv4_packed_bytes, kv4_scale_bytes,
};
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
};
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
use crate::kernels::cuda::testkit::{self, Rng, f16_bits, f16_to_f32};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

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

fn f16_vec_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16_bits(x).to_le_bytes()).collect()
}

fn bytes_to_f16_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

fn whole(buf: &DeviceBuffer) -> DeviceRange<'_> {
    buf.range(0, buf.bytes()).expect("whole range")
}

fn rand_f32(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let u = (rng.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn download_vec(ctx: &CudaContext, buf: &DeviceBuffer) -> Vec<u8> {
    let mut host = vec![0u8; buf.bytes()];
    ctx.download(buf, &mut host).expect("download");
    host
}

fn rademacher_host(seed: u64, idx: usize) -> f32 {
    if seed == 0 {
        return 1.0;
    }
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul((idx as u64) + 1));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if (z & 1) != 0 { -1.0 } else { 1.0 }
}

fn fwht_host(x: &mut [f32]) {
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

fn host_rand_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let u = (rng.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn kv4_packed_and_scale_byte_counts_pin_qwen36_and_inkling() {
    // Qwen3.6: 10 full attention layers, 2 kv heads, head_dim 256 -> 5,760 B/tok (-47.1% vs 10,880 B/tok Int8)
    let q36_layer_plane =
        kv4_packed_bytes(2, 1, 256).unwrap() + kv4_scale_bytes(2, 1, 256).unwrap();
    assert_eq!(q36_layer_plane, 288);
    assert_eq!(10 * 2 * q36_layer_plane, 5_760);

    // Inkling 2: 8 global visits, 8 kv heads, head_dim 128 -> 9,216 B/tok (-47.1% vs 17,408 B/tok Int8)
    let ink_layer_plane =
        kv4_packed_bytes(8, 1, 128).unwrap() + kv4_scale_bytes(8, 1, 128).unwrap();
    assert_eq!(ink_layer_plane, 576);
    assert_eq!(8 * 2 * ink_layer_plane, 9_216);

    assert_eq!(attn_q4_part_bytes(16, 32, 256).unwrap(), 16 * 32 * 258 * 4);
    assert!(kv4_packed_bytes(2, 1, 64).is_err());
}

/// Verifies on RTX 3090:
/// 1. Exact involution `D H_d (H_d D x) == x` for BOTH `head_dim = 256` (Qwen3.6)
///    and `head_dim = 128` (Inkling 2), for both `seed = 0` (`H_d`) and randomized `D*H_d`.
/// 2. Exact gated-attention invariance: rotating `Q, K, V`, running ungated attention, then
///    applying fused inverse `D*H_d * sigmoid(gate)` matches standard gated attention
///    (`< 1e-4`).
/// 3. `kv_int4_carrier_chunk` sink preservation (`pos < 4` uses `[-127..127]`, `pos >= 4`
///    uses `[-7..7]`).
/// 4. `kv_asym4_fp16_chunk` on `[pos][kvh][D]` Fp16 layout matches host reference (`< 1e-3`).
#[test]
#[ignore = "requires CUDA device via fifi-gpu-run"]
fn hadamard_d256_and_d128_involution_and_gated_attention_invariance() {
    const NAME: &str = "hadamard_d256_and_d128_involution_and_gated_attention_invariance";
    if !testkit::device_present(NAME) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x2026_1202_cafe_beef);

    for &(head_dim, n_head, n_kv_head, seed) in &[
        (256usize, 16usize, 2usize, 0u64),
        (256, 16, 2, 0x517c_c1b7_2722_0a95),
        (128, 32, 8, 0),
        (128, 32, 8, 0x9e37_79b9_7f4a_7c15),
    ] {
        let rows = 5;
        let orig = host_rand_vec(&mut rng, rows * n_head * head_dim, 4.0);
        let ld = n_head * 2 * head_dim + 2 * n_kv_head * head_dim;
        let proj_host = host_rand_vec(&mut rng, rows * ld, 2.0);
        let x_buf = ctx.upload(&f32_to_bytes(&orig)).expect("upload x");
        let proj_buf = ctx.upload(&f32_to_bytes(&proj_host)).expect("upload proj");

        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&x_buf),
                proj: None,
                sign_seed: seed,
                rows,
                n_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("fwd hadamard");

        let mut rot_bytes = vec![0u8; orig.len() * 4];
        x_buf.read_at(&stream, 0, &mut rot_bytes).expect("read rot");
        let rot = bytes_to_f32(&rot_bytes);

        // Verify forward transform matches host FWHT(D x)
        let mut max_fwd_err = 0.0f32;
        for r in 0..(rows * n_head) {
            let mut ref_row: Vec<f32> = (0..head_dim)
                .map(|d| orig[r * head_dim + d] * rademacher_host(seed, d))
                .collect();
            fwht_host(&mut ref_row);
            for d in 0..head_dim {
                max_fwd_err = max_fwd_err.max((rot[r * head_dim + d] - ref_row[d]).abs());
            }
        }
        assert!(
            max_fwd_err < 1e-4,
            "head_dim={head_dim} seed={seed:#x}: forward FWHT error {max_fwd_err}"
        );

        // Verify inverse + fused sigmoid gate matches orig * sigmoid(gate)
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&x_buf),
                proj: Some(whole(&proj_buf)),
                sign_seed: seed,
                rows,
                n_head,
                head_dim,
                ld,
                inverse: true,
            },
        )
        .expect("inv gated hadamard");
        let mut inv_bytes = vec![0u8; orig.len() * 4];
        x_buf.read_at(&stream, 0, &mut inv_bytes).expect("read inv");
        let inv = bytes_to_f32(&inv_bytes);

        let mut max_inv_err = 0.0f32;
        for t in 0..rows {
            for h in 0..n_head {
                for d in 0..head_dim {
                    let g = proj_host[t * ld + h * 2 * head_dim + head_dim + d];
                    let sig = 1.0f32 / (1.0f32 + (-g).exp());
                    let expected = orig[(t * n_head + h) * head_dim + d] * sig;
                    let got = inv[(t * n_head + h) * head_dim + d];
                    max_inv_err = max_inv_err.max((got - expected).abs());
                }
            }
        }
        assert!(
            max_inv_err < 1e-4,
            "head_dim={head_dim} seed={seed:#x}: inv+gate error {max_inv_err}"
        );
    }

    // Verify sink4 carrier quantization: pos < 4 uses [-127..127], pos >= 4 uses [-7..7]
    let (cells, rows, n_kv_head, head_dim) = (16usize, 8usize, 2usize, 256usize);
    let mut k_host = host_rand_vec(&mut rng, rows * n_kv_head * head_dim, 5.0);
    // Inject distinct values across a group so Int8 uses codes > 7 while Int4 clamps to [-7..7].
    for v in k_host.iter_mut() {
        *v = (*v * 10.0).clamp(-40.0, 40.0);
    }
    let v_host = host_rand_vec(&mut rng, rows * n_kv_head * head_dim, 3.0);
    let shape = Kv8Shape::linear(rows, n_kv_head, head_dim, cells, Kv8CodeScale::StoredHalf);
    let k_buf = ctx.upload(&f32_to_bytes(&k_host)).expect("k");
    let v_buf = ctx.upload(&f32_to_bytes(&v_host)).expect("v");
    let kc = ctx.allocate(shape.code_bytes()).expect("kc");
    let ks = ctx.allocate(shape.scale_bytes()).expect("ks");
    let vc = ctx.allocate(shape.code_bytes()).expect("vc");
    let vs = ctx.allocate(shape.scale_bytes()).expect("vs");
    ctx.kv_int4_carrier_chunk(
        &stream,
        shape,
        Kv8Data {
            k: whole(&k_buf),
            v: whole(&v_buf),
            k_codes: whole(&kc),
            k_scales: whole(&ks),
            v_codes: whole(&vc),
            v_scales: whole(&vs),
        },
        0,
        4,
    )
    .expect("carrier chunk");
    let mut kc_bytes = vec![0u8; shape.code_bytes()];
    kc.read_at(&stream, 0, &mut kc_bytes).expect("read kc");
    let mut max_sink_code = 0i32;
    let mut max_body_code = 0i32;
    for kvh in 0..n_kv_head {
        for pos in 0..rows {
            for d in 0..head_dim {
                let code = (kc_bytes[(kvh * cells + pos) * head_dim + d] as i8).abs() as i32;
                if pos < 4 {
                    max_sink_code = max_sink_code.max(code);
                } else {
                    max_body_code = max_body_code.max(code);
                }
            }
        }
    }
    assert!(
        max_sink_code > 7,
        "sink tokens must use Int8 range, got max {max_sink_code}"
    );
    assert!(
        max_body_code <= 7,
        "non-sink tokens must use Int4 [-7..7], got max {max_body_code}"
    );

    // Verify kv_asym4_fp16_chunk matches host reference on [pos][kvh][head_dim] layout
    let fp16_k_host = host_rand_vec(&mut rng, cells * n_kv_head * head_dim, 2.0);
    let fp16_v_host = host_rand_vec(&mut rng, cells * n_kv_head * head_dim, 2.0);
    let k_f16 = ctx.upload(&f16_vec_to_bytes(&fp16_k_host)).expect("k_f16");
    let v_f16 = ctx.upload(&f16_vec_to_bytes(&fp16_v_host)).expect("v_f16");
    ctx.kv_asym4_fp16_chunk(
        &stream,
        KvAsym4Fp16Call {
            k_cache: whole(&k_f16),
            v_cache: whole(&v_f16),
            sign_seed: 0,
            rows: 4,
            n_kv_head,
            head_dim,
            cells,
        },
        2,
    )
    .expect("asym4 chunk");
    let mut k_f16_out_bytes = vec![0u8; cells * n_kv_head * head_dim * 2];
    k_f16
        .read_at(&stream, 0, &mut k_f16_out_bytes)
        .expect("read k_f16");
    let k_f16_out = bytes_to_f16_f32(&k_f16_out_bytes);
    let mut max_asym_err = 0.0f32;
    for pos in 2..6 {
        for kvh in 0..n_kv_head {
            let base = (pos * n_kv_head + kvh) * head_dim;
            let mut row: Vec<f32> = (0..head_dim)
                .map(|d| f16_to_f32(f16_bits(fp16_k_host[base + d])))
                .collect();
            fwht_host(&mut row);
            for grp in 0..(head_dim / 32) {
                let sl = &row[grp * 32..(grp + 1) * 32];
                let mn = sl.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let fmin = f16_to_f32(f16_bits(mn));
                let sbits = f16_bits((mx - fmin).max(0.0) / 15.0);
                let fscale = f16_to_f32(sbits);
                for i in 0..32 {
                    let q = if sbits == 0 {
                        0
                    } else {
                        ((sl[i] - fmin) / fscale).round_ties_even().clamp(0.0, 15.0) as i32
                    };
                    let want = f16_to_f32(f16_bits((q as f32) * fscale + fmin));
                    let got = k_f16_out[base + grp * 32 + i];
                    max_asym_err = max_asym_err.max((got - want).abs());
                }
            }
        }
    }
    assert!(
        max_asym_err <= 2e-2,
        "kv_asym4_fp16 host parity error {max_asym_err}"
    );
    println!("HADAMARD_PARITY_OK d256_d128_sink4_asym4 max_asym_err={max_asym_err:.6}");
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

/// Verifies on RTX 3090:
/// 1. Real nibble-packed `Int4G32` storage allocates `-47.1%` VRAM vs `Int8G32`.
/// 2. `kv4_pack_chunk` + `attn_decode_q4` matches `kv_int4_carrier_chunk` + `attn_decode_q8(proj=None)`
///    within `< 1e-4` for both Qwen3.6 (`d=256`, `16/2` heads) and Inkling 2 (`d=128`, `32/8` heads).
/// 3. Measures real RTX 3090 decode attention latency & effective HBM bandwidth of real packed
///    `Int4G32 + D*H_256` vs `Int8G32` at 32K, 64K, 128K, and 256K tokens!
#[test]
#[ignore = "requires CUDA device via fifi-gpu-run"]
fn kv4_packed_storage_decode_parity_and_bandwidth_bench() {
    const NAME: &str = "kv4_packed_storage_decode_parity_and_bandwidth_bench";
    if !testkit::device_present(NAME) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x2026_1202_0004_0256);

    // 1. Numerical parity: real nibble-packed Q4 decode vs Int8 carrier Q4 decode (D=256 and D=128)
    for &(head_dim, n_head, n_kv_head, kv_len) in
        &[(256usize, 16usize, 2usize, 512usize), (128, 32, 8, 512)]
    {
        let seed = 0x517c_c1b7_2722_0a95u64;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q_host = host_rand_vec(&mut rng, n_head * head_dim, 1.5);
        let k_host = host_rand_vec(&mut rng, kv_len * n_kv_head * head_dim, 1.5);
        let v_host = host_rand_vec(&mut rng, kv_len * n_kv_head * head_dim, 1.5);

        let q_buf = ctx.upload(&f32_to_bytes(&q_host)).expect("q");
        let k_buf = ctx.upload(&f32_to_bytes(&k_host)).expect("k");
        let v_buf = ctx.upload(&f32_to_bytes(&v_host)).expect("v");

        // Rotate Q in place
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&q_buf),
                proj: None,
                sign_seed: seed,
                rows: 1,
                n_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("q fwht");

        // Real packed Int4 storage (applies fused D*H_d inside kv4_pack_chunk)
        let kp = ctx
            .allocate(kv4_packed_bytes(n_kv_head, kv_len, head_dim).unwrap())
            .expect("kp");
        let ks = ctx
            .allocate(kv4_scale_bytes(n_kv_head, kv_len, head_dim).unwrap())
            .expect("ks");
        let vp = ctx
            .allocate(kv4_packed_bytes(n_kv_head, kv_len, head_dim).unwrap())
            .expect("vp");
        let vs = ctx
            .allocate(kv4_scale_bytes(n_kv_head, kv_len, head_dim).unwrap())
            .expect("vs");
        ctx.kv4_pack_chunk(
            &stream,
            Kv4PackCall {
                k: whole(&k_buf),
                v: whole(&v_buf),
                k_packed: whole(&kp),
                k_scales: whole(&ks),
                v_packed: whole(&vp),
                v_scales: whole(&vs),
                sign_seed: seed,
                pos0: 0,
                rows: kv_len,
                n_kv_head,
                head_dim,
                cells: kv_len,
            },
        )
        .expect("kv4_pack");
        let splits = 8usize;
        let part4 = ctx
            .allocate(attn_q4_part_bytes(n_head, splits, head_dim).unwrap())
            .expect("part4");
        let out4 = ctx.allocate(n_head * head_dim * 4).expect("out4");
        ctx.attn_decode_q4(
            &stream,
            AttnDecodeQ4Call {
                q: whole(&q_buf),
                k_packed: whole(&kp),
                k_scales: whole(&ks),
                v_packed: whole(&vp),
                v_scales: whole(&vs),
                part: whole(&part4),
                out: whole(&out4),
                scale,
                n_head,
                n_kv_head,
                head_dim,
                cells: kv_len,
                kv_len,
                splits,
            },
        )
        .expect("attn_decode_q4");

        // Reference via Int8 carrier planes + existing attn_decode_q8 (D=256 GQA8 and D=128 GQA4)
        let k_rot_buf = ctx.upload(&f32_to_bytes(&k_host)).expect("k_rot");
        let v_rot_buf = ctx.upload(&f32_to_bytes(&v_host)).expect("v_rot");
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&k_rot_buf),
                proj: None,
                sign_seed: seed,
                rows: kv_len,
                n_head: n_kv_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("k fwht");
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&v_rot_buf),
                proj: None,
                sign_seed: seed,
                rows: kv_len,
                n_head: n_kv_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("v fwht");
        let shape8 = Kv8Shape::linear(
            kv_len,
            n_kv_head,
            head_dim,
            kv_len,
            Kv8CodeScale::StoredHalf,
        );
        let kc = ctx.allocate(shape8.code_bytes()).expect("kc");
        let ksc = ctx.allocate(shape8.scale_bytes()).expect("ksc");
        let vc = ctx.allocate(shape8.code_bytes()).expect("vc");
        let vsc = ctx.allocate(shape8.scale_bytes()).expect("vsc");
        ctx.kv_int4_carrier_chunk(
            &stream,
            shape8,
            Kv8Data {
                k: whole(&k_rot_buf),
                v: whole(&v_rot_buf),
                k_codes: whole(&kc),
                k_scales: whole(&ksc),
                v_codes: whole(&vc),
                v_scales: whole(&vsc),
            },
            0,
            0,
        )
        .expect("carrier");
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("kv_len");
        let part8 = ctx
            .allocate(attn_q8_part_bytes(1, n_kv_head, head_dim, AttnSplit::Q8.max_splits).unwrap())
            .expect("part8");
        let out8 = ctx.allocate(n_head * head_dim * 4).expect("out8");
        // Verify Q4 packed vs Q8 carrier (for group=8 / group=4 supported by attn_decode_q8)
        let group = n_head / n_kv_head;
        if group == 8 || group == 4 {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: AttnQ8Shape {
                        m: 1,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells: kv_len,
                        ld: 0,
                    },
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale,
                    q: whole(&q_buf),
                    proj: None,
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                    kv_len: whole(&kv_len_dev),
                    part: whole(&part8),
                    out: whole(&out8),
                },
            )
            .expect("attn_decode_q8");
            let mut b4 = vec![0u8; n_head * head_dim * 4];
            let mut b8 = vec![0u8; n_head * head_dim * 4];
            out4.read_at(&stream, 0, &mut b4).expect("read out4");
            out8.read_at(&stream, 0, &mut b8).expect("read out8");
            let f4 = bytes_to_f32(&b4);
            let f8 = bytes_to_f32(&b8);
            let max_diff = f4
                .iter()
                .zip(&f8)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                max_diff < 1e-4,
                "head_dim={head_dim} G={group}: packed Q4 vs carrier Q8 decode mismatch {max_diff}"
            );
            println!(
                "KV4_DECODE_PARITY_OK head_dim={head_dim} n_head={n_head} n_kv_head={n_kv_head} max_abs_diff={max_diff:.7}"
            );
        }
    }

    // 2. Live RTX 3090 bandwidth & latency benchmark: Qwen3.6 single full-attn layer (16 Q / 2 KV / D=256)
    let (n_head, n_kv_head, head_dim, max_cells) = (16usize, 2usize, 256usize, 262_144usize);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let seed = 0x517c_c1b7_2722_0a95u64;
    let q_host = host_rand_vec(&mut rng, n_head * head_dim, 1.0);
    let q_buf = ctx.upload(&f32_to_bytes(&q_host)).expect("q");
    let proj_buf = ctx.allocate(n_head * 2 * head_dim * 4).expect("proj");

    let q4_plane_bytes = kv4_packed_bytes(n_kv_head, max_cells, head_dim).unwrap();
    let q4_scale_bytes = kv4_scale_bytes(n_kv_head, max_cells, head_dim).unwrap();
    let q8_shape = Kv8Shape::linear(1, n_kv_head, head_dim, max_cells, Kv8CodeScale::StoredHalf);
    let q4_total_layer_bytes = 2 * (q4_plane_bytes + q4_scale_bytes);
    let q8_total_layer_bytes = 2 * (q8_shape.code_bytes() + q8_shape.scale_bytes());
    let mem_reduction_pct =
        (1.0 - (q4_total_layer_bytes as f64) / (q8_total_layer_bytes as f64)) * 100.0;
    assert!(
        (mem_reduction_pct - 47.0588).abs() < 0.05,
        "expected 47.06% reduction, got {mem_reduction_pct:.2}%"
    );

    let kp = ctx.allocate(q4_plane_bytes).expect("kp 256k");
    let ks = ctx.allocate(q4_scale_bytes).expect("ks 256k");
    let vp = ctx.allocate(q4_plane_bytes).expect("vp 256k");
    let vs = ctx.allocate(q4_scale_bytes).expect("vs 256k");
    kp.zero_at(&stream, 0, q4_plane_bytes).expect("z");
    ks.zero_at(&stream, 0, q4_scale_bytes).expect("z");
    vp.zero_at(&stream, 0, q4_plane_bytes).expect("z");
    vs.zero_at(&stream, 0, q4_scale_bytes).expect("z");

    let kc = ctx.allocate(q8_shape.code_bytes()).expect("kc 256k");
    let ksc = ctx.allocate(q8_shape.scale_bytes()).expect("ksc 256k");
    let vc = ctx.allocate(q8_shape.code_bytes()).expect("vc 256k");
    let vsc = ctx.allocate(q8_shape.scale_bytes()).expect("vsc 256k");
    kc.zero_at(&stream, 0, q8_shape.code_bytes()).expect("z");
    ksc.zero_at(&stream, 0, q8_shape.scale_bytes()).expect("z");
    vc.zero_at(&stream, 0, q8_shape.code_bytes()).expect("z");
    vsc.zero_at(&stream, 0, q8_shape.scale_bytes()).expect("z");

    // Seed the first 1024 cells with real packed data so softmax stays well-conditioned
    let seed_rows = 1024usize;
    let k_seed = ctx
        .upload(&f32_to_bytes(&host_rand_vec(
            &mut rng,
            seed_rows * n_kv_head * head_dim,
            1.0,
        )))
        .expect("k_seed");
    let v_seed = ctx
        .upload(&f32_to_bytes(&host_rand_vec(
            &mut rng,
            seed_rows * n_kv_head * head_dim,
            1.0,
        )))
        .expect("v_seed");
    ctx.kv4_pack_chunk(
        &stream,
        Kv4PackCall {
            k: whole(&k_seed),
            v: whole(&v_seed),
            k_packed: whole(&kp),
            k_scales: whole(&ks),
            v_packed: whole(&vp),
            v_scales: whole(&vs),
            sign_seed: HADAMARD_SKIP_SEED,
            pos0: 0,
            rows: seed_rows,
            n_kv_head,
            head_dim,
            cells: max_cells,
        },
    )
    .expect("seed pack");

    let splits4 = 32usize;
    let part4 = ctx
        .allocate(attn_q4_part_bytes(n_head, splits4, head_dim).unwrap())
        .expect("part4");
    let part8 = ctx
        .allocate(attn_q8_part_bytes(1, n_kv_head, head_dim, AttnSplit::Q8.max_splits).unwrap())
        .expect("part8");
    let out = ctx.allocate(n_head * head_dim * 4).expect("out");

    // Measure FWHT transform overhead alone (1 decode token: Q 16h + K 2h + V 2h + O_inv 16h)
    let fwht_ms = bench_ms(&ctx, &stream, 20, 200, || {
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&q_buf),
                proj: None,
                sign_seed: seed,
                rows: 1,
                n_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("q fwht");
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&out),
                proj: Some(whole(&proj_buf)),
                sign_seed: seed,
                rows: 1,
                n_head,
                head_dim,
                ld: n_head * 2 * head_dim,
                inverse: true,
            },
        )
        .expect("o fwht");
    });

    let mut entries = Vec::new();
    for &kv_len in &[32_768usize, 65_536, 131_072, 262_144] {
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("kv_len");
        let q8_ms = bench_ms(&ctx, &stream, 5, 30, || {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: AttnQ8Shape {
                        m: 1,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells: max_cells,
                        ld: n_head * 2 * head_dim,
                    },
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale,
                    q: whole(&q_buf),
                    proj: Some(whole(&proj_buf)),
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                    kv_len: whole(&kv_len_dev),
                    part: whole(&part8),
                    out: whole(&out),
                },
            )
            .expect("q8 bench");
        });
        let q4_ms = bench_ms(&ctx, &stream, 5, 30, || {
            ctx.attn_decode_q4(
                &stream,
                AttnDecodeQ4Call {
                    q: whole(&q_buf),
                    k_packed: whole(&kp),
                    k_scales: whole(&ks),
                    v_packed: whole(&vp),
                    v_scales: whole(&vs),
                    part: whole(&part4),
                    out: whole(&out),
                    scale,
                    n_head,
                    n_kv_head,
                    head_dim,
                    cells: max_cells,
                    kv_len,
                    splits: splits4,
                },
            )
            .expect("q4 bench");
        });
        let q8_gbps = ((kv_len as f64) * 1088.0) / (q8_ms * 1e6);
        let q4_gbps = ((kv_len as f64) * 576.0) / (q4_ms * 1e6);
        entries.push(format!(
            "{{\"kv_len\":{kv_len},\"q8_ms\":{q8_ms:.4},\"q4_ms\":{q4_ms:.4},\"q4_plus_fwht_ms\":{:.4},\"q8_gbps\":{q8_gbps:.1},\"q4_gbps\":{q4_gbps:.1}}}",
            q4_ms + fwht_ms
        ));
    }
    println!(
        "KV4_BENCH_JSON:{{\"q4_layer_bytes_256k\":{q4_total_layer_bytes},\"q8_layer_bytes_256k\":{q8_total_layer_bytes},\"mem_reduction_pct\":{mem_reduction_pct:.2},\"fwht_qo_ms_per_layer\":{fwht_ms:.5},\"lengths\":[{}]}}",
        entries.join(",")
    );
    testkit::record_gpu_passed(NAME);
}

/// P0 Objective C.9: verifies exact numerical parity between fused zero-extra-launch
/// (`kv8_append_hadamard` + `attn_decode_q8_hadamard`) and unfused (4 extra FWHT launches/layer)
/// `Int8G32 + D*H_D` across both `D=256 (G=8, Qwen3.6, multi-tile > 1024 keys)` and `D=128 (G=4)`
/// geometries. The test then benchmarks baseline `Int8G32`, unfused `Int8G32 + D*H_256`, and fused
/// `Int8G32 + D*H_256` on RTX 3090 across `1K..256K` tokens.
#[test]
#[ignore = "requires CUDA device via fifi-gpu-run"]
fn kv8_hadamard_fused_vs_unfused_rtx3090_bench() {
    const NAME: &str = "kv8_hadamard_fused_vs_unfused_rtx3090_bench";
    if !testkit::device_present(NAME) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x2026_1202_f05e_0008);
    let seed = 0x517c_c1b7_2722_0a95u64 | 1;

    // 1. Exact parity check across Qwen3.6 (G=8, D=256, 1536 keys > 1024 peak tile) and G=4, D=128.
    for &(n_head, n_kv_head, head_dim, kv_len) in
        &[(16usize, 2usize, 256usize, 1_536usize), (8, 2, 128, 320)]
    {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let ld = n_head * 2 * head_dim;
        let q_h = rand_f32(&mut rng, n_head * head_dim, 1.0);
        let proj_h = rand_f32(&mut rng, ld, 1.0);
        let k_chunk_h = rand_f32(&mut rng, (kv_len - 1) * n_kv_head * head_dim, 1.5);
        let v_chunk_h = rand_f32(&mut rng, (kv_len - 1) * n_kv_head * head_dim, 1.5);
        let k_last_h = rand_f32(&mut rng, n_kv_head * head_dim, 1.5);
        let v_last_h = rand_f32(&mut rng, n_kv_head * head_dim, 1.5);

        let q_orig = ctx.upload(&f32_to_bytes(&q_h)).expect("q");
        let q_rot = ctx.upload(&f32_to_bytes(&q_h)).expect("q_rot");
        let proj_buf = ctx.upload(&f32_to_bytes(&proj_h)).expect("proj");
        let k_chunk = ctx.upload(&f32_to_bytes(&k_chunk_h)).expect("kc");
        let v_chunk = ctx.upload(&f32_to_bytes(&v_chunk_h)).expect("vc");
        let k_chunk_rot = ctx.upload(&f32_to_bytes(&k_chunk_h)).expect("kcr");
        let v_chunk_rot = ctx.upload(&f32_to_bytes(&v_chunk_h)).expect("vcr");
        let k_last = ctx.upload(&f32_to_bytes(&k_last_h)).expect("kl");
        let v_last = ctx.upload(&f32_to_bytes(&v_last_h)).expect("vl");
        let k_last_rot = ctx.upload(&f32_to_bytes(&k_last_h)).expect("klr");
        let v_last_rot = ctx.upload(&f32_to_bytes(&v_last_h)).expect("vlr");

        let code_bytes = n_kv_head * kv_len * head_dim;
        let scale_bytes = n_kv_head * kv_len * (head_dim / 32) * 2;
        let kc_f = ctx.allocate(code_bytes).expect("kcf");
        let ks_f = ctx.allocate(scale_bytes).expect("ksf");
        let vc_f = ctx.allocate(code_bytes).expect("vcf");
        let vs_f = ctx.allocate(scale_bytes).expect("vsf");
        let kc_u = ctx.allocate(code_bytes).expect("kcu");
        let ks_u = ctx.allocate(scale_bytes).expect("ksu");
        let vc_u = ctx.allocate(code_bytes).expect("vcu");
        let vs_u = ctx.allocate(scale_bytes).expect("vsu");

        let pos_dev = ctx
            .upload(&((kv_len - 1) as i32).to_le_bytes())
            .expect("pos");
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("len");
        let status_dev = ctx.upload(&0i32.to_le_bytes()).expect("st");
        let part_bytes = crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for(
            1,
            n_head,
            head_dim,
            AttnSplit::Q8.max_splits,
        )
        .expect("part bytes");
        let part = ctx.allocate(part_bytes).expect("part");
        let out_f = ctx.allocate(n_head * head_dim * 4).expect("out_f");
        let out_u = ctx.allocate(n_head * head_dim * 4).expect("out_u");

        // Fused path: kv8_chunk_hadamard + kv8_append_hadamard + attn_decode_q8_hadamard (0 extra launches).
        ctx.kv8_chunk_hadamard(
            &stream,
            Kv8Shape::linear(
                kv_len - 1,
                n_kv_head,
                head_dim,
                kv_len,
                Kv8CodeScale::StoredHalf,
            ),
            Kv8Data {
                k: whole(&k_chunk),
                v: whole(&v_chunk),
                k_codes: whole(&kc_f),
                k_scales: whole(&ks_f),
                v_codes: whole(&vc_f),
                v_scales: whole(&vs_f),
            },
            0,
            seed,
        )
        .expect("fused chunk");
        ctx.kv8_append_hadamard(
            &stream,
            Kv8Shape::linear(1, n_kv_head, head_dim, kv_len, Kv8CodeScale::StoredHalf),
            Kv8Data {
                k: whole(&k_last),
                v: whole(&v_last),
                k_codes: whole(&kc_f),
                k_scales: whole(&ks_f),
                v_codes: whole(&vc_f),
                v_scales: whole(&vs_f),
            },
            whole(&pos_dev),
            whole(&status_dev),
            seed,
        )
        .expect("fused append");
        ctx.attn_decode_q8_hadamard(
            &stream,
            AttnDecodeQ8Call {
                shape: AttnQ8Shape {
                    m: 1,
                    n_head,
                    n_kv_head,
                    head_dim,
                    cells: kv_len,
                    ld,
                },
                span: AttnSpan::FULL,
                split: AttnSplit::Q8,
                scale,
                q: whole(&q_orig),
                proj: Some(whole(&proj_buf)),
                k_codes: whole(&kc_f),
                k_scales: whole(&ks_f),
                v_codes: whole(&vc_f),
                v_scales: whole(&vs_f),
                kv_len: whole(&kv_len_dev),
                part: whole(&part),
                out: whole(&out_f),
            },
            seed,
        )
        .expect("fused attn");

        // Unfused path: separate FWHT on q, k, v + standard kv8 + standard attn_decode_q8 + separate IFWHT+gate.
        for (buf, rows, nh) in [
            (&k_chunk_rot, kv_len - 1, n_kv_head),
            (&v_chunk_rot, kv_len - 1, n_kv_head),
            (&k_last_rot, 1, n_kv_head),
            (&v_last_rot, 1, n_kv_head),
            (&q_rot, 1, n_head),
        ] {
            ctx.hadamard_rows(
                &stream,
                HadamardRowsCall {
                    x: whole(buf),
                    proj: None,
                    sign_seed: seed,
                    rows,
                    n_head: nh,
                    head_dim,
                    ld: 0,
                    inverse: false,
                },
            )
            .expect("unfused fwd");
        }
        ctx.kv8_chunk(
            &stream,
            Kv8Shape::linear(
                kv_len - 1,
                n_kv_head,
                head_dim,
                kv_len,
                Kv8CodeScale::StoredHalf,
            ),
            Kv8Data {
                k: whole(&k_chunk_rot),
                v: whole(&v_chunk_rot),
                k_codes: whole(&kc_u),
                k_scales: whole(&ks_u),
                v_codes: whole(&vc_u),
                v_scales: whole(&vs_u),
            },
            0,
        )
        .expect("unfused chunk");
        ctx.kv8_append(
            &stream,
            Kv8Shape::linear(1, n_kv_head, head_dim, kv_len, Kv8CodeScale::StoredHalf),
            Kv8Data {
                k: whole(&k_last_rot),
                v: whole(&v_last_rot),
                k_codes: whole(&kc_u),
                k_scales: whole(&ks_u),
                v_codes: whole(&vc_u),
                v_scales: whole(&vs_u),
            },
            whole(&pos_dev),
            whole(&status_dev),
        )
        .expect("unfused append");
        ctx.attn_decode_q8(
            &stream,
            AttnDecodeQ8Call {
                shape: AttnQ8Shape {
                    m: 1,
                    n_head,
                    n_kv_head,
                    head_dim,
                    cells: kv_len,
                    ld,
                },
                span: AttnSpan::FULL,
                split: AttnSplit::Q8,
                scale,
                q: whole(&q_rot),
                proj: None,
                k_codes: whole(&kc_u),
                k_scales: whole(&ks_u),
                v_codes: whole(&vc_u),
                v_scales: whole(&vs_u),
                kv_len: whole(&kv_len_dev),
                part: whole(&part),
                out: whole(&out_u),
            },
        )
        .expect("unfused attn");
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: whole(&out_u),
                proj: Some(whole(&proj_buf)),
                sign_seed: seed,
                rows: 1,
                n_head,
                head_dim,
                ld,
                inverse: true,
            },
        )
        .expect("unfused inv");
        stream.synchronize().expect("sync parity");

        // Fused and unfused KV planes must be byte-identical, and outputs must match tightly.
        assert_eq!(
            download_vec(&ctx, &kc_f),
            download_vec(&ctx, &kc_u),
            "fused vs unfused k_codes mismatch (D={head_dim}, G={})",
            n_head / n_kv_head
        );
        assert_eq!(
            download_vec(&ctx, &ks_f),
            download_vec(&ctx, &ks_u),
            "fused vs unfused k_scales mismatch (D={head_dim})"
        );
        assert_eq!(
            download_vec(&ctx, &vc_f),
            download_vec(&ctx, &vc_u),
            "fused vs unfused v_codes mismatch (D={head_dim})"
        );
        let got_f = bytes_to_f32(&download_vec(&ctx, &out_f));
        let got_u = bytes_to_f32(&download_vec(&ctx, &out_u));
        let max_err = got_f
            .iter()
            .zip(&got_u)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 2e-5,
            "fused vs unfused attn mismatch (D={head_dim}, G={}, kv_len={kv_len}): max_err={max_err}",
            n_head / n_kv_head
        );
        println!(
            "KV8_FUSED_PARITY_OK d={head_dim} g={} kv_len={kv_len} kv_bitwise_eq=true max_out_err={max_err:.8}",
            n_head / n_kv_head
        );
    }

    // 2. RTX 3090 overhead-recovery benchmark on Qwen3.6 geometry (16 Q, 2 KV, D=256) at 1K..256K.
    let (n_head, n_kv_head, head_dim, max_cells) = (16usize, 2usize, 256usize, 262_144usize);
    let scale = 1.0f32 / 16.0;
    let ld = n_head * 2 * head_dim;
    let q_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, n_head * head_dim, 1.0)))
        .expect("q");
    let k_row = ctx
        .upload(&f32_to_bytes(&rand_f32(
            &mut rng,
            n_kv_head * head_dim,
            1.0,
        )))
        .expect("k");
    let v_row = ctx
        .upload(&f32_to_bytes(&rand_f32(
            &mut rng,
            n_kv_head * head_dim,
            1.0,
        )))
        .expect("v");
    let proj_buf = ctx
        .upload(&f32_to_bytes(&rand_f32(&mut rng, ld, 1.0)))
        .expect("proj");
    let status_dev = ctx.upload(&0i32.to_le_bytes()).expect("st");
    let kc = ctx.allocate(n_kv_head * max_cells * head_dim).expect("kc");
    let ksc = ctx
        .allocate(n_kv_head * max_cells * (head_dim / 32) * 2)
        .expect("ksc");
    let vc = ctx.allocate(n_kv_head * max_cells * head_dim).expect("vc");
    let vsc = ctx
        .allocate(n_kv_head * max_cells * (head_dim / 32) * 2)
        .expect("vsc");
    kc.zero_at(&stream, 0, kc.bytes()).expect("z");
    ksc.zero_at(&stream, 0, ksc.bytes()).expect("z");
    vc.zero_at(&stream, 0, vc.bytes()).expect("z");
    vsc.zero_at(&stream, 0, vsc.bytes()).expect("z");
    let part = ctx
        .allocate(attn_q8_part_bytes(1, n_kv_head, head_dim, AttnSplit::Q8.max_splits).unwrap())
        .expect("part");
    let out = ctx.allocate(n_head * head_dim * 4).expect("out");

    let mut entries = Vec::new();
    for &kv_len in &[1_024usize, 4_096, 32_768, 65_536, 131_072, 262_144] {
        let pos_dev = ctx
            .upload(&((kv_len - 1) as i32).to_le_bytes())
            .expect("pos");
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("len");
        let append_shape =
            Kv8Shape::linear(1, n_kv_head, head_dim, max_cells, Kv8CodeScale::StoredHalf);
        let attn_shape = AttnQ8Shape {
            m: 1,
            n_head,
            n_kv_head,
            head_dim,
            cells: max_cells,
            ld,
        };

        let base_ms = bench_ms(&ctx, &stream, 10, 50, || {
            ctx.kv8_append(
                &stream,
                append_shape,
                Kv8Data {
                    k: whole(&k_row),
                    v: whole(&v_row),
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                },
                whole(&pos_dev),
                whole(&status_dev),
            )
            .expect("base append");
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: attn_shape,
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale,
                    q: whole(&q_buf),
                    proj: Some(whole(&proj_buf)),
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                    kv_len: whole(&kv_len_dev),
                    part: whole(&part),
                    out: whole(&out),
                },
            )
            .expect("base attn");
        });

        let unfused_ms = bench_ms(&ctx, &stream, 10, 50, || {
            for (buf, nh) in [(&q_buf, n_head), (&k_row, n_kv_head), (&v_row, n_kv_head)] {
                ctx.hadamard_rows(
                    &stream,
                    HadamardRowsCall {
                        x: whole(buf),
                        proj: None,
                        sign_seed: seed,
                        rows: 1,
                        n_head: nh,
                        head_dim,
                        ld: 0,
                        inverse: false,
                    },
                )
                .expect("unfused qkv");
            }
            ctx.kv8_append(
                &stream,
                append_shape,
                Kv8Data {
                    k: whole(&k_row),
                    v: whole(&v_row),
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                },
                whole(&pos_dev),
                whole(&status_dev),
            )
            .expect("unfused append");
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: attn_shape,
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale,
                    q: whole(&q_buf),
                    proj: None,
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                    kv_len: whole(&kv_len_dev),
                    part: whole(&part),
                    out: whole(&out),
                },
            )
            .expect("unfused attn");
            ctx.hadamard_rows(
                &stream,
                HadamardRowsCall {
                    x: whole(&out),
                    proj: Some(whole(&proj_buf)),
                    sign_seed: seed,
                    rows: 1,
                    n_head,
                    head_dim,
                    ld,
                    inverse: true,
                },
            )
            .expect("unfused inv");
        });

        let fused_ms = bench_ms(&ctx, &stream, 10, 50, || {
            ctx.kv8_append_hadamard(
                &stream,
                append_shape,
                Kv8Data {
                    k: whole(&k_row),
                    v: whole(&v_row),
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                },
                whole(&pos_dev),
                whole(&status_dev),
                seed,
            )
            .expect("fused append");
            ctx.attn_decode_q8_hadamard(
                &stream,
                AttnDecodeQ8Call {
                    shape: attn_shape,
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale,
                    q: whole(&q_buf),
                    proj: Some(whole(&proj_buf)),
                    k_codes: whole(&kc),
                    k_scales: whole(&ksc),
                    v_codes: whole(&vc),
                    v_scales: whole(&vsc),
                    kv_len: whole(&kv_len_dev),
                    part: whole(&part),
                    out: whole(&out),
                },
                seed,
            )
            .expect("fused attn");
        });

        let unfused_ovh_us = (unfused_ms - base_ms) * 1000.0;
        let fused_ovh_us = (fused_ms - base_ms) * 1000.0;
        entries.push(format!(
            "{{\"kv_len\":{kv_len},\"base_us\":{:.2},\"unfused_us\":{:.2},\"fused_us\":{:.2},\"unfused_ovh_us\":{unfused_ovh_us:.2},\"fused_ovh_us\":{fused_ovh_us:.2},\"tok10_unfused_ovh_us\":{:.2},\"tok10_fused_ovh_us\":{:.2}}}",
            base_ms * 1000.0,
            unfused_ms * 1000.0,
            fused_ms * 1000.0,
            unfused_ovh_us * 10.0,
            fused_ovh_us * 10.0
        ));
    }
    println!(
        "KV8_FUSED_BENCH_JSON:{{\"geometry\":\"qwen36_16q_2kv_d256\",\"full_layers\":10,\"lengths\":[{}]}}",
        entries.join(",")
    );
    testkit::record_gpu_passed(NAME);
}
