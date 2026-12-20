//! Device parity, refusal, and throughput tests for `derived_k2v1_attn`.

use std::sync::Arc;
use std::time::Instant;

use super::{DerivedK2v1Data, DerivedK2v1GqaShape, DerivedK2v1Shape};
use crate::family::mem::quota::Quota;
use crate::family::step::derived_attention::Bias;
use crate::family::step::derived_attention::Query;
use crate::family::step::derived_attention::fast_linear::{
    linear_page_partial, linear_page_partial_raw,
};
use crate::family::step::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};
use crate::kernels::cuda::testkit;
use crate::kernels::cuda::{CudaContext, DeviceBuffer};

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i8s(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn read_f32s(
    buf: &DeviceBuffer,
    stream: &crate::kernels::cuda::DeviceStream,
    n: usize,
) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.read_at(stream, 0, &mut raw).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_u32(buf: &DeviceBuffer, stream: &crate::kernels::cuda::DeviceStream) -> u32 {
    let mut raw = [0u8; 4];
    buf.read_at(stream, 0, &mut raw).expect("read u32");
    u32::from_le_bytes(raw)
}

fn synth(count: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..count)
        .map(|_| {
            let mut sum = 0.0;
            for _ in 0..3 {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                sum += (s >> 8) as f32 / 16_777_216.0;
            }
            sum - 1.5
        })
        .collect()
}

fn mixed_metric(n: usize, seed: u32) -> Vec<f64> {
    let a = synth(n * n, seed);
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let s: f32 = (0..n).map(|k| a[k * n + i] * a[k * n + j]).sum();
            m[i * n + j] = f64::from(s) / n as f64 + if i == j { 0.5 } else { 0.0 };
        }
    }
    m
}

fn merge_splits(ms: &[f32], ls: &[f32], vs: &[f32], hd: usize, sink: f64) -> Vec<f64> {
    let mb = ms.iter().copied().map(f64::from).fold(sink, f64::max);
    let mut l_tot = (sink - mb).exp();
    let mut acc = vec![0.0f64; hd];
    for (s, (&m, &l)) in ms.iter().zip(ls).enumerate() {
        if m == f32::NEG_INFINITY || l <= 0.0 {
            continue;
        }
        let sc = (f64::from(m) - mb).exp();
        l_tot += f64::from(l) * sc;
        for i in 0..hd {
            acc[i] += f64::from(vs[s * hd + i]) * sc;
        }
    }
    acc.into_iter().map(|v| v / l_tot).collect()
}

#[test]
fn derived_k2v1_attn_matches_fast_linear_oracle_and_refuses_bad_shapes() {
    if !testkit::device_present("derived_k2v1_attn parity") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    for (hd, rows, splits, seed) in [
        (128usize, 256usize, 8usize, 0x11u32),
        (256, 256, 16, 0x22),
        (256, 256, 256, 0x29),
    ] {
        let tenant = [5u8; 32];
        let k_data = synth(rows * hd, seed);
        let v_data = synth(rows * hd, seed ^ 0x44);
        let mk = mixed_metric(hd, seed ^ 0x88);
        let mv = mixed_metric(hd, seed ^ 0xcc);
        let mut store = DerivedStore::new(
            Arc::new(Quota::new(0, 256 << 20)),
            tenant,
            CodecConfig {
                chunk_rows: rows,
                ..CodecConfig::k2v1()
            },
        );
        let k_id = store
            .fit(
                PageKey {
                    tenant,
                    slot: 0,
                    visit: 0,
                    kv_head: 0,
                    plane: Plane::Key,
                    first_row: 0,
                    rows,
                },
                PlaneView {
                    floats: &k_data,
                    stride: hd,
                    row_width: hd,
                },
                rows,
                &mk,
            )
            .expect("fit k");
        let v_id = store
            .fit(
                PageKey {
                    tenant,
                    slot: 0,
                    visit: 0,
                    kv_head: 0,
                    plane: Plane::Value,
                    first_row: 0,
                    rows,
                },
                PlaneView {
                    floats: &v_data,
                    stride: hd,
                    row_width: hd,
                },
                rows,
                &mv,
            )
            .expect("fit v");
        let kp = store.get(&k_id).unwrap();
        let vp = store.get(&v_id).unwrap();
        let (k_inv8, k_aux) = kp.table_words();
        let (v_inv8, v_aux) = vp.table_words();
        let q_vec = synth(hd, seed ^ 0xf1);
        let scale = 1.0 / (hd as f32).sqrt();

        let q_dev = ctx.upload(&f32s(&q_vec)).expect("q");
        let kp_dev = ctx.upload(&u32s(kp.packed_rows())).expect("kp");
        let ki_dev = ctx.upload(&i8s(k_inv8)).expect("ki");
        let ka_dev = ctx.upload(&f32s(k_aux)).expect("ka");
        let vp_dev = ctx.upload(&u32s(vp.packed_rows())).expect("vp");
        let vi_dev = ctx.upload(&i8s(v_inv8)).expect("vi");
        let va_dev = ctx.upload(&f32s(v_aux)).expect("va");
        let om_dev = ctx.allocate(splits * 4).expect("om");
        let ol_dev = ctx.allocate(splits * 4).expect("ol");
        let ov_dev = ctx.allocate(splits * hd * 4).expect("ov");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");

        ctx.derived_k2v1_attn(
            &stream,
            DerivedK2v1Shape {
                head_dim: hd,
                rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                scale,
            },
            DerivedK2v1Data {
                q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
                k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
                out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
                out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
                status: st_dev.range(0, 4).expect("str"),
            },
        )
        .expect("launch");
        assert_eq!(read_u32(&st_dev, &stream), 0);
        let ms = read_f32s(&om_dev, &stream, splits);
        let ls = read_f32s(&ol_dev, &stream, splits);
        let vs = read_f32s(&ov_dev, &stream, splits * hd);
        let sink = 0.25f64;
        let got = merge_splits(&ms, &ls, &vs, hd, sink);

        let want = linear_page_partial(
            kp,
            vp,
            &Query {
                vector: &q_vec,
                scale: f64::from(scale),
                bias: Bias {
                    table: &[],
                    extent: 0,
                    relative: &[],
                },
                position: rows as u64,
            },
            &[],
        )
        .expect("oracle")
        .finish(sink)
        .expect("finish");

        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-4,
            "hd={hd}: CUDA derived_k2v1_attn drifted from fast_linear oracle: max_diff={max_diff}"
        );

        // Bad shape (n_splits > rows) must be rejected before launch.
        assert!(
            ctx.derived_k2v1_attn(
                &stream,
                DerivedK2v1Shape {
                    head_dim: hd,
                    rows: 4,
                    k_row_words: kp.row_words(),
                    v_row_words: vp.row_words(),
                    n_splits: 8,
                    scale,
                },
                DerivedK2v1Data {
                    q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                    k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
                    k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                    k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                    v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                    v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                    v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                    out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
                    out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
                    out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
                    status: st_dev.range(0, 4).expect("str"),
                },
            )
            .is_err()
        );

        // Unaligned k_inv8 offset (char4 loads require 4-byte alignment) must be rejected.
        let mut ki_pad = vec![0u8; 1];
        ki_pad.extend_from_slice(&i8s(k_inv8));
        let ki_unaligned = ctx.upload(&ki_pad).expect("ki_unaligned");
        assert!(matches!(
            ctx.derived_k2v1_attn(
                &stream,
                DerivedK2v1Shape {
                    head_dim: hd,
                    rows,
                    k_row_words: kp.row_words(),
                    v_row_words: vp.row_words(),
                    n_splits: splits,
                    scale,
                },
                DerivedK2v1Data {
                    q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                    k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
                    k_inv8: ki_unaligned.range(1, ki_dev.bytes()).expect("kiu"),
                    k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                    v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                    v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                    v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                    out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
                    out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
                    out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
                    status: st_dev.range(0, 4).expect("str"),
                },
            ),
            Err(crate::EngError::BadRequest(_))
        ));

        // Non-finite query must OR mask 4 into status.
        let mut q_nan = q_vec.clone();
        q_nan[0] = f32::NAN;
        let qn_dev = ctx.upload(&f32s(&q_nan)).expect("qn");
        ctx.derived_k2v1_attn(
            &stream,
            DerivedK2v1Shape {
                head_dim: hd,
                rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                scale,
            },
            DerivedK2v1Data {
                q: qn_dev.range(0, qn_dev.bytes()).expect("qnr"),
                k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
                k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
                out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
                out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
                status: st_dev.range(0, 4).expect("str"),
            },
        )
        .expect("nan launch");
        assert_eq!(read_u32(&st_dev, &stream), 4);
    }
}

#[test]
fn derived_k2v1_attn_handles_empty_splits_word_crossings_and_bad_aux() {
    if !testkit::device_present("derived_k2v1_attn edge cases") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    // hd=32, rows=5, n_splits=4 -> rows_per_split=2 -> split 3 is empty [5,5).
    // Mixed non-uniform bit widths force both read_code word crossings (s + bits > 32)
    // and trailing zero-bit components.
    let (hd, rows, splits) = (32usize, 5usize, 4usize);
    let mut k_bits = [0u8; 32];
    let mut v_bits = [0u8; 32];
    let k_active = [6u8, 5, 6, 5, 6, 5, 6, 5, 3, 2]; // sum=49 -> 2 words; c=5 crosses bit 32
    let v_active = [5u8, 6, 5, 6, 5, 6, 3]; // sum=36 -> 2 words + 1 gain word; c=5 crosses bit 32
    k_bits[..k_active.len()].copy_from_slice(&k_active);
    v_bits[..v_active.len()].copy_from_slice(&v_active);
    let k_row_words = 2usize;
    let v_row_words = 3usize;
    let mut k_packed = vec![0u32; rows * k_row_words];
    let mut v_packed = vec![0u32; rows * v_row_words];
    let gains = [0.5f32, 1.0, 1.5, 0.75, 1.25];
    let pack = |dst: &mut [u32], bits: &[u8], seed: u32| {
        let mut s = seed | 1;
        let mut off = 0usize;
        for &b in bits {
            if b == 0 {
                continue;
            }
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = (s >> 16) & ((1u32 << b) - 1);
            let w = off >> 5;
            let sh = off & 31;
            dst[w] |= u << sh;
            if sh + usize::from(b) > 32 {
                dst[w + 1] |= u >> (32 - sh);
            }
            off += usize::from(b);
        }
    };
    for r in 0..rows {
        pack(
            &mut k_packed[r * k_row_words..(r + 1) * k_row_words],
            &k_bits,
            0x100 + r as u32,
        );
        let vr = &mut v_packed[r * v_row_words..(r + 1) * v_row_words];
        pack(&mut vr[..v_row_words - 1], &v_bits, 0x200 + r as u32);
        vr[v_row_words - 1] = u32::from(half::f16::from_f32(gains[r]).to_bits());
    }
    let k_inv8: Vec<i8> = (0..hd * hd).map(|i| ((i * 7 + 3) % 19) as i8 - 9).collect();
    let v_inv8: Vec<i8> = (0..hd * hd).map(|i| ((i * 5 + 1) % 17) as i8 - 8).collect();
    let mut k_aux = vec![0.0f32; 3 * hd];
    let mut v_aux = vec![0.0f32; 3 * hd];
    for c in 0..hd {
        k_aux[c] = 0.015;
        k_aux[hd + c] = (c as f32 - 16.0) * 0.01;
        k_aux[2 * hd + c] = f32::from(k_bits[c]);
        v_aux[c] = 0.02;
        v_aux[hd + c] = (c as f32 - 12.0) * 0.01;
        v_aux[2 * hd + c] = f32::from(v_bits[c]);
    }
    let q_vec = synth(hd, 0x99);
    let scale = 1.0 / (hd as f32).sqrt();

    let q_dev = ctx.upload(&f32s(&q_vec)).expect("q");
    let kp_dev = ctx.upload(&u32s(&k_packed)).expect("kp");
    let ki_dev = ctx.upload(&i8s(&k_inv8)).expect("ki");
    let ka_dev = ctx.upload(&f32s(&k_aux)).expect("ka");
    let vp_dev = ctx.upload(&u32s(&v_packed)).expect("vp");
    let vi_dev = ctx.upload(&i8s(&v_inv8)).expect("vi");
    let va_dev = ctx.upload(&f32s(&v_aux)).expect("va");
    let om_dev = ctx.allocate(splits * 4).expect("om");
    let ol_dev = ctx.allocate(splits * 4).expect("ol");
    let ov_dev = ctx.allocate(splits * hd * 4).expect("ov");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let shape = DerivedK2v1Shape {
        head_dim: hd,
        rows,
        k_row_words,
        v_row_words,
        n_splits: splits,
        scale,
    };
    ctx.derived_k2v1_attn(
        &stream,
        shape,
        DerivedK2v1Data {
            q: q_dev.range(0, q_dev.bytes()).expect("qr"),
            k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
            k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
            k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
            v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
            v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
            v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
            out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
            out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
            out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
            status: st_dev.range(0, 4).expect("str"),
        },
    )
    .expect("edge launch");
    assert_eq!(read_u32(&st_dev, &stream), 0);
    let ms = read_f32s(&om_dev, &stream, splits);
    let ls = read_f32s(&ol_dev, &stream, splits);
    let vs = read_f32s(&ov_dev, &stream, splits * hd);
    assert_eq!(ms[3], f32::NEG_INFINITY, "split 3 must be empty");
    assert_eq!(ls[3], 0.0, "empty split 3 must have zero weight");
    let sink = 0.25f64;
    let got = merge_splits(&ms, &ls, &vs, hd, sink);
    let want = linear_page_partial_raw(
        &k_packed,
        k_row_words,
        &k_inv8,
        &k_aux,
        &v_packed,
        v_row_words,
        &v_inv8,
        &v_aux,
        rows,
        0,
        &Query {
            vector: &q_vec,
            scale: f64::from(scale),
            bias: Bias {
                table: &[],
                extent: 0,
                relative: &[],
            },
            position: rows as u64,
        },
        &[],
    )
    .expect("raw oracle")
    .finish(sink)
    .expect("finish");
    let max_diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-4,
        "mixed-bit empty-split parity drift: max_diff={max_diff}"
    );

    // Non-increasing bit-width violation in k_aux must OR mask 4 into status.
    let mut bad_aux = k_aux.clone();
    bad_aux[2 * hd] = 2.0;
    bad_aux[2 * hd + 1] = 0.0;
    bad_aux[2 * hd + 2] = 1.0;
    let ka_bad = ctx.upload(&f32s(&bad_aux)).expect("ka_bad");
    ctx.derived_k2v1_attn(
        &stream,
        shape,
        DerivedK2v1Data {
            q: q_dev.range(0, q_dev.bytes()).expect("qr"),
            k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
            k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
            k_aux: ka_bad.range(0, ka_bad.bytes()).expect("kar"),
            v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
            v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
            v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
            out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
            out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
            out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
            status: st_dev.range(0, 4).expect("str"),
        },
    )
    .expect("bad aux launch");
    assert_eq!(read_u32(&st_dev, &stream), 4);
}

#[test]
#[ignore = "CUDA bandwidth microbenchmark for 8192-row K2V1 DerivedPage"]
fn bench_cuda_derived_k2v1_8192() {
    if !testkit::device_present("derived_k2v1_attn bench") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows) = (256usize, 8192usize);
    let tenant = [7u8; 32];
    let k_data = synth(rows * hd, 0x33);
    let v_data = synth(rows * hd, 0x44);
    let mk = mixed_metric(hd, 0x55);
    let mv = mixed_metric(hd, 0x66);
    let mut store = DerivedStore::new(
        Arc::new(Quota::new(0, 256 << 20)),
        tenant,
        CodecConfig::k2v1(),
    );
    let k_id = store
        .fit(
            PageKey {
                tenant,
                slot: 0,
                visit: 0,
                kv_head: 0,
                plane: Plane::Key,
                first_row: 0,
                rows,
            },
            PlaneView {
                floats: &k_data,
                stride: hd,
                row_width: hd,
            },
            rows,
            &mk,
        )
        .expect("fit k");
    let v_id = store
        .fit(
            PageKey {
                tenant,
                slot: 0,
                visit: 0,
                kv_head: 0,
                plane: Plane::Value,
                first_row: 0,
                rows,
            },
            PlaneView {
                floats: &v_data,
                stride: hd,
                row_width: hd,
            },
            rows,
            &mv,
        )
        .expect("fit v");
    let kp = store.get(&k_id).unwrap();
    let vp = store.get(&v_id).unwrap();
    let (k_inv8, k_aux) = kp.table_words();
    let (v_inv8, v_aux) = vp.table_words();
    let q_dev = ctx.upload(&f32s(&synth(hd, 0x77))).expect("q");
    let kp_dev = ctx.upload(&u32s(kp.packed_rows())).expect("kp");
    let ki_dev = ctx.upload(&i8s(k_inv8)).expect("ki");
    let ka_dev = ctx.upload(&f32s(k_aux)).expect("ka");
    let vp_dev = ctx.upload(&u32s(vp.packed_rows())).expect("vp");
    let vi_dev = ctx.upload(&i8s(v_inv8)).expect("vi");
    let va_dev = ctx.upload(&f32s(v_aux)).expect("va");
    let max_splits = 256usize;
    let om_dev = ctx.allocate(max_splits * 4).expect("om");
    let ol_dev = ctx.allocate(max_splits * 4).expect("ol");
    let ov_dev = ctx.allocate(max_splits * hd * 4).expect("ov");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let page_bytes = kp_dev.bytes()
        + ki_dev.bytes()
        + ka_dev.bytes()
        + vp_dev.bytes()
        + vi_dev.bytes()
        + va_dev.bytes();
    for splits in [1usize, 8, 32, 64, 128, 256] {
        let shape = DerivedK2v1Shape {
            head_dim: hd,
            rows,
            k_row_words: kp.row_words(),
            v_row_words: vp.row_words(),
            n_splits: splits,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let launch = || {
            ctx.derived_k2v1_attn(
                &stream,
                shape,
                DerivedK2v1Data {
                    q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                    k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
                    k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                    k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                    v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                    v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                    v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                    out_m: om_dev.range(0, splits * 4).expect("omr"),
                    out_l: ol_dev.range(0, splits * 4).expect("olr"),
                    out_v: ov_dev.range(0, splits * hd * 4).expect("ovr"),
                    status: st_dev.range(0, 4).expect("str"),
                },
            )
            .expect("launch");
        };
        for _ in 0..5 {
            launch();
        }
        stream.synchronize().expect("warmup");
        let iters = 100usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch();
        }
        stream.synchronize().expect("bench sync");
        let us_per_page = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        let eff_gbps = (page_bytes as f64 / 1e9) / (us_per_page / 1e6);
        eprintln!(
            "CUDA_SWEEP_K2V1 mode=mixed splits={splits:3} rows={rows} page_bytes={page_bytes} us_per_page={us_per_page:.2} eff_gbps={eff_gbps:.2}"
        );
    }
    for splits in [1usize, 8, 32] {
        let shape = DerivedK2v1Shape {
            head_dim: hd,
            rows: splits,
            k_row_words: kp.row_words(),
            v_row_words: vp.row_words(),
            n_splits: splits,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let launch = || {
            ctx.derived_k2v1_attn(
                &stream,
                shape,
                DerivedK2v1Data {
                    q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                    k_packed: kp_dev.range(0, splits * kp.row_words() * 4).expect("kpr"),
                    k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                    k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                    v_packed: vp_dev.range(0, splits * vp.row_words() * 4).expect("vpr"),
                    v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                    v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                    out_m: om_dev.range(0, splits * 4).expect("omr"),
                    out_l: ol_dev.range(0, splits * 4).expect("olr"),
                    out_v: ov_dev.range(0, splits * hd * 4).expect("ovr"),
                    status: st_dev.range(0, 4).expect("str"),
                },
            )
            .expect("launch");
        };
        for _ in 0..5 {
            launch();
        }
        stream.synchronize().expect("warmup");
        let t0 = Instant::now();
        for _ in 0..100 {
            launch();
        }
        stream.synchronize().expect("bench sync");
        let us = (t0.elapsed().as_secs_f64() * 1e6) / 100.0;
        eprintln!("CUDA_SWEEP_K2V1 mode=phase02_only splits={splits:2} rows={splits:2} us={us:.2}");
    }
}

#[test]
fn cuda_derived_k2v1_attn_gqa_matches_fast_linear_and_refuses_bad_shapes() {
    if !testkit::device_present("derived_k2v1_attn_gqa parity") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows, splits, gqa, seed) = (256usize, 256usize, 16usize, 8usize, 0x7711u32);
    let tenant = [7u8; 32];
    let k_data = synth(rows * hd, seed);
    let v_data = synth(rows * hd, seed ^ 0x55);
    let mk = mixed_metric(hd, seed ^ 0x99);
    let mv = mixed_metric(hd, seed ^ 0xdd);
    let mut store = DerivedStore::new(
        Arc::new(Quota::new(0, 256 << 20)),
        tenant,
        CodecConfig {
            chunk_rows: rows,
            ..CodecConfig::k2v1()
        },
    );
    let k_id = store
        .fit(
            PageKey {
                tenant,
                slot: 0,
                visit: 0,
                kv_head: 0,
                plane: Plane::Key,
                first_row: 0,
                rows,
            },
            PlaneView {
                floats: &k_data,
                stride: hd,
                row_width: hd,
            },
            rows,
            &mk,
        )
        .expect("fit k");
    let v_id = store
        .fit(
            PageKey {
                tenant,
                slot: 0,
                visit: 0,
                kv_head: 0,
                plane: Plane::Value,
                first_row: 0,
                rows,
            },
            PlaneView {
                floats: &v_data,
                stride: hd,
                row_width: hd,
            },
            rows,
            &mv,
        )
        .expect("fit v");
    let kp = store.get(&k_id).unwrap();
    let vp = store.get(&v_id).unwrap();
    let (k_inv8, k_aux) = kp.table_words();
    let (v_inv8, v_aux) = vp.table_words();
    let q_all = synth(gqa * hd, seed ^ 0xf3);
    let scale = 1.0 / (hd as f32).sqrt();
    let q_dev = ctx.upload(&f32s(&q_all)).expect("q");
    let kp_dev = ctx.upload(&u32s(kp.packed_rows())).expect("kp");
    let ki_dev = ctx.upload(&i8s(k_inv8)).expect("ki");
    let ka_dev = ctx.upload(&f32s(k_aux)).expect("ka");
    let vp_dev = ctx.upload(&u32s(vp.packed_rows())).expect("vp");
    let vi_dev = ctx.upload(&i8s(v_inv8)).expect("vi");
    let va_dev = ctx.upload(&f32s(v_aux)).expect("va");
    let om_dev = ctx.allocate(gqa * splits * 4).expect("om");
    let ol_dev = ctx.allocate(gqa * splits * 4).expect("ol");
    let ov_dev = ctx.allocate(gqa * splits * hd * 4).expect("ov");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let make_data = || DerivedK2v1Data {
        q: q_dev.range(0, q_dev.bytes()).expect("qr"),
        k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
        k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
        k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
        v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
        v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
        v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
        out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
        out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
        out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
        status: st_dev.range(0, 4).expect("str"),
    };
    for tile_g in [4usize, 8] {
        let shape = DerivedK2v1GqaShape {
            head_dim: hd,
            rows,
            k_row_words: kp.row_words(),
            v_row_words: vp.row_words(),
            n_splits: splits,
            gqa_group: gqa,
            tile_g,
            scale,
        };
        ctx.derived_k2v1_attn_gqa(&stream, shape, make_data())
            .expect("gqa launch");
        assert_eq!(read_u32(&st_dev, &stream), 0);
        let ms = read_f32s(&om_dev, &stream, gqa * splits);
        let ls = read_f32s(&ol_dev, &stream, gqa * splits);
        let vs = read_f32s(&ov_dev, &stream, gqa * splits * hd);
        for g in 0..gqa {
            let got = merge_splits(
                &ms[g * splits..(g + 1) * splits],
                &ls[g * splits..(g + 1) * splits],
                &vs[g * splits * hd..(g + 1) * splits * hd],
                hd,
                0.25,
            );
            let want = linear_page_partial(
                kp,
                vp,
                &Query {
                    vector: &q_all[g * hd..(g + 1) * hd],
                    scale: f64::from(scale),
                    bias: Bias {
                        table: &[],
                        extent: 0,
                        relative: &[],
                    },
                    position: rows as u64,
                },
                &[],
            )
            .expect("oracle")
            .finish(0.25)
            .expect("finish");
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-4,
                "cuda tile_g={tile_g} head={g}: max_diff={max_diff}"
            );
        }
    }

    // Partial tile (5 heads) and empty split (rows = 5, n_splits = 4).
    let (gqa5, gqa5_splits, gqa5_rows) = (5usize, 4usize, 5usize);
    for tile_g in [4usize, 8] {
        ctx.derived_k2v1_attn_gqa(
            &stream,
            DerivedK2v1GqaShape {
                head_dim: hd,
                rows: gqa5_rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: gqa5_splits,
                gqa_group: gqa5,
                tile_g,
                scale,
            },
            DerivedK2v1Data {
                q: q_dev.range(0, gqa5 * hd * 4).expect("q5"),
                k_packed: kp_dev
                    .range(0, gqa5_rows * kp.row_words() * 4)
                    .expect("kp5"),
                k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                v_packed: vp_dev
                    .range(0, gqa5_rows * vp.row_words() * 4)
                    .expect("vp5"),
                v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                out_m: om_dev.range(0, gqa5 * gqa5_splits * 4).expect("om5"),
                out_l: ol_dev.range(0, gqa5 * gqa5_splits * 4).expect("ol5"),
                out_v: ov_dev.range(0, gqa5 * gqa5_splits * hd * 4).expect("ov5"),
                status: st_dev.range(0, 4).expect("str"),
            },
        )
        .expect("gqa5 launch");
        assert_eq!(read_u32(&st_dev, &stream), 0);
        let ms = read_f32s(&om_dev, &stream, gqa5 * gqa5_splits);
        let ls = read_f32s(&ol_dev, &stream, gqa5 * gqa5_splits);
        let vs = read_f32s(&ov_dev, &stream, gqa5 * gqa5_splits * hd);
        for g in 0..gqa5 {
            assert_eq!(ms[g * gqa5_splits + 3], f32::NEG_INFINITY);
            assert_eq!(ls[g * gqa5_splits + 3], 0.0);
            let got = merge_splits(
                &ms[g * gqa5_splits..(g + 1) * gqa5_splits],
                &ls[g * gqa5_splits..(g + 1) * gqa5_splits],
                &vs[g * gqa5_splits * hd..(g + 1) * gqa5_splits * hd],
                hd,
                0.25,
            );
            let want = linear_page_partial_raw(
                &kp.packed_rows()[..gqa5_rows * kp.row_words()],
                kp.row_words(),
                k_inv8,
                k_aux,
                &vp.packed_rows()[..gqa5_rows * vp.row_words()],
                vp.row_words(),
                v_inv8,
                v_aux,
                gqa5_rows,
                0,
                &Query {
                    vector: &q_all[g * hd..(g + 1) * hd],
                    scale: f64::from(scale),
                    bias: Bias {
                        table: &[],
                        extent: 0,
                        relative: &[],
                    },
                    position: gqa5_rows as u64,
                },
                &[],
            )
            .expect("gqa5 oracle")
            .finish(0.25)
            .expect("gqa5 finish");
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-4,
                "cuda gqa5 tile_g={tile_g} head={g}: max_diff={max_diff}"
            );
        }
    }

    // Invalid group / tile_g / overlap refused before launch; NaN q sets status |= 4.
    let bad_shape = DerivedK2v1GqaShape {
        head_dim: hd,
        rows,
        k_row_words: kp.row_words(),
        v_row_words: vp.row_words(),
        n_splits: splits,
        gqa_group: 0,
        tile_g: 8,
        scale,
    };
    assert!(
        ctx.derived_k2v1_attn_gqa(&stream, bad_shape, make_data())
            .is_err()
    );
    let mut bad_tile = bad_shape;
    bad_tile.gqa_group = gqa;
    bad_tile.tile_g = 6;
    assert!(
        ctx.derived_k2v1_attn_gqa(&stream, bad_tile, make_data())
            .is_err()
    );
    let mut overlap = make_data();
    overlap.out_m = q_dev.range(0, gqa * splits * 4).expect("ov");
    let mut ok_shape = bad_tile;
    ok_shape.tile_g = 8;
    assert!(
        ctx.derived_k2v1_attn_gqa(&stream, ok_shape, overlap)
            .is_err()
    );
    let ki_pad = ctx.allocate(ki_dev.bytes() + 4).expect("ki_pad");
    let mut unaligned = make_data();
    unaligned.k_inv8 = ki_pad.range(1, ki_dev.bytes()).expect("ki_unaligned");
    assert!(matches!(
        ctx.derived_k2v1_attn_gqa(&stream, ok_shape, unaligned),
        Err(crate::EngError::BadRequest(_))
    ));

    let mut q_nan = q_all;
    q_nan[3 * hd] = f32::NAN;
    let qn_dev = ctx.upload(&f32s(&q_nan)).expect("qn");
    let mut nan_data = make_data();
    nan_data.q = qn_dev.range(0, qn_dev.bytes()).expect("qnr");
    ctx.derived_k2v1_attn_gqa(&stream, ok_shape, nan_data)
        .expect("nan launch");
    assert_eq!(read_u32(&st_dev, &stream), 4);
}

#[test]
#[ignore = "CUDA bandwidth sweep comparing 8x single-head vs 4-head and 8-head grouped tiles"]
fn bench_cuda_derived_k2v1_gqa_8192() {
    if !testkit::device_present("derived_k2v1_attn_gqa bench") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows, gqa) = (256usize, 8192usize, 8usize);
    let tenant = [9u8; 32];
    let k_data = synth(rows * hd, 0x33);
    let v_data = synth(rows * hd, 0x44);
    let mk = mixed_metric(hd, 0x55);
    let mv = mixed_metric(hd, 0x66);
    let mut store = DerivedStore::new(
        Arc::new(Quota::new(0, 256 << 20)),
        tenant,
        CodecConfig::k2v1(),
    );
    let k_id = store
        .fit(
            PageKey {
                tenant,
                slot: 0,
                visit: 0,
                kv_head: 0,
                plane: Plane::Key,
                first_row: 0,
                rows,
            },
            PlaneView {
                floats: &k_data,
                stride: hd,
                row_width: hd,
            },
            rows,
            &mk,
        )
        .expect("fit k");
    let v_id = store
        .fit(
            PageKey {
                tenant,
                slot: 0,
                visit: 0,
                kv_head: 0,
                plane: Plane::Value,
                first_row: 0,
                rows,
            },
            PlaneView {
                floats: &v_data,
                stride: hd,
                row_width: hd,
            },
            rows,
            &mv,
        )
        .expect("fit v");
    let kp = store.get(&k_id).unwrap();
    let vp = store.get(&v_id).unwrap();
    let (k_inv8, k_aux) = kp.table_words();
    let (v_inv8, v_aux) = vp.table_words();
    let q_dev = ctx.upload(&f32s(&synth(gqa * hd, 0x77))).expect("q");
    let kp_dev = ctx.upload(&u32s(kp.packed_rows())).expect("kp");
    let ki_dev = ctx.upload(&i8s(k_inv8)).expect("ki");
    let ka_dev = ctx.upload(&f32s(k_aux)).expect("ka");
    let vp_dev = ctx.upload(&u32s(vp.packed_rows())).expect("vp");
    let vi_dev = ctx.upload(&i8s(v_inv8)).expect("vi");
    let va_dev = ctx.upload(&f32s(v_aux)).expect("va");
    let max_splits = 256usize;
    let om_dev = ctx.allocate(gqa * max_splits * 4).expect("om");
    let ol_dev = ctx.allocate(gqa * max_splits * 4).expect("ol");
    let ov_dev = ctx.allocate(gqa * max_splits * hd * 4).expect("ov");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let page_bytes = kp_dev.bytes()
        + ki_dev.bytes()
        + ka_dev.bytes()
        + vp_dev.bytes()
        + vi_dev.bytes()
        + va_dev.bytes();
    let f16_eq_bytes = gqa * rows * hd * 2 * 2;
    let scale = 1.0 / (hd as f32).sqrt();
    for splits in [32usize, 64, 128, 256] {
        let one_shape = DerivedK2v1Shape {
            head_dim: hd,
            rows,
            k_row_words: kp.row_words(),
            v_row_words: vp.row_words(),
            n_splits: splits,
            scale,
        };
        let run_one = || {
            ctx.derived_k2v1_attn(
                &stream,
                one_shape,
                DerivedK2v1Data {
                    q: q_dev.range(0, hd * 4).expect("q1"),
                    k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kp"),
                    k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("ki"),
                    k_aux: ka_dev.range(0, ka_dev.bytes()).expect("ka"),
                    v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vp"),
                    v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vi"),
                    v_aux: va_dev.range(0, va_dev.bytes()).expect("va"),
                    out_m: om_dev.range(0, splits * 4).expect("om"),
                    out_l: ol_dev.range(0, splits * 4).expect("ol"),
                    out_v: ov_dev.range(0, splits * hd * 4).expect("ov"),
                    status: st_dev.range(0, 4).expect("st"),
                },
            )
            .expect("launch1");
        };
        for _ in 0..5 {
            run_one();
        }
        stream.synchronize().expect("w1");
        let t0 = Instant::now();
        for _ in 0..100 {
            run_one();
        }
        stream.synchronize().expect("t1");
        let one_us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
        let run_gqa = |tile_g: usize| {
            let s = DerivedK2v1GqaShape {
                head_dim: hd,
                rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                gqa_group: gqa,
                tile_g,
                scale,
            };
            let launch = || {
                ctx.derived_k2v1_attn_gqa(
                    &stream,
                    s,
                    DerivedK2v1Data {
                        q: q_dev.range(0, gqa * hd * 4).expect("qg"),
                        k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kp"),
                        k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("ki"),
                        k_aux: ka_dev.range(0, ka_dev.bytes()).expect("ka"),
                        v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vp"),
                        v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vi"),
                        v_aux: va_dev.range(0, va_dev.bytes()).expect("va"),
                        out_m: om_dev.range(0, gqa * splits * 4).expect("om"),
                        out_l: ol_dev.range(0, gqa * splits * 4).expect("ol"),
                        out_v: ov_dev.range(0, gqa * splits * hd * 4).expect("ov"),
                        status: st_dev.range(0, 4).expect("st"),
                    },
                )
                .expect("launchg");
            };
            for _ in 0..5 {
                launch();
            }
            stream.synchronize().expect("wg");
            let t = Instant::now();
            for _ in 0..100 {
                launch();
            }
            stream.synchronize().expect("tg");
            t.elapsed().as_secs_f64() * 1e6 / 100.0
        };
        let g4_us = run_gqa(4);
        let g8_us = run_gqa(8);
        let s8_us = one_us * gqa as f64;
        let g4_f16 = (f16_eq_bytes as f64 / 1e9) / (g4_us / 1e6);
        let g8_f16 = (f16_eq_bytes as f64 / 1e9) / (g8_us / 1e6);
        eprintln!(
            "CUDA_GQA_SWEEP gqa={gqa} splits={splits:3} page_bytes={page_bytes} 1head={one_us:6.2}us 8x1={s8_us:6.2}us gqa4={g4_us:6.2}us({g4_f16:7.2}GB/s_F16eq,{:.2}x) gqa8={g8_us:6.2}us({g8_f16:7.2}GB/s_F16eq,{:.2}x)",
            s8_us / g4_us,
            s8_us / g8_us
        );
    }
}
