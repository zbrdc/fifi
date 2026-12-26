//! Device parity, refusal, and throughput tests for `derived_k2v1_attn`.

use std::sync::Arc;
use std::time::Instant;

use super::{
    DerivedExactTailData, DerivedExactTailShape, DerivedK2v1Data, DerivedK2v1GqaShape,
    DerivedK2v1MergeCombineData, DerivedK2v1MergeCombineShape, DerivedK2v1MergeData,
    DerivedK2v1MergeShape, DerivedK2v1Shape, DerivedKvWindowShape, DerivedQGramData,
    DerivedQGramShape,
};
use crate::family::mem::quota::Quota;
use crate::family::step::derived_attention::Bias;
use crate::family::step::derived_attention::Query;
use crate::family::step::derived_attention::fast_linear::{
    linear_page_partial, linear_page_partial_raw,
};
use crate::family::step::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};
use crate::kernels::cuda::testkit;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};

fn f16_bytes(v: &[half::f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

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

#[test]
fn cuda_derived_k2v1_attn_gqa_multipage_3d_and_merge_match_host_and_refuse_bad_inputs() {
    if !testkit::device_present("derived_k2v1_multipage_merge parity") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows, gqa, splits, tile_g) = (128usize, 64usize, 5usize, 8usize, 2usize);
    let scale = (hd as f32).sqrt().recip();
    let tenant = [0x61u8; 32];
    let mk_page = |seed: u32| {
        let k_data = synth(rows * hd, seed);
        let v_data = synth(rows * hd, seed ^ 0x2a);
        let mk = mixed_metric(hd, seed ^ 0x55);
        let mv = mixed_metric(hd, seed ^ 0xaa);
        let mut store = DerivedStore::new(
            Arc::new(Quota::new(0, 64 << 20)),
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
        let kp = store.get(&k_id).expect("k");
        let vp = store.get(&v_id).expect("v");
        let (ki, ka) = kp.table_words();
        let (vi, va) = vp.table_words();
        (
            kp.row_words(),
            vp.row_words(),
            u32s(kp.packed_rows()),
            u32s(vp.packed_rows()),
            i8s(ki),
            f32s(ka),
            i8s(vi),
            f32s(va),
        )
    };
    let p0 = mk_page(0x111);
    let p1 = mk_page(0x222);
    let (kw, vw) = (p0.0, p0.1);
    assert_eq!((p1.0, p1.1), (kw, vw));
    let q_dev = ctx.upload(&f32s(&synth(gqa * hd, 0x77))).expect("q");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let shape = DerivedK2v1GqaShape {
        head_dim: hd,
        rows,
        k_row_words: kw,
        v_row_words: vw,
        n_splits: splits,
        gqa_group: gqa,
        tile_g,
        scale,
    };

    // Shared transform tables across 3 pages (tile_g=2 covers tail g=4).
    let n_shared = 3usize;
    let kp_s = ctx
        .upload(&[p0.2.clone(), p1.2.clone(), p0.2.clone()].concat())
        .expect("kp_s");
    let vp_s = ctx
        .upload(&[p0.3.clone(), p1.3.clone(), p0.3.clone()].concat())
        .expect("vp_s");
    let ki0 = ctx.upload(&p0.4).expect("ki0");
    let ka0 = ctx.upload(&p0.5).expect("ka0");
    let vi0 = ctx.upload(&p0.6).expect("vi0");
    let va0 = ctx.upload(&p0.7).expect("va0");
    let ml_bytes = n_shared * gqa * splits * 4;
    let v_bytes = ml_bytes * hd;
    let om_ref = ctx.allocate(ml_bytes).expect("om_ref");
    let ol_ref = ctx.allocate(ml_bytes).expect("ol_ref");
    let ov_ref = ctx.allocate(v_bytes).expect("ov_ref");
    let om_3d = ctx.allocate(ml_bytes).expect("om_3d");
    let ol_3d = ctx.allocate(ml_bytes).expect("ol_3d");
    let ov_3d = ctx.allocate(v_bytes).expect("ov_3d");
    for p in 0..n_shared {
        let off = p * gqa * splits * 4;
        ctx.derived_k2v1_attn_gqa(
            &stream,
            shape,
            DerivedK2v1Data {
                q: q_dev.range(0, q_dev.bytes()).expect("q"),
                k_packed: kp_s.range(p * p0.2.len(), p0.2.len()).expect("kp"),
                k_inv8: ki0.range(0, ki0.bytes()).expect("ki"),
                k_aux: ka0.range(0, ka0.bytes()).expect("ka"),
                v_packed: vp_s.range(p * p0.3.len(), p0.3.len()).expect("vp"),
                v_inv8: vi0.range(0, vi0.bytes()).expect("vi"),
                v_aux: va0.range(0, va0.bytes()).expect("va"),
                out_m: om_ref.range(off, gqa * splits * 4).expect("om"),
                out_l: ol_ref.range(off, gqa * splits * 4).expect("ol"),
                out_v: ov_ref.range(off * hd, gqa * splits * hd * 4).expect("ov"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .expect("ref page");
    }
    ctx.derived_k2v1_attn_gqa_pages(
        &stream,
        shape,
        n_shared,
        true,
        DerivedK2v1Data {
            q: q_dev.range(0, q_dev.bytes()).expect("q"),
            k_packed: kp_s.range(0, kp_s.bytes()).expect("kp"),
            k_inv8: ki0.range(0, ki0.bytes()).expect("ki"),
            k_aux: ka0.range(0, ka0.bytes()).expect("ka"),
            v_packed: vp_s.range(0, vp_s.bytes()).expect("vp"),
            v_inv8: vi0.range(0, vi0.bytes()).expect("vi"),
            v_aux: va0.range(0, va0.bytes()).expect("va"),
            out_m: om_3d.range(0, ml_bytes).expect("om"),
            out_l: ol_3d.range(0, ml_bytes).expect("ol"),
            out_v: ov_3d.range(0, v_bytes).expect("ov"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("3d shared");
    assert_eq!(read_u32(&st_dev, &stream), 0);
    assert_eq!(
        read_f32s(&om_3d, &stream, ml_bytes / 4),
        read_f32s(&om_ref, &stream, ml_bytes / 4)
    );
    assert_eq!(
        read_f32s(&ol_3d, &stream, ml_bytes / 4),
        read_f32s(&ol_ref, &stream, ml_bytes / 4)
    );
    assert_eq!(
        read_f32s(&ov_3d, &stream, v_bytes / 4),
        read_f32s(&ov_ref, &stream, v_bytes / 4)
    );

    // Distinct per-page tables (table_shared=false) + merge vs host oracle + poisoned page=1.
    let n_ind = 2usize;
    let kp_i = ctx
        .upload(&[p0.2.clone(), p1.2.clone()].concat())
        .expect("kp_i");
    let vp_i = ctx
        .upload(&[p0.3.clone(), p1.3.clone()].concat())
        .expect("vp_i");
    let ki_i = ctx
        .upload(&[p0.4.clone(), p1.4.clone()].concat())
        .expect("ki_i");
    let ka_i = ctx
        .upload(&[p0.5.clone(), p1.5.clone()].concat())
        .expect("ka_i");
    let vi_i = ctx
        .upload(&[p0.6.clone(), p1.6.clone()].concat())
        .expect("vi_i");
    let va_i = ctx
        .upload(&[p0.7.clone(), p1.7.clone()].concat())
        .expect("va_i");
    let ml_i = n_ind * gqa * splits * 4;
    let v_i = ml_i * hd;
    let om_i = ctx.allocate(ml_i).expect("om_i");
    let ol_i = ctx.allocate(ml_i).expect("ol_i");
    let ov_i = ctx.allocate(v_i).expect("ov_i");
    let out_dev = ctx.allocate(gqa * hd * 4).expect("out");
    ctx.derived_k2v1_attn_gqa_pages(
        &stream,
        shape,
        n_ind,
        false,
        DerivedK2v1Data {
            q: q_dev.range(0, q_dev.bytes()).expect("q"),
            k_packed: kp_i.range(0, kp_i.bytes()).expect("kp"),
            k_inv8: ki_i.range(0, ki_i.bytes()).expect("ki"),
            k_aux: ka_i.range(0, ka_i.bytes()).expect("ka"),
            v_packed: vp_i.range(0, vp_i.bytes()).expect("vp"),
            v_inv8: vi_i.range(0, vi_i.bytes()).expect("vi"),
            v_aux: va_i.range(0, va_i.bytes()).expect("va"),
            out_m: om_i.range(0, ml_i).expect("om"),
            out_l: ol_i.range(0, ml_i).expect("ol"),
            out_v: ov_i.range(0, v_i).expect("ov"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("3d ind");
    assert_eq!(read_u32(&st_dev, &stream), 0);
    let m_host = read_f32s(&om_i, &stream, ml_i / 4);
    let l_host = read_f32s(&ol_i, &stream, ml_i / 4);
    let v_host = read_f32s(&ov_i, &stream, v_i / 4);
    for sink in [f32::NEG_INFINITY, 0.25f32] {
        ctx.derived_k2v1_merge(
            &stream,
            DerivedK2v1MergeShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages: n_ind,
                n_splits: splits,
                sink_logit: sink,
            },
            DerivedK2v1MergeData {
                in_m: om_i.range(0, ml_i).expect("im"),
                in_l: ol_i.range(0, ml_i).expect("il"),
                in_v: ov_i.range(0, v_i).expect("iv"),
                out: out_dev.range(0, gqa * hd * 4).expect("out"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .expect("merge");
        assert_eq!(read_u32(&st_dev, &stream), 0);
        let got = read_f32s(&out_dev, &stream, gqa * hd);
        for g in 0..gqa {
            let mut gm = Vec::with_capacity(n_ind * splits);
            let mut gl = Vec::with_capacity(n_ind * splits);
            let mut gv = Vec::with_capacity(n_ind * splits * hd);
            for p in 0..n_ind {
                let off = (p * gqa + g) * splits;
                gm.extend_from_slice(&m_host[off..off + splits]);
                gl.extend_from_slice(&l_host[off..off + splits]);
                gv.extend_from_slice(&v_host[off * hd..(off + splits) * hd]);
            }
            let want = merge_splits(&gm, &gl, &gv, hd, f64::from(sink));
            for i in 0..hd {
                let diff = (f64::from(got[g * hd + i]) - want[i]).abs();
                assert!(diff < 1e-5, "sink={sink} g={g} i={i} diff={diff}");
            }
        }
    }

    // Empty-input merge with -inf sink writes zeros cleanly.
    let zero_m = ctx
        .upload(&f32s(&vec![f32::NEG_INFINITY; ml_i / 4]))
        .expect("zm");
    let zero_l = ctx.upload(&f32s(&vec![0.0f32; ml_i / 4])).expect("zl");
    ctx.derived_k2v1_merge(
        &stream,
        DerivedK2v1MergeShape {
            head_dim: hd,
            gqa_group: gqa,
            n_pages: n_ind,
            n_splits: splits,
            sink_logit: f32::NEG_INFINITY,
        },
        DerivedK2v1MergeData {
            in_m: zero_m.range(0, ml_i).expect("zm"),
            in_l: zero_l.range(0, ml_i).expect("zl"),
            in_v: ov_i.range(0, v_i).expect("zv"),
            out: out_dev.range(0, gqa * hd * 4).expect("out"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("empty merge");
    assert_eq!(read_u32(&st_dev, &stream), 0);
    assert!(
        read_f32s(&out_dev, &stream, gqa * hd)
            .iter()
            .all(|&v| v == 0.0)
    );

    // Poisoned merge inputs (bad_l[0] in head 0 and bad_v[..32] in head 0 tile 0) raise
    // status |= 4 and leave their affected output slice untouched.
    assert!(l_host[0] > 0.0, "expected active split 0 for bad_v check");
    let mut bad_l = l_host.clone();
    bad_l[0] = -1.0;
    let bad_l_dev = ctx.upload(&f32s(&bad_l)).expect("bl");
    let keep_l_out = ctx.upload(&f32s(&vec![7.0f32; gqa * hd])).expect("klo");
    let st_bl = ctx.upload(&0u32.to_le_bytes()).expect("sbl");
    ctx.derived_k2v1_merge(
        &stream,
        DerivedK2v1MergeShape {
            head_dim: hd,
            gqa_group: gqa,
            n_pages: n_ind,
            n_splits: splits,
            sink_logit: 0.0,
        },
        DerivedK2v1MergeData {
            in_m: om_i.range(0, ml_i).expect("im"),
            in_l: bad_l_dev.range(0, ml_i).expect("bl"),
            in_v: ov_i.range(0, v_i).expect("iv"),
            out: keep_l_out.range(0, gqa * hd * 4).expect("out"),
            status: st_bl.range(0, 4).expect("st"),
        },
    )
    .expect("bad_l merge");
    assert_eq!(read_u32(&st_bl, &stream), 4);
    assert!(
        read_f32s(&keep_l_out, &stream, gqa * hd)[..hd]
            .iter()
            .all(|&v| v == 7.0)
    );

    let mut bad_v = v_host.clone();
    bad_v[..32].fill(f32::NAN);
    let bad_v_dev = ctx.upload(&f32s(&bad_v)).expect("bv");
    let keep_v_out = ctx.upload(&f32s(&vec![9.0f32; gqa * hd])).expect("kvo");
    let st_bv = ctx.upload(&0u32.to_le_bytes()).expect("sbv");
    ctx.derived_k2v1_merge(
        &stream,
        DerivedK2v1MergeShape {
            head_dim: hd,
            gqa_group: gqa,
            n_pages: n_ind,
            n_splits: splits,
            sink_logit: 0.0,
        },
        DerivedK2v1MergeData {
            in_m: om_i.range(0, ml_i).expect("im"),
            in_l: ol_i.range(0, ml_i).expect("il"),
            in_v: bad_v_dev.range(0, v_i).expect("bv"),
            out: keep_v_out.range(0, gqa * hd * 4).expect("out"),
            status: st_bv.range(0, 4).expect("st"),
        },
    )
    .expect("bad_v merge");
    assert_eq!(read_u32(&st_bv, &stream), 4);
    assert!(
        read_f32s(&keep_v_out, &stream, gqa * hd)[..32]
            .iter()
            .all(|&v| v == 9.0)
    );

    // Poisoned page=1 k_aux (table_shared=false) raises status |= 4.
    let mut ka_bad = p0.5.clone();
    ka_bad.extend_from_slice(&p1.5);
    let off1 = p0.5.len();
    ka_bad[off1..off1 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let ka_bad_dev = ctx.upload(&ka_bad).expect("kab");
    let st_p1 = ctx.upload(&0u32.to_le_bytes()).expect("sp1");
    ctx.derived_k2v1_attn_gqa_pages(
        &stream,
        shape,
        2,
        false,
        DerivedK2v1Data {
            q: q_dev.range(0, q_dev.bytes()).expect("q"),
            k_packed: kp_i.range(0, kp_i.bytes()).expect("kp"),
            k_inv8: ki_i.range(0, ki_i.bytes()).expect("ki"),
            k_aux: ka_bad_dev.range(0, ka_bad_dev.bytes()).expect("ka"),
            v_packed: vp_i.range(0, vp_i.bytes()).expect("vp"),
            v_inv8: vi_i.range(0, vi_i.bytes()).expect("vi"),
            v_aux: va_i.range(0, va_i.bytes()).expect("va"),
            out_m: om_i.range(0, ml_i).expect("om"),
            out_l: ol_i.range(0, ml_i).expect("ol"),
            out_v: ov_i.range(0, v_i).expect("ov"),
            status: st_p1.range(0, 4).expect("st"),
        },
    )
    .expect("poison p1");
    assert_eq!(read_u32(&st_p1, &stream), 4);

    // Host refusals: n_pages=0, short k_inv8 when table_shared=false, NaN sink_logit.
    assert!(
        ctx.derived_k2v1_attn_gqa_pages(
            &stream,
            shape,
            0,
            true,
            DerivedK2v1Data {
                q: q_dev.range(0, q_dev.bytes()).expect("q"),
                k_packed: kp_i.range(0, kp_i.bytes()).expect("kp"),
                k_inv8: ki_i.range(0, ki_i.bytes()).expect("ki"),
                k_aux: ka_i.range(0, ka_i.bytes()).expect("ka"),
                v_packed: vp_i.range(0, vp_i.bytes()).expect("vp"),
                v_inv8: vi_i.range(0, vi_i.bytes()).expect("vi"),
                v_aux: va_i.range(0, va_i.bytes()).expect("va"),
                out_m: om_i.range(0, ml_i).expect("om"),
                out_l: ol_i.range(0, ml_i).expect("ol"),
                out_v: ov_i.range(0, v_i).expect("ov"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
    assert!(
        ctx.derived_k2v1_attn_gqa_pages(
            &stream,
            shape,
            2,
            false,
            DerivedK2v1Data {
                q: q_dev.range(0, q_dev.bytes()).expect("q"),
                k_packed: kp_i.range(0, kp_i.bytes()).expect("kp"),
                k_inv8: ki0.range(0, ki0.bytes()).expect("ki"),
                k_aux: ka_i.range(0, ka_i.bytes()).expect("ka"),
                v_packed: vp_i.range(0, vp_i.bytes()).expect("vp"),
                v_inv8: vi_i.range(0, vi_i.bytes()).expect("vi"),
                v_aux: va_i.range(0, va_i.bytes()).expect("va"),
                out_m: om_i.range(0, ml_i).expect("om"),
                out_l: ol_i.range(0, ml_i).expect("ol"),
                out_v: ov_i.range(0, v_i).expect("ov"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
    assert!(
        ctx.derived_k2v1_merge(
            &stream,
            DerivedK2v1MergeShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages: n_ind,
                n_splits: splits,
                sink_logit: f32::NAN,
            },
            DerivedK2v1MergeData {
                in_m: om_i.range(0, ml_i).expect("im"),
                in_l: ol_i.range(0, ml_i).expect("il"),
                in_v: ov_i.range(0, v_i).expect("iv"),
                out: out_dev.range(0, gqa * hd * 4).expect("out"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );

    // Exact K=2b, V=1b specialization matches generic ILP2 across 4-row quads + 3-row tail
    // (rows=39, splits=1, n_pages=2, gqa=5, tile_g=2) and refuses non-uniform K/V with status |= 4.
    let (ex_hd, ex_rows, ex_gqa, ex_pages, ex_sp) = (64usize, 39usize, 5usize, 2usize, 1usize);
    let (ex_kw, ex_vw) = (ex_hd / 16, ex_hd / 32 + 1);
    let ex_kp_data: Vec<u32> = (0..ex_pages * ex_rows * ex_kw)
        .map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x55aa_33cc)
        .collect();
    let ex_vp_data: Vec<u32> = (0..ex_pages * ex_rows * ex_vw)
        .map(|i| {
            if i % ex_vw == ex_vw - 1 {
                u32::from(half::f16::from_f32(0.75 + 0.1 * ((i / ex_vw) % 5) as f32).to_bits())
            } else {
                (i as u32).wrapping_mul(0x85eb_ca6b) ^ 0xa5a5_5a5a
            }
        })
        .collect();
    let mut ex_k_inv8 = vec![0i8; ex_hd * ex_hd];
    let mut ex_v_inv8 = vec![0i8; ex_hd * ex_hd];
    for i in 0..ex_hd * ex_hd {
        ex_k_inv8[i] = ((i % 7) as i8) - 3;
        ex_v_inv8[i] = ((i % 5) as i8) - 2;
    }
    let mut ex_k_aux = vec![0.0f32; 3 * ex_hd];
    let mut ex_v_aux = vec![0.0f32; 3 * ex_hd];
    for c in 0..ex_hd {
        ex_k_aux[c] = 0.03 + 0.001 * (c % 5) as f32;
        ex_k_aux[ex_hd + c] = 0.01 * ((c % 3) as f32 - 1.0);
        ex_k_aux[2 * ex_hd + c] = 2.0;
        ex_v_aux[c] = 0.04 + 0.002 * (c % 4) as f32;
        ex_v_aux[ex_hd + c] = -0.02 + 0.005 * (c % 5) as f32;
        ex_v_aux[2 * ex_hd + c] = 1.0;
    }
    let ex_q_dev = ctx.upload(&f32s(&synth(ex_gqa * ex_hd, 0x77))).expect("eq");
    let ex_kp_dev = ctx.upload(&u32s(&ex_kp_data)).expect("ekp");
    let ex_vp_dev = ctx.upload(&u32s(&ex_vp_data)).expect("evp");
    let ex_ki_dev = ctx.upload(&i8s(&ex_k_inv8)).expect("eki");
    let ex_vi_dev = ctx.upload(&i8s(&ex_v_inv8)).expect("evi");
    let ex_ka_dev = ctx.upload(&f32s(&ex_k_aux)).expect("eka");
    let ex_va_dev = ctx.upload(&f32s(&ex_v_aux)).expect("eva");
    let ex_ml_b = ex_pages * ex_gqa * ex_sp * 4;
    let ex_v_b = ex_ml_b * ex_hd;
    let ex_shape = DerivedK2v1GqaShape {
        head_dim: ex_hd,
        rows: ex_rows,
        k_row_words: ex_kw,
        v_row_words: ex_vw,
        n_splits: ex_sp,
        gqa_group: ex_gqa,
        tile_g: 2,
        scale: (ex_hd as f32).sqrt().recip(),
    };
    let ex_m0 = ctx.allocate(ex_ml_b).expect("em0");
    let ex_l0 = ctx.allocate(ex_ml_b).expect("el0");
    let ex_v0 = ctx.allocate(ex_v_b).expect("ev0");
    let ex_s0 = ctx.upload(&0u32.to_le_bytes()).expect("es0");
    let ex_m1 = ctx.allocate(ex_ml_b).expect("em1");
    let ex_l1 = ctx.allocate(ex_ml_b).expect("el1");
    let ex_v1 = ctx.allocate(ex_v_b).expect("ev1");
    let ex_s1 = ctx.upload(&0u32.to_le_bytes()).expect("es1");
    ctx.derived_k2v1_attn_gqa_pages_with_mode(
        &stream,
        ex_shape,
        ex_pages,
        true,
        false,
        DerivedK2v1Data {
            q: ex_q_dev.range(0, ex_q_dev.bytes()).expect("q"),
            k_packed: ex_kp_dev.range(0, ex_kp_dev.bytes()).expect("kp"),
            k_inv8: ex_ki_dev.range(0, ex_ki_dev.bytes()).expect("ki"),
            k_aux: ex_ka_dev.range(0, ex_ka_dev.bytes()).expect("ka"),
            v_packed: ex_vp_dev.range(0, ex_vp_dev.bytes()).expect("vp"),
            v_inv8: ex_vi_dev.range(0, ex_vi_dev.bytes()).expect("vi"),
            v_aux: ex_va_dev.range(0, ex_va_dev.bytes()).expect("va"),
            out_m: ex_m0.range(0, ex_ml_b).expect("om"),
            out_l: ex_l0.range(0, ex_ml_b).expect("ol"),
            out_v: ex_v0.range(0, ex_v_b).expect("ov"),
            status: ex_s0.range(0, 4).expect("st"),
        },
    )
    .expect("generic exact fixture");
    ctx.derived_k2v1_attn_gqa_pages_with_mode(
        &stream,
        ex_shape,
        ex_pages,
        true,
        true,
        DerivedK2v1Data {
            q: ex_q_dev.range(0, ex_q_dev.bytes()).expect("q"),
            k_packed: ex_kp_dev.range(0, ex_kp_dev.bytes()).expect("kp"),
            k_inv8: ex_ki_dev.range(0, ex_ki_dev.bytes()).expect("ki"),
            k_aux: ex_ka_dev.range(0, ex_ka_dev.bytes()).expect("ka"),
            v_packed: ex_vp_dev.range(0, ex_vp_dev.bytes()).expect("vp"),
            v_inv8: ex_vi_dev.range(0, ex_vi_dev.bytes()).expect("vi"),
            v_aux: ex_va_dev.range(0, ex_va_dev.bytes()).expect("va"),
            out_m: ex_m1.range(0, ex_ml_b).expect("om"),
            out_l: ex_l1.range(0, ex_ml_b).expect("ol"),
            out_v: ex_v1.range(0, ex_v_b).expect("ov"),
            status: ex_s1.range(0, 4).expect("st"),
        },
    )
    .expect("exact ilp4 fixture");
    assert_eq!(read_u32(&ex_s0, &stream), 0);
    assert_eq!(read_u32(&ex_s1, &stream), 0);
    for (a, b) in read_f32s(&ex_m0, &stream, ex_ml_b / 4)
        .iter()
        .zip(read_f32s(&ex_m1, &stream, ex_ml_b / 4))
    {
        assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "m {a} vs {b}");
    }
    for (a, b) in read_f32s(&ex_l0, &stream, ex_ml_b / 4)
        .iter()
        .zip(read_f32s(&ex_l1, &stream, ex_ml_b / 4))
    {
        assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "l {a} vs {b}");
    }
    for (a, b) in
        read_f32s(&ex_v0, &stream, ex_v_b / 4)
            .iter()
            .zip(read_f32s(&ex_v1, &stream, ex_v_b / 4))
    {
        assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "v {a} vs {b}");
    }
    let mut non_unif_ka = ex_k_aux.clone();
    non_unif_ka[2 * ex_hd + ex_hd - 1] = 0.0;
    let non_unif_dev = ctx.upload(&f32s(&non_unif_ka)).expect("nuka");
    let ex_sn = ctx.upload(&0u32.to_le_bytes()).expect("esn");
    ctx.derived_k2v1_attn_gqa_pages_with_mode(
        &stream,
        ex_shape,
        ex_pages,
        true,
        true,
        DerivedK2v1Data {
            q: ex_q_dev.range(0, ex_q_dev.bytes()).expect("q"),
            k_packed: ex_kp_dev.range(0, ex_kp_dev.bytes()).expect("kp"),
            k_inv8: ex_ki_dev.range(0, ex_ki_dev.bytes()).expect("ki"),
            k_aux: non_unif_dev.range(0, non_unif_dev.bytes()).expect("ka"),
            v_packed: ex_vp_dev.range(0, ex_vp_dev.bytes()).expect("vp"),
            v_inv8: ex_vi_dev.range(0, ex_vi_dev.bytes()).expect("vi"),
            v_aux: ex_va_dev.range(0, ex_va_dev.bytes()).expect("va"),
            out_m: ex_m1.range(0, ex_ml_b).expect("om"),
            out_l: ex_l1.range(0, ex_ml_b).expect("ol"),
            out_v: ex_v1.range(0, ex_v_b).expect("ov"),
            status: ex_sn.range(0, 4).expect("st"),
        },
    )
    .expect("exact rejects non-uniform");
    assert_eq!(read_u32(&ex_sn, &stream), 4);

    // Multi-split check with an empty trailing split (rows=39, splits=12 -> rps=4, split 10..11 empty)
    // plus V-side non-uniform refusal leaving output sentinel untouched.
    let ex_sp2 = 12usize;
    let ex_ml2 = ex_pages * ex_gqa * ex_sp2 * 4;
    let ex_v2 = ex_ml2 * ex_hd;
    let ex_sh2 = DerivedK2v1GqaShape {
        n_splits: ex_sp2,
        ..ex_shape
    };
    let ex_m2 = ctx.allocate(ex_ml2).expect("em2");
    let ex_l2 = ctx.allocate(ex_ml2).expect("el2");
    let ex_ov2 = ctx.allocate(ex_v2).expect("ev2");
    let ex_s2 = ctx.upload(&0u32.to_le_bytes()).expect("es2");
    let ex_m3 = ctx.allocate(ex_ml2).expect("em3");
    let ex_l3 = ctx.allocate(ex_ml2).expect("el3");
    let ex_ov3 = ctx.allocate(ex_v2).expect("ev3");
    let ex_s3 = ctx.upload(&0u32.to_le_bytes()).expect("es3");
    for (exact_m, om, ol, ov, st) in [
        (false, &ex_m2, &ex_l2, &ex_ov2, &ex_s2),
        (true, &ex_m3, &ex_l3, &ex_ov3, &ex_s3),
    ] {
        ctx.derived_k2v1_attn_gqa_pages_with_mode(
            &stream,
            ex_sh2,
            ex_pages,
            true,
            exact_m,
            DerivedK2v1Data {
                q: ex_q_dev.range(0, ex_q_dev.bytes()).expect("q"),
                k_packed: ex_kp_dev.range(0, ex_kp_dev.bytes()).expect("kp"),
                k_inv8: ex_ki_dev.range(0, ex_ki_dev.bytes()).expect("ki"),
                k_aux: ex_ka_dev.range(0, ex_ka_dev.bytes()).expect("ka"),
                v_packed: ex_vp_dev.range(0, ex_vp_dev.bytes()).expect("vp"),
                v_inv8: ex_vi_dev.range(0, ex_vi_dev.bytes()).expect("vi"),
                v_aux: ex_va_dev.range(0, ex_va_dev.bytes()).expect("va"),
                out_m: om.range(0, ex_ml2).expect("om"),
                out_l: ol.range(0, ex_ml2).expect("ol"),
                out_v: ov.range(0, ex_v2).expect("ov"),
                status: st.range(0, 4).expect("st"),
            },
        )
        .expect("exact multisplit");
    }
    assert_eq!(read_u32(&ex_s2, &stream), 0);
    assert_eq!(read_u32(&ex_s3, &stream), 0);
    for (a, b) in
        read_f32s(&ex_m2, &stream, ex_ml2 / 4)
            .iter()
            .zip(read_f32s(&ex_m3, &stream, ex_ml2 / 4))
    {
        if a.is_infinite() && b.is_infinite() {
            assert_eq!(a.signum(), b.signum());
        } else {
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "ms m {a} vs {b}");
        }
    }
    for (a, b) in
        read_f32s(&ex_l2, &stream, ex_ml2 / 4)
            .iter()
            .zip(read_f32s(&ex_l3, &stream, ex_ml2 / 4))
    {
        assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "ms l {a} vs {b}");
    }
    for (a, b) in
        read_f32s(&ex_ov2, &stream, ex_v2 / 4)
            .iter()
            .zip(read_f32s(&ex_ov3, &stream, ex_v2 / 4))
    {
        assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "ms v {a} vs {b}");
    }
    let mut non_unif_va = ex_v_aux.clone();
    non_unif_va[2 * ex_hd + ex_hd - 1] = 0.0;
    let non_unif_va_dev = ctx.upload(&f32s(&non_unif_va)).expect("nuva");
    let keep_ov = ctx.upload(&f32s(&vec![5.0f32; ex_v_b / 4])).expect("kov");
    let ex_sv = ctx.upload(&0u32.to_le_bytes()).expect("esv");
    ctx.derived_k2v1_attn_gqa_pages_with_mode(
        &stream,
        ex_shape,
        ex_pages,
        true,
        true,
        DerivedK2v1Data {
            q: ex_q_dev.range(0, ex_q_dev.bytes()).expect("q"),
            k_packed: ex_kp_dev.range(0, ex_kp_dev.bytes()).expect("kp"),
            k_inv8: ex_ki_dev.range(0, ex_ki_dev.bytes()).expect("ki"),
            k_aux: ex_ka_dev.range(0, ex_ka_dev.bytes()).expect("ka"),
            v_packed: ex_vp_dev.range(0, ex_vp_dev.bytes()).expect("vp"),
            v_inv8: ex_vi_dev.range(0, ex_vi_dev.bytes()).expect("vi"),
            v_aux: non_unif_va_dev
                .range(0, non_unif_va_dev.bytes())
                .expect("va"),
            out_m: ex_m1.range(0, ex_ml_b).expect("om"),
            out_l: ex_l1.range(0, ex_ml_b).expect("ol"),
            out_v: keep_ov.range(0, ex_v_b).expect("ov"),
            status: ex_sv.range(0, 4).expect("st"),
        },
    )
    .expect("exact rejects non-uniform V");
    assert_eq!(read_u32(&ex_sv, &stream), 4);
    assert!(
        read_f32s(&keep_ov, &stream, ex_v_b / 4)
            .iter()
            .all(|&v| v == 5.0)
    );
}

#[test]
#[ignore = "CUDA cold-DRAM 3-D multipage + 2-D nodiv merge sweep across 32K..256K"]
fn bench_cuda_derived_k2v1_xfamily_3d_32k_256k() {
    if !testkit::device_present("derived_k2v1_xfamily_3d bench") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let ev0 = ctx.event_timing().expect("ev0");
    let ev1 = ctx.event_timing().expect("ev1");
    let rows = 8192usize;
    let max_pages = 32usize;
    let max_sp = 64usize;
    for (hd, gqa) in [(256usize, 4usize), (256, 8), (128, 8), (128, 16)] {
        let tenant = [0x42u8; 32];
        let k_data = synth(rows * hd, 0x31 + hd as u32 + gqa as u32);
        let v_data = synth(rows * hd, 0x51 + hd as u32 + gqa as u32);
        let mk = mixed_metric(hd, 0x71 + hd as u32);
        let mv = mixed_metric(hd, 0x91 + hd as u32);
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
        let kp = store.get(&k_id).expect("get k");
        let vp = store.get(&v_id).expect("get v");
        let (k_inv8, k_aux) = kp.table_words();
        let (v_inv8, v_aux) = vp.table_words();
        let kp_one = u32s(kp.packed_rows());
        let vp_one = u32s(vp.packed_rows());
        let mut kp_all = Vec::with_capacity(max_pages * kp_one.len());
        let mut vp_all = Vec::with_capacity(max_pages * vp_one.len());
        for _ in 0..max_pages {
            kp_all.extend_from_slice(&kp_one);
            vp_all.extend_from_slice(&vp_one);
        }
        let q_dev = ctx.upload(&f32s(&synth(gqa * hd, 0x19))).expect("q");
        let kp_pool = ctx.upload(&kp_all).expect("kp");
        let vp_pool = ctx.upload(&vp_all).expect("vp");
        let ki_dev = ctx.upload(&i8s(k_inv8)).expect("ki");
        let ka_dev = ctx.upload(&f32s(k_aux)).expect("ka");
        let vi_dev = ctx.upload(&i8s(v_inv8)).expect("vi");
        let va_dev = ctx.upload(&f32s(v_aux)).expect("va");
        let om_dev = ctx.allocate(max_pages * gqa * max_sp * 4).expect("om");
        let ol_dev = ctx.allocate(max_pages * gqa * max_sp * 4).expect("ol");
        let ov_dev = ctx.allocate(max_pages * gqa * max_sp * hd * 4).expect("ov");
        let out_dev = ctx.allocate(gqa * hd * 4).expect("out");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
        let scale = (hd as f32).sqrt().recip();
        let packed_page_bytes = kp_one.len() + vp_one.len();
        let table_bytes = ki_dev.bytes() + ka_dev.bytes() + vi_dev.bytes() + va_dev.bytes();
        let f16_page = gqa * rows * hd * 4;

        let time_gpu = |reps: usize, f: &dyn Fn()| -> f64 {
            stream.record_timing(&ev0).expect("r0");
            for _ in 0..reps {
                f();
            }
            stream.record_timing(&ev1).expect("r1");
            stream.synchronize().expect("sync");
            ev0.elapsed_ms_since(&ev1).expect("elapsed") as f64 * 1e3 / reps as f64
        };

        let is_exact =
            k_aux[2 * hd..].iter().all(|&b| b == 2.0) && v_aux[2 * hd..].iter().all(|&b| b == 1.0);
        let modes: &[bool] = if is_exact { &[false, true] } else { &[false] };
        for &exact_mode in modes {
            let mut best = (f64::INFINITY, 4usize, 8usize);
            for tile_g in [2usize, 4, 8] {
                if tile_g > gqa {
                    continue;
                }
                for splits in [1usize, 2, 4, 8, 12, 16, 24, 32, 64] {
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
                    let ml_b = max_pages * gqa * splits * 4;
                    let run = || {
                        ctx.derived_k2v1_attn_gqa_pages_with_mode(
                            &stream,
                            s,
                            max_pages,
                            true,
                            exact_mode,
                            DerivedK2v1Data {
                                q: q_dev.range(0, q_dev.bytes()).expect("q"),
                                k_packed: kp_pool.range(0, kp_pool.bytes()).expect("kp"),
                                k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("ki"),
                                k_aux: ka_dev.range(0, ka_dev.bytes()).expect("ka"),
                                v_packed: vp_pool.range(0, vp_pool.bytes()).expect("vp"),
                                v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vi"),
                                v_aux: va_dev.range(0, va_dev.bytes()).expect("va"),
                                out_m: om_dev.range(0, ml_b).expect("om"),
                                out_l: ol_dev.range(0, ml_b).expect("ol"),
                                out_v: ov_dev.range(0, ml_b * hd).expect("ov"),
                                status: st_dev.range(0, 4).expect("st"),
                            },
                        )
                        .expect("launch");
                    };
                    run();
                    stream.synchronize().expect("w");
                    let us = time_gpu(6, &run);
                    if us < best.0 {
                        best = (us, tile_g, splits);
                    }
                }
            }
            let (_, best_tg, best_sp) = best;
            eprintln!(
                "CUDA_3D_BEST hd={hd:3} gqa={gqa:2} exact={exact_mode} tile_g={best_tg} splits={best_sp:2}"
            );
            for n_pages in [4usize, 8, 16, 32] {
                let s = DerivedK2v1GqaShape {
                    head_dim: hd,
                    rows,
                    k_row_words: kp.row_words(),
                    v_row_words: vp.row_words(),
                    n_splits: best_sp,
                    gqa_group: gqa,
                    tile_g: best_tg,
                    scale,
                };
                let ms = DerivedK2v1MergeShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages,
                    n_splits: best_sp,
                    sink_logit: 0.0,
                };
                let ml_b = n_pages * gqa * best_sp * 4;
                let run_attn = || {
                    ctx.derived_k2v1_attn_gqa_pages_with_mode(
                        &stream,
                        s,
                        n_pages,
                        true,
                        exact_mode,
                        DerivedK2v1Data {
                            q: q_dev.range(0, q_dev.bytes()).expect("q"),
                            k_packed: kp_pool.range(0, n_pages * kp_one.len()).expect("kp"),
                            k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("ki"),
                            k_aux: ka_dev.range(0, ka_dev.bytes()).expect("ka"),
                            v_packed: vp_pool.range(0, n_pages * vp_one.len()).expect("vp"),
                            v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vi"),
                            v_aux: va_dev.range(0, va_dev.bytes()).expect("va"),
                            out_m: om_dev.range(0, ml_b).expect("om"),
                            out_l: ol_dev.range(0, ml_b).expect("ol"),
                            out_v: ov_dev.range(0, ml_b * hd).expect("ov"),
                            status: st_dev.range(0, 4).expect("st"),
                        },
                    )
                    .expect("attn");
                };
                let run_merge = || {
                    ctx.derived_k2v1_merge(
                        &stream,
                        ms,
                        DerivedK2v1MergeData {
                            in_m: om_dev.range(0, ml_b).expect("im"),
                            in_l: ol_dev.range(0, ml_b).expect("il"),
                            in_v: ov_dev.range(0, ml_b * hd).expect("iv"),
                            out: out_dev.range(0, gqa * hd * 4).expect("out"),
                            status: st_dev.range(0, 4).expect("st"),
                        },
                    )
                    .expect("merge");
                };
                let run_both = || {
                    run_attn();
                    run_merge();
                };
                run_both();
                stream.synchronize().expect("wb");
                let reps = if n_pages >= 16 { 8usize } else { 16 };
                let mut a3 = [0.0f64; 3];
                let mut t3 = [0.0f64; 3];
                let mut m3 = [0.0f64; 3];
                for t in 0..3 {
                    a3[t] = time_gpu(reps, &run_attn);
                    t3[t] = time_gpu(reps, &run_both);
                    m3[t] = time_gpu(32, &run_merge);
                }
                a3.sort_by(f64::total_cmp);
                t3.sort_by(f64::total_cmp);
                m3.sort_by(f64::total_cmp);
                assert_eq!(read_u32(&st_dev, &stream), 0);
                assert!(
                    read_f32s(&out_dev, &stream, gqa * hd)
                        .iter()
                        .all(|v| v.is_finite())
                );
                let total_phys = n_pages * packed_page_bytes + table_bytes;
                let total_f16 = n_pages * f16_page;
                eprintln!(
                    "CUDA_3D_CTX hd={hd:3} gqa={gqa:2} exact={exact_mode} ctx={:6} p={n_pages:2} t={best_tg} s={best_sp:2} attn={:7.2}us total={:7.2}us(min={:.2},max={:.2}) merge_only={:6.2}us phys={:6.2}GB/s f16eq={:7.2}GB/s",
                    n_pages * rows,
                    a3[1],
                    t3[1],
                    t3[0],
                    t3[2],
                    m3[1],
                    (total_phys as f64 / 1e9) / (t3[1] / 1e6),
                    (total_f16 as f64 / 1e9) / (t3[1] / 1e6),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exact_sink_tail_combine_cpu(
    q: &[f32],
    k_f16: &[half::f16],
    v_f16: &[half::f16],
    pages: &[(
        &crate::family::step::derived_state::DerivedPage,
        &crate::family::step::derived_state::DerivedPage,
    )],
    kvh: usize,
    hkv: usize,
    gqa: usize,
    hd: usize,
    kv_len: usize,
    sink_exact: usize,
    sealed_rows: usize,
    scale: f32,
    sinks: Option<&[f32]>,
    proj: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; gqa * hd];
    let sink_end = if sealed_rows == 0 {
        0
    } else {
        sink_exact.min(kv_len)
    };
    let tail_start = if sealed_rows == 0 {
        0
    } else {
        sink_exact + sealed_rows
    };
    let ld = hkv * gqa * 2 * hd;
    for g in 0..gqa {
        let h = kvh * gqa + g;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut part =
            crate::family::step::derived_attention::AttentionPartial::new(hd).expect("partial");
        for r in (0..sink_end).chain(tail_start..kv_len) {
            let off = (r * hkv + kvh) * hd;
            let mut dot = 0.0f64;
            let mut v_row = Vec::with_capacity(hd);
            for d in 0..hd {
                dot += f64::from(qh[d]) * f64::from(k_f16[off + d].to_f32());
                v_row.push(f64::from(v_f16[off + d].to_f32()));
            }
            part.push(f64::from(scale) * dot, &v_row).expect("push");
        }
        for (kp, vp) in pages {
            let pp = linear_page_partial(
                kp,
                vp,
                &Query {
                    vector: qh,
                    scale: f64::from(scale),
                    bias: Bias {
                        table: &[],
                        extent: 0,
                        relative: &[],
                    },
                    position: kv_len as u64,
                },
                &[],
            )
            .expect("linear_page_partial");
            part.merge(&pp).expect("merge");
        }
        let finished = match sinks {
            Some(sk) if sk[h].is_finite() => part.finish(f64::from(sk[h])).expect("finish sink"),
            _ => part.finish(-1e30).expect("finish nosink"),
        };
        for d in 0..hd {
            let mut v = finished[d];
            if let Some(p) = proj {
                let gate = f64::from(p[h * 2 * hd + hd + d]);
                v *= 1.0 / (1.0 + (-gate).exp());
            }
            assert!(ld >= (h + 1) * 2 * hd);
            out[g * hd + d] = v as f32;
        }
    }
    out
}

#[test]
fn derived_exact_tail_and_merge_combine_parity_and_refusals() {
    if !crate::kernels::cuda::device_present("derived_exact_tail_and_merge_combine") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda");
    let stream = ctx.stream().expect("stream");
    let f16_bytes =
        |v: &[half::f16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };

    // Case 1: exact-only (n_pages=0) across hd=128/256, gqa=4/8, n_kv_head=2, exact_splits=1/8/64.
    for (hd, gqa, hkv, cache_rows, kv_len, ex_splits, use_sinks, use_gate) in [
        (
            128usize, 4usize, 2usize, 64usize, 45usize, 1usize, false, false,
        ),
        (128, 4, 2, 64, 45, 8, true, true),
        (256, 8, 2, 96, 80, 64, true, true),
    ] {
        let hq = hkv * gqa;
        let ld = hq * 2 * hd;
        let q: Vec<f32> = (0..hq * hd)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.25)
            .collect();
        let k_f16: Vec<half::f16> = (0..cache_rows * hkv * hd)
            .map(|i| half::f16::from_f32(((i as f32 * 0.13).cos()) * 0.5))
            .collect();
        let v_f16: Vec<half::f16> = (0..cache_rows * hkv * hd)
            .map(|i| half::f16::from_f32(((i as f32 * 0.19).sin()) * 0.5))
            .collect();
        let sinks: Vec<f32> = (0..hq).map(|h| -0.5 + 0.1 * h as f32).collect();
        let proj: Vec<f32> = (0..ld).map(|i| ((i as f32 * 0.07).sin()) * 2.0).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        let q_dev = ctx.upload(&f32s(&q)).expect("q");
        let k_dev = ctx.upload(&f16_bytes(&k_f16)).expect("k");
        let v_dev = ctx.upload(&f16_bytes(&v_f16)).expect("v");
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("kv_len");
        let ex_m = ctx.allocate(hkv * gqa * ex_splits * 4).expect("ex_m");
        let ex_l = ctx.allocate(hkv * gqa * ex_splits * 4).expect("ex_l");
        let ex_v = ctx.allocate(hkv * gqa * ex_splits * hd * 4).expect("ex_v");
        let sk_dev = ctx.upload(&f32s(&sinks)).expect("sinks");
        let pj_dev = ctx.upload(&f32s(&proj)).expect("proj");
        let out_dev = ctx.allocate(hq * hd * 4).expect("out");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");

        ctx.derived_exact_tail(
            &stream,
            DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: 4,
                sealed_rows: 0,
                n_splits: ex_splits,
                scale,
            },
            DerivedExactTailData {
                q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                k_cache: k_dev.range(0, k_dev.bytes()).expect("kr"),
                v_cache: v_dev.range(0, v_dev.bytes()).expect("vr"),
                kv_len: kv_len_dev.range(0, 4).expect("lr"),
                out_m: ex_m.range(0, ex_m.bytes()).expect("mr"),
                out_l: ex_l.range(0, ex_l.bytes()).expect("lr2"),
                out_v: ex_v.range(0, ex_v.bytes()).expect("vr2"),
                status: st_dev.range(0, 4).expect("sr"),
            },
        )
        .expect("exact tail");
        for kvh in 0..hkv {
            let ex_ml_bytes = gqa * ex_splits * 4;
            let ex_v_bytes = ex_ml_bytes * hd;
            ctx.derived_k2v1_merge_combine(
                &stream,
                DerivedK2v1MergeCombineShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages: 0,
                    n_splits: 0,
                    exact_splits: ex_splits,
                    head_base: kvh * gqa,
                    ld,
                },
                DerivedK2v1MergeCombineData {
                    drv_m: None,
                    drv_l: None,
                    drv_v: None,
                    ex_m: ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("em"),
                    ex_l: ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("el"),
                    ex_v: ex_v.range(kvh * ex_v_bytes, ex_v_bytes).expect("ev"),
                    sinks: use_sinks.then(|| sk_dev.range(kvh * gqa * 4, gqa * 4).expect("sk")),
                    proj: use_gate.then(|| pj_dev.range(0, ld * 4).expect("pj")),
                    out: out_dev.range(kvh * gqa * hd * 4, gqa * hd * 4).expect("o"),
                    status: st_dev.range(0, 4).expect("st"),
                },
            )
            .expect("merge combine");
        }
        assert_eq!(read_u32(&st_dev, &stream), 0);
        let got = read_f32s(&out_dev, &stream, hq * hd);
        for kvh in 0..hkv {
            let want = exact_sink_tail_combine_cpu(
                &q,
                &k_f16,
                &v_f16,
                &[],
                kvh,
                hkv,
                gqa,
                hd,
                kv_len,
                4,
                0,
                scale,
                use_sinks.then_some(sinks.as_slice()),
                use_gate.then_some(proj.as_slice()),
            );
            let max_err = got[kvh * gqa * hd..(kvh + 1) * gqa * hd]
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "exact-only hd={hd} kvh={kvh} max_err={max_err}"
            );
        }
    }

    // Case 2: combined DerivedStore K4V4 pages + exact sink (0..4) + exact tail + sinks + gate on kvh=1.
    let (hd, gqa, hkv, chunk, sink_exact, n_pages, tail_len, drv_splits, ex_splits) = (
        128usize, 4usize, 2usize, 64usize, 4usize, 2usize, 13usize, 4usize, 8usize,
    );
    let sealed_rows = n_pages * chunk;
    let kv_len = sink_exact + sealed_rows + tail_len;
    let cache_rows = kv_len + 8;
    let hq = hkv * gqa;
    let ld = hq * 2 * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let kvh = 1usize;
    let q: Vec<f32> = (0..hq * hd)
        .map(|i| ((i as f32 * 0.29).sin()) * 0.3)
        .collect();
    let k_f16: Vec<half::f16> = (0..cache_rows * hkv * hd)
        .map(|i| half::f16::from_f32(((i as f32 * 0.17).cos()) * 0.6))
        .collect();
    let v_f16: Vec<half::f16> = (0..cache_rows * hkv * hd)
        .map(|i| half::f16::from_f32(((i as f32 * 0.23).sin()) * 0.6))
        .collect();
    let sinks: Vec<f32> = (0..hq).map(|h| 0.25 - 0.15 * h as f32).collect();
    let proj: Vec<f32> = (0..ld).map(|i| ((i as f32 * 0.11).cos()) * 1.5).collect();

    let mut k_f32 = vec![0.0f32; cache_rows * hkv * hd];
    let mut v_f32 = vec![0.0f32; cache_rows * hkv * hd];
    for i in 0..k_f16.len() {
        k_f32[i] = k_f16[i].to_f32();
        v_f32[i] = v_f16[i].to_f32();
    }
    let mut store = DerivedStore::new(
        Arc::new(Quota::new(0, 64 << 20)),
        [0x5A; 32],
        CodecConfig {
            chunk_rows: chunk,
            key_bits: 4,
            value_bits: 4,
        },
    );
    let metric: Vec<f64> = (0..hd * hd)
        .map(|i| if i / hd == i % hd { 1.0 } else { 0.0 })
        .collect();
    let mut ids = Vec::new();
    let k_view = PlaneView {
        floats: &k_f32,
        stride: hkv * hd,
        row_width: hd,
    };
    let v_view = PlaneView {
        floats: &v_f32,
        stride: hkv * hd,
        row_width: hd,
    };
    for p in 0..n_pages {
        let first = sink_exact + p * chunk;
        let kid = store
            .fit(
                PageKey {
                    tenant: [0x5A; 32],
                    slot: 0,
                    visit: 0,
                    kv_head: kvh,
                    plane: Plane::Key,
                    first_row: first as u64,
                    rows: chunk,
                },
                k_view,
                kv_len,
                &metric,
            )
            .expect("fit k");
        let vid = store
            .fit(
                PageKey {
                    tenant: [0x5A; 32],
                    slot: 0,
                    visit: 0,
                    kv_head: kvh,
                    plane: Plane::Value,
                    first_row: first as u64,
                    rows: chunk,
                },
                v_view,
                kv_len,
                &metric,
            )
            .expect("fit v");
        ids.push((kid, vid));
    }
    let page_refs: Vec<_> = ids
        .iter()
        .map(|(ki, vi)| (store.get(ki).expect("kp"), store.get(vi).expect("vp")))
        .collect();
    let batch =
        crate::family::step::derived_attention::page_batch::DerivedPageBatch::pack(&page_refs)
            .expect("pack");

    let q_dev = ctx.upload(&f32s(&q)).expect("q");
    let k_dev = ctx.upload(&f16_bytes(&k_f16)).expect("k");
    let v_dev = ctx.upload(&f16_bytes(&v_f16)).expect("v");
    let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("kv_len");
    let kp_dev = ctx.upload(&u32s(&batch.k_packed)).expect("kp");
    let ki_dev = ctx.upload(&i8s(&batch.k_inv8)).expect("ki");
    let ka_dev = ctx.upload(&f32s(&batch.k_aux)).expect("ka");
    let vp_dev = ctx.upload(&u32s(&batch.v_packed)).expect("vp");
    let vi_dev = ctx.upload(&i8s(&batch.v_inv8)).expect("vi");
    let va_dev = ctx.upload(&f32s(&batch.v_aux)).expect("va");
    let total_drv = n_pages * gqa * drv_splits;
    let dm_dev = ctx.allocate(total_drv * 4).expect("dm");
    let dl_dev = ctx.allocate(total_drv * 4).expect("dl");
    let dv_dev = ctx.allocate(total_drv * hd * 4).expect("dv");
    let ex_m = ctx.allocate(hkv * gqa * ex_splits * 4).expect("ex_m");
    let ex_l = ctx.allocate(hkv * gqa * ex_splits * 4).expect("ex_l");
    let ex_v = ctx.allocate(hkv * gqa * ex_splits * hd * 4).expect("ex_v");
    let sk_dev = ctx.upload(&f32s(&sinks)).expect("sinks");
    let pj_dev = ctx.upload(&f32s(&proj)).expect("proj");
    let out_dev = ctx.upload(&f32s(&vec![-7.0f32; gqa * hd])).expect("out");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");

    ctx.derived_k2v1_attn_gqa_pages_with_mode(
        &stream,
        DerivedK2v1GqaShape {
            head_dim: hd,
            rows: chunk,
            k_row_words: batch.k_row_words,
            v_row_words: batch.v_row_words,
            n_splits: drv_splits,
            gqa_group: gqa,
            tile_g: 4,
            scale,
        },
        n_pages,
        batch.table_shared,
        batch.exact_k2v1,
        DerivedK2v1Data {
            q: q_dev.range(kvh * gqa * hd * 4, gqa * hd * 4).expect("qh"),
            k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kp"),
            k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("ki"),
            k_aux: ka_dev.range(0, ka_dev.bytes()).expect("ka"),
            v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vp"),
            v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vi"),
            v_aux: va_dev.range(0, va_dev.bytes()).expect("va"),
            out_m: dm_dev.range(0, dm_dev.bytes()).expect("dm"),
            out_l: dl_dev.range(0, dl_dev.bytes()).expect("dl"),
            out_v: dv_dev.range(0, dv_dev.bytes()).expect("dv"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("drv launch");
    ctx.derived_exact_tail(
        &stream,
        DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact,
            sealed_rows,
            n_splits: ex_splits,
            scale,
        },
        DerivedExactTailData {
            q: q_dev.range(0, q_dev.bytes()).expect("q"),
            k_cache: k_dev.range(0, k_dev.bytes()).expect("k"),
            v_cache: v_dev.range(0, v_dev.bytes()).expect("v"),
            kv_len: kv_len_dev.range(0, 4).expect("kl"),
            out_m: ex_m.range(0, ex_m.bytes()).expect("em"),
            out_l: ex_l.range(0, ex_l.bytes()).expect("el"),
            out_v: ex_v.range(0, ex_v.bytes()).expect("ev"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("tail launch");
    let ex_ml_bytes = gqa * ex_splits * 4;
    let ex_v_bytes = ex_ml_bytes * hd;
    let combine_shape = DerivedK2v1MergeCombineShape {
        head_dim: hd,
        gqa_group: gqa,
        n_pages,
        n_splits: drv_splits,
        exact_splits: ex_splits,
        head_base: kvh * gqa,
        ld,
    };
    ctx.derived_k2v1_merge_combine(
        &stream,
        combine_shape,
        DerivedK2v1MergeCombineData {
            drv_m: Some(dm_dev.range(0, dm_dev.bytes()).expect("dm")),
            drv_l: Some(dl_dev.range(0, dl_dev.bytes()).expect("dl")),
            drv_v: Some(dv_dev.range(0, dv_dev.bytes()).expect("dv")),
            ex_m: ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("em"),
            ex_l: ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("el"),
            ex_v: ex_v.range(kvh * ex_v_bytes, ex_v_bytes).expect("ev"),
            sinks: Some(sk_dev.range(kvh * gqa * 4, gqa * 4).expect("sk")),
            proj: Some(pj_dev.range(0, ld * 4).expect("pj")),
            out: out_dev.range(0, gqa * hd * 4).expect("out"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("combine");
    assert_eq!(read_u32(&st_dev, &stream), 0);
    let got = read_f32s(&out_dev, &stream, gqa * hd);
    let want = exact_sink_tail_combine_cpu(
        &q,
        &k_f16,
        &v_f16,
        &page_refs,
        kvh,
        hkv,
        gqa,
        hd,
        kv_len,
        sink_exact,
        sealed_rows,
        scale,
        Some(sinks.as_slice()),
        Some(proj.as_slice()),
    );
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "combined k4v4 max_err={max_err}");

    // Asymmetric (Some(sinks), None) and (None, Some(proj)) combined parity checks.
    for (label, use_sk, use_pj) in [("sinks_only", true, false), ("proj_only", false, true)] {
        st_dev
            .write_at(&stream, 0, &0u32.to_le_bytes())
            .expect("clr st asym");
        ctx.derived_k2v1_merge_combine(
            &stream,
            combine_shape,
            DerivedK2v1MergeCombineData {
                drv_m: Some(dm_dev.range(0, dm_dev.bytes()).expect("dm")),
                drv_l: Some(dl_dev.range(0, dl_dev.bytes()).expect("dl")),
                drv_v: Some(dv_dev.range(0, dv_dev.bytes()).expect("dv")),
                ex_m: ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("em"),
                ex_l: ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("el"),
                ex_v: ex_v.range(kvh * ex_v_bytes, ex_v_bytes).expect("ev"),
                sinks: use_sk.then(|| sk_dev.range(kvh * gqa * 4, gqa * 4).expect("sk")),
                proj: use_pj.then(|| pj_dev.range(0, ld * 4).expect("pj")),
                out: out_dev.range(0, gqa * hd * 4).expect("out"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .expect("asym combine");
        assert_eq!(read_u32(&st_dev, &stream), 0, "asym={label}");
        let got_a = read_f32s(&out_dev, &stream, gqa * hd);
        let want_a = exact_sink_tail_combine_cpu(
            &q,
            &k_f16,
            &v_f16,
            &page_refs,
            kvh,
            hkv,
            gqa,
            hd,
            kv_len,
            sink_exact,
            sealed_rows,
            scale,
            use_sk.then_some(sinks.as_slice()),
            use_pj.then_some(proj.as_slice()),
        );
        let err_a = got_a
            .iter()
            .zip(&want_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_a < 1e-4, "asym={label} max_err={err_a}");
    }

    // Empty exact tail (sink_exact=0, kv_len=sealed_rows): all exact splits emit (-inf, 0).
    let mut store0 = DerivedStore::new(
        Arc::new(Quota::new(0, 64 << 20)),
        [0x5B; 32],
        CodecConfig {
            chunk_rows: chunk,
            key_bits: 4,
            value_bits: 4,
        },
    );
    let mut ids0 = Vec::new();
    for p in 0..n_pages {
        let first = p * chunk;
        let kid = store0
            .fit(
                PageKey {
                    tenant: [0x5B; 32],
                    slot: 0,
                    visit: 0,
                    kv_head: kvh,
                    plane: Plane::Key,
                    first_row: first as u64,
                    rows: chunk,
                },
                k_view,
                sealed_rows,
                &metric,
            )
            .expect("fit0 k");
        let vid = store0
            .fit(
                PageKey {
                    tenant: [0x5B; 32],
                    slot: 0,
                    visit: 0,
                    kv_head: kvh,
                    plane: Plane::Value,
                    first_row: first as u64,
                    rows: chunk,
                },
                v_view,
                sealed_rows,
                &metric,
            )
            .expect("fit0 v");
        ids0.push((kid, vid));
    }
    let refs0: Vec<_> = ids0
        .iter()
        .map(|(ki, vi)| (store0.get(ki).expect("kp0"), store0.get(vi).expect("vp0")))
        .collect();
    let batch0 = crate::family::step::derived_attention::page_batch::DerivedPageBatch::pack(&refs0)
        .expect("pack0");
    let kp0 = ctx.upload(&u32s(&batch0.k_packed)).expect("kp0");
    let ki0 = ctx.upload(&i8s(&batch0.k_inv8)).expect("ki0");
    let ka0 = ctx.upload(&f32s(&batch0.k_aux)).expect("ka0");
    let vp0 = ctx.upload(&u32s(&batch0.v_packed)).expect("vp0");
    let vi0 = ctx.upload(&i8s(&batch0.v_inv8)).expect("vi0");
    let va0 = ctx.upload(&f32s(&batch0.v_aux)).expect("va0");
    let kl0_dev = ctx
        .upload(&(sealed_rows as i32).to_le_bytes())
        .expect("kl0");
    st_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clr st0");
    ctx.derived_k2v1_attn_gqa_pages_with_mode(
        &stream,
        DerivedK2v1GqaShape {
            head_dim: hd,
            rows: chunk,
            k_row_words: batch0.k_row_words,
            v_row_words: batch0.v_row_words,
            n_splits: drv_splits,
            gqa_group: gqa,
            tile_g: 4,
            scale,
        },
        n_pages,
        batch0.table_shared,
        batch0.exact_k2v1,
        DerivedK2v1Data {
            q: q_dev.range(kvh * gqa * hd * 4, gqa * hd * 4).expect("qh0"),
            k_packed: kp0.range(0, kp0.bytes()).expect("kp0"),
            k_inv8: ki0.range(0, ki0.bytes()).expect("ki0"),
            k_aux: ka0.range(0, ka0.bytes()).expect("ka0"),
            v_packed: vp0.range(0, vp0.bytes()).expect("vp0"),
            v_inv8: vi0.range(0, vi0.bytes()).expect("vi0"),
            v_aux: va0.range(0, va0.bytes()).expect("va0"),
            out_m: dm_dev.range(0, dm_dev.bytes()).expect("dm0"),
            out_l: dl_dev.range(0, dl_dev.bytes()).expect("dl0"),
            out_v: dv_dev.range(0, dv_dev.bytes()).expect("dv0"),
            status: st_dev.range(0, 4).expect("st0"),
        },
    )
    .expect("drv0");
    ctx.derived_exact_tail(
        &stream,
        DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact: 0,
            sealed_rows,
            n_splits: ex_splits,
            scale,
        },
        DerivedExactTailData {
            q: q_dev.range(0, q_dev.bytes()).expect("q0"),
            k_cache: k_dev.range(0, k_dev.bytes()).expect("k0"),
            v_cache: v_dev.range(0, v_dev.bytes()).expect("v0"),
            kv_len: kl0_dev.range(0, 4).expect("kl0"),
            out_m: ex_m.range(0, ex_m.bytes()).expect("em0"),
            out_l: ex_l.range(0, ex_l.bytes()).expect("el0"),
            out_v: ex_v.range(0, ex_v.bytes()).expect("ev0"),
            status: st_dev.range(0, 4).expect("st0"),
        },
    )
    .expect("empty tail");
    ctx.derived_k2v1_merge_combine(
        &stream,
        combine_shape,
        DerivedK2v1MergeCombineData {
            drv_m: Some(dm_dev.range(0, dm_dev.bytes()).expect("dm0")),
            drv_l: Some(dl_dev.range(0, dl_dev.bytes()).expect("dl0")),
            drv_v: Some(dv_dev.range(0, dv_dev.bytes()).expect("dv0")),
            ex_m: ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("em0"),
            ex_l: ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("el0"),
            ex_v: ex_v.range(kvh * ex_v_bytes, ex_v_bytes).expect("ev0"),
            sinks: None,
            proj: None,
            out: out_dev.range(0, gqa * hd * 4).expect("out0"),
            status: st_dev.range(0, 4).expect("st0"),
        },
    )
    .expect("combine empty tail");
    assert_eq!(read_u32(&st_dev, &stream), 0);
    let got0 = read_f32s(&out_dev, &stream, gqa * hd);
    let want0 = exact_sink_tail_combine_cpu(
        &q,
        &k_f16,
        &v_f16,
        &refs0,
        kvh,
        hkv,
        gqa,
        hd,
        sealed_rows,
        0,
        sealed_rows,
        scale,
        None,
        None,
    );
    let err0 = got0
        .iter()
        .zip(&want0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err0 < 1e-4, "empty-tail k4v4 max_err={err0}");

    // Negative controls: invalid kv_len, NaN q, NaN k_cache, NaN sink, NaN gate leave affected
    // output CTAs untouched at sentinel -9.0 (nan_sink poisons head 0 -> [..hd]; nan_gate poisons
    // tile (0, 0) -> [..32]; whole-head failures keep all gqa * hd untouched).
    for (case_name, bad_kl, bad_q, bad_k, bad_sk, bad_gate, check_len) in [
        (
            "sealed_gt_kvlen",
            (sink_exact + sealed_rows - 1) as i32,
            false,
            false,
            false,
            false,
            gqa * hd,
        ),
        ("kvlen_zero", 0, false, false, false, false, gqa * hd),
        ("nan_q", kv_len as i32, true, false, false, false, gqa * hd),
        ("nan_k", kv_len as i32, false, true, false, false, gqa * hd),
        ("nan_sink", kv_len as i32, false, false, true, false, hd),
        ("nan_gate", kv_len as i32, false, false, false, true, 32),
    ] {
        st_dev
            .write_at(&stream, 0, &0u32.to_le_bytes())
            .expect("clr st");
        out_dev
            .write_at(&stream, 0, &f32s(&vec![-9.0f32; gqa * hd]))
            .expect("sentinel");
        let kl_buf = ctx.upload(&bad_kl.to_le_bytes()).expect("bkl");
        let mut q_v = q.clone();
        if bad_q {
            q_v[kvh * gqa * hd + 5] = f32::NAN;
        }
        let q_b = ctx.upload(&f32s(&q_v)).expect("bq");
        let mut k_v = k_f16.clone();
        if bad_k {
            k_v[kvh * hd + 3] = half::f16::NAN;
        }
        let k_b = ctx.upload(&f16_bytes(&k_v)).expect("bk");
        let mut sk_v = sinks.clone();
        if bad_sk {
            sk_v[kvh * gqa] = f32::NAN;
        }
        let sk_b = ctx.upload(&f32s(&sk_v)).expect("bsk");
        let mut pj_v = proj.clone();
        if bad_gate {
            pj_v[kvh * gqa * 2 * hd + hd] = f32::NAN;
        }
        let pj_b = ctx.upload(&f32s(&pj_v)).expect("bpj");
        ctx.derived_exact_tail(
            &stream,
            DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact,
                sealed_rows,
                n_splits: ex_splits,
                scale,
            },
            DerivedExactTailData {
                q: q_b.range(0, q_b.bytes()).expect("q"),
                k_cache: k_b.range(0, k_b.bytes()).expect("k"),
                v_cache: v_dev.range(0, v_dev.bytes()).expect("v"),
                kv_len: kl_buf.range(0, 4).expect("kl"),
                out_m: ex_m.range(0, ex_m.bytes()).expect("em"),
                out_l: ex_l.range(0, ex_l.bytes()).expect("el"),
                out_v: ex_v.range(0, ex_v.bytes()).expect("ev"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .expect("neg tail");
        ctx.derived_k2v1_merge_combine(
            &stream,
            combine_shape,
            DerivedK2v1MergeCombineData {
                drv_m: Some(dm_dev.range(0, dm_dev.bytes()).expect("dm")),
                drv_l: Some(dl_dev.range(0, dl_dev.bytes()).expect("dl")),
                drv_v: Some(dv_dev.range(0, dv_dev.bytes()).expect("dv")),
                ex_m: ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("em"),
                ex_l: ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("el"),
                ex_v: ex_v.range(kvh * ex_v_bytes, ex_v_bytes).expect("ev"),
                sinks: Some(sk_b.range(kvh * gqa * 4, gqa * 4).expect("sk")),
                proj: Some(pj_b.range(0, ld * 4).expect("pj")),
                out: out_dev.range(0, gqa * hd * 4).expect("out"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .expect("neg combine");
        assert_eq!(read_u32(&st_dev, &stream), 4, "case={case_name}");
        let post = read_f32s(&out_dev, &stream, gqa * hd);
        assert!(
            post[..check_len].iter().all(|&v| v == -9.0),
            "case={case_name} corrupted out[..{check_len}]"
        );
    }

    // Rust-side refusal checks.
    assert!(
        ctx.derived_k2v1_merge_combine(
            &stream,
            DerivedK2v1MergeCombineShape {
                n_pages: 0,
                n_splits: 1,
                ..combine_shape
            },
            DerivedK2v1MergeCombineData {
                drv_m: None,
                drv_l: None,
                drv_v: None,
                ex_m: ex_m.range(0, ex_ml_bytes).expect("em"),
                ex_l: ex_l.range(0, ex_ml_bytes).expect("el"),
                ex_v: ex_v.range(0, ex_v_bytes).expect("ev"),
                sinks: None,
                proj: None,
                out: out_dev.range(0, gqa * hd * 4).expect("out"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
    assert!(
        ctx.derived_k2v1_merge_combine(
            &stream,
            DerivedK2v1MergeCombineShape {
                ld: 4,
                ..combine_shape
            },
            DerivedK2v1MergeCombineData {
                drv_m: Some(dm_dev.range(0, dm_dev.bytes()).expect("dm")),
                drv_l: Some(dl_dev.range(0, dl_dev.bytes()).expect("dl")),
                drv_v: Some(dv_dev.range(0, dv_dev.bytes()).expect("dv")),
                ex_m: ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("em"),
                ex_l: ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes).expect("el"),
                ex_v: ex_v.range(kvh * ex_v_bytes, ex_v_bytes).expect("ev"),
                sinks: None,
                proj: Some(pj_dev.range(0, ld * 4).expect("pj")),
                out: out_dev.range(0, gqa * hd * 4).expect("out"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
}

#[test]
fn derived_q_gram_parity_accumulate_and_refusals() {
    if !crate::kernels::cuda::device_present("derived_q_gram_parity_accumulate_and_refusals") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hkv, gqa, hd) = (2usize, 4usize, 64usize);
    let hq = hkv * gqa;
    let tri_len = hd * (hd + 1) / 2;

    let make_q = |n_rows: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((s >> 33) as i32) as f32) / 1_073_741_824.0
        };
        (0..n_rows * hq * hd).map(|_| next()).collect()
    };

    let cpu_accum = |dst: &mut [f64], q: &[f32], n_rows: usize, sample_cap: usize| {
        let samples = if sample_cap == 0 {
            n_rows
        } else {
            n_rows.min(sample_cap)
        };
        for s in 0..samples {
            let r = if samples == 1 {
                n_rows - 1
            } else {
                (s * (n_rows - 1)) / (samples - 1)
            };
            for kvh in 0..hkv {
                for g in 0..gqa {
                    let base = (r * hq + kvh * gqa + g) * hd;
                    let qh = &q[base..base + hd];
                    let tri = &mut dst[kvh * tri_len..(kvh + 1) * tri_len];
                    let mut off = 0usize;
                    for i in 0..hd {
                        for j in i..hd {
                            tri[off] += f64::from(qh[i]) * f64::from(qh[j]);
                            off += 1;
                        }
                    }
                }
            }
        }
    };

    let read_f64s = |buf: &crate::kernels::cuda::DeviceBuffer, n: usize| -> Vec<f64> {
        let mut raw = vec![0u8; n * 8];
        buf.read_at(&stream, 0, &mut raw).expect("read f64");
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    };

    // Start from poisoned NaN bytes to prove zero_first=true overwrites without memset.
    let nan_bytes: Vec<u8> = std::iter::repeat_n(f64::NAN.to_le_bytes(), hkv * tri_len)
        .flatten()
        .collect();
    let gram_dev = ctx.upload(&nan_bytes).expect("gram");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let mut want = vec![0.0f64; hkv * tri_len];

    // Chunk 1: n_rows=11, sample_cap=3, zero_first=true.
    let q1 = make_q(11, 0x1234_5678);
    let q1_dev = ctx.upload(&f32s(&q1)).expect("q1");
    ctx.derived_q_gram(
        &stream,
        DerivedQGramShape {
            n_rows: 11,
            sample_cap: 3,
            n_kv_head: hkv,
            gqa_group: gqa,
            head_dim: hd,
            zero_first: true,
        },
        DerivedQGramData {
            q: q1_dev.range(0, q1_dev.bytes()).expect("q1"),
            q_gram: gram_dev.range(0, gram_dev.bytes()).expect("g"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("chunk1");
    cpu_accum(&mut want, &q1, 11, 3);

    // Chunk 2: n_rows=1, sample_cap=256, zero_first=false (accumulate).
    let q2 = make_q(1, 0x9ABC_DEF0);
    let q2_dev = ctx.upload(&f32s(&q2)).expect("q2");
    ctx.derived_q_gram(
        &stream,
        DerivedQGramShape {
            n_rows: 1,
            sample_cap: 256,
            n_kv_head: hkv,
            gqa_group: gqa,
            head_dim: hd,
            zero_first: false,
        },
        DerivedQGramData {
            q: q2_dev.range(0, q2_dev.bytes()).expect("q2"),
            q_gram: gram_dev.range(0, gram_dev.bytes()).expect("g"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("chunk2");
    cpu_accum(&mut want, &q2, 1, 256);

    // Chunk 3: n_rows=5, sample_cap=0 (all rows), zero_first=false.
    let q3 = make_q(5, 0xCAFE_BABE);
    let q3_dev = ctx.upload(&f32s(&q3)).expect("q3");
    ctx.derived_q_gram(
        &stream,
        DerivedQGramShape {
            n_rows: 5,
            sample_cap: 0,
            n_kv_head: hkv,
            gqa_group: gqa,
            head_dim: hd,
            zero_first: false,
        },
        DerivedQGramData {
            q: q3_dev.range(0, q3_dev.bytes()).expect("q3"),
            q_gram: gram_dev.range(0, gram_dev.bytes()).expect("g"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("chunk3");
    cpu_accum(&mut want, &q3, 5, 0);

    assert_eq!(read_u32(&st_dev, &stream), 0);
    let got = read_f64s(&gram_dev, hkv * tri_len);
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-10, "derived_q_gram max_err={max_err}");

    // Non-finite input poisons status (bit 4) without corrupting q_gram.
    let mut q_nan = q3;
    q_nan[hq * hd + hd - 1] = f32::NAN;
    let q_nan_dev = ctx.upload(&f32s(&q_nan)).expect("q_nan");
    ctx.derived_q_gram(
        &stream,
        DerivedQGramShape {
            n_rows: 5,
            sample_cap: 0,
            n_kv_head: hkv,
            gqa_group: gqa,
            head_dim: hd,
            zero_first: false,
        },
        DerivedQGramData {
            q: q_nan_dev.range(0, q_nan_dev.bytes()).expect("qn"),
            q_gram: gram_dev.range(0, gram_dev.bytes()).expect("g"),
            status: st_dev.range(0, 4).expect("st"),
        },
    )
    .expect("nan launch");
    assert_eq!(read_u32(&st_dev, &stream) & 4, 4);

    // Invalid shape / alignment refusals.
    assert!(
        ctx.derived_q_gram(
            &stream,
            DerivedQGramShape {
                n_rows: 5,
                sample_cap: 257,
                n_kv_head: hkv,
                gqa_group: gqa,
                head_dim: hd,
                zero_first: true,
            },
            DerivedQGramData {
                q: q3_dev.range(0, q3_dev.bytes()).expect("q"),
                q_gram: gram_dev.range(0, gram_dev.bytes()).expect("g"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
    assert!(
        ctx.derived_q_gram(
            &stream,
            DerivedQGramShape {
                n_rows: 5,
                sample_cap: 0,
                n_kv_head: hkv,
                gqa_group: gqa,
                head_dim: 48,
                zero_first: true,
            },
            DerivedQGramData {
                q: q3_dev.range(0, q3_dev.bytes()).expect("q"),
                q_gram: gram_dev.range(0, gram_dev.bytes()).expect("g"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
    let unaligned_g = ctx.allocate(hkv * tri_len * 8 + 4).expect("ug");
    assert!(
        ctx.derived_q_gram(
            &stream,
            DerivedQGramShape {
                n_rows: 5,
                sample_cap: 0,
                n_kv_head: hkv,
                gqa_group: gqa,
                head_dim: hd,
                zero_first: true,
            },
            DerivedQGramData {
                q: q3_dev.range(0, q3_dev.bytes()).expect("q"),
                q_gram: unaligned_g.range(4, hkv * tri_len * 8).expect("ug4"),
                status: st_dev.range(0, 4).expect("st"),
            },
        )
        .is_err()
    );
}

#[test]
fn derived_kv_seal_kernels_match_kvq_codec_and_refuse_bad_inputs() {
    if !crate::kernels::cuda::device_present(
        "derived_kv_seal_kernels_match_kvq_codec_and_refuse_bad_inputs",
    ) {
        return;
    }
    use crate::family::kvq_codec::{
        self, Table, encode, fit, pack_perm, pack_rows, pack_words, unpack_rows,
    };

    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hkv, hd, first_row, n_rows, cache_rows) = (2usize, 64usize, 5usize, 128usize, 140usize);
    let tri_len = hd * (hd + 1) / 2;

    let mut seed = 0x51C0_FFEE_2026_1221u64;
    let mut next_f16 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = (((seed >> 33) as i32) as f32) / 1_073_741_824.0;
        half::f16::from_f32(v)
    };
    let k_f16: Vec<half::f16> = (0..cache_rows * hkv * hd).map(|_| next_f16()).collect();
    let v_f16: Vec<half::f16> = (0..cache_rows * hkv * hd).map(|_| next_f16()).collect();
    let k_dev = ctx.upload(&f16_bytes(&k_f16)).expect("k_dev");
    let v_dev = ctx.upload(&f16_bytes(&v_f16)).expect("v_dev");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let win = DerivedKvWindowShape {
        first_row,
        n_rows,
        cache_rows,
        n_kv_head: hkv,
        head_dim: hd,
        ring_mode: false,
    };

    let read_f64s = |buf: &crate::kernels::cuda::DeviceBuffer, n: usize| -> Vec<f64> {
        let mut raw = vec![0u8; n * 8];
        buf.read_at(&stream, 0, &mut raw).expect("read f64");
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    };
    let read_u32s = |buf: &crate::kernels::cuda::DeviceBuffer, n: usize| -> Vec<u32> {
        let mut raw = vec![0u8; n * 4];
        buf.read_at(&stream, 0, &mut raw).expect("read u32");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    };
    let u16_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let mut metric = vec![0.0f64; hd * hd];
    for i in 0..hd {
        metric[i * hd + i] = 1.0;
    }

    for (label, is_v, avg_bits, dev_buf, host_f16) in [
        ("k2", false, 2.0f32, &k_dev, &k_f16),
        ("v1", true, 1.0f32, &v_dev, &v_f16),
        ("k4", false, 4.0f32, &k_dev, &k_f16),
        ("v4", true, 4.0f32, &v_dev, &v_f16),
    ] {
        st_dev
            .write_at(&stream, 0, &0u32.to_le_bytes())
            .expect("clr st");
        let mu_dev = ctx.allocate(hkv * hd * 8).expect("mu");
        let cov_dev = ctx.allocate(hkv * tri_len * 8).expect("cov");
        ctx.derived_kv_mu(
            &stream,
            win,
            dev_buf.range(0, dev_buf.bytes()).expect("kv"),
            mu_dev.range(0, mu_dev.bytes()).expect("mu"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("mu launch");
        ctx.derived_kv_cov(
            &stream,
            win,
            dev_buf.range(0, dev_buf.bytes()).expect("kv"),
            mu_dev.range(0, mu_dev.bytes()).expect("mu"),
            cov_dev.range(0, cov_dev.bytes()).expect("cov"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("cov launch");
        assert_eq!(read_u32(&st_dev, &stream), 0, "{label} moments status");
        let gpu_mu = read_f64s(&mu_dev, hkv * hd);
        let gpu_cov = read_f64s(&cov_dev, hkv * tri_len);

        let mut all_mu_f32 = Vec::with_capacity(hkv * hd);
        let mut all_fwd = Vec::with_capacity(hkv * hd * hd);
        let mut all_step = Vec::with_capacity(hkv * hd);
        let mut all_bits = Vec::with_capacity(hkv * hd);
        let mut all_perm = Vec::with_capacity(hkv * hd);
        let mut all_gden = Vec::with_capacity(hkv);
        let mut tables = Vec::with_capacity(hkv);
        let mut host_rows_all = Vec::with_capacity(hkv);

        for kvh in 0..hkv {
            let mut rows = Vec::with_capacity(n_rows * hd);
            for r in 0..n_rows {
                let base = ((first_row + r) * hkv + kvh) * hd;
                for d in 0..hd {
                    rows.push(host_f16[base + d].to_f32());
                }
            }
            let mut cpu_mu = vec![0.0f64; hd];
            for r in 0..n_rows {
                for d in 0..hd {
                    cpu_mu[d] += f64::from(rows[r * hd + d]);
                }
            }
            for d in &mut cpu_mu {
                *d /= n_rows as f64;
            }
            let max_mu_err = (0..hd)
                .map(|d| (gpu_mu[kvh * hd + d] - cpu_mu[d]).abs())
                .fold(0.0f64, f64::max);
            assert!(max_mu_err < 1e-10, "{label} h{kvh} mu err={max_mu_err}");

            let mut off = 0usize;
            let mut max_cov_err = 0.0f64;
            let mut cov_mat = vec![0.0f64; hd * hd];
            for i in 0..hd {
                for j in i..hd {
                    let mut acc = 0.0f64;
                    for r in 0..n_rows {
                        acc += (f64::from(rows[r * hd + i]) - cpu_mu[i])
                            * (f64::from(rows[r * hd + j]) - cpu_mu[j]);
                    }
                    let got = gpu_cov[kvh * tri_len + off];
                    max_cov_err = max_cov_err.max((got - acc).abs());
                    cov_mat[i * hd + j] = got;
                    cov_mat[j * hd + i] = got;
                    off += 1;
                }
            }
            assert!(max_cov_err < 1e-8, "{label} h{kvh} cov err={max_cov_err}");

            let mu_f32: Vec<f32> = gpu_mu[kvh * hd..(kvh + 1) * hd]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let mut t_gpu = Table::new(hd, is_v);
            kvq_codec::fit_cov(&mut t_gpu, &mu_f32, &cov_mat, n_rows, &metric, is_v)
                .expect("fit_cov");
            all_mu_f32.extend_from_slice(&t_gpu.mu);
            all_fwd.extend_from_slice(&t_gpu.fwd);
            all_gden.push(t_gpu.gain_den);
            tables.push(t_gpu);
            host_rows_all.push(rows);
        }

        let mu_f32_dev = ctx.upload(&f32s(&all_mu_f32)).expect("mu32");
        let fwd_dev = ctx.upload(&f32s(&all_fwd)).expect("fwd");
        let gden_dev = ctx.upload(&f32s(&all_gden)).expect("gden");

        if is_v {
            let n_splits = 4usize;
            let sq_dev = ctx.allocate(hkv * n_splits * hd * 8).expect("sq");
            ctx.derived_v_shape_sigma(
                &stream,
                win,
                n_splits,
                dev_buf.range(0, dev_buf.bytes()).expect("v"),
                mu_f32_dev.range(0, mu_f32_dev.bytes()).expect("mu32"),
                fwd_dev.range(0, fwd_dev.bytes()).expect("fwd"),
                gden_dev.range(0, gden_dev.bytes()).expect("gden"),
                sq_dev.range(0, sq_dev.bytes()).expect("sq"),
                st_dev.range(0, 4).expect("st"),
            )
            .expect("v_shape");
            assert_eq!(read_u32(&st_dev, &stream), 0, "{label} v_shape status");
            let sq = read_f64s(&sq_dev, hkv * n_splits * hd);
            for kvh in 0..hkv {
                let t = &mut tables[kvh];
                let mut ref_t = Table::new(hd, true);
                fit(&mut ref_t, &host_rows_all[kvh], &metric, avg_bits, true).expect("cpu fit");
                for d in 0..hd {
                    let sum: f64 = (0..n_splits)
                        .map(|s| sq[(kvh * n_splits + s) * hd + d])
                        .sum();
                    t.sigma[d] = (sum / n_rows as f64).sqrt() as f32;
                    assert!(
                        (t.sigma[d] - ref_t.sigma[d]).abs() < 1e-4,
                        "{label} h{kvh} d{d} sigma {} vs {}",
                        t.sigma[d],
                        ref_t.sigma[d]
                    );
                }
            }
        }

        let mut row_words = 0usize;
        for t in &mut tables {
            kvq_codec::fit_bits(t, avg_bits);
            let rw = pack_words(t) + usize::from(is_v);
            if row_words == 0 {
                row_words = rw;
            }
            assert_eq!(row_words, rw);
            let perm: Vec<u16> = pack_perm(t).into_iter().map(|v| v as u16).collect();
            all_step.extend_from_slice(&t.step);
            all_bits.extend_from_slice(&t.bits);
            all_perm.extend_from_slice(&perm);
        }

        let step_dev = ctx.upload(&f32s(&all_step)).expect("step");
        let bits_dev = ctx.upload(&all_bits).expect("bits");
        let perm_dev = ctx.upload(&u16_bytes(&all_perm)).expect("perm");
        let out_dev = ctx.allocate(hkv * n_rows * row_words * 4).expect("packed");
        ctx.derived_kv_encode_pack(
            &stream,
            win,
            row_words,
            is_v,
            dev_buf.range(0, dev_buf.bytes()).expect("kv"),
            mu_f32_dev.range(0, mu_f32_dev.bytes()).expect("mu32"),
            fwd_dev.range(0, fwd_dev.bytes()).expect("fwd"),
            step_dev.range(0, step_dev.bytes()).expect("step"),
            bits_dev.range(0, bits_dev.bytes()).expect("bits"),
            perm_dev.range(0, perm_dev.bytes()).expect("perm"),
            is_v.then(|| gden_dev.range(0, gden_dev.bytes()).expect("gd")),
            out_dev.range(0, out_dev.bytes()).expect("out"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("pack launch");
        assert_eq!(read_u32(&st_dev, &stream), 0, "{label} pack status");
        let gpu_packed = read_u32s(&out_dev, hkv * n_rows * row_words);

        for kvh in 0..hkv {
            let t = &tables[kvh];
            let mut ref_codes = vec![0i8; n_rows * hd];
            let mut ref_gain = vec![0.0f32; if is_v { n_rows } else { 0 }];
            encode(t, &host_rows_all[kvh], &mut ref_codes, &mut ref_gain);
            let mut ref_packed = vec![0u32; n_rows * row_words];
            pack_rows(t, &ref_codes, &ref_gain, &mut ref_packed);
            let mut gpu_codes = vec![0i8; n_rows * hd];
            let mut gpu_gain = vec![0.0f32; if is_v { n_rows } else { 0 }];
            unpack_rows(
                t,
                &gpu_packed[kvh * n_rows * row_words..(kvh + 1) * n_rows * row_words],
                &mut gpu_codes,
                &mut gpu_gain,
            );
            let max_code_diff = gpu_codes
                .iter()
                .zip(&ref_codes)
                .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
                .max()
                .unwrap_or(0);
            assert!(
                max_code_diff <= 1,
                "{label} h{kvh} max_code_diff={max_code_diff}"
            );
            if is_v {
                let max_g_diff = gpu_gain
                    .iter()
                    .zip(&ref_gain)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_g_diff < 2e-3, "{label} h{kvh} max_g_diff={max_g_diff}");
            }
        }
    }

    // Non-finite K poisons status (bit 4) in mu kernel and invalid window is refused.
    let mut k_nan = k_f16;
    k_nan[(first_row + 3) * hkv * hd + 7] = half::f16::NAN;
    let k_nan_dev = ctx.upload(&f16_bytes(&k_nan)).expect("k_nan");
    let mu_dev = ctx.allocate(hkv * hd * 8).expect("mu");
    st_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clr");
    ctx.derived_kv_mu(
        &stream,
        win,
        k_nan_dev.range(0, k_nan_dev.bytes()).expect("kn"),
        mu_dev.range(0, mu_dev.bytes()).expect("mu"),
        st_dev.range(0, 4).expect("st"),
    )
    .expect("nan mu");
    assert_eq!(read_u32(&st_dev, &stream) & 4, 4);
    assert!(
        ctx.derived_kv_mu(
            &stream,
            DerivedKvWindowShape {
                first_row: cache_rows,
                ..win
            },
            k_dev.range(0, k_dev.bytes()).expect("k"),
            mu_dev.range(0, mu_dev.bytes()).expect("mu"),
            st_dev.range(0, 4).expect("st"),
        )
        .is_err()
    );
}

#[test]
fn derived_kv_fit_cov_and_finish_table_parity_and_refusals() {
    use crate::family::kvq_codec::{self, Table};
    if !crate::kernels::cuda::device_present(
        "derived_kv_fit_cov_and_finish_table_parity_and_refusals",
    ) {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hkv, hd, first_row, n_rows, cache_rows, v_splits) =
        (2usize, 64usize, 4usize, 80usize, 92usize, 4usize);
    let tri_len = hd * (hd + 1) / 2;
    let f16_bytes =
        |v: &[half::f16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let read_f32 = |buf: &DeviceBuffer, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        buf.read_at(&stream, 0, &mut raw).expect("read f32");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let read_u32 = |buf: &DeviceBuffer, s: &DeviceStream| -> u32 {
        let mut b = [0u8; 4];
        buf.read_at(s, 0, &mut b).expect("read u32");
        u32::from_le_bytes(b)
    };

    let k_f16: Vec<half::f16> = (0..cache_rows * hkv * hd)
        .map(|i| {
            half::f16::from_f32(((i as f32 * 0.17).cos()) * 0.6 + ((i as f32 * 0.03).sin()) * 0.2)
        })
        .collect();
    let v_f16: Vec<half::f16> = (0..cache_rows * hkv * hd)
        .map(|i| {
            half::f16::from_f32(((i as f32 * 0.23).sin()) * 0.5 + ((i as f32 * 0.05).cos()) * 0.3)
        })
        .collect();
    let gqa = 2usize;
    let q_f32: Vec<f32> = (0..n_rows * hkv * gqa * hd)
        .map(|i| ((i as f32 * 0.31).sin()) * 0.4)
        .collect();
    let q_bytes: Vec<u8> = q_f32.iter().flat_map(|x| x.to_le_bytes()).collect();

    let k_dev = ctx.upload(&f16_bytes(&k_f16)).expect("k");
    let v_dev = ctx.upload(&f16_bytes(&v_f16)).expect("v");
    let q_dev = ctx.upload(&q_bytes).expect("q");
    let qg_dev = ctx.allocate(hkv * tri_len * 8).expect("qg");
    let mu_f64 = ctx.allocate(hkv * hd * 8).expect("mu64");
    let cov_f64 = ctx.allocate(hkv * tri_len * 8).expect("cov64");
    let ws_f64 = ctx.allocate(hkv * 3 * hd * hd * 8).expect("ws64");
    let ws_f32 = ctx.allocate(hkv * 2 * hd * hd * 4).expect("ws32");
    let mu_f32 = ctx.allocate(hkv * hd * 4).expect("mu32");
    let fwd_f32 = ctx.allocate(hkv * hd * hd * 4).expect("fwd");
    let inv_f32 = ctx.allocate(hkv * hd * hd * 4).expect("inv");
    let sig_f32 = ctx.allocate(hkv * hd * 4).expect("sig");
    let gden_f32 = ctx.allocate(hkv * 4).expect("gden");
    let vsq_f64 = ctx.allocate(hkv * v_splits * hd * 8).expect("vsq");
    let step_f32 = ctx.allocate(hkv * hd * 4).expect("step");
    let bits_u8 = ctx.allocate(hkv * hd).expect("bits");
    let perm_u16 = ctx.allocate(hkv * hd * 2).expect("perm");
    let inv8_dev = ctx.allocate(hkv * hd * hd).expect("inv8");
    let aux_dev = ctx.allocate(hkv * 3 * hd * 4).expect("aux");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");

    ctx.derived_q_gram(
        &stream,
        DerivedQGramShape {
            n_rows,
            sample_cap: 256,
            n_kv_head: hkv,
            gqa_group: gqa,
            head_dim: hd,
            zero_first: true,
        },
        DerivedQGramData {
            q: q_dev.range(0, q_dev.bytes()).expect("qr"),
            q_gram: qg_dev.range(0, qg_dev.bytes()).expect("qgr"),
            status: st_dev.range(0, 4).expect("str"),
        },
    )
    .expect("q_gram");
    assert_eq!(read_u32(&st_dev, &stream), 0);

    let win = DerivedKvWindowShape {
        first_row,
        n_rows,
        cache_rows,
        n_kv_head: hkv,
        head_dim: hd,
        ring_mode: false,
    };

    for (use_q, is_v, avg_bits, label) in [
        (false, false, 4.0f32, "k4_id"),
        (true, false, 2.0f32, "k2_qcov"),
        (true, true, 4.0f32, "v4_qcov"),
        (false, true, 1.0f32, "v1_id"),
    ] {
        let src = if is_v { &v_dev } else { &k_dev };
        let host_kv = if is_v { &v_f16 } else { &k_f16 };
        st_dev
            .write_at(&stream, 0, &0u32.to_le_bytes())
            .expect("clr");
        mu_f64.zero_at(&stream, 0, mu_f64.bytes()).expect("zm");
        ctx.derived_kv_mu(
            &stream,
            win,
            src.range(0, src.bytes()).expect("s"),
            mu_f64.range(0, mu_f64.bytes()).expect("m"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("mu");
        ctx.derived_kv_cov(
            &stream,
            win,
            src.range(0, src.bytes()).expect("s"),
            mu_f64.range(0, mu_f64.bytes()).expect("m"),
            cov_f64.range(0, cov_f64.bytes()).expect("c"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("cov");
        ctx.derived_kv_fit_cov(
            &stream,
            n_rows,
            hkv,
            hd,
            is_v,
            1e-4,
            use_q.then(|| qg_dev.range(0, qg_dev.bytes()).expect("qg")),
            mu_f64.range(0, mu_f64.bytes()).expect("m"),
            cov_f64.range(0, cov_f64.bytes()).expect("c"),
            ws_f64.range(0, ws_f64.bytes()).expect("w64"),
            ws_f32.range(0, ws_f32.bytes()).expect("w32"),
            mu_f32.range(0, mu_f32.bytes()).expect("m32"),
            fwd_f32.range(0, fwd_f32.bytes()).expect("f"),
            inv_f32.range(0, inv_f32.bytes()).expect("i"),
            sig_f32.range(0, sig_f32.bytes()).expect("sg"),
            is_v.then(|| gden_f32.range(0, gden_f32.bytes()).expect("gd")),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("fit_cov");
        let sig_before = read_f32(&sig_f32, hkv * hd);
        let fwd = read_f32(&fwd_f32, hkv * hd * hd);
        let inv = read_f32(&inv_f32, hkv * hd * hd);
        // Verify fwd * inv == I.
        for kvh in 0..hkv {
            let fh = &fwd[kvh * hd * hd..(kvh + 1) * hd * hd];
            let ih = &inv[kvh * hd * hd..(kvh + 1) * hd * hd];
            let mut max_id = 0.0f32;
            for i in 0..hd {
                for j in 0..hd {
                    let mut s = 0.0f64;
                    for c in 0..hd {
                        s += f64::from(fh[i * hd + c]) * f64::from(ih[c * hd + j]);
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    max_id = max_id.max((s - want).abs() as f32);
                }
            }
            assert!(max_id < 1e-3, "{label} h{kvh} max |fwd*inv-I|={max_id}");
        }
        if is_v {
            ctx.derived_v_shape_sigma(
                &stream,
                win,
                v_splits,
                src.range(0, src.bytes()).expect("s"),
                mu_f32.range(0, mu_f32.bytes()).expect("m"),
                fwd_f32.range(0, fwd_f32.bytes()).expect("f"),
                gden_f32.range(0, gden_f32.bytes()).expect("gd"),
                vsq_f64.range(0, vsq_f64.bytes()).expect("vs"),
                st_dev.range(0, 4).expect("st"),
            )
            .expect("v_shape");
        }
        ctx.derived_kv_finish_table(
            &stream,
            n_rows,
            hkv,
            hd,
            if is_v { v_splits } else { 0 },
            is_v,
            avg_bits,
            false,
            mu_f32.range(0, mu_f32.bytes()).expect("m"),
            inv_f32.range(0, inv_f32.bytes()).expect("i"),
            sig_f32.range(0, sig_f32.bytes()).expect("sg"),
            is_v.then(|| vsq_f64.range(0, vsq_f64.bytes()).expect("vs")),
            step_f32.range(0, step_f32.bytes()).expect("stp"),
            bits_u8.range(0, bits_u8.bytes()).expect("b"),
            perm_u16.range(0, perm_u16.bytes()).expect("p"),
            inv8_dev.range(0, inv8_dev.bytes()).expect("i8"),
            aux_dev.range(0, aux_dev.bytes()).expect("ax"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("finish_table");
        assert_eq!(read_u32(&st_dev, &stream), 0, "{label} status");

        let mut bits_host = vec![0u8; hkv * hd];
        let mut perm_raw = vec![0u8; hkv * hd * 2];
        bits_u8.read_at(&stream, 0, &mut bits_host).expect("rb");
        perm_u16.read_at(&stream, 0, &mut perm_raw).expect("rp");
        let perm_host: Vec<u16> = perm_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        let rw = ((f64::from(avg_bits) * hd as f64).round_ties_even() as usize)
            .div_ceil(32)
            .max(1)
            + usize::from(is_v);
        let packed_dev = ctx.allocate(hkv * n_rows * rw * 4).expect("pd");
        ctx.derived_kv_encode_pack(
            &stream,
            win,
            rw,
            is_v,
            src.range(0, src.bytes()).expect("s"),
            mu_f32.range(0, mu_f32.bytes()).expect("m"),
            fwd_f32.range(0, fwd_f32.bytes()).expect("f"),
            step_f32.range(0, step_f32.bytes()).expect("stp"),
            bits_u8.range(0, bits_u8.bytes()).expect("b"),
            perm_u16.range(0, perm_u16.bytes()).expect("p"),
            is_v.then(|| gden_f32.range(0, gden_f32.bytes()).expect("gd")),
            packed_dev.range(0, packed_dev.bytes()).expect("pd"),
            st_dev.range(0, 4).expect("st"),
        )
        .expect("pack");
        assert_eq!(read_u32(&st_dev, &stream), 0, "{label} pack status");

        // Compare eigenvalues (sigma^2) against CPU kvq_codec::fit_cov when using identity metric,
        // and verify GPU-fitted/packed reconstruction RMSE matches CPU kvq_codec::fit closely.
        let mut packed_raw = vec![0u8; hkv * n_rows * rw * 4];
        packed_dev.read_at(&stream, 0, &mut packed_raw).expect("rp");
        let packed_u32: Vec<u32> = packed_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let mut inv8_raw = vec![0u8; hkv * hd * hd];
        let mut aux_raw = vec![0u8; hkv * 3 * hd * 4];
        inv8_dev.read_at(&stream, 0, &mut inv8_raw).expect("ri8");
        aux_dev.read_at(&stream, 0, &mut aux_raw).expect("rax");
        let inv8_host: Vec<i8> = inv8_raw.into_iter().map(|b| b as i8).collect();
        let aux_host: Vec<f32> = aux_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if !use_q {
            let mut id_metric = vec![0.0f64; hd * hd];
            for i in 0..hd {
                id_metric[i * hd + i] = 1.0;
            }
            for kvh in 0..hkv {
                let mut rows = vec![0.0f32; n_rows * hd];
                for r in 0..n_rows {
                    for d in 0..hd {
                        rows[r * hd + d] = host_kv[((first_row + r) * hkv + kvh) * hd + d].to_f32();
                    }
                }
                let mut t = Table::new(hd, is_v);
                kvq_codec::fit(&mut t, &rows, &id_metric, avg_bits, is_v).expect("cpu fit");
                let mut cpu_codes = vec![0i8; n_rows * hd];
                let mut cpu_gain = vec![0.0f32; if is_v { n_rows } else { 0 }];
                let mut cpu_dec = vec![0.0f32; n_rows * hd];
                kvq_codec::encode(&t, &rows, &mut cpu_codes, &mut cpu_gain);
                kvq_codec::decode(&t, &cpu_codes, &cpu_gain, &mut cpu_dec);
                let cpu_mse: f64 = rows
                    .iter()
                    .zip(&cpu_dec)
                    .map(|(&a, &b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / rows.len() as f64;
                let cpu_rmse = cpu_mse.sqrt();

                let bh = &bits_host[kvh * hd..(kvh + 1) * hd];
                let ph = &perm_host[kvh * hd..(kvh + 1) * hd];
                let ih = &inv8_host[kvh * hd * hd..(kvh + 1) * hd * hd];
                let ah = &aux_host[kvh * 3 * hd..(kvh + 1) * 3 * hd];
                let pr = &packed_u32[kvh * n_rows * rw..(kvh + 1) * n_rows * rw];
                let mut gpu_mse = 0.0f64;
                for r in 0..n_rows {
                    let word_row = &pr[r * rw..(r + 1) * rw];
                    let g_v = if is_v {
                        f64::from(half::f16::from_bits(word_row[rw - 1] as u16).to_f32())
                    } else {
                        1.0
                    };
                    let mut codes = vec![0i8; hd];
                    let mut o = 0usize;
                    for (c, &pc) in ph.iter().enumerate() {
                        let b = usize::from(bh[usize::from(pc)]);
                        if b == 0 {
                            continue;
                        }
                        let sh = o % 32;
                        let mut u = word_row[o / 32] >> sh;
                        if sh + b > 32 {
                            u |= word_row[o / 32 + 1] << (32 - sh);
                        }
                        u &= (1u32 << b) - 1;
                        codes[c] = (u as i32 - (1 << (b - 1))) as i8;
                        o += b;
                    }
                    for i in 0..hd {
                        let mut rec = f64::from(ah[hd + i]);
                        for c in 0..hd {
                            let w = if is_v { ih[c * hd + i] } else { ih[i * hd + c] };
                            rec +=
                                (f64::from(codes[c]) + 0.5) * f64::from(ah[c]) * g_v * f64::from(w);
                        }
                        let diff = rec - f64::from(rows[r * hd + i]);
                        gpu_mse += diff * diff;
                    }
                }
                let gpu_rmse = (gpu_mse / rows.len() as f64).sqrt();
                assert!(
                    gpu_rmse <= cpu_rmse * 1.05 + 1e-3,
                    "{label} h{kvh} gpu_rmse={gpu_rmse} cpu_rmse={cpu_rmse}"
                );
                let mut ref_cov = vec![0.0f64; hd * hd];
                let mut mu_c = vec![0.0f32; hd];
                for r in 0..n_rows {
                    for d in 0..hd {
                        mu_c[d] += rows[r * hd + d] / n_rows as f32;
                    }
                }
                for r in 0..n_rows {
                    for i in 0..hd {
                        let xi = f64::from(rows[r * hd + i] - mu_c[i]);
                        for j in 0..hd {
                            ref_cov[i * hd + j] += xi * f64::from(rows[r * hd + j] - mu_c[j]);
                        }
                    }
                }
                let mut t_eig = Table::new(hd, false);
                kvq_codec::fit_cov(&mut t_eig, &mu_c, &ref_cov, n_rows, &id_metric, false)
                    .expect("cpu eig");
                let max_sig_diff = (0..hd)
                    .map(|c| (sig_before[kvh * hd + c] - t_eig.sigma[c]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_sig_diff < 5e-3,
                    "{label} h{kvh} max_sig_diff={max_sig_diff}"
                );
            }
        }
        // Check bit budget and sorted perm.
        let want_sum = (f64::from(avg_bits) * hd as f64).round_ties_even() as usize;
        for kvh in 0..hkv {
            let bh = &bits_host[kvh * hd..(kvh + 1) * hd];
            let ph = &perm_host[kvh * hd..(kvh + 1) * hd];
            assert_eq!(bh.iter().map(|&b| usize::from(b)).sum::<usize>(), want_sum);
            for w in ph.windows(2) {
                assert!(bh[usize::from(w[0])] >= bh[usize::from(w[1])]);
            }
        }
    }

    // Host refusals (must not latch TERMINAL).
    assert!(
        ctx.derived_kv_fit_cov(
            &stream,
            0,
            hkv,
            hd,
            false,
            1e-4,
            None,
            mu_f64.range(0, mu_f64.bytes()).expect("m"),
            cov_f64.range(0, cov_f64.bytes()).expect("c"),
            ws_f64.range(0, ws_f64.bytes()).expect("w64"),
            ws_f32.range(0, ws_f32.bytes()).expect("w32"),
            mu_f32.range(0, mu_f32.bytes()).expect("m32"),
            fwd_f32.range(0, fwd_f32.bytes()).expect("f"),
            inv_f32.range(0, inv_f32.bytes()).expect("i"),
            sig_f32.range(0, sig_f32.bytes()).expect("sg"),
            None,
            st_dev.range(0, 4).expect("st"),
        )
        .is_err()
    );
    assert!(
        ctx.derived_kv_finish_table(
            &stream,
            n_rows,
            hkv,
            hd,
            0,
            true,
            4.0,
            false,
            mu_f32.range(0, mu_f32.bytes()).expect("m"),
            inv_f32.range(0, inv_f32.bytes()).expect("i"),
            sig_f32.range(0, sig_f32.bytes()).expect("sg"),
            Some(vsq_f64.range(0, vsq_f64.bytes()).expect("vs")),
            step_f32.range(0, step_f32.bytes()).expect("stp"),
            bits_u8.range(0, bits_u8.bytes()).expect("b"),
            perm_u16.range(0, perm_u16.bytes()).expect("p"),
            inv8_dev.range(0, inv8_dev.bytes()).expect("i8"),
            aux_dev.range(0, aux_dev.bytes()).expect("ax"),
            st_dev.range(0, 4).expect("st"),
        )
        .is_err()
    );

    // Non-finite cov_f64 sets device status bit 4 cleanly.
    st_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clr");
    cov_f64
        .write_at(&stream, 0, &f64::NAN.to_le_bytes())
        .expect("nan cov");
    ctx.derived_kv_fit_cov(
        &stream,
        n_rows,
        hkv,
        hd,
        false,
        1e-4,
        None,
        mu_f64.range(0, mu_f64.bytes()).expect("m"),
        cov_f64.range(0, cov_f64.bytes()).expect("c"),
        ws_f64.range(0, ws_f64.bytes()).expect("w64"),
        ws_f32.range(0, ws_f32.bytes()).expect("w32"),
        mu_f32.range(0, mu_f32.bytes()).expect("m32"),
        fwd_f32.range(0, fwd_f32.bytes()).expect("f"),
        inv_f32.range(0, inv_f32.bytes()).expect("i"),
        sig_f32.range(0, sig_f32.bytes()).expect("sg"),
        None,
        st_dev.range(0, 4).expect("st"),
    )
    .expect("nan fit_cov");
    assert_eq!(read_u32(&st_dev, &stream) & 4, 4);

    // Uniform bit allocation parity: uniform_bits=true sets every component to avg_bits rounded
    // ties-to-even, matching kvq_codec::fit_bits_uniform.
    st_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clr");
    let mut sig_uni = vec![1.0f32; hkv * hd];
    sig_uni[0] = 64.0;
    sig_uni[hd - 1] = 1e-4;
    let sig_uni_bytes: Vec<u8> = sig_uni.iter().flat_map(|v| v.to_le_bytes()).collect();
    sig_f32
        .write_at(&stream, 0, &sig_uni_bytes)
        .expect("sig uni");
    ctx.derived_kv_finish_table(
        &stream,
        n_rows,
        hkv,
        hd,
        0,
        false,
        2.5,
        true,
        mu_f32.range(0, mu_f32.bytes()).expect("m"),
        inv_f32.range(0, inv_f32.bytes()).expect("i"),
        sig_f32.range(0, sig_f32.bytes()).expect("sg"),
        None,
        step_f32.range(0, step_f32.bytes()).expect("stp"),
        bits_u8.range(0, bits_u8.bytes()).expect("b"),
        perm_u16.range(0, perm_u16.bytes()).expect("p"),
        inv8_dev.range(0, inv8_dev.bytes()).expect("i8"),
        aux_dev.range(0, aux_dev.bytes()).expect("ax"),
        st_dev.range(0, 4).expect("st"),
    )
    .expect("uniform finish_table");
    assert_eq!(read_u32(&st_dev, &stream), 0, "uniform status");
    let mut uni_bits = vec![0u8; hkv * hd];
    bits_u8.read_at(&stream, 0, &mut uni_bits).expect("rb uni");
    assert!(
        uni_bits.iter().all(|&b| b == 2),
        "rint(2.5) ties-to-even expected all 2s, got {:?}",
        &uni_bits[..8]
    );

    // Non-finite sigma in derived_kv_finish_table sets device status bit 4 cleanly.
    st_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clr");
    sig_f32
        .write_at(&stream, 0, &f32::NAN.to_le_bytes())
        .expect("nan sig");
    ctx.derived_kv_finish_table(
        &stream,
        n_rows,
        hkv,
        hd,
        0,
        false,
        4.0,
        false,
        mu_f32.range(0, mu_f32.bytes()).expect("m"),
        inv_f32.range(0, inv_f32.bytes()).expect("i"),
        sig_f32.range(0, sig_f32.bytes()).expect("sg"),
        None,
        step_f32.range(0, step_f32.bytes()).expect("stp"),
        bits_u8.range(0, bits_u8.bytes()).expect("b"),
        perm_u16.range(0, perm_u16.bytes()).expect("p"),
        inv8_dev.range(0, inv8_dev.bytes()).expect("i8"),
        aux_dev.range(0, aux_dev.bytes()).expect("ax"),
        st_dev.range(0, 4).expect("st"),
    )
    .expect("nan finish_table");
    assert_eq!(read_u32(&st_dev, &stream) & 4, 4);
}

type SyntheticK4v4D256 = (
    Vec<f32>,
    Vec<u32>,
    Vec<i8>,
    Vec<f32>,
    Vec<u32>,
    Vec<i8>,
    Vec<f32>,
);

fn build_synthetic_k4v4_d256(rows: usize, gqa: usize, k_row_words: usize) -> SyntheticK4v4D256 {
    let hd = 256usize;
    let v_row_words = 33usize;
    let q_all: Vec<f32> = (0..gqa * hd)
        .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.004)
        .collect();
    let mut k_packed = vec![0u32; rows * k_row_words];
    let mut v_packed = vec![0u32; rows * v_row_words];
    for r in 0..rows {
        for w in 0..32 {
            let mut kw = 0u32;
            let mut vw = 0u32;
            for nb in 0..8 {
                let c = w * 8 + nb;
                let kc = ((r * 13 + c * 7 + 3) & 0xf) as u32;
                let vc = ((r * 17 + c * 5 + 9) & 0xf) as u32;
                kw |= kc << (nb * 4);
                vw |= vc << (nb * 4);
            }
            k_packed[r * k_row_words + w] = kw;
            v_packed[r * v_row_words + w] = vw;
        }
        let gain = half::f16::from_f32(0.5 + ((r * 29) % 17) as f32 * 0.05);
        v_packed[r * v_row_words + 32] = u32::from(gain.to_bits());
    }
    let k_inv8: Vec<i8> = (0..hd * hd)
        .map(|i| {
            if i / hd == i % hd {
                16
            } else {
                (((i * 19 + 5) % 9) as i8) - 4
            }
        })
        .collect();
    let v_inv8: Vec<i8> = (0..hd * hd)
        .map(|i| {
            if i / hd == i % hd {
                16
            } else {
                (((i * 23 + 7) % 9) as i8) - 4
            }
        })
        .collect();
    let mut k_aux = vec![0.0f32; 3 * hd];
    let mut v_aux = vec![0.0f32; 3 * hd];
    for d in 0..hd {
        k_aux[d] = 0.015 + (d % 7) as f32 * 0.001;
        k_aux[hd + d] = ((d % 11) as f32 - 5.0) * 0.005;
        k_aux[2 * hd + d] = 4.0;
        v_aux[d] = 0.012 + (d % 5) as f32 * 0.001;
        v_aux[hd + d] = ((d % 13) as f32 - 6.0) * 0.004;
        v_aux[2 * hd + d] = 4.0;
    }
    (q_all, k_packed, k_inv8, k_aux, v_packed, v_inv8, v_aux)
}

#[test]
fn cuda_derived_k4v4_d256_direct4_matches_padded_reference() {
    if !testkit::device_present("derived_k4v4_d256_direct4") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows, splits, scale) = (256usize, 35usize, 4usize, 1.0f32 / 16.0);
    for (gqa, tile_g) in [(2usize, 2usize), (3, 4), (8, 8)] {
        let (q_all, kp_d, ki, ka, vp, vi, va) = build_synthetic_k4v4_d256(rows, gqa, 32);
        let (_, kp_ref, _, _, _, _, _) = build_synthetic_k4v4_d256(rows, gqa, 33);
        let q_dev = ctx.upload(&f32s(&q_all)).expect("q");
        let kpd_dev = ctx.upload(&u32s(&kp_d)).expect("kpd");
        let kpr_dev = ctx.upload(&u32s(&kp_ref)).expect("kpr");
        let ki_dev = ctx.upload(&i8s(&ki)).expect("ki");
        let ka_dev = ctx.upload(&f32s(&ka)).expect("ka");
        let vp_dev = ctx.upload(&u32s(&vp)).expect("vp");
        let vi_dev = ctx.upload(&i8s(&vi)).expect("vi");
        let va_dev = ctx.upload(&f32s(&va)).expect("va");
        let om_d = ctx.allocate(gqa * splits * 4).expect("omd");
        let ol_d = ctx.allocate(gqa * splits * 4).expect("old");
        let ov_d = ctx.allocate(gqa * splits * hd * 4).expect("ovd");
        let om_r = ctx.allocate(gqa * splits * 4).expect("omr");
        let ol_r = ctx.allocate(gqa * splits * 4).expect("olr");
        let ov_r = ctx.allocate(gqa * splits * hd * 4).expect("ovr");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
        ctx.derived_k2v1_attn_gqa(
            &stream,
            DerivedK2v1GqaShape {
                head_dim: hd,
                rows,
                k_row_words: 32,
                v_row_words: 33,
                n_splits: splits,
                gqa_group: gqa,
                tile_g,
                scale,
            },
            DerivedK2v1Data {
                q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                k_packed: kpd_dev.range(0, kpd_dev.bytes()).expect("kpr"),
                k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                out_m: om_d.range(0, om_d.bytes()).expect("omr"),
                out_l: ol_d.range(0, ol_d.bytes()).expect("olr"),
                out_v: ov_d.range(0, ov_d.bytes()).expect("ovr"),
                status: st_dev.range(0, 4).expect("str"),
            },
        )
        .expect("direct4 launch");
        assert_eq!(read_u32(&st_dev, &stream), 0, "direct4 status");
        ctx.derived_k2v1_attn_gqa(
            &stream,
            DerivedK2v1GqaShape {
                head_dim: hd,
                rows,
                k_row_words: 33,
                v_row_words: 33,
                n_splits: splits,
                gqa_group: gqa,
                tile_g,
                scale,
            },
            DerivedK2v1Data {
                q: q_dev.range(0, q_dev.bytes()).expect("qr"),
                k_packed: kpr_dev.range(0, kpr_dev.bytes()).expect("kpr"),
                k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                out_m: om_r.range(0, om_r.bytes()).expect("omr"),
                out_l: ol_r.range(0, ol_r.bytes()).expect("olr"),
                out_v: ov_r.range(0, ov_r.bytes()).expect("ovr"),
                status: st_dev.range(0, 4).expect("str"),
            },
        )
        .expect("ref launch");
        assert_eq!(read_u32(&st_dev, &stream), 0, "ref status");
        let ms_d = read_f32s(&om_d, &stream, gqa * splits);
        let ls_d = read_f32s(&ol_d, &stream, gqa * splits);
        let vs_d = read_f32s(&ov_d, &stream, gqa * splits * hd);
        let ms_r = read_f32s(&om_r, &stream, gqa * splits);
        let ls_r = read_f32s(&ol_r, &stream, gqa * splits);
        let vs_r = read_f32s(&ov_r, &stream, gqa * splits * hd);
        for g in 0..gqa {
            let got = merge_splits(
                &ms_d[g * splits..(g + 1) * splits],
                &ls_d[g * splits..(g + 1) * splits],
                &vs_d[g * splits * hd..(g + 1) * splits * hd],
                hd,
                0.25,
            );
            let want = merge_splits(
                &ms_r[g * splits..(g + 1) * splits],
                &ls_r[g * splits..(g + 1) * splits],
                &vs_r[g * splits * hd..(g + 1) * splits * hd],
                hd,
                0.25,
            );
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-5,
                "direct4 gqa={gqa} tile_g={tile_g} head={g}: max_diff={max_diff}"
            );
        }
    }
}

#[test]
#[ignore = "CUDA K4V4 D=256 direct4 latency benchmark across splits and tile_g"]
fn bench_cuda_derived_k4v4_d256_8192() {
    if !testkit::device_present("derived_k4v4_d256 bench") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows, gqa_max, scale) = (256usize, 8192usize, 8usize, 1.0f32 / 16.0);
    let (q_all, kp_d, ki, ka, vp, vi, va) = build_synthetic_k4v4_d256(rows, gqa_max, 32);
    let q_dev = ctx.upload(&f32s(&q_all)).expect("q");
    let kp_dev = ctx.upload(&u32s(&kp_d)).expect("kp");
    let ki_dev = ctx.upload(&i8s(&ki)).expect("ki");
    let ka_dev = ctx.upload(&f32s(&ka)).expect("ka");
    let vp_dev = ctx.upload(&u32s(&vp)).expect("vp");
    let vi_dev = ctx.upload(&i8s(&vi)).expect("vi");
    let va_dev = ctx.upload(&f32s(&va)).expect("va");
    let max_splits = 256usize;
    let om_dev = ctx.allocate(gqa_max * max_splits * 4).expect("om");
    let ol_dev = ctx.allocate(gqa_max * max_splits * 4).expect("ol");
    let ov_dev = ctx.allocate(gqa_max * max_splits * hd * 4).expect("ov");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
    let ev_on = std::env::var("FIFI_DERIVED_L2_EVICT_FIRST").unwrap_or_else(|_| "0".into());
    for (gqa, tile_g) in [(2usize, 2usize), (4, 4), (8, 8)] {
        for splits in [32usize, 64, 128, 256] {
            let shape = DerivedK2v1GqaShape {
                head_dim: hd,
                rows,
                k_row_words: 32,
                v_row_words: 33,
                n_splits: splits,
                gqa_group: gqa,
                tile_g,
                scale,
            };
            let run_once = || {
                ctx.derived_k2v1_attn_gqa(
                    &stream,
                    shape,
                    DerivedK2v1Data {
                        q: q_dev.range(0, gqa * hd * 4).expect("qr"),
                        k_packed: kp_dev.range(0, kp_dev.bytes()).expect("kpr"),
                        k_inv8: ki_dev.range(0, ki_dev.bytes()).expect("kir"),
                        k_aux: ka_dev.range(0, ka_dev.bytes()).expect("kar"),
                        v_packed: vp_dev.range(0, vp_dev.bytes()).expect("vpr"),
                        v_inv8: vi_dev.range(0, vi_dev.bytes()).expect("vir"),
                        v_aux: va_dev.range(0, va_dev.bytes()).expect("var"),
                        out_m: om_dev.range(0, gqa * splits * 4).expect("omr"),
                        out_l: ol_dev.range(0, gqa * splits * 4).expect("olr"),
                        out_v: ov_dev.range(0, gqa * splits * hd * 4).expect("ovr"),
                        status: st_dev.range(0, 4).expect("str"),
                    },
                )
                .expect("launch");
            };
            for _ in 0..5 {
                run_once();
            }
            stream.synchronize().expect("warm sync");
            let iters = 30usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run_once();
            }
            stream.synchronize().expect("bench sync");
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let f16_bytes = (rows * hd * 2 * 2) as f64;
            let gbs_f16 = f16_bytes / (us * 1e3);
            println!(
                "K4V4_D256_BENCH ev={ev_on} gqa={gqa} tile_g={tile_g} splits={splits} avg_us={us:.2} f16eq_gbs={gbs_f16:.2}"
            );
        }
    }
}
