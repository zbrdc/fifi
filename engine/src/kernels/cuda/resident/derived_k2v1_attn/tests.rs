//! Device parity, refusal, and throughput tests for `derived_k2v1_attn`.

use std::sync::Arc;
use std::time::Instant;

use super::{DerivedK2v1Data, DerivedK2v1Shape};
use crate::family::mem::quota::Quota;
use crate::family::step::derived_attention::Bias;
use crate::family::step::derived_attention::Query;
use crate::family::step::derived_attention::fast_linear::linear_page_partial;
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

fn merge_splits(ms: &[f32], ls: &[f32], vs: &[f32], hd: usize) -> Vec<f64> {
    let mb = ms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut l_tot = 0.0f64;
    let mut acc = vec![0.0f64; hd];
    for (s, (&m, &l)) in ms.iter().zip(ls).enumerate() {
        if m == f32::NEG_INFINITY || l <= 0.0 {
            continue;
        }
        let sc = (f64::from(m) - f64::from(mb)).exp();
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
    for (hd, rows, splits, seed) in [(128usize, 256usize, 8usize, 0x11u32), (256, 256, 16, 0x22)] {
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
        let got = merge_splits(&ms, &ls, &vs, hd);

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
        .finish(f64::NEG_INFINITY)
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
#[ignore = "CUDA bandwidth microbenchmark for 8192-row K2V1 DerivedPage"]
fn bench_cuda_derived_k2v1_8192() {
    if !testkit::device_present("derived_k2v1_attn bench") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hd, rows, splits) = (256usize, 8192usize, 32usize);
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
    let om_dev = ctx.allocate(splits * 4).expect("om");
    let ol_dev = ctx.allocate(splits * 4).expect("ol");
    let ov_dev = ctx.allocate(splits * hd * 4).expect("ov");
    let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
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
                out_m: om_dev.range(0, om_dev.bytes()).expect("omr"),
                out_l: ol_dev.range(0, ol_dev.bytes()).expect("olr"),
                out_v: ov_dev.range(0, ov_dev.bytes()).expect("ovr"),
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
    let page_bytes = kp_dev.bytes()
        + ki_dev.bytes()
        + ka_dev.bytes()
        + vp_dev.bytes()
        + vi_dev.bytes()
        + va_dev.bytes();
    let eff_gbps = (page_bytes as f64 / 1e9) / (us_per_page / 1e6);
    eprintln!(
        "CUDA_BENCH_K2V1 D={hd} R={rows} splits={splits} page_bytes={page_bytes} us_per_page={us_per_page:.2} eff_gbps={eff_gbps:.2}"
    );
}
