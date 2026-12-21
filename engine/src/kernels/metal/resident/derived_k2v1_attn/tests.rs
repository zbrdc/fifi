//! Device tests (Apple Silicon Metal) for `derived_k2v1_attn`: parity against `fast_linear`,
//! empty splits, 32-bit word-boundary bit crossings, trailing zero-bit components, fail-closed
//! status `4` checks, wrapper refusals, sentinel protection, and an ignored GPU microbench.

use std::sync::Arc;

use super::{DerivedK2v1Call, DerivedK2v1GqaCall, DerivedK2v1GqaShape, DerivedK2v1Shape};
use crate::family::mem::quota::Quota;
use crate::family::step::derived_attention::fast_linear::{
    linear_page_partial, linear_page_partial_raw,
};
use crate::family::step::derived_attention::{Bias, Query};
use crate::family::step::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};
use crate::kernels::metal::testkit::{Padded, Rig, f32_bytes, floats};

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i8_bytes(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn read_u32(p: &Padded, what: &str) -> u32 {
    u32::from_le_bytes(p.read(what).try_into().expect("4 bytes"))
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
fn metal_derived_k2v1_attn_matches_fast_linear_oracle_and_refuses_bad_shapes() {
    let rig = Rig::new();
    for (hd, rows, splits, seed) in [
        (128usize, 256usize, 8usize, 0x11u32),
        (256, 256, 16, 0x22),
        (256, 256, 256, 0x33),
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

        let q_buf = Padded::new(&rig.ctx, &f32_bytes(&q_vec), 0);
        let kp_buf = Padded::new(&rig.ctx, &u32_bytes(kp.packed_rows()), 0);
        let ki_buf = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 0);
        let ka_buf = Padded::new(&rig.ctx, &f32_bytes(k_aux), 0);
        let vp_buf = Padded::new(&rig.ctx, &u32_bytes(vp.packed_rows()), 0);
        let vi_buf = Padded::new(&rig.ctx, &i8_bytes(v_inv8), 0);
        let va_buf = Padded::new(&rig.ctx, &f32_bytes(v_aux), 0);
        let om_buf = Padded::new(&rig.ctx, &vec![0u8; splits * 4], 0);
        let ol_buf = Padded::new(&rig.ctx, &vec![0u8; splits * 4], 0);
        let ov_buf = Padded::new(&rig.ctx, &vec![0u8; splits * hd * 4], 0);
        let st_buf = Padded::new(&rig.ctx, &0u32.to_le_bytes(), 0);

        let shape = DerivedK2v1Shape {
            head_dim: hd,
            rows,
            k_row_words: kp.row_words(),
            v_row_words: vp.row_words(),
            n_splits: splits,
            scale,
        };
        rig.ctx
            .derived_k2v1_attn(DerivedK2v1Call {
                q: q_buf.all(),
                k_packed: kp_buf.all(),
                k_inv8: ki_buf.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_buf.all(),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: om_buf.all(),
                out_l: ol_buf.all(),
                out_v: ov_buf.all(),
                status: st_buf.all(),
                shape,
            })
            .expect("metal launch");
        assert_eq!(read_u32(&st_buf, "status"), 0);
        let ms = floats(&om_buf.read("out_m"));
        let ls = floats(&ol_buf.read("out_l"));
        let vs = floats(&ov_buf.read("out_v"));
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
            "hd={hd}: Metal derived_k2v1_attn drifted from fast_linear oracle: max_diff={max_diff}"
        );

        // Bad shape (n_splits > rows) must be rejected before dispatch.
        let mut bad_shape = shape;
        bad_shape.rows = 4;
        assert!(
            rig.ctx
                .derived_k2v1_attn(DerivedK2v1Call {
                    q: q_buf.all(),
                    k_packed: kp_buf.all(),
                    k_inv8: ki_buf.all(),
                    k_aux: ka_buf.all(),
                    v_packed: vp_buf.all(),
                    v_inv8: vi_buf.all(),
                    v_aux: va_buf.all(),
                    out_m: om_buf.all(),
                    out_l: ol_buf.all(),
                    out_v: ov_buf.all(),
                    status: st_buf.all(),
                    shape: bad_shape,
                })
                .is_err()
        );

        // Unaligned k_inv8 offset (bridge requires 4-byte offset alignment) must fail with
        // BadRequest before dispatch without poisoning TERMINAL.
        let ki_unaligned = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 1);
        assert!(matches!(
            rig.ctx.derived_k2v1_attn(DerivedK2v1Call {
                q: q_buf.all(),
                k_packed: kp_buf.all(),
                k_inv8: ki_unaligned.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_buf.all(),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: om_buf.all(),
                out_l: ol_buf.all(),
                out_v: ov_buf.all(),
                status: st_buf.all(),
                shape,
            }),
            Err(crate::EngError::BadRequest(_))
        ));

        // Overlapping output and input ranges must also fail with BadRequest before dispatch.
        assert!(matches!(
            rig.ctx.derived_k2v1_attn(DerivedK2v1Call {
                q: q_buf.all(),
                k_packed: kp_buf.all(),
                k_inv8: ki_buf.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_buf.all(),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: q_buf.range(0, splits * 4),
                out_l: ol_buf.all(),
                out_v: ov_buf.all(),
                status: st_buf.all(),
                shape,
            }),
            Err(crate::EngError::BadRequest(_))
        ));

        // Non-finite query must OR mask 4 into status (also proves refusals left context usable).
        let mut q_nan = q_vec.clone();
        q_nan[0] = f32::NAN;
        let qn_buf = Padded::new(&rig.ctx, &f32_bytes(&q_nan), 0);
        rig.ctx
            .derived_k2v1_attn(DerivedK2v1Call {
                q: qn_buf.all(),
                k_packed: kp_buf.all(),
                k_inv8: ki_buf.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_buf.all(),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: om_buf.all(),
                out_l: ol_buf.all(),
                out_v: ov_buf.all(),
                status: st_buf.all(),
                shape,
            })
            .expect("nan launch");
        assert_eq!(read_u32(&st_buf, "nan status"), 4);
    }
}

#[test]
fn metal_derived_k2v1_attn_handles_empty_splits_word_crossings_and_bad_aux() {
    let rig = Rig::new();
    let (hd, rows, splits) = (32usize, 5usize, 4usize);
    let mut k_bits = [0u8; 32];
    let mut v_bits = [0u8; 32];
    let k_active = [6u8, 5, 6, 5, 6, 5, 6, 5, 3, 2];
    let v_active = [5u8, 6, 5, 6, 5, 6, 3];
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

    let q_buf = Padded::new(&rig.ctx, &f32_bytes(&q_vec), 0);
    let kp_buf = Padded::new(&rig.ctx, &u32_bytes(&k_packed), 0);
    let ki_buf = Padded::new(&rig.ctx, &i8_bytes(&k_inv8), 0);
    let ka_buf = Padded::new(&rig.ctx, &f32_bytes(&k_aux), 0);
    let vp_buf = Padded::new(&rig.ctx, &u32_bytes(&v_packed), 0);
    let vi_buf = Padded::new(&rig.ctx, &i8_bytes(&v_inv8), 0);
    let va_buf = Padded::new(&rig.ctx, &f32_bytes(&v_aux), 0);
    let om_buf = Padded::new(&rig.ctx, &vec![0u8; splits * 4], 0);
    let ol_buf = Padded::new(&rig.ctx, &vec![0u8; splits * 4], 0);
    let ov_buf = Padded::new(&rig.ctx, &vec![0u8; splits * hd * 4], 0);
    let st_buf = Padded::new(&rig.ctx, &0u32.to_le_bytes(), 0);
    let shape = DerivedK2v1Shape {
        head_dim: hd,
        rows,
        k_row_words,
        v_row_words,
        n_splits: splits,
        scale,
    };
    rig.ctx
        .derived_k2v1_attn(DerivedK2v1Call {
            q: q_buf.all(),
            k_packed: kp_buf.all(),
            k_inv8: ki_buf.all(),
            k_aux: ka_buf.all(),
            v_packed: vp_buf.all(),
            v_inv8: vi_buf.all(),
            v_aux: va_buf.all(),
            out_m: om_buf.all(),
            out_l: ol_buf.all(),
            out_v: ov_buf.all(),
            status: st_buf.all(),
            shape,
        })
        .expect("edge launch");
    assert_eq!(read_u32(&st_buf, "edge status"), 0);
    let ms = floats(&om_buf.read("out_m"));
    let ls = floats(&ol_buf.read("out_l"));
    let vs = floats(&ov_buf.read("out_v"));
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
        "Metal mixed-bit empty-split parity drift: max_diff={max_diff}"
    );

    let mut bad_aux = k_aux;
    bad_aux[2 * hd] = 2.0;
    bad_aux[2 * hd + 1] = 0.0;
    bad_aux[2 * hd + 2] = 1.0;
    let ka_bad = Padded::new(&rig.ctx, &f32_bytes(&bad_aux), 0);
    rig.ctx
        .derived_k2v1_attn(DerivedK2v1Call {
            q: q_buf.all(),
            k_packed: kp_buf.all(),
            k_inv8: ki_buf.all(),
            k_aux: ka_bad.all(),
            v_packed: vp_buf.all(),
            v_inv8: vi_buf.all(),
            v_aux: va_buf.all(),
            out_m: om_buf.all(),
            out_l: ol_buf.all(),
            out_v: ov_buf.all(),
            status: st_buf.all(),
            shape,
        })
        .expect("bad aux launch");
    assert_eq!(read_u32(&st_buf, "bad aux status"), 4);
}

#[test]
#[ignore = "Metal GPU roofline sweep for 8192-row K2V1 DerivedPage"]
fn bench_metal_derived_k2v1_8192() {
    let rig = Rig::new();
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
    let k_bits = &k_aux[2 * hd..3 * hd];
    let v_bits = &v_aux[2 * hd..3 * hd];
    let k_active = k_bits.iter().filter(|&&b| b > 0.0).count();
    let v_active = v_bits.iter().filter(|&&b| b > 0.0).count();
    let k_all_b2 = k_bits.iter().all(|&b| b == 2.0);
    let v_all_b1 = v_bits.iter().all(|&b| b == 1.0);
    eprintln!(
        "METAL_PAGE_META D={hd} R={rows} kw={} vw={} k_active={k_active} v_active={v_active} k_all_b2={k_all_b2} v_all_b1={v_all_b1}",
        kp.row_words(),
        vp.row_words()
    );
    let q_buf = rig.ctx.upload(&f32_bytes(&synth(hd, 0x77))).expect("q");
    let kp_buf = rig.ctx.upload(&u32_bytes(kp.packed_rows())).expect("kp");
    let ki_buf = rig.ctx.upload(&i8_bytes(k_inv8)).expect("ki");
    let ka_buf = rig.ctx.upload(&f32_bytes(k_aux)).expect("ka");
    let vp_buf = rig.ctx.upload(&u32_bytes(vp.packed_rows())).expect("vp");
    let vi_buf = rig.ctx.upload(&i8_bytes(v_inv8)).expect("vi");
    let va_buf = rig.ctx.upload(&f32_bytes(v_aux)).expect("va");
    let max_splits = 256usize;
    let om_buf = rig.ctx.allocate(max_splits * 4).expect("om");
    let ol_buf = rig.ctx.allocate(max_splits * 4).expect("ol");
    let ov_buf = rig.ctx.allocate(max_splits * hd * 4).expect("ov");
    let st_buf = rig.ctx.upload(&0u32.to_le_bytes()).expect("st");
    let page_bytes = kp_buf.bytes()
        + ki_buf.bytes()
        + ka_buf.bytes()
        + vp_buf.bytes()
        + vi_buf.bytes()
        + va_buf.bytes();
    let row_bytes = (kp.row_words() + vp.row_words()) * 4;
    let table_bytes = ki_buf.bytes() + vi_buf.bytes() + ka_buf.bytes() + va_buf.bytes();

    for splits in [1usize, 8, 32, 64, 128, 256] {
        let call = DerivedK2v1Call {
            q: q_buf.range(0, q_buf.bytes()).expect("qr"),
            k_packed: kp_buf.range(0, kp_buf.bytes()).expect("kpr"),
            k_inv8: ki_buf.range(0, ki_buf.bytes()).expect("kir"),
            k_aux: ka_buf.range(0, ka_buf.bytes()).expect("kar"),
            v_packed: vp_buf.range(0, vp_buf.bytes()).expect("vpr"),
            v_inv8: vi_buf.range(0, vi_buf.bytes()).expect("vir"),
            v_aux: va_buf.range(0, va_buf.bytes()).expect("var"),
            out_m: om_buf.range(0, splits * 4).expect("omr"),
            out_l: ol_buf.range(0, splits * 4).expect("olr"),
            out_v: ov_buf.range(0, splits * hd * 4).expect("ovr"),
            status: st_buf.range(0, 4).expect("str"),
            shape: DerivedK2v1Shape {
                head_dim: hd,
                rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                scale: 1.0 / (hd as f32).sqrt(),
            },
        };
        let _ = rig.ctx.derived_k2v1_attn_timed(call, 4).expect("warmup");
        let repeats = 32usize;
        let total_ns = rig
            .ctx
            .derived_k2v1_attn_timed(call, repeats)
            .expect("timed");
        let us = (total_ns as f64 / 1e3) / repeats as f64;
        let eff_gbps = (page_bytes as f64 / 1e9) / (us / 1e6);
        let logical_bytes = rows * row_bytes + splits * table_bytes;
        let log_gbps = (logical_bytes as f64 / 1e9) / (us / 1e6);
        eprintln!(
            "METAL_SWEEP mode=mixed splits={splits:3} rows={rows} us={us:7.2} eff_gbps={eff_gbps:6.2} log_gbps={log_gbps:6.2}"
        );
    }

    for splits in [1usize, 8, 32] {
        let r_probe = splits;
        let call = DerivedK2v1Call {
            q: q_buf.range(0, q_buf.bytes()).expect("qr"),
            k_packed: kp_buf.range(0, r_probe * kp.row_words() * 4).expect("kpr"),
            k_inv8: ki_buf.range(0, ki_buf.bytes()).expect("kir"),
            k_aux: ka_buf.range(0, ka_buf.bytes()).expect("kar"),
            v_packed: vp_buf.range(0, r_probe * vp.row_words() * 4).expect("vpr"),
            v_inv8: vi_buf.range(0, vi_buf.bytes()).expect("vir"),
            v_aux: va_buf.range(0, va_buf.bytes()).expect("var"),
            out_m: om_buf.range(0, splits * 4).expect("omr"),
            out_l: ol_buf.range(0, splits * 4).expect("olr"),
            out_v: ov_buf.range(0, splits * hd * 4).expect("ovr"),
            status: st_buf.range(0, 4).expect("str"),
            shape: DerivedK2v1Shape {
                head_dim: hd,
                rows: r_probe,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                scale: 1.0 / (hd as f32).sqrt(),
            },
        };
        let _ = rig.ctx.derived_k2v1_attn_timed(call, 4).expect("warmup");
        let total_ns = rig.ctx.derived_k2v1_attn_timed(call, 32).expect("timed");
        let us = (total_ns as f64 / 1e3) / 32.0;
        eprintln!("METAL_SWEEP mode=phase02_only splits={splits:2} rows={r_probe:2} us={us:7.2}");
    }

    let mut ka_u = k_aux.to_vec();
    let mut va_u = v_aux.to_vec();
    for c in 0..hd {
        ka_u[2 * hd + c] = 2.0;
        va_u[2 * hd + c] = 1.0;
    }
    let kau_buf = rig.ctx.upload(&f32_bytes(&ka_u)).expect("kau");
    let vau_buf = rig.ctx.upload(&f32_bytes(&va_u)).expect("vau");
    let kw_u = (2 * hd) / 32;
    let vw_u = hd / 32 + 1;
    let kpu_buf = rig
        .ctx
        .upload(&u32_bytes(&vec![0x5555_aaaa_u32; rows * kw_u]))
        .expect("kpu");
    let vpu_buf = rig
        .ctx
        .upload(&u32_bytes(&vec![0x3c00_u32; rows * vw_u]))
        .expect("vpu");
    for splits in [1usize, 8, 32, 64] {
        let call = DerivedK2v1Call {
            q: q_buf.range(0, q_buf.bytes()).expect("qr"),
            k_packed: kpu_buf.range(0, kpu_buf.bytes()).expect("kpr"),
            k_inv8: ki_buf.range(0, ki_buf.bytes()).expect("kir"),
            k_aux: kau_buf.range(0, kau_buf.bytes()).expect("kar"),
            v_packed: vpu_buf.range(0, vpu_buf.bytes()).expect("vpr"),
            v_inv8: vi_buf.range(0, vi_buf.bytes()).expect("vir"),
            v_aux: vau_buf.range(0, vau_buf.bytes()).expect("var"),
            out_m: om_buf.range(0, splits * 4).expect("omr"),
            out_l: ol_buf.range(0, splits * 4).expect("olr"),
            out_v: ov_buf.range(0, splits * hd * 4).expect("ovr"),
            status: st_buf.range(0, 4).expect("str"),
            shape: DerivedK2v1Shape {
                head_dim: hd,
                rows,
                k_row_words: kw_u,
                v_row_words: vw_u,
                n_splits: splits,
                scale: 1.0 / (hd as f32).sqrt(),
            },
        };
        let _ = rig.ctx.derived_k2v1_attn_timed(call, 4).expect("warmup");
        let total_ns = rig.ctx.derived_k2v1_attn_timed(call, 32).expect("timed");
        let us = (total_ns as f64 / 1e3) / 32.0;
        let u_bytes = rows * (kw_u + vw_u) * 4 + table_bytes;
        let eff_gbps = (u_bytes as f64 / 1e9) / (us / 1e6);
        eprintln!(
            "METAL_SWEEP mode=uniform_k2v1 splits={splits:3} rows={rows} us={us:7.2} eff_gbps={eff_gbps:6.2}"
        );
    }
}

#[test]
fn metal_derived_k2v1_attn_gqa_matches_fast_linear_and_refuses_bad_shapes() {
    let rig = Rig::new();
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
    let q_buf = Padded::new(&rig.ctx, &f32_bytes(&q_all), 0);
    let kp_buf = Padded::new(&rig.ctx, &u32_bytes(kp.packed_rows()), 0);
    let ki_buf = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 0);
    let ka_buf = Padded::new(&rig.ctx, &f32_bytes(k_aux), 0);
    let vp_buf = Padded::new(&rig.ctx, &u32_bytes(vp.packed_rows()), 0);
    let vi_buf = Padded::new(&rig.ctx, &i8_bytes(v_inv8), 0);
    let va_buf = Padded::new(&rig.ctx, &f32_bytes(v_aux), 0);
    let om_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let ol_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let ov_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * hd * 4], 0);
    let st_buf = Padded::new(&rig.ctx, &0u32.to_le_bytes(), 0);
    let shape = DerivedK2v1GqaShape {
        head_dim: hd,
        rows,
        k_row_words: kp.row_words(),
        v_row_words: vp.row_words(),
        n_splits: splits,
        gqa_group: gqa,
        scale,
    };
    let call = DerivedK2v1GqaCall {
        q: q_buf.all(),
        k_packed: kp_buf.all(),
        k_inv8: ki_buf.all(),
        k_aux: ka_buf.all(),
        v_packed: vp_buf.all(),
        v_inv8: vi_buf.all(),
        v_aux: va_buf.all(),
        out_m: om_buf.all(),
        out_l: ol_buf.all(),
        out_v: ov_buf.all(),
        status: st_buf.all(),
        shape,
    };
    for tile_g in [2usize, 4, 8] {
        rig.ctx
            .derived_k2v1_attn_gqa(call, tile_g)
            .expect("gqa launch");
        assert_eq!(read_u32(&st_buf, "status"), 0);
        let ms = floats(&om_buf.read("out_m"));
        let ls = floats(&ol_buf.read("out_l"));
        let vs = floats(&ov_buf.read("out_v"));
        let sink = 0.25f64;
        for g in 0..gqa {
            let got = merge_splits(
                &ms[g * splits..(g + 1) * splits],
                &ls[g * splits..(g + 1) * splits],
                &vs[g * splits * hd..(g + 1) * splits * hd],
                hd,
                sink,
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
            .finish(sink)
            .expect("finish");
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-4,
                "tile_g={tile_g} head={g}: max_diff={max_diff}"
            );
        }
    }
    // Check invalid gqa_group == 0, bad tile_g, alignment/overlap refusal, partial-tile
    // gqa_group = 5, empty split (rows = 5, n_splits = 4), and NaN q status |= 4.
    let mut bad = call;
    bad.shape.gqa_group = 0;
    assert!(rig.ctx.derived_k2v1_attn_gqa(bad, 8).is_err());
    assert!(rig.ctx.derived_k2v1_attn_gqa(call, 6).is_err());
    let ki_unaligned = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 1);
    let mut unaligned = call;
    unaligned.k_inv8 = ki_unaligned.all();
    assert!(matches!(
        rig.ctx.derived_k2v1_attn_gqa(unaligned, 8),
        Err(crate::EngError::BadRequest(_))
    ));
    let mut overlapped = call;
    overlapped.out_m = q_buf.range(0, gqa * splits * 4);
    assert!(matches!(
        rig.ctx.derived_k2v1_attn_gqa(overlapped, 8),
        Err(crate::EngError::BadRequest(_))
    ));

    let gqa5 = 5usize;
    let gqa5_splits = 4usize;
    let gqa5_rows = 5usize;
    let gqa5_call = DerivedK2v1GqaCall {
        q: q_buf.range(0, gqa5 * hd * 4),
        k_packed: kp_buf.range(0, gqa5_rows * kp.row_words() * 4),
        k_inv8: ki_buf.all(),
        k_aux: ka_buf.all(),
        v_packed: vp_buf.range(0, gqa5_rows * vp.row_words() * 4),
        v_inv8: vi_buf.all(),
        v_aux: va_buf.all(),
        out_m: om_buf.range(0, gqa5 * gqa5_splits * 4),
        out_l: ol_buf.range(0, gqa5 * gqa5_splits * 4),
        out_v: ov_buf.range(0, gqa5 * gqa5_splits * hd * 4),
        status: st_buf.all(),
        shape: DerivedK2v1GqaShape {
            head_dim: hd,
            rows: gqa5_rows,
            k_row_words: kp.row_words(),
            v_row_words: vp.row_words(),
            n_splits: gqa5_splits,
            gqa_group: gqa5,
            scale,
        },
    };
    for tile_g in [4usize, 8] {
        rig.ctx
            .derived_k2v1_attn_gqa(gqa5_call, tile_g)
            .expect("gqa5 empty-split launch");
        assert_eq!(read_u32(&st_buf, "gqa5 status"), 0);
        let ms = floats(&om_buf.read("out_m"));
        let ls = floats(&ol_buf.read("out_l"));
        let vs = floats(&ov_buf.read("out_v"));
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
                "gqa5 tile_g={tile_g} head={g}: max_diff={max_diff}"
            );
        }
    }

    let mut q_nan = q_all;
    q_nan[3 * hd] = f32::NAN;
    let qn_buf = Padded::new(&rig.ctx, &f32_bytes(&q_nan), 0);
    let mut nan_call = call;
    nan_call.q = qn_buf.all();
    rig.ctx
        .derived_k2v1_attn_gqa(nan_call, 8)
        .expect("gqa nan launch");
    assert_eq!(read_u32(&st_buf, "gqa nan status"), 4);
}

#[test]
#[ignore = "Metal GPU roofline sweep comparing 8x single-head vs 4-head and 8-head grouped tiles"]
fn bench_metal_derived_k2v1_gqa_8192() {
    let rig = Rig::new();
    let (hd, rows, gqa, seed) = (256usize, 8192usize, 8usize, 0x9922u32);
    let tenant = [9u8; 32];
    let k_data = synth(rows * hd, seed);
    let v_data = synth(rows * hd, seed ^ 0x33);
    let mk = mixed_metric(hd, seed ^ 0x66);
    let mv = mixed_metric(hd, seed ^ 0xaa);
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
    let q_buf = rig
        .ctx
        .upload(&f32_bytes(&synth(gqa * hd, 0x77)))
        .expect("q");
    let kp_buf = rig.ctx.upload(&u32_bytes(kp.packed_rows())).expect("kp");
    let ki_buf = rig.ctx.upload(&i8_bytes(k_inv8)).expect("ki");
    let ka_buf = rig.ctx.upload(&f32_bytes(k_aux)).expect("ka");
    let vp_buf = rig.ctx.upload(&u32_bytes(vp.packed_rows())).expect("vp");
    let vi_buf = rig.ctx.upload(&i8_bytes(v_inv8)).expect("vi");
    let va_buf = rig.ctx.upload(&f32_bytes(v_aux)).expect("va");
    let max_splits = 256usize;
    let om_buf = rig.ctx.allocate(gqa * max_splits * 4).expect("om");
    let ol_buf = rig.ctx.allocate(gqa * max_splits * 4).expect("ol");
    let ov_buf = rig.ctx.allocate(gqa * max_splits * hd * 4).expect("ov");
    let st_buf = rig.ctx.upload(&0u32.to_le_bytes()).expect("st");
    let page_bytes = kp_buf.bytes()
        + ki_buf.bytes()
        + ka_buf.bytes()
        + vp_buf.bytes()
        + vi_buf.bytes()
        + va_buf.bytes();
    let f16_eq_bytes = gqa * rows * hd * 2 * 2;
    let scale = 1.0 / (hd as f32).sqrt();
    for splits in [8usize, 16, 24, 32, 48, 64, 128] {
        let one = DerivedK2v1Call {
            q: q_buf.range(0, hd * 4).expect("qr"),
            k_packed: kp_buf.range(0, kp_buf.bytes()).expect("kp"),
            k_inv8: ki_buf.range(0, ki_buf.bytes()).expect("ki"),
            k_aux: ka_buf.range(0, ka_buf.bytes()).expect("ka"),
            v_packed: vp_buf.range(0, vp_buf.bytes()).expect("vp"),
            v_inv8: vi_buf.range(0, vi_buf.bytes()).expect("vi"),
            v_aux: va_buf.range(0, va_buf.bytes()).expect("va"),
            out_m: om_buf.range(0, splits * 4).expect("om"),
            out_l: ol_buf.range(0, splits * 4).expect("ol"),
            out_v: ov_buf.range(0, splits * hd * 4).expect("ov"),
            status: st_buf.range(0, 4).expect("st"),
            shape: DerivedK2v1Shape {
                head_dim: hd,
                rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                scale,
            },
        };
        let _ = rig.ctx.derived_k2v1_attn_timed(one, 4).expect("w1");
        let one_us = (rig.ctx.derived_k2v1_attn_timed(one, 32).expect("t1") as f64 / 1e3) / 32.0;
        let gqa_call = DerivedK2v1GqaCall {
            q: q_buf.range(0, gqa * hd * 4).expect("qg"),
            k_packed: kp_buf.range(0, kp_buf.bytes()).expect("kp"),
            k_inv8: ki_buf.range(0, ki_buf.bytes()).expect("ki"),
            k_aux: ka_buf.range(0, ka_buf.bytes()).expect("ka"),
            v_packed: vp_buf.range(0, vp_buf.bytes()).expect("vp"),
            v_inv8: vi_buf.range(0, vi_buf.bytes()).expect("vi"),
            v_aux: va_buf.range(0, va_buf.bytes()).expect("va"),
            out_m: om_buf.range(0, gqa * splits * 4).expect("om"),
            out_l: ol_buf.range(0, gqa * splits * 4).expect("ol"),
            out_v: ov_buf.range(0, gqa * splits * hd * 4).expect("ov"),
            status: st_buf.range(0, 4).expect("st"),
            shape: DerivedK2v1GqaShape {
                head_dim: hd,
                rows,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                gqa_group: gqa,
                scale,
            },
        };
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, 2, 4)
            .expect("w2");
        let g2_us = (rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, 2, 32)
            .expect("t2") as f64
            / 1e3)
            / 32.0;
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, 4, 4)
            .expect("w4");
        let g4_us = (rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, 4, 32)
            .expect("t4") as f64
            / 1e3)
            / 32.0;
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, 8, 4)
            .expect("w8");
        let g8_us = (rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, 8, 32)
            .expect("t8") as f64
            / 1e3)
            / 32.0;
        let s8_us = one_us * gqa as f64;
        let g2_f16 = (f16_eq_bytes as f64 / 1e9) / (g2_us / 1e6);
        let g8_f16 = (f16_eq_bytes as f64 / 1e9) / (g8_us / 1e6);
        let g4_f16 = (f16_eq_bytes as f64 / 1e9) / (g4_us / 1e6);
        eprintln!(
            "METAL_GQA_SWEEP gqa={gqa} splits={splits:3} page_bytes={page_bytes} 1head={one_us:6.2}us 8x1={s8_us:6.2}us gqa2={g2_us:6.2}us({g2_f16:7.2}GB/s_F16eq,{:.2}x) gqa4={g4_us:6.2}us({g4_f16:7.2}GB/s_F16eq,{:.2}x) gqa8={g8_us:6.2}us({g8_f16:7.2}GB/s_F16eq,{:.2}x)",
            s8_us / g2_us,
            s8_us / g4_us,
            s8_us / g8_us
        );
    }
    for splits in [16usize, 32, 64] {
        let gqa_p02 = DerivedK2v1GqaCall {
            q: q_buf.range(0, gqa * hd * 4).expect("qg"),
            k_packed: kp_buf.range(0, splits * kp.row_words() * 4).expect("kp"),
            k_inv8: ki_buf.range(0, ki_buf.bytes()).expect("ki"),
            k_aux: ka_buf.range(0, ka_buf.bytes()).expect("ka"),
            v_packed: vp_buf.range(0, splits * vp.row_words() * 4).expect("vp"),
            v_inv8: vi_buf.range(0, vi_buf.bytes()).expect("vi"),
            v_aux: va_buf.range(0, va_buf.bytes()).expect("va"),
            out_m: om_buf.range(0, gqa * splits * 4).expect("om"),
            out_l: ol_buf.range(0, gqa * splits * 4).expect("ol"),
            out_v: ov_buf.range(0, gqa * splits * hd * 4).expect("ov"),
            status: st_buf.range(0, 4).expect("st"),
            shape: DerivedK2v1GqaShape {
                head_dim: hd,
                rows: splits,
                k_row_words: kp.row_words(),
                v_row_words: vp.row_words(),
                n_splits: splits,
                gqa_group: gqa,
                scale,
            },
        };
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_p02, 4, 4)
            .expect("wp4");
        let g4_p02 = (rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_p02, 4, 32)
            .expect("tp4") as f64
            / 1e3)
            / 32.0;
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_p02, 8, 4)
            .expect("wp8");
        let g8_p02 = (rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_p02, 8, 32)
            .expect("tp8") as f64
            / 1e3)
            / 32.0;
        eprintln!(
            "METAL_GQA_P02 splits={splits:3} rows={splits:3} gqa4={g4_p02:6.2}us gqa8={g8_p02:6.2}us"
        );
    }
}
