//! Device tests (Apple Silicon Metal) for `derived_k2v1_attn`: parity against `fast_linear`,
//! empty splits, 32-bit word-boundary bit crossings, and trailing zero-bit components. The tests
//! also cover fail-closed status `4` checks, wrapper refusals, sentinel protection, and an
//! ignored GPU microbench.

use std::sync::Arc;

use super::{
    DerivedExactTailCall, DerivedExactTailShape, DerivedK2v1Call, DerivedK2v1GqaCall,
    DerivedK2v1GqaShape, DerivedK2v1MergeCall, DerivedK2v1MergeCombineCall,
    DerivedK2v1MergeCombineShape, DerivedK2v1MergeShape, DerivedK2v1Shape, DerivedKvPackCall,
    DerivedKvPackShape, KERNEL_GQA4, KERNEL_GQA4_D128, KERNEL_GQA4_EXACT, KERNEL_GQA4_EXACT_D128,
    recommended_multipage_tile_g, recommended_tile_g,
};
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
    for tile_g in [2usize, 4, 8] {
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

#[test]
fn metal_derived_k2v1_merge_matches_host_and_refuses_bad_inputs() {
    assert_eq!(recommended_tile_g(8), 2);
    assert_eq!(recommended_tile_g(24), 2);
    assert_eq!(recommended_tile_g(32), 4);
    assert_eq!(recommended_tile_g(64), 4);

    let rig = Rig::new();
    let (hd, gqa, n_pages, n_splits) = (256usize, 8usize, 2usize, 140usize);
    let total_parts = n_pages * n_splits;
    let mut in_m = vec![f32::NEG_INFINITY; total_parts * gqa];
    let mut in_l = vec![0.0f32; total_parts * gqa];
    let mut in_v = vec![0.0f32; total_parts * gqa * hd];
    let m_src = synth(total_parts * gqa, 0x71);
    let l_src = synth(total_parts * gqa, 0x72);
    let v_src = synth(total_parts * gqa * hd, 0x73);
    for page in 0..n_pages {
        for g in 0..gqa {
            for s in 0..n_splits {
                let off = (page * gqa + g) * n_splits + s;
                // Leave a few empty splits (including one poisoned in_v entry) to prove skip safety.
                if (page + g + s).is_multiple_of(19) {
                    in_m[off] = f32::NEG_INFINITY;
                    in_l[off] = 0.0;
                    for d in 0..hd {
                        in_v[off * hd + d] = f32::NAN;
                    }
                } else {
                    in_m[off] = m_src[off] * 2.5;
                    in_l[off] = l_src[off].abs() + 0.05;
                    for d in 0..hd {
                        in_v[off * hd + d] = v_src[off * hd + d];
                    }
                }
            }
        }
    }
    let m_buf = Padded::new(&rig.ctx, &f32_bytes(&in_m), 0);
    let l_buf = Padded::new(&rig.ctx, &f32_bytes(&in_l), 0);
    let v_buf = Padded::new(&rig.ctx, &f32_bytes(&in_v), 0);
    let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
    let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let sink = 0.35f32;
    let call = DerivedK2v1MergeCall {
        in_m: m_buf.all(),
        in_l: l_buf.all(),
        in_v: v_buf.all(),
        out: out_buf.all(),
        status: st_buf.all(),
        shape: DerivedK2v1MergeShape {
            head_dim: hd,
            gqa_group: gqa,
            n_pages,
            n_splits,
            sink_logit: sink,
        },
    };
    rig.ctx.derived_k2v1_merge(call).expect("merge");
    assert_eq!(read_u32(&st_buf, "merge status"), 0);
    let got = floats(&out_buf.read("out"));
    let mut max_diff = 0.0f64;
    for g in 0..gqa {
        let mut ms = Vec::with_capacity(total_parts);
        let mut ls = Vec::with_capacity(total_parts);
        let mut vs = Vec::with_capacity(total_parts * hd);
        for page in 0..n_pages {
            for s in 0..n_splits {
                let off = (page * gqa + g) * n_splits + s;
                ms.push(in_m[off]);
                ls.push(in_l[off]);
                vs.extend_from_slice(&in_v[off * hd..(off + 1) * hd]);
            }
        }
        let want = merge_splits(&ms, &ls, &vs, hd, f64::from(sink));
        for d in 0..hd {
            max_diff = max_diff.max((f64::from(got[g * hd + d]) - want[d]).abs());
        }
    }
    assert!(max_diff < 1e-5, "merge max_diff={max_diff}");

    // All-empty with -INFINITY sink writes finite zeros with status == 0.
    let empty_m = Padded::new(&rig.ctx, &f32_bytes(&vec![f32::NEG_INFINITY; gqa * 4]), 0);
    let empty_l = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0f32; gqa * 4]), 0);
    let empty_v = Padded::new(&rig.ctx, &f32_bytes(&vec![f32::NAN; gqa * 4 * hd]), 0);
    let empty_out = Padded::new(&rig.ctx, &f32_bytes(&vec![1.0f32; gqa * hd]), 0);
    let empty_st = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    rig.ctx
        .derived_k2v1_merge(DerivedK2v1MergeCall {
            in_m: empty_m.all(),
            in_l: empty_l.all(),
            in_v: empty_v.all(),
            out: empty_out.all(),
            status: empty_st.all(),
            shape: DerivedK2v1MergeShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages: 1,
                n_splits: 4,
                sink_logit: f32::NEG_INFINITY,
            },
        })
        .expect("all-empty merge");
    assert_eq!(read_u32(&empty_st, "empty status"), 0);
    assert!(
        floats(&empty_out.read("empty out"))
            .iter()
            .all(|&v| v == 0.0)
    );

    // Poisoned active split (s=1, head 0) sets status |= 4 and leaves head 0's output untouched.
    let mut bad_l = in_l.clone();
    assert!(bad_l[1] > 0.0, "s=1 must be an active split");
    bad_l[1] = f32::NAN;
    let bad_l_buf = Padded::new(&rig.ctx, &f32_bytes(&bad_l), 0);
    let keep_out = Padded::new(&rig.ctx, &f32_bytes(&vec![7.0f32; gqa * hd]), 0);
    let bad_st = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    rig.ctx
        .derived_k2v1_merge(DerivedK2v1MergeCall {
            in_m: m_buf.all(),
            in_l: bad_l_buf.all(),
            in_v: v_buf.all(),
            out: keep_out.all(),
            status: bad_st.all(),
            shape: call.shape,
        })
        .expect("bad_l merge");
    assert_eq!(read_u32(&bad_st, "bad_l status"), 4);
    assert!(
        floats(&keep_out.read("keep out"))[..hd]
            .iter()
            .all(|&v| v == 7.0)
    );

    // Poisoned active in_v (s=1, head 0, d=3 -> d_tile=0) sets status |= 4 and leaves tile 0 untouched.
    let mut bad_v = in_v.clone();
    bad_v[hd + 3] = f32::NAN;
    let bad_v_buf = Padded::new(&rig.ctx, &f32_bytes(&bad_v), 0);
    let keep_v_out = Padded::new(&rig.ctx, &f32_bytes(&vec![9.0f32; gqa * hd]), 0);
    let bad_v_st = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    rig.ctx
        .derived_k2v1_merge(DerivedK2v1MergeCall {
            in_m: m_buf.all(),
            in_l: l_buf.all(),
            in_v: bad_v_buf.all(),
            out: keep_v_out.all(),
            status: bad_v_st.all(),
            shape: call.shape,
        })
        .expect("bad_v merge");
    assert_eq!(read_u32(&bad_v_st, "bad_v status"), 4);
    assert!(
        floats(&keep_v_out.read("keep_v out"))[..32]
            .iter()
            .all(|&v| v == 9.0)
    );

    // Host wrapper refusals: NaN sink, +inf sink, overlapping output.
    let mut bad_sink = call;
    bad_sink.shape.sink_logit = f32::NAN;
    assert!(rig.ctx.derived_k2v1_merge(bad_sink).is_err());
    bad_sink.shape.sink_logit = f32::INFINITY;
    assert!(rig.ctx.derived_k2v1_merge(bad_sink).is_err());
    let mut overlap = call;
    overlap.out = v_buf.range(0, gqa * hd * 4);
    assert!(rig.ctx.derived_k2v1_merge(overlap).is_err());
}

#[test]
#[ignore = "Metal GPU microbenchmark: gqa + merge end-to-end latency on 8192-row K2V1 page"]
fn bench_metal_derived_k2v1_gqa_merged_8192() {
    let rig = Rig::new();
    let (hd, rows, gqa) = (256usize, 8192usize, 8usize);
    let tenant = [0x61u8; 32];
    let k_data = synth(rows * hd, 0x91);
    let v_data = synth(rows * hd, 0x92);
    let mk = mixed_metric(hd, 0x93);
    let mv = mixed_metric(hd, 0x94);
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
    let q_data = synth(gqa * hd, 0x95);
    let q_buf = Padded::new(&rig.ctx, &f32_bytes(&q_data), 0);
    let kp_buf = Padded::new(&rig.ctx, &u32_bytes(kp.packed_rows()), 0);
    let ki_buf = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 0);
    let ka_buf = Padded::new(&rig.ctx, &f32_bytes(k_aux), 0);
    let vp_buf = Padded::new(&rig.ctx, &u32_bytes(vp.packed_rows()), 0);
    let vi_buf = Padded::new(&rig.ctx, &i8_bytes(v_inv8), 0);
    let va_buf = Padded::new(&rig.ctx, &f32_bytes(v_aux), 0);
    let max_sp = 64usize;
    let om_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * max_sp * 4], 0);
    let ol_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * max_sp * 4], 0);
    let ov_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * max_sp * hd * 4], 0);
    let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
    let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let scale = (hd as f32).sqrt().recip();
    for splits in [16usize, 24, 32, 48, 64] {
        let tile_g = recommended_tile_g(splits);
        let gqa_call = DerivedK2v1GqaCall {
            q: q_buf.all(),
            k_packed: kp_buf.all(),
            k_inv8: ki_buf.all(),
            k_aux: ka_buf.all(),
            v_packed: vp_buf.all(),
            v_inv8: vi_buf.all(),
            v_aux: va_buf.all(),
            out_m: om_buf.range(0, gqa * splits * 4),
            out_l: ol_buf.range(0, gqa * splits * 4),
            out_v: ov_buf.range(0, gqa * splits * hd * 4),
            status: st_buf.all(),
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
        let merge_call = DerivedK2v1MergeCall {
            in_m: om_buf.range(0, gqa * splits * 4),
            in_l: ol_buf.range(0, gqa * splits * 4),
            in_v: ov_buf.range(0, gqa * splits * hd * 4),
            out: out_buf.all(),
            status: st_buf.all(),
            shape: DerivedK2v1MergeShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages: 1,
                n_splits: splits,
                sink_logit: 0.0,
            },
        };
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, tile_g, 4)
            .expect("wa");
        let attn_us = (rig
            .ctx
            .derived_k2v1_attn_gqa_timed(gqa_call, tile_g, 32)
            .expect("ta") as f64
            / 1e3)
            / 32.0;
        let _ = rig
            .ctx
            .derived_k2v1_attn_gqa_merged_timed(gqa_call, tile_g, merge_call, 4)
            .expect("wm");
        let merged_us = (rig
            .ctx
            .derived_k2v1_attn_gqa_merged_timed(gqa_call, tile_g, merge_call, 32)
            .expect("tm") as f64
            / 1e3)
            / 32.0;
        eprintln!(
            "METAL_GQA_MERGED splits={splits:3} tile_g={tile_g} attn={attn_us:6.2}us attn+merge={merged_us:6.2}us merge_oh={:5.2}us",
            merged_us - attn_us
        );
    }
}

#[test]
#[ignore = "Metal GPU cross-family sweep: 128/256 head_dim and 4/8/16 group up to 256K tokens"]
fn bench_metal_derived_k2v1_xfamily_32k_256k() {
    let rig = Rig::new();
    let rows = 8192usize;
    let max_pages = 32usize;
    let max_sp = 48usize;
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
        let kp_bytes_one = u32_bytes(kp.packed_rows());
        let vp_bytes_one = u32_bytes(vp.packed_rows());
        // Allocate distinct page slots in device memory so 32K..256K sweeps read distinct buffers.
        let mut kp_all = Vec::with_capacity(max_pages * kp_bytes_one.len());
        let mut vp_all = Vec::with_capacity(max_pages * vp_bytes_one.len());
        for _ in 0..max_pages {
            kp_all.extend_from_slice(&kp_bytes_one);
            vp_all.extend_from_slice(&vp_bytes_one);
        }
        let q_buf = Padded::new(&rig.ctx, &f32_bytes(&synth(gqa * hd, 0x19)), 0);
        let kp_pool = Padded::new(&rig.ctx, &kp_all, 0);
        let vp_pool = Padded::new(&rig.ctx, &vp_all, 0);
        let ki_buf = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 0);
        let ka_buf = Padded::new(&rig.ctx, &f32_bytes(k_aux), 0);
        let vi_buf = Padded::new(&rig.ctx, &i8_bytes(v_inv8), 0);
        let va_buf = Padded::new(&rig.ctx, &f32_bytes(v_aux), 0);
        let om_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * 4], 0);
        let ol_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * 4], 0);
        let ov_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * hd * 4], 0);
        let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
        let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
        let scale = (hd as f32).sqrt().recip();
        let page_bytes = kp_bytes_one.len()
            + vp_bytes_one.len()
            + k_inv8.len()
            + k_aux.len() * 4
            + v_inv8.len()
            + v_aux.len() * 4;
        let f16_page = gqa * rows * hd * 4;
        let mut best = (f64::INFINITY, 4usize, 32usize);
        for tile_g in [2usize, 4, 8] {
            for splits in [16usize, 24, 32, 48] {
                let c = DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_pool.range(0, kp_bytes_one.len()),
                    k_inv8: ki_buf.all(),
                    k_aux: ka_buf.all(),
                    v_packed: vp_pool.range(0, vp_bytes_one.len()),
                    v_inv8: vi_buf.all(),
                    v_aux: va_buf.all(),
                    out_m: om_buf.range(0, gqa * splits * 4),
                    out_l: ol_buf.range(0, gqa * splits * 4),
                    out_v: ov_buf.range(0, gqa * splits * hd * 4),
                    status: st_buf.all(),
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
                    .derived_k2v1_attn_gqa_timed(c, tile_g, 4)
                    .expect("w");
                let us = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_timed(c, tile_g, 24)
                    .expect("t") as f64
                    / 1e3)
                    / 24.0;
                if us < best.0 {
                    best = (us, tile_g, splits);
                }
            }
        }
        let (best_us, best_tg, best_sp) = best;
        eprintln!(
            "METAL_XF_BEST hd={hd:3} gqa={gqa:2} tile_g={best_tg} splits={best_sp:2} page_bytes={page_bytes} 1p={best_us:6.2}us phys={:6.2}GB/s f16eq={:7.2}GB/s",
            (page_bytes as f64 / 1e9) / (best_us / 1e6),
            (f16_page as f64 / 1e9) / (best_us / 1e6)
        );
        for n_pages in [4usize, 8, 16, 32] {
            let attns: Vec<DerivedK2v1GqaCall<'_>> = (0..n_pages)
                .map(|p| DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_pool.range(p * kp_bytes_one.len(), kp_bytes_one.len()),
                    k_inv8: ki_buf.all(),
                    k_aux: ka_buf.all(),
                    v_packed: vp_pool.range(p * vp_bytes_one.len(), vp_bytes_one.len()),
                    v_inv8: vi_buf.all(),
                    v_aux: va_buf.all(),
                    out_m: om_buf.range(p * gqa * best_sp * 4, gqa * best_sp * 4),
                    out_l: ol_buf.range(p * gqa * best_sp * 4, gqa * best_sp * 4),
                    out_v: ov_buf.range(p * gqa * best_sp * hd * 4, gqa * best_sp * hd * 4),
                    status: st_buf.all(),
                    shape: DerivedK2v1GqaShape {
                        head_dim: hd,
                        rows,
                        k_row_words: kp.row_words(),
                        v_row_words: vp.row_words(),
                        n_splits: best_sp,
                        gqa_group: gqa,
                        scale,
                    },
                })
                .collect();
            let merge = DerivedK2v1MergeCall {
                in_m: om_buf.range(0, n_pages * gqa * best_sp * 4),
                in_l: ol_buf.range(0, n_pages * gqa * best_sp * 4),
                in_v: ov_buf.range(0, n_pages * gqa * best_sp * hd * 4),
                out: out_buf.all(),
                status: st_buf.all(),
                shape: DerivedK2v1MergeShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages,
                    n_splits: best_sp,
                    sink_logit: 0.0,
                },
            };
            let reps = if n_pages >= 16 { 4usize } else { 8 };
            let _ = rig
                .ctx
                .derived_k2v1_attn_gqa_multipage_merged_timed(&attns, best_tg, None, 2)
                .expect("wa");
            let _ = rig
                .ctx
                .derived_k2v1_attn_gqa_multipage_merged_timed(&attns, best_tg, Some(merge), 2)
                .expect("wm");
            let _ = rig
                .ctx
                .derived_k2v1_attn_gqa_multipage_merged_timed(&[], best_tg, Some(merge), 2)
                .expect("wmo");
            let mut attn_trials = [0.0f64; 3];
            let mut total_trials = [0.0f64; 3];
            let mut merge_trials = [0.0f64; 3];
            for t in 0..3 {
                attn_trials[t] = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_multipage_merged_timed(&attns, best_tg, None, reps)
                    .expect("ta") as f64
                    / 1e3)
                    / reps as f64;
                total_trials[t] = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_multipage_merged_timed(
                        &attns,
                        best_tg,
                        Some(merge),
                        reps,
                    )
                    .expect("tm") as f64
                    / 1e3)
                    / reps as f64;
                merge_trials[t] = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_multipage_merged_timed(&[], best_tg, Some(merge), 16)
                    .expect("tmo") as f64
                    / 1e3)
                    / 16.0;
            }
            attn_trials.sort_by(f64::total_cmp);
            total_trials.sort_by(f64::total_cmp);
            merge_trials.sort_by(f64::total_cmp);
            let attn_us = attn_trials[1];
            let total_us = total_trials[1];
            let merge_us = merge_trials[1];
            assert_eq!(read_u32(&st_buf, "xf status"), 0);
            assert!(
                floats(&out_buf.read("xf out"))
                    .iter()
                    .all(|v| v.is_finite())
            );
            let total_phys = n_pages * page_bytes;
            let total_f16 = n_pages * f16_page;
            eprintln!(
                "METAL_XF_CTX hd={hd:3} gqa={gqa:2} ctx={:6} p={n_pages:2} attn={attn_us:7.2}us total={total_us:7.2}us(min={:.2},max={:.2}) merge_only={merge_us:6.2}us(min={:.2},max={:.2}) delta_oh={:6.2}us phys={:6.2}GB/s f16eq={:7.2}GB/s",
                n_pages * rows,
                total_trials[0],
                total_trials[2],
                merge_trials[0],
                merge_trials[2],
                total_us - attn_us,
                (total_phys as f64 / 1e9) / (total_us / 1e6),
                (total_f16 as f64 / 1e9) / (total_us / 1e6),
            );
        }
    }
}

#[test]
fn metal_derived_k2v1_attn_gqa_multipage_3d_matches_per_page_and_refuses_bad_shapes() {
    let rig = Rig::new();
    let (hd, rows, gqa, splits, tile_g) = (128usize, 64usize, 5usize, 8usize, 4usize);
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
            u32_bytes(kp.packed_rows()),
            u32_bytes(vp.packed_rows()),
            i8_bytes(ki),
            f32_bytes(ka),
            i8_bytes(vi),
            f32_bytes(va),
        )
    };

    let p0 = mk_page(0x111);
    let p1 = mk_page(0x222);
    let (kw, vw) = (p0.0, p0.1);
    assert_eq!((p1.0, p1.1), (kw, vw));
    let q_buf = Padded::new(&rig.ctx, &f32_bytes(&synth(gqa * hd, 0x77)), 0);

    // Case 1: table_shared = true across 3 pages (reusing p0 tables, distinct packed rows).
    let n_shared = 3usize;
    let mut kp_s = Vec::new();
    let mut vp_s = Vec::new();
    for pg in [&p0, &p1, &p0] {
        kp_s.extend_from_slice(&pg.2);
        vp_s.extend_from_slice(&pg.3);
    }
    let kp_s_buf = Padded::new(&rig.ctx, &kp_s, 0);
    let vp_s_buf = Padded::new(&rig.ctx, &vp_s, 0);
    let ki0 = Padded::new(&rig.ctx, &p0.4, 0);
    let ka0 = Padded::new(&rig.ctx, &p0.5, 0);
    let vi0 = Padded::new(&rig.ctx, &p0.6, 0);
    let va0 = Padded::new(&rig.ctx, &p0.7, 0);
    let ml_bytes = n_shared * gqa * splits * 4;
    let v_bytes = ml_bytes * hd;
    let om_ref = Padded::new(&rig.ctx, &vec![0u8; ml_bytes], 0);
    let ol_ref = Padded::new(&rig.ctx, &vec![0u8; ml_bytes], 0);
    let ov_ref = Padded::new(&rig.ctx, &vec![0u8; v_bytes], 0);
    let om_3d = Padded::new(&rig.ctx, &vec![0u8; ml_bytes], 0);
    let ol_3d = Padded::new(&rig.ctx, &vec![0u8; ml_bytes], 0);
    let ov_3d = Padded::new(&rig.ctx, &vec![0u8; v_bytes], 0);
    let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let shape = DerivedK2v1GqaShape {
        head_dim: hd,
        rows,
        k_row_words: kw,
        v_row_words: vw,
        n_splits: splits,
        gqa_group: gqa,
        scale,
    };
    for p in 0..n_shared {
        let off = p * gqa * splits * 4;
        rig.ctx
            .derived_k2v1_attn_gqa(
                DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_s_buf.range(p * p0.2.len(), p0.2.len()),
                    k_inv8: ki0.all(),
                    k_aux: ka0.all(),
                    v_packed: vp_s_buf.range(p * p0.3.len(), p0.3.len()),
                    v_inv8: vi0.all(),
                    v_aux: va0.all(),
                    out_m: om_ref.range(off, gqa * splits * 4),
                    out_l: ol_ref.range(off, gqa * splits * 4),
                    out_v: ov_ref.range(off * hd, gqa * splits * hd * 4),
                    status: st_buf.all(),
                    shape,
                },
                tile_g,
            )
            .expect("ref page");
    }
    rig.ctx
        .derived_k2v1_attn_gqa_pages(
            DerivedK2v1GqaCall {
                q: q_buf.all(),
                k_packed: kp_s_buf.all(),
                k_inv8: ki0.all(),
                k_aux: ka0.all(),
                v_packed: vp_s_buf.all(),
                v_inv8: vi0.all(),
                v_aux: va0.all(),
                out_m: om_3d.all(),
                out_l: ol_3d.all(),
                out_v: ov_3d.all(),
                status: st_buf.all(),
                shape,
            },
            tile_g,
            n_shared,
            true,
        )
        .expect("3d shared");
    assert_eq!(read_u32(&st_buf, "shared st"), 0);
    assert_eq!(om_3d.read("om"), om_ref.read("om"));
    assert_eq!(ol_3d.read("ol"), ol_ref.read("ol"));
    assert_eq!(ov_3d.read("ov"), ov_ref.read("ov"));

    // Case 2: table_shared = false with distinct per-page transform tables.
    let n_ind = 2usize;
    let kp_i = Padded::new(&rig.ctx, &[p0.2.clone(), p1.2.clone()].concat(), 0);
    let vp_i = Padded::new(&rig.ctx, &[p0.3.clone(), p1.3.clone()].concat(), 0);
    let ki_i = Padded::new(&rig.ctx, &[p0.4.clone(), p1.4.clone()].concat(), 0);
    let ka_i = Padded::new(&rig.ctx, &[p0.5.clone(), p1.5.clone()].concat(), 0);
    let vi_i = Padded::new(&rig.ctx, &[p0.6.clone(), p1.6.clone()].concat(), 0);
    let va_i = Padded::new(&rig.ctx, &[p0.7.clone(), p1.7.clone()].concat(), 0);
    let ml_i = n_ind * gqa * splits * 4;
    let v_i = ml_i * hd;
    let om_ir = Padded::new(&rig.ctx, &vec![0u8; ml_i], 0);
    let ol_ir = Padded::new(&rig.ctx, &vec![0u8; ml_i], 0);
    let ov_ir = Padded::new(&rig.ctx, &vec![0u8; v_i], 0);
    let om_i3 = Padded::new(&rig.ctx, &vec![0u8; ml_i], 0);
    let ol_i3 = Padded::new(&rig.ctx, &vec![0u8; ml_i], 0);
    let ov_i3 = Padded::new(&rig.ctx, &vec![0u8; v_i], 0);
    for p in 0..n_ind {
        let off = p * gqa * splits * 4;
        rig.ctx
            .derived_k2v1_attn_gqa(
                DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_i.range(p * p0.2.len(), p0.2.len()),
                    k_inv8: ki_i.range(p * p0.4.len(), p0.4.len()),
                    k_aux: ka_i.range(p * p0.5.len(), p0.5.len()),
                    v_packed: vp_i.range(p * p0.3.len(), p0.3.len()),
                    v_inv8: vi_i.range(p * p0.6.len(), p0.6.len()),
                    v_aux: va_i.range(p * p0.7.len(), p0.7.len()),
                    out_m: om_ir.range(off, gqa * splits * 4),
                    out_l: ol_ir.range(off, gqa * splits * 4),
                    out_v: ov_ir.range(off * hd, gqa * splits * hd * 4),
                    status: st_buf.all(),
                    shape,
                },
                tile_g,
            )
            .expect("ref ind page");
    }
    rig.ctx
        .derived_k2v1_attn_gqa_pages(
            DerivedK2v1GqaCall {
                q: q_buf.all(),
                k_packed: kp_i.all(),
                k_inv8: ki_i.all(),
                k_aux: ka_i.all(),
                v_packed: vp_i.all(),
                v_inv8: vi_i.all(),
                v_aux: va_i.all(),
                out_m: om_i3.all(),
                out_l: ol_i3.all(),
                out_v: ov_i3.all(),
                status: st_buf.all(),
                shape,
            },
            tile_g,
            n_ind,
            false,
        )
        .expect("3d ind");
    assert_eq!(read_u32(&st_buf, "ind st"), 0);
    assert_eq!(om_i3.read("om"), om_ir.read("om"));
    assert_eq!(ol_i3.read("ol"), ol_ir.read("ol"));
    assert_eq!(ov_i3.read("ov"), ov_ir.read("ov"));

    // End-to-end merge check over 3-D outputs.
    let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
    let out_ref = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
    let mshape = DerivedK2v1MergeShape {
        head_dim: hd,
        gqa_group: gqa,
        n_pages: n_ind,
        n_splits: splits,
        sink_logit: 0.0,
    };
    rig.ctx
        .derived_k2v1_merge(DerivedK2v1MergeCall {
            in_m: om_ir.all(),
            in_l: ol_ir.all(),
            in_v: ov_ir.all(),
            out: out_ref.all(),
            status: st_buf.all(),
            shape: mshape,
        })
        .expect("merge ref");
    rig.ctx
        .derived_k2v1_merge(DerivedK2v1MergeCall {
            in_m: om_i3.all(),
            in_l: ol_i3.all(),
            in_v: ov_i3.all(),
            out: out_buf.all(),
            status: st_buf.all(),
            shape: mshape,
        })
        .expect("merge 3d");
    assert_eq!(out_buf.read("out"), out_ref.read("out"));

    // Refusals: n_pages == 0, short k_packed, short k_inv8 when table_shared=false, short out_m.
    let base_call = DerivedK2v1GqaCall {
        q: q_buf.all(),
        k_packed: kp_i.all(),
        k_inv8: ki_i.all(),
        k_aux: ka_i.all(),
        v_packed: vp_i.all(),
        v_inv8: vi_i.all(),
        v_aux: va_i.all(),
        out_m: om_i3.all(),
        out_l: ol_i3.all(),
        out_v: ov_i3.all(),
        status: st_buf.all(),
        shape,
    };
    assert!(
        rig.ctx
            .derived_k2v1_attn_gqa_pages(base_call, tile_g, 0, true)
            .is_err()
    );
    assert!(
        rig.ctx
            .derived_k2v1_attn_gqa_pages(
                DerivedK2v1GqaCall {
                    k_packed: kp_i.range(0, p0.2.len()),
                    ..base_call
                },
                tile_g,
                2,
                true,
            )
            .is_err()
    );
    assert!(
        rig.ctx
            .derived_k2v1_attn_gqa_pages(
                DerivedK2v1GqaCall {
                    k_inv8: ki0.all(),
                    ..base_call
                },
                tile_g,
                2,
                false,
            )
            .is_err()
    );
    assert!(
        rig.ctx
            .derived_k2v1_attn_gqa_pages(
                DerivedK2v1GqaCall {
                    out_m: om_i3.range(0, gqa * splits * 4),
                    ..base_call
                },
                tile_g,
                2,
                false,
            )
            .is_err()
    );

    // Poison page=1's k_aux with NaN (table_shared=false) to prove non-zero page table indexing
    // raises status |= 4 and that the context stays usable afterward.
    let mut ka_bad = p0.5.clone();
    ka_bad.extend_from_slice(&p1.5);
    let p1_aux_off = p0.5.len();
    ka_bad[p1_aux_off..p1_aux_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let ka_bad_buf = Padded::new(&rig.ctx, &ka_bad, 0);
    let st_bad = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    rig.ctx
        .derived_k2v1_attn_gqa_pages(
            DerivedK2v1GqaCall {
                k_aux: ka_bad_buf.all(),
                status: st_bad.all(),
                ..base_call
            },
            tile_g,
            2,
            false,
        )
        .expect("poisoned page=1 launch");
    assert_eq!(read_u32(&st_bad, "poisoned page=1 st"), 4);
    rig.ctx
        .derived_k2v1_attn_gqa_pages(base_call, tile_g, 2, false)
        .expect("post-refusal launch");
    assert_eq!(read_u32(&st_buf, "post-refusal st"), 0);

    // Passing exact_k2v1=true on a non-uniform bit allocation must fail closed with status |= 4.
    let mut ka_nonuniform = p0.5.clone();
    let bits_off = 2 * hd * 4;
    ka_nonuniform[bits_off..bits_off + 4].copy_from_slice(&3.0f32.to_le_bytes());
    ka_nonuniform[bits_off + 4..bits_off + 8].copy_from_slice(&1.0f32.to_le_bytes());
    let ka_nu_buf = Padded::new(&rig.ctx, &ka_nonuniform, 0);
    let st_nu = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    rig.ctx
        .derived_k2v1_attn_gqa_pages_with_mode(
            DerivedK2v1GqaCall {
                k_aux: ka_nu_buf.all(),
                status: st_nu.all(),
                ..base_call
            },
            tile_g,
            1,
            true,
            true,
        )
        .expect("exact-mode nonuniform launch");
    assert_eq!(read_u32(&st_nu, "exact-mode nonuniform st"), 4);

    // Synthetic exact K2V1 page (all K=2b, all V=1b): exact_k2v1=true must match exact_k2v1=false
    // bitwise with status == 0.
    let k_row_words = (hd * 2) / 32;
    let v_row_words = (hd / 32) + 1;
    let ek_packed: Vec<u32> = (0..rows * k_row_words)
        .map(|i| 0x1b4e_2d93u32.wrapping_mul(i as u32 + 1))
        .collect();
    let mut ev_packed = vec![0u32; rows * v_row_words];
    for r in 0..rows {
        for w in 0..(v_row_words - 1) {
            ev_packed[r * v_row_words + w] = 0xa53c_91f7u32.wrapping_mul((r * 7 + w + 1) as u32);
        }
        // Finite f16 gain = 1.0 (0x3c00) in low 16 bits of the trailing word.
        ev_packed[r * v_row_words + (v_row_words - 1)] = 0x3c00;
    }
    let ek_inv8: Vec<i8> = (0..hd * hd)
        .map(|i| ((i * 13 + 7) % 15) as i8 - 7)
        .collect();
    let ev_inv8: Vec<i8> = (0..hd * hd)
        .map(|i| ((i * 11 + 3) % 15) as i8 - 7)
        .collect();
    let mut ek_aux = vec![0.0f32; 3 * hd];
    let mut ev_aux = vec![0.0f32; 3 * hd];
    for c in 0..hd {
        ek_aux[c] = 0.0625;
        ek_aux[hd + c] = 0.01 * ((c % 7) as f32 - 3.0);
        ek_aux[2 * hd + c] = 2.0;
        ev_aux[c] = 0.125;
        ev_aux[hd + c] = 0.02 * ((c % 5) as f32 - 2.0);
        ev_aux[2 * hd + c] = 1.0;
    }
    let ek_pb = Padded::new(&rig.ctx, &u32_bytes(&ek_packed), 0);
    let ek_ib = Padded::new(&rig.ctx, &i8_bytes(&ek_inv8), 0);
    let ek_ab = Padded::new(&rig.ctx, &f32_bytes(&ek_aux), 0);
    let ev_pb = Padded::new(&rig.ctx, &u32_bytes(&ev_packed), 0);
    let ev_ib = Padded::new(&rig.ctx, &i8_bytes(&ev_inv8), 0);
    let ev_ab = Padded::new(&rig.ctx, &f32_bytes(&ev_aux), 0);
    let ex_m0 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let ex_l0 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let ex_v0 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * hd * 4], 0);
    let ex_m1 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let ex_l1 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let ex_v1 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * hd * 4], 0);
    let ex_st0 = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let ex_st1 = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let ex_shape = DerivedK2v1GqaShape {
        head_dim: hd,
        rows,
        k_row_words,
        v_row_words,
        n_splits: splits,
        gqa_group: gqa,
        scale,
    };
    let ex_c0 = DerivedK2v1GqaCall {
        k_packed: ek_pb.all(),
        k_inv8: ek_ib.all(),
        k_aux: ek_ab.all(),
        v_packed: ev_pb.all(),
        v_inv8: ev_ib.all(),
        v_aux: ev_ab.all(),
        out_m: ex_m0.all(),
        out_l: ex_l0.all(),
        out_v: ex_v0.all(),
        status: ex_st0.all(),
        shape: ex_shape,
        ..base_call
    };
    let ex_c1 = DerivedK2v1GqaCall {
        out_m: ex_m1.all(),
        out_l: ex_l1.all(),
        out_v: ex_v1.all(),
        status: ex_st1.all(),
        ..ex_c0
    };
    rig.ctx
        .derived_k2v1_attn_gqa_pages_with_mode(ex_c0, tile_g, 1, true, false)
        .expect("exact page generic launch");
    rig.ctx
        .derived_k2v1_attn_gqa_pages_with_mode(ex_c1, tile_g, 1, true, true)
        .expect("exact page exact launch");
    assert_eq!(read_u32(&ex_st0, "ex generic st"), 0);
    assert_eq!(read_u32(&ex_st1, "ex exact st"), 0);
    assert_eq!(ex_m0.read("ex m0"), ex_m1.read("ex m1"));
    assert_eq!(ex_l0.read("ex l0"), ex_l1.read("ex l1"));
    assert_eq!(ex_v0.read("ex v0"), ex_v1.read("ex v1"));
}

#[test]
#[ignore = "Metal GPU sweep comparing serial per-page launches vs 3-D multipage grid up to 256K"]
fn bench_metal_derived_k2v1_xfamily_3d_32k_256k() {
    let rig = Rig::new();
    let rows = 8192usize;
    let max_pages = 32usize;
    let max_sp = 48usize;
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
        let kp_one = u32_bytes(kp.packed_rows());
        let vp_one = u32_bytes(vp.packed_rows());
        let mut kp_all = Vec::with_capacity(max_pages * kp_one.len());
        let mut vp_all = Vec::with_capacity(max_pages * vp_one.len());
        for _ in 0..max_pages {
            kp_all.extend_from_slice(&kp_one);
            vp_all.extend_from_slice(&vp_one);
        }
        let q_buf = Padded::new(&rig.ctx, &f32_bytes(&synth(gqa * hd, 0x19)), 0);
        let kp_pool = Padded::new(&rig.ctx, &kp_all, 0);
        let vp_pool = Padded::new(&rig.ctx, &vp_all, 0);
        let ki_buf = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 0);
        let ka_buf = Padded::new(&rig.ctx, &f32_bytes(k_aux), 0);
        let vi_buf = Padded::new(&rig.ctx, &i8_bytes(v_inv8), 0);
        let va_buf = Padded::new(&rig.ctx, &f32_bytes(v_aux), 0);
        let om_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * 4], 0);
        let ol_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * 4], 0);
        let ov_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * hd * 4], 0);
        let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
        let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
        let scale = (hd as f32).sqrt().recip();
        let packed_page_bytes = kp_one.len() + vp_one.len();
        let table_bytes = k_inv8.len() + k_aux.len() * 4 + v_inv8.len() + v_aux.len() * 4;
        let f16_page = gqa * rows * hd * 4;

        // Tune (tile_g, splits) directly on the 32-page (256K) 3-D grid so large-context picks
        // minimize DRAM reads and Phase 0/2 matvec repeats instead of optimizing one L2 page.
        let mut best_3d = (f64::INFINITY, 4usize, 16usize);
        for tile_g in [2usize, 4, 8] {
            if tile_g > gqa {
                continue;
            }
            for splits in [2usize, 4, 8, 12, 16, 24, 32] {
                let c = DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_pool.all(),
                    k_inv8: ki_buf.all(),
                    k_aux: ka_buf.all(),
                    v_packed: vp_pool.all(),
                    v_inv8: vi_buf.all(),
                    v_aux: va_buf.all(),
                    out_m: om_buf.range(0, max_pages * gqa * splits * 4),
                    out_l: ol_buf.range(0, max_pages * gqa * splits * 4),
                    out_v: ov_buf.range(0, max_pages * gqa * splits * hd * 4),
                    status: st_buf.all(),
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
                    .derived_k2v1_attn_gqa_pages_merged_timed(c, tile_g, max_pages, true, None, 1)
                    .expect("wt3d");
                let us = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_pages_merged_timed(c, tile_g, max_pages, true, None, 4)
                    .expect("t3d") as f64
                    / 1e3)
                    / 4.0;
                if us < best_3d.0 {
                    best_3d = (us, tile_g, splits);
                }
            }
        }
        let (_, best_tg, best_sp) = best_3d;
        eprintln!("METAL_3D_BEST hd={hd:3} gqa={gqa:2} tile_g={best_tg} splits={best_sp:2}");
        for n_pages in [4usize, 8, 16, 32] {
            let c = DerivedK2v1GqaCall {
                q: q_buf.all(),
                k_packed: kp_pool.range(0, n_pages * kp_one.len()),
                k_inv8: ki_buf.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_pool.range(0, n_pages * vp_one.len()),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: om_buf.range(0, n_pages * gqa * best_sp * 4),
                out_l: ol_buf.range(0, n_pages * gqa * best_sp * 4),
                out_v: ov_buf.range(0, n_pages * gqa * best_sp * hd * 4),
                status: st_buf.all(),
                shape: DerivedK2v1GqaShape {
                    head_dim: hd,
                    rows,
                    k_row_words: kp.row_words(),
                    v_row_words: vp.row_words(),
                    n_splits: best_sp,
                    gqa_group: gqa,
                    scale,
                },
            };
            let merge = DerivedK2v1MergeCall {
                in_m: om_buf.range(0, n_pages * gqa * best_sp * 4),
                in_l: ol_buf.range(0, n_pages * gqa * best_sp * 4),
                in_v: ov_buf.range(0, n_pages * gqa * best_sp * hd * 4),
                out: out_buf.all(),
                status: st_buf.all(),
                shape: DerivedK2v1MergeShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages,
                    n_splits: best_sp,
                    sink_logit: 0.0,
                },
            };
            let reps = if n_pages >= 16 { 4usize } else { 8 };
            let _ = rig
                .ctx
                .derived_k2v1_attn_gqa_pages_merged_timed(c, best_tg, n_pages, true, None, 2)
                .expect("w3a");
            let _ = rig
                .ctx
                .derived_k2v1_attn_gqa_pages_merged_timed(c, best_tg, n_pages, true, Some(merge), 2)
                .expect("w3m");
            let _ = rig
                .ctx
                .derived_k2v1_attn_gqa_multipage_merged_timed(&[], best_tg, Some(merge), 2)
                .expect("wmo");
            let mut a3 = [0.0f64; 3];
            let mut t3 = [0.0f64; 3];
            let mut m3 = [0.0f64; 3];
            for t in 0..3 {
                a3[t] = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_pages_merged_timed(c, best_tg, n_pages, true, None, reps)
                    .expect("t3a") as f64
                    / 1e3)
                    / reps as f64;
                t3[t] = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_pages_merged_timed(
                        c,
                        best_tg,
                        n_pages,
                        true,
                        Some(merge),
                        reps,
                    )
                    .expect("t3m") as f64
                    / 1e3)
                    / reps as f64;
                m3[t] = (rig
                    .ctx
                    .derived_k2v1_attn_gqa_multipage_merged_timed(&[], best_tg, Some(merge), 16)
                    .expect("tmo") as f64
                    / 1e3)
                    / 16.0;
            }
            a3.sort_by(f64::total_cmp);
            t3.sort_by(f64::total_cmp);
            m3.sort_by(f64::total_cmp);
            assert_eq!(read_u32(&st_buf, "3d st"), 0);
            assert!(
                floats(&out_buf.read("3d out"))
                    .iter()
                    .all(|v| v.is_finite())
            );
            let total_phys = n_pages * packed_page_bytes + table_bytes;
            let total_f16 = n_pages * f16_page;
            eprintln!(
                "METAL_3D_CTX hd={hd:3} gqa={gqa:2} ctx={:6} p={n_pages:2} t={best_tg} s={best_sp:2} attn={:7.2}us total={:7.2}us(min={:.2},max={:.2}) merge_only={:6.2}us phys={:6.2}GB/s f16eq={:7.2}GB/s",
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

#[test]
fn recommended_splits_for_pages_targets_256_threadgroups_and_clamps() {
    use super::{MAX_SPLITS, recommended_splits_for_pages, splits_for_tg_budget};
    // Exact 256K winners across all 4 (hd, gqa) shapes with tile_g=4.
    assert_eq!(recommended_splits_for_pages(32, 4, 4, 8192), 8);
    assert_eq!(recommended_splits_for_pages(32, 8, 4, 8192), 4);
    assert_eq!(recommended_splits_for_pages(32, 16, 4, 8192), 2);
    // Smaller page counts scale splits upward to keep the GPU full.
    assert_eq!(recommended_splits_for_pages(4, 4, 4, 8192), 64);
    assert_eq!(recommended_splits_for_pages(4, 8, 4, 8192), 32);
    assert_eq!(recommended_splits_for_pages(4, 16, 4, 8192), 16);
    assert_eq!(recommended_splits_for_pages(16, 8, 4, 8192), 8);
    // Clamp to [1, min(MAX_SPLITS, rows)] and guard zero inputs.
    assert_eq!(recommended_splits_for_pages(1, 1, 4, 8192), MAX_SPLITS);
    assert_eq!(recommended_splits_for_pages(1, 1, 4, 32), 32);
    assert_eq!(recommended_splits_for_pages(128, 16, 4, 8192), 1);
    assert_eq!(recommended_splits_for_pages(0, 8, 4, 8192), 1);
    assert_eq!(splits_for_tg_budget(4, 8, 4, 8192, 128), 16);
}

#[test]
#[ignore = "Metal GPU sweep comparing threadgroup occupancy targets (64/128/256/512) at 32K..256K"]
fn bench_metal_derived_k2v1_tg_budgets_32k_256k() {
    use super::splits_for_tg_budget;
    let rig = Rig::new();
    let rows = 8192usize;
    let max_pages = 32usize;
    let max_sp = 256usize;
    for (hd, gqa) in [(256usize, 4usize), (256, 8), (128, 8), (128, 16)] {
        let tenant = [0x43u8; 32];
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
        let exact_k2v1 = k_aux[2 * hd..3 * hd].iter().all(|&b| b == 2.0)
            && v_aux[2 * hd..3 * hd].iter().all(|&b| b == 1.0);
        let kp_one = u32_bytes(kp.packed_rows());
        let vp_one = u32_bytes(vp.packed_rows());
        let mut kp_all = Vec::with_capacity(max_pages * kp_one.len());
        let mut vp_all = Vec::with_capacity(max_pages * vp_one.len());
        for _ in 0..max_pages {
            kp_all.extend_from_slice(&kp_one);
            vp_all.extend_from_slice(&vp_one);
        }
        let q_buf = Padded::new(&rig.ctx, &f32_bytes(&synth(gqa * hd, 0x19)), 0);
        let kp_pool = Padded::new(&rig.ctx, &kp_all, 0);
        let vp_pool = Padded::new(&rig.ctx, &vp_all, 0);
        let ki_buf = Padded::new(&rig.ctx, &i8_bytes(k_inv8), 0);
        let ka_buf = Padded::new(&rig.ctx, &f32_bytes(k_aux), 0);
        let vi_buf = Padded::new(&rig.ctx, &i8_bytes(v_inv8), 0);
        let va_buf = Padded::new(&rig.ctx, &f32_bytes(v_aux), 0);
        let om_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * 4], 0);
        let ol_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * 4], 0);
        let ov_buf = Padded::new(&rig.ctx, &vec![0u8; max_pages * gqa * max_sp * hd * 4], 0);
        let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
        let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
        let scale = (hd as f32).sqrt().recip();
        let f16_page = gqa * rows * hd * 4;
        for n_pages in [4usize, 8, 16, 32] {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for budget in [64usize, 128, 256, 512] {
                let sp = splits_for_tg_budget(n_pages, gqa, 4, rows, budget);
                let c = DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_pool.range(0, n_pages * kp_one.len()),
                    k_inv8: ki_buf.all(),
                    k_aux: ka_buf.all(),
                    v_packed: vp_pool.range(0, n_pages * vp_one.len()),
                    v_inv8: vi_buf.all(),
                    v_aux: va_buf.all(),
                    out_m: om_buf.range(0, n_pages * gqa * sp * 4),
                    out_l: ol_buf.range(0, n_pages * gqa * sp * 4),
                    out_v: ov_buf.range(0, n_pages * gqa * sp * hd * 4),
                    status: st_buf.all(),
                    shape: DerivedK2v1GqaShape {
                        head_dim: hd,
                        rows,
                        k_row_words: kp.row_words(),
                        v_row_words: vp.row_words(),
                        n_splits: sp,
                        gqa_group: gqa,
                        scale,
                    },
                };
                let merge = DerivedK2v1MergeCall {
                    in_m: om_buf.range(0, n_pages * gqa * sp * 4),
                    in_l: ol_buf.range(0, n_pages * gqa * sp * 4),
                    in_v: ov_buf.range(0, n_pages * gqa * sp * hd * 4),
                    out: out_buf.all(),
                    status: st_buf.all(),
                    shape: DerivedK2v1MergeShape {
                        head_dim: hd,
                        gqa_group: gqa,
                        n_pages,
                        n_splits: sp,
                        sink_logit: 0.0,
                    },
                };
                let reps = if n_pages >= 16 { 4usize } else { 8 };
                let _ = rig
                    .ctx
                    .derived_k2v1_attn_gqa_pages_mode_merged_timed(
                        c,
                        4,
                        n_pages,
                        true,
                        exact_k2v1,
                        Some(merge),
                        2,
                    )
                    .expect("wb");
                let mut tr = [0.0f64; 3];
                for slot in &mut tr {
                    *slot = (rig
                        .ctx
                        .derived_k2v1_attn_gqa_pages_mode_merged_timed(
                            c,
                            4,
                            n_pages,
                            true,
                            exact_k2v1,
                            Some(merge),
                            reps,
                        )
                        .expect("tb") as f64
                        / 1e3)
                        / reps as f64;
                }
                tr.sort_by(f64::total_cmp);
                let us = tr[1];
                assert_eq!(read_u32(&st_buf, "budget st"), 0);
                eprintln!(
                    "METAL_BUDGET hd={hd:3} gqa={gqa:2} exact={exact_k2v1:5} ctx={:6} budget={budget:3} s={sp:2} total={us:7.2}us f16eq={:7.2}GB/s",
                    n_pages * rows,
                    (n_pages * f16_page) as f64 / 1e9 / (us / 1e6),
                );
                if us < best.0 {
                    best = (us, budget, sp);
                }
            }
            eprintln!(
                "METAL_BUDGET_WIN hd={hd:3} gqa={gqa:2} ctx={:6} budget={:3} s={:2} total={:7.2}us",
                n_pages * rows,
                best.1,
                best.2,
                best.0,
            );
        }
    }
}

#[test]
fn metal_derived_page_batch_e2e_k2v1_k2v4_k4v4() {
    use crate::family::step::derived_attention::{
        Partitions, attend_kernel, page_batch::DerivedPageBatch,
    };
    let rig = Rig::new();
    let (hd, rows, n_pages, gqa, splits) = (128usize, 256usize, 3usize, 4usize, 4usize);
    let total_rows = rows * n_pages;
    let keys = synth(total_rows * hd, 0x51a0);
    let vals = synth(total_rows * hd, 0x62b1);
    let q = synth(gqa * hd, 0x73c2);
    let scale = (hd as f32).sqrt().recip();
    let sink_logit = -0.35_f32;
    let metrics: Vec<Vec<f64>> = (0..n_pages)
        .map(|p| mixed_metric(hd, 0x900 + p as u32 * 17))
        .collect();

    for (kb, vb) in [(2u8, 1u8), (2, 2), (2, 4), (4, 4)] {
        let mut store = DerivedStore::new(
            Arc::new(Quota::new(0, 64 << 20)),
            [3; 32],
            CodecConfig {
                chunk_rows: rows,
                key_bits: kb,
                value_bits: vb,
            },
        );
        let mut ids = Vec::with_capacity(n_pages);
        for (p, metric) in metrics.iter().enumerate() {
            let first = (p * rows) as u64;
            let kp = store
                .fit(
                    PageKey {
                        tenant: [3; 32],
                        slot: 0,
                        visit: 1,
                        kv_head: 0,
                        plane: Plane::Key,
                        first_row: first,
                        rows,
                    },
                    PlaneView {
                        floats: &keys,
                        stride: hd,
                        row_width: hd,
                    },
                    total_rows,
                    metric,
                )
                .expect("fit k");
            let vp = store
                .fit(
                    PageKey {
                        tenant: [3; 32],
                        slot: 0,
                        visit: 1,
                        kv_head: 0,
                        plane: Plane::Value,
                        first_row: first,
                        rows,
                    },
                    PlaneView {
                        floats: &vals,
                        stride: hd,
                        row_width: hd,
                    },
                    total_rows,
                    metric,
                )
                .expect("fit v");
            ids.push((kp, vp));
        }
        let pairs: Vec<_> = ids
            .iter()
            .map(|(k, v)| (store.get(k).expect("k"), store.get(v).expect("v")))
            .collect();
        let batch = DerivedPageBatch::pack(&pairs).expect("pack batch");
        assert_eq!(batch.n_pages, n_pages);
        assert!(!batch.table_shared, "distinct metrics => per-page tables");
        let expect_exact = pairs.iter().all(|(k, v)| {
            let (_, ka) = k.table_words();
            let (_, va) = v.table_words();
            ka[2 * hd..].iter().all(|&b| b == 2.0) && va[2 * hd..].iter().all(|&b| b == 1.0)
        });
        assert_eq!(
            batch.exact_k2v1, expect_exact,
            "({kb},{vb}) exact_k2v1 flag"
        );

        let q_buf = Padded::new(&rig.ctx, &f32_bytes(&q), 0);
        let kp_buf = Padded::new(&rig.ctx, &u32_bytes(&batch.k_packed), 0);
        let ki_buf = Padded::new(&rig.ctx, &i8_bytes(&batch.k_inv8), 0);
        let ka_buf = Padded::new(&rig.ctx, &f32_bytes(&batch.k_aux), 0);
        let vp_buf = Padded::new(&rig.ctx, &u32_bytes(&batch.v_packed), 0);
        let vi_buf = Padded::new(&rig.ctx, &i8_bytes(&batch.v_inv8), 0);
        let va_buf = Padded::new(&rig.ctx, &f32_bytes(&batch.v_aux), 0);
        let total_parts = n_pages * gqa * splits;
        let om_buf = Padded::new(&rig.ctx, &vec![0u8; total_parts * 4], 0);
        let ol_buf = Padded::new(&rig.ctx, &vec![0u8; total_parts * 4], 0);
        let ov_buf = Padded::new(&rig.ctx, &vec![0u8; total_parts * hd * 4], 0);
        let out_buf = Padded::new(&rig.ctx, &vec![0u8; gqa * hd * 4], 0);
        let st_buf = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);

        rig.ctx
            .derived_k2v1_attn_gqa_pages_with_mode(
                DerivedK2v1GqaCall {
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
                    shape: DerivedK2v1GqaShape {
                        head_dim: hd,
                        rows,
                        k_row_words: batch.k_row_words,
                        v_row_words: batch.v_row_words,
                        n_splits: splits,
                        gqa_group: gqa,
                        scale,
                    },
                },
                4,
                batch.n_pages,
                batch.table_shared,
                batch.exact_k2v1,
            )
            .expect("gqa_pages");
        assert_eq!(read_u32(&st_buf, "attn st"), 0, "({kb},{vb}) attn status");
        rig.ctx
            .derived_k2v1_merge(DerivedK2v1MergeCall {
                in_m: om_buf.all(),
                in_l: ol_buf.all(),
                in_v: ov_buf.all(),
                out: out_buf.all(),
                status: st_buf.all(),
                shape: DerivedK2v1MergeShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages: batch.n_pages,
                    n_splits: splits,
                    sink_logit,
                },
            })
            .expect("merge");
        assert_eq!(read_u32(&st_buf, "merge st"), 0, "({kb},{vb}) merge status");
        let got = floats(&out_buf.read("out"));
        let mut worst_lin = 0.0f64;
        let mut worst_kern = 0.0f64;
        for h in 0..gqa {
            let qh = &q[h * hd..(h + 1) * hd];
            let query = Query {
                vector: qh,
                scale: f64::from(scale),
                bias: Bias {
                    table: &[],
                    extent: 0,
                    relative: &[],
                },
                position: total_rows as u64,
            };
            let lin_out = crate::family::step::derived_attention::fast_linear::attend_linear(
                &query,
                f64::from(sink_logit),
                Partitions {
                    pages: &pairs,
                    resident: &[],
                    tail: total_rows as u64..total_rows as u64,
                    exact: |_| Ok((vec![0.0; hd], vec![0.0; hd])),
                },
            )
            .expect("attend_linear");
            let kern_out = attend_kernel(
                &query,
                f64::from(sink_logit),
                Partitions {
                    pages: &pairs,
                    resident: &[],
                    tail: total_rows as u64..total_rows as u64,
                    exact: |_| Ok((vec![0.0; hd], vec![0.0; hd])),
                },
            )
            .expect("attend_kernel");
            for d in 0..hd {
                let g = f64::from(got[h * hd + d]);
                worst_lin = worst_lin.max((g - lin_out[d]).abs());
                worst_kern = worst_kern.max((g - kern_out[d]).abs());
            }
        }
        let dev_bytes = (batch.k_packed.len() + batch.v_packed.len()) * 4
            + batch.k_inv8.len()
            + batch.v_inv8.len()
            + (batch.k_aux.len() + batch.v_aux.len()) * 4;
        let fp16_bytes = total_rows * hd * 4;
        eprintln!(
            "METAL_BATCH_E2E k={kb} v={vb} exact={} kw={} vw={} dev_B={dev_bytes} ratio={:.4}x worst_lin={worst_lin:.3e} worst_kern={worst_kern:.3e}",
            batch.exact_k2v1,
            batch.k_row_words,
            batch.v_row_words,
            fp16_bytes as f64 / dev_bytes as f64
        );
        assert!(
            worst_lin <= 1e-4,
            "({kb},{vb}) Metal DerivedPageBatch drift vs inv8 linear oracle: {worst_lin:.3e}"
        );
        assert!(
            worst_kern <= 1e-2,
            "({kb},{vb}) Metal DerivedPageBatch drift vs f32 attend_kernel: {worst_kern:.3e}"
        );
    }
}

#[test]
fn metal_derived_k2v1_d128_matches_d256_bitwise_and_refuses_d256() {
    assert_eq!(recommended_multipage_tile_g(256), 2);
    assert_eq!(recommended_multipage_tile_g(128), 4);
    assert_eq!(recommended_multipage_tile_g(64), 4);

    let rig = Rig::new();
    let (hd, gqa, rows, splits) = (128usize, 8usize, 64usize, 2usize);
    let k_rw = (hd * 2) / 32;
    let v_rw = hd / 32 + 1;
    let kp: Vec<u32> = (0..rows * k_rw)
        .map(|i| 0x1b4e_2d93u32.wrapping_mul(i as u32 + 1))
        .collect();
    let mut vp = vec![0u32; rows * v_rw];
    for r in 0..rows {
        for w in 0..(v_rw - 1) {
            vp[r * v_rw + w] = 0xa53c_91f7u32.wrapping_mul((r * 7 + w + 1) as u32);
        }
        vp[r * v_rw + (v_rw - 1)] = 0x3c00;
    }
    let k_inv8: Vec<i8> = (0..hd * hd)
        .map(|i| ((i * 13 + 7) % 15) as i8 - 7)
        .collect();
    let v_inv8: Vec<i8> = (0..hd * hd)
        .map(|i| ((i * 11 + 3) % 15) as i8 - 7)
        .collect();
    let mut k_aux = vec![0.0f32; 3 * hd];
    let mut v_aux = vec![0.0f32; 3 * hd];
    for c in 0..hd {
        k_aux[c] = 0.0625;
        k_aux[hd + c] = 0.01 * ((c % 7) as f32 - 3.0);
        k_aux[2 * hd + c] = 2.0;
        v_aux[c] = 0.125;
        v_aux[hd + c] = 0.02 * ((c % 5) as f32 - 2.0);
        v_aux[2 * hd + c] = 1.0;
    }
    let q_b = Padded::new(&rig.ctx, &f32_bytes(&synth(gqa * hd, 0x33)), 0);
    let kp_b = Padded::new(&rig.ctx, &u32_bytes(&kp), 0);
    let vp_b = Padded::new(&rig.ctx, &u32_bytes(&vp), 0);
    let ki_b = Padded::new(&rig.ctx, &i8_bytes(&k_inv8), 0);
    let ka_b = Padded::new(&rig.ctx, &f32_bytes(&k_aux), 0);
    let vi_b = Padded::new(&rig.ctx, &i8_bytes(&v_inv8), 0);
    let va_b = Padded::new(&rig.ctx, &f32_bytes(&v_aux), 0);
    let m0 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let l0 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let v0 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * hd * 4], 0);
    let m1 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let l1 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let v1 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * hd * 4], 0);
    let st0 = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let st1 = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    let shape = DerivedK2v1GqaShape {
        head_dim: hd,
        rows,
        k_row_words: k_rw,
        v_row_words: v_rw,
        n_splits: splits,
        gqa_group: gqa,
        scale: (hd as f32).sqrt().recip(),
    };
    let c0 = DerivedK2v1GqaCall {
        q: q_b.all(),
        k_packed: kp_b.all(),
        k_inv8: ki_b.all(),
        k_aux: ka_b.all(),
        v_packed: vp_b.all(),
        v_inv8: vi_b.all(),
        v_aux: va_b.all(),
        out_m: m0.all(),
        out_l: l0.all(),
        out_v: v0.all(),
        status: st0.all(),
        shape,
    };
    let c1 = DerivedK2v1GqaCall {
        out_m: m1.all(),
        out_l: l1.all(),
        out_v: v1.all(),
        status: st1.all(),
        ..c0
    };
    for (k256, k128) in [
        (KERNEL_GQA4, KERNEL_GQA4_D128),
        (KERNEL_GQA4_EXACT, KERNEL_GQA4_EXACT_D128),
    ] {
        rig.ctx
            .derived_k2v1_attn_gqa_named_kernel(k256, c0, 4, 1, true)
            .expect("d256");
        rig.ctx
            .derived_k2v1_attn_gqa_named_kernel(k128, c1, 4, 1, true)
            .expect("d128");
        assert_eq!(read_u32(&st0, "d256 st"), 0);
        assert_eq!(read_u32(&st1, "d128 st"), 0);
        assert_eq!(m0.read("m0"), m1.read("m1"), "{k128} m mismatch");
        assert_eq!(l0.read("l0"), l1.read("l1"), "{k128} l mismatch");
        assert_eq!(v0.read("v0"), v1.read("v1"), "{k128} v mismatch");
    }

    // Direct d128 launch with head_dim=256 must fail closed with status |= 4.
    let hd2 = 256usize;
    let q2 = Padded::new(&rig.ctx, &vec![0u8; gqa * hd2 * 4], 0);
    let kp2 = Padded::new(&rig.ctx, &vec![0u8; rows * 16 * 4], 0);
    let vp2 = Padded::new(&rig.ctx, &vec![0u8; rows * 9 * 4], 0);
    let ki2 = Padded::new(&rig.ctx, &vec![0u8; hd2 * hd2], 0);
    let ka2 = Padded::new(&rig.ctx, &vec![0u8; 3 * hd2 * 4], 0);
    let vi2 = Padded::new(&rig.ctx, &vec![0u8; hd2 * hd2], 0);
    let va2 = Padded::new(&rig.ctx, &vec![0u8; 3 * hd2 * 4], 0);
    let m2 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let l2 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * 4], 0);
    let v2 = Padded::new(&rig.ctx, &vec![0u8; gqa * splits * hd2 * 4], 0);
    let st2 = Padded::new(&rig.ctx, &u32_bytes(&[0]), 0);
    rig.ctx
        .derived_k2v1_attn_gqa_named_kernel(
            KERNEL_GQA4_D128,
            DerivedK2v1GqaCall {
                q: q2.all(),
                k_packed: kp2.all(),
                k_inv8: ki2.all(),
                k_aux: ka2.all(),
                v_packed: vp2.all(),
                v_inv8: vi2.all(),
                v_aux: va2.all(),
                out_m: m2.all(),
                out_l: l2.all(),
                out_v: v2.all(),
                status: st2.all(),
                shape: DerivedK2v1GqaShape {
                    head_dim: hd2,
                    rows,
                    k_row_words: 16,
                    v_row_words: 9,
                    n_splits: splits,
                    gqa_group: gqa,
                    scale: (hd2 as f32).sqrt().recip(),
                },
            },
            4,
            1,
            true,
        )
        .expect("d128 refuse launch");
    assert_eq!(read_u32(&st2, "d128 refuse st"), 4);
}

fn f32_to_f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

fn f16_bits_to_f64(h: u16) -> f64 {
    half::f16::from_bits(h).to_f64()
}

fn f16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn metal_derived_exact_tail_and_merge_combine_parity_and_refusals() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    for &hd in &[128usize, 256usize] {
        let (hkv, gqa, cache_rows, sink_exact, sealed_rows) =
            (2usize, 5usize, 18usize, 3usize, 5usize);
        let (n_pages, drv_sp, ex_sp, kv_len_val) = (2usize, 4usize, 3usize, 20usize);
        let (head_base, ld) = (2usize, (2 + hkv * gqa) * 2 * hd + 16);
        let scale = (hd as f32).sqrt().recip();
        let q_f32 = synth(hkv * gqa * hd, 0x1042 + hd as u32);
        let k_f16: Vec<u16> = synth(cache_rows * hkv * hd, 0x2042 + hd as u32)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let v_f16: Vec<u16> = synth(cache_rows * hkv * hd, 0x3042 + hd as u32)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let sink_k_f16: Vec<u16> = synth(sink_exact * hkv * hd, 0x4042 + hd as u32)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let sink_v_f16: Vec<u16> = synth(sink_exact * hkv * hd, 0x5042 + hd as u32)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let sinks_f32: Vec<f32> = (0..hkv * gqa).map(|i| -0.4 + 0.15 * i as f32).collect();
        let proj_f32 = synth(ld, 0x6042 + hd as u32);
        let dm_f32: Vec<f32> = synth(n_pages * hkv * gqa * drv_sp, 0x7042)
            .into_iter()
            .map(|x| x * 0.5)
            .collect();
        let dl_f32: Vec<f32> = (0..n_pages * hkv * gqa * drv_sp)
            .map(|i| 0.25 + (i % 7) as f32 * 0.3)
            .collect();
        let dv_f32 = synth(n_pages * hkv * gqa * drv_sp * hd, 0x8042);

        let q_buf = Padded::new(ctx, &f32_bytes(&q_f32), 0);
        let k_buf = Padded::new(ctx, &f16_bytes(&k_f16), 0);
        let v_buf = Padded::new(ctx, &f16_bytes(&v_f16), 0);
        let sk_buf = Padded::new(ctx, &f16_bytes(&sink_k_f16), 0);
        let sv_buf = Padded::new(ctx, &f16_bytes(&sink_v_f16), 0);
        let kv_len_buf = Padded::new(ctx, &(kv_len_val as i32).to_le_bytes(), 0);
        let sinks_buf = Padded::new(ctx, &f32_bytes(&sinks_f32), 0);
        let proj_buf = Padded::new(ctx, &f32_bytes(&proj_f32), 0);
        let dm_buf = Padded::new(ctx, &f32_bytes(&dm_f32), 0);
        let dl_buf = Padded::new(ctx, &f32_bytes(&dl_f32), 0);
        let dv_buf = Padded::new(ctx, &f32_bytes(&dv_f32), 0);

        // 1) Ring-mode decode (p0 == -1, device kv_len=20, tail_start=8, tail_len=12 wraps across 18).
        let ex_m = Padded::new(ctx, &vec![0u8; hkv * gqa * ex_sp * 4], 0);
        let ex_l = Padded::new(ctx, &vec![0u8; hkv * gqa * ex_sp * 4], 0);
        let ex_v = Padded::new(ctx, &vec![0u8; hkv * gqa * ex_sp * hd * 4], 0);
        let out_buf = Padded::new(ctx, &vec![0u8; hkv * gqa * hd * 4], 0);
        let st_buf = Padded::new(ctx, &u32_bytes(&[0]), 0);
        ctx.derived_exact_tail(DerivedExactTailCall {
            q: q_buf.all(),
            k_cache: k_buf.all(),
            v_cache: v_buf.all(),
            sink_k: Some(sk_buf.all()),
            sink_v: Some(sv_buf.all()),
            kv_len: Some(kv_len_buf.all()),
            out_m: ex_m.all(),
            out_l: ex_l.all(),
            out_v: ex_v.all(),
            status: st_buf.all(),
            shape: DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact,
                sealed_rows,
                n_splits: ex_sp,
                ring_mode: true,
                p0: -1,
                m_rows: 1,
                scale,
            },
        })
        .expect("ring exact_tail");
        assert_eq!(read_u32(&st_buf, "ring tail st"), 0);
        ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
            drv_m: Some(dm_buf.all()),
            drv_l: Some(dl_buf.all()),
            drv_v: Some(dv_buf.all()),
            ex_m: ex_m.all(),
            ex_l: ex_l.all(),
            ex_v: ex_v.all(),
            sinks: Some(sinks_buf.all()),
            proj: Some(proj_buf.all()),
            out: out_buf.all(),
            status: st_buf.all(),
            shape: DerivedK2v1MergeCombineShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages,
                n_splits: drv_sp,
                exact_splits: ex_sp,
                head_base,
                ld,
                n_kv_head: hkv,
                m_rows: 1,
            },
        })
        .expect("ring merge_combine");
        assert_eq!(read_u32(&st_buf, "ring combine st"), 0);

        let got = floats(&out_buf.read("out"));
        let mut worst = 0.0f64;
        let tail_start = sink_exact + sealed_rows;
        for kvh in 0..hkv {
            for g in 0..gqa {
                let hg = kvh * gqa + g;
                let mut m_max = f64::from(sinks_f32[hg]);
                let mut parts: Vec<(f64, f64, Vec<f64>)> = Vec::new();
                for p in 0..n_pages {
                    for sp in 0..drv_sp {
                        let idx = ((p * hkv + kvh) * gqa + g) * drv_sp + sp;
                        let m = f64::from(dm_f32[idx]);
                        let l = f64::from(dl_f32[idx]);
                        let v: Vec<f64> =
                            (0..hd).map(|d| f64::from(dv_f32[idx * hd + d])).collect();
                        m_max = m_max.max(m);
                        parts.push((m, l, v));
                    }
                }
                let qg = &q_f32[hg * hd..(hg + 1) * hd];
                for e in 0..(sink_exact + (kv_len_val - tail_start)) {
                    let (k_src, v_src, off) = if e < sink_exact {
                        (&sink_k_f16, &sink_v_f16, (e * hkv + kvh) * hd)
                    } else {
                        let r = (tail_start + (e - sink_exact)) % cache_rows;
                        (&k_f16, &v_f16, (r * hkv + kvh) * hd)
                    };
                    let dot: f64 = (0..hd)
                        .map(|d| f64::from(qg[d]) * f16_bits_to_f64(k_src[off + d]))
                        .sum::<f64>()
                        * f64::from(scale);
                    let vv: Vec<f64> = (0..hd).map(|d| f16_bits_to_f64(v_src[off + d])).collect();
                    m_max = m_max.max(dot);
                    parts.push((dot, 1.0, vv));
                }
                let mut l_tot = (f64::from(sinks_f32[hg]) - m_max).exp();
                let mut acc = vec![0.0f64; hd];
                for (m, l, v) in &parts {
                    let w = (m - m_max).exp();
                    l_tot += l * w;
                    for d in 0..hd {
                        acc[d] += v[d] * w;
                    }
                }
                for d in 0..hd {
                    let gate = f64::from(proj_f32[(head_base + hg) * 2 * hd + hd + d]);
                    let want = (acc[d] / l_tot) * (1.0 / (1.0 + (-gate).exp()));
                    worst = worst.max((f64::from(got[hg * hd + d]) - want).abs());
                }
            }
        }
        eprintln!("hd={hd} ring exact_tail+combine worst={worst:.3e}");
        assert!(
            worst < 5e-5,
            "hd={hd} ring exact_tail+combine worst={worst}"
        );
    }

    // 2) Linear multi-row prefill (p0=2, m_rows=3) with n_pages=0 exact-only combine.
    let (hd, hkv, gqa, cache_rows, ex_sp, p0, m_rows) =
        (128usize, 2usize, 3usize, 12usize, 2usize, 2i32, 3usize);
    let scale = (hd as f32).sqrt().recip();
    let q_f32 = synth(m_rows * hkv * gqa * hd, 0x9042);
    let k_f16: Vec<u16> = synth(cache_rows * hkv * hd, 0x9142)
        .into_iter()
        .map(f32_to_f16_bits)
        .collect();
    let v_f16: Vec<u16> = synth(cache_rows * hkv * hd, 0x9242)
        .into_iter()
        .map(f32_to_f16_bits)
        .collect();
    let q_b = Padded::new(ctx, &f32_bytes(&q_f32), 0);
    let k_b = Padded::new(ctx, &f16_bytes(&k_f16), 0);
    let v_b = Padded::new(ctx, &f16_bytes(&v_f16), 0);
    let em = Padded::new(ctx, &vec![0u8; m_rows * hkv * gqa * ex_sp * 4], 0);
    let el = Padded::new(ctx, &vec![0u8; m_rows * hkv * gqa * ex_sp * 4], 0);
    let ev = Padded::new(ctx, &vec![0u8; m_rows * hkv * gqa * ex_sp * hd * 4], 0);
    let pout = Padded::new(ctx, &vec![0u8; m_rows * hkv * gqa * hd * 4], 0);
    let pst = Padded::new(ctx, &u32_bytes(&[0]), 0);
    ctx.derived_exact_tail(DerivedExactTailCall {
        q: q_b.all(),
        k_cache: k_b.all(),
        v_cache: v_b.all(),
        sink_k: None,
        sink_v: None,
        kv_len: None,
        out_m: em.all(),
        out_l: el.all(),
        out_v: ev.all(),
        status: pst.all(),
        shape: DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact: 0,
            sealed_rows: 0,
            n_splits: ex_sp,
            ring_mode: false,
            p0,
            m_rows,
            scale,
        },
    })
    .expect("prefill exact_tail");
    assert_eq!(read_u32(&pst, "prefill tail st"), 0);
    ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
        drv_m: None,
        drv_l: None,
        drv_v: None,
        ex_m: em.all(),
        ex_l: el.all(),
        ex_v: ev.all(),
        sinks: None,
        proj: None,
        out: pout.all(),
        status: pst.all(),
        shape: DerivedK2v1MergeCombineShape {
            head_dim: hd,
            gqa_group: gqa,
            n_pages: 0,
            n_splits: 0,
            exact_splits: ex_sp,
            head_base: 0,
            ld: 0,
            n_kv_head: hkv,
            m_rows,
        },
    })
    .expect("exact-only combine");
    assert_eq!(read_u32(&pst, "prefill combine st"), 0);
    let pgot = floats(&pout.read("pout"));
    let mut pworst = 0.0f64;
    for r in 0..m_rows {
        let len = p0 as usize + r + 1;
        for kvh in 0..hkv {
            for g in 0..gqa {
                let hg = kvh * gqa + g;
                let qg = &q_f32[(r * hkv * gqa + hg) * hd..(r * hkv * gqa + hg + 1) * hd];
                let mut scores = Vec::with_capacity(len);
                let mut mx = f64::NEG_INFINITY;
                for t in 0..len {
                    let off = (t * hkv + kvh) * hd;
                    let s: f64 = (0..hd)
                        .map(|d| f64::from(qg[d]) * f16_bits_to_f64(k_f16[off + d]))
                        .sum::<f64>()
                        * f64::from(scale);
                    mx = mx.max(s);
                    scores.push(s);
                }
                let l_tot: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
                for d in 0..hd {
                    let num: f64 = (0..len)
                        .map(|t| {
                            (scores[t] - mx).exp()
                                * f16_bits_to_f64(v_f16[(t * hkv + kvh) * hd + d])
                        })
                        .sum();
                    let want = num / l_tot;
                    pworst =
                        pworst.max((f64::from(pgot[(r * hkv * gqa + hg) * hd + d]) - want).abs());
                }
            }
        }
    }
    eprintln!("prefill exact_tail+combine pworst={pworst:.3e}");
    assert!(pworst < 5e-5, "prefill exact_tail+combine pworst={pworst}");

    // 3) Refusal checks: host validation errors before encoding + device status |= 4 on cap_bad.
    assert!(
        ctx.derived_exact_tail(DerivedExactTailCall {
            q: q_b.all(),
            k_cache: k_b.all(),
            v_cache: v_b.all(),
            sink_k: Some(k_b.all()),
            sink_v: None,
            kv_len: None,
            out_m: em.all(),
            out_l: el.all(),
            out_v: ev.all(),
            status: pst.all(),
            shape: DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: 1,
                sealed_rows: 1,
                n_splits: ex_sp,
                ring_mode: true,
                p0: 0,
                m_rows,
                scale,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
            drv_m: Some(em.all()),
            drv_l: None,
            drv_v: None,
            ex_m: em.all(),
            ex_l: el.all(),
            ex_v: ev.all(),
            sinks: None,
            proj: None,
            out: pout.all(),
            status: pst.all(),
            shape: DerivedK2v1MergeCombineShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages: 0,
                n_splits: 0,
                exact_splits: ex_sp,
                head_base: 0,
                ld: 0,
                n_kv_head: hkv,
                m_rows,
            },
        })
        .is_err()
    );
    let bad_st = Padded::new(ctx, &u32_bytes(&[0]), 0);
    let bad_em = Padded::new(ctx, &vec![0u8; hkv * gqa * ex_sp * 4], 0);
    let bad_el = Padded::new(ctx, &vec![0u8; hkv * gqa * ex_sp * 4], 0);
    let bad_ev = Padded::new(ctx, &vec![0u8; hkv * gqa * ex_sp * hd * 4], 0);
    let bad_len = Padded::new(ctx, &(cache_rows as i32 + 1).to_le_bytes(), 0);
    ctx.derived_exact_tail(DerivedExactTailCall {
        q: q_b.all(),
        k_cache: k_b.all(),
        v_cache: v_b.all(),
        sink_k: None,
        sink_v: None,
        kv_len: Some(bad_len.all()),
        out_m: bad_em.all(),
        out_l: bad_el.all(),
        out_v: bad_ev.all(),
        status: bad_st.all(),
        shape: DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact: 0,
            sealed_rows: 0,
            n_splits: ex_sp,
            ring_mode: false,
            p0: -1,
            m_rows: 1,
            scale,
        },
    })
    .expect("cap_bad launch");
    assert_eq!(read_u32(&bad_st, "cap_bad st"), 4);
    assert!(floats(&bad_em.read("bad_em")).iter().all(|v| v.is_nan()));
    assert!(floats(&bad_el.read("bad_el")).iter().all(|&v| v == 0.0));

    // 4) Extended coverage: multi-row with n_pages>0 + proj, drv_parts>256, asymmetric optionals,
    //    non-ring sealed+sink, empty tail (n_exact==0), empty splits (ex_sp > n_exact),
    //    fail-closed status|=4 (NaN, sealed_bad, kv_len<=0, ring cap_bad, empty merge sentinel),
    //    and host refusal checks (p0/kv_len, ring/sinks, ld, overlap, paired-sum overflow).
    let (mr_hd, mr_hkv, mr_gqa, mr_rows, mr_pg, mr_sp, mr_ex) =
        (128usize, 2usize, 2usize, 3usize, 5usize, 64usize, 4usize);
    let mr_head_base = 1usize;
    let mr_ld = (mr_head_base + mr_hkv * mr_gqa) * 2 * mr_hd + 8;
    let mr_dm: Vec<f32> = synth(mr_rows * mr_pg * mr_hkv * mr_gqa * mr_sp, 0x3311)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();
    let mr_dl: Vec<f32> = (0..mr_rows * mr_pg * mr_hkv * mr_gqa * mr_sp)
        .map(|i| 0.1 + (i % 5) as f32 * 0.2)
        .collect();
    let mr_dv = synth(mr_rows * mr_pg * mr_hkv * mr_gqa * mr_sp * mr_hd, 0x4411);
    let mr_em: Vec<f32> = synth(mr_rows * mr_hkv * mr_gqa * mr_ex, 0x5511)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();
    let mr_el: Vec<f32> = (0..mr_rows * mr_hkv * mr_gqa * mr_ex)
        .map(|i| 0.2 + (i % 3) as f32 * 0.1)
        .collect();
    let mr_ev = synth(mr_rows * mr_hkv * mr_gqa * mr_ex * mr_hd, 0x6611);
    let mr_sinks = vec![-0.25f32, 0.1, 0.3, -0.5];
    let mr_proj = synth(mr_rows * mr_ld, 0x7711);
    let mr_dm_b = Padded::new(ctx, &f32_bytes(&mr_dm), 0);
    let mr_dl_b = Padded::new(ctx, &f32_bytes(&mr_dl), 0);
    let mr_dv_b = Padded::new(ctx, &f32_bytes(&mr_dv), 0);
    let mr_em_b = Padded::new(ctx, &f32_bytes(&mr_em), 0);
    let mr_el_b = Padded::new(ctx, &f32_bytes(&mr_el), 0);
    let mr_ev_b = Padded::new(ctx, &f32_bytes(&mr_ev), 0);
    let mr_sk_b = Padded::new(ctx, &f32_bytes(&mr_sinks), 0);
    let mr_pj_b = Padded::new(ctx, &f32_bytes(&mr_proj), 0);
    let mr_out = Padded::new(ctx, &vec![0u8; mr_rows * mr_hkv * mr_gqa * mr_hd * 4], 0);
    let mr_st = Padded::new(ctx, &u32_bytes(&[0]), 0);
    // (a) m_rows=3, drv_parts=320 (>256), sinks=None, proj=Some
    ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
        drv_m: Some(mr_dm_b.all()),
        drv_l: Some(mr_dl_b.all()),
        drv_v: Some(mr_dv_b.all()),
        ex_m: mr_em_b.all(),
        ex_l: mr_el_b.all(),
        ex_v: mr_ev_b.all(),
        sinks: None,
        proj: Some(mr_pj_b.all()),
        out: mr_out.all(),
        status: mr_st.all(),
        shape: DerivedK2v1MergeCombineShape {
            head_dim: mr_hd,
            gqa_group: mr_gqa,
            n_pages: mr_pg,
            n_splits: mr_sp,
            exact_splits: mr_ex,
            head_base: mr_head_base,
            ld: mr_ld,
            n_kv_head: mr_hkv,
            m_rows: mr_rows,
        },
    })
    .expect("mr 320-part combine");
    assert_eq!(read_u32(&mr_st, "mr 320-part st"), 0);
    let mr_got = floats(&mr_out.read("mr_out"));
    let mut mr_worst = 0.0f64;
    for r in 0..mr_rows {
        let drow = r * mr_pg * mr_hkv * mr_gqa * mr_sp;
        let erow = r * mr_hkv * mr_gqa * mr_ex;
        for kvh in 0..mr_hkv {
            for g in 0..mr_gqa {
                let hg = kvh * mr_gqa + g;
                let mut mx = f64::NEG_INFINITY;
                for p in 0..mr_pg {
                    for sp in 0..mr_sp {
                        let i = drow + ((p * mr_hkv + kvh) * mr_gqa + g) * mr_sp + sp;
                        mx = mx.max(f64::from(mr_dm[i]));
                    }
                }
                for sp in 0..mr_ex {
                    let i = erow + hg * mr_ex + sp;
                    mx = mx.max(f64::from(mr_em[i]));
                }
                let mut lt = 0.0f64;
                let mut acc = vec![0.0f64; mr_hd];
                for p in 0..mr_pg {
                    for sp in 0..mr_sp {
                        let i = drow + ((p * mr_hkv + kvh) * mr_gqa + g) * mr_sp + sp;
                        let w = (f64::from(mr_dm[i]) - mx).exp();
                        lt += f64::from(mr_dl[i]) * w;
                        for d in 0..mr_hd {
                            acc[d] += f64::from(mr_dv[i * mr_hd + d]) * w;
                        }
                    }
                }
                for sp in 0..mr_ex {
                    let i = erow + hg * mr_ex + sp;
                    let w = (f64::from(mr_em[i]) - mx).exp();
                    lt += f64::from(mr_el[i]) * w;
                    for d in 0..mr_hd {
                        acc[d] += f64::from(mr_ev[i * mr_hd + d]) * w;
                    }
                }
                for d in 0..mr_hd {
                    let gate =
                        f64::from(mr_proj[r * mr_ld + (mr_head_base + hg) * 2 * mr_hd + mr_hd + d]);
                    let want = (acc[d] / lt) * (1.0 / (1.0 + (-gate).exp()));
                    mr_worst = mr_worst.max(
                        (f64::from(mr_got[(r * mr_hkv * mr_gqa + hg) * mr_hd + d]) - want).abs(),
                    );
                }
            }
        }
    }
    eprintln!("mr 320-part proj-only worst={mr_worst:.3e}");
    assert!(mr_worst < 5e-5, "mr 320-part worst={mr_worst}");

    // (b) Asymmetric sinks=Some, proj=None
    ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
        drv_m: None,
        drv_l: None,
        drv_v: None,
        ex_m: mr_em_b.all(),
        ex_l: mr_el_b.all(),
        ex_v: mr_ev_b.all(),
        sinks: Some(mr_sk_b.all()),
        proj: None,
        out: mr_out.all(),
        status: mr_st.all(),
        shape: DerivedK2v1MergeCombineShape {
            head_dim: mr_hd,
            gqa_group: mr_gqa,
            n_pages: 0,
            n_splits: 0,
            exact_splits: mr_ex,
            head_base: 0,
            ld: 0,
            n_kv_head: mr_hkv,
            m_rows: mr_rows,
        },
    })
    .expect("sinks-only combine");
    assert_eq!(read_u32(&mr_st, "sinks-only st"), 0);

    // (c) Non-ring sealed+sink (ring=false, sink_exact=2, sealed=4, len=9 -> n_exact=5) with empty split (ex_sp=8)
    let nr_st = Padded::new(ctx, &u32_bytes(&[0]), 0);
    let nr_em = Padded::new(ctx, &vec![0u8; hkv * gqa * 8 * 4], 0);
    let nr_el = Padded::new(ctx, &vec![0u8; hkv * gqa * 8 * 4], 0);
    let nr_ev = Padded::new(ctx, &vec![0u8; hkv * gqa * 8 * hd * 4], 0);
    let nr_len = Padded::new(ctx, &9i32.to_le_bytes(), 0);
    ctx.derived_exact_tail(DerivedExactTailCall {
        q: q_b.all(),
        k_cache: k_b.all(),
        v_cache: v_b.all(),
        sink_k: None,
        sink_v: None,
        kv_len: Some(nr_len.all()),
        out_m: nr_em.all(),
        out_l: nr_el.all(),
        out_v: nr_ev.all(),
        status: nr_st.all(),
        shape: DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact: 2,
            sealed_rows: 4,
            n_splits: 8,
            ring_mode: false,
            p0: -1,
            m_rows: 1,
            scale,
        },
    })
    .expect("non-ring sealed+sink");
    assert_eq!(read_u32(&nr_st, "non-ring sealed+sink st"), 0);
    let nr_em_v = floats(&nr_em.read("nr_em"));
    assert!(nr_em_v.contains(&f32::NEG_INFINITY));

    // (d) Empty exact tail (sink_exact=0, len==sealed_rows=4 -> n_exact=0)
    let ez_st = Padded::new(ctx, &u32_bytes(&[0]), 0);
    let ez_len = Padded::new(ctx, &4i32.to_le_bytes(), 0);
    ctx.derived_exact_tail(DerivedExactTailCall {
        q: q_b.all(),
        k_cache: k_b.all(),
        v_cache: v_b.all(),
        sink_k: None,
        sink_v: None,
        kv_len: Some(ez_len.all()),
        out_m: bad_em.all(),
        out_l: bad_el.all(),
        out_v: bad_ev.all(),
        status: ez_st.all(),
        shape: DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact: 0,
            sealed_rows: 4,
            n_splits: ex_sp,
            ring_mode: false,
            p0: -1,
            m_rows: 1,
            scale,
        },
    })
    .expect("empty exact tail");
    assert_eq!(read_u32(&ez_st, "empty tail st"), 0);
    assert!(floats(&bad_el.read("ez_el")).iter().all(|&v| v == 0.0));

    // (e) Fail-closed status|=4: NaN q, sealed_bad, kv_len<=0, ring cap_bad, empty merge sentinel
    let mut nan_q = q_f32[..hkv * gqa * hd].to_vec();
    nan_q[0] = f32::NAN;
    let nan_qb = Padded::new(ctx, &f32_bytes(&nan_q), 0);
    let zero_l = Padded::new(ctx, &vec![0u8; mr_rows * mr_hkv * mr_gqa * mr_ex * 4], 0);
    let neg_m = Padded::new(
        ctx,
        &f32_bytes(&vec![f32::NEG_INFINITY; mr_rows * mr_hkv * mr_gqa * mr_ex]),
        0,
    );
    let sent_out = Padded::new(
        ctx,
        &f32_bytes(&vec![1234.0f32; mr_rows * mr_hkv * mr_gqa * mr_hd]),
        0,
    );
    let sentinel_st = Padded::new(ctx, &u32_bytes(&[0]), 0);
    ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
        drv_m: None,
        drv_l: None,
        drv_v: None,
        ex_m: neg_m.all(),
        ex_l: zero_l.all(),
        ex_v: mr_ev_b.all(),
        sinks: None,
        proj: None,
        out: sent_out.all(),
        status: sentinel_st.all(),
        shape: DerivedK2v1MergeCombineShape {
            head_dim: mr_hd,
            gqa_group: mr_gqa,
            n_pages: 0,
            n_splits: 0,
            exact_splits: mr_ex,
            head_base: 0,
            ld: 0,
            n_kv_head: mr_hkv,
            m_rows: mr_rows,
        },
    })
    .expect("all-empty merge");
    assert_eq!(read_u32(&sentinel_st, "all-empty merge st"), 4);
    assert!(
        floats(&sent_out.read("sent_out"))
            .iter()
            .all(|&v| v == 1234.0)
    );

    let nan_st = Padded::new(ctx, &u32_bytes(&[0]), 0);
    let ok_len = Padded::new(ctx, &3i32.to_le_bytes(), 0);
    ctx.derived_exact_tail(DerivedExactTailCall {
        q: nan_qb.all(),
        k_cache: k_b.all(),
        v_cache: v_b.all(),
        sink_k: None,
        sink_v: None,
        kv_len: Some(ok_len.all()),
        out_m: bad_em.all(),
        out_l: bad_el.all(),
        out_v: bad_ev.all(),
        status: nan_st.all(),
        shape: DerivedExactTailShape {
            head_dim: hd,
            gqa_group: gqa,
            n_kv_head: hkv,
            cache_rows,
            sink_exact: 0,
            sealed_rows: 0,
            n_splits: ex_sp,
            ring_mode: false,
            p0: -1,
            m_rows: 1,
            scale,
        },
    })
    .expect("nan q tail");
    assert_eq!(read_u32(&nan_st, "nan q st"), 4);

    for (label, len_val, sink_e, sealed_r, ring) in [
        ("sealed_bad", 3i32, 2usize, 3usize, false),
        ("kv_len_zero", 0i32, 0usize, 0usize, false),
        (
            "ring_cap_bad",
            (cache_rows + 5) as i32,
            0usize,
            4usize,
            true,
        ),
    ] {
        let st = Padded::new(ctx, &u32_bytes(&[0]), 0);
        let lv = Padded::new(ctx, &len_val.to_le_bytes(), 0);
        ctx.derived_exact_tail(DerivedExactTailCall {
            q: q_b.all(),
            k_cache: k_b.all(),
            v_cache: v_b.all(),
            sink_k: None,
            sink_v: None,
            kv_len: Some(lv.all()),
            out_m: bad_em.all(),
            out_l: bad_el.all(),
            out_v: bad_ev.all(),
            status: st.all(),
            shape: DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: sink_e,
                sealed_rows: sealed_r,
                n_splits: ex_sp,
                ring_mode: ring,
                p0: -1,
                m_rows: 1,
                scale,
            },
        })
        .expect(label);
        assert_eq!(read_u32(&st, label), 4, "{label}");
    }

    // (f) Additional host refusals (overflow paired sums, p0/kv_len, ring/sinks, ld, overlap)
    assert!(
        ctx.derived_exact_tail(DerivedExactTailCall {
            q: q_b.all(),
            k_cache: k_b.all(),
            v_cache: v_b.all(),
            sink_k: None,
            sink_v: None,
            kv_len: None,
            out_m: em.all(),
            out_l: el.all(),
            out_v: ev.all(),
            status: pst.all(),
            shape: DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: 0,
                sealed_rows: 0,
                n_splits: ex_sp,
                ring_mode: false,
                p0: i32::MAX,
                m_rows: 2,
                scale,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_exact_tail(DerivedExactTailCall {
            q: q_b.all(),
            k_cache: k_b.all(),
            v_cache: v_b.all(),
            sink_k: None,
            sink_v: None,
            kv_len: None,
            out_m: em.all(),
            out_l: el.all(),
            out_v: ev.all(),
            status: pst.all(),
            shape: DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: i32::MAX as usize,
                sealed_rows: 1,
                n_splits: ex_sp,
                ring_mode: false,
                p0: 0,
                m_rows: 1,
                scale,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_exact_tail(DerivedExactTailCall {
            q: q_b.all(),
            k_cache: k_b.all(),
            v_cache: v_b.all(),
            sink_k: None,
            sink_v: None,
            kv_len: Some(ok_len.all()),
            out_m: em.all(),
            out_l: el.all(),
            out_v: ev.all(),
            status: pst.all(),
            shape: DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: 0,
                sealed_rows: 0,
                n_splits: ex_sp,
                ring_mode: false,
                p0: 0,
                m_rows: 1,
                scale,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
            drv_m: None,
            drv_l: None,
            drv_v: None,
            ex_m: mr_em_b.all(),
            ex_l: mr_el_b.all(),
            ex_v: mr_ev_b.all(),
            sinks: None,
            proj: Some(mr_pj_b.all()),
            out: mr_out.all(),
            status: mr_st.all(),
            shape: DerivedK2v1MergeCombineShape {
                head_dim: mr_hd,
                gqa_group: mr_gqa,
                n_pages: 0,
                n_splits: 0,
                exact_splits: mr_ex,
                head_base: mr_head_base,
                ld: 4,
                n_kv_head: mr_hkv,
                m_rows: mr_rows,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
            drv_m: None,
            drv_l: None,
            drv_v: None,
            ex_m: mr_em_b.all(),
            ex_l: mr_el_b.all(),
            ex_v: mr_ev_b.all(),
            sinks: None,
            proj: None,
            out: mr_ev_b.all(),
            status: mr_st.all(),
            shape: DerivedK2v1MergeCombineShape {
                head_dim: mr_hd,
                gqa_group: mr_gqa,
                n_pages: 0,
                n_splits: 0,
                exact_splits: mr_ex,
                head_base: 0,
                ld: 0,
                n_kv_head: mr_hkv,
                m_rows: mr_rows,
            },
        })
        .is_err()
    );
}

#[test]
fn metal_derived_kv_encode_pack_matches_kvq_codec_and_refuses_bad_inputs() {
    use crate::family::kvq_codec;
    let rig = Rig::new();
    let ctx = &rig.ctx;
    for &(hd, ring_mode, avg_bits_v, avg_bits_k) in &[
        (64usize, false, 1.0f32, 2.0f32),
        (128usize, false, 1.0f32, 2.0f32),
        (128usize, true, 1.0f32, 2.0f32),
        (256usize, false, 8.0f32, 8.0f32),
        (256usize, true, 1.0f32, 2.0f32),
    ] {
        let (hkv, cache_rows, n_rows) = (2usize, 24usize, 18usize);
        let first_row = if ring_mode { 14usize } else { 3usize };
        let kv_f32: Vec<f32> = synth(cache_rows * hkv * hd, 0x4500 + hd as u32)
            .into_iter()
            .map(|x| half::f16::from_f32(x).to_f32())
            .collect();
        let kv_f16: Vec<u16> = kv_f32
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let kv_b = Padded::new(ctx, &f16_bytes(&kv_f16), 0);

        for &is_v in &[false, true] {
            let mut tables = Vec::with_capacity(hkv);
            let mut mu_all = Vec::with_capacity(hkv * hd);
            let mut fwd_all = Vec::with_capacity(hkv * hd * hd);
            let mut step_all = Vec::with_capacity(hkv * hd);
            let mut bits_all = Vec::with_capacity(hkv * hd);
            let mut perm_all = Vec::with_capacity(hkv * hd);
            let mut gden_all = Vec::with_capacity(hkv);
            let mut row_words = 0usize;

            for kvh in 0..hkv {
                let mut head_rows = Vec::with_capacity(n_rows * hd);
                for r in 0..n_rows {
                    let abs_r = if ring_mode {
                        (first_row + r) % cache_rows
                    } else {
                        first_row + r
                    };
                    let off = (abs_r * hkv + kvh) * hd;
                    head_rows.extend_from_slice(&kv_f32[off..off + hd]);
                }
                let metric = mixed_metric(hd, 0x9900 + kvh as u32 + hd as u32);
                let avg_bits = if is_v { avg_bits_v } else { avg_bits_k };
                let mut tbl = kvq_codec::Table::new(hd, is_v);
                kvq_codec::fit(&mut tbl, &head_rows, &metric, avg_bits, is_v).expect("fit table");
                let perm = kvq_codec::pack_perm(&tbl);
                let rw = kvq_codec::pack_words(&tbl) + usize::from(is_v);
                row_words = row_words.max(rw);
                mu_all.extend_from_slice(&tbl.mu);
                fwd_all.extend_from_slice(&tbl.fwd);
                step_all.extend_from_slice(&tbl.step);
                bits_all.extend_from_slice(&tbl.bits);
                perm_all.extend(perm.iter().map(|&p| p as u16));
                gden_all.push(tbl.gain_den);
                tables.push((tbl, head_rows, rw));
            }
            if is_v {
                row_words = row_words.max(2);
            }
            let mu_b = Padded::new(ctx, &f32_bytes(&mu_all), 0);
            let fwd_b = Padded::new(ctx, &f32_bytes(&fwd_all), 0);
            let step_b = Padded::new(ctx, &f32_bytes(&step_all), 0);
            let bits_b = Padded::new(ctx, &bits_all, 0);
            let perm_bytes: Vec<u8> = perm_all.iter().flat_map(|x| x.to_le_bytes()).collect();
            let perm_b = Padded::new(ctx, &perm_bytes, 0);
            let gd_b = Padded::new(ctx, &f32_bytes(&gden_all), 0);
            let out_b = Padded::new(ctx, &vec![0xA5u8; hkv * n_rows * row_words * 4], 0);
            let st_b = Padded::new(ctx, &u32_bytes(&[0]), 0);

            ctx.derived_kv_encode_pack(DerivedKvPackCall {
                kv_cache: kv_b.all(),
                mu: mu_b.all(),
                fwd: fwd_b.all(),
                step: step_b.all(),
                bits: bits_b.all(),
                perm: perm_b.all(),
                gain_den: is_v.then(|| gd_b.all()),
                out_packed: out_b.all(),
                status: st_b.all(),
                shape: DerivedKvPackShape {
                    first_row,
                    n_rows,
                    cache_rows,
                    n_kv_head: hkv,
                    head_dim: hd,
                    row_words,
                    ring_mode,
                    is_v,
                },
            })
            .expect("kv_encode_pack launch");
            assert_eq!(read_u32(&st_b, "pack st"), 0);
            let got_raw = out_b.read("out_packed");
            let got_words: Vec<u32> = got_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();

            let mut exact_words = 0usize;
            let mut total_words = 0usize;
            let mut max_dec_err = 0.0f32;
            for (kvh, (tbl, head_rows, rw)) in tables.iter().enumerate() {
                let rw = *rw;
                let mut codes = vec![0i8; n_rows * hd];
                let mut gain = vec![0.0f32; if is_v { n_rows } else { 0 }];
                kvq_codec::encode(tbl, head_rows, &mut codes, &mut gain);
                let mut want_packed = vec![0u32; n_rows * row_words];
                for r in 0..n_rows {
                    let gslice = if is_v { &gain[r..r + 1] } else { &[] };
                    kvq_codec::pack_rows(
                        tbl,
                        &codes[r * hd..(r + 1) * hd],
                        gslice,
                        &mut want_packed[r * row_words..r * row_words + rw],
                    );
                    if is_v && rw < row_words {
                        let gword = want_packed[r * row_words + rw - 1];
                        want_packed[r * row_words + row_words - 1] = gword;
                        want_packed[r * row_words + rw - 1] = 0;
                    }
                }
                let got_h = &got_words[kvh * n_rows * row_words..(kvh + 1) * n_rows * row_words];
                for (&gw, &ww) in got_h.iter().zip(&want_packed) {
                    total_words += 1;
                    if gw == ww {
                        exact_words += 1;
                    }
                }
                // Verify decoded values match CPU encode/decode within 1 quantization step.
                for r in 0..n_rows {
                    let mut gc = vec![0i8; hd];
                    let mut gg = vec![0.0f32; usize::from(is_v)];
                    let mut wc = vec![0i8; hd];
                    let mut wg = vec![0.0f32; usize::from(is_v)];
                    let mut grow = got_h[r * row_words..r * row_words + rw].to_vec();
                    let mut wrow = want_packed[r * row_words..r * row_words + rw].to_vec();
                    if is_v && rw < row_words {
                        grow[rw - 1] = got_h[r * row_words + row_words - 1];
                        wrow[rw - 1] = want_packed[r * row_words + row_words - 1];
                    }
                    kvq_codec::unpack_rows(tbl, &grow, &mut gc, &mut gg);
                    kvq_codec::unpack_rows(tbl, &wrow, &mut wc, &mut wg);
                    let mut printed_diffs = 0usize;
                    for c in 0..hd {
                        let diff = (i16::from(gc[c]) - i16::from(wc[c])).abs();
                        if diff > 1 {
                            let step_c = tbl.step[c];
                            let sig_c = tbl.sigma[c];
                            let bits_c = tbl.bits[c];
                            let q_diff = f32::from(diff) * step_c;
                            if printed_diffs < 2 {
                                eprintln!(
                                    "METAL_PACK_DIFF hd={hd} ring={ring_mode} is_v={is_v} kvh={kvh} r={r} c={c} bits={bits_c} sigma={sig_c:.3e} step={step_c:.3e} got={} want={} q_diff={q_diff:.3e}",
                                    gc[c], wc[c]
                                );
                                printed_diffs += 1;
                            }
                            // Rank-deficient null-space dims (n_rows << hd) have tiny step; only
                            // fail when the quantized coordinate shift exceeds 1e-4.
                            assert!(
                                q_diff <= 1e-4,
                                "hd={hd} ring={ring_mode} is_v={is_v} kvh={kvh} r={r} c={c}: got={} want={} step={step_c:.3e} q_diff={q_diff:.3e}",
                                gc[c],
                                wc[c]
                            );
                        }
                    }
                    if is_v {
                        assert!(
                            (gg[0] - wg[0]).abs() <= 1e-2 * wg[0].abs().max(1.0),
                            "hd={hd} ring={ring_mode} kvh={kvh} r={r}: gain got={} want={}",
                            gg[0],
                            wg[0]
                        );
                    }
                    let pad_start = if is_v { rw - 1 } else { rw };
                    let pad_end = if is_v { row_words - 1 } else { row_words };
                    for pw in pad_start..pad_end {
                        assert_eq!(
                            got_h[r * row_words + pw],
                            0,
                            "hd={hd} ring={ring_mode} is_v={is_v} kvh={kvh} r={r} pad={pw} not zeroed"
                        );
                    }
                    let mut gdec = vec![0.0f32; hd];
                    let mut wdec = vec![0.0f32; hd];
                    kvq_codec::decode(tbl, &gc, &gg, &mut gdec);
                    kvq_codec::decode(tbl, &wc, &wg, &mut wdec);
                    for d in 0..hd {
                        max_dec_err = max_dec_err.max((gdec[d] - wdec[d]).abs());
                    }
                }
            }
            eprintln!(
                "METAL_PACK hd={hd} ring={ring_mode} is_v={is_v} exact_words={exact_words}/{total_words} max_dec_err={max_dec_err:.3e}"
            );
            assert!(
                exact_words == total_words || max_dec_err < 0.25,
                "hd={hd} ring={ring_mode} is_v={is_v} exact={exact_words}/{total_words} err={max_dec_err}"
            );
        }
    }

    // Refusal checks: host errors before encoding + device status|=4 for bad bits/perm/row_words/NaN.
    let (hd, hkv, cache_rows, n_rows, rw) = (128usize, 1usize, 8usize, 4usize, 10usize);
    let ok_f16 = Padded::new(ctx, &vec![0u8; cache_rows * hkv * hd * 2], 0);
    let ok_mu = Padded::new(ctx, &vec![0u8; hkv * hd * 4], 0);
    let ok_fwd = Padded::new(ctx, &vec![0u8; hkv * hd * hd * 4], 0);
    let ok_step = Padded::new(ctx, &f32_bytes(&vec![0.1f32; hkv * hd]), 0);
    let ok_bits = Padded::new(ctx, &vec![1u8; hkv * hd], 0);
    let ok_perm: Vec<u8> = (0..hd as u16).flat_map(|x| x.to_le_bytes()).collect();
    let ok_perm_b = Padded::new(ctx, &ok_perm, 0);
    let ok_gd = Padded::new(ctx, &f32_bytes(&[1.0f32]), 0);
    let ok_out = Padded::new(ctx, &vec![0u8; hkv * n_rows * rw * 4], 0);
    let ok_st = Padded::new(ctx, &u32_bytes(&[0]), 0);

    // Host: is_v=true without gain_den, is_v=false with gain_den, linear overflow, ring overflow
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: None,
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: rw,
                ring_mode: false,
                is_v: true,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: Some(ok_gd.all()),
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: rw,
                ring_mode: false,
                is_v: false,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: None,
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 6,
                n_rows: 4,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: rw,
                ring_mode: false,
                is_v: false,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: None,
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows: 9,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: rw,
                ring_mode: true,
                is_v: false,
            },
        })
        .is_err()
    );

    // Extra host refusals: is_v=true row_words<2, is_v=false row_words==0, invalid head_dim, overlap.
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: Some(ok_gd.all()),
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: 1,
                ring_mode: false,
                is_v: true,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: None,
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: 0,
                ring_mode: false,
                is_v: false,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: None,
            out_packed: ok_out.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: 95,
                row_words: rw,
                ring_mode: false,
                is_v: false,
            },
        })
        .is_err()
    );
    assert!(
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: ok_f16.all(),
            mu: ok_mu.all(),
            fwd: ok_fwd.all(),
            step: ok_step.all(),
            bits: ok_bits.all(),
            perm: ok_perm_b.all(),
            gain_den: None,
            out_packed: ok_fwd.all(),
            status: ok_st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: rw,
                ring_mode: false,
                is_v: false,
            },
        })
        .is_err()
    );

    // Device status|=4: bits > 8, perm >= hd, row_words too small, NaN input, bad mu/step/gain_den
    // with sentinel output preservation.
    let mut bad_bits = vec![1u8; hd];
    bad_bits[0] = 9;
    let bad_bits_b = Padded::new(ctx, &bad_bits, 0);
    let mut bad_perm: Vec<u16> = (0..hd as u16).collect();
    bad_perm[0] = hd as u16;
    let bad_perm_b = Padded::new(
        ctx,
        &bad_perm
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
        0,
    );
    let mut nan_kv = vec![0u16; cache_rows * hkv * hd];
    nan_kv[0] = half::f16::NAN.to_bits();
    let nan_kv_b = Padded::new(ctx, &f16_bytes(&nan_kv), 0);
    let mut nan_mu = vec![0.0f32; hkv * hd];
    nan_mu[0] = f32::NAN;
    let nan_mu_b = Padded::new(ctx, &f32_bytes(&nan_mu), 0);
    let mut zero_step = vec![0.1f32; hkv * hd];
    zero_step[0] = 0.0;
    let zero_step_b = Padded::new(ctx, &f32_bytes(&zero_step), 0);
    let bad_gd_b = Padded::new(ctx, &f32_bytes(&[0.0f32]), 0);

    for (label, kv, mu, step, bits, perm, gd, is_v, row_w) in [
        (
            "bad_bits",
            ok_f16.all(),
            ok_mu.all(),
            ok_step.all(),
            bad_bits_b.all(),
            ok_perm_b.all(),
            None,
            false,
            rw,
        ),
        (
            "bad_perm",
            ok_f16.all(),
            ok_mu.all(),
            ok_step.all(),
            ok_bits.all(),
            bad_perm_b.all(),
            None,
            false,
            rw,
        ),
        (
            "short_rw",
            ok_f16.all(),
            ok_mu.all(),
            ok_step.all(),
            ok_bits.all(),
            ok_perm_b.all(),
            None,
            false,
            2,
        ),
        (
            "short_rw_v",
            ok_f16.all(),
            ok_mu.all(),
            ok_step.all(),
            ok_bits.all(),
            ok_perm_b.all(),
            Some(ok_gd.all()),
            true,
            2,
        ),
        (
            "nan_kv",
            nan_kv_b.all(),
            ok_mu.all(),
            ok_step.all(),
            ok_bits.all(),
            ok_perm_b.all(),
            None,
            false,
            rw,
        ),
        (
            "nan_mu",
            ok_f16.all(),
            nan_mu_b.all(),
            ok_step.all(),
            ok_bits.all(),
            ok_perm_b.all(),
            None,
            false,
            rw,
        ),
        (
            "zero_step",
            ok_f16.all(),
            ok_mu.all(),
            zero_step_b.all(),
            ok_bits.all(),
            ok_perm_b.all(),
            None,
            false,
            rw,
        ),
        (
            "zero_gden",
            ok_f16.all(),
            ok_mu.all(),
            ok_step.all(),
            ok_bits.all(),
            ok_perm_b.all(),
            Some(bad_gd_b.all()),
            true,
            rw,
        ),
    ] {
        let st = Padded::new(ctx, &u32_bytes(&[0]), 0);
        let sent_out = Padded::new(ctx, &vec![0xA5u8; hkv * n_rows * row_w * 4], 0);
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache: kv,
            mu,
            fwd: ok_fwd.all(),
            step,
            bits,
            perm,
            gain_den: gd,
            out_packed: sent_out.all(),
            status: st.all(),
            shape: DerivedKvPackShape {
                first_row: 0,
                n_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words: row_w,
                ring_mode: false,
                is_v,
            },
        })
        .expect(label);
        assert_eq!(read_u32(&st, label), 4, "{label}");
        let raw_out = sent_out.read("sent_out");
        let check_slice = if label == "nan_kv" {
            // Only row 0 holds NaN; row 0's threadgroup must leave its output untouched.
            &raw_out[..row_w * 4]
        } else {
            &raw_out[..]
        };
        assert!(
            check_slice.iter().all(|&b| b == 0xA5),
            "{label}: sentinel overwritten on failure"
        );
    }
}

#[test]
fn metal_derived_k2v1_gqa_heads_matches_single_head_and_merge_combine() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    for &hd in &[128usize, 256usize] {
        let (hkv, gqa, rows, n_pages, drv_sp, ex_sp) =
            (3usize, 4usize, 16usize, 2usize, 4usize, 2usize);
        let k_rw = hd * 2 / 32;
        let v_rw = hd / 32 + 1;
        let scale = (hd as f32).sqrt().recip();
        let page_heads = n_pages * hkv;
        let q_f32 = synth(hkv * gqa * hd, 0x3301 + hd as u32);
        let k_packed: Vec<u32> = (0..page_heads * rows * k_rw)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0x55AA_33CC)
            .collect();
        let v_packed: Vec<u32> = (0..page_heads * rows * v_rw)
            .map(|i| {
                let in_row = i % v_rw;
                if in_row + 1 == v_rw {
                    u32::from(f32_to_f16_bits(0.5f32 + ((i / v_rw) % 5) as f32 * 0.1))
                } else {
                    (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x1357_9BDF
                }
            })
            .collect();
        let make_aux = |bits: f32, seed: u32| -> Vec<f32> {
            let mut aux = vec![0.0f32; 3 * hd];
            for d in 0..hd {
                aux[d] = 0.015 + ((d as u32 + seed) % 7) as f32 * 0.002;
                aux[hd + d] = ((d as f32) * 0.03 + seed as f32).sin() * 0.05;
                aux[2 * hd + d] = bits;
            }
            aux
        };
        let mut k_inv_all = Vec::with_capacity(page_heads * hd * hd);
        let mut v_inv_all = Vec::with_capacity(page_heads * hd * hd);
        let mut k_aux_all = Vec::with_capacity(page_heads * 3 * hd);
        let mut v_aux_all = Vec::with_capacity(page_heads * 3 * hd);
        for ph in 0..page_heads {
            for d in 0..(hd * hd) {
                k_inv_all.push((((d + ph * 17) % 127) as i8) - 63);
                v_inv_all.push((((d + ph * 29) % 127) as i8) - 63);
            }
            k_aux_all.extend_from_slice(&make_aux(2.0, ph as u32 + 1));
            v_aux_all.extend_from_slice(&make_aux(1.0, ph as u32 + 11));
        }

        let q_buf = Padded::new(ctx, &f32_bytes(&q_f32), 0);
        let kp_buf = Padded::new(ctx, &u32_bytes(&k_packed), 0);
        let vp_buf = Padded::new(ctx, &u32_bytes(&v_packed), 0);
        let total_ml = page_heads * gqa * drv_sp;
        let shape = DerivedK2v1GqaShape {
            head_dim: hd,
            rows,
            k_row_words: k_rw,
            v_row_words: v_rw,
            n_splits: drv_sp,
            gqa_group: gqa,
            scale,
        };

        for &table_shared in &[false, true] {
            let tbl_cnt = if table_shared { hkv } else { page_heads };
            let ki_buf = Padded::new(ctx, &i8_bytes(&k_inv_all[..tbl_cnt * hd * hd]), 0);
            let vi_buf = Padded::new(ctx, &i8_bytes(&v_inv_all[..tbl_cnt * hd * hd]), 0);
            let ka_buf = Padded::new(ctx, &f32_bytes(&k_aux_all[..tbl_cnt * 3 * hd]), 0);
            let va_buf = Padded::new(ctx, &f32_bytes(&v_aux_all[..tbl_cnt * 3 * hd]), 0);
            let m_bat = Padded::new(ctx, &vec![0u8; total_ml * 4], 0);
            let l_bat = Padded::new(ctx, &vec![0u8; total_ml * 4], 0);
            let v_bat = Padded::new(ctx, &vec![0u8; total_ml * hd * 4], 0);
            let st_bat = Padded::new(ctx, &u32_bytes(&[0]), 0);
            let tile_g = recommended_multipage_tile_g(hd);
            ctx.derived_k2v1_attn_gqa_heads_with_mode(
                DerivedK2v1GqaCall {
                    q: q_buf.all(),
                    k_packed: kp_buf.all(),
                    k_inv8: ki_buf.all(),
                    k_aux: ka_buf.all(),
                    v_packed: vp_buf.all(),
                    v_inv8: vi_buf.all(),
                    v_aux: va_buf.all(),
                    out_m: m_bat.all(),
                    out_l: l_bat.all(),
                    out_v: v_bat.all(),
                    status: st_bat.all(),
                    shape,
                },
                tile_g,
                n_pages,
                hkv,
                table_shared,
                true,
            )
            .expect("gqa_heads");
            assert_eq!(read_u32(&st_bat, "gqa_heads st"), 0);
            let got_m = floats(&m_bat.read("m_bat"));
            let got_l = floats(&l_bat.read("l_bat"));
            let got_v = floats(&v_bat.read("v_bat"));

            // Compare bitwise against individual single-head, single-page dispatches.
            for p in 0..n_pages {
                for kvh in 0..hkv {
                    let ph = p * hkv + kvh;
                    let tbl_idx = if table_shared { kvh } else { ph };
                    let q_sl = Padded::new(
                        ctx,
                        &f32_bytes(&q_f32[kvh * gqa * hd..(kvh + 1) * gqa * hd]),
                        0,
                    );
                    let kp_sl = Padded::new(
                        ctx,
                        &u32_bytes(&k_packed[ph * rows * k_rw..(ph + 1) * rows * k_rw]),
                        0,
                    );
                    let vp_sl = Padded::new(
                        ctx,
                        &u32_bytes(&v_packed[ph * rows * v_rw..(ph + 1) * rows * v_rw]),
                        0,
                    );
                    let ki_sl = Padded::new(
                        ctx,
                        &i8_bytes(&k_inv_all[tbl_idx * hd * hd..(tbl_idx + 1) * hd * hd]),
                        0,
                    );
                    let vi_sl = Padded::new(
                        ctx,
                        &i8_bytes(&v_inv_all[tbl_idx * hd * hd..(tbl_idx + 1) * hd * hd]),
                        0,
                    );
                    let ka_sl = Padded::new(
                        ctx,
                        &f32_bytes(&k_aux_all[tbl_idx * 3 * hd..(tbl_idx + 1) * 3 * hd]),
                        0,
                    );
                    let va_sl = Padded::new(
                        ctx,
                        &f32_bytes(&v_aux_all[tbl_idx * 3 * hd..(tbl_idx + 1) * 3 * hd]),
                        0,
                    );
                    let sp_len = gqa * drv_sp;
                    let m_ref = Padded::new(ctx, &vec![0u8; sp_len * 4], 0);
                    let l_ref = Padded::new(ctx, &vec![0u8; sp_len * 4], 0);
                    let v_ref = Padded::new(ctx, &vec![0u8; sp_len * hd * 4], 0);
                    let st_ref = Padded::new(ctx, &u32_bytes(&[0]), 0);
                    ctx.derived_k2v1_attn_gqa_pages_with_mode(
                        DerivedK2v1GqaCall {
                            q: q_sl.all(),
                            k_packed: kp_sl.all(),
                            k_inv8: ki_sl.all(),
                            k_aux: ka_sl.all(),
                            v_packed: vp_sl.all(),
                            v_inv8: vi_sl.all(),
                            v_aux: va_sl.all(),
                            out_m: m_ref.all(),
                            out_l: l_ref.all(),
                            out_v: v_ref.all(),
                            status: st_ref.all(),
                            shape,
                        },
                        tile_g,
                        1,
                        true,
                        true,
                    )
                    .expect("single head ref");
                    assert_eq!(read_u32(&st_ref, "st_ref"), 0);
                    let base = ph * sp_len;
                    for i in 0..sp_len {
                        assert_eq!(
                            got_m[base + i].to_bits(),
                            floats(&m_ref.read("m"))[i].to_bits()
                        );
                        assert_eq!(
                            got_l[base + i].to_bits(),
                            floats(&l_ref.read("l"))[i].to_bits()
                        );
                    }
                    let rv = floats(&v_ref.read("v"));
                    for i in 0..(sp_len * hd) {
                        assert_eq!(got_v[base * hd + i].to_bits(), rv[i].to_bits());
                    }
                }
            }

            // Confirm direct compatibility with derived_k2v1_merge_combine layout.
            let ex_m = Padded::new(ctx, &f32_bytes(&vec![0.0f32; hkv * gqa * ex_sp]), 0);
            let ex_l = Padded::new(ctx, &f32_bytes(&vec![1.0f32; hkv * gqa * ex_sp]), 0);
            let ex_v = Padded::new(ctx, &f32_bytes(&vec![0.0f32; hkv * gqa * ex_sp * hd]), 0);
            let out_b = Padded::new(ctx, &vec![0u8; hkv * gqa * hd * 4], 0);
            let st_m = Padded::new(ctx, &u32_bytes(&[0]), 0);
            ctx.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
                drv_m: Some(m_bat.all()),
                drv_l: Some(l_bat.all()),
                drv_v: Some(v_bat.all()),
                ex_m: ex_m.all(),
                ex_l: ex_l.all(),
                ex_v: ex_v.all(),
                sinks: None,
                proj: None,
                out: out_b.all(),
                status: st_m.all(),
                shape: DerivedK2v1MergeCombineShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages,
                    n_splits: drv_sp,
                    exact_splits: ex_sp,
                    head_base: 0,
                    ld: hkv * gqa * hd,
                    n_kv_head: hkv,
                    m_rows: 1,
                },
            })
            .expect("merge_combine after gqa_heads");
            assert_eq!(read_u32(&st_m, "st_m"), 0);
            assert!(floats(&out_b.read("out")).iter().all(|v| v.is_finite()));
        }

        // Host refusals for n_kv_head == 0 and n_pages * n_kv_head > 65_535.
        let dummy = Padded::new(ctx, &[0u8; 4], 0);
        let dummy_call = DerivedK2v1GqaCall {
            q: q_buf.all(),
            k_packed: kp_buf.all(),
            k_inv8: dummy.all(),
            k_aux: dummy.all(),
            v_packed: vp_buf.all(),
            v_inv8: dummy.all(),
            v_aux: dummy.all(),
            out_m: dummy.all(),
            out_l: dummy.all(),
            out_v: dummy.all(),
            status: dummy.all(),
            shape,
        };
        assert!(
            ctx.derived_k2v1_attn_gqa_heads_with_mode(dummy_call, 4, 1, 0, true, false)
                .is_err()
        );
        assert!(
            ctx.derived_k2v1_attn_gqa_heads_with_mode(dummy_call, 4, 256, 257, true, false)
                .is_err()
        );
    }
}

#[test]
fn metal_derived_exact_tail_prefill_qt16_d128_matches_scalar_and_ring_wrap() {
    use super::{
        KERNEL_EXACT_TAIL_D128, KERNEL_EXACT_TAIL_PREFILL_QT16_D128, SOURCE, THREADS,
        plan_exact_tail_call,
    };
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let hd = 128usize;
    let scale = (hd as f32).sqrt().recip();

    for &(case_name, ring_mode, hkv, gqa, m_rows, cache_rows, sink_exact, sealed_rows, p0) in &[
        ("linear_no_seal_m17_g4", false, 2, 4, 17, 128, 0, 0, 40i32),
        ("ring_wrap_sinks_m17_g8", true, 2, 8, 17, 64, 4, 40, 80i32),
        ("ring_wrap_tail_m5_g4", true, 2, 4, 5, 48, 4, 12, 50i32),
        ("ring_empty_start_m4_g4", true, 1, 4, 4, 32, 0, 16, 15i32),
    ] {
        let q_f32 = synth(m_rows * hkv * gqa * hd, 0x4101);
        let k_all = synth(cache_rows * hkv * hd, 0x4202);
        let v_all = synth(cache_rows * hkv * hd, 0x4303);
        let k_raw: Vec<u8> = k_all
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let v_raw: Vec<u8> = v_all
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let sink_k_raw: Vec<u8> = synth(sink_exact.max(1) * hkv * hd, 0x4404)
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let sink_v_raw: Vec<u8> = synth(sink_exact.max(1) * hkv * hd, 0x4505)
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let q_buf = Padded::new(ctx, &f32_bytes(&q_f32), 0);
        let k_buf = Padded::new(ctx, &k_raw, 0);
        let v_buf = Padded::new(ctx, &v_raw, 0);
        let sk_buf = Padded::new(ctx, &sink_k_raw, 0);
        let sv_buf = Padded::new(ctx, &sink_v_raw, 0);
        let ml = m_rows * hkv * gqa;

        let run_one = |kname: &'static str, grid: [usize; 3]| {
            let m_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let l_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let o_buf = Padded::new(ctx, &vec![0u8; ml * hd * 4], 0);
            let st_buf = Padded::new(ctx, &u32_bytes(&[0]), 0);
            let use_sinks = ring_mode && sink_exact > 0 && sealed_rows > 0;
            let call = DerivedExactTailCall {
                q: q_buf.all(),
                k_cache: k_buf.all(),
                v_cache: v_buf.all(),
                sink_k: if use_sinks { Some(sk_buf.all()) } else { None },
                sink_v: if use_sinks { Some(sv_buf.all()) } else { None },
                kv_len: None,
                out_m: m_buf.all(),
                out_l: l_buf.all(),
                out_v: o_buf.all(),
                status: st_buf.all(),
                shape: DerivedExactTailShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_kv_head: hkv,
                    cache_rows,
                    sink_exact,
                    sealed_rows,
                    n_splits: 1,
                    ring_mode,
                    p0,
                    m_rows,
                    scale,
                },
            };
            let mut frame = ctx.frame();
            let shared = frame.shared();
            let (bindings, p) = plan_exact_tail_call(shared, &call).expect("plan");
            let mut bytes = [0u8; 56];
            bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
            bytes[4..8].copy_from_slice(&p.gqa_group.to_le_bytes());
            bytes[8..12].copy_from_slice(&p.n_kv_head.to_le_bytes());
            bytes[12..16].copy_from_slice(&p.cache_rows.to_le_bytes());
            bytes[16..20].copy_from_slice(&p.sink_exact.to_le_bytes());
            bytes[20..24].copy_from_slice(&p.sealed_rows.to_le_bytes());
            bytes[24..28].copy_from_slice(&p.n_splits.to_le_bytes());
            bytes[28..32].copy_from_slice(&p.ring_mode.to_le_bytes());
            bytes[32..36].copy_from_slice(&p.p0.to_le_bytes());
            bytes[36..40].copy_from_slice(&p.m_rows.to_le_bytes());
            bytes[40..44].copy_from_slice(&p.has_sinks.to_le_bytes());
            bytes[44..48].copy_from_slice(&p.has_kv_len.to_le_bytes());
            bytes[48..52].copy_from_slice(&p.scale.to_le_bytes());
            bytes[52..56].copy_from_slice(&p.pad.to_le_bytes());
            let k = shared.kernel(kname, SOURCE).expect("kernel");
            frame
                .encode(&k, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
                .expect("encode");
            frame.drain().expect("drain");
            assert_eq!(read_u32(&st_buf, kname), 0, "{case_name} {kname}");
            (
                floats(&m_buf.read("m")),
                floats(&l_buf.read("l")),
                floats(&o_buf.read("v")),
            )
        };
        let (mr, lr, vr) = run_one(KERNEL_EXACT_TAIL_D128, [THREADS, hkv, m_rows]);
        let (mq, lq, vq) = run_one(
            KERNEL_EXACT_TAIL_PREFILL_QT16_D128,
            [THREADS, (m_rows * gqa).div_ceil(16), hkv],
        );
        let max_dm = mr
            .iter()
            .zip(&mq)
            .map(|(&a, &b)| {
                if a == f32::NEG_INFINITY && b == f32::NEG_INFINITY {
                    0.0
                } else {
                    (a - b).abs()
                }
            })
            .fold(0.0f32, f32::max);
        let max_dl = lr
            .iter()
            .zip(&lq)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_dv = vr
            .iter()
            .zip(&vq)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = vr.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
        assert!(
            max_dm < 5e-3 && max_dl < 5e-2 && max_dv / max_v < 5e-3,
            "{case_name}: max_dm={max_dm} max_dl={max_dl} max_dv={max_dv} rel_v={}",
            max_dv / max_v
        );
    }
}

#[test]
fn metal_derived_exact_tail_prefill_qt16_d256_matches_scalar_and_ring_wrap() {
    use super::{
        KERNEL_EXACT_TAIL, KERNEL_EXACT_TAIL_PREFILL_QT16_D256, SOURCE, THREADS,
        plan_exact_tail_call,
    };
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let hd = 256usize;
    let scale = (hd as f32).sqrt().recip();

    for &(case_name, ring_mode, hkv, gqa, m_rows, cache_rows, sink_exact, sealed_rows, p0) in &[
        (
            "d256_linear_no_seal_m17_g4",
            false,
            2,
            4,
            17,
            128,
            0,
            0,
            40i32,
        ),
        (
            "d256_ring_wrap_sinks_m17_g8",
            true,
            2,
            8,
            17,
            64,
            4,
            40,
            80i32,
        ),
        ("d256_ring_wrap_tail_m5_g8", true, 2, 8, 5, 48, 4, 12, 50i32),
        (
            "d256_ring_empty_start_m4_g8",
            true,
            1,
            8,
            4,
            32,
            0,
            16,
            15i32,
        ),
    ] {
        let q_f32 = synth(m_rows * hkv * gqa * hd, 0x5101);
        let k_all = synth(cache_rows * hkv * hd, 0x5202);
        let v_all = synth(cache_rows * hkv * hd, 0x5303);
        let k_raw: Vec<u8> = k_all
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let v_raw: Vec<u8> = v_all
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let sink_k_raw: Vec<u8> = synth(sink_exact.max(1) * hkv * hd, 0x5404)
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let sink_v_raw: Vec<u8> = synth(sink_exact.max(1) * hkv * hd, 0x5505)
            .iter()
            .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
            .collect();
        let q_buf = Padded::new(ctx, &f32_bytes(&q_f32), 0);
        let k_buf = Padded::new(ctx, &k_raw, 0);
        let v_buf = Padded::new(ctx, &v_raw, 0);
        let sk_buf = Padded::new(ctx, &sink_k_raw, 0);
        let sv_buf = Padded::new(ctx, &sink_v_raw, 0);
        let ml = m_rows * hkv * gqa;

        let run_one = |kname: &'static str, grid: [usize; 3]| {
            let m_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let l_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let o_buf = Padded::new(ctx, &vec![0u8; ml * hd * 4], 0);
            let st_buf = Padded::new(ctx, &u32_bytes(&[0]), 0);
            let use_sinks = ring_mode && sink_exact > 0 && sealed_rows > 0;
            let call = DerivedExactTailCall {
                q: q_buf.all(),
                k_cache: k_buf.all(),
                v_cache: v_buf.all(),
                sink_k: if use_sinks { Some(sk_buf.all()) } else { None },
                sink_v: if use_sinks { Some(sv_buf.all()) } else { None },
                kv_len: None,
                out_m: m_buf.all(),
                out_l: l_buf.all(),
                out_v: o_buf.all(),
                status: st_buf.all(),
                shape: DerivedExactTailShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_kv_head: hkv,
                    cache_rows,
                    sink_exact,
                    sealed_rows,
                    n_splits: 1,
                    ring_mode,
                    p0,
                    m_rows,
                    scale,
                },
            };
            let mut frame = ctx.frame();
            let shared = frame.shared();
            let (bindings, p) = plan_exact_tail_call(shared, &call).expect("plan");
            let mut bytes = [0u8; 56];
            bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
            bytes[4..8].copy_from_slice(&p.gqa_group.to_le_bytes());
            bytes[8..12].copy_from_slice(&p.n_kv_head.to_le_bytes());
            bytes[12..16].copy_from_slice(&p.cache_rows.to_le_bytes());
            bytes[16..20].copy_from_slice(&p.sink_exact.to_le_bytes());
            bytes[20..24].copy_from_slice(&p.sealed_rows.to_le_bytes());
            bytes[24..28].copy_from_slice(&p.n_splits.to_le_bytes());
            bytes[28..32].copy_from_slice(&p.ring_mode.to_le_bytes());
            bytes[32..36].copy_from_slice(&p.p0.to_le_bytes());
            bytes[36..40].copy_from_slice(&p.m_rows.to_le_bytes());
            bytes[40..44].copy_from_slice(&p.has_sinks.to_le_bytes());
            bytes[44..48].copy_from_slice(&p.has_kv_len.to_le_bytes());
            bytes[48..52].copy_from_slice(&p.scale.to_le_bytes());
            bytes[52..56].copy_from_slice(&p.pad.to_le_bytes());
            let k = shared.kernel(kname, SOURCE).expect("kernel");
            frame
                .encode(&k, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
                .expect("encode");
            frame.drain().expect("drain");
            assert_eq!(read_u32(&st_buf, kname), 0, "{case_name} {kname}");
            (
                floats(&m_buf.read("m")),
                floats(&l_buf.read("l")),
                floats(&o_buf.read("v")),
            )
        };
        let (mr, lr, vr) = run_one(KERNEL_EXACT_TAIL, [THREADS, hkv, m_rows]);
        let (mq, lq, vq) = run_one(
            KERNEL_EXACT_TAIL_PREFILL_QT16_D256,
            [THREADS, (m_rows * gqa).div_ceil(16), hkv],
        );
        let max_dm = mr
            .iter()
            .zip(&mq)
            .map(|(&a, &b)| {
                if a == f32::NEG_INFINITY && b == f32::NEG_INFINITY {
                    0.0
                } else {
                    (a - b).abs()
                }
            })
            .fold(0.0f32, f32::max);
        let max_dl = lr
            .iter()
            .zip(&lq)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_dv = vr
            .iter()
            .zip(&vq)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = vr.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
        assert!(
            max_dm < 5e-3 && max_dl < 5e-2 && max_dv / max_v < 5e-3,
            "{case_name}: max_dm={max_dm} max_dl={max_dl} max_dv={max_dv} rel_v={}",
            max_dv / max_v
        );
    }
}

#[test]
fn metal_derived_k2v1_prefill_qt16_d128_matches_gqa4_and_tail_masks() {
    use super::{
        KERNEL_PREFILL_GQA4_D128, KERNEL_PREFILL_QT16_D128, SOURCE, THREADS, encode_gqa_params,
        plan_gqa_call_inner,
    };
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let (hd, k_rw, v_rw) = (128usize, 16usize, 17usize);
    let scale = (hd as f32).sqrt().recip();
    for &(case_name, uniform, m_rows, gqa, hkv, rows, n_pages) in &[
        ("k4v4_3p_m128_r64", true, 128, 4, 2, 64, 3),
        ("varbit_3p_tail_m5_r64", false, 5, 4, 2, 64, 3),
    ] {
        let page_heads = n_pages * hkv;
        let q_f32 = synth(m_rows * hkv * gqa * hd, 0x7101);
        let k_packed: Vec<u32> = (0..page_heads * rows * k_rw)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
            .collect();
        let v_packed: Vec<u32> = (0..page_heads * rows * v_rw)
            .map(|i| {
                if i % v_rw + 1 == v_rw {
                    u32::from(f32_to_f16_bits(0.4 + ((i / v_rw) % 7) as f32 * 0.1))
                } else {
                    (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x1357_9BDF
                }
            })
            .collect();
        let mut bits_vec = vec![4.0f32; hd];
        if !uniform {
            for (d, slot) in bits_vec.iter_mut().enumerate() {
                *slot = if d < 16 {
                    7.0
                } else if d < 48 {
                    5.0
                } else if d < 96 {
                    4.0
                } else if d < 116 {
                    2.0
                } else {
                    0.0
                };
            }
        }
        let mut k_inv = Vec::with_capacity(page_heads * hd * hd);
        let mut v_inv = Vec::with_capacity(page_heads * hd * hd);
        let mut k_aux = Vec::with_capacity(page_heads * 3 * hd);
        let mut v_aux = Vec::with_capacity(page_heads * 3 * hd);
        for t in 0..page_heads {
            for d in 0..(hd * hd) {
                k_inv.push((((d + t * 17) % 127) as i8) - 63);
                v_inv.push((((d + t * 29) % 127) as i8) - 63);
            }
            for (seed, dst) in [(t as u32 + 1, &mut k_aux), (t as u32 + 31, &mut v_aux)] {
                for d in 0..hd {
                    dst.push(0.012 + ((d as u32 + seed) % 9) as f32 * 0.002);
                }
                for d in 0..hd {
                    dst.push(((d as f32) * 0.07 + seed as f32).sin() * 0.04);
                }
                dst.extend_from_slice(&bits_vec);
            }
        }
        let q_buf = Padded::new(ctx, &f32_bytes(&q_f32), 0);
        let kp_buf = Padded::new(ctx, &u32_bytes(&k_packed), 0);
        let vp_buf = Padded::new(ctx, &u32_bytes(&v_packed), 0);
        let ki_buf = Padded::new(ctx, &i8_bytes(&k_inv), 0);
        let vi_buf = Padded::new(ctx, &i8_bytes(&v_inv), 0);
        let ka_buf = Padded::new(ctx, &f32_bytes(&k_aux), 0);
        let va_buf = Padded::new(ctx, &f32_bytes(&v_aux), 0);
        let ml = m_rows * hkv * gqa;
        let shape = DerivedK2v1GqaShape {
            head_dim: hd,
            rows,
            k_row_words: k_rw,
            v_row_words: v_rw,
            n_splits: 1,
            gqa_group: gqa,
            scale,
        };
        let run_one = |kname: &'static str, grid: [usize; 3]| {
            let m_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let l_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let o_buf = Padded::new(ctx, &vec![0u8; ml * hd * 4], 0);
            let st_buf = Padded::new(ctx, &u32_bytes(&[0]), 0);
            let call = DerivedK2v1GqaCall {
                q: q_buf.all(),
                k_packed: kp_buf.all(),
                k_inv8: ki_buf.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_buf.all(),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: m_buf.all(),
                out_l: l_buf.all(),
                out_v: o_buf.all(),
                status: st_buf.all(),
                shape,
            };
            let mut frame = ctx.frame();
            let shared = frame.shared();
            let (bindings, p) =
                plan_gqa_call_inner(shared, &call, n_pages, hkv, m_rows, false, true)
                    .expect("plan");
            let bytes = encode_gqa_params(&p);
            let k = shared.kernel(kname, SOURCE).expect("kernel");
            frame
                .encode(&k, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
                .expect("encode");
            frame.drain().expect("drain");
            assert_eq!(read_u32(&st_buf, kname), 0);
            (
                floats(&m_buf.read("m")),
                floats(&l_buf.read("l")),
                floats(&o_buf.read("v")),
            )
        };
        let (mr, lr, vr) = run_one(KERNEL_PREFILL_GQA4_D128, [THREADS, m_rows, hkv]);
        let (mq, lq, vq) = run_one(
            KERNEL_PREFILL_QT16_D128,
            [THREADS, (m_rows * gqa).div_ceil(16), hkv],
        );
        let dm = mr
            .iter()
            .zip(&mq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dl = lr
            .iter()
            .zip(&lq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dv = vr
            .iter()
            .zip(&vq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = vr.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
        assert!(
            dm < 2e-3 && dl < 2e-3 && dv / max_v < 5e-4,
            "{case_name}: dm={dm} dl={dl} rel_v={}",
            dv / max_v
        );
    }
}

#[test]
fn metal_derived_k2v1_prefill_qt16_d256_matches_gqa2_and_tail_masks() {
    use super::{
        KERNEL_PREFILL_GQA2, KERNEL_PREFILL_QT16_D256, SOURCE, THREADS, encode_gqa_params,
        plan_gqa_call_inner,
    };
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let (hd, k_rw, v_rw) = (256usize, 32usize, 33usize);
    let scale = (hd as f32).sqrt().recip();
    for &(case_name, uniform, m_rows, gqa, hkv, rows, n_pages) in &[
        ("d256_k4v4_2p_m17_g8_r64", true, 17, 8, 2, 64, 2),
        ("d256_varbit_2p_tail_m5_g8_r48", false, 5, 8, 2, 48, 2),
    ] {
        let page_heads = n_pages * hkv;
        let q_f32 = synth(m_rows * hkv * gqa * hd, 0x8101);
        let k_packed: Vec<u32> = (0..page_heads * rows * k_rw)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
            .collect();
        let v_packed: Vec<u32> = (0..page_heads * rows * v_rw)
            .map(|i| {
                if i % v_rw + 1 == v_rw {
                    u32::from(f32_to_f16_bits(0.4 + ((i / v_rw) % 7) as f32 * 0.1))
                } else {
                    (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x1357_9BDF
                }
            })
            .collect();
        let mut bits_vec = vec![4.0f32; hd];
        if !uniform {
            for (d, slot) in bits_vec.iter_mut().enumerate() {
                *slot = if d < 32 {
                    7.0
                } else if d < 96 {
                    5.0
                } else if d < 192 {
                    4.0
                } else if d < 232 {
                    2.0
                } else {
                    0.0
                };
            }
        }
        let mut k_inv = Vec::with_capacity(page_heads * hd * hd);
        let mut v_inv = Vec::with_capacity(page_heads * hd * hd);
        let mut k_aux = Vec::with_capacity(page_heads * 3 * hd);
        let mut v_aux = Vec::with_capacity(page_heads * 3 * hd);
        for t in 0..page_heads {
            for d in 0..(hd * hd) {
                k_inv.push((((d + t * 17) % 127) as i8) - 63);
                v_inv.push((((d + t * 29) % 127) as i8) - 63);
            }
            for (seed, dst) in [(t as u32 + 1, &mut k_aux), (t as u32 + 31, &mut v_aux)] {
                for d in 0..hd {
                    dst.push(0.012 + ((d as u32 + seed) % 9) as f32 * 0.002);
                }
                for d in 0..hd {
                    dst.push(((d as f32) * 0.07 + seed as f32).sin() * 0.04);
                }
                dst.extend_from_slice(&bits_vec);
            }
        }
        let q_buf = Padded::new(ctx, &f32_bytes(&q_f32), 0);
        let kp_buf = Padded::new(ctx, &u32_bytes(&k_packed), 0);
        let vp_buf = Padded::new(ctx, &u32_bytes(&v_packed), 0);
        let ki_buf = Padded::new(ctx, &i8_bytes(&k_inv), 0);
        let vi_buf = Padded::new(ctx, &i8_bytes(&v_inv), 0);
        let ka_buf = Padded::new(ctx, &f32_bytes(&k_aux), 0);
        let va_buf = Padded::new(ctx, &f32_bytes(&v_aux), 0);
        let ml = m_rows * hkv * gqa;
        let shape = DerivedK2v1GqaShape {
            head_dim: hd,
            rows,
            k_row_words: k_rw,
            v_row_words: v_rw,
            n_splits: 1,
            gqa_group: gqa,
            scale,
        };
        let run_one = |kname: &'static str, grid: [usize; 3]| {
            let m_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let l_buf = Padded::new(ctx, &vec![0u8; ml * 4], 0);
            let o_buf = Padded::new(ctx, &vec![0u8; ml * hd * 4], 0);
            let st_buf = Padded::new(ctx, &u32_bytes(&[0]), 0);
            let call = DerivedK2v1GqaCall {
                q: q_buf.all(),
                k_packed: kp_buf.all(),
                k_inv8: ki_buf.all(),
                k_aux: ka_buf.all(),
                v_packed: vp_buf.all(),
                v_inv8: vi_buf.all(),
                v_aux: va_buf.all(),
                out_m: m_buf.all(),
                out_l: l_buf.all(),
                out_v: o_buf.all(),
                status: st_buf.all(),
                shape,
            };
            let mut frame = ctx.frame();
            let shared = frame.shared();
            let (bindings, p) =
                plan_gqa_call_inner(shared, &call, n_pages, hkv, m_rows, false, true)
                    .expect("plan");
            let bytes = encode_gqa_params(&p);
            let k = shared.kernel(kname, SOURCE).expect("kernel");
            frame
                .encode(&k, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
                .expect("encode");
            frame.drain().expect("drain");
            assert_eq!(read_u32(&st_buf, kname), 0);
            (
                floats(&m_buf.read("m")),
                floats(&l_buf.read("l")),
                floats(&o_buf.read("v")),
            )
        };
        let (mr, lr, vr) = run_one(KERNEL_PREFILL_GQA2, [THREADS, m_rows * (gqa / 2), hkv]);
        let (mq, lq, vq) = run_one(
            KERNEL_PREFILL_QT16_D256,
            [THREADS, (m_rows * gqa).div_ceil(16), hkv],
        );
        let dm = mr
            .iter()
            .zip(&mq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dl = lr
            .iter()
            .zip(&lq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dv = vr
            .iter()
            .zip(&vq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v = vr.iter().map(|a| a.abs()).fold(1.0f32, f32::max);
        assert!(
            dm < 2e-3 && dl < 2e-3 && dv / max_v < 5e-4,
            "{case_name}: dm={dm} dl={dl} rel_v={}",
            dv / max_v
        );
    }
}
