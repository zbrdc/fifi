//! Host rule/sizing tests and Ampere device accuracy/benchmark tests for
//! [`crate::kernels::cuda::prefill::gemm_q`].

use std::time::Instant;

use super::{
    GemmQDenseCall, GemmQDenseNeeds, GemmQQuantizeCall, GemmQType, K_GRID, K_MAX, M_MAX,
    check_dense_rules, check_quantize_rules, gemm_q_act_bytes, gemm_q_dense_needs,
    gemm_q_fixup_bytes_for_sm,
};
use crate::EngError;
use crate::kernels::cuda::native::prefill::gemm_q::{gemm_q_act_bytes_c, gemm_q_fixup_bytes_c};
use crate::kernels::cuda::prefill::mmq_dense::{MmqDenseCall, MmqDenseInputCall, dense_needs};
use crate::kernels::cuda::prefill::mmq_quant::MmqPacking;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::testkit::Rng;
use crate::kernels::cuda::{
    CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceStream, NativeWeight, QuantTensor, testkit,
};
use crate::weights::{GgufType, dequantize};

const POISON: u8 = 0xff;
const CANARY: usize = 64;

fn q_refusal(
    result: Result<crate::kernels::cuda::native::prefill::gemm_q::GemmQQuantizeInts, EngError>,
) -> String {
    match result {
        Ok(ints) => panic!("expected refusal, got {ints:?}"),
        Err(err) => format!("{err:?}"),
    }
}

fn d_refusal(
    result: Result<crate::kernels::cuda::native::prefill::gemm_q::GemmQDenseInts, EngError>,
) -> String {
    match result {
        Ok(ints) => panic!("expected refusal, got {ints:?}"),
        Err(err) => format!("{err:?}"),
    }
}

#[test]
fn gemm_q_type_of_maps_supported_quant_types() {
    assert_eq!(GemmQType::of(QuantType::Q50), Some(GemmQType::Q50));
    assert_eq!(GemmQType::of(QuantType::Q80), Some(GemmQType::Q80));
    assert_eq!(GemmQType::of(QuantType::Q4K), Some(GemmQType::Q4K));
    assert_eq!(GemmQType::of(QuantType::Q6K), Some(GemmQType::Q6K));
    assert_eq!(GemmQType::of(QuantType::Q5K), None);
    assert_eq!(GemmQType::of(QuantType::Q40), None);
    assert_eq!(GemmQType::of(QuantType::Iq1M), None);
}

#[test]
fn gemm_q_act_and_fixup_bytes_match_c_oracle() {
    for k in [256usize, 512, 2048, 4096, 32_768] {
        for m in [1usize, 15, 16, 17, 64, 133, 512, 4096] {
            let rust_bytes = gemm_q_act_bytes(k, m).expect("valid act_bytes");
            let c_bytes = gemm_q_act_bytes_c(k as i32, m as i32);
            assert_eq!(rust_bytes, c_bytes, "act_bytes mismatch for k={k}, m={m}");
            assert!(rust_bytes.is_multiple_of(16));
        }
    }
    for (k, m) in [
        (0, 16),
        (128, 16),
        (384, 16),
        (33_024, 16),
        (256, 0),
        (256, 4097),
    ] {
        assert!(gemm_q_act_bytes(k, m).is_err());
        assert_eq!(gemm_q_act_bytes_c(k as i32, m as i32), 0);
    }
    for nsm in [1usize, 8, 20, 82, 128, 132] {
        let rust_fixup = gemm_q_fixup_bytes_for_sm(nsm).expect("valid fixup_bytes");
        let c_fixup = gemm_q_fixup_bytes_c(nsm as i32);
        assert_eq!(rust_fixup, c_fixup, "fixup_bytes mismatch for nsm={nsm}");
        assert!(rust_fixup.is_multiple_of(16));
    }
    assert!(gemm_q_fixup_bytes_for_sm(0).is_err());
    assert_eq!(gemm_q_fixup_bytes_c(0), 0);
    assert_eq!(gemm_q_fixup_bytes_c(-1), 0);
}

#[test]
fn gemm_q_quantize_rules_accept_valid_and_refuse_invalid() {
    let ok = check_quantize_rules(2048, 2064, 133).expect("valid quantize");
    assert_eq!((ok.k, ok.row_stride, ok.m), (2048, 2064, 133));

    for k in [0usize, 128, 384, K_MAX + K_GRID] {
        let text = q_refusal(check_quantize_rules(k, 2048, 16));
        assert!(text.contains("gemm_q: K"), "k={k}: {text}");
    }
    for stride in [252usize, 258, (1 << 30) + 4] {
        let text = q_refusal(check_quantize_rules(256, stride, 16));
        assert!(
            text.contains("gemm_q: row_stride"),
            "stride={stride}: {text}"
        );
    }
    for m in [0usize, M_MAX + 1] {
        let text = q_refusal(check_quantize_rules(256, 256, m));
        assert!(text.contains("gemm_q: M"), "m={m}: {text}");
    }
}

#[test]
fn gemm_q_dense_rules_and_needs_pin_every_guard() {
    for (ty, ggml) in [
        (GemmQType::Q50, 6),
        (GemmQType::Q80, 8),
        (GemmQType::Q4K, 12),
        (GemmQType::Q6K, 14),
        (GemmQType::Nvfp4, 40),
    ] {
        let ints = check_dense_rules(ty, 4096, 131, 67, 200, 13, ty == GemmQType::Nvfp4)
            .expect("valid dense");
        assert_eq!(
            (ints.ty, ints.k, ints.n, ints.m, ints.ld, ints.col_off),
            (ggml, 4096, 131, 67, 200, 13)
        );
    }

    assert!(
        d_refusal(check_dense_rules(GemmQType::Q4K, 384, 64, 16, 64, 0, false))
            .contains("gemm_q: K")
    );
    assert!(
        d_refusal(check_dense_rules(GemmQType::Q4K, 256, 0, 16, 64, 0, false))
            .contains("gemm_q: N")
    );
    assert!(
        d_refusal(check_dense_rules(GemmQType::Q4K, 256, 64, 0, 64, 0, false))
            .contains("gemm_q: M")
    );
    assert!(
        d_refusal(check_dense_rules(
            GemmQType::Q4K,
            256,
            64,
            M_MAX + 1,
            64,
            0,
            false
        ))
        .contains("gemm_q: M")
    );
    assert!(
        d_refusal(check_dense_rules(GemmQType::Q4K, 256, 64, 16, 70, 7, false))
            .contains("gemm_q: ld")
    );
    assert!(
        d_refusal(check_dense_rules(
            GemmQType::Q4K,
            256,
            2,
            16,
            usize::MAX,
            usize::MAX,
            false
        ))
        .contains("gemm_q: ld")
    );
    assert!(
        d_refusal(check_dense_rules(
            GemmQType::Q4K,
            256,
            1 << 20,
            2048,
            1 << 20,
            0,
            false
        ))
        .contains("gemm_q: dst reach")
    );
    for ty in [
        GemmQType::Q50,
        GemmQType::Q80,
        GemmQType::Q4K,
        GemmQType::Q6K,
    ] {
        assert!(
            d_refusal(check_dense_rules(ty, 256, 64, 16, 64, 0, true)).contains("gemm_q: y_scale")
        );
    }

    let need = gemm_q_dense_needs(GemmQType::Q4K, 4096, 2048, 256, 6144, 2048).expect("needs");
    assert_eq!(
        need,
        GemmQDenseNeeds {
            w: 2048 * 16 * 144,
            y: gemm_q_act_bytes(4096, 256).expect("act"),
            dst: (255 * 6144 + 2048 + 2048) * 4,
        }
    );
    assert!(gemm_q_dense_needs(GemmQType::Q4K, 4096, 64, 0, 64, 0).is_err());
    assert!(gemm_q_dense_needs(GemmQType::Q80, 4096, usize::MAX / 2, 16, 64, 0).is_err());
}

fn gguf_of(ty: GemmQType) -> GgufType {
    match ty {
        GemmQType::Q50 => GgufType::Q50,
        GemmQType::Q80 => GgufType::Q80,
        GemmQType::Q4K => GgufType::Q4K,
        GemmQType::Q6K => GgufType::Q6K,
        GemmQType::Nvfp4 => GgufType::Nvfp4,
    }
}

fn make_nvfp4_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let blocks = n * (k / 64);
    let mut out = Vec::with_capacity(blocks * 36);
    for _ in 0..blocks {
        // Valid finite UE4M3 scales in 0x20..=0x58 (avoids zero and NaN 0x7f).
        for _ in 0..4 {
            out.push(0x20 + (rng.below(57) as u8));
        }
        for _ in 0..32 {
            out.push((rng.next_u64() & 0xff) as u8);
        }
    }
    out
}

fn make_weights(ty: GemmQType, n: usize, k: usize, seed: u64) -> Vec<u8> {
    match ty {
        GemmQType::Nvfp4 => make_nvfp4_weights(n, k, seed),
        other => testkit::weight_source(gguf_of(other), n, k),
    }
}

fn make_activations(m: usize, k: usize, row_stride: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f32; m * row_stride];
    for j in 0..m {
        for i in 0..k {
            x[j * row_stride + i] = (rng.normal() * 0.5) as f32;
        }
        for i in k..row_stride {
            x[j * row_stride + i] = f32::NAN;
        }
    }
    x
}

fn reference_fp64(
    ty: GemmQType,
    w: &[u8],
    x: &[f32],
    row_stride: usize,
    n: usize,
    k: usize,
    m: usize,
    y_scale: Option<&[f32]>,
) -> Vec<f64> {
    let weights = dequantize(gguf_of(ty), w).expect("host dequantize");
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get().min(16));
    let per = n.div_ceil(threads);
    let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let weights = &weights;
                scope.spawn(move || {
                    let lo = (t * per).min(n);
                    let hi = ((t + 1) * per).min(n);
                    let mut part = vec![0.0f64; (hi - lo) * m];
                    for i in lo..hi {
                        let row = &weights[i * k..(i + 1) * k];
                        for j in 0..m {
                            let col = &x[j * row_stride..j * row_stride + k];
                            let ys = y_scale.map_or(1.0f64, |s| f64::from(s[j]));
                            let dot: f64 = row
                                .iter()
                                .zip(col)
                                .map(|(&wv, &xv)| f64::from(wv) * f64::from(xv))
                                .sum();
                            part[(i - lo) * m + j] = dot * ys;
                        }
                    }
                    part
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("reference thread"))
            .collect()
    });
    let mut out = vec![0.0f64; m * n];
    for (t, part) in parts.iter().enumerate() {
        for (r, row) in part.chunks_exact(m).enumerate() {
            let i = t * per + r;
            for (j, &v) in row.iter().enumerate() {
                out[j * n + i] = v;
            }
        }
    }
    out
}

fn energy_nmse(got: &[f64], want: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = g - w;
        num += d * d;
        den += w * w;
    }
    assert!(den > 0.0 && den.is_finite(), "zero reference energy");
    num / den
}

fn open_ampere(test_name: &str) -> Option<(CudaContext, DeviceStream, DeviceBuffer, usize, usize)> {
    if !testkit::device_present(test_name) {
        return None;
    }
    let ctx = CudaContext::new().expect("cuda context");
    let facts = ctx.mmq_device_facts().expect("device facts");
    if facts.cc < 800 {
        println!(
            "SKIPPED {test_name}: cc {} < 800 (Ampere required)",
            facts.cc
        );
        return None;
    }
    let stream = ctx.stream().expect("stream");
    let fixup_bytes = ctx.gemm_q_fixup_bytes().expect("fixup bytes");
    let fixup = testkit::upload_filled(&ctx, POISON, fixup_bytes + CANARY);
    Some((ctx, stream, fixup, fixup_bytes, facts.nsm))
}

#[test]
fn gemm_q_all_five_types_match_fp64_reference_and_preserve_canaries() {
    let Some((ctx, stream, fixup, fixup_bytes, nsm)) =
        open_ampere("gemm_q_all_five_types_match_fp64_reference_and_preserve_canaries")
    else {
        return;
    };

    // Dynamically sized so every Ampere/Ada SKU exercises:
    //   0: BN=16, k=2304 (n_k256=9), split_k=4 (non-divisible K split), odd n/m/col_off/ld
    //   1: BN=32 DP/Split-K
    //   2: BN=64 DP/Split-K, odd n/col_off/ld, non-trivial quantizer row_stride
    //   3: Stream-K 64x64 (total_iters < 10*nsm, ntiles64 >= nsm, eff_pct < 90), odd n/m/col_off/ld
    //   4: Stream-K 128x128 (total_iters >= 10*nsm, eff_pct < 90), odd n/m/col_off/ld + y_scale
    let sk64_n = ((nsm * 3) / 4 + 1) * 64 - 3;
    let sk128_n = (nsm / 2 + 2) * 128 - 5;
    let cases: [(usize, usize, usize, usize, usize, usize, bool); 5] = [
        (2304, 67, 13, 2320, 74, 3, true),
        (512, 256, 32, 512, 256, 0, false),
        (512, 517, 64, 528, 530, 5, true),
        (1024, sk64_n, 131, 1040, sk64_n + 7, 3, true),
        (2560, sk128_n, 131, 2560, sk128_n + 9, 5, true),
    ];
    let poison_fixup = vec![POISON; fixup_bytes];

    for (ci, &(k, n, m, row_stride, ld, col_off, use_yscale)) in cases.iter().enumerate() {
        let x = make_activations(m, k, row_stride, 0x1000_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_act_bytes(k, m).expect("act bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize(
            &stream,
            GemmQQuantizeCall {
                k,
                row_stride,
                m,
                x: x_buf.range(0, x_buf.bytes()).expect("x range"),
                y: y_buf.range(0, y_need).expect("y range"),
            },
        )
        .expect("gemm_q_quantize");

        let y_scale_host: Vec<f32> = (0..m).map(|j| 0.25 + 0.01 * (j % 17) as f32).collect();
        let y_scale_buf = testkit::upload_f32(&ctx, &y_scale_host);

        for ty in GemmQType::ALL {
            let w_host = make_weights(ty, n, k, 0x2000_0001 + (ci as u64) * 17 + ty.ggml() as u64);
            let w_buf = testkit::upload_bytes(&ctx, &w_host);
            let dst_total = m * ld * 4;
            let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
            // Refill fixup with 0xFF (NaN) before every launch so any unwritten Split-K partial
            // or stale Stream-K flag is caught immediately.
            fixup
                .write_at(&stream, 0, &poison_fixup)
                .expect("poison fixup");
            let ys_opt = (ty == GemmQType::Nvfp4 && use_yscale)
                .then(|| y_scale_buf.range(0, m * 4).expect("y_scale range"));

            ctx.gemm_q_dense(
                &stream,
                GemmQDenseCall {
                    ty,
                    k,
                    n,
                    m,
                    ld,
                    col_off,
                    w: w_buf.range(0, w_host.len()).expect("w range"),
                    y: y_buf.range(0, y_need).expect("y range"),
                    dst: dst_buf.range(0, dst_total).expect("dst range"),
                    fixup: fixup.range(0, fixup_bytes).expect("fixup range"),
                    y_scale: ys_opt,
                },
            )
            .unwrap_or_else(|e| panic!("{ty:?} case {ci} launch failed: {e:?}"));
            stream.synchronize().expect("sync");

            let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
            assert!(
                dst_bytes[dst_total..].iter().all(|&b| b == POISON),
                "{ty:?} case {ci}: dst canary corrupted"
            );
            let y_tail = testkit::read_bytes(&ctx, &y_buf, y_need + CANARY).split_off(y_need);
            assert!(
                y_tail.iter().all(|&b| b == POISON),
                "{ty:?} case {ci}: y canary corrupted"
            );
            let fixup_tail =
                testkit::read_bytes(&ctx, &fixup, fixup_bytes + CANARY).split_off(fixup_bytes);
            assert!(
                fixup_tail.iter().all(|&b| b == POISON),
                "{ty:?} case {ci}: fixup canary corrupted"
            );

            let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
            let mut got = Vec::with_capacity(m * n);
            for j in 0..m {
                for i in 0..ld {
                    let v = dst_f32[j * ld + i];
                    if (col_off..col_off + n).contains(&i) {
                        assert!(
                            v.is_finite(),
                            "{ty:?} case {ci}: non-finite dst[{j}][{i}]={v}"
                        );
                        got.push(f64::from(v));
                    } else {
                        assert_eq!(
                            v.to_bits(),
                            0xffff_ffff,
                            "{ty:?} case {ci}: wrote outside slice at dst[{j}][{i}]"
                        );
                    }
                }
            }

            let want = reference_fp64(
                ty,
                &w_host,
                &x,
                row_stride,
                n,
                k,
                m,
                (ty == GemmQType::Nvfp4 && use_yscale).then_some(y_scale_host.as_slice()),
            );
            let err = energy_nmse(&got, &want);
            assert!(
                err < 5e-4,
                "{ty:?} case {ci} (k={k}, n={n}, m={m}, col_off={col_off}): NMSE {err:.3e} >= 5e-4"
            );
        }
    }
}

#[test]
fn gemm_q_nvfp4_ue4m3_edge_scales_match_dequantize() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_nvfp4_ue4m3_edge_scales_match_dequantize")
    else {
        return;
    };

    // Explicitly exercise UE4M3 edge codes: 0x00 (0), 0x01 (subnormal 1/512), 0x7F (0),
    // 0x80 (0), 0x81 (subnormal 1/512), 0x38 (1.0), 0xFE (448.0), 0xFF (finite 480.0).
    let edge_scales: [u8; 8] = [0x00, 0x01, 0x7F, 0x80, 0x81, 0x38, 0xFE, 0xFF];
    let (k, n, m) = (256usize, 8usize, 4usize);
    let mut w_host = Vec::with_capacity(n * (k / 64) * 36);
    for &code in &edge_scales {
        for _blk in 0..(k / 64) {
            w_host.extend_from_slice(&[code; 4]);
            // Code 0x22 -> both nibbles are E2M1 code 2 (= +1.0).
            w_host.extend_from_slice(&[0x22; 32]);
        }
    }
    // Constant activations (+/-1.0) quantize cleanly in Q8_1 with exact scale 1/127.
    let mut x = vec![1.0f32; m * k];
    for j in 0..m {
        if j % 2 == 1 {
            for v in &mut x[j * k..(j + 1) * k] {
                *v = -1.0;
            }
        }
    }

    let x_buf = testkit::upload_f32(&ctx, &x);
    let y_need = gemm_q_act_bytes(k, m).expect("act bytes");
    let y_buf = testkit::upload_filled(&ctx, POISON, y_need);
    ctx.gemm_q_quantize(
        &stream,
        GemmQQuantizeCall {
            k,
            row_stride: k,
            m,
            x: x_buf.range(0, x_buf.bytes()).expect("x"),
            y: y_buf.range(0, y_need).expect("y"),
        },
    )
    .expect("quantize");

    let w_buf = testkit::upload_bytes(&ctx, &w_host);
    let dst_bytes = m * n * 4;
    let dst_buf = testkit::upload_filled(&ctx, POISON, dst_bytes);
    ctx.gemm_q_dense(
        &stream,
        GemmQDenseCall {
            ty: GemmQType::Nvfp4,
            k,
            n,
            m,
            ld: n,
            col_off: 0,
            w: w_buf.range(0, w_host.len()).expect("w"),
            y: y_buf.range(0, y_need).expect("y"),
            dst: dst_buf.range(0, dst_bytes).expect("dst"),
            fixup: fixup.range(0, fixup_bytes).expect("fixup"),
            y_scale: None,
        },
    )
    .expect("nvfp4 edge scales launch");
    stream.synchronize().expect("sync");

    let got = testkit::floats(&testkit::read_bytes(&ctx, &dst_buf, dst_bytes));
    let want = reference_fp64(GemmQType::Nvfp4, &w_host, &x, k, n, k, m, None);
    for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let row = idx % n;
        let code = edge_scales[row];
        let diff = (f64::from(g) - w).abs();
        let tol = 1e-4 * w.abs() + 1e-6;
        assert!(
            diff <= tol,
            "NVFP4 edge scale 0x{code:02X} (idx={idx}): got={g}, want={w}, diff={diff:.3e}"
        );
    }
}

#[test]
fn gemm_q_matches_or_beats_vendored_mmq_accuracy() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_matches_or_beats_vendored_mmq_accuracy")
    else {
        return;
    };
    let mmq_fixup_bytes = ctx.mmq_fixup_bytes().expect("mmq fixup bytes");
    let mmq_fixup = testkit::upload_filled(&ctx, 0, mmq_fixup_bytes);

    let (k, n, m) = (1024usize, 512usize, 128usize);
    let x = make_activations(m, k, k, 0x5555_0001);
    let x_buf = testkit::upload_f32(&ctx, &x);
    let y_need = gemm_q_act_bytes(k, m).expect("act bytes");
    let y_buf = testkit::upload_filled(&ctx, 0, y_need);
    ctx.gemm_q_quantize(
        &stream,
        GemmQQuantizeCall {
            k,
            row_stride: k,
            m,
            x: x_buf.range(0, x_buf.bytes()).expect("x"),
            y: y_buf.range(0, y_need).expect("y"),
        },
    )
    .expect("gemm_q_quantize");

    for (q_ty, mmq_ty) in [
        (GemmQType::Q4K, QuantType::Q4K),
        (GemmQType::Q80, QuantType::Q80),
        (GemmQType::Q6K, QuantType::Q6K),
    ] {
        let w_host = make_weights(q_ty, n, k, 0x6666_0001 + q_ty.ggml() as u64);
        let w_buf = testkit::upload_bytes(&ctx, &w_host);
        let dst_bytes = m * n * 4;
        let dst_new = testkit::upload_filled(&ctx, POISON, dst_bytes);
        ctx.gemm_q_dense(
            &stream,
            GemmQDenseCall {
                ty: q_ty,
                k,
                n,
                m,
                ld: n,
                col_off: 0,
                w: w_buf.range(0, w_host.len()).expect("w"),
                y: y_buf.range(0, y_need).expect("y"),
                dst: dst_new.range(0, dst_bytes).expect("dst"),
                fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                y_scale: None,
            },
        )
        .expect("gemm_q_dense");

        let tensor = QuantTensor {
            name: "mmq compare",
            ty: mmq_ty.gguf(),
            n_rows: n,
            k,
            source_len: w_host.len(),
        };
        let weight: NativeWeight = ctx
            .upload_native(tensor, CHUNK_LIMIT, &mut |offset, buf| {
                buf.copy_from_slice(&w_host[offset..offset + buf.len()]);
                Ok(())
            })
            .expect("upload_native");
        let mmq_need = dense_needs(mmq_ty, k, n, m, n, 0).expect("mmq needs");
        let mmq_y = testkit::upload_filled(&ctx, 0, mmq_need.y);
        let dst_mmq = testkit::upload_filled(&ctx, POISON, dst_bytes);
        ctx.mmq_dense_input(
            &stream,
            MmqDenseInputCall {
                packing: MmqPacking::Vendor,
                weight: &weight,
                m,
                row_stride: k,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: mmq_y.range(0, mmq_need.y).expect("mmq_y"),
            },
        )
        .expect("mmq_dense_input");
        ctx.mmq_dense(
            &stream,
            MmqDenseCall {
                weight: &weight,
                w_seg: None,
                m,
                q8_1: mmq_y.range(0, mmq_need.y).expect("mmq_y"),
                dst: dst_mmq.range(0, dst_bytes).expect("dst_mmq"),
                ld: n,
                col_off: 0,
                fixup: mmq_fixup.range(0, mmq_fixup_bytes).expect("mmq_fixup"),
            },
        )
        .expect("mmq_dense");
        stream.synchronize().expect("sync");

        let got_new: Vec<f64> = testkit::floats(&testkit::read_bytes(&ctx, &dst_new, dst_bytes))
            .into_iter()
            .map(f64::from)
            .collect();
        let got_mmq: Vec<f64> = testkit::floats(&testkit::read_bytes(&ctx, &dst_mmq, dst_bytes))
            .into_iter()
            .map(f64::from)
            .collect();
        let want = reference_fp64(q_ty, &w_host, &x, k, n, k, m, None);
        let nmse_new = energy_nmse(&got_new, &want);
        let nmse_mmq = energy_nmse(&got_mmq, &want);
        println!("{q_ty:?}: gemm_q NMSE={nmse_new:.3e}, vendored mmq NMSE={nmse_mmq:.3e}");
        assert!(
            nmse_new <= nmse_mmq * 1.15 + 1e-6,
            "{q_ty:?}: gemm_q NMSE {nmse_new:.3e} worse than vendored mmq {nmse_mmq:.3e}"
        );
    }
}

#[test]
#[ignore = "device throughput A/B benchmark"]
fn gemm_q_vs_mmq_throughput_ab() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) = open_ampere("gemm_q_vs_mmq_throughput_ab")
    else {
        return;
    };
    let mmq_fixup_bytes = ctx.mmq_fixup_bytes().expect("mmq fixup bytes");
    let mmq_fixup = testkit::upload_filled(&ctx, 0, mmq_fixup_bytes);

    let (k, n, m) = (4096usize, 4096usize, 256usize);
    let iters = 30usize;
    let x = make_activations(m, k, k, 0x7777_0001);
    let x_buf = testkit::upload_f32(&ctx, &x);
    let y_need = gemm_q_act_bytes(k, m).expect("act bytes");
    let y_buf = testkit::upload_filled(&ctx, 0, y_need);
    let dst_bytes = m * n * 4;
    let dst_buf = testkit::upload_filled(&ctx, 0, dst_bytes);

    for (q_ty, mmq_ty) in [
        (GemmQType::Q4K, QuantType::Q4K),
        (GemmQType::Q80, QuantType::Q80),
        (GemmQType::Q6K, QuantType::Q6K),
    ] {
        let w_host = make_weights(q_ty, n, k, 0x8888_0001 + q_ty.ggml() as u64);
        let w_buf = testkit::upload_bytes(&ctx, &w_host);
        let tensor = QuantTensor {
            name: "bench",
            ty: mmq_ty.gguf(),
            n_rows: n,
            k,
            source_len: w_host.len(),
        };
        let weight: NativeWeight = ctx
            .upload_native(tensor, CHUNK_LIMIT, &mut |offset, buf| {
                buf.copy_from_slice(&w_host[offset..offset + buf.len()]);
                Ok(())
            })
            .expect("upload_native");
        let mmq_need = dense_needs(mmq_ty, k, n, m, n, 0).expect("mmq needs");
        let mmq_y = testkit::upload_filled(&ctx, 0, mmq_need.y);

        for _ in 0..5 {
            ctx.gemm_q_quantize(
                &stream,
                GemmQQuantizeCall {
                    k,
                    row_stride: k,
                    m,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: y_buf.range(0, y_need).expect("y"),
                },
            )
            .expect("warmup q");
            ctx.gemm_q_dense(
                &stream,
                GemmQDenseCall {
                    ty: q_ty,
                    k,
                    n,
                    m,
                    ld: n,
                    col_off: 0,
                    w: w_buf.range(0, w_host.len()).expect("w"),
                    y: y_buf.range(0, y_need).expect("y"),
                    dst: dst_buf.range(0, dst_bytes).expect("dst"),
                    fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                    y_scale: None,
                },
            )
            .expect("warmup d");
        }
        stream.synchronize().expect("warmup sync");

        let t0 = Instant::now();
        for _ in 0..iters {
            ctx.gemm_q_quantize(
                &stream,
                GemmQQuantizeCall {
                    k,
                    row_stride: k,
                    m,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: y_buf.range(0, y_need).expect("y"),
                },
            )
            .expect("q");
            ctx.gemm_q_dense(
                &stream,
                GemmQDenseCall {
                    ty: q_ty,
                    k,
                    n,
                    m,
                    ld: n,
                    col_off: 0,
                    w: w_buf.range(0, w_host.len()).expect("w"),
                    y: y_buf.range(0, y_need).expect("y"),
                    dst: dst_buf.range(0, dst_bytes).expect("dst"),
                    fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                    y_scale: None,
                },
            )
            .expect("d");
        }
        stream.synchronize().expect("sync");
        let new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            ctx.mmq_dense_input(
                &stream,
                MmqDenseInputCall {
                    packing: MmqPacking::Vendor,
                    weight: &weight,
                    m,
                    row_stride: k,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: mmq_y.range(0, mmq_need.y).expect("mmq_y"),
                },
            )
            .expect("mmq q");
            ctx.mmq_dense(
                &stream,
                MmqDenseCall {
                    weight: &weight,
                    w_seg: None,
                    m,
                    q8_1: mmq_y.range(0, mmq_need.y).expect("mmq_y"),
                    dst: dst_buf.range(0, dst_bytes).expect("dst"),
                    ld: n,
                    col_off: 0,
                    fixup: mmq_fixup.range(0, mmq_fixup_bytes).expect("mmq_fixup"),
                },
            )
            .expect("mmq d");
        }
        stream.synchronize().expect("sync");
        let mmq_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "{q_ty:?} {n}x{k} m={m}: gemm_q={new_us:.1} us, mmq={mmq_us:.1} us, speedup={:.3}x",
            mmq_us / new_us
        );
    }
}
