//! Host rule/sizing tests and Ampere device accuracy/benchmark tests for
//! [`crate::kernels::cuda::prefill::gemm_q`].

use std::time::Instant;

use super::{
    GROUPED_COLS_MAX, GemmQBuildIdsCall, GemmQDenseCall, GemmQDenseNeeds, GemmQIdsShape,
    GemmQMmidCall, GemmQMmidNeeds, GemmQQuantizeCall, GemmQQuantizeGatherCall, GemmQType,
    IDS_BAD_ROW, IDS_ROUTER_FAULT, K_GRID, K_MAX, M_MAX, MAX_EXPERTS, MAX_TOP_K,
    check_build_ids_rules, check_dense_rules, check_mmid_rules, check_quantize_gather_rules,
    check_quantize_rules, gemm_q_act_bytes, gemm_q_dense_needs, gemm_q_fixup_bytes_for_sm,
    gemm_q_grouped_act_bytes, gemm_q_mmid_needs,
};
use crate::EngError;
use crate::kernels::cuda::native::prefill::gemm_q::{
    gemm_q_act_bytes_c, gemm_q_fixup_bytes_c, gemm_q_grouped_act_bytes_c,
};
use crate::kernels::cuda::prefill::mmq_dense::{MmqDenseCall, MmqDenseInputCall, dense_needs};
use crate::kernels::cuda::prefill::mmq_mmid::{
    IdsGuardCall, MmidIdsOut, MmidLaunchCall, MmidQuantCall, MmidShape, MmidWeight,
};
use crate::kernels::cuda::prefill::mmq_quant::MmqPacking;
use crate::kernels::cuda::prefill::mmq_size::{MmqType, ids_dst_ints, q8_1_bytes};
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

fn make_q50_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let blocks = n * (k / 32);
    let mut out = Vec::with_capacity(blocks * 22);
    for _ in 0..blocks {
        // Positive normal FP16 scale in ~[0.0625, 0.5] (bit patterns 0x2c00..=0x3800).
        let d_bits: u16 = 0x2c00 + (rng.below(0x0c01) as u16);
        out.extend_from_slice(&d_bits.to_le_bytes());
        for _ in 0..20 {
            out.push((rng.next_u64() & 0xff) as u8);
        }
    }
    out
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
        GemmQType::Q50 => make_q50_weights(n, k, seed),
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

#[allow(clippy::too_many_arguments)]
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
    let attrs = ctx.device_attributes().expect("device attributes");
    if attrs.compute_capability < (8, 0) {
        println!(
            "SKIPPED {test_name}: cc {}.{} < 8.0 (Ampere required)",
            attrs.compute_capability.0, attrs.compute_capability.1
        );
        return None;
    }
    let stream = ctx.stream().expect("stream");
    let fixup_bytes = ctx.gemm_q_fixup_bytes().expect("fixup bytes");
    let fixup = testkit::upload_filled(&ctx, POISON, fixup_bytes + CANARY);
    Some((ctx, stream, fixup, fixup_bytes, attrs.sm_count as usize))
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

// ============================================================================
// Grouped Routed-Expert (`mmid`) Host & Device Tests
// ============================================================================

#[test]
fn gemm_q_grouped_act_bytes_match_c_oracle() {
    for k in [256usize, 512, 2048, 4096, 32_768] {
        for total_cols in [1usize, 15, 16, 133, 4096, 16_384, GROUPED_COLS_MAX] {
            let rust_bytes = gemm_q_grouped_act_bytes(k, total_cols).expect("valid grouped act");
            let c_bytes = gemm_q_grouped_act_bytes_c(k as i32, total_cols as i32);
            assert_eq!(rust_bytes, c_bytes, "k={k}, total_cols={total_cols}");
            assert!(rust_bytes.is_multiple_of(16));
        }
    }
    for (k, tc) in [
        (0, 16),
        (384, 16),
        (33_024, 16),
        (256, 0),
        (256, GROUPED_COLS_MAX + 1),
    ] {
        assert!(gemm_q_grouped_act_bytes(k, tc).is_err());
        assert_eq!(gemm_q_grouped_act_bytes_c(k as i32, tc as i32), 0);
    }
}

#[test]
fn gemm_q_mmid_rules_and_needs_pin_every_guard() {
    let shape = GemmQIdsShape {
        n_experts: 64,
        m: 128,
        top_k: 8,
    };
    let bi = check_build_ids_rules(shape).expect("valid build_ids");
    assert_eq!((bi.n_experts, bi.m, bi.top_k), (64, 128, 8));
    assert!(
        format!(
            "{:?}",
            check_build_ids_rules(GemmQIdsShape {
                n_experts: 0,
                m: 8,
                top_k: 1
            })
            .unwrap_err()
        )
        .contains("gemm_q: n_experts")
    );
    assert!(
        format!(
            "{:?}",
            check_build_ids_rules(GemmQIdsShape {
                n_experts: MAX_EXPERTS + 1,
                m: 8,
                top_k: 1
            })
            .unwrap_err()
        )
        .contains("gemm_q: n_experts")
    );
    assert!(
        format!(
            "{:?}",
            check_build_ids_rules(GemmQIdsShape {
                n_experts: 8,
                m: 0,
                top_k: 1
            })
            .unwrap_err()
        )
        .contains("gemm_q: M")
    );
    assert!(
        format!(
            "{:?}",
            check_build_ids_rules(GemmQIdsShape {
                n_experts: 4,
                m: 8,
                top_k: 5
            })
            .unwrap_err()
        )
        .contains("gemm_q: top_k")
    );
    assert!(
        format!(
            "{:?}",
            check_build_ids_rules(GemmQIdsShape {
                n_experts: 64,
                m: 8,
                top_k: MAX_TOP_K + 1
            })
            .unwrap_err()
        )
        .contains("gemm_q: top_k")
    );

    let qi = check_quantize_gather_rules(1024, 1040, 256, 4, 64).expect("valid quantize_gather");
    assert_eq!(
        (qi.k, qi.row_stride, qi.total_cols, qi.x_div, qi.src_rows),
        (1024, 1040, 256, 4, 64)
    );
    assert!(
        format!(
            "{:?}",
            check_quantize_gather_rules(384, 512, 64, 1, 64).unwrap_err()
        )
        .contains("gemm_q: K")
    );
    assert!(
        format!(
            "{:?}",
            check_quantize_gather_rules(512, 514, 64, 1, 64).unwrap_err()
        )
        .contains("gemm_q: row_stride")
    );
    assert!(
        format!(
            "{:?}",
            check_quantize_gather_rules(512, 512, 0, 1, 1).unwrap_err()
        )
        .contains("gemm_q: total_cols")
    );
    assert!(
        format!(
            "{:?}",
            check_quantize_gather_rules(512, 512, 65, 4, 65).unwrap_err()
        )
        .contains("gemm_q: x_div")
    );
    assert!(
        format!(
            "{:?}",
            check_quantize_gather_rules(512, 512, 64, 4, 15).unwrap_err()
        )
        .contains("gemm_q: src_rows")
    );

    let stride = GemmQType::Q4K
        .weight_bytes(131, 512)
        .unwrap()
        .next_multiple_of(16);
    let mi = check_mmid_rules(GemmQType::Q4K, 512, 131, 16, stride, 64, 16, 140, 3, false)
        .expect("valid mmid");
    assert_eq!(
        (
            mi.ty,
            mi.k,
            mi.n,
            mi.n_experts,
            mi.total_cols,
            mi.m,
            mi.ld,
            mi.col_off
        ),
        (12, 512, 131, 16, 64, 16, 140, 3)
    );
    assert!(
        format!(
            "{:?}",
            check_mmid_rules(
                GemmQType::Q4K,
                512,
                131,
                16,
                stride - 16,
                64,
                16,
                140,
                3,
                false
            )
            .unwrap_err()
        )
        .contains("gemm_q: expert_stride")
    );
    assert!(
        format!(
            "{:?}",
            check_mmid_rules(
                GemmQType::Q4K,
                512,
                131,
                16,
                stride + 4,
                64,
                16,
                140,
                3,
                false
            )
            .unwrap_err()
        )
        .contains("gemm_q: expert_stride")
    );
    assert!(
        format!(
            "{:?}",
            check_mmid_rules(GemmQType::Q4K, 512, 131, 16, stride, 64, 16, 140, 3, true)
                .unwrap_err()
        )
        .contains("gemm_q: y_scale")
    );
    assert!(
        format!(
            "{:?}",
            check_mmid_rules(GemmQType::Q4K, 512, 131, 16, stride, 65, 16, 140, 3, false)
                .unwrap_err()
        )
        .contains("gemm_q: total_cols")
    );
    assert!(
        format!(
            "{:?}",
            check_mmid_rules(GemmQType::Q4K, 512, 131, 16, stride, 64, 16, 133, 3, false)
                .unwrap_err()
        )
        .contains("gemm_q: ld")
    );

    let need = gemm_q_mmid_needs(GemmQType::Q4K, 512, 131, 16, stride, 64, 140, 3).expect("needs");
    let one_e = GemmQType::Q4K.weight_bytes(131, 512).unwrap();
    assert_eq!(
        need,
        GemmQMmidNeeds {
            w: 15 * stride + one_e,
            y: gemm_q_grouped_act_bytes(512, 64).unwrap(),
            ids_dst: 64 * 4,
            expert_bounds: 17 * 4,
            dst: (63 * 140 + 3 + 131) * 4,
        }
    );
}

fn le_i32(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_i32s(ctx: &CudaContext, buf: &DeviceBuffer, count: usize) -> Vec<i32> {
    let bytes = testkit::read_bytes(ctx, buf, count * 4);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn host_guard_and_sort(
    shape: GemmQIdsShape,
    ids: &[i32],
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    let ne = shape.n_experts as i32;
    let mut guarded = Vec::with_capacity(ids.len());
    let mut bits = 0i32;
    for row in ids.chunks_exact(shape.top_k) {
        let flagged = row
            .iter()
            .enumerate()
            .any(|(s, &id)| !(0..ne).contains(&id) || row[..s].contains(&id));
        if !flagged {
            guarded.extend_from_slice(row);
        } else {
            bits |= if row.iter().all(|&id| id == -1) {
                IDS_ROUTER_FAULT
            } else {
                IDS_BAD_ROW
            };
            guarded.extend(0..shape.top_k as i32);
        }
    }
    let mut ids_dst = Vec::with_capacity(guarded.len());
    let mut bounds = Vec::with_capacity(shape.n_experts + 1);
    for e in 0..ne {
        bounds.push(ids_dst.len() as i32);
        for (slot, &id) in guarded.iter().enumerate() {
            if id == e {
                ids_dst.push(slot as i32);
            }
        }
    }
    bounds.push(ids_dst.len() as i32);
    let mut ids_src1 = vec![-1i32; guarded.len()];
    for (c, &slot) in ids_dst.iter().enumerate() {
        ids_src1[slot as usize] = c as i32;
    }
    (guarded, ids_src1, ids_dst, bounds, bits)
}

/// Generates skewed router rows with guaranteed 0-token experts, a 1-token expert,
/// and a hot expert that collects many tokens.
fn make_skewed_router_ids(shape: GemmQIdsShape, seed: u64) -> Vec<i32> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(shape.total_cols());
    let e = shape.n_experts;
    for t in 0..shape.m {
        let mut picks = Vec::with_capacity(shape.top_k);
        // Expert 0 stays empty when e >= top_k + 2; expert 1 gets exactly 1 token (t == 0);
        // expert 2 is hot (selected by ~80% of tokens when e >= top_k + 2).
        if e >= shape.top_k + 2 {
            if t == 0 {
                picks.push(1i32);
            }
            if t % 5 != 4 && picks.len() < shape.top_k {
                picks.push(2i32);
            }
            while picks.len() < shape.top_k {
                let cand = (2 + rng.below((e - 2) as u64) as usize) as i32;
                if !picks.contains(&cand) {
                    picks.push(cand);
                }
            }
        } else {
            for r in 0..shape.top_k {
                picks.push(((t + r) % e) as i32);
            }
        }
        out.extend(picks);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn reference_mmid_fp64(
    ty: GemmQType,
    w_stack: &[u8],
    expert_stride: usize,
    x: &[f32],
    row_stride: usize,
    x_div: usize,
    guarded_ids: &[i32],
    n: usize,
    k: usize,
    n_experts: usize,
    y_scale: Option<&[f32]>,
) -> Vec<f64> {
    let one_e = ty.weight_bytes(n, k).expect("expert bytes");
    let deq_experts: Vec<Vec<f32>> = (0..n_experts)
        .map(|e| {
            let off = e * expert_stride;
            dequantize(gguf_of(ty), &w_stack[off..off + one_e]).expect("deq expert")
        })
        .collect();
    let total_cols = guarded_ids.len();
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get().min(16));
    let per = total_cols.div_ceil(threads);
    let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let deq_experts = &deq_experts;
                scope.spawn(move || {
                    let lo = (t * per).min(total_cols);
                    let hi = ((t + 1) * per).min(total_cols);
                    let mut part = vec![0.0f64; (hi - lo) * n];
                    for slot in lo..hi {
                        let e = guarded_ids[slot] as usize;
                        let x_row =
                            &x[(slot / x_div) * row_stride..(slot / x_div) * row_stride + k];
                        let ys = y_scale.map_or(1.0f64, |s| f64::from(s[slot]));
                        let w_e = &deq_experts[e];
                        for i in 0..n {
                            let row = &w_e[i * k..(i + 1) * k];
                            let dot: f64 = row
                                .iter()
                                .zip(x_row)
                                .map(|(&wv, &xv)| f64::from(wv) * f64::from(xv))
                                .sum();
                            part[(slot - lo) * n + i] = dot * ys;
                        }
                    }
                    part
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("mmid ref thread"))
            .collect()
    });
    parts.into_iter().flatten().collect()
}

#[test]
fn gemm_q_build_ids_handles_skewed_and_faulted_router_rows() {
    let Some((ctx, stream, _fixup, _fixup_bytes, _nsm)) =
        open_ampere("gemm_q_build_ids_handles_skewed_and_faulted_router_rows")
    else {
        return;
    };
    let shape = GemmQIdsShape {
        n_experts: 32,
        m: 97,
        top_k: 4,
    };
    let mut raw_ids = make_skewed_router_ids(shape, 0xAAAA_0001);
    // Inject a router-fault row (all -1) and a bad row (duplicate expert + out-of-range).
    for s in 0..shape.top_k {
        raw_ids[5 * shape.top_k + s] = -1;
    }
    raw_ids[11 * shape.top_k] = 7;
    raw_ids[11 * shape.top_k + 1] = 7;
    raw_ids[17 * shape.top_k + 2] = 99;

    let (want_g, want_src1, want_dst, want_bounds, want_bits) =
        host_guard_and_sort(shape, &raw_ids);
    assert_eq!(want_bits, IDS_ROUTER_FAULT | IDS_BAD_ROW);

    let tc = shape.total_cols();
    let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
    let ids_g_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
    let ids_src1_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
    let ids_dst_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
    let bounds_buf = testkit::upload_filled(&ctx, 0xA5, (shape.n_experts + 1 + CANARY) * 4);
    let status_buf = testkit::upload_bytes(&ctx, &le_i32(&[0]));

    let built = ctx
        .gemm_q_build_ids(
            &stream,
            GemmQBuildIdsCall {
                shape,
                ids: ids_buf.range(0, tc * 4).expect("ids"),
                ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                expert_bounds: bounds_buf
                    .range(0, (shape.n_experts + 1) * 4)
                    .expect("bounds"),
                status: Some(status_buf.range(0, 4).expect("status")),
            },
        )
        .expect("gemm_q_build_ids");
    assert_eq!(built.shape(), shape);
    assert_eq!(built.ids_src1().bytes(), tc * 4);
    assert_eq!(built.ids_dst().bytes(), tc * 4);
    assert_eq!(built.expert_bounds().bytes(), (shape.n_experts + 1) * 4);
    stream.synchronize().expect("sync");

    assert_eq!(read_i32s(&ctx, &ids_buf, tc), raw_ids, "ids mutated");
    assert_eq!(read_i32s(&ctx, &ids_g_buf, tc), want_g, "ids_g mismatch");
    assert_eq!(
        read_i32s(&ctx, &ids_src1_buf, tc),
        want_src1,
        "ids_src1 mismatch"
    );
    assert_eq!(
        read_i32s(&ctx, &ids_dst_buf, tc),
        want_dst,
        "ids_dst mismatch"
    );
    assert_eq!(
        read_i32s(&ctx, &bounds_buf, shape.n_experts + 1),
        want_bounds,
        "expert_bounds mismatch"
    );
    assert_eq!(
        read_i32s(&ctx, &status_buf, 1)[0],
        want_bits,
        "status bits mismatch"
    );
    for (name, buf, len) in [
        ("ids_g", &ids_g_buf, tc * 4),
        ("ids_src1", &ids_src1_buf, tc * 4),
        ("ids_dst", &ids_dst_buf, tc * 4),
        ("bounds", &bounds_buf, (shape.n_experts + 1) * 4),
    ] {
        let tail = testkit::read_bytes(&ctx, buf, len + CANARY * 4).split_off(len);
        assert!(tail.iter().all(|&b| b == 0xA5), "{name} canary corrupted");
    }
}

#[test]
fn gemm_q_mmid_all_five_types_match_fp64_reference_and_canaries() {
    let Some((ctx, stream, _fixup, _fixup_bytes, _nsm)) =
        open_ampere("gemm_q_mmid_all_five_types_match_fp64_reference_and_canaries")
    else {
        return;
    };

    // Exercises BN=16 (gate/up x_div=top_k), BN=32 + multi-expert-per-lane find_grouped_tile
    // (n_experts=40 > 32, tc=800 in (16*40, 32*40]), BN=64 (down x_div=1, expert >64 cols),
    // and BN=128 (large chunk, expert >128 cols), all with skewed loads (0-col, 1-col,
    // and hot experts), odd n/col_off/ld, non-trivial row_stride, and NVFP4 y_scale.
    type MmidTestCase = (
        GemmQIdsShape,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
    );
    let configs: &[MmidTestCase] = &[
        (
            GemmQIdsShape {
                n_experts: 16,
                m: 23,
                top_k: 4,
            },
            512,
            528,
            131,
            4,
            138,
            3,
            true,
        ),
        (
            GemmQIdsShape {
                n_experts: 40,
                m: 100,
                top_k: 8,
            },
            512,
            512,
            131,
            8,
            136,
            4,
            false,
        ),
        (
            GemmQIdsShape {
                n_experts: 8,
                m: 133,
                top_k: 4,
            },
            512,
            528,
            133,
            1,
            142,
            5,
            false,
        ),
        (
            GemmQIdsShape {
                n_experts: 4,
                m: 259,
                top_k: 2,
            },
            512,
            512,
            261,
            2,
            264,
            0,
            true,
        ),
    ];

    for (ci, &(shape, k, row_stride, n, x_div, ld, col_off, use_yscale)) in
        configs.iter().enumerate()
    {
        let tc = shape.total_cols();
        let src_rows = tc / x_div;
        let raw_ids = make_skewed_router_ids(shape, 0xBBBB_0001 + ci as u64);
        let (guarded_ids, _, _, _, _) = host_guard_and_sort(shape, &raw_ids);

        let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
        let ids_g_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
        let ids_src1_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
        let ids_dst_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
        let bounds_buf = testkit::upload_filled(&ctx, 0xA5, (shape.n_experts + 1) * 4);

        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf
                        .range(0, (shape.n_experts + 1) * 4)
                        .expect("bounds"),
                    status: None,
                },
            )
            .expect("build_ids");

        let x = make_activations(src_rows, k, row_stride, 0xCCCC_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("grouped act bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);

        // One gather-quantize pass feeds all 5 expert weight types!
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div,
                src_rows,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("quantize_gather");

        let y_scale_host: Vec<f32> = (0..tc).map(|j| 0.3 + 0.01 * (j % 19) as f32).collect();
        let y_scale_buf = testkit::upload_f32(&ctx, &y_scale_host);

        for ty in GemmQType::ALL {
            let one_e = ty.weight_bytes(n, k).expect("one expert");
            let expert_stride = one_e.next_multiple_of(16) + 32;
            let mut w_stack = vec![0u8; (shape.n_experts - 1) * expert_stride + one_e];
            for e in 0..shape.n_experts {
                let w_e = make_weights(
                    ty,
                    n,
                    k,
                    0xDDDD_0001 + (ci as u64) * 1009 + (e as u64) * 17 + ty.ggml() as u64,
                );
                let off = e * expert_stride;
                w_stack[off..off + one_e].copy_from_slice(&w_e);
            }
            let w_buf = testkit::upload_bytes(&ctx, &w_stack);
            let dst_total = tc * ld * 4;
            let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
            let ys_opt = (ty == GemmQType::Nvfp4 && use_yscale)
                .then(|| y_scale_buf.range(0, tc * 4).expect("y_scale"));

            ctx.gemm_q_mmid(
                &stream,
                &built,
                GemmQMmidCall {
                    ty,
                    k,
                    n,
                    expert_stride,
                    ld,
                    col_off,
                    w: w_buf.range(0, w_stack.len()).expect("w"),
                    y: y_buf.range(0, y_need).expect("y"),
                    dst: dst_buf.range(0, dst_total).expect("dst"),
                    y_scale: ys_opt,
                },
            )
            .unwrap_or_else(|e| panic!("mmid {ty:?} case {ci} failed: {e:?}"));
            stream.synchronize().expect("sync");

            let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
            assert!(
                dst_bytes[dst_total..].iter().all(|&b| b == POISON),
                "mmid {ty:?} case {ci}: dst canary corrupted"
            );
            let y_tail = testkit::read_bytes(&ctx, &y_buf, y_need + CANARY).split_off(y_need);
            assert!(
                y_tail.iter().all(|&b| b == POISON),
                "mmid {ty:?} case {ci}: y canary corrupted"
            );

            let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
            let mut got = Vec::with_capacity(tc * n);
            for slot in 0..tc {
                for i in 0..ld {
                    let v = dst_f32[slot * ld + i];
                    if (col_off..col_off + n).contains(&i) {
                        assert!(
                            v.is_finite(),
                            "mmid {ty:?} case {ci}: non-finite dst[{slot}][{i}]={v}"
                        );
                        got.push(f64::from(v));
                    } else {
                        assert_eq!(
                            v.to_bits(),
                            0xffff_ffff,
                            "mmid {ty:?} case {ci}: wrote outside slice at dst[{slot}][{i}]"
                        );
                    }
                }
            }

            let want = reference_mmid_fp64(
                ty,
                &w_stack,
                expert_stride,
                &x,
                row_stride,
                x_div,
                &guarded_ids,
                n,
                k,
                shape.n_experts,
                (ty == GemmQType::Nvfp4 && use_yscale).then_some(y_scale_host.as_slice()),
            );
            let err = energy_nmse(&got, &want);
            assert!(err < 5e-4, "mmid {ty:?} case {ci}: NMSE {err:.3e} >= 5e-4");
        }
    }
}

#[test]
fn gemm_q_mmid_matches_or_beats_vendored_mmq_mmid_accuracy() {
    let Some((ctx, stream, _fixup, _fixup_bytes, _nsm)) =
        open_ampere("gemm_q_mmid_matches_or_beats_vendored_mmq_mmid_accuracy")
    else {
        return;
    };
    let mmq_fixup_bytes = ctx.mmq_fixup_bytes().expect("mmq fixup bytes");
    let mmq_fixup = testkit::upload_filled(&ctx, 0, mmq_fixup_bytes);

    let shape = GemmQIdsShape {
        n_experts: 16,
        m: 64,
        top_k: 4,
    };
    let mmq_shape = MmidShape {
        n_experts: shape.n_experts,
        m: shape.m,
        top_k: shape.top_k,
    };
    let (k, n) = (512usize, 256usize);
    let tc = shape.total_cols();
    let raw_ids = make_skewed_router_ids(shape, 0xEEEE_0001);
    let (guarded_ids, _, _, _, _) = host_guard_and_sort(shape, &raw_ids);
    let x = make_activations(shape.m, k, k, 0xEEEE_0002);
    let x_buf = testkit::upload_f32(&ctx, &x);

    // Build in-house ids
    let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
    let ids_g = testkit::upload_filled(&ctx, 0, tc * 4);
    let ids_src1 = testkit::upload_filled(&ctx, 0, tc * 4);
    let ids_dst = testkit::upload_filled(&ctx, 0, tc * 4);
    let bounds = testkit::upload_filled(&ctx, 0, (shape.n_experts + 1) * 4);
    let built = ctx
        .gemm_q_build_ids(
            &stream,
            GemmQBuildIdsCall {
                shape,
                ids: ids_buf.range(0, tc * 4).expect("ids"),
                ids_g: ids_g.range(0, tc * 4).expect("ids_g"),
                ids_src1: ids_src1.range(0, tc * 4).expect("ids_src1"),
                ids_dst: ids_dst.range(0, tc * 4).expect("ids_dst"),
                expert_bounds: bounds.range(0, (shape.n_experts + 1) * 4).expect("bounds"),
                status: None,
            },
        )
        .expect("gemm_q_build_ids");

    // Build vendored mmq_mmid ids and assert bit-identical permutation & bounds
    let mmq_ids_g = testkit::upload_filled(&ctx, 0, tc * 4);
    let mmq_ids_src1 = testkit::upload_filled(&ctx, 0, tc * 4);
    let mmq_ids_dst_len = ids_dst_ints(tc, shape.m).expect("ids_dst_ints");
    let mmq_ids_dst = testkit::upload_filled(&ctx, 0, mmq_ids_dst_len * 4);
    let mmq_bounds = testkit::upload_filled(&ctx, 0, (shape.n_experts + 1) * 4);
    let mmq_built = ctx
        .mmq_build_ids(
            &stream,
            IdsGuardCall {
                shape: mmq_shape,
                ids: ids_buf.range(0, tc * 4).expect("ids"),
                ids_g: mmq_ids_g.range(0, tc * 4).expect("mmq_ids_g"),
                status: None,
            },
            MmidIdsOut {
                ids_src1: mmq_ids_src1.range(0, tc * 4).expect("mmq_src1"),
                ids_dst: mmq_ids_dst.range(0, mmq_ids_dst_len * 4).expect("mmq_dst"),
                expert_bounds: mmq_bounds
                    .range(0, (shape.n_experts + 1) * 4)
                    .expect("mmq_bounds"),
            },
        )
        .expect("mmq_build_ids");
    stream.synchronize().expect("sync ids");
    assert_eq!(
        read_i32s(&ctx, &ids_dst, tc),
        read_i32s(&ctx, &mmq_ids_dst, tc)
    );
    assert_eq!(
        read_i32s(&ctx, &ids_src1, tc),
        read_i32s(&ctx, &mmq_ids_src1, tc)
    );
    assert_eq!(
        read_i32s(&ctx, &bounds, shape.n_experts + 1),
        read_i32s(&ctx, &mmq_bounds, shape.n_experts + 1)
    );

    let y_need = gemm_q_grouped_act_bytes(k, tc).expect("y_need");
    let y_new = testkit::upload_filled(&ctx, 0, y_need);
    ctx.gemm_q_quantize_gather(
        &stream,
        &built,
        GemmQQuantizeGatherCall {
            k,
            row_stride: k,
            x_div: shape.top_k,
            src_rows: shape.m,
            x: x_buf.range(0, x_buf.bytes()).expect("x"),
            y: y_new.range(0, y_need).expect("y_new"),
        },
    )
    .expect("gemm_q_quantize_gather");

    let mmq_y_need = q8_1_bytes(k, tc).expect("mmq_y_need");
    let dst_bytes = tc * n * 4;

    for (q_ty, mmq_ty) in [
        (GemmQType::Q4K, MmqType::Q4K),
        (GemmQType::Q80, MmqType::Q80),
        (GemmQType::Q6K, MmqType::Q6K),
    ] {
        let one_e = q_ty.weight_bytes(n, k).expect("one_e");
        let expert_stride = one_e.next_multiple_of(16);
        let mut w_stack = vec![0u8; shape.n_experts * expert_stride];
        for e in 0..shape.n_experts {
            let w_e = make_weights(
                q_ty,
                n,
                k,
                0xFFFF_0001 + (e as u64) * 31 + q_ty.ggml() as u64,
            );
            w_stack[e * expert_stride..e * expert_stride + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_new = testkit::upload_filled(&ctx, POISON, dst_bytes);
        ctx.gemm_q_mmid(
            &stream,
            &built,
            GemmQMmidCall {
                ty: q_ty,
                k,
                n,
                expert_stride,
                ld: n,
                col_off: 0,
                w: w_buf.range(0, w_stack.len()).expect("w"),
                y: y_new.range(0, y_need).expect("y_new"),
                dst: dst_new.range(0, dst_bytes).expect("dst_new"),
                y_scale: None,
            },
        )
        .expect("gemm_q_mmid");

        let mmq_y = testkit::upload_filled(&ctx, 0, mmq_y_need);
        let dst_mmq = testkit::upload_filled(&ctx, POISON, dst_bytes);
        ctx.mmq_quantize_scatter_ids(
            &stream,
            &mmq_built,
            MmidQuantCall {
                packing: MmqPacking::Vendor,
                ty: mmq_ty,
                k,
                row_stride: k,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: mmq_y.range(0, mmq_y_need).expect("mmq_y"),
            },
        )
        .expect("mmq_quantize_scatter_ids");
        ctx.mmq_mmid_launch(
            &stream,
            MmidLaunchCall {
                shape: mmq_shape,
                weight: MmidWeight {
                    base: w_buf.range(0, w_stack.len()).expect("w"),
                    ty: mmq_ty,
                    k,
                    n,
                    stride_bytes: expert_stride,
                },
                ids: &mmq_built,
                y: mmq_y.range(0, mmq_y_need).expect("mmq_y"),
                dst: dst_mmq.range(0, dst_bytes).expect("dst_mmq"),
                ld: n,
                fixup: mmq_fixup.range(0, mmq_fixup_bytes).expect("mmq_fixup"),
            },
        )
        .expect("mmq_mmid_launch");
        stream.synchronize().expect("sync");

        let got_new: Vec<f64> = testkit::floats(&testkit::read_bytes(&ctx, &dst_new, dst_bytes))
            .into_iter()
            .map(f64::from)
            .collect();
        let got_mmq: Vec<f64> = testkit::floats(&testkit::read_bytes(&ctx, &dst_mmq, dst_bytes))
            .into_iter()
            .map(f64::from)
            .collect();
        let want = reference_mmid_fp64(
            q_ty,
            &w_stack,
            expert_stride,
            &x,
            k,
            shape.top_k,
            &guarded_ids,
            n,
            k,
            shape.n_experts,
            None,
        );
        let nmse_new = energy_nmse(&got_new, &want);
        let nmse_mmq = energy_nmse(&got_mmq, &want);
        println!("mmid {q_ty:?}: gemm_q NMSE={nmse_new:.3e}, vendored mmq NMSE={nmse_mmq:.3e}");
        assert!(
            nmse_new <= nmse_mmq * 1.15 + 1e-6,
            "mmid {q_ty:?}: gemm_q NMSE {nmse_new:.3e} worse than vendored mmq {nmse_mmq:.3e}"
        );
    }
}

#[test]
#[ignore = "device throughput A/B benchmark"]
fn gemm_q_mmid_vs_mmq_mmid_throughput_ab() {
    let Some((ctx, stream, _fixup, _fixup_bytes, _nsm)) =
        open_ampere("gemm_q_mmid_vs_mmq_mmid_throughput_ab")
    else {
        return;
    };
    let mmq_fixup_bytes = ctx.mmq_fixup_bytes().expect("mmq fixup bytes");
    let mmq_fixup = testkit::upload_filled(&ctx, 0, mmq_fixup_bytes);

    let shape = GemmQIdsShape {
        n_experts: 64,
        m: 256,
        top_k: 8,
    };
    let mmq_shape = MmidShape {
        n_experts: shape.n_experts,
        m: shape.m,
        top_k: shape.top_k,
    };
    let (k, n, iters) = (2048usize, 2048usize, 20usize);
    let tc = shape.total_cols();
    let raw_ids = make_skewed_router_ids(shape, 0x1234_5678);
    let x = make_activations(shape.m, k, k, 0x8765_4321);
    let x_buf = testkit::upload_f32(&ctx, &x);

    let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
    let ids_g = testkit::upload_filled(&ctx, 0, tc * 4);
    let ids_src1 = testkit::upload_filled(&ctx, 0, tc * 4);
    let ids_dst = testkit::upload_filled(&ctx, 0, tc * 4);
    let bounds = testkit::upload_filled(&ctx, 0, (shape.n_experts + 1) * 4);
    let built = ctx
        .gemm_q_build_ids(
            &stream,
            GemmQBuildIdsCall {
                shape,
                ids: ids_buf.range(0, tc * 4).expect("ids"),
                ids_g: ids_g.range(0, tc * 4).expect("ids_g"),
                ids_src1: ids_src1.range(0, tc * 4).expect("ids_src1"),
                ids_dst: ids_dst.range(0, tc * 4).expect("ids_dst"),
                expert_bounds: bounds.range(0, (shape.n_experts + 1) * 4).expect("bounds"),
                status: None,
            },
        )
        .expect("gemm_q_build_ids");

    let mmq_ids_g = testkit::upload_filled(&ctx, 0, tc * 4);
    let mmq_ids_src1 = testkit::upload_filled(&ctx, 0, tc * 4);
    let mmq_ids_dst_len = ids_dst_ints(tc, shape.m).expect("ids_dst_ints");
    let mmq_ids_dst = testkit::upload_filled(&ctx, 0, mmq_ids_dst_len * 4);
    let mmq_bounds = testkit::upload_filled(&ctx, 0, (shape.n_experts + 1) * 4);
    let mmq_built = ctx
        .mmq_build_ids(
            &stream,
            IdsGuardCall {
                shape: mmq_shape,
                ids: ids_buf.range(0, tc * 4).expect("ids"),
                ids_g: mmq_ids_g.range(0, tc * 4).expect("mmq_ids_g"),
                status: None,
            },
            MmidIdsOut {
                ids_src1: mmq_ids_src1.range(0, tc * 4).expect("mmq_src1"),
                ids_dst: mmq_ids_dst.range(0, mmq_ids_dst_len * 4).expect("mmq_dst"),
                expert_bounds: mmq_bounds
                    .range(0, (shape.n_experts + 1) * 4)
                    .expect("mmq_bounds"),
            },
        )
        .expect("mmq_build_ids");

    let y_need = gemm_q_grouped_act_bytes(k, tc).expect("y_need");
    let y_new = testkit::upload_filled(&ctx, 0, y_need);
    let mmq_y_need = q8_1_bytes(k, tc).expect("mmq_y_need");
    let mmq_y = testkit::upload_filled(&ctx, 0, mmq_y_need);
    let dst_bytes = tc * n * 4;
    let dst_buf = testkit::upload_filled(&ctx, 0, dst_bytes);

    for (q_ty, mmq_ty) in [
        (GemmQType::Q4K, MmqType::Q4K),
        (GemmQType::Q80, MmqType::Q80),
        (GemmQType::Q6K, MmqType::Q6K),
    ] {
        let one_e = q_ty.weight_bytes(n, k).expect("one_e");
        let expert_stride = one_e.next_multiple_of(16);
        let w_one = make_weights(q_ty, n, k, 0x9999_0001 + q_ty.ggml() as u64);
        let mut w_stack = vec![0u8; shape.n_experts * expert_stride];
        for e in 0..shape.n_experts {
            w_stack[e * expert_stride..e * expert_stride + one_e].copy_from_slice(&w_one);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);

        for _ in 0..3 {
            ctx.gemm_q_quantize_gather(
                &stream,
                &built,
                GemmQQuantizeGatherCall {
                    k,
                    row_stride: k,
                    x_div: shape.top_k,
                    src_rows: shape.m,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: y_new.range(0, y_need).expect("y_new"),
                },
            )
            .expect("warmup q");
            ctx.gemm_q_mmid(
                &stream,
                &built,
                GemmQMmidCall {
                    ty: q_ty,
                    k,
                    n,
                    expert_stride,
                    ld: n,
                    col_off: 0,
                    w: w_buf.range(0, w_stack.len()).expect("w"),
                    y: y_new.range(0, y_need).expect("y_new"),
                    dst: dst_buf.range(0, dst_bytes).expect("dst"),
                    y_scale: None,
                },
            )
            .expect("warmup d");
        }
        stream.synchronize().expect("warmup sync");

        let t0 = Instant::now();
        for _ in 0..iters {
            ctx.gemm_q_quantize_gather(
                &stream,
                &built,
                GemmQQuantizeGatherCall {
                    k,
                    row_stride: k,
                    x_div: shape.top_k,
                    src_rows: shape.m,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: y_new.range(0, y_need).expect("y_new"),
                },
            )
            .expect("q");
            ctx.gemm_q_mmid(
                &stream,
                &built,
                GemmQMmidCall {
                    ty: q_ty,
                    k,
                    n,
                    expert_stride,
                    ld: n,
                    col_off: 0,
                    w: w_buf.range(0, w_stack.len()).expect("w"),
                    y: y_new.range(0, y_need).expect("y_new"),
                    dst: dst_buf.range(0, dst_bytes).expect("dst"),
                    y_scale: None,
                },
            )
            .expect("d");
        }
        stream.synchronize().expect("sync");
        let new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            ctx.mmq_quantize_scatter_ids(
                &stream,
                &mmq_built,
                MmidQuantCall {
                    packing: MmqPacking::Vendor,
                    ty: mmq_ty,
                    k,
                    row_stride: k,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: mmq_y.range(0, mmq_y_need).expect("mmq_y"),
                },
            )
            .expect("mmq q");
            ctx.mmq_mmid_launch(
                &stream,
                MmidLaunchCall {
                    shape: mmq_shape,
                    weight: MmidWeight {
                        base: w_buf.range(0, w_stack.len()).expect("w"),
                        ty: mmq_ty,
                        k,
                        n,
                        stride_bytes: expert_stride,
                    },
                    ids: &mmq_built,
                    y: mmq_y.range(0, mmq_y_need).expect("mmq_y"),
                    dst: dst_buf.range(0, dst_bytes).expect("dst"),
                    ld: n,
                    fixup: mmq_fixup.range(0, mmq_fixup_bytes).expect("mmq_fixup"),
                },
            )
            .expect("mmq d");
        }
        stream.synchronize().expect("sync");
        let mmq_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "mmid {q_ty:?} E={} k={} n={} m={} top_k={}: gemm_q={new_us:.1} us, mmq={mmq_us:.1} us, speedup={:.3}x",
            shape.n_experts,
            k,
            n,
            shape.m,
            shape.top_k,
            mmq_us / new_us
        );
    }
}
