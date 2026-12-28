//! Host rule/sizing tests and Ampere device accuracy/benchmark tests for
//! [`crate::kernels::cuda::prefill::gemm_q`].

use super::{
    GROUPED_COLS_MAX, GemmQBuildIdsCall, GemmQDenseCall, GemmQDenseNeeds, GemmQIdsShape,
    GemmQMmidCall, GemmQMmidNeeds, GemmQQuantizeCall, GemmQQuantizeGatherCall, GemmQType,
    GemmQZeroInactiveCall, IDS_BAD_ROW, IDS_ROUTER_FAULT, K_ACT_GRID, K_MAX, M_MAX, MAX_EXPERTS,
    MAX_TOP_K, check_build_ids_rules, check_dense_rules, check_mmid_rules,
    check_quantize_gather_rules, check_quantize_rules, gemm_q_act_bytes, gemm_q_dense_needs,
    gemm_q_fixup_bytes_for_sm, gemm_q_grouped_act_bytes, gemm_q_mmid_needs,
};
use crate::EngError;
use crate::kernels::cuda::native::prefill::gemm_q::{
    gemm_q_act_bytes_c, gemm_q_fixup_bytes_c, gemm_q_grouped_act_bytes_c,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::testkit::Rng;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, testkit};
use crate::weights::{GgufType, dequantize};

pub(super) mod projection;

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
    assert_eq!(GemmQType::of(QuantType::Q5K), Some(GemmQType::Q5K));
    assert_eq!(GemmQType::of(QuantType::Q6K), Some(GemmQType::Q6K));
    assert_eq!(GemmQType::of(QuantType::Iq2Xxs), None);
    assert_eq!(GemmQType::of(QuantType::Iq3S), None);
    assert_eq!(GemmQType::of(QuantType::Iq4Xs), None);
    assert_eq!(GemmQType::of(QuantType::Iq4Nl), None);
    assert_eq!(GemmQType::of(QuantType::Q20), None);
    assert_eq!(GemmQType::of(QuantType::Iq1S), None);
    assert_eq!(GemmQType::of(QuantType::Iq1M), None);
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq2Xxs),
        Some(GemmQType::Iq2Xxs)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq2Xs),
        Some(GemmQType::Iq2Xs)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq3Xxs),
        Some(GemmQType::Iq3Xxs)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq1S),
        Some(GemmQType::Iq1S)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq4Nl),
        Some(GemmQType::Iq4Nl)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq3S),
        Some(GemmQType::Iq3S)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq2S),
        Some(GemmQType::Iq2S)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq4Xs),
        Some(GemmQType::Iq4Xs)
    );
    assert_eq!(
        GemmQType::of_codebook(QuantType::Iq1M),
        Some(GemmQType::Iq1M)
    );
    assert_eq!(GemmQType::of_codebook(QuantType::Q20), Some(GemmQType::Q20));
    assert_eq!(GemmQType::of_codebook(QuantType::Q40), Some(GemmQType::Q40));
    assert_eq!(GemmQType::of_codebook(QuantType::Q3K), Some(GemmQType::Q3K));
    assert_eq!(GemmQType::of(QuantType::Q2K), None);
    assert_eq!(GemmQType::of_codebook(QuantType::Q2K), None);
    assert_eq!(GemmQType::of_prefill(QuantType::Q2K), None);
    assert_eq!(GemmQType::ALL.len(), 20);
    assert_eq!(GemmQType::of_codebook(QuantType::Q4K), None);
    assert_eq!(GemmQType::of_codebook(QuantType::Q5K), None);
    assert_eq!(GemmQType::of(QuantType::Q40), None);
}

#[test]
fn gemm_q_act_and_fixup_bytes_match_c_oracle() {
    for k in [
        64usize, 128, 192, 256, 384, 512, 576, 1088, 1152, 2048, 4096, 32_768,
    ] {
        for m in [1usize, 15, 16, 17, 64, 133, 512, 4096] {
            let rust_bytes = gemm_q_act_bytes(k, m).expect("valid act_bytes");
            let c_bytes = gemm_q_act_bytes_c(k as i32, m as i32);
            assert_eq!(rust_bytes, c_bytes, "act_bytes mismatch for k={k}, m={m}");
            assert!(rust_bytes.is_multiple_of(16));
        }
    }
    for (k, m) in [
        (0, 16),
        (32, 16),
        (96, 16),
        (32_832, 16),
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
    let ok128 = check_quantize_rules(1152, 1152, 16).expect("valid k=1152 quantize");
    assert_eq!((ok128.k, ok128.row_stride, ok128.m), (1152, 1152, 16));
    let ok64 = check_quantize_rules(1088, 1088, 16).expect("valid k=1088 quantize");
    assert_eq!((ok64.k, ok64.row_stride, ok64.m), (1088, 1088, 16));

    for k in [0usize, 32, 96, K_MAX + K_ACT_GRID] {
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
        (GemmQType::Q5K, 13),
        (GemmQType::Q6K, 14),
        (GemmQType::Nvfp4, 40),
        (GemmQType::Iq2Xxs, 16),
        (GemmQType::Iq2Xs, 17),
        (GemmQType::Iq3Xxs, 18),
        (GemmQType::Iq1S, 19),
        (GemmQType::Iq4Nl, 20),
        (GemmQType::Iq3S, 21),
        (GemmQType::Iq2S, 22),
        (GemmQType::Iq4Xs, 23),
        (GemmQType::Iq1M, 29),
        (GemmQType::Q20, 42),
        (GemmQType::Mxfp4, 39),
        (GemmQType::Q40, 2),
        (GemmQType::Q2K, 10),
        (GemmQType::Q3K, 11),
    ] {
        let ints = check_dense_rules(ty, 4096, 131, 67, 200, 13, ty == GemmQType::Nvfp4)
            .expect("valid dense");
        assert_eq!(
            (ints.ty, ints.k, ints.n, ints.m, ints.ld, ints.col_off),
            (ggml, 4096, 131, 67, 200, 13)
        );
    }
    // NVFP4 stays on K=128 grid; Q4_0/IQ4_NL/Q2_0/MXFP4 moved to K=64 grid in f84b0a3996.
    let ty = GemmQType::Nvfp4;
    assert!(check_dense_rules(ty, 1152, 64, 16, 64, 0, true).is_ok());
    assert!(d_refusal(check_dense_rules(ty, 192, 64, 16, 64, 0, true)).contains("gemm_q: K"));
    for ty in [
        GemmQType::Q80,
        GemmQType::Q50,
        GemmQType::Q40,
        GemmQType::Iq4Nl,
        GemmQType::Q20,
        GemmQType::Mxfp4,
    ] {
        assert!(check_dense_rules(ty, 64, 64, 16, 64, 0, false).is_ok());
        assert!(check_dense_rules(ty, 192, 64, 16, 64, 0, false).is_ok());
        assert!(check_dense_rules(ty, 576, 64, 16, 64, 0, false).is_ok());
        assert!(check_dense_rules(ty, 1088, 64, 16, 64, 0, false).is_ok());
        assert!(check_dense_rules(ty, 1152, 64, 16, 64, 0, false).is_ok());
        assert!(d_refusal(check_dense_rules(ty, 96, 64, 16, 64, 0, false)).contains("gemm_q: K"));
    }
    assert!(
        d_refusal(check_dense_rules(
            GemmQType::Iq3S,
            1152,
            64,
            16,
            64,
            0,
            false
        ))
        .contains("gemm_q: K")
    );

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
    for ty in GemmQType::ALL
        .into_iter()
        .filter(|&ty| ty != GemmQType::Nvfp4)
    {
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
        GemmQType::Q5K => GgufType::Q5K,
        GemmQType::Q6K => GgufType::Q6K,
        GemmQType::Nvfp4 => GgufType::Nvfp4,
        GemmQType::Iq2Xxs => GgufType::Iq2Xxs,
        GemmQType::Iq2Xs => GgufType::Iq2Xs,
        GemmQType::Iq3Xxs => GgufType::Iq3Xxs,
        GemmQType::Iq1S => GgufType::Iq1S,
        GemmQType::Iq4Nl => GgufType::Iq4Nl,
        GemmQType::Iq3S => GgufType::Iq3S,
        GemmQType::Iq2S => GgufType::Iq2S,
        GemmQType::Iq4Xs => GgufType::Iq4Xs,
        GemmQType::Iq1M => GgufType::Iq1M,
        GemmQType::Q20 => GgufType::Q20,
        GemmQType::Mxfp4 => GgufType::Mxfp4,
        GemmQType::Q40 => GgufType::Q40,
        GemmQType::Q2K => GgufType::Q2K,
        GemmQType::Q3K => GgufType::Q3K,
    }
}

fn make_codebook_weights(ty: GemmQType, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let blocks = n * (k / ty.block_values());
    let bbytes = ty.block_bytes();
    let mut out = Vec::with_capacity(blocks * bbytes);
    for _ in 0..blocks {
        // Positive normal FP16 super-block scale in ~[0.0156, 0.125] (0x2400..=0x3000).
        let d_bits: u16 = 0x2400 + (rng.below(0x0c01) as u16);
        if ty == GemmQType::Mxfp4 {
            // UE8M0 power-of-two scale byte at offset 0 (bias 127 vs f16 bias 15).
            let exp = ((d_bits >> 10) & 0x1f) as i32;
            out.push((exp + 112).clamp(1, 254) as u8);
            for _ in 1..bbytes {
                out.push((rng.next_u64() & 0xff) as u8);
            }
        } else if ty == GemmQType::Q2K {
            // Q2_K stores 16 scale/min bytes + 64 2-bit code bytes, then f16 d (+80) and dmin (+82).
            let dmin_bits: u16 = 0x2400 + (rng.below(0x0c01) as u16);
            for _ in 0..80 {
                out.push((rng.next_u64() & 0xff) as u8);
            }
            out.extend_from_slice(&d_bits.to_le_bytes());
            out.extend_from_slice(&dmin_bits.to_le_bytes());
        } else if ty == GemmQType::Q3K {
            // Q3_K puts its f16 d scale at the tail (bytes 108..110).
            for _ in 0..(bbytes - 2) {
                out.push((rng.next_u64() & 0xff) as u8);
            }
            out.extend_from_slice(&d_bits.to_le_bytes());
        } else if ty == GemmQType::Iq1M {
            // IQ1_M packs f16 d across the top nibbles of the 4 u16 scale words at bytes 48..56.
            for _ in 0..48 {
                out.push((rng.next_u64() & 0xff) as u8);
            }
            for s in 0..4u16 {
                let nib = (d_bits >> (4 * s)) & 0x0f;
                let lo = (rng.next_u64() & 0x0fff) as u16;
                let word = lo | (nib << 12);
                out.extend_from_slice(&word.to_le_bytes());
            }
        } else {
            out.extend_from_slice(&d_bits.to_le_bytes());
            for _ in 2..bbytes {
                out.push((rng.next_u64() & 0xff) as u8);
            }
        }
    }
    out
}

fn make_q80_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let blocks = n * (k / 32);
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        // Positive normal FP16 scale in ~[0.0156, 0.125] (bit patterns 0x2400..=0x3000).
        let d_bits: u16 = 0x2400 + (rng.below(0x0c01) as u16);
        out.extend_from_slice(&d_bits.to_le_bytes());
        for _ in 0..32 {
            out.push((rng.next_u64() & 0xff) as u8);
        }
    }
    out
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
        GemmQType::Q80 => make_q80_weights(n, k, seed),
        GemmQType::Q50 => make_q50_weights(n, k, seed),
        GemmQType::Q5K => make_q5k_edge_weights(n, k, seed),
        GemmQType::Nvfp4 => make_nvfp4_weights(n, k, seed),
        GemmQType::Iq2Xxs
        | GemmQType::Iq2Xs
        | GemmQType::Iq3Xxs
        | GemmQType::Iq1S
        | GemmQType::Iq4Nl
        | GemmQType::Iq3S
        | GemmQType::Iq2S
        | GemmQType::Iq4Xs
        | GemmQType::Iq1M
        | GemmQType::Q20
        | GemmQType::Mxfp4
        | GemmQType::Q40
        | GemmQType::Q2K
        | GemmQType::Q3K => make_codebook_weights(ty, n, k, seed),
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

        #[cfg(feature = "cuda-arms-qualification")]
        let cases: Vec<(GemmQType, Option<i32>)> = {
            let widths = [1, nsm.div_ceil(2) as i32];
            GemmQType::ALL
                .into_iter()
                .map(|ty| (ty, None))
                .chain(widths.into_iter().map(|sms| (GemmQType::Q4K, Some(sms))))
                .collect()
        };
        #[cfg(not(feature = "cuda-arms-qualification"))]
        let cases: Vec<(GemmQType, Option<i32>)> =
            GemmQType::ALL.into_iter().map(|ty| (ty, None)).collect();
        for (ty, _partition) in cases {
            #[cfg(feature = "cuda-arms-qualification")]
            ctx.q4k_partition_sms.set(_partition);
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
        #[cfg(feature = "cuda-arms-qualification")]
        ctx.q4k_partition_sms.set(None);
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

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct DenseDigest {
    ty: GemmQType,
    k: usize,
    n: usize,
    m: usize,
    hash: u64,
}

fn compute_single_tile_evict_first_digests() -> Option<Vec<DenseDigest>> {
    let (ctx, stream, fixup, fixup_bytes, nsm) =
        open_ampere("gemm_q_dense_weight_evict_first_matches_rollback_bitwise")?;

    // Cover Split-K + odd tail (k >= 1024), DP, and guaranteed Stream-K across
    // all single-N-tile paths: m <= 16, 32, 64 (BN <= 64) and 65 <= m <= 128 (128x128).
    let sk_n64 = (2 * nsm + 1) * 64 - 3;
    let dp_n128 = nsm * 128;
    let sk_n128 = (nsm + 1) * 128 - 3;
    let shapes: [(usize, usize, usize); 7] = [
        (2304, 131, 16),
        (1024, 256, 32),
        (512, 4096, 64),
        (1024, sk_n64, 16),
        (1024, sk_n64, 64),
        (2560, dp_n128, 128),
        (2560, sk_n128, 128),
    ];
    let types = [GemmQType::Q4K, GemmQType::Q50, GemmQType::Q80];
    Some(dense_digests(
        ctx,
        stream,
        fixup,
        fixup_bytes,
        &shapes,
        &types,
    ))
}

fn dense_digests(
    ctx: CudaContext,
    stream: DeviceStream,
    fixup: DeviceBuffer,
    fixup_bytes: usize,
    shapes: &[(usize, usize, usize)],
    types: &[GemmQType],
) -> Vec<DenseDigest> {
    let mut digests = Vec::with_capacity(shapes.len() * types.len());

    for (si, &(k, n, m)) in shapes.iter().enumerate() {
        let x = make_activations(m, k, k, 0xEFEF_0001 + si as u64 * 97);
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

        let dst_bytes = m * n * 4;
        for &ty in types {
            let w_host = make_weights(ty, n, k, 0xBEEF_1001 + si as u64 * 31 + ty.ggml() as u64);
            let w_buf = testkit::upload_bytes(&ctx, &w_host);
            let dst_buf = testkit::upload_filled(&ctx, POISON, dst_bytes);
            ctx.gemm_q_dense(
                &stream,
                GemmQDenseCall {
                    ty,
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
            .unwrap_or_else(|e| panic!("{ty:?} k={k} n={n} m={m}: {e:?}"));
            stream.synchronize().expect("sync");
            let raw = testkit::read_bytes(&ctx, &dst_buf, dst_bytes);
            let (chunks, rem) = raw.as_chunks::<4>();
            assert!(rem.is_empty(), "gemm_q dst buffer must be 4-byte aligned");
            let out_f32: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
            crate::test_parity::assert_all_finite(
                &format!("gemm_q_dense {ty:?} k={k} n={n} m={m}"),
                &out_f32,
            );
            digests.push(DenseDigest {
                ty,
                k,
                n,
                m,
                hash: fnv1a_64(&raw),
            });
        }
    }
    #[cfg(feature = "cuda-arms-qualification")]
    if crate::kernels::cuda::native::prefill::gemm_q::full_k_requested() {
        let scratch = testkit::read_bytes(&ctx, &fixup, fixup_bytes + CANARY);
        assert!(scratch.iter().all(|&b| b == POISON), "full K touched fixup");
    }
    digests
}

#[cfg(feature = "cuda-arms-qualification")]
#[test]
#[ignore = "requires an Ampere or newer GPU; compare in separate processes on both cards"]
fn gemm_q_dense_fixed_shapes() {
    const NAME: &str = "gemm_q_dense_fixed_shapes";
    let (ctx, stream, fixup, bytes, _) = open_ampere(NAME).expect("Ampere GPU");
    // Unlike the occupancy sweep, keep both geometry and seeds independent of SM count.
    // The last shape covers a K/V projection at a full prefill chunk.
    let shapes = [(2048, 1792, 9), (2048, 2048, 63), (4096, 1024, 1024)];
    let types = [GemmQType::Q4K, GemmQType::Q6K, GemmQType::Q40];
    for d in dense_digests(ctx, stream, fixup, bytes, &shapes, &types) {
        eprintln!(
            "DENSE_FIXED {:?} k={} n={} m={} hash={:016x}",
            d.ty, d.k, d.n, d.m, d.hash
        );
    }
    testkit::record_gpu_passed(NAME);
}

#[test]
fn gemm_q_dense_weight_evict_first_matches_rollback_bitwise() {
    const CHILD_FLAG: &str = "GEMM_Q_EF_ROLLBACK_CHILD";
    const ROLLBACK_ENV: &str = "FIFI_CUDA_GEMM_Q_WEIGHT_EVICT_FIRST";

    if std::env::var_os(CHILD_FLAG).is_some() {
        let Some(digests) = compute_single_tile_evict_first_digests() else {
            return;
        };
        for d in digests {
            println!(
                "EF_ROLLBACK_DIGEST:{}:{}:{}:{}:{:016x}",
                d.ty.ggml(),
                d.k,
                d.n,
                d.m,
                d.hash
            );
        }
        return;
    }

    let Some(parent_digests) = compute_single_tile_evict_first_digests() else {
        return;
    };

    let exe = std::env::current_exe().expect("current test exe");
    let test_path = format!(
        "{}::gemm_q_dense_weight_evict_first_matches_rollback_bitwise",
        module_path!()
            .split_once("::")
            .expect("crate-qualified module path")
            .1
    );
    let mut cmd = std::process::Command::new(exe);
    cmd.args([&test_path, "--exact", "--nocapture", "--test-threads=1"]);
    cmd.env(CHILD_FLAG, "1");
    if std::env::var(ROLLBACK_ENV).ok().as_deref() == Some("0") {
        cmd.env_remove(ROLLBACK_ENV);
    } else {
        cmd.env(ROLLBACK_ENV, "0");
    }
    let output = cmd.output().expect("spawn rollback child");
    assert!(
        output.status.success(),
        "rollback child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let child_digests: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("EF_ROLLBACK_DIGEST:"))
        .collect();
    assert_eq!(
        child_digests.len(),
        parent_digests.len(),
        "expected {} digests from rollback child, got {}:\n{stdout}",
        parent_digests.len(),
        child_digests.len()
    );
    for (d, &got_line) in parent_digests.iter().zip(&child_digests) {
        let want_line = format!(
            "EF_ROLLBACK_DIGEST:{}:{}:{}:{}:{:016x}",
            d.ty.ggml(),
            d.k,
            d.n,
            d.m,
            d.hash
        );
        assert_eq!(
            got_line, want_line,
            "weight_evict_first vs rollback=0 bitwise mismatch for {:?} k={} n={} m={}",
            d.ty, d.k, d.n, d.m
        );
    }
}

struct Bn8Sample {
    ty: GemmQType,
    k: usize,
    n: usize,
    m: usize,
    values: Vec<f32>,
    median_us: f64,
}

fn bn8_median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    }
}

fn run_bn8_case(
    ctx: &CudaContext,
    stream: &DeviceStream,
    fixup: &DeviceBuffer,
    ty: GemmQType,
    shape: (usize, usize, usize),
) -> Bn8Sample {
    let (k, n, m) = shape;
    let seed = 0x51A7_0001u64 ^ (k as u64) << 16 ^ (n as u64) << 4 ^ (m as u64);
    let x = make_activations(m, k, k, seed);
    let x_buf = testkit::upload_f32(ctx, &x);
    let y_need = gemm_q_act_bytes(k, m).expect("act bytes");
    let y_buf = testkit::upload_filled(ctx, POISON, y_need);
    ctx.gemm_q_quantize(
        stream,
        GemmQQuantizeCall {
            k,
            row_stride: k,
            m,
            x: x_buf.range(0, x_buf.bytes()).expect("x"),
            y: y_buf.range(0, y_need).expect("y"),
        },
    )
    .expect("quantize");
    let w_host = make_weights(ty, n, k, seed.wrapping_add(ty.ggml() as u64 * 17));
    let w_buf = testkit::upload_bytes(ctx, &w_host);
    let dst_bytes = m * n * 4;
    let dst_buf = testkit::upload_filled(ctx, POISON, dst_bytes);
    let make_call = || GemmQDenseCall {
        ty,
        k,
        n,
        m,
        ld: n,
        col_off: 0,
        w: w_buf.range(0, w_host.len()).expect("w"),
        y: y_buf.range(0, y_need).expect("y"),
        dst: dst_buf.range(0, dst_bytes).expect("dst"),
        fixup: fixup.range(0, fixup.bytes()).expect("fixup"),
        y_scale: None,
    };
    ctx.gemm_q_dense(stream, make_call())
        .unwrap_or_else(|e| panic!("{ty:?} k={k} n={n} m={m}: {e:?}"));
    stream.synchronize().expect("sync");
    let raw = testkit::read_bytes(ctx, &dst_buf, dst_bytes);
    let (chunks, rem) = raw.as_chunks::<4>();
    assert!(rem.is_empty(), "gemm_q dst must be 4-byte aligned");
    let values: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    crate::test_parity::assert_all_finite(&format!("gemm_q_bn8 {ty:?} k={k} n={n} m={m}"), &values);
    let mut median_us = 0.0;
    if k >= 4096 {
        let mut timings = Vec::with_capacity(20);
        for _ in 0..10 {
            ctx.gemm_q_dense(stream, make_call()).expect("warmup");
        }
        stream.synchronize().expect("warmup sync");
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            ctx.gemm_q_dense(stream, make_call()).expect("timed");
            stream.synchronize().expect("timed sync");
            timings.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        median_us = bn8_median_us(timings);
    }
    Bn8Sample {
        ty,
        k,
        n,
        m,
        values,
        median_us,
    }
}

fn collect_bn8_samples() -> Option<Vec<Bn8Sample>> {
    let ctx = CudaContext::new().ok()?;
    if !ctx.is_ampere().unwrap_or(false) {
        return None;
    }
    let stream = ctx.stream().expect("stream");
    let nsm = ctx.device_attributes().expect("attrs").sm_count;
    let fixup_bytes = gemm_q_fixup_bytes_for_sm(nsm as usize).expect("fixup bytes");
    let fixup = testkit::upload_filled(&ctx, 0, fixup_bytes);
    let types = [
        GemmQType::Q4K,
        GemmQType::Q5K,
        GemmQType::Q6K,
        GemmQType::Q80,
        GemmQType::Q50,
        GemmQType::Q3K,
        GemmQType::Iq3Xxs,
        GemmQType::Iq4Xs,
        GemmQType::Iq1S,
        GemmQType::Iq1M,
        GemmQType::Mxfp4,
    ];
    let shapes = [
        (256usize, 129usize),
        (512, 255),
        (4096, 4096),
        (4096, 12288),
    ];
    let ms = [1usize, 2, 4, 7, 8];
    let mut out = Vec::with_capacity(types.len() * shapes.len() * ms.len());
    for ty in types {
        for &(k, n) in &shapes {
            for &m in &ms {
                out.push(run_bn8_case(&ctx, &stream, &fixup, ty, (k, n, m)));
            }
        }
    }
    Some(out)
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn gemm_q_dense_bn8_parity_and_bench() {
    const CHILD_PATH_ENV: &str = "GEMM_Q_BN8_CHILD_OUT";
    const BN8_SWITCH_ENV: &str = "FIFI_CUDA_GEMM_Q_BN8";

    if let Some(out_path) = std::env::var_os(CHILD_PATH_ENV) {
        let Some(samples) = collect_bn8_samples() else {
            return;
        };
        let mut blob = Vec::new();
        for s in samples {
            blob.extend_from_slice(&(s.ty.ggml() as u32).to_le_bytes());
            blob.extend_from_slice(&(s.k as u64).to_le_bytes());
            blob.extend_from_slice(&(s.n as u64).to_le_bytes());
            blob.extend_from_slice(&(s.m as u64).to_le_bytes());
            blob.extend_from_slice(&s.median_us.to_le_bytes());
            blob.extend_from_slice(&(s.values.len() as u64).to_le_bytes());
            for v in s.values {
                blob.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&out_path, &blob).expect("write bn8 child output");
        return;
    }

    let Some(ref_samples) = collect_bn8_samples() else {
        return;
    };
    let out_path = std::env::temp_dir().join(format!("gemm_q_bn8_{}.bin", std::process::id()));
    let exe = std::env::current_exe().expect("current test exe");
    let test_path = format!(
        "{}::gemm_q_dense_bn8_parity_and_bench",
        module_path!()
            .split_once("::")
            .expect("crate-qualified module path")
            .1
    );
    let mut cmd = std::process::Command::new(exe);
    cmd.args([
        &test_path,
        "--ignored",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD_PATH_ENV, &out_path);
    if std::env::var_os(BN8_SWITCH_ENV).is_some() {
        cmd.env_remove(BN8_SWITCH_ENV);
    } else {
        cmd.env(BN8_SWITCH_ENV, "1");
    }
    let output = cmd.output().expect("spawn bn8 child");
    let blob = std::fs::read(&out_path).ok();
    let _ = std::fs::remove_file(&out_path);
    assert!(
        output.status.success(),
        "bn8 child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let blob = blob.expect("missing bn8 child output");
    let mut off = 0usize;
    let take_u64 = |pos: &mut usize| -> u64 {
        let v = u64::from_le_bytes(blob[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    };
    for r in &ref_samples {
        let ty_id = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as i32;
        off += 4;
        let k = take_u64(&mut off) as usize;
        let n = take_u64(&mut off) as usize;
        let m = take_u64(&mut off) as usize;
        let bn8_us = f64::from_le_bytes(blob[off..off + 8].try_into().unwrap());
        off += 8;
        let count = take_u64(&mut off) as usize;
        assert_eq!(
            (ty_id, k, n, m, count),
            (r.ty.ggml(), r.k, r.n, r.m, r.values.len())
        );
        let mut max_abs = 0.0f64;
        let mut max_ref = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let scoped_bn8 = matches!(r.ty, GemmQType::Q4K | GemmQType::Q5K | GemmQType::Q50);
        let mut bit_diffs = 0usize;
        for &want in &r.values {
            let got = f32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
            off += 4;
            if !scoped_bn8 && got.to_bits() != want.to_bits() {
                bit_diffs += 1;
            }
            let wf = f64::from(want);
            let gf = f64::from(got);
            let d = (gf - wf).abs();
            max_abs = max_abs.max(d);
            max_ref = max_ref.max(wf.abs());
            err_sq += d * d;
            ref_sq += wf * wf;
        }
        assert_eq!(
            bit_diffs, 0,
            "non-scoped bn8 format {:?} k={k} n={n} m={m} changed {bit_diffs} element bits (max_abs={max_abs:.3e})",
            r.ty
        );
        let nmse = if ref_sq > 0.0 {
            err_sq / ref_sq
        } else {
            err_sq
        };
        let tol = 1e-4 * max_ref.max(1.0);
        assert!(
            max_abs <= tol && nmse <= 1e-9,
            "bn8 mismatch {:?} k={k} n={n} m={m}: max_abs={max_abs:.3e} tol={tol:.3e} nmse={nmse:.3e}",
            r.ty
        );
        if k >= 4096 {
            eprintln!(
                "GEMM_Q_BN8 {:?} k={k} n={n} m={m} bn16_us={:.2} bn8_us={bn8_us:.2} max_abs={max_abs:.3e} nmse={nmse:.3e}",
                r.ty, r.median_us
            );
        }
    }
    assert_eq!(off, blob.len(), "trailing bytes in bn8 child output");
}

// ============================================================================
// Grouped Routed-Expert (`mmid`) Host & Device Tests
// ============================================================================

#[test]
fn gemm_q_grouped_act_bytes_match_c_oracle() {
    for k in [
        64usize, 128, 192, 256, 384, 512, 576, 1088, 1152, 2048, 4096, 32_768,
    ] {
        for total_cols in [1usize, 15, 16, 133, 4096, 16_384, GROUPED_COLS_MAX] {
            let rust_bytes = gemm_q_grouped_act_bytes(k, total_cols).expect("valid grouped act");
            let c_bytes = gemm_q_grouped_act_bytes_c(k as i32, total_cols as i32);
            assert_eq!(rust_bytes, c_bytes, "k={k}, total_cols={total_cols}");
            assert!(rust_bytes.is_multiple_of(16));
        }
    }
    for (k, tc) in [
        (0, 16),
        (32, 16),
        (96, 16),
        (32_832, 16),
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
            check_quantize_gather_rules(96, 512, 64, 1, 64).unwrap_err()
        )
        .contains("gemm_q: K")
    );
    assert!(check_quantize_gather_rules(1088, 1088, 64, 1, 64).is_ok());
    assert!(check_quantize_gather_rules(1152, 1152, 64, 1, 64).is_ok());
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
    let q20_stride = GemmQType::Q20
        .weight_bytes(131, 1152)
        .unwrap()
        .next_multiple_of(16);
    assert!(
        check_mmid_rules(
            GemmQType::Q20,
            1152,
            131,
            16,
            q20_stride,
            64,
            16,
            140,
            3,
            false
        )
        .is_ok()
    );
    assert!(
        format!(
            "{:?}",
            check_mmid_rules(
                GemmQType::Iq3S,
                1152,
                131,
                16,
                q20_stride,
                64,
                16,
                140,
                3,
                false
            )
            .unwrap_err()
        )
        .contains("gemm_q: K")
    );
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

fn host_guard_and_sort_weighted(
    shape: GemmQIdsShape,
    ids: &[i32],
    weights: &[f32],
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    let ne = shape.n_experts as i32;
    let tc = shape.total_cols();
    let mut guarded = Vec::with_capacity(tc);
    let mut bits = 0i32;
    for (row, w_row) in ids
        .chunks_exact(shape.top_k)
        .zip(weights.chunks_exact(shape.top_k))
    {
        let mut fault_form = true;
        let mut flagged = false;
        for s in 0..shape.top_k {
            let id = row[s];
            let inactive = w_row[s] == 0.0;
            fault_form = fault_form && !inactive && id == -1;
            if inactive {
                continue;
            }
            if !(0..ne).contains(&id) {
                flagged = true;
            }
            for p in 0..s {
                if w_row[p] != 0.0 && row[p] == id {
                    flagged = true;
                }
            }
        }
        if flagged {
            bits |= if fault_form {
                IDS_ROUTER_FAULT
            } else {
                IDS_BAD_ROW
            };
            guarded.extend(0..shape.top_k as i32);
        } else {
            for s in 0..shape.top_k {
                guarded.push(if w_row[s] == 0.0 { -1 } else { row[s] });
            }
        }
    }
    let mut ids_dst = Vec::with_capacity(tc);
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
    let mut ids_src1 = vec![-1i32; tc];
    for (c, &slot) in ids_dst.iter().enumerate() {
        ids_src1[slot as usize] = c as i32;
    }
    ids_dst.resize(tc, -1);
    (guarded, ids_src1, ids_dst, bounds, bits)
}

#[test]
fn gemm_q_build_ids_with_weights_filters_dummy_and_duplicate_zero_weight_slots() {
    let Some((ctx, stream)) = open_volta_plus(
        "gemm_q_build_ids_with_weights_filters_dummy_and_duplicate_zero_weight_slots",
    ) else {
        return;
    };
    let shape = GemmQIdsShape {
        n_experts: 8,
        m: 7,
        top_k: 4,
    };
    // Row 0: standard distinct active route.
    // Row 1: duplicate dummy slot 0 (inactive) alongside distinct active experts 5 and 7.
    // Row 2: active expert 0 colliding with duplicate dummy slot 0 (inactive).
    // Row 3: zero-weight padded negative -1 and -0.0 weights.
    // Row 4: all-dummy row (all weights 0.0, duplicate slot 0).
    // Row 5: genuine non-zero duplicate (must flag IDS_BAD_ROW).
    // Row 6: genuine non-zero all-(-1) router fault (must flag IDS_ROUTER_FAULT).
    let raw_ids: Vec<i32> = vec![
        1, 3, 5, 7, 5, 0, 0, 7, 0, 0, 4, 0, 2, -1, 6, -1, 0, 0, 0, 0, 2, 2, 3, 4, -1, -1, -1, -1,
    ];
    let raw_weights: Vec<f32> = vec![
        0.4, 0.3, 0.2, 0.1, 0.6, 0.0, 0.0, 0.4, 0.5, 0.0, 0.5, -0.0, 0.7, 0.0, 0.3, -0.0, 0.0, 0.0,
        0.0, 0.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    ];
    let (want_g, want_src1, want_dst, want_bounds, want_bits) =
        host_guard_and_sort_weighted(shape, &raw_ids, &raw_weights);
    assert_eq!(want_bits, IDS_ROUTER_FAULT | IDS_BAD_ROW);

    let tc = shape.total_cols();
    let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
    let w_bytes: Vec<u8> = raw_weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let weights_buf = testkit::upload_bytes(&ctx, &w_bytes);
    let ids_g_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
    let ids_src1_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
    let ids_dst_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
    let bounds_buf = testkit::upload_filled(&ctx, 0xA5, (shape.n_experts + 1 + CANARY) * 4);
    let status_buf = testkit::upload_bytes(&ctx, &le_i32(&[0]));

    let built = ctx
        .gemm_q_build_ids_weighted(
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
            Some(weights_buf.range(0, tc * 4).expect("weights")),
        )
        .expect("weighted gemm_q_build_ids");
    assert!(built.inactive_ids_g().is_some());

    // Also verify `gemm_q_zero_inactive` zeroes ONLY inactive (`ids_g < 0`) slots out of a
    // NaN-poisoned destination while leaving active slots bit-identical.
    let rows = 16usize;
    let ld = 20usize;
    let mut dst_init = vec![f32::NAN; tc * ld];
    for slot in 0..tc {
        if want_g[slot] >= 0 {
            for r in 0..rows {
                dst_init[slot * ld + r] = (slot as f32) * 1.5 - (r as f32) * 0.25;
            }
        }
    }
    let dst_bytes: Vec<u8> = dst_init.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dst_buf = testkit::upload_bytes(&ctx, &dst_bytes);
    ctx.gemm_q_zero_inactive(
        &stream,
        GemmQZeroInactiveCall {
            total_cols: tc,
            rows,
            ld,
            ids_g: built.inactive_ids_g().expect("ids_g"),
            dst: dst_buf.range(0, tc * ld * 4).expect("dst"),
        },
    )
    .expect("gemm_q_zero_inactive");
    stream.synchronize().expect("sync");

    assert_eq!(read_i32s(&ctx, &ids_g_buf, tc), want_g, "weighted ids_g");
    assert_eq!(
        read_i32s(&ctx, &ids_src1_buf, tc),
        want_src1,
        "weighted ids_src1"
    );
    assert_eq!(
        read_i32s(&ctx, &ids_dst_buf, tc),
        want_dst,
        "weighted ids_dst"
    );
    assert_eq!(
        read_i32s(&ctx, &bounds_buf, shape.n_experts + 1),
        want_bounds,
        "weighted expert_bounds"
    );
    assert_eq!(
        read_i32s(&ctx, &status_buf, 1)[0],
        want_bits,
        "weighted status bits"
    );
    let got_dst: Vec<f32> = testkit::read_bytes(&ctx, &dst_buf, tc * ld * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    for slot in 0..tc {
        let got_row = &got_dst[slot * ld..slot * ld + rows];
        if want_g[slot] < 0 {
            crate::test_parity::assert_bits_eq_finite(
                &format!("inactive slot {slot}"),
                got_row,
                &vec![0.0f32; rows],
            );
        } else {
            let want_row = &dst_init[slot * ld..slot * ld + rows];
            crate::test_parity::assert_bits_eq_finite(
                &format!("active slot {slot}"),
                got_row,
                want_row,
            );
        }
    }

    // All-dummy batch: every weight is 0.0 -> zero active columns, zero status faults.
    let all_dummy_shape = GemmQIdsShape {
        n_experts: 8,
        m: 3,
        top_k: 4,
    };
    let dc = all_dummy_shape.total_cols();
    let d_ids = testkit::upload_bytes(&ctx, &le_i32(&vec![0i32; dc]));
    let d_w = testkit::upload_bytes(&ctx, &vec![0u8; dc * 4]);
    let d_g = testkit::upload_filled(&ctx, 0xA5, dc * 4);
    let d_src1 = testkit::upload_filled(&ctx, 0xA5, dc * 4);
    let d_dst = testkit::upload_filled(&ctx, 0xA5, dc * 4);
    let d_bounds = testkit::upload_filled(&ctx, 0xA5, (all_dummy_shape.n_experts + 1) * 4);
    let d_status = testkit::upload_bytes(&ctx, &le_i32(&[0]));
    ctx.gemm_q_build_ids_weighted(
        &stream,
        GemmQBuildIdsCall {
            shape: all_dummy_shape,
            ids: d_ids.range(0, dc * 4).expect("ids"),
            ids_g: d_g.range(0, dc * 4).expect("g"),
            ids_src1: d_src1.range(0, dc * 4).expect("src1"),
            ids_dst: d_dst.range(0, dc * 4).expect("dst"),
            expert_bounds: d_bounds
                .range(0, (all_dummy_shape.n_experts + 1) * 4)
                .expect("bounds"),
            status: Some(d_status.range(0, 4).expect("status")),
        },
        Some(d_w.range(0, dc * 4).expect("w")),
    )
    .expect("all-dummy build_ids");
    stream.synchronize().expect("sync all-dummy");
    assert_eq!(read_i32s(&ctx, &d_g, dc), vec![-1i32; dc]);
    assert_eq!(read_i32s(&ctx, &d_src1, dc), vec![-1i32; dc]);
    assert_eq!(read_i32s(&ctx, &d_dst, dc), vec![-1i32; dc]);
    assert_eq!(
        read_i32s(&ctx, &d_bounds, all_dummy_shape.n_experts + 1),
        vec![0i32; all_dummy_shape.n_experts + 1]
    );
    assert_eq!(read_i32s(&ctx, &d_status, 1)[0], 0);
}

fn open_volta_plus(test_name: &str) -> Option<(CudaContext, DeviceStream)> {
    if !testkit::device_present(test_name) {
        return None;
    }
    let ctx = CudaContext::new().expect("cuda context");
    let attrs = ctx.device_attributes().expect("device attributes");
    if attrs.compute_capability < (7, 0) {
        println!(
            "SKIPPED {test_name}: cc {}.{} < 7.0 (Volta+ required)",
            attrs.compute_capability.0, attrs.compute_capability.1
        );
        return None;
    }
    let stream = ctx.stream().expect("stream");
    Some((ctx, stream))
}

fn make_random_distinct_router_ids(shape: GemmQIdsShape, seed: u64) -> Vec<i32> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(shape.total_cols());
    let mut pool: Vec<i32> = (0..shape.n_experts as i32).collect();
    for _ in 0..shape.m {
        for s in 0..shape.top_k {
            let pick = s + (rng.next_u64() as usize % (shape.n_experts - s));
            pool.swap(s, pick);
            out.push(pool[s]);
        }
    }
    out
}

#[test]
fn gemm_q_build_ids_matches_cpu_across_distributions_and_repeats() {
    let Some((ctx, stream)) =
        open_volta_plus("gemm_q_build_ids_matches_cpu_across_distributions_and_repeats")
    else {
        return;
    };

    // Cover sparse, dense (all experts hit every token), warp-boundary token counts (1, 31, 32,
    // 33, 64, 257, 512), skewed, and randomized distributions across repeated launches.
    let mut cases: Vec<(&str, GemmQIdsShape, Vec<i32>, usize)> = Vec::new();
    for (name, m) in [
        ("boundary_m1", 1),
        ("boundary_m31", 31),
        ("boundary_m32", 32),
        ("boundary_m33", 33),
        ("boundary_m64", 64),
    ] {
        let shape = GemmQIdsShape {
            n_experts: 16,
            m,
            top_k: 4,
        };
        cases.push((
            name,
            shape,
            make_random_distinct_router_ids(shape, 0xB1D0_0001 + m as u64),
            4,
        ));
    }
    // Sparse: 256 experts, 65 tokens, top_k=2 -> most experts get 0 or 1 hit.
    {
        let shape = GemmQIdsShape {
            n_experts: 256,
            m: 65,
            top_k: 2,
        };
        cases.push((
            "sparse_256e",
            shape,
            make_random_distinct_router_ids(shape, 0xB1D0_1001),
            4,
        ));
    }
    // Dense: top_k == n_experts across 257 tokens -> exercises max SMEM fill (count == m) across
    // 9 warp-stride iterations (cross-lane SMEM RAW is exercised by the sparse/skewed/random cases).
    {
        let shape = GemmQIdsShape {
            n_experts: 8,
            m: 257,
            top_k: 8,
        };
        let mut raw = Vec::with_capacity(shape.total_cols());
        for t in 0..shape.m {
            for s in 0..shape.top_k {
                raw.push(((t + s) % shape.n_experts) as i32);
            }
        }
        cases.push(("dense_all_hit_257", shape, raw, 8));
    }
    // Skewed Qwen3.6-like shape (256 experts, top_k=8, m=129) with hot/empty experts.
    {
        let shape = GemmQIdsShape {
            n_experts: 256,
            m: 129,
            top_k: 8,
        };
        cases.push((
            "skewed_256e_129m",
            shape,
            make_skewed_router_ids(shape, 0xB1D0_2001),
            6,
        ));
    }
    // Larger Inkling/Qwen-scale randomized routing (128 experts, m=512, top_k=8).
    {
        let shape = GemmQIdsShape {
            n_experts: 128,
            m: 512,
            top_k: 8,
        };
        cases.push((
            "random_128e_512m",
            shape,
            make_random_distinct_router_ids(shape, 0xB1D0_3001),
            4,
        ));
    }

    for (name, shape, raw_ids, repeats) in cases {
        let (want_g, want_src1, want_dst, want_bounds, want_bits) =
            host_guard_and_sort(shape, &raw_ids);
        assert_eq!(want_bits, 0, "{name}: expected valid routing rows");

        let tc = shape.total_cols();
        let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
        let ids_g_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
        let ids_src1_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
        let ids_dst_buf = testkit::upload_filled(&ctx, 0xA5, (tc + CANARY) * 4);
        let bounds_buf = testkit::upload_filled(&ctx, 0xA5, (shape.n_experts + 1 + CANARY) * 4);
        let status_buf = testkit::upload_bytes(&ctx, &le_i32(&[0]));

        for rep in 0..repeats {
            ctx.gemm_q_build_ids(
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
            .unwrap_or_else(|e| panic!("{name} repeat {rep} launch failed: {e:?}"));
            stream.synchronize().expect("sync");

            let got_g = read_i32s(&ctx, &ids_g_buf, tc);
            let got_src1 = read_i32s(&ctx, &ids_src1_buf, tc);
            let got_dst = read_i32s(&ctx, &ids_dst_buf, tc);
            let got_bounds = read_i32s(&ctx, &bounds_buf, shape.n_experts + 1);
            let got_status = read_i32s(&ctx, &status_buf, 1)[0];
            assert_eq!(got_status, 0, "{name} repeat {rep}: unexpected status");
            assert_eq!(got_g, want_g, "{name} repeat {rep}: ids_g mismatch");
            assert_eq!(got_dst, want_dst, "{name} repeat {rep}: ids_dst mismatch");
            assert_eq!(
                got_src1, want_src1,
                "{name} repeat {rep}: ids_src1 mismatch"
            );
            assert_eq!(
                got_bounds, want_bounds,
                "{name} repeat {rep}: expert_bounds mismatch"
            );
            for (pos, &slot) in got_dst.iter().enumerate() {
                assert_eq!(
                    got_src1[slot as usize], pos as i32,
                    "{name} repeat {rep}: inverse map broken at pos={pos}, slot={slot}"
                );
            }
        }
        for (buf_name, buf, len) in [
            ("ids_g", &ids_g_buf, tc * 4),
            ("ids_src1", &ids_src1_buf, tc * 4),
            ("ids_dst", &ids_dst_buf, tc * 4),
            ("bounds", &bounds_buf, (shape.n_experts + 1) * 4),
        ] {
            let tail = testkit::read_bytes(&ctx, buf, len + CANARY * 4).split_off(len);
            assert!(
                tail.iter().all(|&b| b == 0xA5),
                "{name} {buf_name} canary corrupted"
            );
        }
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
fn gemm_q_k128_types_match_fp64_reference_at_k1152() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_k128_types_match_fp64_reference_at_k1152")
    else {
        return;
    };

    // Exercises k = 1152 (9 * 128, non-multiple of 256 — Inkling ffn_down_exps geometry) across
    // dense (BN=16/32/64/128) and grouped mmid (x_div=1, odd n/col_off/ld, skewed experts).
    let k = 1152usize;
    let poison_fixup = vec![POISON; fixup_bytes];
    for &(n, m, row_stride, ld, col_off) in &[
        (67usize, 13usize, 1168usize, 74usize, 3usize),
        (131, 32, 1152, 136, 4),
        (133, 64, 1168, 142, 5),
        (261, 131, 1152, 268, 3),
    ] {
        let x = make_activations(m, k, row_stride, 0x5100_0001 + m as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_act_bytes(k, m).expect("k=1152 act bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize(
            &stream,
            GemmQQuantizeCall {
                k,
                row_stride,
                m,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("k=1152 quantize");

        for ty in [GemmQType::Iq4Nl, GemmQType::Q20] {
            let w_host = make_weights(ty, n, k, 0x5200_0001 + m as u64 * 13 + ty.ggml() as u64);
            let w_buf = testkit::upload_bytes(&ctx, &w_host);
            let dst_total = m * ld * 4;
            let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
            fixup
                .write_at(&stream, 0, &poison_fixup)
                .expect("poison fixup");
            ctx.gemm_q_dense(
                &stream,
                GemmQDenseCall {
                    ty,
                    k,
                    n,
                    m,
                    ld,
                    col_off,
                    w: w_buf.range(0, w_host.len()).expect("w"),
                    y: y_buf.range(0, y_need).expect("y"),
                    dst: dst_buf.range(0, dst_total).expect("dst"),
                    fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                    y_scale: None,
                },
            )
            .unwrap_or_else(|e| panic!("k=1152 dense {ty:?} m={m}: {e:?}"));
            stream.synchronize().expect("sync");

            let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
            assert!(
                dst_bytes[dst_total..].iter().all(|&b| b == POISON),
                "k=1152 dense {ty:?} m={m}: dst canary corrupted"
            );
            let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
            let mut got = Vec::with_capacity(m * n);
            for j in 0..m {
                for i in 0..ld {
                    let v = dst_f32[j * ld + i];
                    if (col_off..col_off + n).contains(&i) {
                        assert!(v.is_finite(), "k=1152 dense {ty:?}: non-finite");
                        got.push(f64::from(v));
                    } else {
                        assert_eq!(v.to_bits(), 0xffff_ffff);
                    }
                }
            }
            let want = reference_fp64(ty, &w_host, &x, row_stride, n, k, m, None);
            let err = energy_nmse(&got, &want);
            assert!(
                err < 5e-4,
                "k=1152 dense {ty:?} m={m}: NMSE {err:.3e} >= 5e-4"
            );
        }
    }

    // Grouped mmid at k = 1152 (x_div = 1, covering BN=16/64/128).
    let shape = GemmQIdsShape {
        n_experts: 8,
        m: 133,
        top_k: 4,
    };
    let tc = shape.total_cols();
    let (n, row_stride, ld, col_off) = (133usize, 1168usize, 142usize, 5usize);
    let raw_ids = make_skewed_router_ids(shape, 0x5300_0001);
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
        .expect("k=1152 build_ids");
    let x = make_activations(tc, k, row_stride, 0x5400_0001);
    let x_buf = testkit::upload_f32(&ctx, &x);
    let y_need = gemm_q_grouped_act_bytes(k, tc).expect("k=1152 grouped act");
    let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
    ctx.gemm_q_quantize_gather(
        &stream,
        &built,
        GemmQQuantizeGatherCall {
            k,
            row_stride,
            x_div: 1,
            src_rows: tc,
            x: x_buf.range(0, x_buf.bytes()).expect("x"),
            y: y_buf.range(0, y_need).expect("y"),
        },
    )
    .expect("k=1152 quantize_gather");

    for ty in [GemmQType::Iq4Nl, GemmQType::Q20] {
        let one_e = ty.weight_bytes(n, k).expect("one expert");
        let expert_stride = one_e.next_multiple_of(16) + 32;
        let mut w_stack = vec![0u8; (shape.n_experts - 1) * expert_stride + one_e];
        for e in 0..shape.n_experts {
            let w_e = make_weights(ty, n, k, 0x5500_0001 + e as u64 * 19 + ty.ggml() as u64);
            let off = e * expert_stride;
            w_stack[off..off + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_total = tc * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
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
                y_scale: None,
            },
        )
        .unwrap_or_else(|e| panic!("k=1152 mmid {ty:?}: {e:?}"));
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(tc * n);
        for slot in 0..tc {
            for i in 0..ld {
                let v = dst_f32[slot * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite());
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_mmid_fp64(
            ty,
            &w_stack,
            expert_stride,
            &x,
            row_stride,
            1,
            &guarded_ids,
            n,
            k,
            shape.n_experts,
            None,
        );
        let err = energy_nmse(&got, &want);
        assert!(err < 5e-4, "k=1152 mmid {ty:?}: NMSE {err:.3e} >= 5e-4");
    }
}

#[test]
fn gemm_q_sub256_q80_q50_nvfp4_dense_and_mmid_match_fp64() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_sub256_q80_q50_nvfp4_dense_and_mmid_match_fp64")
    else {
        return;
    };
    let poison_fixup = vec![POISON; fixup_bytes];

    struct DenseCase {
        ty: GemmQType,
        k: usize,
        n: usize,
        m: usize,
        row_stride: usize,
        ld: usize,
        col_off: usize,
        use_yscale: bool,
    }
    let dc = |ty, k, n, m, row_stride, ld, col_off, use_yscale| DenseCase {
        ty,
        k,
        n,
        m,
        row_stride,
        ld,
        col_off,
        use_yscale,
    };

    // Dense coverage across BN=16, BN=32, BN=64, BN=128 / StreamK with odd n, m, ld, col_off.
    let dense_cases = [
        dc(GemmQType::Q80, 64, 71, 13, 68, 79, 3, false),
        dc(GemmQType::Q80, 192, 131, 32, 196, 135, 2, false),
        dc(GemmQType::Q80, 576, 259, 64, 580, 267, 5, false),
        dc(GemmQType::Q80, 1088, 387, 131, 1092, 395, 4, false),
        dc(GemmQType::Q80, 1152, 128, 97, 1152, 128, 0, false),
        dc(GemmQType::Q50, 64, 67, 15, 68, 73, 2, false),
        dc(GemmQType::Q50, 192, 133, 48, 196, 141, 3, false),
        dc(GemmQType::Q50, 1088, 259, 131, 1088, 265, 3, false),
        dc(GemmQType::Nvfp4, 128, 71, 13, 132, 79, 3, true),
        dc(GemmQType::Nvfp4, 384, 131, 48, 388, 139, 4, false),
        dc(GemmQType::Nvfp4, 1152, 259, 131, 1156, 267, 5, true),
    ];

    for (ci, case) in dense_cases.iter().enumerate() {
        let DenseCase {
            ty,
            k,
            n,
            m,
            row_stride,
            ld,
            col_off,
            use_yscale,
        } = *case;
        let x = make_activations(m, k, row_stride, 0x6100_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_act_bytes(k, m).expect("sub256 act_bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize(
            &stream,
            GemmQQuantizeCall {
                k,
                row_stride,
                m,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .unwrap_or_else(|e| panic!("sub256 dense quantize {ty:?} k={k}: {e:?}"));

        let y_scale_host: Vec<f32> = (0..m).map(|j| 0.3 + 0.01 * (j % 13) as f32).collect();
        let y_scale_buf = testkit::upload_f32(&ctx, &y_scale_host);
        let ys_opt = (ty == GemmQType::Nvfp4 && use_yscale)
            .then(|| y_scale_buf.range(0, m * 4).expect("ys"));

        let w_host = make_weights(ty, n, k, 0x6200_0001 + ci as u64 * 23);
        let w_buf = testkit::upload_bytes(&ctx, &w_host);
        let dst_total = m * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
        fixup
            .write_at(&stream, 0, &poison_fixup)
            .expect("poison fixup");

        ctx.gemm_q_dense(
            &stream,
            GemmQDenseCall {
                ty,
                k,
                n,
                m,
                ld,
                col_off,
                w: w_buf.range(0, w_host.len()).expect("w"),
                y: y_buf.range(0, y_need).expect("y"),
                dst: dst_buf.range(0, dst_total).expect("dst"),
                fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                y_scale: ys_opt,
            },
        )
        .unwrap_or_else(|e| panic!("sub256 dense {ty:?} k={k} m={m}: {e:?}"));
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(
            dst_bytes[dst_total..].iter().all(|&b| b == POISON),
            "sub256 dense {ty:?} k={k}: dst canary corrupted"
        );
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(m * n);
        for j in 0..m {
            for i in 0..ld {
                let v = dst_f32[j * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "sub256 dense {ty:?} k={k}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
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
            (ty == GemmQType::Nvfp4 && use_yscale).then_some(&y_scale_host[..]),
        );
        let err = energy_nmse(&got, &want);
        assert!(
            err < 5e-4,
            "sub256 dense {ty:?} k={k} m={m}: NMSE {err:.3e} >= 5e-4"
        );
    }

    // Grouped mmid coverage for exact Raon-1 (k=1088) and Inkling-2-Mini (k=1152) + edge k=64/128/192.
    let mmid_cases: &[(GemmQType, usize, usize, usize, usize, usize)] = &[
        (GemmQType::Q80, 64, 71, 6, 37, 2),
        (GemmQType::Q80, 192, 131, 6, 80, 2),
        (GemmQType::Q80, 1088, 131, 8, 96, 4),
        (GemmQType::Q50, 64, 67, 6, 37, 2),
        (GemmQType::Q50, 1088, 131, 8, 96, 4),
        (GemmQType::Nvfp4, 128, 71, 6, 40, 2),
        (GemmQType::Nvfp4, 1152, 131, 8, 128, 4),
        (GemmQType::Q80, 1152, 131, 8, 128, 4),
    ];

    for (ci, &(ty, k, n, n_experts, m, top_k)) in mmid_cases.iter().enumerate() {
        let shape = GemmQIdsShape {
            n_experts,
            m,
            top_k,
        };
        let tc = shape.total_cols();
        let col_off = 3usize;
        let ld = n + 9;
        let row_stride = k + 4;
        let mut state = 0x6300_0001u64 + ci as u64;
        let mut ids_host = vec![0i32; tc];
        for tok in 0..m {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let base = ((state >> 32) as usize) % n_experts;
            for s in 0..top_k {
                ids_host[tok * top_k + s] = ((base + s) % n_experts) as i32;
            }
        }
        let ids_buf = testkit::upload_bytes(
            &ctx,
            &ids_host
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        let ids_g_buf = ctx.allocate(tc * 4).expect("ids_g");
        let ids_src1_buf = ctx.allocate(tc * 4).expect("ids_src1");
        let ids_dst_buf = ctx.allocate(tc * 4).expect("ids_dst");
        let bounds_buf = ctx.allocate((n_experts + 1) * 4).expect("bounds");
        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf.range(0, (n_experts + 1) * 4).expect("bounds"),
                    status: None,
                },
            )
            .expect("sub256 build_ids");

        let x = make_activations(tc, k, row_stride, 0x6400_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("sub256 grouped act");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div: 1,
                src_rows: tc,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .unwrap_or_else(|e| panic!("sub256 quantize_gather {ty:?} k={k}: {e:?}"));

        let one_e = ty.weight_bytes(n, k).expect("one expert");
        let expert_stride = one_e.next_multiple_of(16) + 32;
        let mut w_stack = vec![0u8; (n_experts - 1) * expert_stride + one_e];
        for e in 0..n_experts {
            let w_e = make_weights(ty, n, k, 0x6500_0001 + ci as u64 * 101 + e as u64 * 17);
            let off = e * expert_stride;
            w_stack[off..off + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_total = tc * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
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
                y_scale: None,
            },
        )
        .unwrap_or_else(|e| panic!("sub256 mmid {ty:?} k={k}: {e:?}"));
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(tc * n);
        for slot in 0..tc {
            for i in 0..ld {
                let v = dst_f32[slot * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "sub256 mmid {ty:?} k={k}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_mmid_fp64(
            ty,
            &w_stack,
            expert_stride,
            &x,
            row_stride,
            1,
            &ids_host,
            n,
            k,
            n_experts,
            None,
        );
        let err = energy_nmse(&got, &want);
        assert!(
            err < 5e-4,
            "sub256 mmid {ty:?} k={k} m={m}: NMSE {err:.3e} >= 5e-4"
        );
    }
}

#[test]
fn gemm_q_nvfp4_mmid_large_chunk_and_tail_match_fp64() {
    let Some((ctx, stream, _fixup, _fixup_bytes, _nsm)) =
        open_ampere("gemm_q_nvfp4_mmid_large_chunk_and_tail_match_fp64")
    else {
        return;
    };

    // Exercises the large-chunk NVFP4 MMID path (m > 64, total_cols > 64 * n_experts)
    // across single-block k=128, odd-k128 k=384, and Inkling down-proj k=1152, covering
    // both aligned vector epilogue (col_off=0, n%128==0) and unaligned row-tail epilogue
    // with and without per-column y_scale.
    struct Nvfp4MmidCase {
        k: usize,
        n: usize,
        n_experts: usize,
        m: usize,
        top_k: usize,
        col_off: usize,
        ld: usize,
        use_yscale: bool,
    }
    let cases = [
        Nvfp4MmidCase {
            k: 128,
            n: 256,
            n_experts: 4,
            m: 132,
            top_k: 4,
            col_off: 0,
            ld: 256,
            use_yscale: false,
        },
        Nvfp4MmidCase {
            k: 384,
            n: 259,
            n_experts: 4,
            m: 140,
            top_k: 4,
            col_off: 4,
            ld: 268,
            use_yscale: true,
        },
        Nvfp4MmidCase {
            k: 1152,
            n: 256,
            n_experts: 4,
            m: 128,
            top_k: 4,
            col_off: 0,
            ld: 256,
            use_yscale: true,
        },
    ];

    for (ci, case) in cases.iter().enumerate() {
        let Nvfp4MmidCase {
            k,
            n,
            n_experts,
            m,
            top_k,
            col_off,
            ld,
            use_yscale,
        } = *case;
        let shape = GemmQIdsShape {
            n_experts,
            m,
            top_k,
        };
        let tc = shape.total_cols();
        let row_stride = k + 4;
        let raw_ids = make_skewed_router_ids(shape, 0x7100_0001 + ci as u64);
        let (guarded_ids, _, _, _, _) = host_guard_and_sort(shape, &raw_ids);
        let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
        let ids_g_buf = ctx.allocate(tc * 4).expect("ids_g");
        let ids_src1_buf = ctx.allocate(tc * 4).expect("ids_src1");
        let ids_dst_buf = ctx.allocate(tc * 4).expect("ids_dst");
        let bounds_buf = ctx.allocate((n_experts + 1) * 4).expect("bounds");
        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf.range(0, (n_experts + 1) * 4).expect("bounds"),
                    status: None,
                },
            )
            .expect("nvfp4 large build_ids");

        let x = make_activations(tc, k, row_stride, 0x7200_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("nvfp4 large grouped act");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div: 1,
                src_rows: tc,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("nvfp4 large quantize_gather");

        let y_scale_host: Vec<f32> = (0..tc).map(|j| 0.25 + 0.015 * (j % 17) as f32).collect();
        let y_scale_buf = testkit::upload_f32(&ctx, &y_scale_host);
        let ys_opt = use_yscale.then(|| y_scale_buf.range(0, tc * 4).expect("ys"));

        let ty = GemmQType::Nvfp4;
        let one_e = ty.weight_bytes(n, k).expect("one expert");
        let expert_stride = one_e.next_multiple_of(16);
        let mut w_stack = vec![0u8; (n_experts - 1) * expert_stride + one_e];
        for e in 0..n_experts {
            let w_e = make_weights(ty, n, k, 0x7300_0001 + ci as u64 * 97 + e as u64 * 29);
            let off = e * expert_stride;
            w_stack[off..off + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_total = tc * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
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
        .unwrap_or_else(|e| panic!("nvfp4 large mmid k={k} n={n}: {e:?}"));
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(
            dst_bytes[dst_total..].iter().all(|&b| b == POISON),
            "nvfp4 large mmid k={k} n={n}: dst canary corrupted"
        );
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(tc * n);
        for slot in 0..tc {
            for i in 0..ld {
                let v = dst_f32[slot * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "nvfp4 large mmid k={k} n={n}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_mmid_fp64(
            ty,
            &w_stack,
            expert_stride,
            &x,
            row_stride,
            1,
            &guarded_ids,
            n,
            k,
            n_experts,
            use_yscale.then_some(&y_scale_host[..]),
        );
        let err = energy_nmse(&got, &want);
        assert!(
            err < 5e-4,
            "nvfp4 large mmid k={k} n={n} ys={use_yscale}: NMSE {err:.3e} >= 5e-4"
        );
    }
}

#[test]
fn gemm_q_sub256_policy_enables_sm86_by_default_and_preserves_rollback() {
    use super::sub256_prefill_enabled_for;
    use std::ffi::OsStr;

    assert!(sub256_prefill_enabled_for((8, 6), None));
    assert!(!sub256_prefill_enabled_for((8, 6), Some(OsStr::new(""))));
    assert!(sub256_prefill_enabled_for((8, 6), Some(OsStr::new("1"))));
    assert!(!sub256_prefill_enabled_for((8, 6), Some(OsStr::new("0"))));
    assert!(!sub256_prefill_enabled_for(
        (8, 6),
        Some(OsStr::new("maybe"))
    ));

    assert!(!sub256_prefill_enabled_for((8, 9), None));
    assert!(sub256_prefill_enabled_for((8, 9), Some(OsStr::new("1"))));
    assert!(!sub256_prefill_enabled_for((8, 9), Some(OsStr::new("0"))));

    assert!(!sub256_prefill_enabled_for((8, 0), None));
    assert!(sub256_prefill_enabled_for((8, 0), Some(OsStr::new("1"))));
    assert!(!sub256_prefill_enabled_for((8, 0), Some(OsStr::new("0"))));

    assert!(!sub256_prefill_enabled_for((7, 5), None));
    assert!(!sub256_prefill_enabled_for((7, 5), Some(OsStr::new("1"))));
    assert!(!sub256_prefill_enabled_for((7, 5), Some(OsStr::new("0"))));
}

#[test]
fn gemm_q_q5k_policy_defaults_on_and_preserves_rollback() {
    use std::ffi::OsStr;
    let q5k_prefill_enabled_for = |env: Option<&OsStr>| {
        crate::env_switch::eval_rollback_default_on("FIFI_CUDA_GEMM_Q_Q5K", env).0
    };

    assert!(q5k_prefill_enabled_for(None));
    assert!(!q5k_prefill_enabled_for(Some(OsStr::new(""))));
    assert!(q5k_prefill_enabled_for(Some(OsStr::new("1"))));
    assert!(!q5k_prefill_enabled_for(Some(OsStr::new("0"))));
    assert!(!q5k_prefill_enabled_for(Some(OsStr::new("maybe"))));
}

fn pack_q5k_block(
    d_bits: u16,
    dmin_bits: u16,
    sc: [u8; 8],
    mn: [u8; 8],
    qh: [u8; 32],
    qs: [u8; 128],
) -> [u8; 176] {
    let mut blk = [0u8; 176];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    for g in 0..4 {
        blk[4 + g] = (sc[g] & 63) | ((sc[g + 4] >> 4) << 6);
        blk[8 + g] = (mn[g] & 63) | ((mn[g + 4] >> 4) << 6);
        blk[12 + g] = (sc[g + 4] & 15) | ((mn[g + 4] & 15) << 4);
    }
    blk[16..48].copy_from_slice(&qh);
    blk[48..176].copy_from_slice(&qs);
    blk
}

fn make_q5k_edge_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let n_blk = k / 256;
    let mut out = Vec::with_capacity(n * n_blk * 176);
    let edge_vals: [u8; 8] = [0, 1, 15, 16, 31, 32, 47, 63];
    for row in 0..n {
        for b in 0..n_blk {
            let pattern = (row + b) % 12;
            let (d_bits, dmin_bits, sc, mn, qh, qs) = match pattern {
                // Patterns 0..8 isolate each of the 8 high-bit planes with qs=0 and distinct scales.
                p @ 0..=7 => {
                    let mut sc = [0u8; 8];
                    let mut mn = [0u8; 8];
                    for g in 0..8 {
                        sc[g] = edge_vals[(g + p) & 7];
                        mn[g] = edge_vals[(7 - g + p) & 7];
                    }
                    let qh = [1u8 << p; 32];
                    let qs = [0u8; 128];
                    (0x2800u16, 0x2400u16, sc, mn, qh, qs)
                }
                // Pattern 8: d=0, dmin>0 (pure offset term through TF32 mA path).
                8 => {
                    let sc = [63; 8];
                    let mn = edge_vals;
                    let qh = [0xFFu8; 32];
                    let qs = [0xAAu8; 128];
                    (0x0000u16, 0x2C00u16, sc, mn, qh, qs)
                }
                // Pattern 9: d>0, dmin=0 (pure INT8 high-bit + low-nibble term).
                9 => {
                    let sc = edge_vals;
                    let mn = [63; 8];
                    let qh = [0x55u8; 32];
                    let qs = [0xF0u8; 128];
                    (0x2C00u16, 0x0000u16, sc, mn, qh, qs)
                }
                // Pattern 10: all 6-bit scales and mins at max 63, all 5-bit quants at 31.
                10 => (
                    0x2400u16,
                    0x2400u16,
                    [63; 8],
                    [63; 8],
                    [0xFF; 32],
                    [0xFF; 128],
                ),
                // Pattern 11: pseudo-random full-range scales, mins, qh, and qs.
                _ => {
                    let d_bits = 0x2400u16 + (rng.below(0x0C01) as u16);
                    let dmin_bits = 0x2400u16 + (rng.below(0x0C01) as u16);
                    let mut sc = [0u8; 8];
                    let mut mn = [0u8; 8];
                    for g in 0..8 {
                        sc[g] = (rng.next_u64() & 63) as u8;
                        mn[g] = (rng.next_u64() & 63) as u8;
                    }
                    let mut qh = [0u8; 32];
                    let mut qs = [0u8; 128];
                    for byte in &mut qh {
                        *byte = (rng.next_u64() & 0xFF) as u8;
                    }
                    for byte in &mut qs {
                        *byte = (rng.next_u64() & 0xFF) as u8;
                    }
                    (d_bits, dmin_bits, sc, mn, qh, qs)
                }
            };
            out.extend_from_slice(&pack_q5k_block(d_bits, dmin_bits, sc, mn, qh, qs));
        }
    }
    out
}

#[test]
fn gemm_q_q5k_scales_high_bits_tails_and_gemm_dq_parity() {
    use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;

    let Some((ctx, stream, fixup, fixup_bytes, nsm)) =
        open_ampere("gemm_q_q5k_scales_high_bits_tails_and_gemm_dq_parity")
    else {
        return;
    };

    // Covers single-row/col tail, BM=64/BN=32 tail, BM=64/BN=64 tail, non-divisible Split-K
    // (k=2304 -> n_k256=9), Stream-K 128x128 (90.6 KiB opt-in SMEM, eff_pct < 90,
    // total_iters >= 10*nsm), and DP 128x128 (eff_pct = 100 >= 90, total_iters >= 10*nsm).
    let sk128_n = (nsm / 2 + 2) * 128 - 5;
    let dp128_n = nsm * 128 - 3;
    let cases: [(usize, usize, usize, usize, usize, usize); 6] = [
        (256, 1, 1, 256, 5, 2),
        (256, 65, 17, 272, 72, 3),
        (512, 129, 65, 528, 136, 5),
        (2304, 131, 13, 2320, 140, 3),
        (2560, sk128_n, 131, 2560, sk128_n + 9, 5),
        (1280, dp128_n, 131, 1280, dp128_n + 7, 3),
    ];
    let poison_fixup = vec![POISON; fixup_bytes];

    for (ci, &(k, n, m, row_stride, ld, col_off)) in cases.iter().enumerate() {
        let w_host = make_q5k_edge_weights(n, k, 0x5500_0001 + ci as u64);
        let x_host = make_activations(m, k, row_stride, 0x5600_0001 + ci as u64);
        let w_buf = testkit::upload_bytes(&ctx, &w_host);
        let x_buf = testkit::upload_f32(&ctx, &x_host);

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

        let dst_total = m * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
        fixup
            .write_at(&stream, 0, &poison_fixup)
            .expect("poison fixup");

        ctx.gemm_q_dense(
            &stream,
            GemmQDenseCall {
                ty: GemmQType::Q5K,
                k,
                n,
                m,
                ld,
                col_off,
                w: w_buf.range(0, w_host.len()).expect("w range"),
                y: y_buf.range(0, y_need).expect("y range"),
                dst: dst_buf.range(0, dst_total).expect("dst range"),
                fixup: fixup.range(0, fixup_bytes).expect("fixup range"),
                y_scale: None,
            },
        )
        .unwrap_or_else(|e| panic!("Q5K edge case {ci} launch failed: {e:?}"));

        // Run existing gemm_dq_kernel<Q5kDecoder> on the exact same weight and activations.
        let dq_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
        let dq_y_span = ((m - 1) * ld + n) * 4;
        ctx.gemm_dq(
            &stream,
            QuantType::Q5K,
            GemmDqTypedCall {
                w: w_buf.range(0, w_host.len()).expect("dq w"),
                x: x_buf
                    .range(0, ((m - 1) * row_stride + k) * 4)
                    .expect("dq x"),
                y: dq_buf.range(col_off * 4, dq_y_span).expect("dq y"),
                k,
                rows: n,
                ncols: m,
                x_col_stride: row_stride,
                y_col_stride: ld,
                x_f32: true,
            },
        )
        .unwrap_or_else(|e| panic!("gemm_dq Q5K case {ci} failed: {e:?}"));
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(
            dst_bytes[dst_total..].iter().all(|&b| b == POISON),
            "Q5K case {ci}: dst canary corrupted"
        );
        let y_tail = testkit::read_bytes(&ctx, &y_buf, y_need + CANARY).split_off(y_need);
        assert!(
            y_tail.iter().all(|&b| b == POISON),
            "Q5K case {ci}: y canary corrupted"
        );
        let fixup_tail =
            testkit::read_bytes(&ctx, &fixup, fixup_bytes + CANARY).split_off(fixup_bytes);
        assert!(
            fixup_tail.iter().all(|&b| b == POISON),
            "Q5K case {ci}: fixup canary corrupted"
        );

        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let dq_bytes = testkit::read_bytes(&ctx, &dq_buf, dst_total);
        let dq_f32 = testkit::floats(&dq_bytes);
        let mut got = Vec::with_capacity(m * n);
        let mut got_dq = Vec::with_capacity(m * n);
        for j in 0..m {
            for i in 0..ld {
                let v = dst_f32[j * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "Q5K case {ci}: non-finite dst[{j}][{i}]={v}");
                    got.push(f64::from(v));
                    got_dq.push(f64::from(dq_f32[j * ld + i]));
                } else {
                    assert_eq!(
                        v.to_bits(),
                        0xffff_ffff,
                        "Q5K case {ci}: wrote outside slice at dst[{j}][{i}]"
                    );
                }
            }
        }

        let want_fp64 = reference_fp64(GemmQType::Q5K, &w_host, &x_host, row_stride, n, k, m, None);
        let err_fp64 = energy_nmse(&got, &want_fp64);
        let err_vs_dq = energy_nmse(&got, &got_dq);
        assert!(
            err_fp64 < 5e-4,
            "Q5K case {ci} (k={k}, n={n}, m={m}): FP64 NMSE {err_fp64:.3e} >= 5e-4"
        );
        assert!(
            err_vs_dq < 5e-4,
            "Q5K case {ci} (k={k}, n={n}, m={m}): gemm_dq parity NMSE {err_vs_dq:.3e} >= 5e-4"
        );
    }
}

struct CompactDigest {
    ty: GemmQType,
    k: usize,
    n: usize,
    m: usize,
    ne: usize,
    hash: u64,
}

fn compute_codebook_compact_digests(verify_fp64: bool) -> Option<Vec<CompactDigest>> {
    let (ctx, stream, _, _, _) =
        open_ampere("gemm_q_codebook_mmid_compact_matches_rollback_bitwise_and_fp64")?;
    const CANARY: usize = 256;
    const POISON: u8 = 0xFF;

    // Cover all four compact dispatch regimes plus fallback and edge cases:
    //   - Regime 1 (m <= 16 / tc <= 8*ne -> 64x16)
    //   - rows < 128 fallback guard (n = 96 -> legacy 64x16)
    //   - Regime 2 (tc = 16*ne -> 128x32 1raw_2x) at n_steps = 1 (k = 256) and multi-step (k = 512)
    //   - Regime 3 (tc = 32*ne -> 128x64 1raw_1x/1raw_2x) at n_steps = 1 (k = 256) and
    //     n_steps = 3 (k = 768, back-to-back need_raw / cp_async_wait<1>() cycles) with
    //     non-multiple-of-128 rows (n = 197) exercising both safe_bulk=true and safe_bulk=false
    //   - Regime 4 (tc = 100*ne > 96*ne -> selective 128x64 vs 128x128)
    //   - K=128 extras: n_steps = 1 (k = 128) on 128x32 and 128x64, plus odd n_steps = 3 (k = 384)
    let k256_cases: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (16, 8, 2, 133, 256, 144, 4),
        (64, 8, 2, 96, 256, 104, 4),
        (64, 8, 2, 133, 256, 144, 4),
        (64, 8, 2, 133, 512, 144, 4),
        (128, 8, 2, 197, 256, 208, 4),
        (128, 8, 2, 197, 768, 208, 4),
        (200, 4, 2, 192, 512, 200, 4),
    ];
    let k128_extra: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (64, 8, 2, 140, 128, 148, 4),
        (128, 8, 2, 140, 128, 148, 4),
        (64, 4, 2, 140, 384, 148, 4),
    ];
    let all_types = [
        GemmQType::Iq4Nl,
        GemmQType::Q20,
        GemmQType::Iq4Xs,
        GemmQType::Iq3Xxs,
        GemmQType::Iq3S,
        GemmQType::Iq2Xxs,
        GemmQType::Iq2Xs,
        GemmQType::Iq2S,
        GemmQType::Iq1S,
        GemmQType::Iq1M,
        GemmQType::Mxfp4,
        GemmQType::Q40,
        GemmQType::Q3K,
    ];

    let mut digests = Vec::new();
    for &ty in &all_types {
        let is_k128 = matches!(
            ty,
            GemmQType::Iq4Nl | GemmQType::Q20 | GemmQType::Mxfp4 | GemmQType::Q40
        );
        let cases: Vec<_> = if is_k128 {
            k256_cases
                .iter()
                .chain(k128_extra.iter())
                .copied()
                .collect()
        } else {
            k256_cases.to_vec()
        };
        for (ci, &(m, ne, top_k, n, k, ld, col_off)) in cases.iter().enumerate() {
            let shape = GemmQIdsShape {
                n_experts: ne,
                m,
                top_k,
            };
            let tc = shape.total_cols();
            let row_stride = k + 16;
            let seed_base = 0x7A00_0001u64 + (ty.ggml() as u64) * 1009 + (ci as u64) * 97;
            let raw_ids = make_skewed_router_ids(shape, seed_base);
            let (guarded_ids, _, _, _, _) = host_guard_and_sort(shape, &raw_ids);
            let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
            let ids_g_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
            let ids_src1_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
            let ids_dst_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
            let bounds_buf = testkit::upload_filled(&ctx, 0xA5, (ne + 1) * 4);
            let built = ctx
                .gemm_q_build_ids(
                    &stream,
                    GemmQBuildIdsCall {
                        shape,
                        ids: ids_buf.range(0, tc * 4).expect("ids"),
                        ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                        ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                        ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                        expert_bounds: bounds_buf.range(0, (ne + 1) * 4).expect("bounds"),
                        status: None,
                    },
                )
                .expect("build_ids");

            let x = make_activations(m, k, row_stride, seed_base + 11);
            let x_buf = testkit::upload_f32(&ctx, &x);
            let y_need = gemm_q_grouped_act_bytes(k, tc).expect("grouped act bytes");
            let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
            ctx.gemm_q_quantize_gather(
                &stream,
                &built,
                GemmQQuantizeGatherCall {
                    k,
                    row_stride,
                    x_div: top_k,
                    src_rows: m,
                    x: x_buf.range(0, x_buf.bytes()).expect("x"),
                    y: y_buf.range(0, y_need).expect("y"),
                },
            )
            .expect("quantize_gather");

            let one_e = ty.weight_bytes(n, k).expect("one expert bytes");
            let expert_stride = one_e.next_multiple_of(16);
            let mut w_stack = vec![0u8; (ne - 1) * expert_stride + one_e];
            for e in 0..ne {
                let w_e = make_weights(ty, n, k, seed_base + 31 + e as u64 * 17);
                let off = e * expert_stride;
                w_stack[off..off + one_e].copy_from_slice(&w_e);
            }
            let w_buf = testkit::upload_bytes(&ctx, &w_stack);
            let dst_total = tc * ld * 4;
            let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);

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
                    y_scale: None,
                },
            )
            .unwrap_or_else(|e| panic!("compact mmid {ty:?} case {ci} failed: {e:?}"));
            stream.synchronize().expect("sync");

            let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
            assert!(
                dst_bytes[dst_total..].iter().all(|&b| b == POISON),
                "compact mmid {ty:?} case {ci}: dst canary corrupted"
            );
            let y_tail = testkit::read_bytes(&ctx, &y_buf, y_need + CANARY).split_off(y_need);
            assert!(
                y_tail.iter().all(|&b| b == POISON),
                "compact mmid {ty:?} case {ci}: y canary corrupted"
            );

            let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut got = if verify_fp64 {
                Vec::with_capacity(tc * n)
            } else {
                Vec::new()
            };
            for slot in 0..tc {
                for i in 0..ld {
                    let v = dst_f32[slot * ld + i];
                    if (col_off..col_off + n).contains(&i) {
                        assert!(
                            v.is_finite(),
                            "compact mmid {ty:?} case {ci}: non-finite dst[{slot}][{i}]={v}"
                        );
                        for b in v.to_bits().to_le_bytes() {
                            hash ^= u64::from(b);
                            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                        }
                        if verify_fp64 {
                            got.push(f64::from(v));
                        }
                    } else {
                        assert_eq!(
                            v.to_bits(),
                            0xffff_ffff,
                            "compact mmid {ty:?} case {ci}: wrote outside slice at dst[{slot}][{i}]"
                        );
                    }
                }
            }

            if verify_fp64 {
                let want = reference_mmid_fp64(
                    ty,
                    &w_stack,
                    expert_stride,
                    &x,
                    row_stride,
                    top_k,
                    &guarded_ids,
                    n,
                    k,
                    ne,
                    None,
                );
                let err = energy_nmse(&got, &want);
                assert!(
                    err < 5e-4,
                    "compact mmid {ty:?} case {ci} (k={k}, n={n}, m={m}, ne={ne}): FP64 NMSE {err:.3e} >= 5e-4"
                );
            }
            digests.push(CompactDigest {
                ty,
                k,
                n,
                m,
                ne,
                hash,
            });
        }
    }
    Some(digests)
}

#[test]
fn gemm_q_codebook_mmid_compact_matches_rollback_bitwise_and_fp64() {
    const CHILD_FLAG: &str = "GEMM_Q_CB_COMPACT_ROLLBACK_CHILD";
    const ROLLBACK_ENV: &str = "FIFI_CUDA_GEMM_Q_CODEBOOK_COMPACT";

    if std::env::var_os(CHILD_FLAG).is_some() {
        let Some(digests) = compute_codebook_compact_digests(false) else {
            return;
        };
        for d in digests {
            println!(
                "CB_COMPACT_DIGEST:{}:{}:{}:{}:{}:{:016x}",
                d.ty.ggml(),
                d.k,
                d.n,
                d.m,
                d.ne,
                d.hash
            );
        }
        return;
    }

    let Some(parent_digests) = compute_codebook_compact_digests(true) else {
        return;
    };

    let exe = std::env::current_exe().expect("current test exe");
    let test_path = format!(
        "{}::gemm_q_codebook_mmid_compact_matches_rollback_bitwise_and_fp64",
        module_path!()
            .split_once("::")
            .expect("crate-qualified module path")
            .1
    );
    let mut cmd = std::process::Command::new(exe);
    cmd.args([&test_path, "--exact", "--nocapture", "--test-threads=1"]);
    cmd.env(CHILD_FLAG, "1");
    // Always compare explicit compact (=1) against explicit legacy rollback (=0) regardless of
    // whether the host card defaults compact on (sm_86) or off (sm_89 / other sm_80+).
    if std::env::var(ROLLBACK_ENV).ok().as_deref() == Some("1") {
        cmd.env(ROLLBACK_ENV, "0");
    } else if std::env::var(ROLLBACK_ENV).ok().as_deref() == Some("0") {
        cmd.env(ROLLBACK_ENV, "1");
    } else {
        let cc = CudaContext::new()
            .expect("cuda context")
            .device_attributes()
            .expect("device attributes")
            .compute_capability;
        if cc == (8, 6) {
            cmd.env(ROLLBACK_ENV, "0");
        } else {
            cmd.env(ROLLBACK_ENV, "1");
        }
    }
    let output = cmd.output().expect("spawn compact rollback child");
    assert!(
        output.status.success(),
        "compact rollback child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let child_digests: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("CB_COMPACT_DIGEST:"))
        .collect();
    assert_eq!(
        child_digests.len(),
        parent_digests.len(),
        "expected {} digests from compact rollback child, got {}:\n{stdout}",
        parent_digests.len(),
        child_digests.len()
    );
    for (d, &got_line) in parent_digests.iter().zip(&child_digests) {
        let want_line = format!(
            "CB_COMPACT_DIGEST:{}:{}:{}:{}:{}:{:016x}",
            d.ty.ggml(),
            d.k,
            d.n,
            d.m,
            d.ne,
            d.hash
        );
        assert_eq!(
            got_line, want_line,
            "codebook compact vs rollback=0 bitwise mismatch for {:?} k={} n={} m={} ne={}",
            d.ty, d.k, d.n, d.m, d.ne
        );
    }
}

fn verify_effective_cb_dispatch_in_current_env(expect_compact: bool) {
    use crate::kernels::cuda::native::prefill::gemm_q::gemm_q_codebook_mmid_tile;

    const TILE_64X16: i32 = 1;
    const TILE_64X32: i32 = 2;
    const TILE_64X64: i32 = 3;
    const TILE_128X128: i32 = 4;
    const TILE_128X32_COMPACT: i32 = 5;
    const TILE_128X64_COMPACT: i32 = 6;

    let Some((ctx, stream, _fixup, _fixup_bytes, _sm)) =
        open_ampere("gemm_q_codebook_compact_effective_dispatch_under_zero_overrides")
    else {
        return;
    };
    let cc = ctx
        .device_attributes()
        .expect("device attributes")
        .compute_capability;

    let promoted_all = [
        GemmQType::Iq4Nl,
        GemmQType::Q20,
        GemmQType::Iq4Xs,
        GemmQType::Iq3Xxs,
        GemmQType::Iq3S,
        GemmQType::Iq2Xxs,
        GemmQType::Iq2Xs,
        GemmQType::Mxfp4,
        GemmQType::Q40,
        GemmQType::Q3K,
    ];
    let promoted_large_tc = [
        GemmQType::Iq4Nl,
        GemmQType::Q20,
        GemmQType::Iq3Xxs,
        GemmQType::Iq2Xxs,
    ];
    let large_lut_legacy = [GemmQType::Iq2S, GemmQType::Iq1S, GemmQType::Iq1M];

    // 1. Quantization and matrix-geometry eligibility across all 10 codebook formats.
    for &ty in &promoted_all {
        // rows < 128 guard always retains legacy 64x64 (tc=48*ne > 32*ne, <= 96*ne).
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 96, 8, 384, 64),
            TILE_64X64,
            "{ty:?} rows<128 must keep legacy 64x64 (cc={cc:?}, compact={expect_compact})"
        );
        // m <= 16 small-token regime always uses 64x16.
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 32, 16),
            TILE_64X16,
            "{ty:?} m<=16 must use 64x16"
        );
        // Medium-small regime (m=32, tc=20*ne in (16*ne, 24*ne]): 128x32 compact vs legacy 64x32.
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 160, 32),
            if expect_compact {
                TILE_128X32_COMPACT
            } else {
                TILE_64X32
            },
            "{ty:?} m=32 tc=20*ne dispatch mismatch (cc={cc:?}, compact={expect_compact})"
        );
        // Exact crossover boundary tc == 24*ne (m=64, tc=192): compact selects 128x32,
        // while legacy stays on 64x32 (tc <= 32*ne).
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 192, 64),
            if expect_compact {
                TILE_128X32_COMPACT
            } else {
                TILE_64X32
            },
            "{ty:?} exact tc==24*ne boundary dispatch mismatch (cc={cc:?}, compact={expect_compact})"
        );
        // Exact crossover boundary tc == 32*ne (m=64, tc=256): compact upgrades to 128x64
        // (tc > 24*ne), while legacy and rows<128 stay on 64x32 (tc <= 32*ne).
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 96, 8, 256, 64),
            TILE_64X32,
            "{ty:?} rows<128 at exact tc==32*ne boundary must stay on legacy 64x32"
        );
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 256, 64),
            if expect_compact {
                TILE_128X64_COMPACT
            } else {
                TILE_64X32
            },
            "{ty:?} exact tc==32*ne crossover dispatch mismatch (cc={cc:?}, compact={expect_compact})"
        );
        // Medium interior regime (m=64, tc=48*ne in (32*ne, 96*ne]): 128x64 compact vs legacy 64x64.
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 384, 64),
            if expect_compact {
                TILE_128X64_COMPACT
            } else {
                TILE_64X64
            },
            "{ty:?} m=64 tc=48*ne dispatch mismatch (cc={cc:?}, compact={expect_compact})"
        );
        // Large-tc regime (m=200, tc=100*ne > 96*ne): selective 128x64 vs 128x128.
        let want_large = if expect_compact && promoted_large_tc.contains(&ty) {
            TILE_128X64_COMPACT
        } else {
            TILE_128X128
        };
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 4, 400, 200),
            want_large,
            "{ty:?} large-tc dispatch mismatch (cc={cc:?}, compact={expect_compact})"
        );
    }

    // Large-LUT types (>= 8 KiB) must ALWAYS stay on legacy tiles even when compact is enabled.
    for &ty in &large_lut_legacy {
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 160, 32),
            TILE_64X32,
            "{ty:?} large-LUT must never enter 128x32 compact"
        );
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 256, 64),
            TILE_64X32,
            "{ty:?} large-LUT at exact tc==32*ne crossover must keep legacy 64x32"
        );
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 8, 384, 64),
            TILE_64X64,
            "{ty:?} large-LUT must never enter 128x64 compact"
        );
        assert_eq!(
            gemm_q_codebook_mmid_tile(ty, 192, 4, 400, 200),
            TILE_128X128,
            "{ty:?} large-LUT must keep 128x128 at large tc"
        );
    }

    // Non-codebook type must report invalid (0).
    assert_eq!(
        gemm_q_codebook_mmid_tile(GemmQType::Q5K, 192, 8, 256, 64),
        0
    );

    // 2. Under zero overrides, verify combined qualified defaults stay active with no silent
    //    fallback and execute live grouped MMID across compact codebook, large-LUT fallback,
    //    Q5_K, and NVFP4 on the same stream.
    if std::env::var_os("FIFI_CUDA_GEMM_Q_CODEBOOK").is_none()
        && std::env::var_os("FIFI_CUDA_GEMM_Q_CODEBOOK_COMPACT").is_none()
    {
        assert!(super::codebook_prefill_enabled());
        assert!(super::q5k_prefill_enabled());
        assert_eq!(super::sub256_prefill_enabled(&ctx), cc == (8, 6));

        let (m, ne, top_k, n, k, ld) = (64usize, 4usize, 2usize, 144usize, 256usize, 152usize);
        let shape = GemmQIdsShape {
            n_experts: ne,
            m,
            top_k,
        };
        let tc = shape.total_cols();
        let row_stride = k + 16;
        let seed_base = 0x0D15_EA5Eu64;
        let raw_ids = make_skewed_router_ids(shape, seed_base);
        let (guarded_ids, _, _, _, _) = host_guard_and_sort(shape, &raw_ids);
        let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&raw_ids));
        let ids_g_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
        let ids_src1_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
        let ids_dst_buf = testkit::upload_filled(&ctx, 0xA5, tc * 4);
        let bounds_buf = testkit::upload_filled(&ctx, 0xA5, (ne + 1) * 4);
        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf.range(0, (ne + 1) * 4).expect("bounds"),
                    status: None,
                },
            )
            .expect("build_ids");

        let x = make_activations(m, k, row_stride, seed_base + 11);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("grouped act bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div: top_k,
                src_rows: m,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("quantize_gather");

        for &ty in &[
            GemmQType::Iq4Xs,
            GemmQType::Iq3Xxs,
            GemmQType::Iq2S,
            GemmQType::Q5K,
            GemmQType::Nvfp4,
        ] {
            let one_e = ty.weight_bytes(n, k).expect("one expert bytes");
            let expert_stride = one_e.next_multiple_of(16);
            let mut w_stack = vec![0u8; (ne - 1) * expert_stride + one_e];
            for e in 0..ne {
                let w_e = make_weights(
                    ty,
                    n,
                    k,
                    seed_base + 31 + (ty.ggml() as u64) * 97 + e as u64,
                );
                let off = e * expert_stride;
                w_stack[off..off + one_e].copy_from_slice(&w_e);
            }
            let w_buf = testkit::upload_bytes(&ctx, &w_stack);
            let dst_total = tc * ld * 4;
            let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
            ctx.gemm_q_mmid(
                &stream,
                &built,
                GemmQMmidCall {
                    ty,
                    k,
                    n,
                    expert_stride,
                    ld,
                    col_off: 0,
                    w: w_buf.range(0, w_stack.len()).expect("w"),
                    y: y_buf.range(0, y_need).expect("y"),
                    dst: dst_buf.range(0, dst_total).expect("dst"),
                    y_scale: None,
                },
            )
            .expect("zero-override combined gemm_q_mmid");
            stream.synchronize().expect("sync");

            let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total);
            let dst_f32 = testkit::floats(&dst_bytes);
            let mut got = Vec::with_capacity(tc * n);
            for slot in 0..tc {
                for i in 0..n {
                    got.push(f64::from(dst_f32[slot * ld + i]));
                }
            }
            assert!(
                got.iter().all(|v| v.is_finite()),
                "non-finite output under zero-override dispatch for {ty:?}"
            );
            let want = reference_mmid_fp64(
                ty,
                &w_stack,
                expert_stride,
                &x,
                row_stride,
                top_k,
                &guarded_ids,
                n,
                k,
                ne,
                None,
            );
            let err = energy_nmse(&got, &want);
            assert!(
                err < 5e-4,
                "zero-override combined {ty:?} FP64 NMSE {err:.3e} >= 5e-4"
            );
        }
    }
}

#[test]
fn gemm_q_codebook_compact_effective_dispatch_under_zero_overrides() {
    const MODE_ENV: &str = "GEMM_Q_CB_COMPACT_DISPATCH_CHILD";
    const SWITCH_ENV: &str = "FIFI_CUDA_GEMM_Q_CODEBOOK_COMPACT";

    if let Ok(mode) = std::env::var(MODE_ENV) {
        let Some((ctx, _, _, _, _)) =
            open_ampere("gemm_q_codebook_compact_effective_dispatch_under_zero_overrides")
        else {
            return;
        };
        let cc = ctx
            .device_attributes()
            .expect("device attributes")
            .compute_capability;
        let expect_compact = match mode.as_str() {
            "unset" => cc == (8, 6),
            "rollback" => false,
            "optin" => cc >= (8, 0),
            other => panic!("unexpected dispatch mode: {other}"),
        };
        verify_effective_cb_dispatch_in_current_env(expect_compact);
        return;
    }

    if open_ampere("gemm_q_codebook_compact_effective_dispatch_under_zero_overrides").is_none() {
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let test_path = format!(
        "{}::gemm_q_codebook_compact_effective_dispatch_under_zero_overrides",
        module_path!()
            .split_once("::")
            .expect("crate-qualified module path")
            .1
    );

    for mode in ["unset", "rollback", "optin"] {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args([&test_path, "--exact", "--nocapture", "--test-threads=1"]);
        // Strip every FIFI_* optimization switch from the child process environment first.
        for (k, _) in std::env::vars_os() {
            if let Some(s) = k.to_str()
                && s.starts_with("FIFI_")
            {
                cmd.env_remove(&k);
            }
        }
        cmd.env(MODE_ENV, mode);
        match mode {
            "unset" => {}
            "rollback" => {
                cmd.env(SWITCH_ENV, "0");
            }
            "optin" => {
                cmd.env(SWITCH_ENV, "1");
            }
            _ => unreachable!(),
        }
        let output = cmd.output().expect("spawn dispatch child");
        assert!(
            output.status.success(),
            "effective dispatch child mode={mode} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[test]
fn gemm_q_k64_codebook_dense_and_mmid_match_fp64() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_k64_codebook_dense_and_mmid_match_fp64")
    else {
        return;
    };
    let poison_fixup = vec![POISON; fixup_bytes];
    let cases: &[(GemmQType, usize, usize, usize)] = &[
        (GemmQType::Iq4Nl, 64, 71, 13),
        (GemmQType::Iq4Nl, 192, 131, 48),
        (GemmQType::Iq4Nl, 1856, 131, 97),
        (GemmQType::Q40, 64, 67, 15),
        (GemmQType::Q40, 192, 133, 48),
        (GemmQType::Q20, 64, 67, 15),
        (GemmQType::Q20, 192, 129, 48),
        (GemmQType::Q20, 192, 133, 48),
        (GemmQType::Mxfp4, 64, 67, 15),
        (GemmQType::Mxfp4, 192, 133, 48),
    ];
    for (ci, &(ty, k, n, m)) in cases.iter().enumerate() {
        let row_stride = k + 4;
        let col_off = 3usize;
        let ld = n + 9;
        let x = make_activations(m, k, row_stride, 0x7100_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_act_bytes(k, m).expect("k64 cb act_bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize(
            &stream,
            GemmQQuantizeCall {
                k,
                row_stride,
                m,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .unwrap_or_else(|e| panic!("k64 cb dense quantize {ty:?} k={k}: {e:?}"));

        let w_host = make_weights(ty, n, k, 0x7200_0001 + ci as u64 * 29);
        let w_buf = testkit::upload_bytes(&ctx, &w_host);
        let dst_total = m * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
        fixup
            .write_at(&stream, 0, &poison_fixup)
            .expect("poison fixup");
        ctx.gemm_q_dense(
            &stream,
            GemmQDenseCall {
                ty,
                k,
                n,
                m,
                ld,
                col_off,
                w: w_buf.range(0, w_host.len()).expect("w"),
                y: y_buf.range(0, y_need).expect("y"),
                dst: dst_buf.range(0, dst_total).expect("dst"),
                fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                y_scale: None,
            },
        )
        .unwrap_or_else(|e| panic!("k64 cb dense {ty:?} k={k}: {e:?}"));
        stream.synchronize().expect("sync");
        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(m * n);
        for j in 0..m {
            for i in 0..ld {
                let v = dst_f32[j * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "k64 cb dense {ty:?} k={k}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_fp64(ty, &w_host, &x, row_stride, n, k, m, None);
        let err = energy_nmse(&got, &want);
        assert!(
            err < 5e-4,
            "k64 cb dense {ty:?} k={k} m={m}: NMSE {err:.3e} >= 5e-4"
        );
    }

    let mmid_cases: &[(GemmQType, usize, usize, usize, usize, usize)] = &[
        (GemmQType::Iq4Nl, 64, 71, 6, 37, 2),
        (GemmQType::Iq4Nl, 192, 131, 6, 80, 2),
        (GemmQType::Iq4Nl, 1856, 131, 8, 96, 4),
        (GemmQType::Q40, 64, 71, 6, 37, 2),
        (GemmQType::Q40, 192, 131, 6, 80, 2),
        (GemmQType::Q20, 64, 71, 6, 37, 2),
        (GemmQType::Q20, 192, 129, 6, 80, 2),
        (GemmQType::Q20, 192, 133, 6, 80, 2),
        (GemmQType::Mxfp4, 64, 71, 6, 37, 2),
        (GemmQType::Mxfp4, 192, 131, 6, 80, 2),
    ];
    for (ci, &(ty, k, n, n_experts, m, top_k)) in mmid_cases.iter().enumerate() {
        let shape = GemmQIdsShape {
            n_experts,
            m,
            top_k,
        };
        let tc = shape.total_cols();
        let col_off = 3usize;
        let ld = n + 9;
        let row_stride = k + 4;
        let mut state = 0x7300_0001u64 + ci as u64;
        let mut ids_host = vec![0i32; tc];
        for tok in 0..m {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let base = ((state >> 32) as usize) % n_experts;
            for s in 0..top_k {
                ids_host[tok * top_k + s] = ((base + s) % n_experts) as i32;
            }
        }
        let ids_buf = testkit::upload_bytes(
            &ctx,
            &ids_host
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        let ids_g_buf = ctx.allocate(tc * 4).expect("ids_g");
        let ids_src1_buf = ctx.allocate(tc * 4).expect("ids_src1");
        let ids_dst_buf = ctx.allocate(tc * 4).expect("ids_dst");
        let bounds_buf = ctx.allocate((n_experts + 1) * 4).expect("bounds");
        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf.range(0, (n_experts + 1) * 4).expect("bounds"),
                    status: None,
                },
            )
            .expect("k64 cb build_ids");

        let x = make_activations(tc, k, row_stride, 0x7400_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("k64 cb grouped act");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div: 1,
                src_rows: tc,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .unwrap_or_else(|e| panic!("k64 cb quantize_gather {ty:?} k={k}: {e:?}"));

        let one_e = ty.weight_bytes(n, k).expect("one expert");
        let expert_stride = one_e.next_multiple_of(16) + 32;
        let mut w_stack = vec![0u8; (n_experts - 1) * expert_stride + one_e];
        for e in 0..n_experts {
            let w_e = make_weights(ty, n, k, 0x7500_0001 + ci as u64 * 101 + e as u64 * 17);
            let off = e * expert_stride;
            w_stack[off..off + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_total = tc * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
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
                y_scale: None,
            },
        )
        .unwrap_or_else(|e| panic!("k64 cb mmid {ty:?} k={k}: {e:?}"));
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(tc * n);
        for slot in 0..tc {
            for i in 0..ld {
                let v = dst_f32[slot * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "k64 cb mmid {ty:?} k={k}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_mmid_fp64(
            ty,
            &w_stack,
            expert_stride,
            &x,
            row_stride,
            1,
            &ids_host,
            n,
            k,
            n_experts,
            None,
        );
        let err = energy_nmse(&got, &want);
        assert!(
            err < 5e-4,
            "k64 cb mmid {ty:?} k={k} m={m}: NMSE {err:.3e} >= 5e-4"
        );
    }
}

#[test]
fn gemm_q_codebook_half_n_boundaries_match_fp64() {
    use crate::kernels::cuda::native::prefill::gemm_q::gemm_q_codebook_mmid_tile;

    let Some((ctx, stream, _fixup, _fixup_bytes, _nsm)) =
        open_ampere("gemm_q_codebook_half_n_boundaries_match_fp64")
    else {
        return;
    };
    let cc = ctx
        .device_attributes()
        .expect("device attributes")
        .compute_capability;
    let cases: &[(GemmQType, usize, usize, &[usize], i32)] = &[
        (GemmQType::Iq4Nl, 128, 128, &[1, 16, 17], 5),
        (GemmQType::Iq4Nl, 128, 128, &[1, 32, 33, 62], 6),
        (GemmQType::Iq3S, 128, 256, &[1, 64, 65, 256], 4),
    ];
    for (ci, &(ty, n, k, counts, want_sm86_tile)) in cases.iter().enumerate() {
        let n_experts = counts.len();
        let m: usize = counts.iter().sum();
        let shape = GemmQIdsShape {
            n_experts,
            m,
            top_k: 1,
        };
        let tc = shape.total_cols();
        if cc == (8, 6) && std::env::var_os("FIFI_CUDA_GEMM_Q_CODEBOOK_COMPACT").is_none() {
            assert_eq!(
                gemm_q_codebook_mmid_tile(ty, n, n_experts, tc, m),
                want_sm86_tile,
                "unexpected tile for {ty:?} counts={counts:?}"
            );
        }
        let mut ids_host = Vec::with_capacity(tc);
        for (e, &cnt) in counts.iter().enumerate() {
            ids_host.extend(std::iter::repeat_n(e as i32, cnt));
        }
        let ids_buf = testkit::upload_bytes(
            &ctx,
            &ids_host
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        let ids_g_buf = ctx.allocate(tc * 4).expect("ids_g");
        let ids_src1_buf = ctx.allocate(tc * 4).expect("ids_src1");
        let ids_dst_buf = ctx.allocate(tc * 4).expect("ids_dst");
        let bounds_buf = ctx.allocate((n_experts + 1) * 4).expect("bounds");
        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf.range(0, (n_experts + 1) * 4).expect("bounds"),
                    status: None,
                },
            )
            .expect("half_n build_ids");

        let row_stride = k + 4;
        let col_off = 2usize;
        let ld = n + 6;
        let x = make_activations(tc, k, row_stride, 0x8100_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("half_n grouped act");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div: 1,
                src_rows: tc,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("half_n quantize_gather");

        let one_e = ty.weight_bytes(n, k).expect("one expert");
        let expert_stride = one_e.next_multiple_of(16) + 16;
        let mut w_stack = vec![0u8; (n_experts - 1) * expert_stride + one_e];
        for e in 0..n_experts {
            let w_e = make_weights(ty, n, k, 0x8200_0001 + ci as u64 * 97 + e as u64 * 13);
            let off = e * expert_stride;
            w_stack[off..off + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_total = tc * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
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
                y_scale: None,
            },
        )
        .expect("half_n mmid");
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(tc * n);
        for slot in 0..tc {
            for i in 0..ld {
                let v = dst_f32[slot * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "half_n {ty:?} counts={counts:?}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_mmid_fp64(
            ty,
            &w_stack,
            expert_stride,
            &x,
            row_stride,
            1,
            &ids_host,
            n,
            k,
            n_experts,
            None,
        );
        let err = energy_nmse(&got, &want);
        assert!(
            err < 5e-4,
            "half_n {ty:?} counts={counts:?}: NMSE {err:.3e} >= 5e-4"
        );
    }
}

#[test]
fn gemm_q_q2k_stays_default_off_and_validates_geometry() {
    assert_eq!(GemmQType::of(QuantType::Q2K), None);
    assert_eq!(GemmQType::of_codebook(QuantType::Q2K), None);
    assert_eq!(GemmQType::of_prefill(QuantType::Q2K), None);
    assert!(GemmQType::ALL.contains(&GemmQType::Q2K));
    assert_eq!(GemmQType::Q2K.ggml(), 10);
    assert_eq!(GemmQType::Q2K.block_values(), 256);
    assert_eq!(GemmQType::Q2K.block_bytes(), 84);
    assert_eq!(GemmQType::Q2K.k_grid(), 256);
    assert_eq!(GemmQType::Q2K.weight_bytes(131, 512), Some(131 * 2 * 84));
    assert_eq!(GemmQType::Q2K.weight_bytes(131, 128), None);
    assert!(
        d_refusal(check_dense_rules(GemmQType::Q2K, 128, 64, 16, 64, 0, false))
            .contains("gemm_q: K")
    );
}

#[test]
fn gemm_q_q2k_dense_and_mmid_match_fp64() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_q2k_dense_and_mmid_match_fp64")
    else {
        return;
    };
    let poison_fixup = vec![POISON; fixup_bytes];
    let dense_cases: &[(usize, usize, usize)] = &[(256, 71, 13), (512, 131, 32), (1024, 193, 97)];
    for (ci, &(k, n, m)) in dense_cases.iter().enumerate() {
        let row_stride = k + 4;
        let col_off = 3usize;
        let ld = n + 9;
        let x = make_activations(m, k, row_stride, 0x8100_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_act_bytes(k, m).expect("q2k act_bytes");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize(
            &stream,
            GemmQQuantizeCall {
                k,
                row_stride,
                m,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("q2k dense quantize");

        let w_host = make_weights(GemmQType::Q2K, n, k, 0x8200_0001 + ci as u64 * 29);
        let w_buf = testkit::upload_bytes(&ctx, &w_host);
        let dst_total = m * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
        fixup
            .write_at(&stream, 0, &poison_fixup)
            .expect("poison fixup");
        ctx.gemm_q_dense(
            &stream,
            GemmQDenseCall {
                ty: GemmQType::Q2K,
                k,
                n,
                m,
                ld,
                col_off,
                w: w_buf.range(0, w_host.len()).expect("w"),
                y: y_buf.range(0, y_need).expect("y"),
                dst: dst_buf.range(0, dst_total).expect("dst"),
                fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                y_scale: None,
            },
        )
        .expect("q2k dense");
        stream.synchronize().expect("sync");
        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(m * n);
        for j in 0..m {
            for i in 0..ld {
                let v = dst_f32[j * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "q2k dense k={k} m={m}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_fp64(GemmQType::Q2K, &w_host, &x, row_stride, n, k, m, None);
        let err = energy_nmse(&got, &want);
        assert!(err < 5e-4, "q2k dense k={k} m={m}: NMSE {err:.3e} >= 5e-4");
    }

    let mmid_cases: &[(usize, usize, usize, usize, usize)] = &[
        (256, 71, 6, 37, 2),
        (512, 131, 6, 80, 2),
        (512, 131, 8, 96, 4),
    ];
    for (ci, &(k, n, n_experts, m, top_k)) in mmid_cases.iter().enumerate() {
        let shape = GemmQIdsShape {
            n_experts,
            m,
            top_k,
        };
        let tc = shape.total_cols();
        let col_off = 3usize;
        let ld = n + 9;
        let row_stride = k + 4;
        let ids_host = make_skewed_router_ids(shape, 0x8300_0001 + ci as u64);
        let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&ids_host));
        let ids_g_buf = ctx.allocate(tc * 4).expect("ids_g");
        let ids_src1_buf = ctx.allocate(tc * 4).expect("ids_src1");
        let ids_dst_buf = ctx.allocate(tc * 4).expect("ids_dst");
        let bounds_buf = ctx.allocate((n_experts + 1) * 4).expect("bounds");
        let built = ctx
            .gemm_q_build_ids(
                &stream,
                GemmQBuildIdsCall {
                    shape,
                    ids: ids_buf.range(0, tc * 4).expect("ids"),
                    ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                    ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                    ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                    expert_bounds: bounds_buf.range(0, (n_experts + 1) * 4).expect("bounds"),
                    status: None,
                },
            )
            .expect("q2k build_ids");

        let x = make_activations(tc, k, row_stride, 0x8400_0001 + ci as u64);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let y_need = gemm_q_grouped_act_bytes(k, tc).expect("q2k grouped act");
        let y_buf = testkit::upload_filled(&ctx, POISON, y_need + CANARY);
        ctx.gemm_q_quantize_gather(
            &stream,
            &built,
            GemmQQuantizeGatherCall {
                k,
                row_stride,
                x_div: 1,
                src_rows: tc,
                x: x_buf.range(0, x_buf.bytes()).expect("x"),
                y: y_buf.range(0, y_need).expect("y"),
            },
        )
        .expect("q2k quantize_gather");

        let one_e = GemmQType::Q2K.weight_bytes(n, k).expect("one expert");
        let expert_stride = one_e.next_multiple_of(16) + 32;
        let mut w_stack = vec![0u8; (n_experts - 1) * expert_stride + one_e];
        for e in 0..n_experts {
            let w_e = make_weights(
                GemmQType::Q2K,
                n,
                k,
                0x8500_0001 + ci as u64 * 101 + e as u64 * 17,
            );
            let off = e * expert_stride;
            w_stack[off..off + one_e].copy_from_slice(&w_e);
        }
        let w_buf = testkit::upload_bytes(&ctx, &w_stack);
        let dst_total = tc * ld * 4;
        let dst_buf = testkit::upload_filled(&ctx, POISON, dst_total + CANARY);
        ctx.gemm_q_mmid(
            &stream,
            &built,
            GemmQMmidCall {
                ty: GemmQType::Q2K,
                k,
                n,
                expert_stride,
                ld,
                col_off,
                w: w_buf.range(0, w_stack.len()).expect("w"),
                y: y_buf.range(0, y_need).expect("y"),
                dst: dst_buf.range(0, dst_total).expect("dst"),
                y_scale: None,
            },
        )
        .expect("q2k mmid");
        stream.synchronize().expect("sync");

        let dst_bytes = testkit::read_bytes(&ctx, &dst_buf, dst_total + CANARY);
        assert!(dst_bytes[dst_total..].iter().all(|&b| b == POISON));
        let dst_f32 = testkit::floats(&dst_bytes[..dst_total]);
        let mut got = Vec::with_capacity(tc * n);
        for slot in 0..tc {
            for i in 0..ld {
                let v = dst_f32[slot * ld + i];
                if (col_off..col_off + n).contains(&i) {
                    assert!(v.is_finite(), "q2k mmid k={k}: non-finite");
                    got.push(f64::from(v));
                } else {
                    assert_eq!(v.to_bits(), 0xffff_ffff);
                }
            }
        }
        let want = reference_mmid_fp64(
            GemmQType::Q2K,
            &w_stack,
            expert_stride,
            &x,
            row_stride,
            1,
            &ids_host,
            n,
            k,
            n_experts,
            None,
        );
        let err = energy_nmse(&got, &want);
        assert!(err < 5e-4, "q2k mmid k={k}: NMSE {err:.3e} >= 5e-4");
    }
}

fn make_q2k_edge_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let n_blk = k / 256;
    let mut out = Vec::with_capacity(n * n_blk * 84);
    let scale_edges: [u8; 8] = [0x00, 0x0f, 0xf0, 0xff, 0x1e, 0xe1, 0x73, 0x37];
    let code_edges: [u8; 4] = [0x00, 0x55, 0xaa, 0xff];
    for row in 0..n {
        for b in 0..n_blk {
            let pat = (row * n_blk + b) % 6;
            let (d_bits, dmin_bits): (u16, u16) = match pat {
                0 => (0x0000, 0x3800), // d = 0.0, dmin = 0.5 (pure min-offset path)
                1 => (0x3800, 0x0000), // d = 0.5, dmin = 0.0 (zero min-offset path)
                2 => (0x0000, 0x0000), // all-zero block
                3 => (0x0001, 0x0200), // FP16 subnormal d and dmin
                4 => (0x4000, 0x3c00), // larger FP16 d = 2.0, dmin = 1.0
                _ => (0x2800, 0x3400), // small d = 0.03125, larger dmin = 0.25
            };
            for s in 0..16 {
                let byte = if s < 8 {
                    scale_edges[(s + pat) & 7]
                } else {
                    (rng.next_u64() & 0xff) as u8
                };
                out.push(byte);
            }
            for q in 0..64 {
                let byte = if q < 16 {
                    code_edges[(q + pat) & 3]
                } else {
                    (rng.next_u64() & 0xff) as u8
                };
                out.push(byte);
            }
            out.extend_from_slice(&d_bits.to_le_bytes());
            out.extend_from_slice(&dmin_bits.to_le_bytes());
        }
    }
    out
}

fn make_negative_activations(m: usize, k: usize, row_stride: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f32; m * row_stride];
    for j in 0..m {
        for i in 0..k {
            x[j * row_stride + i] = -(0.1 + 0.9 * rng.normal().abs()) as f32;
        }
        for i in k..row_stride {
            x[j * row_stride + i] = f32::NAN;
        }
    }
    x
}

fn check_q2k_edge_output(
    bytes: &[u8],
    cols: usize,
    n: usize,
    ld: usize,
    col_off: usize,
    want: &[f64],
    label: &str,
) {
    let total = cols * ld * 4;
    assert!(bytes[total..].iter().all(|&b| b == POISON));
    let vals = testkit::floats(&bytes[..total]);
    let mut got = Vec::with_capacity(cols * n);
    for c in 0..cols {
        for r in 0..ld {
            let v = vals[c * ld + r];
            if (col_off..col_off + n).contains(&r) {
                assert!(v.is_finite(), "{label}: non-finite output");
                got.push(f64::from(v));
            } else {
                assert_eq!(v.to_bits(), 0xffff_ffff);
            }
        }
    }
    let err = energy_nmse(&got, want);
    assert!(err < 5e-4, "{label}: NMSE {err:.3e} >= 5e-4");
}

#[test]
fn gemm_q_q2k_edge_scales_and_negative_x_match_fp64() {
    let Some((ctx, stream, fixup, fixup_bytes, _nsm)) =
        open_ampere("gemm_q_q2k_edge_scales_and_negative_x_match_fp64")
    else {
        return;
    };
    let (k, n, m, col_off) = (512usize, 71usize, 17usize, 3usize);
    let (row_stride, ld) = (k + 4, n + 9);
    let x_d = make_negative_activations(m, k, row_stride, 0x9100_0001);
    let x_d_buf = testkit::upload_f32(&ctx, &x_d);
    let y_d_need = gemm_q_act_bytes(k, m).expect("q2k edge act_bytes");
    let y_d_buf = testkit::upload_filled(&ctx, POISON, y_d_need + CANARY);
    ctx.gemm_q_quantize(
        &stream,
        GemmQQuantizeCall {
            k,
            row_stride,
            m,
            x: x_d_buf.range(0, x_d_buf.bytes()).expect("x"),
            y: y_d_buf.range(0, y_d_need).expect("y"),
        },
    )
    .expect("q2k edge dense quantize");

    let w_d = make_q2k_edge_weights(n, k, 0x9200_0001);
    let w_d_buf = testkit::upload_bytes(&ctx, &w_d);
    let dst_d_total = m * ld * 4;
    let dst_d_buf = testkit::upload_filled(&ctx, POISON, dst_d_total + CANARY);
    fixup
        .write_at(&stream, 0, &vec![POISON; fixup_bytes])
        .expect("poison fixup");
    ctx.gemm_q_dense(
        &stream,
        GemmQDenseCall {
            ty: GemmQType::Q2K,
            k,
            n,
            m,
            ld,
            col_off,
            w: w_d_buf.range(0, w_d.len()).expect("w"),
            y: y_d_buf.range(0, y_d_need).expect("y"),
            dst: dst_d_buf.range(0, dst_d_total).expect("dst"),
            fixup: fixup.range(0, fixup_bytes).expect("fixup"),
            y_scale: None,
        },
    )
    .expect("q2k edge dense");
    stream.synchronize().expect("sync");
    let want_d = reference_fp64(GemmQType::Q2K, &w_d, &x_d, row_stride, n, k, m, None);
    let got_d = testkit::read_bytes(&ctx, &dst_d_buf, dst_d_total + CANARY);
    check_q2k_edge_output(&got_d, m, n, ld, col_off, &want_d, "q2k edge dense");

    // Routed MMID covering edge d/dmin + strictly negative activations.
    // With n=131, n_experts=6, m=80, top_k=2 -> tc=160 in (24*ne=144, 96*ne=576], dispatching
    // to compact 128x64 on sm_86 (and legacy 64x32 when compact is disabled).
    let (n_m, m_m, n_experts, top_k) = (131usize, 80usize, 6usize, 2usize);
    let ld_m = n_m + 9;
    let shape = GemmQIdsShape {
        n_experts,
        m: m_m,
        top_k,
    };
    let tc = shape.total_cols();
    let ids_host = make_skewed_router_ids(shape, 0x9300_0001);
    let ids_buf = testkit::upload_bytes(&ctx, &le_i32(&ids_host));
    let ids_g_buf = ctx.allocate(tc * 4).expect("ids_g");
    let ids_src1_buf = ctx.allocate(tc * 4).expect("ids_src1");
    let ids_dst_buf = ctx.allocate(tc * 4).expect("ids_dst");
    let bounds_buf = ctx.allocate((n_experts + 1) * 4).expect("bounds");
    let built = ctx
        .gemm_q_build_ids(
            &stream,
            GemmQBuildIdsCall {
                shape,
                ids: ids_buf.range(0, tc * 4).expect("ids"),
                ids_g: ids_g_buf.range(0, tc * 4).expect("ids_g"),
                ids_src1: ids_src1_buf.range(0, tc * 4).expect("ids_src1"),
                ids_dst: ids_dst_buf.range(0, tc * 4).expect("ids_dst"),
                expert_bounds: bounds_buf.range(0, (n_experts + 1) * 4).expect("bounds"),
                status: None,
            },
        )
        .expect("q2k edge build_ids");

    let x_m = make_negative_activations(tc, k, row_stride, 0x9400_0001);
    let x_m_buf = testkit::upload_f32(&ctx, &x_m);
    let y_m_need = gemm_q_grouped_act_bytes(k, tc).expect("q2k edge grouped act");
    let y_m_buf = testkit::upload_filled(&ctx, POISON, y_m_need + CANARY);
    ctx.gemm_q_quantize_gather(
        &stream,
        &built,
        GemmQQuantizeGatherCall {
            k,
            row_stride,
            x_div: 1,
            src_rows: tc,
            x: x_m_buf.range(0, x_m_buf.bytes()).expect("x"),
            y: y_m_buf.range(0, y_m_need).expect("y"),
        },
    )
    .expect("q2k edge quantize_gather");

    let one_e = GemmQType::Q2K.weight_bytes(n_m, k).expect("one expert");
    let expert_stride = one_e.next_multiple_of(16) + 32;
    let mut w_stack = vec![0u8; (n_experts - 1) * expert_stride + one_e];
    for e in 0..n_experts {
        let w_e = make_q2k_edge_weights(n_m, k, 0x9500_0001 + e as u64 * 17);
        let off = e * expert_stride;
        w_stack[off..off + one_e].copy_from_slice(&w_e);
    }
    let w_m_buf = testkit::upload_bytes(&ctx, &w_stack);
    let dst_m_total = tc * ld_m * 4;
    let dst_m_buf = testkit::upload_filled(&ctx, POISON, dst_m_total + CANARY);
    ctx.gemm_q_mmid(
        &stream,
        &built,
        GemmQMmidCall {
            ty: GemmQType::Q2K,
            k,
            n: n_m,
            expert_stride,
            ld: ld_m,
            col_off,
            w: w_m_buf.range(0, w_stack.len()).expect("w"),
            y: y_m_buf.range(0, y_m_need).expect("y"),
            dst: dst_m_buf.range(0, dst_m_total).expect("dst"),
            y_scale: None,
        },
    )
    .expect("q2k edge mmid");
    stream.synchronize().expect("sync");
    let want_m = reference_mmid_fp64(
        GemmQType::Q2K,
        &w_stack,
        expert_stride,
        &x_m,
        row_stride,
        1,
        &ids_host,
        n_m,
        k,
        n_experts,
        None,
    );
    let got_m = testkit::read_bytes(&ctx, &dst_m_buf, dst_m_total + CANARY);
    check_q2k_edge_output(&got_m, tc, n_m, ld_m, col_off, &want_m, "q2k edge mmid");
}

#[test]
fn dense_gemm_q_codebook_switch_policy() {
    use super::{dense_gemm_q_codebook_enabled_for, dense_gemm_q_type, dense_takes};
    use std::ffi::OsStr;

    const DENSE_CODEBOOK_POLICY_CHILD: &str = "GEMM_Q_DENSE_CB_POLICY_CHILD";
    if std::env::var_os(DENSE_CODEBOOK_POLICY_CHILD).is_none() {
        let exe = std::env::current_exe().expect("current test exe");
        let test_path = format!(
            "{}::dense_gemm_q_codebook_switch_policy",
            module_path!()
                .split_once("::")
                .expect("crate-qualified module path")
                .1
        );
        let mut cmd = std::process::Command::new(exe);
        cmd.args([&test_path, "--exact", "--test-threads=1"]);
        for (k, _) in std::env::vars_os() {
            if let Some(s) = k.to_str()
                && s.starts_with("FIFI_")
            {
                cmd.env_remove(&k);
            }
        }
        cmd.env(DENSE_CODEBOOK_POLICY_CHILD, "1");
        let output = cmd.output().expect("spawn policy child");
        assert!(
            output.status.success(),
            "dense codebook policy child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    for off in [
        None,
        Some(OsStr::new("0")),
        Some(OsStr::new("false")),
        Some(OsStr::new("off")),
        Some(OsStr::new("yes")),
        Some(OsStr::new("")),
        Some(OsStr::new("bogus")),
    ] {
        assert!(
            !dense_gemm_q_codebook_enabled_for(off),
            "expected off for {off:?}"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(!dense_gemm_q_codebook_enabled_for(Some(OsStr::from_bytes(
            b"\xff"
        ))));
    }
    for on in ["1", "true", "ON", " true "] {
        assert!(
            dense_gemm_q_codebook_enabled_for(Some(OsStr::new(on))),
            "expected on for {on:?}"
        );
    }

    for (q, expected) in [
        (QuantType::Q4K, GemmQType::Q4K),
        (QuantType::Q5K, GemmQType::Q5K),
        (QuantType::Q6K, GemmQType::Q6K),
        (QuantType::Q80, GemmQType::Q80),
        (QuantType::Q50, GemmQType::Q50),
    ] {
        assert_eq!(dense_gemm_q_type(q, false), Some(expected));
        assert_eq!(dense_gemm_q_type(q, true), Some(expected));
    }

    for (q, expected) in [
        (QuantType::Q3K, GemmQType::Q3K),
        (QuantType::Q40, GemmQType::Q40),
        (QuantType::Iq4Nl, GemmQType::Iq4Nl),
        (QuantType::Iq4Xs, GemmQType::Iq4Xs),
        (QuantType::Iq3Xxs, GemmQType::Iq3Xxs),
        (QuantType::Iq3S, GemmQType::Iq3S),
        (QuantType::Iq2Xxs, GemmQType::Iq2Xxs),
        (QuantType::Iq2Xs, GemmQType::Iq2Xs),
        (QuantType::Iq2S, GemmQType::Iq2S),
        (QuantType::Iq1S, GemmQType::Iq1S),
        (QuantType::Iq1M, GemmQType::Iq1M),
        (QuantType::Q20, GemmQType::Q20),
        (QuantType::Mxfp4, GemmQType::Mxfp4),
    ] {
        assert_eq!(dense_gemm_q_type(q, false), None, "default off for {q:?}");
        assert_eq!(
            dense_gemm_q_type(q, true),
            Some(expected),
            "opt in for {q:?}"
        );
    }
    assert_eq!(dense_gemm_q_type(QuantType::Q2K, true), None);
    assert!(!dense_takes(QuantType::Iq4Xs));
}

#[test]
#[ignore = "requires an admitted Ampere+ CUDA device"]
fn dense_product_codebook_opt_in_routes_to_gemm_q_and_matches_dq() {
    use super::{DenseProduct, GemmQDenseNativeCall, dense_product};
    use crate::kernels::cuda::NativeWeight;
    use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;

    const DENSE_CODEBOOK_MODE_ENV: &str = "GEMM_Q_DENSE_CB_CHILD_MODE";
    const DENSE_CODEBOOK_SWITCH_ENV: &str = "FIFI_CUDA_DENSE_GEMM_Q_CODEBOOK";
    const CODEBOOK_ROLLBACK_ENV: &str = "FIFI_CUDA_GEMM_Q_CODEBOOK";

    if let Ok(mode) = std::env::var(DENSE_CODEBOOK_MODE_ENV) {
        let Some((ctx, stream, fixup, fixup_bytes, _)) =
            open_ampere("dense_product_codebook_opt_in_routes_to_gemm_q_and_matches_dq")
        else {
            return;
        };
        let expect_product = match mode.as_str() {
            "optin" => DenseProduct::GemmQ,
            "unset" | "rollback" => DenseProduct::GemmDq,
            other => panic!("unexpected mode: {other}"),
        };
        let (k, n) = (4096usize, 512usize);
        for ty in [
            GemmQType::Q3K,
            GemmQType::Iq3Xxs,
            GemmQType::Iq4Xs,
            GemmQType::Mxfp4,
            GemmQType::Q40,
        ] {
            let quant = QuantType::from_gguf(gguf_of(ty)).expect("quant");
            let w_host = make_weights(ty, n, k, 0xD11C_0001 + ty.ggml() as u64);
            let w_len = w_host.len();
            let weight =
                NativeWeight::from_buffer(testkit::upload_bytes(&ctx, &w_host), quant, k, n, None)
                    .expect("native weight");
            assert_eq!(
                dense_product(&ctx, &weight),
                Some(expect_product),
                "mode={mode} ty={ty:?}"
            );
            if expect_product != DenseProduct::GemmQ {
                continue;
            }
            for m in [4usize, 8, 16] {
                let x_host = make_activations(m, k, k, 0xD11C_1001 + m as u64 + ty.ggml() as u64);
                let x_buf = testkit::upload_f32(&ctx, &x_host);
                let y_bytes = gemm_q_act_bytes(k, m).expect("act bytes");
                let y_buf = testkit::upload_filled(&ctx, POISON, y_bytes);
                let dst_bytes = m * n * 4;
                let dst_q = testkit::upload_filled(&ctx, POISON, dst_bytes);
                let dst_dq = testkit::upload_filled(&ctx, POISON, dst_bytes);
                ctx.gemm_q_quantize(
                    &stream,
                    GemmQQuantizeCall {
                        k,
                        row_stride: k,
                        m,
                        x: x_buf.range(0, x_buf.bytes()).expect("x"),
                        y: y_buf.range(0, y_bytes).expect("y"),
                    },
                )
                .expect("quantize");
                ctx.gemm_q_dense_native(
                    &stream,
                    GemmQDenseNativeCall {
                        weight: &weight,
                        w_seg: None,
                        m,
                        q8_1: y_buf.range(0, y_bytes).expect("q8_1"),
                        dst: dst_q.range(0, dst_bytes).expect("dst_q"),
                        ld: n,
                        col_off: 0,
                        fixup: fixup.range(0, fixup_bytes).expect("fixup"),
                    },
                )
                .expect("gemm_q_dense_native");
                ctx.gemm_dq(
                    &stream,
                    quant,
                    GemmDqTypedCall {
                        w: weight.buffer().range(0, w_len).expect("w"),
                        x: x_buf.range(0, x_buf.bytes()).expect("x"),
                        y: dst_dq.range(0, dst_bytes).expect("dst_dq"),
                        k,
                        rows: n,
                        ncols: m,
                        x_col_stride: k,
                        y_col_stride: n,
                        x_f32: true,
                    },
                )
                .expect("gemm_dq");
                stream.synchronize().expect("sync");
                let got_q = testkit::floats(&testkit::read_bytes(&ctx, &dst_q, dst_bytes));
                let got_dq = testkit::floats(&testkit::read_bytes(&ctx, &dst_dq, dst_bytes));
                let got_q_f64: Vec<f64> = got_q.iter().copied().map(f64::from).collect();
                let got_dq_f64: Vec<f64> = got_dq.iter().copied().map(f64::from).collect();
                assert!(
                    got_q_f64.iter().all(|v| v.is_finite())
                        && got_dq_f64.iter().all(|v| v.is_finite()),
                    "non-finite output for {ty:?} m={m}"
                );
                let nmse = energy_nmse(&got_q_f64, &got_dq_f64);
                let dot: f64 = got_q_f64.iter().zip(&got_dq_f64).map(|(a, b)| a * b).sum();
                let nq: f64 = got_q_f64.iter().map(|a| a * a).sum::<f64>().sqrt();
                let nd: f64 = got_dq_f64.iter().map(|b| b * b).sum::<f64>().sqrt();
                assert!(
                    nq > 0.0 && nq.is_finite() && nd > 0.0 && nd.is_finite(),
                    "degenerate norm for {ty:?} m={m}: nq={nq} nd={nd}"
                );
                let cos = dot / (nq * nd);
                let max_abs = got_q_f64
                    .iter()
                    .zip(&got_dq_f64)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                println!(
                    "DENSE_CB_PARITY ty={ty:?} m={m} nmse={nmse:.3e} cos={cos:.6} max_abs={max_abs:.4e}"
                );
                assert!(
                    nmse < 5e-4 && cos > 0.999,
                    "{ty:?} m={m}: nmse={nmse:.3e} cos={cos:.6} max_abs={max_abs:.4e}"
                );
            }
        }
        return;
    }

    if open_ampere("dense_product_codebook_opt_in_routes_to_gemm_q_and_matches_dq").is_none() {
        return;
    }
    let exe = std::env::current_exe().expect("current test exe");
    let test_path = format!(
        "{}::dense_product_codebook_opt_in_routes_to_gemm_q_and_matches_dq",
        module_path!()
            .split_once("::")
            .expect("crate-qualified module path")
            .1
    );
    for mode in ["unset", "optin", "rollback"] {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args([
            &test_path,
            "--ignored",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ]);
        for (k, _) in std::env::vars_os() {
            if let Some(s) = k.to_str()
                && s.starts_with("FIFI_")
            {
                cmd.env_remove(&k);
            }
        }
        cmd.env(DENSE_CODEBOOK_MODE_ENV, mode);
        match mode {
            "unset" => {}
            "optin" => {
                cmd.env(DENSE_CODEBOOK_SWITCH_ENV, "1");
            }
            "rollback" => {
                cmd.env(DENSE_CODEBOOK_SWITCH_ENV, "1");
                cmd.env(CODEBOOK_ROLLBACK_ENV, "0");
            }
            _ => unreachable!(),
        }
        let output = cmd.output().expect("spawn dense codebook child");
        assert!(
            output.status.success(),
            "dense codebook child mode={mode} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
