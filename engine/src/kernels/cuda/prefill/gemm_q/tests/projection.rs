//! Same native blocks and f32 rows in every arm. Timing includes preparation but not
//! allocation, host transfers, normalization, scoring or the reference.
use super::*;
use crate::kernels::cuda::NativeWeight;
use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;
use crate::kernels::cuda::prefill::gemm_q::{DenseProduct, GemmQDenseNativeCall, dense_product};
use crate::kernels::cuda::resident::matvec_q::tests::bench;
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

use crate::eval::corpus::sha256_hex;
use crate::kernels::cuda::resident::matvec_dq;
use std::time::Instant;

#[test]
#[ignore = "matched projection characterization; requires an admitted CUDA device"]
fn matched_dense_projection_fp64_bench() {
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    for (role, k, n) in [
        ("attention_q", 2048, 2048),
        ("router", 2048, 128),
        ("ffn_down", 4096, 2048),
    ] {
        for ty in [
            GemmQType::Q4K,
            GemmQType::Q6K,
            GemmQType::Q80,
            GemmQType::Iq4Xs,
        ] {
            let quant = QuantType::from_gguf(gguf_of(ty)).unwrap();
            let bytes = make_weights(ty, n, k, 0xA11C_E001);
            let weight =
                NativeWeight::from_buffer(testkit::upload_bytes(&ctx, &bytes), quant, k, n, None)
                    .unwrap();
            let product = dense_product(&ctx, &weight).unwrap();
            assert_eq!(
                product,
                if !ctx.is_ampere().unwrap() || ty == GemmQType::Iq4Xs {
                    DenseProduct::GemmDq
                } else {
                    DenseProduct::GemmQ
                }
            );
            for m in [1, 2, 4, 7, 8, 9, 16, 32, 64] {
                let input = make_activations(m, k, k, 0xA11C_E002);

                measure_projection(&ctx, &stream, &weight, &input, role, None);
            }
        }
    }
}

/// Time complete native projections. For large hidden tensors, score evenly spaced output
/// channels, not a smaller launch. Never sample logits or synthetic regression references.
pub(crate) fn measure_projection(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weight: &NativeWeight,
    input: &[f32],
    role: &str,
    capture: Option<&str>,
) {
    let (quant, k, n) = (weight.quant(), weight.k(), weight.n_rows());
    let cc = ctx.device_attributes().unwrap().compute_capability;
    let ty = GemmQType::of(quant)
        .or_else(|| GemmQType::of_codebook(quant))
        .unwrap();
    let m = input.len() / k;
    assert!(m > 0 && input.len() == m * k && input.iter().all(|x| x.is_finite()));
    let bytes = quant.weight_bytes(n, k).unwrap();
    let stride = if capture.is_some() && role != "output.weight" {
        n.div_ceil(256)
    } else {
        1
    };
    let row_bytes = bytes / n;
    let mut blocks = vec![0; n.div_ceil(stride) * row_bytes];
    if stride == 1 {
        ctx.download_range(weight.buffer().range(0, bytes).unwrap(), &mut blocks)
            .unwrap();
    } else {
        for (i, row) in blocks.chunks_exact_mut(row_bytes).enumerate() {
            weight
                .buffer()
                .read_at(stream, i * stride * row_bytes, row)
                .unwrap();
        }
    }
    let sampled = n.div_ceil(stride);
    let weight_hash = sha256_hex(&blocks);
    let input_hash = sha256_hex(
        &input
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    // Bound the transient decoded reference, including vocabulary-sized heads.
    let mut reference = vec![0.0; sampled * m];
    for (chunk, part) in blocks.chunks(4096 * row_bytes).enumerate() {
        let rows = part.len() / row_bytes;
        let r = reference_fp64(ty, part, input, k, rows, k, m, None);
        for (dst, src) in reference
            .chunks_exact_mut(sampled)
            .zip(r.chunks_exact(rows))
        {
            dst[chunk * 4096..][..rows].copy_from_slice(src);
        }
    }
    if let Some(label) = capture
        && k.is_multiple_of(256)
    {
        use crate::kernels::expert_cpu_q8g::{Q8gRow, quantize_q8g_with_policy};
        let mut q = Q8gRow::zeros(k).unwrap();
        let rows: Vec<_> = input
            .chunks_exact(k)
            .map(|row| {
                quantize_q8g_with_policy(row, &mut q, crate::kernels::cuda::q8_quant_policy())
                    .unwrap();
                crate::eval::metrics::projection::activation_grid(row, &q).2
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({"capture":label,"input_sha256":input_hash,"offline_q8g_rows":rows})
        );
    }
    let gemm_q = ctx.is_ampere().unwrap() && ty.prefill_k_valid(ctx, k);
    let fixup_bytes = if gemm_q {
        ctx.gemm_q_fixup_bytes().unwrap()
    } else {
        0
    };
    let fixup = ctx.allocate(fixup_bytes.max(4)).unwrap();
    let x = testkit::upload_f32(ctx, input);
    let x = x.range(0, x.bytes()).unwrap();
    let q8_bytes = q8_1_bytes(k, m).unwrap();
    let pack_bytes = if gemm_q {
        gemm_q_act_bytes(k, m).unwrap()
    } else {
        0
    };
    let scratch = testkit::upload_filled(ctx, POISON, pack_bytes.max(q8_bytes));
    let output = testkit::upload_filled(ctx, POISON, m * n * 4);
    let dst = output.range(0, output.bytes()).unwrap();

    let measure = |arm: &str,
                   scratch_bytes: usize,
                   prepare: Option<&dyn Fn()>,
                   product: &dyn Fn()| {
        let launch = || {
            if let Some(f) = prepare {
                f();
            }
            product();
        };
        let prep_us = prepare.map(|f| bench(ctx, stream, 30, f));
        let kernel_us = bench(ctx, stream, 30, product);
        let us = bench(ctx, stream, 30, &launch);
        // Separate single-call host critical path, not additive to the CUDA-event windows.
        output
            .write_at(stream, 0, &vec![POISON; output.bytes()])
            .unwrap();
        stream.synchronize().unwrap();
        let begin = Instant::now();
        launch();
        let submitted = Instant::now();
        stream.synchronize().unwrap();
        let drained = Instant::now();
        let memory = ctx.memory_info().unwrap();
        let all = testkit::floats(&testkit::read_bytes(ctx, &output, output.bytes()));
        assert_eq!(all.len(), m * n);
        assert!(all.iter().all(|v| v.is_finite()));
        let got: Vec<_> = all
            .chunks_exact(n)
            .flat_map(|r| r.iter().step_by(stride).copied().map(f64::from))
            .collect();
        assert_eq!(got.len(), reference.len());
        let nmse = energy_nmse(&got, &reference);
        let logits = match role {
            "router" => Some(8),
            "output.weight" => Some(5),
            _ => None,
        };
        let decisions = logits.map(|top| {
            reference
                .chunks_exact(n)
                .zip(got.chunks_exact(n))
                .map(|(a, b)| crate::eval::metrics::projection::compare(a, b, top))
                .collect::<Vec<_>>()
        });
        let row_nmse: Vec<_> = got
            .chunks_exact(sampled)
            .zip(reference.chunks_exact(sampled))
            .map(|(a, b)| energy_nmse(a, b))
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "cc":cc,"role":role,"synthetic":capture.is_none(),"capture":capture,"weight":format!("{ty:?}"),
                "k":k,"n":n,"m":m,"arm":arm,"scratch_bytes":scratch_bytes,"weight_bytes":bytes,
                "sample_stride":stride,"sampled_weight_sha256":weight_hash,"input_sha256":input_hash,
                "output_sha256":sha256_hex(&all.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>()),
                "warm_us":us,"separate_prepare_us":prep_us,"prepared_kernel_us":kernel_us,
                "submit_ns":(submitted-begin).as_nanos(),"drain_ns":(drained-submitted).as_nanos(),
                "free_live_bytes":memory.free,"total_device_bytes":memory.total,
                "nmse":nmse,"row_nmse":row_nmse,
                "logit_rows":if role=="output.weight" { decisions.as_ref() } else { None },
                "router_rows":if role=="router" { decisions.as_ref() } else { None },
                "switches":crate::kernels::cuda::numeric_switches(),
            })
        );
        assert!(
            us.is_finite()
                && us > 0.
                && kernel_us.is_finite()
                && kernel_us > 0.
                && prep_us.is_none_or(|t| t.is_finite() && t > 0.)
                && row_nmse.iter().all(|t| t.is_finite())
                && nmse.is_finite()
                && (capture.is_some() || nmse < 5e-4),
            "{role} {ty:?} {m} {arm}: {us} us, NMSE {nmse}"
        );
    };
    let y = scratch.range(0, q8_bytes).unwrap();
    let prepare = || {
        ctx.quantize_q8_1(stream, QuantizeCall { x, y, k, ncols: m })
            .unwrap()
    };
    measure("matvec_native", q8_bytes, Some(&prepare), &|| {
        ctx.matvec_native(stream, weight, y, dst, m).unwrap()
    });
    measure("matvec_invariant", q8_bytes, Some(&prepare), &|| {
        ctx.matvec_native_invariant(stream, weight, y, dst, m)
            .unwrap()
    });
    if m <= 8 && matvec_dq::serves(quant) && k.is_multiple_of(256) {
        measure("matvec_dq", 0, None, &|| {
            ctx.matvec_dq_cols_native(stream, weight, x, dst, m, n)
                .unwrap()
        });
    }
    if gemm_q {
        let y = scratch.range(0, pack_bytes).unwrap();
        let pack = || {
            ctx.gemm_q_quantize(
                stream,
                GemmQQuantizeCall {
                    k,
                    row_stride: k,
                    m,
                    x,
                    y,
                },
            )
            .unwrap()
        };
        measure("gemm_q", pack_bytes + fixup_bytes, Some(&pack), &|| {
            ctx.gemm_q_dense_native(
                stream,
                GemmQDenseNativeCall {
                    weight,
                    w_seg: None,
                    m,
                    q8_1: y,
                    dst,
                    ld: n,
                    col_off: 0,
                    fixup: fixup.range(0, fixup_bytes).unwrap(),
                },
            )
            .unwrap()
        });
    }
    measure("gemm_dq", 0, None, &|| {
        ctx.gemm_dq(
            stream,
            quant,
            GemmDqTypedCall {
                w: weight.buffer().range(0, bytes).unwrap(),
                x,
                y: dst,
                k,
                rows: n,
                ncols: m,
                x_col_stride: k,
                y_col_stride: n,
                x_f32: true,
            },
        )
        .unwrap()
    });
}
