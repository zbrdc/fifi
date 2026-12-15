//! Matched, synthetic Q4_K expert probes. Not a CUDA or model-quality qualification.
use super::*;
use crate::eval::metrics::projection::{activation_grid, error};
use crate::kernels::expert_cpu::{ExpertActivation, q4k_matvec};
use half::f16;

const POLICY: Q8QuantPolicy = Q8QuantPolicy::RoundedFp16Scale;

// Decode one row at a time; all arms see identical weights and the same source activation.
fn probe(case: &str, role: &str, w: &[u8], x: &[f32]) -> Vec<f64> {
    let k = x.len();
    let stride = k / Q4K_BLOCK_VALUES * Q4K_BLOCK_BYTES;
    assert!(w.len().is_multiple_of(stride));
    let n = w.len() / stride;
    let mut q = Q8gRow::zeros(k).unwrap();
    quantize_q8g_with_policy(x, &mut q, POLICY).unwrap();
    let mut actual = vec![0.0; n];
    q4k_q8g_matvec(DotBackend::detect(), w, n, k, &q, &mut actual).unwrap();
    let mut float = vec![0.0; n];
    q4k_matvec(w, n, k, x, &mut float).unwrap();

    let (grid, stored, telemetry) = activation_grid(x, &q);
    let source: Vec<_> = x.iter().copied().map(f64::from).collect();
    let half: Vec<_> = x.iter().map(|&v| f16::from_f32(v).to_f64()).collect();
    let mut reference = Vec::with_capacity(n);
    let mut fp16 = Vec::with_capacity(n);
    let mut codes = Vec::with_capacity(n);
    let mut rounded = Vec::with_capacity(n);
    for row in w.chunks_exact(stride) {
        let weights = dequant_row(row);
        assert_eq!(weights.len(), k);
        let dot = |a: &[f64]| weights.iter().zip(a).map(|(a, b)| a * b).sum::<f64>();
        reference.push(dot(&source));
        fp16.push(dot(&half));
        codes.push(dot(&grid));
        rounded.push(dot(&stored));
    }
    let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
    let actual = widen(actual);
    let float = widen(float);
    let router = (role == "router").then(|| {
        serde_json::json!({
            "q8":crate::eval::metrics::projection::compare(&reference, &actual, 8),
            "fp16_input":crate::eval::metrics::projection::compare(&reference, &fp16, 8),
            "f32":crate::eval::metrics::projection::compare(&reference, &float, 8),
        })
    });
    let norm = reference.iter().map(|v| v * v).sum::<f64>();
    let q8_math = error(&rounded, &actual);
    let f32_math = error(&reference, &float);
    // Regression tripwires for the controlled fixture, not generic promotion thresholds.
    assert!(q8_math <= 1e-9 * norm && f32_math <= 1e-9 * norm);
    let mut report = serde_json::json!({
        "case":case, "role":role, "router":router, "policy":"RoundedFp16Scale", "k":k, "n":n, "weight":"Q4_K", "backend":DotBackend::detect().name(),
        "reference_energy":norm, "fp16_input_sse":error(&reference,&fp16),
        "codes_sse":error(&reference,&codes), "scale_sse":error(&codes,&rounded),
        "q8_math_sse":q8_math, "q8_total_sse":error(&reference,&actual), "f32_math_sse":f32_math,
    });
    report.as_object_mut().unwrap().extend(telemetry);
    println!("{report}");
    reference
}

#[test]
fn matched_expert_projections_against_fp64() {
    let mut rng = Lcg(0x0AC7_10A5);
    let (mut g, mut u, mut d) = expert_bytes(&mut rng);
    let base = random_x(&mut rng, SHAPE.hidden);
    let mut router = random_rows(&mut rng, 128, SHAPE.hidden);
    // Keep the random blocks' scales in range through the SwiGLU join.
    for w in [&mut g, &mut u, &mut d, &mut router] {
        for block in w.as_chunks_mut::<Q4K_BLOCK_BYTES>().0 {
            for scale in block[..4].as_chunks_mut::<2>().0 {
                let value = f16::from_le_bytes(*scale).to_f32();
                scale.copy_from_slice(&f16::from_f32(value / 64.0).to_le_bytes());
            }
        }
    }
    let slices = ExpertSlices {
        gate: &g,
        up: &u,
        down: &d,
    };
    let mut spike = base.clone();
    spike[GROUP - 1] = 64.0;
    spike[GROUP] = -64.0;
    for (case, x) in [
        ("zero", vec![0.0; SHAPE.hidden]),
        ("uniform", base),
        ("block_edges", spike),
    ] {
        // Independent router-shaped matrix, not used to select the synthetic expert.
        probe(case, "router", &router, &x);
        let gate = probe(case, "expert_gate", &g, &x);
        let up = probe(case, "expert_up", &u, &x);
        let joined: Vec<_> = gate
            .iter()
            .zip(&up)
            .map(|(&a, &b)| (a / (1.0 + (-a).exp()) * b) as f32)
            .collect();
        let down = probe(case, "expert_down", &d, &joined);
        let mut output = vec![0.0; SHAPE.hidden];
        expert_forward_q8g_with_activation_and_policy(
            DotBackend::detect(),
            SHAPE,
            &slices,
            &x,
            ExpertActivation::Swiglu,
            POLICY,
            &mut ExpertScratchQ8g::new(SHAPE),
            &mut output,
        )
        .unwrap();
        let actual: Vec<_> = output.into_iter().map(f64::from).collect();
        let propagated = error(&down, &actual);
        let energy: f64 = down.iter().map(|v| v * v).sum();
        assert!(
            propagated <= 0.01 * energy,
            "{case}: {propagated} vs {energy}"
        );
        if case != "zero" {
            assert!(energy > 0.0 && propagated > 0.0);
        }
        println!(
            "{}",
            serde_json::json!({"case":case, "role":"expert_swiglu", "propagated_sse":propagated, "reference_energy":energy})
        );
    }
}
