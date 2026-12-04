//! Direct Q8 tensor-core prefill attention tests and microbenchmark for `D = 256, G = 8`
//! (Qwen3.6 Int8G32 layout: `[n_kv_head][capacity][256]` signed codes + f16 group-32 scales).

use super::super::{
    AttnKvLayout, AttnKvView, AttnScalarLayout, AttnStrides, cpf_attn_launch_plan, kv8_plane_view,
};
use super::*;
use crate::kernels::attention_reference::oracle::sdpa_f64;
use crate::kernels::cuda::prefill::kv8_dequant::{Kv8DequantCall, Kv8DequantShape};
use crate::tensor::Dtype;

const Q8_HEADS: usize = 16;
const Q8_KV_HEADS: usize = 2;
const Q8_DIM: usize = 256;
const Q8_GROUPS: usize = Q8_DIM / 32;

struct Q8Cache {
    codes: [Vec<u8>; 2],
    scales: [Vec<u16>; 2],
    /// Exact dequantized values `[row][kv_head][dim]` in fp16-rounded f64 for f64 oracle.
    values: [Vec<f64>; 2],
    max_v: f64,
}

fn build_q8_cache_for(n_kv_head: usize, capacity: usize, seed: u64) -> Q8Cache {
    let mut rng = Rng::new(seed);
    let cells = n_kv_head * capacity;
    let mut codes = [vec![0u8; cells * Q8_DIM], vec![0u8; cells * Q8_DIM]];
    let mut scales = [vec![0u16; cells * Q8_GROUPS], vec![0u16; cells * Q8_GROUPS]];
    let mut values = [
        vec![0.0f64; capacity * n_kv_head * Q8_DIM],
        vec![0.0f64; capacity * n_kv_head * Q8_DIM],
    ];
    for plane in 0..2 {
        let sd = if plane == 0 { 0.35 } else { 0.5 };
        for h in 0..n_kv_head {
            for row in 0..capacity {
                let cell = h * capacity + row;
                for g in 0..Q8_GROUPS {
                    let vals: [f32; 32] = std::array::from_fn(|_| (rng.normal() * sd) as f32);
                    let amax = vals.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-6);
                    let s_bits = f16_bits(amax / 127.0);
                    let scale = f16_to_f32(s_bits);
                    scales[plane][cell * Q8_GROUPS + g] = s_bits;
                    for (i, &v) in vals.iter().enumerate() {
                        let code = (v / scale).round().clamp(-127.0, 127.0) as i8;
                        let d = g * 32 + i;
                        codes[plane][cell * Q8_DIM + d] = code as u8;
                        let dq = f16_to_f32(f16_bits(scale * f32::from(code)));
                        values[plane][(row * n_kv_head + h) * Q8_DIM + d] = f64::from(dq);
                    }
                }
            }
        }
    }
    let max_v = values[1].iter().fold(0f64, |a, &v| a.max(v.abs())).max(1.0);
    Q8Cache {
        codes,
        scales,
        values,
        max_v,
    }
}

struct DirectVsStaged {
    supported: bool,
    direct: Vec<f32>,
    staged: Vec<f32>,
    status_direct: i32,
    status_staged: i32,
    reference: Vec<f64>,
    max_v: f64,
}

#[derive(Clone, Copy)]
struct DirectCase {
    name: &'static str,
    m: usize,
    p0: usize,
    capacity: usize,
    span: CpfAttnSpan,
    max_splits: usize,
    gate: bool,
    sinks: bool,
    segmented_stage: Option<usize>,
}

fn run_direct_vs_staged(case: DirectCase) -> Result<DirectVsStaged, EngError> {
    run_direct_vs_staged_for(Q8_HEADS, Q8_KV_HEADS, case)
}

fn run_direct_vs_staged_for(
    n_head: usize,
    n_kv_head: usize,
    case: DirectCase,
) -> Result<DirectVsStaged, EngError> {
    let cache = build_q8_cache_for(
        n_kv_head,
        case.capacity,
        0xD256_0001 ^ (case.p0 as u64 + case.m as u64) ^ ((n_kv_head as u64) << 16),
    );
    let mut rng = Rng::new(0xD256_9999 ^ (case.m as u64) ^ ((n_kv_head as u64) << 8));
    let q_len = case.m * n_head * Q8_DIM;
    let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 0.4) as f32).collect();
    let ld = n_head * 2 * Q8_DIM;
    let proj_vals: Vec<f32> = (0..case.m * ld)
        .map(|_| (rng.normal() * 0.7) as f32)
        .collect();
    let sink_vals: Vec<f32> = (0..n_head).map(|h| (h as f32 - 7.5) * 0.15).collect();

    let shape = AttnPrefillShape {
        m: case.m,
        n_head,
        n_kv_head,
        head_dim: Q8_DIM,
        cache_rows: case.capacity,
        ld: if case.gate { ld } else { 0 },
        p0: case.p0 as i64,
    };
    let split = CpfAttnSplit {
        max_splits: case.max_splits,
        min_keys: 32,
    };
    let part_bytes = cpf_attn_part_bytes(
        CpfAttnGeometry {
            m: case.m,
            n_head,
            n_kv_head,
            head_dim: Q8_DIM,
        },
        CpfAttnPlan {
            q_tile: CPF_ATTN_Q_TILE,
            max_splits: split.max_splits,
            min_keys: split.min_keys,
        },
    )?;

    let (supported, direct, staged, status_direct, status_staged) = {
        let ctx = CudaContext::new()?;
        let stream = ctx.stream()?;
        let supported = ctx.attn_prefill_q8_d256_supported()?;

        let q_buf = ctx.upload(&le(&q_vals))?;
        let proj_buf = ctx.upload(&le(&proj_vals))?;
        let sink_buf = ctx.upload(&le(&sink_vals))?;
        let k_codes = ctx.upload(&cache.codes[0])?;
        let v_codes = ctx.upload(&cache.codes[1])?;
        let k_scales = ctx.upload(&le16(&cache.scales[0]))?;
        let v_scales = ctx.upload(&le16(&cache.scales[1]))?;
        let fp16_bytes = case.capacity * n_kv_head * Q8_DIM * 2;
        let k_fp16 = ctx.allocate(fp16_bytes)?;
        let v_fp16 = ctx.allocate(fp16_bytes)?;
        let part_buf = ctx.upload(&vec![PART_FILL; part_bytes])?;
        let out_direct = ctx.upload(&vec![OUT_FILL; q_len * 4])?;
        let out_staged = ctx.upload(&vec![OUT_FILL; q_len * 4])?;
        let st_direct = ctx.upload(&0i32.to_le_bytes())?;
        let st_staged = ctx.upload(&0i32.to_le_bytes())?;

        // 1. Staged path: kv8_dequant into FP16 cache + FP16 dsplit.
        for (codes, scales, out) in [
            (&k_codes, &k_scales, &k_fp16),
            (&v_codes, &v_scales, &v_fp16),
        ] {
            ctx.kv8_dequant(
                &stream,
                Kv8DequantCall {
                    shape: Kv8DequantShape {
                        capacity: case.capacity,
                        rows: case.capacity,
                        n_kv_head,
                        head_dim: Q8_DIM,
                    },
                    codes: codes.range(0, codes.bytes())?,
                    scales: scales.range(0, scales.bytes())?,
                    out: out.range(0, out.bytes())?,
                },
            )?;
        }
        let views = [
            kv8_plane_view(
                k_codes.range(0, k_codes.bytes())?,
                k_scales.range(0, k_scales.bytes())?,
                case.capacity,
                Q8_DIM,
            ),
            kv8_plane_view(
                v_codes.range(0, v_codes.bytes())?,
                v_scales.range(0, v_scales.bytes())?,
                case.capacity,
                Q8_DIM,
            ),
        ];

        if let Some(stage_rows) = case.segmented_stage {
            let total_rows = case.p0 + case.m;
            let slots = total_rows.div_ceil(stage_rows);
            let seg_split = CpfAttnSplit {
                max_splits: slots,
                min_keys: CPF_ATTN_MIN_KEYS,
            };
            let seg_part_bytes = cpf_attn_part_bytes(
                CpfAttnGeometry {
                    m: case.m,
                    n_head,
                    n_kv_head,
                    head_dim: Q8_DIM,
                },
                CpfAttnPlan {
                    q_tile: CPF_ATTN_Q_TILE,
                    max_splits: slots,
                    min_keys: CPF_ATTN_MIN_KEYS,
                },
            )?;
            let seg_part = ctx.upload(&vec![PART_FILL; seg_part_bytes])?;
            let fp16_stage = [
                ctx.allocate(stage_rows * n_kv_head * Q8_DIM * 2)?,
                ctx.allocate(stage_rows * n_kv_head * Q8_DIM * 2)?,
            ];
            // Staged segmented FP16
            for index in (0..slots).rev() {
                let origin = index * stage_rows;
                let rows = stage_rows.min(total_rows - origin);
                for (codes, scales, out) in [
                    (&k_codes, &k_scales, &fp16_stage[0]),
                    (&v_codes, &v_scales, &fp16_stage[1]),
                ] {
                    ctx.kv8_dequant_segment(
                        &stream,
                        Kv8DequantCall {
                            shape: Kv8DequantShape {
                                capacity: case.capacity,
                                rows,
                                n_kv_head,
                                head_dim: Q8_DIM,
                            },
                            codes: codes.range(0, codes.bytes())?,
                            scales: scales.range(0, scales.bytes())?,
                            out: out.range(0, out.bytes())?,
                        },
                        origin,
                    )?;
                }
                ctx.attn_prefill_part(
                    &stream,
                    AttnPrefillCall {
                        storage: AttnKvStorage::F16,
                        kv_views: None,
                        shape: AttnPrefillShape {
                            cache_rows: stage_rows,
                            ..shape
                        },
                        span: CpfAttnSpan::FULL,
                        split: seg_split,
                        q_tile: CPF_ATTN_Q_TILE,
                        scale: SCALE,
                        q: q_buf.range(0, q_buf.bytes())?,
                        proj: case
                            .gate
                            .then(|| proj_buf.range(0, proj_buf.bytes()))
                            .transpose()?,
                        sinks: case
                            .sinks
                            .then(|| sink_buf.range(0, sink_buf.bytes()))
                            .transpose()?,
                        k_cache: fp16_stage[0].range(0, fp16_stage[0].bytes())?,
                        v_cache: fp16_stage[1].range(0, fp16_stage[1].bytes())?,
                        part: seg_part.range(0, seg_part_bytes)?,
                        out: out_staged.range(0, out_staged.bytes())?,
                        status: Some(st_staged.range(0, 4)?),
                    },
                    AttnPrefillSegment {
                        key_origin: origin,
                        key_rows: rows,
                        part_index: index,
                    },
                )?;
            }
            ctx.attn_prefill_combine(
                &stream,
                AttnPrefillCall {
                    storage: AttnKvStorage::F16,
                    kv_views: None,
                    shape: AttnPrefillShape {
                        cache_rows: stage_rows,
                        ..shape
                    },
                    span: CpfAttnSpan::FULL,
                    split: seg_split,
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: SCALE,
                    q: q_buf.range(0, q_buf.bytes())?,
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()?,
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()?,
                    k_cache: fp16_stage[0].range(0, fp16_stage[0].bytes())?,
                    v_cache: fp16_stage[1].range(0, fp16_stage[1].bytes())?,
                    part: seg_part.range(0, seg_part_bytes)?,
                    out: out_staged.range(0, out_staged.bytes())?,
                    status: Some(st_staged.range(0, 4)?),
                },
            )?;
            // Direct segmented Q8 (slice each segment directly by byte offset into head-major Q8 planes)
            for index in 0..slots {
                let origin = index * stage_rows;
                let rows = stage_rows.min(total_rows - origin);
                let seg_views = [
                    kv8_plane_view(
                        k_codes.range(origin * Q8_DIM, k_codes.bytes() - origin * Q8_DIM)?,
                        k_scales.range(
                            origin * Q8_GROUPS * 2,
                            k_scales.bytes() - origin * Q8_GROUPS * 2,
                        )?,
                        case.capacity,
                        Q8_DIM,
                    ),
                    kv8_plane_view(
                        v_codes.range(origin * Q8_DIM, v_codes.bytes() - origin * Q8_DIM)?,
                        v_scales.range(
                            origin * Q8_GROUPS * 2,
                            v_scales.bytes() - origin * Q8_GROUPS * 2,
                        )?,
                        case.capacity,
                        Q8_DIM,
                    ),
                ];
                ctx.attn_prefill_part(
                    &stream,
                    AttnPrefillCall {
                        storage: seg_views[0].layout.storage,
                        kv_views: Some(seg_views),
                        shape: AttnPrefillShape {
                            cache_rows: rows,
                            ..shape
                        },
                        span: CpfAttnSpan::FULL,
                        split: seg_split,
                        q_tile: CPF_ATTN_Q_TILE,
                        scale: SCALE,
                        q: q_buf.range(0, q_buf.bytes())?,
                        proj: case
                            .gate
                            .then(|| proj_buf.range(0, proj_buf.bytes()))
                            .transpose()?,
                        sinks: case
                            .sinks
                            .then(|| sink_buf.range(0, sink_buf.bytes()))
                            .transpose()?,
                        k_cache: seg_views[0].payload,
                        v_cache: seg_views[1].payload,
                        part: seg_part.range(0, seg_part_bytes)?,
                        out: out_direct.range(0, out_direct.bytes())?,
                        status: Some(st_direct.range(0, 4)?),
                    },
                    AttnPrefillSegment {
                        key_origin: origin,
                        key_rows: rows,
                        part_index: index,
                    },
                )?;
            }
            ctx.attn_prefill_combine(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape,
                    span: CpfAttnSpan::FULL,
                    split: seg_split,
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: SCALE,
                    q: q_buf.range(0, q_buf.bytes())?,
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()?,
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()?,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: seg_part.range(0, seg_part_bytes)?,
                    out: out_direct.range(0, out_direct.bytes())?,
                    status: Some(st_direct.range(0, 4)?),
                },
            )?;
        } else {
            ctx.attn_prefill(
                &stream,
                AttnPrefillCall {
                    storage: AttnKvStorage::F16,
                    kv_views: None,
                    shape,
                    span: case.span,
                    split,
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: SCALE,
                    q: q_buf.range(0, q_buf.bytes())?,
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()?,
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()?,
                    k_cache: k_fp16.range(0, fp16_bytes)?,
                    v_cache: v_fp16.range(0, fp16_bytes)?,
                    part: part_buf.range(0, part_bytes)?,
                    out: out_staged.range(0, out_staged.bytes())?,
                    status: Some(st_staged.range(0, 4)?),
                },
            )?;
            ctx.attn_prefill(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape,
                    span: case.span,
                    split,
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: SCALE,
                    q: q_buf.range(0, q_buf.bytes())?,
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()?,
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()?,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_buf.range(0, part_bytes)?,
                    out: out_direct.range(0, out_direct.bytes())?,
                    status: Some(st_direct.range(0, 4)?),
                },
            )?;
        }

        stream.synchronize()?;
        let read_f32 = |buf: &DeviceBuffer| -> Vec<f32> {
            testkit::read_bytes(&ctx, buf, buf.bytes())
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let read_i32 = |buf: &DeviceBuffer| -> i32 {
            let b = testkit::read_bytes(&ctx, buf, 4);
            i32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        (
            supported,
            read_f32(&out_direct),
            read_f32(&out_staged),
            read_i32(&st_direct),
            read_i32(&st_staged),
        )
    };

    let q_f64: Vec<f64> = q_vals
        .iter()
        .map(|&v| f64::from(f16_to_f32(f16_bits(v))))
        .collect();
    let sink_f64: Vec<f64> = sink_vals.iter().map(|&v| f64::from(v)).collect();
    let mut reference = sdpa_f64(
        &q_f64,
        &cache.values[0],
        &cache.values[1],
        case.m,
        n_head,
        case.capacity,
        Q8_DIM,
        n_head / n_kv_head,
        f64::from(SCALE),
        case.p0 as u32,
        case.span.ring as u32,
        (case.span.window > 0).then_some(case.span.window as u32),
        case.sinks.then_some(sink_f64.as_slice()),
    );
    if case.gate {
        for t in 0..case.m {
            for h in 0..n_head {
                for d in 0..Q8_DIM {
                    let g = f64::from(proj_vals[t * ld + h * 2 * Q8_DIM + Q8_DIM + d]);
                    let sig = 1.0 / (1.0 + (-g).exp());
                    reference[(t * n_head + h) * Q8_DIM + d] *= sig;
                }
            }
        }
    }
    Ok(DirectVsStaged {
        supported,
        direct,
        staged,
        status_direct,
        status_staged,
        reference,
        max_v: cache.max_v,
    })
}

#[test]
fn q8_d256_g8_matches_f64_and_staged_fp16_dsplit() {
    if !testkit::device_present("q8_d256_g8_matches_f64_and_staged_fp16_dsplit") {
        return;
    }
    let cases = [
        DirectCase {
            name: "p0_0_m1_plain",
            m: 1,
            p0: 0,
            capacity: 64,
            span: CpfAttnSpan::FULL,
            max_splits: 1,
            gate: false,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "p0_0_m13_gated_s4",
            m: 13,
            p0: 0,
            capacity: 128,
            span: CpfAttnSpan::FULL,
            max_splits: 4,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "p0_47_m19_gated_sinks_s8",
            m: 19,
            p0: 47,
            capacity: 128,
            span: CpfAttnSpan::FULL,
            max_splits: 8,
            gate: true,
            sinks: true,
            segmented_stage: None,
        },
        DirectCase {
            name: "p0_513_m37_gated_s4",
            m: 37,
            p0: 513,
            capacity: 600,
            span: CpfAttnSpan::FULL,
            max_splits: 4,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "window_29_linear",
            m: 19,
            p0: 71,
            capacity: 128,
            span: CpfAttnSpan {
                window: 29,
                ring: 0,
            },
            max_splits: 4,
            gate: true,
            sinks: true,
            segmented_stage: None,
        },
        DirectCase {
            name: "window_29_ring_64",
            m: 19,
            p0: 100,
            capacity: 64,
            span: CpfAttnSpan {
                window: 29,
                ring: 64,
            },
            max_splits: 4,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "segmented_m17_p0_34_stage13",
            m: 17,
            p0: 34,
            capacity: 64,
            span: CpfAttnSpan::FULL,
            max_splits: 1,
            gate: true,
            sinks: true,
            segmented_stage: Some(13),
        },
    ];
    for case in cases {
        let got = run_direct_vs_staged(case).expect(case.name);
        assert_eq!(got.status_direct, 0, "{}: direct status", case.name);
        assert_eq!(got.status_staged, 0, "{}: staged status", case.name);
        assert_eq!(got.direct.len(), got.reference.len());
        let max_f64 = got
            .direct
            .iter()
            .zip(&got.reference)
            .map(|(&a, &r)| (f64::from(a) - r).abs())
            .fold(0.0f64, f64::max);
        let bound = 8e-3 * got.max_v;
        assert!(
            max_f64 <= bound,
            "{}: f64 delta {max_f64:.6e} > {bound:.6e}",
            case.name
        );
        if got.supported {
            let mut max_ulp: u32 = 0;
            let mut max_abs = 0.0f64;
            for (&d, &s) in got.direct.iter().zip(&got.staged) {
                let abs = (f64::from(d) - f64::from(s)).abs();
                max_abs = max_abs.max(abs);
                if d.to_bits() != s.to_bits() {
                    let ulp = d.to_bits().abs_diff(s.to_bits());
                    max_ulp = max_ulp.max(ulp);
                }
            }
            let cc = CudaContext::new()
                .and_then(|c| c.device_attributes())
                .map(|a| a.compute_capability)
                .unwrap_or((0, 0));
            let fa2_selected = match std::env::var("FIFI_CUDA_ATTN_PREFILL_Q8_FA2")
                .ok()
                .as_deref()
            {
                Some("0") => false,
                Some("1") => true,
                _ => cc == (8, 6),
            };
            let fa2_active = fa2_selected
                && case.span.window == 0
                && case.span.ring == 0
                && case.segmented_stage.is_none();
            if fa2_active {
                let fa2_bound = 1e-5 * got.max_v;
                assert!(
                    max_abs <= fa2_bound,
                    "{}: FA2 Q8 differs from staged F16 dsplit beyond fp32 associativity bound (max_ulp={max_ulp}, max_abs={max_abs:.6e} > {fa2_bound:.6e})",
                    case.name
                );
            } else {
                assert_eq!(
                    max_ulp, 0,
                    "{}: direct Q8 dsplit differs from kv8_dequant + F16 dsplit (max_ulp={max_ulp}, max_abs={max_abs:.6e})",
                    case.name
                );
            }
            eprintln!(
                "Q8_D256_PARITY {} supported=true fa2={fa2_active} max_f64={max_f64:.3e} staged_max_ulp={max_ulp} staged_max_abs={max_abs:.3e}",
                case.name
            );
        }
    }
}

#[test]
fn q8_d256_g8_extreme_scores_and_odd_tiles_match_f64() {
    if !testkit::device_present("q8_d256_g8_extreme_scores_and_odd_tiles_match_f64") {
        return;
    }
    // Exercises odd/partial q_tiles (m=33 -> 5 tiles = 2 full pairs + 1 lone tile), split
    // boundaries where tile0 and tile1 have different active split counts, and large-magnitude Q
    // scores that saturate/underflow softmax and hit the m_run == m_new fast path repeatedly.
    let capacity = 160usize;
    let m = 33usize;
    let p0 = 0usize;
    let cache = build_q8_cache_for(Q8_KV_HEADS, capacity, 0xFA20_0033);
    let mut rng = Rng::new(0xFA20_7777);
    let q_len = m * Q8_HEADS * Q8_DIM;
    let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 3.5) as f32).collect();

    let ctx = CudaContext::new().expect("ctx");
    let stream = ctx.stream().expect("stream");
    let q_buf = ctx.upload(&le(&q_vals)).expect("q");
    let kc = ctx.upload(&cache.codes[0]).expect("kc");
    let vc = ctx.upload(&cache.codes[1]).expect("vc");
    let ks = ctx.upload(&le16(&cache.scales[0])).expect("ks");
    let vs = ctx.upload(&le16(&cache.scales[1])).expect("vs");
    let views = [
        kv8_plane_view(
            kc.range(0, kc.bytes()).unwrap(),
            ks.range(0, ks.bytes()).unwrap(),
            capacity,
            Q8_DIM,
        ),
        kv8_plane_view(
            vc.range(0, vc.bytes()).unwrap(),
            vs.range(0, vs.bytes()).unwrap(),
            capacity,
            Q8_DIM,
        ),
    ];
    let split = CpfAttnSplit {
        max_splits: 4,
        min_keys: 32,
    };
    let part_bytes = cpf_attn_part_bytes(
        CpfAttnGeometry {
            m,
            n_head: Q8_HEADS,
            n_kv_head: Q8_KV_HEADS,
            head_dim: Q8_DIM,
        },
        CpfAttnPlan {
            q_tile: CPF_ATTN_Q_TILE,
            max_splits: split.max_splits,
            min_keys: split.min_keys,
        },
    )
    .expect("part_bytes");
    let part = ctx.upload(&vec![PART_FILL; part_bytes]).expect("part");
    let out = ctx.upload(&vec![OUT_FILL; q_len * 4]).expect("out");
    let status = ctx.upload(&0i32.to_le_bytes()).expect("status");

    ctx.attn_prefill(
        &stream,
        AttnPrefillCall {
            storage: views[0].layout.storage,
            kv_views: Some(views),
            shape: AttnPrefillShape {
                m,
                n_head: Q8_HEADS,
                n_kv_head: Q8_KV_HEADS,
                head_dim: Q8_DIM,
                cache_rows: capacity,
                ld: 0,
                p0: p0 as i64,
            },
            span: CpfAttnSpan::FULL,
            split,
            q_tile: CPF_ATTN_Q_TILE,
            scale: SCALE,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            proj: None,
            sinks: None,
            k_cache: views[0].payload,
            v_cache: views[1].payload,
            part: part.range(0, part_bytes).unwrap(),
            out: out.range(0, out.bytes()).unwrap(),
            status: Some(status.range(0, 4).unwrap()),
        },
    )
    .expect("launch");
    stream.synchronize().expect("sync");
    let status_val = i32::from_le_bytes(testkit::read_bytes(&ctx, &status, 4).try_into().unwrap());
    assert_eq!(status_val, 0);
    let got: Vec<f32> = testkit::read_bytes(&ctx, &out, out.bytes())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert!(
        got.iter().all(|v| v.is_finite()),
        "extreme-score FA2/dsplit output must remain finite"
    );

    let q_f64: Vec<f64> = q_vals
        .iter()
        .map(|&v| f64::from(f16_to_f32(f16_bits(v))))
        .collect();
    let expected = sdpa_f64(
        &q_f64,
        &cache.values[0],
        &cache.values[1],
        m,
        Q8_HEADS,
        capacity,
        Q8_DIM,
        Q8_HEADS / Q8_KV_HEADS,
        f64::from(SCALE),
        p0 as u32,
        0,
        None,
        None,
    );
    let max_f64 = got
        .iter()
        .zip(&expected)
        .map(|(&a, &r)| (f64::from(a) - r).abs())
        .fold(0.0f64, f64::max);
    let bound = 1.5e-2 * cache.max_v;
    assert!(
        max_f64 <= bound,
        "extreme-score odd-tile max_f64={max_f64:.6e} > {bound:.6e}"
    );
}

#[test]
fn q8_d256_g8_unsigned_and_non_f16_scales_match_f64() {
    if !testkit::device_present("q8_d256_g8_unsigned_and_non_f16_scales_match_f64") {
        return;
    }
    let m = 13usize;
    let p0 = 35usize;
    let capacity = 64usize;
    let mut rng = Rng::new(0xD256_5555);
    let q_vals: Vec<f32> = (0..m * Q8_HEADS * Q8_DIM)
        .map(|_| (rng.normal() * 0.25) as f32)
        .collect();
    let cells = Q8_KV_HEADS * capacity;
    let mut codes = [vec![0u8; cells * Q8_DIM], vec![0u8; cells * Q8_DIM]];
    let mut scales_f32 = [vec![0f32; cells * Q8_GROUPS], vec![0f32; cells * Q8_GROUPS]];
    let mut vals_f64 = [
        vec![0.0f64; capacity * Q8_KV_HEADS * Q8_DIM],
        vec![0.0f64; capacity * Q8_KV_HEADS * Q8_DIM],
    ];
    for plane in 0..2 {
        for h in 0..Q8_KV_HEADS {
            for row in 0..capacity {
                let cell = h * capacity + row;
                for g in 0..Q8_GROUPS {
                    let scale = (1 + (row + h + g + plane) % 4) as f32 / 256.0;
                    scales_f32[plane][cell * Q8_GROUPS + g] = scale;
                    for i in 0..32 {
                        let d = g * 32 + i;
                        let c = ((row * 13 + h * 7 + d * 5 + plane * 11) % 256) as u8;
                        codes[plane][cell * Q8_DIM + d] = c;
                        let dq = f16_to_f32(f16_bits(scale * f32::from(c)));
                        vals_f64[plane][(row * Q8_KV_HEADS + h) * Q8_DIM + d] = f64::from(dq);
                    }
                }
            }
        }
    }
    let out = {
        let ctx = CudaContext::new().expect("ctx");
        let stream = ctx.stream().expect("stream");
        let q_buf = ctx.upload(&le(&q_vals)).expect("q");
        let kc = ctx.upload(&codes[0]).expect("kc");
        let vc = ctx.upload(&codes[1]).expect("vc");
        let ks = ctx.upload(&le(&scales_f32[0])).expect("ks");
        let vs = ctx.upload(&le(&scales_f32[1])).expect("vs");
        let layout = AttnKvLayout {
            storage: AttnKvStorage::Q8Affine {
                group_size: 32,
                signed: false,
            },
            payload_strides: AttnStrides {
                time_stride_bytes: Q8_DIM,
                head_stride_bytes: capacity * Q8_DIM,
            },
            scales: Some(AttnScalarLayout {
                dtype: Dtype::F32,
                strides: AttnStrides {
                    time_stride_bytes: Q8_GROUPS * 4,
                    head_stride_bytes: capacity * Q8_GROUPS * 4,
                },
                group_stride_bytes: 4,
            }),
            bias: None,
        };
        let views = [
            AttnKvView {
                layout,
                payload: kc.range(0, kc.bytes()).unwrap(),
                scales: Some(ks.range(0, ks.bytes()).unwrap()),
                bias: None,
            },
            AttnKvView {
                layout,
                payload: vc.range(0, vc.bytes()).unwrap(),
                scales: Some(vs.range(0, vs.bytes()).unwrap()),
                bias: None,
            },
        ];
        let split = CpfAttnSplit {
            max_splits: 4,
            min_keys: 32,
        };
        let part_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m,
                n_head: Q8_HEADS,
                n_kv_head: Q8_KV_HEADS,
                head_dim: Q8_DIM,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: 4,
                min_keys: 32,
            },
        )
        .unwrap();
        let part = ctx.allocate(part_bytes).unwrap();
        let out_buf = ctx.allocate(q_vals.len() * 4).unwrap();
        ctx.attn_prefill(
            &stream,
            AttnPrefillCall {
                storage: layout.storage,
                kv_views: Some(views),
                shape: AttnPrefillShape {
                    m,
                    n_head: Q8_HEADS,
                    n_kv_head: Q8_KV_HEADS,
                    head_dim: Q8_DIM,
                    cache_rows: capacity,
                    ld: 0,
                    p0: p0 as i64,
                },
                span: CpfAttnSpan::FULL,
                split,
                q_tile: CPF_ATTN_Q_TILE,
                scale: SCALE,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                proj: None,
                sinks: None,
                k_cache: views[0].payload,
                v_cache: views[1].payload,
                part: part.range(0, part_bytes).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
                status: None,
            },
        )
        .expect("launch");
        stream.synchronize().expect("sync");
        testkit::read_bytes(&ctx, &out_buf, out_buf.bytes())
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect::<Vec<_>>()
    };
    let q_f64: Vec<f64> = q_vals
        .iter()
        .map(|&v| f64::from(f16_to_f32(f16_bits(v))))
        .collect();
    let reference = sdpa_f64(
        &q_f64,
        &vals_f64[0],
        &vals_f64[1],
        m,
        Q8_HEADS,
        capacity,
        Q8_DIM,
        Q8_HEADS / Q8_KV_HEADS,
        f64::from(SCALE),
        p0 as u32,
        0,
        None,
        None,
    );
    let max_v = vals_f64[1].iter().fold(1.0f64, |a, &v| a.max(v.abs()));
    let worst = out
        .iter()
        .zip(&reference)
        .map(|(&a, &r)| (f64::from(a) - r).abs())
        .fold(0.0f64, f64::max);
    assert!(worst <= 8e-3 * max_v, "unsigned f32-scale delta {worst}");
}

#[test]
#[ignore = "bench: exclusive timing slot"]
fn q8_d256_g8_direct_vs_staged_bench() {
    if !testkit::device_present("q8_d256_g8_direct_vs_staged_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("ctx");
    assert!(
        ctx.attn_prefill_q8_d256_supported().expect("query"),
        "direct Q8 D256 tensor-core path must be supported on bench GPU"
    );
    let stream = ctx.stream().expect("stream");
    let nsm = ctx.device_attributes().expect("attrs").sm_count as usize;
    let m = 1024usize;
    let capacity = 262_144usize;
    let stage_cap = 131_072usize; // 256 MiB Q36_CUDA_CPF_STAGE_128K stage
    let q_len = m * Q8_HEADS * Q8_DIM;
    let ld = Q8_HEADS * 2 * Q8_DIM;

    let mut rng = Rng::new(0xB34C_2568);
    let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 0.25) as f32).collect();
    let proj_vals: Vec<f32> = vec![0.125; m * ld];
    let q_buf = ctx.upload(&le(&q_vals)).expect("q");
    let proj_buf = ctx.upload(&le(&proj_vals)).expect("proj");

    // Fill 256K Int8G32 K/V cache with repeating non-zero pattern (~272 MiB total).
    let row_codes: Vec<u8> = (0..Q8_DIM)
        .map(|d| ((d as i32 % 127) - 63) as i8 as u8)
        .collect();
    let row_scales = le16(&[f16_bits(1.0 / 64.0); Q8_GROUPS]);
    let k_codes = ctx.allocate(Q8_KV_HEADS * capacity * Q8_DIM).expect("kc");
    let v_codes = ctx.allocate(Q8_KV_HEADS * capacity * Q8_DIM).expect("vc");
    let k_scales = ctx
        .allocate(Q8_KV_HEADS * capacity * Q8_GROUPS * 2)
        .expect("ks");
    let v_scales = ctx
        .allocate(Q8_KV_HEADS * capacity * Q8_GROUPS * 2)
        .expect("vs");
    // Seed a 1K-row tile and upload across the buffer quickly using 1 MiB chunks.
    let tile_codes: Vec<u8> = row_codes.repeat(4096);
    let tile_scales: Vec<u8> = row_scales.repeat(4096);
    for buf in [&k_codes, &v_codes] {
        let mut off = 0;
        while off < buf.bytes() {
            let n = tile_codes.len().min(buf.bytes() - off);
            buf.write_at(&stream, off, &tile_codes[..n])
                .expect("fill codes");
            off += n;
        }
    }
    for buf in [&k_scales, &v_scales] {
        let mut off = 0;
        while off < buf.bytes() {
            let n = tile_scales.len().min(buf.bytes() - off);
            buf.write_at(&stream, off, &tile_scales[..n])
                .expect("fill scales");
            off += n;
        }
    }

    let stage_bytes = stage_cap * Q8_KV_HEADS * Q8_DIM * 2; // 128 MiB per plane = 256 MiB total
    let k_stage = ctx.allocate(stage_bytes).expect("k_stage");
    let v_stage = ctx.allocate(stage_bytes).expect("v_stage");
    let part = ctx.allocate(CPF_ATTN_PART_CAP).expect("part");
    let out_direct = ctx.allocate(q_len * 4).expect("out_direct");
    let out_staged = ctx.allocate(q_len * 4).expect("out_staged");
    stream.synchronize().expect("seed sync");

    let views = [
        kv8_plane_view(
            k_codes.range(0, k_codes.bytes()).unwrap(),
            k_scales.range(0, k_scales.bytes()).unwrap(),
            capacity,
            Q8_DIM,
        ),
        kv8_plane_view(
            v_codes.range(0, v_codes.bytes()).unwrap(),
            v_scales.range(0, v_scales.bytes()).unwrap(),
            capacity,
            Q8_DIM,
        ),
    ];

    println!(
        "Q8_D256_BENCH m={m} heads={Q8_HEADS}/{Q8_KV_HEADS} D={Q8_DIM} nsm={nsm} stage_vram_saved_mib={}",
        (2 * stage_bytes) >> 20
    );

    let warmup = 5usize;
    let iters = 20usize;

    for p0 in [32_768usize, 65_536, 131_072, 261_120] {
        let kv_len = p0 + m;
        let geom = CpfAttnGeometry {
            m,
            n_head: Q8_HEADS,
            n_kv_head: Q8_KV_HEADS,
            head_dim: Q8_DIM,
        };
        let plan = cpf_attn_launch_plan(geom, kv_len, 0, nsm).expect("plan");
        let run_direct = || {
            ctx.attn_prefill(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m,
                        n_head: Q8_HEADS,
                        n_kv_head: Q8_KV_HEADS,
                        head_dim: Q8_DIM,
                        cache_rows: capacity,
                        ld,
                        p0: p0 as i64,
                    },
                    span: CpfAttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: plan.max_splits,
                        min_keys: plan.min_keys,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: SCALE,
                    q: q_buf.range(0, q_buf.bytes()).unwrap(),
                    proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                    sinks: None,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part.range(0, CPF_ATTN_PART_CAP).unwrap(),
                    out: out_direct.range(0, out_direct.bytes()).unwrap(),
                    status: None,
                },
            )
            .expect("direct launch");
        };

        let run_staged = || {
            if kv_len <= stage_cap {
                for (codes, scales, out) in [
                    (&k_codes, &k_scales, &k_stage),
                    (&v_codes, &v_scales, &v_stage),
                ] {
                    ctx.kv8_dequant(
                        &stream,
                        Kv8DequantCall {
                            shape: Kv8DequantShape {
                                capacity,
                                rows: kv_len,
                                n_kv_head: Q8_KV_HEADS,
                                head_dim: Q8_DIM,
                            },
                            codes: codes.range(0, codes.bytes()).unwrap(),
                            scales: scales.range(0, scales.bytes()).unwrap(),
                            out: out.range(0, out.bytes()).unwrap(),
                        },
                    )
                    .expect("dequant");
                }
                ctx.attn_prefill(
                    &stream,
                    AttnPrefillCall {
                        storage: AttnKvStorage::F16,
                        kv_views: None,
                        shape: AttnPrefillShape {
                            m,
                            n_head: Q8_HEADS,
                            n_kv_head: Q8_KV_HEADS,
                            head_dim: Q8_DIM,
                            cache_rows: stage_cap,
                            ld,
                            p0: p0 as i64,
                        },
                        span: CpfAttnSpan::FULL,
                        split: CpfAttnSplit {
                            max_splits: plan.max_splits,
                            min_keys: plan.min_keys,
                        },
                        q_tile: CPF_ATTN_Q_TILE,
                        scale: SCALE,
                        q: q_buf.range(0, q_buf.bytes()).unwrap(),
                        proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                        sinks: None,
                        k_cache: k_stage.range(0, k_stage.bytes()).unwrap(),
                        v_cache: v_stage.range(0, v_stage.bytes()).unwrap(),
                        part: part.range(0, CPF_ATTN_PART_CAP).unwrap(),
                        out: out_staged.range(0, out_staged.bytes()).unwrap(),
                        status: None,
                    },
                )
                .expect("staged launch");
            } else {
                // Segmented 128K stage (how Q36_CUDA_CPF_STAGE_128K runs at 132K and 262K).
                let slots = kv_len.div_ceil(stage_cap);
                let seg_split = CpfAttnSplit {
                    max_splits: slots,
                    min_keys: CPF_ATTN_MIN_KEYS,
                };
                for (part_index, key_origin) in (0..kv_len).step_by(stage_cap).enumerate() {
                    let key_rows = stage_cap.min(kv_len - key_origin);
                    for (codes, scales, out) in [
                        (&k_codes, &k_scales, &k_stage),
                        (&v_codes, &v_scales, &v_stage),
                    ] {
                        ctx.kv8_dequant_segment(
                            &stream,
                            Kv8DequantCall {
                                shape: Kv8DequantShape {
                                    capacity,
                                    rows: key_rows,
                                    n_kv_head: Q8_KV_HEADS,
                                    head_dim: Q8_DIM,
                                },
                                codes: codes.range(0, codes.bytes()).unwrap(),
                                scales: scales.range(0, scales.bytes()).unwrap(),
                                out: out.range(0, out.bytes()).unwrap(),
                            },
                            key_origin,
                        )
                        .expect("dequant_segment");
                    }
                    ctx.attn_prefill_part(
                        &stream,
                        AttnPrefillCall {
                            storage: AttnKvStorage::F16,
                            kv_views: None,
                            shape: AttnPrefillShape {
                                m,
                                n_head: Q8_HEADS,
                                n_kv_head: Q8_KV_HEADS,
                                head_dim: Q8_DIM,
                                cache_rows: stage_cap,
                                ld,
                                p0: p0 as i64,
                            },
                            span: CpfAttnSpan::FULL,
                            split: seg_split,
                            q_tile: CPF_ATTN_Q_TILE,
                            scale: SCALE,
                            q: q_buf.range(0, q_buf.bytes()).unwrap(),
                            proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                            sinks: None,
                            k_cache: k_stage.range(0, k_stage.bytes()).unwrap(),
                            v_cache: v_stage.range(0, v_stage.bytes()).unwrap(),
                            part: part.range(0, CPF_ATTN_PART_CAP).unwrap(),
                            out: out_staged.range(0, out_staged.bytes()).unwrap(),
                            status: None,
                        },
                        AttnPrefillSegment {
                            key_origin,
                            key_rows,
                            part_index,
                        },
                    )
                    .expect("part");
                }
                ctx.attn_prefill_combine(
                    &stream,
                    AttnPrefillCall {
                        storage: AttnKvStorage::F16,
                        kv_views: None,
                        shape: AttnPrefillShape {
                            m,
                            n_head: Q8_HEADS,
                            n_kv_head: Q8_KV_HEADS,
                            head_dim: Q8_DIM,
                            cache_rows: stage_cap,
                            ld,
                            p0: p0 as i64,
                        },
                        span: CpfAttnSpan::FULL,
                        split: seg_split,
                        q_tile: CPF_ATTN_Q_TILE,
                        scale: SCALE,
                        q: q_buf.range(0, q_buf.bytes()).unwrap(),
                        proj: Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                        sinks: None,
                        k_cache: k_stage.range(0, k_stage.bytes()).unwrap(),
                        v_cache: v_stage.range(0, v_stage.bytes()).unwrap(),
                        part: part.range(0, CPF_ATTN_PART_CAP).unwrap(),
                        out: out_staged.range(0, out_staged.bytes()).unwrap(),
                        status: None,
                    },
                )
                .expect("combine");
            }
        };

        for _ in 0..warmup {
            run_staged();
            run_direct();
        }
        stream.synchronize().expect("warmup sync");

        let mut staged_ms = Vec::with_capacity(iters);
        let mut direct_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            run_staged();
            stream.synchronize().expect("sync");
            staged_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            run_direct();
            stream.synchronize().expect("sync");
            direct_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        staged_ms.sort_by(f64::total_cmp);
        direct_ms.sort_by(f64::total_cmp);
        let med_s = staged_ms[iters / 2];
        let med_d = direct_ms[iters / 2];

        // Parity check on the last run outputs.
        let d_out: Vec<f32> = testkit::read_bytes(&ctx, &out_direct, out_direct.bytes())
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let s_out: Vec<f32> = testkit::read_bytes(&ctx, &out_staged, out_staged.bytes())
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let max_abs = d_out
            .iter()
            .zip(&s_out)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0f64, f64::max);
        let staged_mode = if kv_len <= stage_cap {
            "full_stage"
        } else {
            "segmented_128k"
        };
        println!(
            "p0={p0:>6} kv_len={kv_len:>6} splits={:>2} staged({staged_mode})={med_s:7.3}ms direct_q8={med_d:7.3}ms speedup={:5.2}x max_abs_diff={max_abs:.3e}",
            plan.max_splits,
            med_s / med_d
        );
    }
}

#[test]
fn q8_d256_g4_matches_f64_staged_fp16_and_graph_replay() {
    use crate::kernels::cuda::CapturePlan;

    if !testkit::device_present("q8_d256_g4_matches_f64_staged_fp16_and_graph_replay") {
        return;
    }
    const G4_HEADS: usize = 16;
    const G4_KV_HEADS: usize = 4;
    let cases = [
        DirectCase {
            name: "g4_p0_0_m1_plain",
            m: 1,
            p0: 0,
            capacity: 64,
            span: CpfAttnSpan::FULL,
            max_splits: 1,
            gate: false,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_p0_0_m13_gated_s4",
            m: 13,
            p0: 0,
            capacity: 128,
            span: CpfAttnSpan::FULL,
            max_splits: 4,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_p0_47_m19_gated_sinks_s8",
            m: 19,
            p0: 47,
            capacity: 128,
            span: CpfAttnSpan::FULL,
            max_splits: 8,
            gate: true,
            sinks: true,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_p0_513_m37_gated_s4",
            m: 37,
            p0: 513,
            capacity: 600,
            span: CpfAttnSpan::FULL,
            max_splits: 4,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_p0_4096_m17_gated_s8",
            m: 17,
            p0: 4096,
            capacity: 4200,
            span: CpfAttnSpan::FULL,
            max_splits: 8,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_window_29_linear",
            m: 19,
            p0: 71,
            capacity: 128,
            span: CpfAttnSpan {
                window: 29,
                ring: 0,
            },
            max_splits: 4,
            gate: true,
            sinks: true,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_window_29_ring_64",
            m: 19,
            p0: 100,
            capacity: 64,
            span: CpfAttnSpan {
                window: 29,
                ring: 64,
            },
            max_splits: 4,
            gate: true,
            sinks: false,
            segmented_stage: None,
        },
        DirectCase {
            name: "g4_segmented_m17_p0_34_stage13",
            m: 17,
            p0: 34,
            capacity: 64,
            span: CpfAttnSpan::FULL,
            max_splits: 1,
            gate: true,
            sinks: true,
            segmented_stage: Some(13),
        },
    ];
    // The staged side runs the F16 kernels at group 4, which needs the dsplit arm; where the
    // arm is the SIMT kernel the launch refuses that group by rule. The skip asks the same
    // device query the rule asks. The direct path's f64 check shares this test, so it skips too.
    let f16_group4 = CudaContext::new()
        .expect("context")
        .attn_prefill_f16_group4_supported()
        .expect("the group 4 device query");
    if !f16_group4 {
        println!("SKIPPED q8_d256_g4_matches_f64_staged_fp16_and_graph_replay: SIMT arm");
        return;
    }
    for case in cases {
        let got = run_direct_vs_staged_for(G4_HEADS, G4_KV_HEADS, case).expect(case.name);
        assert_eq!(got.status_direct, 0, "{}: direct status", case.name);
        assert_eq!(got.status_staged, 0, "{}: staged status", case.name);
        assert_eq!(got.direct.len(), got.reference.len());
        let max_f64 = got
            .direct
            .iter()
            .zip(&got.reference)
            .map(|(&a, &r)| (f64::from(a) - r).abs())
            .fold(0.0f64, f64::max);
        let bound = 8e-3 * got.max_v;
        assert!(
            max_f64 <= bound,
            "{}: f64 delta {max_f64:.6e} > {bound:.6e}",
            case.name
        );
        if got.supported {
            let mut max_ulp: u32 = 0;
            let mut max_abs = 0.0f64;
            for (&d, &s) in got.direct.iter().zip(&got.staged) {
                let abs = (f64::from(d) - f64::from(s)).abs();
                max_abs = max_abs.max(abs);
                if d.to_bits() != s.to_bits() {
                    let ulp = d.to_bits().abs_diff(s.to_bits());
                    max_ulp = max_ulp.max(ulp);
                }
            }
            assert_eq!(
                max_ulp, 0,
                "{}: direct Q8 g4 dsplit differs from kv8_dequant + F16 dsplit (max_ulp={max_ulp}, max_abs={max_abs:.6e})",
                case.name
            );
            eprintln!(
                "Q8_D256_G4_PARITY {} supported=true max_f64={max_f64:.3e} staged_max_ulp={max_ulp}",
                case.name
            );
        }
    }

    // CUDA Graph capture + replay bit-exactness for direct Q8 group=4 prefill.
    let m = 19usize;
    let p0 = 64usize;
    let capacity = 128usize;
    let cache = build_q8_cache_for(G4_KV_HEADS, capacity, 0xD256_4444);
    let mut rng = Rng::new(0xD256_7777);
    let q_len = m * G4_HEADS * Q8_DIM;
    let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 0.4) as f32).collect();
    let ld = G4_HEADS * 2 * Q8_DIM;
    let proj_vals: Vec<f32> = (0..m * ld).map(|_| (rng.normal() * 0.7) as f32).collect();
    let shape = AttnPrefillShape {
        m,
        n_head: G4_HEADS,
        n_kv_head: G4_KV_HEADS,
        head_dim: Q8_DIM,
        cache_rows: capacity,
        ld,
        p0: p0 as i64,
    };
    let split = CpfAttnSplit {
        max_splits: 4,
        min_keys: 32,
    };
    let part_bytes = cpf_attn_part_bytes(
        CpfAttnGeometry {
            m,
            n_head: G4_HEADS,
            n_kv_head: G4_KV_HEADS,
            head_dim: Q8_DIM,
        },
        CpfAttnPlan {
            q_tile: CPF_ATTN_Q_TILE,
            max_splits: split.max_splits,
            min_keys: split.min_keys,
        },
    )
    .expect("part_bytes");
    let ctx = CudaContext::new().expect("ctx");
    let stream = ctx.stream().expect("stream");
    let q_buf = ctx.upload(&le(&q_vals)).unwrap();
    let proj_buf = ctx.upload(&le(&proj_vals)).unwrap();
    let k_codes = ctx.upload(&cache.codes[0]).unwrap();
    let v_codes = ctx.upload(&cache.codes[1]).unwrap();
    let k_scales = ctx.upload(&le16(&cache.scales[0])).unwrap();
    let v_scales = ctx.upload(&le16(&cache.scales[1])).unwrap();
    let part_buf = ctx.upload(&vec![PART_FILL; part_bytes]).unwrap();
    let out_buf = ctx.upload(&vec![OUT_FILL; q_len * 4]).unwrap();
    let st_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
    let views = [
        kv8_plane_view(
            k_codes.range(0, k_codes.bytes()).unwrap(),
            k_scales.range(0, k_scales.bytes()).unwrap(),
            capacity,
            Q8_DIM,
        ),
        kv8_plane_view(
            v_codes.range(0, v_codes.bytes()).unwrap(),
            v_scales.range(0, v_scales.bytes()).unwrap(),
            capacity,
            Q8_DIM,
        ),
    ];
    let run_once = || -> Result<(), EngError> {
        ctx.attn_prefill(
            &stream,
            AttnPrefillCall {
                storage: views[0].layout.storage,
                kv_views: Some(views),
                shape,
                span: CpfAttnSpan::FULL,
                split,
                q_tile: CPF_ATTN_Q_TILE,
                scale: SCALE,
                q: q_buf.range(0, q_buf.bytes())?,
                proj: Some(proj_buf.range(0, proj_buf.bytes())?),
                sinks: None,
                k_cache: views[0].payload,
                v_cache: views[1].payload,
                part: part_buf.range(0, part_bytes)?,
                out: out_buf.range(0, out_buf.bytes())?,
                status: Some(st_buf.range(0, 4)?),
            },
        )
    };
    run_once().expect("eager");
    stream.synchronize().expect("sync eager");
    let eager_bytes = testkit::read_bytes(&ctx, &out_buf, out_buf.bytes());

    let (graph, ()) = ctx
        .capture(
            &stream,
            CapturePlan {
                pins: &[],
                holds: Vec::new(),
            },
            run_once,
        )
        .expect("capture q8 d256 g4 prefill");
    out_buf
        .write_at(&stream, 0, &vec![OUT_FILL; q_len * 4])
        .expect("poison out");
    graph.launch(&stream).expect("replay");
    stream.synchronize().expect("sync replay");
    let replay_bytes = testkit::read_bytes(&ctx, &out_buf, out_buf.bytes());
    assert_eq!(
        eager_bytes, replay_bytes,
        "q8_d256_g4 prefill CUDA Graph replay diverged from eager"
    );
}
