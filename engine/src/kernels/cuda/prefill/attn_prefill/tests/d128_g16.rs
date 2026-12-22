//! Tests and microbenchmark for generalized tensor-core `attn_prefill` at `D = 128, G = 16`
//! (e.g. MiniCPM5: 32 query heads, 2 kv heads, head_dim 128), comparing two 8-head GQA `dsplit`
//! sub-tiles vs native 16-head GQA FA2 (`8` warps / 48 KiB vs `16` warps / 80 KiB) for both F16 and
//! Int8G32 KV storage.

use super::super::{AttnBlockTable, AttnKvView, cpf_attn_launch_plan, kv8_plane_view};
use super::*;
use crate::kernels::attention_reference::oracle::sdpa_f64;

const D128_HEADS: usize = 32;
const D128_KV_HEADS: usize = 2;
const D128_DIM: usize = 128;
const D128_GROUPS: usize = D128_DIM / 32;
const D128_SCALE: f32 = 0.08838835; // 1 / sqrt(128)
const FILL_PART: u8 = 0x5A;
const FILL_OUT: u8 = 0xA5;

fn le32(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn le16_vec(xs: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_f32(ctx: &CudaContext, buf: &DeviceBuffer) -> Vec<f32> {
    testkit::read_bytes(ctx, buf, buf.bytes())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

struct CaseSpec {
    name: &'static str,
    m: usize,
    p0: usize,
    capacity: usize,
    span: CpfAttnSpan,
    max_splits: usize,
    gate: bool,
    sinks: bool,
}

#[test]
fn d128_g16_probe_reports_resources_and_occupancy() {
    if !testkit::device_present("d128_g16_probe_reports_resources_and_occupancy") {
        return;
    }
    let ctx = CudaContext::new().expect("ctx");
    let labels = [
        (0, "f16_sub8_dsplit"),
        (1, "f16_fa2_8w_48k"),
        (2, "f16_fa2_16w_80k"),
        (3, "q8_fa2_8w_48k"),
        (4, "q8_fa2_16w_80k"),
    ];
    for (mode, name) in labels {
        let p = ctx.attn_prefill_d128_g16_probe(mode).expect(name);
        println!(
            "D128_G16_PROBE {name}: supported={} regs={} local_bytes={} smem_bytes={} blocks_per_sm={}",
            p.supported, p.regs, p.local_bytes, p.smem_bytes, p.blocks_per_sm
        );
        if mode >= 1 && p.supported {
            assert_eq!(p.local_bytes, 0, "{name}: must not spill registers");
            assert!(p.blocks_per_sm >= 1, "{name}: zero occupancy");
        }
    }
}

#[test]
fn d128_g16_f16_modes_match_f64_across_spans() {
    if !testkit::device_present("d128_g16_f16_modes_match_f64_across_spans") {
        return;
    }
    let cases = [
        CaseSpec {
            name: "p0_0_m1_plain",
            m: 1,
            p0: 0,
            capacity: 64,
            span: CpfAttnSpan::FULL,
            max_splits: 1,
            gate: false,
            sinks: false,
        },
        CaseSpec {
            name: "p0_0_m17_gated_s4",
            m: 17,
            p0: 0,
            capacity: 128,
            span: CpfAttnSpan::FULL,
            max_splits: 4,
            gate: true,
            sinks: false,
        },
        CaseSpec {
            name: "p0_47_m33_gated_sinks_s8",
            m: 33,
            p0: 47,
            capacity: 160,
            span: CpfAttnSpan::FULL,
            max_splits: 8,
            gate: true,
            sinks: true,
        },
        CaseSpec {
            name: "window_29_linear",
            m: 21,
            p0: 71,
            capacity: 128,
            span: CpfAttnSpan {
                window: 29,
                ring: 0,
            },
            max_splits: 3,
            gate: true,
            sinks: true,
        },
        CaseSpec {
            name: "ring_64_window_29",
            m: 19,
            p0: 91,
            capacity: 64,
            span: CpfAttnSpan {
                window: 29,
                ring: 64,
            },
            max_splits: 3,
            gate: true,
            sinks: false,
        },
    ];

    let ctx = CudaContext::new().expect("ctx");
    let stream = ctx.stream().expect("stream");
    for case in cases {
        let mut rng = Rng::new(0x1281_6000 ^ (case.m as u64) ^ ((case.p0 as u64) << 16));
        let q_len = case.m * D128_HEADS * D128_DIM;
        let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 0.45) as f32).collect();
        let ld = D128_HEADS * 2 * D128_DIM;
        let proj_vals: Vec<f32> = (0..case.m * ld)
            .map(|_| (rng.normal() * 0.6) as f32)
            .collect();
        let sink_vals: Vec<f32> = (0..D128_HEADS).map(|h| (h as f32 - 15.5) * 0.1).collect();
        let kv_elems = case.capacity * D128_KV_HEADS * D128_DIM;
        let k_bits: Vec<u16> = (0..kv_elems)
            .map(|_| f16_bits((rng.normal() * 0.35) as f32))
            .collect();
        let v_bits: Vec<u16> = (0..kv_elems)
            .map(|_| f16_bits((rng.normal() * 0.5) as f32))
            .collect();
        let k_f64: Vec<f64> = k_bits.iter().map(|&b| f64::from(f16_to_f32(b))).collect();
        let v_f64: Vec<f64> = v_bits.iter().map(|&b| f64::from(f16_to_f32(b))).collect();
        let max_v = v_f64.iter().fold(0.0f64, |a, &x| a.max(x.abs())).max(1.0);
        let q_f64: Vec<f64> = q_vals
            .iter()
            .map(|&v| f64::from(f16_to_f32(f16_bits(v))))
            .collect();
        let unroll_kv = |src: &[f64]| -> Vec<f64> {
            if case.span.ring == 0 {
                return src.to_vec();
            }
            let total_pos = case.p0 + case.m;
            let row_elems = D128_KV_HEADS * D128_DIM;
            let mut out = Vec::with_capacity(total_pos * row_elems);
            for pos in 0..total_pos {
                let slot = pos % (case.span.ring as usize);
                out.extend_from_slice(&src[slot * row_elems..(slot + 1) * row_elems]);
            }
            out
        };
        let (k_ref, v_ref, ref_len) = if case.span.ring > 0 {
            (unroll_kv(&k_f64), unroll_kv(&v_f64), case.p0 + case.m)
        } else {
            (k_f64, v_f64, case.capacity)
        };
        let sink_f64: Vec<f64> = sink_vals.iter().map(|&v| f64::from(v)).collect();
        let mut reference = sdpa_f64(
            &q_f64,
            &k_ref,
            &v_ref,
            case.m,
            D128_HEADS,
            ref_len,
            D128_DIM,
            16,
            f64::from(D128_SCALE),
            case.p0 as u32,
            0,
            (case.span.window > 0).then_some(case.span.window as u32),
            case.sinks.then_some(sink_f64.as_slice()),
        );
        if case.gate {
            for t in 0..case.m {
                for h in 0..D128_HEADS {
                    for d in 0..D128_DIM {
                        let g = f64::from(proj_vals[t * ld + h * 2 * D128_DIM + D128_DIM + d]);
                        reference[(t * D128_HEADS + h) * D128_DIM + d] /= 1.0 + (-g).exp();
                    }
                }
            }
        }

        let part_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m: case.m,
                n_head: D128_HEADS,
                n_kv_head: D128_KV_HEADS,
                head_dim: D128_DIM,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: case.max_splits,
                min_keys: 32,
            },
        )
        .expect("part bytes");
        let q_buf = ctx.upload(&le32(&q_vals)).expect("q");
        let proj_buf = ctx.upload(&le32(&proj_vals)).expect("proj");
        let sink_buf = ctx.upload(&le32(&sink_vals)).expect("sinks");
        let k_buf = ctx.upload(&le16_vec(&k_bits)).expect("k");
        let v_buf = ctx.upload(&le16_vec(&v_bits)).expect("v");
        let part_buf = ctx.upload(&vec![FILL_PART; part_bytes]).expect("part");
        let out_buf = ctx.upload(&vec![FILL_OUT; q_len * 4]).expect("out");
        let st_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

        for mode in [0, 1, 2] {
            let probe = ctx.attn_prefill_d128_g16_probe(mode).expect("probe");
            if !probe.supported && mode > 0 {
                continue;
            }
            ctx.attn_prefill_d128_g16_mode(
                &stream,
                AttnPrefillCall {
                    storage: AttnKvStorage::F16,
                    kv_views: None,
                    shape: AttnPrefillShape {
                        m: case.m,
                        n_head: D128_HEADS,
                        n_kv_head: D128_KV_HEADS,
                        head_dim: D128_DIM,
                        cache_rows: case.capacity,
                        ld: if case.gate { ld } else { 0 },
                        p0: case.p0 as i64,
                    },
                    span: case.span,
                    split: CpfAttnSplit {
                        max_splits: case.max_splits,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_buf.range(0, q_buf.bytes()).unwrap(),
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()
                        .unwrap(),
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()
                        .unwrap(),
                    k_cache: k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_cache: v_buf.range(0, v_buf.bytes()).unwrap(),
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_buf.range(0, out_buf.bytes()).unwrap(),
                    status: Some(st_buf.range(0, 4).unwrap()),
                },
                mode,
            )
            .expect("launch");
            stream.synchronize().expect("sync");
            let st_bytes = testkit::read_bytes(&ctx, &st_buf, 4);
            let st = i32::from_le_bytes([st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3]]);
            assert_eq!(st, 0, "{} mode {mode}: non-zero status", case.name);
            let got = read_f32(&ctx, &out_buf);
            let max_abs = got
                .iter()
                .zip(&reference)
                .map(|(&a, &r)| (f64::from(a) - r).abs())
                .fold(0.0f64, f64::max);
            let bound = 4e-3 * max_v;
            assert!(
                max_abs <= bound,
                "{} mode {mode}: max_abs={max_abs:.3e} > bound={bound:.3e}",
                case.name
            );
        }
    }
}

struct Q8TestData {
    codes: [Vec<u8>; 2],
    scales: [Vec<u16>; 2],
    values: [Vec<f64>; 2],
    max_v: f64,
}

fn build_q8_d128(n_kv_head: usize, capacity: usize, seed: u64) -> Q8TestData {
    let mut rng = Rng::new(seed);
    let cells = n_kv_head * capacity;
    let mut codes = [vec![0u8; cells * D128_DIM], vec![0u8; cells * D128_DIM]];
    let mut scales = [
        vec![0u16; cells * D128_GROUPS],
        vec![0u16; cells * D128_GROUPS],
    ];
    let mut values = [
        vec![0.0f64; capacity * n_kv_head * D128_DIM],
        vec![0.0f64; capacity * n_kv_head * D128_DIM],
    ];
    for plane in 0..2 {
        let sd = if plane == 0 { 0.35 } else { 0.5 };
        for h in 0..n_kv_head {
            for row in 0..capacity {
                let cell = h * capacity + row;
                for g in 0..D128_GROUPS {
                    let vals: [f32; 32] = std::array::from_fn(|_| (rng.normal() * sd) as f32);
                    let amax = vals.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-6);
                    let s_bits = f16_bits(amax / 127.0);
                    let scale = f16_to_f32(s_bits);
                    scales[plane][cell * D128_GROUPS + g] = s_bits;
                    for (i, &v) in vals.iter().enumerate() {
                        let code = (v / scale).round().clamp(-127.0, 127.0) as i8;
                        let d = g * 32 + i;
                        codes[plane][cell * D128_DIM + d] = code as u8;
                        let dq = f16_to_f32(f16_bits(scale * f32::from(code)));
                        values[plane][(row * n_kv_head + h) * D128_DIM + d] = f64::from(dq);
                    }
                }
            }
        }
    }
    let max_v = values[1]
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1.0);
    Q8TestData {
        codes,
        scales,
        values,
        max_v,
    }
}

#[test]
fn d128_g16_q8_modes_match_f64_across_spans() {
    if !testkit::device_present("d128_g16_q8_modes_match_f64_across_spans") {
        return;
    }
    let cases = [
        CaseSpec {
            name: "q8_p0_0_m1_plain",
            m: 1,
            p0: 0,
            capacity: 64,
            span: CpfAttnSpan::FULL,
            max_splits: 1,
            gate: false,
            sinks: false,
        },
        CaseSpec {
            name: "q8_p0_47_m33_gated_sinks_s8",
            m: 33,
            p0: 47,
            capacity: 160,
            span: CpfAttnSpan::FULL,
            max_splits: 8,
            gate: true,
            sinks: true,
        },
        CaseSpec {
            name: "q8_window_29_linear",
            m: 21,
            p0: 71,
            capacity: 128,
            span: CpfAttnSpan {
                window: 29,
                ring: 0,
            },
            max_splits: 3,
            gate: true,
            sinks: true,
        },
        CaseSpec {
            name: "q8_ring_64_window_29",
            m: 19,
            p0: 91,
            capacity: 64,
            span: CpfAttnSpan {
                window: 29,
                ring: 64,
            },
            max_splits: 3,
            gate: true,
            sinks: false,
        },
    ];
    let ctx = CudaContext::new().expect("ctx");
    let stream = ctx.stream().expect("stream");
    for case in cases {
        let q8 = build_q8_d128(D128_KV_HEADS, case.capacity, 0x9812_8000 ^ (case.m as u64));
        let mut rng = Rng::new(0x9812_8999 ^ (case.p0 as u64));
        let q_len = case.m * D128_HEADS * D128_DIM;
        let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 0.45) as f32).collect();
        let ld = D128_HEADS * 2 * D128_DIM;
        let proj_vals: Vec<f32> = (0..case.m * ld)
            .map(|_| (rng.normal() * 0.6) as f32)
            .collect();
        let sink_vals: Vec<f32> = (0..D128_HEADS).map(|h| (h as f32 - 15.5) * 0.1).collect();

        let q_f64: Vec<f64> = q_vals
            .iter()
            .map(|&v| f64::from(f16_to_f32(f16_bits(v))))
            .collect();
        let unroll_kv = |src: &[f64]| -> Vec<f64> {
            if case.span.ring == 0 {
                return src.to_vec();
            }
            let total_pos = case.p0 + case.m;
            let row_elems = D128_KV_HEADS * D128_DIM;
            let mut out = Vec::with_capacity(total_pos * row_elems);
            for pos in 0..total_pos {
                let slot = pos % (case.span.ring as usize);
                out.extend_from_slice(&src[slot * row_elems..(slot + 1) * row_elems]);
            }
            out
        };
        let (k_ref, v_ref, ref_len) = if case.span.ring > 0 {
            (
                unroll_kv(&q8.values[0]),
                unroll_kv(&q8.values[1]),
                case.p0 + case.m,
            )
        } else {
            (q8.values[0].clone(), q8.values[1].clone(), case.capacity)
        };
        let sink_f64: Vec<f64> = sink_vals.iter().map(|&v| f64::from(v)).collect();
        let mut reference = sdpa_f64(
            &q_f64,
            &k_ref,
            &v_ref,
            case.m,
            D128_HEADS,
            ref_len,
            D128_DIM,
            16,
            f64::from(D128_SCALE),
            case.p0 as u32,
            0,
            (case.span.window > 0).then_some(case.span.window as u32),
            case.sinks.then_some(sink_f64.as_slice()),
        );
        if case.gate {
            for t in 0..case.m {
                for h in 0..D128_HEADS {
                    for d in 0..D128_DIM {
                        let g = f64::from(proj_vals[t * ld + h * 2 * D128_DIM + D128_DIM + d]);
                        reference[(t * D128_HEADS + h) * D128_DIM + d] /= 1.0 + (-g).exp();
                    }
                }
            }
        }

        let part_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m: case.m,
                n_head: D128_HEADS,
                n_kv_head: D128_KV_HEADS,
                head_dim: D128_DIM,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: case.max_splits,
                min_keys: 32,
            },
        )
        .expect("part bytes");
        let q_buf = ctx.upload(&le32(&q_vals)).expect("q");
        let proj_buf = ctx.upload(&le32(&proj_vals)).expect("proj");
        let sink_buf = ctx.upload(&le32(&sink_vals)).expect("sinks");
        let kc = ctx.upload(&q8.codes[0]).expect("kc");
        let vc = ctx.upload(&q8.codes[1]).expect("vc");
        let ks = ctx.upload(&le16_vec(&q8.scales[0])).expect("ks");
        let vs = ctx.upload(&le16_vec(&q8.scales[1])).expect("vs");
        let views: [AttnKvView<'_>; 2] = [
            kv8_plane_view(
                kc.range(0, kc.bytes()).unwrap(),
                ks.range(0, ks.bytes()).unwrap(),
                case.capacity,
                D128_DIM,
            ),
            kv8_plane_view(
                vc.range(0, vc.bytes()).unwrap(),
                vs.range(0, vs.bytes()).unwrap(),
                case.capacity,
                D128_DIM,
            ),
        ];
        let part_buf = ctx.upload(&vec![FILL_PART; part_bytes]).expect("part");
        let out_buf = ctx.upload(&vec![FILL_OUT; q_len * 4]).expect("out");
        let st_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

        for (mode, probe_idx) in [(0, 0), (1, 3), (2, 4)] {
            if mode > 0 {
                let p = ctx.attn_prefill_d128_g16_probe(probe_idx).expect("probe");
                if !p.supported {
                    continue;
                }
            }
            ctx.attn_prefill_d128_g16_mode(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m: case.m,
                        n_head: D128_HEADS,
                        n_kv_head: D128_KV_HEADS,
                        head_dim: D128_DIM,
                        cache_rows: case.capacity,
                        ld: if case.gate { ld } else { 0 },
                        p0: case.p0 as i64,
                    },
                    span: case.span,
                    split: CpfAttnSplit {
                        max_splits: case.max_splits,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_buf.range(0, q_buf.bytes()).unwrap(),
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()
                        .unwrap(),
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()
                        .unwrap(),
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_buf.range(0, out_buf.bytes()).unwrap(),
                    status: Some(st_buf.range(0, 4).unwrap()),
                },
                mode,
            )
            .expect("launch q8");
            stream.synchronize().expect("sync");
            let st_bytes = testkit::read_bytes(&ctx, &st_buf, 4);
            let st = i32::from_le_bytes([st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3]]);
            assert_eq!(st, 0, "{} mode {mode}: non-zero status", case.name);
            let got = read_f32(&ctx, &out_buf);
            let max_abs = got
                .iter()
                .zip(&reference)
                .map(|(&a, &r)| (f64::from(a) - r).abs())
                .fold(0.0f64, f64::max);
            let bound = 8e-3 * q8.max_v;
            assert!(
                max_abs <= bound,
                "{} mode {mode}: max_abs={max_abs:.3e} > bound={bound:.3e}",
                case.name
            );
        }
    }
}

#[test]
fn d128_g16_bench_sub8_vs_fa2_8w_vs_fa2_16w() {
    if !testkit::device_present("d128_g16_bench_sub8_vs_fa2_8w_vs_fa2_16w") {
        return;
    }
    let m = 1024usize;
    let capacity = 32_768usize;
    let ctx = CudaContext::new().expect("ctx");
    let stream = ctx.stream().expect("stream");
    let q_len = m * D128_HEADS * D128_DIM;
    let q_buf = ctx.upload(&vec![0u8; q_len * 4]).expect("q");
    let proj_buf = ctx
        .upload(&vec![0u8; m * D128_HEADS * 2 * D128_DIM * 4])
        .expect("proj");
    let k_f16 = ctx
        .allocate(capacity * D128_KV_HEADS * D128_DIM * 2)
        .expect("kf16");
    let v_f16 = ctx
        .allocate(capacity * D128_KV_HEADS * D128_DIM * 2)
        .expect("vf16");
    let kc = ctx
        .allocate(capacity * D128_KV_HEADS * D128_DIM)
        .expect("kc");
    let vc = ctx
        .allocate(capacity * D128_KV_HEADS * D128_DIM)
        .expect("vc");
    let ks = ctx
        .allocate(capacity * D128_KV_HEADS * D128_GROUPS * 2)
        .expect("ks");
    let vs = ctx
        .allocate(capacity * D128_KV_HEADS * D128_GROUPS * 2)
        .expect("vs");
    let q8_views = [
        kv8_plane_view(
            kc.range(0, kc.bytes()).unwrap(),
            ks.range(0, ks.bytes()).unwrap(),
            capacity,
            D128_DIM,
        ),
        kv8_plane_view(
            vc.range(0, vc.bytes()).unwrap(),
            vs.range(0, vs.bytes()).unwrap(),
            capacity,
            D128_DIM,
        ),
    ];
    let part_buf = ctx.allocate(CPF_ATTN_PART_CAP).expect("part");
    let out_buf = ctx.allocate(q_len * 4).expect("out");
    let geom = CpfAttnGeometry {
        m,
        n_head: D128_HEADS,
        n_kv_head: D128_KV_HEADS,
        head_dim: D128_DIM,
    };

    for p0 in [2_048usize, 31_744usize] {
        let kv_len = p0 + m;
        let plan = cpf_attn_launch_plan(geom, kv_len, 0, CPF_ATTN_SM_COUNT).expect("plan");
        let split = CpfAttnSplit {
            max_splits: plan.max_splits,
            min_keys: plan.min_keys,
        };
        let flops =
            4.0 * D128_DIM as f64 * D128_HEADS as f64 * (p0 as f64 + m as f64 / 2.0) * m as f64;
        for (storage, views_opt, modes) in [
            (
                AttnKvStorage::F16,
                None,
                vec![
                    (0, None, "f16_sub8"),
                    (1, Some(1), "f16_fa2_8w"),
                    (2, Some(2), "f16_fa2_16w"),
                ],
            ),
            (
                q8_views[0].layout.storage,
                Some(q8_views),
                vec![(1, Some(3), "q8_fa2_8w"), (2, Some(4), "q8_fa2_16w")],
            ),
        ] {
            for (mode, probe_idx, label) in modes {
                if let Some(pidx) = probe_idx
                    && !ctx
                        .attn_prefill_d128_g16_probe(pidx)
                        .expect("probe")
                        .supported
                {
                    println!("D128_G16_BENCH {label} p0={p0} m={m}: SKIPPED (unsupported)");
                    continue;
                }
                let run_one = || -> Result<(), EngError> {
                    ctx.attn_prefill_d128_g16_mode(
                        &stream,
                        AttnPrefillCall {
                            storage,
                            kv_views: views_opt,
                            shape: AttnPrefillShape {
                                m,
                                n_head: D128_HEADS,
                                n_kv_head: D128_KV_HEADS,
                                head_dim: D128_DIM,
                                cache_rows: capacity,
                                ld: D128_HEADS * 2 * D128_DIM,
                                p0: p0 as i64,
                            },
                            span: CpfAttnSpan::FULL,
                            split,
                            q_tile: CPF_ATTN_Q_TILE,
                            scale: D128_SCALE,
                            q: q_buf.range(0, q_buf.bytes())?,
                            proj: Some(proj_buf.range(0, proj_buf.bytes())?),
                            sinks: None,
                            k_cache: views_opt
                                .map_or(k_f16.range(0, k_f16.bytes())?, |v| v[0].payload),
                            v_cache: views_opt
                                .map_or(v_f16.range(0, v_f16.bytes())?, |v| v[1].payload),
                            part: part_buf.range(0, CPF_ATTN_PART_CAP)?,
                            out: out_buf.range(0, out_buf.bytes())?,
                            status: None,
                        },
                        mode,
                    )?;
                    stream.synchronize()
                };
                for _ in 0..2 {
                    run_one().expect(label);
                }
                let mut times = Vec::new();
                for _ in 0..7 {
                    let t0 = Instant::now();
                    run_one().expect(label);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[times.len() / 2];
                let tflops = flops / (med * 1e-3) / 1e12;
                println!(
                    "D128_G16_BENCH {label} p0={p0} m={m} splits={}: {med:.3} ms/layer (x28 {:.2} ms), {tflops:.2} TF/s ({:.1}% of 71 TF/s)",
                    split.max_splits,
                    med * 28.0,
                    100.0 * tflops / 71.0
                );
            }
        }
    }
}

#[test]
fn d128_paged_q8_g8_and_g16_match_f64_and_reject_bad_blocks() {
    if !testkit::device_present("d128_paged_q8_g8_and_g16_match_f64_and_reject_bad_blocks") {
        return;
    }
    const BLOCK_TOKENS: usize = 128;
    const TOTAL_BLOCKS: usize = 5; // block 0 is reserved NULL_BLOCK sentinel; usable: 1..5
    const CACHE_ROWS: usize = TOTAL_BLOCKS * BLOCK_TOKENS;
    const LOGICAL_BLOCKS: usize = 4;
    const BOUND_VIOLATION_MASK: i32 = 8;
    let phys_map: [u32; LOGICAL_BLOCKS] = [3, 1, 4, 2];

    let ctx = CudaContext::new().expect("ctx");
    let stream = ctx.stream().expect("stream");
    for g in [2usize, 4, 8, 16] {
        let supported =
            crate::kernels::cuda::native::prefill::attn_prefill::attn_prefill_d128_paged_supported(
                g as i32, true,
            )
            .expect("d128 paged supported query");
        if !supported {
            continue;
        }
        let n_kv_head = D128_KV_HEADS;
        let n_head = n_kv_head * g;
        let q8 = build_q8_d128(
            n_kv_head,
            LOGICAL_BLOCKS * BLOCK_TOKENS,
            0xD128_7000 ^ (g as u64),
        );

        // Scatter logical rows [0..512) into physical blocks [3, 1, 4, 2] inside a 5-block slab.
        let mut p_codes = [
            vec![0u8; n_kv_head * CACHE_ROWS * D128_DIM],
            vec![0u8; n_kv_head * CACHE_ROWS * D128_DIM],
        ];
        let mut p_scales = [
            vec![0u16; n_kv_head * CACHE_ROWS * D128_GROUPS],
            vec![0u16; n_kv_head * CACHE_ROWS * D128_GROUPS],
        ];
        for plane in 0..2 {
            for h in 0..n_kv_head {
                for lrow in 0..(LOGICAL_BLOCKS * BLOCK_TOKENS) {
                    let lb = lrow / BLOCK_TOKENS;
                    let off = lrow % BLOCK_TOKENS;
                    let prow = (phys_map[lb] as usize) * BLOCK_TOKENS + off;
                    let src_c = (h * (LOGICAL_BLOCKS * BLOCK_TOKENS) + lrow) * D128_DIM;
                    let dst_c = (h * CACHE_ROWS + prow) * D128_DIM;
                    p_codes[plane][dst_c..dst_c + D128_DIM]
                        .copy_from_slice(&q8.codes[plane][src_c..src_c + D128_DIM]);
                    let src_s = (h * (LOGICAL_BLOCKS * BLOCK_TOKENS) + lrow) * D128_GROUPS;
                    let dst_s = (h * CACHE_ROWS + prow) * D128_GROUPS;
                    p_scales[plane][dst_s..dst_s + D128_GROUPS]
                        .copy_from_slice(&q8.scales[plane][src_s..src_s + D128_GROUPS]);
                }
            }
        }
        let kc = ctx.upload(&p_codes[0]).expect("kc");
        let vc = ctx.upload(&p_codes[1]).expect("vc");
        let ks = ctx.upload(&le16_vec(&p_scales[0])).expect("ks");
        let vs = ctx.upload(&le16_vec(&p_scales[1])).expect("vs");
        let views: [AttnKvView<'_>; 2] = [
            kv8_plane_view(
                kc.range(0, kc.bytes()).unwrap(),
                ks.range(0, ks.bytes()).unwrap(),
                CACHE_ROWS,
                D128_DIM,
            ),
            kv8_plane_view(
                vc.range(0, vc.bytes()).unwrap(),
                vs.range(0, vs.bytes()).unwrap(),
                CACHE_ROWS,
                D128_DIM,
            ),
        ];
        let mut bt_bytes = Vec::with_capacity(LOGICAL_BLOCKS * 4);
        for b in phys_map {
            bt_bytes.extend_from_slice(&b.to_le_bytes());
        }
        let bt_buf = ctx.upload(&bt_bytes).expect("bt");

        let cases = [
            CaseSpec {
                name: "paged_m1_p0_0",
                m: 1,
                p0: 0,
                capacity: LOGICAL_BLOCKS * BLOCK_TOKENS,
                span: CpfAttnSpan::FULL,
                max_splits: 1,
                gate: false,
                sinks: false,
            },
            CaseSpec {
                name: "paged_cross_128_tail",
                m: 19,
                p0: 120,
                capacity: LOGICAL_BLOCKS * BLOCK_TOKENS,
                span: CpfAttnSpan::FULL,
                max_splits: 2,
                gate: false,
                sinks: false,
            },
            CaseSpec {
                name: "paged_multi_split_gated_sinks",
                m: 33,
                p0: 260,
                capacity: LOGICAL_BLOCKS * BLOCK_TOKENS,
                span: CpfAttnSpan::FULL,
                max_splits: 4,
                gate: true,
                sinks: true,
            },
            CaseSpec {
                name: "paged_multi_cta_g2",
                m: 65,
                p0: 260,
                capacity: LOGICAL_BLOCKS * BLOCK_TOKENS,
                span: CpfAttnSpan::FULL,
                max_splits: 2,
                gate: false,
                sinks: false,
            },
        ];

        for case in cases {
            let mut rng =
                Rng::new(0xD128_8000 ^ (g as u64) ^ (case.m as u64) ^ ((case.p0 as u64) << 12));
            let q_len = case.m * n_head * D128_DIM;
            let q_vals: Vec<f32> = (0..q_len).map(|_| (rng.normal() * 0.45) as f32).collect();
            let ld = n_head * 2 * D128_DIM;
            let proj_vals: Vec<f32> = (0..case.m * ld)
                .map(|_| (rng.normal() * 0.6) as f32)
                .collect();
            let sink_vals: Vec<f32> = (0..n_head)
                .map(|h| (h as f32 - (n_head as f32 - 1.0) * 0.5) * 0.1)
                .collect();
            let q_f64: Vec<f64> = q_vals
                .iter()
                .map(|&v| f64::from(f16_to_f32(f16_bits(v))))
                .collect();
            let sink_f64: Vec<f64> = sink_vals.iter().map(|&v| f64::from(v)).collect();
            let mut reference = sdpa_f64(
                &q_f64,
                &q8.values[0],
                &q8.values[1],
                case.m,
                n_head,
                case.capacity,
                D128_DIM,
                g,
                f64::from(D128_SCALE),
                case.p0 as u32,
                0,
                None,
                case.sinks.then_some(sink_f64.as_slice()),
            );
            if case.gate {
                for t in 0..case.m {
                    for h in 0..n_head {
                        for d in 0..D128_DIM {
                            let gv = f64::from(proj_vals[t * ld + h * 2 * D128_DIM + D128_DIM + d]);
                            reference[(t * n_head + h) * D128_DIM + d] /= 1.0 + (-gv).exp();
                        }
                    }
                }
            }
            let part_bytes = cpf_attn_part_bytes(
                CpfAttnGeometry {
                    m: case.m,
                    n_head,
                    n_kv_head,
                    head_dim: D128_DIM,
                },
                CpfAttnPlan {
                    q_tile: CPF_ATTN_Q_TILE,
                    max_splits: case.max_splits,
                    min_keys: 32,
                },
            )
            .expect("part bytes");
            let q_buf = ctx.upload(&le32(&q_vals)).expect("q");
            let proj_buf = ctx.upload(&le32(&proj_vals)).expect("proj");
            let sink_buf = ctx.upload(&le32(&sink_vals)).expect("sinks");
            let part_buf = ctx.upload(&vec![FILL_PART; part_bytes]).expect("part");
            let out_buf = ctx.upload(&vec![FILL_OUT; q_len * 4]).expect("out");
            let st_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m: case.m,
                        n_head,
                        n_kv_head,
                        head_dim: D128_DIM,
                        cache_rows: CACHE_ROWS,
                        ld: if case.gate { ld } else { 0 },
                        p0: case.p0 as i64,
                    },
                    span: case.span,
                    split: CpfAttnSplit {
                        max_splits: case.max_splits,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_buf.range(0, q_buf.bytes()).unwrap(),
                    proj: case
                        .gate
                        .then(|| proj_buf.range(0, proj_buf.bytes()))
                        .transpose()
                        .unwrap(),
                    sinks: case
                        .sinks
                        .then(|| sink_buf.range(0, sink_buf.bytes()))
                        .transpose()
                        .unwrap(),
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_buf.range(0, out_buf.bytes()).unwrap(),
                    status: Some(st_buf.range(0, 4).unwrap()),
                },
                AttnBlockTable {
                    block_table: bt_buf.range(0, LOGICAL_BLOCKS * 4).unwrap(),
                    max_blocks: LOGICAL_BLOCKS,
                },
            )
            .expect("launch paged d128");
            stream.synchronize().expect("sync");
            let st_bytes = testkit::read_bytes(&ctx, &st_buf, 4);
            let st = i32::from_le_bytes([st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3]]);
            assert_eq!(st, 0, "g={g} {}: non-zero status {st}", case.name);
            let got = read_f32(&ctx, &out_buf);
            let max_abs = got
                .iter()
                .zip(&reference)
                .map(|(&a, &r)| (f64::from(a) - r).abs())
                .fold(0.0f64, f64::max);
            let bound = 8e-3 * q8.max_v;
            assert!(
                max_abs <= bound,
                "g={g} {}: max_abs={max_abs:.3e} > bound={bound:.3e}",
                case.name
            );
        }

        // Invalid block entries (NULL_BLOCK 0 and out-of-range block) must set BOUND_VIOLATION and poison outputs to NaN.
        let m_bad = 10usize;
        let q_len_bad = 17 * n_head * D128_DIM;
        let q_bad = ctx.upload(&vec![0u8; q_len_bad * 4]).expect("q_bad");
        let part_bad_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m: m_bad,
                n_head,
                n_kv_head,
                head_dim: D128_DIM,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: 2,
                min_keys: 32,
            },
        )
        .expect("part_bad");
        let part_bad = ctx
            .upload(&vec![FILL_PART; part_bad_bytes])
            .expect("part_bad");
        for (label, bad_table, m_case) in [
            ("null_block", [3u32, 0u32, 4u32, 2u32], m_bad),
            ("oob_block", [3u32, TOTAL_BLOCKS as u32, 4u32, 2u32], m_bad),
            ("u32_max_block", [3u32, u32::MAX, 4u32, 2u32], m_bad),
            ("single_cell_tail", [3u32, 0u32, 4u32, 2u32], 17usize),
        ] {
            let q_len_case = m_case * n_head * D128_DIM;
            let part_case_bytes = cpf_attn_part_bytes(
                CpfAttnGeometry {
                    m: m_case,
                    n_head,
                    n_kv_head,
                    head_dim: D128_DIM,
                },
                CpfAttnPlan {
                    q_tile: CPF_ATTN_Q_TILE,
                    max_splits: 2,
                    min_keys: 32,
                },
            )
            .expect("part_case");
            let part_case = ctx
                .upload(&vec![FILL_PART; part_case_bytes])
                .expect("part_case");
            let mut bad_bt_bytes = Vec::with_capacity(LOGICAL_BLOCKS * 4);
            for b in bad_table {
                bad_bt_bytes.extend_from_slice(&b.to_le_bytes());
            }
            let bad_bt = ctx.upload(&bad_bt_bytes).expect("bad_bt");
            let out_bad = ctx.upload(&vec![0u8; q_len_case * 4]).expect("out_bad");
            let st_bad = ctx.upload(&0i32.to_le_bytes()).expect("st_bad");
            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m: m_case,
                        n_head,
                        n_kv_head,
                        head_dim: D128_DIM,
                        cache_rows: CACHE_ROWS,
                        ld: 0,
                        p0: 130,
                    },
                    span: CpfAttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: 2,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_bad.range(0, q_len_case * 4).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_case.range(0, part_case_bytes).unwrap(),
                    out: out_bad.range(0, out_bad.bytes()).unwrap(),
                    status: Some(st_bad.range(0, 4).unwrap()),
                },
                AttnBlockTable {
                    block_table: bad_bt.range(0, LOGICAL_BLOCKS * 4).unwrap(),
                    max_blocks: LOGICAL_BLOCKS,
                },
            )
            .expect("launch bad block");
            stream.synchronize().expect("sync bad");
            let st_bytes = testkit::read_bytes(&ctx, &st_bad, 4);
            let st = i32::from_le_bytes([st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3]]);
            assert_ne!(
                st & BOUND_VIOLATION_MASK,
                0,
                "g={g} {label}: expected BOUND_VIOLATION, got {st}"
            );
            let out_vals = read_f32(&ctx, &out_bad);
            assert!(
                out_vals.iter().all(|v| v.is_nan()),
                "g={g} {label}: expected all outputs NaN"
            );
        }

        // Host admission guards: out-of-bounds logical end and window > 0 must be refused.
        let out_g = ctx.upload(&vec![0u8; q_len_bad * 4]).expect("out_g");
        assert!(
            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m: m_bad,
                        n_head,
                        n_kv_head,
                        head_dim: D128_DIM,
                        cache_rows: CACHE_ROWS,
                        ld: 0,
                        p0: (LOGICAL_BLOCKS * BLOCK_TOKENS - 4) as i64,
                    },
                    span: CpfAttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: 2,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_bad.range(0, q_bad.bytes()).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_bad.range(0, part_bad_bytes).unwrap(),
                    out: out_g.range(0, out_g.bytes()).unwrap(),
                    status: None,
                },
                AttnBlockTable {
                    block_table: bt_buf.range(0, LOGICAL_BLOCKS * 4).unwrap(),
                    max_blocks: LOGICAL_BLOCKS,
                },
            )
            .is_err(),
            "g={g}: p0 + m > max_blocks * 128 must be refused"
        );
        assert!(
            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m: m_bad,
                        n_head,
                        n_kv_head,
                        head_dim: D128_DIM,
                        cache_rows: CACHE_ROWS,
                        ld: 0,
                        p0: 0,
                    },
                    span: CpfAttnSpan {
                        window: 64,
                        ring: 0,
                    },
                    split: CpfAttnSplit {
                        max_splits: 2,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_bad.range(0, q_bad.bytes()).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_bad.range(0, part_bad_bytes).unwrap(),
                    out: out_g.range(0, out_g.bytes()).unwrap(),
                    status: None,
                },
                AttnBlockTable {
                    block_table: bt_buf.range(0, LOGICAL_BLOCKS * 4).unwrap(),
                    max_blocks: LOGICAL_BLOCKS,
                },
            )
            .is_err(),
            "g={g}: window > 0 must be refused"
        );
        // Host admission guards: unsupported G=3 and mixed K=Q8/V=F16 must be refused without latching TERMINAL.
        let mut mixed_views = views;
        mixed_views[1].layout.storage = AttnKvStorage::F16;
        mixed_views[1].layout.scales = None;
        mixed_views[1].scales = None;
        assert!(
            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(mixed_views),
                    shape: AttnPrefillShape {
                        m: m_bad,
                        n_head,
                        n_kv_head,
                        head_dim: D128_DIM,
                        cache_rows: CACHE_ROWS,
                        ld: 0,
                        p0: 0,
                    },
                    span: CpfAttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: 2,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_bad.range(0, q_bad.bytes()).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: mixed_views[0].payload,
                    v_cache: mixed_views[1].payload,
                    part: part_bad.range(0, part_bad_bytes).unwrap(),
                    out: out_g.range(0, out_g.bytes()).unwrap(),
                    status: None,
                },
                AttnBlockTable {
                    block_table: bt_buf.range(0, LOGICAL_BLOCKS * 4).unwrap(),
                    max_blocks: LOGICAL_BLOCKS,
                },
            )
            .is_err(),
            "g={g}: mixed K=Q8/V=F16 must be refused"
        );
        let g3_bytes = m_bad * 3 * n_kv_head * D128_DIM * 4;
        let q_g3 = ctx.upload(&vec![0u8; g3_bytes]).expect("q_g3");
        let out_g3 = ctx.upload(&vec![0u8; g3_bytes]).expect("out_g3");
        assert!(
            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: views[0].layout.storage,
                    kv_views: Some(views),
                    shape: AttnPrefillShape {
                        m: m_bad,
                        n_head: 3 * n_kv_head,
                        n_kv_head,
                        head_dim: D128_DIM,
                        cache_rows: CACHE_ROWS,
                        ld: 0,
                        p0: 0,
                    },
                    span: CpfAttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: 2,
                        min_keys: 32,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: D128_SCALE,
                    q: q_g3.range(0, g3_bytes).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: views[0].payload,
                    v_cache: views[1].payload,
                    part: part_bad.range(0, part_bad_bytes).unwrap(),
                    out: out_g3.range(0, g3_bytes).unwrap(),
                    status: None,
                },
                AttnBlockTable {
                    block_table: bt_buf.range(0, LOGICAL_BLOCKS * 4).unwrap(),
                    max_blocks: LOGICAL_BLOCKS,
                },
            )
            .is_err(),
            "g={g}: G=3 must be refused on paged D=128"
        );
    }
}
