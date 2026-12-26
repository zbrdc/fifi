//! Bitwise old-vs-new fixture for the q8 group-scalar hoist: the hoisted kernel and the
//! pre-hoist per-element math are two template instantiations in one ELF, run on identical
//! device inputs, and every output byte (out, part, guards, slack) must be equal. Determinism
//! is the property under test: same accumulation order, only the scalar loads move. Full-attn
//! mode only; the segmented mode shares the same kernel body and stays covered by the numerical
//! tests.

use super::*;

/// One run's snapshot: out bytes, part bytes, status word, whole status buffer.
type RunSnapshot = (Vec<u8>, Vec<u8>, i32, Vec<u8>);

/// Enrich a plane's scales with the 7/3/5 hash: q8.rs's plane() keeps its 4-value hash for the
/// ungated oracle test, so the fixture rewrites scale bytes here (and the mirrored f64 values,
/// signed-aware like spike_v) for the wider per-row variety the tolerance evidence wants.
fn enrich_scales(p: &mut Plane, shape: AttnPrefillShape, signed: bool, role: usize) {
    let AttnKvStorage::Q8Affine { group_size, .. } = p.layout.storage else {
        panic!("test storage")
    };
    let Some(scales) = p.layout.scales else {
        return;
    };
    for row in 0..shape.cache_rows {
        for h in 0..shape.n_kv_head {
            for g in 0..shape.head_dim / group_size {
                let scale = (1 + (7 * row + 3 * h + 5 * g + role) % 11) as f32 / 128.0;
                let offset = ORIGINS[1]
                    + row * scales.strides.time_stride_bytes
                    + h * scales.strides.head_stride_bytes
                    + g * scales.group_stride_bytes;
                put_scalar(&mut p.bytes[1], offset, scales.dtype, scale);
                for lane in 0..group_size {
                    let d = g * group_size + lane;
                    let code = p.bytes[0][ORIGINS[0]
                        + row * p.layout.payload_strides.time_stride_bytes
                        + h * p.layout.payload_strides.head_stride_bytes
                        + d];
                    let code = if signed {
                        f64::from(code as i8)
                    } else {
                        f64::from(code)
                    };
                    p.values[(row * shape.n_kv_head + h) * shape.head_dim + d] =
                        scale as f64 * code;
                }
            }
        }
    }
}

/// Plant whole-row V code spikes: window-boundary errors that leak an invisible key, or miss a
/// visible one, move the output by whole units instead of rounding noise.
fn spike_v(v: &mut Plane, shape: AttnPrefillShape, rows: &[usize], signed: bool) {
    let AttnKvStorage::Q8Affine { group_size, .. } = v.layout.storage else {
        panic!("test storage")
    };
    for &row in rows {
        for h in 0..shape.n_kv_head {
            for d in 0..shape.head_dim {
                let offset = ORIGINS[0]
                    + row * v.layout.payload_strides.time_stride_bytes
                    + h * v.layout.payload_strides.head_stride_bytes
                    + d;
                let code: u8 = if d % 2 == 0 {
                    127
                } else if signed {
                    129
                } else {
                    255
                };
                v.bytes[0][offset] = code;
                let code = if signed {
                    f64::from(code as i8)
                } else {
                    f64::from(code)
                };
                let scale = f64::from(
                    (1 + (7 * row + 3 * h + 5 * (d / group_size) + 1) % 11) as f32 / 128.0,
                );
                v.values[(row * shape.n_kv_head + h) * shape.head_dim + d] = scale * code;
            }
        }
    }
}

fn hoist_case(
    case: Case,
    min_keys: usize,
    v_spikes: &[usize],
    q_overflow: bool,
) -> Result<Vec<RunSnapshot>, EngError> {
    let shape = case.shape;
    let storage = AttnKvStorage::Q8Affine {
        group_size: case.group_size,
        signed: case.signed,
    };
    let mut k = plane(shape, storage, case.scalar, 0);
    let mut v = plane(shape, storage, case.scalar, 1);
    // The 7/3/5 scale hash lives here (q8.rs's plane keeps its 4-value hash for the ungated
    // oracle test).
    enrich_scales(&mut k, shape, case.signed, 0);
    enrich_scales(&mut v, shape, case.signed, 1);
    if !v_spikes.is_empty() {
        spike_v(&mut v, shape, v_spikes, case.signed);
    }
    let q_len = shape.m * shape.n_head * shape.head_dim;
    let kv_len = shape.cache_rows * shape.n_kv_head * shape.head_dim;
    let input = Data {
        // Finite q at -FLT_MAX overflows the dot product to -inf, so a visible key's score is
        // non-finite and the row must poison to NaN.
        q: if q_overflow {
            vec![-f32::MAX; q_len]
        } else {
            (0..q_len)
                .map(|i| ((i % 31) as f32 - 15.0) / 256.0)
                .collect()
        },
        k: vec![0; kv_len],
        v: vec![0; kv_len],
        proj: vec![0.25; shape.m * shape.ld],
    };
    let split = CpfAttnSplit {
        max_splits: case.splits,
        min_keys,
    };
    let mut fx = Fx::with_data(shape, split, case.gate, true, &input)?;
    fx.span = case.span;
    let [kb, vb] = [k.upload(&fx.ctx)?, v.upload(&fx.ctx)?];
    let views = [k.view(&kb)?, v.view(&vb)?];
    let sinks: Vec<f32> = (0..shape.n_head).map(|h| h as f32 / 16.0 - 1.0).collect();
    if case.sinks {
        fx.sink_buf = Some(fx.ctx.upload(&le(&sinks))?);
    }
    let call = || -> Result<AttnPrefillCall<'_>, EngError> {
        let mut call = fx.call()?;
        call.storage = storage;
        call.k_cache = views[0].payload;
        call.v_cache = views[1].payload;
        call.kv_views = Some(views);
        Ok(call)
    };
    let mut snapshots = Vec::new();
    for reference in [false, false, true] {
        fx.reset_outputs()?;
        if reference {
            fx.ctx.attn_prefill_q8_reference(&fx.stream, call()?)?;
        } else {
            fx.ctx.attn_prefill(&fx.stream, call()?)?;
        }
        fx.stream.synchronize()?;
        assert!(
            fx.bytes(PART)[fx.base[PART].2..]
                .iter()
                .all(|&b| b == PART_FILL),
            "part slack tail mutated"
        );
        snapshots.push((
            fx.bytes(OUT),
            fx.bytes(PART),
            fx.status_word(),
            fx.bytes(STATUS),
        ));
    }
    Ok(snapshots)
}

#[test]
fn q8_group_scalar_hoist_is_bit_identical_to_per_element_math() {
    if !testkit::device_present("q8_group_scalar_hoist_is_bit_identical_to_per_element_math") {
        return;
    }
    let flint = |m: usize, p0: i64, span: CpfAttnSpan, splits: usize| Case {
        shape: AttnPrefillShape {
            m,
            n_head: 32,
            n_kv_head: 8,
            head_dim: 128,
            cache_rows: if span.ring > 0 { 2048 } else { 3200 },
            ld: 0,
            p0,
        },
        signed: true,
        group_size: 32,
        scalar: (Dtype::F16, None),
        span,
        splits,
        sinks: true,
        gate: false,
        segmented: false,
    };
    let list = || -> Vec<Case> {
        vec![
            // Production prefill shape: one row at depth 3200, full attention.
            flint(1, 3199, CpfAttnSpan::FULL, 1),
            // A whole C8 chunk at depth, and the same through the split path.
            flint(8, 3192, CpfAttnSpan::FULL, 4),
            // Sliding window 513 at depth (the boundary case of the depth-513 ring form).
            flint(
                8,
                3192,
                CpfAttnSpan {
                    window: 513,
                    ring: 0,
                },
                2,
            ),
            // Ring wrap: absolute positions straddle a ring multiple, physical rows rotate.
            flint(
                8,
                4100,
                CpfAttnSpan {
                    window: 513,
                    ring: 2048,
                },
                2,
            ),
            // Padding warps (D64 runs 128 threads) and four groups per warp lane span (D256).
            Case {
                shape: AttnPrefillShape {
                    m: 17,
                    n_head: 4,
                    n_kv_head: 2,
                    head_dim: 64,
                    cache_rows: 65,
                    // The gate path needs a real proj: ld = n_head * 2 * head_dim (check_span_split).
                    ld: 4 * 2 * 64,
                    p0: 48,
                },
                signed: true,
                group_size: 32,
                scalar: (Dtype::F16, None),
                span: CpfAttnSpan {
                    window: 19,
                    ring: 0,
                },
                splits: 4,
                sinks: false,
                gate: true,
                segmented: false,
            },
            Case {
                shape: AttnPrefillShape {
                    m: 17,
                    n_head: 6,
                    n_kv_head: 2,
                    head_dim: 256,
                    cache_rows: 65,
                    ld: 0,
                    p0: 48,
                },
                signed: false,
                group_size: 32,
                scalar: (Dtype::F16, Some(Dtype::F16)),
                span: CpfAttnSpan::FULL,
                splits: 4,
                sinks: true,
                gate: false,
                segmented: false,
            },
            // Control: group_size != 32 keeps both instantiations on the per-element path.
            Case {
                shape: AttnPrefillShape {
                    m: 17,
                    n_head: 4,
                    n_kv_head: 2,
                    head_dim: 128,
                    cache_rows: 65,
                    ld: 0,
                    p0: 48,
                },
                signed: true,
                group_size: 64,
                scalar: (Dtype::F16, None),
                span: CpfAttnSpan::FULL,
                splits: 4,
                sinks: false,
                gate: false,
                segmented: false,
            },
            // A D128 unsigned+bias ROUTING case (the only other unsigned+bias arm is D256,
            // which the predicate never routes tiled).
            Case {
                shape: AttnPrefillShape {
                    m: 8,
                    n_head: 32,
                    n_kv_head: 8,
                    head_dim: 128,
                    cache_rows: 3200,
                    ld: 0,
                    p0: 3192,
                },
                signed: false,
                group_size: 32,
                scalar: (Dtype::F16, Some(Dtype::F16)),
                span: CpfAttnSpan::FULL,
                splits: 2,
                sinks: false,
                gate: false,
                segmented: false,
            },
        ]
    };
    for case in list() {
        check_hoist_case(case, 32, &[]);
    }
}

/// One bitwise assertion pass over a case's runs (hoisted, hoisted repeat, reference).
fn check_hoist_case(case: Case, min_keys: usize, v_spikes: &[usize]) {
    let shape = case.shape;
    let mut result =
        hoist_case(case, min_keys, v_spikes, false).expect("q8 hoist fixture device phase");
    let (out_r, part_r, status_r, status_bytes_r) = result.pop().expect("reference run");
    let (out_h, part_h, status_h, status_bytes_h) = result.pop().expect("second run");
    let (_out_n2, _part_n2, _, _status_bytes_n2) = result.pop().expect("first run");
    let label = format!(
        "D{}/GQA{}/m{}/window{}/ring{}/group{}",
        shape.head_dim,
        shape.n_head / shape.n_kv_head,
        shape.m,
        case.span.window,
        case.span.ring,
        case.group_size,
    );
    assert_eq!(status_h, 0, "hoisted status {label}");
    assert_eq!(status_r, 0, "reference status {label}");
    assert_eq!(status_bytes_h, status_bytes_r, "status bytes {label}");
    let out_bytes = shape.m * shape.n_head * shape.head_dim * 4;
    for (name, out) in [
        ("first", &_out_n2),
        ("second", &out_h),
        ("reference", &out_r),
    ] {
        assert!(
            out[out_bytes..].iter().all(|&b| b == 0x55),
            "slack tail mutated by {name} run {label}"
        );
    }
    assert_eq!(out_h, out_r, "out bytes {label}");
    assert_eq!(part_h, part_r, "part bytes {label}");
}

/// Regression: a visible key whose score overflows to -inf on finite inputs (q = -FLT_MAX) must
/// poison the row to NaN rather than skip it with a silent zero weight. Unsigned codes and no
/// sinks or bias keep each dot term at -inf.
#[test]
fn q8_visible_overflow_poisons_like_the_old_kernel() {
    if !testkit::device_present("q8_visible_overflow_poisons_like_the_old_kernel") {
        return;
    }
    let case = Case {
        shape: AttnPrefillShape {
            m: 1,
            n_head: 32,
            n_kv_head: 4,
            head_dim: 128,
            cache_rows: 2,
            ld: 0,
            p0: 1,
        },
        signed: false,
        group_size: 32,
        scalar: (Dtype::F16, None),
        span: CpfAttnSpan::FULL,
        splits: 1,
        sinks: false,
        gate: false,
        segmented: false,
    };
    let out_bytes = case.shape.m * case.shape.n_head * case.shape.head_dim * 4;
    let mut runs = hoist_case(case, 32, &[], true).expect("q8 overflow fixture device phase");
    let (out_r, _, status_r, status_bytes_r) = runs.pop().expect("reference run");
    let second = runs.pop().expect("second run");
    let first = runs.pop().expect("first run");
    assert_eq!(first, second, "determinism");
    assert_eq!(second.2, 0, "status");
    assert_eq!(status_r, 0, "reference status");
    assert_eq!(second.3, status_bytes_r, "status bytes");
    for (name, out) in [
        ("first", &first.0),
        ("second", &second.0),
        ("reference", &out_r),
    ] {
        assert!(
            out[out_bytes..].iter().all(|&b| b == 0x55),
            "slack tail mutated by {name} run"
        );
        let finite = out[..out_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|c| !f32::from_le_bytes(**c).is_nan())
            .count();
        assert_eq!(finite, 0, "{name} run kept {finite} finite floats");
    }
}

/// Report-only microbench: the kernel is ~140x off the bandwidth floor at m=1 (~26 MB unique
/// bytes vs 4.26 ms), so the cost is latency/parallelism, not instruction issue. These arms
/// measure the gaps before any redesign is picked: dtype gap (q8 reference vs the F16 kernel),
/// row batching (m=8 one launch vs 8 x m=1), split parallelism (max_splits=8). Host-timed per
/// launch with explicit sync (the engine has no CUDA-event API; kernels are ~ms). Asserts
/// NOTHING - the design decision belongs to the reviewers.
#[test]
fn q8_prefill_parallelism_microbench_report() {
    use std::time::Instant;
    if !testkit::device_present("q8_prefill_parallelism_microbench_report") {
        return;
    }
    const WARM: usize = 5;
    const N: usize = 20;

    #[derive(Clone, Copy)]
    enum Arm {
        Q8Reference,
        F16,
    }
    fn arm_name(a: Arm) -> &'static str {
        match a {
            Arm::Q8Reference => "q8-reference",
            Arm::F16 => "f16",
        }
    }

    // (arm, m, max_splits, min_keys): v3 arms at the production flint shape. The pair
    // (41, 256) is what cpf_attn_launch_plan returns for m1/KVH4 (pinned by the host
    // test); min_keys 128 is the only remaining planner knob. The F16 m8 arm stays
    // report-only: if m-amortisation holds at the production plan, batching a whole
    // 8-row piece into one launch is a separate queued lever for the default F16 path.
    let arms: [(Arm, usize, usize, usize); 5] = [
        (Arm::Q8Reference, 1, 1, 32),
        (Arm::Q8Reference, 1, 41, 256),
        (Arm::Q8Reference, 1, 41, 128),
        (Arm::F16, 1, 41, 256),
        (Arm::F16, 8, 41, 256),
    ];

    fn stats(mut xs: Vec<u128>) -> String {
        xs.sort_unstable();
        let n = xs.len();
        let mean = xs.iter().sum::<u128>() as f64 / n as f64;
        format!("{} {} {:.0} {}", xs[0], xs[n / 2], mean, xs[n - 1])
    }

    fn bench_arm(arm: Arm, m: usize, max_splits: usize, min_keys: usize) {
        let shape = AttnPrefillShape {
            m,
            n_head: 32,
            n_kv_head: 4,
            head_dim: 128,
            cache_rows: 3200,
            ld: 0,
            p0: 3200 - m as i64,
        };
        let q8 = !matches!(arm, Arm::F16);
        let storage = AttnKvStorage::Q8Affine {
            group_size: 32,
            signed: true,
        };
        let k = q8.then(|| plane(shape, storage, (Dtype::F16, None), 0));
        let v = q8.then(|| plane(shape, storage, (Dtype::F16, None), 1));
        let input = Data {
            q: vec![1.0 / 256.0; shape.m * shape.n_head * shape.head_dim],
            k: vec![0u16; shape.cache_rows * shape.n_kv_head * shape.head_dim],
            v: vec![0u16; shape.cache_rows * shape.n_kv_head * shape.head_dim],
            proj: Vec::new(),
        };
        let fx = Fx::with_data(
            shape,
            CpfAttnSplit {
                max_splits,
                min_keys,
            },
            false,
            true,
            &input,
        )
        .expect("microbench harness");
        // Owned buffers stay in scope; the views borrow them for the whole arm loop.
        let kb = k.as_ref().map(|p| p.upload(&fx.ctx).expect("k upload"));
        let vb = v.as_ref().map(|p| p.upload(&fx.ctx).expect("v upload"));
        let views = match (k.as_ref(), v.as_ref(), kb.as_ref(), vb.as_ref()) {
            (Some(kp), Some(vp), Some(kb), Some(vb)) => {
                Some([kp.view(kb).expect("k view"), vp.view(vb).expect("v view")])
            }
            _ => None,
        };
        let sinks: Vec<f32> = (0..shape.n_head).map(|h| h as f32 / 16.0 - 1.0).collect();
        let sink_buf = fx.ctx.upload(&le(&sinks)).expect("sinks");
        let call = || -> AttnPrefillCall<'_> {
            let mut call = fx.call().expect("call");
            call.sinks = Some(sink_buf.range(0, shape.n_head * 4).expect("sink range"));
            if q8 {
                call.storage = storage;
                let views = views.as_ref().expect("q8 views");
                call.k_cache = views[0].payload;
                call.v_cache = views[1].payload;
                call.kv_views = Some(*views);
            }
            call
        };
        let run = || {
            if matches!(arm, Arm::Q8Reference) {
                fx.ctx
                    .attn_prefill_q8_reference(&fx.stream, call())
                    .expect("reference launch");
            } else {
                fx.ctx.attn_prefill(&fx.stream, call()).expect("launch");
            }
            fx.stream.synchronize().expect("sync");
        };
        for _ in 0..WARM {
            run();
        }
        let mut per_launch = Vec::new();
        for _ in 0..N {
            let t = Instant::now();
            run();
            per_launch.push(t.elapsed().as_micros());
        }
        let t = Instant::now();
        for _ in 0..N {
            if matches!(arm, Arm::Q8Reference) {
                fx.ctx
                    .attn_prefill_q8_reference(&fx.stream, call())
                    .expect("reference launch");
            } else {
                fx.ctx.attn_prefill(&fx.stream, call()).expect("launch");
            }
        }
        fx.stream.synchronize().expect("sync");
        let batched = t.elapsed().as_micros();
        // Grid: old path (splits x n_head) blocks of 128 threads (4 warps); tiled path
        // (q_tiles x n_kv_head x splits) blocks of 256 threads (8 warps). The printed
        // warps/SM assumes a 3090's 82 SMs (CPF_ATTN_SM_COUNT is the planner's figure).
        let kernel = match arm {
            Arm::Q8Reference => "attn_prefill_part_q8_k<128>",
            Arm::F16 => "attn_prefill_part_dsplit_k<128,8>",
        };
        let (blocks, warps_per_block) = (max_splits * shape.n_head, 4);
        eprintln!(
            "Q8_MICROBENCH_V3 {}[kernel={kernel}] m{} splits{}/mk{}: min/med/mean/max [{}] us, batched{} {:.0} us/launch, blocks {} warps/SM<= {:.2}",
            arm_name(arm),
            m,
            max_splits,
            min_keys,
            stats(per_launch),
            N,
            batched as f64 / N as f64,
            blocks,
            (blocks * warps_per_block) as f64 / 82.0,
        );
    }

    // One line per arm or an explicit ARM-REFUSED line; the test fails if any
    // expected arm is missing, so a refused arm can never masquerade as a pass.
    let mut reported: Vec<&str> = Vec::new();
    for (arm, m, max_splits, min_keys) in arms {
        let name = arm_name(arm);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            bench_arm(arm, m, max_splits, min_keys);
        }));
        match r {
            Ok(()) => reported.push(name),
            Err(e) => eprintln!(
                "Q8_MICROBENCH_V3 {} m{} splits{}/mk{}: ARM-REFUSED {:?}",
                name,
                m,
                max_splits,
                min_keys,
                e.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| { e.downcast_ref::<&str>().map(|s| s.to_string()) })
            ),
        }
    }
    let expected: Vec<&str> = arms.iter().map(|(a, _, _, _)| arm_name(*a)).collect();
    assert_eq!(reported, expected, "microbench arms missing or refused");
}

/// The production-plan arm: a split-count change reorders f32 partial sums only — both arms
/// read identical quantized bytes — so the bound is pure reduction reorder over the case depth
/// (max_abs 1e-3 on attention outputs of O(30), max_rel 1e-4 against a magnitude floor of 1),
/// plus run-to-run bit-equality at the same plan.
#[test]
fn q8_reference_at_planner_splits_stays_within_reduction_reorder_tolerance() {
    if !testkit::device_present("q8_reference_at_planner_splits") {
        return;
    }
    let flint = |m: usize, p0: i64, span: CpfAttnSpan| Case {
        shape: AttnPrefillShape {
            m,
            n_head: 32,
            n_kv_head: 4,
            head_dim: 128,
            cache_rows: if span.ring > 0 { 2048 } else { 3200 },
            ld: 0,
            p0,
        },
        signed: true,
        group_size: 32,
        scalar: (Dtype::F16, None),
        span,
        splits: 1,
        sinks: true,
        gate: false,
        segmented: false,
    };
    for case in [
        flint(1, 3199, CpfAttnSpan::FULL),
        flint(8, 3192, CpfAttnSpan::FULL),
        flint(
            8,
            4100,
            CpfAttnSpan {
                window: 513,
                ring: 2048,
            },
        ),
        // A sliding layer before the cache reaches the ring depth — the span.window planner
        // branch without the ring wrap.
        Case {
            shape: AttnPrefillShape {
                m: 8,
                n_head: 32,
                n_kv_head: 4,
                head_dim: 128,
                cache_rows: 512,
                ld: 0,
                p0: 504,
            },
            signed: true,
            group_size: 32,
            scalar: (Dtype::F16, None),
            span: CpfAttnSpan {
                window: 513,
                ring: 0,
            },
            splits: 1,
            sinks: true,
            gate: false,
            segmented: false,
        },
    ] {
        let kv_len = (case.shape.p0 + case.shape.m as i64) as usize;
        let plan = cpf_attn_launch_plan(
            CpfAttnGeometry {
                m: case.shape.m,
                n_head: case.shape.n_head,
                n_kv_head: case.shape.n_kv_head,
                head_dim: case.shape.head_dim,
            },
            kv_len,
            case.span.window as usize,
            CPF_ATTN_SM_COUNT,
        )
        .expect("launch plan");
        assert!(
            plan.max_splits > 1,
            "depth {kv_len}: no split raise to test"
        );
        let mut one =
            hoist_case(Case { splits: 1, ..case }, plan.min_keys, &[], false).expect("splits1 run");
        let (out_one, ..) = one.pop().expect("reference path");
        let run_plan = || {
            let mut r = hoist_case(
                Case {
                    splits: plan.max_splits,
                    ..case
                },
                plan.min_keys,
                &[],
                false,
            )
            .expect("planner run");
            r.pop().expect("reference path").0
        };
        let out_plan = run_plan();
        assert_eq!(out_plan, run_plan(), "depth {kv_len}: not deterministic");
        let floats = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let (mut max_abs, mut max_rel) = (0.0f32, 0.0f32);
        for (a, b) in floats(&out_one).iter().zip(floats(&out_plan)) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            max_rel = max_rel.max(d / a.abs().max(1.0));
        }
        assert!(max_abs <= 1e-3, "depth {kv_len}: max_abs {max_abs:e}");
        assert!(max_rel <= 1e-4, "depth {kv_len}: max_rel {max_rel:e}");
        eprintln!(
            "PLANNER-TOL depth {kv_len} splits {} max_abs {max_abs:.3e} max_rel {max_rel:.3e}",
            plan.max_splits
        );
    }
}
