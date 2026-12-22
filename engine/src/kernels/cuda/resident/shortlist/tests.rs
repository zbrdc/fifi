use super::*;
use crate::family::sampler::{Sampler, SamplingParams};
use crate::kernels::cuda::testkit;

struct RowEvidence {
    row: Vec<f32>,
    candidates: Vec<(u32, f32)>,
    non_finite: u32,
}

fn device_rows() -> Result<Vec<RowEvidence>, EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let mut evidence = Vec::new();
    for n in [1, 3, 19, 20, 21, 257, 248_077] {
        let mut row: Vec<f32> = (0..n)
            .map(|i| ((i * 37 + 11) % 1021) as f32 / 32.0 - 15.9375)
            .collect();
        if n == 3 {
            row = vec![-0.0, 0.0, -0.0];
        }
        let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let input = ctx.upload(&raw)?;
        let scratch = ctx.upload(&[0u8; 3072])?;
        ctx.shortlist(
            &stream,
            ShortlistCall {
                k: K,
                logits: input.range(0, n * 4)?,
                scratch: scratch.range(0, 3072)?,
                n,
            },
        )?;
        let mut bytes = [0u8; RESULT_BYTES];
        scratch.read_at(&stream, RESULT_OFFSET, &mut bytes)?;
        let candidates = (0..n.min(K))
            .map(|i| {
                let o = i * 8;
                (
                    u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]),
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                )
            })
            .collect();
        evidence.push(RowEvidence {
            row,
            candidates,
            non_finite: u32::from_le_bytes([bytes[160], bytes[161], bytes[162], bytes[163]]),
        });
    }
    Ok(evidence)
}

#[test]
fn device_shortlist_preserves_stable_ids_bits_and_seeded_host_tokens() {
    if !testkit::device_present("device shortlist parity") {
        return;
    }
    // Device owners are gone before any assertion, so a failed oracle cannot latch CUDA.
    let evidence = device_rows().expect("device phase");
    for RowEvidence {
        row,
        candidates,
        non_finite,
    } in evidence
    {
        assert_eq!(non_finite, 0);
        let mut expected: Vec<(u32, f32)> = row
            .iter()
            .copied()
            .enumerate()
            .map(|(i, x)| (i as u32, x))
            .collect();
        expected.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        expected.truncate(K);
        assert_eq!(
            candidates
                .iter()
                .map(|(id, x)| (*id, x.to_bits()))
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|(id, x)| (*id, x.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(candidates[0].0, Sampler::greedy().sample(&row).unwrap());
        for seed in [0, 7, u64::MAX] {
            let settings = SamplingParams::new(1.0, 0.95, 20).unwrap();
            let mut host = Sampler::new(settings, seed);
            let mut compact = Sampler::new(settings, seed);
            for _ in 0..128 {
                assert_eq!(
                    compact.sample_shortlist(&candidates, row.len()).unwrap(),
                    host.sample(&row).unwrap()
                );
            }
        }
    }
}

fn device_range_checks() -> Result<(u32, Vec<bool>), EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let mut row = vec![1.0f32; 257];
    row[256] = f32::NEG_INFINITY;
    let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let input = ctx.upload(&raw)?;
    let scratch = ctx.upload(&[0u8; 3072])?;
    let call = || -> Result<ShortlistCall<'_>, EngError> {
        Ok(ShortlistCall {
            k: K,
            logits: input.range(0, 257 * 4)?,
            scratch: scratch.range(0, 3072)?,
            n: 257,
        })
    };
    ctx.shortlist(&stream, call()?)?;
    let mut bytes = [0u8; RESULT_BYTES];
    scratch.read_at(&stream, RESULT_OFFSET, &mut bytes)?;
    let mut refusals = Vec::new();
    let mut bad = call()?;
    bad.n = 0;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.n = 258;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.scratch = scratch.range(0, SCRATCH_BYTES - 1)?;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.scratch = scratch.range(1, 3071)?;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.logits = scratch.range(0, 257 * 4)?;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    Ok((
        u32::from_le_bytes([bytes[160], bytes[161], bytes[162], bytes[163]]),
        refusals,
    ))
}

#[test]
fn device_shortlist_rejects_bad_ranges_and_certifies_the_entire_row() {
    if !testkit::device_present("device shortlist bounds") {
        return;
    }
    let (non_finite, refusals) = device_range_checks().expect("device phase");
    assert_eq!(non_finite, 1);
    assert!(refusals.into_iter().all(|refused| refused));
}

/// The device softmax mass and the host f64 total of the same row at the same temperature.
fn device_mass(row: &[f32], temperature: f64) -> Result<(f64, f64), EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let n = row.len();
    let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let input = ctx.upload(&raw)?;
    let scratch = ctx.upload(&[0u8; 3072])?;
    ctx.shortlist(
        &stream,
        ShortlistCall {
            k: K,
            logits: input.range(0, n * 4)?,
            scratch: scratch.range(0, 3072)?,
            n,
        },
    )?;
    ctx.shortlist_mass(
        &stream,
        ShortlistMassCall {
            k: K,
            logits: input.range(0, n * 4)?,
            scratch: scratch.range(0, 3072)?,
            n,
            inv_temperature: (1.0 / temperature) as f32,
        },
    )?;
    let mut parts = [0u8; MASS_PARTS * 8];
    scratch.read_at(&stream, MASS_OFFSET, &mut parts)?;
    let device: f64 = parts
        .as_chunks::<8>()
        .0
        .iter()
        .map(|part| f64::from_le_bytes(*part))
        .sum();
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f64> = row
        .iter()
        .map(|&x| ((f64::from(x) - f64::from(top)) / temperature).exp())
        .collect();
    weights.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let host = weights.iter().sum();
    Ok((device, host))
}

#[test]
fn the_device_mass_is_the_host_total_within_the_sampler_bound() {
    if !testkit::device_present("device shortlist mass") {
        return;
    }
    let bound = crate::family::sampler::DEVICE_MASS_RELATIVE_BOUND;
    let mut worst = 0.0_f64;
    for n in [1, 3, 20, 257, 4_096, 248_077, 248_320] {
        for temperature in [0.3, 0.7, 1.0, 1.5] {
            // A row shaped like a model row: strong head, wide spread, flat tail.
            let row: Vec<f32> = (0..n)
                .map(|i| {
                    let noise = ((i * 7919 + 13) % 1009) as f32 / 1009.0 * 4.0;
                    let head = if i < 12 { 12.0 - i as f32 } else { 0.0 };
                    noise + head
                })
                .collect();
            let (device, host) = device_mass(&row, temperature).expect("device phase");
            let relative = ((device - host) / host).abs();
            worst = worst.max(relative);
            assert!(
                relative < bound / 3.0,
                "n {n} T {temperature}: device {device} host {host} relative {relative}"
            );
        }
    }
    eprintln!("worst relative error of the device mass: {worst:e} (sampler bound {bound:e})");
}

#[test]
fn the_mass_launch_refuses_a_bad_temperature_or_a_short_scratch() {
    if !testkit::device_present("device shortlist mass bounds") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let row = vec![1.0f32; 257];
    let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let input = ctx.upload(&raw).expect("upload");
    let scratch = ctx.upload(&[0u8; 3072]).expect("upload");
    let call = |inv_temperature: f32, scratch_bytes: usize, n: usize| ShortlistMassCall {
        k: K,
        logits: input.range(0, 257 * 4).expect("range"),
        scratch: scratch.range(0, scratch_bytes).expect("range"),
        n,
        inv_temperature,
    };
    assert!(ctx.shortlist_mass(&stream, call(0.0, 3072, 257)).is_err());
    assert!(
        ctx.shortlist_mass(&stream, call(f32::NAN, 3072, 257))
            .is_err()
    );
    assert!(
        ctx.shortlist_mass(&stream, call(1.0, MASS_SCRATCH_BYTES - 1, 257))
            .is_err()
    );
    assert!(ctx.shortlist_mass(&stream, call(1.0, 3072, 258)).is_err());
    assert!(ctx.shortlist_mass(&stream, call(1.0, 3072, 0)).is_err());
}

#[test]
fn shortlist_fast_handles_k64_tie_storms_and_signed_zeros() {
    if !testkit::device_present("shortlist_fast_handles_k64_tie_storms_and_signed_zeros") {
        return;
    }
    const CHILD_MARK: &str = "CUDA_SHORTLIST_FAST_TEST_CHILD";
    const TEST_NAME: &str = "kernels::cuda::resident::shortlist::tests::shortlist_fast_handles_k64_tie_storms_and_signed_zeros";
    if std::env::var_os(CHILD_MARK).is_none()
        && std::env::var("FIFI_CUDA_SHORTLIST_FAST").as_deref() != Ok("1")
    {
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", TEST_NAME, "--test-threads", "1"])
            .env(CHILD_MARK, "1")
            .env("FIFI_CUDA_SHORTLIST_FAST", "1")
            .output()
            .expect("spawn shortlist fast child");
        assert!(
            output.status.success(),
            "shortlist fast child failed with {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    // Sparse-finite tile with NaN/±INF where tile 0 has 16 finite elements (< K=20):
    // 10 high-bin values + 6 deep-negative (warp-7) values, exercising the < K tile path.
    let mut sparse_k20 = vec![f32::NAN; 320];
    for (i, slot) in sparse_k20.iter_mut().enumerate().take(10) {
        *slot = 10.0 + i as f32;
    }
    for (i, slot) in sparse_k20[10..14].iter_mut().enumerate() {
        *slot = -2.0f32.powi(24) - i as f32;
    }
    sparse_k20[14] = -1.0e35f32;
    sparse_k20[15] = -2.0e35f32;
    sparse_k20[16] = f32::INFINITY;
    sparse_k20[17] = f32::NEG_INFINITY;

    // Wide Raon-1 vocabulary (259,840) uniform in [-14, 14] with sharp peaks: populates > 1,024
    // elements in the coarse 11-bit threshold bucket [12, 14], exercising the 2nd-level 11-bit
    // (22-bit ordered key) refinement path without falling back to the K-pass global scan.
    let mut raon_refine_259k: Vec<f32> = Vec::with_capacity(259_840);
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..259_840 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((rng >> 40) & 0x00FF_FFFF) as f32 / (1u32 << 24) as f32;
        raon_refine_259k.push((u - 0.5) * 28.0);
    }
    raon_refine_259k[44] = 21.8;
    raon_refine_259k[58] = 19.9;
    raon_refine_259k[369] = 19.5;

    let mut cases: Vec<(&str, usize, Vec<f32>)> = vec![
        ("raon_level2_refine_k20", K, raon_refine_259k.clone()),
        ("raon_level2_refine_k64", WIDE_K, raon_refine_259k),
        (
            "bolt_vocab_262144",
            WIDE_K,
            (0..262_144usize)
                .map(|i| (((i.wrapping_mul(2_654_435_761) >> 12) & 0xFFFF) as f32) / 512.0 - 64.0)
                .collect(),
        ),
        ("tie_storm_all_equal", WIDE_K, vec![3.25f32; 32_768]),
        (
            "signed_zero_storm",
            WIDE_K,
            (0..4096usize)
                .map(|i| if i % 2 == 0 { -0.0f32 } else { 0.0f32 })
                .collect(),
        ),
        ("sparse_finite_with_nan_k20", K, sparse_k20),
    ];

    // Small-n regression cases where tiles have strictly fewer than K finite elements.
    for &(label, k, n) in &[
        ("small_k20_n1", K, 1usize),
        ("small_k20_n3", K, 3),
        ("small_k20_n19", K, 19),
        ("small_k20_n20", K, 20),
        ("small_k20_n21", K, 21),
        ("small_k20_n257", K, 257),
        ("small_k64_n1", WIDE_K, 1),
        ("small_k64_n63", WIDE_K, 63),
        ("small_k64_n64", WIDE_K, 64),
        ("small_k64_n257", WIDE_K, 257),
    ] {
        let row: Vec<f32> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    -1.0e30f32 - i as f32
                } else {
                    ((i * 37 + 11) % 1021) as f32 / 32.0 - 15.9375
                }
            })
            .collect();
        cases.push((label, k, row));
    }

    for (label, k_val, row) in cases {
        let sh = shape(k_val).expect("shape");
        let n = row.len();
        let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let input = ctx.upload(&raw).expect("upload");
        let scratch = ctx.upload(&vec![0u8; sh.scratch_bytes]).expect("scratch");
        ctx.shortlist(
            &stream,
            ShortlistCall {
                k: k_val,
                logits: input.range(0, n * 4).expect("logits"),
                scratch: scratch.range(0, sh.scratch_bytes).expect("scratch"),
                n,
            },
        )
        .expect("shortlist");
        let mut bytes = vec![0u8; sh.part_bytes];
        scratch
            .read_at(&stream, sh.result_offset, &mut bytes)
            .expect("read");
        let got: Vec<(u32, f32)> = (0..k_val)
            .map(|i| {
                let o = i * 8;
                (
                    u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]),
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                )
            })
            .collect();
        let nf_off = k_val * 8;
        let got_non_finite = u32::from_le_bytes([
            bytes[nf_off],
            bytes[nf_off + 1],
            bytes[nf_off + 2],
            bytes[nf_off + 3],
        ]);
        let expected_non_finite = u32::from(row.iter().any(|v| !v.is_finite()));
        assert_eq!(
            got_non_finite, expected_non_finite,
            "{label}: non_finite flag mismatch"
        );

        let mut expected: Vec<(u32, f32)> = row
            .iter()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v))
            .collect();
        expected.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .expect("finite")
                .then_with(|| a.0.cmp(&b.0))
        });
        let valid = expected.len().min(k_val);
        // Canonicalize -0.0 and +0.0 tie ordering: IEEE equal -> lower index first.
        if label == "signed_zero_storm" {
            for (rank, &(id, val)) in got.iter().enumerate() {
                assert_eq!(id, rank as u32, "{label} rank {rank} id mismatch");
                assert_eq!(val, 0.0f32, "{label} rank {rank} val mismatch");
            }
        } else {
            for (rank, (&(gid, gval), &(eid, eval))) in got[..valid]
                .iter()
                .zip(expected[..valid].iter())
                .enumerate()
            {
                assert_eq!(gid, eid, "{label} rank {rank} id mismatch: {gid} vs {eid}");
                assert_eq!(
                    gval.to_bits(),
                    eval.to_bits(),
                    "{label} rank {rank} logit mismatch: {gval} vs {eval}"
                );
            }
            for (rank, &(gid, gval)) in got[valid..].iter().enumerate() {
                assert_eq!(
                    gid,
                    u32::MAX,
                    "{label} empty rank {} id mismatch: {gid}",
                    valid + rank
                );
                assert_eq!(
                    gval.to_bits(),
                    f32::NEG_INFINITY.to_bits(),
                    "{label} empty rank {} val mismatch: {gval}",
                    valid + rank
                );
            }
        }
    }
}

#[test]
fn shortlist_tri_state_policy_rollback_rows_and_graph_replay_are_bit_exact() {
    if !testkit::device_present(
        "shortlist_tri_state_policy_rollback_rows_and_graph_replay_are_bit_exact",
    ) {
        return;
    }
    const CHILD_MARK: &str = "CUDA_SHORTLIST_TRISTATE_CHILD";
    const TEST_NAME: &str = "kernels::cuda::resident::shortlist::tests::shortlist_tri_state_policy_rollback_rows_and_graph_replay_are_bit_exact";

    if std::env::var_os(CHILD_MARK).is_none() {
        let exe = std::env::current_exe().expect("test binary");
        for (mode, val, expect_warn) in [
            ("unset", None, false),
            ("force_on", Some("1"), false),
            ("rollback_zero", Some("0"), false),
            ("malformed_fail_safe", Some("bogus"), true),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", TEST_NAME, "--test-threads", "1"])
                .env(CHILD_MARK, mode)
                .env_remove("FIFI_CUDA_SHORTLIST_FAST");
            if let Some(v) = val {
                cmd.env("FIFI_CUDA_SHORTLIST_FAST", v);
            }
            let out = cmd.output().expect("spawn tri-state shortlist child");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "shortlist tri-state child mode={mode} failed with {}\nstdout:\n{}\nstderr:\n{stderr}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
            );
            if expect_warn {
                assert!(
                    stderr.contains("FIFI_CUDA_SHORTLIST_FAST"),
                    "mode={mode}: expected fail-safe stderr warning naming FIFI_CUDA_SHORTLIST_FAST, got:\n{stderr}"
                );
            }
        }
        return;
    }

    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let n = 259_840usize;
    let m = 4usize;
    let mut rows_data: Vec<f32> = Vec::with_capacity(m * n);
    let mut rng: u64 = 0x517c_c1b7_2722_0a95;
    for r in 0..m {
        for i in 0..n {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((rng >> 40) & 0x00FF_FFFF) as f32 / (1u32 << 24) as f32;
            let mut v = (u - 0.5) * 28.0;
            if i == (r * 131 + 44) % n {
                v = 21.8 + r as f32 * 0.25;
            } else if i == (r * 131 + 58) % n {
                v = 19.9;
            }
            rows_data.push(v);
        }
    }
    let raw_bytes: Vec<u8> = rows_data.iter().flat_map(|x| x.to_le_bytes()).collect();
    let d_logits = ctx.upload(&raw_bytes).expect("upload logits");

    for k_val in [K, WIDE_K] {
        let sh = shape(k_val).expect("shape");
        let stride = sh.result_offset;
        let d_scratch = ctx.upload(&vec![0u8; m * stride]).expect("upload scratch");
        let d_out = ctx
            .upload(&vec![0u8; m * sh.part_bytes])
            .expect("upload out");
        ctx.shortlist_rows(
            &stream,
            ShortlistRowsCall {
                m,
                n,
                ld: n,
                logits: d_logits.range(0, m * n * 4).expect("logits range"),
                scratch: d_scratch.range(0, m * stride).expect("scratch range"),
                scratch_stride: stride,
                out: d_out.range(0, m * sh.part_bytes).expect("out range"),
                k: k_val,
            },
        )
        .expect("shortlist_rows");
        let mut out_bytes = vec![0u8; m * sh.part_bytes];
        d_out.read_at(&stream, 0, &mut out_bytes).expect("read out");
        for r in 0..m {
            let row = &rows_data[r * n..(r + 1) * n];
            let mut expected: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            expected.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
            expected.truncate(k_val);
            let rec = &out_bytes[r * sh.part_bytes..(r + 1) * sh.part_bytes];
            for (rank, &(eid, eval)) in expected.iter().enumerate() {
                let o = rank * 8;
                let gval = f32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]]);
                let gid = u32::from_le_bytes([rec[o + 4], rec[o + 5], rec[o + 6], rec[o + 7]]);
                assert_eq!(gid, eid, "k={k_val} row={r} rank={rank} id mismatch");
                assert_eq!(
                    gval.to_bits(),
                    eval.to_bits(),
                    "k={k_val} row={r} rank={rank} logit mismatch"
                );
            }
            // Verify non_finite == 0 and zeroed pad[0..3] words in each PartK record.
            let tail = &rec[k_val * 8..sh.part_bytes];
            assert_eq!(
                tail, &[0u8; 16],
                "k={k_val} row={r} non_finite/pad tail must be zeroed"
            );
        }
    }

    // Verify CUDA Graph capture + replay bit-exact parity against eager execution for K=20.
    let sh = shape(K).expect("shape K");
    let d_scratch_eager = ctx
        .upload(&vec![0u8; sh.scratch_bytes])
        .expect("eager scratch");
    let d_scratch_graph = ctx
        .upload(&vec![0u8; sh.scratch_bytes])
        .expect("graph scratch");
    ctx.shortlist(
        &stream,
        ShortlistCall {
            k: K,
            logits: d_logits.range(0, n * 4).expect("row0 logits"),
            scratch: d_scratch_eager
                .range(0, sh.scratch_bytes)
                .expect("eager scratch range"),
            n,
        },
    )
    .expect("eager shortlist");
    let mut eager_bytes = vec![0u8; sh.part_bytes];
    d_scratch_eager
        .read_at(&stream, sh.result_offset, &mut eager_bytes)
        .expect("read eager");

    let pins = [&d_logits, &d_scratch_graph];
    let (graph, ()) = ctx
        .capture(
            &stream,
            crate::kernels::cuda::CapturePlan {
                pins: &pins,
                holds: Vec::new(),
            },
            || {
                ctx.shortlist(
                    &stream,
                    ShortlistCall {
                        k: K,
                        logits: d_logits.range(0, n * 4)?,
                        scratch: d_scratch_graph.range(0, sh.scratch_bytes)?,
                        n,
                    },
                )
            },
        )
        .expect("capture shortlist graph");
    graph.launch(&stream).expect("replay shortlist graph");
    let mut graph_bytes = vec![0u8; sh.part_bytes];
    d_scratch_graph
        .read_at(&stream, sh.result_offset, &mut graph_bytes)
        .expect("read graph");
    assert_eq!(
        graph_bytes, eager_bytes,
        "captured shortlist graph replay mismatch"
    );
}

#[test]
fn device_shortlist_masked_matches_host_sampler_and_catches_masked_non_finite() {
    if !testkit::device_present("device masked shortlist parity") {
        return;
    }
    use crate::family::step::tail::{bitmask_word_bytes, sample_shortlist_masked};
    use crate::tokenizer::{
        AllowedTokenSet, LazyGrammarConfig, LazyGrammarController, LogitBitmask,
    };

    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    for &n in &[1usize, 3, 19, 33, 257, 4099] {
        let mut row: Vec<f32> = (0..n)
            .map(|i| ((i * 53 + 17) % 1009) as f32 / 32.0 - 15.75)
            .collect();
        if n == 3 {
            row = vec![-0.0, 0.0, -0.0];
        }
        let raw_logits: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let d_logits = ctx.upload(&raw_logits).expect("upload logits");
        let d_scratch = ctx
            .upload(&[0u8; MASS_SCRATCH_BYTES])
            .expect("upload scratch");

        // Build representative masks: single token, sparse (<20), dense (>=20 when n >= 40), all.
        let mut allowed_sets: Vec<Vec<u32>> = vec![vec![(n - 1) as u32]];
        if n >= 5 {
            allowed_sets.push(vec![0, 1, (n / 2) as u32, (n - 1) as u32]);
        }
        if n >= 33 {
            let dense: Vec<u32> = (0..n as u32).filter(|id| id % 2 == 1).collect();
            allowed_sets.push(dense);
        }
        allowed_sets.push((0..n as u32).collect());

        for allowed in allowed_sets {
            let mut mask = LogitBitmask::empty(n);
            for &id in &allowed {
                mask.set(id, true);
            }
            let mask_bytes = bitmask_word_bytes(mask.as_words());
            let d_mask = ctx.upload(&mask_bytes).expect("upload mask");

            for &params in &[
                SamplingParams::greedy(),
                SamplingParams::new(0.8, 0.9, 20).unwrap(),
                SamplingParams::new(0.9, 0.95, 0).unwrap(),
            ] {
                for &seed in &[0u64, 42] {
                    let mk_sampler = || {
                        let cfg = LazyGrammarConfig::new(n, (n - 1) as u32, vec![]);
                        let matcher = AllowedTokenSet::new(allowed.clone(), vec![]);
                        let ctrl = LazyGrammarController::new(cfg, matcher).into_boxed();
                        Sampler::new(params, seed).with_lazy_grammar(ctrl)
                    };
                    let mut host = mk_sampler();
                    let mut dev = mk_sampler();
                    let want = host.sample(&row).expect("host masked sample");
                    let got = sample_shortlist_masked(
                        &ctx, &stream, &d_logits, &d_scratch, &d_mask, &mask, &mut dev, n,
                    )
                    .expect("device masked sample");
                    dev.observe_external_token(got).expect("observe");
                    assert_eq!(got, want, "n={n} params={params:?} seed={seed}");
                    assert_eq!(dev.rng_state(), host.rng_state(), "rng mismatch n={n}");
                }
            }
        }

        // Empty mask (0 allowed tokens) must return the exact BadRequest error.
        let empty = LogitBitmask::empty(n);
        let d_empty = ctx
            .upload(&bitmask_word_bytes(empty.as_words()))
            .expect("upload empty mask");
        for &params in &[
            SamplingParams::greedy(),
            SamplingParams::new(0.9, 0.95, 0).unwrap(),
        ] {
            let cfg = LazyGrammarConfig::new(n, 0, vec![]);
            let ctrl =
                LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![], vec![])).into_boxed();
            let mut dev = Sampler::new(params, 1).with_lazy_grammar(ctrl);
            let err = sample_shortlist_masked(
                &ctx, &stream, &d_logits, &d_scratch, &d_empty, &empty, &mut dev, n,
            )
            .expect_err("empty mask must fail");
            assert!(
                matches!(err, EngError::BadRequest(ref m) if m.contains("removed every vocabulary token")),
                "unexpected empty-mask error: {err:?}"
            );
        }
    }

    // Raw NaN, +inf, and -inf on a masked-out token index must still be rejected (matching
    // host Sampler::sample's check_logits-before-masking invariant).
    let n = 257usize;
    let allowed_mask = LogitBitmask::single(n, 0);
    let d_mask = ctx
        .upload(&bitmask_word_bytes(allowed_mask.as_words()))
        .expect("upload single mask");
    let d_scratch = ctx
        .upload(&[0u8; MASS_SCRATCH_BYTES])
        .expect("upload scratch");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut row = vec![1.0_f32; n];
        row[200] = bad; // index 200 is masked out (bit == 0)
        let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let d_logits = ctx.upload(&raw).expect("upload bad logits");
        let cfg = LazyGrammarConfig::new(n, 0, vec![]);
        let ctrl =
            LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![0], vec![])).into_boxed();
        let mut dev = Sampler::greedy().with_lazy_grammar(ctrl);
        let err = sample_shortlist_masked(
            &ctx,
            &stream,
            &d_logits,
            &d_scratch,
            &d_mask,
            &allowed_mask,
            &mut dev,
            n,
        )
        .expect_err("non-finite masked-out logit must fail");
        assert!(
            matches!(err, EngError::Backend { ref message, .. } if message.contains("non-finite")),
            "expected non-finite Backend error for {bad:?}, got {err:?}"
        );
    }

    // Verify WIDE_K = 64 masked shortlist + masked mass and a masked 32K tie storm (every
    // allowed entry shares the same logit, exercising the level-2 tie-storm fallback).
    let tie_n = 32_768usize;
    let tie_row = vec![1.25_f32; tie_n];
    let mut tie_mask = LogitBitmask::empty(tie_n);
    let mut expected_ids = Vec::new();
    for id in (17..tie_n as u32).step_by(3) {
        tie_mask.set(id, true);
        if expected_ids.len() < WIDE_K {
            expected_ids.push(id);
        }
    }
    let d_tie_logits = ctx
        .upload(
            &tie_row
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("upload tie logits");
    let d_tie_mask = ctx
        .upload(&bitmask_word_bytes(tie_mask.as_words()))
        .expect("upload tie mask");
    let wide = shape(WIDE_K).expect("wide shape");
    let d_wide_scratch = ctx
        .upload(&vec![0u8; wide.mass_scratch_bytes])
        .expect("upload wide scratch");
    ctx.shortlist_masked(
        &stream,
        ShortlistMaskedCall {
            k: WIDE_K,
            logits: d_tie_logits.range(0, tie_n * 4).expect("tie logits range"),
            bitmask: d_tie_mask
                .range(0, tie_n.div_ceil(32) * 4)
                .expect("tie mask range"),
            scratch: d_wide_scratch
                .range(0, wide.scratch_bytes)
                .expect("wide scratch"),
            n: tie_n,
        },
    )
    .expect("wide masked shortlist");
    ctx.shortlist_mass_masked(
        &stream,
        ShortlistMassMaskedCall {
            k: WIDE_K,
            logits: d_tie_logits.range(0, tie_n * 4).expect("tie logits range"),
            bitmask: d_tie_mask
                .range(0, tie_n.div_ceil(32) * 4)
                .expect("tie mask range"),
            scratch: d_wide_scratch
                .range(0, wide.mass_scratch_bytes)
                .expect("wide mass scratch"),
            n: tie_n,
            inv_temperature: 1.0,
        },
    )
    .expect("wide masked mass");
    let mut wide_buf = vec![0u8; wide.part_bytes + MASS_PARTS * 8];
    d_wide_scratch
        .read_at(&stream, wide.result_offset, &mut wide_buf)
        .expect("read wide");
    assert_eq!(&wide_buf[WIDE_K * 8..WIDE_K * 8 + 4], &[0u8; 4]);
    for (rank, &want_id) in expected_ids.iter().enumerate() {
        let o = rank * 8;
        let got_id = u32::from_le_bytes(wide_buf[o + 4..o + 8].try_into().unwrap());
        let got_val = f32::from_le_bytes(wide_buf[o..o + 4].try_into().unwrap());
        assert_eq!(got_id, want_id, "wide tie rank {rank} id");
        assert_eq!(
            got_val.to_bits(),
            1.25_f32.to_bits(),
            "wide tie rank {rank}"
        );
    }
    let got_mass: f64 = wide_buf[wide.part_bytes..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|p| f64::from_le_bytes(*p))
        .sum();
    let want_allowed = (tie_n - 17).div_ceil(3) as f64;
    assert!(
        (got_mass - want_allowed).abs() <= 1e-2 * want_allowed,
        "wide masked mass {got_mass} vs expected {want_allowed}"
    );
}

#[test]
fn fused_shortlist_with_mass_matches_unfused_and_edge_cases() {
    if !testkit::device_present("fused_shortlist_with_mass_matches_unfused_and_edge_cases") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda context");
    let stream = ctx.stream().expect("stream");
    // Host validation rejects bad inv_temperature, bad width, and short scratch without latching.
    let small_logits = ctx.allocate(4 * 4).expect("small logits");
    let small_scratch = ctx.allocate(MASS_SCRATCH_BYTES).expect("small scratch");
    let bad_call = |inv_t: f32, bytes: usize, k: usize| ShortlistMassCall {
        logits: small_logits.range(0, 16).expect("logits"),
        scratch: small_scratch.range(0, bytes).expect("scratch"),
        n: 4,
        inv_temperature: inv_t,
        k,
    };
    assert!(
        ctx.shortlist_with_mass(&stream, bad_call(0.0, MASS_SCRATCH_BYTES, K))
            .is_err()
    );
    assert!(
        ctx.shortlist_with_mass(&stream, bad_call(f32::NAN, MASS_SCRATCH_BYTES, K))
            .is_err()
    );
    assert!(
        ctx.shortlist_with_mass(&stream, bad_call(1.0, MASS_SCRATCH_BYTES - 1, K))
            .is_err()
    );
    assert!(
        ctx.shortlist_with_mass(&stream, bad_call(1.0, MASS_SCRATCH_BYTES, 7))
            .is_err()
    );

    let check_case = |label: &str, k: usize, logits: &[f32], mask: Option<&[u32]>, inv_t: f32| {
        let layout = shape(k).expect("shape");
        let n = logits.len();
        let d_logits = testkit::upload_f32(&ctx, logits);
        let d_unfused = ctx.allocate(layout.mass_scratch_bytes).expect("unfused");
        let d_fused = ctx.allocate(layout.mass_scratch_bytes).expect("fused");
        let d_mask = mask.map(|m| {
            let bytes: Vec<u8> = m.iter().flat_map(|w| w.to_le_bytes()).collect();
            let buf = ctx.allocate(bytes.len()).expect("mask");
            buf.write_at(&stream, 0, &bytes).expect("upload mask");
            buf
        });
        let lr = d_logits.range(0, n * 4).expect("logits range");
        let ur = d_unfused.range(0, layout.scratch_bytes).expect("u scratch");
        let umr = d_unfused
            .range(0, layout.mass_scratch_bytes)
            .expect("um scratch");
        let fmr = d_fused
            .range(0, layout.mass_scratch_bytes)
            .expect("fm scratch");
        if let Some(ref mb) = d_mask {
            let mr = mb.range(0, n.div_ceil(32) * 4).expect("mask range");
            ctx.shortlist_masked(
                &stream,
                ShortlistMaskedCall {
                    k,
                    logits: lr,
                    bitmask: mr,
                    scratch: ur,
                    n,
                },
            )
            .expect("unfused masked");
            ctx.shortlist_mass_masked(
                &stream,
                ShortlistMassMaskedCall {
                    k,
                    logits: lr,
                    bitmask: mr,
                    scratch: umr,
                    n,
                    inv_temperature: inv_t,
                },
            )
            .expect("unfused mass masked");
            ctx.shortlist_masked_with_mass(
                &stream,
                ShortlistMassMaskedCall {
                    k,
                    logits: lr,
                    bitmask: mr,
                    scratch: fmr,
                    n,
                    inv_temperature: inv_t,
                },
            )
            .expect("fused masked");
        } else {
            ctx.shortlist(
                &stream,
                ShortlistCall {
                    k,
                    logits: lr,
                    scratch: ur,
                    n,
                },
            )
            .expect("unfused");
            ctx.shortlist_mass(
                &stream,
                ShortlistMassCall {
                    k,
                    logits: lr,
                    scratch: umr,
                    n,
                    inv_temperature: inv_t,
                },
            )
            .expect("unfused mass");
            ctx.shortlist_with_mass(
                &stream,
                ShortlistMassCall {
                    k,
                    logits: lr,
                    scratch: fmr,
                    n,
                    inv_temperature: inv_t,
                },
            )
            .expect("fused");
        }
        let mut u_buf = vec![0u8; layout.part_bytes + MASS_PARTS * 8];
        let mut f_buf = vec![0u8; layout.part_bytes + 8];
        d_unfused
            .read_at(&stream, layout.result_offset, &mut u_buf)
            .expect("read unfused");
        d_fused
            .read_at(&stream, layout.result_offset, &mut f_buf)
            .expect("read fused");
        assert_eq!(
            &f_buf[..layout.part_bytes],
            &u_buf[..layout.part_bytes],
            "{label}: shortlist record must be bit-identical"
        );
        let non_finite = u32::from_le_bytes(f_buf[k * 8..k * 8 + 4].try_into().unwrap());
        let f_mass = f64::from_le_bytes(f_buf[layout.part_bytes..].try_into().unwrap());
        let all_masked = mask.is_some_and(|m| (0..n).all(|i| (m[i / 32] >> (i % 32)) & 1 == 0));
        if non_finite != 0 || all_masked {
            assert_eq!(f_mass, 0.0, "{label}: expected 0.0 mass");
        } else {
            let top = f32::from_le_bytes(f_buf[..4].try_into().unwrap()) as f64;
            let ref_mass: f64 = logits
                .iter()
                .enumerate()
                .filter(|(i, _)| mask.is_none_or(|m| (m[*i / 32] >> (*i % 32)) & 1 != 0))
                .map(|(_, &v)| ((v as f64 - top) * inv_t as f64).exp())
                .sum();
            let rel = (f_mass - ref_mass).abs() / ref_mass.max(1e-30);
            assert!(
                rel <= crate::family::sampler::DEVICE_MASS_RELATIVE_BOUND,
                "{label}: fused mass {f_mass} vs f64 ref {ref_mass} rel={rel:e}"
            );
        }
    };

    let wide_n = 248_320usize;
    let wide_logits: Vec<f32> = (0..wide_n)
        .map(|i| (((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 8) as f32) * 1e-6 - 4.0)
        .collect();
    let wide_mask: Vec<u32> = (0..wide_n.div_ceil(32))
        .map(|w| if w % 3 == 0 { 0xAAAA_5555 } else { 0xFFFF_FFFF })
        .collect();
    for k in [K, WIDE_K] {
        check_case(&format!("wide_unmasked_k{k}"), k, &wide_logits, None, 1.25);
        check_case(
            &format!("wide_masked_k{k}"),
            k,
            &wide_logits,
            Some(&wide_mask),
            0.8,
        );
    }
    let tie_n = 32_768usize;
    let ties = vec![1.5_f32; tie_n];
    check_case("tie_storm_k20", K, &ties, None, 1.0);
    let tie_mask: Vec<u32> = (0..tie_n.div_ceil(32))
        .map(|w| if w % 2 == 0 { 0xFFFF_FFFF } else { 0x0F0F_0F0F })
        .collect();
    check_case("tie_storm_masked_k20", K, &ties, Some(&tie_mask), 1.0);
    let mut spike = vec![-2.0_f32; 32_768];
    for (i, slot) in spike.iter_mut().enumerate() {
        *slot = -10.0 + (i % 17) as f32 * 0.25;
    }
    spike[32_000] = 6.5;
    check_case("single_tile_spike_hi_t", K, &spike, None, 0.05);
    check_case("single_tile_spike_lo_t", K, &spike, None, 4.0);
    check_case(
        "tiny_n_below_tiles",
        K,
        &[1.0, -3.5, 2.25, 2.25, 0.0],
        None,
        1.0,
    );
    let zeros = vec![0u32; 16];
    check_case("all_masked", K, &vec![2.0; 500], Some(&zeros), 1.0);
    let mut nan_masked = vec![1.0_f32; 256];
    nan_masked[7] = f32::NAN;
    let mask_drop_7: Vec<u32> = (0..8)
        .map(|w| if w == 0 { !(1u32 << 7) } else { u32::MAX })
        .collect();
    check_case("nan_masked", K, &nan_masked, Some(&mask_drop_7), 1.0);
}
