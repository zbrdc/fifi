//! Device tests of the OneHot speculative verifier: the kernel's `(token, accepted)` rows against
//! the host FP64 reference on adversarial, random and strided logits, plus the refusals that must
//! not be turned into a verdict. A host without a device skips them.

use std::time::Instant;

use super::VerifyOneHotCall;
use crate::family::sampler::SamplingParams;
use crate::family::speculate::exact_sample::{
    DraftProb, probs_from_logits, sample_target_row, verify_speculative_row,
};
use crate::kernels::cuda::device_gate::{device_present, record_device_test_passed};
use crate::kernels::cuda::testkit::{self, Rng};
use crate::kernels::cuda::{CudaContext, DeviceStream};

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        Self { ctx, stream }
    }

    #[allow(clippy::too_many_arguments)]
    fn bench(
        &self,
        rows: &[Vec<f32>],
        drafts: &[u32],
        ld: usize,
        inv_temp: f64,
        seed: u64,
        base_pos: u64,
        iterations: usize,
    ) -> f64 {
        let m = drafts.len() + 1;
        let n = rows[0].len();
        let mut flat = vec![f32::NAN; (m - 1) * ld + n];
        for (r, row) in rows.iter().enumerate() {
            flat[r * ld..r * ld + n].copy_from_slice(row);
        }
        let logits = testkit::upload_f32(&self.ctx, &flat);
        let drafts_bytes: Vec<u8> = drafts.iter().flat_map(|t| t.to_le_bytes()).collect();
        let drafts_buf = if drafts_bytes.is_empty() {
            None
        } else {
            Some(testkit::upload_bytes(&self.ctx, &drafts_bytes))
        };
        let result = testkit::upload_filled(&self.ctx, 0x77, m * 8);
        let call = VerifyOneHotCall {
            m,
            n,
            ld,
            logits: logits.range(0, flat.len() * 4).expect("logits range"),
            drafts: drafts_buf
                .as_ref()
                .map(|buffer| buffer.range(0, drafts_bytes.len()).expect("drafts range")),
            result: result.range(0, m * 8).expect("result range"),
            inv_temp,
            seed,
            base_pos,
        };
        for _ in 0..3 {
            self.ctx
                .verify_onehot_rows(&self.stream, call.clone())
                .expect("warmup verify_onehot_rows");
            let _ = testkit::read_bytes(&self.ctx, &result, m * 8);
        }
        let start = Instant::now();
        for _ in 0..iterations {
            self.ctx
                .verify_onehot_rows(&self.stream, call.clone())
                .expect("verify_onehot_rows");
            let _ = testkit::read_bytes(&self.ctx, &result, m * 8);
        }
        start.elapsed().as_secs_f64() * 1.0e6 / iterations as f64
    }

    fn run(
        &self,
        rows: &[Vec<f32>],
        drafts: &[u32],
        ld: usize,
        inv_temp: f64,
        seed: u64,
        base_pos: u64,
    ) -> Vec<(i32, i32)> {
        let m = drafts.len() + 1;
        let n = rows[0].len();
        assert!(ld >= n);
        let mut flat = vec![f32::NAN; (m - 1) * ld + n];
        for (r, row) in rows.iter().enumerate() {
            flat[r * ld..r * ld + n].copy_from_slice(row);
        }
        let logits = testkit::upload_f32(&self.ctx, &flat);
        let drafts_bytes: Vec<u8> = drafts.iter().flat_map(|t| t.to_le_bytes()).collect();
        let drafts_buf = if drafts_bytes.is_empty() {
            None
        } else {
            Some(testkit::upload_bytes(&self.ctx, &drafts_bytes))
        };
        let result = testkit::upload_filled(&self.ctx, 0x77, m * 8);
        self.ctx
            .verify_onehot_rows(
                &self.stream,
                VerifyOneHotCall {
                    m,
                    n,
                    ld,
                    logits: logits.range(0, flat.len() * 4).expect("logits range"),
                    drafts: drafts_buf
                        .as_ref()
                        .map(|buffer| buffer.range(0, drafts_bytes.len()).expect("drafts range")),
                    result: result.range(0, m * 8).expect("result range"),
                    inv_temp,
                    seed,
                    base_pos,
                },
            )
            .expect("verify_onehot_rows");
        let bytes = testkit::read_bytes(&self.ctx, &result, m * 8);
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|pair| {
                (
                    i32::from_le_bytes(pair[0..4].try_into().expect("4 bytes")),
                    i32::from_le_bytes(pair[4..8].try_into().expect("4 bytes")),
                )
            })
            .collect()
    }
}

fn reference_rows(
    rows: &[Vec<f32>],
    drafts: &[u32],
    inv_temp: f64,
    seed: u64,
    base_pos: u64,
) -> Vec<(i32, i32)> {
    let params = SamplingParams::new(1.0 / inv_temp, 1.0, 0).expect("plain temperature");
    let target = rows
        .iter()
        .map(|row| probs_from_logits(row, params).expect("finite logits"))
        .collect::<Vec<_>>();
    let mut out = Vec::with_capacity(drafts.len() + 1);
    for (row, &draft) in drafts.iter().enumerate() {
        let verdict = verify_speculative_row(
            draft,
            &target[row],
            DraftProb::OneHot,
            seed,
            base_pos + row as u64,
        )
        .expect("reference draft row");
        out.push((verdict.token as i32, verdict.accepted as i32));
    }
    let bonus = sample_target_row(&target[drafts.len()], seed, base_pos + drafts.len() as u64)
        .expect("reference bonus row");
    out.push((bonus as i32, 0));
    out
}

#[test]
fn device_onehot_matches_host_reference_on_adversarial_logits() {
    const NAME: &str = "device_onehot_matches_host_reference_on_adversarial_logits";
    if !device_present(NAME) {
        return;
    }
    let mut rng = Rng::new(0x5eed_1234);
    let n = 97;
    let mut rows = Vec::with_capacity(5);
    for r in 0..5 {
        let row = (0..n)
            .map(|i| match (r * 31 + i) % 11 {
                0 => f32::MAX,
                1 => f32::MIN,
                2 => 0.0,
                3 => 1.0,
                4 => -1.0,
                5 => (rng.unit() * 40.0 - 20.0) as f32,
                6 => (rng.normal() * 3.0) as f32,
                7 => 1.0e-30,
                8 => -1.0e30,
                9 => 0.25,
                _ => (rng.unit() * 2.0 - 1.0) as f32,
            })
            .collect::<Vec<_>>();
        rows.push(row);
    }
    let drafts = vec![3, 10, 50, 96];
    let got = Rig::new().run(&rows, &drafts, n, 1.0 / 0.7, 0xdead_beef, 12_345);
    let want = reference_rows(&rows, &drafts, 1.0 / 0.7, 0xdead_beef, 12_345);
    assert_eq!(got, want);
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_matches_host_reference_on_random_logits() {
    const NAME: &str = "device_onehot_matches_host_reference_on_random_logits";
    if !device_present(NAME) {
        return;
    }
    let mut rng = Rng::new(0xfeed_9876);
    let n = 257;
    let rig = Rig::new();
    for m in 1..=8usize {
        let rows = (0..m)
            .map(|_| {
                (0..n)
                    .map(|_| (rng.normal() * 4.0) as f32)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let drafts = (0..m - 1)
            .map(|_| rng.below(n as u64) as u32)
            .collect::<Vec<_>>();
        let inv_temp = 1.0 / 0.9;
        let got = rig.run(&rows, &drafts, n, inv_temp, 0x1234_5678, 99);
        let want = reference_rows(&rows, &drafts, inv_temp, 0x1234_5678, 99);
        assert_eq!(got, want, "m={m}");
    }
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_matches_host_reference_on_production_vocabulary() {
    const NAME: &str = "device_onehot_matches_host_reference_on_production_vocabulary";
    if !device_present(NAME) {
        return;
    }
    let n = 248_320usize;
    let m = 8usize;
    let mut rng = Rng::new(0x2483_20ab);
    let rows = (0..m)
        .map(|_| {
            (0..n)
                .map(|_| (rng.normal() * 4.0) as f32)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let drafts = (0..m - 1)
        .map(|_| rng.below(n as u64) as u32)
        .collect::<Vec<_>>();
    let rig = Rig::new();
    for (inv_temp, seed, base_pos) in [
        (1.0 / 0.8, 0xfeed_face, 1_024u64),
        (1.0 / 1.3, 0x0bad_f00d, 65_536u64),
    ] {
        let got = rig.run(&rows, &drafts, n, inv_temp, seed, base_pos);
        let want = reference_rows(&rows, &drafts, inv_temp, seed, base_pos);
        assert_eq!(got, want, "n={n} m={m} seed={seed:#x}");
    }
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_ignores_stride_padding() {
    const NAME: &str = "device_onehot_ignores_stride_padding";
    if !device_present(NAME) {
        return;
    }
    let mut rng = Rng::new(0xabcd_ef01);
    let n = 65;
    let ld = n + 13;
    let rows = (0..4)
        .map(|_| {
            (0..n)
                .map(|_| (rng.normal() * 2.0) as f32)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let drafts = vec![1, 7, 64];
    let got = Rig::new().run(&rows, &drafts, ld, 1.0 / 1.1, 7, 1_000);
    let want = reference_rows(&rows, &drafts, 1.0 / 1.1, 7, 1_000);
    assert_eq!(got, want);
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_marks_a_non_finite_row_as_invalid() {
    const NAME: &str = "device_onehot_marks_a_non_finite_row_as_invalid";
    if !device_present(NAME) {
        return;
    }
    let mut row = vec![0.0f32; 33];
    row[5] = f32::NAN;
    let got = Rig::new().run(&[row], &[], 33, 1.0, 3, 4);
    assert_eq!(got, vec![(-1, -1)]);
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_marks_an_out_of_range_draft_as_invalid() {
    const NAME: &str = "device_onehot_marks_an_out_of_range_draft_as_invalid";
    if !device_present(NAME) {
        return;
    }
    let row = vec![0.0f32; 17];
    let got = Rig::new().run(&[row.clone(), row], &[17], 17, 1.0, 3, 4);
    assert_eq!(got[0], (-1, -1));
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_marks_later_malformed_draft_after_accepting_row_invalid() {
    const NAME: &str = "device_onehot_marks_later_malformed_draft_after_accepting_row_invalid";
    if !device_present(NAME) {
        return;
    }
    let n = 17usize;
    let mut accepting = vec![0.0f32; n];
    accepting[0] = 50.0;
    let neutral = vec![0.0f32; n];
    let got = Rig::new().run(
        &[accepting, neutral.clone(), neutral],
        &[0, n as u32],
        n,
        1.0,
        3,
        4,
    );
    assert!(got[0].0 >= 0 && got[0].0 < n as i32 && (0..=1).contains(&got[0].1));
    assert_eq!(got[1], (-1, -1));
    record_device_test_passed(NAME);
}

#[test]
fn device_onehot_handles_boundaries_cancellation_and_host_validation() {
    const NAME: &str = "device_onehot_handles_boundaries_cancellation_and_host_validation";
    if !device_present(NAME) {
        return;
    }
    let rig = Rig::new();
    // n = 1 bonus row
    assert_eq!(rig.run(&[vec![3.5f32]], &[], 1, 1.0, 7, 11), vec![(0, 0)]);

    // Exact kVerifyThreads (1024) and 1024 + 1 chunk boundaries
    let mut rng = Rng::new(0x51a7_c0de);
    for n in [1024usize, 1025usize] {
        let rows = (0..3)
            .map(|_| {
                (0..n)
                    .map(|_| (rng.normal() * 3.0) as f32)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let drafts = vec![0u32, (n - 1) as u32];
        let got = rig.run(&rows, &drafts, n, 1.0 / 0.9, 0x2222, 128);
        let want = reference_rows(&rows, &drafts, 1.0 / 0.9, 0x2222, 128);
        assert_eq!(got, want, "chunk boundary n={n}");
    }

    // Adversarial non-monotonic Hillis-Steele weights (finite f32 logits achieving 1, 2^-53, 2^-100, 2^-52)
    let mut adv = vec![-200.0f32; 1024];
    adv[0] = 0.0;
    adv[1] = (-53.0f64 * std::f64::consts::LN_2) as f32;
    adv[2] = (-53.0f64 * std::f64::consts::LN_2) as f32;
    adv[4] = (-100.0f64 * std::f64::consts::LN_2) as f32;
    adv[5] = (-52.0f64 * std::f64::consts::LN_2) as f32;
    for seed in 0..8u64 {
        let got = rig.run(std::slice::from_ref(&adv), &[], 1024, 1.0, seed, 0);
        let want = reference_rows(std::slice::from_ref(&adv), &[], 1.0, seed, 0);
        assert_eq!(got, want, "adversarial scan weights seed={seed}");
    }

    // Near q_d = 1.0 - 1e-12 cancellation probe
    let mut peaked = vec![-200.0f32; 1024];
    peaked[0] = 0.0;
    peaked[1023] = -27.5f32; // exp(-27.5) ~ 1.14e-12
    let peaked_rows = [peaked.clone(), peaked];
    let got = rig.run(&peaked_rows, &[0], 1024, 1.0, 99, 77);
    let want = reference_rows(&peaked_rows, &[0], 1.0, 99, 77);
    assert_eq!(got, want, "near-unit q_d cancellation");

    // Host wrapper rejects m > 1 without drafts and ld > 2^40 without latching TERMINAL
    let logits = testkit::upload_f32(&rig.ctx, &[1.0, 2.0]);
    let result = testkit::upload_filled(&rig.ctx, 0, 16);
    assert!(
        rig.ctx
            .verify_onehot_rows(
                &rig.stream,
                VerifyOneHotCall {
                    m: 2,
                    n: 1,
                    ld: 1,
                    logits: logits.range(0, 8).expect("logits"),
                    drafts: None,
                    result: result.range(0, 16).expect("result"),
                    inv_temp: 1.0,
                    seed: 0,
                    base_pos: 0,
                },
            )
            .is_err()
    );
    assert!(
        rig.ctx
            .verify_onehot_rows(
                &rig.stream,
                VerifyOneHotCall {
                    m: 1,
                    n: 1,
                    ld: (1usize << 40) + 1,
                    logits: logits.range(0, 4).expect("logits"),
                    drafts: None,
                    result: result.range(0, 8).expect("result"),
                    inv_temp: 1.0,
                    seed: 0,
                    base_pos: 0,
                },
            )
            .is_err()
    );
    // Context remains usable (no TERMINAL latch)
    assert_eq!(rig.run(&[vec![1.0f32]], &[], 1, 1.0, 1, 1), vec![(0, 0)]);
    record_device_test_passed(NAME);
}

fn host_bench(
    rows: &[Vec<f32>],
    drafts: &[u32],
    inv_temp: f64,
    seed: u64,
    base_pos: u64,
    iterations: usize,
) -> f64 {
    let params = SamplingParams::new(1.0 / inv_temp, 1.0, 0).expect("plain temperature");
    let start = Instant::now();
    for _ in 0..iterations {
        let target = rows
            .iter()
            .map(|row| probs_from_logits(row, params).expect("finite logits"))
            .collect::<Vec<_>>();
        for (row, &draft) in drafts.iter().enumerate() {
            let _ = verify_speculative_row(
                draft,
                &target[row],
                DraftProb::OneHot,
                seed,
                base_pos + row as u64,
            )
            .expect("reference draft row");
        }
        let _ = sample_target_row(&target[drafts.len()], seed, base_pos + drafts.len() as u64)
            .expect("reference bonus row");
    }
    start.elapsed().as_secs_f64() * 1.0e6 / iterations as f64
}

#[test]
#[ignore = "microbenchmark; run explicitly with --ignored --nocapture"]
fn onehot_microbenchmark() {
    const NAME: &str = "onehot_microbenchmark";
    if !device_present(NAME) {
        return;
    }
    let n = 248_320;
    let m = 8usize;
    let mut rng = Rng::new(0xbec0_0101);
    let rows = (0..m)
        .map(|_| {
            (0..n)
                .map(|_| (rng.normal() * 4.0) as f32)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let drafts = (0..m - 1)
        .map(|_| rng.below(n as u64) as u32)
        .collect::<Vec<_>>();
    let inv_temp = 1.0 / 0.8;
    let seed = 0xfeed_face;
    let base_pos = 1_024;
    let iterations = 50;
    let device_us = Rig::new().bench(&rows, &drafts, n, inv_temp, seed, base_pos, iterations);
    let host_us = host_bench(&rows, &drafts, inv_temp, seed, base_pos, iterations);
    eprintln!(
        "onehot microbenchmark n={n} m={m} iters={iterations}: device={device_us:.1} us/window (drafts upload + result D2H), host={host_us:.1} us/window; incremental up={} B down={} B; shared logits D2H={} B",
        (m - 1) * 4,
        m * 8,
        m * n * 4
    );
    assert!(device_us.is_finite() && host_us.is_finite());
    record_device_test_passed(NAME);
}
