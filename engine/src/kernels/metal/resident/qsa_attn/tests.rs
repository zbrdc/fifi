//! Device tests on Metal for `qsa_attn` (FP16 and F32 KV caches).

use half::f16;

use super::{
    QSA_ATTN_HEAD, QSA_ATTN_PART_STRIDE, QSA_ATTN_STATUS_INVALID_STEP_STATE, QsaAttnCall,
    QsaAttnShape, check_grid,
};
use crate::EngError;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats, sentinel};

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn encode_f16(values: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut exact = Vec::with_capacity(values.len());
    for &v in values {
        let h = f16::from_f32(v);
        bytes.extend_from_slice(&h.to_bits().to_le_bytes());
        exact.push(f64::from(h.to_f32()));
    }
    (bytes, exact)
}

fn close(got: f32, want: f32, tol: f32) -> bool {
    got.is_finite() && (got - want).abs() <= tol * want.abs().max(1.0)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn expect_msg<T>(res: Result<T, EngError>, needle: &str) {
    match res {
        Err(EngError::BadRequest(msg)) if msg.contains(needle) => {}
        Err(other) => panic!("expected BadRequest containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected BadRequest containing {needle:?}, got Ok"),
    }
}

struct AttnRef<'a> {
    shape: QsaAttnShape,
    ld: usize,
    scale: f64,
    pos0: usize,
    q: &'a [f32],
    proj: &'a [f32],
    k: &'a [f64],
    v: &'a [f64],
    chosen: &'a [i32],
}

fn attn_ref(input: &AttnRef<'_>) -> Vec<f32> {
    let s = input.shape;
    let group = s.n_head / s.n_kv_head;
    let mut out = vec![0.0f32; s.m * s.n_head * QSA_ATTN_HEAD];
    for t in 0..s.m {
        let pos = input.pos0 + t;
        let blocks = (pos + 1) / s.ratio;
        let take = blocks.min(s.budget_blocks);
        let mut attend_rows = Vec::with_capacity(take * s.ratio + s.ratio);
        for b_idx in 0..take {
            let b = input.chosen[t * s.budget_blocks + b_idx] as usize;
            for r in 0..s.ratio {
                attend_rows.push(b * s.ratio + r);
            }
        }
        for r in (blocks * s.ratio)..=pos {
            attend_rows.push(r);
        }
        for h in 0..s.n_head {
            let g = h / group;
            let qh = &input.q
                [(t * s.n_head + h) * QSA_ATTN_HEAD..(t * s.n_head + h + 1) * QSA_ATTN_HEAD];
            let scores: Vec<f64> = attend_rows
                .iter()
                .map(|&row| {
                    let kr = &input.k[(row * s.n_kv_head + g) * QSA_ATTN_HEAD
                        ..(row * s.n_kv_head + g + 1) * QSA_ATTN_HEAD];
                    let dot: f64 = qh
                        .iter()
                        .zip(kr.iter())
                        .map(|(&a, &b)| f64::from(a) * b)
                        .sum();
                    dot * input.scale
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&sc| (sc - top).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let gate_base = t * input.ld + h * 2 * QSA_ATTN_HEAD + QSA_ATTN_HEAD;
            for d in 0..QSA_ATTN_HEAD {
                let mut acc = 0.0f64;
                for (&row, &w) in attend_rows.iter().zip(exps.iter()) {
                    acc += w * input.v[(row * s.n_kv_head + g) * QSA_ATTN_HEAD + d];
                }
                let g_val = sigmoid(f64::from(input.proj[gate_base + d]));
                out[(t * s.n_head + h) * QSA_ATTN_HEAD + d] = ((acc / sum) * g_val) as f32;
            }
        }
    }
    out
}

fn run_parity(kv_f32: bool, n_head: usize, n_kv_head: usize, max_splits: usize, seed: u64) {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let mut rng = Rng::new(seed);
    let shape = QsaAttnShape {
        m: 2,
        n_head,
        n_kv_head,
        rows: 40,
        ratio: 4,
        budget_blocks: 3,
        max_splits,
    };
    let pos0 = 26usize;
    let ld = shape.n_head * 2 * QSA_ATTN_HEAD + 16;
    let scale = 1.0f32 / (QSA_ATTN_HEAD as f32).sqrt();
    let q: Vec<f32> = (0..shape.m * shape.n_head * QSA_ATTN_HEAD)
        .map(|_| rng.normal() as f32 * 0.5)
        .collect();
    let proj: Vec<f32> = (0..shape.m * ld)
        .map(|_| rng.normal() as f32 * 1.2)
        .collect();
    let k_raw: Vec<f32> = (0..shape.rows * shape.n_kv_head * QSA_ATTN_HEAD)
        .map(|_| rng.normal() as f32 * 0.4)
        .collect();
    let v_raw: Vec<f32> = (0..shape.rows * shape.n_kv_head * QSA_ATTN_HEAD)
        .map(|_| rng.normal() as f32 * 0.4)
        .collect();
    let (k_bytes, k_exact) = if kv_f32 {
        (
            f32_bytes(&k_raw),
            k_raw.iter().map(|&x| f64::from(x)).collect(),
        )
    } else {
        encode_f16(&k_raw)
    };
    let (v_bytes, v_exact) = if kv_f32 {
        (
            f32_bytes(&v_raw),
            v_raw.iter().map(|&x| f64::from(x)).collect(),
        )
    } else {
        encode_f16(&v_raw)
    };
    // Token 0 (pos=26): 6 completed blocks -> choose [0, 3, 5], tail 24..=26.
    // Token 1 (pos=27): 6 completed blocks -> choose [1, 2, 4], tail 24..=27.
    let chosen = [0i32, 3, 5, 1, 2, 4];

    let q_buf = Padded::new(ctx, &f32_bytes(&q), 0);
    let proj_buf = Padded::new(ctx, &f32_bytes(&proj), 0);
    let k_buf = Padded::new(ctx, &k_bytes, 0);
    let v_buf = Padded::new(ctx, &v_bytes, 0);
    let chosen_buf = Padded::new(ctx, &i32_bytes(&chosen), 0);
    let pos_buf = Padded::new(ctx, &i32_bytes(&[pos0 as i32]), 0);
    let part_len = shape.m * shape.n_head * shape.max_splits * QSA_ATTN_PART_STRIDE;
    let part_buf = Padded::new(ctx, &f32_bytes(&vec![-9.0f32; part_len]), 0);
    let out_buf = Padded::new(
        ctx,
        &f32_bytes(&vec![0.0f32; shape.m * shape.n_head * QSA_ATTN_HEAD]),
        0,
    );
    let status_buf = Padded::new(ctx, &i32_bytes(&[0]), 0);

    ctx.qsa_attn(QsaAttnCall {
        shape,
        ld,
        scale,
        pos0: 0,
        kv_f32,
        q: q_buf.all(),
        proj: proj_buf.all(),
        k_cache: k_buf.all(),
        v_cache: v_buf.all(),
        chosen: chosen_buf.all(),
        pos: Some(pos_buf.all()),
        part: part_buf.all(),
        out: out_buf.all(),
        status: Some(status_buf.all()),
    })
    .expect("qsa_attn");

    let want = attn_ref(&AttnRef {
        shape,
        ld,
        scale: f64::from(scale),
        pos0,
        q: &q,
        proj: &proj,
        k: &k_exact,
        v: &v_exact,
        chosen: &chosen,
    });
    let got = floats(&out_buf.read("out"));
    assert_eq!(read_i32s(&status_buf.read("status")), [0]);
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            close(g, w, 1e-4),
            "kv_f32={kv_f32} n_head={n_head} out[{i}]: got {g}, want {w}"
        );
    }
}

#[test]
fn qsa_attn_f16_matches_host_including_multi_pass_group() {
    // group=9 exercises barrier-safe multi-pass looping (> 8 warps/tg) with partial final pass.
    run_parity(false, 9, 1, 5, 0xa770_0f16);
}

#[test]
fn qsa_attn_f32_matches_host_with_multiple_kv_heads_and_splits() {
    run_parity(true, 8, 2, 4, 0xa770_0f32);
}

#[test]
fn qsa_attn_poison_sets_nan_and_status_bit() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let shape = QsaAttnShape {
        m: 1,
        n_head: 2,
        n_kv_head: 1,
        rows: 16,
        ratio: 4,
        budget_blocks: 2,
        max_splits: 2,
    };
    let ld = shape.n_head * 2 * QSA_ATTN_HEAD;
    let q = Padded::new(
        ctx,
        &f32_bytes(&vec![0.1f32; shape.n_head * QSA_ATTN_HEAD]),
        0,
    );
    let proj = Padded::new(ctx, &f32_bytes(&vec![0.0f32; ld]), 0);
    let kv = Padded::new(
        ctx,
        &vec![0u8; shape.rows * shape.n_kv_head * QSA_ATTN_HEAD * 2],
        0,
    );
    let part = Padded::new(
        ctx,
        &f32_bytes(&vec![
            0.0f32;
            shape.n_head * shape.max_splits * QSA_ATTN_PART_STRIDE
        ]),
        0,
    );
    let out = Padded::new(
        ctx,
        &f32_bytes(&vec![0.0f32; shape.n_head * QSA_ATTN_HEAD]),
        0,
    );
    let status = Padded::new(ctx, &i32_bytes(&[0]), 0);

    // Invalid chosen block (>= blocks=3 at pos0=11).
    let bad_chosen = Padded::new(ctx, &i32_bytes(&[0, 3]), 0);
    ctx.qsa_attn(QsaAttnCall {
        shape,
        ld,
        scale: 0.0625,
        pos0: 11,
        kv_f32: false,
        q: q.all(),
        proj: proj.all(),
        k_cache: kv.all(),
        v_cache: kv.all(),
        chosen: bad_chosen.all(),
        pos: None,
        part: part.all(),
        out: out.all(),
        status: Some(status.all()),
    })
    .expect("poisoned chosen block");
    assert!(floats(&out.read("poisoned out")).iter().all(|v| v.is_nan()));
    assert_eq!(
        read_i32s(&status.read("status bad chosen")),
        [QSA_ATTN_STATUS_INVALID_STEP_STATE]
    );

    // Invalid pos0 (>= rows).
    let good_chosen = Padded::new(ctx, &i32_bytes(&[0, 1]), 0);
    let status2 = Padded::new(ctx, &i32_bytes(&[0]), 0);
    ctx.qsa_attn(QsaAttnCall {
        shape,
        ld,
        scale: 0.0625,
        pos0: 16,
        kv_f32: false,
        q: q.all(),
        proj: proj.all(),
        k_cache: kv.all(),
        v_cache: kv.all(),
        chosen: good_chosen.all(),
        pos: None,
        part: part.all(),
        out: out.all(),
        status: Some(status2.all()),
    })
    .expect("poisoned pos0");
    assert!(
        floats(&out.read("poisoned out 2"))
            .iter()
            .all(|v| v.is_nan())
    );
    assert_eq!(
        read_i32s(&status2.read("status2 bad pos0")),
        [QSA_ATTN_STATUS_INVALID_STEP_STATE]
    );
}

#[test]
fn refuses_invalid_qsa_attn_without_latching_terminal() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let shape = QsaAttnShape {
        m: 1,
        n_head: 2,
        n_kv_head: 1,
        rows: 8,
        ratio: 4,
        budget_blocks: 1,
        max_splits: 2,
    };
    let ld = shape.n_head * 2 * QSA_ATTN_HEAD;
    let q_bytes = shape.n_head * QSA_ATTN_HEAD * 4;
    let q = Padded::new(
        ctx,
        &f32_bytes(&vec![0.0f32; shape.n_head * QSA_ATTN_HEAD]),
        0,
    );
    let q_unaligned = Padded::new(ctx, &vec![0u8; q_bytes + 16], 0);
    let proj = Padded::new(ctx, &f32_bytes(&vec![0.0f32; ld]), 0);
    let kv = Padded::new(
        ctx,
        &vec![0u8; shape.rows * shape.n_kv_head * QSA_ATTN_HEAD * 2],
        0,
    );
    let chosen = Padded::new(ctx, &i32_bytes(&[0]), 0);
    let part = Padded::new(
        ctx,
        &f32_bytes(&vec![
            0.0f32;
            shape.n_head * shape.max_splits * QSA_ATTN_PART_STRIDE
        ]),
        0,
    );
    let out = Padded::new(ctx, &sentinel(q_bytes), 0);

    expect_msg(
        ctx.qsa_attn(QsaAttnCall {
            shape: QsaAttnShape {
                n_head: 3,
                n_kv_head: 2,
                ..shape
            },
            ld,
            scale: 0.0625,
            pos0: 4,
            kv_f32: false,
            q: q.all(),
            proj: proj.all(),
            k_cache: kv.all(),
            v_cache: kv.all(),
            chosen: chosen.all(),
            pos: None,
            part: part.all(),
            out: out.all(),
            status: None,
        }),
        "out of bounds",
    );
    expect_msg(
        ctx.qsa_attn(QsaAttnCall {
            shape,
            ld,
            scale: f32::NAN,
            pos0: 4,
            kv_f32: false,
            q: q.all(),
            proj: proj.all(),
            k_cache: kv.all(),
            v_cache: kv.all(),
            chosen: chosen.all(),
            pos: None,
            part: part.all(),
            out: out.all(),
            status: None,
        }),
        "out of bounds",
    );
    expect_msg(
        ctx.qsa_attn(QsaAttnCall {
            shape,
            ld: ld - 4,
            scale: 0.0625,
            pos0: 4,
            kv_f32: false,
            q: q.all(),
            proj: proj.all(),
            k_cache: kv.all(),
            v_cache: kv.all(),
            chosen: chosen.all(),
            pos: None,
            part: part.all(),
            out: out.all(),
            status: None,
        }),
        "too narrow",
    );
    expect_msg(
        ctx.qsa_attn(QsaAttnCall {
            shape,
            ld,
            scale: 0.0625,
            pos0: 4,
            kv_f32: false,
            q: q_unaligned.range(4, q_bytes),
            proj: proj.all(),
            k_cache: kv.all(),
            v_cache: kv.all(),
            chosen: chosen.all(),
            pos: None,
            part: part.all(),
            out: out.all(),
            status: None,
        }),
        "multiple of 16",
    );
    expect_msg(
        ctx.qsa_attn(QsaAttnCall {
            shape,
            ld,
            scale: 0.0625,
            pos0: 4,
            kv_f32: false,
            q: q.all(),
            proj: proj.all(),
            k_cache: kv.all(),
            v_cache: kv.all(),
            chosen: chosen.all(),
            pos: None,
            part: part.all(),
            out: q.all(),
            status: None,
        }),
        "overlaps",
    );
    expect_msg(check_grid([256, 8192, 32_768]), "exceeds u32::MAX");
    assert_eq!(out.read("out untouched"), sentinel(q_bytes));

    ctx.qsa_attn(QsaAttnCall {
        shape,
        ld,
        scale: 0.0625,
        pos0: 4,
        kv_f32: false,
        q: q.all(),
        proj: proj.all(),
        k_cache: kv.all(),
        v_cache: kv.all(),
        chosen: chosen.all(),
        pos: None,
        part: part.all(),
        out: out.all(),
        status: None,
    })
    .expect("valid qsa_attn after refusals");
}
