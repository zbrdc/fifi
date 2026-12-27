//! Device tests on Metal for `qsa_select` and `qsa_select_signed`.

use super::{QSA_SELECT_STATUS_INVALID_STEP_STATE, QsaSelectCall, QsaSelectShape, check_grid};
use crate::EngError;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, sentinel};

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

fn ref_select(scores: &[f32], take: usize, signed: bool) -> Vec<i32> {
    let mut ranked: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .map(|(i, s)| {
            let v = if signed {
                s
            } else if s.is_nan() || s.is_sign_negative() {
                0.0f32
            } else {
                s
            };
            (i, v)
        })
        .collect();
    ranked.sort_by(|&(ia, a), &(ib, b)| {
        if signed {
            b.total_cmp(&a).then(ia.cmp(&ib))
        } else {
            b.to_bits().cmp(&a.to_bits()).then(ia.cmp(&ib))
        }
    });
    let mut chosen: Vec<i32> = ranked
        .into_iter()
        .take(take)
        .map(|(i, _)| i as i32)
        .collect();
    chosen.sort_unstable();
    chosen
}

fn expect_msg<T>(res: Result<T, EngError>, needle: &str) {
    match res {
        Err(EngError::BadRequest(msg)) if msg.contains(needle) => {}
        Err(other) => panic!("expected BadRequest containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected BadRequest containing {needle:?}, got Ok"),
    }
}

#[test]
fn qsa_select_unsigned_matches_host_ranking_and_tie_break() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let mut rng = Rng::new(0x5a1e_c701);

    let shape = QsaSelectShape {
        m: 3,
        ratio: 4,
        cap_blocks: 300,
        budget_blocks: 17,
    };
    let mut scores = vec![0.0f32; shape.m * shape.cap_blocks];
    for row in 0..shape.m {
        let dst = &mut scores[row * shape.cap_blocks..(row + 1) * shape.cap_blocks];
        for v in dst.iter_mut() {
            *v = (rng.normal() as f32).abs() * 0.5;
        }
        // Inject boundary ties across chunk boundary (256) and negative/NaN clamp cases.
        dst[5] = 4.25;
        dst[260] = 4.25;
        dst[270] = 4.25;
        dst[10] = -3.0;
        dst[11] = f32::NAN;
        dst[12] = -0.0;
        dst[13] = 0.0;
    }
    // Row 2 clamps all scores to 0 except a few, testing zero/negative/NaN tie order.
    let row2 = &mut scores[2 * shape.cap_blocks..3 * shape.cap_blocks];
    for (i, v) in row2.iter_mut().enumerate() {
        *v = match i % 4 {
            0 => -1.0,
            1 => f32::NAN,
            2 => -0.0,
            _ => 0.0,
        };
    }
    row2[280] = 9.0;

    let pos0 = 1150;
    let scores_buf = Padded::new(ctx, &f32_bytes(&scores), 0);
    let init_blocks = vec![-77i32; shape.m * shape.budget_blocks];
    let blocks_buf = Padded::new(ctx, &i32_bytes(&init_blocks), 0);
    let pos_buf = Padded::new(ctx, &i32_bytes(&[pos0]), 0);
    let status_buf = Padded::new(ctx, &i32_bytes(&[0]), 0);

    ctx.qsa_select(QsaSelectCall {
        shape,
        pos0: 0,
        scores: scores_buf.all(),
        blocks: blocks_buf.all(),
        pos: Some(pos_buf.all()),
        status: Some(status_buf.all()),
    })
    .expect("qsa_select unsigned");

    let got = read_i32s(&blocks_buf.read("blocks"));
    let status = read_i32s(&status_buf.read("status"));
    assert_eq!(status, [0]);
    for t in 0..shape.m {
        let blocks = ((pos0 as usize) + t + 1) / shape.ratio;
        let take = blocks.min(shape.budget_blocks);
        let want = ref_select(
            &scores[t * shape.cap_blocks..t * shape.cap_blocks + blocks],
            take,
            false,
        );
        assert_eq!(
            &got[t * shape.budget_blocks..t * shape.budget_blocks + take],
            want.as_slice(),
            "token {t} mismatch"
        );
    }

    // Also test blocks == 0 (leaves sentinel untouched) and blocks < budget_blocks.
    let small_buf = Padded::new(
        ctx,
        &i32_bytes(&vec![-99i32; shape.m * shape.budget_blocks]),
        0,
    );
    ctx.qsa_select(QsaSelectCall {
        shape,
        pos0: 0,
        scores: scores_buf.all(),
        blocks: small_buf.all(),
        pos: None,
        status: None,
    })
    .expect("qsa_select blocks == 0");
    assert_eq!(
        read_i32s(&small_buf.read("blocks untouched")),
        vec![-99i32; shape.m * shape.budget_blocks]
    );
}

#[test]
fn qsa_select_signed_matches_f32_total_cmp() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let mut rng = Rng::new(0x5a1e_c702);

    let shape = QsaSelectShape {
        m: 2,
        ratio: 2,
        cap_blocks: 320,
        budget_blocks: 12,
    };
    let mut scores = vec![0.0f32; shape.m * shape.cap_blocks];
    for v in &mut scores {
        *v = -10.0 - (rng.normal() as f32).abs();
    }
    // Row 0: negative scores with -0.0, +0.0, -inf, +inf, -NaN, +NaN, and ties across 256.
    scores[3] = -0.0;
    scores[260] = 0.0;
    scores[4] = f32::NEG_INFINITY;
    scores[5] = f32::INFINITY;
    scores[6] = f32::from_bits(0xffc0_0001);
    scores[7] = f32::from_bits(0x7fc0_0001);
    scores[270] = -0.5;
    scores[15] = -0.5;
    scores[300] = -0.5;
    // Row 1: purely negative exact ties across chunk boundary.
    let row1 = &mut scores[shape.cap_blocks..];
    for v in row1.iter_mut() {
        *v = -2.5;
    }
    row1[9] = -1.25;
    row1[288] = -1.25;

    let pos0 = 630;
    let scores_buf = Padded::new(ctx, &f32_bytes(&scores), 0);
    let blocks_buf = Padded::new(
        ctx,
        &i32_bytes(&vec![-1i32; shape.m * shape.budget_blocks]),
        0,
    );
    let status_buf = Padded::new(ctx, &i32_bytes(&[0]), 0);

    ctx.qsa_select_signed(QsaSelectCall {
        shape,
        pos0,
        scores: scores_buf.all(),
        blocks: blocks_buf.all(),
        pos: None,
        status: Some(status_buf.all()),
    })
    .expect("qsa_select_signed");

    let got = read_i32s(&blocks_buf.read("blocks"));
    assert_eq!(read_i32s(&status_buf.read("status")), [0]);
    for t in 0..shape.m {
        let blocks = ((pos0 as usize) + t + 1) / shape.ratio;
        let take = blocks.min(shape.budget_blocks);
        let want = ref_select(
            &scores[t * shape.cap_blocks..t * shape.cap_blocks + blocks],
            take,
            true,
        );
        assert_eq!(
            &got[t * shape.budget_blocks..t * shape.budget_blocks + take],
            want.as_slice(),
            "signed token {t} mismatch"
        );
    }
}

#[test]
fn refuses_invalid_qsa_select_and_poison_sets_status_without_terminal() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let shape = QsaSelectShape {
        m: 1,
        ratio: 4,
        cap_blocks: 8,
        budget_blocks: 3,
    };
    let scores = Padded::new(
        ctx,
        &f32_bytes(&[1.0, 5.0, 2.0, 4.0, 3.0, 0.0, 0.0, 0.0]),
        0,
    );
    let blocks = Padded::new(ctx, &sentinel(12), 0);
    let status = Padded::new(ctx, &i32_bytes(&[0]), 0);

    // Host BadRequest refusals leave blocks and status untouched.
    expect_msg(
        ctx.qsa_select(QsaSelectCall {
            shape: QsaSelectShape { m: 0, ..shape },
            pos0: 0,
            scores: scores.all(),
            blocks: blocks.all(),
            pos: None,
            status: Some(status.all()),
        }),
        "out of bounds",
    );
    expect_msg(
        ctx.qsa_select(QsaSelectCall {
            shape: QsaSelectShape { ratio: 65, ..shape },
            pos0: 0,
            scores: scores.all(),
            blocks: blocks.all(),
            pos: None,
            status: None,
        }),
        "out of bounds",
    );
    expect_msg(
        ctx.qsa_select(QsaSelectCall {
            shape: QsaSelectShape {
                budget_blocks: 9,
                ..shape
            },
            pos0: 0,
            scores: scores.all(),
            blocks: blocks.all(),
            pos: None,
            status: None,
        }),
        "out of bounds",
    );
    let unaligned = Padded::new(ctx, &sentinel(16), 0);
    expect_msg(
        ctx.qsa_select(QsaSelectCall {
            shape,
            pos0: 0,
            scores: scores.all(),
            blocks: unaligned.range(2, 12),
            pos: None,
            status: None,
        }),
        "multiple of 4",
    );
    expect_msg(
        ctx.qsa_select(QsaSelectCall {
            shape,
            pos0: 0,
            scores: scores.all(),
            blocks: scores.range(0, 12),
            pos: None,
            status: None,
        }),
        "overlaps",
    );
    expect_msg(
        ctx.qsa_select(QsaSelectCall {
            shape,
            pos0: 0,
            scores: scores.all(),
            blocks: blocks.all(),
            pos: None,
            status: Some(blocks.range(0, 4)),
        }),
        "overlap",
    );
    expect_msg(check_grid([256, 16_777_217, 1]), "exceeds u32::MAX");
    assert_eq!(blocks.read("blocks untouched"), sentinel(12));
    assert_eq!(read_i32s(&status.read("status untouched")), [0]);

    // Poisoned host pos0 (< 0) and device pos (past capacity) OR status bit 4 without latching.
    ctx.qsa_select(QsaSelectCall {
        shape,
        pos0: -1,
        scores: scores.all(),
        blocks: blocks.all(),
        pos: None,
        status: Some(status.all()),
    })
    .expect("poisoned pos0");
    assert_eq!(
        read_i32s(&status.read("status after neg pos0")),
        [QSA_SELECT_STATUS_INVALID_STEP_STATE]
    );
    assert_eq!(blocks.read("blocks after neg pos0"), sentinel(12));

    let bad_pos = Padded::new(ctx, &i32_bytes(&[32]), 0);
    let status2 = Padded::new(ctx, &i32_bytes(&[0]), 0);
    ctx.qsa_select_signed(QsaSelectCall {
        shape,
        pos0: 0,
        scores: scores.all(),
        blocks: blocks.all(),
        pos: Some(bad_pos.all()),
        status: Some(status2.all()),
    })
    .expect("poisoned device pos");
    assert_eq!(
        read_i32s(&status2.read("status2 after overflow pos")),
        [QSA_SELECT_STATUS_INVALID_STEP_STATE]
    );
    assert_eq!(blocks.read("blocks after overflow pos"), sentinel(12));

    // Valid follow-up proves TERMINAL remained clear and ranks properly.
    ctx.qsa_select(QsaSelectCall {
        shape,
        pos0: 20,
        scores: scores.all(),
        blocks: blocks.all(),
        pos: None,
        status: None,
    })
    .expect("valid qsa_select after refusals and poison");
    assert_eq!(read_i32s(&blocks.read("blocks valid")), [1, 3, 4]);
}
