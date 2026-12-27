//! Device tests on Metal for `qsa_index` and `qsa_score` across F32 and Int8G32 formats.

use half::f16;

use super::{
    QSA_INDEX_STATUS_INVALID_STEP_STATE, QsaIndexCall, QsaIndexDims, QsaIndexKeyFormat,
    QsaIndexRope, QsaIndexRows, QsaScoreCall, check_grid,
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

fn close(got: f32, want: f32, tol: f32) -> bool {
    got.is_finite() && (got - want).abs() <= tol * want.abs().max(1.0)
}

fn expect_msg<T>(res: Result<T, EngError>, needle: &str) {
    match res {
        Err(EngError::BadRequest(msg)) if msg.contains(needle) => {}
        Err(other) => panic!("expected BadRequest containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected BadRequest containing {needle:?}, got Ok"),
    }
}

fn norm_rope_ref(
    x: &[f32],
    w: &[f32],
    eps: f32,
    rotary_dim: usize,
    theta: f32,
    inv_freq: Option<&[f32]>,
    at: usize,
) -> Vec<f32> {
    let dim = x.len();
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64;
    let denom = (mean_sq + f64::from(eps)).sqrt();
    let normed: Vec<f64> = x
        .iter()
        .zip(w.iter())
        .map(|(&v, &wv)| f64::from(v) * (1.0 + f64::from(wv)) / denom)
        .collect();
    let mut out = normed.iter().map(|&v| v as f32).collect::<Vec<f32>>();
    let half = rotary_dim / 2;
    for pair in 0..half {
        let freq = match inv_freq {
            Some(tbl) => f64::from(tbl[pair]),
            None => 1.0 / f64::from(theta).powf((2 * pair) as f64 / rotary_dim as f64),
        };
        let angle = at as f64 * freq;
        let (sn, cs) = angle.sin_cos();
        let x0 = normed[pair];
        let x1 = normed[pair + half];
        out[pair] = (x0 * cs - x1 * sn) as f32;
        out[pair + half] = (x0 * sn + x1 * cs) as f32;
    }
    out
}

fn dequant_int8g32(rec: &[u8], dim: usize) -> Vec<f32> {
    let groups = dim / 32;
    let codes = &rec[..dim];
    let scales = &rec[dim..];
    let mut out = vec![0.0f32; dim];
    for g in 0..groups {
        let bits = u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]);
        let s = f16::from_bits(bits).to_f32();
        for lane in 0..32 {
            out[g * 32 + lane] = f32::from(codes[g * 32 + lane] as i8) * s;
        }
    }
    out
}

fn score_ref(
    queries: &[f32],
    keys: &[Vec<f32>],
    heads: usize,
    dim: usize,
    blocks: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks);
    for key in keys.iter().take(blocks) {
        let mut total = 0.0f64;
        for h in 0..heads {
            let qh = &queries[h * dim..(h + 1) * dim];
            let dot: f64 = qh
                .iter()
                .zip(key.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            total += dot.max(0.0);
        }
        out.push(total as f32);
    }
    out
}

#[test]
fn qsa_index_and_score_f32_match_host_across_ring_rollover() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let mut rng = Rng::new(0x1d3e_f320);
    let dims = QsaIndexDims {
        heads: 3,
        dim: 64,
        ratio: 4,
        cap_blocks: 8,
    };
    let rope = QsaIndexRope {
        rotary_dim: 32,
        theta: 10_000.0,
        eps: 1e-6,
    };
    let q_norm: Vec<f32> = (0..dims.dim).map(|_| rng.normal() as f32 * 0.25).collect();
    let k_norm: Vec<f32> = (0..dims.dim).map(|_| rng.normal() as f32 * 0.25).collect();
    let inv_freq: Vec<f32> = (0..rope.rotary_dim / 2)
        .map(|i| 1.0 / (rope.theta * 1.5).powf((2 * i) as f32 / rope.rotary_dim as f32))
        .collect();
    let q_norm_buf = Padded::new(ctx, &f32_bytes(&q_norm), 0);
    let k_norm_buf = Padded::new(ctx, &f32_bytes(&k_norm), 0);
    let inv_buf = Padded::new(ctx, &f32_bytes(&inv_freq), 0);
    let ring_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; dims.ratio * dims.dim]), 0);
    let keys_buf = Padded::new(
        ctx,
        &f32_bytes(&vec![0.0f32; dims.cap_blocks * dims.dim]),
        0,
    );
    let status_buf = Padded::new(ctx, &i32_bytes(&[0]), 0);

    // Chunk 1: positions 0..6 (completes block 0; leaves 4..6 in ring).
    // Chunk 2: positions 6..13 (completes blocks 1 and 2 using ring for 4..6; uses inv_freq).
    let chunks: [(i32, usize, bool); 2] = [(0, 6, false), (6, 7, true)];
    let col_off = 8;
    let ld = col_off + (dims.heads + 1) * dims.dim + 4;
    let mut ring_ref = vec![0.0f32; dims.ratio * dims.dim];
    let mut keys_ref = vec![vec![0.0f32; dims.dim]; dims.cap_blocks];

    for (chunk_idx, &(pos0, m, use_inv)) in chunks.iter().enumerate() {
        let proj: Vec<f32> = (0..m * ld).map(|_| rng.normal() as f32 * 0.5).collect();
        let proj_buf = Padded::new(ctx, &f32_bytes(&proj), 0);
        let q_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; m * dims.heads * dims.dim]), 0);
        let scores_buf = Padded::new(ctx, &f32_bytes(&vec![-5.0f32; m * dims.cap_blocks]), 0);
        let pos_buf = Padded::new(ctx, &i32_bytes(&[pos0]), 0);

        ctx.qsa_index(QsaIndexCall {
            dims,
            rows: QsaIndexRows { m, ld, col_off },
            rope,
            pos0: 0,
            format: QsaIndexKeyFormat::F32,
            proj: proj_buf.all(),
            q_norm: q_norm_buf.all(),
            k_norm: k_norm_buf.all(),
            queries: q_buf.all(),
            ring: ring_buf.all(),
            keys: keys_buf.all(),
            pos: Some(pos_buf.all()),
            status: Some(status_buf.all()),
            inv_freq: if use_inv { Some(inv_buf.all()) } else { None },
        })
        .expect("qsa_index f32");

        ctx.qsa_score(QsaScoreCall {
            dims,
            m,
            pos0,
            format: QsaIndexKeyFormat::F32,
            queries: q_buf.all(),
            keys: keys_buf.all(),
            scores: scores_buf.all(),
            pos: None,
            status: Some(status_buf.all()),
        })
        .expect("qsa_score f32");

        let inv_opt = if use_inv {
            Some(inv_freq.as_slice())
        } else {
            None
        };
        let got_q = floats(&q_buf.read("queries"));
        for t in 0..m {
            for h in 0..dims.heads {
                let start = t * ld + col_off + h * dims.dim;
                let want = norm_rope_ref(
                    &proj[start..start + dims.dim],
                    &q_norm,
                    rope.eps,
                    rope.rotary_dim,
                    rope.theta,
                    inv_opt,
                    pos0 as usize + t,
                );
                let got =
                    &got_q[(t * dims.heads + h) * dims.dim..(t * dims.heads + h + 1) * dims.dim];
                for (d, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    assert!(
                        close(g, w, 2e-5),
                        "chunk {chunk_idx} q[{t}][{h}][{d}]: got {g}, want {w}"
                    );
                }
            }
        }
        let first = pos0 as usize;
        let first_b = first / dims.ratio;
        let last_end = first + m;
        let key_col = col_off + dims.heads * dims.dim;
        for (b, key_dst) in keys_ref
            .iter_mut()
            .enumerate()
            .take(dims.cap_blocks)
            .skip(first_b)
        {
            if (b + 1) * dims.ratio > last_end {
                break;
            }
            let mut pooled = vec![0.0f32; dims.dim];
            for r in 0..dims.ratio {
                let p = b * dims.ratio + r;
                for (d, slot) in pooled.iter_mut().enumerate() {
                    let raw = if p >= first {
                        proj[(p - first) * ld + key_col + d]
                    } else {
                        ring_ref[(p % dims.ratio) * dims.dim + d]
                    };
                    *slot += raw / dims.ratio as f32;
                }
            }
            *key_dst = norm_rope_ref(
                &pooled,
                &k_norm,
                rope.eps,
                rope.rotary_dim,
                rope.theta,
                inv_opt,
                b * dims.ratio,
            );
        }
        let lo = m.saturating_sub(dims.ratio);
        for t in lo..m {
            let slot = (first + t) % dims.ratio;
            ring_ref[slot * dims.dim..(slot + 1) * dims.dim]
                .copy_from_slice(&proj[t * ld + key_col..t * ld + key_col + dims.dim]);
        }

        let got_scores = floats(&scores_buf.read("scores"));
        for t in 0..m {
            let blocks = (first + t + 1) / dims.ratio;
            let want_s = score_ref(
                &got_q[t * dims.heads * dims.dim..(t + 1) * dims.heads * dims.dim],
                &keys_ref,
                dims.heads,
                dims.dim,
                blocks,
            );
            for (b, (&g, &w)) in got_scores[t * dims.cap_blocks..t * dims.cap_blocks + blocks]
                .iter()
                .zip(want_s.iter())
                .enumerate()
            {
                assert!(
                    close(g, w, 5e-5),
                    "chunk {chunk_idx} score[{t}][{b}]: got {g}, want {w}"
                );
            }
        }
    }
    assert_eq!(read_i32s(&status_buf.read("status")), [0]);
}

#[test]
fn qsa_index_and_score_int8g32_match_host_for_dim128_and_odd_stride_dim32() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let mut rng = Rng::new(0x1d3e_8032);
    for &dim in &[128usize, 32usize] {
        let dims = QsaIndexDims {
            heads: 4,
            dim,
            ratio: 4,
            cap_blocks: 6,
        };
        let rope = QsaIndexRope {
            rotary_dim: dim,
            theta: 10_000.0,
            eps: 1e-6,
        };
        let m = 16;
        let ld = (dims.heads + 1) * dim;
        let proj: Vec<f32> = (0..m * ld).map(|_| rng.normal() as f32 * 0.4).collect();
        let q_norm: Vec<f32> = (0..dim).map(|_| rng.normal() as f32 * 0.1).collect();
        let k_norm: Vec<f32> = (0..dim).map(|_| rng.normal() as f32 * 0.1).collect();

        let rec_bytes = QsaIndexKeyFormat::Int8G32.block_bytes(dim);
        let proj_buf = Padded::new(ctx, &f32_bytes(&proj), 0);
        let q_norm_buf = Padded::new(ctx, &f32_bytes(&q_norm), 0);
        let k_norm_buf = Padded::new(ctx, &f32_bytes(&k_norm), 0);
        let q_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; m * dims.heads * dim]), 0);
        let ring_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; dims.ratio * dim]), 0);
        let keys_buf = Padded::new(ctx, &vec![0u8; dims.cap_blocks * rec_bytes], 0);
        let scores_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; m * dims.cap_blocks]), 0);

        ctx.qsa_index(QsaIndexCall {
            dims,
            rows: QsaIndexRows { m, ld, col_off: 0 },
            rope,
            pos0: 0,
            format: QsaIndexKeyFormat::Int8G32,
            proj: proj_buf.all(),
            q_norm: q_norm_buf.all(),
            k_norm: k_norm_buf.all(),
            queries: q_buf.all(),
            ring: ring_buf.all(),
            keys: keys_buf.all(),
            pos: None,
            status: None,
            inv_freq: None,
        })
        .expect("qsa_index int8g32");

        ctx.qsa_score(QsaScoreCall {
            dims,
            m,
            pos0: 0,
            format: QsaIndexKeyFormat::Int8G32,
            queries: q_buf.all(),
            keys: keys_buf.all(),
            scores: scores_buf.all(),
            pos: None,
            status: None,
        })
        .expect("qsa_score int8g32");

        let raw_keys = keys_buf.read("int8g32 keys");
        let completed = m / dims.ratio;
        let deq_keys: Vec<Vec<f32>> = (0..completed)
            .map(|b| dequant_int8g32(&raw_keys[b * rec_bytes..(b + 1) * rec_bytes], dim))
            .collect();
        let key_col = dims.heads * dim;
        for (b, deq_key) in deq_keys.iter().enumerate() {
            let mut pooled = vec![0.0f32; dim];
            for r in 0..dims.ratio {
                let row = (b * dims.ratio + r) * ld + key_col;
                for d in 0..dim {
                    pooled[d] += proj[row + d] / dims.ratio as f32;
                }
            }
            let want_key = norm_rope_ref(
                &pooled,
                &k_norm,
                rope.eps,
                rope.rotary_dim,
                rope.theta,
                None,
                b * dims.ratio,
            );
            for g in 0..(dim / 32) {
                let amax = want_key[g * 32..(g + 1) * 32]
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let tol = (amax / 127.0) * 1.1 + 1e-3;
                for lane in 0..32 {
                    let d = g * 32 + lane;
                    assert!(
                        (deq_key[d] - want_key[d]).abs() <= tol,
                        "int8g32 dim={dim} key[{b}][{d}]: got {}, want {}, tol {tol}",
                        deq_key[d],
                        want_key[d]
                    );
                }
            }
        }
        let got_q = floats(&q_buf.read("queries"));
        let got_scores = floats(&scores_buf.read("scores"));
        for t in 0..m {
            let blocks = (t + 1) / dims.ratio;
            let want_s = score_ref(
                &got_q[t * dims.heads * dim..(t + 1) * dims.heads * dim],
                &deq_keys,
                dims.heads,
                dim,
                blocks,
            );
            for (b, (&g, &w)) in got_scores[t * dims.cap_blocks..t * dims.cap_blocks + blocks]
                .iter()
                .zip(want_s.iter())
                .enumerate()
            {
                assert!(
                    close(g, w, 5e-5),
                    "int8g32 dim={dim} score[{t}][{b}]: got {g}, want {w}"
                );
            }
        }
    }
}

#[test]
fn qsa_index_and_score_poison_set_nan_and_status_bit() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let dims = QsaIndexDims {
        heads: 2,
        dim: 32,
        ratio: 2,
        cap_blocks: 4,
    };
    let rope = QsaIndexRope {
        rotary_dim: 16,
        theta: 10_000.0,
        eps: 1e-6,
    };
    let ld = (dims.heads + 1) * dims.dim;
    let proj_buf = Padded::new(ctx, &f32_bytes(&vec![1.0f32; ld]), 0);
    let norm_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; dims.dim]), 0);
    let q_buf = Padded::new(ctx, &f32_bytes(&vec![0.0f32; dims.heads * dims.dim]), 0);
    let ring_buf = Padded::new(ctx, &sentinel(dims.ratio * dims.dim * 4), 0);
    let keys_buf = Padded::new(ctx, &sentinel(dims.cap_blocks * dims.dim * 4), 0);
    let scores_buf = Padded::new(ctx, &sentinel(dims.cap_blocks * 4), 0);
    let status_buf = Padded::new(ctx, &i32_bytes(&[0]), 0);

    ctx.qsa_index(QsaIndexCall {
        dims,
        rows: QsaIndexRows {
            m: 1,
            ld,
            col_off: 0,
        },
        rope,
        pos0: -1,
        format: QsaIndexKeyFormat::F32,
        proj: proj_buf.all(),
        q_norm: norm_buf.all(),
        k_norm: norm_buf.all(),
        queries: q_buf.all(),
        ring: ring_buf.all(),
        keys: keys_buf.all(),
        pos: None,
        status: Some(status_buf.all()),
        inv_freq: None,
    })
    .expect("poisoned qsa_index");
    assert!(
        floats(&q_buf.read("poisoned queries"))
            .iter()
            .all(|v| v.is_nan())
    );
    assert_eq!(
        ring_buf.read("ring untouched"),
        sentinel(dims.ratio * dims.dim * 4)
    );
    assert_eq!(
        keys_buf.read("keys untouched"),
        sentinel(dims.cap_blocks * dims.dim * 4)
    );
    assert_eq!(
        read_i32s(&status_buf.read("status")),
        [QSA_INDEX_STATUS_INVALID_STEP_STATE]
    );

    let bad_pos = Padded::new(ctx, &i32_bytes(&[8]), 0);
    let status2 = Padded::new(ctx, &i32_bytes(&[0]), 0);
    ctx.qsa_score(QsaScoreCall {
        dims,
        m: 1,
        pos0: 0,
        format: QsaIndexKeyFormat::F32,
        queries: q_buf.all(),
        keys: keys_buf.all(),
        scores: scores_buf.all(),
        pos: Some(bad_pos.all()),
        status: Some(status2.all()),
    })
    .expect("poisoned qsa_score");
    assert_eq!(
        scores_buf.read("scores untouched"),
        sentinel(dims.cap_blocks * 4)
    );
    assert_eq!(
        read_i32s(&status2.read("status2")),
        [QSA_INDEX_STATUS_INVALID_STEP_STATE]
    );
}

#[test]
fn refuses_invalid_qsa_index_and_score_without_latching_terminal() {
    let rig = Rig::new();
    let ctx = &rig.ctx;
    let dims = QsaIndexDims {
        heads: 2,
        dim: 32,
        ratio: 2,
        cap_blocks: 4,
    };
    let rope = QsaIndexRope {
        rotary_dim: 16,
        theta: 10_000.0,
        eps: 1e-6,
    };
    let ld = (dims.heads + 1) * dims.dim;
    let proj = Padded::new(ctx, &f32_bytes(&vec![1.0f32; ld]), 0);
    let norm = Padded::new(ctx, &f32_bytes(&vec![0.0f32; dims.dim]), 0);
    let q = Padded::new(ctx, &f32_bytes(&vec![0.0f32; dims.heads * dims.dim]), 0);
    let ring = Padded::new(ctx, &sentinel(dims.ratio * dims.dim * 4), 0);
    let keys = Padded::new(ctx, &sentinel(dims.cap_blocks * dims.dim * 4), 0);
    let scores = Padded::new(ctx, &sentinel(dims.cap_blocks * 4), 0);

    expect_msg(
        ctx.qsa_index(QsaIndexCall {
            dims: QsaIndexDims { dim: 48, ..dims },
            rows: QsaIndexRows {
                m: 1,
                ld,
                col_off: 0,
            },
            rope,
            pos0: 0,
            format: QsaIndexKeyFormat::F32,
            proj: proj.all(),
            q_norm: norm.all(),
            k_norm: norm.all(),
            queries: q.all(),
            ring: ring.all(),
            keys: keys.all(),
            pos: None,
            status: None,
            inv_freq: None,
        }),
        "out of bounds",
    );
    expect_msg(
        ctx.qsa_index(QsaIndexCall {
            dims,
            rows: QsaIndexRows {
                m: 1,
                ld: ld - 1,
                col_off: 0,
            },
            rope,
            pos0: 0,
            format: QsaIndexKeyFormat::F32,
            proj: proj.all(),
            q_norm: norm.all(),
            k_norm: norm.all(),
            queries: q.all(),
            ring: ring.all(),
            keys: keys.all(),
            pos: None,
            status: None,
            inv_freq: None,
        }),
        "too narrow",
    );
    expect_msg(
        ctx.qsa_index(QsaIndexCall {
            dims,
            rows: QsaIndexRows {
                m: 1,
                ld,
                col_off: 0,
            },
            rope: QsaIndexRope {
                rotary_dim: 15,
                ..rope
            },
            pos0: 0,
            format: QsaIndexKeyFormat::F32,
            proj: proj.all(),
            q_norm: norm.all(),
            k_norm: norm.all(),
            queries: q.all(),
            ring: ring.all(),
            keys: keys.all(),
            pos: None,
            status: None,
            inv_freq: None,
        }),
        "rope or norm",
    );
    expect_msg(
        ctx.qsa_score(QsaScoreCall {
            dims,
            m: 1,
            pos0: 0,
            format: QsaIndexKeyFormat::F32,
            queries: q.all(),
            keys: keys.all(),
            scores: q.range(0, dims.cap_blocks * 4),
            pos: None,
            status: None,
        }),
        "overlaps",
    );
    expect_msg(check_grid([256, 1024, 32_768]), "exceeds u32::MAX");
    assert_eq!(
        scores.read("scores untouched"),
        sentinel(dims.cap_blocks * 4)
    );

    ctx.qsa_score(QsaScoreCall {
        dims,
        m: 1,
        pos0: 0,
        format: QsaIndexKeyFormat::F32,
        queries: q.all(),
        keys: keys.all(),
        scores: scores.all(),
        pos: None,
        status: None,
    })
    .expect("valid qsa_score after refusals");
}
