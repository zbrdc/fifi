//! Wrapper tests of `sparse_topk` and `sparse_block_mass`. Device runs go through gpu_run.sh only.

use super::*;
use crate::kernels::cuda::CudaContext;
use crate::kernels::cuda::testkit::{self, Rng};

/// Qwen36-shaped geometry: 2 KV heads, 1024 cells, sink 16, recent 64, top_k 128.
struct Fixture {
    n_kv_head: usize,
    cells: usize,
    top_k: usize,
    sink: usize,
    recent: usize,
    n_q_head: usize,
    head_dim: usize,
    rank: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    basis: Vec<f32>,
}

fn fixture() -> Fixture {
    let (n_kv_head, cells, top_k, sink, recent) = (2usize, 1024, 128, 16, 64);
    let (n_q_head, head_dim, rank) = (16usize, 256, 32);
    let mut rng = Rng::new(0x7070_0000_7069_636b);
    let draw = |rng: &mut Rng, len: usize| -> Vec<f32> {
        (0..len).map(|_| (rng.unit() * 2.0 - 1.0) as f32).collect()
    };
    Fixture {
        n_kv_head,
        cells,
        top_k,
        sink,
        recent,
        n_q_head,
        head_dim,
        rank,
        q: draw(&mut rng, n_q_head * head_dim),
        k: draw(&mut rng, cells * n_kv_head * head_dim),
        basis: draw(&mut rng, n_kv_head * rank * head_dim),
    }
}

/// The host selection rule over the device's own scores: the top_k largest candidate bit patterns,
/// value descending then ascending index, then sinks and window. On identical inputs, the selection
/// rule is the reference `deterministic_top_k` tie rule, so equality is exact.
fn host_selection(
    scores: &[f32],
    head: usize,
    cells: usize,
    kv_len: usize,
    f: &Fixture,
) -> Vec<u32> {
    let (lo, hi) = (f.sink, kv_len - f.recent);
    let mut candidates: Vec<(usize, u32)> = (lo..hi)
        .map(|t| (t, scores[head * cells + t].to_bits()))
        .collect();
    candidates.sort_by(|&(ta, sa), &(tb, sb)| sb.cmp(&sa).then(ta.cmp(&tb)));
    let take = f.top_k.min(candidates.len());
    let mut indices: Vec<u32> = candidates[..take].iter().map(|&(t, _)| t as u32).collect();
    indices.sort_unstable();
    indices.extend(0..f.sink as u32);
    indices.extend((kv_len - f.recent) as u32..kv_len as u32);
    indices
}

#[test]
fn topk_matches_the_host_selection_exactly() {
    if !testkit::device_present("sparse_topk exact selection") {
        return;
    }
    let f = fixture();
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let kv_len = 1000usize;
    // Score with the composed pipeline, then select.
    let k = testkit::upload_f32(&ctx, &f.k[..kv_len * f.n_kv_head * f.head_dim]);
    let basis = testkit::upload_f32(&ctx, &f.basis);
    let q = testkit::upload_f32(&ctx, &f.q);
    let plane_bytes = f.n_kv_head * f.cells * f.rank * 2;
    let sketch = testkit::upload_filled(&ctx, 0xff, plane_bytes);
    let score_bytes = f.n_kv_head * f.cells * 4;
    let scores = testkit::upload_filled(&ctx, 0xff, score_bytes);
    let pos = ctx
        .upload(&((kv_len - 1) as u32).to_ne_bytes())
        .expect("pos");
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
    ctx.sparse_sketch_chunk(
        &stream,
        crate::kernels::cuda::resident::sparse_sketch::SparseSketchShape {
            rows: kv_len,
            n_kv_head: f.n_kv_head,
            head_dim: f.head_dim,
            rank: f.rank,
            cells: f.cells,
        },
        crate::kernels::cuda::resident::sparse_sketch::SparseSketchData {
            k: k.range(0, kv_len * f.n_kv_head * f.head_dim * 4).unwrap(),
            basis: basis.range(0, f.basis.len() * 4).unwrap(),
            sketch: sketch.range(0, plane_bytes).unwrap(),
        },
        0,
    )
    .expect("sketch chunk");
    ctx.sparse_score(
        &stream,
        crate::kernels::cuda::resident::sparse_score::SparseScoreShape {
            n_q_head: f.n_q_head,
            n_kv_head: f.n_kv_head,
            head_dim: f.head_dim,
            rank: f.rank,
            cells: f.cells,
            sink: f.sink,
            recent: f.recent,
            scale: 1.0 / 16.0,
        },
        crate::kernels::cuda::resident::sparse_score::SparseScoreData {
            q: q.range(0, f.q.len() * 4).unwrap(),
            basis: basis.range(0, f.basis.len() * 4).unwrap(),
            sketch: sketch.range(0, plane_bytes).unwrap(),
            scores: scores.range(0, score_bytes).unwrap(),
        },
        pos.range(0, 4).unwrap(),
        status.range(0, 4).unwrap(),
    )
    .expect("score");
    // Selection over the device's own scores: run topk, read back both outputs, and check the
    // rows against the host rule applied to the same score values.
    let row = f.top_k + f.sink + f.recent;
    let index_bytes = f.n_kv_head * row * 4;
    let indices = testkit::upload_filled(&ctx, 0xff, index_bytes);
    let counts = testkit::upload_filled(&ctx, 0xff, f.n_kv_head * 4);
    ctx.sparse_topk(
        &stream,
        SparseTopkShape {
            n_kv_head: f.n_kv_head,
            cells: f.cells,
            top_k: f.top_k,
            sink: f.sink,
            recent: f.recent,
        },
        SparseTopkData {
            scores: scores.range(0, score_bytes).unwrap(),
            indices: indices.range(0, index_bytes).unwrap(),
            counts: counts.range(0, f.n_kv_head * 4).unwrap(),
        },
        pos.range(0, 4).unwrap(),
        status.range(0, 4).unwrap(),
    )
    .expect("topk");
    stream.synchronize().expect("drain");
    assert_eq!(testkit::read_bytes(&ctx, &status, 4), 0u32.to_ne_bytes());
    let got_scores = testkit::floats(&testkit::read_bytes(&ctx, &scores, score_bytes));
    let got_indices = testkit::read_bytes(&ctx, &indices, index_bytes);
    let got_counts = testkit::read_bytes(&ctx, &counts, f.n_kv_head * 4);
    for head in 0..f.n_kv_head {
        let want = host_selection(&got_scores, head, f.cells, kv_len, &f);
        let count =
            u32::from_ne_bytes(got_counts[head * 4..head * 4 + 4].try_into().unwrap()) as usize;
        assert_eq!(count, want.len(), "head {head} count");
        for (slot, w) in want.iter().enumerate() {
            let at = (head * row + slot) * 4;
            let g = u32::from_ne_bytes(got_indices[at..at + 4].try_into().unwrap());
            assert_eq!(g, *w, "head {head} slot {slot}");
        }
    }
}

#[test]
fn tie_break_is_value_desc_then_ascending_index() {
    if !testkit::device_present("sparse_topk tie rule") {
        return;
    }
    let mut f = fixture();
    f.top_k = 5;
    f.sink = 2;
    f.recent = 3;
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    // Crafted scores over kv_len = 16 cells: a tie of 0.5 at cells 5, 3, 9 and distinct values
    // elsewhere; the rule must pick 7.0 (cell 7), 2.0 (cell 4), then the lowest-index 0.5 ties
    // (3, 5) for top_k = 5 - wait, 7.0 and 2.0 are two picks, so ties 3, 5, 9 give 9 candidates
    // ranked; top-5 = {7, 4, 3, 5, 9} ascending {3, 4, 5, 7, 9}.
    let kv_len = 16usize;
    let mut scores = vec![0.125f32; f.n_kv_head * f.cells];
    for head in 0..f.n_kv_head {
        let plane = &mut scores[head * f.cells..][..f.cells];
        plane[4] = 2.0;
        plane[7] = 7.0;
        plane[3] = 0.5;
        plane[5] = 0.5;
        plane[9] = 0.5;
    }
    let score_dev = testkit::upload_f32(&ctx, &scores);
    let row = f.top_k + f.sink + f.recent;
    let index_bytes = f.n_kv_head * row * 4;
    let indices = testkit::upload_filled(&ctx, 0xff, index_bytes);
    let counts = testkit::upload_filled(&ctx, 0xff, f.n_kv_head * 4);
    let pos = ctx
        .upload(&((kv_len - 1) as u32).to_ne_bytes())
        .expect("pos");
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
    ctx.sparse_topk(
        &stream,
        SparseTopkShape {
            n_kv_head: f.n_kv_head,
            cells: f.cells,
            top_k: f.top_k,
            sink: f.sink,
            recent: f.recent,
        },
        SparseTopkData {
            scores: score_dev.range(0, f.n_kv_head * f.cells * 4).unwrap(),
            indices: indices.range(0, index_bytes).unwrap(),
            counts: counts.range(0, f.n_kv_head * 4).unwrap(),
        },
        pos.range(0, 4).unwrap(),
        status.range(0, 4).unwrap(),
    )
    .expect("topk");
    stream.synchronize().expect("drain");
    let got = testkit::read_bytes(&ctx, &indices, index_bytes);
    for head in 0..f.n_kv_head {
        let row_at = |slot: usize| -> u32 {
            let at = (head * row + slot) * 4;
            u32::from_ne_bytes(got[at..at + 4].try_into().unwrap())
        };
        // Ascending picks, then sinks [0, 2), then window [13, 16).
        for (slot, want) in [3u32, 4, 5, 7, 9, 0, 1, 13, 14, 15].iter().enumerate() {
            assert_eq!(row_at(slot), *want, "head {head} slot {slot}");
        }
    }
}

#[test]
fn refused_launches_write_nothing_and_raise_mask_4() {
    if !testkit::device_present("sparse_topk refusals") {
        return;
    }
    let f = fixture();
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let row = f.top_k + f.sink + f.recent;
    let index_bytes = f.n_kv_head * row * 4;
    let shape = SparseTopkShape {
        n_kv_head: f.n_kv_head,
        cells: f.cells,
        top_k: f.top_k,
        sink: f.sink,
        recent: f.recent,
    };
    for (label, pos_value) in [
        ("pos above cells", f.cells as u32),
        // kv_len = 51 <= sink + recent = 80: no candidate, refused on the device.
        ("candidate-free length", 50u32),
    ] {
        let scores = testkit::upload_filled(&ctx, 0x00, f.n_kv_head * f.cells * 4);
        let indices = testkit::upload_filled(&ctx, 0xff, index_bytes);
        let counts = testkit::upload_filled(&ctx, 0xff, f.n_kv_head * 4);
        let pos = ctx.upload(&pos_value.to_ne_bytes()).expect("pos");
        let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
        ctx.sparse_topk(
            &stream,
            shape,
            SparseTopkData {
                scores: scores.range(0, f.n_kv_head * f.cells * 4).unwrap(),
                indices: indices.range(0, index_bytes).unwrap(),
                counts: counts.range(0, f.n_kv_head * 4).unwrap(),
            },
            pos.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .expect("queued; the device refuses it");
        stream.synchronize().expect("drain");
        assert_eq!(
            testkit::read_bytes(&ctx, &indices, index_bytes),
            vec![0xffu8; index_bytes],
            "{label}: a refused launch must not write an index"
        );
        assert_eq!(
            testkit::read_bytes(&ctx, &counts, f.n_kv_head * 4),
            vec![0xffu8; f.n_kv_head * 4],
            "{label}: a refused launch must not write a count"
        );
        assert_eq!(
            testkit::read_bytes(&ctx, &status, 4),
            4u32.to_ne_bytes(),
            "{label}: mask 4"
        );
    }
}

#[test]
fn wrapper_rejects_bad_calls_before_any_launch() {
    if !testkit::device_present("sparse_topk rejections") {
        return;
    }
    let f = fixture();
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let score_bytes = f.n_kv_head * f.cells * 4;
    let row = f.top_k + f.sink + f.recent;
    let index_bytes = f.n_kv_head * row * 4;
    let scores = testkit::upload_filled(&ctx, 0x00, score_bytes);
    let indices = testkit::upload_filled(&ctx, 0xff, index_bytes);
    let counts = testkit::upload_filled(&ctx, 0xff, f.n_kv_head * 4);
    let pos = ctx.upload(&999u32.to_ne_bytes()).expect("pos");
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
    let mut zero_topk = SparseTopkShape {
        n_kv_head: f.n_kv_head,
        cells: f.cells,
        top_k: f.top_k,
        sink: f.sink,
        recent: f.recent,
    };
    zero_topk.top_k = 0;
    let mut no_gap = zero_topk;
    no_gap.top_k = f.top_k;
    no_gap.sink = f.cells - f.recent;
    let cases: Vec<(&str, Result<(), EngError>)> = vec![
        (
            "top_k 0",
            ctx.sparse_topk(
                &stream,
                zero_topk,
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices.range(0, index_bytes).unwrap(),
                    counts: counts.range(0, f.n_kv_head * 4).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "no candidate gap",
            ctx.sparse_topk(
                &stream,
                no_gap,
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices.range(0, index_bytes).unwrap(),
                    counts: counts.range(0, f.n_kv_head * 4).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "short indices",
            ctx.sparse_topk(
                &stream,
                SparseTopkShape {
                    n_kv_head: f.n_kv_head,
                    cells: f.cells,
                    top_k: f.top_k,
                    sink: f.sink,
                    recent: f.recent,
                },
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices.range(0, 8).unwrap(),
                    counts: counts.range(0, f.n_kv_head * 4).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "overlap",
            ctx.sparse_topk(
                &stream,
                SparseTopkShape {
                    n_kv_head: f.n_kv_head,
                    cells: f.cells,
                    top_k: f.top_k,
                    sink: f.sink,
                    recent: f.recent,
                },
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    // The written index rows sit inside the scores buffer.
                    indices: scores.range(0, index_bytes).unwrap(),
                    counts: counts.range(0, f.n_kv_head * 4).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
    ];
    for (label, result) in cases {
        match result {
            Err(EngError::BadRequest(message)) => {
                assert!(!message.is_empty(), "{label}: expected a refusal text")
            }
            other => panic!("{label}: expected a BadRequest, got {other:?}"),
        }
    }
}

fn host_block_mass(scores: &[f32], shape: SparseBlockMassShape, kv_len: usize) -> Vec<f32> {
    let blocks = shape.block_count();
    let cand_hi_limit = kv_len - shape.recent;
    let mut expected = vec![0.0f32; shape.n_kv_head * blocks];
    for head in 0..shape.n_kv_head {
        let plane = &scores[head * shape.cells..(head + 1) * shape.cells];
        for b in 0..blocks {
            let b_start = b * shape.block_tokens;
            let b_end = b_start + shape.block_tokens;
            let lo = b_start.max(shape.sink);
            let hi = b_end.min(cand_hi_limit);
            let mut sum = 0.0f64;
            if lo < hi {
                for &v in &plane[lo..hi] {
                    if v.is_finite() && v > 0.0 {
                        sum += v as f64;
                    }
                }
            }
            expected[head * blocks + b] = sum as f32;
        }
    }
    expected
}

#[test]
fn block_mass_matches_host_reference_and_ignores_non_positive_or_non_finite() {
    if !testkit::device_present("sparse_block_mass parity") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x6d61_7373_5f74_6573);
    for &(n_kv_head, cells, block_tokens, sink, recent, kv_len) in &[
        (2usize, 1024usize, 128usize, 16usize, 64usize, 1000usize),
        (3usize, 1024usize, 77usize, 9usize, 33usize, 600usize),
        // Non-divisible cells at full length and recent=0 exercises b_end clamping at cells - 1.
        (2usize, 1001usize, 128usize, 0usize, 0usize, 1001usize),
        // Exercises grid_x saturation (512 blocks > 256 gridDim.x) and multi-iteration reuse of warp_sums.
        (2usize, 1024usize, 2usize, 16usize, 64usize, 900usize),
    ] {
        let shape = SparseBlockMassShape {
            n_kv_head,
            cells,
            block_tokens,
            sink,
            recent,
        };
        let mut host_scores = vec![0.0f32; n_kv_head * cells];
        for head in 0..n_kv_head {
            for t in 0..cells {
                let idx = head * cells + t;
                host_scores[idx] = if t < sink || t >= kv_len - recent {
                    // Large sentinel in sink/recent/trailing cells: must be excluded.
                    100.0 + (head as f32)
                } else {
                    match t % 19 {
                        0 => 0.0f32,
                        1 => -0.0f32,
                        2 => -2.5f32,
                        3 => f32::NAN,
                        4 => f32::INFINITY,
                        5 => f32::NEG_INFINITY,
                        _ => (rng.unit() * 0.5) as f32 * ((head + 1) as f32),
                    }
                };
            }
        }
        let expected = host_block_mass(&host_scores, shape, kv_len);
        let scores = testkit::upload_f32(&ctx, &host_scores);
        let block_sum_bytes = shape.block_sum_bytes();
        let block_sums = testkit::upload_filled(&ctx, 0xff, block_sum_bytes);
        let pos = ctx
            .upload(&((kv_len - 1) as u32).to_ne_bytes())
            .expect("pos");
        let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
        ctx.sparse_block_mass(
            &stream,
            shape,
            SparseBlockMassData {
                scores: scores.range(0, shape.score_bytes()).unwrap(),
                block_sums: block_sums.range(0, block_sum_bytes).unwrap(),
            },
            pos.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .expect("launch sparse_block_mass");
        stream.synchronize().expect("drain");
        assert_eq!(testkit::read_bytes(&ctx, &status, 4), 0u32.to_ne_bytes());
        let raw = testkit::read_bytes(&ctx, &block_sums, block_sum_bytes);
        let (chunks, tail) = raw.as_chunks::<4>();
        assert!(tail.is_empty());
        let got: Vec<f32> = chunks.iter().map(|&c| f32::from_ne_bytes(c)).collect();
        assert_eq!(got.len(), expected.len());
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-6 * e.abs().max(1.0),
                "bt={block_tokens} idx={idx}: got={g} expected={e}"
            );
        }
    }
}

#[test]
fn block_mass_refused_launches_write_nothing_and_raise_mask_4() {
    if !testkit::device_present("sparse_block_mass refusals") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let shape = SparseBlockMassShape {
        n_kv_head: 2,
        cells: 512,
        block_tokens: 128,
        sink: 16,
        recent: 64,
    };
    let score_bytes = shape.score_bytes();
    let block_sum_bytes = shape.block_sum_bytes();
    for (label, pos_value, init_status) in [
        ("pos above cells", shape.cells as u32, 0u32),
        (
            "candidate-free length",
            (shape.sink + shape.recent - 1) as u32,
            0u32,
        ),
        ("pos INT_MAX", i32::MAX as u32, 1u32),
        ("pos negative", (-1i32) as u32, 2u32),
    ] {
        let scores = testkit::upload_filled(&ctx, 0x00, score_bytes);
        let block_sums = testkit::upload_filled(&ctx, 0xff, block_sum_bytes);
        let pos = ctx.upload(&pos_value.to_ne_bytes()).expect("pos");
        let status = ctx.upload(&init_status.to_ne_bytes()).expect("status");
        ctx.sparse_block_mass(
            &stream,
            shape,
            SparseBlockMassData {
                scores: scores.range(0, score_bytes).unwrap(),
                block_sums: block_sums.range(0, block_sum_bytes).unwrap(),
            },
            pos.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .expect("queued; device refuses it");
        stream.synchronize().expect("drain");
        assert_eq!(
            testkit::read_bytes(&ctx, &block_sums, block_sum_bytes),
            vec![0xffu8; block_sum_bytes],
            "{label}: refused launch must not overwrite block_sums"
        );
        assert_eq!(
            testkit::read_bytes(&ctx, &status, 4),
            (init_status | 4u32).to_ne_bytes(),
            "{label}: mask 4"
        );
    }
}

#[test]
fn block_mass_wrapper_rejects_bad_calls_before_any_launch() {
    if !testkit::device_present("sparse_block_mass rejections") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let base = SparseBlockMassShape {
        n_kv_head: 2,
        cells: 512,
        block_tokens: 128,
        sink: 16,
        recent: 64,
    };
    let score_bytes = base.score_bytes();
    let block_sum_bytes = base.block_sum_bytes();
    let scores = testkit::upload_filled(&ctx, 0x00, score_bytes);
    let block_sums = testkit::upload_filled(&ctx, 0xff, block_sum_bytes);
    let pos = ctx.upload(&100u32.to_ne_bytes()).expect("pos");
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
    let mut zero_bt = base;
    zero_bt.block_tokens = 0;
    let mut over_bt = base;
    over_bt.block_tokens = base.cells + 1;
    let mut no_gap = base;
    no_gap.sink = base.cells - base.recent;
    let cases: Vec<(&str, Result<(), EngError>)> = vec![
        (
            "block_tokens 0",
            ctx.sparse_block_mass(
                &stream,
                zero_bt,
                SparseBlockMassData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    block_sums: block_sums.range(0, block_sum_bytes).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "block_tokens above cells",
            ctx.sparse_block_mass(
                &stream,
                over_bt,
                SparseBlockMassData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    block_sums: block_sums.range(0, block_sum_bytes).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "no candidate gap",
            ctx.sparse_block_mass(
                &stream,
                no_gap,
                SparseBlockMassData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    block_sums: block_sums.range(0, block_sum_bytes).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "short block_sums",
            ctx.sparse_block_mass(
                &stream,
                base,
                SparseBlockMassData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    block_sums: block_sums.range(0, 4).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
        (
            "overlap",
            ctx.sparse_block_mass(
                &stream,
                base,
                SparseBlockMassData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    block_sums: scores.range(0, block_sum_bytes).unwrap(),
                },
                pos.range(0, 4).unwrap(),
                status.range(0, 4).unwrap(),
            ),
        ),
    ];
    for (label, result) in cases {
        match result {
            Err(EngError::BadRequest(message)) => {
                assert!(!message.is_empty(), "{label}: expected a refusal text")
            }
            other => panic!("{label}: expected a BadRequest, got {other:?}"),
        }
    }
    assert!(
        ctx.ensure_usable().is_ok(),
        "rejected calls must not latch the CUDA backend"
    );
}

#[test]
fn sparse_topk_packed_matches_host_oracle_and_handles_edge_cases() {
    if !testkit::device_present("sparse_topk_packed oracle parity") {
        return;
    }
    use crate::family::step::packed_topk::deterministic_packed_block_topk;
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let n_kv_head = 2usize;
    let blocks = MAX_PACKED_BLOCKS;
    let active = 4_096usize;
    let top_k = 128usize;
    let sink = 4usize;
    let recent = 8usize;
    let row = top_k + sink + recent;

    let mut scores_host = vec![0.0f32; n_kv_head * blocks];
    let mut rng = Rng::new(0x3020_cafe_babe_0001);
    for h in 0..n_kv_head {
        let base = h * blocks;
        for b in 0..active {
            scores_host[base + b] = ((rng.unit() * 20.0) - 10.0) as f32;
        }
        // Inject ties, signed zeros, infinities, and NaN inside the candidate range.
        scores_host[base + 10] = 7.5;
        scores_host[base + 11] = 7.5;
        scores_host[base + 12] = 7.5;
        scores_host[base + 20] = -0.0;
        scores_host[base + 21] = 0.0;
        scores_host[base + 22] = f32::INFINITY;
        scores_host[base + 23] = f32::NEG_INFINITY;
        scores_host[base + 24] = f32::NAN;
        scores_host[base + 25] = 65_504.0;
    }

    let shape = SparseTopkPackedShape {
        n_kv_head,
        blocks,
        top_k,
        sink,
        recent,
    };
    let scores = testkit::upload_f32(&ctx, &scores_host);
    let indices = testkit::upload_filled(&ctx, 0xff, shape.index_bytes());
    let packed_keys = testkit::upload_filled(&ctx, 0xff, shape.index_bytes());
    let counts = testkit::upload_filled(&ctx, 0xff, shape.count_bytes());
    let active_buf = ctx.upload(&(active as i32).to_ne_bytes()).expect("active");
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");

    ctx.sparse_topk_packed(
        &stream,
        shape,
        SparseTopkPackedData {
            scores: scores.range(0, shape.score_bytes()).unwrap(),
            indices: indices.range(0, shape.index_bytes()).unwrap(),
            packed_keys: Some(packed_keys.range(0, shape.index_bytes()).unwrap()),
            counts: counts.range(0, shape.count_bytes()).unwrap(),
        },
        active_buf.range(0, 4).unwrap(),
        status.range(0, 4).unwrap(),
    )
    .expect("sparse_topk_packed launch");
    stream.synchronize().expect("sync");

    let status_word = u32::from_ne_bytes(testkit::read_bytes(&ctx, &status, 4).try_into().unwrap());
    assert_eq!(status_word, 0);
    let idx_bytes = testkit::read_bytes(&ctx, &indices, shape.index_bytes());
    let key_bytes = testkit::read_bytes(&ctx, &packed_keys, shape.index_bytes());
    let cnt_bytes = testkit::read_bytes(&ctx, &counts, shape.count_bytes());

    for h in 0..n_kv_head {
        let (want_idx, want_keys) = deterministic_packed_block_topk(
            &scores_host[h * blocks..h * blocks + active],
            top_k,
            sink,
            recent,
        )
        .unwrap();
        let got_cnt = u32::from_ne_bytes(cnt_bytes[h * 4..h * 4 + 4].try_into().unwrap());
        assert_eq!(got_cnt as usize, row);
        for i in 0..row {
            let off = (h * row + i) * 4;
            let got_i = u32::from_ne_bytes(idx_bytes[off..off + 4].try_into().unwrap());
            let got_k = u32::from_ne_bytes(key_bytes[off..off + 4].try_into().unwrap());
            assert_eq!(got_i, want_idx[i], "head {h} pos {i} index mismatch");
            assert_eq!(got_k, want_keys[i], "head {h} pos {i} key mismatch");
        }
    }

    // Verify NULL packed_keys writes identical indices.
    let indices2 = testkit::upload_filled(&ctx, 0xaa, shape.index_bytes());
    let counts2 = testkit::upload_filled(&ctx, 0xaa, shape.count_bytes());
    ctx.sparse_topk_packed(
        &stream,
        shape,
        SparseTopkPackedData {
            scores: scores.range(0, shape.score_bytes()).unwrap(),
            indices: indices2.range(0, shape.index_bytes()).unwrap(),
            packed_keys: None,
            counts: counts2.range(0, shape.count_bytes()).unwrap(),
        },
        active_buf.range(0, 4).unwrap(),
        status.range(0, 4).unwrap(),
    )
    .expect("sparse_topk_packed null keys");
    stream.synchronize().expect("sync");
    assert_eq!(
        testkit::read_bytes(&ctx, &indices2, shape.index_bytes()),
        idx_bytes
    );

    // Verify host-side fail-closed guard on blocks > 65_536 and top_k > 4_096.
    let mut bad_blocks = shape;
    bad_blocks.blocks = MAX_PACKED_BLOCKS + 1;
    let dummy_scores = testkit::upload_filled(&ctx, 0, bad_blocks.score_bytes());
    assert!(matches!(
        ctx.sparse_topk_packed(
            &stream,
            bad_blocks,
            SparseTopkPackedData {
                scores: dummy_scores.range(0, bad_blocks.score_bytes()).unwrap(),
                indices: indices2.range(0, shape.index_bytes()).unwrap(),
                packed_keys: None,
                counts: counts2.range(0, shape.count_bytes()).unwrap(),
            },
            active_buf.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        ),
        Err(EngError::BadRequest(_))
    ));
    let mut bad_topk = shape;
    bad_topk.top_k = MAX_PACKED_TOP_K + 1;
    let dummy_idx = testkit::upload_filled(&ctx, 0, bad_topk.index_bytes());
    assert!(matches!(
        ctx.sparse_topk_packed(
            &stream,
            bad_topk,
            SparseTopkPackedData {
                scores: scores.range(0, shape.score_bytes()).unwrap(),
                indices: dummy_idx.range(0, bad_topk.index_bytes()).unwrap(),
                packed_keys: None,
                counts: counts2.range(0, shape.count_bytes()).unwrap(),
            },
            active_buf.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        ),
        Err(EngError::BadRequest(_))
    ));
    assert!(ctx.ensure_usable().is_ok());

    // Verify device-side poison when active_blocks leaves no candidate.
    let tiny_active = ctx
        .upload(&((sink + recent) as i32).to_ne_bytes())
        .expect("tiny");
    let bad_status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
    ctx.sparse_topk_packed(
        &stream,
        shape,
        SparseTopkPackedData {
            scores: scores.range(0, shape.score_bytes()).unwrap(),
            indices: indices2.range(0, shape.index_bytes()).unwrap(),
            packed_keys: None,
            counts: counts2.range(0, shape.count_bytes()).unwrap(),
        },
        tiny_active.range(0, 4).unwrap(),
        bad_status.range(0, 4).unwrap(),
    )
    .expect("poison launch");
    stream.synchronize().expect("sync");
    let poisoned = u32::from_ne_bytes(
        testkit::read_bytes(&ctx, &bad_status, 4)
            .try_into()
            .unwrap(),
    );
    assert_eq!(poisoned & 4, 4);

    // Exercise extreme boundary shapes and surviving special f32 values on device:
    // (a) active == 65_536 with sink=0, recent=0, top_k=1 (block_id u16::MAX, bitonic skipped),
    // (b) active == 65_536 with top_k=4_096 (full 4,096-element bitonic sort),
    // (c) subnormal, -65_504.0, 65_520.0 (overflow to +inf), NaN, and -inf surviving into output.
    let mut edge_scores = vec![0.0f32; MAX_PACKED_BLOCKS];
    edge_scores[MAX_PACKED_BLOCKS - 1] = 123.0;
    edge_scores[0] = -65_504.0;
    edge_scores[1] = 1e-40;
    edge_scores[2] = 65_520.0;
    edge_scores[3] = f32::NAN;
    edge_scores[4] = f32::NEG_INFINITY;
    let edge_scores_dev = testkit::upload_f32(&ctx, &edge_scores);
    let full_active = ctx
        .upload(&(MAX_PACKED_BLOCKS as i32).to_ne_bytes())
        .expect("full_active");
    for edge_top_k in [1usize, MAX_PACKED_TOP_K] {
        let eshape = SparseTopkPackedShape {
            n_kv_head: 1,
            blocks: MAX_PACKED_BLOCKS,
            top_k: edge_top_k,
            sink: 0,
            recent: 0,
        };
        let eidx = testkit::upload_filled(&ctx, 0, eshape.index_bytes());
        let ekeys = testkit::upload_filled(&ctx, 0, eshape.index_bytes());
        let ecnt = testkit::upload_filled(&ctx, 0, eshape.count_bytes());
        let estatus = ctx.upload(&0u32.to_ne_bytes()).expect("estatus");
        ctx.sparse_topk_packed(
            &stream,
            eshape,
            SparseTopkPackedData {
                scores: edge_scores_dev.range(0, eshape.score_bytes()).unwrap(),
                indices: eidx.range(0, eshape.index_bytes()).unwrap(),
                packed_keys: Some(ekeys.range(0, eshape.index_bytes()).unwrap()),
                counts: ecnt.range(0, eshape.count_bytes()).unwrap(),
            },
            full_active.range(0, 4).unwrap(),
            estatus.range(0, 4).unwrap(),
        )
        .expect("edge shape launch");
        stream.synchronize().expect("edge sync");
        assert_eq!(
            u32::from_ne_bytes(testkit::read_bytes(&ctx, &estatus, 4).try_into().unwrap()),
            0
        );
        let (want_i, want_k) =
            deterministic_packed_block_topk(&edge_scores, edge_top_k, 0, 0).unwrap();
        let got_ib = testkit::read_bytes(&ctx, &eidx, eshape.index_bytes());
        let got_kb = testkit::read_bytes(&ctx, &ekeys, eshape.index_bytes());
        for i in 0..edge_top_k {
            let off = i * 4;
            assert_eq!(
                u32::from_ne_bytes(got_ib[off..off + 4].try_into().unwrap()),
                want_i[i],
                "top_k={edge_top_k} idx[{i}]"
            );
            assert_eq!(
                u32::from_ne_bytes(got_kb[off..off + 4].try_into().unwrap()),
                want_k[i],
                "top_k={edge_top_k} key[{i}]"
            );
        }
    }
    let surv_vals = [
        -65_504.0f32,
        1e-40,
        65_520.0,
        f32::NAN,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        1.5,
        f32::INFINITY,
        -1.0,
    ];
    let sshape = SparseTopkPackedShape {
        n_kv_head: 1,
        blocks: surv_vals.len(),
        top_k: surv_vals.len(),
        sink: 0,
        recent: 0,
    };
    let sscores = testkit::upload_f32(&ctx, &surv_vals);
    let sactive = ctx
        .upload(&(surv_vals.len() as i32).to_ne_bytes())
        .expect("sactive");
    let sidx = testkit::upload_filled(&ctx, 0, sshape.index_bytes());
    let skeys = testkit::upload_filled(&ctx, 0, sshape.index_bytes());
    let scnt = testkit::upload_filled(&ctx, 0, sshape.count_bytes());
    let sstatus = ctx.upload(&0u32.to_ne_bytes()).expect("sstatus");
    ctx.sparse_topk_packed(
        &stream,
        sshape,
        SparseTopkPackedData {
            scores: sscores.range(0, sshape.score_bytes()).unwrap(),
            indices: sidx.range(0, sshape.index_bytes()).unwrap(),
            packed_keys: Some(skeys.range(0, sshape.index_bytes()).unwrap()),
            counts: scnt.range(0, sshape.count_bytes()).unwrap(),
        },
        sactive.range(0, 4).unwrap(),
        sstatus.range(0, 4).unwrap(),
    )
    .expect("surviving specials launch");
    stream.synchronize().expect("surv sync");
    let (want_si, want_sk) =
        deterministic_packed_block_topk(&surv_vals, surv_vals.len(), 0, 0).unwrap();
    let got_sib = testkit::read_bytes(&ctx, &sidx, sshape.index_bytes());
    let got_skb = testkit::read_bytes(&ctx, &skeys, sshape.index_bytes());
    for i in 0..surv_vals.len() {
        let off = i * 4;
        assert_eq!(
            u32::from_ne_bytes(got_sib[off..off + 4].try_into().unwrap()),
            want_si[i]
        );
        assert_eq!(
            u32::from_ne_bytes(got_skb[off..off + 4].try_into().unwrap()),
            want_sk[i]
        );
    }
}

#[test]
#[ignore]
fn sparse_topk_standard_vs_packed_bench() {
    if !testkit::device_present("sparse_topk bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (n_kv_head, n, top_k, sink, recent) = (4usize, 8_192usize, 512usize, 4usize, 8usize);
    let mut rng = Rng::new(0x3020_b34c_0000_0002);
    let scores_host: Vec<f32> = (0..n_kv_head * n).map(|_| rng.unit() as f32).collect();
    let scores = testkit::upload_f32(&ctx, &scores_host);
    let std_shape = SparseTopkShape {
        n_kv_head,
        cells: n,
        top_k,
        sink,
        recent,
    };
    let pkg_shape = SparseTopkPackedShape {
        n_kv_head,
        blocks: n,
        top_k,
        sink,
        recent,
    };
    let indices = testkit::upload_filled(&ctx, 0, std_shape.index_bytes());
    let counts = testkit::upload_filled(&ctx, 0, std_shape.count_bytes());
    let pos = ctx.upload(&((n - 1) as i32).to_ne_bytes()).expect("pos");
    let active = ctx.upload(&(n as i32).to_ne_bytes()).expect("active");
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");

    let warmup = 20usize;
    let iters = 200usize;
    for _ in 0..warmup {
        ctx.sparse_topk(
            &stream,
            std_shape,
            SparseTopkData {
                scores: scores.range(0, std_shape.score_bytes()).unwrap(),
                indices: indices.range(0, std_shape.index_bytes()).unwrap(),
                counts: counts.range(0, std_shape.count_bytes()).unwrap(),
            },
            pos.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        ctx.sparse_topk(
            &stream,
            std_shape,
            SparseTopkData {
                scores: scores.range(0, std_shape.score_bytes()).unwrap(),
                indices: indices.range(0, std_shape.index_bytes()).unwrap(),
                counts: counts.range(0, std_shape.count_bytes()).unwrap(),
            },
            pos.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    let std_ms = t0.elapsed().as_secs_f64() * 1_000.0 / iters as f64;

    for _ in 0..warmup {
        ctx.sparse_topk_packed(
            &stream,
            pkg_shape,
            SparseTopkPackedData {
                scores: scores.range(0, pkg_shape.score_bytes()).unwrap(),
                indices: indices.range(0, pkg_shape.index_bytes()).unwrap(),
                packed_keys: None,
                counts: counts.range(0, pkg_shape.count_bytes()).unwrap(),
            },
            active.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        ctx.sparse_topk_packed(
            &stream,
            pkg_shape,
            SparseTopkPackedData {
                scores: scores.range(0, pkg_shape.score_bytes()).unwrap(),
                indices: indices.range(0, pkg_shape.index_bytes()).unwrap(),
                packed_keys: None,
                counts: counts.range(0, pkg_shape.count_bytes()).unwrap(),
            },
            active.range(0, 4).unwrap(),
            status.range(0, 4).unwrap(),
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    let pkg_ms = t1.elapsed().as_secs_f64() * 1_000.0 / iters as f64;
    eprintln!(
        "sparse_topk_bench n_kv={n_kv_head} n={n} top_k={top_k}: standard={std_ms:.4} ms packed={pkg_ms:.4} ms ratio={:.3}x",
        std_ms / pkg_ms.max(1e-9)
    );
}
