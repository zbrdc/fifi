//! Device parity and fail-closed tests for `sparse_block_sketch`.

use super::{
    BlockSketchAppendData, BlockSketchAppendFusedData, BlockSketchAppendShape,
    BlockSketchResetShape, BlockSketchScoreData, BlockSketchScoreShape, MAX_SCORE_SPLITS,
    score_split_partials_bytes, sketch_score_split_count,
};
use crate::family::step::block_sketch::{
    F16_QNAN, append_block_minmax_cpu, f16_to_f32, init_bounds_plane, score_blocks_minmax_cpu,
};
use crate::family::step::sparse_exec::projection_basis;
use crate::kernels::cuda::resident::sparse_sketch::{SparseSketchData, SparseSketchShape};
use crate::kernels::cuda::testkit::{self, Rng};
use crate::kernels::cuda::{CudaContext, DeviceBuffer};

fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_u16s(
    buf: &DeviceBuffer,
    stream: &crate::kernels::cuda::DeviceStream,
    n: usize,
) -> Vec<u16> {
    let mut raw = vec![0u8; n * 2];
    buf.read_at(stream, 0, &mut raw).expect("read u16s");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn read_f32s(
    buf: &DeviceBuffer,
    stream: &crate::kernels::cuda::DeviceStream,
    n: usize,
) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.read_at(stream, 0, &mut raw).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_u32(buf: &DeviceBuffer, stream: &crate::kernels::cuda::DeviceStream) -> u32 {
    let mut raw = [0u8; 4];
    buf.read_at(stream, 0, &mut raw).expect("read u32");
    u32::from_le_bytes(raw)
}

#[test]
fn sparse_block_sketch_parity_and_multi_query_score() {
    if !testkit::device_present("sparse_block_sketch parity") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    for (hq, hkv, hd, rank, bt, blocks) in [
        (16usize, 2usize, 256usize, 16usize, 16usize, 8usize),
        (8, 2, 128, 72, 16, 6),
        (4, 2, 64, 6, 8, 6),
    ] {
        let rows = bt * blocks;
        let mut rng = Rng::new(0x51a7_e001 ^ (hd as u64));
        let basis = projection_basis(hkv, hd, rank);
        let mut k = vec![0.0f32; rows * hkv * hd];
        for v in &mut k {
            *v = ((rng.next_u64() % 2001) as f32 - 1000.0) * 0.002;
        }
        // Plant one dominant needle in block 3.
        for d in 0..hd {
            k[((3 * bt + 7) * hkv) * hd + d] = 6.0 * basis[d];
        }
        let n_samples = 4usize;
        let q_stride = hq * hd + 16;
        let mut q = vec![0.0f32; n_samples * q_stride];
        for s in 0..n_samples {
            for i in 0..(hq * hd) {
                q[s * q_stride + i] = ((rng.next_u64() % 1001) as f32 - 500.0) * 0.001;
            }
        }
        // Sample 2 queries the planted needle in block 3.
        q[2 * q_stride..2 * q_stride + hd].copy_from_slice(&basis[..hd]);

        let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k");
        let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
        let q_dev = ctx.upload(&f32s_to_bytes(&q)).expect("q");
        let bounds_elems = hkv * blocks * 2 * rank;
        let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds");
        let scores_dev = ctx.allocate(hkv * blocks * 4).expect("scores");
        let pos_dev = ctx.allocate(4).expect("pos");
        let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");

        ctx.sparse_block_sketch_reset(
            &stream,
            bounds_dev.range(0, bounds_elems * 2).expect("br"),
            BlockSketchResetShape {
                n_kv_head: hkv,
                blocks,
                rank,
                blk_begin: 0,
                blk_end: blocks,
            },
        )
        .expect("reset");

        // Append all but the last 2 rows via chunk entry, and the last 2 rows via decode entry.
        let chunk_rows = rows - 2;
        let k_chunk_bytes = chunk_rows * hkv * hd * 4;
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            BlockSketchAppendShape {
                rows: chunk_rows,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells: rows,
                block_tokens: bt,
                blocks,
            },
            BlockSketchAppendData {
                k: k_dev.range(0, k_chunk_bytes).expect("kc"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
            },
            0,
        )
        .expect("append chunk");

        pos_dev
            .write_at_enqueue(&stream, 0, &(chunk_rows as i32).to_le_bytes())
            .expect("write pos");
        ctx.sparse_block_sketch_append(
            &stream,
            BlockSketchAppendShape {
                rows: 2,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells: rows,
                block_tokens: bt,
                blocks,
            },
            BlockSketchAppendData {
                k: k_dev.range(k_chunk_bytes, 2 * hkv * hd * 4).expect("kd"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
            },
            pos_dev.range(0, 4).expect("pos"),
            status_dev.range(0, 4).expect("status"),
        )
        .expect("append decode");

        let scale = 1.0 / (hd as f32).sqrt();
        ctx.sparse_block_sketch_score(
            &stream,
            BlockSketchScoreShape {
                n_samples,
                q_stride_floats: q_stride,
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                blocks,
                past_blocks: blocks,
                scale,
                q_total_rows: 0,
            },
            BlockSketchScoreData {
                q: q_dev.range(0, q.len() * 4).expect("qr"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
                block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
                status: status_dev.range(0, 4).expect("st"),
            },
        )
        .expect("score");

        assert_eq!(read_u32(&status_dev, &stream), 0);
        let got_bounds = read_u16s(&bounds_dev, &stream, bounds_elems);
        let mut ref_bounds = vec![0u16; bounds_elems];
        init_bounds_plane(&mut ref_bounds, hkv, blocks, rank);
        append_block_minmax_cpu(
            &k,
            &basis,
            &mut ref_bounds,
            0,
            rows,
            hkv,
            hd,
            rank,
            bt,
            blocks,
        );
        for i in 0..bounds_elems {
            let g = f16_to_f32(got_bounds[i]);
            let r = f16_to_f32(ref_bounds[i]);
            let mag = g.abs().max(r.abs());
            let ulp = if mag == 0.0 || !mag.is_finite() {
                2.0f32.powi(-24)
            } else {
                2.0f32.powi(mag.log2().floor().max(-14.0) as i32 - 10)
            };
            let diff = (g - r).abs();
            // Shuffle-tree vs serial f32 accumulation can cross one directed fp16 rounding boundary.
            assert!(
                diff <= ulp,
                "hd={hd} rank={rank} bound[{i}] gpu={g} ref={r} diff={diff} ulp={ulp}"
            );
        }

        let got_scores = read_f32s(&scores_dev, &stream, hkv * blocks);
        let ref_scores = score_blocks_minmax_cpu(
            &q,
            q_stride,
            &basis,
            &got_bounds,
            n_samples,
            hq,
            hkv,
            hd,
            rank,
            blocks,
            blocks,
            scale,
        )
        .expect("host score");
        for i in 0..(hkv * blocks) {
            let diff = (got_scores[i] - ref_scores[i]).abs();
            assert!(
                diff <= 1e-4,
                "hd={hd} rank={rank} score[{i}] gpu={} ref={} diff={diff}",
                got_scores[i],
                ref_scores[i]
            );
        }
        let best_blk = (0..blocks)
            .max_by(|&a, &b| got_scores[a].total_cmp(&got_scores[b]))
            .unwrap();
        assert_eq!(
            best_blk, 3,
            "planted needle block 3 must dominate: {got_scores:?}"
        );

        // Verify n_samples == 1 direct-store path parity and zeroed tail [past_blocks..blocks).
        let past_blocks = blocks - 2;
        ctx.sparse_block_sketch_score(
            &stream,
            BlockSketchScoreShape {
                n_samples: 1,
                q_stride_floats: 1,
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                blocks,
                past_blocks,
                scale,
                q_total_rows: 0,
            },
            BlockSketchScoreData {
                q: q_dev.range(0, hq * hd * 4).expect("qr1"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas1"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("b1"),
                block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc1"),
                status: status_dev.range(0, 4).expect("st1"),
            },
        )
        .expect("single-sample score");
        assert_eq!(read_u32(&status_dev, &stream), 0);
        let got_single = read_f32s(&scores_dev, &stream, hkv * blocks);
        let ref_single = score_blocks_minmax_cpu(
            &q[..hq * hd],
            hq * hd,
            &basis,
            &got_bounds,
            1,
            hq,
            hkv,
            hd,
            rank,
            blocks,
            past_blocks,
            scale,
        )
        .expect("host single score");
        for h in 0..hkv {
            for b in 0..blocks {
                let idx = h * blocks + b;
                if b >= past_blocks {
                    assert_eq!(
                        got_single[idx], 0.0,
                        "hd={hd} rank={rank} tail[{idx}]={}",
                        got_single[idx]
                    );
                } else {
                    let diff = (got_single[idx] - ref_single[idx]).abs();
                    assert!(
                        diff <= 1e-4,
                        "hd={hd} rank={rank} single[{idx}] gpu={} ref={} diff={diff}",
                        got_single[idx],
                        ref_single[idx]
                    );
                }
            }
        }
    }

    // Regression test for remainder chunk lengths: batch_len=14, n_samples=8 must sample row 13
    // via (s * 13) / 7 instead of truncating at row 7.
    let (hq, hkv, hd, rank, bt, blocks) = (4usize, 2usize, 64usize, 8usize, 4usize, 6usize);
    let rows = bt * blocks;
    let basis = projection_basis(hkv, hd, rank);
    let mut k = vec![0.0f32; rows * hkv * hd];
    for d in 0..hd {
        k[((4 * bt + 2) * hkv) * hd + d] = 8.0 * basis[d];
    }
    let q_total_rows = 14usize;
    let mut q = vec![0.0f32; q_total_rows * hq * hd];
    q[13 * hq * hd..13 * hq * hd + hd].copy_from_slice(&basis[..hd]);
    let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k rem");
    let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis rem");
    let q_dev = ctx.upload(&f32s_to_bytes(&q)).expect("q rem");
    let bounds_elems = hkv * blocks * 2 * rank;
    let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds rem");
    let scores_dev = ctx.allocate(hkv * blocks * 4).expect("scores rem");
    let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status rem");
    ctx.sparse_block_sketch_reset(
        &stream,
        bounds_dev.range(0, bounds_elems * 2).expect("br"),
        BlockSketchResetShape {
            n_kv_head: hkv,
            blocks,
            rank,
            blk_begin: 0,
            blk_end: blocks,
        },
    )
    .expect("reset rem");
    ctx.sparse_block_sketch_append_chunk(
        &stream,
        BlockSketchAppendShape {
            rows,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            cells: rows,
            block_tokens: bt,
            blocks,
        },
        BlockSketchAppendData {
            k: k_dev.range(0, k.len() * 4).expect("kr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("basr"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
        },
        0,
    )
    .expect("append rem");
    ctx.sparse_block_sketch_score(
        &stream,
        BlockSketchScoreShape {
            n_samples: 8,
            q_stride_floats: hq * hd,
            n_q_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            blocks,
            past_blocks: blocks,
            scale: 1.0 / (hd as f32).sqrt(),
            q_total_rows,
        },
        BlockSketchScoreData {
            q: q_dev.range(0, q.len() * 4).expect("qr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("basr"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
            block_scores: scores_dev.range(0, hkv * blocks * 4).expect("scr"),
            status: status_dev.range(0, 4).expect("str"),
        },
    )
    .expect("score rem");
    assert_eq!(read_u32(&status_dev, &stream), 0);
    let rem_scores = read_f32s(&scores_dev, &stream, hkv * blocks);
    let best_rem = (0..blocks)
        .max_by(|&a, &b| rem_scores[a].total_cmp(&rem_scores[b]))
        .unwrap();
    assert_eq!(
        best_rem, 4,
        "remainder tail row 13 must hit planted block 4: {rem_scores:?}"
    );
}

#[test]
fn sparse_block_sketch_refusals_and_nan_poison() {
    if !testkit::device_present("sparse_block_sketch refusals") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hq, hkv, hd, rank, bt, blocks) = (4usize, 2usize, 64usize, 8usize, 4usize, 4usize);
    let cells = bt * blocks;
    let basis = projection_basis(hkv, hd, rank);
    let mut k = vec![0.0f32; hkv * hd];
    k[0] = f32::NAN;
    let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k");
    let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
    let q_dev = ctx
        .upload(&f32s_to_bytes(&vec![0.1f32; hq * hd]))
        .expect("q");
    let bounds_elems = hkv * blocks * 2 * rank;
    let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds");
    let scores_dev = ctx.allocate(hkv * blocks * 4).expect("scores");
    let pos_dev = ctx.upload(&(cells as i32).to_le_bytes()).expect("pos");
    let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");

    ctx.sparse_block_sketch_reset(
        &stream,
        bounds_dev.range(0, bounds_elems * 2).expect("br"),
        BlockSketchResetShape {
            n_kv_head: hkv,
            blocks,
            rank,
            blk_begin: 0,
            blk_end: blocks,
        },
    )
    .expect("reset");
    // Bad device position triggers status mask 4 and writes nothing.
    ctx.sparse_block_sketch_append(
        &stream,
        BlockSketchAppendShape {
            rows: 1,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            cells,
            block_tokens: bt,
            blocks,
        },
        BlockSketchAppendData {
            k: k_dev.range(0, k.len() * 4).expect("kr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
        },
        pos_dev.range(0, 4).expect("pos"),
        status_dev.range(0, 4).expect("st"),
    )
    .expect("refused pos launch");
    assert_eq!(read_u32(&status_dev, &stream), 4);

    // Odd rank is rejected before launch.
    assert!(
        ctx.sparse_block_sketch_reset(
            &stream,
            bounds_dev.range(0, bounds_elems * 2).expect("br"),
            BlockSketchResetShape {
                n_kv_head: hkv,
                blocks,
                rank: 7,
                blk_begin: 0,
                blk_end: blocks,
            },
        )
        .is_err()
    );

    // NaN chunk write poisons block 0 and raises status mask 4 on score.
    status_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clear status");
    ctx.sparse_block_sketch_append_chunk(
        &stream,
        BlockSketchAppendShape {
            rows: 1,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            cells,
            block_tokens: bt,
            blocks,
        },
        BlockSketchAppendData {
            k: k_dev.range(0, k.len() * 4).expect("kr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
        },
        0,
    )
    .expect("nan append");
    let got_bounds = read_u16s(&bounds_dev, &stream, bounds_elems);
    assert_eq!(got_bounds[0], F16_QNAN);
    ctx.sparse_block_sketch_score(
        &stream,
        BlockSketchScoreShape {
            n_samples: 1,
            q_stride_floats: 0,
            n_q_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            blocks,
            past_blocks: 1,
            scale: 1.0,
            q_total_rows: 0,
        },
        BlockSketchScoreData {
            q: q_dev.range(0, hq * hd * 4).expect("qr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
            block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
            status: status_dev.range(0, 4).expect("st"),
        },
    )
    .expect("poisoned score launch");
    assert_eq!(read_u32(&status_dev, &stream), 4);

    // Inverted finite bounds (lo > hi) must raise status mask 4 in the vec8 fast path.
    status_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clear status inv");
    let mut inv_bounds = vec![0u16; bounds_elems];
    // Encode fp16 +1.0 (0x3c00) in lo and -1.0 (0xbc00) in hi for block 0 head 0.
    inv_bounds[0] = 0x3c00;
    inv_bounds[rank] = 0xbc00;
    let inv_bytes: Vec<u8> = inv_bounds.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inv_dev = ctx.upload(&inv_bytes).expect("inv bounds");
    ctx.sparse_block_sketch_score(
        &stream,
        BlockSketchScoreShape {
            n_samples: 1,
            q_stride_floats: 0,
            n_q_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            blocks,
            past_blocks: 1,
            scale: 1.0,
            q_total_rows: 0,
        },
        BlockSketchScoreData {
            q: q_dev.range(0, hq * hd * 4).expect("qr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            bounds: inv_dev.range(0, bounds_elems * 2).expect("ib"),
            block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
            status: status_dev.range(0, 4).expect("st"),
        },
    )
    .expect("inverted bounds score launch");
    assert_eq!(read_u32(&status_dev, &stream), 4);
}

#[test]
fn sparse_block_sketch_fused_bit_exact_and_refusals() {
    if !testkit::device_present("sparse_block_sketch fused parity") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    // Exercise fixed-k (64, 128, 256) and general (96) head_dim, unaligned pos0 across block
    // boundaries, partial tail blocks, small and large chunks (4-warp vs 8-warp), and
    // non-power-of-2 even ranks.
    for (hkv, hd, rank, bt, cells, pos0, chunk_rows, dec_rows) in [
        (
            2usize, 64usize, 16usize, 16usize, 96usize, 7usize, 43usize, 3usize,
        ),
        (2, 96, 20, 12, 84, 5, 31, 2),
        (4, 128, 72, 128, 512, 100, 290, 4),
        (2, 256, 16, 128, 512, 120, 270, 1),
    ] {
        let blocks = cells.div_ceil(bt);
        let total_rows = chunk_rows + dec_rows;
        let mut rng = Rng::new(0x0f05_ed01 ^ ((hd as u64) << 8) ^ (pos0 as u64));
        let basis = projection_basis(hkv, hd, rank);
        let mut k = vec![0.0f32; total_rows * hkv * hd];
        for v in &mut k {
            *v = ((rng.next_u64() % 4001) as f32 - 2000.0) * 0.003;
        }
        // Plant pure -0.0 and +0.0 token rows to exercise signed-zero projection tie breaking.
        for x in &mut k[..hkv * hd] {
            *x = -0.0;
        }
        for x in &mut k[hkv * hd..2 * hkv * hd] {
            *x = 0.0;
        }

        let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k");
        let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
        let sketch_elems = hkv * cells * rank;
        let bounds_elems = hkv * blocks * 2 * rank;
        let sketch_sep = ctx
            .upload(
                &vec![0xaa55u16; sketch_elems]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("sketch sep");
        let sketch_fus = ctx
            .upload(
                &vec![0xaa55u16; sketch_elems]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("sketch fus");
        let bounds_sep = ctx.allocate(bounds_elems * 2).expect("bounds sep");
        let bounds_fus = ctx.allocate(bounds_elems * 2).expect("bounds fus");
        let pos_dev = ctx.allocate(4).expect("pos");
        let status_sep = ctx.upload(&0u32.to_le_bytes()).expect("status sep");
        let status_fus = ctx.upload(&0u32.to_le_bytes()).expect("status fus");

        for bdev in [&bounds_sep, &bounds_fus] {
            ctx.sparse_block_sketch_reset(
                &stream,
                bdev.range(0, bounds_elems * 2).expect("br"),
                BlockSketchResetShape {
                    n_kv_head: hkv,
                    blocks,
                    rank,
                    blk_begin: 0,
                    blk_end: blocks,
                },
            )
            .expect("reset");
        }

        let k_chunk_bytes = chunk_rows * hkv * hd * 4;
        let append_shape_c = BlockSketchAppendShape {
            rows: chunk_rows,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            cells,
            block_tokens: bt,
            blocks,
        };
        ctx.sparse_sketch_chunk(
            &stream,
            SparseSketchShape {
                rows: chunk_rows,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells,
            },
            SparseSketchData {
                k: k_dev.range(0, k_chunk_bytes).expect("kc"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                sketch: sketch_sep.range(0, sketch_elems * 2).expect("sks"),
            },
            pos0,
        )
        .expect("sep sketch chunk");
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            append_shape_c,
            BlockSketchAppendData {
                k: k_dev.range(0, k_chunk_bytes).expect("kc"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_sep.range(0, bounds_elems * 2).expect("bs"),
            },
            pos0,
        )
        .expect("sep bounds chunk");
        ctx.sparse_block_sketch_append_chunk_fused(
            &stream,
            append_shape_c,
            BlockSketchAppendFusedData {
                k: k_dev.range(0, k_chunk_bytes).expect("kc"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                sketch: sketch_fus.range(0, sketch_elems * 2).expect("skf"),
                bounds: bounds_fus.range(0, bounds_elems * 2).expect("bf"),
            },
            pos0,
        )
        .expect("fused chunk");

        let dec_pos = (pos0 + chunk_rows) as i32;
        pos_dev
            .write_at_enqueue(&stream, 0, &dec_pos.to_le_bytes())
            .expect("write dec pos");
        let append_shape_d = BlockSketchAppendShape {
            rows: dec_rows,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            cells,
            block_tokens: bt,
            blocks,
        };
        ctx.sparse_sketch(
            &stream,
            SparseSketchShape {
                rows: dec_rows,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells,
            },
            SparseSketchData {
                k: k_dev
                    .range(k_chunk_bytes, dec_rows * hkv * hd * 4)
                    .expect("kd"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                sketch: sketch_sep.range(0, sketch_elems * 2).expect("sks"),
            },
            pos_dev.range(0, 4).expect("pos"),
            status_sep.range(0, 4).expect("sts"),
        )
        .expect("sep sketch decode");
        ctx.sparse_block_sketch_append(
            &stream,
            append_shape_d,
            BlockSketchAppendData {
                k: k_dev
                    .range(k_chunk_bytes, dec_rows * hkv * hd * 4)
                    .expect("kd"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_sep.range(0, bounds_elems * 2).expect("bs"),
            },
            pos_dev.range(0, 4).expect("pos"),
            status_sep.range(0, 4).expect("sts"),
        )
        .expect("sep bounds decode");
        ctx.sparse_block_sketch_append_fused(
            &stream,
            append_shape_d,
            BlockSketchAppendFusedData {
                k: k_dev
                    .range(k_chunk_bytes, dec_rows * hkv * hd * 4)
                    .expect("kd"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                sketch: sketch_fus.range(0, sketch_elems * 2).expect("skf"),
                bounds: bounds_fus.range(0, bounds_elems * 2).expect("bf"),
            },
            pos_dev.range(0, 4).expect("pos"),
            status_fus.range(0, 4).expect("stf"),
        )
        .expect("fused decode");

        assert_eq!(read_u32(&status_sep, &stream), 0);
        assert_eq!(read_u32(&status_fus, &stream), 0);
        assert_eq!(
            read_u16s(&sketch_fus, &stream, sketch_elems),
            read_u16s(&sketch_sep, &stream, sketch_elems),
            "fused sketch bits must match separate for hd={hd} rank={rank} pos0={pos0}"
        );
        assert_eq!(
            read_u16s(&bounds_fus, &stream, bounds_elems),
            read_u16s(&bounds_sep, &stream, bounds_elems),
            "fused bounds bits must match separate for hd={hd} rank={rank} pos0={pos0}"
        );
    }

    // Exercise status == 4 out-of-range refusal, NaN poisoning, and overlapping range rejection on
    // the fused entry points.
    let (hkv, hd, rank, bt, blocks) = (2usize, 64usize, 8usize, 4usize, 4usize);
    let cells = bt * blocks;
    let basis = projection_basis(hkv, hd, rank);
    let mut k = vec![0.0f32; hkv * hd];
    k[0] = f32::NAN;
    let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k nan");
    let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis nan");
    let sketch_elems = hkv * cells * rank;
    let bounds_elems = hkv * blocks * 2 * rank;
    let sketch_dev = ctx
        .upload(
            &vec![0xaa55u16; sketch_elems]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("sketch nan");
    let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds nan");
    let pos_dev = ctx.upload(&(cells as i32).to_le_bytes()).expect("bad pos");
    let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");
    ctx.sparse_block_sketch_reset(
        &stream,
        bounds_dev.range(0, bounds_elems * 2).expect("br"),
        BlockSketchResetShape {
            n_kv_head: hkv,
            blocks,
            rank,
            blk_begin: 0,
            blk_end: blocks,
        },
    )
    .expect("reset nan");
    let shape1 = BlockSketchAppendShape {
        rows: 1,
        n_kv_head: hkv,
        head_dim: hd,
        rank,
        cells,
        block_tokens: bt,
        blocks,
    };
    ctx.sparse_block_sketch_append_fused(
        &stream,
        shape1,
        BlockSketchAppendFusedData {
            k: k_dev.range(0, k.len() * 4).expect("kr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            sketch: sketch_dev.range(0, sketch_elems * 2).expect("sk"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
        },
        pos_dev.range(0, 4).expect("pos"),
        status_dev.range(0, 4).expect("st"),
    )
    .expect("refused fused decode");
    assert_eq!(read_u32(&status_dev, &stream), 4);
    assert_eq!(read_u16s(&bounds_dev, &stream, bounds_elems)[0], 0x7c00);
    assert_eq!(read_u16s(&sketch_dev, &stream, sketch_elems)[0], 0xaa55);

    // NaN chunk fused write propagates canonical 0x7e00 into bounds and matches sparse_sketch's
    // `__float2half_rn(NaN)` quiet-NaN bits in sketch.
    let ref_nan_sketch = ctx.allocate(sketch_elems * 2).expect("ref nan sketch");
    ctx.sparse_sketch_chunk(
        &stream,
        SparseSketchShape {
            rows: 1,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            cells,
        },
        SparseSketchData {
            k: k_dev.range(0, k.len() * 4).expect("kr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            sketch: ref_nan_sketch.range(0, sketch_elems * 2).expect("rsk"),
        },
        0,
    )
    .expect("ref nan chunk");
    ctx.sparse_block_sketch_append_chunk_fused(
        &stream,
        shape1,
        BlockSketchAppendFusedData {
            k: k_dev.range(0, k.len() * 4).expect("kr"),
            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
            sketch: sketch_dev.range(0, sketch_elems * 2).expect("sk"),
            bounds: bounds_dev.range(0, bounds_elems * 2).expect("b"),
        },
        0,
    )
    .expect("nan chunk fused");
    assert_eq!(read_u16s(&bounds_dev, &stream, bounds_elems)[0], F16_QNAN);
    let got_nan_sketch = read_u16s(&sketch_dev, &stream, sketch_elems)[0];
    let ref_nan_bits = read_u16s(&ref_nan_sketch, &stream, 1)[0];
    assert_eq!(got_nan_sketch, ref_nan_bits);
    assert!((got_nan_sketch & 0x7c00) == 0x7c00 && (got_nan_sketch & 0x03ff) != 0);

    // Overlapping sketch and bounds must be rejected before launch.
    let shared = ctx
        .allocate(sketch_elems.max(bounds_elems) * 2)
        .expect("shared");
    assert!(
        ctx.sparse_block_sketch_append_chunk_fused(
            &stream,
            shape1,
            BlockSketchAppendFusedData {
                k: k_dev.range(0, k.len() * 4).expect("kr"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                sketch: shared.range(0, sketch_elems * 2).expect("sk"),
                bounds: shared.range(0, bounds_elems * 2).expect("b"),
            },
            0,
        )
        .is_err()
    );
}

#[test]
#[ignore = "GPU timing microbench: compare separate 2-kernel vs fused 1-kernel chunk append"]
fn bench_sparse_block_sketch_fused_chunk() {
    if !testkit::device_present("bench sparse_block_sketch fused") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hkv, hd, rank, bt, cells, rows) =
        (2usize, 256usize, 16usize, 128usize, 262_144usize, 4096usize);
    let blocks = cells.div_ceil(bt);
    let basis = projection_basis(hkv, hd, rank);
    let mut rng = Rng::new(0xbe4c_f05e);
    let k: Vec<f32> = (0..(rows * hkv * hd))
        .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) * 0.002)
        .collect();
    let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k");
    let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
    let sketch_dev = ctx.allocate(hkv * cells * rank * 2).expect("sketch");
    let bounds_dev = ctx.allocate(hkv * blocks * 2 * rank * 2).expect("bounds");
    ctx.sparse_block_sketch_reset(
        &stream,
        bounds_dev
            .range(0, hkv * blocks * 2 * rank * 2)
            .expect("br"),
        BlockSketchResetShape {
            n_kv_head: hkv,
            blocks,
            rank,
            blk_begin: 0,
            blk_end: blocks,
        },
    )
    .expect("reset");
    let shape = BlockSketchAppendShape {
        rows,
        n_kv_head: hkv,
        head_dim: hd,
        rank,
        cells,
        block_tokens: bt,
        blocks,
    };
    let s_shape = SparseSketchShape {
        rows,
        n_kv_head: hkv,
        head_dim: hd,
        rank,
        cells,
    };
    for _ in 0..5 {
        ctx.sparse_sketch_chunk(
            &stream,
            s_shape,
            SparseSketchData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                sketch: sketch_dev.range(0, hkv * cells * rank * 2).expect("s"),
            },
            0,
        )
        .expect("warm s");
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            shape,
            BlockSketchAppendData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                bounds: bounds_dev
                    .range(0, hkv * blocks * 2 * rank * 2)
                    .expect("bd"),
            },
            0,
        )
        .expect("warm b");
        ctx.sparse_block_sketch_append_chunk_fused(
            &stream,
            shape,
            BlockSketchAppendFusedData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                sketch: sketch_dev.range(0, hkv * cells * rank * 2).expect("s"),
                bounds: bounds_dev
                    .range(0, hkv * blocks * 2 * rank * 2)
                    .expect("bd"),
            },
            0,
        )
        .expect("warm f");
    }
    stream.synchronize().expect("sync warm");
    let iters = 50usize;
    let t0 = std::time::Instant::now();
    for i in 0..iters {
        let p0 = (i % (cells / rows)) * rows;
        ctx.sparse_sketch_chunk(
            &stream,
            s_shape,
            SparseSketchData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                sketch: sketch_dev.range(0, hkv * cells * rank * 2).expect("s"),
            },
            p0,
        )
        .expect("sep s");
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            shape,
            BlockSketchAppendData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                bounds: bounds_dev
                    .range(0, hkv * blocks * 2 * rank * 2)
                    .expect("bd"),
            },
            p0,
        )
        .expect("sep b");
    }
    stream.synchronize().expect("sync sep");
    let sep_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t1 = std::time::Instant::now();
    for i in 0..iters {
        let p0 = (i % (cells / rows)) * rows;
        ctx.sparse_block_sketch_append_chunk_fused(
            &stream,
            shape,
            BlockSketchAppendFusedData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                sketch: sketch_dev.range(0, hkv * cells * rank * 2).expect("s"),
                bounds: bounds_dev
                    .range(0, hkv * blocks * 2 * rank * 2)
                    .expect("bd"),
            },
            p0,
        )
        .expect("fus");
    }
    stream.synchronize().expect("sync fus");
    let fus_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t2 = std::time::Instant::now();
    for i in 0..iters {
        let p0 = (i % (cells / rows)) * rows;
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            shape,
            BlockSketchAppendData {
                k: k_dev.range(0, k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                bounds: bounds_dev
                    .range(0, hkv * blocks * 2 * rank * 2)
                    .expect("bd"),
            },
            p0,
        )
        .expect("bo");
    }
    stream.synchronize().expect("sync bo");
    let bo_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "bench_sparse_block_sketch_fused_chunk(hkv={hkv},hd={hd},rank={rank},bt={bt},rows={rows}): sep={sep_us:.2}us fus={fus_us:.2}us block_only={bo_us:.2}us speedup_fus={:.4}x speedup_bo={:.4}x",
        sep_us / fus_us,
        sep_us / bo_us
    );
    // Also sweep single-block chunks (e.g., hkv=2, rows=128) where block_sketch previously under-filled SMs.
    for (s_hkv, s_rows) in [(2usize, 128usize), (8usize, 4096usize)] {
        let s_basis = projection_basis(s_hkv, hd, rank);
        let s_k: Vec<f32> = (0..(s_rows * s_hkv * hd))
            .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) * 0.002)
            .collect();
        let s_k_dev = ctx.upload(&f32s_to_bytes(&s_k)).expect("sk");
        let s_basis_dev = ctx.upload(&f32s_to_bytes(&s_basis)).expect("sb");
        let s_sketch_dev = ctx.allocate(s_hkv * cells * rank * 2).expect("ssk");
        let s_bounds_dev = ctx.allocate(s_hkv * blocks * 2 * rank * 2).expect("sbd");
        ctx.sparse_block_sketch_reset(
            &stream,
            s_bounds_dev
                .range(0, s_hkv * blocks * 2 * rank * 2)
                .expect("sbr"),
            BlockSketchResetShape {
                n_kv_head: s_hkv,
                blocks,
                rank,
                blk_begin: 0,
                blk_end: blocks,
            },
        )
        .expect("s reset");
        let sh = BlockSketchAppendShape {
            rows: s_rows,
            n_kv_head: s_hkv,
            head_dim: hd,
            rank,
            cells,
            block_tokens: bt,
            blocks,
        };
        let sk_sh = SparseSketchShape {
            rows: s_rows,
            n_kv_head: s_hkv,
            head_dim: hd,
            rank,
            cells,
        };
        for _ in 0..5 {
            ctx.sparse_block_sketch_append_chunk_fused(
                &stream,
                sh,
                BlockSketchAppendFusedData {
                    k: s_k_dev.range(0, s_k.len() * 4).expect("k"),
                    basis: s_basis_dev.range(0, s_basis.len() * 4).expect("b"),
                    sketch: s_sketch_dev.range(0, s_hkv * cells * rank * 2).expect("s"),
                    bounds: s_bounds_dev
                        .range(0, s_hkv * blocks * 2 * rank * 2)
                        .expect("bd"),
                },
                0,
            )
            .expect("warm");
        }
        stream.synchronize().expect("warm sync");
        let tb0 = std::time::Instant::now();
        for i in 0..iters {
            let p0 = (i % (cells / s_rows)) * s_rows;
            ctx.sparse_sketch_chunk(
                &stream,
                sk_sh,
                SparseSketchData {
                    k: s_k_dev.range(0, s_k.len() * 4).expect("k"),
                    basis: s_basis_dev.range(0, s_basis.len() * 4).expect("b"),
                    sketch: s_sketch_dev.range(0, s_hkv * cells * rank * 2).expect("s"),
                },
                p0,
            )
            .expect("s");
        }
        stream.synchronize().expect("s sync");
        let sk_only_us = tb0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let tb1 = std::time::Instant::now();
        for i in 0..iters {
            let p0 = (i % (cells / s_rows)) * s_rows;
            ctx.sparse_block_sketch_append_chunk_fused(
                &stream,
                sh,
                BlockSketchAppendFusedData {
                    k: s_k_dev.range(0, s_k.len() * 4).expect("k"),
                    basis: s_basis_dev.range(0, s_basis.len() * 4).expect("b"),
                    sketch: s_sketch_dev.range(0, s_hkv * cells * rank * 2).expect("s"),
                    bounds: s_bounds_dev
                        .range(0, s_hkv * blocks * 2 * rank * 2)
                        .expect("bd"),
                },
                p0,
            )
            .expect("fus");
        }
        stream.synchronize().expect("fus sync");
        let s_fus_us = tb1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let tb2 = std::time::Instant::now();
        for i in 0..iters {
            let p0 = (i % (cells / s_rows)) * s_rows;
            ctx.sparse_block_sketch_append_chunk(
                &stream,
                sh,
                BlockSketchAppendData {
                    k: s_k_dev.range(0, s_k.len() * 4).expect("k"),
                    basis: s_basis_dev.range(0, s_basis.len() * 4).expect("b"),
                    bounds: s_bounds_dev
                        .range(0, s_hkv * blocks * 2 * rank * 2)
                        .expect("bd"),
                },
                p0,
            )
            .expect("bo");
        }
        stream.synchronize().expect("bo sync");
        let s_bo_us = tb2.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "bench_sparse_block_sketch_sweep(hkv={s_hkv},hd={hd},rank={rank},bt={bt},rows={s_rows}): sketch_only={sk_only_us:.2}us fus={s_fus_us:.2}us block_only={s_bo_us:.2}us"
        );
    }
}

#[test]
#[ignore = "GPU timing microbench: sparse_block_sketch_score latency across 32K..1M contexts"]
fn bench_sparse_block_sketch_score() {
    if !testkit::device_present("bench_sparse_block_sketch_score") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hkv, gqa, hd, rank) = (2usize, 8usize, 256usize, 16usize);
    let hq = hkv * gqa;
    let max_blocks = 65_536usize;
    let basis = projection_basis(hkv, hd, rank);
    let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
    let bounds_elems = hkv * max_blocks * 2 * rank;
    let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds");
    ctx.sparse_block_sketch_reset(
        &stream,
        bounds_dev.range(0, bounds_elems * 2).expect("br"),
        BlockSketchResetShape {
            n_kv_head: hkv,
            blocks: max_blocks,
            rank,
            blk_begin: 0,
            blk_end: max_blocks,
        },
    )
    .expect("reset");
    let mut seed_k = vec![0.0f32; 16 * hkv * hd];
    for (i, v) in seed_k.iter_mut().enumerate() {
        *v = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
    }
    let seed_dev = ctx.upload(&f32s_to_bytes(&seed_k)).expect("seed_k");
    for p0 in (0..max_blocks).step_by(16) {
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            BlockSketchAppendShape {
                rows: 16,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells: max_blocks,
                block_tokens: 1,
                blocks: max_blocks,
            },
            BlockSketchAppendData {
                k: seed_dev.range(0, seed_k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
            },
            p0,
        )
        .expect("fill bounds");
    }
    let scores_dev = ctx.allocate(hkv * max_blocks * 4).expect("scores");
    let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");
    let scale = 1.0 / (rank as f32).sqrt();
    for n_samples in [1usize, 8usize] {
        let q = vec![0.05f32; n_samples * hq * hd];
        let q_dev = ctx.upload(&f32s_to_bytes(&q)).expect("q");
        for past_blocks in [2048usize, 4096, 8192, 16384, 65536] {
            let sh = BlockSketchScoreShape {
                n_samples,
                q_stride_floats: if n_samples > 1 { hq * hd } else { 0 },
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                blocks: max_blocks,
                past_blocks,
                scale,
                q_total_rows: 0,
            };
            let run_once = || {
                ctx.sparse_block_sketch_score(
                    &stream,
                    sh,
                    BlockSketchScoreData {
                        q: q_dev.range(0, q.len() * 4).expect("qr"),
                        basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                        bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
                        block_scores: scores_dev.range(0, hkv * max_blocks * 4).expect("sc"),
                        status: status_dev.range(0, 4).expect("st"),
                    },
                )
                .expect("score");
            };
            for _ in 0..10 {
                run_once();
            }
            stream.synchronize().expect("warm");
            let iters = if past_blocks >= 65536 { 100 } else { 400 };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run_once();
            }
            stream.synchronize().expect("sync");
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(read_u32(&status_dev, &stream), 0);
            println!("SKETCH_SCORE samples={n_samples} past_blocks={past_blocks} us={us:.2}");
        }
    }
}

#[test]
fn sparse_block_sketch_score_split_parity_and_refusals() {
    if !testkit::device_present("sparse_block_sketch_score_split_parity_and_refusals") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    assert_eq!(sketch_score_split_count(2, 1, 512), 1);
    assert_eq!(sketch_score_split_count(2, 1, 2048), 4);
    assert_eq!(sketch_score_split_count(2, 1, 4096), 8);
    assert_eq!(sketch_score_split_count(2, 1, 8192), 16);
    assert_eq!(sketch_score_split_count(2, 1, 65_536), 32);
    assert_eq!(sketch_score_split_count(2, 8, 65_536), 8);

    for (hq, hkv, hd, rank, bt, blocks, past_blocks, n_samples, n_splits) in [
        (
            16usize, 2usize, 256usize, 16usize, 16usize, 13usize, 13usize, 1usize, 7usize,
        ),
        (16, 2, 256, 16, 16, 13, 9, 1, 16), // includes empty splits and zeroed tail
        (16, 2, 256, 16, 16, 13, 11, 8, 4),
        (8, 2, 128, 72, 8, 17, 15, 3, 5),
        (4, 2, 64, 6, 8, 9, 9, 1, 3), // scalar fallback + skip-memset direct store
        (16, 2, 256, 16, 16, 65, 65, 1, 64), // MAX_SCORE_SPLITS boundary
    ] {
        let rows = bt * blocks;
        let mut rng = Rng::new(0x51a7_c0de ^ ((hd as u64) << 8) ^ (n_splits as u64));
        let mut k = vec![0.0f32; rows * hkv * hd];
        for v in &mut k {
            *v = ((rng.next_u64() % 2001) as f32 - 1000.0) * 0.0006;
        }
        let basis = projection_basis(hkv, hd, rank);
        let q_stride = if n_samples > 1 { hq * hd + 4 } else { 0 };
        let q_len = if n_samples > 1 {
            n_samples * q_stride
        } else {
            hq * hd
        };
        let mut q = vec![0.0f32; q_len];
        for v in &mut q {
            *v = ((rng.next_u64() % 2001) as f32 - 1000.0) * 0.0005;
        }
        let k_dev = ctx.upload(&f32s_to_bytes(&k)).expect("k");
        let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
        let q_dev = ctx.upload(&f32s_to_bytes(&q)).expect("q");
        let bounds_elems = hkv * blocks * 2 * rank;
        let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds");
        ctx.sparse_block_sketch_reset(
            &stream,
            bounds_dev.range(0, bounds_elems * 2).expect("br"),
            BlockSketchResetShape {
                n_kv_head: hkv,
                blocks,
                rank,
                blk_begin: 0,
                blk_end: blocks,
            },
        )
        .expect("reset");
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            BlockSketchAppendShape {
                rows,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells: rows,
                block_tokens: bt,
                blocks,
            },
            BlockSketchAppendData {
                k: k_dev.range(0, k.len() * 4).expect("kr"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
            },
            0,
        )
        .expect("append");
        let bounds_host = read_u16s(&bounds_dev, &stream, bounds_elems);
        let scale = 1.0 / (rank as f32).sqrt();
        let ref_scores = score_blocks_minmax_cpu(
            &q,
            if n_samples > 1 { q_stride } else { hq * hd },
            &basis,
            &bounds_host,
            n_samples,
            hq,
            hkv,
            hd,
            rank,
            blocks,
            past_blocks,
            scale,
        )
        .expect("host ref");

        // Pre-fill scores with sentinel to verify skip-memset overwrites every slot when full.
        let sentinel = vec![99.0f32; hkv * blocks];
        let scores_dev = ctx.upload(&f32s_to_bytes(&sentinel)).expect("scores");
        let partials_bytes = score_split_partials_bytes(hq, n_samples, n_splits, rank).expect("pb");
        let partials_dev = ctx.allocate(partials_bytes).expect("partials");
        let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");
        ctx.sparse_block_sketch_score_split(
            &stream,
            BlockSketchScoreShape {
                n_samples,
                q_stride_floats: q_stride,
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                blocks,
                past_blocks,
                scale,
                q_total_rows: 0,
            },
            n_splits,
            BlockSketchScoreData {
                q: q_dev.range(0, q.len() * 4).expect("qr"),
                basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
                block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
                status: status_dev.range(0, 4).expect("st"),
            },
            partials_dev.range(0, partials_bytes).expect("pt"),
        )
        .expect("split score");
        assert_eq!(read_u32(&status_dev, &stream), 0);
        let got = read_f32s(&scores_dev, &stream, hkv * blocks);
        for h in 0..hkv {
            for b in 0..blocks {
                let idx = h * blocks + b;
                if b >= past_blocks {
                    assert_eq!(got[idx], 0.0, "tail[{idx}]={}", got[idx]);
                } else {
                    let diff = (got[idx] - ref_scores[idx]).abs();
                    assert!(
                        diff <= 1e-4,
                        "hd={hd} rank={rank} ns={n_samples} sp={n_splits} [{idx}] got={} ref={} diff={diff}",
                        got[idx],
                        ref_scores[idx]
                    );
                }
            }
        }
    }

    // Inverted bounds in one split must propagate NaN through partials -> status mask 4 and refuse
    // corrupting block_scores.
    let (hq, hkv, hd, rank, blocks, n_splits) =
        (16usize, 2usize, 256usize, 16usize, 16usize, 4usize);
    let q_dev = ctx
        .upload(&f32s_to_bytes(&vec![0.1f32; hq * hd]))
        .expect("q");
    let basis_dev = ctx
        .upload(&f32s_to_bytes(&projection_basis(hkv, hd, rank)))
        .expect("basis");
    let bounds_elems = hkv * blocks * 2 * rank;
    let mut inv_bounds = vec![0u16; bounds_elems];
    // Plant lo > hi inside split 2 (block 10, head 0).
    let base = (10 * 2) * rank;
    inv_bounds[base] = 0x3c00; // +1.0
    inv_bounds[base + rank] = 0xbc00; // -1.0
    let inv_bytes: Vec<u8> = inv_bounds.iter().flat_map(|v| v.to_le_bytes()).collect();
    let inv_dev = ctx.upload(&inv_bytes).expect("inv");
    let scores_dev = ctx
        .upload(&f32s_to_bytes(&vec![-7.0f32; hkv * blocks]))
        .expect("scores");
    let part_bytes = score_split_partials_bytes(hq, 1, n_splits, rank).expect("pb");
    let part_dev = ctx.allocate(part_bytes).expect("part");
    let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");
    let sh = BlockSketchScoreShape {
        n_samples: 1,
        q_stride_floats: 0,
        n_q_head: hq,
        n_kv_head: hkv,
        head_dim: hd,
        rank,
        blocks,
        past_blocks: blocks,
        scale: 1.0,
        q_total_rows: 0,
    };
    assert!(
        ctx.sparse_block_sketch_score_split(
            &stream,
            sh,
            0,
            BlockSketchScoreData {
                q: q_dev.range(0, hq * hd * 4).expect("qr"),
                basis: basis_dev.range(0, hkv * rank * hd * 4).expect("bas"),
                bounds: inv_dev.range(0, bounds_elems * 2).expect("ib"),
                block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
                status: status_dev.range(0, 4).expect("st"),
            },
            part_dev.range(0, part_bytes).expect("pt"),
        )
        .is_err()
    );
    assert!(
        ctx.sparse_block_sketch_score_split(
            &stream,
            sh,
            MAX_SCORE_SPLITS + 1,
            BlockSketchScoreData {
                q: q_dev.range(0, hq * hd * 4).expect("qr"),
                basis: basis_dev.range(0, hkv * rank * hd * 4).expect("bas"),
                bounds: inv_dev.range(0, bounds_elems * 2).expect("ib"),
                block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
                status: status_dev.range(0, 4).expect("st"),
            },
            part_dev.range(0, part_bytes).expect("pt"),
        )
        .is_err()
    );
    let alias_dev = ctx
        .allocate(part_bytes.max(hkv * blocks * 4))
        .expect("alias");
    assert!(
        ctx.sparse_block_sketch_score_split(
            &stream,
            sh,
            n_splits,
            BlockSketchScoreData {
                q: q_dev.range(0, hq * hd * 4).expect("qr"),
                basis: basis_dev.range(0, hkv * rank * hd * 4).expect("bas"),
                bounds: inv_dev.range(0, bounds_elems * 2).expect("ib"),
                block_scores: alias_dev.range(0, hkv * blocks * 4).expect("sc"),
                status: status_dev.range(0, 4).expect("st"),
            },
            alias_dev.range(0, part_bytes).expect("pt"),
        )
        .is_err()
    );
    assert!(
        ctx.sparse_block_sketch_score_split(
            &stream,
            sh,
            n_splits,
            BlockSketchScoreData {
                q: q_dev.range(0, hq * hd * 4).expect("qr"),
                basis: basis_dev.range(0, hkv * rank * hd * 4).expect("bas"),
                bounds: inv_dev.range(0, bounds_elems * 2).expect("ib"),
                block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
                status: status_dev.range(0, 4).expect("st"),
            },
            part_dev.range(0, part_bytes - 4).expect("pt"),
        )
        .is_err()
    );
    ctx.sparse_block_sketch_score_split(
        &stream,
        sh,
        n_splits,
        BlockSketchScoreData {
            q: q_dev.range(0, hq * hd * 4).expect("qr"),
            basis: basis_dev.range(0, hkv * rank * hd * 4).expect("bas"),
            bounds: inv_dev.range(0, bounds_elems * 2).expect("ib"),
            block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
            status: status_dev.range(0, 4).expect("st"),
        },
        part_dev.range(0, part_bytes).expect("pt"),
    )
    .expect("poisoned split launch");
    assert_eq!(read_u32(&status_dev, &stream), 4);
    let poisoned_head0 = read_f32s(&scores_dev, &stream, blocks);
    assert!(
        poisoned_head0.iter().all(|&v| v == -7.0),
        "head 0 must remain untouched on pass1 failure: {poisoned_head0:?}"
    );

    // Non-finite query must propagate NAN from qz_k -> pass1_k -> pass2_k without touching scores.
    status_dev
        .write_at(&stream, 0, &0u32.to_le_bytes())
        .expect("clear status qnan");
    let mut bad_q = vec![0.1f32; hq * hd];
    bad_q[3] = f32::NAN;
    let bad_q_dev = ctx.upload(&f32s_to_bytes(&bad_q)).expect("bad_q");
    let zero_bounds_dev = ctx.upload(&vec![0u8; bounds_elems * 2]).expect("zb");
    scores_dev
        .write_at(&stream, 0, &f32s_to_bytes(&vec![-9.0f32; hkv * blocks]))
        .expect("sentinel scores");
    ctx.sparse_block_sketch_score_split(
        &stream,
        sh,
        n_splits,
        BlockSketchScoreData {
            q: bad_q_dev.range(0, hq * hd * 4).expect("bqr"),
            basis: basis_dev.range(0, hkv * rank * hd * 4).expect("bas"),
            bounds: zero_bounds_dev.range(0, bounds_elems * 2).expect("zb"),
            block_scores: scores_dev.range(0, hkv * blocks * 4).expect("sc"),
            status: status_dev.range(0, 4).expect("st"),
        },
        part_dev.range(0, part_bytes).expect("pt"),
    )
    .expect("qnan split launch");
    assert_eq!(read_u32(&status_dev, &stream), 4);
    let qnan_head0 = read_f32s(&scores_dev, &stream, blocks);
    assert!(
        qnan_head0.iter().all(|&v| v == -9.0),
        "head 0 must remain untouched on qz_k failure: {qnan_head0:?}"
    );
}

#[test]
#[ignore = "GPU timing microbench: compare single-CTA vs multi-CTA split-reduce sketch scoring"]
fn bench_sparse_block_sketch_score_split() {
    if !testkit::device_present("bench_sparse_block_sketch_score_split") {
        return;
    }
    let ctx = CudaContext::new().expect("cuda ctx");
    let stream = ctx.stream().expect("stream");
    let (hkv, gqa, hd, rank) = (2usize, 8usize, 256usize, 16usize);
    let hq = hkv * gqa;
    let max_blocks = 65_536usize;
    let basis = projection_basis(hkv, hd, rank);
    let basis_dev = ctx.upload(&f32s_to_bytes(&basis)).expect("basis");
    let bounds_elems = hkv * max_blocks * 2 * rank;
    let bounds_dev = ctx.allocate(bounds_elems * 2).expect("bounds");
    ctx.sparse_block_sketch_reset(
        &stream,
        bounds_dev.range(0, bounds_elems * 2).expect("br"),
        BlockSketchResetShape {
            n_kv_head: hkv,
            blocks: max_blocks,
            rank,
            blk_begin: 0,
            blk_end: max_blocks,
        },
    )
    .expect("reset");
    let mut seed_k = vec![0.0f32; 16 * hkv * hd];
    for (i, v) in seed_k.iter_mut().enumerate() {
        *v = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
    }
    let seed_dev = ctx.upload(&f32s_to_bytes(&seed_k)).expect("seed_k");
    for p0 in (0..max_blocks).step_by(16) {
        ctx.sparse_block_sketch_append_chunk(
            &stream,
            BlockSketchAppendShape {
                rows: 16,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                cells: max_blocks,
                block_tokens: 1,
                blocks: max_blocks,
            },
            BlockSketchAppendData {
                k: seed_dev.range(0, seed_k.len() * 4).expect("k"),
                basis: basis_dev.range(0, basis.len() * 4).expect("b"),
                bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
            },
            p0,
        )
        .expect("fill bounds");
    }
    let scores_dev = ctx.allocate(hkv * max_blocks * 4).expect("scores");
    let status_dev = ctx.upload(&0u32.to_le_bytes()).expect("status");
    let part_dev = ctx
        .allocate(score_split_partials_bytes(hq, 8, MAX_SCORE_SPLITS, rank).expect("pb"))
        .expect("partials");
    let scale = 1.0 / (rank as f32).sqrt();
    for n_samples in [1usize, 8usize] {
        let q = vec![0.05f32; n_samples * hq * hd];
        let q_dev = ctx.upload(&f32s_to_bytes(&q)).expect("q");
        for past_blocks in [2048usize, 4096, 8192, 16384, 65536] {
            let sh = BlockSketchScoreShape {
                n_samples,
                q_stride_floats: if n_samples > 1 { hq * hd } else { 0 },
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank,
                blocks: max_blocks,
                past_blocks,
                scale,
                q_total_rows: 0,
            };
            let run_base = || {
                ctx.sparse_block_sketch_score(
                    &stream,
                    sh,
                    BlockSketchScoreData {
                        q: q_dev.range(0, q.len() * 4).expect("qr"),
                        basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                        bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
                        block_scores: scores_dev.range(0, hkv * max_blocks * 4).expect("sc"),
                        status: status_dev.range(0, 4).expect("st"),
                    },
                )
                .expect("base");
            };
            for _ in 0..10 {
                run_base();
            }
            stream.synchronize().expect("warm base");
            let base_iters = if past_blocks >= 65536 { 100 } else { 200 };
            let t0 = std::time::Instant::now();
            for _ in 0..base_iters {
                run_base();
            }
            stream.synchronize().expect("sync base");
            let base_us = t0.elapsed().as_secs_f64() * 1e6 / base_iters as f64;
            let auto_sp = sketch_score_split_count(hkv, n_samples, past_blocks);
            for splits in [8usize, 16, 32, 64] {
                let part_bytes =
                    score_split_partials_bytes(hq, n_samples, splits, rank).expect("pb");
                let run_sp = || {
                    ctx.sparse_block_sketch_score_split(
                        &stream,
                        sh,
                        splits,
                        BlockSketchScoreData {
                            q: q_dev.range(0, q.len() * 4).expect("qr"),
                            basis: basis_dev.range(0, basis.len() * 4).expect("bas"),
                            bounds: bounds_dev.range(0, bounds_elems * 2).expect("bd"),
                            block_scores: scores_dev.range(0, hkv * max_blocks * 4).expect("sc"),
                            status: status_dev.range(0, 4).expect("st"),
                        },
                        part_dev.range(0, part_bytes).expect("pt"),
                    )
                    .expect("split");
                };
                for _ in 0..10 {
                    run_sp();
                }
                stream.synchronize().expect("warm sp");
                let iters = 400usize;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    run_sp();
                }
                stream.synchronize().expect("sync sp");
                let us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                assert_eq!(read_u32(&status_dev, &stream), 0);
                println!(
                    "SKETCH_SPLIT samples={n_samples} past_blocks={past_blocks} splits={splits:2} auto={auto_sp:2} base_us={base_us:.2} split_us={us:.2} speedup={:.2}x",
                    base_us / us
                );
            }
        }
    }
}
