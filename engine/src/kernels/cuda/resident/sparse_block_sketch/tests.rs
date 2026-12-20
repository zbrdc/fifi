//! Device parity and fail-closed tests for `sparse_block_sketch`.

use super::{
    BlockSketchAppendData, BlockSketchAppendShape, BlockSketchResetShape, BlockSketchScoreData,
    BlockSketchScoreShape,
};
use crate::family::step::block_sketch::{
    F16_QNAN, append_block_minmax_cpu, f16_to_f32, init_bounds_plane, score_blocks_minmax_cpu,
};
use crate::family::step::sparse_exec::projection_basis;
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
}
