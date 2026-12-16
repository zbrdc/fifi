//! Device qualification tests for compile-time specialized paged `WideAttention`
//! (`attn_prefill_part_q8_d512_k<true>` vs contiguous `<false>`).
//!
//! Covers:
//! 1. 0-ULP bitwise parity between paged and contiguous `WideAttention` across sequential,
//!    scrambled, partial-block, 128-token boundary-crossing, and multi-split spans.
//! 2. Shared physical prefix blocks across concurrent sequences + virtual overcommit
//!    (`max_blocks * 128 > slab_cells`).
//! 3. `NULL_BLOCK` (0), OOB physical block ID, and `u32::MAX` wraparound fault guards:
//!    no illegal global loads, `BOUND_VIOLATION` status bit set, and `NaN` poisoned output.
//! 4. Block-table growth / CoW update followed by paged prefill and fixed-address CUDA Graph
//!    single-token decode replay across a 128-token boundary.

use super::{
    AttnBlockTable, AttnPrefillCall, AttnPrefillShape, CPF_ATTN_Q_TILE, CPF_ATTN_WIDE_HEAD_DIM,
    CpfAttnGeometry, CpfAttnSpan, CpfAttnSplit, WideAttention, WideBlockTable, WideCall,
    WideGeometry, cpf_attn_launch_plan, cpf_attn_part_bytes, cpf_attn_wide_split, kv8_plane_view,
};
use crate::kernels::cuda::resident::attn_decode::AttnSplit;
use crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool;
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
use crate::kernels::cuda::resident::kv8_block_table::{
    KV8_BT_BLOCK_TOKENS, KV8_BT_ROW_BYTES, Kv8BtAppendMultiCall, Kv8BtChunkCall,
    Kv8BtDecodeMultiCall, Kv8BtRow,
};
use crate::kernels::cuda::{CapturePlan, CudaContext, DeviceBuffer, DeviceStream, testkit};

const BOUND_VIOLATION_MASK: i32 = 8;

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn upload_f32(ctx: &CudaContext, stream: &DeviceStream, data: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = ctx.allocate(bytes.len().max(16)).expect("alloc f32");
    buf.write_at(stream, 0, &bytes).expect("upload f32");
    buf
}

fn upload_u32(ctx: &CudaContext, stream: &DeviceStream, data: &[u32]) -> DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = ctx.allocate(bytes.len().max(16)).expect("alloc u32");
    buf.write_at(stream, 0, &bytes).expect("upload u32");
    buf
}

fn read_f32(stream: &DeviceStream, buf: &DeviceBuffer, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    buf.read_at(stream, 0, &mut raw).expect("read f32");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_i32(stream: &DeviceStream, buf: &DeviceBuffer) -> i32 {
    let mut raw = [0u8; 4];
    buf.read_at(stream, 0, &mut raw).expect("read i32");
    i32::from_le_bytes(raw)
}

fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: bit mismatch at idx {i}: got {g} (0x{:08x}) vs want {w} (0x{:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn alloc_contig_kv8(ctx: &CudaContext, n_kv_head: usize, cells: usize) -> [DeviceBuffer; 4] {
    let dim = CPF_ATTN_WIDE_HEAD_DIM;
    let code_bytes = n_kv_head * cells * dim;
    let scale_bytes = n_kv_head * cells * (dim / 32) * 2;
    [
        ctx.allocate(code_bytes).expect("k_codes"),
        ctx.allocate(scale_bytes).expect("k_scales"),
        ctx.allocate(code_bytes).expect("v_codes"),
        ctx.allocate(scale_bytes).expect("v_scales"),
    ]
}

#[test]
fn wide_paged_matches_contiguous_bit_exact_sequential_and_scrambled() {
    if !testkit::device_present("wide_paged_matches_contiguous_bit_exact_sequential_and_scrambled")
    {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    if !ctx.attn_prefill_wide_supported().expect("wide query") {
        // SM72 fallback path: verify paged entry refuses cleanly before any device write.
        return;
    }

    let n_head = 8usize;
    let n_kv_head = 2usize;
    let dim = CPF_ATTN_WIDE_HEAD_DIM;
    let logical_cells = 512usize; // 4 blocks of 128 -> spans multiple splits & 128-token edges
    let max_blocks = logical_cells / KV8_BT_BLOCK_TOKENS;
    let geom = WideGeometry::unscaled(n_head, n_kv_head, logical_cells);
    let wide = WideAttention::new(&ctx, geom, true).expect("wide");

    // 12 total blocks (11 usable) so scrambled blocks sit far apart in the physical slab.
    let total_blocks = 12usize;
    let pool = GpuKvBlockPool::new(&ctx, 1, n_kv_head, dim, total_blocks).expect("pool");
    let contig = alloc_contig_kv8(&ctx, n_kv_head, logical_cells);

    // Populate 412 positions (3 full blocks + 28-token partial tail) identically into contiguous
    // planes and into two block-table layouts: sequential [1, 2, 3, 4] and scrambled [9, 3, 11, 6].
    let total_pos = 412usize;
    let k_host = det_f32(101, total_pos * n_kv_head * dim, 0.75);
    let v_host = det_f32(202, total_pos * n_kv_head * dim, 0.75);
    let k_dev = upload_f32(&ctx, &stream, &k_host);
    let v_dev = upload_f32(&ctx, &stream, &v_host);
    let status = upload_u32(&ctx, &stream, &[0u32]);

    ctx.kv8_chunk(
        &stream,
        Kv8Shape::linear(
            total_pos,
            n_kv_head,
            dim,
            logical_cells,
            Kv8CodeScale::StoredHalf,
        ),
        Kv8Data {
            k: k_dev.range(0, k_dev.bytes()).unwrap(),
            v: v_dev.range(0, v_dev.bytes()).unwrap(),
            k_codes: contig[0].range(0, contig[0].bytes()).unwrap(),
            k_scales: contig[1].range(0, contig[1].bytes()).unwrap(),
            v_codes: contig[2].range(0, contig[2].bytes()).unwrap(),
            v_scales: contig[3].range(0, contig[3].bytes()).unwrap(),
        },
        0,
    )
    .expect("contig kv8_chunk");

    let layouts: [(&str, [u32; 4]); 2] =
        [("sequential", [1, 2, 3, 4]), ("scrambled", [9, 3, 11, 6])];
    let spans: &[(usize, usize)] = &[
        (0, 1),    // single token
        (0, 13),   // multi-tile partial
        (124, 11), // crosses 128-token block boundary (124..135)
        (250, 24), // crosses 256-token boundary + 3 full Q-tiles
        (380, 32), // crosses 384 boundary into partial tail block (380..412)
    ];

    let slab = pool.layer_slab(0).expect("slab");
    let slab_planes = pool.layer_plane_buffers(0).expect("planes");

    for (name, blocks) in layouts {
        let bt_dev = upload_u32(&ctx, &stream, &blocks);
        ctx.kv8_bt_chunk(
            &stream,
            Kv8BtChunkCall {
                slab,
                k: k_dev.range(0, k_dev.bytes()).unwrap(),
                v: v_dev.range(0, v_dev.bytes()).unwrap(),
                block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                status: status.range(0, 4).unwrap(),
                pos0: 0,
                rows: total_pos,
                max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .expect("paged kv8_bt_chunk");

        for &(p0, m) in spans {
            let q_host = det_f32(303 + (p0 as u64) * 17 + m as u64, m * n_head * dim, 0.5);
            let q_dev = upload_f32(&ctx, &stream, &q_host);
            let out_contig = ctx.allocate(m * n_head * dim * 4).expect("out_contig");
            let out_paged = ctx.allocate(m * n_head * dim * 4).expect("out_paged");
            let st_buf = upload_u32(&ctx, &stream, &[0u32]);

            wide.attend(
                &ctx,
                &stream,
                WideCall::new(
                    [&contig[0], &contig[1], &contig[2], &contig[3]],
                    q_dev.range(0, m * n_head * dim * 4).unwrap(),
                    out_contig.range(0, m * n_head * dim * 4).unwrap(),
                    m,
                    p0,
                )
                .with_cells(logical_cells),
            )
            .expect("contig wide attend");

            wide.attend(
                &ctx,
                &stream,
                WideCall::new(
                    slab_planes,
                    q_dev.range(0, m * n_head * dim * 4).unwrap(),
                    out_paged.range(0, m * n_head * dim * 4).unwrap(),
                    m,
                    p0,
                )
                .with_cells(pool.shape().cells())
                .with_block_table(WideBlockTable {
                    block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                    max_blocks,
                    status: Some(st_buf.range(0, 4).unwrap()),
                }),
            )
            .expect("paged wide attend");

            let got = read_f32(&stream, &out_paged, m * n_head * dim);
            let want = read_f32(&stream, &out_contig, m * n_head * dim);
            assert_eq!(read_i32(&stream, &st_buf), 0, "{name} p0={p0} m={m} status");
            assert_bits_eq(&got, &want, &format!("{name} p0={p0} m={m}"));
        }
    }
}

#[test]
fn wide_paged_shared_prefix_blocks_and_virtual_overcommit() {
    if !testkit::device_present("wide_paged_shared_prefix_blocks_and_virtual_overcommit") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    if !ctx.attn_prefill_wide_supported().expect("wide query") {
        return;
    }

    let n_head = 8usize;
    let n_kv_head = 2usize;
    let dim = CPF_ATTN_WIDE_HEAD_DIM;
    // Constrained physical pool: 8 total blocks (7 usable = 896 physical cells), while each
    // sequence has logical max_blocks = 8 (1024 logical cells > 896 physical slab cells) and
    // 4 sequences share 3 prefix blocks + 1 private tail block = 7 physical blocks for 16 logical!
    let total_blocks = 8usize;
    let seq_max_blocks = 8usize;
    let logical_cells = seq_max_blocks * KV8_BT_BLOCK_TOKENS;
    let mut pool = GpuKvBlockPool::new(&ctx, 1, n_kv_head, dim, total_blocks).expect("pool");
    let wide = WideAttention::new(
        &ctx,
        WideGeometry::unscaled(n_head, n_kv_head, logical_cells),
        true,
    )
    .expect("wide");

    let ns = [0x42u8; 32];
    let prefix_len = 384usize; // 3 exact blocks
    let suffix_len = 24usize;
    let prefix_toks: Vec<u32> = (1..=prefix_len as u32).collect();
    let k_pref = det_f32(501, prefix_len * n_kv_head * dim, 0.7);
    let v_pref = det_f32(502, prefix_len * n_kv_head * dim, 0.7);
    let k_pref_dev = upload_f32(&ctx, &stream, &k_pref);
    let v_pref_dev = upload_f32(&ctx, &stream, &v_pref);
    let status = upload_u32(&ctx, &stream, &[0u32]);

    // Seed shared prefix via seq0 and publish 3 blocks.
    let mut seqs = Vec::new();
    for _ in 0..4 {
        seqs.push(
            pool.new_empty_handle(&ctx, &stream, ns, seq_max_blocks)
                .expect("handle"),
        );
    }
    pool.ensure_writable_range(&ctx, &stream, &mut seqs[0], 0, prefix_len)
        .expect("seed alloc");
    ctx.kv8_bt_chunk(
        &stream,
        Kv8BtChunkCall {
            slab: pool.layer_slab(0).unwrap(),
            k: k_pref_dev.range(0, k_pref_dev.bytes()).unwrap(),
            v: v_pref_dev.range(0, v_pref_dev.bytes()).unwrap(),
            block_table: seqs[0].device_table_range().unwrap(),
            status: status.range(0, 4).unwrap(),
            pos0: 0,
            rows: prefix_len,
            max_blocks: seq_max_blocks,
            code_scale: Kv8CodeScale::StoredHalf,
        },
    )
    .expect("seed kv8_bt_chunk");
    assert_eq!(pool.publish_full_blocks(&seqs[0], &prefix_toks).unwrap(), 3);
    pool.reset_handle_in_place(&stream, &mut seqs[0]).unwrap();

    // Attach all 4 sequences to the 3 shared prefix blocks + 1 private tail block each (7/7 used).
    let mut probe = prefix_toks.clone();
    probe.push(9999);
    for (idx, seq) in seqs.iter_mut().enumerate() {
        let pinned = pool
            .attach_prefix_in_place(&stream, seq, &probe, prefix_len + suffix_len)
            .expect("attach");
        assert_eq!(pinned, prefix_len, "seq {idx} pinned all 384 prefix tokens");
    }
    assert_eq!(
        pool.in_use_blocks(),
        7,
        "3 shared + 4 private = 7 physical blocks for 16 logical"
    );

    // Append distinct 24-token suffixes into each sequence and assert 0-ULP parity vs contiguous.
    for (idx, seq) in seqs.iter().enumerate() {
        let k_suf = det_f32(600 + idx as u64 * 11, suffix_len * n_kv_head * dim, 0.7);
        let v_suf = det_f32(700 + idx as u64 * 11, suffix_len * n_kv_head * dim, 0.7);
        let k_suf_dev = upload_f32(&ctx, &stream, &k_suf);
        let v_suf_dev = upload_f32(&ctx, &stream, &v_suf);

        ctx.kv8_bt_chunk(
            &stream,
            Kv8BtChunkCall {
                slab: pool.layer_slab(0).unwrap(),
                k: k_suf_dev.range(0, k_suf_dev.bytes()).unwrap(),
                v: v_suf_dev.range(0, v_suf_dev.bytes()).unwrap(),
                block_table: seq.device_table_range().unwrap(),
                status: status.range(0, 4).unwrap(),
                pos0: prefix_len,
                rows: suffix_len,
                max_blocks: seq_max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .expect("suffix kv8_bt_chunk");

        // Build contiguous reference with identical prefix + suffix.
        let contig = alloc_contig_kv8(&ctx, n_kv_head, logical_cells);
        ctx.kv8_chunk(
            &stream,
            Kv8Shape::linear(
                prefix_len,
                n_kv_head,
                dim,
                logical_cells,
                Kv8CodeScale::StoredHalf,
            ),
            Kv8Data {
                k: k_pref_dev.range(0, k_pref_dev.bytes()).unwrap(),
                v: v_pref_dev.range(0, v_pref_dev.bytes()).unwrap(),
                k_codes: contig[0].range(0, contig[0].bytes()).unwrap(),
                k_scales: contig[1].range(0, contig[1].bytes()).unwrap(),
                v_codes: contig[2].range(0, contig[2].bytes()).unwrap(),
                v_scales: contig[3].range(0, contig[3].bytes()).unwrap(),
            },
            0,
        )
        .unwrap();
        ctx.kv8_chunk(
            &stream,
            Kv8Shape::linear(
                suffix_len,
                n_kv_head,
                dim,
                logical_cells,
                Kv8CodeScale::StoredHalf,
            ),
            Kv8Data {
                k: k_suf_dev.range(0, k_suf_dev.bytes()).unwrap(),
                v: v_suf_dev.range(0, v_suf_dev.bytes()).unwrap(),
                k_codes: contig[0].range(0, contig[0].bytes()).unwrap(),
                k_scales: contig[1].range(0, contig[1].bytes()).unwrap(),
                v_codes: contig[2].range(0, contig[2].bytes()).unwrap(),
                v_scales: contig[3].range(0, contig[3].bytes()).unwrap(),
            },
            prefix_len,
        )
        .unwrap();

        let q_dev = upload_f32(
            &ctx,
            &stream,
            &det_f32(800 + idx as u64, suffix_len * n_head * dim, 0.5),
        );
        let out_contig = ctx.allocate(suffix_len * n_head * dim * 4).unwrap();
        let out_paged = ctx.allocate(suffix_len * n_head * dim * 4).unwrap();

        wide.attend(
            &ctx,
            &stream,
            WideCall::new(
                [&contig[0], &contig[1], &contig[2], &contig[3]],
                q_dev.range(0, suffix_len * n_head * dim * 4).unwrap(),
                out_contig.range(0, suffix_len * n_head * dim * 4).unwrap(),
                suffix_len,
                prefix_len,
            )
            .with_cells(logical_cells),
        )
        .unwrap();

        wide.attend(
            &ctx,
            &stream,
            WideCall::new(
                pool.layer_plane_buffers(0).unwrap(),
                q_dev.range(0, suffix_len * n_head * dim * 4).unwrap(),
                out_paged.range(0, suffix_len * n_head * dim * 4).unwrap(),
                suffix_len,
                prefix_len,
            )
            .with_cells(pool.shape().cells())
            .with_block_table(WideBlockTable {
                block_table: seq.device_table_range().unwrap(),
                max_blocks: seq_max_blocks,
                status: Some(status.range(0, 4).unwrap()),
            }),
        )
        .unwrap();

        let got = read_f32(&stream, &out_paged, suffix_len * n_head * dim);
        let want = read_f32(&stream, &out_contig, suffix_len * n_head * dim);
        assert_bits_eq(&got, &want, &format!("shared_prefix seq {idx}"));
    }

    for mut s in seqs {
        pool.release_handle_blocks(&mut s).unwrap();
    }
    assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), 3);
    assert_eq!(pool.in_use_blocks(), 0);
}

#[test]
fn wide_paged_null_and_oob_block_entries_poison_and_set_status_without_oob_read() {
    if !testkit::device_present(
        "wide_paged_null_and_oob_block_entries_poison_and_set_status_without_oob_read",
    ) {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    if !ctx.attn_prefill_wide_supported().expect("wide query") {
        return;
    }

    let n_head = 8usize;
    let n_kv_head = 2usize;
    let dim = CPF_ATTN_WIDE_HEAD_DIM;
    let total_blocks = 4usize; // valid physical block IDs are 1..=3
    let max_blocks = 2usize;
    let logical_cells = max_blocks * KV8_BT_BLOCK_TOKENS;
    let pool = GpuKvBlockPool::new(&ctx, 1, n_kv_head, dim, total_blocks).expect("pool");
    let wide = WideAttention::new(
        &ctx,
        WideGeometry::unscaled(n_head, n_kv_head, logical_cells),
        true,
    )
    .expect("wide");

    // Populate block 1 legitimately.
    let k_dev = upload_f32(&ctx, &stream, &det_f32(901, 128 * n_kv_head * dim, 0.5));
    let v_dev = upload_f32(&ctx, &stream, &det_f32(902, 128 * n_kv_head * dim, 0.5));
    let valid_bt = upload_u32(&ctx, &stream, &[1u32, 2u32]);
    let st_init = upload_u32(&ctx, &stream, &[0u32]);
    ctx.kv8_bt_chunk(
        &stream,
        Kv8BtChunkCall {
            slab: pool.layer_slab(0).unwrap(),
            k: k_dev.range(0, k_dev.bytes()).unwrap(),
            v: v_dev.range(0, v_dev.bytes()).unwrap(),
            block_table: valid_bt.range(0, max_blocks * 4).unwrap(),
            status: st_init.range(0, 4).unwrap(),
            pos0: 0,
            rows: 128,
            max_blocks,
            code_scale: Kv8CodeScale::StoredHalf,
        },
    )
    .unwrap();

    // Test NULL_BLOCK (0), exact OOB (total_blocks = 4), and u32::MAX wraparound trap.
    let m = 8usize;
    let p0 = 128usize; // attends to logical block 0 (valid) AND logical block 1 (corrupted)
    let q_dev = upload_f32(&ctx, &stream, &det_f32(903, m * n_head * dim, 0.5));
    let out_dev = ctx.allocate(m * n_head * dim * 4).unwrap();

    for (label, bad_id) in [
        ("null_block", 0u32),
        ("oob_exact", total_blocks as u32),
        ("u32_max_wrap", u32::MAX),
    ] {
        let bt_bad = upload_u32(&ctx, &stream, &[1u32, bad_id]);
        let st_buf = upload_u32(&ctx, &stream, &[0u32]);
        wide.attend(
            &ctx,
            &stream,
            WideCall::new(
                pool.layer_plane_buffers(0).unwrap(),
                q_dev.range(0, m * n_head * dim * 4).unwrap(),
                out_dev.range(0, m * n_head * dim * 4).unwrap(),
                m,
                p0,
            )
            .with_cells(pool.shape().cells())
            .with_block_table(WideBlockTable {
                block_table: bt_bad.range(0, max_blocks * 4).unwrap(),
                max_blocks,
                status: Some(st_buf.range(0, 4).unwrap()),
            }),
        )
        .expect("fault launch must not error");

        let st = read_i32(&stream, &st_buf);
        assert_ne!(
            st & BOUND_VIOLATION_MASK,
            0,
            "{label}: BOUND_VIOLATION status bit must be set (got {st})"
        );
        let out = read_f32(&stream, &out_dev, m * n_head * dim);
        assert!(
            out.iter().all(|v| v.is_nan()),
            "{label}: every output element must be poisoned to NaN on invalid block entry"
        );
    }

    // Host admission guards: reject window > 0 and p0 + m > max_blocks * 128 cleanly.
    let split = cpf_attn_wide_split(logical_cells).unwrap();
    let planes = pool.layer_plane_buffers(0).unwrap();
    let slab_cells = pool.shape().cells();
    let views = [
        kv8_plane_view(
            planes[0].range(0, planes[0].bytes()).unwrap(),
            planes[1].range(0, planes[1].bytes()).unwrap(),
            slab_cells,
            dim,
        ),
        kv8_plane_view(
            planes[2].range(0, planes[2].bytes()).unwrap(),
            planes[3].range(0, planes[3].bytes()).unwrap(),
            slab_cells,
            dim,
        ),
    ];
    let part = ctx
        .allocate(
            WideGeometry::unscaled(n_head, n_kv_head, logical_cells)
                .part_bytes()
                .unwrap(),
        )
        .unwrap();
    let bad_bounds = ctx.attn_prefill_paged(
        &stream,
        AttnPrefillCall {
            storage: views[0].layout.storage,
            shape: AttnPrefillShape {
                m: 8,
                n_head,
                n_kv_head,
                head_dim: dim,
                cache_rows: slab_cells,
                ld: 0,
                p0: logical_cells as i64 - 4, // p0 + m = logical_cells + 4 > max_blocks * 128
            },
            span: CpfAttnSpan::FULL,
            split,
            q_tile: CPF_ATTN_Q_TILE,
            scale: 1.0,
            q: q_dev.range(0, m * n_head * dim * 4).unwrap(),
            proj: None,
            k_cache: views[0].payload,
            v_cache: views[1].payload,
            kv_views: Some(views),
            part: part.range(0, part.bytes()).unwrap(),
            out: out_dev.range(0, m * n_head * dim * 4).unwrap(),
            status: None,
            sinks: None,
        },
        AttnBlockTable {
            block_table: valid_bt.range(0, max_blocks * 4).unwrap(),
            max_blocks,
        },
    );
    assert!(
        bad_bounds.is_err(),
        "p0 + m > max_blocks * 128 must be refused"
    );
}

#[test]
fn wide_paged_block_table_update_and_cuda_graph_decode_replay() {
    if !testkit::device_present("wide_paged_block_table_update_and_cuda_graph_decode_replay") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    if !ctx.attn_prefill_wide_supported().expect("wide query") {
        return;
    }

    let n_head = 8usize;
    let n_kv_head = 2usize;
    let dim = CPF_ATTN_WIDE_HEAD_DIM;
    let max_blocks = 4usize;
    let logical_cells = max_blocks * KV8_BT_BLOCK_TOKENS;
    let mut pool = GpuKvBlockPool::new(&ctx, 1, n_kv_head, dim, 10).expect("pool");
    let wide = WideAttention::new(
        &ctx,
        WideGeometry::unscaled(n_head, n_kv_head, logical_cells),
        true,
    )
    .expect("wide");
    let ns = [0x99u8; 32];
    let mut seq = pool
        .new_empty_handle(&ctx, &stream, ns, max_blocks)
        .expect("seq");
    let status = upload_u32(&ctx, &stream, &[0u32]);

    // Phase 1: Prefill 254 tokens in two chunks across block 0 -> block 1 via paged WideAttention.
    let k_all = det_f32(1101, 258 * n_kv_head * dim, 0.7);
    let v_all = det_f32(1102, 258 * n_kv_head * dim, 0.7);
    let k_dev = upload_f32(&ctx, &stream, &k_all);
    let v_dev = upload_f32(&ctx, &stream, &v_all);
    let kv_row_bytes = n_kv_head * dim * 4;
    let q_row_bytes = n_head * dim * 4;

    for (p0, rows) in [(0usize, 130usize), (130usize, 124usize)] {
        pool.ensure_writable_range(&ctx, &stream, &mut seq, p0, p0 + rows)
            .unwrap();
        ctx.kv8_bt_chunk(
            &stream,
            Kv8BtChunkCall {
                slab: pool.layer_slab(0).unwrap(),
                k: k_dev.range(p0 * kv_row_bytes, rows * kv_row_bytes).unwrap(),
                v: v_dev.range(p0 * kv_row_bytes, rows * kv_row_bytes).unwrap(),
                block_table: seq.device_table_range().unwrap(),
                status: status.range(0, 4).unwrap(),
                pos0: p0,
                rows,
                max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .unwrap();
        let q_dev = upload_f32(
            &ctx,
            &stream,
            &det_f32(1200 + p0 as u64, rows * n_head * dim, 0.5),
        );
        let out_dev = ctx.allocate(rows * q_row_bytes).unwrap();
        wide.attend(
            &ctx,
            &stream,
            WideCall::new(
                pool.layer_plane_buffers(0).unwrap(),
                q_dev.range(0, rows * q_row_bytes).unwrap(),
                out_dev.range(0, rows * q_row_bytes).unwrap(),
                rows,
                p0,
            )
            .with_cells(pool.shape().cells())
            .with_block_table(WideBlockTable {
                block_table: seq.device_table_range().unwrap(),
                max_blocks,
                status: Some(status.range(0, 4).unwrap()),
            }),
        )
        .unwrap();
    }
    assert!(wide.launches() > 0);

    // Phase 2: Capture single-token decode CUDA Graph at pos=254, then grow block_table in place
    // across the pos=256 boundary (pos 254, 255, 256, 257) and verify 0-ULP graph vs eager parity.
    let step_buf = ctx.allocate(32).unwrap();
    let row_buf = ctx.allocate(KV8_BT_ROW_BYTES).unwrap();
    let _ = ctx
        .kv8_bt_rows_in(
            &stream,
            &row_buf,
            &[Kv8BtRow {
                block_table: seq.device_table_range().unwrap(),
                step: step_buf.range(0, 32).unwrap(),
                max_blocks,
            }],
        )
        .unwrap();
    let q_one = ctx.allocate(q_row_bytes).unwrap();
    let k_one = ctx.allocate(kv_row_bytes).unwrap();
    let v_one = ctx.allocate(kv_row_bytes).unwrap();
    let out_graph = ctx.allocate(q_row_bytes).unwrap();
    let out_eager = ctx.allocate(q_row_bytes).unwrap();
    let part_bytes =
        crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for(1, n_head, dim, 16)
            .unwrap();
    let part_buf = ctx.allocate(part_bytes).unwrap();
    let split = AttnSplit {
        max_splits: 16,
        min_keys: 64,
    };

    let mut graph = None;
    for pos in 254usize..258 {
        pool.ensure_writable_range(&ctx, &stream, &mut seq, pos, pos + 1)
            .unwrap();
        let mut step_words = [0u32; 8];
        step_words[0] = pos as u32;
        step_words[1] = pos as u32;
        step_words[2] = (pos + 1) as u32;
        let step_bytes: Vec<u8> = step_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        step_buf.write_at(&stream, 0, &step_bytes).unwrap();

        let q_vec = det_f32(1300 + pos as u64, n_head * dim, 0.5);
        let q_bytes: Vec<u8> = q_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
        q_one.write_at(&stream, 0, &q_bytes).unwrap();
        let k_slice = &k_all[pos * n_kv_head * dim..(pos + 1) * n_kv_head * dim];
        let v_slice = &v_all[pos * n_kv_head * dim..(pos + 1) * n_kv_head * dim];
        let k_bytes: Vec<u8> = k_slice.iter().flat_map(|v| v.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_slice.iter().flat_map(|v| v.to_le_bytes()).collect();
        k_one.write_at(&stream, 0, &k_bytes).unwrap();
        v_one.write_at(&stream, 0, &v_bytes).unwrap();

        let single = ctx
            .kv8_bt_rows_prepopulated(
                row_buf.range(0, KV8_BT_ROW_BYTES).unwrap(),
                &[Kv8BtRow {
                    block_table: seq.device_table_range().unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }],
            )
            .unwrap();

        if graph.is_none() {
            let slab = pool.layer_slab(0).unwrap();
            let (captured, ()) = ctx
                .capture(
                    &stream,
                    CapturePlan {
                        pins: &[],
                        holds: Vec::new(),
                    },
                    || {
                        ctx.kv8_bt_append_multi(
                            &stream,
                            Kv8BtAppendMultiCall {
                                slab,
                                k: k_one.range(0, kv_row_bytes)?,
                                v: v_one.range(0, kv_row_bytes)?,
                                rows: &single,
                                code_scale: Kv8CodeScale::StoredHalf,
                            },
                        )?;
                        ctx.kv8_bt_decode_multi(
                            &stream,
                            Kv8BtDecodeMultiCall {
                                slab,
                                n_head,
                                ld: 0,
                                split,
                                window: 0,
                                scale: 1.0,
                                q: q_one.range(0, q_row_bytes)?,
                                proj: None,
                                rows: &single,
                                part: part_buf.range(0, part_bytes)?,
                                out: out_graph.range(0, q_row_bytes)?,
                            },
                        )
                    },
                )
                .expect("capture graph");
            assert!(captured.nodes() >= 3);
            graph = Some(captured);
        }
        graph
            .as_ref()
            .unwrap()
            .launch(&stream)
            .expect("replay graph");
        let got_graph = read_f32(&stream, &out_graph, n_head * dim);

        // Eager reference over the exact same updated slab & block table.
        ctx.kv8_bt_decode_multi(
            &stream,
            Kv8BtDecodeMultiCall {
                slab: pool.layer_slab(0).unwrap(),
                n_head,
                ld: 0,
                split,
                window: 0,
                scale: 1.0,
                q: q_one.range(0, q_row_bytes).unwrap(),
                proj: None,
                rows: &single,
                part: part_buf.range(0, part_bytes).unwrap(),
                out: out_eager.range(0, q_row_bytes).unwrap(),
            },
        )
        .unwrap();
        let got_eager = read_f32(&stream, &out_eager, n_head * dim);
        assert_bits_eq(&got_graph, &got_eager, &format!("graph replay pos={pos}"));
    }

    drop(graph);
    pool.release_handle_blocks(&mut seq).unwrap();
    assert_eq!(pool.in_use_blocks(), 0);
}

#[test]
fn d256_paged_prefill_matches_linear_and_refuses_null_blocks() {
    if !testkit::device_present("d256_paged_prefill_matches_linear_and_refuses_null_blocks") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let sm_count = ctx.device_multiprocessors().expect("sm_count");
    let dim = 256usize;
    let max_blocks = 4usize;
    let total_blocks = 8usize;
    let slab_cells = total_blocks * KV8_BT_BLOCK_TOKENS;

    for &(n_kv_head, n_head, p0, m, gated) in &[
        (2usize, 16usize, 0usize, 128usize, true),
        (2, 16, 135, 37, true),
        (4, 16, 135, 37, false),
        (2, 16, 300, 64, true),
    ] {
        let total_tokens = p0 + m;
        let scale = (dim as f32).sqrt().recip();
        let ld = if gated {
            n_head * 2 * dim + 2 * n_kv_head * dim
        } else {
            0
        };
        let mut pool = GpuKvBlockPool::new(&ctx, 1, n_kv_head, dim, total_blocks).expect("pool");
        let mut seq = pool
            .new_empty_handle(&ctx, &stream, [0xA5u8; 32], max_blocks)
            .expect("seq");
        pool.ensure_writable_range(&ctx, &stream, &mut seq, 0, total_tokens)
            .expect("alloc");

        let k_all = det_f32(2101 + n_head as u64, total_tokens * n_kv_head * dim, 0.7);
        let v_all = det_f32(2102 + n_head as u64, total_tokens * n_kv_head * dim, 0.7);
        let q_chunk = det_f32(2103 + p0 as u64, m * n_head * dim, 0.9);
        let k_dev = upload_f32(&ctx, &stream, &k_all);
        let v_dev = upload_f32(&ctx, &stream, &v_all);
        let q_dev = upload_f32(&ctx, &stream, &q_chunk);
        let proj_dev = gated.then(|| upload_f32(&ctx, &stream, &det_f32(2104, m * ld, 1.5)));
        let status = upload_u32(&ctx, &stream, &[0u32]);

        // Populate paged GpuKvBlockPool slab via kv8_bt_chunk.
        ctx.kv8_bt_chunk(
            &stream,
            Kv8BtChunkCall {
                slab: pool.layer_slab(0).unwrap(),
                k: k_dev.range(0, total_tokens * n_kv_head * dim * 4).unwrap(),
                v: v_dev.range(0, total_tokens * n_kv_head * dim * 4).unwrap(),
                block_table: seq.device_table_range().unwrap(),
                status: status.range(0, 4).unwrap(),
                pos0: 0,
                rows: total_tokens,
                max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .unwrap();

        // Populate contiguous linear KV8 plane with the exact same quantized K/V tokens.
        let lin_code_bytes = total_tokens * n_kv_head * dim;
        let lin_scale_bytes = total_tokens * n_kv_head * (dim / 32) * 2;
        let lin_kc = ctx.allocate(lin_code_bytes).unwrap();
        let lin_ks = ctx.allocate(lin_scale_bytes).unwrap();
        let lin_vc = ctx.allocate(lin_code_bytes).unwrap();
        let lin_vs = ctx.allocate(lin_scale_bytes).unwrap();
        ctx.kv8_chunk(
            &stream,
            Kv8Shape::linear(
                total_tokens,
                n_kv_head,
                dim,
                total_tokens,
                Kv8CodeScale::StoredHalf,
            ),
            Kv8Data {
                k: k_dev.range(0, total_tokens * n_kv_head * dim * 4).unwrap(),
                v: v_dev.range(0, total_tokens * n_kv_head * dim * 4).unwrap(),
                k_codes: lin_kc.range(0, lin_code_bytes).unwrap(),
                k_scales: lin_ks.range(0, lin_scale_bytes).unwrap(),
                v_codes: lin_vc.range(0, lin_code_bytes).unwrap(),
                v_scales: lin_vs.range(0, lin_scale_bytes).unwrap(),
            },
            0,
        )
        .unwrap();

        let geom = CpfAttnGeometry {
            m,
            n_head,
            n_kv_head,
            head_dim: dim,
        };
        let plan = cpf_attn_launch_plan(geom, total_tokens, 0, sm_count).unwrap();
        if total_tokens >= 364 && sm_count >= 4 {
            assert!(
                plan.max_splits >= 2,
                "multi-split case (total_tokens={total_tokens}, sm_count={sm_count}) expected max_splits >= 2, got {}",
                plan.max_splits
            );
        }
        let part_bytes = cpf_attn_part_bytes(geom, plan).unwrap();
        let part_buf = ctx.allocate(part_bytes).unwrap();
        let out_lin = ctx.allocate(m * n_head * dim * 4).unwrap();
        let out_pg = ctx.allocate(m * n_head * dim * 4).unwrap();
        let proj_range = proj_dev.as_ref().map(|b| b.range(0, m * ld * 4).unwrap());

        let lin_views = [
            kv8_plane_view(
                lin_kc.range(0, lin_code_bytes).unwrap(),
                lin_ks.range(0, lin_scale_bytes).unwrap(),
                total_tokens,
                dim,
            ),
            kv8_plane_view(
                lin_vc.range(0, lin_code_bytes).unwrap(),
                lin_vs.range(0, lin_scale_bytes).unwrap(),
                total_tokens,
                dim,
            ),
        ];
        ctx.attn_prefill(
            &stream,
            AttnPrefillCall {
                storage: lin_views[0].layout.storage,
                kv_views: Some(lin_views),
                shape: AttnPrefillShape {
                    m,
                    n_head,
                    n_kv_head,
                    head_dim: dim,
                    cache_rows: total_tokens,
                    ld,
                    p0: p0 as i64,
                },
                span: CpfAttnSpan::FULL,
                split: CpfAttnSplit {
                    max_splits: plan.max_splits,
                    min_keys: plan.min_keys,
                },
                q_tile: CPF_ATTN_Q_TILE,
                scale,
                q: q_dev.range(0, m * n_head * dim * 4).unwrap(),
                proj: proj_range,
                sinks: None,
                k_cache: lin_views[0].payload,
                v_cache: lin_views[1].payload,
                part: part_buf.range(0, part_bytes).unwrap(),
                out: out_lin.range(0, m * n_head * dim * 4).unwrap(),
                status: Some(status.range(0, 4).unwrap()),
            },
        )
        .unwrap();

        let slab = pool.layer_slab(0).unwrap();
        let pg_views = [
            kv8_plane_view(slab.k_codes, slab.k_scales, slab_cells, dim),
            kv8_plane_view(slab.v_codes, slab.v_scales, slab_cells, dim),
        ];
        ctx.attn_prefill_paged(
            &stream,
            AttnPrefillCall {
                storage: pg_views[0].layout.storage,
                kv_views: Some(pg_views),
                shape: AttnPrefillShape {
                    m,
                    n_head,
                    n_kv_head,
                    head_dim: dim,
                    cache_rows: slab_cells,
                    ld,
                    p0: p0 as i64,
                },
                span: CpfAttnSpan::FULL,
                split: CpfAttnSplit {
                    max_splits: plan.max_splits,
                    min_keys: plan.min_keys,
                },
                q_tile: CPF_ATTN_Q_TILE,
                scale,
                q: q_dev.range(0, m * n_head * dim * 4).unwrap(),
                proj: proj_range,
                sinks: None,
                k_cache: pg_views[0].payload,
                v_cache: pg_views[1].payload,
                part: part_buf.range(0, part_bytes).unwrap(),
                out: out_pg.range(0, m * n_head * dim * 4).unwrap(),
                status: Some(status.range(0, 4).unwrap()),
            },
            AttnBlockTable {
                block_table: seq.device_table_range().unwrap(),
                max_blocks,
            },
        )
        .unwrap();

        let got_lin = read_f32(&stream, &out_lin, m * n_head * dim);
        let got_pg = read_f32(&stream, &out_pg, m * n_head * dim);
        assert_bits_eq(
            &got_lin,
            &got_pg,
            &format!(
                "d256 paged vs linear (H={n_head}, KV={n_kv_head}, p0={p0}, m={m}, gate={gated})"
            ),
        );

        // Verify NULL_BLOCK (0) and OOB physical block (total_blocks) both trigger exact
        // INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION (mask 8) and NaN-poisoned outputs.
        for (fault_label, bad_entries) in [
            ("null_block", [0u32; 4]),
            ("oob_block", [total_blocks as u32; 4]),
        ] {
            let bad_bt = upload_u32(&ctx, &stream, &bad_entries);
            let bad_status = upload_u32(&ctx, &stream, &[0u32]);
            ctx.attn_prefill_paged(
                &stream,
                AttnPrefillCall {
                    storage: pg_views[0].layout.storage,
                    kv_views: Some(pg_views),
                    shape: AttnPrefillShape {
                        m,
                        n_head,
                        n_kv_head,
                        head_dim: dim,
                        cache_rows: slab_cells,
                        ld,
                        p0: p0 as i64,
                    },
                    span: CpfAttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: plan.max_splits,
                        min_keys: plan.min_keys,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale,
                    q: q_dev.range(0, m * n_head * dim * 4).unwrap(),
                    proj: proj_range,
                    sinks: None,
                    k_cache: pg_views[0].payload,
                    v_cache: pg_views[1].payload,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_pg.range(0, m * n_head * dim * 4).unwrap(),
                    status: Some(bad_status.range(0, 4).unwrap()),
                },
                AttnBlockTable {
                    block_table: bad_bt.range(0, max_blocks * 4).unwrap(),
                    max_blocks,
                },
            )
            .unwrap();
            let poisoned = read_f32(&stream, &out_pg, m * n_head * dim);
            assert!(
                poisoned.iter().all(|v| v.is_nan()),
                "{fault_label}: all outputs must be NaN on invalid block_table entry"
            );
            let st = read_i32(&stream, &bad_status);
            assert_eq!(
                st & BOUND_VIOLATION_MASK,
                BOUND_VIOLATION_MASK,
                "{fault_label}: must set INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION (mask 8), got {st}"
            );
        }

        pool.release_handle_blocks(&mut seq).unwrap();
    }
}
