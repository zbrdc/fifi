use super::RowShape;
use crate::kernels::cuda::native::prefill::row_ops::{
    gather_bytes, multiply_bytes, rank_sum_bytes,
};

#[test]
fn row_ops_geometry_covers_whole_blocks_and_rejects_overflow() {
    assert_eq!(
        RowShape {
            rows: 512,
            columns: 3072
        }
        .bytes(),
        Some(512 * 3072 * 4)
    );
    assert_eq!(
        RowShape {
            rows: 65536,
            columns: 65536
        }
        .bytes(),
        Some(1usize << 34)
    );
    for shape in [
        RowShape {
            rows: 0,
            columns: 64,
        },
        RowShape {
            rows: 1,
            columns: 0,
        },
        RowShape {
            rows: 65537,
            columns: 1,
        },
        RowShape {
            rows: 1,
            columns: (1 << 22) + 1,
        },
        RowShape {
            rows: 65536,
            columns: 65537,
        },
        RowShape {
            rows: usize::MAX,
            columns: usize::MAX,
        },
    ] {
        assert_eq!(shape.bytes(), None);
    }
}

#[test]
fn row_ops_plans_broadcast_gather_and_original_rank_reduction() {
    assert_eq!(multiply_bytes(17, 64, 1), Some((17 * 64 * 4, 17 * 4)));
    assert_eq!(multiply_bytes(17, 64, 64), Some((17 * 64 * 4, 17 * 64 * 4)));
    assert_eq!(multiply_bytes(17, 64, 2), None);
    assert_eq!(
        gather_bytes(17 * 6, 64, 17),
        Some((17 * 64 * 4, 17 * 6 * 4, 17 * 6 * 64 * 4))
    );
    assert_eq!(gather_bytes(17, 64, 0), None);
    assert_eq!(
        rank_sum_bytes(17, 64, 6),
        Some((17 * 6 * 64 * 4, 17 * 64 * 4))
    );
    assert_eq!(rank_sum_bytes(17, 64, 0), None);
    assert_eq!(rank_sum_bytes(17, 64, 33), None);
    assert_eq!(rank_sum_bytes(65536, 1, 2), None);
}

#[cfg(feature = "native-cuda")]
#[test]
fn clipped_expert_and_rank_sum_support_indexed_expert_scales_and_direct_order() {
    use super::{ClippedExpertCall, IndexedRankSumCall};
    use crate::kernels::cuda::{CudaContext, testkit};

    if !testkit::device_present("row_ops indexed expert scales") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (rows, rank, middle, hidden, n_experts) = (4usize, 3usize, 8usize, 6usize, 5usize);
    let slots = rows * rank;
    let expert_scales: Vec<f32> = (0..n_experts).map(|e| 0.5 + 0.25 * e as f32).collect();
    let expert_ids: Vec<i32> = (0..slots)
        .map(|s| ((s * 3 + 1) % n_experts) as i32)
        .collect();
    let expanded_scales: Vec<f32> = expert_ids
        .iter()
        .map(|&e| expert_scales[e as usize])
        .collect();
    let gate_up: Vec<f32> = (0..slots * 2 * middle)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.2)
        .collect();
    let x_buf = testkit::upload_f32(&ctx, &gate_up);
    let exp_scales_buf = testkit::upload_f32(&ctx, &expert_scales);
    let row_scales_buf = testkit::upload_f32(&ctx, &expanded_scales);
    let ids_bytes: Vec<u8> = expert_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ids_buf = ctx.upload(&ids_bytes).expect("ids");
    let out_direct = testkit::upload_filled(&ctx, 0, slots * middle * 4);
    let out_legacy = testkit::upload_filled(&ctx, 0, slots * middle * 4);
    let flag = testkit::upload_filled(&ctx, 0, 4);
    let caps = [7.0f32, 7.0f32];
    ctx.row_clipped_expert(
        &stream,
        ClippedExpertCall {
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            scales: exp_scales_buf.range(0, exp_scales_buf.bytes()).unwrap(),
            expert_ids: Some((ids_buf.range(0, ids_buf.bytes()).unwrap(), n_experts)),
            out: out_direct.range(0, out_direct.bytes()).unwrap(),
            flag: flag.range(0, 4).unwrap(),
            shape: RowShape {
                rows: slots,
                columns: middle,
            },
            caps,
        },
    )
    .expect("indexed clipped expert");
    ctx.row_clipped_expert(
        &stream,
        ClippedExpertCall {
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            scales: row_scales_buf.range(0, row_scales_buf.bytes()).unwrap(),
            expert_ids: None,
            out: out_legacy.range(0, out_legacy.bytes()).unwrap(),
            flag: flag.range(0, 4).unwrap(),
            shape: RowShape {
                rows: slots,
                columns: middle,
            },
            caps,
        },
    )
    .expect("legacy clipped expert");
    stream.synchronize().expect("sync");
    assert_eq!(testkit::read_bytes(&ctx, &flag, 4), [0, 0, 0, 0]);
    assert_eq!(
        testkit::read_bytes(&ctx, &out_direct, out_direct.bytes()),
        testkit::read_bytes(&ctx, &out_legacy, out_legacy.bytes()),
        "indexed expert scales must match expanded scales bit-for-bit"
    );

    let down: Vec<f32> = (0..slots * hidden)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.3)
        .collect();
    let weights: Vec<f32> = (0..slots).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
    let identity: Vec<u8> = (0..slots as i32).flat_map(i32::to_le_bytes).collect();
    let down_buf = testkit::upload_f32(&ctx, &down);
    let w_buf = testkit::upload_f32(&ctx, &weights);
    let inv_buf = ctx.upload(&identity).expect("inv");
    let sum_direct = testkit::upload_filled(&ctx, 0, rows * hidden * 4);
    let sum_legacy = testkit::upload_filled(&ctx, 0, rows * hidden * 4);
    ctx.row_indexed_rank_sum(
        &stream,
        IndexedRankSumCall {
            x: down_buf.range(0, down_buf.bytes()).unwrap(),
            inverse_ids: None,
            scales: exp_scales_buf.range(0, exp_scales_buf.bytes()).unwrap(),
            expert_ids: Some((ids_buf.range(0, ids_buf.bytes()).unwrap(), n_experts)),
            weights: w_buf.range(0, w_buf.bytes()).unwrap(),
            out: sum_direct.range(0, sum_direct.bytes()).unwrap(),
            flag: flag.range(0, 4).unwrap(),
            shape: RowShape {
                rows,
                columns: hidden,
            },
            rank,
        },
    )
    .expect("direct indexed rank sum");
    ctx.row_indexed_rank_sum(
        &stream,
        IndexedRankSumCall {
            x: down_buf.range(0, down_buf.bytes()).unwrap(),
            inverse_ids: Some(inv_buf.range(0, inv_buf.bytes()).unwrap()),
            scales: row_scales_buf.range(0, row_scales_buf.bytes()).unwrap(),
            expert_ids: None,
            weights: w_buf.range(0, w_buf.bytes()).unwrap(),
            out: sum_legacy.range(0, sum_legacy.bytes()).unwrap(),
            flag: flag.range(0, 4).unwrap(),
            shape: RowShape {
                rows,
                columns: hidden,
            },
            rank,
        },
    )
    .expect("legacy indexed rank sum");
    stream.synchronize().expect("sync");
    assert_eq!(testkit::read_bytes(&ctx, &flag, 4), [0, 0, 0, 0]);
    assert_eq!(
        testkit::read_bytes(&ctx, &sum_direct, sum_direct.bytes()),
        testkit::read_bytes(&ctx, &sum_legacy, sum_legacy.bytes()),
        "direct-order indexed rank sum must match legacy path bit-for-bit"
    );

    // Out-of-bounds expert id must set the bound-violation flag bit.
    let mut bad_ids = expert_ids;
    bad_ids[2] = n_experts as i32;
    let bad_bytes: Vec<u8> = bad_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bad_buf = ctx.upload(&bad_bytes).expect("bad ids");
    ctx.row_clipped_expert(
        &stream,
        ClippedExpertCall {
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            scales: exp_scales_buf.range(0, exp_scales_buf.bytes()).unwrap(),
            expert_ids: Some((bad_buf.range(0, bad_buf.bytes()).unwrap(), n_experts)),
            out: out_direct.range(0, out_direct.bytes()).unwrap(),
            flag: flag.range(0, 4).unwrap(),
            shape: RowShape {
                rows: slots,
                columns: middle,
            },
            caps,
        },
    )
    .expect("launch with oob eid");
    stream.synchronize().expect("sync");
    let flag_word = u32::from_le_bytes(testkit::read_bytes(&ctx, &flag, 4).try_into().unwrap());
    assert_ne!(flag_word & 0x8, 0, "OOB expert_id must set BOUND_VIOLATION");
}
