//! Tiny native cache proof. The parent must allocate hardware before running it.
use super::*;
use crate::{
    kernels::MlxKernels,
    tensor::{Dtype, ExecutionTensor, Tensor},
};

#[test]
#[ignore = "run with FIFI_FLINT_MLX_COMPACT_KV=1 on an admitted Mac GPU"]
fn compact_kv_grows_full_planes_and_preserves_saved_rows() {
    let _serial = crate::native_test_lock();
    assert!(compact_kv_flagged(), "the compact growth arm must run");
    let mut kernels = MlxKernels::try_new().unwrap();
    kernels.allow_bf16(true);
    let mut state = State::new();
    let mut saved = None;
    for (rows, capacity, marker) in [(256, 256, 1.0_f32), (1, 512, 2.0), (256, 1024, 3.0)] {
        let pos = state.pos;
        state
            .ensure_full_capacity(&mut kernels, pos + rows)
            .unwrap();
        assert_eq!(state.full_capacity, capacity);
        let host = Tensor::try_from_host(
            Dtype::F32,
            vec![4, rows, 128],
            marker.to_le_bytes().repeat(4 * rows as usize * 128),
        )
        .unwrap();
        let block = kernels.import_tensor(&host).unwrap();
        for layer in [0, 2] {
            let plan = ChunkCachePlan::new(layer, pos, rows, capacity).unwrap();
            let (keys, _, guard) = Plane::prepare_chunk(
                &mut kernels,
                &mut state.planes[layer],
                &plan,
                &block,
                &block,
                false,
            )
            .unwrap();
            Plane::commit_chunk(&mut kernels, &mut state.planes[layer], guard, &keys).unwrap();
        }
        state.pos += rows;
        if capacity == 256 {
            saved = Some(state.snapshot_prefix());
        }
    }
    let read = |kernels: &mut MlxKernels, state: &State| {
        let (keys, values) = state.planes[0].as_ref().unwrap().snapshot(kernels).unwrap();
        assert_eq!(keys.host_bytes().unwrap(), values.host_bytes().unwrap());
        keys
    };
    let grown = read(&mut kernels, &state);
    let markers: Vec<u16> = grown
        .host_bytes()
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_le_bytes(*bytes))
        .collect();
    for head in 0..4 {
        for (row, want) in [
            (0, 0x3f80),
            (255, 0x3f80),
            (256, 0x4000),
            (512, 0x4040),
            (513, 0),
        ] {
            assert!(
                markers[(head * 1024 + row) * 128..][..128]
                    .iter()
                    .all(|&got| got == want)
            );
        }
    }
    state.restore_prefix(&saved.unwrap());
    let restored = read(&mut kernels, &state);
    assert_eq!(restored.shape(), [4, 256, 128]);
    assert_eq!(state.pos, 256);
    assert!(
        restored
            .host_bytes()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .all(|bytes| *bytes == [0x80, 0x3f])
    );
    assert_eq!(
        state.planes[2]
            .as_ref()
            .unwrap()
            .snapshot(&mut kernels)
            .unwrap()
            .0
            .shape(),
        [4, WINDOW, 128]
    );
}

#[test]
#[ignore = "requires an explicit Mac GPU allocation; no model weights"]
fn bf16_cache_window_and_reset_preserve_chronological_rows() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    k.allow_bf16(true);
    let mut state = State::new();
    for pos in 0..=514 {
        let values: Vec<f32> = (0..4)
            .flat_map(|head| vec![(pos % 64 + head) as f32; 128])
            .collect();
        let host = Tensor::try_from_host(
            Dtype::F32,
            vec![4, 1, 128],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap();
        let row = k.import_tensor(&host).unwrap();
        let plan = CacheStep::new(2, pos).unwrap();
        let (keys, values) =
            Plane::append(&mut k, &mut state.planes[2], &plan, (&row, &row)).unwrap();
        if [0, 512, 513, 514].contains(&pos) {
            let start = pos.saturating_sub(512);
            let count = (pos + 1 - start) as usize;
            assert_eq!(keys.shape(), [4, count as u32, 128]);
            for tensor in [&keys, &values] {
                let tensor = k.cast(tensor, Dtype::F32).unwrap();
                let host = k.readback(&tensor).unwrap();
                let actual: Vec<_> = host
                    .host_bytes()
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                for head in 0..4 {
                    for (row, absolute) in (start..=pos).enumerate() {
                        assert!(
                            actual[(head * count + row) * 128..(head * count + row + 1) * 128]
                                .iter()
                                .all(|&v| v == (absolute % 64 + head as u32) as f32)
                        );
                    }
                }
            }
        }
        state.pos = pos + 1;
    }
    state.valid = false;
    state.reset();
    assert_eq!(state.pos, 0);
    assert!(state.valid);
    assert!(state.planes.iter().all(Option::is_none));
}

/// F3: the ring-view prefix slice for vendor decode. Full-layer one-row
/// chunks hand attention [4, len, 128] while FIFI_FLINT_MLX_DECODE_ATTN=1
/// arms, the whole capacity plane once the flag is off, SWA layers keep
/// the bounded union, and multi-row chunks never meet the ring arm.
/// Checkpoints pin the growth boundary (4096 -> 8192) with hard-coded
/// shapes; pos 4096 also proves the slice end includes the row just
/// appended by reading its bytes back.
#[test]
#[ignore = "requires an explicit Mac GPU allocation; no model weights"]
fn ring_view_vendor_slice_tracks_growth_gate_and_layers() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    k.allow_bf16(true);
    // BF16-exact markers (<= 130) that still separate pos 4096 from pos 0:
    // the high bit flips once per 4096 rows, the low 6 bits cycle per 64.
    let marker = |pos: u32, head: u32| (((pos / 4096) % 2) * 64 + pos % 64 + head) as f32;

    let row_for = |k: &mut MlxKernels, pos: u32| {
        let values: Vec<f32> = (0..4)
            .flat_map(|head| vec![marker(pos, head); 128])
            .collect();
        let host = Tensor::try_from_host(
            Dtype::F32,
            vec![4, 1, 128],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap();
        k.import_tensor(&host).unwrap()
    };

    // Full layer 0: shapes at each checkpoint. pos 0 slices to len 1; 4095
    // fills the first capacity exactly; 4096 crosses the growth boundary
    // (capacity 8192, slice 4097); 8191 is exactly full again (the slice
    // would be the plane, so the share shows); with the flag OFF the plane
    // is whole at every depth - checked at 8192 against the grown 16384.
    let armed = crate::kernels::mlx::decode_attn_flagged();
    let mut state = State::new();
    for pos in 0u32..=8192 {
        state.ensure_full_capacity(&mut k, pos + 1).unwrap();
        let plan = ChunkCachePlan::new(0, pos, 1, state.full_capacity).unwrap();
        let row = row_for(&mut k, pos);
        let (keys, values, guard) =
            Plane::prepare_chunk(&mut k, &mut state.planes[0], &plan, &row, &row, true).unwrap();
        if armed {
            if let Some((_, want)) = [
                (0u32, 1u32),
                (4095, 4096),
                (4096, 4097),
                (8191, 8192),
                (8192, 8193),
            ]
            .iter()
            .find(|(at, _)| *at == pos)
            {
                assert_eq!(keys.shape(), [4, *want, 128], "sliced at pos {pos}");
            }
        } else if pos == 8192 {
            assert_eq!(keys.shape(), [4, 16384, 128], "flag off shares the plane");
        }
        if armed && pos == 4096 {
            // The slice end includes the appended row: last row is this
            // step's marker, row 0 the first, and heads stay apart.
            let keys_f32 = k.cast(&keys, Dtype::F32).unwrap();
            let host = k.readback(&keys_f32).unwrap();
            let actual: Vec<f32> = host
                .host_bytes()
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            for head in 0..4u32 {
                // Last row of head h sits at row offset 4096 of the slice;
                // the high-bit marker keeps 4096 distinct from 0 so this
                // really is the appended row, not row 0 again.
                let base = (head as usize * 4097 + 4096) * 128;
                assert!(
                    actual[base..base + 128]
                        .iter()
                        .all(|&v| v == marker(4096, head))
                );
                let first = (head as usize * 4097) * 128;
                assert!(
                    actual[first..first + 128]
                        .iter()
                        .all(|&v| v == marker(0, head))
                );
            }
        }
        Plane::commit_chunk_chained(&mut k, &mut state.planes[0], guard, &keys, &values).unwrap();
        // Retire the accumulated graph like the D2 driver does (the plane
        // is back in `held` after the chained commit).
        if pos % 512 == 0 {
            let roots = state.planes[0].as_ref().unwrap().append_roots();
            k.evaluate(&roots).unwrap();
        }
        state.pos = pos + 1;
    }

    // SWA layer 2: bounded union regardless of the flag (rope layers never
    // take the ring arm).
    let mut swa = State::new();
    for pos in 0u32..=600 {
        swa.ensure_full_capacity(&mut k, pos + 1).unwrap();
        let plan = ChunkCachePlan::new(2, pos, 1, swa.full_capacity).unwrap();
        let row = row_for(&mut k, pos);
        let (keys, values, guard) =
            Plane::prepare_chunk(&mut k, &mut swa.planes[2], &plan, &row, &row, true).unwrap();
        assert_eq!(
            keys.shape(),
            [4, (pos + 1).min(WINDOW), 128],
            "SWA at pos {pos}"
        );
        Plane::commit_chunk_chained(&mut k, &mut swa.planes[2], guard, &keys, &values).unwrap();
        swa.pos = pos + 1;
    }

    // Multi-row chunks (prefill) never meet the ring arm: the union path
    // serves exactly the chunk rows then the grown history.
    let mut prefill = State::new();
    prefill.ensure_full_capacity(&mut k, 4).unwrap();
    let chunk = |k: &mut MlxKernels, pos: u32, rows: u32| {
        let values: Vec<f32> = (0..4)
            .flat_map(|head| (0..rows).flat_map(move |r| vec![marker(pos + r, head); 128]))
            .collect();
        let host = Tensor::try_from_host(
            Dtype::F32,
            vec![4, rows, 128],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap();
        k.import_tensor(&host).unwrap()
    };
    for (p0, rows, want) in [(0u32, 4u32, 4u32), (4, 4, 8)] {
        prefill.ensure_full_capacity(&mut k, p0 + rows).unwrap();
        let plan = ChunkCachePlan::new(0, p0, rows, prefill.full_capacity).unwrap();
        let block = chunk(&mut k, p0, rows);
        let (keys, values, guard) =
            Plane::prepare_chunk(&mut k, &mut prefill.planes[0], &plan, &block, &block, true)
                .unwrap();
        assert_eq!(keys.shape(), [4, want, 128], "prefill chunk {p0}+{rows}");
        Plane::commit_chunk_chained(&mut k, &mut prefill.planes[0], guard, &keys, &values).unwrap();
        prefill.pos = p0 + rows;
    }
}

/// Canonical StepStateLayout / StateSnapshot proof for Flint MLX across all 49 layers:
/// - pre-wrap (`pos = 16`) and post-wrap (`pos = 530`, wrapping the `WINDOW = 513` SWA ring)
/// - byte-exact canonical round-trip + `charged_bytes() == mlx_step_state_layout().standalone_bytes()`
/// - exact chronological continuation parity after restore and after rollback
/// - fail-closed rejection on foreign (CUDA F16) and incompatible shapes.
#[test]
fn canonical_step_state_layout_roundtrip_pre_and_post_swa_wrap_and_rejection() {
    use crate::family::kv_format::KvFormat;
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::snapshot::StateSnapshot;

    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    k.allow_bf16(true);

    // Distinct BF16-exact values per (layer, pos, head) so any head/layer/ring permutation shows.
    let make_chunk = |k: &mut MlxKernels, layer: usize, p0: u32, rows: u32| {
        let mut vals = Vec::with_capacity(4 * rows as usize * 128);
        for head in 0..4u32 {
            for r in 0..rows {
                let p = p0 + r;
                // Keep integer magnitudes <= 256 so BF16 is exact.
                let v = (((p % 64) + head + (layer as u32 % 16) * 4) % 200 + 1) as f32;
                vals.extend(std::iter::repeat_n(v, 128));
            }
        }
        let host = Tensor::try_from_host(
            Dtype::F32,
            vec![4, rows, 128],
            vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap();
        k.import_tensor(&host).unwrap()
    };

    let feed_all_layers = |k: &mut MlxKernels, state: &mut State, rows: u32| {
        let p0 = state.pos;
        state.ensure_full_capacity(k, p0 + rows).unwrap();
        for layer in 0..49 {
            let plan = ChunkCachePlan::new(layer, p0, rows, state.full_capacity).unwrap();
            let block = make_chunk(k, layer, p0, rows);
            let (keys, _, guard) =
                Plane::prepare_chunk(k, &mut state.planes[layer], &plan, &block, &block, false)
                    .unwrap();
            Plane::commit_chunk(k, &mut state.planes[layer], guard, &keys).unwrap();
        }
        state.pos += rows;
    };

    let read_plane_f32 = |k: &mut MlxKernels, tensor: &ExecutionTensor| -> Vec<f32> {
        let f32_t = k.cast(tensor, Dtype::F32).unwrap();
        let host = k.readback(&f32_t).unwrap();
        host.host_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };

    // 1. Zero-position round-trip.
    let empty_state = State::new();
    let empty_snap = empty_state.snapshot_prefix();
    let empty_canon = empty_snap.to_canonical_snapshot(&mut k).unwrap();
    assert_eq!(empty_canon.fed(), 0);
    assert_eq!(empty_canon.payload_bytes(), 0);
    let empty_restored = PrefixSnapshot::from_canonical_snapshot(&mut k, &empty_canon, 0).unwrap();
    assert_eq!(empty_restored.charged_bytes(), 0);

    // 2. Pre-wrap (`pos = 16`) canonical round-trip + layout byte accounting.
    let mut state = State::new();
    feed_all_layers(&mut k, &mut state, 16);
    assert_eq!(state.pos, 16);
    let snap_pre = state.snapshot_prefix();
    let layout_pre = mlx_step_state_layout(state.full_capacity as usize).unwrap();
    assert_eq!(
        snap_pre.charged_bytes(),
        layout_pre.standalone_bytes().unwrap(),
        "allocated Flint MLX bytes must equal StepStateLayout::standalone_bytes"
    );
    let canon_pre = snap_pre.to_canonical_snapshot(&mut k).unwrap();
    assert_eq!(canon_pre.fed(), 16);
    assert!(canon_pre.first_stored_rows().iter().all(|&r| r == 0));
    let restored_pre =
        PrefixSnapshot::from_canonical_snapshot(&mut k, &canon_pre, state.full_capacity).unwrap();
    let canon_pre_again = restored_pre.to_canonical_snapshot(&mut k).unwrap();
    assert_eq!(
        canon_pre_again.buffer(),
        canon_pre.buffer(),
        "pre-wrap canonical round-trip must be byte-exact"
    );

    // 3. Post-wrap (`pos = 530`, wrapped 17 rows past `WINDOW = 513`) canonical round-trip +
    // continuation parity on both a full layer (0) and an SWA layer (2).
    feed_all_layers(&mut k, &mut state, 514);
    assert_eq!(state.pos, 530);
    let snap_post = state.snapshot_prefix();
    let canon_post = snap_post.to_canonical_snapshot(&mut k).unwrap();
    assert_eq!(canon_post.fed(), 530);
    assert_eq!(canon_post.first_stored_row(0), Some(0)); // full layer keeps 0..530
    assert_eq!(canon_post.first_stored_row(2), Some(17)); // SWA layer keeps 17..530

    let restored_post =
        PrefixSnapshot::from_canonical_snapshot(&mut k, &canon_post, state.full_capacity).unwrap();
    let canon_post_again = restored_post.to_canonical_snapshot(&mut k).unwrap();
    assert_eq!(
        canon_post_again.buffer(),
        canon_post.buffer(),
        "post-wrap (WINDOW=513) canonical round-trip must be byte-exact"
    );

    // Step one more token (pos = 530) on both live and canonically restored states, and compare
    // the visible chronological KV unions across full layer 0 and wrapped SWA layer 2!
    let mut restored_state = State::new();
    restored_state.restore_prefix(&restored_post);
    assert_eq!(restored_state.pos, 530);
    for layer in [0usize, 2usize] {
        let plan = ChunkCachePlan::new(layer, 530, 1, state.full_capacity).unwrap();
        let next_row = make_chunk(&mut k, layer, 530, 1);
        let (live_k, live_v, live_g) = Plane::prepare_chunk(
            &mut k,
            &mut state.planes[layer],
            &plan,
            &next_row,
            &next_row,
            false,
        )
        .unwrap();
        let (rest_k, rest_v, rest_g) = Plane::prepare_chunk(
            &mut k,
            &mut restored_state.planes[layer],
            &plan,
            &next_row,
            &next_row,
            false,
        )
        .unwrap();
        assert_eq!(
            read_plane_f32(&mut k, &live_k),
            read_plane_f32(&mut k, &rest_k),
            "post-wrap continuation keys must match bitwise on layer {layer}"
        );
        assert_eq!(
            read_plane_f32(&mut k, &live_v),
            read_plane_f32(&mut k, &rest_v),
            "post-wrap continuation values must match bitwise on layer {layer}"
        );
        Plane::commit_chunk(&mut k, &mut state.planes[layer], live_g, &live_k).unwrap();
        Plane::commit_chunk(&mut k, &mut restored_state.planes[layer], rest_g, &rest_k).unwrap();
    }
    state.pos = 531;

    // 4. Rollback `state` (at pos=531) back to `restored_pre` (pos=16) and verify exact snapshot.
    state.restore_prefix(&restored_pre);
    assert_eq!(state.pos, 16);
    let after_rollback = state
        .snapshot_prefix()
        .to_canonical_snapshot(&mut k)
        .unwrap();
    assert_eq!(after_rollback.buffer(), canon_pre.buffer());

    // 5. Fail-closed refusal on foreign CUDA F16 shape and incompatible PositionEncoding.
    let mut f16_shape = mlx_canonical_snapshot_shape().unwrap();
    for visit in &mut f16_shape.visits {
        visit.k_format = KvFormat::F16;
        visit.v_format = Some(KvFormat::F16);
    }
    let f16_snap = StateSnapshot::from_parts(f16_shape, 16, canon_pre.buffer().to_vec()).unwrap();
    assert!(matches!(
        PrefixSnapshot::from_canonical_snapshot(&mut k, &f16_snap, state.full_capacity),
        Err(EngError::BadRequest(_))
    ));

    let mut bad_pos_shape = mlx_canonical_snapshot_shape().unwrap();
    bad_pos_shape.position_encoding = Some(PositionEncoding::None);
    let bad_pos_snap =
        StateSnapshot::from_parts(bad_pos_shape, 16, canon_pre.buffer().to_vec()).unwrap();
    assert!(matches!(
        PrefixSnapshot::from_canonical_snapshot(&mut k, &bad_pos_snap, state.full_capacity),
        Err(EngError::BadRequest(_))
    ));
}
