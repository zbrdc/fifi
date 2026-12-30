//! Device tests of `matvec_expert` (the Rust wrapper against the in-house routed-expert and
//! window kernels). Device tests assume `--test-threads=1`.
//!
//! The host reference is the one of `matvec_q`'s tests (`reference`), shared so the two files
//! cannot drift.

use super::{ExpertKernel, ExpertMatvecCall, ExpertShape, expert_needs};
use crate::EngError;
use crate::kernels::cuda::resident::matvec_q::tests::{
    Owner, assert_bad_request, bench, nan_filled, reference,
};
use crate::kernels::cuda::resident::matvec_q::{MatvecCall, QuantType};
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::testkit;
use crate::kernels::cuda::{CapturePlan, CudaContext, DeviceBuffer, DeviceStream};

const N_EXPERT: usize = 16;
const N_USED: usize = 8;
const IDS: [i32; N_USED] = [0, 15, 3, 3, 7, 15, 1, 9];
const TYPES: [QuantType; 4] = [
    QuantType::Q4K,
    QuantType::Q50,
    QuantType::Q6K,
    QuantType::Q80,
];
const GATE_UP: (usize, usize) = (2048, 512);
const DOWN: (usize, usize) = (512, 2048);
/// k 2304 pads to 2560, so the per-slot activation rows are 80 q8_1 blocks apart, not 72. The other
/// shapes have k % 512 == 0, where the two strides coincide.
const PADDED: (usize, usize) = (2304, 64);
const NAN_BITS: u32 = 0x7fc0_0000;

fn ids_buffer(ctx: &CudaContext, ids: &[i32]) -> DeviceBuffer {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    testkit::upload_bytes(ctx, &bytes)
}

/// Builds and uploads a stack and the quantized activations, with both x_per_slot modes sharing the
/// seed. Returns (stack, ids, shared x, per-slot x).
fn stack_rig(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    (k, rows): (usize, usize),
    seed: u64,
) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    let mut rng = testkit::Rng::new(seed);
    let w_bytes = reference::build_weight(ty, rows * N_EXPERT, k, &mut rng);
    let stack = testkit::upload_bytes(ctx, &w_bytes);
    let ids = ids_buffer(ctx, &IDS);
    let mut quantize = |ncols: usize| {
        let x: Vec<f32> = (0..ncols * k)
            .map(|_| (rng.normal() as f32) * 0.05)
            .collect();
        let x_dev = testkit::upload_f32(ctx, &x);
        let bytes = q8_1_bytes(k, ncols).expect("size");
        let out = testkit::upload_filled(ctx, 0xAA, bytes);
        ctx.quantize_q8_1(
            stream,
            QuantizeCall {
                x: x_dev.range(0, x.len() * 4).expect("x"),
                y: out.range(0, bytes).expect("y"),
                k,
                ncols,
            },
        )
        .expect("quantize");
        stream.synchronize().expect("drain");
        out
    };
    let shared = quantize(1);
    let per_slot = quantize(N_USED);
    (stack, ids, shared, per_slot)
}

/// The dense oracle: `matvec_q` on expert `id`'s weights against activation row `col`.
#[test]
#[ignore = "requires an admitted CUDA device"]
fn chunked_experts_match_single_pick_in_both_activation_modes() {
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    for ty in [QuantType::Q80, QuantType::Iq4Nl] {
        for used in [1, 8, 9, 10, 33] {
            check_chunked_experts(&ctx, &stream, ty, used);
        }
    }
}

fn check_chunked_experts(ctx: &CudaContext, stream: &DeviceStream, ty: QuantType, used: usize) {
    let (k, rows, slots, stride) = (256, 12, 40, 16);
    let mut rng = testkit::Rng::new(0x5315_9821);
    let stack_bytes = reference::build_weight(ty, rows * slots, k, &mut rng);
    let stack = testkit::upload_bytes(ctx, &stack_bytes);
    let ids: Vec<i32> = (0..used).map(|i| ((i * 7 + 3) % slots) as i32).collect();
    let ids = ids_buffer(ctx, &ids);
    let x: Vec<f32> = (0..k * used)
        .map(|i| ((i * 43 % 103) as f32 - 51.0) * 0.005)
        .collect();
    let input = testkit::upload_f32(ctx, &x);
    let qrow = q8_1_bytes(k, 1).unwrap();
    let q = testkit::upload_filled(ctx, 0, used * qrow);
    ctx.quantize_q8_1_rows(
        stream,
        QuantizeCall {
            x: input.range(0, used * k * 4).unwrap(),
            y: q.range(0, used * qrow).unwrap(),
            k,
            ncols: used,
        },
    )
    .unwrap();
    for per_slot in [false, true] {
        let size = 16 + used * stride * 4 + 16;
        let got = testkit::upload_filled(ctx, 0xA5, size);
        let want = testkit::upload_filled(ctx, 0xA5, size);
        let x_len = if per_slot { used * qrow } else { qrow };
        ctx.matvec_expert_chunks(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: stack.range(0, stack_bytes.len()).unwrap(),
                ids: ids.range(0, used * 4).unwrap(),
                x_q8: q.range(0, x_len).unwrap(),
                x_per_slot: per_slot,
                y: got.range(16, (stride * (used - 1) + rows) * 4).unwrap(),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: slots,
                n_used: used,
                glu_gate: None,
            },
        )
        .unwrap();
        for rank in 0..used {
            ctx.matvec_expert(
                stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: stack.range(0, stack_bytes.len()).unwrap(),
                    ids: ids.range(rank * 4, 4).unwrap(),
                    x_q8: q
                        .range(if per_slot { rank * qrow } else { 0 }, qrow)
                        .unwrap(),
                    x_per_slot: per_slot,
                    y: want.range(16 + rank * stride * 4, rows * 4).unwrap(),
                    y_slot_stride: stride,
                    k,
                    rows,
                    n_expert: slots,
                    n_used: 1,
                    glu_gate: None,
                },
            )
            .unwrap();
        }
        let got = testkit::read_bytes(ctx, &got, size);
        let want = testkit::read_bytes(ctx, &want, size);
        assert_eq!(got, want, "{ty:?} {used} experts per_slot={per_slot}");
    }
    if used == 10 {
        let shared = testkit::upload_filled(ctx, 0xA5, used * qrow + used * stride * 4);
        let result = ctx.matvec_expert_chunks(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: stack.range(0, stack_bytes.len()).unwrap(),
                ids: ids.range(0, used * 4).unwrap(),
                x_q8: shared.range(0, used * qrow).unwrap(),
                x_per_slot: true,
                y: shared
                    .range(8 * qrow, (stride * (used - 1) + rows) * 4)
                    .unwrap(),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: slots,
                n_used: used,
                glu_gate: None,
            },
        );
        assert_bad_request(result, "cross-chunk overlap", "overlap");
        assert!(
            testkit::read_bytes(ctx, &shared, used * qrow + used * stride * 4)
                .iter()
                .all(|b| *b == 0xA5)
        );
        let size = (stride * (used - 1) + rows) * 4;
        let short = testkit::upload_filled(ctx, 0xA5, size);
        let result = ctx.matvec_expert_chunks(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: stack.range(0, stack_bytes.len()).unwrap(),
                ids: ids.range(0, used * 4).unwrap(),
                x_q8: q.range(0, used * qrow).unwrap(),
                x_per_slot: true,
                y: short.range(0, size - 4).unwrap(),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: slots,
                n_used: used,
                glu_gate: None,
            },
        );
        assert_bad_request(result, "short final chunk output", "range holds");
        assert!(
            testkit::read_bytes(ctx, &short, size)
                .iter()
                .all(|b| *b == 0xA5)
        );
        ctx.ensure_usable().unwrap();
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "a test helper that spells out the oracle's view"
)]
fn dense_slot(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    stack: &DeviceBuffer,
    x_q8: &DeviceBuffer,
    (k, rows): (usize, usize),
    id: usize,
    col: usize,
) -> Vec<u8> {
    let y_bytes = rows * 4;
    let y = testkit::upload_filled(ctx, 0xAA, y_bytes);
    let row_bytes = q8_1_bytes(k, 1).expect("size");
    ctx.matvec_q(
        stream,
        MatvecCall {
            ty,
            w: stack
                .range(
                    id * ty.weight_bytes(rows, k).expect("size"),
                    ty.weight_bytes(rows, k).expect("size"),
                )
                .expect("expert w"),
            x_q8: x_q8.range(col * row_bytes, row_bytes).expect("x col"),
            y: y.range(0, y_bytes).expect("y"),
            k,
            rows,
            ncols: 1,
        },
    )
    .expect("dense oracle");
    stream.synchronize().expect("drain");
    testkit::read_bytes(ctx, &y, y_bytes)
}

/// Single-slot `matvec_expert` oracle on expert `id` against activation row `col`: bit-identical
/// to the corresponding slot in a multi-slot launch of the same expert kernel.
#[allow(
    clippy::too_many_arguments,
    reason = "a test helper that spells out the single-slot oracle view"
)]
fn single_expert_slot(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    stack: &DeviceBuffer,
    x_q8: &DeviceBuffer,
    (k, rows): (usize, usize),
    id: i32,
    col: usize,
) -> Vec<u8> {
    let y_bytes = rows * 4;
    let y = testkit::upload_filled(ctx, 0xAA, y_bytes);
    let id_buf = ids_buffer(ctx, &[id]);
    let row_bytes = q8_1_bytes(k, 1).expect("size");
    ctx.matvec_expert(
        stream,
        ExpertMatvecCall {
            ty,
            w_stack: stack
                .range(0, ty.weight_bytes(rows * N_EXPERT, k).expect("size"))
                .expect("stack"),
            ids: id_buf.range(0, 4).expect("id"),
            x_q8: x_q8.range(col * row_bytes, row_bytes).expect("x col"),
            x_per_slot: false,
            y: y.range(0, y_bytes).expect("y"),
            y_slot_stride: rows,
            k,
            rows,
            n_expert: N_EXPERT,
            n_used: 1,
            glu_gate: None,
        },
    )
    .expect("single-slot expert oracle");
    stream.synchronize().expect("drain");
    testkit::read_bytes(ctx, &y, y_bytes)
}

#[allow(
    clippy::too_many_arguments,
    reason = "a test helper that spells out the launch view"
)]
fn expert_launch(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    stack: &DeviceBuffer,
    ids: &DeviceBuffer,
    x_q8: &DeviceBuffer,
    y: &DeviceBuffer,
    y_offset: usize,
    (k, rows): (usize, usize),
    per_slot: bool,
    y_stride: usize,
) {
    ctx.matvec_expert(
        stream,
        ExpertMatvecCall {
            ty,
            w_stack: stack
                .range(0, ty.weight_bytes(rows * N_EXPERT, k).expect("size"))
                .expect("stack"),
            ids: ids.range(0, N_USED * 4).expect("ids"),
            x_q8: x_q8
                .range(
                    0,
                    q8_1_bytes(k, if per_slot { N_USED } else { 1 }).expect("size"),
                )
                .expect("x"),
            x_per_slot: per_slot,
            y: y.range(y_offset, (y_stride * (N_USED - 1) + rows) * 4)
                .expect("y"),
            y_slot_stride: y_stride,
            k,
            rows,
            n_expert: N_EXPERT,
            n_used: N_USED,
            glu_gate: None,
        },
    )
    .expect("expert matvec");
}

#[test]
#[ignore = "requires native CUDA; run explicitly under the GPU lease"]
fn mapped_expert_weights_match_device_weights() {
    assert!(testkit::device_present(
        "mapped_expert_weights_match_device_weights"
    ));
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let shape = (512, 64);
    for (ty, gguf) in [
        (QuantType::Q4K, crate::weights::GgufType::Q4K),
        (QuantType::Q6K, crate::weights::GgufType::Q6K),
    ] {
        let seed = 0x9123_4567;
        let mut rng = testkit::Rng::new(seed);
        let bytes = reference::build_weight(ty, shape.1 * N_EXPERT, shape.0, &mut rng);
        let (device, ids, shared, per_slot) = stack_rig(&ctx, &stream, ty, shape, seed);
        let tensor = crate::kernels::cuda::QuantTensor {
            name: "experts",
            ty: gguf,
            n_rows: shape.1 * N_EXPERT,
            k: shape.0,
            source_len: bytes.len(),
        };
        let pinned_before = ctx.live_owners().pinned;
        let device_before = ctx.live_bytes();
        let failed = ctx.upload_native_mapped(tensor, 4096, &mut |_, _| {
            Err(EngError::Checkpoint("injected read failure".into()))
        });
        assert!(matches!(failed, Err(EngError::Checkpoint(_))));
        assert_eq!(
            ctx.live_owners().pinned,
            pinned_before,
            "failed read released mapping"
        );
        let mapped = ctx
            .upload_native_mapped(tensor, 4096, &mut |at, out| {
                out.copy_from_slice(&bytes[at..at + out.len()]);
                Ok(())
            })
            .expect("mapped upload");
        assert_eq!(ctx.live_owners().pinned, pinned_before + bytes.len());
        assert_eq!(
            ctx.live_bytes(),
            device_before,
            "mapped weights do not consume the device ledger"
        );
        for (per, x) in [(false, &shared), (true, &per_slot)] {
            let n = shape.1 * N_USED * 4;
            let actual = testkit::upload_filled(&ctx, 0xAA, n);
            let expected = testkit::upload_filled(&ctx, 0xAA, n);
            expert_launch(
                &ctx, &stream, ty, &device, &ids, x, &expected, 0, shape, per, shape.1,
            );
            expert_launch(
                &ctx,
                &stream,
                ty,
                mapped.buffer(),
                &ids,
                x,
                &actual,
                0,
                shape,
                per,
                shape.1,
            );
            stream.synchronize().expect("drain");
            assert_eq!(
                testkit::read_bytes(&ctx, &actual, n),
                testkit::read_bytes(&ctx, &expected, n),
                "{ty:?} per_slot={per}"
            );
        }
        drop(mapped);
        assert_eq!(
            ctx.live_owners().pinned,
            pinned_before,
            "mapping released after use"
        );
    }
}

#[test]
fn expert_needs_are_pure_and_exact() {
    let shape = ExpertShape {
        ty: QuantType::Q4K,
        k: 2048,
        rows: 512,
        n_expert: 16,
        n_used: 8,
        x_per_slot: false,
        y_slot_stride: 1024,
    };
    let need = expert_needs(&shape).expect("sizes");
    // 16 experts of 512 rows of 8 blocks; 8 ids; one activation row; (8 - 1) * 1024 + 512 floats.
    assert_eq!(
        (need.w_stack, need.ids, need.x_q8, need.y),
        (16 * 512 * 8 * 144, 8 * 4, 64 * 36, (7 * 1024 + 512) * 4)
    );
    let per_slot = ExpertShape {
        x_per_slot: true,
        ..shape
    };
    assert_eq!(expert_needs(&per_slot).expect("sizes").x_q8, 8 * 64 * 36);
    let packed = ExpertShape {
        y_slot_stride: 512,
        ..shape
    };
    assert_eq!(expert_needs(&packed).expect("sizes").y, (7 * 512 + 512) * 4);
    // k 2304 pads to 2560: the per-slot activation rows are 80 blocks, the stack rows 9 K-blocks.
    let padded = ExpertShape {
        k: 2304,
        rows: 64,
        x_per_slot: true,
        ..shape
    };
    let need = expert_needs(&padded).expect("sizes");
    assert_eq!((need.w_stack, need.x_q8), (16 * 64 * 9 * 144, 8 * 80 * 36));
    // Overflows are None, not a panic or a wrapped size: rows * n_expert, the y footprint, and a
    // shape without used slots.
    let huge_stack = ExpertShape {
        rows: usize::MAX / 2,
        n_expert: 4,
        ..shape
    };
    assert!(expert_needs(&huge_stack).is_none());
    let huge_stride = ExpertShape {
        y_slot_stride: usize::MAX,
        ..shape
    };
    assert!(expert_needs(&huge_stride).is_none());
    let no_slots = ExpertShape { n_used: 0, ..shape };
    assert!(expert_needs(&no_slots).is_none());
    // A `rows * n_expert` that WRAPS TO ZERO while every later product stays small, so only the
    // checked multiply refuses it. rows 1<<61 x 8 experts wraps to 0 (a wrapping form would
    // answer weight_bytes(0, k) = 0 and pass), and the y footprint (0 * stride + 1<<61, times
    // 4 = 1<<63) still fits usize. The 1<<62 x 4 form wraps as well; BOTH forms are refused by
    // the rows.checked_mul(n_expert) multiply itself (1<<62 * 4 = 2^64 overflows it too — the
    // second form's y footprint would also overflow its own multiply, but the w_stack field is
    // evaluated first); both are pinned.
    let wrap_zero = ExpertShape {
        rows: 1 << 61,
        n_expert: 8,
        n_used: 1,
        y_slot_stride: 1 << 61,
        ..shape
    };
    assert!(expert_needs(&wrap_zero).is_none());
    let wrap_zero_y_too = ExpertShape {
        rows: 1 << 62,
        n_expert: 4,
        ..shape
    };
    assert!(expert_needs(&wrap_zero_y_too).is_none());
}

#[test]
fn matvec_expert_equals_the_dense_launch_per_slot() {
    if !testkit::device_present("matvec_expert_equals_the_dense_launch_per_slot") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    for (si, shape) in [GATE_UP, DOWN, PADDED].iter().enumerate() {
        for (ti, ty) in TYPES.iter().enumerate() {
            let seed = 0x8000_0000 + si as u64 * 1000 + ti as u64;
            let (stack, ids, shared, per_slot) = stack_rig(&ctx, &stream, *ty, *shape, seed);
            // y is [slot][gate|up]: one buffer of stride 2 * rows, the gate launch writes
            // offset 0 and the up launch offset rows of each slot.
            let (_, rows) = *shape;
            let stride = 2 * rows;
            // The full [slot][gate|up] buffer: every slot has both halves, so the canary
            // check can look at the up half of the last slot too.
            let y_bytes = stride * N_USED * 4;
            let gate_y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            expert_launch(
                &ctx, &stream, *ty, &stack, &ids, &shared, &gate_y, 0, *shape, false, stride,
            );
            stream.synchronize().expect("drain");
            let gate_bytes = testkit::read_bytes(&ctx, &gate_y, y_bytes);
            for (slot, id) in IDS.iter().enumerate() {
                let want = dense_slot(&ctx, &stream, *ty, &stack, &shared, *shape, *id as usize, 0);
                let got = &gate_bytes[slot * stride * 4..slot * stride * 4 + rows * 4];
                check_rel_rms(
                    &format!("{ty:?} {shape:?} slot {slot} (gate, shared x)"),
                    &bytes_to_f32(got),
                    &bytes_to_f32(&want),
                    rows,
                    rows,
                    1,
                );
                // The up half of every slot is still the fill: the gate launch wrote only rows.
                for byte in &gate_bytes[slot * stride * 4 + rows * 4..(slot + 1) * stride * 4] {
                    assert_eq!(*byte, 0xAA, "{ty:?} gate launch wrote into the up half");
                }
            }
            let up_y = testkit::upload_filled(&ctx, 0x55, y_bytes);
            expert_launch(
                &ctx,
                &stream,
                *ty,
                &stack,
                &ids,
                &per_slot,
                &up_y,
                rows * 4,
                *shape,
                true,
                stride,
            );
            stream.synchronize().expect("drain");
            let up_bytes = testkit::read_bytes(&ctx, &up_y, y_bytes);
            for (slot, id) in IDS.iter().enumerate() {
                let want = dense_slot(
                    &ctx,
                    &stream,
                    *ty,
                    &stack,
                    &per_slot,
                    *shape,
                    *id as usize,
                    slot,
                );
                let got = &up_bytes[slot * stride * 4 + rows * 4..slot * stride * 4 + 2 * rows * 4];
                check_rel_rms(
                    &format!("{ty:?} {shape:?} slot {slot} (up, per-slot x)"),
                    &bytes_to_f32(got),
                    &bytes_to_f32(&want),
                    rows,
                    rows,
                    1,
                );
            }
        }
    }
}

/// Decodes packed little-endian f32 bytes into floats.
fn bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The routed-expert matvec takes every type. For each of the 19 kernel formats, the default route
/// (`ExpertKernel::of`) matches the f64 product of the host-dequantized weights with the q8_1
/// activations. The window kernel also matches that product for every format it serves.
#[test]
fn expert_matvec_takes_every_type() {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::{CASES, fixture};
    if !testkit::device_present("expert_matvec_takes_every_type") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows) = (512_usize, 64_usize);
    for (seed, (ty, gguf)) in CASES.into_iter().enumerate() {
        let (blocks, _) = fixture(ty, rows * N_EXPERT, k, 0, 0x5eed + seed as u32);
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 7 % 29) as f32 - 14.0) / 11.0)
            .collect();
        let stack = testkit::upload_bytes(&ctx, &blocks);
        let ids = ids_buffer(&ctx, &IDS);
        let x_dev = testkit::upload_f32(&ctx, &x);
        let x_bytes = q8_1_bytes(k, 1).expect("size");
        let x_q8 = testkit::upload_filled(&ctx, 0xAA, x_bytes);
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x_dev.range(0, k * 4).expect("x"),
                y: x_q8.range(0, x_bytes).expect("x_q8"),
                k,
                ncols: 1,
            },
        )
        .expect("quantize");
        let y_bytes = N_USED * rows * 4;
        let run = |kernel| {
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_expert_on(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: stack.range(0, blocks.len()).expect("stack"),
                    ids: ids.range(0, N_USED * 4).expect("ids"),
                    x_q8: x_q8.range(0, x_bytes).expect("x_q8"),
                    x_per_slot: false,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert: N_EXPERT,
                    n_used: N_USED,
                    glu_gate: None,
                },
                kernel,
            )
            .unwrap_or_else(|err| panic!("{ty:?} {kernel:?}: {err:?}"));
            stream.synchronize().expect("drain");
            bytes_to_f32(&testkit::read_bytes(&ctx, &y, y_bytes))
        };
        let q8 = testkit::read_bytes(&ctx, &x_q8, x_bytes);
        let xq: Vec<f64> = (0..k)
            .map(|i| {
                let block = &q8[(i / 32) * 36..];
                let d = testkit::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                f64::from(d) * f64::from(block[4 + i % 32] as i8)
            })
            .collect();
        let weights = crate::weights::dequantize(gguf, &blocks).expect("dequantize");
        let default_kernel = ExpertKernel::of(ty);
        let primary = run(default_kernel);
        let window = (default_kernel == ExpertKernel::InHouse
            && !matches!(
                ty,
                QuantType::Q4K | QuantType::Q50 | QuantType::Q6K | QuantType::Q80
            ))
        .then(|| run(ExpertKernel::Window));
        for (slot, &id) in IDS.iter().enumerate() {
            for row in 0..rows {
                let w = &weights[(id as usize * rows + row) * k..][..k];
                let (quantized_sum, abs) =
                    w.iter().zip(&xq).fold((0.0, 0.0), |(s, a), (&w, &x)| {
                        (s + f64::from(w) * x, a + (f64::from(w) * x).abs())
                    });
                let bound = 1e-4 * abs + 1e-6;
                let got = f64::from(primary[slot * rows + row]);
                assert!(
                    (got - quantized_sum).abs() <= bound,
                    "{ty:?} slot {slot} row {row}: {default_kernel:?} {got} vs {quantized_sum} (bound {bound})"
                );
                if let Some(window) = &window {
                    let other = f64::from(window[slot * rows + row]);
                    assert!(
                        (other - quantized_sum).abs() <= bound,
                        "{ty:?} slot {slot} row {row}: window {other} vs {quantized_sum} (bound {bound})"
                    );
                }
            }
        }
    }
}

#[test]
fn matvec_expert_follows_the_device_ids() {
    if !testkit::device_present("matvec_expert_follows_the_device_ids") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ty = QuantType::Q4K;
    let shape = GATE_UP;
    let (_, rows) = shape;
    let (stack, ids, shared, _) = stack_rig(&ctx, &stream, ty, shape, 0x8100_0001);
    let y_bytes = rows * N_USED * 4;
    let eager = |ids: &DeviceBuffer| {
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        expert_launch(
            &ctx, &stream, ty, &stack, ids, &shared, &y, 0, shape, false, rows,
        );
        stream.synchronize().expect("drain");
        testkit::read_bytes(&ctx, &y, y_bytes)
    };
    // Two eager launches with the ids rewritten in between follow the new word.
    let before = eager(&ids);
    let rotated: [i32; N_USED] = [9, 1, 15, 7, 3, 3, 0, 15];
    let ids2 = ids_buffer(&ctx, &rotated);
    let after = eager(&ids2);
    for (slot, id) in rotated.iter().enumerate() {
        let want = single_expert_slot(&ctx, &stream, ty, &stack, &shared, shape, *id, 0);
        assert_eq!(
            &after[slot * rows * 4..(slot + 1) * rows * 4],
            want.as_slice(),
            "eager slot {slot} did not follow the new id"
        );
        assert_ne!(
            &before[slot * rows * 4..(slot + 1) * rows * 4],
            want.as_slice(),
            "slot {slot} id did not change"
        );
    }
    // Captured: the replay follows a rewritten ids word, one kernel node.
    let cap_y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
    let plan = CapturePlan {
        pins: &[],
        holds: Vec::new(),
    };
    let launch = || -> Result<(), crate::EngError> {
        expert_launch(
            &ctx, &stream, ty, &stack, &ids2, &shared, &cap_y, 0, shape, false, rows,
        );
        Ok(())
    };
    let (graph, ()) = ctx.capture(&stream, plan, launch).expect("capture");
    assert_eq!(graph.nodes(), 1, "one expert kernel node");
    // The captured graph reads the ids from ids2's address, so the replay follows words
    // rewritten into that same buffer.
    let rotated_again: [i32; N_USED] = [15, 0, 1, 9, 7, 15, 3, 3];
    let rotated_bytes: Vec<u8> = rotated_again
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .collect();
    ids2.write_at(&stream, 0, &rotated_bytes)
        .expect("rewrite ids");
    graph.launch(&stream).expect("replay");
    stream.synchronize().expect("drain");
    let replay = testkit::read_bytes(&ctx, &cap_y, y_bytes);
    for (slot, id) in rotated_again.iter().enumerate() {
        let want = single_expert_slot(&ctx, &stream, ty, &stack, &shared, shape, *id, 0);
        assert_eq!(
            &replay[slot * rows * 4..(slot + 1) * rows * 4],
            want.as_slice(),
            "replay slot {slot} did not follow the rewritten id"
        );
    }
}

fn check_out_of_range_ids(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    shape: (usize, usize),
    (per_slot, seed): (bool, u64),
) {
    let (_, rows) = shape;
    let (stack, _, shared, per_slot_x) = stack_rig(ctx, stream, ty, shape, seed);
    let x = if per_slot { &per_slot_x } else { &shared };
    // The router writes -1 only on a faulted row; n_expert itself is the other edge.
    let bad: [i32; N_USED] = [-1, 4, 15, N_EXPERT as i32, 2, 8, 0, 11];
    let ids = ids_buffer(ctx, &bad);
    let y_bytes = rows * N_USED * 4;
    let y = testkit::upload_filled(ctx, 0xAA, y_bytes);
    expert_launch(
        ctx, stream, ty, &stack, &ids, x, &y, 0, shape, per_slot, rows,
    );
    stream.synchronize().expect("drain");
    let got = testkit::read_bytes(ctx, &y, y_bytes);
    for (slot, id) in bad.iter().enumerate() {
        let slot_bytes = &got[slot * rows * 4..(slot + 1) * rows * 4];
        if *id < 0 || *id as usize >= N_EXPERT {
            for (wi, word) in slot_bytes.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(
                    u32::from_le_bytes(*word),
                    NAN_BITS,
                    "{ty:?} {shape:?} slot {slot} (id {id}) row {wi} is not the quiet NaN"
                );
            }
        } else {
            let col = if per_slot { slot } else { 0 };
            let want = single_expert_slot(ctx, stream, ty, &stack, x, shape, *id, col);
            assert_eq!(
                slot_bytes,
                want.as_slice(),
                "{ty:?} {shape:?} valid slot {slot} changed"
            );
        }
    }
}

/// The gate/up shape (k 2048, one row per block) and the production Q4_K down shape (k 512, 2048
/// rows, per-slot x). The down shape's K loop is shorter than one block iteration, so the launch is
/// the small-k path with several rows per block. The NaN loop of the guard writes several rows
/// there. A loop that writes row 0 only fails.
#[test]
fn matvec_expert_ids_out_of_range_are_documented() {
    if !testkit::device_present("matvec_expert_ids_out_of_range_are_documented") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    check_out_of_range_ids(&ctx, &stream, QuantType::Q6K, GATE_UP, (false, 0x8200_0001));
    check_out_of_range_ids(&ctx, &stream, QuantType::Q4K, DOWN, (true, 0x8200_0002));
}

#[derive(Clone, Copy)]
enum YIn {
    Own,
    Stack,
    Ids,
    X,
}

#[derive(Clone, Copy)]
struct Spec {
    k: usize,
    rows: usize,
    n_expert: usize,
    n_used: usize,
    y_slot_stride: usize,
    x_per_slot: bool,
    stack: (usize, usize),
    ids: (usize, usize),
    x: (usize, usize),
    y: (usize, usize),
    y_in: YIn,
    stack_of: Owner,
    ids_of: Owner,
    stream_of: Owner,
}

/// Q4_K, k 768 (three blocks, padded to 1024), 16 experts of 64 rows, 8 used slots. The
/// `[slot][gate|up]` stride is 128 floats, with one shared activation row.
const STACK_NEED: usize = 16 * 64 * 3 * 144;
const IDS_NEED: usize = 8 * 4;
const X_ROW: usize = 32 * 36;
const Y_NEED: usize = (7 * 128 + 64) * 4;
const VALID: Spec = Spec {
    k: 768,
    rows: 64,
    n_expert: 16,
    n_used: 8,
    y_slot_stride: 128,
    x_per_slot: false,
    stack: (0, STACK_NEED),
    ids: (0, IDS_NEED),
    x: (0, X_ROW),
    y: (0, Y_NEED),
    y_in: YIn::Own,
    stack_of: Owner::Own,
    ids_of: Owner::Own,
    stream_of: Owner::Own,
};

/// The rig buffers are larger than the call needs, so a case can offset, shorten or overlap a range.
const STACK_BUFFER: usize = STACK_NEED + 8192;
const SMALL_BUFFER: usize = 16_384;

struct RefusalRig {
    stream: DeviceStream,
    stack: DeviceBuffer,
    ids: DeviceBuffer,
    x: DeviceBuffer,
    y: DeviceBuffer,
    ctx: CudaContext,
}

struct OtherContext {
    stream: DeviceStream,
    stack: DeviceBuffer,
    ids: DeviceBuffer,
    _ctx: CudaContext,
}

fn padded_ids(ctx: &CudaContext, ids: &[i32], total: usize) -> DeviceBuffer {
    let mut bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    bytes.resize(total, 0);
    testkit::upload_bytes(ctx, &bytes)
}

fn attempt(rig: &RefusalRig, other: &OtherContext, spec: Spec) -> Result<(), EngError> {
    let stack_buffer = match spec.stack_of {
        Owner::Own => &rig.stack,
        Owner::Other => &other.stack,
    };
    let ids_buffer = match spec.ids_of {
        Owner::Own => &rig.ids,
        Owner::Other => &other.ids,
    };
    let y_buffer = match spec.y_in {
        YIn::Own => &rig.y,
        YIn::Stack => &rig.stack,
        YIn::Ids => &rig.ids,
        YIn::X => &rig.x,
    };
    let stream = match spec.stream_of {
        Owner::Own => &rig.stream,
        Owner::Other => &other.stream,
    };
    rig.ctx.matvec_expert(
        stream,
        ExpertMatvecCall {
            ty: QuantType::Q4K,
            w_stack: stack_buffer.range(spec.stack.0, spec.stack.1)?,
            ids: ids_buffer.range(spec.ids.0, spec.ids.1)?,
            x_q8: rig.x.range(spec.x.0, spec.x.1)?,
            x_per_slot: spec.x_per_slot,
            y: y_buffer.range(spec.y.0, spec.y.1)?,
            y_slot_stride: spec.y_slot_stride,
            k: spec.k,
            rows: spec.rows,
            n_expert: spec.n_expert,
            n_used: spec.n_used,
            glu_gate: None,
        },
    )
}

#[test]
fn matvec_expert_rejects_unsound_calls_before_launching() {
    if !testkit::device_present("matvec_expert_rejects_unsound_calls_before_launching") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let rig = RefusalRig {
        stream: ctx.stream().expect("stream"),
        stack: testkit::upload_filled(&ctx, 0, STACK_BUFFER),
        ids: padded_ids(&ctx, &[3, 15, 0, 9, 1, 2, 4, 5], 8192),
        x: testkit::upload_filled(&ctx, 0, SMALL_BUFFER),
        y: testkit::upload_filled(&ctx, 0xAB, 8192),
        ctx,
    };
    let other_ctx = CudaContext::new().expect("second context");
    let other = OtherContext {
        stream: other_ctx.stream().expect("stream of the other context"),
        stack: testkit::upload_filled(&other_ctx, 0, STACK_BUFFER),
        ids: padded_ids(&other_ctx, &[3, 15, 0, 9, 1, 2, 4, 5], 8192),
        _ctx: other_ctx,
    };
    let cases: [(&str, &str, Spec); 30] = [
        (
            "k off the Q4_K grid",
            "needs k as a multiple of",
            Spec { k: 700, ..VALID },
        ),
        ("k 0", "needs k as a multiple of", Spec { k: 0, ..VALID }),
        (
            "no rows",
            "rows and experts above zero",
            Spec { rows: 0, ..VALID },
        ),
        (
            "no experts",
            "rows and experts above zero",
            Spec {
                n_expert: 0,
                ..VALID
            },
        ),
        (
            "no used slots",
            "used slots, got 0",
            Spec { n_used: 0, ..VALID },
        ),
        (
            "thirty-three used slots",
            "used slots, got 33",
            Spec {
                n_used: 33,
                n_expert: 40,
                ..VALID
            },
        ),
        (
            "more used slots than experts",
            "takes 1 to 4 used slots",
            Spec {
                n_expert: 4,
                ..VALID
            },
        ),
        (
            "y stride below rows",
            "is below the 64 rows",
            Spec {
                y_slot_stride: 63,
                ..VALID
            },
        ),
        (
            "rows * n_expert overflows",
            "size overflows",
            Spec {
                rows: (usize::MAX / 8) & !3,
                y_slot_stride: (usize::MAX / 8) & !3,
                ..VALID
            },
        ),
        (
            "stack one block short",
            "w_stack range holds",
            Spec {
                stack: (0, STACK_NEED - 144),
                ..VALID
            },
        ),
        (
            "stack misaligned by 2",
            "w_stack range starts at offset",
            Spec {
                stack: (2, STACK_NEED),
                ..VALID
            },
        ),
        (
            "ids one int short",
            "ids range holds",
            Spec {
                ids: (0, IDS_NEED - 4),
                ..VALID
            },
        ),
        (
            "ids misaligned by 2",
            "ids range starts at offset",
            Spec {
                ids: (2, IDS_NEED),
                ..VALID
            },
        ),
        (
            "x one byte short",
            "x_q8 range holds",
            Spec {
                x: (0, X_ROW - 1),
                ..VALID
            },
        ),
        (
            "x unpadded: 24 blocks",
            "x_q8 range holds",
            Spec {
                x: (0, 24 * 36),
                ..VALID
            },
        ),
        (
            "per-slot x with the shared size",
            "x_q8 range holds",
            Spec {
                x_per_slot: true,
                ..VALID
            },
        ),
        (
            "x misaligned by 1",
            "x_q8 range starts at offset",
            Spec {
                x: (1, X_ROW),
                ..VALID
            },
        ),
        (
            "y without the rows of the last slot (A2)",
            "y range holds",
            Spec {
                y: (0, 7 * 128 * 4),
                ..VALID
            },
        ),
        (
            "y one float short",
            "y range holds",
            Spec {
                y: (0, Y_NEED - 4),
                ..VALID
            },
        ),
        (
            "y packed to rows instead of the stride",
            "y range holds",
            Spec {
                y: (0, 8 * 64 * 4),
                ..VALID
            },
        ),
        (
            "y misaligned by 2",
            "y range starts at offset",
            Spec {
                y: (2, Y_NEED),
                ..VALID
            },
        ),
        (
            "y over the stack",
            "y and w_stack ranges overlap",
            Spec {
                y: (4096, Y_NEED),
                y_in: YIn::Stack,
                ..VALID
            },
        ),
        (
            "y over the end of the stack",
            "y and w_stack ranges overlap",
            Spec {
                y: (STACK_NEED - 4, Y_NEED),
                y_in: YIn::Stack,
                ..VALID
            },
        ),
        (
            "y over the ids",
            "y and ids ranges overlap",
            Spec {
                y: (16, Y_NEED),
                y_in: YIn::Ids,
                ..VALID
            },
        ),
        (
            "y over the last id word",
            "y and ids ranges overlap",
            Spec {
                y: (28, Y_NEED),
                y_in: YIn::Ids,
                ..VALID
            },
        ),
        (
            "y over x",
            "y and x_q8 ranges overlap",
            Spec {
                y: (1024, Y_NEED),
                y_in: YIn::X,
                ..VALID
            },
        ),
        (
            "y over the seventh per-slot activation row",
            "y and x_q8 ranges overlap",
            Spec {
                x_per_slot: true,
                x: (0, 8 * X_ROW),
                y: (7 * X_ROW, Y_NEED),
                y_in: YIn::X,
                ..VALID
            },
        ),
        (
            "stack of another context",
            "buffer belongs",
            Spec {
                stack_of: Owner::Other,
                ..VALID
            },
        ),
        (
            "ids of another context",
            "buffer belongs",
            Spec {
                ids_of: Owner::Other,
                ..VALID
            },
        ),
        (
            "a stream of another context",
            "stream belongs",
            Spec {
                stream_of: Owner::Other,
                ..VALID
            },
        ),
    ];
    for (case, needle, spec) in cases {
        assert_bad_request(attempt(&rig, &other, spec), case, needle);
    }
    rig.stream.synchronize().expect("drain");
    let untouched = testkit::read_bytes(&rig.ctx, &rig.y, 8192);
    assert!(untouched.iter().all(|&byte| byte == 0xAB), "y untouched");
    rig.ctx
        .ensure_usable()
        .expect("the refusals leave the backend usable");
    attempt(&rig, &other, VALID).expect("the valid call launches");
    rig.stream.synchronize().expect("drain");
    let written = testkit::read_bytes(&rig.ctx, &rig.y, Y_NEED);
    let words: Vec<u32> = written
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if let Err(why) = check_stride_layout(&words, VALID.n_used, VALID.y_slot_stride, VALID.rows) {
        panic!("{why}");
    }
}

/// The poison word of the unsound-call rig (`y` is filled with 0xAB bytes).
const POISON: u32 = 0xABAB_ABAB;

/// Footprint check: the `rows` live f32 words of every slot differ from the poison word and
/// the `stride - rows` gap words between slots keep it. Pure, so its own test can prove it is
/// not vacuous (`the_stride_layout_check_catches_an_unwritten_slot_and_an_overwritten_gap`).
fn check_stride_layout(
    words: &[u32],
    n_used: usize,
    stride: usize,
    rows: usize,
) -> Result<(), String> {
    for slot in 0..n_used {
        let first = slot * stride;
        let live = words.get(first..first + rows).ok_or_else(|| {
            format!(
                "slot {slot}: the live rows lie outside the {} words",
                words.len()
            )
        })?;
        if live.contains(&POISON) {
            return Err(format!(
                "the valid call left a live row of slot {slot} unwritten"
            ));
        }
        let gap = words
            .get(first + rows..(first + stride).min(words.len()))
            .unwrap_or(&[]);
        if gap.iter().any(|&word| word != POISON) {
            return Err(format!(
                "the valid call overwrote the stride gap of slot {slot}"
            ));
        }
    }
    Ok(())
}

#[test]
fn the_stride_layout_check_catches_an_unwritten_slot_and_an_overwritten_gap() {
    let (n_used, stride, rows) = (3, 8, 5);
    let mut good = vec![POISON; (n_used - 1) * stride + rows];
    for slot in 0..n_used {
        for row in 0..rows {
            good[slot * stride + row] = 0x3F80_0000 + (slot * rows + row) as u32;
        }
    }
    assert_eq!(check_stride_layout(&good, n_used, stride, rows), Ok(()));
    let mut unwritten = good.clone();
    unwritten[stride + 2] = POISON;
    assert!(
        check_stride_layout(&unwritten, n_used, stride, rows)
            .unwrap_err()
            .contains("slot 1 unwritten")
    );
    let mut overwritten = good.clone();
    overwritten[rows] = 0x3F80_0000;
    assert!(
        check_stride_layout(&overwritten, n_used, stride, rows)
            .unwrap_err()
            .contains("stride gap of slot 0")
    );
    assert!(check_stride_layout(&good[..stride], n_used, stride, rows).is_err());
}

/// The expert matvec bandwidth bench (timing only). Run on the device with `--ignored`.
///
/// The serve section marks attributed ~35 GB/s to the expert matvec against ~82 GB/s for the
/// dense one. However, the dense bench shapes are Q8_0 while the expert stacks are Q4_K, so the
/// pair mixed kernel types. This bench measures the REAL moe shapes: Q4_K gate/up (k 2048, rows
/// 512, shared x) and down (k 512, rows 2048, per-slot x). It uses 8 of 16 experts and compares
/// them against a dense Q4_K launch reading the same weight bytes. Thus the only difference is the
/// type and the ids scatter. GB/s counts the weight bytes the
/// launch reads (n_used x rows x row bytes). Cold means the launch alone right after a 68 MB
/// dense matvec that evicts the L2. That matches the serving state, since the stacks are not
/// touched between tokens.
#[test]
#[ignore = "the expert matvec bench: timing only, run on the device with --ignored"]
fn the_expert_matvec_bandwidth_bench() {
    if !testkit::device_present("the_expert_matvec_bandwidth_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (warm_iters, cold_iters) = if cfg!(debug_assertions) {
        (8, 2)
    } else {
        (200, 9)
    };

    // The L2 flush: a dense Q8_0 matvec streaming 64k rows of k 1024 (68 MB).
    let (flush_k, flush_rows) = (1024_usize, 64_000_usize);
    let flush_w_bytes = QuantType::Q80
        .weight_bytes(flush_rows, flush_k)
        .expect("size");
    let (flush_w, flush_x, flush_y) = (
        testkit::upload_filled(&ctx, 0x5A, flush_w_bytes),
        testkit::upload_filled(&ctx, 0x5A, q8_1_bytes(flush_k, 1).expect("size")),
        testkit::upload_filled(&ctx, 0x5A, flush_rows * 4),
    );
    let flush = || {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q80,
                w: flush_w.range(0, flush_w_bytes).expect("flush w"),
                x_q8: flush_x
                    .range(0, q8_1_bytes(flush_k, 1).expect("size"))
                    .expect("flush x"),
                y: flush_y.range(0, flush_rows * 4).expect("flush y"),
                k: flush_k,
                rows: flush_rows,
                ncols: 1,
            },
        )
        .expect("flush matvec");
    };

    println!(
        "warm = {warm_iters} launches between two events; cold = one launch timed alone \
             right after the 68 MB flush (L2 evicted); GB/s counts the weight bytes read"
    );
    println!("shape                          warm_us  cold_us   GB/s_warm GB/s_cold");

    // The expert rows: (name, k, rows, x_per_slot). The stack rig uploads 16 experts, 8 used.
    let expert_shapes: [(&str, usize, usize, bool); 2] = [
        ("gate/up 2048x512 shared", 2048, 512, false),
        ("down 512x2048 per-slot", 512, 2048, true),
    ];
    for (name, k, rows, per_slot) in expert_shapes {
        let (stack, ids, shared, per_slot_x) = stack_rig(
            &ctx,
            &stream,
            QuantType::Q4K,
            (k, rows),
            0xB000_0000 + rows as u64,
        );
        let x = if per_slot { &per_slot_x } else { &shared };
        let x_bytes = q8_1_bytes(k, if per_slot { N_USED } else { 1 }).expect("size");
        let y_bytes = N_USED * rows * 4;
        let y = nan_filled(&ctx, y_bytes);
        let launch = || {
            ctx.matvec_expert(
                &stream,
                ExpertMatvecCall {
                    ty: QuantType::Q4K,
                    w_stack: stack
                        .range(
                            0,
                            QuantType::Q4K
                                .weight_bytes(rows * N_EXPERT, k)
                                .expect("size"),
                        )
                        .expect("stack"),
                    glu_gate: None,
                    ids: ids.range(0, N_USED * 4).expect("ids"),
                    x_q8: x.range(0, x_bytes).expect("x"),
                    x_per_slot: per_slot,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert: N_EXPERT,
                    n_used: N_USED,
                },
            )
            .expect("expert matvec");
        };
        let warm_us = bench(&ctx, &stream, warm_iters, &launch);
        let mut cold = Vec::new();
        for _ in 0..cold_iters {
            flush();
            let start = ctx.bench_mark(&stream).expect("start");
            launch();
            let end = ctx.bench_mark(&stream).expect("end");
            stream.synchronize().expect("drain");
            cold.push(ctx.bench_elapsed_ms(start, end).expect("elapsed") * 1000.0);
            ctx.bench_destroy(start).expect("destroy");
            ctx.bench_destroy(end).expect("destroy");
        }
        cold.sort_by(|a, b| a.total_cmp(b));
        let cold_us = cold[cold.len() / 2];
        let read_bytes =
            N_USED as f64 * rows as f64 * QuantType::Q4K.weight_bytes(1, k).expect("size") as f64;
        println!(
            "{name:30} {warm_us:8.1} {cold_us:8.1} {:9.0} {:9.0}",
            read_bytes / (warm_us as f64 * 1000.0),
            read_bytes / (cold_us as f64 * 1000.0)
        );
    }

    // The dense comparators: a contiguous Q4_K w of the SAME total bytes the expert launch
    // reads (8 x rows), so warm/cold and GB/s compare like for like.
    for (name, k, rows) in [
        ("dense Q4K 2048x4096", 2048_usize, 4096_usize),
        ("dense Q4K 512x16384", 512, 16384),
    ] {
        let mut rng = testkit::Rng::new(0xC000_0000 + rows as u64);
        let w_bytes = QuantType::Q4K.weight_bytes(rows, k).expect("size");
        let w = testkit::upload_bytes(
            &ctx,
            &reference::build_weight(QuantType::Q4K, rows, k, &mut rng),
        );
        let x: Vec<f32> = (0..k).map(|_| (rng.normal() as f32) * 0.05).collect();
        let x_dev = testkit::upload_f32(&ctx, &x);
        let x_q8 = testkit::upload_filled(&ctx, 0xAA, q8_1_bytes(k, 1).expect("size"));
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x_dev.range(0, x.len() * 4).expect("x"),
                y: x_q8.range(0, q8_1_bytes(k, 1).expect("size")).expect("y"),
                k,
                ncols: 1,
            },
        )
        .expect("quantize");
        stream.synchronize().expect("drain");
        let y_bytes = rows * 4;
        let y = nan_filled(&ctx, y_bytes);
        let launch = || {
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty: QuantType::Q4K,
                    w: w.range(0, w_bytes).expect("w"),
                    x_q8: x_q8.range(0, q8_1_bytes(k, 1).expect("size")).expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols: 1,
                },
            )
            .expect("dense matvec");
        };
        let warm_us = bench(&ctx, &stream, warm_iters, &launch);
        let mut cold = Vec::new();
        for _ in 0..cold_iters {
            flush();
            let start = ctx.bench_mark(&stream).expect("start");
            launch();
            let end = ctx.bench_mark(&stream).expect("end");
            stream.synchronize().expect("drain");
            cold.push(ctx.bench_elapsed_ms(start, end).expect("elapsed") * 1000.0);
            ctx.bench_destroy(start).expect("destroy");
            ctx.bench_destroy(end).expect("destroy");
        }
        cold.sort_by(|a, b| a.total_cmp(b));
        let cold_us = cold[cold.len() / 2];
        let read_bytes = w_bytes as f64;
        println!(
            "{name:30} {warm_us:8.1} {cold_us:8.1} {:9.0} {:9.0}",
            read_bytes / (warm_us as f64 * 1000.0),
            read_bytes / (cold_us as f64 * 1000.0)
        );
    }
}

/// Decode expert shapes on IQ4_NL stacks (timing only). Compares the shared MoE block's packed f32
/// GEMVs against the q8_1 window matvec, in-house sub-warp matvec, and exact f32 twin. Uses 8 of
/// 128 experts, with gate/up k 2304 rows 2304 and down k 1152 rows 2304.
#[test]
#[ignore = "timing only, run on the device with --ignored"]
fn inkling_iq4nl_expert_paths_bench() {
    use crate::kernels::cuda::resident::dense_gemv::{
        DenseDtype, GgufMoeCall, GgufMoePicks, GgufMoeShape, GgufMoeWeights,
    };
    use crate::kernels::cuda::resident::matvec_gguf_f32::ExpertF32Call;
    use crate::weights::GgufType;
    if !testkit::device_present("inkling_iq4nl_expert_paths_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (hidden, middle, experts, used) = (2304_usize, 1152_usize, 128_usize, 8_usize);
    let ty = QuantType::Iq4Nl;
    let gate_bytes = ty.weight_bytes(2 * middle * experts, hidden).expect("size");
    let down_bytes = ty.weight_bytes(hidden * experts, middle).expect("size");
    let gate = testkit::upload_filled(&ctx, 0x3C, gate_bytes);
    let down = testkit::upload_filled(&ctx, 0x3C, down_bytes);
    let ids = ids_buffer(&ctx, &[0, 17, 33, 50, 64, 81, 99, 127]);
    let ones = |n: usize| testkit::upload_f32(&ctx, &vec![1.0_f32; n]);
    let (weights, gate_scales, down_scales) = (ones(used), ones(experts), ones(experts));
    let x = testkit::upload_f32(&ctx, &vec![0.01_f32; hidden]);
    let shape = GgufMoeShape {
        hidden,
        middle,
        experts,
    };
    let scratch_bytes = shape.scratch_bytes(used).expect("scratch");
    let scratch = testkit::upload_filled(&ctx, 0, scratch_bytes);
    let y = testkit::upload_filled(&ctx, 0, hidden * 4);
    let dtype = DenseDtype::PackedGguf(GgufType::Iq4Nl);
    let read = (ty.weight_bytes(2 * middle, hidden).expect("size")
        + ty.weight_bytes(hidden, middle).expect("size")) as f64
        * used as f64;

    let (flush_k, flush_rows) = (1024_usize, 64_000_usize);
    let flush_w_bytes = QuantType::Q80
        .weight_bytes(flush_rows, flush_k)
        .expect("size");
    let (flush_w, flush_x, flush_y) = (
        testkit::upload_filled(&ctx, 0x5A, flush_w_bytes),
        testkit::upload_filled(&ctx, 0x5A, q8_1_bytes(flush_k, 1).expect("size")),
        testkit::upload_filled(&ctx, 0x5A, flush_rows * 4),
    );
    let flush = || {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q80,
                w: flush_w.range(0, flush_w_bytes).expect("flush w"),
                x_q8: flush_x
                    .range(0, q8_1_bytes(flush_k, 1).expect("size"))
                    .expect("x"),
                y: flush_y.range(0, flush_rows * 4).expect("flush y"),
                k: flush_k,
                rows: flush_rows,
                ncols: 1,
            },
        )
        .expect("flush matvec");
    };
    let report = |name: &str, launch: &dyn Fn()| {
        let warm = bench(&ctx, &stream, 200, launch);
        let mut cold = Vec::new();
        for _ in 0..15 {
            flush();
            let start = ctx.bench_mark(&stream).expect("start");
            launch();
            let end = ctx.bench_mark(&stream).expect("end");
            stream.synchronize().expect("drain");
            cold.push(ctx.bench_elapsed_ms(start, end).expect("elapsed") * 1000.0);
            ctx.bench_destroy(start).expect("destroy");
            ctx.bench_destroy(end).expect("destroy");
        }
        cold.sort_by(|a, b| a.total_cmp(b));
        let cold = cold[cold.len() / 2];
        println!(
            "{name:34} warm {warm:7.1} us {:5.0} GB/s  cold {cold:7.1} us {:5.0} GB/s",
            read / (f64::from(warm) * 1000.0),
            read / (f64::from(cold) * 1000.0)
        );
    };

    let moe = || {
        ctx.gguf_moe(
            &stream,
            GgufMoeCall {
                shape,
                dtypes: [dtype, dtype],
                caps: [100.0, 100.0],
                picks: GgufMoePicks::Device {
                    count: used,
                    ids: ids.range(0, used * 4).expect("ids"),
                    weights: weights.range(0, used * 4).expect("w"),
                    scales: [
                        gate_scales.range(0, experts * 4).expect("gs"),
                        down_scales.range(0, experts * 4).expect("ds"),
                    ],
                },
                weights: GgufMoeWeights::Stacks([
                    gate.range(0, gate_bytes).expect("gate"),
                    down.range(0, down_bytes).expect("down"),
                ]),
                x: x.range(0, hidden * 4).expect("x"),
                scratch: scratch.range(0, scratch_bytes).expect("scratch"),
                y: y.range(0, hidden * 4).expect("y"),
            },
        )
        .expect("gguf moe");
    };
    report("shared MoE block (packed f32)", &moe);

    let xq_bytes = q8_1_bytes(hidden, 1).expect("size");
    let mq_bytes = q8_1_bytes(middle, used).expect("size");
    let xq = testkit::upload_filled(&ctx, 0, xq_bytes);
    let mq = testkit::upload_filled(&ctx, 0, mq_bytes);
    let gu = testkit::upload_filled(&ctx, 0, used * 2 * middle * 4);
    let mid = testkit::upload_f32(&ctx, &vec![0.01_f32; used * middle]);
    let dn = testkit::upload_filled(&ctx, 0, used * hidden * 4);
    let q8 = |kernel| {
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x.range(0, hidden * 4).expect("x"),
                y: xq.range(0, xq_bytes).expect("xq"),
                k: hidden,
                ncols: 1,
            },
        )
        .expect("quantize x");
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: gate.range(0, gate_bytes).expect("gate"),
                ids: ids.range(0, used * 4).expect("ids"),
                x_q8: xq.range(0, xq_bytes).expect("xq"),
                x_per_slot: false,
                y: gu.range(0, used * 2 * middle * 4).expect("gu"),
                y_slot_stride: 2 * middle,
                k: hidden,
                rows: 2 * middle,
                n_expert: experts,
                n_used: used,
                glu_gate: None,
            },
            kernel,
        )
        .expect("gate up");
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: mid.range(0, used * middle * 4).expect("mid"),
                y: mq.range(0, mq_bytes).expect("mq"),
                k: middle,
                ncols: used,
            },
        )
        .expect("quantize middle");
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: down.range(0, down_bytes).expect("down"),
                ids: ids.range(0, used * 4).expect("ids"),
                x_q8: mq.range(0, mq_bytes).expect("mq"),
                x_per_slot: true,
                y: dn.range(0, used * hidden * 4).expect("dn"),
                y_slot_stride: hidden,
                k: middle,
                rows: hidden,
                n_expert: experts,
                n_used: used,
                glu_gate: None,
            },
            kernel,
        )
        .expect("down");
    };
    report("q8_1 window: quantize + gu + down", &|| {
        q8(ExpertKernel::Window)
    });
    report("q8_1 in-house expert: quantize + gu + down", &|| {
        q8(ExpertKernel::InHouse);
    });

    let exact = || {
        ctx.matvec_gguf_f32_expert(
            &stream,
            ExpertF32Call {
                ty,
                w_stack: gate.range(0, gate_bytes).expect("gate"),
                ids: ids.range(0, used * 4).expect("ids"),
                x: x.range(0, hidden * 4).expect("x"),
                x_per_slot: false,
                y: gu.range(0, used * 2 * middle * 4).expect("gu"),
                y_slot_stride: 2 * middle,
                k: hidden,
                rows: 2 * middle,
                n_expert: experts,
                n_used: used,
                glu_gate: None,
            },
        )
        .expect("gate up f32");
        ctx.matvec_gguf_f32_expert(
            &stream,
            ExpertF32Call {
                ty,
                w_stack: down.range(0, down_bytes).expect("down"),
                ids: ids.range(0, used * 4).expect("ids"),
                x: mid.range(0, used * middle * 4).expect("mid"),
                x_per_slot: true,
                y: dn.range(0, used * hidden * 4).expect("dn"),
                y_slot_stride: hidden,
                k: middle,
                rows: hidden,
                n_expert: experts,
                n_used: used,
                glu_gate: None,
            },
        )
        .expect("down f32");
    };
    report("f32 window twin: gu + down", &exact);
}

const INHOUSE_TYPES: [QuantType; 12] = [
    QuantType::Q4K,
    QuantType::Q50,
    QuantType::Q6K,
    QuantType::Q80,
    QuantType::Iq4Nl,
    QuantType::Q20,
    QuantType::Iq1S,
    QuantType::Iq2Xxs,
    QuantType::Iq2Xs,
    QuantType::Iq2S,
    QuantType::Iq3Xxs,
    QuantType::Iq4Xs,
];

/// Implemented in `matvec_expert_q.cu`. `IQ3_XXS` and `IQ4_XS` now default-route to `InHouse`,
/// while `IQ3_S` remains on `ExpertKernel::Window` until fused-GLU latency beats the window path.
const INHOUSE_CANDIDATE_TYPES: [QuantType; 3] =
    [QuantType::Iq3Xxs, QuantType::Iq3S, QuantType::Iq4Xs];

const WINDOW_EXPERT_TYPES: [QuantType; 6] = [
    QuantType::Q40,
    QuantType::Q5K,
    QuantType::Q3K,
    QuantType::Q2K,
    QuantType::Iq3S,
    QuantType::Iq1M,
];

fn quantize_test_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    x: &[f32],
    k: usize,
    ncols: usize,
) -> (DeviceBuffer, usize) {
    let x_dev = testkit::upload_f32(ctx, x);
    let bytes = q8_1_bytes(k, ncols).expect("q8_1 size");
    let out = testkit::upload_filled(ctx, 0xAA, bytes);
    ctx.quantize_q8_1(
        stream,
        QuantizeCall {
            x: x_dev.range(0, x.len() * 4).expect("x"),
            y: out.range(0, bytes).expect("y"),
            k,
            ncols,
        },
    )
    .expect("quantize");
    stream.synchronize().expect("drain");
    (out, bytes)
}

fn check_rel_rms(label: &str, got: &[f32], want: &[f32], stride: usize, rows: usize, slots: usize) {
    let mut sq_err = 0.0_f64;
    let mut sq_ref = 0.0_f64;
    for s in 0..slots {
        for r in 0..rows {
            let idx = s * stride + r;
            let g = f64::from(got[idx]);
            let w = f64::from(want[idx]);
            assert!(
                g.is_finite() && w.is_finite(),
                "{label}: non-finite at slot {s} row {r}: got {g} want {w}"
            );
            let d = g - w;
            sq_err += d * d;
            sq_ref += w * w;
        }
    }
    let rel_rms = sq_err.sqrt() / sq_ref.sqrt().max(1e-12);
    assert!(
        rel_rms <= 1e-4,
        "{label}: rel_rms {rel_rms:.3e} exceeds 1e-4"
    );
}

/// Host f64 reference for a routed-expert matvec (plain or fused SwiGLU), returning
/// `[n_used][stride]` floats.
#[allow(
    clippy::too_many_arguments,
    reason = "host reference helper mirroring expert launch arguments"
)]
fn host_expert_reference(
    ty: QuantType,
    w_bytes: &[u8],
    g_bytes: Option<&[u8]>,
    x_q8_bytes: &[u8],
    ids: &[i32],
    x_per_slot: bool,
    k: usize,
    rows: usize,
    stride: usize,
) -> Vec<f32> {
    let qrow = q8_1_bytes(k, 1).expect("qrow");
    let w_deq = crate::weights::dequantize(ty.gguf(), w_bytes).expect("dequantize w");
    let g_deq = g_bytes.map(|gb| crate::weights::dequantize(ty.gguf(), gb).expect("dequantize g"));
    let x_rows = if x_per_slot { ids.len() } else { 1 };
    let decoded_x: Vec<Vec<f64>> = (0..x_rows)
        .map(|row| {
            let q8 = &x_q8_bytes[row * qrow..(row + 1) * qrow];
            (0..k)
                .map(|i| {
                    let block = &q8[(i / 32) * 36..];
                    let d = testkit::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    f64::from(d) * f64::from(block[4 + i % 32] as i8)
                })
                .collect()
        })
        .collect();
    let dot_row = |deq: &[f32], id: usize, row: usize, x_idx: usize| -> f64 {
        let xq = &decoded_x[x_idx];
        let w = &deq[(id * rows + row) * k..][..k];
        w.iter().zip(xq).map(|(&wv, &xv)| f64::from(wv) * xv).sum()
    };
    let mut out = vec![0.0_f32; ids.len() * stride];
    for (slot, &id) in ids.iter().enumerate() {
        let x_idx = if x_per_slot { slot } else { 0 };
        for row in 0..rows {
            let up = dot_row(&w_deq, id as usize, row, x_idx);
            let val = match &g_deq {
                Some(gd) => {
                    let gate = dot_row(gd, id as usize, row, x_idx);
                    up * (gate / (1.0 + (-gate).exp()))
                }
                None => up,
            };
            out[slot * stride + row] = val as f32;
        }
    }
    out
}

fn verify_expert_matvec_modes(
    ctx: &CudaContext,
    stream: &DeviceStream,
    types: &[QuantType],
    kernel: ExpertKernel,
    (k, rows, stride): (usize, usize, usize),
    cases: &[(&str, bool, bool, u8)],
) {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    let ids = ids_buffer(ctx, &IDS);
    let x_shared_f32: Vec<f32> = (0..k)
        .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.01)
        .collect();
    let x_slot_f32: Vec<f32> = (0..N_USED * k)
        .map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01)
        .collect();
    let (x_shared, x_shared_bytes) = quantize_test_rows(ctx, stream, &x_shared_f32, k, 1);
    let (x_slot, x_slot_bytes) = quantize_test_rows(ctx, stream, &x_slot_f32, k, N_USED);
    let x_shared_host = testkit::read_bytes(ctx, &x_shared, x_shared_bytes);
    let x_slot_host = testkit::read_bytes(ctx, &x_slot, x_slot_bytes);

    let y_total = stride * N_USED * 4;
    let y_active = (stride * (N_USED - 1) + rows) * 4;
    for (ti, &ty) in types.iter().enumerate() {
        assert_eq!(ExpertKernel::of(ty), kernel, "{ty:?} kernel route mismatch");
        let (w_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, 0xA000 + ti as u32);
        let (g_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, 0xB000 + ti as u32);
        let w_stack = testkit::upload_bytes(ctx, &w_bytes);
        let g_stack = testkit::upload_bytes(ctx, &g_bytes);

        for &(tag, x_per_slot, has_gate, fill) in cases {
            let (x_buf, x_len, x_host) = if x_per_slot {
                (&x_slot, x_slot_bytes, &x_slot_host)
            } else {
                (&x_shared, x_shared_bytes, &x_shared_host)
            };
            let y = testkit::upload_filled(ctx, fill, y_total);
            ctx.matvec_expert_on(
                stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                    ids: ids.range(0, N_USED * 4).expect("ids"),
                    x_q8: x_buf.range(0, x_len).expect("x"),
                    x_per_slot,
                    y: y.range(0, y_active).expect("y"),
                    y_slot_stride: stride,
                    k,
                    rows,
                    n_expert: N_EXPERT,
                    n_used: N_USED,
                    glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
                },
                kernel,
            )
            .unwrap_or_else(|err| panic!("{ty:?} {tag} {kernel:?}: {err:?}"));
            stream.synchronize().expect("drain");
            let ours = testkit::read_bytes(ctx, &y, y_total);
            for slot in 0..N_USED {
                for &b in &ours[slot * stride * 4 + rows * 4..(slot + 1) * stride * 4] {
                    assert_eq!(b, fill, "{ty:?} {tag} slot {slot}: stride gap modified");
                }
            }
            let want = host_expert_reference(
                ty,
                &w_bytes,
                has_gate.then_some(g_bytes.as_slice()),
                x_host,
                &IDS,
                x_per_slot,
                k,
                rows,
                stride,
            );
            check_rel_rms(
                &format!("{ty:?} {tag} k={k}"),
                &bytes_to_f32(&ours),
                &want,
                stride,
                rows,
                N_USED,
            );
        }
    }
}

#[test]
fn inhouse_expert_matvec_matches_reference_across_all_default_types() {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    if !testkit::device_present("inhouse_expert_matvec_matches_reference_across_all_default_types")
    {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let cases = [
        ("shared", false, false, 0xAA_u8),
        ("per_slot", true, false, 0x55_u8),
        ("glu", false, true, 0xCC_u8),
    ];
    verify_expert_matvec_modes(
        &ctx,
        &stream,
        &INHOUSE_TYPES,
        ExpertKernel::InHouse,
        (512, 64, 64 + 37),
        &cases,
    );

    // Exercise the wider LanesPerRow=32 and LanesPerRow=16 dispatch arms on standard formats.
    let wide_cases: [(QuantType, usize, usize, usize, bool); 4] = [
        (QuantType::Q4K, 2048, 512, 8, true),
        (QuantType::Q80, 2048, 512, 8, false),
        (QuantType::Q50, 2560, 1088, 6, false),
        (QuantType::Q6K, 2560, 1088, 6, false),
    ];
    for (ci, (ty, wk, wrows, wused, has_gate)) in wide_cases.into_iter().enumerate() {
        let wn_exp = wused;
        let (w_bytes, _) = fixture(ty, wrows * wn_exp, wk, 0, 0xC000 + ci as u32);
        let g_bytes = has_gate.then(|| fixture(ty, wrows * wn_exp, wk, 0, 0xD000 + ci as u32).0);
        let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
        let g_stack = g_bytes.as_ref().map(|b| testkit::upload_bytes(&ctx, b));
        let wids_vec: Vec<i32> = (0..wused).map(|i| ((i * 5 + 1) % wn_exp) as i32).collect();
        let wids = ids_buffer(&ctx, &wids_vec);
        let wx: Vec<f32> = (0..wk)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.005)
            .collect();
        let (wx_q8, wx_bytes) = quantize_test_rows(&ctx, &stream, &wx, wk, 1);
        let wx_host = testkit::read_bytes(&ctx, &wx_q8, wx_bytes);
        let wy_bytes = wused * wrows * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, wy_bytes);
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: wids.range(0, wused * 4).expect("ids"),
                x_q8: wx_q8.range(0, wx_bytes).expect("x"),
                x_per_slot: false,
                y: y.range(0, wy_bytes).expect("y"),
                y_slot_stride: wrows,
                k: wk,
                rows: wrows,
                n_expert: wn_exp,
                n_used: wused,
                glu_gate: g_stack
                    .as_ref()
                    .map(|g| g.range(0, w_bytes.len()).expect("g")),
            },
            ExpertKernel::InHouse,
        )
        .unwrap_or_else(|err| panic!("wide {ty:?} InHouse: {err:?}"));
        stream.synchronize().expect("drain");
        let ours = bytes_to_f32(&testkit::read_bytes(&ctx, &y, wy_bytes));
        let want = host_expert_reference(
            ty,
            &w_bytes,
            g_bytes.as_deref(),
            &wx_host,
            &wids_vec,
            false,
            wk,
            wrows,
            wrows,
        );
        check_rel_rms(
            &format!("wide {ty:?} {wrows}x{wk} glu={has_gate}"),
            &ours,
            &want,
            wrows,
            wrows,
            wused,
        );
    }
}

#[test]
fn window_expert_fused_swiglu_matches_reference_across_all_window_types() {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    if !testkit::device_present(
        "window_expert_fused_swiglu_matches_reference_across_all_window_types",
    ) {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let cases = [
        ("shared", false, false, 0xAA_u8),
        ("per_slot", true, false, 0x55_u8),
        ("glu", false, true, 0xCC_u8),
    ];
    for shape in [(512, 64, 64 + 37), (2048, 96, 128)] {
        verify_expert_matvec_modes(
            &ctx,
            &stream,
            &WINDOW_EXPERT_TYPES,
            ExpertKernel::Window,
            shape,
            &cases,
        );
    }

    // Verify invalid expert id `-1` emits quiet NaN while valid slots retain exact values under glu_gate.
    let (k, rows, n_expert, n_used) = (2048_usize, 64_usize, 16_usize, 8_usize);
    let ids_vec: [i32; 8] = [-1, 0, 15, 3, 7, 11, 2, 16];
    let ids = ids_buffer(&ctx, &ids_vec);
    let x_f32: Vec<f32> = (0..k).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
    let (x_q8, x_bytes) = quantize_test_rows(&ctx, &stream, &x_f32, k, 1);
    let x_host = testkit::read_bytes(&ctx, &x_q8, x_bytes);
    let y_bytes = n_used * rows * 4;
    for (ti, &ty) in WINDOW_EXPERT_TYPES.iter().enumerate() {
        let (w_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xE100 + ti as u32);
        let (g_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xE200 + ti as u32);
        let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
        let g_stack = testkit::upload_bytes(&ctx, &g_bytes);
        let y = testkit::upload_filled(&ctx, 0x55, y_bytes);
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: ids.range(0, n_used * 4).expect("ids"),
                x_q8: x_q8.range(0, x_bytes).expect("x"),
                x_per_slot: false,
                y: y.range(0, y_bytes).expect("y"),
                y_slot_stride: rows,
                k,
                rows,
                n_expert,
                n_used,
                glu_gate: Some(g_stack.range(0, g_bytes.len()).expect("g")),
            },
            ExpertKernel::Window,
        )
        .unwrap_or_else(|err| panic!("invalid-id {ty:?}: {err:?}"));
        stream.synchronize().expect("drain");
        let got = bytes_to_f32(&testkit::read_bytes(&ctx, &y, y_bytes));
        for &bad_slot in &[0usize, 7usize] {
            assert!(
                got[bad_slot * rows..(bad_slot + 1) * rows]
                    .iter()
                    .all(|v| v.to_bits() == NAN_BITS),
                "{ty:?} bad slot {bad_slot} did not write quiet NaN"
            );
        }
        let valid_ids = &ids_vec[1..7];
        let want = host_expert_reference(
            ty,
            &w_bytes,
            Some(&g_bytes),
            &x_host,
            valid_ids,
            false,
            k,
            rows,
            rows,
        );
        check_rel_rms(
            &format!("window_valid_slots_{ty:?}"),
            &got[rows..7 * rows],
            &want,
            rows,
            rows,
            6,
        );
    }
}

/// Device microbenchmark comparing fused (`matvec_expert(glu_gate) + quantize_q8_1`) vs
/// unfused (`matvec_expert(gate) + matvec_expert(up) + swiglu_q8`) across all 6 `Window` formats.
#[test]
#[ignore = "device benchmark: prints Window fused vs unfused expert matvec latencies"]
fn bench_window_expert_fused_swiglu_vs_unfused() {
    use crate::kernels::cuda::resident::swiglu_q8::SwigluQ8Call;
    if !testkit::device_present("bench_window_expert_fused_swiglu_vs_unfused") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (n_expert, n_used, rows, k) = (128_usize, 8_usize, 768_usize, 2048_usize);
    let ids_vec: Vec<i32> = (0..n_used)
        .map(|i| ((i * 19 + 5) % n_expert) as i32)
        .collect();
    let ids = ids_buffer(&ctx, &ids_vec);
    let x_bytes = q8_1_bytes(k, 1).expect("x");
    let x = testkit::upload_filled(&ctx, 0x11, x_bytes);
    let act_bytes = n_used * rows * 4;
    let act = testkit::upload_filled(&ctx, 0, act_bytes);
    let gu_bytes = n_used * 2 * rows * 4;
    let gu = testkit::upload_filled(&ctx, 0, gu_bytes);
    let q8_out_bytes = q8_1_bytes(rows, n_used).expect("q8");
    let q8_out = testkit::upload_filled(&ctx, 0, q8_out_bytes);

    for ty in WINDOW_EXPERT_TYPES {
        let w_bytes = ty.weight_bytes(rows * n_expert, k).expect("w");
        let w = testkit::upload_filled(&ctx, 0x3C, w_bytes);
        let g = testkit::upload_filled(&ctx, 0x2A, w_bytes);

        let fused_us = bench(&ctx, &stream, 200, &|| {
            ctx.matvec_expert_on(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w.range(0, w_bytes).expect("w"),
                    ids: ids.range(0, n_used * 4).expect("ids"),
                    x_q8: x.range(0, x_bytes).expect("x"),
                    x_per_slot: false,
                    y: act.range(0, act_bytes).expect("act"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert,
                    n_used,
                    glu_gate: Some(g.range(0, w_bytes).expect("g")),
                },
                ExpertKernel::Window,
            )
            .expect("fused");
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: act.range(0, act_bytes).expect("act"),
                    y: q8_out.range(0, q8_out_bytes).expect("q8"),
                    k: rows,
                    ncols: n_used,
                },
            )
            .expect("quantize");
        });

        let unfused_us = bench(&ctx, &stream, 200, &|| {
            for (stack, off) in [(&g, 0_usize), (&w, rows * 4)] {
                ctx.matvec_expert_on(
                    &stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: stack.range(0, w_bytes).expect("stack"),
                        ids: ids.range(0, n_used * 4).expect("ids"),
                        x_q8: x.range(0, x_bytes).expect("x"),
                        x_per_slot: false,
                        y: gu.range(off, gu_bytes - off).expect("gu"),
                        y_slot_stride: 2 * rows,
                        k,
                        rows,
                        n_expert,
                        n_used,
                        glu_gate: None,
                    },
                    ExpertKernel::Window,
                )
                .expect("unfused");
            }
            ctx.swiglu_q8(
                &stream,
                SwigluQ8Call {
                    gu: gu.range(0, gu_bytes).expect("gu"),
                    q8: q8_out.range(0, q8_out_bytes).expect("q8"),
                    n_ff: rows,
                    y_slot_stride: 2 * rows,
                    slots: n_used,
                    glu_done: false,
                },
            )
            .expect("swiglu_q8");
        });

        println!(
            "{ty:?}: fused {fused_us:6.2} us vs unfused {unfused_us:6.2} us (speedup {:.3}x)",
            unfused_us / fused_us
        );
    }
}

#[test]
fn inhouse_expert_handles_odd_rows_wide_used_slots_and_id_guard() {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    if !testkit::device_present("inhouse_expert_handles_odd_rows_wide_used_slots_and_id_guard") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows, n_expert, n_used, stride) = (512_usize, 65_usize, 16_usize, 10_usize, 80_usize);
    let ids_vec: [i32; 10] = [-1, 0, 15, 3, 7, 11, 2, 14, 5, n_expert as i32];
    let ids = ids_buffer(&ctx, &ids_vec);
    let x_f32: Vec<f32> = (0..n_used * k)
        .map(|i| ((i * 17 % 37) as f32 - 18.0) * 0.01)
        .collect();
    let (x_q8, x_bytes) = quantize_test_rows(&ctx, &stream, &x_f32, k, n_used);
    let qrow = q8_1_bytes(k, 1).expect("qrow");
    let y_total = stride * n_used * 4;
    let y_active = (stride * (n_used - 1) + rows) * 4;

    for (ti, &ty) in INHOUSE_TYPES.iter().enumerate() {
        let (w_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xE000 + ti as u32);
        let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
        let y = testkit::upload_filled(&ctx, 0xAA, y_total);
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: ids.range(0, n_used * 4).expect("ids"),
                x_q8: x_q8.range(0, x_bytes).expect("x"),
                x_per_slot: true,
                y: y.range(0, y_active).expect("y"),
                y_slot_stride: stride,
                k,
                rows,
                n_expert,
                n_used,
                glu_gate: None,
            },
            ExpertKernel::InHouse,
        )
        .unwrap_or_else(|err| panic!("odd/wide {ty:?}: {err:?}"));
        stream.synchronize().expect("drain");
        let got = testkit::read_bytes(&ctx, &y, y_total);

        for (slot, &id) in ids_vec.iter().enumerate() {
            let slot_bytes = &got[slot * stride * 4..slot * stride * 4 + rows * 4];
            for &b in &got[slot * stride * 4 + rows * 4..(slot + 1) * stride * 4] {
                assert_eq!(b, 0xAA, "{ty:?} slot {slot}: stride gap modified");
            }
            if id < 0 || id >= n_expert as i32 {
                for (r, word) in slot_bytes.as_chunks::<4>().0.iter().enumerate() {
                    assert_eq!(
                        u32::from_le_bytes(*word),
                        NAN_BITS,
                        "{ty:?} faulted slot {slot} row {r}: expected quiet NaN"
                    );
                }
            } else {
                let one_y = testkit::upload_filled(&ctx, 0x55, rows * 4);
                ctx.matvec_expert_on(
                    &stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                        ids: ids.range(slot * 4, 4).expect("id"),
                        x_q8: x_q8.range(slot * qrow, qrow).expect("x slot"),
                        x_per_slot: false,
                        y: one_y.range(0, rows * 4).expect("one y"),
                        y_slot_stride: rows,
                        k,
                        rows,
                        n_expert,
                        n_used: 1,
                        glu_gate: None,
                    },
                    ExpertKernel::InHouse,
                )
                .expect("single-slot ref");
                stream.synchronize().expect("drain");
                let want = testkit::read_bytes(&ctx, &one_y, rows * 4);
                assert_eq!(
                    slot_bytes,
                    want.as_slice(),
                    "{ty:?} slot {slot} (id {id}): multi-slot mismatch vs single-slot"
                );
            }
        }
    }

    // Exercise MAX_USED = 32 on both a standard type and a table-backed r2 type, plus unsupported
    // type refusal.
    let n32 = 32_usize;
    let ids32_vec: Vec<i32> = (0..n32).map(|i| ((i * 7 + 3) % n32) as i32).collect();
    let ids32 = ids_buffer(&ctx, &ids32_vec);
    for ty in [QuantType::Q4K, QuantType::Iq1S] {
        let (w_bytes, _) = fixture(ty, 17 * n32, 256, 0, 0xF100);
        let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
        let (x32, x32_bytes) = quantize_test_rows(&ctx, &stream, &vec![0.02_f32; 256], 256, 1);
        let y32 = testkit::upload_filled(&ctx, 0xAA, n32 * 17 * 4);
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: ids32.range(0, n32 * 4).expect("ids"),
                x_q8: x32.range(0, x32_bytes).expect("x"),
                x_per_slot: false,
                y: y32.range(0, n32 * 17 * 4).expect("y"),
                y_slot_stride: 17,
                k: 256,
                rows: 17,
                n_expert: n32,
                n_used: n32,
                glu_gate: None,
            },
            ExpertKernel::InHouse,
        )
        .unwrap_or_else(|err| panic!("n_used=32 {ty:?}: {err:?}"));
        stream.synchronize().expect("drain");
    }

    // Unsupported type on InHouse is refused with BadRequest without latching the context.
    let dummy = testkit::upload_filled(&ctx, 0, 1 << 16);
    let refused = ctx.matvec_expert_on(
        &stream,
        ExpertMatvecCall {
            ty: QuantType::Q5K,
            w_stack: dummy.range(0, 176 * 16 * 4).expect("w"),
            ids: ids.range(0, 4).expect("ids"),
            x_q8: x_q8.range(0, qrow).expect("x"),
            x_per_slot: false,
            y: dummy.range(32768, 64).expect("y"),
            y_slot_stride: 16,
            k: 256,
            rows: 16,
            n_expert: 4,
            n_used: 1,
            glu_gate: None,
        },
        ExpertKernel::InHouse,
    );
    assert_bad_request(refused, "unsupported type on InHouse", "does not support");
    ctx.ensure_usable().expect("context stays usable");
}

#[test]
#[ignore = "timing only, run on the device with --ignored"]
fn inhouse_expert_bench() {
    if !testkit::device_present("inhouse_expert_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    type BenchCase<'a> = (&'a str, QuantType, usize, usize, usize, usize, bool, bool);
    let cases: [BenchCase<'_>; 23] = [
        (
            "gu_512x2048",
            QuantType::Q4K,
            256,
            8,
            512,
            2048,
            false,
            false,
        ),
        (
            "gu_glu_512x2048",
            QuantType::Q4K,
            256,
            8,
            512,
            2048,
            false,
            true,
        ),
        (
            "down_2048x512",
            QuantType::Q4K,
            256,
            8,
            2048,
            512,
            true,
            false,
        ),
        (
            "gu_512x2048",
            QuantType::Q50,
            256,
            8,
            512,
            2048,
            false,
            false,
        ),
        (
            "gu_512x2048",
            QuantType::Q6K,
            256,
            8,
            512,
            2048,
            false,
            false,
        ),
        (
            "gu_512x2048",
            QuantType::Q80,
            256,
            8,
            512,
            2048,
            false,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq4Nl,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "down_2304x1152",
            QuantType::Iq4Nl,
            128,
            8,
            2304,
            1152,
            true,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Q20,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "down_2304x1152",
            QuantType::Q20,
            128,
            8,
            2304,
            1152,
            true,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq1S,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq2Xxs,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq2Xs,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq2S,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq3Xxs,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_glu_2304x2304",
            QuantType::Iq3Xxs,
            128,
            8,
            2304,
            2304,
            false,
            true,
        ),
        (
            "down_2304x1024",
            QuantType::Iq3Xxs,
            128,
            8,
            2304,
            1024,
            true,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq3S,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_glu_2304x2304",
            QuantType::Iq3S,
            128,
            8,
            2304,
            2304,
            false,
            true,
        ),
        (
            "down_2304x1024",
            QuantType::Iq3S,
            128,
            8,
            2304,
            1024,
            true,
            false,
        ),
        (
            "gu_2304x2304",
            QuantType::Iq4Xs,
            128,
            8,
            2304,
            2304,
            false,
            false,
        ),
        (
            "gu_glu_2304x2304",
            QuantType::Iq4Xs,
            128,
            8,
            2304,
            2304,
            false,
            true,
        ),
        (
            "down_2304x1024",
            QuantType::Iq4Xs,
            128,
            8,
            2304,
            1024,
            true,
            false,
        ),
    ];
    for (label, ty, n_expert, n_used, rows, k, x_per_slot, has_gate) in cases {
        let w_bytes = ty.weight_bytes(rows * n_expert, k).expect("w");
        let w = testkit::upload_filled(&ctx, 0x3C, w_bytes);
        let g = has_gate.then(|| testkit::upload_filled(&ctx, 0x3C, w_bytes));
        let ids_vec: Vec<i32> = (0..n_used)
            .map(|i| ((i * 31 + 7) % n_expert) as i32)
            .collect();
        let ids = ids_buffer(&ctx, &ids_vec);
        let x_bytes = q8_1_bytes(k, if x_per_slot { n_used } else { 1 }).expect("x");
        let x = testkit::upload_filled(&ctx, 0x11, x_bytes);
        let y_bytes = n_used * rows * 4;
        let y = testkit::upload_filled(&ctx, 0, y_bytes);
        let launch = |kernel| {
            ctx.matvec_expert_on(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w.range(0, w_bytes).expect("w"),
                    ids: ids.range(0, n_used * 4).expect("ids"),
                    x_q8: x.range(0, x_bytes).expect("x"),
                    x_per_slot,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert,
                    n_used,
                    glu_gate: g.as_ref().map(|buf| buf.range(0, w_bytes).expect("g")),
                },
                kernel,
            )
            .expect("launch");
        };
        let ours_us = bench(&ctx, &stream, 200, &|| launch(ExpertKernel::InHouse));
        let read_bytes = ty.weight_bytes(rows * n_used, k).expect("size") as f64
            * if has_gate { 2.0 } else { 1.0 };
        let gbs = read_bytes / (f64::from(ours_us) * 1000.0);
        if matches!(
            ty,
            QuantType::Iq4Nl
                | QuantType::Q20
                | QuantType::Iq1S
                | QuantType::Iq2Xxs
                | QuantType::Iq2Xs
                | QuantType::Iq2S
                | QuantType::Iq3Xxs
                | QuantType::Iq3S
                | QuantType::Iq4Xs
        ) {
            let win_us = bench(&ctx, &stream, 200, &|| launch(ExpertKernel::Window));
            println!(
                "{label:16} {ty:?}: inhouse {ours_us:6.2} us ({gbs:5.0} GB/s) | window {win_us:6.2} us (ratio {:.3})",
                ours_us / win_us
            );
        } else {
            println!("{label:16} {ty:?}: inhouse {ours_us:6.2} us ({gbs:5.0} GB/s)");
        }
    }
}

#[test]
#[ignore = "timing only, run on the device with --ignored"]
fn iq3s_inhouse_vs_window_median_bench() {
    if !testkit::device_present("iq3s_inhouse_vs_window_median_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    const ROUNDS: usize = 5;
    const ITERS: usize = 200;
    let ty = QuantType::Iq3S;
    let cases: [(&str, usize, usize, usize, usize, bool, bool); 3] = [
        ("gu_2304x2304", 128, 8, 2304, 2304, false, false),
        ("gu_glu_2304x2304", 128, 8, 2304, 2304, false, true),
        ("down_2304x1024", 128, 8, 2304, 1024, true, false),
    ];
    for (label, n_expert, n_used, rows, k, x_per_slot, has_gate) in cases {
        let w_bytes = ty.weight_bytes(rows * n_expert, k).expect("w");
        let w = testkit::upload_filled(&ctx, 0x3C, w_bytes);
        let g = has_gate.then(|| testkit::upload_filled(&ctx, 0x3C, w_bytes));
        let ids_vec: Vec<i32> = (0..n_used)
            .map(|i| ((i * 31 + 7) % n_expert) as i32)
            .collect();
        let ids = ids_buffer(&ctx, &ids_vec);
        let x_bytes = q8_1_bytes(k, if x_per_slot { n_used } else { 1 }).expect("x");
        let x = testkit::upload_filled(&ctx, 0x11, x_bytes);
        let y_bytes = n_used * rows * 4;
        let y = testkit::upload_filled(&ctx, 0, y_bytes);
        let launch = |kernel| {
            ctx.matvec_expert_on(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w.range(0, w_bytes).expect("w"),
                    ids: ids.range(0, n_used * 4).expect("ids"),
                    x_q8: x.range(0, x_bytes).expect("x"),
                    x_per_slot,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert,
                    n_used,
                    glu_gate: g.as_ref().map(|buf| buf.range(0, w_bytes).expect("g")),
                },
                kernel,
            )
            .expect("launch");
        };
        let mut ih = [0.0_f32; ROUNDS];
        let mut win = [0.0_f32; ROUNDS];
        for r in 0..ROUNDS {
            if r % 2 == 0 {
                ih[r] = bench(&ctx, &stream, ITERS, &|| launch(ExpertKernel::InHouse));
                win[r] = bench(&ctx, &stream, ITERS, &|| launch(ExpertKernel::Window));
            } else {
                win[r] = bench(&ctx, &stream, ITERS, &|| launch(ExpertKernel::Window));
                ih[r] = bench(&ctx, &stream, ITERS, &|| launch(ExpertKernel::InHouse));
            }
            println!(
                "round {r} {label:16} {ty:?}: inhouse {:6.2} us | window {:6.2} us (ratio {:.3})",
                ih[r],
                win[r],
                ih[r] / win[r]
            );
        }
        ih.sort_by(f32::total_cmp);
        win.sort_by(f32::total_cmp);
        let ih_med = ih[ROUNDS / 2];
        let win_med = win[ROUNDS / 2];
        let read_bytes = ty.weight_bytes(rows * n_used, k).expect("size") as f64
            * if has_gate { 2.0 } else { 1.0 };
        let gbs = read_bytes / (f64::from(ih_med) * 1000.0);
        println!(
            "MEDIAN  {label:16} {ty:?}: inhouse {ih_med:6.2} us ({gbs:5.0} GB/s) | window {win_med:6.2} us (ratio {:.3})",
            ih_med / win_med
        );
    }
}

#[test]
fn inhouse_expert_covers_padded_stride_unaligned_q4k_and_graph_replay() {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    if !testkit::device_present(
        "inhouse_expert_covers_padded_stride_unaligned_q4k_and_graph_replay",
    ) {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    // (a) Padded activation row stride with x_per_slot = true: k = 768 (24 q8_1 blocks, padded to
    // 32 blocks so x_row_bytes = 32 * 36 > (k / 32) * 36).
    {
        let (k, rows, n_expert, n_used) = (768_usize, 64_usize, N_EXPERT, N_USED);
        let qrow = q8_1_bytes(k, 1).expect("qrow");
        assert!(qrow > (k / 32) * 36);
        let ids = ids_buffer(&ctx, &IDS);
        let x_f32: Vec<f32> = (0..n_used * k)
            .map(|i| ((i * 19 % 31) as f32 - 15.0) * 0.01)
            .collect();
        let (x_q8, x_bytes) = quantize_test_rows(&ctx, &stream, &x_f32, k, n_used);
        let x_host = testkit::read_bytes(&ctx, &x_q8, x_bytes);
        let y_bytes = n_used * rows * 4;
        for (ti, ty) in [QuantType::Q4K, QuantType::Iq1S].into_iter().enumerate() {
            let (w_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xF200 + ti as u32);
            let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_expert_on(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                    ids: ids.range(0, n_used * 4).expect("ids"),
                    x_q8: x_q8.range(0, x_bytes).expect("x"),
                    x_per_slot: true,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert,
                    n_used,
                    glu_gate: None,
                },
                ExpertKernel::InHouse,
            )
            .unwrap_or_else(|err| panic!("padded {ty:?} InHouse: {err:?}"));
            stream.synchronize().expect("drain");
            let ours = bytes_to_f32(&testkit::read_bytes(&ctx, &y, y_bytes));
            let want =
                host_expert_reference(ty, &w_bytes, None, &x_host, &IDS, true, k, rows, rows);
            check_rel_rms(
                &format!("padded k=768 per_slot {ty:?}"),
                &ours,
                &want,
                rows,
                rows,
                n_used,
            );
        }
    }

    // (b) 4-byte-offset Q4_K (Aligned16 = false) matches 16-byte-aligned Q4_K bit-for-bit on both
    // plain (LanesPerRow = 8) and fused GLU (LanesPerRow = 32) paths.
    for (ci, (k, rows, has_gate)) in [(512_usize, 64_usize, false), (2048, 512, true)]
        .into_iter()
        .enumerate()
    {
        let n_expert = N_USED;
        let (w_bytes, _) = fixture(QuantType::Q4K, rows * n_expert, k, 0, 0xF300 + ci as u32);
        let (g_bytes, _) = fixture(QuantType::Q4K, rows * n_expert, k, 0, 0xF400 + ci as u32);
        let mut w_shifted_host = vec![0x5Au8; 4 + w_bytes.len()];
        w_shifted_host[4..].copy_from_slice(&w_bytes);
        let mut g_shifted_host = vec![0x5Au8; 4 + g_bytes.len()];
        g_shifted_host[4..].copy_from_slice(&g_bytes);

        let w_aligned = testkit::upload_bytes(&ctx, &w_bytes);
        let g_aligned = testkit::upload_bytes(&ctx, &g_bytes);
        let w_shifted = testkit::upload_bytes(&ctx, &w_shifted_host);
        let g_shifted = testkit::upload_bytes(&ctx, &g_shifted_host);

        let ids_vec: Vec<i32> = (0..N_USED)
            .map(|i| ((i * 3 + 1) % n_expert) as i32)
            .collect();
        let ids = ids_buffer(&ctx, &ids_vec);
        let x_f32: Vec<f32> = (0..k)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.005)
            .collect();
        let (x_q8, x_bytes) = quantize_test_rows(&ctx, &stream, &x_f32, k, 1);
        let y_bytes = N_USED * rows * 4;

        let run = |w_buf: &DeviceBuffer, g_buf: &DeviceBuffer, offset: usize| {
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_expert_on(
                &stream,
                ExpertMatvecCall {
                    ty: QuantType::Q4K,
                    w_stack: w_buf.range(offset, w_bytes.len()).expect("w"),
                    ids: ids.range(0, N_USED * 4).expect("ids"),
                    x_q8: x_q8.range(0, x_bytes).expect("x"),
                    x_per_slot: false,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert,
                    n_used: N_USED,
                    glu_gate: has_gate.then(|| g_buf.range(offset, g_bytes.len()).expect("g")),
                },
                ExpertKernel::InHouse,
            )
            .expect("q4k alignment launch");
            stream.synchronize().expect("drain");
            testkit::read_bytes(&ctx, &y, y_bytes)
        };
        let aligned_out = run(&w_aligned, &g_aligned, 0);
        let unaligned_out = run(&w_shifted, &g_shifted, 4);
        assert_eq!(
            unaligned_out, aligned_out,
            "Q4_K 4-byte-offset path differed from 16-byte-aligned path (k={k} rows={rows} glu={has_gate})"
        );
    }

    // (c) CUDA graph capture + replay with rewritten ids on ExpertKernel::InHouse, including a
    // table-backed format (Iq1S) after pre-warming with ensure_iq_expert_tables.
    ctx.ensure_iq_expert_tables()
        .expect("pre-warm IQ lookup tables before capture");
    let (k, rows) = (512_usize, 65_usize);
    let x_f32: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.01)
        .collect();
    let (x_q8, x_bytes) = quantize_test_rows(&ctx, &stream, &x_f32, k, 1);
    let y_bytes = N_USED * rows * 4;
    let rotated: [i32; N_USED] = [9, 1, 15, 7, 3, 3, 0, 15];
    let rotated_bytes: Vec<u8> = rotated.iter().flat_map(|id| id.to_le_bytes()).collect();

    for (ti, ty) in [QuantType::Q4K, QuantType::Iq1S].into_iter().enumerate() {
        let (w_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, 0xF500 + ti as u32);
        let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
        let ids = ids_buffer(&ctx, &IDS);
        let cap_y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        let plan = CapturePlan {
            pins: &[],
            holds: Vec::new(),
        };
        let (graph, ()) = ctx
            .capture(&stream, plan, || {
                ctx.matvec_expert_on(
                    &stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                        ids: ids.range(0, N_USED * 4).expect("ids"),
                        x_q8: x_q8.range(0, x_bytes).expect("x"),
                        x_per_slot: false,
                        y: cap_y.range(0, y_bytes).expect("y"),
                        y_slot_stride: rows,
                        k,
                        rows,
                        n_expert: N_EXPERT,
                        n_used: N_USED,
                        glu_gate: None,
                    },
                    ExpertKernel::InHouse,
                )
            })
            .unwrap_or_else(|err| panic!("graph capture {ty:?}: {err:?}"));
        assert_eq!(
            graph.nodes(),
            1,
            "{ty:?}: expected single expert kernel node"
        );

        ids.write_at(&stream, 0, &rotated_bytes)
            .expect("rewrite ids");
        graph.launch(&stream).expect("replay");
        stream.synchronize().expect("drain replay");
        let replay = testkit::read_bytes(&ctx, &cap_y, y_bytes);

        let eager_y = testkit::upload_filled(&ctx, 0x55, y_bytes);
        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: ids.range(0, N_USED * 4).expect("ids"),
                x_q8: x_q8.range(0, x_bytes).expect("x"),
                x_per_slot: false,
                y: eager_y.range(0, y_bytes).expect("y"),
                y_slot_stride: rows,
                k,
                rows,
                n_expert: N_EXPERT,
                n_used: N_USED,
                glu_gate: None,
            },
            ExpertKernel::InHouse,
        )
        .expect("eager ref");
        stream.synchronize().expect("drain eager");
        let want = testkit::read_bytes(&ctx, &eager_y, y_bytes);
        assert_eq!(
            replay, want,
            "{ty:?}: graph replay did not follow rewritten ids"
        );
    }
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn routed_out_slots_scatter_and_miss_skip_match_dense_across_window_and_inhouse() {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;

    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let (n_expert, n_used, y_slots_total) = (16_usize, 6_usize, 8_usize);
    let scatter: [i32; 6] = [5, -1, 1, 7, -1, 2];
    let slot_ids: [i32; 6] = [4, 99, 11, 2, 15, 7];
    let k = 512_usize;
    let rows = 65_usize;
    let stride = rows + 7;

    let slot_ids_dev = ids_buffer(&ctx, &slot_ids);
    let out_slots_dev = ids_buffer(&ctx, &scatter);
    let (x_shared, x_shared_bytes) = quantize_test_rows(
        &ctx,
        &stream,
        &(0..k)
            .map(|i| ((i * 17 % 41) as f32 - 20.0) * 0.01)
            .collect::<Vec<_>>(),
        k,
        1,
    );
    let (x_ranked, x_ranked_bytes) = quantize_test_rows(
        &ctx,
        &stream,
        &(0..y_slots_total * k)
            .map(|i| ((i * 23 % 53) as f32 - 26.0) * 0.008)
            .collect::<Vec<_>>(),
        k,
        y_slots_total,
    );

    let all_types = [
        // Window
        QuantType::Q40,
        QuantType::Q5K,
        // InHouse
        QuantType::Q4K,
        QuantType::Q50,
        QuantType::Q6K,
        QuantType::Q80,
        QuantType::Iq4Nl,
        QuantType::Q20,
        QuantType::Iq1S,
        QuantType::Iq2Xxs,
        QuantType::Iq2Xs,
        QuantType::Iq2S,
        QuantType::Iq3Xxs,
        QuantType::Iq4Xs,
    ];

    for (ti, ty) in all_types.into_iter().enumerate() {
        let (w_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xA100 + ti as u32);
        let (g_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xB100 + ti as u32);
        let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
        let g_stack = testkit::upload_bytes(&ctx, &g_bytes);

        for (mode_idx, (x_per_slot, with_gate)) in [(false, false), (true, false), (false, true)]
            .into_iter()
            .enumerate()
        {
            let (x_buf, x_len) = if x_per_slot {
                (&x_ranked, x_ranked_bytes)
            } else {
                (&x_shared, x_shared_bytes)
            };
            let y_bytes = ((y_slots_total - 1) * stride + rows) * 4;
            let got_y = testkit::upload_filled(&ctx, 0xA5, y_bytes + 16);
            ctx.matvec_expert_routed(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w_stack.range(0, w_bytes.len()).unwrap(),
                    ids: slot_ids_dev.range(0, n_used * 4).unwrap(),
                    x_q8: x_buf.range(0, x_len).unwrap(),
                    x_per_slot,
                    y: got_y.range(4, y_bytes).unwrap(),
                    y_slot_stride: stride,
                    k,
                    rows,
                    n_expert,
                    n_used,
                    glu_gate: with_gate.then(|| g_stack.range(0, g_bytes.len()).unwrap()),
                },
                Some(out_slots_dev.range(0, n_used * 4).unwrap()),
                y_slots_total,
            )
            .unwrap_or_else(|e| {
                panic!("{ty:?} mode={mode_idx} routed_out_slots launch failed: {e:?}")
            });
            stream.synchronize().unwrap();
            let raw = testkit::read_bytes(&ctx, &got_y, y_bytes + 16);
            assert_eq!(&raw[..4], &[0xA5; 4], "{ty:?} left redzone touched");
            assert_eq!(
                &raw[y_bytes + 4..],
                &[0xA5; 12],
                "{ty:?} right redzone touched"
            );

            let mut touched_ranks = [false; 8];
            let qrow = q8_1_bytes(k, 1).unwrap();
            for (slot, &rank) in scatter.iter().enumerate() {
                if rank < 0 {
                    continue;
                }
                let r = rank as usize;
                touched_ranks[r] = true;
                let single_id = ids_buffer(&ctx, &[slot_ids[slot]]);
                let ref_y = testkit::upload_filled(&ctx, 0x5A, rows * 4);
                let x_off = if x_per_slot { r * qrow } else { 0 };
                ctx.matvec_expert(
                    &stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: w_stack.range(0, w_bytes.len()).unwrap(),
                        ids: single_id.range(0, 4).unwrap(),
                        x_q8: x_buf.range(x_off, qrow).unwrap(),
                        x_per_slot: false,
                        y: ref_y.range(0, rows * 4).unwrap(),
                        y_slot_stride: rows,
                        k,
                        rows,
                        n_expert,
                        n_used: 1,
                        glu_gate: with_gate.then(|| g_stack.range(0, g_bytes.len()).unwrap()),
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let want_bytes = testkit::read_bytes(&ctx, &ref_y, rows * 4);
                let off = 4 + r * stride * 4;
                assert_eq!(
                    &raw[off..off + rows * 4],
                    &want_bytes[..],
                    "{ty:?} mode={mode_idx} slot={slot} rank={r} mismatch"
                );
            }
            for (r, &was_hit) in touched_ranks.iter().enumerate() {
                let base = 4 + r * stride * 4;
                if !was_hit {
                    assert!(
                        raw[base..base + rows * 4].iter().all(|&b| b == 0xA5),
                        "{ty:?} skipped rank {r} was overwritten"
                    );
                }
                if r + 1 < y_slots_total {
                    assert!(
                        raw[base + rows * 4..base + stride * 4]
                            .iter()
                            .all(|&b| b == 0xA5),
                        "{ty:?} stride gap after rank {r} was overwritten"
                    );
                }
            }
        }
    }

    // Refusal guards on CudaContext::matvec_expert_routed before launch.
    let ty = QuantType::Q4K;
    let (w_bytes, _) = fixture(ty, rows * n_expert, k, 0, 0xC100);
    let w_stack = testkit::upload_bytes(&ctx, &w_bytes);
    let y_bytes = ((y_slots_total - 1) * stride + rows) * 4;
    let guard_y = testkit::upload_filled(&ctx, 0xA5, y_bytes);
    let make_call = || ExpertMatvecCall {
        ty,
        w_stack: w_stack.range(0, w_bytes.len()).unwrap(),
        ids: slot_ids_dev.range(0, n_used * 4).unwrap(),
        x_q8: x_shared.range(0, x_shared_bytes).unwrap(),
        x_per_slot: false,
        y: guard_y.range(0, y_bytes).unwrap(),
        y_slot_stride: stride,
        k,
        rows,
        n_expert,
        n_used,
        glu_gate: None,
    };
    assert_bad_request(
        ctx.matvec_expert_routed(
            &stream,
            make_call(),
            Some(out_slots_dev.range(0, n_used * 4).unwrap()),
            n_used - 1,
        ),
        "y_slots_total < n_used",
        "y_slots_total",
    );
    assert_bad_request(
        ctx.matvec_expert_routed(&stream, make_call(), None, 8),
        "y_slots_total != 0 without out_slots",
        "without out_slots",
    );
    assert_bad_request(
        ctx.matvec_expert_routed(
            &stream,
            make_call(),
            Some(out_slots_dev.range(0, (n_used - 1) * 4).unwrap()),
            y_slots_total,
        ),
        "short out_slots",
        "out_slots",
    );
    assert_bad_request(
        ctx.matvec_expert_routed(
            &stream,
            make_call(),
            Some(guard_y.range(4, n_used * 4).unwrap()),
            y_slots_total,
        ),
        "out_slots overlapping y",
        "overlap",
    );
    assert_eq!(
        testkit::read_bytes(&ctx, &guard_y, y_bytes),
        vec![0xA5; y_bytes]
    );
}

fn verify_candidate_modes_and_id_guard(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    seed_base: u32,
) {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    let expected_route = if matches!(ty, QuantType::Iq3S) {
        ExpertKernel::Window
    } else {
        ExpertKernel::InHouse
    };
    assert_eq!(ExpertKernel::of(ty), expected_route);
    let (k, rows, stride) = (512_usize, 65_usize, 88_usize);
    let (w_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, seed_base);
    let (g_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, seed_base + 0x100);
    let w_stack = testkit::upload_bytes(ctx, &w_bytes);
    let g_stack = testkit::upload_bytes(ctx, &g_bytes);
    let x_shared_f32: Vec<f32> = (0..k)
        .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.01)
        .collect();
    let x_slot_f32: Vec<f32> = (0..N_USED * k)
        .map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01)
        .collect();
    let (x_shared, x_shared_bytes) = quantize_test_rows(ctx, stream, &x_shared_f32, k, 1);
    let (x_slot, x_slot_bytes) = quantize_test_rows(ctx, stream, &x_slot_f32, k, N_USED);
    let x_shared_host = testkit::read_bytes(ctx, &x_shared, x_shared_bytes);
    let x_slot_host = testkit::read_bytes(ctx, &x_slot, x_slot_bytes);
    let ids = ids_buffer(ctx, &IDS);
    let y_total = stride * N_USED * 4;
    let y_active = (stride * (N_USED - 1) + rows) * 4;

    for (tag, x_per_slot, has_gate, fill) in [
        ("shared", false, false, 0xAA_u8),
        ("per_slot", true, false, 0x55_u8),
        ("glu", false, true, 0xCC_u8),
    ] {
        let (x_buf, x_len, x_host) = if x_per_slot {
            (&x_slot, x_slot_bytes, &x_slot_host)
        } else {
            (&x_shared, x_shared_bytes, &x_shared_host)
        };
        let y = testkit::upload_filled(ctx, fill, y_total);
        ctx.matvec_expert_on(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: ids.range(0, N_USED * 4).expect("ids"),
                x_q8: x_buf.range(0, x_len).expect("x"),
                x_per_slot,
                y: y.range(0, y_active).expect("y"),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: N_EXPERT,
                n_used: N_USED,
                glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
            },
            ExpertKernel::InHouse,
        )
        .unwrap_or_else(|err| panic!("candidate {ty:?} {tag}: {err:?}"));
        stream.synchronize().expect("drain");
        let ours = testkit::read_bytes(ctx, &y, y_total);
        for slot in 0..N_USED {
            for &b in &ours[slot * stride * 4 + rows * 4..(slot + 1) * stride * 4] {
                assert_eq!(b, fill, "candidate {ty:?} {tag} slot {slot}: gap modified");
            }
        }
        let want = host_expert_reference(
            ty,
            &w_bytes,
            has_gate.then_some(g_bytes.as_slice()),
            x_host,
            &IDS,
            x_per_slot,
            k,
            rows,
            stride,
        );
        check_rel_rms(
            &format!("candidate {ty:?} {tag}"),
            &bytes_to_f32(&ours),
            &want,
            stride,
            rows,
            N_USED,
        );
    }

    let bad_ids_vec: [i32; 4] = [-1, 0, N_EXPERT as i32, 3];
    let bad_ids = ids_buffer(ctx, &bad_ids_vec);
    let bad_y_bytes = 4 * stride * 4;
    let bad_y = testkit::upload_filled(ctx, 0xA5, bad_y_bytes);
    ctx.matvec_expert_on(
        stream,
        ExpertMatvecCall {
            ty,
            w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
            ids: bad_ids.range(0, 16).expect("bad ids"),
            x_q8: x_shared.range(0, x_shared_bytes).expect("x"),
            x_per_slot: false,
            y: bad_y.range(0, (3 * stride + rows) * 4).expect("y"),
            y_slot_stride: stride,
            k,
            rows,
            n_expert: N_EXPERT,
            n_used: 4,
            glu_gate: None,
        },
        ExpertKernel::InHouse,
    )
    .unwrap_or_else(|err| panic!("candidate {ty:?} id guard: {err:?}"));
    stream.synchronize().expect("drain");
    let bad_out = testkit::read_bytes(ctx, &bad_y, bad_y_bytes);
    let bad_f32 = bytes_to_f32(&bad_out);
    for (slot, &id) in bad_ids_vec.iter().enumerate() {
        if id < 0 || id >= N_EXPERT as i32 {
            let slot_slice = &bad_out[slot * stride * 4..slot * stride * 4 + rows * 4];
            for (r, word) in slot_slice.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(
                    u32::from_le_bytes(*word),
                    NAN_BITS,
                    "candidate {ty:?} faulted slot {slot} row {r}: expected quiet NaN"
                );
            }
        } else {
            let want = host_expert_reference(
                ty,
                &w_bytes,
                None,
                &x_shared_host,
                &[id],
                false,
                k,
                rows,
                stride,
            );
            check_rel_rms(
                &format!("candidate {ty:?} valid slot {slot} (expert {id})"),
                &bad_f32[slot * stride..slot * stride + rows],
                &want[..rows],
                rows,
                rows,
                1,
            );
        }
    }

    // Small-k, max-used-slots edge case: k = 256, n_expert = 32, n_used = 32 (plain + GLU).
    let (sk, srows, sstride, sn_expert, sn_used) =
        (256_usize, 33_usize, 40_usize, 32_usize, 32_usize);
    let (sw_bytes, _) = fixture(ty, srows * sn_expert, sk, 0, seed_base + 0x300);
    let (sg_bytes, _) = fixture(ty, srows * sn_expert, sk, 0, seed_base + 0x400);
    let sw_stack = testkit::upload_bytes(ctx, &sw_bytes);
    let sg_stack = testkit::upload_bytes(ctx, &sg_bytes);
    let sx_f32: Vec<f32> = (0..sk)
        .map(|i| ((i * 5 % 23) as f32 - 11.0) * 0.01)
        .collect();
    let (sx_q8, sx_bytes) = quantize_test_rows(ctx, stream, &sx_f32, sk, 1);
    let sx_host = testkit::read_bytes(ctx, &sx_q8, sx_bytes);
    let sids_vec: Vec<i32> = (0..sn_used)
        .map(|i| ((i * 7 + 3) % sn_expert) as i32)
        .collect();
    let sids = ids_buffer(ctx, &sids_vec);
    let sy_total = sstride * sn_used * 4;
    let sy_active = (sstride * (sn_used - 1) + srows) * 4;
    for (stag, has_gate, fill) in [
        ("k256_u32_plain", false, 0xAA_u8),
        ("k256_u32_glu", true, 0xCC_u8),
    ] {
        let sy = testkit::upload_filled(ctx, fill, sy_total);
        ctx.matvec_expert_on(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: sw_stack.range(0, sw_bytes.len()).expect("sw"),
                ids: sids.range(0, sn_used * 4).expect("sids"),
                x_q8: sx_q8.range(0, sx_bytes).expect("sx"),
                x_per_slot: false,
                y: sy.range(0, sy_active).expect("sy"),
                y_slot_stride: sstride,
                k: sk,
                rows: srows,
                n_expert: sn_expert,
                n_used: sn_used,
                glu_gate: has_gate.then(|| sg_stack.range(0, sg_bytes.len()).expect("sg")),
            },
            ExpertKernel::InHouse,
        )
        .unwrap_or_else(|err| panic!("candidate {ty:?} {stag}: {err:?}"));
        stream.synchronize().expect("drain");
        let sours = testkit::read_bytes(ctx, &sy, sy_total);
        for slot in 0..sn_used {
            for &b in &sours[slot * sstride * 4 + srows * 4..(slot + 1) * sstride * 4] {
                assert_eq!(b, fill, "candidate {ty:?} {stag} slot {slot}: gap modified");
            }
        }
        let swant = host_expert_reference(
            ty,
            &sw_bytes,
            has_gate.then_some(sg_bytes.as_slice()),
            &sx_host,
            &sids_vec,
            false,
            sk,
            srows,
            sstride,
        );
        check_rel_rms(
            &format!("candidate {ty:?} {stag}"),
            &bytes_to_f32(&sours),
            &swant,
            sstride,
            srows,
            sn_used,
        );
    }
}

fn verify_candidate_scatter_padded_and_graph(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    seed_base: u32,
) {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    let (n_used, y_slots_total, k, rows, stride) =
        (6_usize, 8_usize, 512_usize, 65_usize, 72_usize);
    let scatter: [i32; 6] = [5, -1, 1, 7, -1, 2];
    let slot_ids: [i32; 6] = [4, 99, 11, 2, 15, 7];
    let slot_ids_dev = ids_buffer(ctx, &slot_ids);
    let out_slots_dev = ids_buffer(ctx, &scatter);
    let (w_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, seed_base);
    let (g_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, seed_base + 0x100);
    let w_stack = testkit::upload_bytes(ctx, &w_bytes);
    let g_stack = testkit::upload_bytes(ctx, &g_bytes);
    let x_f32: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 41) as f32 - 20.0) * 0.01)
        .collect();
    let x_slots_f32: Vec<f32> = (0..y_slots_total * k)
        .map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.01)
        .collect();
    let (x_shared, x_shared_bytes) = quantize_test_rows(ctx, stream, &x_f32, k, 1);
    let (x_slots, x_slots_bytes) = quantize_test_rows(ctx, stream, &x_slots_f32, k, y_slots_total);
    let x_row_bytes = q8_1_bytes(k, 1).expect("qrow");
    let y_bytes = ((y_slots_total - 1) * stride + rows) * 4;
    for (stag, x_per_slot, has_gate) in [
        ("shared", false, false),
        ("per_slot", true, false),
        ("glu", false, true),
    ] {
        let (x_buf, x_len) = if x_per_slot {
            (&x_slots, x_slots_bytes)
        } else {
            (&x_shared, x_shared_bytes)
        };
        let got_y = testkit::upload_filled(ctx, 0xA5, y_bytes + 16);
        ctx.matvec_expert_routed_on(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: slot_ids_dev.range(0, n_used * 4).expect("ids"),
                x_q8: x_buf.range(0, x_len).expect("x"),
                x_per_slot,
                y: got_y.range(4, y_bytes).expect("y"),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: N_EXPERT,
                n_used,
                glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
            },
            ExpertKernel::InHouse,
            Some(out_slots_dev.range(0, n_used * 4).expect("out_slots")),
            y_slots_total,
        )
        .unwrap_or_else(|err| panic!("candidate {ty:?} scatter {stag}: {err:?}"));
        stream.synchronize().expect("drain");
        let raw = testkit::read_bytes(ctx, &got_y, y_bytes + 16);
        assert_eq!(
            &raw[..4],
            &[0xA5; 4],
            "candidate {ty:?} {stag} left redzone"
        );
        assert_eq!(
            &raw[y_bytes + 4..],
            &[0xA5; 12],
            "candidate {ty:?} {stag} right redzone"
        );
        let mut touched = [false; 8];
        for (slot, &rank) in scatter.iter().enumerate() {
            if rank < 0 {
                continue;
            }
            let r = rank as usize;
            touched[r] = true;
            let single_id = ids_buffer(ctx, &[slot_ids[slot]]);
            let ref_y = testkit::upload_filled(ctx, 0x5A, rows * 4);
            let ref_x = if x_per_slot {
                x_slots.range(r * x_row_bytes, x_row_bytes).expect("ref x")
            } else {
                x_shared.range(0, x_shared_bytes).expect("ref x")
            };
            ctx.matvec_expert_on(
                stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                    ids: single_id.range(0, 4).expect("id"),
                    x_q8: ref_x,
                    x_per_slot: false,
                    y: ref_y.range(0, rows * 4).expect("ref y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert: N_EXPERT,
                    n_used: 1,
                    glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
                },
                ExpertKernel::InHouse,
            )
            .expect("single ref");
            stream.synchronize().expect("drain");
            let off = 4 + r * stride * 4;
            assert_eq!(
                &raw[off..off + rows * 4],
                testkit::read_bytes(ctx, &ref_y, rows * 4).as_slice(),
                "candidate {ty:?} scatter {stag} rank {r} mismatch"
            );
        }
        for (r, &hit) in touched.iter().enumerate() {
            if !hit {
                let base = 4 + r * stride * 4;
                assert!(
                    raw[base..base + rows * 4].iter().all(|&b| b == 0xA5),
                    "candidate {ty:?} scatter {stag} skipped rank {r} touched"
                );
            }
        }
    }

    // Combined invalid expert ids paired with valid out_slots alongside miss skips (-1).
    let mixed_ids: [i32; 6] = [-1, 99, 11, N_EXPERT as i32, 15, 7];
    let mixed_ids_dev = ids_buffer(ctx, &mixed_ids);
    for (stag, x_per_slot, has_gate) in [
        ("shared", false, false),
        ("per_slot", true, false),
        ("glu", false, true),
    ] {
        let (x_buf, x_len) = if x_per_slot {
            (&x_slots, x_slots_bytes)
        } else {
            (&x_shared, x_shared_bytes)
        };
        let got_y = testkit::upload_filled(ctx, 0xA5, y_bytes + 16);
        ctx.matvec_expert_routed_on(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: mixed_ids_dev.range(0, n_used * 4).expect("ids"),
                x_q8: x_buf.range(0, x_len).expect("x"),
                x_per_slot,
                y: got_y.range(4, y_bytes).expect("y"),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: N_EXPERT,
                n_used,
                glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
            },
            ExpertKernel::InHouse,
            Some(out_slots_dev.range(0, n_used * 4).expect("out_slots")),
            y_slots_total,
        )
        .unwrap_or_else(|err| panic!("candidate {ty:?} scatter invalid-id {stag}: {err:?}"));
        stream.synchronize().expect("drain");
        let raw = testkit::read_bytes(ctx, &got_y, y_bytes + 16);
        assert_eq!(&raw[..4], &[0xA5; 4], "left redzone {ty:?} {stag}");
        assert_eq!(
            &raw[y_bytes + 4..],
            &[0xA5; 12],
            "right redzone {ty:?} {stag}"
        );
        let mut touched = [false; 8];
        for (slot, &rank) in scatter.iter().enumerate() {
            if rank < 0 {
                continue;
            }
            let r = rank as usize;
            touched[r] = true;
            let off = 4 + r * stride * 4;
            if r + 1 < y_slots_total {
                let gap_off = off + rows * 4;
                assert!(
                    raw[gap_off..off + stride * 4].iter().all(|&b| b == 0xA5),
                    "candidate {ty:?} scatter invalid-id {stag} rank {r} gap modified"
                );
            }
            let id = mixed_ids[slot];
            if id < 0 || id >= N_EXPERT as i32 {
                for &chunk in raw[off..off + rows * 4].as_chunks::<4>().0 {
                    assert_eq!(
                        u32::from_le_bytes(chunk),
                        NAN_BITS,
                        "candidate {ty:?} scatter invalid-id {stag} slot {slot} rank {r} expected quiet NaN"
                    );
                }
            } else {
                let single_id = ids_buffer(ctx, &[id]);
                let ref_y = testkit::upload_filled(ctx, 0x5A, rows * 4);
                let ref_x = if x_per_slot {
                    x_slots.range(r * x_row_bytes, x_row_bytes).expect("ref x")
                } else {
                    x_shared.range(0, x_shared_bytes).expect("ref x")
                };
                ctx.matvec_expert_on(
                    stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                        ids: single_id.range(0, 4).expect("id"),
                        x_q8: ref_x,
                        x_per_slot: false,
                        y: ref_y.range(0, rows * 4).expect("ref y"),
                        y_slot_stride: rows,
                        k,
                        rows,
                        n_expert: N_EXPERT,
                        n_used: 1,
                        glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
                    },
                    ExpertKernel::InHouse,
                )
                .expect("single ref");
                stream.synchronize().expect("drain");
                assert_eq!(
                    &raw[off..off + rows * 4],
                    testkit::read_bytes(ctx, &ref_y, rows * 4).as_slice(),
                    "candidate {ty:?} scatter invalid-id {stag} rank {r} mismatch"
                );
            }
        }
        for (r, &hit) in touched.iter().enumerate() {
            if !hit {
                let base = 4 + r * stride * 4;
                let span = if r + 1 < y_slots_total { stride } else { rows };
                assert!(
                    raw[base..base + span * 4].iter().all(|&b| b == 0xA5),
                    "candidate {ty:?} scatter invalid-id {stag} skipped rank {r} touched"
                );
            }
        }
    }

    // Padded activation row stride (k = 768 -> padded q8_1 stride > 24 * 36) with x_per_slot.
    let (pk, prows) = (768_usize, 64_usize);
    assert!(q8_1_bytes(pk, 1).expect("qrow") > (pk / 32) * 36);
    let (pw_bytes, _) = fixture(ty, prows * N_EXPERT, pk, 0, seed_base + 0x200);
    let pw_stack = testkit::upload_bytes(ctx, &pw_bytes);
    let px_f32: Vec<f32> = (0..N_USED * pk)
        .map(|i| ((i * 19 % 31) as f32 - 15.0) * 0.01)
        .collect();
    let (px_q8, px_bytes) = quantize_test_rows(ctx, stream, &px_f32, pk, N_USED);
    let px_host = testkit::read_bytes(ctx, &px_q8, px_bytes);
    let pids = ids_buffer(ctx, &IDS);
    let py_bytes = N_USED * prows * 4;
    let py = testkit::upload_filled(ctx, 0xAA, py_bytes);
    ctx.matvec_expert_on(
        stream,
        ExpertMatvecCall {
            ty,
            w_stack: pw_stack.range(0, pw_bytes.len()).expect("w"),
            ids: pids.range(0, N_USED * 4).expect("ids"),
            x_q8: px_q8.range(0, px_bytes).expect("x"),
            x_per_slot: true,
            y: py.range(0, py_bytes).expect("y"),
            y_slot_stride: prows,
            k: pk,
            rows: prows,
            n_expert: N_EXPERT,
            n_used: N_USED,
            glu_gate: None,
        },
        ExpertKernel::InHouse,
    )
    .unwrap_or_else(|err| panic!("candidate {ty:?} padded k=768: {err:?}"));
    stream.synchronize().expect("drain");
    let pwant = host_expert_reference(ty, &pw_bytes, None, &px_host, &IDS, true, pk, prows, prows);
    check_rel_rms(
        &format!("candidate {ty:?} padded k=768"),
        &bytes_to_f32(&testkit::read_bytes(ctx, &py, py_bytes)),
        &pwant,
        prows,
        prows,
        N_USED,
    );

    // CUDA graph capture + replay with rewritten ids after pre-warming IQ tables.
    let g_ids = ids_buffer(ctx, &IDS);
    let cap_y = testkit::upload_filled(ctx, 0xAA, N_USED * rows * 4);
    let plan = CapturePlan {
        pins: &[],
        holds: Vec::new(),
    };
    let (graph, ()) = ctx
        .capture(stream, plan, || {
            ctx.matvec_expert_on(
                stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                    ids: g_ids.range(0, N_USED * 4).expect("ids"),
                    x_q8: x_shared.range(0, x_shared_bytes).expect("x"),
                    x_per_slot: false,
                    y: cap_y.range(0, N_USED * rows * 4).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert: N_EXPERT,
                    n_used: N_USED,
                    glu_gate: None,
                },
                ExpertKernel::InHouse,
            )
        })
        .unwrap_or_else(|err| panic!("candidate {ty:?} graph capture: {err:?}"));
    assert_eq!(graph.nodes(), 1, "candidate {ty:?}: expected 1 graph node");
    let rotated: [i32; N_USED] = [9, 1, 15, 7, 3, 3, 0, 15];
    let rotated_bytes: Vec<u8> = rotated.iter().flat_map(|id| id.to_le_bytes()).collect();
    g_ids
        .write_at(stream, 0, &rotated_bytes)
        .expect("rewrite ids");
    graph.launch(stream).expect("replay");
    stream.synchronize().expect("drain replay");
    let eager_y = testkit::upload_filled(ctx, 0x55, N_USED * rows * 4);
    ctx.matvec_expert_on(
        stream,
        ExpertMatvecCall {
            ty,
            w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
            ids: g_ids.range(0, N_USED * 4).expect("ids"),
            x_q8: x_shared.range(0, x_shared_bytes).expect("x"),
            x_per_slot: false,
            y: eager_y.range(0, N_USED * rows * 4).expect("y"),
            y_slot_stride: rows,
            k,
            rows,
            n_expert: N_EXPERT,
            n_used: N_USED,
            glu_gate: None,
        },
        ExpertKernel::InHouse,
    )
    .expect("eager ref");
    stream.synchronize().expect("drain eager");
    assert_eq!(
        testkit::read_bytes(ctx, &cap_y, N_USED * rows * 4),
        testkit::read_bytes(ctx, &eager_y, N_USED * rows * 4),
        "candidate {ty:?}: graph replay mismatch"
    );
}

#[test]
fn inhouse_expert_matvec_matches_reference_for_iq3_and_iq4xs() {
    if !testkit::device_present("inhouse_expert_matvec_matches_reference_for_iq3_and_iq4xs") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    ctx.ensure_iq_expert_tables()
        .expect("pre-warm IQ lookup tables before capture");
    for (ti, &ty) in INHOUSE_CANDIDATE_TYPES.iter().enumerate() {
        let seed_base = 0xD400 + (ti as u32) * 0x1000;
        verify_candidate_modes_and_id_guard(&ctx, &stream, ty, seed_base);
        verify_candidate_scatter_padded_and_graph(&ctx, &stream, ty, seed_base);
    }
}

fn verify_default_off_inhouse_plain_and_glu(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    (k, rows, stride): (usize, usize, usize),
    seed_base: u32,
) {
    use crate::kernels::cuda::resident::matvec_gguf_f32::tests::fixture;
    assert_eq!(ExpertKernel::of(ty), ExpertKernel::Window);
    let (w_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, seed_base);
    let (g_bytes, _) = fixture(ty, rows * N_EXPERT, k, 0, seed_base + 0x100);
    let w_stack = testkit::upload_bytes(ctx, &w_bytes);
    let g_stack = testkit::upload_bytes(ctx, &g_bytes);
    let x_shared_f32: Vec<f32> = (0..k)
        .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.01)
        .collect();
    let x_slot_f32: Vec<f32> = (0..N_USED * k)
        .map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01)
        .collect();
    let (x_shared, x_shared_bytes) = quantize_test_rows(ctx, stream, &x_shared_f32, k, 1);
    let (x_slot, x_slot_bytes) = quantize_test_rows(ctx, stream, &x_slot_f32, k, N_USED);
    let x_shared_host = testkit::read_bytes(ctx, &x_shared, x_shared_bytes);
    let x_slot_host = testkit::read_bytes(ctx, &x_slot, x_slot_bytes);
    let ids = ids_buffer(ctx, &IDS);
    let y_total = stride * N_USED * 4;
    let y_active = (stride * (N_USED - 1) + rows) * 4;
    for (tag, x_per_slot, has_gate, fill) in [
        ("shared", false, false, 0xAA_u8),
        ("per_slot", true, false, 0x55_u8),
        ("glu", false, true, 0xCC_u8),
    ] {
        let (x_buf, x_len, x_host) = if x_per_slot {
            (&x_slot, x_slot_bytes, &x_slot_host)
        } else {
            (&x_shared, x_shared_bytes, &x_shared_host)
        };
        let y = testkit::upload_filled(ctx, fill, y_total);
        ctx.matvec_expert_on(
            stream,
            ExpertMatvecCall {
                ty,
                w_stack: w_stack.range(0, w_bytes.len()).expect("w"),
                ids: ids.range(0, N_USED * 4).expect("ids"),
                x_q8: x_buf.range(0, x_len).expect("x"),
                x_per_slot,
                y: y.range(0, y_active).expect("y"),
                y_slot_stride: stride,
                k,
                rows,
                n_expert: N_EXPERT,
                n_used: N_USED,
                glu_gate: has_gate.then(|| g_stack.range(0, g_bytes.len()).expect("g")),
            },
            ExpertKernel::InHouse,
        )
        .unwrap_or_else(|err| panic!("default-off {ty:?} k={k} {tag}: {err:?}"));
        stream.synchronize().expect("drain");
        let ours = testkit::read_bytes(ctx, &y, y_total);
        for slot in 0..N_USED {
            assert!(
                ours[slot * stride * 4 + rows * 4..(slot + 1) * stride * 4]
                    .iter()
                    .all(|&b| b == fill),
                "default-off {ty:?} k={k} {tag} slot {slot}: gap modified"
            );
        }
        let want = host_expert_reference(
            ty,
            &w_bytes,
            has_gate.then_some(g_bytes.as_slice()),
            x_host,
            &IDS,
            x_per_slot,
            k,
            rows,
            stride,
        );
        check_rel_rms(
            &format!("default-off {ty:?} k={k} {tag}"),
            &bytes_to_f32(&ours),
            &want,
            stride,
            rows,
            N_USED,
        );
    }
}

#[test]
fn inhouse_expert_matvec_matches_reference_for_q3k_and_iq1m() {
    if !testkit::device_present("inhouse_expert_matvec_matches_reference_for_q3k_and_iq1m") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    ctx.ensure_iq_expert_tables()
        .expect("pre-warm IQ lookup tables before capture");
    for (ti, ty) in [QuantType::Q3K, QuantType::Iq1M].into_iter().enumerate() {
        let seed_base = 0xE800 + (ti as u32) * 0x1000;
        verify_default_off_inhouse_plain_and_glu(&ctx, &stream, ty, (512, 65, 88), seed_base);
        verify_candidate_scatter_padded_and_graph(&ctx, &stream, ty, seed_base);
    }
    // Q3_K LanesPerRow=8 (odd n_sb=3, row_bytes=330, 2-byte-only row starts) and LanesPerRow=32
    // (n_sb=8, total_rows=264 <= 4096).
    verify_default_off_inhouse_plain_and_glu(&ctx, &stream, QuantType::Q3K, (768, 33, 40), 0x10800);
    verify_default_off_inhouse_plain_and_glu(
        &ctx,
        &stream,
        QuantType::Q3K,
        (2048, 33, 40),
        0x10C00,
    );
}
