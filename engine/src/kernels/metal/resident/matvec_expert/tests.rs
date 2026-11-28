use half::{bf16, f16};

use super::super::super::{DeviceBuffer, MetalContext};
use super::{DenseDtype, ExpertMatvecCall};
use crate::EngError;

fn context() -> MetalContext {
    MetalContext::new().expect("Metal context")
}

fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> DeviceBuffer {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    ctx.upload(&bytes).expect("upload f32s")
}

fn read_f32s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let raw = buf.read(0, count * 4).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn encode_weights(values: &[f32], dtype: DenseDtype) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut decoded = Vec::with_capacity(values.len());
    for &v in values {
        match dtype {
            DenseDtype::F16 => {
                let code = f16::from_f32(v);
                bytes.extend_from_slice(&code.to_bits().to_le_bytes());
                decoded.push(code.to_f32());
            }
            DenseDtype::Bf16 => {
                let code = bf16::from_f32(v);
                bytes.extend_from_slice(&code.to_bits().to_le_bytes());
                decoded.push(code.to_f32());
            }
        }
    }
    (bytes, decoded)
}

fn upload_i32s(ctx: &MetalContext, values: &[i32]) -> DeviceBuffer {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    ctx.upload(&bytes).expect("upload i32s")
}

#[allow(clippy::too_many_arguments)]
fn host_expert_matvec(
    w_decoded: &[f32],
    ids: &[i32],
    x: &[f32],
    x_per_slot: bool,
    rows: usize,
    k: usize,
    n_expert: usize,
    y_slot_stride: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; ids.len() * y_slot_stride];
    for (slot, &id) in ids.iter().enumerate() {
        if id < 0 || (id as usize) >= n_expert {
            for r in 0..rows {
                out[slot * y_slot_stride + r] = f32::from_bits(0x7fc0_0000);
            }
            continue;
        }
        let e = id as usize;
        let xrow = if x_per_slot {
            &x[slot * k..(slot + 1) * k]
        } else {
            &x[..k]
        };
        for r in 0..rows {
            let wrow = &w_decoded[(e * rows + r) * k..(e * rows + r + 1) * k];
            let mut acc = 0.0f32;
            for c in 0..k {
                acc += wrow[c] * xrow[c];
            }
            out[slot * y_slot_stride + r] = acc;
        }
    }
    out
}

#[test]
fn matvec_expert_matches_host_for_f16_and_bf16_shared_and_per_slot() {
    let ctx = context();
    for dtype in [DenseDtype::F16, DenseDtype::Bf16] {
        for (k, rows, n_expert, ids, x_per_slot, y_slot_stride) in [
            // Vector path (k % 8 == 0, >= 256), shared x into strided [slot][2*rows] gate|up.
            (264usize, 13usize, 6usize, vec![4i32, 1, 5], false, 26usize),
            // Scalar path (unaligned k), per-slot x down projection.
            (19usize, 11usize, 5usize, vec![3i32, 0], true, 11usize),
        ] {
            let n_used = ids.len();
            let raw_w: Vec<f32> = (0..n_expert * rows * k)
                .map(|i| (((i * 37 + 13) % 29) as f32 - 14.0) * 0.03125)
                .collect();
            let (w_bytes, w_decoded) = encode_weights(&raw_w, dtype);
            let x_rows = if x_per_slot { n_used } else { 1 };
            let x: Vec<f32> = (0..x_rows * k)
                .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.0625)
                .collect();
            let expected = host_expert_matvec(
                &w_decoded,
                &ids,
                &x,
                x_per_slot,
                rows,
                k,
                n_expert,
                y_slot_stride,
            );

            let w_buf = ctx.upload(&w_bytes).expect("upload w");
            let ids_buf = upload_i32s(&ctx, &ids);
            let x_buf = upload_f32s(&ctx, &x);
            let y_buf = upload_f32s(&ctx, &vec![-99.0f32; n_used * y_slot_stride]);
            let y_span = ((n_used - 1) * y_slot_stride + rows) * 4;

            ctx.matvec_expert(ExpertMatvecCall {
                dtype,
                w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                ids: ids_buf.range(0, ids_buf.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                x_per_slot,
                y: y_buf.range(0, y_span).unwrap(),
                y_slot_stride,
                k,
                rows,
                n_expert,
                n_used,
            })
            .expect("matvec_expert");

            let got = read_f32s(&y_buf, n_used * y_slot_stride);
            for slot in 0..n_used {
                for r in 0..rows {
                    let idx = slot * y_slot_stride + r;
                    let diff = (got[idx] - expected[idx]).abs();
                    assert!(
                        diff <= 1e-4 * expected[idx].abs().max(1.0),
                        "{dtype:?} k={k} slot={slot} r={r}: got={} expected={} diff={diff}",
                        got[idx],
                        expected[idx]
                    );
                }
                for r in rows..y_slot_stride {
                    let idx = slot * y_slot_stride + r;
                    assert_eq!(got[idx], -99.0, "stride padding must remain untouched");
                }
            }
        }
    }
}

#[test]
fn matvec_expert_writes_quiet_nan_for_out_of_range_ids_and_guards_nonfinite_weights() {
    let ctx = context();
    let (rows, k, n_expert) = (5usize, 16usize, 4usize);
    let mut raw_w: Vec<f32> = (0..n_expert * rows * k)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
        .collect();
    // Poison expert 2 with NaN; unselected calls must still succeed, selected call must fail drain.
    raw_w[2 * rows * k + 3] = f32::NAN;
    let (w_bytes, w_decoded) = encode_weights(&raw_w, DenseDtype::Bf16);
    let x: Vec<f32> = (0..k).map(|i| (i as f32 + 1.0) * 0.25).collect();

    let w_buf = ctx.upload(&w_bytes).expect("upload w");
    let x_buf = upload_f32s(&ctx, &x);

    // Out-of-range ids (-1 and n_expert) alongside valid expert 1 (skipping poisoned expert 2).
    let ids = [-1i32, 1, n_expert as i32];
    let ids_buf = upload_i32s(&ctx, &ids);
    let y_buf = upload_f32s(&ctx, &vec![0.0f32; ids.len() * rows]);
    ctx.matvec_expert(ExpertMatvecCall {
        dtype: DenseDtype::Bf16,
        w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
        ids: ids_buf.range(0, ids_buf.bytes()).unwrap(),
        x: x_buf.range(0, x_buf.bytes()).unwrap(),
        x_per_slot: false,
        y: y_buf.range(0, y_buf.bytes()).unwrap(),
        y_slot_stride: rows,
        k,
        rows,
        n_expert,
        n_used: ids.len(),
    })
    .expect("unselected poisoned expert must not fail");

    let got = read_f32s(&y_buf, ids.len() * rows);
    let expected = host_expert_matvec(&w_decoded, &ids, &x, false, rows, k, n_expert, rows);
    for r in 0..rows {
        assert_eq!(got[r].to_bits(), 0x7fc0_0000);
        assert_eq!(got[2 * rows + r].to_bits(), 0x7fc0_0000);
        assert!((got[rows + r] - expected[rows + r]).abs() <= 1e-5);
    }

    // Selecting poisoned expert 2 must refuse on drain.
    let bad_ids_buf = upload_i32s(&ctx, &[2]);
    let bad_y = upload_f32s(&ctx, &vec![0.0f32; rows]);
    let err = ctx
        .matvec_expert(ExpertMatvecCall {
            dtype: DenseDtype::Bf16,
            w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
            ids: bad_ids_buf.range(0, bad_ids_buf.bytes()).unwrap(),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            x_per_slot: false,
            y: bad_y.range(0, bad_y.bytes()).unwrap(),
            y_slot_stride: rows,
            k,
            rows,
            n_expert,
            n_used: 1,
        })
        .expect_err("nonfinite weight in active expert must fail");
    assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
}

#[test]
fn matvec_expert_refuses_invalid_geometry_and_overlap() {
    let ctx = context();
    let w_buf = ctx.allocate(4 * 4 * 8 * 2).unwrap();
    let ids_buf = upload_i32s(&ctx, &[0, 1]);
    let x_buf = upload_f32s(&ctx, &[1.0f32; 8]);
    let y_buf = upload_f32s(&ctx, &[0.0f32; 8]);

    let bad_stride = ctx
        .matvec_expert(ExpertMatvecCall {
            dtype: DenseDtype::F16,
            w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
            ids: ids_buf.range(0, ids_buf.bytes()).unwrap(),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            x_per_slot: false,
            y: y_buf.range(0, y_buf.bytes()).unwrap(),
            y_slot_stride: 3,
            k: 8,
            rows: 4,
            n_expert: 4,
            n_used: 2,
        })
        .expect_err("y_slot_stride < rows must fail");
    assert!(matches!(bad_stride, EngError::BadRequest(_)));

    let overlap = ctx
        .matvec_expert(ExpertMatvecCall {
            dtype: DenseDtype::F16,
            w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
            ids: ids_buf.range(0, ids_buf.bytes()).unwrap(),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            x_per_slot: false,
            y: x_buf.range(0, x_buf.bytes()).unwrap(),
            y_slot_stride: 4,
            k: 8,
            rows: 4,
            n_expert: 4,
            n_used: 2,
        })
        .expect_err("y overlapping x must fail");
    assert!(matches!(overlap, EngError::BadRequest(_)));
}
