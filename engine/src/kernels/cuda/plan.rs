//! Device-memory admission for the CUDA loader.
//!
//! Pure arithmetic over byte counts. Nothing here calls CUDA, so the admission test also runs on
//! hosts without a driver. The loader computes the device size of every tensor and adds the KV
//! cache, work buffers, and headroom. It compares the sum with the free device memory before the
//! first upload.

use crate::EngError;
use crate::weights::{GgufType, SMALL_VECTOR_BYTES};

/// Rows and columns of one tile of the vendored `mma884` layout.
pub(crate) const TILE_ROWS: u64 = 8;
pub(crate) const TILE_COLS: u64 = 256;
/// `kern::kMaxK`: the longest row the vendored matmul accepts.
pub(crate) const MAX_COLS: u64 = 32768;
/// Bytes of one tile: `kTileVecs` of `mma884::Q4_K`, `mma884::Q6_K` and `mma884::Q8_0` times 16.
/// Q4_K, Q8_0 and Q5_0 tiles hold the same bytes as their ggml blocks. Q6_K tiles add precomputed
/// fp16 scales and are larger than the ggml blocks. A Q5_0 tile holds 8 rows of 128 values (4
/// blocks of 22 bytes per row). The host builds it, not the vendored repack.
const Q4K_TILE_BYTES: u64 = 72 * 16;
const Q6K_TILE_BYTES: u64 = 112 * 16;
const Q8_0_TILE_BYTES: u64 = 136 * 16;
const Q5_0_TILE_BYTES: u64 = 44 * 16;
const Q5_0_TILE_COLS: u64 = 128;

fn tile_cols(ty: GgufType) -> u64 {
    match ty {
        GgufType::Q50 => Q5_0_TILE_COLS,
        _ => TILE_COLS,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Demand {
    pub(crate) tensors: u64,
    pub(crate) kv_cache: u64,
    pub(crate) work: u64,
    pub(crate) headroom: u64,
}

/// Device bytes of the tensor `name` after upload.
///
/// `dims` is in GGUF order: `dims[0]` is the row length, and the product of the rest is the row
/// count. The layout stores Q4_K, Q6_K, Q8_0 and Q5_0 as tiles. Thus their row length must be a
/// multiple of the tile columns (256, or 128 for Q5_0) and at most 32768. Their row count must
/// also be a multiple of 8. The layout stores F32 and F16 as read. Any other type, or a shape the
/// tiles cannot hold, fails with `EngError::Checkpoint` naming the tensor.
pub(crate) fn device_bytes(name: &str, ty: GgufType, dims: &[u64]) -> Result<u64, EngError> {
    let overflow = || EngError::MemoryPlan(format!("tensor {name}: device size overflows u64"));
    let (&cols, rest) = dims
        .split_first()
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {name} has no dimensions")))?;
    let rows = rest
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(overflow)?;
    let elements = rows.checked_mul(cols).ok_or_else(overflow)?;
    let tile_bytes = match ty {
        GgufType::F32 => return elements.checked_mul(4).ok_or_else(overflow),
        // A small half vector (norm, bias, gate: `GgufTensor::is_small_half_vector`) widens to
        // F32 at upload; a half matrix, or a vector of a MiB or more, is the source size, which
        // is also what a Q8_0 encode of it reads.
        GgufType::F16 | GgufType::Bf16
            if dims.len() == 1 && elements.saturating_mul(2) < SMALL_VECTOR_BYTES =>
        {
            return elements.checked_mul(4).ok_or_else(overflow);
        }
        GgufType::F16 | GgufType::Bf16 => return elements.checked_mul(2).ok_or_else(overflow),
        GgufType::Q4K => Q4K_TILE_BYTES,
        GgufType::Q6K => Q6K_TILE_BYTES,
        GgufType::Q80 => Q8_0_TILE_BYTES,
        GgufType::Q50 => Q5_0_TILE_BYTES,
        other => {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} has type {other:?}, which the CUDA backend does not load"
            )));
        }
    };
    check_tile_shape(name, ty, rows, cols)?;
    (rows / TILE_ROWS)
        .checked_mul(cols / tile_cols(ty))
        .and_then(|tiles| tiles.checked_mul(tile_bytes))
        .ok_or_else(overflow)
}

/// Values per block and bytes per block of the native-layout types. These include the vendored four
/// plus the in-house Q5_K (176 bytes per 256) and Q4_0 (18 bytes per 32).
const fn native_block(ty: GgufType) -> Option<(u64, u64)> {
    match ty {
        GgufType::Q4K => Some((256, 144)),
        GgufType::Q6K => Some((256, 210)),
        GgufType::Q80 => Some((32, 34)),
        GgufType::Q50 => Some((32, 22)),
        GgufType::Q5K => Some((256, 176)),
        GgufType::Q40 => Some((32, 18)),
        GgufType::Q3K => Some((256, 110)),
        // The in-house codebook matvec types (native/resident/matvec_gguf.cu).
        GgufType::Iq4Nl => Some((32, 18)),
        GgufType::Q20 => Some((64, 18)),
        GgufType::Iq2Xxs => Some((256, 66)),
        GgufType::Iq2Xs => Some((256, 74)),
        GgufType::Iq2S => Some((256, 82)),
        GgufType::Iq3Xxs => Some((256, 98)),
        GgufType::Iq3S => Some((256, 110)),
        GgufType::Iq4Xs => Some((256, 136)),
        GgufType::Q2K => Some((256, 84)),
        GgufType::Iq1S => Some((256, 50)),
        GgufType::Iq1M => Some((256, 56)),
        GgufType::Mxfp4 => Some((32, 17)),
        _ => None,
    }
}

/// Device bytes of the tensor `name` after a native upload: the file's own blocks, row-major,
/// exactly the source bytes. This covers Q4_K, Q5_0, Q6_K, Q8_0, Q5_K and Q4_0. There is no 8-row
/// rule and no tile-column rule. Any row count from one up loads. `dims[0]` must be a positive
/// multiple of the type's block size up to `MAX_COLS`. The count differs from the tiles only for
/// Q6_K, which needs 1680 native against 1792 tile bytes per 8x256 rows. F32 and F16 count as in
/// [`device_bytes`]: both layouts load them as raw copies. Any other type fails with
/// `EngError::Checkpoint` naming the tensor.
pub(crate) fn native_device_bytes(name: &str, ty: GgufType, dims: &[u64]) -> Result<u64, EngError> {
    if matches!(ty, GgufType::F32 | GgufType::F16 | GgufType::Bf16) {
        return device_bytes(name, ty, dims);
    }
    let overflow = || EngError::MemoryPlan(format!("tensor {name}: device size overflows u64"));
    let (&cols, rest) = dims
        .split_first()
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {name} has no dimensions")))?;
    let rows = rest
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(overflow)?;
    let Some((block_size, block_bytes)) = native_block(ty) else {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has type {ty:?}, which the CUDA native weights do not take"
        )));
    };
    if rows == 0 || cols == 0 || !cols.is_multiple_of(block_size) || cols > MAX_COLS {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} ({ty:?}) has {rows} rows of {cols}; the native layout needs rows \
             above zero and a row length that is a multiple of {block_size} up to {MAX_COLS}"
        )));
    }
    rows.checked_mul(cols / block_size)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or_else(overflow)
}

/// Device bytes of a plain float matrix a native load encodes to Q8_0 blocks: 34 bytes per 32
/// values of every row. The planner and the encoding upload both size the tensor with this
/// function, so admission counts what the upload writes. `dims[0]` must be a multiple of 32.
pub(crate) fn q8_0_encoded_bytes(name: &str, dims: &[u64]) -> Result<u64, EngError> {
    let overflow = || EngError::MemoryPlan(format!("tensor {name}: device size overflows u64"));
    let (&cols, rest) = dims
        .split_first()
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {name} has no dimensions")))?;
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has rows of {cols} values; the Q8_0 encode needs a multiple of 32"
        )));
    }
    let rows = rest
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(overflow)?;
    rows.checked_mul(cols / 32)
        .and_then(|blocks| blocks.checked_mul(34))
        .ok_or_else(overflow)
}

/// One device's slice of a native tensor. It holds the dims it uploads under, its device bytes,
/// and the source byte segments that assemble it, in upload order. Segments are relative to the
/// tensor's first data byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorSlice {
    pub(crate) dims: Vec<u64>,
    pub(crate) bytes: u64,
    pub(crate) segments: Vec<(u64, u64)>,
}

/// Values and bytes of one indivisible unit of `ty` along a row: a native
/// quantization block, or one element for the raw types. A column cut may
/// only land between units.
const fn slice_unit(ty: GgufType) -> Option<(u64, u64)> {
    match ty {
        GgufType::F32 => Some((1, 4)),
        GgufType::F16 | GgufType::Bf16 => Some((1, 2)),
        _ => native_block(ty),
    }
}

/// Plans the slice of a native tensor covering columns `cols` and rows `rows` (both in values, in
/// GGUF order). In that order, `dims[0]` is the row length, `dims[1]` is the rows per plane,
/// and `dims[2]` is the planes of a stack. The row range applies inside every plane, which is
/// how an expert stack is cut by intermediate width. The full tensor must itself satisfy the native
/// layout rules, exactly as [`native_device_bytes`] checks them. The slice bytes equal
/// that function's count on the sliced dims. Thus admission and assembly can never disagree. A
/// whole-tensor slice is one segment. The 1-device upload is byte-identical to today's.
#[cfg(test)]
pub(crate) fn plan_slice(
    name: &str,
    ty: GgufType,
    dims: &[u64],
    cols: std::ops::Range<u64>,
    rows: std::ops::Range<u64>,
) -> Result<TensorSlice, EngError> {
    plan_slice_rows(name, ty, dims, cols, &[rows])
}

/// Like [`plan_slice`], with several row ranges concatenated in order. The sliced tensor's rows are
/// the ranges' rows in the given order. A fused tensor whose rows group several logical matrices
/// slices into one range per group. For example, the DeltaNet `attn_qkv` channels are Q, then K,
/// then V. The device layout keeps that order. Ranges must be ascending and disjoint.
pub(crate) fn plan_slice_rows(
    name: &str,
    ty: GgufType,
    dims: &[u64],
    cols: std::ops::Range<u64>,
    rows: &[std::ops::Range<u64>],
) -> Result<TensorSlice, EngError> {
    let refuse = |detail: String| EngError::Checkpoint(format!("tensor {name}: {detail}"));
    let Some((unit_values, unit_bytes)) = slice_unit(ty) else {
        return Err(refuse(format!(
            "type {ty:?} has no native block to slice on"
        )));
    };
    if dims.is_empty() || dims.len() > 3 {
        return Err(refuse(format!(
            "rank {} is outside the sliced ranks 1..=3",
            dims.len()
        )));
    }
    let (full_cols, full_rows, planes) = (
        dims[0],
        dims.get(1).copied().unwrap_or(1),
        dims.get(2).copied().unwrap_or(1),
    );
    // The full tensor must be a legal native tensor before any cut of it is.
    native_device_bytes(name, ty, dims)?;
    if cols.start >= cols.end || cols.end > full_cols {
        return Err(refuse(format!(
            "column range {cols:?} is outside 0..{full_cols} or empty"
        )));
    }
    if !cols.start.is_multiple_of(unit_values) || !cols.end.is_multiple_of(unit_values) {
        return Err(refuse(format!(
            "column range {cols:?} splits a {unit_values}-value block of {ty:?}"
        )));
    }
    if rows.is_empty() {
        return Err(refuse("the slice takes no row ranges".into()));
    }
    let mut previous_end = 0u64;
    for range in rows {
        if range.start >= range.end || range.end > full_rows || range.start < previous_end {
            return Err(refuse(format!(
                "row ranges {rows:?} are empty, overlapping, or outside 0..{full_rows}"
            )));
        }
        previous_end = range.end;
    }
    let rows_in_slice: u64 = rows.iter().map(|r| r.end - r.start).sum();
    let mut slice_dims = dims.to_vec();
    slice_dims[0] = cols.end - cols.start;
    if slice_dims.len() > 1 {
        slice_dims[1] = rows_in_slice;
    } else if rows.len() != 1 || rows[0] != (0..1) {
        return Err(refuse("a rank-1 tensor takes the row range 0..1".into()));
    }
    let bytes = native_device_bytes(name, ty, &slice_dims)?;
    let overflow = || EngError::MemoryPlan(format!("tensor {name}: slice size overflows u64"));
    let row_bytes = (full_cols / unit_values)
        .checked_mul(unit_bytes)
        .ok_or_else(overflow)?;
    let slice_row_bytes = ((cols.end - cols.start) / unit_values)
        .checked_mul(unit_bytes)
        .ok_or_else(overflow)?;
    let col_offset = (cols.start / unit_values)
        .checked_mul(unit_bytes)
        .ok_or_else(overflow)?;
    let whole_cols = cols.start == 0 && cols.end == full_cols;
    let mut segments = Vec::new();
    for plane in 0..planes {
        let plane_base = plane
            .checked_mul(full_rows)
            .and_then(|r| r.checked_mul(row_bytes))
            .ok_or_else(overflow)?;
        for range in rows {
            if whole_cols {
                let start = plane_base
                    .checked_add(range.start.checked_mul(row_bytes).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?;
                let len = (range.end - range.start)
                    .checked_mul(row_bytes)
                    .ok_or_else(overflow)?;
                segments.push((start, len));
            } else {
                for row in range.clone() {
                    let start = plane_base
                        .checked_add(row.checked_mul(row_bytes).ok_or_else(overflow)?)
                        .and_then(|s| s.checked_add(col_offset))
                        .ok_or_else(overflow)?;
                    segments.push((start, slice_row_bytes));
                }
            }
        }
    }
    let assembled = segments
        .iter()
        .try_fold(0u64, |sum, &(_, len)| sum.checked_add(len))
        .ok_or_else(overflow)?;
    if assembled != bytes {
        return Err(EngError::MemoryPlan(format!(
            "tensor {name}: slice segments hold {assembled} bytes, admission counted {bytes}"
        )));
    }
    Ok(TensorSlice {
        dims: slice_dims,
        bytes,
        segments,
    })
}

/// Assembles a planned slice from the tensor's source bytes. The loader reads the same
/// segments from the file instead of a memory slice. Both consume [`TensorSlice::segments`]
/// and nothing else.
pub(crate) fn assemble_slice(source: &[u8], slice: &TensorSlice) -> Result<Vec<u8>, EngError> {
    let total = usize::try_from(slice.bytes).map_err(|_| {
        EngError::MemoryPlan("cuda slice assembly: byte count overflows usize".into())
    })?;
    let mut out = Vec::with_capacity(total);
    for &(offset, len) in &slice.segments {
        let (offset, len) = (usize::try_from(offset), usize::try_from(len));
        let segment = offset
            .ok()
            .zip(len.ok())
            .and_then(|(o, l)| source.get(o..o.checked_add(l)?))
            .ok_or_else(|| {
                EngError::Checkpoint(
                    "cuda slice assembly: a segment runs past the tensor bytes".into(),
                )
            })?;
        out.extend_from_slice(segment);
    }
    Ok(out)
}

fn check_tile_shape(name: &str, ty: GgufType, rows: u64, cols: u64) -> Result<(), EngError> {
    let tile_cols = tile_cols(ty);
    if rows == 0
        || !rows.is_multiple_of(TILE_ROWS)
        || cols == 0
        || !cols.is_multiple_of(tile_cols)
        || cols > MAX_COLS
    {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} ({ty:?}) has {rows} rows of {cols}; the CUDA tiles need rows a \
             multiple of {TILE_ROWS} and a row length that is a multiple of {tile_cols} up \
             to {MAX_COLS}"
        )));
    }
    Ok(())
}

fn resolve_integrated_for_admission_with(
    ledger_active: bool,
    query_integrated: impl FnOnce() -> Result<bool, EngError>,
    is_missing_device: impl FnOnce(&EngError) -> bool,
) -> Result<bool, EngError> {
    match query_integrated() {
        Ok(flag) => Ok(flag),
        Err(err) if !ledger_active && is_missing_device(&err) => Ok(false),
        Err(err) => Err(EngError::MemoryPlan(format!(
            "cuda admission: failed to query unified-memory topology{}: {err:?}",
            if ledger_active {
                " with HostLedger active"
            } else {
                ""
            }
        ))),
    }
}

fn admit_with_topology(
    demand: &Demand,
    free: u64,
    integrated: bool,
    others_promised: u64,
) -> Result<u64, EngError> {
    let required = [demand.kv_cache, demand.work, demand.headroom]
        .into_iter()
        .try_fold(demand.tensors, u64::checked_add)
        .ok_or_else(|| EngError::MemoryPlan("cuda admission: demand overflows u64".to_owned()))?;
    let free = if integrated {
        free.saturating_sub(others_promised)
    } else {
        free
    };
    if required > free {
        let less = if integrated {
            " less the other loading engines' promises"
        } else {
            ""
        };
        return Err(EngError::MemoryPlan(format!(
            "cuda admission: need {required} bytes (tensors {}, KV cache {}, work {}, \
             headroom {}), device has {free} free{less}",
            demand.tensors, demand.kv_cache, demand.work, demand.headroom
        )));
    }
    Ok(required)
}

/// Admits `demand` against `free` device bytes and returns the bytes required.
///
/// Fails with `EngError::MemoryPlan` for a sum that exceeds `free` or overflows. It also
/// returns that error for undetermined unified-memory topology or host-ledger coordination on
/// an active GPU or with `HostLedger` enabled.
pub(crate) fn admit(demand: &Demand, free: u64) -> Result<u64, EngError> {
    // On a unified-memory device the pool is one: inspecting the other loading engines'
    // promises, deciding, and publishing this plan's device figure run under the host ledger
    // lock and fail closed when enabled accounting is unavailable. A discrete card keeps its own
    // accounting.
    let ledger_active = crate::family::mem::HostLedger::is_active();
    let integrated =
        resolve_integrated_for_admission_with(ledger_active, super::device_is_integrated, |err| {
            super::device_gate::missing_device_status(err, super::latched_status())
        })?;
    if integrated {
        return crate::family::mem::HostLedger::try_admission(|| {
            let others_promised = crate::family::mem::HostLedger::try_others_promised_bytes()?;
            let required = admit_with_topology(demand, free, true, others_promised)?;
            crate::family::mem::HostLedger::try_record_device(
                required,
                "the device plan on unified memory",
            )?;
            Ok(required)
        });
    }
    admit_with_topology(demand, free, false, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan's block table and the format layer's list of natively served types are one set,
    /// with the geometry of the format.
    #[test]
    fn the_native_block_table_matches_the_types_the_format_layer_lists() {
        for id in 0..=64 {
            let Ok(ty) = GgufType::from_id(id) else {
                continue;
            };
            assert_eq!(native_block(ty).is_some(), ty.has_native_kernel(), "{ty:?}");
            if let Some((values, bytes)) = native_block(ty) {
                assert_eq!(
                    (values, bytes),
                    (ty.block_elems(), ty.block_bytes()),
                    "{ty:?}"
                );
            }
        }
    }

    const DEMAND: Demand = Demand {
        tensors: 600,
        kv_cache: 200,
        work: 100,
        headroom: 100,
    };

    #[test]
    fn admission_accepts_a_plan_that_fits_exactly() {
        if !crate::test_support::enter_without_host_ledger(
            "kernels::cuda::plan::tests::admission_accepts_a_plan_that_fits_exactly",
        ) {
            return;
        }
        assert_eq!(admit(&DEMAND, 1000), Ok(1000));
    }

    #[test]
    fn admission_rejects_an_oversized_plan_with_memory_plan() {
        if !crate::test_support::enter_without_host_ledger(
            "kernels::cuda::plan::tests::admission_rejects_an_oversized_plan_with_memory_plan",
        ) {
            return;
        }
        let error = admit(&DEMAND, 999).expect_err("one byte short must fail");
        let EngError::MemoryPlan(message) = error else {
            panic!("expected MemoryPlan, got {error:?}");
        };
        assert!(message.contains("need 1000 bytes"), "{message}");
        assert!(message.contains("headroom 100"), "{message}");
        // The contract is the device class's: a discrete card is told its free bytes; a
        // unified-memory device is told they come less the other loading engines' promises.
        let less = if super::super::device_is_integrated().unwrap_or(false) {
            " less the other loading engines' promises"
        } else {
            ""
        };
        assert!(
            message.ends_with(&format!("device has 999 free{less}")),
            "{message}"
        );
    }

    #[test]
    fn admission_rejects_an_overflowing_demand() {
        let demand = Demand {
            headroom: u64::MAX,
            ..DEMAND
        };
        assert!(matches!(
            admit(&demand, u64::MAX),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[test]
    fn unified_topology_query_fails_closed_when_ledger_active_or_device_present() {
        let query_err = || {
            Err(EngError::Backend {
                operation: "cuda query",
                message: "driver error (status -1)".to_owned(),
            })
        };
        assert!(matches!(
            resolve_integrated_for_admission_with(true, query_err, |_| true),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(matches!(
            resolve_integrated_for_admission_with(false, query_err, |_| false),
            Err(EngError::MemoryPlan(_))
        ));
        assert_eq!(
            resolve_integrated_for_admission_with(false, query_err, |_| true),
            Ok(false)
        );
        assert_eq!(
            resolve_integrated_for_admission_with(true, || Ok(true), |_| false),
            Ok(true)
        );
        assert_eq!(admit_with_topology(&DEMAND, 1200, true, 200), Ok(1000));
        let err = admit_with_topology(&DEMAND, 1200, true, 201)
            .expect_err("promised bytes must reduce unified headroom");
        assert!(
            matches!(err, EngError::MemoryPlan(ref msg) if msg.contains("less the other loading engines' promises")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn dense_tensors_keep_their_file_size() {
        assert_eq!(device_bytes("norm", GgufType::F32, &[5]), Ok(20));
        assert_eq!(device_bytes("table", GgufType::F16, &[3, 7]), Ok(42));
        // BF16 counts as F16 and a half vector counts as the F32 it widens to.
        assert_eq!(device_bytes("table", GgufType::Bf16, &[3, 7]), Ok(42));
        assert_eq!(device_bytes("norm", GgufType::Bf16, &[5]), Ok(20));
        assert_eq!(device_bytes("norm", GgufType::F16, &[5]), Ok(20));
        // A one-dimensional half tensor of a MiB or more is not a small vector: it keeps its
        // two bytes per element (the rule of `GgufTensor::is_small_half_vector`).
        let over = (SMALL_VECTOR_BYTES / 2) + 1;
        assert_eq!(device_bytes("big", GgufType::F16, &[over]), Ok(over * 2));
        assert_eq!(device_bytes("big", GgufType::Bf16, &[over]), Ok(over * 2));
        assert_eq!(
            device_bytes("small", GgufType::F16, &[over - 2]),
            Ok((over - 2) * 4)
        );
    }

    #[test]
    fn a_bf16_matrix_slices_on_its_two_byte_elements() {
        let slice = plan_slice("g", GgufType::Bf16, &[64, 4], 0..32, 0..2).expect("slice");
        assert_eq!(slice.dims, vec![32, 2]);
        assert_eq!(slice.bytes, 32 * 2 * 2);
    }

    #[test]
    fn an_encoded_float_matrix_counts_its_q8_0_blocks() {
        // 4 rows of 64 values: 2 blocks of 34 bytes per row, whatever the source float type.
        assert_eq!(q8_0_encoded_bytes("w", &[64, 4]), Ok(4 * 2 * 34));
        assert_eq!(q8_0_encoded_bytes("w", &[2048, 32]), Ok(32 * 64 * 34));
        assert!(q8_0_encoded_bytes("w", &[100, 4]).is_err());
        assert!(q8_0_encoded_bytes("w", &[]).is_err());
    }

    #[test]
    fn tiled_tensors_use_the_tile_size() {
        // 16 rows of 512: 2 x 2 tiles.
        assert_eq!(device_bytes("w", GgufType::Q4K, &[512, 16]), Ok(4 * 1152));
        assert_eq!(device_bytes("w", GgufType::Q6K, &[512, 16]), Ok(4 * 1792));
        // Q8_0 tiles hold the 64 ggml blocks of 34 bytes each.
        assert_eq!(device_bytes("w", GgufType::Q80, &[512, 16]), Ok(4 * 2176));
        // An expert stack [k, n, experts] counts all rows.
        assert_eq!(device_bytes("e", GgufType::Q4K, &[256, 8, 3]), Ok(3 * 1152));
    }

    #[test]
    fn device_bytes_of_a_q5_0_tensor_equal_its_source_bytes_and_have_no_padding() {
        // Mellum ffn_down_exps: K = 896 is 28 blocks of 22 bytes per row.
        assert_eq!(
            device_bytes("e", GgufType::Q50, &[896, 2304, 64]),
            Ok(28 * 22 * 2304 * 64)
        );
        assert_eq!(
            device_bytes("e", GgufType::Q50, &[896, 2304, 64]),
            Ok(90_832_896)
        );
        assert_eq!(device_bytes("w", GgufType::Q50, &[128, 8]), Ok(704));
        // The 14 Mellum ffn_down_exps tensors.
        let total: u64 = (0..14)
            .map(|_| device_bytes("e", GgufType::Q50, &[896, 2304, 64]).expect("fits"))
            .sum();
        assert_eq!(total, 1_271_660_544);
        for dims in [[864, 8], [128, 12]] {
            assert!(matches!(
                device_bytes("w", GgufType::Q50, &dims),
                Err(EngError::Checkpoint(message)) if message.contains("multiple of 128")
            ));
        }
    }

    #[test]
    fn tiled_tensors_reject_shapes_the_tiles_cannot_hold() {
        for dims in [[256, 12], [128, 8], [0, 8], [256, 0], [MAX_COLS + 256, 8]] {
            let error = device_bytes("w", GgufType::Q4K, &dims).expect_err("bad shape");
            assert!(
                matches!(&error, EngError::Checkpoint(message) if message.starts_with("tensor w (Q4K)")),
                "{dims:?}: {error:?}"
            );
        }
    }

    #[test]
    fn other_types_fail_the_load_with_checkpoint() {
        for ty in [GgufType::Q5K, GgufType::Q40] {
            assert!(matches!(
                device_bytes("w", ty, &[256, 8]),
                Err(EngError::Checkpoint(_))
            ));
        }
        assert!(matches!(
            device_bytes("w", GgufType::F32, &[]),
            Err(EngError::Checkpoint(_))
        ));
    }

    #[test]
    fn native_bytes_equal_tile_bytes_except_q6_k_for_every_tensor_class() {
        // The tensor classes of the pinned checkpoint (Annex A dims): the Q4_K expert stacks
        // [2048, 512, 256], the Q8_0 dense shapes, the Q4_K token embedding [2048, 248320] and
        // the Q6_K output head. Native equals the tiles everywhere but Q6_K.
        for (ty, dims) in [
            (GgufType::Q4K, &[2048, 512, 256][..]),
            (GgufType::Q80, &[2048, 8192][..]),
            (GgufType::Q80, &[512, 2048][..]),
            (GgufType::Q4K, &[2048, 248_320][..]),
        ] {
            assert_eq!(
                native_device_bytes("w", ty, dims),
                device_bytes("w", ty, dims),
                "{ty:?} {dims:?}"
            );
        }
        // Q6_K: 1680 native against 1792 tile bytes per 8x256 rows; the lm_head of the pinned
        // checkpoint is 27,811,840 bytes smaller natively.
        assert_eq!(native_device_bytes("w", GgufType::Q6K, &[256, 8]), Ok(1680));
        assert_eq!(device_bytes("w", GgufType::Q6K, &[256, 8]), Ok(1792));
        assert_eq!(
            native_device_bytes("out", GgufType::Q6K, &[2048, 248_320]),
            Ok(417_177_600)
        );
        assert_eq!(
            device_bytes("out", GgufType::Q6K, &[2048, 248_320]),
            Ok(444_989_440)
        );
        assert_eq!(444_989_440 - 417_177_600, 27_811_840);
    }

    #[test]
    fn native_bytes_drop_the_tile_shape_rules_and_refuse_other_types() {
        // 12 rows and a 224-value row: off every tile rule, on the Q8_0 block grid.
        assert_eq!(
            native_device_bytes("w", GgufType::Q80, &[224, 12]),
            Ok(12 * 7 * 34)
        );
        assert!(device_bytes("w", GgufType::Q80, &[224, 12]).is_err());
        for dims in [[100, 8], [0, 8], [MAX_COLS + 256, 8], [256, 0]] {
            let error =
                native_device_bytes("embd", GgufType::Q4K, &dims).expect_err("off the native grid");
            assert!(
                matches!(&error, EngError::Checkpoint(message) if message.contains("embd")),
                "{dims:?}: {error:?}"
            );
        }
        // The row length limit is inclusive: exactly MAX_COLS values load (the guard is
        // `cols > MAX_COLS`, which reaches this row with every earlier check satisfied: rows 1,
        // a multiple of 256), one block more does not (the [MAX_COLS + 256, 8] row above).
        assert_eq!(
            native_device_bytes("w", GgufType::Q4K, &[MAX_COLS, 1]),
            Ok(MAX_COLS / 256 * 144)
        );
        assert_eq!(
            native_device_bytes("w", GgufType::Q80, &[MAX_COLS, 3]),
            Ok(3 * (MAX_COLS / 32) * 34)
        );
        // The in-house types take the native plan with their own block geometry.
        assert_eq!(
            native_device_bytes("w", GgufType::Q5K, &[256, 8]),
            Ok(8 * 176)
        );
        assert_eq!(
            native_device_bytes("w", GgufType::Q40, &[32, 5]),
            Ok(5 * 18)
        );
        // The codebook types take the native plan with the CPU oracle's block geometry.
        for (ty, values, bytes) in [
            (GgufType::Iq4Nl, 32u64, 18u64),
            (GgufType::Q20, 64, 18),
            (GgufType::Iq2Xxs, 256, 66),
            (GgufType::Iq2Xs, 256, 74),
            (GgufType::Iq2S, 256, 82),
            (GgufType::Iq3Xxs, 256, 98),
            (GgufType::Iq3S, 256, 110),
            (GgufType::Iq4Xs, 256, 136),
            (GgufType::Q2K, 256, 84),
            (GgufType::Iq1S, 256, 50),
            (GgufType::Iq1M, 256, 56),
        ] {
            assert_eq!(
                (values, bytes),
                (ty.block_elems(), ty.block_bytes()),
                "{ty:?}"
            );
            assert_eq!(
                native_device_bytes("w", ty, &[values * 2, 5]),
                Ok(5 * 2 * bytes),
                "{ty:?}"
            );
        }
        assert_eq!(
            native_device_bytes("w", GgufType::Q3K, &[256, 8]),
            Ok(8 * 110)
        );
        assert!(matches!(
            native_device_bytes("w", GgufType::Q41, &[256, 8]),
            Err(EngError::Checkpoint(message)) if message.contains("tensor w has type Q41")
        ));
        // F32 and F16 count as in the tiled plan: raw copies in both layouts.
        assert_eq!(native_device_bytes("norm", GgufType::F32, &[5]), Ok(20));
        assert_eq!(native_device_bytes("t", GgufType::F16, &[3, 7]), Ok(42));
        assert_eq!(native_device_bytes("t", GgufType::Bf16, &[3, 7]), Ok(42));
        assert!(matches!(
            native_device_bytes("w", GgufType::F32, &[]),
            Err(EngError::Checkpoint(_))
        ));
        // Q5_0 pins its own block, 22 bytes per 32 values (not Q8_0's 34): one row of one
        // block, and the Mellum ffn_down_exps stack. Rows below the tile rule load natively.
        assert_eq!(native_device_bytes("q5", GgufType::Q50, &[32, 1]), Ok(22));
        assert_eq!(
            native_device_bytes("e", GgufType::Q50, &[896, 2304, 64]),
            Ok(28 * 22 * 2304 * 64)
        );
    }

    /// Source bytes in which every quantization block holds one repeated
    /// marker byte, its global block index modulo 251. The expected slice is
    /// then rebuilt block by block from (plane, row, block) coordinates, a
    /// formula path independent of the planner's segment arithmetic.
    fn marked_source(dims: &[u64], unit_values: u64, unit_bytes: u64) -> Vec<u8> {
        let blocks_per_row = dims[0] / unit_values;
        let rows: u64 = dims[1..].iter().product();
        let mut source = Vec::new();
        for block in 0..rows * blocks_per_row {
            source.resize(source.len() + unit_bytes as usize, (block % 251) as u8);
        }
        source
    }

    fn expected_slice(
        source: &[u8],
        dims: &[u64],
        unit_values: u64,
        unit_bytes: u64,
        cols: std::ops::Range<u64>,
        rows: std::ops::Range<u64>,
    ) -> Vec<u8> {
        let blocks_per_row = dims[0] / unit_values;
        let planes = dims.get(2).copied().unwrap_or(1);
        let mut out = Vec::new();
        for plane in 0..planes {
            for row in rows.clone() {
                for block in (cols.start / unit_values)..(cols.end / unit_values) {
                    let global = ((plane * dims[1] + row) * blocks_per_row + block) as usize;
                    let at = global * unit_bytes as usize;
                    out.extend_from_slice(&source[at..at + unit_bytes as usize]);
                }
            }
        }
        out
    }

    #[test]
    fn a_whole_tensor_slice_is_one_segment_and_the_source_itself() {
        for (ty, dims) in [
            (GgufType::Q4K, &[2048u64, 512][..]),
            (GgufType::Q6K, &[512, 2048][..]),
            (GgufType::Q80, &[2048, 512, 4][..]),
            (GgufType::F32, &[2048][..]),
        ] {
            let rows = dims.get(1).copied().unwrap_or(1);
            let slice = plan_slice("w", ty, dims, 0..dims[0], 0..rows).expect("whole slice");
            assert_eq!(slice.dims, dims);
            assert_eq!(
                slice.bytes,
                native_device_bytes("w", ty, dims).expect("bytes")
            );
            let planes = u64::try_from(slice.segments.len()).expect("segments");
            assert_eq!(planes, dims.get(2).copied().unwrap_or(1));
        }
        let source: Vec<u8> = (0..5000u32).map(|i| (i % 256) as u8).collect();
        let slice = plan_slice("n", GgufType::F32, &[1250], 0..1250, 0..1).expect("whole");
        assert_eq!(assemble_slice(&source, &slice).expect("assemble"), source);
    }

    #[test]
    fn row_and_column_slices_assemble_to_their_blocks() {
        // Q80: 32 values / 34 bytes per block. Rows of 128, 6 rows, 3 planes.
        let dims = [128u64, 6, 3];
        let source = marked_source(&dims, 32, 34);
        for (cols, rows) in [
            (0..128, 2..5),
            (32..96, 0..6),
            (64..128, 1..3),
            (0..32, 5..6),
        ] {
            let slice =
                plan_slice("e", GgufType::Q80, &dims, cols.clone(), rows.clone()).expect("slice");
            assert_eq!(
                slice.bytes,
                native_device_bytes("e", GgufType::Q80, &slice.dims).expect("bytes")
            );
            assert_eq!(
                assemble_slice(&source, &slice).expect("assemble"),
                expected_slice(&source, &dims, 32, 34, cols, rows)
            );
        }
        // The two halves of an expert-down shape at Q4K alignment cover it.
        let down = [512u64, 2048];
        let left = plan_slice("d", GgufType::Q4K, &down, 0..256, 0..2048).expect("left");
        let right = plan_slice("d", GgufType::Q4K, &down, 256..512, 0..2048).expect("right");
        assert_eq!(
            left.bytes + right.bytes,
            native_device_bytes("d", GgufType::Q4K, &down).expect("whole")
        );
    }

    #[test]
    fn multi_range_slices_concatenate_row_groups_in_order() {
        // A fused rows axis of three groups (Q|K|V shape): dims [64, 12],
        // Q8_0. Take rows 1..3, 5..6 and 8..12 across the full row length.
        let dims = [64u64, 12];
        let source = marked_source(&dims, 32, 34);
        let ranges = [1..3u64, 5..6, 8..12];
        let slice = plan_slice_rows("qkv", GgufType::Q80, &dims, 0..64, &ranges).expect("slice");
        assert_eq!(slice.dims, vec![64, 7]);
        let mut want = Vec::new();
        for range in &ranges {
            want.extend_from_slice(&expected_slice(
                &source,
                &dims,
                32,
                34,
                0..64,
                range.clone(),
            ));
        }
        assert_eq!(assemble_slice(&source, &slice).expect("assemble"), want);
        // Overlapping or descending ranges refuse.
        assert!(plan_slice_rows("qkv", GgufType::Q80, &dims, 0..64, &[1..4, 3..5]).is_err());
        assert!(plan_slice_rows("qkv", GgufType::Q80, &dims, 0..64, &[5..6, 1..2]).is_err());
        assert!(plan_slice_rows("qkv", GgufType::Q80, &dims, 0..64, &[]).is_err());
    }

    #[test]
    fn slice_cuts_inside_a_block_and_outside_the_tensor_refuse() {
        let dims = [512u64, 2048];
        for (cols, rows) in [
            (0..192, 0..2048),
            (128..512, 0..2048),
            (0..768, 0..2048),
            (0..512, 0..2049),
            (256..256, 0..2048),
        ] {
            assert!(
                plan_slice("w", GgufType::Q4K, &dims, cols.clone(), rows.clone()).is_err(),
                "{cols:?} x {rows:?} must refuse"
            );
        }
        // Q80 blocks are 32 wide: the same 192 cut is legal there.
        assert!(plan_slice("w", GgufType::Q80, &dims, 0..192, 0..2048).is_ok());
        // A type with no native block, and an over-rank tensor, refuse.
        assert!(plan_slice("w", GgufType::Q41, &dims, 0..512, 0..2048).is_err());
        assert!(plan_slice("w", GgufType::F32, &[4, 4, 4, 4], 0..4, 0..4).is_err());
    }

    #[test]
    fn oversized_dense_tensors_fail_with_memory_plan() {
        assert!(matches!(
            device_bytes("w", GgufType::F32, &[u64::MAX, 2]),
            Err(EngError::MemoryPlan(_))
        ));
    }
}
