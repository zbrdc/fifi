//! Raw FFI to `inference_cuda_matvec_expert_q_launch` of `native/resident/matvec_expert_q.cu`
//! (declared in `native/resident/matvec_expert_q.h`). Child of `native::resident`, so it inherits
//! the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this module relies on:
//! - Every device range is proved in bounds by `RawRange::new` before reaching this module.
//!   On the call sizes, this module proves these extents, alignments, and disjointness.
//!   `w_stack` (and optional `glu_gate`) holds `n_expert` experts of `rows` native rows.
//!   `ids` holds `n_used` i32s, `x_q8` holds the activation rows for `x_per_slot`, and `y`
//!   holds `(n_used - 1) * y_slot_stride + rows` floats. Optional `table` holds the exact
//!   read-only lookup table for the type with required alignment. Every range is aligned,
//!   and `y` shares no byte with any range the kernel reads. The C entry repeats these checks
//!   on the raw addresses.
//! - The kernel reads the ids on the device at run time. An id outside `[0, n_expert)` writes
//!   the quiet NaN `0x7fc00000` to that slot's rows and reads no weight.
//! - The launch entry only queues work on `stream`. A fault in the kernel surfaces at the
//!   next synchronize.
//! - Allocations stay valid until queued work finishes because `inference_cuda_free`
//!   synchronizes the device before `cudaFree`.
//! - No raw pointer and no unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::offset_of;

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::weights::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};

const _: () = assert!(
    cfg!(target_endian = "little"),
    "lookup table bytes assume little-endian layout"
);

/// Maximum active expert slots per launch.
pub(in crate::kernels::cuda) const MAX_USED: usize = 32;

/// Bytes of one q8_1 block of 32 activation values.
const Q8_1_BLOCK: usize = 36;

/// Byte offsets and lengths of the six read-only lookup tables inside one device buffer.
const IQ1S_TABLE_OFFSET: usize = 0;
const IQ1S_TABLE_BYTES: usize = 2048 * 4;
const IQ2XXS_TABLE_OFFSET: usize = IQ1S_TABLE_OFFSET + IQ1S_TABLE_BYTES;
const IQ2XXS_TABLE_BYTES: usize = 256 * 8;
const IQ2XS_TABLE_OFFSET: usize = IQ2XXS_TABLE_OFFSET + IQ2XXS_TABLE_BYTES;
const IQ2XS_TABLE_BYTES: usize = 512 * 8;
const IQ2S_TABLE_OFFSET: usize = IQ2XS_TABLE_OFFSET + IQ2XS_TABLE_BYTES;
const IQ2S_TABLE_BYTES: usize = 1024 * 8;
const IQ3XXS_TABLE_OFFSET: usize = IQ2S_TABLE_OFFSET + IQ2S_TABLE_BYTES;
const IQ3XXS_TABLE_BYTES: usize = 256 * 4;
const IQ3S_TABLE_OFFSET: usize = IQ3XXS_TABLE_OFFSET + IQ3XXS_TABLE_BYTES;
const IQ3S_TABLE_BYTES: usize = 512 * 4;

/// Total byte size of the shared read-only IQ lookup table buffer uploaded once per context.
pub(in crate::kernels::cuda) const IQ_TABLES_BYTES: usize = IQ3S_TABLE_OFFSET + IQ3S_TABLE_BYTES;

/// Mirror of `inference_cuda_matvec_expert_q_args` (`matvec_expert_q.h`), field for field.
#[repr(C)]
struct ExpertQArgsRepr {
    ty: c_int,
    k: c_int,
    rows: c_int,
    n_expert: c_int,
    n_used: c_int,
    x_per_slot: c_int,
    y_slot_stride: c_int,
    reserved: c_int,
    w_stack: *const c_void,
    ids: *const c_void,
    x_q8: *const c_void,
    y: *mut f32,
    glu_gate: *const c_void,
    table: *const c_void,
    out_slots: *const c_void,
    y_slots: usize,
}

const _: () = assert!(
    size_of::<ExpertQArgsRepr>() == 96
        && offset_of!(ExpertQArgsRepr, ty) == 0
        && offset_of!(ExpertQArgsRepr, k) == 4
        && offset_of!(ExpertQArgsRepr, rows) == 8
        && offset_of!(ExpertQArgsRepr, n_expert) == 12
        && offset_of!(ExpertQArgsRepr, n_used) == 16
        && offset_of!(ExpertQArgsRepr, x_per_slot) == 20
        && offset_of!(ExpertQArgsRepr, y_slot_stride) == 24
        && offset_of!(ExpertQArgsRepr, reserved) == 28
        && offset_of!(ExpertQArgsRepr, w_stack) == 32
        && offset_of!(ExpertQArgsRepr, ids) == 40
        && offset_of!(ExpertQArgsRepr, x_q8) == 48
        && offset_of!(ExpertQArgsRepr, y) == 56
        && offset_of!(ExpertQArgsRepr, glu_gate) == 64
        && offset_of!(ExpertQArgsRepr, table) == 72
        && offset_of!(ExpertQArgsRepr, out_slots) == 80
        && offset_of!(ExpertQArgsRepr, y_slots) == 88
);

unsafe extern "C" {
    #[link_name = "inference_cuda_matvec_expert_q_launch"]
    fn matvec_expert_q_launch_raw(
        args: *const ExpertQArgsRepr,
        table_bytes: usize,
        x_row_bytes: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// True for the fifteen GGUF types implemented by `matvec_expert_q.cu`.
pub(in crate::kernels::cuda) fn supports(ty: QuantType) -> bool {
    matches!(
        ty,
        QuantType::Q3K
            | QuantType::Q4K
            | QuantType::Q50
            | QuantType::Q6K
            | QuantType::Q80
            | QuantType::Iq4Nl
            | QuantType::Q20
            | QuantType::Iq1S
            | QuantType::Iq1M
            | QuantType::Iq2Xxs
            | QuantType::Iq2Xs
            | QuantType::Iq2S
            | QuantType::Iq3Xxs
            | QuantType::Iq3S
            | QuantType::Iq4Xs
    )
}

/// Byte `(offset, len, align)` of `ty`'s read-only lookup table inside the shared device buffer,
/// or `None` for the eight formats that require no device table.
pub(in crate::kernels::cuda) fn table_layout(ty: QuantType) -> Option<(usize, usize, usize)> {
    match ty {
        QuantType::Iq1S | QuantType::Iq1M => Some((IQ1S_TABLE_OFFSET, IQ1S_TABLE_BYTES, 4)),
        QuantType::Iq2Xxs => Some((IQ2XXS_TABLE_OFFSET, IQ2XXS_TABLE_BYTES, 8)),
        QuantType::Iq2Xs => Some((IQ2XS_TABLE_OFFSET, IQ2XS_TABLE_BYTES, 8)),
        QuantType::Iq2S => Some((IQ2S_TABLE_OFFSET, IQ2S_TABLE_BYTES, 8)),
        QuantType::Iq3Xxs => Some((IQ3XXS_TABLE_OFFSET, IQ3XXS_TABLE_BYTES, 4)),
        QuantType::Iq3S => Some((IQ3S_TABLE_OFFSET, IQ3S_TABLE_BYTES, 4)),
        _ => None,
    }
}

/// Packs one 8-byte `IQ1S_GRID` entry into the 32-bit nibble-packed word read by the device
/// kernel (`-1 -> 0`, `0 -> 1`, `+1 -> 2` at nibble `2 * (lane % 4) + lane / 4`).
fn pack_iq1s_word(point: u64) -> u32 {
    let mut word = 0u32;
    for lane in 0..8 {
        let nibble: u32 = match (point >> (8 * lane)) & 0xff {
            0xff => 0,
            0x00 => 1,
            0x01 => 2,
            other => panic!("IQ1_S grid byte {other:#x}"),
        };
        word |= nibble << (4 * (2 * (lane % 4) + lane / 4));
    }
    word
}

/// Builds the 25 KiB read-only table image from the single-source CPU constants in
/// `weights/gguf_tables.rs`, ready to upload once per [`CudaContext`].
pub(in crate::kernels::cuda) fn build_iq_tables() -> Vec<u8> {
    let mut out = Vec::with_capacity(IQ_TABLES_BYTES);
    for &point in &IQ1S_GRID {
        out.extend_from_slice(&pack_iq1s_word(point).to_le_bytes());
    }
    for &point in &IQ2XXS_GRID {
        out.extend_from_slice(&point.to_le_bytes());
    }
    for &point in &IQ2XS_GRID {
        out.extend_from_slice(&point.to_le_bytes());
    }
    for &point in &IQ2S_GRID {
        out.extend_from_slice(&point.to_le_bytes());
    }
    for &point in &IQ3XXS_GRID {
        out.extend_from_slice(&point.to_le_bytes());
    }
    for &point in &IQ3S_GRID {
        out.extend_from_slice(&point.to_le_bytes());
    }
    debug_assert_eq!(out.len(), IQ_TABLES_BYTES);
    out
}

pub(in crate::kernels::cuda) struct ExpertQRaw<'a> {
    pub(in crate::kernels::cuda) ty: QuantType,
    pub(in crate::kernels::cuda) w_stack: RawRange<'a>,
    pub(in crate::kernels::cuda) ids: RawRange<'a>,
    pub(in crate::kernels::cuda) x_q8: RawRange<'a>,
    pub(in crate::kernels::cuda) x_per_slot: bool,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) y_slot_stride: usize,
    pub(in crate::kernels::cuda) k: usize,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) n_expert: usize,
    pub(in crate::kernels::cuda) n_used: usize,
    pub(in crate::kernels::cuda) glu_gate: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) table: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out_slots: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) y_slots: usize,
}

struct Sizes {
    w_stack: usize,
    ids: usize,
    x_q8: usize,
    y: usize,
}

fn call_sizes(call: &ExpertQRaw<'_>, x_row_bytes: usize) -> Option<Sizes> {
    let min_x_row = (call.k / 32).checked_mul(Q8_1_BLOCK)?;
    if x_row_bytes < min_x_row || !x_row_bytes.is_multiple_of(4) {
        return None;
    }
    let y_total = if call.out_slots.is_some() {
        if call.y_slots < call.n_used || call.y_slots > MAX_USED {
            return None;
        }
        call.y_slots
    } else {
        if call.y_slots != 0 {
            return None;
        }
        call.n_used
    };
    let x_rows = if call.x_per_slot { y_total } else { 1 };
    let y_floats = call
        .y_slot_stride
        .checked_mul(y_total.checked_sub(1)?)?
        .checked_add(call.rows)?;
    Some(Sizes {
        w_stack: call
            .ty
            .weight_bytes(call.rows.checked_mul(call.n_expert)?, call.k)?,
        ids: call.n_used.checked_mul(4)?,
        x_q8: x_row_bytes.checked_mul(x_rows)?,
        y: y_floats.checked_mul(4)?,
    })
}

fn aligned4(range: &RawRange<'_>) -> bool {
    range.offset.is_multiple_of(4)
}

fn check_expert_dims(call: &ExpertQRaw<'_>) -> Result<(), DeviceFailure> {
    for dim in [
        call.k,
        call.rows,
        call.n_expert,
        call.n_used,
        call.y_slot_stride,
    ] {
        c_int::try_from(dim).map_err(|_| invalid_argument())?;
    }
    if call.k == 0
        || call.rows < 1
        || call.n_expert < 1
        || !(1..=MAX_USED).contains(&call.n_used)
        || call.n_used > call.n_expert
        || call.y_slot_stride < call.rows
        || !call.k.is_multiple_of(call.ty.block_size())
    {
        return Err(invalid_argument());
    }
    Ok(())
}

fn check_read_ranges<'a>(
    y: &Span<'a>,
    reads: &[(&RawRange<'a>, usize)],
) -> Result<(), DeviceFailure> {
    for &(range, bytes) in reads {
        if range.bytes < bytes || !aligned4(range) || !y.apart(&Span::of(range, bytes)) {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

fn check_optional_ranges<'a>(
    call: &ExpertQRaw<'a>,
    need: &Sizes,
    y: &Span<'a>,
) -> Result<(), DeviceFailure> {
    if let Some(gate) = &call.glu_gate {
        if call.x_per_slot {
            return Err(invalid_argument());
        }
        check_read_ranges(y, &[(gate, need.w_stack)])?;
    }
    match (table_layout(call.ty), &call.table) {
        (None, None) => {}
        (Some((_, bytes, align)), Some(tab))
            if tab.bytes == bytes
                && tab.offset.is_multiple_of(align)
                && y.apart(&Span::of(tab, bytes)) => {}
        _ => return Err(invalid_argument()),
    }
    if let Some(os) = &call.out_slots {
        check_read_ranges(y, &[(os, need.ids)])?;
    }
    Ok(())
}

pub(in crate::kernels::cuda) fn check_matvec_expert_q(
    call: &ExpertQRaw<'_>,
    x_row_bytes: usize,
) -> Result<(), DeviceFailure> {
    if !supports(call.ty) {
        return Err(invalid_argument());
    }
    let need = call_sizes(call, x_row_bytes).ok_or_else(invalid_argument)?;
    check_expert_dims(call)?;
    if call.y.bytes < need.y || !aligned4(&call.y) {
        return Err(invalid_argument());
    }
    let y = Span::of(&call.y, need.y);
    check_read_ranges(
        &y,
        &[
            (&call.w_stack, need.w_stack),
            (&call.ids, need.ids),
            (&call.x_q8, need.x_q8),
        ],
    )?;
    check_optional_ranges(call, &need, &y)
}

pub(in crate::kernels::cuda) fn matvec_expert_q_launch(
    stream: &RawStream,
    call: &ExpertQRaw<'_>,
    x_row_bytes: usize,
) -> Result<(), DeviceFailure> {
    check_matvec_expert_q(call, x_row_bytes)?;
    let (table_ptr, table_bytes) = match &call.table {
        Some(tab) => (tab.address().cast_const(), tab.bytes),
        None => (std::ptr::null(), 0),
    };
    let args = ExpertQArgsRepr {
        ty: call.ty.ggml(),
        k: c_int::try_from(call.k).map_err(|_| invalid_argument())?,
        rows: c_int::try_from(call.rows).map_err(|_| invalid_argument())?,
        n_expert: c_int::try_from(call.n_expert).map_err(|_| invalid_argument())?,
        n_used: c_int::try_from(call.n_used).map_err(|_| invalid_argument())?,
        x_per_slot: c_int::from(call.x_per_slot),
        y_slot_stride: c_int::try_from(call.y_slot_stride).map_err(|_| invalid_argument())?,
        reserved: 0,
        w_stack: call.w_stack.address().cast_const(),
        ids: call.ids.address().cast_const(),
        x_q8: call.x_q8.address().cast_const(),
        y: call.y.address().cast::<f32>(),
        glu_gate: match &call.glu_gate {
            Some(gate) => gate.address().cast_const(),
            None => std::ptr::null(),
        },
        table: table_ptr,
        out_slots: match &call.out_slots {
            Some(os) => os.address().cast_const(),
            None => std::ptr::null(),
        },
        y_slots: call.y_slots,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_matvec_expert_q` proved every range inside its live allocation, large enough,
    // aligned, and `y` disjoint from every read range (including optional `glu_gate` and `table`);
    // the C entry repeats these checks on the raw addresses. Allocations stay valid until the
    // queued launch completes because `inference_cuda_free` synchronizes the device first.
    let status = unsafe {
        matvec_expert_q_launch_raw(
            &args,
            table_bytes,
            x_row_bytes,
            stream.0.as_ptr(),
            &mut stage,
        )
    };
    checked(status, stage)
}

#[cfg(test)]
mod tests {
    use super::super::super::STATUS_INVALID_ARGUMENT;
    use super::super::RawDevice;
    use super::*;

    #[test]
    fn iq_table_image_packs_cpu_constants_at_aligned_offsets() {
        let img = build_iq_tables();
        assert_eq!(img.len(), IQ_TABLES_BYTES);
        assert_eq!(IQ_TABLES_BYTES, 25_600);
        assert_eq!(IQ1S_TABLE_OFFSET % 8, 0);
        assert_eq!(IQ2XXS_TABLE_OFFSET % 8, 0);
        assert_eq!(IQ2XS_TABLE_OFFSET % 8, 0);
        assert_eq!(IQ2S_TABLE_OFFSET % 8, 0);
        assert_eq!(IQ3XXS_TABLE_OFFSET % 4, 0);
        assert_eq!(IQ3S_TABLE_OFFSET % 4, 0);
        // Spot-check first and last entries of each sub-table.
        assert_eq!(
            u32::from_le_bytes(img[0..4].try_into().unwrap()),
            pack_iq1s_word(IQ1S_GRID[0])
        );
        assert_eq!(
            u32::from_le_bytes(
                img[IQ1S_TABLE_BYTES - 4..IQ1S_TABLE_BYTES]
                    .try_into()
                    .unwrap()
            ),
            pack_iq1s_word(IQ1S_GRID[2047])
        );
        assert_eq!(
            u64::from_le_bytes(
                img[IQ2XXS_TABLE_OFFSET..IQ2XXS_TABLE_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            IQ2XXS_GRID[0]
        );
        assert_eq!(
            u64::from_le_bytes(
                img[IQ2XS_TABLE_OFFSET..IQ2XS_TABLE_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            IQ2XS_GRID[0]
        );
        assert_eq!(
            u64::from_le_bytes(
                img[IQ2S_TABLE_OFFSET..IQ2S_TABLE_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            IQ2S_GRID[0]
        );
        assert_eq!(
            u32::from_le_bytes(
                img[IQ3XXS_TABLE_OFFSET..IQ3XXS_TABLE_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            IQ3XXS_GRID[0]
        );
        assert_eq!(
            u32::from_le_bytes(
                img[IQ3XXS_TABLE_OFFSET + IQ3XXS_TABLE_BYTES - 4
                    ..IQ3XXS_TABLE_OFFSET + IQ3XXS_TABLE_BYTES]
                    .try_into()
                    .unwrap()
            ),
            IQ3XXS_GRID[255]
        );
        assert_eq!(
            u32::from_le_bytes(
                img[IQ3S_TABLE_OFFSET..IQ3S_TABLE_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            IQ3S_GRID[0]
        );
        assert_eq!(
            u32::from_le_bytes(
                img[IQ3S_TABLE_OFFSET + IQ3S_TABLE_BYTES - 4..IQ3S_TABLE_OFFSET + IQ3S_TABLE_BYTES]
                    .try_into()
                    .unwrap()
            ),
            IQ3S_GRID[511]
        );
    }

    #[derive(Clone, Copy)]
    struct Layout {
        ty: QuantType,
        w_stack: (usize, usize),
        ids: (usize, usize),
        x_q8: (usize, usize),
        y: (usize, usize),
        glu_gate: Option<(usize, usize)>,
        table: Option<(usize, usize)>,
        out_slots: Option<(usize, usize)>,
        y_slots: usize,
        k: usize,
        rows: usize,
        n_expert: usize,
        n_used: usize,
        x_per_slot: bool,
        y_slot_stride: usize,
        x_row_bytes: usize,
    }

    const STACK_BYTES: usize = 16 * 65 * 3 * 144;
    const IDS_BYTES: usize = 8 * 4;
    const X_ROW_BYTES: usize = 32 * 36;
    const Y_FOOTPRINT: usize = (7 * 128 + 65) * 4;

    const VALID: Layout = Layout {
        ty: QuantType::Q4K,
        w_stack: (0, STACK_BYTES),
        ids: (1 << 20, IDS_BYTES),
        x_q8: (2 << 20, X_ROW_BYTES),
        y: (3 << 20, Y_FOOTPRINT),
        glu_gate: None,
        table: None,
        out_slots: None,
        y_slots: 0,
        k: 768,
        rows: 65,
        n_expert: 16,
        n_used: 8,
        x_per_slot: false,
        y_slot_stride: 128,
        x_row_bytes: X_ROW_BYTES,
    };

    fn verdict(device: &RawDevice, layout: &Layout) -> Result<(), DeviceFailure> {
        let range = |(offset, bytes): (usize, usize)| {
            RawRange::new(device, offset, bytes).expect("a range inside the arena")
        };
        check_matvec_expert_q(
            &ExpertQRaw {
                ty: layout.ty,
                w_stack: range(layout.w_stack),
                ids: range(layout.ids),
                x_q8: range(layout.x_q8),
                x_per_slot: layout.x_per_slot,
                y: range(layout.y),
                y_slot_stride: layout.y_slot_stride,
                k: layout.k,
                rows: layout.rows,
                n_expert: layout.n_expert,
                n_used: layout.n_used,
                glu_gate: layout.glu_gate.map(range),
                table: layout.table.map(range),
                out_slots: layout.out_slots.map(range),
                y_slots: layout.y_slots,
            },
            layout.x_row_bytes,
        )
    }

    #[test]
    fn check_matvec_expert_q_accepts_odd_rows_and_refuses_bad_shapes() {
        let device = RawDevice::unbacked(1 << 24);
        // Odd rows (65) and up to 32 used slots are accepted.
        assert_eq!(verdict(&device, &VALID), Ok(()));
        let mut used32 = VALID;
        used32.n_expert = 32;
        used32.n_used = 32;
        used32.w_stack.1 = 32 * 65 * 3 * 144;
        used32.ids = (4 << 20, 32 * 4);
        used32.y = (5 << 20, (31 * 128 + 65) * 4);
        assert_eq!(verdict(&device, &used32), Ok(()));

        // Table-backed type with valid 8-byte aligned table succeeds.
        let mut iq2s = VALID;
        iq2s.ty = QuantType::Iq2S;
        iq2s.w_stack.1 = 16 * 65 * 3 * 82;
        iq2s.table = Some((4 << 20, IQ2S_TABLE_BYTES));
        assert_eq!(verdict(&device, &iq2s), Ok(()));

        // IQ3_XXS, IQ3_S (4-byte aligned tables), and IQ4_XS (no table) succeed.
        let mut iq3xxs = VALID;
        iq3xxs.ty = QuantType::Iq3Xxs;
        iq3xxs.w_stack.1 = 16 * 65 * 3 * 98;
        iq3xxs.table = Some((4 << 20, IQ3XXS_TABLE_BYTES));
        assert_eq!(verdict(&device, &iq3xxs), Ok(()));

        let mut iq3s = VALID;
        iq3s.ty = QuantType::Iq3S;
        iq3s.w_stack.1 = 16 * 65 * 3 * 110;
        iq3s.table = Some((4 << 20, IQ3S_TABLE_BYTES));
        assert_eq!(verdict(&device, &iq3s), Ok(()));

        let mut iq4xs = VALID;
        iq4xs.ty = QuantType::Iq4Xs;
        iq4xs.w_stack.1 = 16 * 65 * 3 * 136;
        assert_eq!(verdict(&device, &iq4xs), Ok(()));

        let mut q3k = VALID;
        q3k.ty = QuantType::Q3K;
        q3k.w_stack.1 = 16 * 65 * 3 * 110;
        assert_eq!(verdict(&device, &q3k), Ok(()));

        let mut iq1m = VALID;
        iq1m.ty = QuantType::Iq1M;
        iq1m.w_stack.1 = 16 * 65 * 3 * 56;
        iq1m.table = Some((4 << 20, IQ1S_TABLE_BYTES));
        assert_eq!(verdict(&device, &iq1m), Ok(()));

        type Case = (&'static str, fn(&mut Layout));
        let cases: &[Case] = &[
            ("unsupported type", |l| l.ty = QuantType::Q5K),
            ("k 0", |l| l.k = 0),
            ("k off block grid", |l| l.k = 700),
            ("rows 0", |l| l.rows = 0),
            ("y_slot_stride < rows", |l| l.y_slot_stride = 64),
            ("n_used 0", |l| l.n_used = 0),
            ("n_used 33", |l| {
                l.n_expert = 40;
                l.n_used = 33;
                l.ids.1 = 33 * 4;
                l.y.1 = (32 * 128 + 65) * 4;
            }),
            ("n_used > n_expert", |l| l.n_expert = 4),
            ("stack short", |l| l.w_stack.1 = STACK_BYTES - 144),
            ("ids short", |l| l.ids.1 = IDS_BYTES - 4),
            ("x short", |l| l.x_q8.1 = X_ROW_BYTES - 4),
            ("x_row_bytes below k/32*36", |l| l.x_row_bytes = 23 * 36),
            ("x_row_bytes misaligned", |l| {
                l.x_row_bytes = X_ROW_BYTES + 2
            }),
            ("y short", |l| l.y.1 = Y_FOOTPRINT - 4),
            ("w_stack misaligned", |l| l.w_stack.0 = 2),
            ("ids misaligned", |l| l.ids.0 += 2),
            ("x_q8 misaligned", |l| l.x_q8.0 += 2),
            ("y misaligned", |l| l.y.0 += 2),
            ("y overlaps w_stack", |l| l.y.0 = STACK_BYTES - 4),
            ("y overlaps ids", |l| l.y.0 = l.ids.0 + 16),
            ("y overlaps x_q8", |l| l.y.0 = l.x_q8.0 + 128),
            ("glu_gate with x_per_slot", |l| {
                l.x_per_slot = true;
                l.x_q8.1 = 8 * X_ROW_BYTES;
                l.glu_gate = Some((4 << 20, STACK_BYTES));
            }),
            ("unexpected table on Q4_K", |l| {
                l.table = Some((4 << 20, IQ1S_TABLE_BYTES));
            }),
            ("missing table on IQ1_S", |l| {
                l.ty = QuantType::Iq1S;
                l.w_stack.1 = 16 * 65 * 3 * 50;
                l.table = None;
            }),
            ("missing table on IQ3_XXS", |l| {
                l.ty = QuantType::Iq3Xxs;
                l.w_stack.1 = 16 * 65 * 3 * 98;
                l.table = None;
            }),
            ("missing table on IQ3_S", |l| {
                l.ty = QuantType::Iq3S;
                l.w_stack.1 = 16 * 65 * 3 * 110;
                l.table = None;
            }),
            ("missing table on IQ1_M", |l| {
                l.ty = QuantType::Iq1M;
                l.w_stack.1 = 16 * 65 * 3 * 56;
                l.table = None;
            }),
            ("unexpected table on Q3_K", |l| {
                l.ty = QuantType::Q3K;
                l.w_stack.1 = 16 * 65 * 3 * 110;
                l.table = Some((4 << 20, IQ1S_TABLE_BYTES));
            }),
            ("unexpected table on IQ4_XS", |l| {
                l.ty = QuantType::Iq4Xs;
                l.w_stack.1 = 16 * 65 * 3 * 136;
                l.table = Some((4 << 20, IQ3XXS_TABLE_BYTES));
            }),
        ];
        for &(name, edit) in cases {
            let mut layout = VALID;
            edit(&mut layout);
            assert_eq!(
                verdict(&device, &layout),
                Err(invalid_argument()),
                "expert_q check: {name}"
            );
        }

        // IQ2_S table alignment (8B) and exact size + y overlap checks.
        let mut bad_align = iq2s;
        bad_align.table = Some(((4 << 20) + 4, IQ2S_TABLE_BYTES));
        assert_eq!(verdict(&device, &bad_align), Err(invalid_argument()));

        let mut bad_size = iq2s;
        bad_size.table = Some((4 << 20, IQ2S_TABLE_BYTES - 8));
        assert_eq!(verdict(&device, &bad_size), Err(invalid_argument()));

        let mut bad_overlap = iq2s;
        bad_overlap.y.0 = 4 << 20;
        assert_eq!(verdict(&device, &bad_overlap), Err(invalid_argument()));

        // IQ3_XXS / IQ3_S table alignment (4B), exact size, and y overlap checks.
        let mut bad_iq3xxs_align = iq3xxs;
        bad_iq3xxs_align.table = Some(((4 << 20) + 2, IQ3XXS_TABLE_BYTES));
        assert_eq!(verdict(&device, &bad_iq3xxs_align), Err(invalid_argument()));

        let mut bad_iq3s_size = iq3s;
        bad_iq3s_size.table = Some((4 << 20, IQ3S_TABLE_BYTES - 4));
        assert_eq!(verdict(&device, &bad_iq3s_size), Err(invalid_argument()));

        let mut bad_iq3s_overlap = iq3s;
        bad_iq3s_overlap.y.0 = 4 << 20;
        assert_eq!(verdict(&device, &bad_iq3s_overlap), Err(invalid_argument()));

        // out_slots bounds, alignment, and y overlap checks.
        let mut scattered = VALID;
        scattered.n_used = 4;
        scattered.ids.1 = 4 * 4;
        scattered.out_slots = Some((4 << 20, 4 * 4));
        scattered.y_slots = 8;
        assert_eq!(verdict(&device, &scattered), Ok(()));

        let mut bad_y_slots = VALID;
        bad_y_slots.y_slots = 1;
        assert_eq!(verdict(&device, &bad_y_slots), Err(invalid_argument()));

        let mut short_out_slots = scattered;
        short_out_slots.out_slots = Some((4 << 20, 3 * 4));
        assert_eq!(verdict(&device, &short_out_slots), Err(invalid_argument()));

        let mut overlap_out_slots = scattered;
        overlap_out_slots.out_slots = Some((scattered.y.0 + 16, 4 * 4));
        assert_eq!(
            verdict(&device, &overlap_out_slots),
            Err(invalid_argument())
        );
    }

    #[derive(Clone, Copy)]
    struct CArgs {
        ty: c_int,
        k: c_int,
        rows: c_int,
        n_expert: c_int,
        n_used: c_int,
        x_per_slot: c_int,
        y_slot_stride: c_int,
        reserved: c_int,
        w_stack: usize,
        ids: usize,
        x_q8: usize,
        y: usize,
        glu_gate: usize,
        table: usize,
        out_slots: usize,
        y_slots: usize,
        table_bytes: usize,
        x_row_bytes: usize,
        stream: usize,
    }

    const GOOD_C: CArgs = CArgs {
        ty: 12,
        k: 2048,
        rows: 513,
        n_expert: 16,
        n_used: 8,
        x_per_slot: 0,
        y_slot_stride: 513,
        reserved: 0,
        w_stack: 0x10_0000,
        ids: 0xB0_0000,
        x_q8: 0xC0_0000,
        y: 0x100_0000,
        glu_gate: 0,
        table: 0,
        out_slots: 0,
        y_slots: 0,
        table_bytes: 0,
        x_row_bytes: 64 * 36,
        stream: 0x1,
    };

    fn ptr<T>(address: usize) -> *mut T {
        std::ptr::without_provenance_mut(address)
    }

    fn run_c(a: CArgs) -> c_int {
        let repr = ExpertQArgsRepr {
            ty: a.ty,
            k: a.k,
            rows: a.rows,
            n_expert: a.n_expert,
            n_used: a.n_used,
            x_per_slot: a.x_per_slot,
            y_slot_stride: a.y_slot_stride,
            reserved: a.reserved,
            w_stack: ptr::<c_void>(a.w_stack).cast_const(),
            ids: ptr::<c_void>(a.ids).cast_const(),
            x_q8: ptr::<c_void>(a.x_q8).cast_const(),
            y: ptr(a.y),
            glu_gate: ptr::<c_void>(a.glu_gate).cast_const(),
            table: ptr::<c_void>(a.table).cast_const(),
            out_slots: ptr::<c_void>(a.out_slots).cast_const(),
            y_slots: a.y_slots,
        };
        let mut stage = STAGE_NONE;
        // SAFETY: every case below violates a precondition refused before any pointer dereference
        // or CUDA runtime call.
        unsafe {
            matvec_expert_q_launch_raw(
                &repr,
                a.table_bytes,
                a.x_row_bytes,
                ptr(a.stream),
                &mut stage,
            )
        }
    }

    /// Host-only test of C-side argument validation before any CUDA call.
    #[test]
    fn matvec_expert_q_c_arguments_are_checked_before_any_launch() {
        type Case = (&'static str, fn(&mut CArgs));
        let cases: &[Case] = &[
            ("NULL w_stack", |a| a.w_stack = 0),
            ("NULL ids", |a| a.ids = 0),
            ("NULL x_q8", |a| a.x_q8 = 0),
            ("NULL y", |a| a.y = 0),
            ("NULL stream", |a| a.stream = 0),
            ("reserved non-zero", |a| a.reserved = 1),
            ("unknown type", |a| a.ty = 99),
            ("unsupported type Q5_K", |a| a.ty = 13),
            ("k 0", |a| a.k = 0),
            ("negative k", |a| a.k = -256),
            ("Q6_K k off 256 grid", |a| {
                a.ty = 14;
                a.k = 2048 - 64;
            }),
            ("Q2_0 k off 64 grid", |a| {
                a.ty = 42;
                a.k = 96;
            }),
            ("IQ3_XXS k off 256 grid", |a| {
                a.ty = 18;
                a.k = 384;
                a.table = 0x200_0000;
                a.table_bytes = IQ3XXS_TABLE_BYTES;
            }),
            ("IQ3_S k off 256 grid", |a| {
                a.ty = 21;
                a.k = 384;
                a.table = 0x200_0000;
                a.table_bytes = IQ3S_TABLE_BYTES;
            }),
            ("IQ4_XS k off 256 grid", |a| {
                a.ty = 23;
                a.k = 384;
            }),
            ("rows 0", |a| a.rows = 0),
            ("n_expert 0", |a| a.n_expert = 0),
            ("n_used 0", |a| a.n_used = 0),
            ("n_used 33", |a| {
                a.n_expert = 40;
                a.n_used = 33;
            }),
            ("n_used > n_expert", |a| a.n_expert = 4),
            ("y_slot_stride < rows", |a| a.y_slot_stride = 512),
            ("x_per_slot invalid", |a| a.x_per_slot = 2),
            ("x_row_bytes too small", |a| a.x_row_bytes = 63 * 36),
            ("x_row_bytes misaligned", |a| a.x_row_bytes = 64 * 36 + 2),
            ("w_stack misaligned", |a| a.w_stack += 2),
            ("ids misaligned", |a| a.ids += 2),
            ("x_q8 misaligned", |a| a.x_q8 += 1),
            ("y misaligned", |a| a.y += 2),
            ("y overlaps w_stack", |a| a.y = a.w_stack + 0x1000),
            ("y overlaps ids", |a| a.y = a.ids + 4),
            ("y overlaps x_q8", |a| a.y = a.x_q8 + 36),
            ("glu_gate with x_per_slot", |a| {
                a.x_per_slot = 1;
                a.glu_gate = 0x200_0000;
            }),
            ("non-null table on Q4_K", |a| {
                a.table = 0x200_0000;
                a.table_bytes = IQ1S_TABLE_BYTES;
            }),
            ("null table on IQ2_S", |a| {
                a.ty = 22;
                a.table = 0;
                a.table_bytes = IQ2S_TABLE_BYTES;
            }),
            ("misaligned table on IQ2_S", |a| {
                a.ty = 22;
                a.table = 0x200_0004;
                a.table_bytes = IQ2S_TABLE_BYTES;
            }),
            ("null table on IQ3_XXS", |a| {
                a.ty = 18;
                a.table = 0;
                a.table_bytes = IQ3XXS_TABLE_BYTES;
            }),
            ("wrong table size on IQ3_S", |a| {
                a.ty = 21;
                a.table = 0x200_0000;
                a.table_bytes = IQ3S_TABLE_BYTES - 4;
            }),
            ("misaligned table on IQ3_XXS", |a| {
                a.ty = 18;
                a.table = 0x200_0002;
                a.table_bytes = IQ3XXS_TABLE_BYTES;
            }),
            ("Q3_K k off 256 grid", |a| {
                a.ty = 11;
                a.k = 384;
            }),
            ("IQ1_M k off 256 grid", |a| {
                a.ty = 29;
                a.k = 384;
                a.table = 0x200_0000;
                a.table_bytes = IQ1S_TABLE_BYTES;
            }),
            ("non-null table on Q3_K", |a| {
                a.ty = 11;
                a.table = 0x200_0000;
                a.table_bytes = IQ1S_TABLE_BYTES;
            }),
            ("null table on IQ1_M", |a| {
                a.ty = 29;
                a.table = 0;
                a.table_bytes = IQ1S_TABLE_BYTES;
            }),
            ("misaligned table on IQ1_M", |a| {
                a.ty = 29;
                a.table = 0x200_0002;
                a.table_bytes = IQ1S_TABLE_BYTES;
            }),
            ("wrong table size on IQ1_M", |a| {
                a.ty = 29;
                a.table = 0x200_0000;
                a.table_bytes = IQ1S_TABLE_BYTES - 4;
            }),
            ("non-null table on IQ4_XS", |a| {
                a.ty = 23;
                a.table = 0x200_0000;
                a.table_bytes = IQ3XXS_TABLE_BYTES;
            }),
            ("y_slots without out_slots", |a| a.y_slots = 8),
            ("out_slots with short y_slots", |a| {
                a.out_slots = 0x200_0000;
                a.y_slots = 4;
            }),
            ("out_slots misaligned", |a| {
                a.out_slots = 0x200_0002;
                a.y_slots = 8;
            }),
            ("out_slots overlaps y", |a| {
                a.out_slots = a.y + 8;
                a.y_slots = 8;
            }),
        ];
        let mut not_refused = Vec::new();
        for &(name, edit) in cases {
            let mut a = GOOD_C;
            edit(&mut a);
            let status = run_c(a);
            if status != STATUS_INVALID_ARGUMENT {
                not_refused.push((name, status));
            }
        }
        assert!(
            not_refused.is_empty(),
            "expert_q C entry: cases not refused with INVALID_ARGUMENT: {not_refused:?}"
        );
    }
}
