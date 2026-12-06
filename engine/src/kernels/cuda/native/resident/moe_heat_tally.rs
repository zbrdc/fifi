//! Raw FFI to `inference_cuda_moe_heat_tally_launch` (`native/resident/moe_heat_tally.cu`).
//!
//! Safety invariants:
//! - Both `ids` and `counts` are proved in-bounds, 4-byte aligned, sized for `total_ids` i32s
//!   and `n_expert` u32s respectively, and disjoint before crossing FFI.
//! - The launch only enqueues work on `stream` (CUDA-Graph-capturable) and never synchronizes.
//! - No raw pointer or unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::offset_of;

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

const MAX_TOTAL_IDS: usize = 1 << 20;
const MAX_EXPERTS: usize = 4096;

unsafe extern "C" {
    #[link_name = "inference_cuda_moe_heat_tally_launch"]
    fn moe_heat_tally_launch_raw(
        args: *const MoeHeatTallyArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[repr(C)]
struct MoeHeatTallyArgsRepr {
    ids: *const c_void,
    counts: *mut c_void,
    total_ids: c_int,
    n_expert: c_int,
}

const _: () = assert!(
    size_of::<MoeHeatTallyArgsRepr>() == 24
        && offset_of!(MoeHeatTallyArgsRepr, ids) == 0
        && offset_of!(MoeHeatTallyArgsRepr, counts) == 8
        && offset_of!(MoeHeatTallyArgsRepr, total_ids) == 16
        && offset_of!(MoeHeatTallyArgsRepr, n_expert) == 20
);

pub(in crate::kernels::cuda) struct MoeHeatTallyRaw<'a> {
    pub(in crate::kernels::cuda) ids: RawRange<'a>,
    pub(in crate::kernels::cuda) counts: RawRange<'a>,
    pub(in crate::kernels::cuda) total_ids: usize,
    pub(in crate::kernels::cuda) n_expert: usize,
}

fn check_tally(call: &MoeHeatTallyRaw<'_>) -> Result<(), DeviceFailure> {
    let dims =
        (1..=MAX_TOTAL_IDS).contains(&call.total_ids) && (1..=MAX_EXPERTS).contains(&call.n_expert);
    let ids_bytes = call.total_ids.checked_mul(4).ok_or_else(invalid_argument)?;
    let counts_bytes = call.n_expert.checked_mul(4).ok_or_else(invalid_argument)?;
    let sized = call.ids.bytes >= ids_bytes && call.counts.bytes >= counts_bytes;
    let aligned = call.ids.offset.is_multiple_of(4) && call.counts.offset.is_multiple_of(4);
    let apart = Span::of(&call.ids, ids_bytes).apart(&Span::of(&call.counts, counts_bytes));
    if !(dims && sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

pub(in crate::kernels::cuda) fn moe_heat_tally_launch(
    stream: &RawStream,
    call: &MoeHeatTallyRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_tally(call)?;
    let args = MoeHeatTallyArgsRepr {
        ids: call.ids.address().cast_const(),
        counts: call.counts.address(),
        total_ids: c_int::try_from(call.total_ids).map_err(|_| invalid_argument())?,
        n_expert: c_int::try_from(call.n_expert).map_err(|_| invalid_argument())?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: check_tally proved `ids` and `counts` are in-bounds, 4-byte aligned, sized, and
    // disjoint; C repeats address validation; buffers stay live while queued because device free
    // synchronizes first.
    let status = unsafe { moe_heat_tally_launch_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
