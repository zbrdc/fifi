//! Routed-expert half-precision matvec against a dense F16/BF16 expert stack.
//!
//! [`Frame::matvec_expert`] queues one dispatch for `n_used` expert slots, reading the per-slot
//! expert ids on the device (`ids[s]`) when the kernel runs. `w_stack` holds `n_expert` experts
//! of `rows x k` codes back to back; `x` holds one shared f32 row (`x_per_slot == false`, the
//! gate/up view) or one row per used slot (`x_per_slot == true`, the down view); `y` is f32
//! `[n_used][y_slot_stride]` with `y_slot_stride >= rows`.
//!
//! An id outside `[0, n_expert)` — the router writes `-1` on a faulted row — makes the kernel
//! write the quiet NaN `0x7fc00000` to that slot's rows and read no weight. A non-finite weight
//! read by an active slot marks the frame's nonfinite flag and leaves its row unwritten; the
//! frame's drain refuses it.
//!
//! Every other refusal is a `BadRequest` before any native call. A refused call changes nothing.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::dense_gemv::{DenseDtype, GEMV_MAX_COLS, GEMV_MAX_LD, GEMV_MAX_ROWS};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/matvec_expert.metal");
const F16_KERNEL: &str = "matvec_expert_f16";
const BF16_KERNEL: &str = "matvec_expert_bf16";

const ROWS_PER_THREADGROUP: usize = 8;
const THREADGROUP: usize = 256;
const VECTOR_ALIGN: usize = 16;
const CODE_BYTES: usize = 2;
const VALUE_BYTES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertMatvecCall<'b> {
    pub(crate) dtype: DenseDtype,
    pub(crate) w_stack: DeviceRange<'b>,
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) x_per_slot: bool,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) y_slot_stride: usize,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
}

#[derive(Clone, Copy)]
struct ExpertNeeds {
    w_stack: usize,
    ids: usize,
    x: usize,
    y: usize,
}

fn expert_needs(call: &ExpertMatvecCall<'_>) -> Option<ExpertNeeds> {
    if call.rows == 0
        || call.rows > GEMV_MAX_ROWS
        || call.k == 0
        || call.k > GEMV_MAX_COLS
        || call.n_expert == 0
        || call.n_used == 0
        || call.n_used > call.n_expert
        || call.y_slot_stride < call.rows
        || call.y_slot_stride > GEMV_MAX_LD
    {
        return None;
    }
    let code_bytes = match call.dtype {
        DenseDtype::F16 | DenseDtype::Bf16 => CODE_BYTES,
    };
    let total_rows = call.rows.checked_mul(call.n_expert)?;
    let w_stack = total_rows.checked_mul(call.k)?.checked_mul(code_bytes)?;
    let ids = call.n_used.checked_mul(VALUE_BYTES)?;
    let x_rows = if call.x_per_slot { call.n_used } else { 1 };
    let x = x_rows.checked_mul(call.k)?.checked_mul(VALUE_BYTES)?;
    let y_elems = call
        .y_slot_stride
        .checked_mul(call.n_used - 1)?
        .checked_add(call.rows)?;
    let y = y_elems.checked_mul(VALUE_BYTES)?;
    Some(ExpertNeeds { w_stack, ids, x, y })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertParams {
    rows: u32,
    cols: u32,
    n_expert: u32,
    n_used: u32,
    y_slot_stride: u32,
    x_per_slot: u32,
    vector: u32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<ExpertParams>() == 32);

impl ExpertParams {
    fn bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let fields = [
            self.rows,
            self.cols,
            self.n_expert,
            self.n_used,
            self.y_slot_stride,
            self.x_per_slot,
            self.vector,
            self.pad,
        ];
        for (slot, value) in fields.into_iter().enumerate() {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        out
    }
}

#[derive(Clone, Copy)]
struct ExpertPlan {
    w_stack: Binding,
    ids: Binding,
    x: Binding,
    y: Binding,
    kernel: &'static str,
    params: ExpertParams,
    rows: usize,
    n_used: usize,
}

impl MetalContext {
    /// One routed-expert matvec: a frame of one dispatch, drained.
    pub(crate) fn matvec_expert(&self, call: ExpertMatvecCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.matvec_expert(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes one routed-expert matvec into the frame.
    pub(crate) fn matvec_expert(&mut self, call: ExpertMatvecCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_matvec_expert(shared, &call)?;
        let kernel = shared.kernel(plan.kernel, SOURCE)?;
        let grid: Grid = [
            plan.rows.div_ceil(ROWS_PER_THREADGROUP) * THREADGROUP,
            plan.n_used,
            1,
        ];
        self.encode_flagged(
            &kernel,
            &[plan.w_stack, plan.ids, plan.x, plan.y],
            &plan.params.bytes(),
            grid,
            [THREADGROUP, 1, 1],
        )
    }
}

fn plan_matvec_expert(
    shared: &Shared,
    call: &ExpertMatvecCall<'_>,
) -> Result<ExpertPlan, EngError> {
    let need = expert_needs(call).ok_or_else(|| {
        EngError::BadRequest(format!(
            "invalid Metal expert matvec geometry: rows={}, k={}, n_expert={}, n_used={}, y_slot_stride={}",
            call.rows, call.k, call.n_expert, call.n_used, call.y_slot_stride
        ))
    })?;
    require_range(shared, "w_stack", &call.w_stack, need.w_stack, RANGE_ALIGN)?;
    require_range(shared, "ids", &call.ids, need.ids, RANGE_ALIGN)?;
    require_range(shared, "x", &call.x, need.x, RANGE_ALIGN)?;
    require_range(shared, "y", &call.y, need.y, RANGE_ALIGN)?;
    if overlaps(&call.y, &call.w_stack)
        || overlaps(&call.y, &call.ids)
        || overlaps(&call.y, &call.x)
    {
        return Err(EngError::BadRequest(
            "the Metal expert result range overlaps w_stack, ids or x".to_owned(),
        ));
    }
    let vector = u32::from(
        call.w_stack.offset().is_multiple_of(VECTOR_ALIGN)
            && call.x.offset().is_multiple_of(VECTOR_ALIGN)
            && call.k.is_multiple_of(8),
    );
    let kernel = match call.dtype {
        DenseDtype::F16 => F16_KERNEL,
        DenseDtype::Bf16 => BF16_KERNEL,
    };
    Ok(ExpertPlan {
        w_stack: call.w_stack.binding(),
        ids: call.ids.binding(),
        x: call.x.binding(),
        y: call.y.binding(),
        kernel,
        params: ExpertParams {
            rows: call.rows as u32,
            cols: call.k as u32,
            n_expert: call.n_expert as u32,
            n_used: call.n_used as u32,
            y_slot_stride: call.y_slot_stride as u32,
            x_per_slot: u32::from(call.x_per_slot),
            vector,
            pad: 0,
        },
        rows: call.rows,
        n_used: call.n_used,
    })
}
